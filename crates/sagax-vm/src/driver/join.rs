//! The hash join in the driver: the build sink feeds chunks to a `JoinTable`, the probe stage
//! joins a chunk against it into the stage's own pool slot (views into the probe chunk and the
//! build pages, at most the run's chunk cap of rows), and the end of the probe pipeline runs the
//! spilled passes and drains the unmatched build rows. A probe that stops inside a chunk (the work
//! budget of the call is spent, or the downstream stopped) parks a [`JoinHold`], and the chunk
//! stays in its slot until the probe is done; a fan-out stage (`Unnest`, a key lookup) that has
//! more rows than one chunk takes parks the owned rows it has not sent, as a hold of its own.
//! Invariants: every parked chunk is joined to its end before the next chunk enters its stage;
//! holds resume deepest stage first, as the deeper stage reads the output chunk of the shallower
//! one; the downstream of a probe always takes owned rows when it stops (its `hold` is off), so a
//! hold keeps the probe state and never an output chunk.

use sagax_core::{DataType, Dialect, Result, SagaxError, ScalarValue, SpillStore};
use sagax_data::{ChunkArena, ColumnVector, DataChunk};
use sagax_plan::JoinKind;
use sagax_simd::SimdTable;

use super::cursor::PendingHold;
use super::pools::Slot;
use super::{BlockingSinkState, DriverCore, PipeStageWait, RowSink, Step};
use crate::blocking::{DrainCursor, JoinConfig, JoinTable, OnFilter, ProbeCursor, Probed};
use crate::bytecode::{BytecodeProgram, ExprCode, PipelineSink, RegInst, StageOp};
use crate::interpreter::{
    Args, ExprScratch, PreparedParamTables, eval_expr_chunk_with_tables, eval_expr_into,
};

/// Where the end of a probe stage stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EndPhase {
    /// Nothing done yet: decide the phases from the table.
    Start,
    /// The spilled passes over the kept probe rows (a spilled table only).
    Probe,
    /// The unmatched build rows (Right and Full only).
    Drain,
    /// The stage is finished and its table released.
    Done,
}

/// A stage stopped inside its work: the stage, and where it was.
#[derive(Debug)]
pub(super) struct JoinHold {
    pub(super) stage: usize,
    /// Whether the chunk may hold views into the host's input, which the host passes again. A
    /// stage of owned rows never does.
    pub(super) input_bound: bool,
    pub(super) state: HoldState,
}

/// What a parked stage still has to do.
#[derive(Debug)]
pub(super) enum HoldState {
    /// A probe inside its chunk: the slot of the chunk and where the probe was.
    Probe { slot: Slot, cursor: ProbeCursor },
    /// A fan-out (`Unnest`, a key lookup) with owned rows not yet sent downstream.
    Rows(std::vec::IntoIter<Vec<ScalarValue>>),
}

/// Buffers of the join stages of one run, reused from chunk to chunk.
pub(super) struct JoinRun {
    /// Probes that stopped inside their chunk, by stage, deepest last.
    pub(super) holds: Vec<JoinHold>,
    /// Work units the call may still spend on probes: the call's budget at its start.
    pub(super) allowance: usize,
    /// Whether the chunk a probe stage reads may hold views into the host's input: set while a
    /// probe runs the stages after it, whose own `hold` is off.
    pub(super) bound: bool,
    end_stage: usize,
    end_phase: EndPhase,
    drain: DrainCursor,
    /// Results of key expressions that are not plain columns, for the build side, the spilled
    /// probe and the end of the join, where the table takes pages and no arena can be lent.
    // vertexia: uncharged to the ledger, one chunk of expression results at most; lend the run
    // arena once the table's page calls can run with it out.
    key_arena: ChunkArena,
    /// The ON filter's result column.
    pass_col: ColumnVector,
    keys: Vec<usize>,
    left_cols: Vec<usize>,
    /// The key columns the build side appended to the stored rows, taken off an output chunk while
    /// it goes downstream and put back before the next call of the table, by stage.
    out_extra: Vec<Vec<ColumnVector>>,
}

impl Default for JoinRun {
    fn default() -> Self {
        Self {
            holds: Vec::new(),
            allowance: 1,
            bound: false,
            end_stage: 0,
            end_phase: EndPhase::Start,
            drain: DrainCursor::default(),
            key_arena: ChunkArena::default(),
            pass_col: ColumnVector::with_capacity(DataType::Bool, 0),
            keys: Vec::new(),
            left_cols: Vec::new(),
            out_extra: Vec::new(),
        }
    }
}

impl core::fmt::Debug for JoinRun {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("JoinRun")
    }
}

impl JoinRun {
    /// Forget the run's join state: the holds, the end of the stages and the parked columns.
    pub(super) fn reset(&mut self) {
        let Self {
            holds,
            allowance,
            bound,
            end_stage,
            end_phase,
            drain,
            key_arena,
            pass_col: _,
            keys: _,
            left_cols: _,
            out_extra,
        } = self;
        holds.clear();
        *allowance = 1;
        *bound = false;
        *end_stage = 0;
        *end_phase = EndPhase::Start;
        *drain = DrainCursor::default();
        key_arena.reset();
        out_extra.clear();
    }

    /// Reset the end of the stages for the next pipeline, which has its own.
    pub(super) fn reset_end(&mut self) {
        self.end_stage = 0;
        self.end_phase = EndPhase::Start;
        self.drain = DrainCursor::default();
    }
}

fn not_a_join() -> SagaxError {
    SagaxError::Execution("the stage is not a hash join probe".to_owned())
}

fn missing_table() -> SagaxError {
    SagaxError::Execution("the join's build side did not run before its probe".to_owned())
}

/// The ON filter of a probe stage over the candidate pairs of a call.
struct JoinOn<'a> {
    expr: &'a ExprCode,
    slot: &'a mut ExprScratch,
    params: Args<'a>,
    dialect: &'a dyn Dialect,
    simd: &'a SimdTable,
    tables: &'a mut PreparedParamTables,
    arena: &'a mut ChunkArena,
    out: &'a mut ColumnVector,
}

impl OnFilter for JoinOn<'_> {
    fn can_fail(&self) -> bool {
        self.expr.fallible
    }

    fn eval(&mut self, candidates: &DataChunk, pass: &mut [bool]) -> Result<()> {
        self.arena.reset();
        eval_expr_into(
            self.expr,
            candidates,
            self.params,
            self.dialect,
            self.simd,
            self.slot,
            self.tables,
            self.arena,
            false,
            self.out,
        )?;
        for (i, p) in pass.iter_mut().enumerate() {
            // SAFETY: `i` is below the candidate count, which the result column covers.
            *p = matches!(unsafe { self.out.get_scalar(i) }, ScalarValue::Bool(true));
        }
        Ok(())
    }
}

/// The column of `chunk` a key expression reads when it is a plain column load.
fn plain_col(e: &ExprCode) -> Option<usize> {
    match e.insts.as_slice() {
        [RegInst::LoadCol { dst, col }] if *dst == e.result_reg => Some(*col as usize),
        _ => None,
    }
}

/// Set `keys` to the key column of `chunk` of each expression in `exprs`. An expression that is
/// not a plain column is evaluated into a column appended to the chunk (its views live in `arena`,
/// which is reset first); the caller takes the appended columns off again. Returns how many.
// vertexia: an expression key is evaluated by value, one column allocated per chunk; evaluate it
// into a pooled column (`eval_expr_into`) when expression keys are hot.
#[allow(clippy::too_many_arguments)] // the chunk, the keys, the arena and the evaluation context of one call
fn key_indices(
    exprs: &[ExprCode],
    chunk: &mut DataChunk,
    keys: &mut Vec<usize>,
    arena: &mut ChunkArena,
    params: Args<'_>,
    dialect: &dyn Dialect,
    simd: &SimdTable,
    tables: &mut PreparedParamTables,
) -> Result<usize> {
    keys.clear();
    arena.reset();
    let mut extra = 0;
    for e in exprs {
        if let Some(c) = plain_col(e) {
            keys.push(c);
        } else {
            let col =
                eval_expr_chunk_with_tables(e, chunk, params, dialect, simd, arena, false, tables)?;
            keys.push(chunk.columns.len());
            chunk.columns.push(col);
            extra += 1;
        }
    }
    Ok(extra)
}

/// The schema of a join's stored build rows and the stored column of each key: the build columns
/// `base`, then one column per key expression that is not a plain column.
pub(super) fn build_plan(
    base: &[DataType],
    right_keys: &[ExprCode],
    schema: &mut Vec<DataType>,
    keys: &mut Vec<usize>,
) {
    schema.clear();
    schema.extend(base.iter().cloned());
    keys.clear();
    for e in right_keys {
        match plain_col(e) {
            Some(c) => keys.push(c),
            None => {
                keys.push(schema.len());
                schema.push(e.result_type.clone());
            }
        }
    }
}

impl<'p> DriverCore<'p> {
    /// Create the table of the build pipeline `pipe_sink` belongs to. The kind is the one of the
    /// probe stage that reads the table.
    pub(super) fn new_join_table(
        &mut self,
        prog: &BytecodeProgram,
        pipe_sink: &PipelineSink,
    ) -> Result<BlockingSinkState<'p>> {
        let PipelineSink::HashJoinBuild {
            table_id,
            right_keys,
        } = pipe_sink
        else {
            return Err(SagaxError::Execution(
                "the sink is not a join build".to_owned(),
            ));
        };
        let pipe_idx = self.scratch.state.pipeline_idx;
        let stages = prog.pipelines[pipe_idx].stages.len();
        let kind = prog
            .pipelines
            .iter()
            .flat_map(|p| &p.stages)
            .find_map(|s| match s {
                StageOp::HashJoinProbe {
                    table_id: t, kind, ..
                } if t == table_id => Some(*kind),
                _ => None,
            })
            .ok_or_else(|| {
                SagaxError::Execution("a join build side has no probe stage".to_owned())
            })?;
        let mut schema = Vec::new();
        let mut keys = Vec::new();
        build_plan(
            &self.scratch.stage_schema[pipe_idx][stages],
            right_keys,
            &mut schema,
            &mut keys,
        );
        let cfg = JoinConfig {
            budget: self.soft_spill_budget,
            kind,
        };
        let mut table = JoinTable::new(&schema, &keys, cfg, &mut self.scratch.mem)?;
        // Every output chunk of the join is at most as wide as the chunks the run reads.
        table.set_out_cap(self.chunk_cap());
        Ok(BlockingSinkState::HashBuild(Box::new(table)))
    }

    /// Add the selected rows of the build chunk to the join table. This does not go through the
    /// generic sink feed, which lends the run's arena for the call and so forbids the page calls
    /// the table makes.
    pub(super) fn feed_join_build(
        &mut self,
        chunk: &mut DataChunk,
        pipe_sink: &PipelineSink,
    ) -> Result<()> {
        let PipelineSink::HashJoinBuild { right_keys, .. } = pipe_sink else {
            return Err(SagaxError::Execution(
                "the sink is not a join build".to_owned(),
            ));
        };
        let dialect: &dyn Dialect = &*self.dialect;
        let spill: &dyn SpillStore = &*self.spill;
        let s = &mut *self.scratch;
        let Some(BlockingSinkState::HashBuild(table)) = &mut s.active_sink else {
            return Err(SagaxError::Execution("missing HashBuild state".to_owned()));
        };
        let base = chunk.columns.len();
        let appended = key_indices(
            right_keys,
            chunk,
            &mut s.join.keys,
            &mut s.join.key_arena,
            s.param_cache.args(self.params),
            dialect,
            &s.simd,
            &mut s.param_tables,
        );
        let res = appended.and_then(|_| table.ingest(&s.simd, chunk, &mut s.mem, spill));
        chunk.columns.truncate(base);
        s.join.key_arena.reset();
        res
    }

    /// Run the probe stage `idx` over the chunk in `cur`: join it to the table, run each output
    /// chunk through the stages after, and park the probe when it has to stop inside the chunk.
    /// `resuming` continues a parked probe (`cursor`) instead of starting the chunk.
    pub(super) fn run_join_stage(
        &mut self,
        prog: &BytecodeProgram,
        idx: usize,
        cur: Slot,
        hold: bool,
        resume: Option<ProbeCursor>,
        sink: &mut dyn RowSink,
    ) -> Result<Option<Step>> {
        let pipe_idx = self.scratch.state.pipeline_idx;
        let StageOp::HashJoinProbe {
            op_index, table_id, ..
        } = &prog.pipelines[pipe_idx].stages[idx]
        else {
            return Err(not_a_join());
        };
        let first = resume.is_none();
        let input_bound = hold || self.scratch.join.bound;
        let mut cursor = resume.unwrap_or_default();
        if first {
            let rows_in = self.scratch.pools.chunk(pipe_idx, cur).active_len();
            self.scratch.state.record_op(*op_index, rows_in, 0);
            let spilled = self
                .join_tables
                .get(*table_id as usize)
                .and_then(|t| t.as_deref())
                .ok_or_else(missing_table)?
                .is_spilled();
            if spilled {
                self.probe_spilled_chunk(prog, idx, cur)?;
                return Ok(None);
            }
        }
        // A chunk met with no work left in the call waits for the next one, whole.
        if first && self.scratch.join.allowance == 0 {
            self.park_join(idx, cur, input_bound, cursor);
            return Ok(Some(Step::Yield));
        }
        let mut first_call = !cursor.is_resolved();
        loop {
            let (probed, rows) = self.probe_once(prog, idx, cur, first_call, &mut cursor)?;
            first_call = false;
            let mut step = None;
            if rows > 0 {
                self.scratch.state.record_op(*op_index, 0, rows);
                // The downstream takes owned rows when it stops (see the module comment), and a
                // probe in it reads a chunk that holds views of this one's input.
                let outer = core::mem::replace(&mut self.scratch.join.bound, input_bound);
                let ran = self.run_chunk_through_stages(
                    prog,
                    Slot::Stage(idx),
                    idx + 1,
                    false,
                    None,
                    sink,
                );
                self.scratch.join.bound = outer;
                step = ran?;
                if self.stage_stopped_by_limit(idx) {
                    return Ok(step);
                }
            }
            if probed == Probed::Done {
                return Ok(step);
            }
            if step.is_some() {
                self.park_join(idx, cur, input_bound, cursor);
                return Ok(step);
            }
            if self.scratch.join.allowance == 0 {
                self.park_join(idx, cur, input_bound, cursor);
                return Ok(Some(Step::Yield));
            }
        }
    }

    /// One call of the table's probe over `cur` into the output slot of stage `idx`. Returns what
    /// the call left and the rows of the output chunk, which has the schema the next stage reads.
    fn probe_once(
        &mut self,
        prog: &BytecodeProgram,
        idx: usize,
        cur: Slot,
        first: bool,
        cursor: &mut ProbeCursor,
    ) -> Result<(Probed, usize)> {
        let pipe_idx = self.scratch.state.pipeline_idx;
        let StageOp::HashJoinProbe {
            op_index,
            table_id,
            left_keys,
            on_filter,
            ..
        } = &prog.pipelines[pipe_idx].stages[idx]
        else {
            return Err(not_a_join());
        };
        let dialect: &dyn Dialect = &*self.dialect;
        let params = self.params;
        let table = self
            .join_tables
            .get_mut(*table_id as usize)
            .and_then(|t| t.as_deref_mut())
            .ok_or_else(missing_table)?;
        let s = &mut *self.scratch;
        let nleft = s.stage_schema[pipe_idx][idx].len();
        let out_width = s.stage_schema[pipe_idx][idx + 1].len();
        s.join.left_cols.clear();
        s.join.left_cols.extend(0..nleft);
        if s.join.out_extra.len() <= idx {
            s.join.out_extra.resize_with(idx + 1, Vec::new);
        }
        let (src, out) = s.pools.pair(pipe_idx, cur, Slot::Stage(idx))?;
        let src_base = src.columns.len();
        out.columns.append(&mut s.join.out_extra[idx]);
        let mut arena = s.mem.lend_arena()?;
        let res = (|| -> Result<Probed> {
            // The key columns are read when the chunk is resolved, on its first call; the later
            // calls pass indexes only for the count.
            if first {
                key_indices(
                    left_keys,
                    src,
                    &mut s.join.keys,
                    &mut s.join.key_arena,
                    s.param_cache.args(params),
                    dialect,
                    &s.simd,
                    &mut s.param_tables,
                )?;
            } else {
                s.join.keys.clear();
                s.join.keys.extend(0..left_keys.len());
            }
            let mut on = match on_filter {
                Some(expr) => {
                    let slot = s
                        .filter_scratch
                        .pool
                        .exprs(*op_index, 1)
                        .first_mut()
                        .ok_or_else(not_a_join)?;
                    Some(JoinOn {
                        expr,
                        slot,
                        params: s.param_cache.args(params),
                        dialect,
                        simd: &s.simd,
                        tables: &mut s.param_tables,
                        arena: &mut arena,
                        out: &mut s.join.pass_col,
                    })
                }
                None => None,
            };
            table.probe(
                &s.simd,
                src,
                &s.join.keys,
                &s.join.left_cols,
                on.as_mut().map(|f| f as &mut dyn OnFilter),
                out,
                cursor,
                &mut s.join.allowance,
            )
        })();
        src.columns.truncate(src_base);
        let stash = &mut s.join.out_extra[idx];
        stash.extend(out.columns.drain(out_width.min(out.columns.len())..));
        let rows = out.active_len();
        let back = s.mem.reclaim_arena(arena);
        let probed = res?;
        back?;
        Ok((probed, rows))
    }

    /// Hand a chunk of the probe side to a spilled table, which keeps its rows for the passes at
    /// the end of the pipeline; nothing is output now.
    fn probe_spilled_chunk(&mut self, prog: &BytecodeProgram, idx: usize, cur: Slot) -> Result<()> {
        let pipe_idx = self.scratch.state.pipeline_idx;
        let StageOp::HashJoinProbe {
            table_id,
            left_keys,
            ..
        } = &prog.pipelines[pipe_idx].stages[idx]
        else {
            return Err(not_a_join());
        };
        let dialect: &dyn Dialect = &*self.dialect;
        let spill: &dyn SpillStore = &*self.spill;
        let params = self.params;
        let table = self
            .join_tables
            .get_mut(*table_id as usize)
            .and_then(|t| t.as_deref_mut())
            .ok_or_else(missing_table)?;
        let s = &mut *self.scratch;
        let nleft = s.stage_schema[pipe_idx][idx].len();
        s.join.left_cols.clear();
        s.join.left_cols.extend(0..nleft);
        let chunk = s.pools.chunk(pipe_idx, cur);
        let base = chunk.columns.len();
        let keyed = key_indices(
            left_keys,
            chunk,
            &mut s.join.keys,
            &mut s.join.key_arena,
            s.param_cache.args(params),
            dialect,
            &s.simd,
            &mut s.param_tables,
        );
        let res = keyed.and_then(|_| {
            table.probe_spilled(
                &s.simd,
                chunk,
                &s.join.keys,
                &s.join.left_cols,
                &mut s.mem,
                spill,
            )
        });
        chunk.columns.truncate(base);
        s.join.key_arena.reset();
        res
    }

    /// Record that the probe of stage `idx` stopped inside the chunk in `cur`. A probe of a chunk
    /// that may hold views into the host's input also marks the input as held, so the host
    /// passes it again; the marker names the outermost parked stage.
    fn park_join(&mut self, idx: usize, cur: Slot, input_bound: bool, cursor: ProbeCursor) {
        let join = &mut self.scratch.join;
        join.holds.push(JoinHold {
            stage: idx,
            input_bound,
            state: HoldState::Probe { slot: cur, cursor },
        });
        join.holds.sort_unstable_by_key(|h| h.stage);
        self.mark_join_hold();
    }

    /// Record that stage `idx` stopped with owned `rows` still to send downstream.
    pub(super) fn park_rows(&mut self, idx: usize, rows: std::vec::IntoIter<Vec<ScalarValue>>) {
        let holds = &mut self.scratch.join.holds;
        holds.push(JoinHold {
            stage: idx,
            input_bound: false,
            state: HoldState::Rows(rows),
        });
        holds.sort_unstable_by_key(|h| h.stage);
    }

    /// Set the marker the input admission turns into a held chunk, when the outermost parked
    /// probe works on a chunk of the host's input.
    fn mark_join_hold(&mut self) {
        if let Some(h) = self.scratch.join.holds.first().filter(|h| h.input_bound)
            && let HoldState::Probe { slot, .. } = &h.state
        {
            self.scratch.pending_hold = Some(PendingHold {
                slot: *slot,
                emit_pos: 0,
                stage: Some(h.stage),
            });
        }
    }

    /// Continue the stages parked with `input_bound == hold`, deepest stage first, each to its
    /// end. Returns the step when one stops again.
    pub(super) fn resume_join_hold(
        &mut self,
        prog: &BytecodeProgram,
        hold: bool,
        sink: &mut dyn RowSink,
    ) -> Result<Option<Step>> {
        while self
            .scratch
            .join
            .holds
            .last()
            .is_some_and(|h| h.input_bound == hold)
        {
            let Some(h) = self.scratch.join.holds.pop() else {
                break;
            };
            let step = match h.state {
                HoldState::Probe { slot, cursor } => {
                    self.run_join_stage(prog, h.stage, slot, h.input_bound, Some(cursor), sink)?
                }
                HoldState::Rows(rows) => self.run_stage_rows(prog, h.stage, rows, sink)?,
            };
            if let Some(step) = step {
                if hold && self.scratch.pending_hold.is_none() {
                    self.mark_join_hold();
                }
                return Ok(Some(step));
            }
            if self.stage_stopped_by_limit(h.stage) {
                break;
            }
        }
        Ok(None)
    }

    /// Release the join tables and an unfinished build, charges included. Called when a run is
    /// abandoned.
    pub(super) fn release_join_state(&mut self) {
        let spill: &dyn SpillStore = &*self.spill;
        let mem = &mut self.scratch.mem;
        // vertexia: a failing spill store leaves its slots behind and the error is dropped, as the
        // caller cannot take one; the run's end writes the ledger charge off either way.
        for table in self.join_tables.iter_mut().filter_map(Option::take) {
            let _ = table.release(mem, spill);
        }
        if let Some(BlockingSinkState::HashBuild(table)) = self.scratch.active_sink.take() {
            let _ = table.release(&mut self.scratch.mem, spill);
        }
    }

    /// The end of a pipeline's probe stages, in stage order: the passes over the kept probe rows
    /// of a spilled table, the unmatched build rows of Right and Full joins, then the stage's
    /// table is released. Each output chunk goes through the stages after its own; a stop there
    /// leaves the next call to come back here, since the phase is advanced before the chunk runs.
    pub(super) fn finish_joins(
        &mut self,
        prog: &BytecodeProgram,
        budget_left: &mut usize,
        sink: &mut dyn RowSink,
    ) -> Result<Option<Step>> {
        let pipe_idx = self.scratch.state.pipeline_idx;
        let stages = &prog.pipelines[pipe_idx].stages;
        loop {
            let from = self.scratch.join.end_stage;
            let Some(idx) =
                (from..stages.len()).find(|&i| matches!(stages[i], StageOp::HashJoinProbe { .. }))
            else {
                return Ok(None);
            };
            self.scratch.join.end_stage = idx;
            let StageOp::HashJoinProbe {
                op_index,
                table_id,
                kind,
                ..
            } = &stages[idx]
            else {
                return Err(not_a_join());
            };
            let tid = *table_id as usize;
            match self.scratch.join.end_phase {
                EndPhase::Start => {
                    if self.stage_stopped_by_limit(idx) {
                        self.scratch.join.end_phase = EndPhase::Done;
                        continue;
                    }
                    let spilled = self
                        .join_tables
                        .get(tid)
                        .and_then(|t| t.as_deref())
                        .ok_or_else(missing_table)?
                        .is_spilled();
                    self.scratch.join.end_phase = if spilled {
                        EndPhase::Probe
                    } else if matches!(kind, JoinKind::Right | JoinKind::Full) {
                        EndPhase::Drain
                    } else {
                        EndPhase::Done
                    };
                }
                EndPhase::Done => {
                    // Flush any rows packed from this join stage before releasing its table, so
                    // views into the table's pages are consumed first and no packed rows remain.
                    self.flush_packed_blocking_chunk(prog)?;
                    let mut table = self
                        .join_tables
                        .get_mut(tid)
                        .and_then(Option::take)
                        .ok_or_else(missing_table)?;
                    let (hits, misses) = table.take_probe_counts();
                    self.scratch
                        .state
                        .record_probe(*op_index, hits as usize, misses as usize);
                    self.scratch.state.record_spill(table.spilled_bytes());
                    table.release(&mut self.scratch.mem, &*self.spill)?;
                    self.scratch.join.end_stage = idx + 1;
                    self.scratch.join.end_phase = EndPhase::Start;
                }
                phase @ (EndPhase::Probe | EndPhase::Drain) => {
                    if *budget_left == 0 {
                        self.scratch.wait = PipeStageWait::FinishingPipeline;
                        return Ok(Some(Step::Yield));
                    }
                    // A spilled join reader closes its previous page at the start of the next
                    // `finish_once` call, so any long views in the pack must go on first. The
                    // pages of a table that stayed in memory live until it is released.
                    let spilled = self
                        .join_tables
                        .get(tid)
                        .and_then(|t| t.as_deref())
                        .ok_or_else(missing_table)?
                        .is_spilled();
                    if spilled {
                        self.hand_on_pack(prog)?;
                    }
                    let (probed, rows) = self.finish_once(prog, idx, phase, budget_left)?;
                    if probed == Probed::Done {
                        self.scratch.join.end_phase = if phase == EndPhase::Probe
                            && matches!(kind, JoinKind::Right | JoinKind::Full)
                        {
                            EndPhase::Drain
                        } else {
                            EndPhase::Done
                        };
                    }
                    if rows > 0 {
                        self.scratch.state.record_op(*op_index, 0, rows);
                        if let Some(step) = self.run_chunk_through_stages(
                            prog,
                            Slot::Stage(idx),
                            idx + 1,
                            false,
                            None,
                            sink,
                        )? {
                            return Ok(Some(step));
                        }
                    }
                }
            }
        }
    }

    /// One call of the spilled passes (`Probe`) or of the drain of the stage `idx`, into the
    /// output slot of the stage. Returns what the call left and the rows of the output chunk.
    fn finish_once(
        &mut self,
        prog: &BytecodeProgram,
        idx: usize,
        phase: EndPhase,
        budget_left: &mut usize,
    ) -> Result<(Probed, usize)> {
        let pipe_idx = self.scratch.state.pipeline_idx;
        let StageOp::HashJoinProbe {
            op_index,
            table_id,
            on_filter,
            ..
        } = &prog.pipelines[pipe_idx].stages[idx]
        else {
            return Err(not_a_join());
        };
        let dialect: &dyn Dialect = &*self.dialect;
        let spill: &dyn SpillStore = &*self.spill;
        let params = self.params;
        let table = self
            .join_tables
            .get_mut(*table_id as usize)
            .and_then(|t| t.as_deref_mut())
            .ok_or_else(missing_table)?;
        let s = &mut *self.scratch;
        let out_width = s.stage_schema[pipe_idx][idx + 1].len();
        if s.join.out_extra.len() <= idx {
            s.join.out_extra.resize_with(idx + 1, Vec::new);
        }
        let out = s.pools.chunk(pipe_idx, Slot::Stage(idx));
        out.columns.append(&mut s.join.out_extra[idx]);
        let res = (|| -> Result<Probed> {
            if phase == EndPhase::Probe {
                let mut on = match on_filter {
                    Some(expr) => {
                        let slot = s
                            .filter_scratch
                            .pool
                            .exprs(*op_index, 1)
                            .first_mut()
                            .ok_or_else(not_a_join)?;
                        Some(JoinOn {
                            expr,
                            slot,
                            params: s.param_cache.args(params),
                            dialect,
                            simd: &s.simd,
                            tables: &mut s.param_tables,
                            arena: &mut s.join.key_arena,
                            out: &mut s.join.pass_col,
                        })
                    }
                    None => None,
                };
                table.finish_probe(
                    &s.simd,
                    on.as_mut().map(|f| f as &mut dyn OnFilter),
                    out,
                    &mut s.mem,
                    spill,
                    budget_left,
                )
            } else if table.is_spilled() {
                table.drain_spilled(
                    &s.stage_schema[pipe_idx][idx],
                    out,
                    &mut s.mem,
                    spill,
                    budget_left,
                )
            } else {
                table.drain(
                    &s.stage_schema[pipe_idx][idx],
                    out,
                    &mut s.join.drain,
                    budget_left,
                )
            }
        })();
        let stash = &mut s.join.out_extra[idx];
        stash.extend(out.columns.drain(out_width.min(out.columns.len())..));
        let rows = out.active_len();
        s.join.key_arena.reset();
        Ok((res?, rows))
    }
}
