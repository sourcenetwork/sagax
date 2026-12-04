//! The aggregate sink on the group table: ingest of every chunk and the budgeted finalize.
//!
//! A chunk is fed with no row-wise conversion. Each group key, aggregate input and aggregate
//! filter is a column of the chunk the sink is given: a plain column read stays where it is, and
//! an expression is evaluated once into the run's arena and appended to the chunk's columns for
//! the call (removed again before the call returns). The group table then takes the columns by
//! index, so no `ScalarValue` is built and no key or input is copied except into the table's own
//! pages. A filter becomes a list of rows per aggregate, refilled in place for each chunk.
//!
//! The table's pages are charged to the sink's own run memory (`group_mem`), apart from the run
//! memory whose arena is lent to the expressions for the call, so a page can be taken while a
//! computed long string is still being read.
//!
//! Finalize emits the groups in arrival order a chunk at a time, one work unit per group, and
//! hands them to the pipeline's buffer as owned rows.

use std::sync::atomic::{AtomicU64, Ordering};

use sagax_core::{
    AggregateKind, DataType, Dialect, ParamValue, Result, SagaxError, SpillHandle, SpillStore,
};
use sagax_data::kept::{ChargedVec, RunMemory};
use sagax_data::{
    ChunkArena, ColumnData, ColumnVector, DEFAULT_CHUNK_CAP, DataChunk, SelectionVector,
};
use sagax_simd::SimdTable;

use super::sinks::{chunk_to_rows, plain_column};
use super::{BlockingSinkState, DriverCore};
use crate::bytecode::{BytecodeAgg, ExprCode, PipelineSink};
use crate::group_table::{AggOp, AggSpec, Finalize, GroupCx, SpillTable, SumInput};
use crate::interpreter::{
    ExprScratch, ParamCache, PreparedParamTables, eval_expr_into, placeholder,
};

/// Aggregates one step takes: a spilled row keeps one filter bit per aggregate in a word.
const MAX_AGGS: usize = 63;

/// The least a group table is given, whatever the soft budget says.
// vertexia: a table of pages cannot work in less than a few of them, so a smaller soft budget is
// raised to this and the table may hold up to this much; pages sized from the data would lower it.
const GROUP_FLOOR: usize = 4 << 20;

/// The smallest ledger limit the group table is built for.
// vertexia: a table of pages and chunk-sized scratch needs a few MiB; under a smaller ledger the
// aggregate runs on the row-wise sink, which works in a few KiB. Pages and scratch sized from the
// ledger would let the table take that case too.
const MIN_LEDGER: usize = 8 << 20;

/// Whether `ledger` is large enough (or unbounded) for the group table.
pub(super) fn roomy_ledger(ledger: &dyn sagax_core::Ledger) -> bool {
    ledger.limit_bytes().is_none_or(|l| l >= MIN_LEDGER)
}

fn bad(what: &str) -> SagaxError {
    SagaxError::Execution(format!("the aggregate was given {what}"))
}

/// Where the column of an expression lives in the chunk handed to the table.
#[derive(Clone, Copy, Debug)]
struct ColSrc {
    /// Index of the column in the chunk the table reads.
    col: usize,
    /// Whether the expression is evaluated and appended (else the column is the chunk's own).
    eval: bool,
    /// The expression's scratch in the run's pool of this sink.
    slot: usize,
}

/// The input and the filter of one aggregate.
#[derive(Clone, Copy, Debug)]
struct AggSrc {
    input: Option<ColSrc>,
    filter: Option<ColSrc>,
}

/// A spill store that counts the bytes written through it, so the run reports what it spilled.
struct Counted<'a> {
    inner: &'a dyn SpillStore,
    written: &'a AtomicU64,
}

impl SpillStore for Counted<'_> {
    fn create_spill(&self) -> Result<SpillHandle> {
        self.inner.create_spill()
    }

    fn write_spill(&self, handle: SpillHandle, bytes: &[u8]) -> Result<()> {
        self.inner.write_spill(handle, bytes)?;
        self.written
            .fetch_add(bytes.len() as u64, Ordering::Relaxed);
        Ok(())
    }

    fn read_spill(&self, handle: SpillHandle, offset: u64, max_len: usize) -> Result<Vec<u8>> {
        self.inner.read_spill(handle, offset, max_len)
    }

    fn read_spill_into(&self, handle: SpillHandle, offset: u64, out: &mut [u8]) -> Result<usize> {
        self.inner.read_spill_into(handle, offset, out)
    }

    fn drop_spill(&self, handle: SpillHandle) {
        self.inner.drop_spill(handle);
    }
}

/// The aggregate sink's state: the group table and what feeds it.
pub(crate) struct GroupSink {
    table: SpillTable,
    key_srcs: Box<[ColSrc]>,
    agg_srcs: Box<[AggSrc]>,
    /// Columns of the chunk the sink is given, before any evaluated column is appended.
    n_in: usize,
    /// For each aggregate, the rows its filter lets through, refilled for each chunk.
    filters: Box<[ChargedVec<u16>]>,
    /// The groups of one output chunk.
    out: DataChunk,
    /// Bytes written to the spill store.
    spilled: AtomicU64,
}

/// The aggregate function and how its Sum reads its input, from the planned type of the input.
fn agg_op(kind: AggregateKind, ty: &DataType) -> AggOp {
    match kind {
        AggregateKind::Count => AggOp::Count,
        AggregateKind::CountDistinct => AggOp::CountDistinct,
        AggregateKind::Sum => AggOp::Sum(match ty {
            DataType::Float64 => SumInput::Float,
            DataType::Int64 | DataType::Null => SumInput::Int,
            _ => SumInput::Mixed,
        }),
        AggregateKind::Avg => AggOp::Avg,
        AggregateKind::Min => AggOp::Min,
        AggregateKind::Max => AggOp::Max,
    }
}

/// Place `expr`: its own column when it is a plain column read, else a column appended after the
/// chunk's own (its type is added to `types`).
fn place(expr: &ExprCode, types: &mut Vec<DataType>, slot: usize) -> ColSrc {
    match plain_column(expr) {
        Some(col) => ColSrc {
            col,
            eval: false,
            slot,
        },
        None => {
            types.push(expr.result_type.clone());
            ColSrc {
                col: types.len() - 1,
                eval: true,
                slot,
            }
        }
    }
}

impl GroupSink {
    /// A sink grouping by `group_by` and computing `aggs` over chunks of the schema `input`. The
    /// table holds about `budget` bytes in memory (at least [`GROUP_FLOOR`]) and everything is
    /// charged through `mem`.
    pub(super) fn new(
        group_by: &[ExprCode],
        aggs: &[BytecodeAgg],
        input: &[DataType],
        budget: usize,
        dialect: &dyn Dialect,
        mem: &mut RunMemory,
    ) -> Result<Self> {
        if aggs.len() > MAX_AGGS {
            return Err(SagaxError::Execution(
                "An aggregate step takes at most 63 aggregate functions.".to_owned(),
            ));
        }
        let mut types = input.to_vec();
        let key_srcs: Vec<ColSrc> = group_by
            .iter()
            .enumerate()
            .map(|(i, e)| place(e, &mut types, i))
            .collect();
        let mut agg_srcs = Vec::with_capacity(aggs.len());
        let mut specs = Vec::with_capacity(aggs.len());
        let g = group_by.len();
        for (j, a) in aggs.iter().enumerate() {
            let src = AggSrc {
                input: a.expr.as_ref().map(|e| place(e, &mut types, g + 2 * j)),
                filter: a
                    .filter
                    .as_ref()
                    .map(|e| place(e, &mut types, g + 2 * j + 1)),
            };
            let ty = a
                .expr
                .as_ref()
                .map_or(DataType::Int64, |e| e.result_type.clone());
            specs.push(AggSpec {
                op: agg_op(a.kind, &ty),
                col: src.input.map(|s| s.col),
                ty,
            });
            agg_srcs.push(src);
        }
        let key_types: Vec<DataType> = group_by.iter().map(|e| e.result_type.clone()).collect();
        let key_cols: Vec<usize> = key_srcs.iter().map(|s| s.col).collect();
        let table = SpillTable::new(
            &key_types,
            &key_cols,
            &specs,
            &types,
            0,
            budget.max(GROUP_FLOOR),
            dialect,
            mem,
        )?;
        let mut filters = Vec::with_capacity(aggs.len());
        for _ in aggs {
            let mut rows = ChargedVec::default();
            mem.reserve_vec(&mut rows, DEFAULT_CHUNK_CAP)?;
            filters.push(rows);
        }
        Ok(Self {
            table,
            key_srcs: key_srcs.into(),
            agg_srcs: agg_srcs.into(),
            n_in: input.len(),
            filters: filters.into(),
            out: DataChunk::empty(),
            spilled: AtomicU64::new(0),
        })
    }
}

/// What a feed call reads besides the sink.
struct Feed<'a> {
    params: &'a [ParamValue<'a>],
    cache: &'a ParamCache,
    tables: &'a mut PreparedParamTables,
    dialect: &'a dyn Dialect,
    simd: &'a SimdTable,
    /// The run's lent arena, for the long strings of evaluated columns.
    arena: &'a mut ChunkArena,
    mem: &'a mut RunMemory,
    spill: &'a dyn SpillStore,
    /// The pooled scratch of the sink's expressions, indexed by [`ColSrc::slot`].
    slots: &'a mut [ExprScratch],
}

/// Evaluate `expr` into the chunk's next column when `src` says it is not a plain column.
fn materialize(
    expr: &ExprCode,
    src: ColSrc,
    chunk: &mut DataChunk,
    env: &mut Feed<'_>,
) -> Result<()> {
    if !src.eval {
        return Ok(());
    }
    if chunk.columns.len() != src.col {
        return Err(bad("a chunk of another width than its plan"));
    }
    let slot = env
        .slots
        .get_mut(src.slot)
        .ok_or_else(|| bad("an expression the sink has no scratch for"))?;
    // The pooled result column is the output, so a warm chunk builds no column.
    let mut col = core::mem::replace(&mut slot.result, placeholder());
    let res = eval_expr_into(
        expr,
        chunk,
        env.cache.args(env.params),
        env.dialect,
        env.simd,
        slot,
        env.tables,
        env.arena,
        false,
        &mut col,
    );
    match res {
        Ok(()) => chunk.columns.push(col),
        Err(e) => {
            slot.result = col;
            return Err(e);
        }
    }
    Ok(())
}

/// The selected rows whose filter value is true, in order, into `out`.
fn fill_filter(col: &ColumnVector, sel: &SelectionVector, out: &mut ChargedVec<u16>) -> Result<()> {
    let ColumnData::Bool(bits) = &col.data else {
        return Err(bad("an aggregate filter that is not a Bool column"));
    };
    out.clear();
    for p in 0..sel.len() {
        let row = usize::from(sel.get(p));
        if col.validity.is_valid(row) && bits.get(row).is_some_and(|&b| b != 0) {
            out.push(u16::try_from(row).map_err(|_| bad("a row beyond a chunk"))?)
                .map_err(|_| bad("more rows than a chunk"))?;
        }
    }
    Ok(())
}

impl GroupSink {
    fn feed(
        &mut self,
        chunk: &mut DataChunk,
        group_by: &[ExprCode],
        aggs: &[BytecodeAgg],
        env: &mut Feed<'_>,
    ) -> Result<()> {
        if chunk.columns.len() != self.n_in {
            return Err(bad("a chunk of another width than its plan"));
        }
        let res = self.feed_in(chunk, group_by, aggs, env);
        // Hand each evaluated column back to its pooled scratch, then drop the placeholders.
        let srcs = self.key_srcs.iter().copied().chain(
            self.agg_srcs
                .iter()
                .flat_map(|a| a.input.into_iter().chain(a.filter)),
        );
        for src in srcs.filter(|s| s.eval) {
            if let (Some(col), Some(slot)) =
                (chunk.columns.get_mut(src.col), env.slots.get_mut(src.slot))
            {
                core::mem::swap(col, &mut slot.result);
            }
        }
        chunk.columns.truncate(self.n_in);
        res
    }

    fn feed_in(
        &mut self,
        chunk: &mut DataChunk,
        group_by: &[ExprCode],
        aggs: &[BytecodeAgg],
        env: &mut Feed<'_>,
    ) -> Result<()> {
        let Self {
            table,
            key_srcs,
            agg_srcs,
            filters,
            spilled,
            ..
        } = self;
        for (e, s) in group_by.iter().zip(key_srcs.iter()) {
            materialize(e, *s, chunk, env)?;
        }
        for ((a, s), rows) in aggs.iter().zip(agg_srcs.iter()).zip(filters.iter_mut()) {
            if let (Some(e), Some(src)) = (&a.expr, s.input) {
                materialize(e, src, chunk, env)?;
            }
            if let (Some(e), Some(src)) = (&a.filter, s.filter) {
                materialize(e, src, chunk, env)?;
                let col = chunk
                    .columns
                    .get(src.col)
                    .ok_or_else(|| bad("a filter column that the chunk does not have"))?;
                fill_filter(col, &chunk.selection, rows)?;
            }
        }
        let mut lists: [Option<&[u16]>; MAX_AGGS] = [None; MAX_AGGS];
        for ((slot, rows), s) in lists.iter_mut().zip(filters.iter()).zip(agg_srcs.iter()) {
            if s.filter.is_some() {
                *slot = Some(rows.as_slice());
            }
        }
        let lists = lists
            .get(..aggs.len())
            .ok_or_else(|| bad("more aggregates than a step takes"))?;
        let counted = Counted {
            inner: env.spill,
            written: spilled,
        };
        let mut cx = GroupCx {
            simd: env.simd,
            dialect: env.dialect,
            mem: &mut *env.mem,
            spill: &counted,
        };
        // SAFETY: every key and input column is the chunk's own, which the caller holds, or was
        // evaluated into `env.arena`, which stays lent until this call returns, so every long view
        // points at live memory. A String column holds UTF-8 by its type's contract, and the key
        // columns are of the types the table was made for.
        unsafe { table.update(chunk, lists, &mut cx) }
    }
}

impl DriverCore<'_> {
    /// Feed `chunk` to the aggregate sink on the group table. Expressions are evaluated into the
    /// run's arena, lent for the call and handed back afterwards; the table's pages come from the
    /// sink's own memory.
    pub(super) fn feed_group_sink(
        &mut self,
        chunk: &mut DataChunk,
        pipe_sink: &PipelineSink,
    ) -> Result<()> {
        let PipelineSink::Aggregate { group_by, aggs, .. } = pipe_sink else {
            return Err(bad("a step that is not an aggregate"));
        };
        let dialect: &dyn Dialect = &*self.dialect;
        let spill: &dyn SpillStore = &*self.spill;
        let params = self.params;
        let scratch = &mut *self.scratch;
        let pipe_idx = scratch.state.pipeline_idx;
        // The table reads rows by position: it sees indices, never bits.
        chunk.selection.ensure_indices();
        let Some(BlockingSinkState::Group(mut sink)) = scratch.active_sink.take() else {
            return Err(SagaxError::Execution("missing Aggregate state".to_owned()));
        };
        let mut arena = scratch.mem.lend_arena()?;
        let res = sink.feed(
            chunk,
            group_by,
            aggs,
            &mut Feed {
                params,
                cache: &scratch.param_cache,
                tables: &mut scratch.param_tables,
                dialect,
                simd: &scratch.simd,
                arena: &mut arena,
                mem: &mut scratch.group_mem,
                spill,
                slots: scratch
                    .filter_scratch
                    .pool
                    .sink_exprs(pipe_idx, group_by.len() + 2 * aggs.len()),
            },
        );
        let back = scratch.mem.reclaim_arena(arena);
        scratch.active_sink = Some(BlockingSinkState::Group(sink));
        res.and(back)
    }

    /// Emit the groups of `sink` into buffer `buf_id` until `budget_left` is spent. Returns the
    /// sink when groups remain, and `None` once every group was emitted and the table given back.
    pub(super) fn finalize_group(
        &mut self,
        buf_id: u16,
        mut sink: Box<GroupSink>,
        budget_left: &mut usize,
    ) -> Result<Option<Box<GroupSink>>> {
        let dialect: &dyn Dialect = &*self.dialect;
        let spill: &dyn SpillStore = &*self.spill;
        let scratch = &mut *self.scratch;
        let start = (*budget_left).max(1);
        let mut budget = start;
        let mut done = false;
        {
            let GroupSink {
                table,
                out,
                spilled,
                ..
            } = &mut *sink;
            let counted = Counted {
                inner: spill,
                written: spilled,
            };
            loop {
                let mut cx = GroupCx {
                    simd: &scratch.simd,
                    dialect,
                    mem: &mut scratch.group_mem,
                    spill: &counted,
                };
                match table.finalize_next(out, &mut budget, &mut cx)? {
                    Finalize::Rows => scratch
                        .buffers
                        .get_mut(usize::from(buf_id))
                        .ok_or_else(|| bad("an output buffer that the program does not have"))?
                        .extend(chunk_to_rows(out)),
                    Finalize::Yield => break,
                    Finalize::Done => {
                        done = true;
                        break;
                    }
                }
            }
        }
        *budget_left = budget_left.saturating_sub(start - budget);
        if !done {
            return Ok(Some(sink));
        }
        let GroupSink {
            table,
            filters,
            spilled,
            ..
        } = *sink;
        let counted = Counted {
            inner: spill,
            written: &spilled,
        };
        table.release(&mut scratch.group_mem, &counted)?;
        for rows in filters.into_vec() {
            scratch.group_mem.release_vec(rows)?;
        }
        scratch.state.record_spill(spilled.load(Ordering::Relaxed));
        Ok(None)
    }
}
