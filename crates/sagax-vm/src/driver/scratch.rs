//! Worker-reusable execution buffers for zero-allocation hot pipeline hits.

use core::fmt;
use std::sync::Arc;

use sagax_core::{
    DataType, FieldId, Ledger, ParamValue, Result, SagaxError, ScalarValue, ScanRange,
};
use sagax_data::kept::RunMemory;
use sagax_data::layout::SlotTable;
use sagax_data::{DataChunk, DecodeScratch};
use sagax_simd::SimdTable;

use super::cursor::{InputCursor, PendingHold};
use super::join::JoinRun;
use super::pools::{ChunkPools, schemas_match};
use super::row_program::{ColPerm, PipeProgram};
use super::{BlockingSinkState, PipeStageWait};
use crate::bytecode::{BytecodeProgram, PipelineCode, PipelineSource};
use crate::interpreter::{FilterScratch, ParamCache, PreparedParamTables};
use crate::state::{ExecutionKnobs, NativeHooks, PipelineState};

/// Idle pooled bytes a worker keeps charged to the ledger between runs, unless the host sets it.
pub const DEFAULT_WORKSPACE_RETAINED_BYTES: usize = 1024 * 1024;

/// Wrapper around `Option<Arc<dyn Ledger>>` implementing `Debug`.
#[derive(Default)]
pub(super) struct LedgerHandle(pub(super) Option<Arc<dyn Ledger>>);

impl fmt::Debug for LedgerHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(if self.0.is_some() {
            "Some(<ledger>)"
        } else {
            "None"
        })
    }
}

/// A reusable `Vec<T>` whose heap capacity is charged to the active [`Ledger`] before growth and
/// released on trim, ledger change, or drop. Zero overhead on runs that never grow it.
#[derive(Debug)]
pub(super) struct LedgerBuf<T> {
    v: Vec<T>,
    charged: usize,
    ledger: LedgerHandle,
}

impl<T> Default for LedgerBuf<T> {
    fn default() -> Self {
        Self {
            v: Vec::new(),
            charged: 0,
            ledger: LedgerHandle(None),
        }
    }
}

impl<T> Drop for LedgerBuf<T> {
    fn drop(&mut self) {
        if self.charged > 0
            && let Some(l) = &self.ledger.0
        {
            l.release(self.charged);
            self.charged = 0;
        }
    }
}

impl<T> LedgerBuf<T> {
    #[inline]
    pub(super) fn as_slice(&self) -> &[T] {
        &self.v
    }

    #[inline]
    pub(super) fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.v
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.v.len()
    }

    #[inline]
    pub(super) fn clear(&mut self) {
        self.v.clear();
    }

    /// Rebind to `ledger`, releasing any old capacity to the previous ledger when it changed.
    pub(super) fn rebind(&mut self, ledger: &Arc<dyn Ledger>) {
        if self
            .ledger
            .0
            .as_ref()
            .is_some_and(|l| std::ptr::addr_eq(Arc::as_ptr(l), Arc::as_ptr(ledger)))
        {
            return;
        }
        self.release_storage();
        self.ledger.0 = Some(Arc::clone(ledger));
    }

    /// Ensure capacity for at least `cap` elements, charging any delta to the bound ledger first.
    #[inline]
    pub(super) fn reserve_total(&mut self, cap: usize) -> Result<()> {
        if cap <= self.v.capacity() {
            return Ok(());
        }
        self.reserve_total_slow(cap)
    }

    #[cold]
    #[inline(never)]
    fn reserve_total_slow(&mut self, cap: usize) -> Result<()> {
        let new_bytes = cap
            .checked_mul(size_of::<T>())
            .ok_or_else(|| SagaxError::Execution("scratch buffer byte size overflow".to_owned()))?;
        let delta = new_bytes.saturating_sub(self.charged);
        if delta > 0
            && let Some(ledger) = &self.ledger.0
        {
            ledger.try_reserve(delta)?;
        }
        if self.v.try_reserve_exact(cap - self.v.len()).is_err() {
            if delta > 0
                && let Some(ledger) = &self.ledger.0
            {
                ledger.release(delta);
            }
            return Err(SagaxError::Execution(
                "scratch buffer allocation failed".to_owned(),
            ));
        }
        if self.ledger.0.is_some() {
            self.charged += delta;
        }
        Ok(())
    }

    /// Push `val`, charging capacity growth to the bound ledger if needed.
    #[inline]
    pub(super) fn push(&mut self, val: T) -> Result<()> {
        if self.v.len() == self.v.capacity() {
            let next = (self.v.capacity().max(8)).saturating_mul(2);
            self.reserve_total(next)?;
        }
        self.v.push(val);
        Ok(())
    }

    /// Resize to `len` filled with `val`, charging capacity growth to the bound ledger first.
    #[inline]
    pub(super) fn resize(&mut self, len: usize, val: T) -> Result<()>
    where
        T: Clone,
    {
        if len > self.v.capacity() {
            self.reserve_total(len)?;
        }
        self.v.resize(len, val);
        Ok(())
    }

    /// Free the backing buffer and release its charged bytes when above `retain`. Returns bytes kept.
    #[inline]
    pub(super) fn trim_to(&mut self, retain: usize) -> usize {
        if self.charged == 0 {
            return 0;
        }
        if self.charged <= retain {
            return self.charged;
        }
        self.release_storage();
        0
    }

    #[cold]
    #[inline(never)]
    fn release_storage(&mut self) {
        self.v = Vec::new();
        if self.charged > 0
            && let Some(l) = &self.ledger.0
        {
            l.release(self.charged);
        }
        self.charged = 0;
    }
}

/// Reusable scratch state carried across queries via `Workspace` to avoid per-hit heap allocations.
///
/// Fields typed by `'p` are run state: `active_sink` and `wait`; the input
/// cursor and the held chunk are run state too, kept here so the run's own size stays small. An idle scratch (typed
/// `'static`, as the workspace keeps it) holds none of them; `clear_run` resets
/// every one and is the only way a scratch becomes idle.
#[derive(Debug)]
pub struct DriverScratch<'p> {
    /// Run-owned pages, charged to the engine ledger and kept across runs.
    pub(super) mem: RunMemory,
    /// The aggregate sink's pages, directories and scratch, charged to the same ledger as `mem`
    /// and kept apart from it because the run's arena is lent out while the sink reads it.
    pub(super) group_mem: RunMemory,
    /// Idle pooled bytes kept at the end of a run; the rest is freed and released to the ledger.
    pub(super) retained_bytes: usize,
    pub(super) chunk: DataChunk,
    pub(super) pools: ChunkPools,
    pub(super) stage_schema: Vec<Vec<Arc<[DataType]>>>,
    pub(super) pack_active: bool,
    /// The pack holds a long view that points into the input the host holds; it is handed on
    /// before the call returns (see `hand_on_pack`).
    pub(super) pack_input_views: bool,
    /// The run wrote a pack, so its pack chunks may hold something: `clear_run` resets them only
    /// then, and a run that never packs does no pack work at all.
    pub(super) pack_used: bool,
    /// Lent-batch binding targets: the row path decodes straight into the source chunk and no
    /// longer uses them.
    pub(super) batch_pred_chunk: DataChunk,
    pub(super) batch_out_chunk: DataChunk,
    pub(super) state: PipelineState,
    pub(super) decode_scratch: DecodeScratch,
    /// Decode programs of each pipeline's row source, rebuilt at the first chunk of every run.
    pub(super) row_programs: Vec<PipeProgram>,
    /// The program of the single-document filter, kept while its program and layouts stay the same.
    pub(super) single_program: PipeProgram,
    /// Where the first stage of a row decode recorded each field of each row.
    pub(super) row_table: SlotTable,
    /// Column order scratch of the staged row decode.
    pub(super) col_perm: ColPerm,
    pub(super) filter_scratch: FilterScratch,
    pub(super) param_tables: PreparedParamTables,
    pub(super) param_cache: ParamCache,
    pub(super) join: JoinRun,
    pub(super) buffers: Vec<Vec<Vec<ScalarValue>>>,
    pub(super) emit_row_buf: Vec<ScalarValue>,
    /// Address and length words of the bytes a held chunk points into, refilled at each stop.
    pub(super) held_ident: Vec<usize>,
    /// Address and length words of every buffer of the open batch, filled when it was opened.
    pub(super) batch_ident: Vec<usize>,
    pub(super) pred_fids: Vec<FieldId>,
    pub(super) out_fids: Vec<FieldId>,
    pub(super) pred_fid_schema: Vec<DataType>,
    pub(super) out_fid_schema: Vec<DataType>,
    pub(super) native_decode_i64: Vec<i64>,
    pub(super) native_decode_valid: Vec<u8>,
    pub(super) proj_moved_from: Vec<bool>,
    pub(super) proj_forward: Vec<bool>,
    pub(super) sort_key_buf: Vec<u8>,
    pub(super) sort_tie_buf: Vec<u8>,
    pub(super) sort_pfx_buf: Vec<u8>,
    pub(super) sort_kvals: Vec<ScalarValue>,
    pub(super) agg_inputs: Vec<Option<ScalarValue>>,
    pub(super) last_program_ptr: usize,
    pub(super) last_single_prog_ptr: usize,
    pub(super) proj_arcs: Vec<Arc<[FieldId]>>,
    pub(super) empty_proj: Arc<[FieldId]>,
    /// Range of the current pipeline's scan, built at its first page request.
    pub(super) scan_range: Arc<ScanRange>,
    pub(super) scan_range_built: bool,
    /// Vector kernels of the current run, copied from the engine in place at `prepare_for_run`.
    pub(super) simd: SimdTable,
    /// Blocking sink state of the current pipeline; empty between runs.
    pub(super) active_sink: Option<BlockingSinkState<'p>>,
    /// What the driver waits on next; `Idle` between runs.
    pub(super) wait: PipeStageWait<'p>,
    /// The page or batch being admitted and the chunk a sink stop left in it.
    pub(super) cursor: Option<InputCursor>,
    /// The emit position a sink stop asks the held chunk to resume at.
    pub(super) pending_hold: Option<PendingHold>,
    /// Reusable candidate row-ID buffer for [`super::Step::NeedAccessMask`] (charged to ledger).
    pub(super) access_ids: LedgerBuf<u64>,
    /// Reusable shifted bitmask words for [`super::ResumeInput::MaskedPage`] chunks (charged).
    pub(super) pre_mask_words: LedgerBuf<u64>,
    /// Per-stage `(seen, emitted)` counters for [`crate::bytecode::StageOp::Limit`] (charged).
    pub(super) limit_counts: LedgerBuf<(usize, usize)>,
    /// Active ledger handle for pooled chunks and charged scratch buffers (checked once per run).
    pub(super) bound_ledger: LedgerHandle,
}

impl DriverScratch<'_> {
    /// Set how many idle pooled bytes this scratch keeps, charged, between runs.
    pub fn set_retained_bytes(&mut self, bytes: usize) {
        self.retained_bytes = bytes;
    }

    /// Bind pooled chunk arenas and charged scratch buffers to `ledger`. On warm runs against the
    /// same ledger this is a single pointer comparison.
    #[inline]
    pub(super) fn bind_ledger(&mut self, ledger: &Arc<dyn Ledger>) -> Result<()> {
        if self
            .bound_ledger
            .0
            .as_ref()
            .is_some_and(|l| std::ptr::addr_eq(Arc::as_ptr(l), Arc::as_ptr(ledger)))
        {
            return Ok(());
        }
        self.bind_ledger_slow(ledger)
    }

    #[cold]
    #[inline(never)]
    fn bind_ledger_slow(&mut self, ledger: &Arc<dyn Ledger>) -> Result<()> {
        self.pools.bind(ledger)?;
        self.access_ids.rebind(ledger);
        self.pre_mask_words.rebind(ledger);
        self.limit_counts.rebind(ledger);
        self.bound_ledger.0 = Some(Arc::clone(ledger));
        Ok(())
    }
}

impl Default for DriverScratch<'_> {
    fn default() -> Self {
        Self {
            mem: RunMemory::default(),
            group_mem: RunMemory::default(),
            retained_bytes: DEFAULT_WORKSPACE_RETAINED_BYTES,
            chunk: DataChunk::empty(),
            pools: ChunkPools::default(),
            stage_schema: Vec::new(),
            pack_active: false,
            pack_input_views: false,
            pack_used: false,
            batch_pred_chunk: DataChunk::empty(),
            batch_out_chunk: DataChunk::empty(),
            state: PipelineState::new(0, ExecutionKnobs::default(), NativeHooks::default()),
            decode_scratch: DecodeScratch::default(),
            row_programs: Vec::new(),
            single_program: PipeProgram::default(),
            row_table: SlotTable::default(),
            col_perm: ColPerm::default(),
            filter_scratch: FilterScratch::default(),
            param_tables: PreparedParamTables::default(),
            param_cache: ParamCache::default(),
            join: JoinRun::default(),
            buffers: Vec::new(),
            emit_row_buf: Vec::new(),
            held_ident: Vec::new(),
            batch_ident: Vec::new(),
            pred_fids: Vec::new(),
            out_fids: Vec::new(),
            pred_fid_schema: Vec::new(),
            out_fid_schema: Vec::new(),
            native_decode_i64: Vec::new(),
            native_decode_valid: Vec::new(),
            proj_moved_from: Vec::new(),
            proj_forward: Vec::new(),
            sort_key_buf: Vec::new(),
            sort_tie_buf: Vec::new(),
            sort_pfx_buf: Vec::new(),
            sort_kvals: Vec::new(),
            agg_inputs: Vec::new(),
            last_program_ptr: 0,
            last_single_prog_ptr: 0,
            proj_arcs: Vec::new(),
            empty_proj: Arc::from([]),
            scan_range: Arc::new(ScanRange::default()),
            scan_range_built: false,
            simd: SimdTable::scalar(),
            active_sink: None,
            wait: PipeStageWait::Idle,
            cursor: None,
            pending_hold: None,
            access_ids: LedgerBuf::default(),
            pre_mask_words: LedgerBuf::default(),
            limit_counts: LedgerBuf::default(),
            bound_ledger: LedgerHandle(None),
        }
    }
}

impl DriverScratch<'static> {
    /// Retype an idle scratch for a run over data of `'p`.
    pub(super) fn for_run<'p>(self: Box<Self>) -> Box<DriverScratch<'p>> {
        debug_assert!(
            self.active_sink.is_none()
                && matches!(self.wait, PipeStageWait::Idle)
                && self.cursor.is_none()
                && self.pending_hold.is_none()
                && self.join.holds.is_empty()
        );
        self
    }
}

impl<'p> DriverScratch<'p> {
    /// Drop every lent column and view the pooled chunks hold (invariant L2): the input they
    /// were bound from is about to be released or replaced by the host.
    pub(super) fn release_lent(&mut self) {
        self.pools.release_lent();
        self.batch_pred_chunk.reset();
        self.batch_out_chunk.reset();
    }

    /// Reset every field typed by `'p`, dropping what a run left in them.
    /// Generated stage calls the last program run made (the single-document path reads it).
    pub fn native_calls(&self) -> u64 {
        self.state.stats.native_calls
    }

    /// The sampler that picks the kernel calls to time; the single-document path draws from it.
    pub fn sampler(&mut self) -> &mut crate::gate::Sampler {
        &mut self.state.sampler
    }

    pub(super) fn clear_run(&mut self) {
        self.release_lent();
        if self.pack_used {
            self.pools.reset_packs();
        }
        let Self {
            mem: _,
            group_mem: _,
            retained_bytes: _,
            chunk: _,
            pools: _,
            stage_schema: _,
            pack_active,
            pack_input_views,
            pack_used,
            batch_pred_chunk: _,
            batch_out_chunk: _,
            state: _,
            decode_scratch: _,
            filter_scratch: _,
            param_tables: _,
            param_cache: _,
            join,
            buffers: _,
            emit_row_buf: _,
            held_ident: _,
            batch_ident: _,
            row_programs: _,
            single_program: _,
            row_table: _,
            col_perm: _,
            pred_fids: _,
            out_fids: _,
            pred_fid_schema: _,
            out_fid_schema: _,
            native_decode_i64: _,
            native_decode_valid: _,
            proj_moved_from: _,
            proj_forward: _,
            sort_key_buf: _,
            sort_tie_buf: _,
            sort_pfx_buf: _,
            sort_kvals: _,
            agg_inputs: _,
            last_program_ptr: _,
            last_single_prog_ptr: _,
            proj_arcs: _,
            empty_proj: _,
            scan_range: _,
            scan_range_built: _,
            simd: _,
            active_sink,
            wait,
            cursor,
            pending_hold,
            access_ids,
            pre_mask_words,
            limit_counts,
            bound_ledger: _,
        } = self;
        *pack_active = false;
        *pack_input_views = false;
        *pack_used = false;
        *active_sink = None;
        *wait = PipeStageWait::Idle;
        *cursor = None;
        *pending_hold = None;
        access_ids.clear();
        pre_mask_words.clear();
        limit_counts.clear();
        join.reset();
    }

    /// End a run: clear its state and retype the box as idle.
    pub(super) fn into_idle(mut self: Box<Self>) -> Box<DriverScratch<'static>> {
        self.clear_run();
        self.mem.end_run(self.retained_bytes);
        let rem = self
            .retained_bytes
            .saturating_sub(self.mem.pool().idle_bytes());
        self.group_mem.end_run(rem);
        let rem = rem.saturating_sub(self.group_mem.pool().idle_bytes());
        self.pools.end_run(rem);
        let rem = rem.saturating_sub(self.access_ids.trim_to(rem));
        let rem = rem.saturating_sub(self.pre_mask_words.trim_to(rem));
        let _ = self.limit_counts.trim_to(rem);
        // SAFETY: only the lifetime parameter changes, so the layout is identical; every field typed
        // by `'p` was just cleared, so nothing in the box refers to data of `'p`. The exhaustive destructure
        // in `clear_run` is what keeps the list of run fields complete.
        unsafe { Box::from_raw(Box::into_raw(self).cast()) }
    }

    /// Reset and validate parameters/buffers for executing `program` in place without freeing buffers.
    pub(super) fn prepare_for_run(
        &mut self,
        program: &BytecodeProgram,
        params: &[ParamValue<'_>],
        knobs: ExecutionKnobs,
        native: NativeHooks,
        simd: SimdTable,
    ) -> Result<()> {
        knobs.validate()?;
        if params.len() != program.param_types.len() {
            return Err(SagaxError::ParamMismatch {
                slot: 0,
                reason: format!(
                    "expected {} parameters, got {}",
                    program.param_types.len(),
                    params.len()
                ),
            });
        }
        for (i, (p, expected)) in params.iter().zip(program.param_types.iter()).enumerate() {
            if !p.matches_type(expected) {
                return Err(SagaxError::ParamMismatch {
                    slot: i as u16,
                    reason: format!("expected {expected:?}"),
                });
            }
        }
        self.param_cache.reset(params.len());
        self.simd = simd;
        self.clear_run();

        self.state.reset_for_program(program.num_ops, knobs, native);
        self.param_tables.clear();
        self.filter_scratch.clear();
        self.scan_range_built = false;
        // A program decodes with the layouts of this run and the columns of this program's scans:
        // each pipeline builds its own again at its first chunk (no allocation once warm).
        if self.row_programs.len() < program.pipelines.len() {
            self.row_programs
                .resize_with(program.pipelines.len(), PipeProgram::default);
        }
        self.row_programs
            .iter_mut()
            .for_each(PipeProgram::invalidate);
        self.emit_row_buf.clear();
        self.sort_key_buf.clear();
        self.sort_tie_buf.clear();
        self.sort_pfx_buf.clear();
        self.sort_kvals.clear();
        self.agg_inputs.clear();

        let nbuf = program.num_buffers as usize;
        if self.buffers.len() > nbuf {
            self.buffers.truncate(nbuf);
        }
        for b in &mut self.buffers {
            b.clear();
        }
        while self.buffers.len() < nbuf {
            self.buffers.push(Vec::new());
        }

        self.last_single_prog_ptr = 0;
        let prog_ptr = (program as *const BytecodeProgram) as usize;
        // The address alone is not an identity (a freed program's slot can be reused), so a
        // matching address is confirmed against the schemas and projections the pools hold.
        if self.last_program_ptr != prog_ptr || !self.matches_program(program) {
            self.last_program_ptr = prog_ptr;
            (self.pools, self.stage_schema) = ChunkPools::for_program(program);
            if let Some(ledger) = &self.bound_ledger.0 {
                self.pools.bind(ledger)?;
            }
            self.filter_scratch.pool.size_for(program);
            self.proj_arcs.clear();
            for pipe in &program.pipelines {
                let arc = if pipe_fields(pipe).is_empty() {
                    Arc::clone(&self.empty_proj)
                } else {
                    Arc::from(pipe_fields(pipe))
                };
                self.proj_arcs.push(arc);
            }
        }
        Ok(())
    }

    fn matches_program(&self, program: &BytecodeProgram) -> bool {
        schemas_match(program, &self.stage_schema)
            && self.proj_arcs.len() == program.pipelines.len()
            && self
                .proj_arcs
                .iter()
                .zip(&program.pipelines)
                .all(|(arc, pipe)| **arc == *pipe_fields(pipe))
    }
}

/// The fields a pipeline's source reads from storage (empty for sources that read none).
fn pipe_fields(pipe: &PipelineCode) -> &[FieldId] {
    match &pipe.source {
        PipelineSource::Scan { projection, .. } | PipelineSource::KeyLookup { projection, .. } => {
            projection
        }
        PipelineSource::IndexScan { key_fields, .. } => key_fields,
        PipelineSource::BlockingBuffer { .. }
        | PipelineSource::HostSource { .. }
        | PipelineSource::KeptInput { .. } => &[],
    }
}

#[cfg(test)]
mod tests {
    use sagax_plan::UnnestMode;

    use super::*;
    use crate::bytecode::StageOp;
    use crate::driver::cursor::InputId;
    use crate::driver::join::{HoldState, JoinHold};
    use crate::driver::pools::Slot;
    use crate::driver::pools::tests::program;

    #[test]
    fn same_address_program_with_another_schema_is_not_matched() {
        let knobs = ExecutionKnobs::default();
        let mut scratch = DriverScratch::default();
        let mut prog = program(UnnestMode::List);
        scratch
            .prepare_for_run(
                &prog,
                &[],
                knobs,
                NativeHooks::default(),
                SimdTable::scalar(),
            )
            .unwrap();
        assert!(scratch.matches_program(&prog));
        // Same slot, same column counts, but the exploded column now keeps its list type.
        prog.pipelines[0].stages[0] = StageOp::Unnest {
            op_index: 0,
            col_idx: 1,
            mode: UnnestMode::JsonLeaves,
        };
        assert!(!scratch.matches_program(&prog));
        scratch
            .prepare_for_run(
                &prog,
                &[],
                knobs,
                NativeHooks::default(),
                SimdTable::scalar(),
            )
            .unwrap();
        assert!(scratch.matches_program(&prog));
    }

    #[test]
    fn an_idle_scratch_holds_no_run_state() {
        let mut scratch: Box<DriverScratch<'_>> = Box::default();
        scratch.active_sink = Some(BlockingSinkState::TopK(
            crate::blocking::BoundedTopK::new(1, 0),
            Vec::new(),
        ));
        scratch.wait = PipeStageWait::WaitingPage;
        scratch.cursor = Some(InputCursor {
            id: InputId::Page {
                page_id: 1,
                entries: 0,
                len: 0,
                mask: None,
            },
            end: 0,
            next_row: 0,
            held: None,
        });
        scratch.pending_hold = Some(PendingHold {
            slot: Slot::Source,
            emit_pos: 0,
            stage: None,
        });
        scratch.join.holds.push(JoinHold {
            stage: 0,
            input_bound: false,
            state: HoldState::Probe {
                slot: Slot::Source,
                cursor: crate::blocking::ProbeCursor::default(),
            },
        });
        let idle = scratch.into_idle();
        assert!(idle.active_sink.is_none());
        assert!(matches!(idle.wait, PipeStageWait::Idle));
        assert!(idle.cursor.is_none());
        assert!(idle.pending_hold.is_none());
        assert!(idle.join.holds.is_empty());
    }
}
