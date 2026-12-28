//! Tier-agnostic pipeline execution state, adaptive filter ordering, and the table of native stages.
//!
//! Both the vectorized interpreter and the Cranelift native tier operate on this
//! exact state layout so a query run can switch tiers at any step boundary.

use core::ffi::c_void;
use std::sync::Arc;

use sagax_core::{Ledger, OpCounters, Result, RunStats};

use crate::gate::Sampler;
use sagax_data::layout::NativeWalk;
use sagax_data::native::{InputForm, KernelClass, NativeCtx, NativeStage, NativeStageFn};
use sagax_data::{DEFAULT_CHUNK_CAP, SelectionMode};

/// The compiled multi-part filter of the class that ships under its old rule:
/// `fn(helpers, col_ptrs, valids, len, param_words, out_mask) -> i32`, where `valids[c]` is
/// `[bytes pointer, bit offset]` from [`sagax_data::ValidityBitmap::abi`] (row `i` of column `c`
/// is valid when bit `offset + i` is set; a null pointer means every row is valid) and `0` is
/// success.
pub type MultiFilterFn = unsafe extern "C" fn(
    *const c_void,
    *const *const u8,
    *const [usize; 2],
    usize,
    *const u64,
    *mut u8,
) -> i32;

/// The compiled tagged row decode of the class that ships under its old rule:
/// `fn(helpers, raw_ptr, raw_len, out_i64, out_valid) -> i32`, where `0` is success and `1` asks
/// the interpreter to decode the row.
pub type TaggedDecodeFn =
    unsafe extern "C" fn(*const c_void, *const u8, usize, *mut i64, *mut u8) -> i32;

/// The entry point of one native stage, typed by the signature of its class.
#[derive(Clone, Copy, Debug)]
pub enum StageFn {
    /// A stage of the generated classes: `fn(ctx, args) -> status`.
    Stage(NativeStageFn),
    /// The old multi-part filter.
    MultiFilter(MultiFilterFn),
    /// The old tagged row decode.
    TaggedDecode(TaggedDecodeFn),
}

/// One native stage the host loaded: the operator it runs in place of, its class, the input form
/// it was selected for and its entry point.
#[derive(Clone, Copy, Debug)]
pub struct StageEntry {
    /// Pipeline operator the entry runs in place of the interpreter stage.
    pub op_index: u16,
    /// Class of the entry.
    pub class: KernelClass,
    /// Input form the entry was selected for.
    pub form: InputForm,
    /// The entry point.
    pub func: StageFn,
}

/// What a run starts with: the context table native stages are called with, or none. The stages
/// themselves are loaded into the run's [`StageTable`], so one value serves a run before and after
/// a tier switch.
#[derive(Clone, Copy, Default)]
pub struct NativeHooks {
    ctx: Option<NativeCtx>,
}

impl NativeHooks {
    /// No native code: every stage runs in the interpreter.
    pub const fn none() -> Self {
        Self { ctx: None }
    }

    /// Hooks that call native stages with `ctx`, which must outlive every call made with it.
    pub const fn with_context(ctx: NativeCtx) -> Self {
        Self { ctx: Some(ctx) }
    }
}

impl core::fmt::Debug for NativeHooks {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("NativeHooks")
            .field("has_context", &self.ctx.is_some())
            .finish()
    }
}

// SAFETY: the context points at process-global tables that are immutable once built, and entry
// points are plain function pointers.
unsafe impl Send for NativeHooks {}
unsafe impl Sync for NativeHooks {}

/// Bytes the ledger holds for a [`StageTable`], released when the table is dropped or moves to
/// another ledger.
struct Charge {
    ledger: Arc<dyn Ledger>,
    bytes: usize,
}

impl Drop for Charge {
    fn drop(&mut self) {
        self.ledger.release(self.bytes);
    }
}

/// Bytes the ledger is charged for each stage row of a run's table.
pub const STAGE_ROW_BYTES: usize = core::mem::size_of::<StageRow>();

/// One stage of the run's plan: where it runs, the chunk size it needs and its entry point once
/// code is loaded.
#[derive(Clone, Copy, Debug)]
struct StageRow {
    op_index: u16,
    class: KernelClass,
    form: InputForm,
    min_rows: u32,
    width: u16,
    func: Option<StageFn>,
}

/// The stages of a run that have native code, found by operator: filled from the record's
/// [`sagax_data::native::NativePlan`] at a run's start (so the rows a stage needs are known before any code exists) and
/// from the loaded code whenever the kernel generation changes. Both tiers read the same table at
/// every stage call, so a tier switch is a refill and never a copy of run state.
///
/// Invariants: the rows only grow through the ledger, which holds their capacity before the
/// buffer exists and releases it when the table is dropped; a warm refill allocates nothing; a
/// run that holds no code finds no entry, and an entry's function pointer is read only inside a
/// `resume` whose kernel guard is held.
#[derive(Default)]
pub struct StageTable {
    ctx: Option<NativeCtx>,
    rows: Vec<StageRow>,
    /// An interpreted stage call met a chunk of at least the rows its entry needs.
    wide: bool,
    charge: Option<Charge>,
    /// Generation of the kernel the rows and entries were filled from by a single-document call;
    /// 0 once anything else has changed the table.
    filled_for: u64,
}

impl core::fmt::Debug for StageTable {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("StageTable")
            .field("rows", &self.rows.len())
            .field(
                "loaded",
                &self.rows.iter().filter(|r| r.func.is_some()).count(),
            )
            .field("wide", &self.wide)
            .finish()
    }
}

impl StageTable {
    /// Forget the previous run: rows, flag and context. The buffer and its charge stay.
    pub(crate) fn reset(&mut self, hooks: NativeHooks) {
        self.filled_for = 0;
        self.ctx = hooks.ctx;
        self.rows.clear();
        self.wide = false;
    }

    /// Replace the context, keeping the rows.
    pub(crate) fn set_hooks(&mut self, hooks: NativeHooks) {
        self.filled_for = 0;
        self.ctx = hooks.ctx;
    }

    /// Make room for `total` rows: the ledger is charged for the growth before the buffer grows.
    fn reserve_rows(&mut self, ledger: &Arc<dyn Ledger>, total: usize) -> Result<()> {
        if self.rows.capacity() >= total {
            return Ok(());
        }
        let want = total.saturating_mul(STAGE_ROW_BYTES);
        match &mut self.charge {
            Some(c) if Arc::ptr_eq(&c.ledger, ledger) => {
                if want > c.bytes {
                    ledger.try_reserve(want - c.bytes)?;
                    c.bytes = want;
                }
            }
            slot => {
                // Another ledger: the old charge is released as it is dropped.
                *slot = None;
                ledger.try_reserve(want)?;
                *slot = Some(Charge {
                    ledger: Arc::clone(ledger),
                    bytes: want,
                });
            }
        }
        self.rows.reserve_exact(total - self.rows.len());
        Ok(())
    }

    /// Fill the rows from the stages of the record's plan, with no code loaded: a run reads the
    /// chunk size each stage needs from here whether or not its code exists yet.
    pub fn set_plan(&mut self, ledger: &Arc<dyn Ledger>, stages: &[NativeStage]) -> Result<()> {
        self.filled_for = 0;
        self.rows.clear();
        self.wide = false;
        self.reserve_rows(ledger, stages.len())?;
        self.rows.extend(stages.iter().map(|s| StageRow {
            op_index: s.op_index,
            class: s.class,
            form: s.form,
            min_rows: s.min_rows,
            width: s.width,
            func: None,
        }));
        Ok(())
    }

    /// Load the entry points of a kernel and the context they are called with. An entry takes the
    /// row of its operator, class and form; one with no row (a plan not selected yet) gets a row
    /// that needs one row. On an error the table is left with no code.
    pub fn load<I>(&mut self, ledger: &Arc<dyn Ledger>, ctx: NativeCtx, entries: I) -> Result<()>
    where
        I: ExactSizeIterator<Item = StageEntry>,
    {
        self.unload();
        self.filled_for = 0;
        self.ctx = Some(ctx);
        for e in entries {
            if let Some(r) = self
                .rows
                .iter_mut()
                .find(|r| r.op_index == e.op_index && r.class == e.class && r.form == e.form)
            {
                r.func = Some(e.func);
                continue;
            }
            if let Err(err) = self.reserve_rows(ledger, self.rows.len() + 1) {
                self.unload();
                return Err(err);
            }
            self.rows.push(StageRow {
                op_index: e.op_index,
                class: e.class,
                form: e.form,
                min_rows: 1,
                width: 0,
                func: None,
            });
            if let Some(r) = self.rows.last_mut() {
                r.func = Some(e.func);
            }
        }
        Ok(())
    }

    /// Drop every entry point and the context: the run is interpreted again. The rows stay.
    pub fn unload(&mut self) {
        self.filled_for = 0;
        self.ctx = None;
        for r in &mut self.rows {
            r.func = None;
        }
    }

    /// Whether the table holds no rows and no code: a call of a plan with no entry needs no fill.
    #[inline]
    pub fn is_clear(&self) -> bool {
        self.rows.is_empty() && self.ctx.is_none()
    }

    /// The generation the table was last marked as filled from, 0 if it changed since.
    #[inline]
    pub fn filled_for(&self) -> u64 {
        self.filled_for
    }

    /// Record that the table now holds the rows and entries of kernel `generation`.
    #[inline]
    pub fn mark_filled(&mut self, generation: u64) {
        self.filled_for = generation;
    }

    /// The context native stages are called with, once code is loaded.
    #[inline]
    pub fn ctx(&self) -> Option<&NativeCtx> {
        self.ctx.as_ref()
    }

    /// The entry of `class` at `op_index` for `form`, loaded or not asked about the chunk size.
    pub fn find(&self, op_index: u16, class: KernelClass, form: InputForm) -> Option<StageFn> {
        self.rows
            .iter()
            .find(|r| r.op_index == op_index && r.class == class && r.form == form)
            .and_then(|r| r.func)
    }

    /// The entry of `class` at `op_index` for `form` when code is loaded and `rows` is at least
    /// the chunk size its stage needs: the one compare a stage call makes. `None` runs the
    /// interpreter.
    #[inline]
    pub fn callable(
        &self,
        op_index: u16,
        class: KernelClass,
        form: InputForm,
        rows: usize,
    ) -> Option<StageFn> {
        self.rows
            .iter()
            .find(|r| r.op_index == op_index && r.class == class && r.form == form)
            .and_then(|r| r.func.filter(|_| rows >= r.min_rows as usize))
    }

    /// [`Self::callable`] for the class that has one entry per operator whatever its input form
    /// (the old multi-part filter, whose form is the scan's below the decode).
    #[inline]
    pub fn callable_any_form(
        &self,
        op_index: u16,
        class: KernelClass,
        rows: usize,
    ) -> Option<StageFn> {
        self.rows
            .iter()
            .find(|r| r.op_index == op_index && r.class == class)
            .and_then(|r| r.func.filter(|_| rows >= r.min_rows as usize))
    }

    /// The generated walk of the decode at `op_index` for `form`, ready to run a chunk of `rows`
    /// rows: loaded, at least as wide as the stage needs, generated for `width` slots (the slots
    /// of the running scan, or the code would write past its tables), and with the context it is
    /// called with.
    #[inline]
    pub fn walk(
        &self,
        op_index: u16,
        form: InputForm,
        width: usize,
        rows: usize,
    ) -> Option<NativeWalk<'_>> {
        if !self.width_is(op_index, KernelClass::LayoutWalk, form, width) {
            return None;
        }
        match (
            self.callable(op_index, KernelClass::LayoutWalk, form, rows)?,
            self.ctx.as_ref(),
        ) {
            (StageFn::Stage(entry), Some(ctx)) => Some(NativeWalk { ctx, entry }),
            _ => None,
        }
    }

    /// The tagged row decode of the decode at `op_index` for `form`, when it was generated for
    /// `width` fields: the fields of the running scan.
    #[inline]
    pub fn tagged_decode(
        &self,
        op_index: u16,
        form: InputForm,
        width: usize,
    ) -> Option<TaggedDecodeFn> {
        if !self.width_is(op_index, KernelClass::LayoutDecode, form, width) {
            return None;
        }
        match self.find(op_index, KernelClass::LayoutDecode, form)? {
            StageFn::TaggedDecode(f) => Some(f),
            _ => None,
        }
    }

    /// Whether the row of `class` at `op_index` for `form` was selected for `width` columns.
    #[inline]
    fn width_is(&self, op_index: u16, class: KernelClass, form: InputForm, width: usize) -> bool {
        self.rows
            .iter()
            .find(|r| r.op_index == op_index && r.class == class && r.form == form)
            .is_some_and(|r| usize::from(r.width) == width)
    }

    /// Note an interpreted stage call of `class` at `op_index` over `rows` rows: a chunk at least
    /// as wide as the stage's entry needs is what a compile would have sped up, so the run may
    /// ask for one. A plan with no entry costs one compare.
    #[inline]
    pub fn note_interpreted(&mut self, op_index: u16, class: KernelClass, rows: usize) {
        if self.rows.is_empty() || self.wide {
            return;
        }
        if self
            .rows
            .iter()
            .any(|r| r.op_index == op_index && r.class == class && rows >= r.min_rows as usize)
        {
            self.wide = true;
        }
    }

    /// [`Self::note_interpreted`] for an interpreted filter stage, which either filter class may
    /// replace.
    #[inline]
    pub fn note_filter_interpreted(&mut self, op_index: u16, rows: usize) {
        self.note_interpreted(op_index, KernelClass::FilterLoop, rows);
        self.note_interpreted(op_index, KernelClass::MultiFilter, rows);
    }

    /// Whether the run met an interpreted chunk wide enough for an entry of its plan.
    #[inline]
    pub fn wide_seen(&self) -> bool {
        self.wide
    }
}

/// Adaptive runtime parameters tuned from chunk counts and controllable in property tests.
#[derive(Clone, Copy, Debug)]
pub struct ExecutionKnobs {
    /// Maximum rows per vector chunk (default 1,024; clamped to `1..=DEFAULT_CHUNK_CAP` at run
    /// start, the maximum chunk width blocking tables accept).
    pub chunk_cap: usize,
    /// Selectivity fraction below which sparse chunks are compacted before costly operators.
    pub compact_threshold: f64,
    /// Test override of the form choice: at 1.0 or above with `selection_mode` `Indices`, every
    /// filter part writes indices. Below 1.0 it forces nothing; the gate's measured crossovers
    /// choose the form per part and chunk.
    pub bitmap_threshold: f64,
    /// Test override of the form choice: `Bitmap` makes every filter part but the last write bits.
    pub selection_mode: SelectionMode,
}

impl ExecutionKnobs {
    /// Effective chunk row cap, clamped to `1..=DEFAULT_CHUNK_CAP`.
    #[inline]
    pub const fn effective_chunk_cap(&self) -> usize {
        if self.chunk_cap < 1 {
            1
        } else if self.chunk_cap > DEFAULT_CHUNK_CAP {
            DEFAULT_CHUNK_CAP
        } else {
            self.chunk_cap
        }
    }

    #[inline]
    pub(crate) const fn normalized(mut self) -> Self {
        self.chunk_cap = self.effective_chunk_cap();
        self
    }
}

impl Default for ExecutionKnobs {
    fn default() -> Self {
        Self {
            chunk_cap: DEFAULT_CHUNK_CAP,
            compact_threshold: 0.25,
            bitmap_threshold: 0.32,
            selection_mode: SelectionMode::Indices,
        }
    }
}

/// Per-query execution state shared across interpreter and native calls.
#[derive(Debug)]
pub struct PipelineState {
    /// Active pipeline index (`0..program.pipelines.len()`).
    pub pipeline_idx: usize,
    /// Operator execution counters accumulated locally (never written to shared memory per page).
    pub stats: RunStats,
    /// Adaptive predicate evaluation order per `Filter` operator index.
    pub filter_orders: Vec<Vec<usize>>,
    /// Per-predicate drop counts used to reorder non-fallible filter parts.
    pub filter_drops: Vec<Vec<u64>>,
    /// Per-predicate evaluation counts used for selectivity weighting and telemetry.
    pub filter_evals: Vec<Vec<u64>>,
    /// Share of the chunk that entered each filter part (by position) in the previous chunk; the
    /// form of the next chunk's part is chosen from it. Zero until a chunk has run.
    pub filter_shares: Vec<Vec<f64>>,
    /// Most recent observed selectivity (`rows_out / rows_in`) per operator slot.
    pub filter_last_selectivity: Vec<f64>,
    /// Execution tuning knobs.
    pub knobs: ExecutionKnobs,
    /// The native stages of this run (refilled whenever a tier switch occurs at a step).
    pub native: StageTable,
    /// The countdown and random state that pick the interpreted kernel calls to time; kept across
    /// runs so the draw continues, never reset.
    pub sampler: Sampler,
}

impl PipelineState {
    /// Initialize state for `num_ops` operators.
    pub fn new(num_ops: u16, knobs: ExecutionKnobs, native: NativeHooks) -> Self {
        let operators = (0..num_ops)
            .map(|op_index| OpCounters {
                op_index,
                rows_in: 0,
                rows_out: 0,
                probe_hits: 0,
                probe_misses: 0,
            })
            .collect();
        let n = num_ops as usize;
        Self {
            pipeline_idx: 0,
            stats: RunStats {
                operators,
                total_rows_in: 0,
                total_rows_out: 0,
                steps_requested: 0,
                spill_bytes: 0,
                peak_memory_bytes: 0,
                kernel_calls: 0,
                sampled_calls: 0,
                sampled_cycles: 0,
                native_calls: 0,
                fallback_decodes: 0,
                batches_checked: 0,
                max_blocking_chunk_rows: 0,
                filter_stats: Vec::new(),
            },
            filter_orders: vec![Vec::new(); n],
            filter_drops: vec![Vec::new(); n],
            filter_evals: vec![Vec::new(); n],
            filter_shares: vec![Vec::new(); n],
            filter_last_selectivity: vec![1.0; n],
            knobs: knobs.normalized(),
            native: {
                let mut table = StageTable::default();
                table.set_hooks(native);
                table
            },
            sampler: Sampler::new(),
        }
    }

    /// Reset all counters and scratch vectors in place for reuse without heap allocations.
    pub fn reset_for_program(&mut self, num_ops: u16, knobs: ExecutionKnobs, native: NativeHooks) {
        self.native.reset(native);
        self.reset_ops(num_ops, knobs);
    }

    /// As [`Self::reset_for_program`], leaving the stage table as it is: a caller that fills the
    /// table itself for every call (the single-document path) resets the rest of the state here.
    pub fn reset_ops(&mut self, num_ops: u16, knobs: ExecutionKnobs) {
        self.pipeline_idx = 0;
        self.knobs = knobs.normalized();

        let n = num_ops as usize;
        if self.stats.operators.len() > n {
            self.stats.operators.truncate(n);
        }
        for (idx, op) in self.stats.operators.iter_mut().enumerate() {
            op.op_index = idx as u16;
            op.rows_in = 0;
            op.rows_out = 0;
            op.probe_hits = 0;
            op.probe_misses = 0;
        }
        while self.stats.operators.len() < n {
            let op_index = self.stats.operators.len() as u16;
            self.stats.operators.push(OpCounters {
                op_index,
                rows_in: 0,
                rows_out: 0,
                probe_hits: 0,
                probe_misses: 0,
            });
        }

        self.stats.total_rows_in = 0;
        self.stats.total_rows_out = 0;
        self.stats.steps_requested = 0;
        self.stats.spill_bytes = 0;
        self.stats.peak_memory_bytes = 0;
        self.stats.kernel_calls = 0;
        self.stats.sampled_calls = 0;
        self.stats.sampled_cycles = 0;
        self.stats.native_calls = 0;
        self.stats.fallback_decodes = 0;
        self.stats.batches_checked = 0;
        self.stats.max_blocking_chunk_rows = 0;
        self.stats.filter_stats.clear();

        reset_nested_vec(&mut self.filter_orders, n);
        reset_nested_vec(&mut self.filter_drops, n);
        reset_nested_vec(&mut self.filter_evals, n);
        reset_nested_vec(&mut self.filter_shares, n);
        self.filter_last_selectivity.clear();
        self.filter_last_selectivity.resize(n, 1.0);
    }

    /// Record operator input/output row counts.
    #[inline]
    pub fn record_op(&mut self, op_index: u16, rows_in: usize, rows_out: usize) {
        if let Some(c) = self.stats.operators.get_mut(op_index as usize) {
            c.rows_in += rows_in as u64;
            c.rows_out += rows_out as u64;
        }
    }

    /// Record probe hits and misses.
    #[inline]
    pub fn record_probe(&mut self, op_index: u16, hits: usize, misses: usize) {
        if let Some(c) = self.stats.operators.get_mut(op_index as usize) {
            c.probe_hits += hits as u64;
            c.probe_misses += misses as u64;
        }
    }

    /// Accumulate rows decoded via the host `FallbackDecoder`.
    #[inline]
    pub fn record_fallback(&mut self, count: u64) {
        self.stats.fallback_decodes = self.stats.fallback_decodes.saturating_add(count);
    }

    /// Accumulate bytes written to [`sagax_core::SpillStore`].
    #[inline]
    pub fn record_spill(&mut self, bytes: u64) {
        self.stats.spill_bytes = self.stats.spill_bytes.saturating_add(bytes);
    }

    /// Update observed peak reserved bytes against [`sagax_core::Ledger`].
    #[inline]
    pub fn record_peak_memory(&mut self, bytes: u64) {
        if bytes > self.stats.peak_memory_bytes {
            self.stats.peak_memory_bytes = bytes;
        }
    }

    /// Populate `stats.filter_stats` from accumulated per-predicate evaluation/drop counts.
    pub fn finalize_filter_stats(&mut self) {
        self.stats.filter_stats.clear();
        let mut pred_slot = 0u16;
        for (evals, drops) in self.filter_evals.iter().zip(self.filter_drops.iter()) {
            for (&ev, &dr) in evals.iter().zip(drops.iter()) {
                if ev > 0 {
                    self.stats.filter_stats.push((pred_slot, ev, dr));
                }
                pred_slot = pred_slot.saturating_add(1);
            }
        }
    }

    /// Swap the context native stages are called with at a step boundary.
    pub fn set_native_hooks(&mut self, native: NativeHooks) {
        self.native.set_hooks(native);
    }

    /// Count one native stage call.
    #[inline]
    pub fn record_native_call(&mut self) {
        self.stats.native_calls += 1;
    }
}

fn reset_nested_vec<T>(outer: &mut Vec<Vec<T>>, target_len: usize) {
    if outer.len() > target_len {
        outer.truncate(target_len);
    }
    for v in outer.iter_mut() {
        v.clear();
    }
    while outer.len() < target_len {
        outer.push(Vec::new());
    }
}

#[cfg(test)]
mod stage_table_tests {
    use super::*;
    use sagax_core::{CappedLedger, UnlimitedLedger};

    unsafe extern "C" fn convert(_: *mut c_void, _: u32) {}

    unsafe extern "C" fn stage(_: *const NativeCtx, _: *const c_void) -> u32 {
        0
    }

    fn ctx() -> NativeCtx {
        NativeCtx {
            helpers: core::ptr::null(),
            convert_slot: convert,
            primitives: core::ptr::null(),
        }
    }

    fn entry(op_index: u16, class: KernelClass) -> StageEntry {
        StageEntry {
            op_index,
            class,
            form: InputForm::LentBatch,
            func: StageFn::Stage(stage),
        }
    }

    fn plan(min_rows: u32) -> [NativeStage; 1] {
        [NativeStage {
            min_rows,
            ..NativeStage::new(2, KernelClass::FilterLoop)
        }]
    }

    #[test]
    fn a_stage_runs_native_only_when_loaded_and_wide_enough() {
        let ledger: Arc<dyn Ledger> = Arc::new(UnlimitedLedger::new());
        let mut t = StageTable::default();
        t.set_plan(&ledger, &plan(64)).unwrap();
        assert!(
            t.callable(2, KernelClass::FilterLoop, InputForm::LentBatch, 1000)
                .is_none(),
            "no code yet"
        );
        t.load(
            &ledger,
            ctx(),
            [entry(2, KernelClass::FilterLoop)].into_iter(),
        )
        .unwrap();
        assert!(
            t.callable(2, KernelClass::FilterLoop, InputForm::LentBatch, 63)
                .is_none(),
            "below min_rows"
        );
        assert!(
            t.callable(2, KernelClass::FilterLoop, InputForm::LentBatch, 64)
                .is_some()
        );
        assert!(
            t.callable(3, KernelClass::FilterLoop, InputForm::LentBatch, 64)
                .is_none(),
            "other operator"
        );
        t.unload();
        assert!(
            t.callable(2, KernelClass::FilterLoop, InputForm::LentBatch, 64)
                .is_none(),
            "unloaded"
        );
        assert!(t.ctx().is_none());
    }

    #[test]
    fn a_two_entry_kernel_is_found_by_operator_and_form() {
        let ledger: Arc<dyn Ledger> = Arc::new(UnlimitedLedger::new());
        let mut t = StageTable::default();
        let page = InputForm::RowPage(sagax_data::native::FramingKind::Tagged);
        let mut second = entry(5, KernelClass::LayoutWalk);
        second.form = page;
        t.load(
            &ledger,
            ctx(),
            [entry(2, KernelClass::FilterLoop), second].into_iter(),
        )
        .unwrap();
        assert!(
            t.find(2, KernelClass::FilterLoop, InputForm::LentBatch)
                .is_some()
        );
        assert!(
            t.find(2, KernelClass::FilterLoop, page).is_none(),
            "other form"
        );
        assert!(t.find(5, KernelClass::LayoutWalk, page).is_some());
        assert!(
            t.find(5, KernelClass::LayoutWalk, InputForm::LentBatch)
                .is_none()
        );
    }

    #[test]
    fn a_walk_is_found_only_for_its_form_and_the_width_it_was_selected_for() {
        let ledger: Arc<dyn Ledger> = Arc::new(UnlimitedLedger::new());
        let mut t = StageTable::default();
        let page = InputForm::RowPage(sagax_data::native::FramingKind::Tagged);
        let plan = [NativeStage {
            form: page,
            width: 3,
            ..NativeStage::new(5, KernelClass::LayoutWalk)
        }];
        t.set_plan(&ledger, &plan).unwrap();
        let mut walk = entry(5, KernelClass::LayoutWalk);
        walk.form = page;
        t.load(&ledger, ctx(), [walk].into_iter()).unwrap();
        assert!(t.walk(5, page, 3, 1).is_some());
        assert!(t.walk(5, page, 2, 1).is_none(), "another slot count");
        assert!(t.walk(5, page, 4, 1).is_none(), "another slot count");
        assert!(
            t.walk(5, InputForm::LentBatch, 3, 1).is_none(),
            "another form"
        );
        assert!(t.walk(6, page, 3, 1).is_none(), "another key");
        assert!(
            t.callable(5, KernelClass::LayoutWalk, InputForm::LentBatch, 1)
                .is_none(),
            "another form"
        );
    }

    #[test]
    fn a_table_remembers_the_kernel_it_was_filled_from_until_anything_changes_it() {
        let ledger: Arc<dyn Ledger> = Arc::new(UnlimitedLedger::new());
        let mut t = StageTable::default();
        assert!(t.is_clear());
        t.set_plan(&ledger, &plan(1)).unwrap();
        assert!(!t.is_clear());
        t.mark_filled(7);
        assert_eq!(t.filled_for(), 7);
        t.load(
            &ledger,
            ctx(),
            [entry(2, KernelClass::FilterLoop)].into_iter(),
        )
        .unwrap();
        assert_eq!(t.filled_for(), 0, "a load forgets the mark");
        t.mark_filled(7);
        t.unload();
        assert_eq!(t.filled_for(), 0);
        t.mark_filled(7);
        t.set_plan(&ledger, &plan(1)).unwrap();
        assert_eq!(t.filled_for(), 0);
    }

    #[test]
    fn the_switch_is_a_refill_that_charges_once() {
        let ledger: Arc<dyn Ledger> = Arc::new(UnlimitedLedger::new());
        let mut t = StageTable::default();
        t.set_plan(&ledger, &plan(1)).unwrap();
        let held = ledger.used_bytes();
        assert!(held > 0);
        for _ in 0..4 {
            t.load(
                &ledger,
                ctx(),
                [entry(2, KernelClass::FilterLoop)].into_iter(),
            )
            .unwrap();
            t.unload();
        }
        assert_eq!(ledger.used_bytes(), held, "a warm switch charges nothing");
        drop(t);
        assert_eq!(
            ledger.used_bytes(),
            0,
            "the charge is released with the table"
        );
    }

    #[test]
    fn a_refused_charge_leaves_the_run_interpreted() {
        let ledger: Arc<dyn Ledger> = Arc::new(CappedLedger::new(1));
        let mut t = StageTable::default();
        assert!(t.set_plan(&ledger, &plan(1)).is_err());
        assert!(
            t.load(
                &ledger,
                ctx(),
                [entry(2, KernelClass::FilterLoop)].into_iter()
            )
            .is_err()
        );
        assert!(
            t.callable(2, KernelClass::FilterLoop, InputForm::LentBatch, 1000)
                .is_none()
        );
    }

    #[test]
    fn an_interpreted_wide_chunk_is_noted_once_per_run() {
        let ledger: Arc<dyn Ledger> = Arc::new(UnlimitedLedger::new());
        let mut t = StageTable::default();
        t.note_interpreted(2, KernelClass::FilterLoop, 1000);
        assert!(!t.wide_seen(), "a plan with no entry notes nothing");
        t.set_plan(&ledger, &plan(64)).unwrap();
        t.note_interpreted(2, KernelClass::FilterLoop, 63);
        assert!(!t.wide_seen());
        t.note_interpreted(2, KernelClass::FilterLoop, 64);
        assert!(t.wide_seen());
        t.reset(NativeHooks::none());
        assert!(!t.wide_seen());
    }
}
