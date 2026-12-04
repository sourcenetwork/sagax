//! Tier-agnostic pipeline execution state, adaptive filter ordering, and native kernel hooks.
//!
//! Both the vectorized interpreter and the Cranelift native tier operate on this
//! exact state layout so a query run can switch tiers at any step boundary.

use core::ffi::c_void;

use sagax_core::{OpCounters, RunStats};
use sagax_data::{DEFAULT_CHUNK_CAP, SelectionMode};

/// Optional native kernel entrypoints attached to a running pipeline stage.
///
/// Each function pointer returns `0` on success, `1` to fall back to the
/// interpreter (for example on a layout guard miss), or negative on error.
#[derive(Clone, Copy, Debug, Default)]
pub struct NativeHooks {
    /// Opaque helper-table pointer passed as first argument to every native kernel.
    pub helpers_ptr: *const c_void,
    /// Optional compiled multi-part filter kernel:
    /// `fn(helpers: *const c_void, col_ptrs: *const *const u8, valids: *const [usize; 2], len: usize, param_words: *const u64, out_mask: *mut u8) -> i32`.
    /// `valids[c]` is `[bytes pointer, bit offset]` from [`sagax_data::ValidityBitmap::abi`]: row `i`
    /// of column `c` is valid when bit `offset + i` of the bytes is set; a null pointer means every
    /// row is valid. The bytes cover `offset + len` bits.
    #[allow(clippy::type_complexity)]
    pub multi_filter: Option<
        unsafe extern "C" fn(
            *const c_void,
            *const *const u8,
            *const [usize; 2],
            usize,
            *const u64,
            *mut u8,
        ) -> i32,
    >,
    /// Pipeline operator index whose predicates match [`NativeHooks::multi_filter`].
    pub multi_filter_op: Option<u16>,
    /// Optional compiled row-layout decode kernel:
    /// `fn(helpers: *const c_void, raw_ptr: *const u8, raw_len: usize, out_i64: *mut i64, out_valid: *mut u8) -> i32`.
    pub layout_decode:
        Option<unsafe extern "C" fn(*const c_void, *const u8, usize, *mut i64, *mut u8) -> i32>,
    /// Optional compiled multi-column key hash kernel:
    /// `fn(helpers: *const c_void, col_ptrs: *const *const u8, valid_ptrs: *const *const u64, len: usize, out_hashes: *mut u64) -> i32`.
    // vertexia: join and group tables hash with rapidhash on insert and probe, so this kernel's
    // hashes are not consumed; a native probe-side batch hash would let both sides use it.
    #[allow(clippy::type_complexity)]
    pub key_hash: Option<
        unsafe extern "C" fn(
            *const c_void,
            *const *const u8,
            *const *const u64,
            usize,
            *mut u64,
        ) -> i32,
    >,
}

// SAFETY: Function pointers and immutable HelperTable pointer are process-global and `Send + Sync`.
unsafe impl Send for NativeHooks {}
unsafe impl Sync for NativeHooks {}

/// Adaptive runtime parameters tuned from chunk counts and controllable in property tests.
#[derive(Clone, Copy, Debug)]
pub struct ExecutionKnobs {
    /// Maximum rows per vector chunk (default 1,024).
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
    /// Currently attached native kernel hooks (updated whenever a tier switch occurs at a step).
    pub native: NativeHooks,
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
                elapsed_cycles: 0,
                fallback_decodes: 0,
                batches_checked: 0,
                filter_stats: Vec::new(),
            },
            filter_orders: vec![Vec::new(); n],
            filter_drops: vec![Vec::new(); n],
            filter_evals: vec![Vec::new(); n],
            filter_shares: vec![Vec::new(); n],
            filter_last_selectivity: vec![1.0; n],
            knobs,
            native,
        }
    }

    /// Reset all counters and scratch vectors in place for reuse without heap allocations.
    pub fn reset_for_program(&mut self, num_ops: u16, knobs: ExecutionKnobs, native: NativeHooks) {
        self.pipeline_idx = 0;
        self.knobs = knobs;
        self.native = native;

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
        self.stats.elapsed_cycles = 0;
        self.stats.fallback_decodes = 0;
        self.stats.batches_checked = 0;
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

    /// Swap active native kernel hooks at a step boundary.
    pub fn set_native_hooks(&mut self, native: NativeHooks) {
        self.native = native;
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
