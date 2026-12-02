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
    /// `fn(helpers: *const c_void, col_ptrs: *const *const u8, len: usize, param_ptrs: *const i64, out_mask: *mut u8) -> i32`.
    pub multi_filter: Option<
        unsafe extern "C" fn(*const c_void, *const *const u8, usize, *const i64, *mut u8) -> i32,
    >,
    /// Pipeline operator index whose predicates match [`NativeHooks::multi_filter`].
    pub multi_filter_op: Option<u16>,
    /// Optional compiled row-layout decode kernel:
    /// `fn(helpers: *const c_void, raw_ptr: *const u8, raw_len: usize, out_i64: *mut i64, out_valid: *mut u8) -> i32`.
    pub layout_decode:
        Option<unsafe extern "C" fn(*const c_void, *const u8, usize, *mut i64, *mut u8) -> i32>,
    /// Optional compiled multi-column key hash kernel:
    /// `fn(helpers: *const c_void, vals_ptr: *const i64, len: usize, out_hashes: *mut u64) -> i32`.
    pub key_hash: Option<unsafe extern "C" fn(*const c_void, *const i64, usize, *mut u64) -> i32>,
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
    /// Selectivity fraction above which bitmap selection mode is preferred.
    pub bitmap_threshold: f64,
    /// Preferred selection mode hint.
    pub selection_mode: SelectionMode,
}

impl Default for ExecutionKnobs {
    fn default() -> Self {
        Self {
            chunk_cap: DEFAULT_CHUNK_CAP,
            compact_threshold: 0.25,
            bitmap_threshold: 0.35,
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
                filter_stats: Vec::new(),
            },
            filter_orders: vec![Vec::new(); num_ops as usize],
            filter_drops: vec![Vec::new(); num_ops as usize],
            knobs,
            native,
        }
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

    /// Swap active native kernel hooks at a step boundary.
    pub fn set_native_hooks(&mut self, native: NativeHooks) {
        self.native = native;
    }
}
