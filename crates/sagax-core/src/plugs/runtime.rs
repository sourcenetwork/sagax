//! Runtime host plugs: Ledger, JobNotifier, Lock-free chunked SpillStore, KeyBounds, and Counters.

use core::borrow::Borrow;
use core::ptr;
use core::sync::atomic::{AtomicPtr, AtomicUsize, Ordering as AtomicOrdering};
use std::sync::Arc;

use kovan::AtomOption;

use crate::error::{Result, SagaxError};
use crate::types::{IndexId, ParamValue, ScalarValue};

/// Memory accounting ledger plug. Every byte held by `sagax` is charged before allocation.
pub trait Ledger: Send + Sync {
    /// Try to reserve `bytes` from the ledger.
    fn try_reserve(&self, bytes: usize) -> Result<()>;

    /// Release `bytes` previously reserved from the ledger.
    fn release(&self, bytes: usize);

    /// Current reserved byte count.
    fn used_bytes(&self) -> usize;

    /// Optional hard limit in bytes (`None` if unbounded).
    fn limit_bytes(&self) -> Option<usize> {
        None
    }
}

/// RAII memory reservation tied to a [`Ledger`] reference or shared arc.
pub struct MemoryGrant<L>
where
    L: Borrow<dyn Ledger>,
{
    ledger: L,
    bytes: usize,
}

impl<L> MemoryGrant<L>
where
    L: Borrow<dyn Ledger>,
{
    /// Try to reserve `bytes` from `ledger`, returning an RAII grant that releases on drop.
    pub fn try_new(ledger: L, bytes: usize) -> Result<Self> {
        ledger.borrow().try_reserve(bytes)?;
        Ok(Self { ledger, bytes })
    }

    /// Number of bytes covered by this grant.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Grow this reservation by `additional` bytes atomically.
    pub fn try_grow(&mut self, additional: usize) -> Result<()> {
        self.ledger.borrow().try_reserve(additional)?;
        self.bytes = self.bytes.saturating_add(additional);
        Ok(())
    }

    /// Shrink this reservation by `released` bytes.
    pub fn shrink(&mut self, released: usize) {
        let actual = released.min(self.bytes);
        if actual > 0 {
            self.bytes -= actual;
            self.ledger.borrow().release(actual);
        }
    }
}

impl<L> Drop for MemoryGrant<L>
where
    L: Borrow<dyn Ledger>,
{
    fn drop(&mut self) {
        if self.bytes > 0 {
            self.ledger.borrow().release(self.bytes);
            self.bytes = 0;
        }
    }
}

/// Lock-free ledger with no upper bound, tracking current live usage atomically.
#[derive(Debug, Default)]
pub struct UnlimitedLedger {
    used: AtomicUsize,
}

impl UnlimitedLedger {
    /// Create a new unbounded ledger.
    pub fn new() -> Self {
        Self::default()
    }
}

impl Ledger for UnlimitedLedger {
    fn try_reserve(&self, bytes: usize) -> Result<()> {
        self.used.fetch_add(bytes, AtomicOrdering::Relaxed);
        Ok(())
    }

    fn release(&self, bytes: usize) {
        let mut cur = self.used.load(AtomicOrdering::Acquire);
        loop {
            let next = cur.saturating_sub(bytes);
            match self.used.compare_exchange_weak(
                cur,
                next,
                AtomicOrdering::AcqRel,
                AtomicOrdering::Acquire,
            ) {
                Ok(_) => return,
                Err(actual) => cur = actual,
            }
        }
    }

    fn used_bytes(&self) -> usize {
        self.used.load(AtomicOrdering::Relaxed)
    }
}

/// Lock-free bounded ledger enforcing a strict byte ceiling using compare-and-swap.
#[derive(Debug)]
pub struct CappedLedger {
    limit: usize,
    used: AtomicUsize,
}

impl CappedLedger {
    /// Create a new capped ledger allowing at most `limit` reserved bytes.
    pub fn new(limit: usize) -> Self {
        Self {
            limit,
            used: AtomicUsize::new(0),
        }
    }
}

impl Ledger for CappedLedger {
    fn try_reserve(&self, bytes: usize) -> Result<()> {
        let mut cur = self.used.load(AtomicOrdering::Acquire);
        loop {
            let Some(next) = cur.checked_add(bytes) else {
                return Err(SagaxError::MemoryBudgetExceeded {
                    requested: bytes,
                    available: self.limit.saturating_sub(cur),
                });
            };
            if next > self.limit {
                return Err(SagaxError::MemoryBudgetExceeded {
                    requested: bytes,
                    available: self.limit.saturating_sub(cur),
                });
            }
            match self.used.compare_exchange_weak(
                cur,
                next,
                AtomicOrdering::AcqRel,
                AtomicOrdering::Acquire,
            ) {
                Ok(_) => return Ok(()),
                Err(actual) => cur = actual,
            }
        }
    }

    fn release(&self, bytes: usize) {
        let mut cur = self.used.load(AtomicOrdering::Acquire);
        loop {
            let next = cur.saturating_sub(bytes);
            match self.used.compare_exchange_weak(
                cur,
                next,
                AtomicOrdering::AcqRel,
                AtomicOrdering::Acquire,
            ) {
                Ok(_) => return,
                Err(actual) => cur = actual,
            }
        }
    }

    fn used_bytes(&self) -> usize {
        self.used.load(AtomicOrdering::Relaxed)
    }

    fn limit_bytes(&self) -> Option<usize> {
        Some(self.limit)
    }
}

/// Non-blocking host notification plug fired when `sagax` queues background jobs.
pub trait JobNotifier: Send + Sync {
    /// Wake the host's job runner so it pulls `engine.run_job()`. Must never block.
    fn nudge(&self);
}

/// Default no-op notifier for tests or hosts polling `run_job()` explicitly.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoopNotifier;

impl JobNotifier for NoopNotifier {
    fn nudge(&self) {}
}

/// Opaque handle to a spilled run or partition managed by the host [`SpillStore`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SpillHandle(pub u64);

/// Host spill storage plug for blocking operators (`Sort`, `Aggregate`, `HashJoin`).
pub trait SpillStore: Send + Sync {
    /// Allocate a new spill slot.
    fn create_spill(&self) -> Result<SpillHandle>;

    /// Append bytes to an existing spill slot.
    fn write_spill(&self, handle: SpillHandle, bytes: &[u8]) -> Result<()>;

    /// Read all bytes from a spill slot starting at `offset` up to `max_len`.
    fn read_spill(&self, handle: SpillHandle, offset: u64, max_len: usize) -> Result<Vec<u8>>;

    /// Read from `offset` into `out` and return the bytes read (fewer than `out.len()` only
    /// at the end of the slot). The default copies out of [`SpillStore::read_spill`]; a store
    /// that can read in place overrides it so a read allocates nothing.
    fn read_spill_into(&self, handle: SpillHandle, offset: u64, out: &mut [u8]) -> Result<usize> {
        let bytes = self.read_spill(handle, offset, out.len())?;
        if bytes.len() > out.len() {
            return Err(SagaxError::Spill(
                "The spill store returned more bytes than were requested.".to_owned(),
            ));
        }
        out[..bytes.len()].copy_from_slice(&bytes);
        Ok(bytes.len())
    }

    /// Drop a spill slot and free its backing storage.
    fn drop_spill(&self, handle: SpillHandle);
}

const SPILL_BLOCK_SHIFT: usize = 8;
const SPILL_BLOCK_LEN: usize = 1 << SPILL_BLOCK_SHIFT;
const SPILL_DIR_LEN: usize = 4096;

struct SpillChunk {
    offset: u64,
    data: Box<[u8]>,
    next: *mut SpillChunk,
}

#[derive(Debug)]
struct SpillSlot {
    head: AtomicPtr<SpillChunk>,
}

// SAFETY: `head` points exclusively to heap-allocated immutable `SpillChunk` nodes
// published with Release/Acquire CAS and reclaimed once in `SpillSlot::drop`.
unsafe impl Send for SpillSlot {}
unsafe impl Sync for SpillSlot {}

impl SpillSlot {
    fn new() -> Self {
        Self {
            head: AtomicPtr::new(ptr::null_mut()),
        }
    }

    fn append(&self, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        let chunk_ptr = Box::into_raw(Box::new(SpillChunk {
            offset: 0,
            data: bytes.to_vec().into_boxed_slice(),
            next: ptr::null_mut(),
        }));
        let mut cur = self.head.load(AtomicOrdering::Acquire);
        loop {
            let next_off = if cur.is_null() {
                0
            } else {
                // SAFETY: `cur` was published via Release CAS and stays valid until `SpillSlot::drop`.
                let prev = unsafe { &*cur };
                prev.offset.saturating_add(prev.data.len() as u64)
            };
            // SAFETY: `chunk_ptr` is uniquely owned until the CAS succeeds.
            unsafe {
                (*chunk_ptr).offset = next_off;
                (*chunk_ptr).next = cur;
            }
            match self.head.compare_exchange_weak(
                cur,
                chunk_ptr,
                AtomicOrdering::Release,
                AtomicOrdering::Acquire,
            ) {
                Ok(_) => return,
                Err(actual) => cur = actual,
            }
        }
    }

    fn read_range(&self, offset: u64, max_len: usize) -> Vec<u8> {
        let mut out = vec![0u8; max_len.min(self.len_after(offset))];
        let n = self.read_range_into(offset, &mut out);
        out.truncate(n);
        out
    }

    /// Bytes stored at or after `offset`.
    fn len_after(&self, offset: u64) -> usize {
        let cur = self.head.load(AtomicOrdering::Acquire);
        if cur.is_null() {
            return 0;
        }
        // SAFETY: head chunk stays alive while `&self` is borrowed.
        let h = unsafe { &*cur };
        let total = h.offset.saturating_add(h.data.len() as u64);
        usize::try_from(total.saturating_sub(offset)).unwrap_or(usize::MAX)
    }

    fn read_range_into(&self, offset: u64, out: &mut [u8]) -> usize {
        let mut cur = self.head.load(AtomicOrdering::Acquire);
        if out.is_empty() || cur.is_null() {
            return 0;
        }
        // SAFETY: head chunk stays alive while `&self` is borrowed.
        let total_len = {
            let h = unsafe { &*cur };
            h.offset.saturating_add(h.data.len() as u64)
        };
        if offset >= total_len {
            return 0;
        }
        let req_end = offset.saturating_add(out.len() as u64).min(total_len);
        let out_len = (req_end - offset) as usize;

        while !cur.is_null() {
            // SAFETY: `cur` is immutable and valid for `&self`'s lifetime.
            let c = unsafe { &*cur };
            let c_start = c.offset;
            let c_end = c_start.saturating_add(c.data.len() as u64);
            if c_end <= offset {
                break;
            }
            if c_start < req_end {
                let copy_start = c_start.max(offset);
                let copy_end = c_end.min(req_end);
                let src_off = (copy_start - c_start) as usize;
                let dst_off = (copy_start - offset) as usize;
                let len = (copy_end - copy_start) as usize;
                out[dst_off..dst_off + len].copy_from_slice(&c.data[src_off..src_off + len]);
            }
            cur = c.next;
        }
        out_len
    }
}

impl Drop for SpillSlot {
    fn drop(&mut self) {
        let mut cur = *self.head.get_mut();
        while !cur.is_null() {
            // SAFETY: Exclusive drop access guarantees all chunk pointers belong to `self`.
            let chunk = unsafe { Box::from_raw(cur) };
            cur = chunk.next;
        }
    }
}

struct SpillDirBlock {
    slots: [AtomOption<Arc<SpillSlot>>; SPILL_BLOCK_LEN],
}

impl SpillDirBlock {
    fn new() -> Self {
        Self {
            slots: core::array::from_fn(|_| AtomOption::none()),
        }
    }
}

/// Lock-free append-only in-memory [`SpillStore`] with wait-free reads/writes and zero full-buffer cloning.
pub struct MemorySpillStore {
    next_id: AtomicUsize,
    blocks: [AtomicPtr<SpillDirBlock>; SPILL_DIR_LEN],
}

// SAFETY: Directory blocks use atomic CAS allocation and `kovan::AtomOption` for epoch reclamation.
unsafe impl Send for MemorySpillStore {}
unsafe impl Sync for MemorySpillStore {}

impl core::fmt::Debug for MemorySpillStore {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("MemorySpillStore")
            .field(
                "allocated_handles",
                &self.next_id.load(AtomicOrdering::Relaxed),
            )
            .finish()
    }
}

impl Default for MemorySpillStore {
    fn default() -> Self {
        Self::new()
    }
}

impl MemorySpillStore {
    /// Create an empty in-memory spill store.
    pub fn new() -> Self {
        Self {
            next_id: AtomicUsize::new(0),
            blocks: core::array::from_fn(|_| AtomicPtr::new(ptr::null_mut())),
        }
    }

    fn slot_cell(&self, handle: SpillHandle) -> Option<&AtomOption<Arc<SpillSlot>>> {
        let idx = handle.0.checked_sub(1)? as usize;
        let blk_idx = idx >> SPILL_BLOCK_SHIFT;
        let slot_idx = idx & (SPILL_BLOCK_LEN - 1);
        let blk_ptr = self.blocks.get(blk_idx)?.load(AtomicOrdering::Acquire);
        if blk_ptr.is_null() {
            return None;
        }
        // SAFETY: `blk_ptr` remains valid until `MemorySpillStore::drop`.
        Some(unsafe { &(*blk_ptr).slots[slot_idx] })
    }

    fn ensure_block(&self, blk_idx: usize) -> Result<&SpillDirBlock> {
        let cell = self.blocks.get(blk_idx).ok_or_else(|| {
            SagaxError::Spill("memory spill store directory capacity exhausted".to_owned())
        })?;
        let existing = cell.load(AtomicOrdering::Acquire);
        if !existing.is_null() {
            // SAFETY: Valid for lifetime of `self`.
            return Ok(unsafe { &*existing });
        }
        let fresh = Box::into_raw(Box::new(SpillDirBlock::new()));
        match cell.compare_exchange(
            ptr::null_mut(),
            fresh,
            AtomicOrdering::Release,
            AtomicOrdering::Acquire,
        ) {
            Ok(_) => Ok(unsafe { &*fresh }),
            Err(winner) => {
                // SAFETY: `fresh` was never published.
                drop(unsafe { Box::from_raw(fresh) });
                Ok(unsafe { &*winner })
            }
        }
    }
}

impl Drop for MemorySpillStore {
    fn drop(&mut self) {
        for cell in &mut self.blocks {
            let ptr = *cell.get_mut();
            if !ptr.is_null() {
                // SAFETY: Exclusive access in `Drop`.
                drop(unsafe { Box::from_raw(ptr) });
            }
        }
    }
}

impl SpillStore for MemorySpillStore {
    fn create_spill(&self) -> Result<SpillHandle> {
        let idx = self.next_id.fetch_add(1, AtomicOrdering::Relaxed);
        let blk_idx = idx >> SPILL_BLOCK_SHIFT;
        let slot_idx = idx & (SPILL_BLOCK_LEN - 1);
        let block = self.ensure_block(blk_idx)?;
        block.slots[slot_idx].store_some(Arc::new(SpillSlot::new()));
        Ok(SpillHandle(idx as u64 + 1))
    }

    fn write_spill(&self, handle: SpillHandle, bytes: &[u8]) -> Result<()> {
        let cell = self
            .slot_cell(handle)
            .ok_or_else(|| SagaxError::Spill(format!("unknown spill handle {}", handle.0)))?;
        let guard = cell
            .load()
            .ok_or_else(|| SagaxError::Spill(format!("unknown spill handle {}", handle.0)))?;
        guard.append(bytes);
        Ok(())
    }

    fn read_spill(&self, handle: SpillHandle, offset: u64, max_len: usize) -> Result<Vec<u8>> {
        let cell = self
            .slot_cell(handle)
            .ok_or_else(|| SagaxError::Spill(format!("unknown spill handle {}", handle.0)))?;
        let guard = cell
            .load()
            .ok_or_else(|| SagaxError::Spill(format!("unknown spill handle {}", handle.0)))?;
        let slot = Arc::clone(&*guard);
        drop(guard);
        Ok(slot.read_range(offset, max_len))
    }

    fn read_spill_into(&self, handle: SpillHandle, offset: u64, out: &mut [u8]) -> Result<usize> {
        let cell = self
            .slot_cell(handle)
            .ok_or_else(|| SagaxError::Spill(format!("unknown spill handle {}", handle.0)))?;
        let guard = cell
            .load()
            .ok_or_else(|| SagaxError::Spill(format!("unknown spill handle {}", handle.0)))?;
        Ok(guard.read_range_into(offset, out))
    }

    fn drop_spill(&self, handle: SpillHandle) {
        if let Some(cell) = self.slot_cell(handle) {
            cell.store_none();
        }
    }
}

/// Inclusive, exclusive, or unbounded scan bound in host-encoded key bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScanBound {
    /// No bound on this side.
    Unbounded,
    /// Bound includes the exact key bytes.
    Included(Vec<u8>),
    /// Bound excludes the exact key bytes.
    Excluded(Vec<u8>),
}

/// Ordered key range requested from a host scan or index scan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScanRange {
    /// Lower key bound.
    pub lower: ScanBound,
    /// Upper key bound.
    pub upper: ScanBound,
    /// Scan direction (`true` for descending / backward scan).
    pub reverse: bool,
}

impl Default for ScanRange {
    fn default() -> Self {
        Self {
            lower: ScanBound::Unbounded,
            upper: ScanBound::Unbounded,
            reverse: false,
        }
    }
}

/// Host plug building index/scan key bounds from query parameters once per scan.
pub trait KeyBounds: Send + Sync {
    /// Build a [`ScanRange`] for `index` from single-scalar lower/upper parameter values.
    fn build_bounds(
        &self,
        index: IndexId,
        lower: Option<&ScalarValue>,
        upper: Option<&ScalarValue>,
        reverse: bool,
    ) -> Result<ScanRange>;

    /// Build composite key bounds from multi-column [`ParamValue`] prefixes without copying scalars.
    fn build_composite_bounds(
        &self,
        index: IndexId,
        lower: Option<&[ParamValue<'_>]>,
        lower_inclusive: bool,
        upper: Option<&[ParamValue<'_>]>,
        upper_inclusive: bool,
        reverse: bool,
    ) -> Result<ScanRange> {
        let low_s = lower.and_then(|s| s.first()).map(ParamValue::to_owned);
        let up_s = upper.and_then(|s| s.first()).map(ParamValue::to_owned);
        let mut range = self.build_bounds(index, low_s.as_ref(), up_s.as_ref(), reverse)?;
        if !lower_inclusive && let ScanBound::Included(bytes) = range.lower {
            range.lower = ScanBound::Excluded(bytes);
        }
        if !upper_inclusive && let ScanBound::Included(bytes) = range.upper {
            range.upper = ScanBound::Excluded(bytes);
        }
        Ok(range)
    }

    /// Build composite key bounds into `out`. `out` holds the range of an earlier scan, so an
    /// override must write `lower`, `upper` and `reverse`; it may refill their buffers
    /// instead of allocating a new range.
    #[allow(clippy::too_many_arguments)]
    fn build_composite_bounds_into(
        &self,
        index: IndexId,
        lower: Option<&[ParamValue<'_>]>,
        lower_inclusive: bool,
        upper: Option<&[ParamValue<'_>]>,
        upper_inclusive: bool,
        reverse: bool,
        out: &mut ScanRange,
    ) -> Result<()> {
        *out = self.build_composite_bounds(
            index,
            lower,
            lower_inclusive,
            upper,
            upper_inclusive,
            reverse,
        )?;
        Ok(())
    }
}

/// Per-operator execution counters emitted by every query run for adaptivity and `EXPLAIN`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OpCounters {
    /// Operator slot index in the plan/program.
    pub op_index: u16,
    /// Total rows entering this operator.
    pub rows_in: u64,
    /// Total rows produced by this operator.
    pub rows_out: u64,
    /// Join/lookup probe hits.
    pub probe_hits: u64,
    /// Join/lookup probe misses.
    pub probe_misses: u64,
}

/// Aggregated execution statistics collected for a single query run.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RunStats {
    /// Counters indexed by operator slot.
    pub operators: Vec<OpCounters>,
    /// Total input rows read across all pipelines.
    pub total_rows_in: u64,
    /// Total output rows emitted to the sink.
    pub total_rows_out: u64,
    /// Number of host steps / pages requested during the run.
    pub steps_requested: u64,
    /// Total bytes written to [`SpillStore`] during this run.
    pub spill_bytes: u64,
    /// Peak bytes reserved against [`Ledger`] during this run.
    pub peak_memory_bytes: u64,
    /// Interpreted kernel calls: one per `resume` of a run holding no native entry.
    pub kernel_calls: u64,
    /// Kernel calls bracketed by two cycle-counter reads.
    pub sampled_calls: u64,
    /// Cycle-counter cycles the sampled calls took (0 when the target has no counter).
    pub sampled_cycles: u64,
    /// Native stage calls the run made: one per chunk a generated stage ran instead of the
    /// interpreter's, counted by the run and never shared.
    pub native_calls: u64,
    /// Number of malformed/opaque rows handled via `FallbackDecoder`.
    pub fallback_decodes: u64,
    /// Lent batches the driver checked itself when their cursor opened (a batch the host passed
    /// as checked is not counted).
    pub batches_checked: u64,
    /// Largest chunk (row count) handed to a blocking sink during this run.
    pub max_blocking_chunk_rows: u64,
    /// Per-filter predicate selectivity observations `(pred_slot, evaluated, dropped)`.
    pub filter_stats: Vec<(u16, u64, u64)>,
}

impl RunStats {
    /// The run's kernel-call counters, as added to its record at the run's end.
    pub fn sample(&self) -> crate::SampleCounts {
        crate::SampleCounts {
            kernel_calls: self.kernel_calls,
            sampled_calls: self.sampled_calls,
            sampled_cycles: self.sampled_cycles,
        }
    }
}

#[cfg(test)]
mod spill_tests {
    use super::*;

    struct Overreader(usize);

    impl SpillStore for Overreader {
        fn create_spill(&self) -> Result<SpillHandle> {
            Ok(SpillHandle(0))
        }
        fn write_spill(&self, _: SpillHandle, _: &[u8]) -> Result<()> {
            Ok(())
        }
        fn read_spill(&self, _: SpillHandle, _: u64, _: usize) -> Result<Vec<u8>> {
            Ok(vec![7; self.0])
        }
        fn drop_spill(&self, _: SpillHandle) {}
    }

    #[test]
    fn read_spill_into_rejects_a_store_that_returns_too_many_bytes() {
        let mut out = [0u8; 4];
        let err = Overreader(5).read_spill_into(SpillHandle(0), 0, &mut out);
        assert!(matches!(err, Err(SagaxError::Spill(_))));
        assert_eq!(
            Overreader(4)
                .read_spill_into(SpillHandle(0), 0, &mut out)
                .ok(),
            Some(4)
        );
        assert_eq!(out, [7; 4]);
    }
}
