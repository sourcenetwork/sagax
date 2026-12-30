//! Cached plan record, kovan atomic native-code slot, and deferred mapping release.
//!
//! `SegmentMapping`'s destructor never performs a `munmap` syscall on a worker: it moves
//! its owned `ExecutableMapping` onto a lossless [`ReleaseQueue`]. `run_job` flushes the
//! calling thread's retired values and drains the queue at the end of every job, `close`
//! finishes by flushing and draining, and dropping the cache drains what remains, returning
//! any ledger and disk cap bytes.

use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use kovan::AtomOption;
use kovan_queue::array_queue::ArrayQueue;
use kovan_queue::seg_queue::SegQueue;
use sagax_core::{Dialect, Digest32, Ledger, Result, SampleCounts, SagaxError};
use sagax_data::LayoutRegistry;
use sagax_data::native::{InputForm, NativePlan};
use sagax_jit::{CodeTag, CompiledPlan, ExecutableMapping, KernelClass};
use sagax_plan::PlanKey;
use sagax_vm::BytecodeProgram;

use crate::gate::infer_multi_filter_terms;

/// Lossless lock-free deferred release queue: a bounded `ArrayQueue` fast path backed by an
/// unbounded [`SegQueue`] spill, so a worker never allocates and never unmaps.
pub struct ReleaseQueue {
    fast: ArrayQueue<MappingRelease>,
    overflow: SegQueue<MappingRelease>,
}

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ReleaseQueue>();
};

impl core::fmt::Debug for ReleaseQueue {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ReleaseQueue").finish_non_exhaustive()
    }
}

impl ReleaseQueue {
    /// Construct a queue with lock-free fast-path capacity `fast_cap` and lock-free overflow.
    pub fn new(fast_cap: usize) -> Self {
        Self {
            fast: ArrayQueue::new(fast_cap.max(1)),
            overflow: SegQueue::new(),
        }
    }

    /// Push `rel` without acquiring a mutex or performing any OS `munmap` syscall.
    pub fn push(&self, rel: MappingRelease) {
        if let Err(rel) = self.fast.push(rel) {
            self.overflow.push(rel);
        }
    }

    /// Drain every release currently queued in both the fast ring and the overflow queue.
    /// Returns `true` if at least one release was drained.
    ///
    /// If a release's `Drop` panics, the guard finishes draining the remaining fast and overflow
    /// releases (ignoring any further panics) before the original panic resumes.
    pub fn drain_all(&self) -> bool {
        let mut guard = UnwindDrain {
            queue: self,
            armed: true,
        };
        let mut drained = false;
        loop {
            let mut progress = false;
            while let Some(rel) = self.fast.pop() {
                progress = true;
                drained = true;
                drop(rel);
            }
            while let Some(rel) = self.overflow.pop() {
                progress = true;
                drained = true;
                drop(rel);
            }
            if !progress {
                guard.armed = false;
                return drained;
            }
        }
    }

    fn drop_remaining_ignoring_panics(&self) {
        loop {
            let mut progress = false;
            while let Some(rel) = self.fast.pop() {
                progress = true;
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(rel)));
            }
            while let Some(rel) = self.overflow.pop() {
                progress = true;
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(rel)));
            }
            if !progress {
                return;
            }
        }
    }
}

struct UnwindDrain<'a> {
    queue: &'a ReleaseQueue,
    armed: bool,
}

impl Drop for UnwindDrain<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.queue.drop_remaining_ignoring_panics();
        }
    }
}

impl Drop for ReleaseQueue {
    fn drop(&mut self) {
        let _ = self.drain_all();
    }
}

/// Shared per-segment retirement tracker attached to a segment and all of its file-backed
/// mappings. Unlinking subtracts the segment's bytes from `allocated_bytes` immediately so the
/// disk cap can be reclaimed even while mappings of the old segment are still live.
#[derive(Debug)]
pub struct SegmentDiskRetirement {
    allocated_bytes: Arc<AtomicU64>,
    unlinked_bytes: AtomicU64,
}

impl SegmentDiskRetirement {
    /// Create a retirement tracker attached to `allocated_bytes`.
    pub fn new(allocated_bytes: Arc<AtomicU64>) -> Self {
        Self {
            allocated_bytes,
            unlinked_bytes: AtomicU64::new(0),
        }
    }

    /// Record the byte size of an unlinked segment, subtracting it from `allocated_bytes` once.
    pub fn mark_unlinked(&self, bytes: u64) {
        let prev = self.unlinked_bytes.swap(bytes, Ordering::AcqRel);
        let delta = bytes.saturating_sub(prev);
        if delta > 0 {
            let _ = self
                .allocated_bytes
                .try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                    Some(cur.saturating_sub(delta))
                });
        }
    }
}

/// RAII ledger release for copied executable bytes so reservations are returned even if a
/// [`MappingRelease`] drops after its owning [`crate::QueryCache`].
struct CopiedLedgerRelease {
    ledger: Arc<dyn Ledger>,
    bytes: usize,
}

impl core::fmt::Debug for CopiedLedgerRelease {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CopiedLedgerRelease")
            .field("bytes", &self.bytes)
            .finish_non_exhaustive()
    }
}

impl Drop for CopiedLedgerRelease {
    fn drop(&mut self) {
        let bytes = core::mem::replace(&mut self.bytes, 0);
        if bytes > 0 {
            self.ledger.release(bytes);
        }
    }
}

/// Deferred unmap descriptor queued when the last reference to a [`SegmentMapping`] drops.
///
/// Dropping a [`MappingRelease`] unmaps its [`ExecutableMapping`], returns any copied-code ledger
/// bytes, and releases any shared [`SegmentDiskRetirement`] reference.
#[derive(Debug)]
pub struct MappingRelease {
    /// Owned executable mapping dropped by a background job, `close`, or cache drop, never on a
    /// worker thread.
    pub mapping: Option<ExecutableMapping>,
    /// Segment id (for diagnostics; `0` for anonymous copied mappings).
    pub segment_id: u64,
    copied_ledger: Option<CopiedLedgerRelease>,
    disk_retirement: Option<Arc<SegmentDiskRetirement>>,
}

impl Drop for MappingRelease {
    fn drop(&mut self) {
        drop(self.mapping.take());
        drop(self.copied_ledger.take());
        drop(self.disk_retirement.take());
    }
}

/// Shared executable mapping owner keeping mapped segment pages alive while any
/// [`LoadedKernel`] or kovan guard references them.
pub struct SegmentMapping {
    base_ptr: usize,
    mapped_len: usize,
    mapping: Option<ExecutableMapping>,
    segment_id: u64,
    copied_ledger: Option<CopiedLedgerRelease>,
    disk_retirement: Option<Arc<SegmentDiskRetirement>>,
    release_queue: Arc<ReleaseQueue>,
}

impl core::fmt::Debug for SegmentMapping {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SegmentMapping")
            .field("base_ptr", &self.base_ptr)
            .field("mapped_len", &self.mapped_len)
            .field("segment_id", &self.segment_id)
            .finish_non_exhaustive()
    }
}

impl SegmentMapping {
    /// Wrap an owned file-backed [`ExecutableMapping`] whose deferred drop is handled by
    /// `release_queue`, retaining `disk_retirement`.
    pub fn new(
        mapping: ExecutableMapping,
        segment_id: u64,
        disk_retirement: Option<Arc<SegmentDiskRetirement>>,
        release_queue: Arc<ReleaseQueue>,
    ) -> Self {
        let base_ptr = mapping.as_ptr() as usize;
        let mapped_len = mapping.mapped_len();
        Self {
            base_ptr,
            mapped_len,
            mapping: Some(mapping),
            segment_id,
            copied_ledger: None,
            disk_retirement,
            release_queue,
        }
    }

    /// Wrap an owned `Copied` [`ExecutableMapping`], attaching an RAII ledger release for
    /// `copied_reserved_bytes` so the reservation is always returned even if the mapping outlives
    /// the cache.
    pub fn new_with_copied(
        mapping: ExecutableMapping,
        segment_id: u64,
        copied_reserved_bytes: usize,
        ledger: Arc<dyn Ledger>,
        release_queue: Arc<ReleaseQueue>,
    ) -> Self {
        let base_ptr = mapping.as_ptr() as usize;
        let mapped_len = mapping.mapped_len();
        let copied_ledger = (copied_reserved_bytes > 0).then_some(CopiedLedgerRelease {
            ledger,
            bytes: copied_reserved_bytes,
        });
        Self {
            base_ptr,
            mapped_len,
            mapping: Some(mapping),
            segment_id,
            copied_ledger,
            disk_retirement: None,
            release_queue,
        }
    }

    /// Return the owning `.sgax` segment id (`0` if anonymous copied memory).
    pub fn segment_id(&self) -> u64 {
        self.segment_id
    }

    /// Mapped byte length of the underlying executable region.
    #[inline]
    pub fn mapped_len(&self) -> usize {
        self.mapped_len
    }

    /// Base address of this mapping.
    #[inline]
    pub fn base_ptr(&self) -> *const u8 {
        self.base_ptr as *const u8
    }
}

impl Drop for SegmentMapping {
    fn drop(&mut self) {
        let release = MappingRelease {
            mapping: self.mapping.take(),
            segment_id: self.segment_id,
            copied_ledger: self.copied_ledger.take(),
            disk_retirement: self.disk_retirement.take(),
        };
        self.release_queue.push(release);
    }
}

/// One stage's entry in a code blob: the operator it runs in place of, its class, the input form
/// it was selected for and where its function starts. A blob's table is in plan order, so one
/// compare against the plan [`select_native`](crate::gate::select_native) returns, by
/// [`entries_match_plan`], says whether the code was built for the plan the gate gives today.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EntryRef {
    /// Pipeline operator the entry runs in place of the interpreter stage.
    pub op_index: u16,
    /// Class of the entry.
    pub class: KernelClass,
    /// Input form the entry was selected for.
    pub form: InputForm,
    /// Byte offset of the function inside the blob.
    pub offset: u32,
}

/// Whether `entries` were built for exactly the stages of `plan`: the same `(op_index, class,
/// form)` in the same order. Recovery and the disk check both ask this one function, so code
/// compiled under another gate, tier cap or layout never loads.
pub fn entries_match_plan(entries: &[EntryRef], plan: &NativePlan) -> bool {
    entries.len() == plan.entries.len()
        && entries
            .iter()
            .zip(plan.entries.iter())
            .all(|(e, s)| e.op_index == s.op_index && e.class == s.class && e.form == s.form)
}

/// The machine code of one plan with its table, ready to be written to a segment or mapped.
#[derive(Clone, Debug)]
pub struct PlanCode {
    /// Full code tag of the compiler that produced the code.
    pub tag: CodeTag,
    /// Reloc-free, trap-free machine code of every entry.
    pub code: Vec<u8>,
    /// The entry of each stage, in plan order.
    pub entries: Box<[EntryRef]>,
}

impl PlanCode {
    /// Pair each compiled entry with the input form of the plan stage it was compiled for.
    /// `None` when `compiled` does not hold exactly one entry per stage of `plan`, in order.
    pub fn from_compiled(plan: &NativePlan, compiled: CompiledPlan) -> Option<Self> {
        if compiled.entries.len() != plan.entries.len() {
            return None;
        }
        let entries = plan
            .entries
            .iter()
            .zip(compiled.entries.iter())
            .map(|(stage, entry)| {
                (stage.op_index == entry.op_index && stage.class == entry.class).then_some(
                    EntryRef {
                        op_index: entry.op_index,
                        class: entry.class,
                        form: stage.form,
                        offset: entry.offset,
                    },
                )
            })
            .collect::<Option<Box<[EntryRef]>>>()?;
        Some(Self {
            tag: compiled.tag,
            code: compiled.code,
            entries,
        })
    }
}

/// On-disk location and integrity metadata for compiled native code inside a `.sgax` segment.
#[derive(Clone, Debug)]
pub struct DiskCodeLoc {
    /// Segment file id.
    pub segment_id: u64,
    /// Byte offset inside the segment where the code bytes start (page-aligned).
    pub code_offset: u64,
    /// Byte length of the machine code.
    pub code_len: usize,
    /// Expected code digest (keyed MAC if configured).
    pub code_digest: Digest32,
    /// Native code tag.
    pub code_tag: CodeTag,
    /// The entry table of the blob.
    pub entries: Box<[EntryRef]>,
    /// Whether `code_digest` has been verified in this process.
    pub verified: bool,
}

/// Source of [`LoadedKernel::generation`]: one number per published kernel, never reused and never
/// zero, so a run that remembers the number of the code its stage table was filled from can tell
/// by one compare whether the slot now holds other code.
static KERNEL_GENERATION: AtomicU64 = AtomicU64::new(1);

/// Live executable native kernel published into [`PlanRecord::native_slot`].
#[derive(Clone, Debug)]
pub struct LoadedKernel {
    /// Reference-counted segment mapping keeping the underlying pages live.
    pub mapping: Arc<SegmentMapping>,
    /// Machine code length.
    pub code_len: usize,
    /// Verified code tag.
    pub tag: CodeTag,
    /// The entry table of the blob: one entry per stage of the plan, in plan order.
    pub entries: Box<[EntryRef]>,
    /// Number given when the kernel is published by [`PlanRecord::publish_kernel`]; `0` before.
    pub generation: u64,
    /// For a [`KernelClass::MultiFilter`] kernel, the pipeline operator whose predicates it
    /// matches, derived once at publish so a run derives nothing per start.
    pub multi_filter_op: Option<u16>,
}

impl LoadedKernel {
    /// A kernel not yet published: [`PlanRecord::publish_kernel`] gives it its generation.
    pub fn new(
        mapping: Arc<SegmentMapping>,
        code_len: usize,
        tag: CodeTag,
        entries: Box<[EntryRef]>,
    ) -> Self {
        Self {
            mapping,
            code_len,
            tag,
            entries,
            generation: 0,
            multi_filter_op: None,
        }
    }

    /// Whether every entry starts inside this kernel's mapped code.
    fn check_entries(&self) -> Result<()> {
        let len = self.code_len.min(self.mapping.mapped_len());
        match self.entries.iter().find(|e| e.offset as usize >= len) {
            None => Ok(()),
            Some(entry) => Err(entry_out_of_bounds(entry.offset, len)),
        }
    }

    /// The executable function pointer of `entry`, one of this kernel's [`Self::entries`].
    ///
    /// # Safety
    /// This kernel was read from a [`PlanRecord::native_slot`]: [`PlanRecord::publish_kernel`], the
    /// only way in, checked its entries.
    #[inline]
    pub unsafe fn entry_ptr(&self, entry: &EntryRef) -> *const u8 {
        // SAFETY: the caller checked that the offset is inside the mapping, which `self.mapping`
        // keeps live for at least as long as `self` lives.
        unsafe { self.mapping.base_ptr().add(entry.offset as usize) }
    }
}

#[cold]
#[inline(never)]
fn entry_out_of_bounds(offset: u32, len: usize) -> SagaxError {
    SagaxError::JitLoad(format!(
        "entry offset {offset} is outside the {len} bytes of mapped code"
    ))
}

/// The dialect and layout snapshots whose digests a record's key names. A run reads them through
/// the record, so it clones neither.
pub struct RecordPins {
    /// Dialect snapshot the key's dialect digest names.
    pub dialect: Arc<dyn Dialect>,
    /// Layout snapshot the key's layout digest names.
    pub layouts: Arc<LayoutRegistry>,
}

impl core::fmt::Debug for RecordPins {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("RecordPins").finish_non_exhaustive()
    }
}

/// The counters a run adds to its record at its end, kept on one 64-byte line so a run end writes
/// one cache line, and nothing else on the record shares it.
#[derive(Debug, Default)]
#[repr(align(64))]
pub struct RunCounts {
    /// Cumulative number of query executions (calls).
    pub use_count: AtomicU64,
    /// Cumulative number of rows processed in the interpreter.
    pub rows_processed: AtomicU64,
    /// Interpreted kernel calls across all runs.
    pub kernel_calls: AtomicU64,
    /// Kernel calls the runs timed.
    pub sampled_calls: AtomicU64,
    /// Cycle-counter cycles the timed calls took.
    pub sampled_cycles: AtomicU64,
    /// The cache epoch a worker read when a query of this record finished, for coldest-record
    /// eviction.
    pub last_used_tick: AtomicU64,
}

/// Shared record representing one compiled/interpreted query plan in the query cache.
#[derive(Debug)]
pub struct PlanRecord {
    /// Full canonical lookup key.
    pub key: PlanKey,
    /// Canonical plan bytes.
    pub plan_bytes: Box<[u8]>,
    /// Verified bytecode program shared across all workers.
    pub program: Arc<BytecodeProgram>,
    /// Accounted bytes of the record without its [`NativePlan`], which the cache selects before it
    /// reserves the record's memory.
    memory_base: usize,
    /// The stages of this plan that get native code, set once by the cache before the record's
    /// memory is reserved and never written afterwards: workers only read it.
    native_plan: OnceLock<NativePlan>,
    /// Whether this record currently resides in the shared `HopscotchMap`.
    pub in_index: AtomicBool,
    /// Flag set by the first worker requesting native compilation (or permanently on rejection/I/O error).
    pub compile_requested: AtomicBool,
    /// Set when recovery dropped this record's code (built for another target, CPU or build): the
    /// record had earned its compile, so it asks for one without the estimate test until its code
    /// is published, which clears it.
    pub earned: AtomicBool,
    /// Set when recovery found code for this record on disk that no job has checked in this
    /// process; the record's first run end asks for the check without the estimate test. Cleared
    /// when the code is published or dropped.
    pub disk_unchecked: AtomicBool,
    /// Flag set by the first worker requesting verification of this record's on-disk kernel.
    pub verify_requested: AtomicBool,
    /// Single-flight gate set before invoking the native JIT compiler so a plan compiles at most once.
    pub compile_started: AtomicBool,
    /// What a run adds to the record when it ends, on one cache line of its own.
    pub counts: RunCounts,
    /// Snapshots the key names, given when the record is made and never written afterwards.
    pins: RecordPins,
    /// Optional disk location of persisted native code awaiting verification/loading.
    pub disk_loc: AtomOption<DiskCodeLoc>,
    /// Optional live executable native kernel slot.
    pub native_slot: AtomOption<LoadedKernel>,
}

impl PlanRecord {
    /// Construct a new un-indexed [`PlanRecord`] for `key`, `plan_bytes`, and `program`; `pins` are
    /// the dialect and layout snapshots whose digests `key` names.
    pub fn new(
        key: PlanKey,
        plan_bytes: Box<[u8]>,
        program: Arc<BytecodeProgram>,
        bytecode_len: usize,
        pins: RecordPins,
    ) -> Self {
        let memory_base =
            key.as_bytes().len() + plan_bytes.len() + bytecode_len + core::mem::size_of::<Self>();
        Self {
            key,
            plan_bytes,
            program,
            memory_base,
            native_plan: OnceLock::new(),
            in_index: AtomicBool::new(false),
            compile_requested: AtomicBool::new(false),
            earned: AtomicBool::new(false),
            disk_unchecked: AtomicBool::new(false),
            verify_requested: AtomicBool::new(false),
            compile_started: AtomicBool::new(false),
            counts: RunCounts::default(),
            pins,
            disk_loc: AtomOption::none(),
            native_slot: AtomOption::none(),
        }
    }

    /// The snapshots the record's key names.
    #[inline]
    pub fn pins(&self) -> &RecordPins {
        &self.pins
    }

    /// Accounted memory footprint of this record in bytes, its selected native plan included once
    /// it is set. The cache sets the plan before it reserves this many bytes, so the number it
    /// reserves is the number it releases.
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.memory_base + self.native_plan.get().map_or(0, NativePlan::heap_bytes)
    }

    /// The stages of this plan that get native code: `None` until the cache has selected them.
    #[inline]
    pub fn native_plan(&self) -> Option<&NativePlan> {
        self.native_plan.get()
    }

    /// Whether the selected plan has at least one stage, the only plans that ask for a compile.
    #[inline]
    pub fn has_native_plan(&self) -> bool {
        self.native_plan
            .get()
            .is_some_and(|p| !p.entries.is_empty())
    }

    /// Keep `plan` as this record's native plan. Returns `false`, and keeps the first, when one is
    /// already set.
    pub fn set_native_plan(&self, plan: NativePlan) -> bool {
        self.native_plan.set(plan).is_ok()
    }

    /// Record local run statistics once at query completion; `tick` is the cache epoch the worker
    /// read.
    pub fn record_run(&self, rows: u64, sample: SampleCounts, tick: u64) {
        let c = &self.counts;
        c.use_count.fetch_add(1, Ordering::Relaxed);
        for (counter, add) in [
            (&c.rows_processed, rows),
            (&c.kernel_calls, sample.kernel_calls),
            (&c.sampled_calls, sample.sampled_calls),
            (&c.sampled_cycles, sample.sampled_cycles),
        ] {
            // A zero add is no write: it would still take the line from the other cores.
            if add != 0 {
                counter.fetch_add(add, Ordering::Relaxed);
            }
        }
        c.last_used_tick.store(tick, Ordering::Relaxed);
    }

    /// The cycles the interpreter has spent on this plan across all its runs: the sampled cycles
    /// scaled by every call over the sampled calls, in `u128`. `None` while no call was sampled,
    /// and saturated at `u64::MAX`.
    pub fn estimated_cycles(&self) -> Option<u64> {
        let c = &self.counts;
        let sampled = u128::from(c.sampled_calls.load(Ordering::Relaxed));
        if sampled == 0 {
            return None;
        }
        let calls = u128::from(c.kernel_calls.load(Ordering::Relaxed));
        let cycles = u128::from(c.sampled_cycles.load(Ordering::Relaxed));
        Some(u64::try_from(cycles * calls / sampled).unwrap_or(u64::MAX))
    }

    /// Publish `kernel` into [`PlanRecord::native_slot`] with a fresh generation and the
    /// per-plan derivations a run would otherwise make at every start. Every publish site has
    /// already matched the kernel's tag against the compiler of this process, so a run checks none.
    ///
    /// The entry table is checked here too, once: a kernel with an entry outside its mapped code is
    /// refused with an error and the plan keeps running on the interpreter.
    pub fn publish_kernel(&self, mut kernel: LoadedKernel) -> Result<()> {
        kernel.check_entries()?;
        kernel.generation = KERNEL_GENERATION.fetch_add(1, Ordering::Relaxed);
        kernel.multi_filter_op = kernel
            .entries
            .iter()
            .any(|e| e.class == KernelClass::MultiFilter)
            .then(|| infer_multi_filter_terms(&self.program).map(|(op_index, _)| op_index))
            .flatten();
        self.native_slot.store_some(kernel);
        self.earned.store(false, Ordering::Release);
        self.disk_unchecked.store(false, Ordering::Release);
        Ok(())
    }

    /// Drop the on-disk code location: the code is gone, stale or failed its check.
    pub fn clear_disk_loc(&self) {
        self.disk_loc.store_none();
        self.disk_unchecked.store(false, Ordering::Release);
    }

    /// Try to claim the single in-flight compile request for this record.
    pub fn try_claim_compile(&self) -> bool {
        self.compile_requested
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }

    /// Try to claim the single verification request for this record's on-disk kernel.
    pub fn try_claim_verify(&self) -> bool {
        self.verify_requested
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }

    /// Release the compile request flag and the compile execution slot (only when a job queue push
    /// dropped the request, or the code was evicted), so the plan can ask and compile again.
    pub fn release_compile_claim(&self) {
        self.compile_started.store(false, Ordering::Release);
        self.compile_requested.store(false, Ordering::Release);
    }

    /// Claim the exclusive compile execution slot so only one job ever invokes the JIT compiler.
    pub fn try_start_compile(&self) -> bool {
        self.compile_started
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }
}

#[cfg(test)]
mod release_queue_tests {
    use super::*;
    use core::sync::atomic::AtomicUsize;

    struct DropCounter(Arc<AtomicUsize>);
    impl Ledger for DropCounter {
        fn try_reserve(&self, _bytes: usize) -> sagax_core::Result<()> {
            Ok(())
        }
        fn release(&self, bytes: usize) {
            self.0.fetch_add(bytes, Ordering::Relaxed);
        }
        fn used_bytes(&self) -> usize {
            0
        }
        fn limit_bytes(&self) -> Option<usize> {
            None
        }
    }

    #[test]
    fn overflow_concurrent_push_and_drain_drops_every_release() {
        let q = Arc::new(ReleaseQueue::new(4));
        let threads = 4usize;
        let per_thread = 512usize;
        let counters: Arc<Vec<Arc<AtomicUsize>>> = Arc::new(
            (0..threads * per_thread)
                .map(|_| Arc::new(AtomicUsize::new(0)))
                .collect(),
        );
        let mut handles = Vec::with_capacity(threads);
        for t in 0..threads {
            let q = Arc::clone(&q);
            let counters = Arc::clone(&counters);
            handles.push(std::thread::spawn(move || {
                for i in 0..per_thread {
                    let idx = t * per_thread + i;
                    q.push(MappingRelease {
                        mapping: None,
                        segment_id: idx as u64,
                        copied_ledger: Some(CopiedLedgerRelease {
                            ledger: Arc::new(DropCounter(Arc::clone(&counters[idx])))
                                as Arc<dyn Ledger>,
                            bytes: 1,
                        }),
                        disk_retirement: None,
                    });
                    if i % 32 == 0 {
                        let _ = q.drain_all();
                    }
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        let _ = q.drain_all();
        assert!(
            counters
                .iter()
                .all(|c| c.load(Ordering::Acquire) == 1),
            "every release pushed across fast ring and overflow must be drained"
        );
        assert!(!q.drain_all(), "queue must be empty after drain_all");
    }

    #[test]
    fn drain_unwind_from_panicking_ledger_still_drops_remaining_releases() {
        struct PanicOnceLedger {
            panicked: AtomicBool,
            released: AtomicUsize,
        }

        impl Ledger for PanicOnceLedger {
            fn try_reserve(&self, _bytes: usize) -> sagax_core::Result<()> {
                Ok(())
            }
            fn release(&self, bytes: usize) {
                self.released.fetch_add(bytes, Ordering::Relaxed);
                if !self.panicked.swap(true, Ordering::AcqRel) {
                    panic!("simulated Ledger::release panic");
                }
            }
            fn used_bytes(&self) -> usize {
                0
            }
            fn limit_bytes(&self) -> Option<usize> {
                None
            }
        }

        let ledger = Arc::new(PanicOnceLedger {
            panicked: AtomicBool::new(false),
            released: AtomicUsize::new(0),
        });
        let q = ReleaseQueue::new(1);
        // Occupy fast ring slot 0 with a benign release, then spill 5 onto overflow.
        let fast_flag = Arc::new(AtomicUsize::new(0));
        q.push(MappingRelease {
            mapping: None,
            segment_id: 0,
            copied_ledger: Some(CopiedLedgerRelease {
                ledger: Arc::new(DropCounter(Arc::clone(&fast_flag))) as Arc<dyn Ledger>,
                bytes: 1,
            }),
            disk_retirement: None,
        });
        for i in 1..=5u64 {
            q.push(MappingRelease {
                mapping: None,
                segment_id: i,
                copied_ledger: Some(CopiedLedgerRelease {
                    ledger: Arc::clone(&ledger) as Arc<dyn Ledger>,
                    bytes: 64,
                }),
                disk_retirement: None,
            });
        }

        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = q.drain_all();
        }));
        assert!(res.is_err(), "expected simulated Ledger::release panic");
        assert_eq!(fast_flag.load(Ordering::Acquire), 1);
        assert_eq!(
            ledger.released.load(Ordering::Relaxed),
            5 * 64,
            "every overflow node's ledger bytes must be released even after a panic mid-queue"
        );
    }
}
