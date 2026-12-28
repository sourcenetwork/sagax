//! Cached plan record, kovan atomic native-code slot, and deferred mapping release.
//!
//! `SegmentMapping`'s destructor NEVER performs a `munmap` syscall because kovan
//! may reclaim values on a worker thread. Instead, dropping `SegmentMapping` moves
//! its owned `ExecutableMapping` onto a lossless [`ReleaseQueue`], and a background
//! job (or `close` / cache drop) drops it and returns any ledger and disk cap bytes.

use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use kovan::AtomOption;
use kovan_queue::array_queue::ArrayQueue;
use sagax_core::{Dialect, Digest32, Ledger, SampleCounts};
use sagax_data::LayoutRegistry;
use sagax_data::native::{InputForm, NativePlan};
use sagax_jit::{CodeTag, CompiledPlan, ExecutableMapping, KernelClass};
use sagax_plan::PlanKey;
use sagax_vm::BytecodeProgram;

use crate::gate::infer_multi_filter_terms;

struct ReleaseNode {
    release: MappingRelease,
    /// Exposed provenance address of the next node (`0` = null). Storing the exposed address
    /// avoids dangling-pointer provenance hazards under allocator address reuse across reclaims.
    next: usize,
}

struct NodeChain(*mut ReleaseNode);

impl Drop for NodeChain {
    fn drop(&mut self) {
        let mut cur = core::mem::replace(&mut self.0, core::ptr::null_mut());
        while !cur.is_null() {
            // SAFETY: Every node in a detached chain was created via `Box::into_raw` with
            // `expose_provenance()` in `ReleaseQueue::push` and exclusively transferred here via
            // `overflow.0.swap(null)`. Holding the tail in `rest` before dropping `release`
            // guarantees unwinding from a panicking `Ledger::release` still drops the rest.
            let ReleaseNode { release, next } = unsafe { *Box::from_raw(cur) };
            let next_ptr = if next == 0 {
                core::ptr::null_mut()
            } else {
                core::ptr::with_exposed_provenance_mut::<ReleaseNode>(next)
            };
            let rest = NodeChain(next_ptr);
            drop(release);
            cur = core::mem::ManuallyDrop::new(rest).0;
        }
    }
}

/// Narrow `Sync` wrapper around the overflow Treiber stack head so Rust still auto-checks every
/// other field of [`ReleaseQueue`].
struct OverflowHead(AtomicPtr<ReleaseNode>);

const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<MappingRelease>();
};

// SAFETY: `MappingRelease` is `Send`, and `OverflowHead` transfers sole ownership of heap-allocated
// `ReleaseNode`s via atomic CAS (`push`) and atomic `swap(null)` (`drain_all`).
unsafe impl Sync for OverflowHead {}

/// Lossless lock-free deferred release queue: fast bounded `ArrayQueue` backed by an unbounded
/// Treiber stack spill (`AtomicPtr<ReleaseNode>`) whose links store exposed addresses (`usize`)
/// for address-reuse provenance safety and whose consumer detaches the whole stack via a single
/// `swap(null)` (no concurrent per-node pops, strictly ABA-free, zero mutexes).
pub struct ReleaseQueue {
    fast: ArrayQueue<MappingRelease>,
    overflow: OverflowHead,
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
    /// Construct a queue with lock-free fast-path capacity `fast_cap` and lock-free overflow spill.
    pub fn new(fast_cap: usize) -> Self {
        Self {
            fast: ArrayQueue::new(fast_cap.max(1)),
            overflow: OverflowHead(AtomicPtr::new(core::ptr::null_mut())),
        }
    }

    /// Push `rel` without acquiring a mutex or performing any OS `munmap` syscall.
    pub fn push(&self, rel: MappingRelease) {
        if let Err(rel) = self.fast.push(rel) {
            let node = Box::into_raw(Box::new(ReleaseNode {
                release: rel,
                next: 0,
            }));
            let _ = node.expose_provenance();
            let mut head = self.overflow.0.load(Ordering::Relaxed);
            loop {
                // SAFETY: `node` is exclusively owned by this thread until the CAS publishes it.
                unsafe { (*node).next = head.addr() };
                match self.overflow.0.compare_exchange_weak(
                    head,
                    node,
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => break,
                    Err(actual) => head = actual,
                }
            }
        }
    }

    /// Drain every release currently queued in both the fast ring and the lock-free overflow
    /// stack. Detaching the entire overflow stack with a single `swap(null)` avoids concurrent
    /// per-node pops and is strictly ABA-free. Returns `true` if at least one release was drained.
    pub fn drain_all(&self) -> bool {
        let mut drained = false;
        loop {
            let mut progress = false;
            while let Some(rel) = self.fast.pop() {
                progress = true;
                drained = true;
                drop(rel);
            }
            if !self.overflow.0.load(Ordering::Acquire).is_null() {
                let head = self
                    .overflow
                    .0
                    .swap(core::ptr::null_mut(), Ordering::AcqRel);
                if !head.is_null() {
                    progress = true;
                    drained = true;
                    drop(NodeChain(head));
                }
            }
            if !progress {
                return drained;
            }
        }
    }
}

impl Drop for ReleaseQueue {
    fn drop(&mut self) {
        let _ = self.drain_all();
    }
}

/// Shared per-segment retirement tracker attached to a segment and all of its file-backed
/// mappings. Once the segment is unlinked during eviction, its size is recorded here and
/// subtracted from `allocated_bytes` exactly once when the very last mapping (and segment) drops.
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

    /// Record the byte size of an unlinked segment to subtract when the last reference drops.
    pub fn mark_unlinked(&self, bytes: u64) {
        self.unlinked_bytes.store(bytes, Ordering::Release);
    }
}

impl Drop for SegmentDiskRetirement {
    fn drop(&mut self) {
        let bytes = self.unlinked_bytes.swap(0, Ordering::AcqRel);
        if bytes > 0 {
            let _ = self
                .allocated_bytes
                .try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                    Some(cur.saturating_sub(bytes))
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
/// bytes, releases any shared [`SegmentDiskRetirement`] reference, and only then flips its
/// internal `drained` completion flag.
#[derive(Debug)]
pub struct MappingRelease {
    /// Owned executable mapping dropped by a background job, `close`, or cache drop — never on a
    /// worker thread.
    pub mapping: Option<ExecutableMapping>,
    /// Segment id (for diagnostics; `0` for anonymous copied mappings).
    pub segment_id: u64,
    copied_ledger: Option<CopiedLedgerRelease>,
    disk_retirement: Option<Arc<SegmentDiskRetirement>>,
    pub(crate) drained: Arc<AtomicBool>,
}

impl Drop for MappingRelease {
    fn drop(&mut self) {
        // Discharge the OS mapping, ledger reservation, and disk retirement BEFORE setting
        // `drained = true` so `close()` observes completion only after all cleanup has run.
        drop(self.mapping.take());
        drop(self.copied_ledger.take());
        drop(self.disk_retirement.take());
        self.drained.store(true, Ordering::Release);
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
    drained: Arc<AtomicBool>,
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
    /// `release_queue`, retaining `disk_retirement` so evicted disk bytes are returned once the
    /// last mapping of that segment drops.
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
            drained: Arc::new(AtomicBool::new(false)),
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
            drained: Arc::new(AtomicBool::new(false)),
            release_queue,
        }
    }

    /// Flag flipped to `true` once this mapping's deferred release has been drained and unmapped.
    pub(crate) fn drained_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.drained)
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
            drained: Arc::clone(&self.drained),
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

    /// The executable function pointer of `entry`, one of this kernel's [`Self::entries`].
    ///
    /// # Panics
    /// Panics if `entry.offset` is outside `self.code_len` or `self.mapping.mapped_len()`.
    #[inline]
    pub fn entry_ptr(&self, entry: &EntryRef) -> *const u8 {
        let offset = entry.offset as usize;
        if offset >= self.code_len || offset >= self.mapping.mapped_len() {
            entry_offset_oob(offset, self.code_len, self.mapping.mapped_len());
        }
        // SAFETY: `offset < self.mapping.mapped_len()`, and `self.mapping` holds the whole blob
        // live for at least as long as `self` lives.
        unsafe { self.mapping.base_ptr().add(offset) }
    }
}

#[cold]
#[inline(never)]
fn entry_offset_oob(offset: usize, code_len: usize, mapped_len: usize) -> ! {
    panic!("entry offset {offset} out of bounds for code_len={code_len} mapped_len={mapped_len}");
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
    pub fn publish_kernel(&self, mut kernel: LoadedKernel) {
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

    #[test]
    fn treiber_overflow_concurrent_push_and_drain_drops_every_release() {
        let q = Arc::new(ReleaseQueue::new(4));
        let threads = 4usize;
        let per_thread = 512usize;
        let flags: Arc<Vec<Arc<AtomicBool>>> = Arc::new(
            (0..threads * per_thread)
                .map(|_| Arc::new(AtomicBool::new(false)))
                .collect(),
        );
        let mut handles = Vec::with_capacity(threads);
        for t in 0..threads {
            let q = Arc::clone(&q);
            let flags = Arc::clone(&flags);
            handles.push(std::thread::spawn(move || {
                for i in 0..per_thread {
                    let idx = t * per_thread + i;
                    q.push(MappingRelease {
                        mapping: None,
                        segment_id: idx as u64,
                        copied_ledger: None,
                        disk_retirement: None,
                        drained: Arc::clone(&flags[idx]),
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
            flags.iter().all(|f| f.load(Ordering::Acquire)),
            "every release pushed across fast ring and Treiber overflow must be drained"
        );
        assert!(!q.drain_all(), "queue must be empty after drain_all");
    }

    #[test]
    fn node_chain_unwind_from_panicking_ledger_still_drops_remaining_overflow_nodes() {
        use core::sync::atomic::AtomicUsize;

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
        // Occupy fast ring slot 0 with a benign release, then spill 5 nodes onto overflow.
        let fast_flag = Arc::new(AtomicBool::new(false));
        q.push(MappingRelease {
            mapping: None,
            segment_id: 0,
            copied_ledger: None,
            disk_retirement: None,
            drained: Arc::clone(&fast_flag),
        });
        let mut flags = Vec::new();
        for i in 1..=5u64 {
            let f = Arc::new(AtomicBool::new(false));
            q.push(MappingRelease {
                mapping: None,
                segment_id: i,
                copied_ledger: Some(CopiedLedgerRelease {
                    ledger: Arc::clone(&ledger) as Arc<dyn Ledger>,
                    bytes: 64,
                }),
                disk_retirement: None,
                drained: Arc::clone(&f),
            });
            flags.push(f);
        }

        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = q.drain_all();
        }));
        assert!(res.is_err(), "expected simulated Ledger::release panic");
        assert!(fast_flag.load(Ordering::Acquire));
        assert_eq!(
            ledger.released.load(Ordering::Relaxed),
            5 * 64,
            "every overflow node's ledger bytes must be released even after a panic mid-chain"
        );
        // The 4 non-panicking nodes ran `MappingRelease::drop` to completion.
        let completed = flags.iter().filter(|f| f.load(Ordering::Acquire)).count();
        assert_eq!(completed, 4);
    }
}
