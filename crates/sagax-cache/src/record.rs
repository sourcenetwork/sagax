//! Cached plan record, kovan atomic native-code slot, and deferred mapping release.
//!
//! `SegmentMapping`'s destructor NEVER performs a `munmap` syscall because kovan
//! may reclaim values on a worker thread. Instead, dropping `SegmentMapping` moves
//! its owned `ExecutableMapping` onto a lock-free `ArrayQueue`, and a background job
//! (or `close` / cache drop) drops it and returns any ledger and disk cap bytes.

use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use kovan::AtomOption;
use kovan_queue::array_queue::ArrayQueue;
use sagax_core::{Dialect, Digest32, SampleCounts};
use sagax_data::LayoutRegistry;
use sagax_data::native::{InputForm, NativePlan};
use sagax_jit::{CodeTag, CompiledPlan, ExecutableMapping, KernelClass};
use sagax_plan::PlanKey;
use sagax_vm::BytecodeProgram;

use crate::gate::infer_multi_filter_terms;

/// Deferred unmap descriptor queued when the last reference to a [`SegmentMapping`] drops.
#[derive(Debug)]
pub struct MappingRelease {
    /// Owned executable mapping dropped by a background job, `close`, or cache drop — never on a
    /// worker thread.
    pub mapping: Option<ExecutableMapping>,
    /// Segment id (for disk accounting; `0` for anonymous copied mappings).
    pub segment_id: u64,
    /// Anonymous copied bytes reserved on the cache ledger (`0` for file-backed mappings).
    pub copied_reserved_bytes: usize,
    /// Allocated file bytes released back to the disk cap once unmapped (`0` for copied memory).
    pub disk_bytes_to_release: u64,
    /// Set to `true` after `drain_releases` has unmapped `mapping` and returned its ledger bytes.
    pub(crate) drained: Arc<AtomicBool>,
}

/// Shared executable mapping owner keeping mapped segment pages alive while any
/// [`LoadedKernel`] or kovan guard references them.
pub struct SegmentMapping {
    base_ptr: usize,
    mapping: Option<ExecutableMapping>,
    segment_id: u64,
    copied_reserved_bytes: usize,
    disk_bytes: AtomicU64,
    drained: Arc<AtomicBool>,
    release_queue: Arc<ArrayQueue<MappingRelease>>,
}

impl core::fmt::Debug for SegmentMapping {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SegmentMapping")
            .field("base_ptr", &self.base_ptr)
            .field("segment_id", &self.segment_id)
            .field("copied_reserved_bytes", &self.copied_reserved_bytes)
            .finish_non_exhaustive()
    }
}

impl SegmentMapping {
    /// Wrap an owned [`ExecutableMapping`] whose deferred drop is handled by `release_queue`.
    pub fn new(
        mapping: ExecutableMapping,
        segment_id: u64,
        release_queue: Arc<ArrayQueue<MappingRelease>>,
    ) -> Self {
        Self::new_with_copied(mapping, segment_id, 0, release_queue)
    }

    /// Wrap an owned [`ExecutableMapping`], tracking exact ledger-reserved bytes for `Copied` mappings.
    pub fn new_with_copied(
        mapping: ExecutableMapping,
        segment_id: u64,
        copied_reserved_bytes: usize,
        release_queue: Arc<ArrayQueue<MappingRelease>>,
    ) -> Self {
        let base_ptr = mapping.as_ptr() as usize;
        Self {
            base_ptr,
            mapping: Some(mapping),
            segment_id,
            copied_reserved_bytes,
            disk_bytes: AtomicU64::new(0),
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

    /// Record how many allocated segment file bytes should be freed once this mapping drops
    /// (called when the segment is unlinked during eviction).
    pub fn mark_unlinked_disk_bytes(&self, bytes: u64) {
        self.disk_bytes.store(bytes, Ordering::Release);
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
            copied_reserved_bytes: self.copied_reserved_bytes,
            disk_bytes_to_release: self.disk_bytes.load(Ordering::Acquire),
            drained: Arc::clone(&self.drained),
        };
        if let Err(dropped) = self.release_queue.push(release) {
            // If the bounded release queue is full (extremely rare), never invoke `munmap` on a
            // worker thread; keep the mapping alive rather than performing a syscall here.
            core::mem::forget(dropped.mapping);
            dropped.drained.store(true, Ordering::Release);
        }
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
    #[inline]
    pub fn entry_ptr(&self, entry: &EntryRef) -> *const u8 {
        // SAFETY: an entry's offset lies inside the blob (checked when the table is decoded or
        // compiled), and the mapping holds the whole blob for as long as `self` lives.
        unsafe { self.mapping.base_ptr().add(entry.offset as usize) }
    }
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
