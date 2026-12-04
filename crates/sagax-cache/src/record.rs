//! Cached plan record, kovan atomic native-code slot, and deferred mapping release.
//!
//! `SegmentMapping`'s destructor NEVER performs a `munmap` syscall because kovan
//! may reclaim values on a worker thread. Instead, dropping `SegmentMapping` pushes
//! the raw `(ptr, len, segment_id, allocated_bytes)` descriptor onto a lock-free
//! `ArrayQueue`, and a background job unmaps it and returns the disk cap bytes.

use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use kovan::AtomOption;
use kovan_queue::array_queue::ArrayQueue;
use sagax_core::{Dialect, Digest32};
use sagax_data::LayoutRegistry;
use sagax_jit::{CodeTag, KernelClass};
use sagax_plan::PlanKey;
use sagax_vm::BytecodeProgram;

/// Deferred unmap descriptor queued when the last reference to a [`SegmentMapping`] drops.
#[derive(Clone, Copy, Debug)]
pub struct MappingRelease {
    /// Base pointer of the mapping (`null` if dummy/no-op).
    pub ptr: usize,
    /// Mapped byte length.
    pub mapped_len: usize,
    /// Segment id (for disk accounting; `0` for anonymous copied mappings).
    pub segment_id: u64,
    /// Anonymous copied bytes reserved on the cache ledger (`0` for file-backed mappings).
    pub copied_reserved_bytes: usize,
    /// Allocated file bytes released back to the disk cap once unmapped (`0` for copied memory).
    pub disk_bytes_to_release: u64,
}

/// Shared executable mapping owner keeping mapped segment pages alive while any
/// [`LoadedKernel`] or kovan guard references them.
pub struct SegmentMapping {
    ptr: usize,
    mapped_len: usize,
    segment_id: u64,
    copied_reserved_bytes: usize,
    disk_bytes: AtomicU64,
    release_queue: Arc<ArrayQueue<MappingRelease>>,
}

impl core::fmt::Debug for SegmentMapping {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SegmentMapping")
            .field("ptr", &self.ptr)
            .field("mapped_len", &self.mapped_len)
            .field("segment_id", &self.segment_id)
            .field("copied_reserved_bytes", &self.copied_reserved_bytes)
            .finish_non_exhaustive()
    }
}

impl SegmentMapping {
    /// Wrap a raw mapping pointer and length owned by `release_queue`.
    pub fn new(
        ptr: *const u8,
        mapped_len: usize,
        segment_id: u64,
        release_queue: Arc<ArrayQueue<MappingRelease>>,
    ) -> Self {
        Self::new_with_copied(ptr, mapped_len, segment_id, 0, release_queue)
    }

    /// Wrap a raw mapping pointer, tracking exact ledger-reserved bytes for `Copied` mappings.
    pub fn new_with_copied(
        ptr: *const u8,
        mapped_len: usize,
        segment_id: u64,
        copied_reserved_bytes: usize,
        release_queue: Arc<ArrayQueue<MappingRelease>>,
    ) -> Self {
        Self {
            ptr: ptr as usize,
            mapped_len,
            segment_id,
            copied_reserved_bytes,
            disk_bytes: AtomicU64::new(0),
            release_queue,
        }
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
        self.ptr as *const u8
    }
}

impl Drop for SegmentMapping {
    fn drop(&mut self) {
        let release = MappingRelease {
            ptr: self.ptr,
            mapped_len: self.mapped_len,
            segment_id: self.segment_id,
            copied_reserved_bytes: self.copied_reserved_bytes,
            disk_bytes_to_release: self.disk_bytes.load(Ordering::Acquire),
        };
        if self.release_queue.push(release).is_err() {
            // If the bounded release queue is full (extremely rare), we still leak nothing
            // dangerous: a process-exit or explicit drain handles remaining items; never syscall on worker!
        }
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
    /// Kernel class.
    pub kernel_class: KernelClass,
    /// Whether `code_digest` has been verified in this process.
    pub verified: bool,
}

/// Live executable native kernel published into [`PlanRecord::native_slot`].
#[derive(Clone, Debug)]
pub struct LoadedKernel {
    /// Reference-counted segment mapping keeping the underlying pages live.
    pub mapping: Arc<SegmentMapping>,
    /// Offset in bytes inside `mapping` where this kernel's entrypoint resides.
    pub entry_offset: usize,
    /// Machine code length.
    pub code_len: usize,
    /// Verified code tag.
    pub tag: CodeTag,
    /// Kernel class.
    pub class: KernelClass,
}

impl LoadedKernel {
    /// Compute the executable function pointer for this loaded kernel.
    #[inline]
    pub fn entry_ptr(&self) -> *const u8 {
        unsafe { self.mapping.base_ptr().add(self.entry_offset) }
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

/// Shared record representing one compiled/interpreted query plan in the query cache.
#[derive(Debug)]
pub struct PlanRecord {
    /// Full canonical lookup key.
    pub key: PlanKey,
    /// Canonical plan bytes.
    pub plan_bytes: Box<[u8]>,
    /// Verified bytecode program shared across all workers.
    pub program: Arc<BytecodeProgram>,
    /// Accounted memory footprint of this record in bytes.
    pub memory_bytes: usize,
    /// Whether this record currently resides in the shared `HopscotchMap`.
    pub in_index: AtomicBool,
    /// Flag set by the first worker requesting native compilation (or permanently on rejection/I/O error).
    pub compile_requested: AtomicBool,
    /// Single-flight gate set before invoking the native JIT compiler so a plan compiles at most once.
    pub compile_started: AtomicBool,
    /// Cumulative number of query executions.
    pub use_count: AtomicU64,
    /// Cumulative number of rows processed in the interpreter.
    pub rows_processed: AtomicU64,
    /// Estimated cumulative interpreter time in nanoseconds.
    pub interp_cost_ns: AtomicU64,
    /// The cache epoch a worker read when a query of this record finished, for coldest-record
    /// eviction.
    pub last_used_tick: AtomicU64,
    /// Snapshots the key names, set once by whoever makes the record (see [`PlanRecord::pin`]).
    pins: OnceLock<RecordPins>,
    /// Optional disk location of persisted native code awaiting verification/loading.
    pub disk_loc: AtomOption<DiskCodeLoc>,
    /// Optional live executable native kernel slot.
    pub native_slot: AtomOption<LoadedKernel>,
}

impl PlanRecord {
    /// Construct a new un-indexed [`PlanRecord`] for `key`, `plan_bytes`, and `program`.
    pub fn new(
        key: PlanKey,
        plan_bytes: Box<[u8]>,
        program: Arc<BytecodeProgram>,
        bytecode_len: usize,
    ) -> Self {
        let memory_bytes =
            key.as_bytes().len() + plan_bytes.len() + bytecode_len + core::mem::size_of::<Self>();
        Self {
            key,
            plan_bytes,
            program,
            memory_bytes,
            in_index: AtomicBool::new(false),
            compile_requested: AtomicBool::new(false),
            compile_started: AtomicBool::new(false),
            use_count: AtomicU64::new(0),
            rows_processed: AtomicU64::new(0),
            interp_cost_ns: AtomicU64::new(0),
            last_used_tick: AtomicU64::new(0),
            pins: OnceLock::new(),
            disk_loc: AtomOption::none(),
            native_slot: AtomOption::none(),
        }
    }

    /// Pin the snapshots this record's key names. The first call wins: a later one (another worker
    /// preparing the same plan) is ignored, and both name the same digests.
    pub fn pin(&self, dialect: &Arc<dyn Dialect>, layouts: &Arc<LayoutRegistry>) {
        if self.pins.get().is_none() {
            let _ = self.pins.set(RecordPins {
                dialect: Arc::clone(dialect),
                layouts: Arc::clone(layouts),
            });
        }
    }

    /// The pinned snapshots, or `None` for a record recovered from disk that no `prepare` has pinned.
    #[inline]
    pub fn pins(&self) -> Option<&RecordPins> {
        self.pins.get()
    }

    /// Record local run statistics once at query completion; `tick` is the cache epoch the worker
    /// read.
    pub fn record_run(&self, rows: u64, est_ns: u64, tick: u64) {
        self.use_count.fetch_add(1, Ordering::Relaxed);
        self.rows_processed.fetch_add(rows, Ordering::Relaxed);
        self.interp_cost_ns.fetch_add(est_ns, Ordering::Relaxed);
        self.last_used_tick.store(tick, Ordering::Relaxed);
    }

    /// Try to claim the single in-flight compile request for this record.
    pub fn try_claim_compile(&self) -> bool {
        self.compile_requested
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }

    /// Release the compile request flag (only when a job queue push dropped the request).
    pub fn release_compile_claim(&self) {
        self.compile_requested.store(false, Ordering::Release);
    }

    /// Claim the exclusive compile execution slot so only one job ever invokes the JIT compiler.
    pub fn try_start_compile(&self) -> bool {
        self.compile_started
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }
}
