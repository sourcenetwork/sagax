//! Shared lock-free query cache, `.sgax` segment persistence, crash recovery,
//! and bounded disk/memory eviction.
//!
//! Workers only perform wait-free lookups (`QueryCache::lookup`) and push jobs
//! onto a bounded `kovan_queue::array_queue::ArrayQueue`. Every index mutation,
//! compile, file I/O, mapping, and unmapping executes inside `run_job()`.

pub mod cache;
pub mod config;
pub mod dissemination;
pub mod gate;
pub mod record;
pub mod sgax_file;
pub mod store;

pub use cache::{CacheJob, CacheMetrics, CloseOutcome, JobStatus, QueryCache};
pub use config::{CacheConfig, CacheConfigBuilder, DirCacheBuilder, MemCacheBuilder};
pub use dissemination::{
    ArtifactOrigin, FnPlanCallback, PLAN_ARTIFACT_MAGIC, PLAN_ARTIFACT_VERSION, PlanArtifact,
    PlanDisseminationCallback, PlanEvent, PlanEventKind,
};
pub use gate::{
    COMPILE_NS_SEED, Gate, NativeEntry, StageInput, infer_multi_filter_terms, infer_tagged_decode,
    measured_entries, select_native, stage_inputs, table_for,
};
pub use record::{
    DiskCodeLoc, EntryRef, LoadedKernel, MappingRelease, PlanCode, PlanRecord, RecordPins,
    ReleaseQueue, RunCounts, SegmentDiskRetirement, SegmentMapping, entries_match_plan,
};
pub use sgax_file::{
    FileOps, OsFileOps, SegmentHeader, SegmentRecord, parse_segment_filename, segment_filename,
};
pub use store::SegmentStore;
