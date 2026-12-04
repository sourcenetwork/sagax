//! `sagax`: a pluggable, thread-per-core vectorized and Cranelift-compiled
//! query execution engine.
//!
//! # Embedding model
//! - Build one [`Engine`] per database via [`Engine::builder`].
//! - Create one [`Workspace`] per worker thread via [`Engine::workspace`].
//! - Workers call [`Engine::prepare`], [`PreparedPlan::start`], and [`QueryRun::resume`]
//!   touching memory only and never blocking, locking, or mutating the shared index.
//! - A [`PreparedPlan`] and the [`QueryRun`] started from it borrow the [`Engine`] and the plan, so
//!   a run on a record the handle lends clones none of the engine, program, dialect, layout,
//!   fallback, key-bound, ledger or spill handles, and its blocking states borrow the ledger and
//!   spill too. The shared writes that remain are the record's use counters and last-used epoch at
//!   the end of a run, the record's reference count when a plan is prepared and dropped, the queue
//!   push for a record not yet in the index, once per record the native flag and the compile or
//!   verify push, the mapping count of a native kernel a run executes, and, once per plan handle
//!   whose record is not the indexed one, a cache lookup that stores the indexed record in the
//!   handle (one reference-count write, once per plan handle, once per thread when several make
//!   that first start at the same time, and again for each clone; a start that finds another thread
//!   storing it runs that once on its own reference and environment handles; runs borrow the stored
//!   record after that). A start whose record is in the index, or settled in the handle and still
//!   in the index, writes nothing shared for the record it runs. A handle whose settled record a
//!   memory trim removed looks the plan up on each start and runs the shared record it finds
//!   through an owned reference (a reference-count write for the record and one handle clone per
//!   environment part, per start); it queues its own record when the index holds none.
//!   [`PreparedPlan::keep`] makes an owned [`KeptPlan`] for a plan a host holds beyond that
//!   borrow (a subscription), which may move between threads.
//! - Each [`Workspace`] counts its own plan lookups ([`Workspace::metrics`]); [`Engine::metrics`]
//!   reports what background jobs see.
//! - Background threads call [`Engine::run_job`] to insert records, compile native
//!   kernels, persist `.sgax` segments, verify disk code, and unmap retired segments.
//! - Hosts can `use sagax::prelude::*;` to import the whole public surface at once, see [`prelude`].

mod dissemination;
pub mod engine;
#[cfg(test)]
mod epoch_tests;
mod run;
#[cfg(test)]
mod run_count_tests;
mod settled;
mod single_doc;
#[cfg(test)]
mod tier_switch_tests;

pub use engine::{
    Engine, Engine as SagaxEngine, EngineBuilder, EngineMetricsSnapshot, KeptPlan, PreparedPlan,
    ShadowConfig, Workspace, WorkspaceMetrics,
};
pub use run::QueryRun;

// Re-export core public APIs so host crates depend only on `sagax`.
pub use sagax_cache as cache;
pub use sagax_cache::{
    ArtifactOrigin, CacheConfig, CacheMetrics, FileOps, FnPlanCallback, OsFileOps,
    PLAN_ARTIFACT_MAGIC, PLAN_ARTIFACT_VERSION, PlanArtifact, PlanDisseminationCallback, PlanEvent,
    PlanEventKind, PlanRecord, SegmentHeader, SegmentRecord,
};
pub use sagax_core::vector::{
    ArgVec, BitsRef, ByteArena, CmpOut, ColRef, NumIn, OutSlots, OutVec, OverflowOp, PrimError,
    PrimErrorKind, ScalarScratch, Sel, SelOut, word_at,
};
pub use sagax_core::{
    AggregateKind, BYTECODE_VERSION, CODEGEN_EPOCH, CappedLedger, Catalog, CollectionId,
    CollectionSchema, CostClass, DataType, Dialect, Digest32, FieldId, FieldSchema, FuncId,
    FuncMeta, HASH_SECRETS, HASH_SEED, HASH_START, HostStepId, IndexId, IndexSchema, JobNotifier,
    JsonValue, KeyBounds, KeyRanker, KeyWriter, Ledger, MemoryCatalog, MemoryGrant,
    MemorySpillStore, NULL_WORD, NoopNotifier, NullOrder, OpCounters, ParamValue, RankKind, Result,
    RunStats, SGAX_FORMAT_VERSION, SagaxError, ScalarValue, ScanBound, ScanRange, SimdTier,
    SortDir, SourceId, SpillHandle, SpillStore, StandardDialect, UnlimitedLedger,
    default_encode_sort_key, f64_order_word, hash_bytes, hash_word, i64_order_word,
    sort_cmp_column, sort_cmp_column_scalar, std_func,
    FuncMeta, HostStepId, IndexId, IndexSchema, JobNotifier, JsonValue, KeyBounds, KeyRanker,
    KeyWriter, Ledger, MemoryCatalog, MemoryGrant, MemorySpillStore, NoopNotifier, NullOrder,
    OpCounters, ParamValue, RankKind, Result, RunStats, SGAX_FORMAT_VERSION, SagaxError,
    ScalarValue, ScanBound, ScanRange, SimdTier, SortDir, SourceId, SpillHandle, SpillStore,
    StandardDialect, UnlimitedLedger, check_engine_order, default_encode_sort_key, engine_equals,
    eval_columns_via_vector, f64_order_word, i64_order_word, sort_cmp_column,
    sort_cmp_column_scalar, std_func,
};
pub use sagax_data::{
    CellRef, CheckedBatch, ChunkArena, ColumnBatch, ColumnBufferRef, ColumnData, ColumnVector,
    DEFAULT_CHUNK_CAP, DataChunk, FallbackDecoder, FallbackRow, FieldEncoding, LayoutDecoder,
    LayoutEncoder, LayoutEncoding, LayoutField, LayoutId, LayoutRegistry, LayoutSpec, RowEntry,
    RowPage, RowRef, Rows, SelectionMode, SelectionVector, SortKeyEncoder, StringView,
    TaggedPartHeader, ValidityBitmap,
};
pub use sagax_jit as jit;
pub use sagax_jit::{
    CodeTag, ExecutableMapping, HelperTable, JitCompiler, KernelClass, LoadMode, NativeFilterTerm,
    NativeKeyKind, NativeTermKind, SegmentReservation, TaggedDecodeSpec,
    probe_load_mode_with_reason,
};
pub use sagax_plan::{
    AggSpec, BinaryOp, CanonicalPlanRef, DistanceMetric, Expr, JoinKind, ListPredKind, PlanBuilder,
    PlanKey, PlanNode, PlanSpec, ReferenceEvaluator, ReferenceHost, SetOpKind, SinkMode,
    SortKeySpec, TimeUnit, TypeChecker, TypedPlanInfo, UnaryOp, UnnestMode, decode_plan,
    encode_plan,
};
pub use sagax_simd::agg::{AggPrims, ExtF64, ExtI64, SumF64, SumInt, SumMixed};
pub use sagax_simd::gate as simd_gate;
pub use sagax_simd::hash::{RawView, ValidBits};
pub use sagax_simd::mixed::{IntCmp, rewrite_int_col};
pub use sagax_simd::text::{InTable, LikeShape};
pub use sagax_simd::{ArithKind, ArithOut, CmpKind, SimdTable, into_error as prim_error_into};
pub use sagax_vm::{
    BytecodeProgram, BytecodeVerifier, DocIdSink, DriverEnv, DriverScratch, HostStepRequest,
    KeySink, KeysRequest, MemoryRowSink, PageRequest, PipelineDriver, PlanLowerer, ResumeInput,
    RowSink, SinkStatus, Step, state::ExecutionKnobs, state::NativeHooks,
};

/// Re-exports the crate's entire public surface for a single glob import.
///
/// It is defined as the crate root itself, so it never drifts from it.
///
/// ```
/// use sagax::prelude::*;
///
/// let _engine: Option<SagaxEngine> = None;
/// let _cache: Option<CacheConfig> = None;
/// let _registry = LayoutRegistry::new();
/// let _catalog = MemoryCatalog::new(1);
/// let _sink = MemoryRowSink::new();
/// let _knobs = ExecutionKnobs::default();
/// let _table: Option<SimdTable> = None;
/// assert_eq!(DataType::Int64, DataType::Int64);
/// assert_eq!(CmpKind::Eq as u8, 0);
/// assert!(matches!(LoadMode::Copied, LoadMode::Copied));
/// assert!(matches!(
///     PlanNode::Scan {
///         collection: CollectionId(1),
///         projection: vec![FieldId(0)],
///         reverse: false,
///         include_meta: false,
///     },
///     PlanNode::Scan { .. }
/// ));
/// assert!(matches!(Expr::Column(0), Expr::Column(0)));
/// ```
pub mod prelude {
    pub use crate::*;
}
