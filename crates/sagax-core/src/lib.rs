//! Core types, error definitions, and host plug traits for `sagax`.
//!
//! This crate defines the database-neutral contract between a host database and
//! the query compilation engine: typed values, schema metadata, dialect
//! functions, memory ledger accounting, job nudges, spill storage, and
//! execution counters.

pub mod cycles;
pub mod error;
pub mod hash;
pub mod plugs;
pub mod types;
pub mod vector;

pub use cycles::{SampleCounts, counter_hz, cycles};
pub use error::{Result, SagaxError};
pub use hash::{HASH_SECRETS, HASH_SEED, HASH_START, NULL_WORD, hash_bytes, hash_word};
pub use plugs::{
    CappedLedger, Catalog, CollectionSchema, CustomScalarFn, Dialect, FieldSchema, FuncMeta,
    IndexSchema, JobNotifier, KeyBounds, KeyRanker, KeyWriter, Ledger, MemoryCatalog, MemoryGrant,
    MemorySpillStore, NoopNotifier, OpCounters, RankKind, RunStats, ScanBound, ScanRange,
    SpillHandle, SpillStore, StandardDialect, UnlimitedLedger, VectorAdapter, check_engine_order,
    default_encode_sort_key, engine_equals, eval_columns_via_vector, f64_order_word,
    i64_order_word, sort_cmp_column, sort_cmp_column_scalar, std_func,
};
pub use types::{
    AggregateKind, CollectionId, CostClass, DataType, Digest32, FieldId, FuncId, HostStepId,
    IndexId, JsonValue, NullOrder, ParamValue, ScalarValue, SimdTier, SortDir, SourceId,
};

/// Bytecode format version encoded into every plan key and `.sgax` record.
pub const BYTECODE_VERSION: u32 = 2;

/// Code generation epoch encoded into every native code tag.
pub const CODEGEN_EPOCH: u32 = 9;

/// `.sgax` segment file format version a build writes.
pub const SGAX_FORMAT_VERSION: u32 = 2;

/// Oldest `.sgax` segment format version a build still reads: its records keep their bytecode and
/// lose their code.
pub const SGAX_OLDEST_FORMAT_VERSION: u32 = 1;
