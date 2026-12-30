//! Error types for the `sagax` query compilation engine.

use thiserror::Error;

/// Unified result type returned by `sagax` operations.
pub type Result<T> = core::result::Result<T, SagaxError>;

/// Structured error enum covering all public and internal `sagax` failures.
///
/// `Clone`: a run that failed returns the same error again on every later call.
#[derive(Debug, Clone, Error)]
#[non_exhaustive]
pub enum SagaxError {
    /// Plan encoding or decoding failed due to malformed or truncated bytes.
    #[error("invalid canonical plan encoding: {0}")]
    InvalidPlan(String),

    /// Type checking rejected the query plan.
    #[error("plan type error: {0}")]
    TypeCheck(String),

    /// A parameter value did not match the plan's declared parameter slot or type.
    #[error("parameter mismatch at slot {slot}: {reason}")]
    ParamMismatch {
        /// Parameter slot index.
        slot: u16,
        /// Explanation of the mismatch.
        reason: String,
    },

    /// Bytecode failed structural verification before execution.
    #[error("bytecode verification failed: {0}")]
    BytecodeVerify(String),

    /// Row layout specification or decoding failed.
    #[error("layout decode error: {0}")]
    Layout(String),

    /// Column batch shape or buffer length violated the Arrow-compatible contract.
    #[error("column batch error: {0}")]
    ColumnBatch(String),

    /// Arithmetic, cast, or dialect function evaluation failed.
    #[error("execution error: {0}")]
    Execution(String),

    /// Host memory ledger denied an allocation grant.
    #[error("memory budget exceeded: requested {requested} bytes, available {available} bytes")]
    MemoryBudgetExceeded {
        /// Requested bytes.
        requested: usize,
        /// Available bytes reported by the ledger.
        available: usize,
    },

    /// Spill storage operation failed.
    #[error("spill error: {0}")]
    Spill(String),

    /// Host step or input protocol violation.
    #[error("protocol error: {0}")]
    Protocol(String),

    /// An execution knob is outside its range, for example a `chunk_cap` of 0 or above 1,024.
    #[error("invalid execution knobs: {0}")]
    InvalidKnobs(String),

    /// Cache configuration is invalid.
    #[error("invalid cache configuration: {0}")]
    InvalidCacheConfig(String),

    /// Cache directory is already locked by another process.
    #[error("cache directory is locked by another process: {0}")]
    DirectoryLocked(String),

    /// The engine or its cache was closed: its directory lock is released and it runs nothing.
    #[error("the query cache is closed")]
    CacheClosed,

    /// Cache file I/O or mapping error.
    #[error("cache I/O error: {0}")]
    CacheIo(String),

    /// Cache segment or record integrity check failed.
    #[error("cache integrity check failed: {0}")]
    CacheCorrupt(String),

    /// Cranelift rejected a kernel (for example due to relocations or trap sites).
    #[error("native compilation rejected: {0}")]
    JitRejected(String),

    /// Executable memory loading failed.
    #[error("native code load failed: {0}")]
    JitLoad(String),

    /// Requested capability is not available on this target or feature set.
    #[error("unsupported operation: {0}")]
    Unsupported(String),
}
