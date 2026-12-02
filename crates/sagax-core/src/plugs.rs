//! Host plug traits: Catalog, Dialect, Ledger, JobNotifier, SpillStore, KeyBounds, and Counters.

use core::borrow::Borrow;
use core::cmp::Ordering;
use core::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

use rapidhash::RapidHashMap;

use crate::error::{Result, SagaxError};
use crate::types::{
    CollectionId, CostClass, DataType, Digest32, FieldId, FuncId, IndexId, JsonValue, NullOrder,
    ScalarValue, SortDir,
};

/// Schema metadata for a single field in a collection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FieldSchema {
    /// Stable field identifier within its collection.
    pub id: FieldId,
    /// Human-readable field name for diagnostics and explain output.
    pub name: String,
    /// Logical value type.
    pub data_type: DataType,
    /// Whether the field may contain null or missing values.
    pub nullable: bool,
}

/// Schema metadata for a host collection (table or document collection).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CollectionSchema {
    /// Collection identifier.
    pub id: CollectionId,
    /// Collection name for diagnostics.
    pub name: String,
    /// Ordered field definitions.
    pub fields: Vec<FieldSchema>,
}

impl CollectionSchema {
    /// Look up a field schema by [`FieldId`].
    pub fn field(&self, id: FieldId) -> Option<&FieldSchema> {
        self.fields.iter().find(|f| f.id == id)
    }
}

/// Schema metadata for a secondary or ordered index.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IndexSchema {
    /// Index identifier.
    pub id: IndexId,
    /// Owning collection identifier.
    pub collection: CollectionId,
    /// Index name for diagnostics.
    pub name: String,
    /// Ordered key fields stored in the index key.
    pub key_fields: Vec<FieldId>,
    /// Whether keys are unique per row.
    pub unique: bool,
}

/// Host catalog plug providing collection schemas, indexes, row estimates, and version.
pub trait Catalog: Send + Sync {
    /// Monotonic catalog version; any schema or index change bumps this value.
    fn version(&self) -> u64;

    /// Retrieve collection schema by identifier.
    fn collection(&self, id: CollectionId) -> Option<&CollectionSchema>;

    /// Retrieve index schema by identifier.
    fn index(&self, id: IndexId) -> Option<&IndexSchema>;

    /// Optional approximate row count used for planning hints.
    fn row_estimate(&self, id: CollectionId) -> Option<u64> {
        let _ = id;
        None
    }
}

/// In-memory reference [`Catalog`] implementation for hosts and tests.
#[derive(Clone, Debug, Default)]
pub struct MemoryCatalog {
    version: u64,
    collections: RapidHashMap<CollectionId, CollectionSchema>,
    indexes: RapidHashMap<IndexId, IndexSchema>,
    estimates: RapidHashMap<CollectionId, u64>,
}

impl MemoryCatalog {
    /// Create an empty catalog at `version`.
    pub fn new(version: u64) -> Self {
        Self {
            version,
            collections: RapidHashMap::default(),
            indexes: RapidHashMap::default(),
            estimates: RapidHashMap::default(),
        }
    }

    /// Register or replace a collection schema.
    pub fn insert_collection(&mut self, schema: CollectionSchema) {
        self.collections.insert(schema.id, schema);
    }

    /// Register or replace an index schema.
    pub fn insert_index(&mut self, schema: IndexSchema) {
        self.indexes.insert(schema.id, schema);
    }

    /// Set an approximate row count for `id`.
    pub fn set_row_estimate(&mut self, id: CollectionId, rows: u64) {
        self.estimates.insert(id, rows);
    }

    /// Bump the catalog version.
    pub fn bump_version(&mut self, version: u64) {
        self.version = version;
    }
}

impl Catalog for MemoryCatalog {
    fn version(&self) -> u64 {
        self.version
    }

    fn collection(&self, id: CollectionId) -> Option<&CollectionSchema> {
        self.collections.get(&id)
    }

    fn index(&self, id: IndexId) -> Option<&IndexSchema> {
        self.indexes.get(&id)
    }

    fn row_estimate(&self, id: CollectionId) -> Option<u64> {
        self.estimates.get(&id).copied()
    }
}

/// Metadata describing a host dialect scalar/vector function.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FuncMeta {
    /// Function identifier.
    pub id: FuncId,
    /// Human-readable function name.
    pub name: String,
    /// Expected argument types.
    pub arg_types: Vec<DataType>,
    /// Return value type.
    pub return_type: DataType,
    /// Cost hint for adaptive predicate reordering.
    pub cost: CostClass,
    /// True if evaluating this function on a row can fail with an execution error (prevents reordering across it).
    pub fallible: bool,
    /// True if null on any argument automatically propagates null without calling the function.
    pub strict_null: bool,
}

/// Host semantics plug defining scalar functions, null/coercion rules, ordering, and sort-key encoding.
pub trait Dialect: Send + Sync {
    /// Digest uniquely identifying this dialect's version and semantics.
    fn digest(&self) -> Digest32;

    /// Lookup signature and properties of function `id`.
    fn function_meta(&self, id: FuncId) -> Option<&FuncMeta>;

    /// Evaluate a dialect function on one row of arguments.
    fn eval_scalar(&self, id: FuncId, args: &[ScalarValue]) -> Result<ScalarValue>;

    /// Evaluate a dialect function over a batch of rows (default delegates row-by-row to `eval_scalar`).
    fn eval_vector(
        &self,
        id: FuncId,
        rows: &[&[ScalarValue]],
        out: &mut Vec<ScalarValue>,
    ) -> Result<()> {
        out.clear();
        out.reserve(rows.len());
        for args in rows {
            out.push(self.eval_scalar(id, args)?);
        }
        Ok(())
    }

    /// Compare two scalar values according to dialect ordering rules.
    fn compare(&self, a: &ScalarValue, b: &ScalarValue) -> Ordering {
        a.total_cmp(b)
    }

    /// Compare two values for equality according to strict or coercing dialect rules.
    fn equals(&self, a: &ScalarValue, b: &ScalarValue, coerce: bool) -> Option<bool> {
        if a.is_null() || b.is_null() {
            return None;
        }
        if !coerce {
            return Some(a == b);
        }
        match (a, b) {
            (ScalarValue::Int64(x), ScalarValue::Float64(y)) => Some((*x as f64) == *y),
            (ScalarValue::Float64(x), ScalarValue::Int64(y)) => Some(*x == (*y as f64)),
            _ => Some(a == b),
        }
    }
}

/// Standard built-in [`FuncId`] constants provided by [`StandardDialect`].
pub mod std_func {
    use crate::types::FuncId;

    /// `str_len(String) -> Int64`
    pub const STR_LEN: FuncId = FuncId(1);
    /// `str_lower(String) -> String`
    pub const STR_LOWER: FuncId = FuncId(2);
    /// `str_upper(String) -> String`
    pub const STR_UPPER: FuncId = FuncId(3);
    /// `str_concat(String, String) -> String`
    pub const STR_CONCAT: FuncId = FuncId(4);
    /// `abs_i64(Int64) -> Int64`
    pub const ABS_I64: FuncId = FuncId(5);
    /// `abs_f64(Float64) -> Float64`
    pub const ABS_F64: FuncId = FuncId(6);
    /// `strict_eq_json(Json, Json) -> Bool`
    pub const STRICT_EQ_JSON: FuncId = FuncId(7);
    /// `coalesce_i64(Int64, Int64) -> Int64`
    pub const COALESCE_I64: FuncId = FuncId(8);
    /// `checked_div_i64(Int64, Int64) -> Int64` (errors on division by zero or overflow)
    pub const CHECKED_DIV_I64: FuncId = FuncId(9);
}

/// Standard self-contained [`Dialect`] implementation used in tests and as a baseline host dialect.
#[derive(Clone, Debug)]
pub struct StandardDialect {
    digest: Digest32,
    funcs: RapidHashMap<FuncId, FuncMeta>,
}

impl Default for StandardDialect {
    fn default() -> Self {
        Self::new()
    }
}

impl StandardDialect {
    /// Construct a `StandardDialect` with all standard functions registered.
    pub fn new() -> Self {
        let mut funcs = RapidHashMap::default();
        let defs = [
            FuncMeta {
                id: std_func::STR_LEN,
                name: "str_len".to_owned(),
                arg_types: vec![DataType::String],
                return_type: DataType::Int64,
                cost: CostClass::Cheap,
                fallible: false,
                strict_null: true,
            },
            FuncMeta {
                id: std_func::STR_LOWER,
                name: "str_lower".to_owned(),
                arg_types: vec![DataType::String],
                return_type: DataType::String,
                cost: CostClass::Medium,
                fallible: false,
                strict_null: true,
            },
            FuncMeta {
                id: std_func::STR_UPPER,
                name: "str_upper".to_owned(),
                arg_types: vec![DataType::String],
                return_type: DataType::String,
                cost: CostClass::Medium,
                fallible: false,
                strict_null: true,
            },
            FuncMeta {
                id: std_func::STR_CONCAT,
                name: "str_concat".to_owned(),
                arg_types: vec![DataType::String, DataType::String],
                return_type: DataType::String,
                cost: CostClass::Medium,
                fallible: false,
                strict_null: true,
            },
            FuncMeta {
                id: std_func::ABS_I64,
                name: "abs_i64".to_owned(),
                arg_types: vec![DataType::Int64],
                return_type: DataType::Int64,
                cost: CostClass::Cheap,
                fallible: false,
                strict_null: true,
            },
            FuncMeta {
                id: std_func::ABS_F64,
                name: "abs_f64".to_owned(),
                arg_types: vec![DataType::Float64],
                return_type: DataType::Float64,
                cost: CostClass::Cheap,
                fallible: false,
                strict_null: true,
            },
            FuncMeta {
                id: std_func::STRICT_EQ_JSON,
                name: "strict_eq_json".to_owned(),
                arg_types: vec![DataType::Json, DataType::Json],
                return_type: DataType::Bool,
                cost: CostClass::Medium,
                fallible: false,
                strict_null: true,
            },
            FuncMeta {
                id: std_func::COALESCE_I64,
                name: "coalesce_i64".to_owned(),
                arg_types: vec![DataType::Int64, DataType::Int64],
                return_type: DataType::Int64,
                cost: CostClass::Cheap,
                fallible: false,
                strict_null: false,
            },
            FuncMeta {
                id: std_func::CHECKED_DIV_I64,
                name: "checked_div_i64".to_owned(),
                arg_types: vec![DataType::Int64, DataType::Int64],
                return_type: DataType::Int64,
                cost: CostClass::Cheap,
                fallible: true,
                strict_null: true,
            },
        ];
        for meta in defs {
            funcs.insert(meta.id, meta);
        }
        Self {
            digest: Digest32::of(b"sagax-standard-dialect-v1"),
            funcs,
        }
    }

    /// Register or override a custom function in this dialect instance.
    pub fn register(&mut self, meta: FuncMeta) {
        self.funcs.insert(meta.id, meta);
    }
}

impl Dialect for StandardDialect {
    fn digest(&self) -> Digest32 {
        self.digest
    }

    fn function_meta(&self, id: FuncId) -> Option<&FuncMeta> {
        self.funcs.get(&id)
    }

    fn eval_scalar(&self, id: FuncId, args: &[ScalarValue]) -> Result<ScalarValue> {
        let meta = self
            .funcs
            .get(&id)
            .ok_or_else(|| SagaxError::Execution(format!("unknown dialect function {:?}", id)))?;
        if args.len() != meta.arg_types.len() {
            return Err(SagaxError::Execution(format!(
                "function {} expected {} arguments, got {}",
                meta.name,
                meta.arg_types.len(),
                args.len()
            )));
        }
        if meta.strict_null && args.iter().any(ScalarValue::is_null) {
            return Ok(ScalarValue::Null);
        }
        match id {
            std_func::STR_LEN => match &args[0] {
                ScalarValue::String(s) => Ok(ScalarValue::Int64(s.len() as i64)),
                other => Err(SagaxError::Execution(format!(
                    "str_len invalid arg {other:?}"
                ))),
            },
            std_func::STR_LOWER => match &args[0] {
                ScalarValue::String(s) => Ok(ScalarValue::String(s.to_lowercase())),
                other => Err(SagaxError::Execution(format!(
                    "str_lower invalid arg {other:?}"
                ))),
            },
            std_func::STR_UPPER => match &args[0] {
                ScalarValue::String(s) => Ok(ScalarValue::String(s.to_uppercase())),
                other => Err(SagaxError::Execution(format!(
                    "str_upper invalid arg {other:?}"
                ))),
            },
            std_func::STR_CONCAT => match (&args[0], &args[1]) {
                (ScalarValue::String(a), ScalarValue::String(b)) => {
                    let mut out = String::with_capacity(a.len() + b.len());
                    out.push_str(a);
                    out.push_str(b);
                    Ok(ScalarValue::String(out))
                }
                other => Err(SagaxError::Execution(format!(
                    "str_concat invalid args {other:?}"
                ))),
            },
            std_func::ABS_I64 => match args[0] {
                ScalarValue::Int64(v) => v
                    .checked_abs()
                    .map(ScalarValue::Int64)
                    .ok_or_else(|| SagaxError::Execution("abs_i64 overflow".to_owned())),
                ref other => Err(SagaxError::Execution(format!(
                    "abs_i64 invalid arg {other:?}"
                ))),
            },
            std_func::ABS_F64 => match args[0] {
                ScalarValue::Float64(v) => Ok(ScalarValue::Float64(v.abs())),
                ref other => Err(SagaxError::Execution(format!(
                    "abs_f64 invalid arg {other:?}"
                ))),
            },
            std_func::STRICT_EQ_JSON => match (&args[0], &args[1]) {
                (ScalarValue::Json(a), ScalarValue::Json(b)) => Ok(ScalarValue::Bool(a == b)),
                other => Err(SagaxError::Execution(format!(
                    "strict_eq_json invalid args {other:?}"
                ))),
            },
            std_func::COALESCE_I64 => {
                if !args[0].is_null() {
                    Ok(args[0].clone())
                } else {
                    Ok(args[1].clone())
                }
            }
            std_func::CHECKED_DIV_I64 => match (&args[0], &args[1]) {
                (ScalarValue::Int64(a), ScalarValue::Int64(b)) => {
                    if *b == 0 {
                        return Err(SagaxError::Execution("division by zero".to_owned()));
                    }
                    a.checked_div(*b).map(ScalarValue::Int64).ok_or_else(|| {
                        SagaxError::Execution("signed integer division overflow".to_owned())
                    })
                }
                other => Err(SagaxError::Execution(format!(
                    "checked_div_i64 invalid args {other:?}"
                ))),
            },
            _ => Err(SagaxError::Execution(format!(
                "function {} is registered without an evaluator",
                meta.name
            ))),
        }
    }
}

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
        self.used.fetch_sub(bytes, AtomicOrdering::Relaxed);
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

    /// Drop a spill slot and free its backing storage.
    fn drop_spill(&self, handle: SpillHandle);
}

/// In-memory [`SpillStore`] using lock-free `kovan_map::HopscotchMap` and `kovan::Atom`.
#[derive(Debug)]
pub struct MemorySpillStore {
    next_id: AtomicUsize,
    slots: kovan_map::HopscotchMap<
        SpillHandle,
        std::sync::Arc<kovan::Atom<Vec<u8>>>,
        rapidhash::fast::GlobalState,
    >,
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
            slots: kovan_map::HopscotchMap::with_hasher(rapidhash::fast::GlobalState::default()),
        }
    }
}

impl SpillStore for MemorySpillStore {
    fn create_spill(&self) -> Result<SpillHandle> {
        let id = self.next_id.fetch_add(1, AtomicOrdering::Relaxed) as u64 + 1;
        let handle = SpillHandle(id);
        self.slots
            .insert(handle, std::sync::Arc::new(kovan::Atom::new(Vec::new())));
        Ok(handle)
    }

    fn write_spill(&self, handle: SpillHandle, bytes: &[u8]) -> Result<()> {
        let slot = self
            .slots
            .get(&handle)
            .ok_or_else(|| SagaxError::Spill(format!("unknown spill handle {}", handle.0)))?;
        slot.rcu(|cur| {
            let mut next = cur.clone();
            next.extend_from_slice(bytes);
            next
        });
        Ok(())
    }

    fn read_spill(&self, handle: SpillHandle, offset: u64, max_len: usize) -> Result<Vec<u8>> {
        let slot = self
            .slots
            .get(&handle)
            .ok_or_else(|| SagaxError::Spill(format!("unknown spill handle {}", handle.0)))?;
        let guard = slot.load();
        let start = (offset as usize).min(guard.len());
        let end = start.saturating_add(max_len).min(guard.len());
        Ok(guard[start..end].to_vec())
    }

    fn drop_spill(&self, handle: SpillHandle) {
        let _ = self.slots.remove(&handle);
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
    /// Build a [`ScanRange`] for `index` from the run's scalar parameter values.
    fn build_bounds(
        &self,
        index: IndexId,
        lower: Option<&ScalarValue>,
        upper: Option<&ScalarValue>,
        reverse: bool,
    ) -> Result<ScanRange>;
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
}

/// Helper to combine sort-key encoding metadata into a single byte tag.
pub fn sort_flags_byte(dir: SortDir, nulls: NullOrder) -> u8 {
    ((dir as u8) << 1) | (nulls as u8)
}

/// Dummy helper check ensuring `JsonValue` ordering stays consistent.
pub fn compare_json(a: &JsonValue, b: &JsonValue) -> Ordering {
    a.total_cmp(b)
}
