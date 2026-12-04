//! Host plug traits: Catalog, Dialect, Ledger, JobNotifier, SpillStore, KeyBounds, and Counters.

pub mod dialect;
pub mod runtime;
pub mod sort_key;

use core::cmp::Ordering;

use rapidhash::RapidHashMap;

use crate::types::{CollectionId, DataType, FieldId, IndexId, JsonValue, NullOrder, SortDir};

pub use dialect::{
    CustomScalarFn, Dialect, FuncMeta, StandardDialect, VectorAdapter, check_engine_order,
    engine_equals, eval_columns_via_vector, std_func,
};
pub use runtime::{
    CappedLedger, JobNotifier, KeyBounds, Ledger, MemoryGrant, MemorySpillStore, NoopNotifier,
    OpCounters, RunStats, ScanBound, ScanRange, SpillHandle, SpillStore, UnlimitedLedger,
};
pub use sort_key::{
    KeyRanker, KeyWriter, RankKind, default_encode_sort_key, f64_order_word, i64_order_word,
    sort_cmp_column, sort_cmp_column_scalar,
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

    /// Optional per-key sort direction & null order for `id` (defaults to `Asc, NullsFirst`).
    fn index_key_orders(&self, id: IndexId) -> Vec<(SortDir, NullOrder)> {
        let len = self.index(id).map_or(0, |ix| ix.key_fields.len());
        vec![(SortDir::Asc, NullOrder::NullsFirst); len]
    }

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
    index_orders: RapidHashMap<IndexId, Vec<(SortDir, NullOrder)>>,
    estimates: RapidHashMap<CollectionId, u64>,
}

impl MemoryCatalog {
    /// Create an empty catalog at `version`.
    pub fn new(version: u64) -> Self {
        Self {
            version,
            collections: RapidHashMap::default(),
            indexes: RapidHashMap::default(),
            index_orders: RapidHashMap::default(),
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

    /// Register explicit sort direction and null order for each key field of `id`.
    pub fn set_index_key_orders(&mut self, id: IndexId, orders: Vec<(SortDir, NullOrder)>) {
        self.index_orders.insert(id, orders);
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

    fn index_key_orders(&self, id: IndexId) -> Vec<(SortDir, NullOrder)> {
        if let Some(orders) = self.index_orders.get(&id) {
            return orders.clone();
        }
        let len = self.indexes.get(&id).map_or(0, |ix| ix.key_fields.len());
        vec![(SortDir::Asc, NullOrder::NullsFirst); len]
    }

    fn row_estimate(&self, id: CollectionId) -> Option<u64> {
        self.estimates.get(&id).copied()
    }
}

/// Helper to combine sort-key encoding metadata into a single byte tag.
pub fn sort_flags_byte(dir: SortDir, nulls: NullOrder) -> u8 {
    ((dir as u8) << 1) | (nulls as u8)
}

/// Compare two JSON values using canonical ordering.
pub fn compare_json(a: &JsonValue, b: &JsonValue) -> Ordering {
    a.total_cmp(b)
}
