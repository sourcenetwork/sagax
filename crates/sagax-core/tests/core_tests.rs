use std::cmp::Ordering;
use std::sync::Arc;

use sagax_core::{
    CappedLedger, CollectionId, CollectionSchema, DataType, Dialect, Digest32, FieldId,
    FieldSchema, IndexId, IndexSchema, JsonValue, Ledger, MemoryCatalog, MemoryGrant,
    MemorySpillStore, ParamValue, SagaxError, ScalarValue, SpillStore, StandardDialect,
    UnlimitedLedger, std_func,
};

#[test]
fn capped_ledger_grants_and_releases_atomically() {
    let ledger: Arc<dyn Ledger> = Arc::new(CappedLedger::new(1024));
    assert_eq!(ledger.limit_bytes(), Some(1024));
    assert_eq!(ledger.used_bytes(), 0);

    {
        let mut grant = MemoryGrant::try_new(&*ledger, 600).unwrap();
        assert_eq!(ledger.used_bytes(), 600);
        grant.try_grow(400).unwrap();
        assert_eq!(ledger.used_bytes(), 1000);

        let err = MemoryGrant::try_new(&*ledger, 25).err().unwrap();
        assert!(matches!(err, SagaxError::MemoryBudgetExceeded { .. }));
        assert_eq!(ledger.used_bytes(), 1000);

        grant.shrink(250);
        assert_eq!(grant.bytes(), 750);
        assert_eq!(ledger.used_bytes(), 750);
    }

    assert_eq!(ledger.used_bytes(), 0);
}

#[test]
fn unlimited_ledger_tracks_usage() {
    let ledger = UnlimitedLedger::new();
    ledger.try_reserve(512).unwrap();
    assert_eq!(ledger.used_bytes(), 512);
    ledger.release(512);
    assert_eq!(ledger.used_bytes(), 0);
}

#[test]
fn standard_dialect_evaluates_functions_and_errors_loudly() {
    let dialect = StandardDialect::new();
    assert_ne!(dialect.digest(), Digest32::ZERO);

    let len = dialect
        .eval_scalar(
            std_func::STR_LEN,
            &[ScalarValue::String("sagax".to_owned())],
        )
        .unwrap();
    assert_eq!(len, ScalarValue::Int64(5));

    let null_res = dialect
        .eval_scalar(std_func::STR_UPPER, &[ScalarValue::Null])
        .unwrap();
    assert_eq!(null_res, ScalarValue::Null);

    let coal = dialect
        .eval_scalar(
            std_func::COALESCE_I64,
            &[ScalarValue::Null, ScalarValue::Int64(42)],
        )
        .unwrap();
    assert_eq!(coal, ScalarValue::Int64(42));

    let div_zero = dialect.eval_scalar(
        std_func::CHECKED_DIV_I64,
        &[ScalarValue::Int64(10), ScalarValue::Int64(0)],
    );
    assert!(div_zero.is_err());
}

#[test]
fn json_value_path_contains_and_order() {
    let doc = JsonValue::Object(vec![
        ("a".to_owned(), JsonValue::Int(10)),
        (
            "nested".to_owned(),
            JsonValue::Array(vec![
                JsonValue::String("x".to_owned()),
                JsonValue::Bool(true),
            ]),
        ),
    ]);
    assert!(doc.has_key("nested"));
    assert!(!doc.has_key("missing"));
    assert_eq!(
        doc.get_path(&["nested".to_owned(), "1".to_owned()]),
        Some(&JsonValue::Bool(true))
    );
    let needle = JsonValue::Object(vec![("a".to_owned(), JsonValue::Int(10))]);
    assert!(doc.contains(&needle));
    assert_eq!(
        JsonValue::Int(5).total_cmp(&JsonValue::Float(5.5)),
        Ordering::Less
    );
}

#[test]
fn memory_catalog_and_param_matching() {
    let mut cat = MemoryCatalog::new(7);
    cat.insert_collection(CollectionSchema {
        id: CollectionId(1),
        name: "users".to_owned(),
        fields: vec![
            FieldSchema {
                id: FieldId(0),
                name: "id".to_owned(),
                data_type: DataType::String,
                nullable: false,
            },
            FieldSchema {
                id: FieldId(1),
                name: "age".to_owned(),
                data_type: DataType::Int64,
                nullable: true,
            },
        ],
    });
    cat.insert_index(IndexSchema {
        id: IndexId(10),
        collection: CollectionId(1),
        name: "by_age".to_owned(),
        key_fields: vec![FieldId(1)],
        unique: false,
    });
    assert_eq!(
        sagax_core::Catalog::collection(&cat, CollectionId(1))
            .unwrap()
            .field(FieldId(1))
            .unwrap()
            .name,
        "age"
    );

    let p = ParamValue::String("hello");
    assert!(p.matches_type(&DataType::String));
    assert!(!p.matches_type(&DataType::Int64));
    assert_eq!(p.to_owned(), ScalarValue::String("hello".to_owned()));

    let spill = MemorySpillStore::new();
    let h = spill.create_spill().unwrap();
    spill.write_spill(h, b"abc").unwrap();
    spill.write_spill(h, b"def").unwrap();
    assert_eq!(spill.read_spill(h, 2, 3).unwrap(), b"cde");
    spill.drop_spill(h);
}

/// Store that only implements the required methods, so the provided `read_spill_into` runs.
struct ForwardingSpill(MemorySpillStore);

impl sagax_core::SpillStore for ForwardingSpill {
    fn create_spill(&self) -> sagax_core::Result<sagax_core::SpillHandle> {
        self.0.create_spill()
    }
    fn write_spill(&self, h: sagax_core::SpillHandle, b: &[u8]) -> sagax_core::Result<()> {
        self.0.write_spill(h, b)
    }
    fn read_spill(
        &self,
        h: sagax_core::SpillHandle,
        offset: u64,
        max_len: usize,
    ) -> sagax_core::Result<Vec<u8>> {
        self.0.read_spill(h, offset, max_len)
    }
    fn drop_spill(&self, h: sagax_core::SpillHandle) {
        self.0.drop_spill(h)
    }
}

fn check_read_spill_into(spill: &dyn sagax_core::SpillStore) {
    let h = spill.create_spill().unwrap();
    spill.write_spill(h, b"abc").unwrap();
    spill.write_spill(h, b"def").unwrap();
    spill.write_spill(h, b"ghi").unwrap();

    let mut out = [0u8; 4];
    assert_eq!(spill.read_spill_into(h, 2, &mut out).unwrap(), 4);
    assert_eq!(&out, b"cdef");

    let mut big = [b'.'; 16];
    assert_eq!(spill.read_spill_into(h, 7, &mut big).unwrap(), 2);
    assert_eq!(&big[..3], b"hi.");

    assert_eq!(spill.read_spill_into(h, 9, &mut big).unwrap(), 0);
    assert_eq!(spill.read_spill_into(h, 0, &mut []).unwrap(), 0);

    let mut all = [0u8; 9];
    assert_eq!(spill.read_spill_into(h, 0, &mut all).unwrap(), 9);
    assert_eq!(&all, b"abcdefghi");

    spill.drop_spill(h);
    assert!(spill.read_spill_into(h, 0, &mut all).is_err());
}

#[test]
fn read_spill_into_reads_ranges_without_a_copy_of_the_slot() {
    check_read_spill_into(&MemorySpillStore::new());
}

#[test]
fn read_spill_into_default_matches_read_spill() {
    check_read_spill_into(&ForwardingSpill(MemorySpillStore::new()));
}

fn key_cells() -> Vec<ScalarValue> {
    vec![
        ScalarValue::Null,
        ScalarValue::Bool(false),
        ScalarValue::Bool(true),
        ScalarValue::Int64(0),
        ScalarValue::Int64(3),
        ScalarValue::Int64(-7),
        ScalarValue::Int64(i64::MIN),
        ScalarValue::Int64(i64::MAX),
        ScalarValue::Int64(1 << 53),
        ScalarValue::Float64(0.0),
        ScalarValue::Float64(-0.0),
        ScalarValue::Float64(3.0),
        ScalarValue::Float64(-7.0),
        ScalarValue::Float64(3.5),
        ScalarValue::Float64(f64::NAN),
        ScalarValue::Float64(-f64::NAN),
        ScalarValue::Float64(f64::INFINITY),
        ScalarValue::Float64(-9_223_372_036_854_775_808.0),
        ScalarValue::Float64(9_223_372_036_854_775_808.0),
        ScalarValue::Timestamp(3),
        ScalarValue::Timestamp(-1),
        ScalarValue::String(String::new()),
        ScalarValue::String("abc".to_owned()),
        ScalarValue::String("twelve bytes".to_owned()),
        ScalarValue::String("a string of more than sixteen bytes".to_owned()),
        ScalarValue::Bytes(b"abc".to_vec()),
        ScalarValue::Bytes(vec![
            0, 0xff, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
        ]),
        ScalarValue::List(vec![ScalarValue::Int64(3), ScalarValue::Null]),
        ScalarValue::List(vec![ScalarValue::Float64(3.0), ScalarValue::Null]),
        ScalarValue::FixedVector(vec![0.0, 1.5]),
        ScalarValue::FixedVector(vec![-0.0, 1.5]),
    ]
}

#[test]
fn total_cmp_equal_keys_hash_equal() {
    let cells = key_cells();
    for h in [0, sagax_core::HASH_START, u64::MAX] {
        for a in &cells {
            for b in &cells {
                if a.total_cmp(b) == Ordering::Equal {
                    assert_eq!(a.key_hash(h), b.key_hash(h), "{a:?} vs {b:?}");
                }
            }
        }
    }
    let h = sagax_core::HASH_START;
    assert_eq!(
        ScalarValue::Int64(3).key_hash(h),
        ScalarValue::Float64(3.0).key_hash(h)
    );
    assert_eq!(
        ScalarValue::Float64(-0.0).key_hash(h),
        ScalarValue::Float64(0.0).key_hash(h)
    );
    assert_eq!(
        ScalarValue::Float64(f64::NAN).key_hash(h),
        ScalarValue::Float64(-f64::NAN).key_hash(h)
    );
}

#[test]
fn key_hash_of_each_type_is_the_documented_word_mix() {
    use sagax_core::{NULL_WORD, hash_bytes, hash_word};
    let h = 0x1234_5678;
    assert_eq!(ScalarValue::Null.key_hash(h), hash_word(h, NULL_WORD));
    assert_eq!(ScalarValue::Bool(true).key_hash(h), hash_word(h, 1));
    assert_eq!(
        ScalarValue::Int64(-5).key_hash(h),
        hash_word(h, (-5i64) as u64)
    );
    assert_eq!(
        ScalarValue::Timestamp(-5).key_hash(h),
        hash_word(h, (-5i64) as u64)
    );
    assert_eq!(
        ScalarValue::String("abc".to_owned()).key_hash(h),
        hash_bytes(h, b"abc")
    );
    assert_eq!(
        ScalarValue::Bytes(b"abc".to_vec()).key_hash(h),
        hash_bytes(h, b"abc")
    );
}
