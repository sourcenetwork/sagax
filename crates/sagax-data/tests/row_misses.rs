//! A row the layout cannot decode is a miss: it reaches the fallback without building an error
//! message, and the message appears only when the miss is the final error.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use sagax_core::{CollectionId, DataType, FieldId, IndexId, ScalarValue};
use sagax_data::{
    DecodeScratch, DecodeTarget, FallbackDecoder, FallbackRow, FieldEncoding, LayoutDecoder,
    LayoutEncoder, LayoutEncoding, LayoutField, LayoutId, LayoutSpec, RowEntry, TaggedPartHeader,
};

struct Counting;

thread_local! {
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
}

// SAFETY: every call forwards to the system allocator unchanged; the counter is thread local.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

fn allocs() -> usize {
    ALLOCS.with(Cell::get)
}

const WANTED: [FieldId; 2] = [FieldId(1), FieldId(2)];

fn field(id: u32, ty: DataType, encoding: FieldEncoding) -> LayoutField {
    LayoutField {
        field_id: FieldId(id),
        wire_tag: id,
        data_type: ty,
        encoding,
    }
}

fn spec_of(encoding: LayoutEncoding, fields: Vec<LayoutField>) -> LayoutSpec {
    LayoutSpec {
        id: if matches!(encoding, LayoutEncoding::KeyTuple) {
            LayoutId::IndexKey(IndexId(1))
        } else {
            LayoutId::CollectionValue(CollectionId(1))
        },
        encoding,
        fields,
    }
}

/// Int64 + String fields in each of the four layouts.
fn four_layouts() -> Vec<LayoutSpec> {
    let plain = |dfv1: bool| {
        let enc = |e| {
            if dfv1 {
                FieldEncoding::DefraCborScalar
            } else {
                e
            }
        };
        vec![
            field(1, DataType::Int64, enc(FieldEncoding::VarIntSigned)),
            field(
                2,
                DataType::String,
                enc(FieldEncoding::LengthPrefixedString),
            ),
        ]
    };
    vec![
        spec_of(
            LayoutEncoding::DefraDfv1(vec!["age".into(), "name".into()]),
            plain(true),
        ),
        spec_of(
            LayoutEncoding::TaggedPartList(TaggedPartHeader {
                magic: b"TPL\x01".to_vec(),
                has_priority: true,
                has_name: false,
            }),
            plain(false),
        ),
        spec_of(LayoutEncoding::FixedTuple, plain(false)),
        spec_of(LayoutEncoding::KeyTuple, plain(false)),
    ]
}

fn entry<'a>(spec: &LayoutSpec, raw: &'a [u8]) -> RowEntry<'a> {
    let key = matches!(spec.id, LayoutId::IndexKey(_));
    RowEntry {
        key: if key { raw } else { &[] },
        value: if key { &[] } else { raw },
        doc_id: None,
        deleted: false,
        version: 1,
    }
}

/// Fills both fields through the setters, so a missed row costs the host no allocation.
struct SetterFallback;

impl FallbackDecoder for SetterFallback {
    fn decode_fallback(
        &self,
        _: LayoutId,
        _: &RowEntry<'_>,
        _: &[FieldId],
    ) -> sagax_core::Result<Vec<ScalarValue>> {
        Ok(vec![
            ScalarValue::Int64(7),
            ScalarValue::String("fb".into()),
        ])
    }

    fn decode_fallback_into<'p>(
        &self,
        _: LayoutId,
        _: &RowEntry<'p>,
        _: &[FieldId],
        row: &mut FallbackRow<'_, 'p>,
    ) -> sagax_core::Result<()> {
        row.set_i64(0, 7)?;
        row.set_str_copied(1, "fb")
    }
}

fn decode(
    spec: &LayoutSpec,
    entries: &[RowEntry<'_>],
    fb: Option<&dyn FallbackDecoder>,
    scratch: &mut DecodeScratch,
    out: &mut sagax_data::DataChunk,
) -> sagax_core::Result<()> {
    LayoutDecoder::decode_stage_with_scratch(
        spec,
        entries,
        &WANTED,
        DecodeTarget::All,
        &mut out.columns,
        &mut out.arena,
        fb,
        scratch,
    )
}

#[test]
fn a_page_of_missed_rows_allocates_nothing_on_the_fast_path() {
    for spec in four_layouts() {
        let garbage = vec![0xffu8, 0xfe, 0xfd];
        let entries: Vec<RowEntry<'_>> = (0..256).map(|_| entry(&spec, &garbage)).collect();
        let mut out = sagax_data::layout::empty_chunk_for_fields(&spec, &WANTED, 256).unwrap();
        let mut scratch = DecodeScratch::default();
        decode(
            &spec,
            &entries,
            Some(&SetterFallback),
            &mut scratch,
            &mut out,
        )
        .unwrap();
        assert_eq!(
            scratch.fallback_rows(),
            256,
            "{:?}: every row misses",
            spec.encoding
        );

        let before = allocs();
        decode(
            &spec,
            &entries,
            Some(&SetterFallback),
            &mut scratch,
            &mut out,
        )
        .unwrap();
        let used = allocs() - before;
        assert_eq!(
            used, 0,
            "{:?}: allocations on a warm missed page",
            spec.encoding
        );
        assert_eq!(scratch.fallback_rows(), 512);
        // SAFETY: the chunk owns the arena its views point into.
        let v = unsafe { out.columns[0].get_scalar(255) };
        assert_eq!(v, ScalarValue::Int64(7));
    }
}

/// Fills the first wanted field with an integer, the rest with null.
struct IntThenNull;

impl FallbackDecoder for IntThenNull {
    fn decode_fallback(
        &self,
        _: LayoutId,
        _: &RowEntry<'_>,
        _: &[FieldId],
    ) -> sagax_core::Result<Vec<ScalarValue>> {
        Ok(vec![])
    }

    fn decode_fallback_into<'p>(
        &self,
        _: LayoutId,
        _: &RowEntry<'p>,
        wanted: &[FieldId],
        row: &mut FallbackRow<'_, 'p>,
    ) -> sagax_core::Result<()> {
        row.set_i64(0, 7)?;
        (1..wanted.len()).try_for_each(|i| row.set_null(i))
    }
}

#[test]
fn a_page_of_value_type_misses_allocates_nothing_on_the_fast_path() {
    let one = |ty, enc| {
        spec_of(
            LayoutEncoding::FixedTuple,
            vec![
                field(1, DataType::Int64, FieldEncoding::SelfDescribingScalar),
                field(2, ty, enc),
            ],
        )
    };
    // A Bool into an Int64 column (flat), and into a FixedVector column (not flat).
    let specs = [
        one(DataType::Int64, FieldEncoding::SelfDescribingScalar),
        one(
            DataType::FixedVector(4),
            FieldEncoding::SelfDescribingScalar,
        ),
    ];
    // presence bits for both fields, then a Bool 1 for each: tag 1, value 1.
    let raw = [3u8, 1, 1, 1, 1];
    for spec in specs {
        let entries: Vec<RowEntry<'_>> = (0..256).map(|_| entry(&spec, &raw)).collect();
        let mut out = sagax_data::layout::empty_chunk_for_fields(&spec, &WANTED, 256).unwrap();
        let mut scratch = DecodeScratch::default();
        decode(&spec, &entries, Some(&IntThenNull), &mut scratch, &mut out).unwrap();
        assert_eq!(
            scratch.fallback_rows(),
            256,
            "{:?}",
            spec.fields[1].data_type
        );
        let before = allocs();
        decode(&spec, &entries, Some(&IntThenNull), &mut scratch, &mut out).unwrap();
        assert_eq!(
            allocs() - before,
            0,
            "{:?}: allocations on a warm page of value misses",
            spec.fields[1].data_type
        );
    }
}

#[test]
fn a_final_miss_builds_its_message_and_a_fallback_failure_wins() {
    struct Failing;
    impl FallbackDecoder for Failing {
        fn decode_fallback(
            &self,
            _: LayoutId,
            _: &RowEntry<'_>,
            _: &[FieldId],
        ) -> sagax_core::Result<Vec<ScalarValue>> {
            Err(sagax_core::SagaxError::Layout("host refused".into()))
        }
    }
    let spec = &four_layouts()[2];
    let entries = [entry(spec, &[0xff, 0xfe, 0xfd])];
    let mut out = sagax_data::layout::empty_chunk_for_fields(spec, &WANTED, 1).unwrap();
    let mut scratch = DecodeScratch::default();
    let err = decode(spec, &entries, None, &mut scratch, &mut out).unwrap_err();
    assert!(err.to_string().contains("unexpected EOF"), "{err}");
    let err = decode(spec, &entries, Some(&Failing), &mut scratch, &mut out).unwrap_err();
    assert!(err.to_string().contains("host refused"), "{err}");
    assert_eq!(
        scratch.fallback_rows(),
        0,
        "a failed fallback is not counted"
    );
}

/// Decode `raw` with no fallback and return the final error text.
fn miss_text(spec: &LayoutSpec, wanted: &[FieldId], raw: &[u8]) -> String {
    miss_err(spec, wanted, raw).to_string()
}

/// Decode `raw` with no fallback and return the final error.
fn miss_err(spec: &LayoutSpec, wanted: &[FieldId], raw: &[u8]) -> sagax_core::SagaxError {
    let entries = [entry(spec, raw)];
    let mut out = sagax_data::layout::empty_chunk_for_fields(spec, wanted, 1).unwrap();
    let res = LayoutDecoder::decode_stage_with_scratch(
        spec,
        &entries,
        wanted,
        DecodeTarget::All,
        &mut out.columns,
        &mut out.arena,
        None,
        &mut DecodeScratch::default(),
    );
    res.expect_err("row must miss")
}

/// One `DFV\x01` document of `(kind, name, value)` parts.
fn dfv1(parts: &[(u8, &str, &[u8])]) -> Vec<u8> {
    let mut b = b"DFV\x01".to_vec();
    b.extend_from_slice(&(parts.len() as u32).to_be_bytes());
    for (kind, name, val) in parts {
        b.extend_from_slice(&[0, 0, 0, 1, *kind]);
        b.extend_from_slice(&[0; 8]);
        b.extend_from_slice(&(name.len() as u32).to_be_bytes());
        b.extend_from_slice(name.as_bytes());
        b.extend_from_slice(&(val.len() as u32).to_be_bytes());
        b.extend_from_slice(val);
    }
    b
}

fn valid(spec: &LayoutSpec) -> Vec<u8> {
    let mut raw = Vec::new();
    LayoutEncoder::encode_row(
        spec,
        &[ScalarValue::Int64(1), ScalarValue::String("x".into())],
        &mut raw,
    )
    .unwrap();
    raw
}

#[test]
fn each_dfv1_miss_reason_reports_its_text() {
    let spec = &four_layouts()[0];
    let age = [FieldId(1)];
    assert!(miss_text(spec, &age, b"nope").contains("not a DFV"));
    let mut bounds = b"DFV\x01".to_vec();
    bounds.extend_from_slice(&5u32.to_be_bytes());
    assert!(miss_text(spec, &age, &bounds).contains("part count exceeds bounds"));
    let mut trailing = valid(spec);
    trailing.push(0);
    assert!(miss_text(spec, &age, &trailing).contains("trailing bytes in DFV01 row"));
    let truncated = &valid(spec)[..20];
    assert!(miss_text(spec, &age, truncated).contains("DFV01"));
    assert!(miss_text(spec, &age, &dfv1(&[(4, "age", b"")])).contains("part kind 4 requires host"));
    assert!(
        miss_text(spec, &age, &dfv1(&[(0, "age", &[0x80])]))
            .contains("unsupported CBOR major type 4")
    );
    assert!(
        miss_text(spec, &age, &dfv1(&[(0, "age", &[0x61, b'a'])]))
            .contains("CBOR text incompatible with column Int64")
    );
    assert!(miss_text(spec, &age, &dfv1(&[(0, "age", &[0x38, 0xff, 0xff])])).contains("CBOR"));
    assert!(
        miss_text(spec, &age, &dfv1(&[(1, "age", &[1, 2, 3])]))
            .contains("invalid DFV01 Int64 counter len")
    );
}

#[test]
fn each_tagged_fixed_and_key_miss_reason_reports_its_text() {
    let l = four_layouts();
    let tagged = &l[1];
    assert!(miss_text(tagged, &WANTED, b"XXXXrest").contains("bad TaggedPartList magic"));
    let mut big = b"TPL\x01".to_vec();
    big.extend_from_slice(&[0xff, 0xff, 0x7f]);
    assert!(miss_text(tagged, &WANTED, &big).contains("unreasonable part count"));
    let mut trailing = valid(tagged);
    trailing.push(9);
    assert!(miss_text(tagged, &WANTED, &trailing).contains("trailing bytes in TaggedPartList"));
    let named = spec_of(
        LayoutEncoding::TaggedPartList(TaggedPartHeader {
            magic: Vec::new(),
            has_priority: false,
            has_name: true,
        }),
        vec![field(1, DataType::Int64, FieldEncoding::VarIntSigned)],
    );
    // one part: tag 1, kind 0, name of one byte 0xff (invalid UTF-8), empty payload.
    assert!(
        miss_text(&named, &[FieldId(1)], &[1, 1, 0, 1, 0xff, 0])
            .contains("invalid UTF-8 part name")
    );
    assert!(miss_text(&l[2], &WANTED, &[]).contains("truncated before presence bitmap"));
    let mut fixed = valid(&l[2]);
    fixed.push(1);
    assert!(miss_text(&l[2], &WANTED, &fixed).contains("trailing bytes in FixedTuple"));
    let key = spec_of(
        LayoutEncoding::KeyTuple,
        vec![field(1, DataType::Int64, FieldEncoding::VarIntSigned)],
    );
    let t = miss_text(&key, &[FieldId(1)], &[2, 1]);
    assert!(t.contains("trailing bytes in KeyTuple"), "{t}");
    assert!(miss_text(&l[3], &WANTED, &[0x80]).contains("unexpected EOF"));
}

#[test]
fn encoding_and_value_type_misses_report_their_text() {
    let one = |enc, ty| spec_of(LayoutEncoding::FixedTuple, vec![field(1, ty, enc)]);
    let f = [FieldId(1)];
    let bad_enc = one(FieldEncoding::BoolByte, DataType::Int64);
    assert!(
        miss_text(&bad_enc, &f, &[1, 1])
            .contains("encoding BoolByte incompatible with column Int64")
    );
    assert!(matches!(
        miss_err(&bad_enc, &f, &[1, 1]),
        sagax_core::SagaxError::Layout(_)
    ));
    let scalar = one(FieldEncoding::SelfDescribingScalar, DataType::Int64);
    let mismatch = miss_err(&scalar, &f, &[1, 1, 1]);
    assert!(matches!(mismatch, sagax_core::SagaxError::Execution(_)));
    assert!(
        mismatch
            .to_string()
            .contains("type mismatch pushing a value into Int64")
    );
    assert!(miss_text(&scalar, &f, &[1, 99]).contains("unknown scalar tag 99"));
    // Nested column types print in full, as the reference does.
    let list = DataType::List(Box::new(DataType::Int64));
    let nested = one(FieldEncoding::VarIntSigned, list.clone());
    assert!(
        miss_text(&nested, &f, &[1, 2]).contains("incompatible with column List(Int64)"),
        "{}",
        miss_text(&nested, &f, &[1, 2])
    );
    let vector = one(
        FieldEncoding::SelfDescribingScalar,
        DataType::FixedVector(4),
    );
    assert!(miss_text(&vector, &f, &[1, 1, 1]).contains("into FixedVector(4)"));
    // A bad element of a list names the element type.
    let list_spec = one(FieldEncoding::List, list);
    let mut raw = Vec::new();
    LayoutEncoder::encode_row(
        &list_spec,
        &[ScalarValue::List(vec![ScalarValue::Bool(true)])],
        &mut raw,
    )
    .unwrap();
    let err = miss_err(&list_spec, &f, &raw);
    assert!(matches!(err, sagax_core::SagaxError::Execution(_)), "{err}");
    assert!(err.to_string().ends_with("into Int64"), "{err}");
    let json = one(FieldEncoding::JsonBytes, DataType::Json);
    assert!(miss_text(&json, &f, &[1, 1, 99]).contains("unknown json tag 99"));
}

#[test]
fn fallback_rows_reject_misuse() {
    struct Misuse(u8);
    impl FallbackDecoder for Misuse {
        fn decode_fallback(
            &self,
            _: LayoutId,
            _: &RowEntry<'_>,
            _: &[FieldId],
        ) -> sagax_core::Result<Vec<ScalarValue>> {
            Ok(vec![])
        }
        fn decode_fallback_into<'p>(
            &self,
            _: LayoutId,
            _: &RowEntry<'p>,
            _: &[FieldId],
            row: &mut FallbackRow<'_, 'p>,
        ) -> sagax_core::Result<()> {
            match self.0 {
                0 => row.set_i64(0, 1),
                1 => {
                    row.set_i64(0, 1)?;
                    row.set_i64(0, 2)
                }
                2 => row.set_i64(5, 1),
                3 => row.set_str_in_page(0, "text"),
                // A host that ignores a failed setter must not get past the unset guard.
                5 => {
                    let _ = row.set_str_in_page(0, "fb");
                    let _ = row.set_str_in_page(1, "fb");
                    Ok(())
                }
                // A failed setter leaves its index free for another.
                6 => {
                    if row.set_str_in_page(0, "x").is_err() {
                        row.set_i64(0, 5)?;
                    }
                    row.set_str_in_page(1, "y")
                }
                _ => {
                    row.set_i64(0, 1)?;
                    row.set_str_in_page(1, "an in-page string past the inline size")
                }
            }
        }
    }
    let spec = &four_layouts()[2];
    let garbage = [0xff, 0xfe, 0xfd];
    let entries = [entry(spec, &garbage)];
    let run = |mode| {
        let mut out = sagax_data::layout::empty_chunk_for_fields(spec, &WANTED, 1).unwrap();
        let res = decode(
            spec,
            &entries,
            Some(&Misuse(mode)),
            &mut DecodeScratch::default(),
            &mut out,
        );
        (res.map_err(|e| e.to_string()), out)
    };
    assert!(
        run(0)
            .0
            .unwrap_err()
            .contains("did not set every wanted field")
    );
    assert!(run(1).0.unwrap_err().contains("set twice"));
    assert!(run(2).0.unwrap_err().contains("out of range"));
    assert!(run(3).0.unwrap_err().contains("does not match"));
    assert!(
        run(5)
            .0
            .unwrap_err()
            .contains("did not set every wanted field")
    );
    let (res, out) = run(6);
    res.unwrap();
    // SAFETY: the chunk owns its arena and the page outlives the chunk.
    assert_eq!(
        unsafe { out.columns[0].get_scalar(0) },
        ScalarValue::Int64(5)
    );
    let (res, out) = run(4);
    res.unwrap();
    // SAFETY: the chunk owns its arena and the page outlives the chunk.
    let v = unsafe { out.columns[1].get_scalar(0) };
    assert_eq!(
        v,
        ScalarValue::String("an in-page string past the inline size".into())
    );
}

/// Both a decoder and its setters treat a value over `u32::MAX` bytes as a miss, not a truncation.
#[cfg(target_pointer_width = "64")]
#[test]
fn a_row_over_four_gib_goes_to_the_fallback_and_its_setters_refuse_big_values() {
    const N: usize = u32::MAX as usize + 1;
    struct Big;
    impl FallbackDecoder for Big {
        fn decode_fallback(
            &self,
            _: LayoutId,
            _: &RowEntry<'_>,
            _: &[FieldId],
        ) -> sagax_core::Result<Vec<ScalarValue>> {
            Ok(vec![])
        }

        fn decode_fallback_into<'p>(
            &self,
            _: LayoutId,
            entry: &RowEntry<'p>,
            wanted: &[FieldId],
            row: &mut FallbackRow<'_, 'p>,
        ) -> sagax_core::Result<()> {
            if wanted.len() == 1 {
                return row.set_i64(0, 99);
            }
            let text = {
                // SAFETY: zero bytes are valid UTF-8; this keeps the zeroed pages untouched.
                unsafe { std::str::from_utf8_unchecked(entry.value) }
            };
            let refused = |r: sagax_core::Result<()>| {
                let e = r
                    .expect_err("a value over 4 GiB must be refused")
                    .to_string();
                assert!(e.contains("4 GiB"), "{e}");
            };
            refused(row.set_str_in_page(0, text));
            refused(row.set_str_copied(0, text));
            refused(row.set_scalar(
                0,
                &ScalarValue::String(
                    // SAFETY: zero bytes are valid UTF-8; the zeroed pages stay untouched.
                    unsafe { String::from_utf8_unchecked(vec![0u8; N]) },
                ),
            ));
            refused(row.set_bytes_in_page(1, entry.value));
            refused(row.set_bytes_copied(1, entry.value));
            refused(row.set_scalar(1, &ScalarValue::Bytes(vec![0u8; N])));
            row.set_null(0)?;
            row.set_null(1)
        }
    }
    let spec = spec_of(
        LayoutEncoding::FixedTuple,
        vec![
            field(1, DataType::Int64, FieldEncoding::VarIntSigned),
            field(2, DataType::String, FieldEncoding::LengthPrefixedString),
            field(3, DataType::Bytes, FieldEncoding::LengthPrefixedBytes),
        ],
    );
    // Zeroed pages stay untouched until read. Presence bits for the first two fields, then the
    // zigzag varint 1: a row the walk would decode, were it not over 4 GiB.
    let mut raw = vec![0u8; N];
    raw[0] = 3;
    raw[1] = 2;
    let entries = [entry(&spec, &raw)];
    let mut scratch = DecodeScratch::default();

    let one = [FieldId(1)];
    let mut out = sagax_data::layout::empty_chunk_for_fields(&spec, &one, 1).unwrap();
    LayoutDecoder::decode_stage_with_scratch(
        &spec,
        &entries,
        &one,
        DecodeTarget::All,
        &mut out.columns,
        &mut out.arena,
        Some(&Big),
        &mut scratch,
    )
    .unwrap();
    assert_eq!(
        scratch.fallback_rows(),
        1,
        "the row must reach the fallback"
    );
    // SAFETY: the chunk owns its arena.
    assert_eq!(
        unsafe { out.columns[0].get_scalar(0) },
        ScalarValue::Int64(99)
    );
    let none = LayoutDecoder::decode_stage_with_scratch(
        &spec,
        &entries,
        &one,
        DecodeTarget::All,
        &mut out.columns,
        &mut out.arena,
        None,
        &mut scratch,
    );
    assert!(none.unwrap_err().to_string().contains("4 GiB"));

    let two = [FieldId(2), FieldId(3)];
    let mut out = sagax_data::layout::empty_chunk_for_fields(&spec, &two, 1).unwrap();
    LayoutDecoder::decode_stage_with_scratch(
        &spec,
        &entries,
        &two,
        DecodeTarget::All,
        &mut out.columns,
        &mut out.arena,
        Some(&Big),
        &mut scratch,
    )
    .unwrap();
    assert_eq!(scratch.fallback_rows(), 2);
}

/// A failed list setter leaves nothing behind, so a retry of the same index reads back clean.
#[test]
fn a_failed_list_setter_leaves_no_orphan_items_for_the_retry() {
    struct Retry;
    impl FallbackDecoder for Retry {
        fn decode_fallback(
            &self,
            _: LayoutId,
            _: &RowEntry<'_>,
            _: &[FieldId],
        ) -> sagax_core::Result<Vec<ScalarValue>> {
            Ok(vec![])
        }
        fn decode_fallback_into<'p>(
            &self,
            _: LayoutId,
            _: &RowEntry<'p>,
            _: &[FieldId],
            row: &mut FallbackRow<'_, 'p>,
        ) -> sagax_core::Result<()> {
            let bad =
                ScalarValue::List(vec![ScalarValue::Int64(1), ScalarValue::String("x".into())]);
            assert!(row.set_scalar(0, &bad).is_err());
            row.set_scalar(0, &ScalarValue::List(vec![ScalarValue::Int64(2)]))?;
            row.set_i64(1, 3)
        }
    }
    let spec = spec_of(
        LayoutEncoding::FixedTuple,
        vec![
            field(
                1,
                DataType::List(Box::new(DataType::Int64)),
                FieldEncoding::List,
            ),
            field(2, DataType::Int64, FieldEncoding::VarIntSigned),
        ],
    );
    let garbage = [0xff, 0xfe, 0xfd];
    let entries = [entry(&spec, &garbage)];
    let mut out = sagax_data::layout::empty_chunk_for_fields(&spec, &WANTED, 1).unwrap();
    decode(
        &spec,
        &entries,
        Some(&Retry),
        &mut DecodeScratch::default(),
        &mut out,
    )
    .unwrap();
    // SAFETY: the chunk owns its arena.
    assert_eq!(
        unsafe { out.columns[0].get_scalar(0) },
        ScalarValue::List(vec![ScalarValue::Int64(2)])
    );
}

/// A CBOR item that misses a later column names that column's type, not column 0's.
#[test]
fn a_dfv1_miss_in_a_later_column_names_that_column() {
    let spec = &four_layouts()[0];
    let both = [FieldId(1), FieldId(2)];
    let raw = dfv1(&[(0, "age", &[0x01]), (0, "name", &[0x01])]);
    assert!(
        miss_text(spec, &both, &raw).contains("CBOR uint incompatible with column String"),
        "{}",
        miss_text(spec, &both, &raw)
    );
}
