//! The production decoder must equal the reference decoder: values, validity, order and errors,
//! for every layout encoding and decode target, over valid and mangled rows.

use sagax_core::{CollectionId, DataType, FieldId, IndexId, ScalarValue};
use sagax_data::layout::NoFallbackDecoder;
use sagax_data::layout::reference::{ReferenceDecoder, ReferenceScratch};
use sagax_data::{
    DataChunk, DecodeScratch, DecodeTarget, FallbackDecoder, FallbackRow, FieldEncoding,
    LayoutDecoder, LayoutEncoder, LayoutEncoding, LayoutField, LayoutId, LayoutSpec, RowEntry,
    SelectionVector, TaggedPartHeader,
};

struct FixedFallback;

impl FallbackDecoder for FixedFallback {
    fn decode_fallback(
        &self,
        _layout_id: LayoutId,
        _entry: &RowEntry<'_>,
        _wanted: &[FieldId],
    ) -> sagax_core::Result<Vec<ScalarValue>> {
        Ok(vec![
            ScalarValue::Int64(7),
            ScalarValue::String("fallback".to_owned()),
        ])
    }
}

/// The fallback value of each field, by field id.
fn fallback_value(fid: FieldId) -> ScalarValue {
    if fid == FieldId(1) {
        ScalarValue::Int64(7)
    } else {
        ScalarValue::String("fallback".to_owned())
    }
}

/// Per wanted field, through `decode_fallback`.
struct PerFieldFallback;

impl FallbackDecoder for PerFieldFallback {
    fn decode_fallback(
        &self,
        _layout_id: LayoutId,
        _entry: &RowEntry<'_>,
        wanted: &[FieldId],
    ) -> sagax_core::Result<Vec<ScalarValue>> {
        Ok(wanted.iter().map(|f| fallback_value(*f)).collect())
    }
}

/// The same values as [`PerFieldFallback`], written through the row setters.
struct IntoFallback;

impl FallbackDecoder for IntoFallback {
    fn decode_fallback(
        &self,
        layout_id: LayoutId,
        entry: &RowEntry<'_>,
        wanted: &[FieldId],
    ) -> sagax_core::Result<Vec<ScalarValue>> {
        PerFieldFallback.decode_fallback(layout_id, entry, wanted)
    }

    fn decode_fallback_into<'p>(
        &self,
        _layout_id: LayoutId,
        _entry: &RowEntry<'p>,
        wanted: &[FieldId],
        row: &mut FallbackRow<'_, 'p>,
    ) -> sagax_core::Result<()> {
        for (i, fid) in wanted.iter().enumerate() {
            match fallback_value(*fid) {
                ScalarValue::Int64(v) => row.set_i64(i, v)?,
                ScalarValue::String(t) => row.set_str_copied(i, &t)?,
                other => row.set_scalar(i, &other)?,
            }
        }
        Ok(())
    }
}

fn spec(encoding: LayoutEncoding) -> LayoutSpec {
    let dfv1 = matches!(encoding, LayoutEncoding::DefraDfv1(_));
    let enc = |plain| {
        if dfv1 {
            FieldEncoding::DefraCborScalar
        } else {
            plain
        }
    };
    LayoutSpec {
        id: if matches!(encoding, LayoutEncoding::KeyTuple) {
            LayoutId::IndexKey(IndexId(1))
        } else {
            LayoutId::CollectionValue(CollectionId(1))
        },
        encoding,
        fields: vec![
            LayoutField {
                field_id: FieldId(1),
                wire_tag: 1,
                data_type: DataType::Int64,
                encoding: enc(FieldEncoding::VarIntSigned),
            },
            LayoutField {
                field_id: FieldId(2),
                wire_tag: 2,
                data_type: DataType::String,
                encoding: enc(FieldEncoding::LengthPrefixedString),
            },
        ],
    }
}

fn specs() -> Vec<LayoutSpec> {
    vec![
        spec(LayoutEncoding::DefraDfv1(vec![
            "age".to_owned(),
            "name".to_owned(),
        ])),
        spec(LayoutEncoding::TaggedPartList(TaggedPartHeader {
            magic: b"TPL\x01".to_vec(),
            has_priority: true,
            has_name: false,
        })),
        spec(LayoutEncoding::FixedTuple),
        spec(LayoutEncoding::KeyTuple),
    ]
}

/// Valid rows plus truncated and byte-flipped variants of each.
fn rows(spec: &LayoutSpec) -> Vec<Vec<u8>> {
    let key = matches!(spec.encoding, LayoutEncoding::KeyTuple);
    let valid: Vec<Vec<u8>> = (0..12i64)
        .map(|i| {
            let int = if i % 5 == 2 && !key {
                ScalarValue::Null
            } else {
                ScalarValue::Int64(i * 3 - 9)
            };
            let text = ScalarValue::String(format!("row_{i}_with_a_long_text_value_past_inline"));
            let mut raw = Vec::new();
            LayoutEncoder::encode_row(spec, &[int, text], &mut raw).unwrap();
            raw
        })
        .collect();
    let mut out = valid.clone();
    for raw in &valid {
        for extra in [&[0u8][..], &[0, 1, 2, 3, 4]] {
            out.push([raw.as_slice(), extra].concat());
        }
    }
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    for raw in &valid {
        for cut in [0, 1, raw.len() / 2, raw.len() - 1] {
            out.push(raw[..cut].to_vec());
        }
        for _ in 0..4 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let mut m = raw.clone();
            m[seed as usize % raw.len()] ^= 1 << ((seed >> 32) % 8);
            out.push(m);
        }
    }
    out.push(vec![0xff, 0xfe, 0xfd]);
    out
}

type Outcome = Result<DataChunk, String>;

fn chunk(spec: &LayoutSpec, wanted: &[FieldId], rows: usize) -> DataChunk {
    sagax_data::layout::empty_chunk_for_fields(spec, wanted, rows).unwrap()
}

fn run(
    reference: bool,
    spec: &LayoutSpec,
    entries: &[RowEntry<'_>],
    target: DecodeTarget<'_>,
    wanted: &[FieldId],
    fallback: Option<&dyn FallbackDecoder>,
) -> Outcome {
    let mut out = chunk(spec, wanted, entries.len());
    let res = if reference {
        ReferenceDecoder::decode_stage_with_scratch(
            spec,
            entries,
            wanted,
            target,
            &mut out.columns,
            &mut out.arena,
            fallback,
            &mut ReferenceScratch::default(),
        )
    } else {
        LayoutDecoder::decode_stage_with_scratch(
            spec,
            entries,
            wanted,
            target,
            &mut out.columns,
            &mut out.arena,
            fallback,
            &mut DecodeScratch::default(),
        )
    };
    res.map(|()| out).map_err(|e| e.to_string())
}

fn assert_same(label: &str, prod: Outcome, refe: Outcome) {
    match (prod, refe) {
        (Ok(p), Ok(r)) => {
            assert_eq!(p.columns.len(), r.columns.len(), "{label}");
            for (ci, (pc, rc)) in p.columns.iter().zip(&r.columns).enumerate() {
                assert_eq!(pc.len(), rc.len(), "{label} col {ci} length");
                for row in 0..pc.len() {
                    let valid = pc.validity.is_valid(row);
                    assert_eq!(
                        valid,
                        rc.validity.is_valid(row),
                        "{label} col {ci} row {row} validity"
                    );
                    if valid {
                        // SAFETY: both chunks own the arenas their views point into.
                        let (a, b) = unsafe { (pc.get_scalar(row), rc.get_scalar(row)) };
                        assert_eq!(a, b, "{label} col {ci} row {row}");
                    }
                }
            }
        }
        (Err(p), Err(r)) => assert_eq!(p, r, "{label} error"),
        (p, r) => panic!(
            "{label}: production ok={} reference ok={}",
            p.is_ok(),
            r.is_ok()
        ),
    }
}

fn check_page(
    spec: &LayoutSpec,
    blobs: &[&Vec<u8>],
    wanted: &[FieldId],
    fallback: Option<&dyn FallbackDecoder>,
    label: &str,
) {
    let key = matches!(spec.id, LayoutId::IndexKey(_));
    let entries: Vec<RowEntry<'_>> = blobs
        .iter()
        .enumerate()
        .map(|(i, raw)| RowEntry {
            key: if key { raw } else { &[] },
            value: if key { &[] } else { raw },
            doc_id: None,
            deleted: false,
            version: i as u64 + 1,
        })
        .collect();
    let n = entries.len();
    let mut selection = SelectionVector::default();
    selection.reset_flat(n);
    let picked: Vec<u16> = (0..n as u16).filter(|i| i % 3 == 1 || n == 1).collect();
    selection.set_indices(&picked);
    let targets: [(&str, DecodeTarget<'_>); 3] = [
        ("all", DecodeTarget::All),
        ("dense", DecodeTarget::Dense(&selection)),
        (
            "at",
            DecodeTarget::AtSelectedRows {
                selection: &selection,
                row_count: n,
            },
        ),
    ];
    for (name, target) in targets {
        assert_same(
            &format!("{label} {name}"),
            run(false, spec, &entries, target, wanted, fallback),
            run(true, spec, &entries, target, wanted, fallback),
        );
    }
}

#[test]
fn reference_decoder_equals_production_for_every_layout_and_target() {
    let fixed = &FixedFallback as &dyn FallbackDecoder;
    let fallbacks: [(&str, Option<&dyn FallbackDecoder>); 4] = [
        ("none", None),
        ("strict", Some(&NoFallbackDecoder)),
        ("per-field", Some(&PerFieldFallback)),
        ("into", Some(&IntoFallback)),
    ];
    let wanted_sets: [&[FieldId]; 4] = [
        &[FieldId(1), FieldId(2)],
        &[FieldId(2), FieldId(1)],
        &[FieldId(1)],
        &[FieldId(2)],
    ];
    for spec in specs() {
        let blobs = rows(&spec);
        let all: Vec<&Vec<u8>> = blobs.iter().collect();
        for wanted in wanted_sets {
            for (fname, fallback) in fallbacks {
                let label = format!("{:?} {fname} {wanted:?}", spec.encoding);
                check_page(&spec, &all, wanted, fallback, &format!("{label} page"));
                for (i, raw) in blobs.iter().enumerate() {
                    check_page(&spec, &[raw], wanted, fallback, &format!("{label} row {i}"));
                }
            }
        }
        // The two-value fallback only fits a two-field request.
        let label = format!("{:?} fixed", spec.encoding);
        let both = [FieldId(1), FieldId(2)];
        check_page(&spec, &all, &both, Some(fixed), &format!("{label} page"));
    }
}

/// Eight fields of every column family the layouts fill, and a host that fills each through a
/// different setter.
mod wide {
    use super::*;

    const LONG: &str = "a fallback value well past the inline size";

    fn field(id: u32, ty: DataType, encoding: FieldEncoding) -> LayoutField {
        LayoutField {
            field_id: FieldId(id),
            wire_tag: id,
            data_type: ty,
            encoding,
        }
    }

    pub fn spec(encoding: LayoutEncoding) -> LayoutSpec {
        let list = DataType::List(Box::new(DataType::Int64));
        LayoutSpec {
            id: if matches!(encoding, LayoutEncoding::KeyTuple) {
                LayoutId::IndexKey(IndexId(1))
            } else {
                LayoutId::CollectionValue(CollectionId(1))
            },
            encoding,
            fields: vec![
                field(1, DataType::Int64, FieldEncoding::SelfDescribingScalar),
                field(2, DataType::Float64, FieldEncoding::SelfDescribingScalar),
                field(3, DataType::String, FieldEncoding::LengthPrefixedString),
                field(4, DataType::Bool, FieldEncoding::BoolByte),
                field(5, DataType::Bytes, FieldEncoding::LengthPrefixedBytes),
                // An encoding that cannot fill a list column: a miss whose text names the type.
                field(6, list.clone(), FieldEncoding::VarIntSigned),
                field(
                    7,
                    DataType::FixedVector(4),
                    FieldEncoding::SelfDescribingScalar,
                ),
                field(8, DataType::Float64, FieldEncoding::FixedF64Le),
                field(9, list, FieldEncoding::List),
            ],
        }
    }

    fn value(fid: FieldId) -> ScalarValue {
        match fid.0 {
            1 => ScalarValue::Int64(7),
            2 => ScalarValue::Float64(1.5),
            3 => ScalarValue::String(LONG.to_owned()),
            4 => ScalarValue::Bool(true),
            5 => ScalarValue::Bytes(LONG.as_bytes().to_vec()),
            6 | 9 => ScalarValue::List(vec![ScalarValue::Int64(1), ScalarValue::Int64(2)]),
            7 => ScalarValue::FixedVector(vec![1.0, 2.0, 3.0, 4.0]),
            _ => ScalarValue::Null,
        }
    }

    pub struct Values;

    impl FallbackDecoder for Values {
        fn decode_fallback(
            &self,
            _: LayoutId,
            _: &RowEntry<'_>,
            wanted: &[FieldId],
        ) -> sagax_core::Result<Vec<ScalarValue>> {
            Ok(wanted.iter().map(|f| value(*f)).collect())
        }
    }

    /// The same values through the setters; `in_page` picks the view setters over the copying ones.
    pub struct Setters {
        pub in_page: bool,
    }

    impl FallbackDecoder for Setters {
        fn decode_fallback(
            &self,
            layout_id: LayoutId,
            entry: &RowEntry<'_>,
            wanted: &[FieldId],
        ) -> sagax_core::Result<Vec<ScalarValue>> {
            Values.decode_fallback(layout_id, entry, wanted)
        }

        fn decode_fallback_into<'p>(
            &self,
            _: LayoutId,
            _: &RowEntry<'p>,
            wanted: &[FieldId],
            row: &mut FallbackRow<'_, 'p>,
        ) -> sagax_core::Result<()> {
            for (i, fid) in wanted.iter().enumerate() {
                match (fid.0, self.in_page) {
                    (1, _) => row.set_i64(i, 7)?,
                    (2, _) => row.set_f64(i, 1.5)?,
                    (3, true) => row.set_str_in_page(i, LONG)?,
                    (3, false) => row.set_str_copied(i, LONG)?,
                    (4, _) => row.set_bool(i, true)?,
                    (5, true) => row.set_bytes_in_page(i, LONG.as_bytes())?,
                    (5, false) => row.set_bytes_copied(i, LONG.as_bytes())?,
                    (8, _) => row.set_null(i)?,
                    _ => row.set_scalar(i, &value(*fid))?,
                }
            }
            Ok(())
        }
    }

    /// Valid rows, rows whose scalars do not fit their column, and mangled copies of both.
    pub fn rows(spec: &LayoutSpec) -> Vec<Vec<u8>> {
        let ints = |i: i64| ScalarValue::List(vec![ScalarValue::Int64(i)]);
        let valid = |i: i64, bad: bool| {
            let (a, b) = if bad {
                (ScalarValue::Bool(true), ScalarValue::Bool(false))
            } else {
                (ScalarValue::Int64(i), ScalarValue::Float64(i as f64 / 2.0))
            };
            let values = [
                a,
                b,
                ScalarValue::String(format!("row_{i}_with_a_long_text_value_past_inline")),
                ScalarValue::Bool(i % 2 == 0),
                ScalarValue::Bytes(vec![i as u8; 20]),
                ScalarValue::Int64(i),
                ScalarValue::Int64(i),
                ScalarValue::Float64(i as f64),
                if bad {
                    ScalarValue::List(vec![ScalarValue::Bool(true)])
                } else {
                    ints(i)
                },
            ];
            let mut raw = Vec::new();
            LayoutEncoder::encode_row(spec, &values, &mut raw).unwrap();
            raw
        };
        let base: Vec<Vec<u8>> = (0..6).map(|i| valid(i, i % 3 == 1)).collect();
        let mut out = base.clone();
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        for raw in &base {
            for cut in [0, 1, raw.len() / 2, raw.len() - 1] {
                out.push(raw[..cut].to_vec());
            }
            out.push([raw.as_slice(), &[7u8]].concat());
            for _ in 0..4 {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let mut m = raw.clone();
                m[seed as usize % raw.len()] ^= 1 << ((seed >> 32) % 8);
                out.push(m);
            }
        }
        out
    }
}

#[test]
fn reference_decoder_equals_production_for_every_column_family_and_miss() {
    let fallbacks: [(&str, Option<&dyn FallbackDecoder>); 5] = [
        ("none", None),
        ("strict", Some(&NoFallbackDecoder)),
        ("values", Some(&wide::Values)),
        ("copied", Some(&wide::Setters { in_page: false })),
        ("in-page", Some(&wide::Setters { in_page: true })),
    ];
    let ids = |v: &[u32]| v.iter().map(|i| FieldId(*i)).collect::<Vec<_>>();
    let wanted_sets = [
        ids(&[1, 2, 3, 4, 5, 8]),
        ids(&[3, 1]),
        ids(&[6]),
        ids(&[7]),
        ids(&[9]),
        ids(&[1, 9, 5]),
    ];
    let encodings = [
        LayoutEncoding::TaggedPartList(TaggedPartHeader {
            magic: b"TPL\x01".to_vec(),
            has_priority: true,
            has_name: false,
        }),
        LayoutEncoding::FixedTuple,
        LayoutEncoding::KeyTuple,
    ];
    for encoding in encodings {
        let spec = wide::spec(encoding);
        let blobs = wide::rows(&spec);
        let all: Vec<&Vec<u8>> = blobs.iter().collect();
        for wanted in &wanted_sets {
            for (fname, fallback) in fallbacks {
                let label = format!("{:?} {fname} {wanted:?}", spec.encoding);
                check_page(&spec, &all, wanted, fallback, &format!("{label} page"));
                for (i, raw) in blobs.iter().enumerate() {
                    check_page(&spec, &[raw], wanted, fallback, &format!("{label} row {i}"));
                }
            }
        }
    }
}
