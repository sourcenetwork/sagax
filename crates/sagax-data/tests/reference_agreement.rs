//! The production decoder must equal the reference decoder: values, validity, order and errors,
//! for every layout encoding and decode target, over valid and mangled rows.

use sagax_core::{CollectionId, DataType, FieldId, ScalarValue};
use sagax_data::layout::NoFallbackDecoder;
use sagax_data::layout::reference::{ReferenceDecoder, ReferenceScratch};
use sagax_data::{
    DataChunk, DecodeScratch, DecodeTarget, FallbackDecoder, FieldEncoding, LayoutDecoder,
    LayoutEncoder, LayoutEncoding, LayoutField, LayoutId, LayoutSpec, RowEntry, SelectionVector,
    TaggedPartHeader,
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
        id: LayoutId::CollectionValue(CollectionId(1)),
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
    fallback: &dyn FallbackDecoder,
) -> Outcome {
    let wanted = [FieldId(1), FieldId(2)];
    let mut out = chunk(spec, &wanted, entries.len());
    let res = if reference {
        ReferenceDecoder::decode_stage_with_scratch(
            spec,
            entries,
            &wanted,
            target,
            &mut out.columns,
            &mut out.arena,
            Some(fallback),
            &mut ReferenceScratch::default(),
        )
    } else {
        LayoutDecoder::decode_stage_with_scratch(
            spec,
            entries,
            &wanted,
            target,
            &mut out.columns,
            &mut out.arena,
            Some(fallback),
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

fn check_page(spec: &LayoutSpec, blobs: &[&Vec<u8>], fallback: &dyn FallbackDecoder, label: &str) {
    let key = matches!(spec.encoding, LayoutEncoding::KeyTuple);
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
            run(false, spec, &entries, target, fallback),
            run(true, spec, &entries, target, fallback),
        );
    }
}

#[test]
fn reference_decoder_equals_production_for_every_layout_and_target() {
    for spec in specs() {
        let blobs = rows(&spec);
        for (fname, fallback) in [
            ("strict", &NoFallbackDecoder as &dyn FallbackDecoder),
            ("fixed", &FixedFallback as &dyn FallbackDecoder),
        ] {
            let label = format!("{:?} {fname}", spec.encoding);
            let all: Vec<&Vec<u8>> = blobs.iter().collect();
            check_page(&spec, &all, fallback, &format!("{label} page"));
            for (i, raw) in blobs.iter().enumerate() {
                check_page(&spec, &[raw], fallback, &format!("{label} row {i}"));
            }
        }
    }
}
