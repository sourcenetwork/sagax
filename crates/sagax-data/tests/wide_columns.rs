//! Fixed-width fields (both byte orders, DFV1 counters) through the gather pass must equal the
//! reference decoder, including rows whose value is the wrong length or another counter kind.

use sagax_core::{CollectionId, DataType, FieldId, IndexId, ScalarValue};
use sagax_data::layout::reference::{ReferenceDecoder, ReferenceScratch};
use sagax_data::{
    DecodeScratch, DecodeTarget, FallbackDecoder, FieldEncoding, LayoutDecoder, LayoutEncoder,
    LayoutEncoding, LayoutField, LayoutId, LayoutSpec, RowEntry, SelectionVector, TaggedPartHeader,
};

type Cells = Vec<Vec<Option<ScalarValue>>>;

fn field(i: u32, data_type: DataType, encoding: FieldEncoding) -> LayoutField {
    LayoutField {
        field_id: FieldId(i),
        wire_tag: i + 1,
        data_type,
        encoding,
    }
}

fn wide_fields() -> Vec<LayoutField> {
    use DataType::{Float64, Int64, Timestamp};
    use FieldEncoding::{FixedF64Be, FixedF64Le, FixedI64Be, FixedI64Le};
    vec![
        field(0, Int64, FixedI64Le),
        field(1, Int64, FixedI64Be),
        field(2, Float64, FixedF64Le),
        field(3, Float64, FixedF64Be),
        field(4, Timestamp, FixedI64Be),
        field(5, Timestamp, FixedI64Le),
    ]
}

fn wide_values(i: i64) -> Vec<ScalarValue> {
    vec![
        ScalarValue::Int64(i * 1_000_003 - 77),
        ScalarValue::Int64(-i * 0x0102_0304_0506),
        ScalarValue::Float64(i as f64 * 0.25 - 3.0),
        ScalarValue::Float64(-(i as f64) * 1e10),
        ScalarValue::Timestamp(i * 99 + 5),
        ScalarValue::Timestamp(i64::MIN + i),
    ]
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

fn varint(mut v: u64, out: &mut Vec<u8>) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        out.push(if v == 0 { b } else { b | 0x80 });
        if v == 0 {
            break;
        }
    }
}

/// A tagged row holding `parts` as (tag, payload); the payload length is the caller's.
fn tagged_row(parts: &[(u32, Vec<u8>)]) -> Vec<u8> {
    let mut b = Vec::new();
    varint(parts.len() as u64, &mut b);
    for (tag, val) in parts {
        varint(u64::from(*tag), &mut b);
        b.push(0);
        varint(val.len() as u64, &mut b);
        b.extend_from_slice(val);
    }
    b
}

/// A DFV1 document of (name, kind, payload) parts.
fn dfv1_row(parts: &[(&str, u8, Vec<u8>)]) -> Vec<u8> {
    let mut b = b"DFV\x01".to_vec();
    b.extend_from_slice(&(parts.len() as u32).to_be_bytes());
    for (name, kind, val) in parts {
        b.extend_from_slice(&[0, 0, 0, 1, *kind]);
        b.extend_from_slice(&1u64.to_be_bytes());
        b.extend_from_slice(&(name.len() as u32).to_be_bytes());
        b.extend_from_slice(name.as_bytes());
        b.extend_from_slice(&(val.len() as u32).to_be_bytes());
        b.extend_from_slice(val);
    }
    b
}

fn entries<'a>(spec: &LayoutSpec, blobs: &'a [Vec<u8>]) -> Vec<RowEntry<'a>> {
    let key = matches!(spec.id, LayoutId::IndexKey(_));
    blobs
        .iter()
        .enumerate()
        .map(|(i, raw)| RowEntry {
            key: if key { raw } else { &[] },
            value: if key { &[] } else { raw },
            doc_id: None,
            deleted: false,
            version: i as u64 + 1,
        })
        .collect()
}

/// Every wanted field becomes a null-like sentinel by type, so a fallback row is recognisable.
struct Sentinel(Vec<DataType>);

impl FallbackDecoder for Sentinel {
    fn decode_fallback(
        &self,
        _: LayoutId,
        _: &RowEntry<'_>,
        wanted: &[FieldId],
    ) -> sagax_core::Result<Vec<ScalarValue>> {
        Ok(wanted
            .iter()
            .map(|f| match &self.0[f.0 as usize] {
                DataType::Int64 => ScalarValue::Int64(-1),
                DataType::Float64 => ScalarValue::Float64(-1.5),
                _ => ScalarValue::Timestamp(-2),
            })
            .collect())
    }
}

fn decode(
    production: bool,
    spec: &LayoutSpec,
    entries: &[RowEntry<'_>],
    wanted: &[FieldId],
    target: DecodeTarget<'_>,
    fallback: Option<&dyn FallbackDecoder>,
    scratch: &mut DecodeScratch,
) -> Result<Cells, String> {
    let mut out = sagax_data::layout::empty_chunk_for_fields(spec, wanted, entries.len())
        .map_err(|e| e.to_string())?;
    let res = if production {
        LayoutDecoder::decode_stage_with_scratch(
            spec,
            entries,
            wanted,
            target,
            &mut out.columns,
            &mut out.arena,
            fallback,
            scratch,
        )
    } else {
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
    };
    res.map_err(|e| e.to_string())?;
    Ok(out
        .columns
        .iter()
        .map(|c| {
            (0..c.len())
                // SAFETY: the chunk owns the arena its views point into.
                .map(|r| c.validity.is_valid(r).then(|| unsafe { c.get_scalar(r) }))
                .collect()
        })
        .collect())
}

/// Production equals the reference for every target and both fallback choices; returns whether the
/// run without a fallback failed, so a test can insist that the damage was seen.
fn agree(spec: &LayoutSpec, blobs: &[Vec<u8>], wanted: &[FieldId], label: &str) -> bool {
    let entries = entries(spec, blobs);
    let n = entries.len();
    let types: Vec<DataType> = spec.fields.iter().map(|f| f.data_type.clone()).collect();
    let sentinel = Sentinel(types);
    let mut dense = SelectionVector::default();
    dense.reset_flat(n);
    let order: Vec<u16> = (0..n as u16).rev().chain(0..n as u16).collect();
    dense.set_indices(&order);
    let mut ascending = SelectionVector::default();
    ascending.reset_flat(n);
    let odd: Vec<u16> = (0..n as u16).filter(|r| r % 2 == 1).collect();
    ascending.set_indices(&odd);
    let mut failed = false;
    let mut scratch = DecodeScratch::default();
    for (tname, target) in [
        ("all", DecodeTarget::All),
        ("dense", DecodeTarget::Dense(&dense)),
        (
            "at",
            DecodeTarget::AtSelectedRows {
                selection: &ascending,
                row_count: n,
            },
        ),
    ] {
        for (fname, fallback) in [
            ("none", None),
            ("sentinel", Some(&sentinel as &dyn FallbackDecoder)),
        ] {
            let p = decode(true, spec, &entries, wanted, target, fallback, &mut scratch);
            let r = decode(
                false,
                spec,
                &entries,
                wanted,
                target,
                fallback,
                &mut scratch,
            );
            assert_eq!(
                format!("{p:?}"),
                format!("{r:?}"),
                "{label} {tname} {fname}"
            );
            failed |= fname == "none" && p.is_err();
        }
    }
    failed
}

fn all_fields(n: u32) -> Vec<FieldId> {
    (0..n).map(FieldId).collect()
}

#[test]
fn fixed_width_fields_in_a_fixed_tuple_equal_the_reference() {
    let spec = spec_of(LayoutEncoding::FixedTuple, wide_fields());
    let blobs: Vec<Vec<u8>> = (0..40)
        .map(|i| {
            let mut raw = Vec::new();
            LayoutEncoder::encode_row(&spec, &wide_values(i), &mut raw).unwrap();
            raw
        })
        .collect();
    assert!(!agree(&spec, &blobs, &all_fields(6), "fixed all"));
    let reversed = [FieldId(5), FieldId(1), FieldId(1), FieldId(3)];
    assert!(!agree(&spec, &blobs, &reversed, "fixed subset"));
}

#[test]
fn a_tagged_value_of_the_wrong_length_is_decoded_like_the_reference() {
    let spec = spec_of(
        LayoutEncoding::TaggedPartList(TaggedPartHeader {
            magic: Vec::new(),
            has_priority: false,
            has_name: false,
        }),
        wide_fields(),
    );
    let bytes = |v: &ScalarValue, i: usize| -> Vec<u8> {
        let (le, be) = match v {
            ScalarValue::Int64(n) | ScalarValue::Timestamp(n) => (n.to_le_bytes(), n.to_be_bytes()),
            ScalarValue::Float64(f) => (f.to_le_bytes(), f.to_be_bytes()),
            _ => unreachable!(),
        };
        if matches!(i, 0 | 2 | 5) { le } else { be }.to_vec()
    };
    let blobs: Vec<Vec<u8>> = (0..48usize)
        .map(|row| {
            let vals = wide_values(row as i64);
            let mut parts: Vec<(u32, Vec<u8>)> = vals
                .iter()
                .enumerate()
                .map(|(i, v)| (i as u32 + 1, bytes(v, i)))
                .collect();
            match row % 6 {
                // Too short, too long, empty.
                1 => parts[row % 6].1.truncate(3),
                2 => parts[3].1.push(0),
                3 => parts[2].1.clear(),
                _ => {}
            }
            // The last occurrence of a tag wins: a good value after a bad one is good.
            if row % 6 == 4 {
                parts.insert(0, (1, vec![9, 9]));
            }
            tagged_row(&parts)
        })
        .collect();
    assert!(agree(&spec, &blobs, &all_fields(6), "tagged all"));
    assert!(agree(
        &spec,
        &blobs,
        &[FieldId(3), FieldId(0)],
        "tagged two"
    ));
}

#[test]
fn dfv1_counters_equal_the_reference_for_every_counter_kind() {
    use DataType::{Float64, Int64};
    let spec = spec_of(
        LayoutEncoding::DefraDfv1(vec!["i".to_owned(), "f".to_owned(), "g".to_owned()]),
        vec![
            field(0, Int64, FieldEncoding::DefraCborScalar),
            field(1, Float64, FieldEncoding::DefraCborScalar),
            field(2, Float64, FieldEncoding::DefraCborScalar),
        ],
    );
    let counter = |kind: u8, len: usize, seed: i64| -> (u8, Vec<u8>) {
        let mut b = match kind {
            1 => (seed * 31 - 700).to_be_bytes().to_vec(),
            2 => (seed as f32 * 0.5).to_be_bytes().to_vec(),
            _ => (seed as f64 * -0.125).to_be_bytes().to_vec(),
        };
        b.resize(len.min(b.len()), 0);
        (kind, b)
    };
    let blobs: Vec<Vec<u8>> = (0..48i64)
        .map(|row| {
            // Int64 counter into a Float64 column, Float32 and Float64 counters, an empty
            // counter and a cut one.
            let (ki, kf, kg) = match row % 4 {
                0 => (1, 3, 3),
                1 => (1, 1, 2),
                2 => (1, 3, 1),
                _ => (1, 2, 3),
            };
            let cut = |len: usize| if row % 7 == 3 { len } else { 8 };
            let (a, b, c) = (
                counter(ki, cut(3), row),
                counter(kf, 8, row),
                counter(kg, cut(0), row),
            );
            dfv1_row(&[("i", a.0, a.1), ("f", b.0, b.1), ("g", c.0, c.1)])
        })
        .collect();
    assert!(agree(&spec, &blobs, &all_fields(3), "dfv1 counters all"));
    let ok: Vec<Vec<u8>> = (0..48i64)
        .map(|row| {
            let (a, b, c) = (counter(1, 8, row), counter(3, 8, row), counter(3, 8, -row));
            dfv1_row(&[("g", c.0, c.1), ("i", a.0, a.1), ("f", b.0, b.1)])
        })
        .collect();
    assert!(!agree(&spec, &ok, &all_fields(3), "dfv1 counters valid"));
}
