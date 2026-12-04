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
    run_with(
        reference,
        spec,
        entries,
        target,
        wanted,
        fallback,
        &mut DecodeScratch::default(),
    )
}

/// [`run`] with the production decoder's scratch lent by the caller, so it can be warm.
fn run_with(
    reference: bool,
    spec: &LayoutSpec,
    entries: &[RowEntry<'_>],
    target: DecodeTarget<'_>,
    wanted: &[FieldId],
    fallback: Option<&dyn FallbackDecoder>,
    scratch: &mut DecodeScratch,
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
            scratch,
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
    check_page_with(
        &mut DecodeScratch::default(),
        spec,
        blobs,
        wanted,
        fallback,
        label,
    );
}

/// [`check_page`] decoding every target through the caller's scratch.
fn check_page_with(
    scratch: &mut DecodeScratch,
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
    // A dense selection may name a row more than once and in any order.
    let repeated: Vec<u16> = picked
        .iter()
        .rev()
        .chain(&picked)
        .copied()
        .chain([0])
        .collect();
    let mut repeats = SelectionVector::default();
    repeats.reset_flat(n);
    repeats.set_indices(&repeated);
    let targets: [(&str, DecodeTarget<'_>); 4] = [
        ("all", DecodeTarget::All),
        ("dense", DecodeTarget::Dense(&selection)),
        ("dense-repeated", DecodeTarget::Dense(&repeats)),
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
            run_with(false, spec, &entries, target, wanted, fallback, scratch),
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

/// Random wanted sets (order, duplicates, missing fields), shuffled and duplicated parts, long
/// values, truncated and extended rows, one-stage and two-stage, against the reference.
mod staged_random {
    use super::*;
    use sagax_data::layout::{DecodeProgram, SlotTable, Stage};

    const N: u32 = 8;
    const LONG: &str = "a text value well past the twelve byte inline size of a view";

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    fn data_type(i: u32) -> DataType {
        match i % 3 {
            0 => DataType::Int64,
            1 => DataType::String,
            _ => DataType::Float64,
        }
    }

    fn layouts() -> Vec<LayoutSpec> {
        let make = |encoding: LayoutEncoding| {
            let dfv1 = matches!(encoding, LayoutEncoding::DefraDfv1(_));
            LayoutSpec {
                id: if matches!(encoding, LayoutEncoding::KeyTuple) {
                    LayoutId::IndexKey(IndexId(1))
                } else {
                    LayoutId::CollectionValue(CollectionId(1))
                },
                encoding,
                fields: (0..N)
                    .map(|i| LayoutField {
                        field_id: FieldId(i),
                        wire_tag: i + 1,
                        data_type: data_type(i),
                        encoding: if dfv1 {
                            FieldEncoding::DefraCborScalar
                        } else {
                            match i % 3 {
                                0 => FieldEncoding::VarIntSigned,
                                1 => FieldEncoding::LengthPrefixedString,
                                _ => FieldEncoding::FixedF64Le,
                            }
                        },
                    })
                    .collect(),
            }
        };
        vec![
            make(LayoutEncoding::DefraDfv1(
                (0..N).map(|i| format!("f{i}")).collect(),
            )),
            make(LayoutEncoding::TaggedPartList(TaggedPartHeader {
                magic: b"TPL\x01".to_vec(),
                has_priority: true,
                has_name: true,
            })),
            make(LayoutEncoding::FixedTuple),
            make(LayoutEncoding::KeyTuple),
        ]
    }

    fn value(rng: &mut Rng, i: u32, row: usize, key: bool) -> ScalarValue {
        if !key && rng.below(5) == 0 {
            return ScalarValue::Null;
        }
        match i % 3 {
            0 => ScalarValue::Int64(rng.below(100) as i64 - 50),
            1 if rng.below(2) == 0 => ScalarValue::String(format!("{LONG} {row} {i}")),
            1 => ScalarValue::String(format!("s{i}")),
            _ => ScalarValue::Float64(row as f64 * 0.5 + i as f64),
        }
    }

    fn cbor(v: &ScalarValue) -> Vec<u8> {
        match v {
            ScalarValue::Int64(n) if *n >= 0 => vec![0x18, *n as u8],
            ScalarValue::Int64(n) => vec![0x38, (-1 - *n) as u8],
            ScalarValue::String(s) => [&[0x78, s.len() as u8][..], s.as_bytes()].concat(),
            ScalarValue::Float64(f) => [&[0xfb][..], &f.to_be_bytes()].concat(),
            _ => Vec::new(),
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

    fn payload(v: &ScalarValue) -> Vec<u8> {
        let mut out = Vec::new();
        match v {
            ScalarValue::Int64(n) => varint(((n << 1) ^ (n >> 63)) as u64, &mut out),
            ScalarValue::String(s) => out.extend_from_slice(s.as_bytes()),
            ScalarValue::Float64(f) => out.extend_from_slice(&f.to_le_bytes()),
            _ => {}
        }
        out
    }

    /// Parts in the given order, duplicates allowed, as a `DFV\x01` document.
    fn dfv1_doc(parts: &[(u32, ScalarValue)]) -> Vec<u8> {
        let mut b = b"DFV\x01".to_vec();
        b.extend_from_slice(&(parts.len() as u32).to_be_bytes());
        for (i, v) in parts {
            let name = format!("f{i}");
            let val = cbor(v);
            b.extend_from_slice(&[0, 0, 0, 1, 0]);
            b.extend_from_slice(&1u64.to_be_bytes());
            b.extend_from_slice(&(name.len() as u32).to_be_bytes());
            b.extend_from_slice(name.as_bytes());
            b.extend_from_slice(&(val.len() as u32).to_be_bytes());
            b.extend_from_slice(&val);
        }
        b
    }

    fn tagged_doc(parts: &[(u32, ScalarValue)]) -> Vec<u8> {
        let mut b = b"TPL\x01".to_vec();
        varint(parts.len() as u64, &mut b);
        for (i, v) in parts {
            let name = format!("n{i}");
            let val = payload(v);
            varint(u64::from(i + 1), &mut b);
            b.push(0);
            varint(1, &mut b);
            varint(name.len() as u64, &mut b);
            b.extend_from_slice(name.as_bytes());
            varint(val.len() as u64, &mut b);
            b.extend_from_slice(&val);
        }
        b
    }

    /// Valid, shuffled, duplicated, truncated, extended and bit-flipped rows of one layout.
    fn rows(spec: &LayoutSpec, rng: &mut Rng) -> Vec<Vec<u8>> {
        let key = matches!(spec.encoding, LayoutEncoding::KeyTuple);
        let mut valid = Vec::new();
        for row in 0..14 {
            let vals: Vec<ScalarValue> = (0..N).map(|i| value(rng, i, row, key)).collect();
            let raw = match &spec.encoding {
                LayoutEncoding::DefraDfv1(_) | LayoutEncoding::TaggedPartList(_) => {
                    let mut parts: Vec<(u32, ScalarValue)> =
                        (0..N).zip(vals).filter(|(_, v)| !v.is_null()).collect();
                    for k in (1..parts.len()).rev() {
                        parts.swap(k, rng.below(k + 1));
                    }
                    if row % 3 == 0 && !parts.is_empty() {
                        let (i, _) = parts[rng.below(parts.len())];
                        parts.push((i, value(rng, i, row + 100, false)));
                    }
                    if matches!(spec.encoding, LayoutEncoding::DefraDfv1(_)) {
                        dfv1_doc(&parts)
                    } else {
                        tagged_doc(&parts)
                    }
                }
                _ => {
                    let mut raw = Vec::new();
                    LayoutEncoder::encode_row(spec, &vals, &mut raw).unwrap();
                    raw
                }
            };
            valid.push(raw);
        }
        let mut out = valid.clone();
        for raw in &valid {
            out.push([raw.as_slice(), &[0u8, 1]].concat());
            for cut in [0, 1, raw.len() / 3, raw.len() / 2, raw.len() - 1] {
                out.push(raw[..cut].to_vec());
            }
            for _ in 0..3 {
                let mut m = raw.clone();
                let at = rng.below(m.len());
                m[at] ^= 1 << rng.below(8);
                out.push(m);
            }
        }
        out
    }

    /// The reference's single-field decode per field, else a sentinel: a consistent fallback.
    struct Consistent(LayoutSpec);

    impl FallbackDecoder for Consistent {
        fn decode_fallback(
            &self,
            _: LayoutId,
            entry: &RowEntry<'_>,
            wanted: &[FieldId],
        ) -> sagax_core::Result<Vec<ScalarValue>> {
            let spec = &self.0;
            Ok(wanted
                .iter()
                .map(|fid| {
                    let mut out = chunk(spec, &[*fid], 1);
                    let one = [*entry];
                    ReferenceDecoder::decode_stage_with_scratch(
                        spec,
                        &one,
                        &[*fid],
                        DecodeTarget::All,
                        &mut out.columns,
                        &mut out.arena,
                        None,
                        &mut ReferenceScratch::default(),
                    )
                    .ok()
                    .map(|()| {
                        // SAFETY: `out` owns the arena its view points into; the value is
                        // copied out before it drops.
                        unsafe { out.columns[0].get_scalar(0) }
                    })
                    .unwrap_or_else(|| {
                        match spec.field(*fid).map(|f| &f.data_type) {
                            Some(DataType::Int64) => ScalarValue::Int64(-999),
                            Some(DataType::Float64) => ScalarValue::Float64(-9.5),
                            _ => ScalarValue::String("sentinel".to_owned()),
                        }
                    })
                })
                .collect())
        }
    }

    fn entries_of<'a>(spec: &LayoutSpec, blobs: &[&'a Vec<u8>]) -> Vec<RowEntry<'a>> {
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

    #[test]
    fn one_stage_decode_equals_the_reference_for_random_wanted_sets() {
        let mut rng = Rng(0x2545_f491_4f6c_dd1d);
        // One scratch for every layout, page and wanted set: stale program or table state shows.
        let mut scratch = DecodeScratch::default();
        for spec in layouts() {
            let blobs = rows(&spec, &mut rng);
            let consistent = Consistent(spec.clone());
            for set in 0..30 {
                // Every tenth set is wider than 64 slots: a second mask word per bucket.
                let len = if set % 10 == 0 {
                    65 + rng.below(70)
                } else {
                    rng.below(8)
                };
                let wanted: Vec<FieldId> = (0..len)
                    .map(|_| FieldId(rng.below(N as usize) as u32))
                    .collect();
                let page: Vec<&Vec<u8>> = if set % 3 == 0 {
                    blobs.iter().collect()
                } else {
                    (0..1 + rng.below(8))
                        .map(|_| &blobs[rng.below(blobs.len())])
                        .collect()
                };
                let fallbacks: [(&str, Option<&dyn FallbackDecoder>); 2] =
                    [("none", None), ("consistent", Some(&consistent))];
                for (fname, fallback) in fallbacks {
                    check_page_with(
                        &mut scratch,
                        &spec,
                        &page,
                        &wanted,
                        fallback,
                        &format!("{:?} {fname} {wanted:?} set {set}", spec.encoding),
                    );
                }
            }
        }
    }

    /// Both stages of `program` over `entries` with the survivors of the second stage, against the
    /// reference's union decode; the scratch and table are the caller's, so they stay warm.
    #[allow(clippy::too_many_arguments)]
    fn check_two_stage(
        spec: &LayoutSpec,
        entries: &[RowEntry<'_>],
        wanted: &[FieldId],
        stage1: usize,
        survivors: &[u16],
        fallback: &Consistent,
        scratch: &mut DecodeScratch,
        table: &mut SlotTable,
        label: &str,
    ) {
        let n = entries.len();
        let program = DecodeProgram::build(spec, wanted, stage1).unwrap();
        let mut sel = SelectionVector::default();
        sel.reset_flat(n);
        sel.set_indices(survivors);
        let mut out = chunk(spec, wanted, n);
        for (stage, target) in [
            (Stage::First, DecodeTarget::All),
            (
                Stage::Second,
                DecodeTarget::AtSelectedRows {
                    selection: &sel,
                    row_count: n,
                },
            ),
        ] {
            LayoutDecoder::decode_staged(
                &program,
                entries,
                stage,
                target,
                &mut out.columns,
                &mut out.arena,
                Some(fallback),
                table,
                scratch,
            )
            .unwrap();
        }
        let expect = run(
            true,
            spec,
            entries,
            DecodeTarget::All,
            wanted,
            Some(fallback),
        )
        .unwrap();
        for (ci, (got, want)) in out.columns.iter().zip(&expect.columns).enumerate() {
            for row in 0..n {
                if ci >= stage1 && !survivors.contains(&(row as u16)) {
                    continue;
                }
                let valid = got.validity.is_valid(row);
                assert_eq!(
                    valid,
                    want.validity.is_valid(row),
                    "{label} col {ci} row {row}"
                );
                if valid {
                    // SAFETY: both chunks own the arenas their views point into.
                    let (a, b) = unsafe { (got.get_scalar(row), want.get_scalar(row)) };
                    assert_eq!(a, b, "{label} col {ci} row {row}");
                }
            }
        }
    }

    #[test]
    fn two_stage_decode_equals_the_reference_union_with_a_consistent_fallback() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        for spec in layouts() {
            let blobs = rows(&spec, &mut rng);
            let consistent = Consistent(spec.clone());
            let page: Vec<&Vec<u8>> = blobs.iter().collect();
            let entries = entries_of(&spec, &page);
            let n = entries.len();
            for set in 0..25 {
                let len = 1 + rng.below(7);
                let wanted: Vec<FieldId> = (0..len)
                    .map(|_| FieldId(rng.below(N as usize) as u32))
                    .collect();
                let stage1 = rng.below(len + 1);
                let survivors: Vec<u16> = (0..n as u16).filter(|_| rng.below(3) == 0).collect();
                check_two_stage(
                    &spec,
                    &entries,
                    &wanted,
                    stage1,
                    &survivors,
                    &consistent,
                    &mut DecodeScratch::default(),
                    &mut SlotTable::default(),
                    &format!("{:?} {wanted:?} stage1 {stage1} set {set}", spec.encoding),
                );
            }
        }
    }

    #[test]
    fn two_stage_decode_agrees_with_the_reference_at_every_chunk_size_through_one_warm_scratch() {
        let mut rng = Rng(0x0dd_ba11_5eed_1234);
        let (mut scratch, mut table) = (DecodeScratch::default(), SlotTable::default());
        for spec in layouts() {
            let blobs = rows(&spec, &mut rng);
            let consistent = Consistent(spec.clone());
            for size in 1..=1024usize {
                let page: Vec<&Vec<u8>> = (0..size)
                    .map(|i| &blobs[(i * 7 + 3) % blobs.len()])
                    .collect();
                let entries = entries_of(&spec, &page);
                let len = 1 + rng.below(6);
                let wanted: Vec<FieldId> = (0..len)
                    .map(|_| FieldId(rng.below(N as usize) as u32))
                    .collect();
                let stage1 = rng.below(len + 1);
                let survivors: Vec<u16> = (0..size as u16).filter(|_| rng.below(3) == 0).collect();
                check_two_stage(
                    &spec,
                    &entries,
                    &wanted,
                    stage1,
                    &survivors,
                    &consistent,
                    &mut scratch,
                    &mut table,
                    &format!("{:?} size {size} {wanted:?} stage1 {stage1}", spec.encoding),
                );
            }
        }
    }

    #[test]
    fn a_row_that_misses_only_in_the_second_stage_reaches_the_fallback_once() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        struct Counting(Consistent, AtomicUsize);
        impl FallbackDecoder for Counting {
            fn decode_fallback(
                &self,
                id: LayoutId,
                entry: &RowEntry<'_>,
                wanted: &[FieldId],
            ) -> sagax_core::Result<Vec<ScalarValue>> {
                self.1.fetch_add(1, Ordering::Relaxed);
                self.0.decode_fallback(id, entry, wanted)
            }
        }
        let spec = layouts().remove(1);
        // A String field whose payload is not UTF-8: a miss in the second-stage slot only.
        let bad = {
            let mut b = b"TPL\x01".to_vec();
            varint(2, &mut b);
            for (tag, val) in [(1u64, vec![10u8]), (2, vec![0xff, 0xfe])] {
                varint(tag, &mut b);
                b.push(0);
                varint(1, &mut b);
                varint(0, &mut b);
                varint(val.len() as u64, &mut b);
                b.extend_from_slice(&val);
            }
            b
        };
        let blobs = [&bad];
        let entries = entries_of(&spec, &blobs);
        let wanted = [FieldId(0), FieldId(1)];
        let program = DecodeProgram::build(&spec, &wanted, 1).unwrap();
        let fb = Counting(Consistent(spec.clone()), AtomicUsize::new(0));
        let mut out = chunk(&spec, &wanted, 1);
        let mut scratch = DecodeScratch::default();
        let mut table = SlotTable::default();
        let mut sel = SelectionVector::default();
        sel.reset_flat(1);
        for (stage, target) in [
            (Stage::First, DecodeTarget::All),
            (
                Stage::Second,
                DecodeTarget::AtSelectedRows {
                    selection: &sel,
                    row_count: 1,
                },
            ),
        ] {
            LayoutDecoder::decode_staged(
                &program,
                &entries,
                stage,
                target,
                &mut out.columns,
                &mut out.arena,
                Some(&fb),
                &mut table,
                &mut scratch,
            )
            .unwrap();
        }
        assert_eq!(fb.1.load(Ordering::Relaxed), 1);
        assert_eq!(scratch.fallback_rows(), 1);
        // SAFETY: the chunk owns the arena its views point into.
        let (a, b) = unsafe { (out.columns[0].get_scalar(0), out.columns[1].get_scalar(0)) };
        assert_eq!(
            a,
            ScalarValue::Int64(5),
            "the first stage value is the layout's"
        );
        assert_eq!(b, ScalarValue::String("sentinel".to_owned()));
    }

    #[test]
    fn page_sizes_up_to_a_full_chunk_agree_with_the_reference_through_one_warm_scratch() {
        let mut rng = Rng(0x1234_5678_9abc_def1);
        let mut scratch = DecodeScratch::default();
        for spec in layouts() {
            let blobs = rows(&spec, &mut rng);
            let consistent = Consistent(spec.clone());
            for size in [1usize, 2, 63, 64, 65, 129, 511, 1023, 1024] {
                let page: Vec<&Vec<u8>> = (0..size)
                    .map(|i| &blobs[(i * 7 + 3) % blobs.len()])
                    .collect();
                let len = if size % 2 == 1 {
                    65 + rng.below(20)
                } else {
                    1 + rng.below(6)
                };
                let wanted: Vec<FieldId> = (0..len)
                    .map(|_| FieldId(rng.below(N as usize) as u32))
                    .collect();
                for (fname, fallback) in [
                    ("none", None),
                    ("consistent", Some(&consistent as &dyn FallbackDecoder)),
                ] {
                    check_page_with(
                        &mut scratch,
                        &spec,
                        &page,
                        &wanted,
                        fallback,
                        &format!(
                            "{:?} {fname} size {size} wanted {}",
                            spec.encoding,
                            wanted.len()
                        ),
                    );
                }
            }
        }
    }

    /// A tagged row whose second field (tag 1, a String) is not UTF-8: a second-stage miss only.
    fn second_stage_miss_row() -> Vec<u8> {
        let mut b = b"TPL\x01".to_vec();
        varint(2, &mut b);
        for (tag, val) in [(1u64, vec![10u8]), (2, vec![0xff, 0xfe])] {
            varint(tag, &mut b);
            b.push(0);
            varint(1, &mut b);
            varint(0, &mut b);
            varint(val.len() as u64, &mut b);
            b.extend_from_slice(&val);
        }
        b
    }

    #[test]
    fn a_second_stage_miss_overwrites_the_first_stage_columns_with_the_fallback() {
        struct Other;
        impl FallbackDecoder for Other {
            fn decode_fallback(
                &self,
                _: LayoutId,
                _: &RowEntry<'_>,
                wanted: &[FieldId],
            ) -> sagax_core::Result<Vec<ScalarValue>> {
                Ok(wanted.iter().map(|_| ScalarValue::Null).collect())
            }
        }
        let spec = layouts().remove(1);
        let bad = second_stage_miss_row();
        let blobs = [&bad];
        let entries = entries_of(&spec, &blobs);
        let wanted = [FieldId(0), FieldId(1)];
        let program = DecodeProgram::build(&spec, &wanted, 1).unwrap();
        let mut out = chunk(&spec, &wanted, 1);
        let (mut table, mut scratch) = (SlotTable::default(), DecodeScratch::default());
        let mut sel = SelectionVector::default();
        sel.reset_flat(1);
        for (stage, target) in [
            (Stage::First, DecodeTarget::All),
            (
                Stage::Second,
                DecodeTarget::AtSelectedRows {
                    selection: &sel,
                    row_count: 1,
                },
            ),
        ] {
            LayoutDecoder::decode_staged(
                &program,
                &entries,
                stage,
                target,
                &mut out.columns,
                &mut out.arena,
                Some(&Other),
                &mut table,
                &mut scratch,
            )
            .unwrap();
        }
        // The first stage decoded Int64(5); the whole row went to the fallback, which says null.
        assert!(
            !out.columns[0].validity.is_valid(0),
            "the stage 1 column holds the fallback"
        );
        assert!(!out.columns[1].validity.is_valid(0));
    }

    /// A tagged row both programs frame and convert: tag 1 an Int64-sized part, tag 2 UTF-8 text.
    fn second_stage_ok_row() -> Vec<u8> {
        let mut b = b"TPL\x01".to_vec();
        varint(2, &mut b);
        for (tag, val) in [(1u64, vec![10u8]), (2, b"ab".to_vec())] {
            varint(tag, &mut b);
            b.push(0);
            varint(1, &mut b);
            varint(0, &mut b);
            varint(val.len() as u64, &mut b);
            b.extend_from_slice(&val);
        }
        b
    }

    #[test]
    fn the_second_stage_refuses_a_table_another_program_or_page_filled() {
        const REFUSED: &str = "the second decode stage needs the page and program of the first";
        let spec = layouts().remove(1);
        let ok = second_stage_ok_row();
        let blobs = [&ok, &ok];
        let entries = entries_of(&spec, &blobs);
        let a = DecodeProgram::build(&spec, &[FieldId(0), FieldId(1)], 1).unwrap();
        let b = DecodeProgram::build(&spec, &[FieldId(1), FieldId(0)], 1).unwrap();
        let mut sel = SelectionVector::default();
        sel.reset_flat(2);
        let second = DecodeTarget::AtSelectedRows {
            selection: &sel,
            row_count: 2,
        };
        let mut out_a = chunk(&spec, &[FieldId(0), FieldId(1)], 2);
        let mut out_b = chunk(&spec, &[FieldId(1), FieldId(0)], 2);
        let mut scratch = DecodeScratch::default();
        let mut table = SlotTable::default();
        let mut go = |program: &DecodeProgram,
                      out: &mut DataChunk,
                      stage,
                      rows: &[RowEntry<'_>],
                      table: &mut SlotTable| {
            let target = if stage == Stage::First {
                DecodeTarget::All
            } else {
                second
            };
            LayoutDecoder::decode_staged(
                program,
                rows,
                stage,
                target,
                &mut out.columns,
                &mut out.arena,
                None,
                table,
                &mut scratch,
            )
        };
        let refused = |r: sagax_core::Result<()>| r.unwrap_err().to_string();
        // Never filled.
        assert!(refused(go(&a, &mut out_a, Stage::Second, &entries, &mut table)).contains(REFUSED));
        // Filled by another program: both stages of both programs frame and convert these rows.
        go(&b, &mut out_b, Stage::First, &entries, &mut table).unwrap();
        assert!(refused(go(&a, &mut out_a, Stage::Second, &entries, &mut table)).contains(REFUSED));
        // Filled over another page length.
        go(&a, &mut out_a, Stage::First, &entries[..1], &mut table).unwrap();
        assert!(refused(go(&a, &mut out_a, Stage::Second, &entries, &mut table)).contains(REFUSED));
        // The matching table is accepted.
        go(&a, &mut out_a, Stage::First, &entries, &mut table).unwrap();
        go(&a, &mut out_a, Stage::Second, &entries, &mut table).unwrap();
    }

    #[test]
    fn the_second_stage_reads_the_ranges_against_the_page_it_is_given() {
        let spec = layouts().remove(1);
        let row = |text: &[u8]| {
            let mut b = b"TPL\x01".to_vec();
            varint(2, &mut b);
            for (tag, val) in [(1u64, vec![10u8]), (2, text.to_vec())] {
                varint(tag, &mut b);
                b.push(0);
                varint(1, &mut b);
                varint(0, &mut b);
                varint(val.len() as u64, &mut b);
                b.extend_from_slice(&val);
            }
            b
        };
        let (first, other) = (row(b"ab"), row(b"cd"));
        let wanted = [FieldId(0), FieldId(1)];
        let program = DecodeProgram::build(&spec, &wanted, 1).unwrap();
        let mut sel = SelectionVector::default();
        sel.reset_flat(1);
        let mut out = chunk(&spec, &wanted, 1);
        let (mut table, mut scratch) = (SlotTable::default(), DecodeScratch::default());
        let mut go = |stage, page: &[RowEntry<'_>], target| {
            LayoutDecoder::decode_staged(
                &program,
                page,
                stage,
                target,
                &mut out.columns,
                &mut out.arena,
                None,
                &mut table,
                &mut scratch,
            )
        };
        let (a, b) = (entries_of(&spec, &[&first]), entries_of(&spec, &[&other]));
        go(Stage::First, &a, DecodeTarget::All).unwrap();
        // The table does not identify the page: the caller passes the page of the first stage. A
        // different page of the same length is read through the first page's ranges.
        let target = DecodeTarget::AtSelectedRows {
            selection: &sel,
            row_count: 1,
        };
        go(Stage::Second, &b, target).unwrap();
        // SAFETY: the chunk owns the arena its views point into and the pages outlive the reads.
        let text = unsafe { out.columns[1].get_scalar(0) };
        assert_eq!(text, ScalarValue::String("cd".to_owned()));
    }
}

/// A page with one mangled row in the middle for the kinds the main table never mangles (bool,
/// bytes, and their CBOR scalar form), so a miss mid-chunk rolls back as the reference does. The
/// varint and string kinds, and CBOR through them, are mangled by the main test above.
#[test]
fn a_miss_in_the_middle_of_a_bool_and_bytes_chunk_equals_the_reference() {
    let field = |id: u32, ty, plain| LayoutField {
        field_id: FieldId(id),
        wire_tag: id,
        data_type: ty,
        encoding: plain,
    };
    let encodings = [
        LayoutEncoding::DefraDfv1(vec!["b".to_owned(), "x".to_owned()]),
        LayoutEncoding::TaggedPartList(TaggedPartHeader {
            magic: b"TPL\x01".to_vec(),
            has_priority: true,
            has_name: false,
        }),
        LayoutEncoding::FixedTuple,
    ];
    for encoding in encodings {
        let dfv1 = matches!(encoding, LayoutEncoding::DefraDfv1(_));
        let spec = LayoutSpec {
            id: LayoutId::CollectionValue(CollectionId(1)),
            fields: vec![
                field(
                    1,
                    DataType::Bool,
                    if dfv1 {
                        FieldEncoding::DefraCborScalar
                    } else {
                        FieldEncoding::BoolByte
                    },
                ),
                field(
                    2,
                    DataType::Bytes,
                    if dfv1 {
                        FieldEncoding::DefraCborScalar
                    } else {
                        FieldEncoding::LengthPrefixedBytes
                    },
                ),
            ],
            encoding,
        };
        let valid = |i: u8| {
            let mut raw = Vec::new();
            let vals = [
                ScalarValue::Bool(i.is_multiple_of(2)),
                ScalarValue::Bytes(vec![i; 20]),
            ];
            LayoutEncoder::encode_row(&spec, &vals, &mut raw).unwrap();
            raw
        };
        let wanted = [FieldId(1), FieldId(2)];
        for fallback in [None, Some(&NoFallbackDecoder as &dyn FallbackDecoder)] {
            for at in 0..valid(1).len() {
                for byte in [0x02u8, 0xff] {
                    let mut bad = valid(2);
                    bad[at] = byte;
                    let short = valid(3)[..at].to_vec();
                    for mangled in [bad, short] {
                        let (a, b, c) = (valid(1), valid(4), valid(5));
                        let page: Vec<&Vec<u8>> = vec![&a, &mangled, &b, &c];
                        let label = format!("{:?} byte {at} {byte:#x}", spec.encoding);
                        check_page(&spec, &page, &wanted, fallback, &label);
                    }
                }
            }
        }
    }
}
