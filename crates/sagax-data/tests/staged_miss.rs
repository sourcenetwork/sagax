//! A conversion miss in the middle of a chunk must roll back and recover as the reference decoder
//! does, with the rows after it decoded: for the CBOR bool and bytes scalars of a DFV1 row, which
//! no other test mangles. The bool byte and length-prefixed bytes forms are already mangled, with a
//! fallback that succeeds, by
//! `reference_decoder_equals_production_for_every_column_family_and_miss`.

use sagax_core::{CollectionId, DataType, FieldId, ScalarValue};
use sagax_data::layout::NoFallbackDecoder;
use sagax_data::layout::reference::{ReferenceDecoder, ReferenceScratch};
use sagax_data::{
    DecodeScratch, DecodeTarget, FallbackDecoder, FieldEncoding, LayoutDecoder, LayoutEncoder,
    LayoutEncoding, LayoutField, LayoutId, LayoutSpec, RowEntry, TaggedPartHeader,
};

/// Succeeds for every wanted field: a bool for field 1 and bytes for field 2.
struct Values;

impl FallbackDecoder for Values {
    fn decode_fallback(
        &self,
        _: LayoutId,
        _: &RowEntry<'_>,
        wanted: &[FieldId],
    ) -> sagax_core::Result<Vec<ScalarValue>> {
        Ok(wanted
            .iter()
            .map(|f| match f.0 {
                1 => ScalarValue::Bool(true),
                _ => ScalarValue::Bytes(vec![0xab; 20]),
            })
            .collect())
    }
}

fn decode(
    reference: bool,
    spec: &LayoutSpec,
    entries: &[RowEntry<'_>],
    wanted: &[FieldId],
    fallback: Option<&dyn FallbackDecoder>,
) -> Result<Vec<Vec<Option<ScalarValue>>>, String> {
    let mut out = sagax_data::layout::empty_chunk_for_fields(spec, wanted, entries.len()).unwrap();
    let res = if reference {
        ReferenceDecoder::decode_stage_with_scratch(
            spec,
            entries,
            wanted,
            DecodeTarget::All,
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
            DecodeTarget::All,
            &mut out.columns,
            &mut out.arena,
            fallback,
            &mut DecodeScratch::default(),
        )
    };
    res.map_err(|e| e.to_string())?;
    Ok(out
        .columns
        .iter()
        // SAFETY: the chunk owns the arena its views point into.
        .map(|c| {
            (0..c.len())
                .map(|r| c.validity.is_valid(r).then(|| unsafe { c.get_scalar(r) }))
                .collect()
        })
        .collect())
}

#[test]
fn a_miss_in_the_middle_of_a_cbor_bool_and_bytes_chunk_equals_the_reference() {
    let field = |id: u32, ty, encoding| LayoutField {
        field_id: FieldId(id),
        wire_tag: id,
        data_type: ty,
        encoding,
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
        let fallbacks: [Option<&dyn FallbackDecoder>; 3] =
            [None, Some(&NoFallbackDecoder), Some(&Values)];
        for fallback in fallbacks {
            for at in 0..valid(1).len() {
                for byte in [0x02u8, 0xff] {
                    let mut bad = valid(2);
                    bad[at] = byte;
                    let short = valid(3)[..at].to_vec();
                    for mangled in [bad, short] {
                        let blobs = [valid(1), mangled, valid(4), valid(5)];
                        let entries: Vec<RowEntry<'_>> = blobs
                            .iter()
                            .enumerate()
                            .map(|(i, raw)| RowEntry {
                                key: &[],
                                value: raw,
                                doc_id: None,
                                deleted: false,
                                version: i as u64 + 1,
                            })
                            .collect();
                        assert_eq!(
                            decode(false, &spec, &entries, &wanted, fallback),
                            decode(true, &spec, &entries, &wanted, fallback),
                            "{:?} byte {at} {byte:#x}",
                            spec.encoding
                        );
                    }
                }
            }
        }
    }
}
