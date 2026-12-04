use std::cmp::Ordering;

use sagax_core::{CollectionId, DataType, FieldId, NullOrder, ScalarValue, SortDir};
use sagax_data::{
    ChunkArena, ColumnBatch, ColumnBufferRef, ColumnData, DataChunk, DecodeTarget, FallbackDecoder,
    FieldEncoding, LayoutDecoder, LayoutEncoder, LayoutEncoding, LayoutField, LayoutId, LayoutSpec,
    RowEntry, SelectionVector, SortKeyEncoder, StringView, TaggedPartHeader, ValidityBitmap,
};

#[test]
fn string_view_size_inline_and_pointer_semantics() {
    assert_eq!(core::mem::size_of::<StringView>(), 16);

    let mut arena = ChunkArena::default();
    let short = arena.view(b"hello_123456").unwrap();
    assert!(short.is_inline());
    assert_eq!(unsafe { short.as_bytes() }, b"hello_123456");

    let long_a = arena.view(b"abcdefghijklmnop").unwrap();
    let long_b = arena.view(b"abcdefghijklmnoq").unwrap();
    assert!(!long_a.is_inline());
    assert!(!long_b.is_inline());
    assert_eq!(unsafe { long_a.cmp_bytes(&long_b) }, Ordering::Less);
    assert!(!unsafe { long_a.eq_bytes(&long_b) });
    assert!(unsafe { long_a.eq_bytes(&long_a) });
}

#[test]
fn validity_bitmap_and_selection_compaction() {
    let mut bm = ValidityBitmap::new_all_valid(10);
    assert!(bm.is_all_valid());
    assert_eq!(bm.count_valid(), 10);
    bm.set(3, false);
    bm.set(7, false);
    assert!(!bm.is_all_valid());
    assert_eq!(bm.count_valid(), 8);
    assert!(!bm.is_valid(3));
    assert!(bm.is_valid(4));

    let mut chunk = DataChunk::with_schema(&[DataType::Int64, DataType::String], 16);
    let mut arena = ChunkArena::default();
    for i in 0..5 {
        chunk.columns[0]
            .push_scalar(&ScalarValue::Int64(i * 10), &mut arena)
            .unwrap();
        chunk.columns[1]
            .push_scalar(
                &ScalarValue::String(format!("long_string_value_{i}")),
                &mut arena,
            )
            .unwrap();
    }
    chunk.row_count = 5;
    chunk.selection = SelectionVector::new_flat(5);
    chunk.selection.filter_in_place(|idx| idx == 1 || idx == 4);

    let mut compacted = DataChunk::with_schema(&[DataType::Int64, DataType::String], 16);
    chunk.compact_into(&mut compacted, true).unwrap();
    assert_eq!(compacted.row_count, 2);
    assert_eq!(
        unsafe { compacted.columns[0].get_scalar(0) },
        ScalarValue::Int64(10)
    );
    assert_eq!(
        unsafe { compacted.columns[1].get_scalar(1) },
        ScalarValue::String("long_string_value_4".to_owned())
    );
}

#[test]
fn compaction_without_copy_moves_views_and_copies_no_value_byte() {
    let mut arena = ChunkArena::default();
    let mut chunk = DataChunk::with_schema(&[DataType::Int64, DataType::String], 16);
    for i in 0..6 {
        chunk.columns[0]
            .push_scalar(&ScalarValue::Int64(i), &mut arena)
            .unwrap();
        // Every other value is inline (12 bytes), the rest long.
        let text = if i % 2 == 0 {
            format!("short-{i:06}")
        } else {
            format!("a-long-string-value-{i}")
        };
        chunk.columns[1]
            .push_scalar(&ScalarValue::String(text), &mut arena)
            .unwrap();
    }
    chunk.row_count = 6;
    chunk.selection = SelectionVector::new_flat(6);
    chunk
        .selection
        .filter_in_place(|idx| idx == 1 || idx == 2 || idx == 5);

    let mut pack = DataChunk::with_schema(&[DataType::Int64, DataType::String], 16);
    chunk.compact_into(&mut pack, false).unwrap();
    assert_eq!(pack.row_count, 3);
    // No byte went into the pack's arena: its long views still point at the source's bytes.
    assert!(!pack.arena.holds_bytes());
    assert!(pack.columns[1].has_long_view_from(0));
    // Rows 0 and 2 of the pack are long, row 1 is inline.
    assert!(pack.columns[1].has_long_view_from(2));
    assert!(!pack.columns[1].has_long_view_from(3));
    assert!(!pack.columns[0].has_long_view_from(0));
    let (ColumnData::String(src), ColumnData::String(dst)) =
        (&chunk.columns[1].data, &pack.columns[1].data)
    else {
        panic!("string columns");
    };
    for (d, s) in dst.iter().zip([1usize, 2, 5]) {
        // SAFETY: the source chunk's arena is alive.
        let (db, sb) = unsafe { (d.as_bytes(), src[s].as_bytes()) };
        assert_eq!(db, sb);
        // A long value keeps pointing at the source's bytes; an inline one lives in its view.
        if sb.len() > 12 {
            assert_eq!(db.as_ptr(), sb.as_ptr());
        }
    }
}

#[test]
fn dfv_tagged_layout_staged_decode_equals_column_batch() {
    let spec = LayoutSpec {
        id: LayoutId::CollectionValue(CollectionId(1)),
        encoding: LayoutEncoding::TaggedPartList(TaggedPartHeader {
            magic: b"DFV\x01".to_vec(),
            has_priority: true,
            has_name: false,
        }),
        fields: vec![
            LayoutField {
                field_id: FieldId(0),
                wire_tag: 1,
                data_type: DataType::String,
                encoding: FieldEncoding::LengthPrefixedString,
            },
            LayoutField {
                field_id: FieldId(1),
                wire_tag: 2,
                data_type: DataType::Int64,
                encoding: FieldEncoding::VarIntSigned,
            },
        ],
    };

    let mut row0 = Vec::new();
    let mut row1 = Vec::new();
    LayoutEncoder::encode_row(
        &spec,
        &[
            ScalarValue::String("alice_very_long_name".to_owned()),
            ScalarValue::Int64(-42),
        ],
        &mut row0,
    )
    .unwrap();
    LayoutEncoder::encode_row(
        &spec,
        &[
            ScalarValue::String("bob".to_owned()),
            ScalarValue::Int64(99),
        ],
        &mut row1,
    )
    .unwrap();

    let entries = [
        RowEntry {
            key: &[],
            value: &row0,
            doc_id: None,
            deleted: false,
            version: 1,
        },
        RowEntry {
            key: &[],
            value: &row1,
            doc_id: None,
            deleted: false,
            version: 2,
        },
    ];

    // Stage 1: decode predicate field (age = FieldId(1)) only.
    let mut pred_chunk =
        sagax_data::layout::empty_chunk_for_fields(&spec, &[FieldId(1)], 8).unwrap();
    LayoutDecoder::decode_stage(
        &spec,
        &entries,
        &[FieldId(1)],
        None,
        &mut pred_chunk.columns,
        &mut pred_chunk.arena,
        None,
    )
    .unwrap();
    pred_chunk.row_count = 2;
    pred_chunk.selection.reset_flat(2);
    pred_chunk.selection.set_indices(&[1]);

    // Stage 2: decode output field (name = FieldId(0)) for surviving row 1 only.
    let mut out_chunk =
        sagax_data::layout::empty_chunk_for_fields(&spec, &[FieldId(0)], 8).unwrap();
    LayoutDecoder::decode_stage(
        &spec,
        &entries,
        &[FieldId(0)],
        Some(&pred_chunk.selection),
        &mut out_chunk.columns,
        &mut out_chunk.arena,
        None,
    )
    .unwrap();
    assert_eq!(out_chunk.columns[0].len(), 1);
    assert_eq!(
        unsafe { out_chunk.columns[0].get_scalar(0) },
        ScalarValue::String("bob".to_owned())
    );

    // Verify ColumnBatch produces identical chunk values for both rows.
    let offsets = [0i32, 20, 23];
    let str_data = b"alice_very_long_namebob";
    let ages = [-42i64, 99];
    let cols = [
        (
            FieldId(0),
            ColumnBufferRef::Utf8 {
                offsets: &offsets,
                data: str_data,
                validity: &[],
            },
        ),
        (
            FieldId(1),
            ColumnBufferRef::Int64 {
                values: &ages,
                validity: &[],
            },
        ),
    ];
    let batch = ColumnBatch {
        columns: &cols,
        len: 2,
    };
    let mut col_chunk = DataChunk::with_schema(&[DataType::String, DataType::Int64], 8);
    let fids = [FieldId(0), FieldId(1)];
    batch.check_columns(&fids).unwrap();
    unsafe { batch.bind_range(&fids, 0, 2, &mut col_chunk) }.unwrap();
    assert_eq!(
        unsafe { col_chunk.columns[0].get_scalar(0) },
        ScalarValue::String("alice_very_long_name".to_owned())
    );
    assert_eq!(
        unsafe { col_chunk.columns[1].get_scalar(1) },
        ScalarValue::Int64(99)
    );
}

#[test]
fn decode_at_selected_rows_keeps_each_row_at_its_own_index() {
    let spec = LayoutSpec {
        id: LayoutId::CollectionValue(CollectionId(1)),
        encoding: LayoutEncoding::TaggedPartList(TaggedPartHeader {
            magic: b"DFV\x01".to_vec(),
            has_priority: true,
            has_name: false,
        }),
        fields: vec![LayoutField {
            field_id: FieldId(1),
            wire_tag: 2,
            data_type: DataType::Int64,
            encoding: FieldEncoding::VarIntSigned,
        }],
    };
    let encoded: Vec<Vec<u8>> = (0..4i64)
        .map(|v| {
            let mut buf = Vec::new();
            LayoutEncoder::encode_row(&spec, &[ScalarValue::Int64(v * 10)], &mut buf).unwrap();
            buf
        })
        .collect();
    let entries: Vec<RowEntry<'_>> = encoded
        .iter()
        .map(|value| RowEntry {
            key: &[],
            value,
            doc_id: None,
            deleted: false,
            version: 1,
        })
        .collect();
    let mut chunk = sagax_data::layout::empty_chunk_for_fields(&spec, &[FieldId(1)], 8).unwrap();
    let mut selection = SelectionVector::default();
    selection.reset_flat(4);
    selection.set_indices(&[1, 3]);
    let mut scratch = sagax_data::DecodeScratch::default();
    let mut decode = |selection: &SelectionVector, chunk: &mut DataChunk| {
        LayoutDecoder::decode_stage_with_scratch(
            &spec,
            &entries,
            &[FieldId(1)],
            DecodeTarget::AtSelectedRows {
                selection,
                row_count: 4,
            },
            &mut chunk.columns,
            &mut chunk.arena,
            None,
            &mut scratch,
        )
    };
    decode(&selection, &mut chunk).unwrap();
    let col = &chunk.columns[0];
    assert_eq!(col.len(), 4);
    let got: Vec<ScalarValue> = (0..4).map(|i| unsafe { col.get_scalar(i) }).collect();
    assert_eq!(
        got,
        [
            ScalarValue::Null,
            ScalarValue::Int64(10),
            ScalarValue::Null,
            ScalarValue::Int64(30)
        ]
    );

    selection.set_indices(&[3, 1]);
    assert!(decode(&selection, &mut chunk).is_err());
}

struct BothFallback;
impl FallbackDecoder for BothFallback {
    fn decode_fallback(
        &self,
        _layout_id: LayoutId,
        _entry: &RowEntry<'_>,
        wanted: &[FieldId],
    ) -> sagax_core::Result<Vec<ScalarValue>> {
        Ok(wanted
            .iter()
            .map(|f| {
                if f.0 == 1 {
                    ScalarValue::Int64(777)
                } else {
                    ScalarValue::String("fallback_value_longer_than_twelve".to_owned())
                }
            })
            .collect())
    }
}

fn two_field_spec(id: LayoutId, encoding: LayoutEncoding, int_enc: FieldEncoding) -> LayoutSpec {
    let str_enc = match &encoding {
        LayoutEncoding::DefraDfv1(_) => FieldEncoding::DefraCborScalar,
        _ => FieldEncoding::LengthPrefixedString,
    };
    let int_enc = match &encoding {
        LayoutEncoding::DefraDfv1(_) => FieldEncoding::DefraCborScalar,
        _ => int_enc,
    };
    LayoutSpec {
        id,
        encoding,
        fields: vec![
            LayoutField {
                field_id: FieldId(1),
                wire_tag: 1,
                data_type: DataType::Int64,
                encoding: int_enc,
            },
            LayoutField {
                field_id: FieldId(2),
                wire_tag: 2,
                data_type: DataType::String,
                encoding: str_enc,
            },
        ],
    }
}

/// `AtSelectedRows` must equal the dense decode placed at the selected rows by hand, for every
/// layout encoding, with a fallback row, random selections, an empty selection and a full one.
#[test]
fn decode_at_selected_rows_matches_dense_placement_for_every_encoding() {
    const ROWS: usize = 24;
    let coll = CollectionId(1);
    let value_id = LayoutId::CollectionValue(coll);
    let specs = [
        two_field_spec(
            value_id,
            LayoutEncoding::TaggedPartList(TaggedPartHeader {
                magic: b"DFV\x01".to_vec(),
                has_priority: true,
                has_name: false,
            }),
            FieldEncoding::VarIntSigned,
        ),
        two_field_spec(
            value_id,
            LayoutEncoding::FixedTuple,
            FieldEncoding::FixedI64Le,
        ),
        two_field_spec(
            LayoutId::IndexKey(sagax_core::IndexId(1)),
            LayoutEncoding::KeyTuple,
            FieldEncoding::FixedI64Be,
        ),
        two_field_spec(
            value_id,
            LayoutEncoding::DefraDfv1(vec!["age".to_owned(), "name".to_owned()]),
            FieldEncoding::DefraCborScalar,
        ),
    ];
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for spec in &specs {
        let key_layout = matches!(spec.encoding, LayoutEncoding::KeyTuple);
        let mut blobs: Vec<Vec<u8>> = (0..ROWS as i64)
            .map(|i| {
                let int = if i % 5 == 2 {
                    ScalarValue::Null
                } else {
                    ScalarValue::Int64(i * 3)
                };
                let text = if i % 7 == 3 && !key_layout {
                    ScalarValue::Null
                } else {
                    ScalarValue::String(format!("row_{i}_with_a_long_text_value"))
                };
                let mut raw = Vec::new();
                // KeyTuple has no null encoding, so its integer is always present.
                let int = if key_layout && int.is_null() {
                    ScalarValue::Int64(-1)
                } else {
                    int
                };
                LayoutEncoder::encode_row(spec, &[int, text], &mut raw).unwrap();
                raw
            })
            .collect();
        blobs[4] = vec![0xff, 0xfe, 0xfd];
        let entries: Vec<RowEntry<'_>> = blobs
            .iter()
            .enumerate()
            .map(|(i, raw)| RowEntry {
                key: if key_layout { raw } else { &[] },
                value: if key_layout { &[] } else { raw },
                doc_id: None,
                deleted: false,
                version: i as u64 + 1,
            })
            .collect();
        let wanted = [FieldId(1), FieldId(2)];
        let mut scratch = sagax_data::DecodeScratch::default();

        let mut selections: Vec<Vec<u16>> = vec![Vec::new(), (0..ROWS as u16).collect(), vec![4]];
        for _ in 0..16 {
            selections.push(
                (0..ROWS as u16)
                    .filter(|_| next().is_multiple_of(3))
                    .collect(),
            );
        }
        for rows in selections {
            let mut selection = SelectionVector::default();
            selection.reset_flat(ROWS);
            selection.set_indices(&rows);

            let mut dense =
                sagax_data::layout::empty_chunk_for_fields(spec, &wanted, ROWS).unwrap();
            LayoutDecoder::decode_stage_with_scratch(
                spec,
                &entries,
                &wanted,
                sagax_data::DecodeTarget::Dense(&selection),
                &mut dense.columns,
                &mut dense.arena,
                Some(&BothFallback),
                &mut scratch,
            )
            .unwrap();
            let mut placed =
                sagax_data::layout::empty_chunk_for_fields(spec, &wanted, ROWS).unwrap();
            LayoutDecoder::decode_stage_with_scratch(
                spec,
                &entries,
                &wanted,
                sagax_data::DecodeTarget::AtSelectedRows {
                    selection: &selection,
                    row_count: ROWS,
                },
                &mut placed.columns,
                &mut placed.arena,
                Some(&BothFallback),
                &mut scratch,
            )
            .unwrap();
            for ci in 0..wanted.len() {
                assert_eq!(placed.columns[ci].len(), ROWS, "{:?}", spec.encoding);
                assert_eq!(dense.columns[ci].len(), rows.len());
                for r in 0..ROWS {
                    let want = rows
                        .iter()
                        .position(|&s| s as usize == r)
                        .map_or(ScalarValue::Null, |k| unsafe {
                            dense.columns[ci].get_scalar(k)
                        });
                    assert_eq!(
                        unsafe { placed.columns[ci].get_scalar(r) },
                        want,
                        "{:?} col {ci} row {r} selection {rows:?}",
                        spec.encoding
                    );
                }
            }
        }
    }
}

/// Decode `rows` of `entries` both densely and at their own rows of a `row_count` chunk (into
/// `placed`, which the caller reuses), and require the placed columns to equal the dense ones.
#[allow(clippy::too_many_arguments)]
fn check_placed_against_dense(
    spec: &LayoutSpec,
    entries: &[RowEntry<'_>],
    wanted: &[FieldId],
    selection: &SelectionVector,
    rows: &[u16],
    row_count: usize,
    placed: &mut DataChunk,
    scratch: &mut sagax_data::DecodeScratch,
) {
    let mut dense = sagax_data::layout::empty_chunk_for_fields(spec, wanted, row_count).unwrap();
    LayoutDecoder::decode_stage_with_scratch(
        spec,
        entries,
        wanted,
        DecodeTarget::Dense(selection),
        &mut dense.columns,
        &mut dense.arena,
        Some(&BothFallback),
        scratch,
    )
    .unwrap();
    LayoutDecoder::decode_stage_with_scratch(
        spec,
        entries,
        wanted,
        DecodeTarget::AtSelectedRows {
            selection,
            row_count,
        },
        &mut placed.columns,
        &mut placed.arena,
        Some(&BothFallback),
        scratch,
    )
    .unwrap();
    for ci in 0..wanted.len() {
        assert_eq!(placed.columns[ci].len(), row_count, "{:?}", spec.encoding);
        for r in 0..row_count {
            let want = rows
                .iter()
                .position(|&s| s as usize == r)
                .map_or(ScalarValue::Null, |k| unsafe {
                    dense.columns[ci].get_scalar(k)
                });
            assert_eq!(
                unsafe { placed.columns[ci].get_scalar(r) },
                want,
                "{:?} col {ci} row {r} selection {rows:?}",
                spec.encoding
            );
        }
    }
}

/// Edge selections and chunk reuse: flat and indexed selections whose first survivor is not row 0
/// and whose last is not the last row, NULL values, long strings and a fallback row in the
/// middle; then a second, smaller chunk decoded into the same columns shows nothing of the first.
#[test]
fn decode_at_selected_rows_edges_and_chunk_reuse() {
    const ROWS: usize = 70;
    let value_id = LayoutId::CollectionValue(CollectionId(1));
    let specs = [
        two_field_spec(
            value_id,
            LayoutEncoding::FixedTuple,
            FieldEncoding::FixedI64Le,
        ),
        two_field_spec(
            value_id,
            LayoutEncoding::DefraDfv1(vec!["age".to_owned(), "name".to_owned()]),
            FieldEncoding::DefraCborScalar,
        ),
    ];
    for spec in &specs {
        let mut blobs: Vec<Vec<u8>> = (0..ROWS as i64)
            .map(|i| {
                let int = if i % 4 == 1 {
                    ScalarValue::Null
                } else {
                    ScalarValue::Int64(i * 7)
                };
                let text = if i % 6 == 5 {
                    ScalarValue::Null
                } else {
                    ScalarValue::String(format!("row_{i}_a_string_longer_than_twelve"))
                };
                let mut raw = Vec::new();
                LayoutEncoder::encode_row(spec, &[int, text], &mut raw).unwrap();
                raw
            })
            .collect();
        blobs[33] = vec![0xff, 0xfe, 0xfd];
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
        let wanted = [FieldId(1), FieldId(2)];
        let mut scratch = sagax_data::DecodeScratch::default();
        let select = |rows: &[u16], flat: Option<usize>| {
            let mut selection = SelectionVector::default();
            match flat {
                Some(n) => selection.reset_flat(n),
                None => {
                    selection.reset_flat(ROWS);
                    selection.set_indices(rows);
                }
            }
            selection
        };

        let mut placed = sagax_data::layout::empty_chunk_for_fields(spec, &wanted, ROWS).unwrap();
        let all: Vec<u16> = (0..ROWS as u16).collect();
        let cases: [(Vec<u16>, Option<usize>); 5] = [
            (Vec::new(), None),
            (all, Some(ROWS)),
            (vec![3, 4, 33, 64, 65, 66], None),
            (vec![63, 64], None),
            (vec![9], None),
        ];
        for (rows, flat) in &cases {
            let selection = select(rows, *flat);
            let rows: Vec<u16> = (0..selection.len()).map(|k| selection.get(k)).collect();
            check_placed_against_dense(
                spec,
                &entries,
                &wanted,
                &selection,
                &rows,
                ROWS,
                &mut placed,
                &mut scratch,
            );
        }

        // First chunk, then a narrower one into the same columns.
        let first = select(&[2, 20, 33, 68], None);
        check_placed_against_dense(
            spec,
            &entries,
            &wanted,
            &first,
            &[2, 20, 33, 68],
            ROWS,
            &mut placed,
            &mut scratch,
        );
        let second = select(&[7, 12], None);
        check_placed_against_dense(
            spec,
            &entries,
            &wanted,
            &second,
            &[7, 12],
            20,
            &mut placed,
            &mut scratch,
        );
    }
}

struct LegacyFallback;
impl FallbackDecoder for LegacyFallback {
    fn decode_fallback(
        &self,
        _layout_id: LayoutId,
        _entry: &RowEntry<'_>,
        _wanted: &[FieldId],
    ) -> sagax_core::Result<Vec<ScalarValue>> {
        Ok(vec![ScalarValue::Int64(777)])
    }
}

#[test]
fn mangled_row_routes_to_fallback_safely() {
    let spec = LayoutSpec {
        id: LayoutId::CollectionValue(CollectionId(1)),
        encoding: LayoutEncoding::TaggedPartList(TaggedPartHeader {
            magic: b"DFV\x01".to_vec(),
            has_priority: false,
            has_name: false,
        }),
        fields: vec![LayoutField {
            field_id: FieldId(0),
            wire_tag: 1,
            data_type: DataType::Int64,
            encoding: FieldEncoding::FixedI64Le,
        }],
    };
    let mangled = b"BAD_MAGIC_TRUNCATED";
    let entries = [RowEntry {
        key: &[],
        value: mangled,
        doc_id: None,
        deleted: false,
        version: 1,
    }];
    let mut chunk = sagax_data::layout::empty_chunk_for_fields(&spec, &[FieldId(0)], 4).unwrap();
    assert!(
        LayoutDecoder::decode_stage(
            &spec,
            &entries,
            &[FieldId(0)],
            None,
            &mut chunk.columns,
            &mut chunk.arena,
            None,
        )
        .is_err()
    );
    assert_eq!(chunk.columns[0].len(), 0);

    LayoutDecoder::decode_stage(
        &spec,
        &entries,
        &[FieldId(0)],
        None,
        &mut chunk.columns,
        &mut chunk.arena,
        Some(&LegacyFallback),
    )
    .unwrap();
    assert_eq!(
        unsafe { chunk.columns[0].get_scalar(0) },
        ScalarValue::Int64(777)
    );
}

#[test]
fn sort_key_encoder_preserves_total_order() {
    let vals = [
        ScalarValue::Null,
        ScalarValue::Int64(i64::MIN),
        ScalarValue::Int64(-10),
        ScalarValue::Int64(0),
        ScalarValue::Int64(42),
        ScalarValue::Int64(i64::MAX),
    ];
    let mut enc_asc = Vec::new();
    for v in &vals {
        let mut buf = Vec::new();
        SortKeyEncoder::encode_one(v, SortDir::Asc, NullOrder::NullsFirst, &mut buf);
        enc_asc.push(buf);
    }
    for w in enc_asc.windows(2) {
        assert!(w[0] < w[1]);
    }

    let s1 = ScalarValue::String("ab".to_owned());
    let s2 = ScalarValue::String("abc".to_owned());
    let mut k1 = Vec::new();
    let mut k2 = Vec::new();
    SortKeyEncoder::encode_one(&s1, SortDir::Desc, NullOrder::NullsLast, &mut k1);
    SortKeyEncoder::encode_one(&s2, SortDir::Desc, NullOrder::NullsLast, &mut k2);
    assert!(k2 < k1);
}

#[test]
fn defra_dfv1_roundtrip_staged_and_fallback() {
    let names = vec![
        "name".to_owned(),
        "age".to_owned(),
        "score".to_owned(),
        "active".to_owned(),
        "bio".to_owned(),
        "note".to_owned(),
    ];
    let spec = LayoutSpec {
        id: LayoutId::CollectionValue(CollectionId(2)),
        encoding: LayoutEncoding::DefraDfv1(names),
        fields: vec![
            LayoutField {
                field_id: FieldId(0),
                wire_tag: 1,
                data_type: DataType::String,
                encoding: FieldEncoding::DefraCborScalar,
            },
            LayoutField {
                field_id: FieldId(1),
                wire_tag: 2,
                data_type: DataType::Int64,
                encoding: FieldEncoding::DefraCborScalar,
            },
            LayoutField {
                field_id: FieldId(2),
                wire_tag: 3,
                data_type: DataType::Float64,
                encoding: FieldEncoding::DefraCborScalar,
            },
            LayoutField {
                field_id: FieldId(3),
                wire_tag: 4,
                data_type: DataType::Bool,
                encoding: FieldEncoding::DefraCborScalar,
            },
            LayoutField {
                field_id: FieldId(4),
                wire_tag: 5,
                data_type: DataType::String,
                encoding: FieldEncoding::DefraCborScalar,
            },
            LayoutField {
                field_id: FieldId(5),
                wire_tag: 6,
                data_type: DataType::Int64,
                encoding: FieldEncoding::DefraCborScalar,
            },
        ],
    };

    let rows_vals = [
        vec![
            ScalarValue::String("Alice".to_owned()),
            ScalarValue::Int64(-42),
            ScalarValue::Float64(3.5),
            ScalarValue::Bool(true),
            ScalarValue::String("a long biography exceeding twelve inline bytes".to_owned()),
            ScalarValue::Null,
        ],
        vec![
            ScalarValue::String("Bob".to_owned()),
            ScalarValue::Int64(100_000),
            ScalarValue::Float64(-1.25),
            ScalarValue::Bool(false),
            ScalarValue::String("short".to_owned()),
            ScalarValue::Int64(99),
        ],
    ];
    let mut encoded = Vec::new();
    for vals in &rows_vals {
        let mut buf = Vec::new();
        LayoutEncoder::encode_row(&spec, vals, &mut buf).unwrap();
        encoded.push(buf);
    }
    let entries: Vec<RowEntry<'_>> = encoded
        .iter()
        .enumerate()
        .map(|(i, buf)| RowEntry {
            key: &[],
            value: buf.as_slice(),
            doc_id: None,
            deleted: false,
            version: i as u64,
        })
        .collect();

    // Staged decode: predicate checks [age, active]; survivor [0] decodes [name, bio, note]
    let pred_wanted = [FieldId(1), FieldId(3)];
    let mut pred_chunk =
        sagax_data::layout::empty_chunk_for_fields(&spec, &pred_wanted, 4).unwrap();
    LayoutDecoder::decode_stage(
        &spec,
        &entries,
        &pred_wanted,
        None,
        &mut pred_chunk.columns,
        &mut pred_chunk.arena,
        None,
    )
    .unwrap();
    assert_eq!(
        unsafe { pred_chunk.columns[0].get_scalar(0) },
        ScalarValue::Int64(-42)
    );
    assert_eq!(
        unsafe { pred_chunk.columns[0].get_scalar(1) },
        ScalarValue::Int64(100_000)
    );
    assert_eq!(
        unsafe { pred_chunk.columns[1].get_scalar(0) },
        ScalarValue::Bool(true)
    );

    let mut sel = sagax_data::SelectionVector::new_flat(1);
    sel.set_indices(&[0]);
    let out_wanted = [FieldId(0), FieldId(2), FieldId(4), FieldId(5)];
    let mut out_chunk = sagax_data::layout::empty_chunk_for_fields(&spec, &out_wanted, 4).unwrap();
    LayoutDecoder::decode_stage(
        &spec,
        &entries,
        &out_wanted,
        Some(&sel),
        &mut out_chunk.columns,
        &mut out_chunk.arena,
        None,
    )
    .unwrap();
    assert_eq!(
        unsafe { out_chunk.columns[0].get_scalar(0) },
        ScalarValue::String("Alice".to_owned())
    );
    assert_eq!(
        unsafe { out_chunk.columns[1].get_scalar(0) },
        ScalarValue::Float64(3.5)
    );
    assert_eq!(
        unsafe { out_chunk.columns[2].get_scalar(0) },
        ScalarValue::String("a long biography exceeding twelve inline bytes".to_owned())
    );
    assert_eq!(
        unsafe { out_chunk.columns[3].get_scalar(0) },
        ScalarValue::Null
    );

    // Fallback check when blob is non-DFV01 legacy payload
    let legacy = [RowEntry {
        key: &[],
        value: b"legacy-cbor",
        doc_id: None,
        deleted: false,
        version: 2,
    }];
    let mut fb_chunk = sagax_data::layout::empty_chunk_for_fields(&spec, &[FieldId(1)], 2).unwrap();
    LayoutDecoder::decode_stage(
        &spec,
        &legacy,
        &[FieldId(1)],
        None,
        &mut fb_chunk.columns,
        &mut fb_chunk.arena,
        Some(&LegacyFallback),
    )
    .unwrap();
    assert_eq!(
        unsafe { fb_chunk.columns[0].get_scalar(0) },
        ScalarValue::Int64(777)
    );
}

struct FixedFallback(Vec<ScalarValue>);
impl FallbackDecoder for FixedFallback {
    fn decode_fallback(
        &self,
        _layout_id: LayoutId,
        _entry: &RowEntry<'_>,
        _wanted: &[FieldId],
    ) -> sagax_core::Result<Vec<ScalarValue>> {
        Ok(self.0.clone())
    }
}

fn entries_of(blobs: &[Vec<u8>]) -> Vec<RowEntry<'_>> {
    blobs
        .iter()
        .enumerate()
        .map(|(i, raw)| RowEntry {
            key: &[],
            value: raw,
            doc_id: None,
            deleted: false,
            version: i as u64 + 1,
        })
        .collect()
}

fn decode_with(
    spec: &LayoutSpec,
    entries: &[RowEntry<'_>],
    wanted: &[FieldId],
    target: DecodeTarget<'_>,
    fb: Option<&dyn FallbackDecoder>,
) -> DataChunk {
    let mut chunk =
        sagax_data::layout::empty_chunk_for_fields(spec, wanted, entries.len().max(1)).unwrap();
    let mut scratch = sagax_data::DecodeScratch::default();
    LayoutDecoder::decode_stage_with_scratch(
        spec,
        entries,
        wanted,
        target,
        &mut chunk.columns,
        &mut chunk.arena,
        fb,
        &mut scratch,
    )
    .unwrap();
    chunk
}

/// `AtSelectedRows` must equal the dense decode spread over the survivors' rows.
fn compare_placed_dense(
    spec: &LayoutSpec,
    entries: &[RowEntry<'_>],
    wanted: &[FieldId],
    rows: &[u16],
    fb: Option<&dyn FallbackDecoder>,
) {
    let n = entries.len();
    let mut sel = SelectionVector::default();
    sel.reset_flat(n);
    sel.set_indices(rows);
    let dense = decode_with(spec, entries, wanted, DecodeTarget::Dense(&sel), fb);
    let placed = decode_with(
        spec,
        entries,
        wanted,
        DecodeTarget::AtSelectedRows {
            selection: &sel,
            row_count: n,
        },
        fb,
    );
    for ci in 0..wanted.len() {
        let got: Vec<ScalarValue> = (0..placed.columns[ci].len())
            .map(|r| unsafe { placed.columns[ci].get_scalar(r) })
            .collect();
        let want: Vec<ScalarValue> = (0..n)
            .map(|r| {
                rows.iter()
                    .position(|&s| s as usize == r)
                    .map_or(ScalarValue::Null, |k| unsafe {
                        dense.columns[ci].get_scalar(k)
                    })
            })
            .collect();
        assert_eq!(got, want, "col {ci} selection {rows:?}");
    }
}

fn field(id: u32, data_type: DataType, encoding: FieldEncoding) -> LayoutField {
    LayoutField {
        field_id: FieldId(id),
        wire_tag: id,
        data_type,
        encoding,
    }
}

fn fixed_tuple(fields: Vec<LayoutField>) -> LayoutSpec {
    LayoutSpec {
        id: LayoutId::CollectionValue(CollectionId(1)),
        encoding: LayoutEncoding::FixedTuple,
        fields,
    }
}

fn encode_rows(spec: &LayoutSpec, rows: &[Vec<ScalarValue>]) -> Vec<Vec<u8>> {
    rows.iter()
        .map(|row| {
            let mut raw = Vec::new();
            LayoutEncoder::encode_row(spec, row, &mut raw).unwrap();
            raw
        })
        .collect()
}

/// Tag 2 (one-byte integer) is valid host input that the encoder never emits.
#[test]
fn decode_at_selected_rows_self_describing_one_byte_int() {
    for ty in [DataType::Int64, DataType::Float64] {
        let spec = fixed_tuple(vec![field(1, ty, FieldEncoding::SelfDescribingScalar)]);
        let blobs: Vec<Vec<u8>> = (0..4u8).map(|i| vec![0x01, 2, i + 10]).collect();
        compare_placed_dense(&spec, &entries_of(&blobs), &[FieldId(1)], &[1, 3], None);
    }
    // Null-typed column: a tag 2 value is dropped, never appended past the chunk.
    let spec = fixed_tuple(vec![field(
        1,
        DataType::Null,
        FieldEncoding::SelfDescribingScalar,
    )]);
    let blobs: Vec<Vec<u8>> = (0..4u8).map(|i| vec![0x01, 2, i + 10]).collect();
    compare_placed_dense(&spec, &entries_of(&blobs), &[FieldId(1)], &[1, 3], None);
}

/// A row writes a flat slot, then fails in a later column; the fallback nulls the first.
#[test]
fn decode_at_selected_rows_partial_row_failure_clears_written_slot() {
    let spec = fixed_tuple(vec![
        field(1, DataType::Int64, FieldEncoding::FixedI64Le),
        field(2, DataType::String, FieldEncoding::LengthPrefixedString),
    ]);
    let rows: Vec<Vec<ScalarValue>> = (0..6i64)
        .map(|i| {
            vec![
                ScalarValue::Int64(i * 11),
                ScalarValue::String(format!("value_{i}_longer_than_twelve")),
            ]
        })
        .collect();
    let mut blobs = encode_rows(&spec, &rows);
    let n = blobs[2].len();
    blobs[2][n - 1] = 0xff;
    blobs[2][n - 2] = 0xfe;
    let fb = FixedFallback(vec![
        ScalarValue::Null,
        ScalarValue::String("fallback_text_longer_than_twelve".to_owned()),
    ]);
    compare_placed_dense(
        &spec,
        &entries_of(&blobs),
        &[FieldId(1), FieldId(2)],
        &[1, 2, 4],
        Some(&fb),
    );
}

/// Flat and owned columns together, whole-row and mid-row failures, several selections.
#[test]
fn decode_at_selected_rows_owned_column_with_failures() {
    let spec = fixed_tuple(vec![
        field(1, DataType::Int64, FieldEncoding::FixedI64Le),
        field(
            2,
            DataType::List(Box::new(DataType::Int64)),
            FieldEncoding::List,
        ),
        field(3, DataType::String, FieldEncoding::LengthPrefixedString),
    ]);
    let rows: Vec<Vec<ScalarValue>> = (0..12i64)
        .map(|i| {
            let list = if i % 3 == 1 {
                ScalarValue::Null
            } else {
                ScalarValue::List(vec![ScalarValue::Int64(i), ScalarValue::Int64(i + 100)])
            };
            let int = if i % 4 == 3 {
                ScalarValue::Null
            } else {
                ScalarValue::Int64(i * 5)
            };
            vec![
                int,
                list,
                ScalarValue::String(format!("text_{i}_longer_than_twelve")),
            ]
        })
        .collect();
    let mut blobs = encode_rows(&spec, &rows);
    blobs[5] = vec![0xff, 0xfe, 0xfd];
    let n = blobs[8].len();
    blobs[8][n - 1] = 0xff;
    blobs[8][n - 2] = 0xfe;
    let entries = entries_of(&blobs);
    let fb = FixedFallback(vec![
        ScalarValue::Int64(777),
        ScalarValue::List(vec![ScalarValue::Int64(9)]),
        ScalarValue::String("fallback_text_longer_than_twelve".to_owned()),
    ]);
    let wanted = [FieldId(1), FieldId(2), FieldId(3)];
    for sel in [
        vec![],
        (0..12u16).collect::<Vec<_>>(),
        vec![2, 5, 8, 10],
        vec![5],
        vec![8, 9],
        vec![0, 11],
    ] {
        compare_placed_dense(&spec, &entries, &wanted, &sel, Some(&fb));
    }
    let fb_null = FixedFallback(vec![ScalarValue::Null; 3]);
    compare_placed_dense(&spec, &entries, &wanted, &[3, 5, 8, 9], Some(&fb_null));
}

/// Bool, Float64, Timestamp and Bytes columns through `AtSelectedRows`.
#[test]
fn decode_at_selected_rows_remaining_flat_types() {
    let spec = fixed_tuple(vec![
        field(1, DataType::Bool, FieldEncoding::BoolByte),
        field(2, DataType::Float64, FieldEncoding::FixedF64Le),
        field(3, DataType::Timestamp, FieldEncoding::FixedI64Le),
        field(4, DataType::Bytes, FieldEncoding::LengthPrefixedBytes),
    ]);
    let rows: Vec<Vec<ScalarValue>> = (0..10i64)
        .map(|i| {
            vec![
                if i % 4 == 0 {
                    ScalarValue::Null
                } else {
                    ScalarValue::Bool(i % 2 == 0)
                },
                ScalarValue::Float64(i as f64 * 1.5),
                if i % 3 == 0 {
                    ScalarValue::Null
                } else {
                    ScalarValue::Timestamp(i * 1000)
                },
                ScalarValue::Bytes(vec![i as u8; (i as usize) * 3]),
            ]
        })
        .collect();
    let blobs = encode_rows(&spec, &rows);
    let entries = entries_of(&blobs);
    let wanted = [FieldId(1), FieldId(2), FieldId(3), FieldId(4)];
    for sel in [
        vec![],
        (0..10u16).collect::<Vec<_>>(),
        vec![1, 4, 8],
        vec![9],
    ] {
        compare_placed_dense(&spec, &entries, &wanted, &sel, None);
    }
}

/// The same rows in the flat, index and bits forms answer every read alike.
#[test]
fn selection_forms_over_the_same_rows_agree() {
    let domain = 200usize;
    let patterns: [&dyn Fn(usize) -> bool; 5] = [
        &|r| r % 3 == 0,
        &|r| r == 0 || r == 63 || r == 64 || r == 199,
        &|_| true,
        &|_| false,
        &|r| (60..130).contains(&r),
    ];
    for keep in patterns {
        let rows: Vec<u16> = (0..domain as u16).filter(|&r| keep(r as usize)).collect();
        let mut words = vec![0u64; domain.div_ceil(64)];
        for &r in &rows {
            words[r as usize / 64] |= 1 << (r % 64);
        }
        let mut idx = SelectionVector::new_flat(domain);
        idx.set_indices(&rows);
        let mut bits = SelectionVector::new_flat(domain);
        bits.set_from_bitmap(&words, domain);

        assert_eq!(bits.len(), idx.len());
        assert!(
            bits.indices().is_none(),
            "the bits form builds no index list"
        );
        assert_eq!(
            bits.bitmap_words().map(<[u64]>::to_vec),
            Some(words.clone())
        );
        assert_eq!(
            (0..bits.len()).map(|p| bits.get(p)).collect::<Vec<_>>(),
            rows
        );
        let (mut a, mut b) = (Vec::new(), Vec::new());
        idx.materialize_into(&mut a);
        bits.materialize_into(&mut b);
        assert_eq!(a, b);
        assert_eq!(a, rows);
        let (mut wa, mut wb) = (Vec::new(), Vec::new());
        idx.to_bitmap(domain, &mut wa);
        bits.to_bitmap(domain, &mut wb);
        assert_eq!(wa, wb);

        // A narrowing filter keeps the same rows in both forms.
        let pred = |r: usize| r.is_multiple_of(2);
        idx.filter_in_place(pred);
        bits.filter_in_place(pred);
        assert!(bits.is_bitmap(), "filtering keeps the bits form");
        bits.materialize_into(&mut b);
        assert_eq!(idx.indices().map(<[u16]>::to_vec), Some(b.clone()));
        assert_eq!(bits.len(), idx.len());

        // Converting changes the form, not the rows.
        bits.ensure_indices();
        assert_eq!(bits.indices(), Some(b.as_slice()));
    }
    let mut flat = SelectionVector::new_flat(5);
    flat.ensure_indices();
    assert!(flat.is_flat(), "the flat form is left alone");
}

#[test]
fn validity_set_from_words_keeps_len_bits_and_reuses_the_buffer() {
    let mut v = ValidityBitmap::new_all_valid(3);
    v.set_from_words(&[u64::MAX, u64::MAX], 70);
    assert_eq!(v.len(), 70);
    assert!(v.is_all_valid());
    assert_eq!(v.count_valid(), 70);
    v.set_from_words(&[0b1010], 5);
    assert_eq!(v.len(), 5);
    assert!(!v.is_all_valid());
    let rows: Vec<bool> = (0..5).map(|i| v.is_valid(i)).collect();
    assert_eq!(rows, [false, true, false, true, false]);
    // Missing words read as zero and bits at or above `len` are cleared.
    v.set_from_words(&[], 65);
    assert_eq!(v.count_valid(), 0);
    v.set_from_words(&[u64::MAX, u64::MAX], 65);
    assert_eq!(v.count_valid(), 65);
}
