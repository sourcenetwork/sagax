mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use sagax::{
    ChunkArena, ColumnBufferRef, ColumnVector, DataChunk, DataType, FallbackDecoder, FieldId,
    LayoutDecoder, LayoutId, NullOrder, RowEntry, ScalarValue, SelectionMode, SelectionVector,
    SortDir, SortKeyEncoder, StringView, ValidityBitmap,
};
use sagax_data::{ColumnBatch, DecodeTarget};

struct CountingFallback(AtomicU64);

impl FallbackDecoder for CountingFallback {
    fn decode_fallback(
        &self,
        _layout_id: LayoutId,
        _entry: &RowEntry<'_>,
        wanted: &[FieldId],
    ) -> sagax::Result<Vec<ScalarValue>> {
        self.0.fetch_add(1, Ordering::Relaxed);
        Ok(vec![ScalarValue::Int64(-1); wanted.len()])
    }
}

#[test]
fn string_view_inline_and_arena_semantics() {
    assert_eq!(core::mem::size_of::<StringView>(), 16);
    let mut arena = ChunkArena::default();
    let short = StringView::from_arena(b"hello_12b", &mut arena).unwrap();
    assert!(short.is_inline());
    assert_eq!(unsafe { short.as_bytes() }, b"hello_12b");

    let long =
        StringView::from_arena(b"this_is_longer_than_twelve_bytes_string", &mut arena).unwrap();
    assert!(!long.is_inline());
    assert_eq!(
        unsafe { long.as_bytes() },
        b"this_is_longer_than_twelve_bytes_string"
    );
    assert_eq!(unsafe { short.cmp_bytes(&long) }, core::cmp::Ordering::Less);
}

#[test]
fn data_chunk_reset_for_schema_reuses_buffers_when_matching() {
    let mut chunk = DataChunk::with_schema(&[DataType::Int64, DataType::Bool], 64);
    let cap_before = match &chunk.columns[0].data {
        sagax_data::vector::ColumnData::Int64(v) => v.capacity(),
        _ => 0,
    };
    chunk.columns[0]
        .push_scalar(&ScalarValue::Int64(7), &mut chunk.arena)
        .unwrap();
    chunk.columns[1]
        .push_scalar(&ScalarValue::Bool(true), &mut chunk.arena)
        .unwrap();
    chunk.reset_for_schema(&[DataType::Int64, DataType::Bool], 64);
    let cap_after = match &chunk.columns[0].data {
        sagax_data::vector::ColumnData::Int64(v) => v.capacity(),
        _ => 0,
    };
    assert_eq!(cap_before, cap_after);
    assert!(chunk.columns[0].is_empty());

    let mut sel = SelectionVector::new_flat(10);
    sel.set_from_bitmap(&[0b101010101u64], 10);
    assert_eq!(sel.mode(), SelectionMode::Bitmap);
    assert_eq!(sel.len(), 5);

    let mut bmp = ValidityBitmap::new_all_valid(8);
    bmp.set(3, false);
    assert!(!bmp.is_valid(3));
    assert_eq!(bmp.count_valid(), 7);
}

#[test]
fn staged_dfv_decode_matches_column_batch_and_fallback_handles_corrupt() {
    let fx = common::TestFixture::build(8);
    let spec = fx
        .layouts
        .get(LayoutId::CollectionValue(sagax::CollectionId(1)))
        .unwrap();
    let mut chunk_row = DataChunk::with_schema(&[DataType::Int64, DataType::Int64], 8);
    let entries: Vec<RowEntry<'_>> = fx
        .dfv_user_blobs
        .iter()
        .map(|b| RowEntry {
            key: b"k",
            value: b.as_slice(),
            doc_id: Some(b"d"),
            deleted: false,
            version: 1,
        })
        .collect();
    let mut cols: Vec<ColumnVector> = vec![
        ColumnVector::with_capacity(DataType::Int64, 8),
        ColumnVector::with_capacity(DataType::Int64, 8),
    ];
    let mut scratch = sagax_data::DecodeScratch::default();
    LayoutDecoder::decode_stage_with_scratch(
        spec,
        &entries,
        &[FieldId(1), FieldId(2)],
        DecodeTarget::All,
        &mut cols,
        &mut chunk_row.arena,
        None,
        &mut scratch,
    )
    .unwrap();

    let ids: Vec<i64> = fx
        .users_rows
        .iter()
        .map(|r| match r[0] {
            ScalarValue::Int64(v) => v,
            _ => 0,
        })
        .collect();
    let mut chunk_col = DataChunk::with_schema(&[DataType::Int64], 8);
    let batch = ColumnBatch {
        columns: &[(
            FieldId(1),
            ColumnBufferRef::Int64 {
                values: &ids,
                validity: &[],
            },
        )],
        len: 8,
    };
    batch.check_columns(&[FieldId(1)]).unwrap();
    unsafe { batch.bind_range(&[FieldId(1)], 0, 8, &mut chunk_col) }.unwrap();
    for r in 0..8 {
        assert_eq!(unsafe { cols[0].get_scalar(r) }, unsafe {
            chunk_col.columns[0].get_scalar(r)
        });
    }

    // Corrupt row invokes FallbackDecoder safely.
    let fb = Arc::new(CountingFallback(AtomicU64::new(0)));
    let bad = [RowEntry {
        key: b"k",
        value: b"BAD_MAGIC",
        doc_id: None,
        deleted: false,
        version: 1,
    }];
    let mut bad_cols = vec![ColumnVector::with_capacity(DataType::Int64, 1)];
    let mut bad_arena = ChunkArena::default();
    LayoutDecoder::decode_stage_with_scratch(
        spec,
        &bad,
        &[FieldId(1)],
        DecodeTarget::All,
        &mut bad_cols,
        &mut bad_arena,
        Some(&*fb),
        &mut scratch,
    )
    .unwrap();
    assert_eq!(fb.0.load(Ordering::Relaxed), 1);
    assert_eq!(unsafe { bad_cols[0].get_scalar(0) }, ScalarValue::Int64(-1));
}

#[test]
fn sort_key_encoder_preserves_order_and_null_rules() {
    let vals = [
        ScalarValue::Null,
        ScalarValue::Int64(-100),
        ScalarValue::Int64(0),
        ScalarValue::Int64(42),
    ];
    let mut enc_asc = Vec::new();
    for v in &vals {
        let mut b = Vec::new();
        SortKeyEncoder::encode_one(v, SortDir::Asc, NullOrder::NullsFirst, &mut b);
        enc_asc.push(b);
    }
    for w in enc_asc.windows(2) {
        assert!(w[0] < w[1]);
    }
}
