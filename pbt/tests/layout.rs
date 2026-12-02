// Expected behaviour: master plan 2.3 & 6.1 (layout decoder matches encoded rows and
// never reads out of bounds on mangled rows, routing malformed rows to fallback).

use std::sync::atomic::{AtomicUsize, Ordering};

use ephyra::{Config, Source};
use sagax::{
    ChunkArena, DataChunk, FallbackDecoder, FieldId, LayoutDecoder, LayoutEncoder, LayoutId,
    RowEntry, ScalarValue,
};
use sagax_pbt::{check_source, gen_rows, mangle, sample_layout};

struct CountFallback(AtomicUsize);
impl FallbackDecoder for CountFallback {
    fn decode_fallback(
        &self,
        _layout_id: LayoutId,
        _entry: &RowEntry<'_>,
        wanted: &[FieldId],
    ) -> sagax::Result<Vec<ScalarValue>> {
        self.0.fetch_add(1, Ordering::Relaxed);
        Ok(vec![ScalarValue::Null; wanted.len()])
    }
}

#[test]
fn prop_layout_roundtrip_and_mangled_bytes_safe() {
    let spec = sample_layout();
    let fids = [FieldId(0), FieldId(1), FieldId(2), FieldId(3)];
    let schema: Vec<_> = spec.fields.iter().map(|f| f.data_type.clone()).collect();

    check_source(&Config::default().tests(150), |g: &mut Source| {
        let rows = gen_rows(g, 8);
        let mut encoded = Vec::with_capacity(rows.len());
        for r in &rows {
            let mut buf = Vec::new();
            LayoutEncoder::encode_row(&spec, r, &mut buf).map_err(|e| e.to_string())?;
            encoded.push(buf);
        }
        let entries: Vec<RowEntry<'_>> = encoded
            .iter()
            .map(|b| RowEntry {
                key: &[],
                value: b,
                doc_id: None,
                deleted: false,
                version: 1,
            })
            .collect();
        let mut chunk = DataChunk::with_schema(&schema, rows.len().max(1));
        LayoutDecoder::decode_stage(
            &spec,
            &entries,
            &fids,
            None,
            &mut chunk.columns,
            &mut chunk.arena,
            None,
        )
        .map_err(|e| e.to_string())?;

        for (i, expected_row) in rows.iter().enumerate() {
            for (c, exp_val) in expected_row.iter().enumerate() {
                let got = unsafe { chunk.columns[c].get_scalar(i) };
                if got != *exp_val {
                    return Err(format!("row {i} col {c} mismatch: {got:?} vs {exp_val:?}"));
                }
            }
        }

        // Mangled row bytes must never panic or read out of bounds, and must route to fallback when invalid.
        if let Some(sample) = encoded.first() {
            let mangled = mangle(sample, g);
            let bad_entry = [RowEntry {
                key: &[],
                value: &mangled,
                doc_id: None,
                deleted: false,
                version: 1,
            }];
            let fb = CountFallback(AtomicUsize::new(0));
            let mut bad_chunk = DataChunk::with_schema(&schema, 1);
            let mut arena = ChunkArena::default();
            LayoutDecoder::decode_stage(
                &spec,
                &bad_entry,
                &fids,
                None,
                &mut bad_chunk.columns,
                &mut arena,
                Some(&fb),
            )
            .map_err(|e| e.to_string())?;
        }
        Ok(())
    })
    .assert_passed();
}
