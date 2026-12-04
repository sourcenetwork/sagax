// Expected behaviour: docs/plans/perf/7-row-decode.md (decode program and walk): the production
// decoder equals the reference decoder for any wanted fields, order, duplicates and row damage.

use ephyra::{Config, Source};
use sagax::{FieldId, LayoutDecoder, LayoutEncoder, RowEntry, ScalarValue};
use sagax_data::layout::reference::{ReferenceDecoder, ReferenceScratch};
use sagax_data::{DecodeScratch, DecodeTarget};
use sagax_pbt::{check_source, gen_rows, mangle, sample_layout};

type Outcome = Result<Vec<Vec<ScalarValue>>, String>;

fn run(
    reference: bool,
    entries: &[RowEntry<'_>],
    wanted: &[FieldId],
    target: DecodeTarget<'_>,
) -> Outcome {
    let spec = sample_layout();
    let mut chunk = sagax_data::layout::empty_chunk_for_fields(&spec, wanted, entries.len())
        .map_err(|e| e.to_string())?;
    let res = if reference {
        ReferenceDecoder::decode_stage_with_scratch(
            &spec,
            entries,
            wanted,
            target,
            &mut chunk.columns,
            &mut chunk.arena,
            None,
            &mut ReferenceScratch::default(),
        )
    } else {
        LayoutDecoder::decode_stage_with_scratch(
            &spec,
            entries,
            wanted,
            target,
            &mut chunk.columns,
            &mut chunk.arena,
            None,
            &mut DecodeScratch::default(),
        )
    };
    res.map_err(|e| e.to_string())?;
    Ok(chunk
        .columns
        .iter()
        .map(|c| {
            (0..c.len())
                // SAFETY: the chunk owns the arena its views point into, and the encoded rows
                // outlive this call.
                .map(|r| unsafe { c.get_scalar(r) })
                .collect()
        })
        .collect())
}

#[test]
fn prop_decode_equals_reference_for_any_wanted_fields_and_damaged_rows() {
    let spec = sample_layout();
    check_source(&Config::default().tests(200), |g: &mut Source| {
        let rows = gen_rows(g, 10);
        let mut encoded = Vec::with_capacity(rows.len());
        for r in &rows {
            let mut buf = Vec::new();
            LayoutEncoder::encode_row(&spec, r, &mut buf).map_err(|e| e.to_string())?;
            if g.bool_with(0.3) {
                buf = mangle(&buf, g);
            }
            if g.bool_with(0.1) {
                buf.extend_from_slice(&[0, 1, 2]);
            }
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
        let wanted: Vec<FieldId> = (0..g.int(0usize..=6))
            .map(|_| FieldId(g.int(0u32..=3)))
            .collect();
        let got = run(false, &entries, &wanted, DecodeTarget::All);
        let want = run(true, &entries, &wanted, DecodeTarget::All);
        // Compared as text: a damaged float can decode to NaN, which is not equal to itself.
        if format!("{got:?}") != format!("{want:?}") {
            return Err(format!(
                "wanted {wanted:?}: production {got:?} reference {want:?}"
            ));
        }
        Ok(())
    })
    .assert_passed();
}
