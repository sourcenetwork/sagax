// Expected behaviour: docs/plans/perf/7-row-decode.md (decode program and walk): the production
// decoder equals the reference decoder for any layout encoding, wanted fields, target, stage split
// and row damage, with no fallback and with a consistent one.

use ephyra::{Config, Source};
use sagax::{
    CollectionId, DataType, FieldEncoding, FieldId, IndexId, LayoutDecoder, LayoutEncoder,
    LayoutEncoding, LayoutField, LayoutId, LayoutSpec, RowEntry, ScalarValue, TaggedPartHeader,
};
use sagax_data::layout::reference::{ReferenceDecoder, ReferenceScratch};
use sagax_data::layout::{DecodeProgram, SlotTable, Stage};
use sagax_data::{DecodeScratch, DecodeTarget, FallbackDecoder, SelectionVector};
use sagax_pbt::{check_source, gen_rows, mangle, sample_layout};

type Outcome = Result<Vec<Vec<ScalarValue>>, String>;

/// The sample fields in each of the four layout encodings.
fn layout_of(kind: usize) -> LayoutSpec {
    let mut spec = sample_layout();
    let names = ["id", "age", "score", "active"];
    spec.encoding = match kind {
        0 => LayoutEncoding::DefraDfv1(names.iter().map(|n| (*n).to_owned()).collect()),
        1 => LayoutEncoding::TaggedPartList(TaggedPartHeader {
            magic: b"DFV\x01".to_vec(),
            has_priority: kind == 1,
            has_name: false,
        }),
        2 => LayoutEncoding::FixedTuple,
        _ => LayoutEncoding::KeyTuple,
    };
    if kind == 0 {
        for f in &mut spec.fields {
            f.encoding = FieldEncoding::DefraCborScalar;
        }
    }
    spec.id = if kind == 3 {
        LayoutId::IndexKey(IndexId(1))
    } else {
        LayoutId::CollectionValue(CollectionId(1))
    };
    spec
}

/// A key tuple holds no nulls.
fn fill_nulls(row: &mut [ScalarValue], fields: &[LayoutField]) {
    for (v, f) in row.iter_mut().zip(fields) {
        if v.is_null() {
            *v = match f.data_type {
                DataType::Int64 => ScalarValue::Int64(0),
                DataType::Float64 => ScalarValue::Float64(0.0),
                DataType::Bool => ScalarValue::Bool(false),
                _ => ScalarValue::String(String::new()),
            };
        }
    }
}

fn cells(chunk: &sagax_data::DataChunk) -> Vec<Vec<ScalarValue>> {
    chunk
        .columns
        .iter()
        .map(|c| {
            (0..c.len())
                // SAFETY: the chunk owns the arena its views point into, and the encoded rows
                // outlive this call.
                .map(|r| unsafe { c.get_scalar(r) })
                .collect()
        })
        .collect()
}

fn reference(
    spec: &LayoutSpec,
    entries: &[RowEntry<'_>],
    wanted: &[FieldId],
    target: DecodeTarget<'_>,
    fallback: Option<&dyn FallbackDecoder>,
) -> Outcome {
    let mut chunk = sagax_data::layout::empty_chunk_for_fields(spec, wanted, entries.len())
        .map_err(|e| e.to_string())?;
    ReferenceDecoder::decode_stage_with_scratch(
        spec,
        entries,
        wanted,
        target,
        &mut chunk.columns,
        &mut chunk.arena,
        fallback,
        &mut ReferenceScratch::default(),
    )
    .map_err(|e| e.to_string())?;
    Ok(cells(&chunk))
}

/// Per wanted field the reference's single-field decode, else a sentinel: the consistent fallback
/// the plan assumes.
struct Consistent(LayoutSpec);

impl FallbackDecoder for Consistent {
    fn decode_fallback(
        &self,
        _: LayoutId,
        entry: &RowEntry<'_>,
        wanted: &[FieldId],
    ) -> sagax::Result<Vec<ScalarValue>> {
        Ok(wanted
            .iter()
            .map(|fid| {
                reference(&self.0, &[*entry], &[*fid], DecodeTarget::All, None)
                    .ok()
                    .and_then(|cols| cols[0].first().cloned())
                    .unwrap_or_else(|| match self.0.field(*fid).map(|f| &f.data_type) {
                        Some(DataType::Int64) => ScalarValue::Int64(-999),
                        Some(DataType::Float64) => ScalarValue::Float64(-9.5),
                        Some(DataType::Bool) => ScalarValue::Bool(true),
                        _ => ScalarValue::String("sentinel".to_owned()),
                    })
            })
            .collect())
    }
}

fn selection(n: usize, indices: &[u16]) -> SelectionVector {
    let mut sel = SelectionVector::default();
    sel.reset_flat(n);
    sel.set_indices(indices);
    sel
}

#[test]
fn prop_decode_equals_reference_for_any_layout_target_wanted_fields_and_damaged_rows() {
    check_source(&Config::default().tests(400), |g: &mut Source| {
        let kind = g.index(4);
        let spec = layout_of(kind);
        let mut scratch = DecodeScratch::default();
        for _ in 0..g.int(1usize..=3) {
            let mut rows = gen_rows(g, 10);
            if kind == 3 {
                rows.iter_mut().for_each(|r| fill_nulls(r, &spec.fields));
            }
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
                    key: if kind == 3 { b } else { &[] },
                    value: if kind == 3 { &[] } else { b },
                    doc_id: None,
                    deleted: false,
                    version: 1,
                })
                .collect();
            let n = entries.len();
            let len = if g.bool_with(0.1) {
                g.int(65usize..=70)
            } else {
                g.int(0usize..=6)
            };
            let wanted: Vec<FieldId> = (0..len).map(|_| FieldId(g.int(0u32..=3))).collect();
            let consistent = Consistent(spec.clone());
            let fallback: Option<&dyn FallbackDecoder> = g.bool().then_some(&consistent);

            let dense: Vec<u16> = if n == 0 {
                Vec::new()
            } else {
                (0..g.int(0usize..=2 * n)).map(|_| g.index(n) as u16).collect()
            };
            let ascending: Vec<u16> = (0..n as u16).filter(|_| g.bool()).collect();
            let (dense_sel, at_sel) = (selection(n, &dense), selection(n, &ascending));
            let targets = [
                DecodeTarget::All,
                DecodeTarget::Dense(&dense_sel),
                DecodeTarget::AtSelectedRows {
                    selection: &at_sel,
                    row_count: n,
                },
            ];
            let target = targets[g.index(3)];

            let mut chunk = sagax_data::layout::empty_chunk_for_fields(&spec, &wanted, n)
                .map_err(|e| e.to_string())?;
            let got = LayoutDecoder::decode_stage_with_scratch(
                &spec,
                &entries,
                &wanted,
                target,
                &mut chunk.columns,
                &mut chunk.arena,
                fallback,
                &mut scratch,
            )
            .map(|()| cells(&chunk))
            .map_err(|e| e.to_string());
            let want = reference(&spec, &entries, &wanted, target, fallback);
            // Compared as text: a damaged float can decode to NaN, which is not equal to itself.
            if format!("{got:?}") != format!("{want:?}") {
                return Err(format!(
                    "kind {kind} target {target:?} wanted {wanted:?}: production {got:?} reference {want:?}"
                ));
            }

            // Two stages: every row framed, then the survivors converted from the table.
            if wanted.is_empty() {
                continue;
            }
            let stage1 = g.int(0usize..=wanted.len());
            let program = DecodeProgram::build(&spec, &wanted, stage1).map_err(|e| e.to_string())?;
            let survivors = selection(n, &ascending);
            let mut out = sagax_data::layout::empty_chunk_for_fields(&spec, &wanted, n)
                .map_err(|e| e.to_string())?;
            let mut table = SlotTable::default();
            let mut res = Ok(());
            for (stage, target) in [
                (Stage::First, DecodeTarget::All),
                (
                    Stage::Second,
                    DecodeTarget::AtSelectedRows {
                        selection: &survivors,
                        row_count: n,
                    },
                ),
            ] {
                res = LayoutDecoder::decode_staged(
                    &program,
                    &entries,
                    stage,
                    target,
                    &mut out.columns,
                    &mut out.arena,
                    fallback,
                    &mut table,
                    &mut scratch,
                )
                .map_err(|e| e.to_string());
                if res.is_err() {
                    break;
                }
            }
            let union = reference(&spec, &entries, &wanted, DecodeTarget::All, fallback);
            match (res, union) {
                (Ok(()), Ok(want)) => {
                    let got = cells(&out);
                    for (ci, col) in got.iter().enumerate() {
                        for (row, v) in col.iter().enumerate() {
                            if ci >= stage1 && !ascending.contains(&(row as u16)) {
                                continue;
                            }
                            if format!("{v:?}") != format!("{:?}", want[ci][row]) {
                                return Err(format!(
                                    "kind {kind} staged {wanted:?} stage1 {stage1} col {ci} row {row}: {v:?} vs {:?}",
                                    want[ci][row]
                                ));
                            }
                        }
                    }
                }
                // The reference decodes every wanted field of every row; staged stops at the
                // survivors for the later stage, so a later-stage error may be missing, but a
                // staged error the reference does not have is never right.
                (Err(e), Ok(_)) => {
                    return Err(format!("kind {kind} staged failed alone: {e}"));
                }
                // With one stage the two run the same rows in the same order: same text.
                (Err(a), Err(b)) if stage1 == wanted.len() && a != b => {
                    return Err(format!("kind {kind} staged error {a:?} reference {b:?}"));
                }
                (Ok(()), Err(e)) if fallback.is_some() => {
                    return Err(format!("kind {kind} reference failed with a fallback: {e}"));
                }
                _ => {}
            }
        }
        Ok(())
    })
    .assert_passed();
}

/// Everything one staged run leaves behind: the columns, and the table's state, miss, and range
/// of every row and slot.
fn staged_outcome(
    table: &SlotTable,
    out: &sagax_data::DataChunk,
    slots: usize,
    n: usize,
) -> String {
    let mut text = format!("{:?}", cells(out));
    for r in 0..n {
        text.push_str(&format!("|{:?}{:?}", table.state(r), table.miss_of(r)));
        for s in 0..slots {
            text.push_str(&format!("{:?}", table.range(s, r)));
        }
    }
    text
}

#[test]
fn prop_native_walk_equals_the_interpreter_walk_in_both_stages() {
    use sagax::jit::{HelperTable, JitCompiler, StageShape};
    use sagax::{ExecutableMapping, KernelClass};
    use sagax_data::layout::NativeWalk;
    use sagax_data::native::{NativePlan, NativeStage, NativeStageFn};

    let Ok(comp) = JitCompiler::new() else {
        return;
    };
    let helpers = HelperTable::new();
    let ctx = helpers.native_ctx();
    check_source(&Config::default().tests(200), |g: &mut Source| {
        let kind = g.index(4);
        let spec = layout_of(kind);
        let mut scratch = DecodeScratch::default();
        let rows = gen_rows(g, 10);
        let mut encoded = Vec::with_capacity(rows.len());
        for r in &rows {
            let mut buf = Vec::new();
            let mut r = r.clone();
            if kind == 3 {
                fill_nulls(&mut r, &spec.fields);
            }
            LayoutEncoder::encode_row(&spec, &r, &mut buf).map_err(|e| e.to_string())?;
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
                key: if kind == 3 { b } else { &[] },
                value: if kind == 3 { &[] } else { b },
                doc_id: None,
                deleted: false,
                version: 1,
            })
            .collect();
        let n = entries.len();
        let wanted: Vec<FieldId> = (0..g.int(1usize..=6))
            .map(|_| FieldId(g.int(0u32..=3)))
            .collect();
        let stage1 = g.int(0usize..=wanted.len());
        let program = DecodeProgram::build(&spec, &wanted, stage1).map_err(|e| e.to_string())?;
        let shape = program.walk_shape();
        let plan = NativePlan {
            entries: Box::new([NativeStage {
                op_index: 0,
                class: KernelClass::LayoutWalk,
            }]),
        };
        let compiled = comp
            .compile_plan(&plan, &[StageShape::LayoutWalk(&shape)])
            .map_err(|e| e.to_string())?;
        let map = ExecutableMapping::from_copied_bytes(&compiled.code).map_err(|e| e.to_string())?;
        // SAFETY: the entry is the start of the single LayoutWalk function of the blob, which has
        // the `NativeStageFn` signature, and the mapping outlives every call below.
        let entry: NativeStageFn = unsafe {
            core::mem::transmute::<*const u8, NativeStageFn>(
                map.as_ptr().add(compiled.entries[0].offset as usize),
            )
        };
        let native = NativeWalk {
            ctx: &ctx,
            entry,
        };
        let consistent = Consistent(spec.clone());
        let fallback: Option<&dyn FallbackDecoder> = g.bool().then_some(&consistent);
        let ascending: Vec<u16> = (0..n as u16).filter(|_| g.bool()).collect();
        let survivors = selection(n, &ascending);

        let mut run = |native: Option<&NativeWalk<'_>>| -> Result<(String, String), String> {
            let mut out = sagax_data::layout::empty_chunk_for_fields(&spec, &wanted, n)
                .map_err(|e| e.to_string())?;
            let mut table = SlotTable::default();
            let mut errors = String::new();
            for (stage, target) in [
                (Stage::First, DecodeTarget::All),
                (
                    Stage::Second,
                    DecodeTarget::AtSelectedRows {
                        selection: &survivors,
                        row_count: n,
                    },
                ),
            ] {
                let res = match native {
                    Some(w) => LayoutDecoder::decode_staged_native(
                        &program,
                        &entries,
                        stage,
                        target,
                        &mut out.columns,
                        &mut out.arena,
                        fallback,
                        &mut table,
                        &mut scratch,
                        w,
                    ),
                    None => LayoutDecoder::decode_staged(
                        &program,
                        &entries,
                        stage,
                        target,
                        &mut out.columns,
                        &mut out.arena,
                        fallback,
                        &mut table,
                        &mut scratch,
                    ),
                };
                if let Err(e) = res {
                    errors.push_str(&e.to_string());
                    break;
                }
            }
            Ok((
                errors,
                staged_outcome(&table, &out, shape.slots.len(), n),
            ))
        };
        let want = run(None)?;
        let got = run(Some(&native))?;
        if want != got {
            return Err(format!(
                "kind {kind} wanted {wanted:?} stage1 {stage1}: interpreter {want:?} native {got:?}"
            ));
        }
        Ok(())
    })
    .assert_passed();
}
