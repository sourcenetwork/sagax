//! Blocking sink ingestion, vectorized hash-join probe helper, and chunk/row conversion.

use core::ops::Deref;
use std::borrow::Cow;

use sagax_core::{DataType, Dialect, NullOrder, Result, SagaxError, ScalarValue, SortDir};
use sagax_data::vector::ColumnData;
use sagax_data::{ChunkArena, ColumnVector, DataChunk, RowEntry, SortKeyEncoder, StringView};
use sagax_plan::{JoinKind, UnnestMode};
use sagax_simd::SimdTable;

use super::{BlockingSinkState, DriverCore, topk_rank};
use crate::blocking::{
    HashJoinTable, HashableKey, encode_composite_sort_key, encode_prefixed_sort_key,
};
use crate::bytecode::{ExprCode, PipelineCode, PipelineSink, RegInst, StageOp, unnest_output_type};
use crate::interpreter::{Args, PreparedParamTables, eval_expr_chunk_with_tables};

enum ColRef<'a> {
    Borrowed(&'a ColumnVector),
    Owned(ColumnVector),
}

impl Deref for ColRef<'_> {
    type Target = ColumnVector;
    #[inline]
    fn deref(&self) -> &ColumnVector {
        match self {
            Self::Borrowed(c) => c,
            Self::Owned(c) => c,
        }
    }
}

fn borrow_or_eval_col<'a>(
    expr: &ExprCode,
    chunk: &'a DataChunk,
    params: Args<'_>,
    dialect: &dyn Dialect,
    simd: &SimdTable,
    arena: &mut ChunkArena,
    tables: &mut PreparedParamTables,
) -> Result<ColRef<'a>> {
    if let [RegInst::LoadCol { dst, col }] = expr.insts.as_slice()
        && *dst == expr.result_reg
    {
        return Ok(ColRef::Borrowed(&chunk.columns[*col as usize]));
    }
    Ok(ColRef::Owned(eval_expr_chunk_with_tables(
        expr, chunk, params, dialect, simd, arena, false, tables,
    )?))
}

impl DriverCore<'_> {
    /// Feed `chunk` to the blocking sink, evaluating its expressions into the run's arena, lent
    /// for the chunk and handed back afterwards. Lending touches no ledger and the block list keeps
    /// its capacity, so a warm chunk allocates and charges nothing.
    pub(super) fn feed_blocking_sink_inner(
        &mut self,
        chunk: &DataChunk,
        pipe_sink: &PipelineSink,
    ) -> Result<()> {
        let mut arena = self.scratch.mem.lend_arena()?;
        let res = self.feed_blocking_sink_in(chunk, pipe_sink, &mut arena);
        let back = self.scratch.mem.reclaim_arena(arena);
        res.and(back)
    }

    fn feed_blocking_sink_in(
        &mut self,
        chunk: &DataChunk,
        pipe_sink: &PipelineSink,
        eval_arena: &mut ChunkArena,
    ) -> Result<()> {
        // Resolved once: a `Shared` deref branches on its variant, which the row loops must not pay.
        let dialect: &dyn Dialect = &*self.dialect;
        match pipe_sink {
            PipelineSink::Emit { .. } => Ok(()),
            PipelineSink::Sort { buf_id, keys, .. } => {
                                let mut key_cols = Vec::with_capacity(keys.len());
                for k in keys {
                    key_cols.push(borrow_or_eval_col(
                        &k.expr,
                        chunk,
                        self.scratch.param_cache.args(self.params),
                        dialect,
                        &self.scratch.simd,
                        eval_arena,
                        &mut self.scratch.param_tables,
                    )?);
                }
                let rows = chunk_to_rows(chunk);
                let Some(BlockingSinkState::Sort(sorter, specs, prefix_sorted_len)) =
                    &mut self.scratch.active_sink
                else {
                    return Err(SagaxError::Execution("missing Sort state".to_owned()));
                };
                let plen = *prefix_sorted_len as usize;
                let key_buf = &mut self.scratch.sort_key_buf;
                let tie_buf = &mut self.scratch.sort_tie_buf;
                let pfx_buf = &mut self.scratch.sort_pfx_buf;
                let kvals = &mut self.scratch.sort_kvals;
                for (pos, row) in rows.into_iter().enumerate() {
                    let phys = chunk.selection.get(pos) as usize;
                    kvals.clear();
                    for kv in &key_cols {
                        kvals.push(unsafe { kv.get_scalar(phys) });
                    }
                    if plen > 0 && plen <= kvals.len() {
                        encode_composite_sort_key(&kvals[..plen], &specs[..plen], pfx_buf);
                    } else {
                        pfx_buf.clear();
                    }
                    encode_prefixed_sort_key(kvals, specs, 24, key_buf, tie_buf);
                    sorter.push_full(pfx_buf, key_buf.clone(), tie_buf.clone(), row)?;
                }
                let ready = sorter.take_ready_prefix_rows();
                if !ready.is_empty() {
                    self.scratch.buffers[*buf_id as usize].extend(ready);
                }
                Ok(())
            }
            PipelineSink::TopK { keys, .. } => {
                                // A lone key is held on its own so the ranked path builds no per-chunk list.
                let single = match keys.as_slice() {
                    [k] => Some(borrow_or_eval_col(
                        &k.expr,
                        chunk,
                        self.scratch.param_cache.args(self.params),
                        dialect,
                        &self.scratch.simd,
                        eval_arena,
                        &mut self.scratch.param_tables,
                    )?),
                    _ => None,
                };
                let (mut topk, mut unlimited) = (None, None);
                let specs = match &mut self.scratch.active_sink {
                    Some(BlockingSinkState::TopK(t, specs)) => {
                        topk = Some(t);
                        specs
                    }
                    Some(BlockingSinkState::TopKUnlimited(sorter, specs, _, seq)) => {
                        unlimited = Some((sorter, seq));
                        specs
                    }
                    _ => return Err(SagaxError::Execution("missing TopK state".to_owned())),
                };
                let key_buf = &mut self.scratch.sort_key_buf;
                let tie_buf = &mut self.scratch.sort_tie_buf;
                let kvals = &mut self.scratch.sort_kvals;
                if let Some(topk) = topk.as_deref_mut()
                    && let Some(col) = &single
                    && let Some(kind) = topk_rank::rank_kind(&col.data)
                    && self.dialect.engine_order(&kind.data_type())
                    && let Some(&spec) = specs.first()
                {
                    return topk_rank::feed_ranked(topk, chunk, col, kind, spec, key_buf);
                }
                let mut key_cols = Vec::with_capacity(keys.len());
                if let Some(col) = single {
                    key_cols.push(col);
                } else {
                    for k in keys {
                        key_cols.push(borrow_or_eval_col(
                            &k.expr,
                            chunk,
                            self.scratch.param_cache.args(self.params),
                            &*self.dialect,
                            &self.scratch.simd,
                            eval_arena,
                            &mut self.scratch.param_tables,
                        )?);
                    }
                }
                let single_scalar_fast = key_cols.len() == 1
                    && matches!(
                        &key_cols[0].data,
                        ColumnData::Int64(_) | ColumnData::Float64(_) | ColumnData::Timestamp(_)
                    );
                for pos in 0..chunk.selection.len() {
                    let phys = chunk.selection.get(pos) as usize;
                    if single_scalar_fast {
                        key_buf.clear();
                        tie_buf.clear();
                        let (dir, nulls) = specs[0];
                        if !key_cols[0].validity.is_valid(phys) {
                            SortKeyEncoder::encode_one(&ScalarValue::Null, dir, nulls, key_buf);
                        } else {
                            match &key_cols[0].data {
                                ColumnData::Int64(v) => SortKeyEncoder::encode_one(
                                    &ScalarValue::Int64(v[phys]),
                                    dir,
                                    nulls,
                                    key_buf,
                                ),
                                ColumnData::Float64(v) => SortKeyEncoder::encode_one(
                                    &ScalarValue::Float64(v[phys]),
                                    dir,
                                    nulls,
                                    key_buf,
                                ),
                                ColumnData::Timestamp(v) => SortKeyEncoder::encode_one(
                                    &ScalarValue::Timestamp(v[phys]),
                                    dir,
                                    nulls,
                                    key_buf,
                                ),
                                _ => {
                                    let v = unsafe { key_cols[0].get_scalar(phys) };
                                    SortKeyEncoder::encode_one(&v, dir, nulls, key_buf)
                                }
                            }
                        }
                    } else {
                        kvals.clear();
                        for kv in &key_cols {
                            kvals.push(unsafe { kv.get_scalar(phys) });
                        }
                        encode_prefixed_sort_key(kvals, specs, 24, key_buf, tie_buf);
                    }
                    if let Some(topk) = &topk
                        && !topk.would_accept(key_buf, tie_buf)
                    {
                        continue;
                    }
                    let row: Vec<ScalarValue> = chunk
                        .columns
                        .iter()
                        .map(|c| unsafe { c.get_scalar(phys) })
                        .collect();
                    if let Some(topk) = &mut topk {
                        topk.push_full(key_buf.clone(), tie_buf.clone(), row)?;
                    } else if let Some((sorter, seq)) = &mut unlimited {
                        tie_buf.extend_from_slice(&seq.to_be_bytes());
                        **seq += 1;
                        sorter.push_full(&[], key_buf.clone(), tie_buf.clone(), row)?;
                    }
                }
                Ok(())
            }
            PipelineSink::Aggregate {
                group_by,
                aggs,
                keep_group_members,
                ..
            } => {
                                let mut gcols = Vec::with_capacity(group_by.len());
                for g in group_by {
                    gcols.push(borrow_or_eval_col(
                        g,
                        chunk,
                        self.scratch.param_cache.args(self.params),
                        dialect,
                        &self.scratch.simd,
                        eval_arena,
                        &mut self.scratch.param_tables,
                    )?);
                }
                let mut acols = Vec::with_capacity(aggs.len());
                for agg in aggs {
                    let expr_col = agg
                        .expr
                        .as_ref()
                        .map(|e| {
                            borrow_or_eval_col(
                                e,
                                chunk,
                                self.scratch.param_cache.args(self.params),
                                dialect,
                                &self.scratch.simd,
                                eval_arena,
                                &mut self.scratch.param_tables,
                            )
                        })
                        .transpose()?;
                    let filt_col = agg
                        .filter
                        .as_ref()
                        .map(|f| {
                            borrow_or_eval_col(
                                f,
                                chunk,
                                self.scratch.param_cache.args(self.params),
                                dialect,
                                &self.scratch.simd,
                                eval_arena,
                                &mut self.scratch.param_tables,
                            )
                        })
                        .transpose()?;
                    acols.push((expr_col, filt_col));
                }
                let Some(BlockingSinkState::Aggregate(agg_state)) = &mut self.scratch.active_sink
                else {
                    return Err(SagaxError::Execution("missing Aggregate state".to_owned()));
                };

                if gcols.is_empty() && !*keep_group_members {
                    let borrowed: Vec<(Option<&ColumnVector>, Option<&ColumnVector>)> = acols
                        .iter()
                        .map(|(e, f)| (e.as_deref(), f.as_deref()))
                        .collect();
                    return agg_state.push_ungrouped_chunk(
                        chunk,
                        &borrowed,
                        dialect,
                        &self.scratch.simd,
                    );
                }

                let agg_inputs = &mut self.scratch.agg_inputs;
                if gcols.len() == 1 && !*keep_group_members {
                    let gcol = &gcols[0];
                    if let ColumnData::String(views) = &gcol.data {
                        for pos in 0..chunk.selection.len() {
                            let phys = chunk.selection.get(pos) as usize;
                            fill_agg_inputs(&acols, phys, agg_inputs);
                            let key = if gcol.validity.is_valid(phys) {
                                let bytes = unsafe { views[phys].as_bytes() };
                                Some(core::str::from_utf8(bytes).map_err(|_| {
                                    SagaxError::Execution("invalid UTF-8 group key".to_owned())
                                })?)
                            } else {
                                None
                            };
                            agg_state.push_str_key_fast(key, agg_inputs, dialect)?;
                        }
                        return Ok(());
                    }
                    if let ColumnData::Int64(vals) | ColumnData::Timestamp(vals) = &gcol.data {
                        let is_ts = matches!(&gcol.data, ColumnData::Timestamp(_));
                        for pos in 0..chunk.selection.len() {
                            let phys = chunk.selection.get(pos) as usize;
                            fill_agg_inputs(&acols, phys, agg_inputs);
                            let key = gcol.validity.is_valid(phys).then(|| vals[phys]);
                            agg_state.push_i64_key_fast(key, is_ts, agg_inputs, dialect)?;
                        }
                        return Ok(());
                    }
                }

                let full_rows = if *keep_group_members {
                    Some(chunk_to_rows(chunk))
                } else {
                    None
                };

                for pos in 0..chunk.selection.len() {
                    let phys = chunk.selection.get(pos) as usize;
                    let key: Vec<ScalarValue> = gcols
                        .iter()
                        .map(|gc| unsafe { gc.get_scalar(phys) })
                        .collect();
                    fill_agg_inputs(&acols, phys, agg_inputs);
                    let fr = full_rows.as_ref().map(|r| r[pos].clone());
                    agg_state.push(key, agg_inputs, fr, dialect)?;
                }
                Ok(())
            }
            PipelineSink::HashJoinBuild { right_keys, .. } => {
                                let mut kcols = Vec::with_capacity(right_keys.len());
                for rk in right_keys {
                    kcols.push(eval_expr_chunk_with_tables(
                        rk,
                        chunk,
                        self.scratch.param_cache.args(self.params),
                        dialect,
                        &self.scratch.simd,
                        eval_arena,
                        false,
                        &mut self.scratch.param_tables,
                    )?);
                }
                let rows = chunk_to_rows(chunk);
                let Some(BlockingSinkState::HashBuild(tbl)) = &mut self.scratch.active_sink else {
                    return Err(SagaxError::Execution("missing HashBuild state".to_owned()));
                };
                for (pos, row) in rows.into_iter().enumerate() {
                    let phys = chunk.selection.get(pos) as usize;
                    let key: Vec<ScalarValue> = kcols
                        .iter()
                        .map(|kc| unsafe { kc.get_scalar(phys) })
                        .collect();
                    tbl.push_build_row(key, row)?;
                }
                Ok(())
            }
            PipelineSink::NestJoinChild {
                child_key,
                child_sort,
                ..
            } => {
                                let kcol = eval_expr_chunk_with_tables(
                    child_key,
                    chunk,
                    self.scratch.param_cache.args(self.params),
                    dialect,
                    &self.scratch.simd,
                    eval_arena,
                    false,
                    &mut self.scratch.param_tables,
                )?;
                let mut scols = Vec::with_capacity(child_sort.len());
                for sk in child_sort {
                    scols.push((
                        eval_expr_chunk_with_tables(
                            &sk.expr,
                            chunk,
                            self.scratch.param_cache.args(self.params),
                            dialect,
                            &self.scratch.simd,
                            eval_arena,
                            false,
                            &mut self.scratch.param_tables,
                        )?,
                        sk.dir,
                        sk.nulls,
                    ));
                }
                let specs: Vec<(SortDir, NullOrder)> =
                    child_sort.iter().map(|s| (s.dir, s.nulls)).collect();
                let rows = chunk_to_rows(chunk);
                let Some(BlockingSinkState::NestChild(state, _, _, _)) =
                    &mut self.scratch.active_sink
                else {
                    return Err(SagaxError::Execution("missing NestChild state".to_owned()));
                };
                let mut key_buf = Vec::new();
                for (pos, row) in rows.into_iter().enumerate() {
                    let phys = chunk.selection.get(pos) as usize;
                    let k = unsafe { kcol.get_scalar(phys) };
                    let svals: Vec<ScalarValue> = scols
                        .iter()
                        .map(|(c, _, _)| unsafe { c.get_scalar(phys) })
                        .collect();
                    encode_composite_sort_key(&svals, &specs, &mut key_buf);
                    state.push_child(k, key_buf.clone(), row)?;
                }
                Ok(())
            }
            PipelineSink::NestJoinParent {
                nest_id,
                buf_id,
                parent_key,
            } => {
                                let pcol = eval_expr_chunk_with_tables(
                    parent_key,
                    chunk,
                    self.scratch.param_cache.args(self.params),
                    dialect,
                    &self.scratch.simd,
                    eval_arena,
                    false,
                    &mut self.scratch.param_tables,
                )?;
                let rows = chunk_to_rows(chunk);
                let state = self.nest_states[*nest_id as usize]
                    .as_ref()
                    .ok_or_else(|| {
                        SagaxError::Execution("missing NestJoinChild state".to_owned())
                    })?;
                for (pos, mut prow) in rows.into_iter().enumerate() {
                    let phys = chunk.selection.get(pos) as usize;
                    let pk = unsafe { pcol.get_scalar(phys) };
                    let children = if pk.is_null() {
                        Vec::new()
                    } else {
                        state
                            .children
                            .get(&HashableKey(vec![pk]))
                            .cloned()
                            .unwrap_or_default()
                    };
                    let list =
                        ScalarValue::List(children.into_iter().map(ScalarValue::List).collect());
                    prow.push(list);
                    self.scratch.buffers[*buf_id as usize].push(prow);
                }
                Ok(())
            }
            PipelineSink::Distinct { .. } => {
                let rows = chunk_to_rows(chunk);
                let Some(BlockingSinkState::Distinct(dist)) = &mut self.scratch.active_sink else {
                    return Err(SagaxError::Execution("missing Distinct state".to_owned()));
                };
                for row in rows {
                    dist.push(row)?;
                }
                Ok(())
            }
            PipelineSink::SetOpSide {
                set_id, is_left, ..
            } => {
                let rows = chunk_to_rows(chunk);
                let Some(st) = &mut self.set_states[*set_id as usize] else {
                    return Err(SagaxError::Execution("missing SetOpState".to_owned()));
                };
                for row in rows {
                    st.push(*is_left, row)?;
                }
                Ok(())
            }
            PipelineSink::RankFusionSide { rf_id, is_left, .. } => {
                let rows = chunk_to_rows(chunk);
                let Some(rf) = &mut self.rf_states[*rf_id as usize] else {
                    return Err(SagaxError::Execution("missing RankFusionState".to_owned()));
                };
                for row in rows {
                    rf.push(*is_left, row)?;
                }
                Ok(())
            }
        }
    }
}

/// Buffers a hash join probe reuses from one chunk to the next, so a probe allocates only the
/// rows it produces.
// vertexia: the worker keeps the largest candidate pair count one chunk produced, uncharged to the
// ledger. Charge the pair scratch to the ledger when the join moves onto the partitioned table.
#[derive(Debug, Default)]
pub(super) struct JoinScratch {
    cand_pairs: Vec<(usize, usize, Vec<ScalarValue>)>,
    pair_ranges: Vec<(usize, usize)>,
    pair_passed: Vec<bool>,
    comb_schema: Vec<DataType>,
    all_comb: Vec<Vec<ScalarValue>>,
    /// Candidate rows of a probe with an ON filter, refilled per probe chunk.
    on_chunk: DataChunk,
    /// The rows the last probe produced; the caller takes them and puts the vector back.
    pub(super) out_rows: Vec<Vec<ScalarValue>>,
}

/// Probe `table` with `probe_rows`, leaving the produced rows in `js.out_rows`. Returns the
/// probe hits and misses.
#[allow(clippy::too_many_arguments)]
pub(super) fn eval_hash_join_over_table(
    table: &mut HashJoinTable,
    probe_rows: &[(Vec<ScalarValue>, Vec<ScalarValue>)],
    on_filter: Option<&ExprCode>,
    kind: JoinKind,
    left_schema: &[DataType],
    right_schema: &[DataType],
    params: Args<'_>,
    dialect: &dyn Dialect,
    simd: &SimdTable,
    tables: &mut PreparedParamTables,
    js: &mut JoinScratch,
    arena: &mut ChunkArena,
) -> Result<(usize, usize)> {
    let JoinScratch {
        cand_pairs,
        pair_ranges,
        pair_passed,
        comb_schema,
        all_comb,
        on_chunk,
        out_rows,
    } = js;
    cand_pairs.clear();
    pair_ranges.clear();
    out_rows.clear();
    arena.reset();
    for (p_idx, (key, lrow)) in probe_rows.iter().enumerate() {
        let start = cand_pairs.len();
        for (r_idx, rrow) in table.probe_indices(key) {
            let mut combined = lrow.clone();
            combined.extend(rrow.iter().cloned());
            cand_pairs.push((p_idx, r_idx, combined));
        }
        pair_ranges.push((start, cand_pairs.len()));
    }

    pair_passed.clear();
    pair_passed.resize(cand_pairs.len(), true);
    if let Some(on) = on_filter
        && !cand_pairs.is_empty()
    {
        comb_schema.clear();
        comb_schema.extend(left_schema.iter().cloned());
        comb_schema.extend(right_schema.iter().cloned());
        all_comb.clear();
        all_comb.extend(cand_pairs.iter().map(|(_, _, c)| c.clone()));
        fill_chunk_from_rows_in(on_chunk, all_comb, comb_schema, arena)?;
        let fv = eval_expr_chunk_with_tables(
            on, on_chunk, params, dialect, simd, arena, false, tables,
        )?;
        for (i, slot) in pair_passed.iter_mut().enumerate() {
            *slot = matches!(unsafe { fv.get_scalar(i) }, ScalarValue::Bool(true));
        }
    }

    let mut hits = 0usize;
    let mut misses = 0usize;
    for (p_idx, (_, lrow)) in probe_rows.iter().enumerate() {
        let (start, end) = pair_ranges[p_idx];
        let mut any_match = false;
        for c_idx in start..end {
            if !pair_passed[c_idx] {
                continue;
            }
            any_match = true;
            let r_idx = cand_pairs[c_idx].1;
            table.mark_matched(r_idx);
            if matches!(
                kind,
                JoinKind::Inner | JoinKind::Left | JoinKind::Right | JoinKind::Full
            ) {
                out_rows.push(core::mem::take(&mut cand_pairs[c_idx].2));
            }
        }
        if any_match {
            hits += 1;
            if matches!(kind, JoinKind::Semi) {
                out_rows.push(lrow.clone());
            }
        } else {
            misses += 1;
            match kind {
                JoinKind::Left | JoinKind::Full => {
                    let mut combined = lrow.clone();
                    combined.resize(combined.len() + table.right_width(), ScalarValue::Null);
                    out_rows.push(combined);
                }
                JoinKind::Anti => out_rows.push(lrow.clone()),
                _ => {}
            }
        }
    }
    Ok((hits, misses))
}

pub(super) fn schema_for_pipeline(pipe: &PipelineCode, stage_count: usize) -> Vec<DataType> {
    let mut schema = pipe.source.schema().to_vec();
    let mut next = Vec::with_capacity(schema.len());
    for st in pipe.stages.iter().take(stage_count) {
        next.clear();
        visit_stage_output(st, &schema, &mut |t| {
            next.push(t.into_owned());
            true
        });
        std::mem::swap(&mut schema, &mut next);
    }
    schema
}

/// Feed `visit` every column type `st` outputs given its input schema `prev`, in order, stopping
/// at the first `false`. The one walk that defines a stage's output schema for the driver:
/// building the pooled schemas and checking them both use it, and it allocates nothing. The
/// verifier derives the same schema and shares the Unnest pairing through `unnest_output_type`.
pub(super) fn visit_stage_output<'a>(
    st: &'a StageOp,
    prev: &'a [DataType],
    visit: &mut impl FnMut(Cow<'a, DataType>) -> bool,
) -> bool {
    match st {
        StageOp::Filter { .. } | StageOp::Limit { .. } => {
            prev.iter().all(|t| visit(Cow::Borrowed(t)))
        }
        StageOp::Project { exprs, .. } => {
            exprs.iter().all(|e| visit(Cow::Borrowed(&e.result_type)))
        }
        StageOp::LookupJoin {
            right_schema, kind, ..
        }
        | StageOp::HashJoinProbe {
            right_schema, kind, ..
        } => {
            let adds = matches!(
                kind,
                JoinKind::Inner | JoinKind::Left | JoinKind::Right | JoinKind::Full
            );
            prev.iter().all(|t| visit(Cow::Borrowed(t)))
                && (!adds || right_schema.iter().all(|t| visit(Cow::Borrowed(t))))
        }
        StageOp::Unnest { col_idx, mode, .. } => prev.iter().enumerate().all(|(i, t)| {
            visit(if i == *col_idx as usize {
                unnest_col_type(*mode, t)
            } else {
                Cow::Borrowed(t)
            })
        }),
        StageOp::HostStep { output_cols, .. } => {
            prev.iter().all(|t| visit(Cow::Borrowed(t)))
                && output_cols.iter().all(|t| visit(Cow::Borrowed(t)))
        }
    }
}

/// The exploded column's type for a verified program; an invalid pairing keeps the input type.
pub(super) fn unnest_col_type(mode: UnnestMode, ty: &DataType) -> Cow<'_, DataType> {
    unnest_output_type(mode, ty).unwrap_or(Cow::Borrowed(ty))
}

/// Fill the three metadata columns at `base_col` (document id, deleted flag, version) with one
/// value per entry. The id column holds views of the entries' bytes, never a copy.
///
/// Contract P (layout/program.rs): the views point into the page lent to this `resume`; every
/// holder that outlives it copies first.
pub(super) fn fill_meta_cols(
    chunk: &mut DataChunk,
    base_col: usize,
    entries: &[RowEntry<'_>],
) -> Result<()> {
    let bad_type =
        || SagaxError::Execution("a metadata column does not have its expected type".to_owned());
    let Some([ids, deleted, versions]) = chunk.columns.get_mut(base_col..base_col + 3) else {
        return Err(bad_type());
    };
    ids.clear();
    deleted.clear();
    versions.clear();
    let (ColumnData::Bytes(id_views), ColumnData::Bool(flags), ColumnData::Int64(vers)) =
        (&mut ids.data, &mut deleted.data, &mut versions.data)
    else {
        return Err(bad_type());
    };
    id_views.reserve(entries.len());
    flags.reserve(entries.len());
    for entry in entries {
        let id = entry.doc_id.unwrap_or(&[]);
        if u32::try_from(id.len()).is_err() {
            return Err(SagaxError::Layout(
                "a document id is longer than 4 GiB".to_owned(),
            ));
        }
        // SAFETY: contract P (layout/program.rs): the bytes are the page lent to this resume; every holder
        // that outlives it copies.
        id_views.push(unsafe { StringView::from_borrowed(id) });
        flags.push(u8::from(entry.deleted));
    }
    // SAFETY: `clear` above made the buffer owned; no lent buffer is written per value.
    let owned = unsafe { vers.vec_mut() };
    owned.reserve(entries.len());
    owned.extend(entries.iter().map(|e| e.version as i64));
    for col in [ids, deleted, versions] {
        col.validity.resize(entries.len(), true);
    }
    Ok(())
}

/// Refill `chunk` with owned `rows`, reusing its columns when `schema` is unchanged.
pub(super) fn fill_chunk_from_rows(
    chunk: &mut DataChunk,
    rows: &[Vec<ScalarValue>],
    schema: &[DataType],
) -> Result<()> {
    chunk.reset_for_schema(schema, rows.len().max(1));
    for row in rows {
        for (col, val) in chunk.columns.iter_mut().zip(row.iter()) {
            col.push_scalar(val, &mut chunk.arena)?;
        }
    }
    chunk.row_count = rows.len();
    chunk.selection.reset_flat(rows.len());
    Ok(())
}

/// Refill the scratch `chunk` with `rows`, keeping its columns when `schema` is unchanged. String
/// bytes go to `arena`, the run's lent arena, so they are pooled and charged; the chunk's own
/// arena stays untouched and `arena` must outlive every read of the chunk.
fn fill_chunk_from_rows_in(
    chunk: &mut DataChunk,
    rows: &[Vec<ScalarValue>],
    schema: &[DataType],
    arena: &mut ChunkArena,
) -> Result<()> {
    chunk.reset_for_schema(schema, rows.len().max(1));
    for row in rows {
        for (col, val) in chunk.columns.iter_mut().zip(row.iter()) {
            col.push_scalar(val, arena)?;
        }
    }
    chunk.row_count = rows.len();
    chunk.selection.reset_flat(rows.len());
    Ok(())
}

/// The selected rows of `chunk` as owned values: the holder that outlives a page (pending rows,
/// kept rows, blocking sinks, index keys) takes its rows through here, so no view of a lent page
/// is kept (contract P, layout/program.rs).
pub(super) fn chunk_to_rows(chunk: &DataChunk) -> Vec<Vec<ScalarValue>> {
    chunk_to_rows_range(chunk, 0)
}

pub(super) fn chunk_to_rows_range(chunk: &DataChunk, start_pos: usize) -> Vec<Vec<ScalarValue>> {
    let len = chunk.selection.len();
    let mut rows = Vec::with_capacity(len.saturating_sub(start_pos));
    for pos in start_pos..len {
        let phys = chunk.selection.get(pos) as usize;
        let row: Vec<ScalarValue> = chunk
            .columns
            .iter()
            .map(|c| unsafe { c.get_scalar(phys) })
            .collect();
        rows.push(row);
    }
    rows
}

pub(super) fn collect_leaves(j: &sagax_core::JsonValue, out: &mut Vec<sagax_core::JsonValue>) {
    use sagax_core::JsonValue;
    match j {
        JsonValue::Array(items) => {
            for item in items {
                collect_leaves(item, out);
            }
        }
        JsonValue::Object(entries) => {
            for (_, v) in entries {
                collect_leaves(v, out);
            }
        }
        leaf => out.push(leaf.clone()),
    }
}

fn fill_agg_inputs(
    acols: &[(Option<ColRef<'_>>, Option<ColRef<'_>>)],
    phys: usize,
    out: &mut Vec<Option<ScalarValue>>,
) {
    out.clear();
    for (expr_c, filt_c) in acols {
        let pass = filt_c
            .as_ref()
            .is_none_or(|fc| matches!(unsafe { fc.get_scalar(phys) }, ScalarValue::Bool(true)));
        if !pass {
            out.push(None);
        } else if let Some(ec) = expr_c {
            out.push(Some(unsafe { ec.get_scalar(phys) }));
        } else {
            out.push(Some(ScalarValue::Int64(1)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bytecode::RegId;
    use crate::handle::Shared;
    use crate::interpreter::ParamCache;
    use sagax_core::{CostClass, FuncId, FuncMeta, StandardDialect, UnlimitedLedger};
    use std::sync::Arc;

    const LONG: u32 = 1;
    const TRUTH: u32 = 2;

    /// `StandardDialect` plus a function that returns a string longer than the inline view and
    /// one that accepts it.
    struct LongStrings(StandardDialect, Vec<FuncMeta>);

    impl Dialect for LongStrings {
        fn digest(&self) -> sagax_core::Digest32 {
            sagax_core::Digest32([9; 32])
        }
        fn function_meta(&self, id: sagax_core::FuncId) -> Option<&FuncMeta> {
            self.1.iter().find(|m| m.id == id)
        }
        fn eval_scalar(
            &self,
            id: sagax_core::FuncId,
            _args: &[ScalarValue],
        ) -> Result<ScalarValue> {
            Ok(match id.0 {
                LONG => ScalarValue::String("x".repeat(4096)),
                _ => ScalarValue::Bool(true),
            })
        }
        fn equals(&self, a: &ScalarValue, b: &ScalarValue, coerce: bool) -> Option<bool> {
            self.0.equals(a, b, coerce)
        }
    }

    fn meta(id: u32, ret: DataType) -> FuncMeta {
        FuncMeta {
            id: FuncId(id),
            name: format!("f{id}"),
            arg_types: vec![DataType::Int64],
            return_type: ret,
            cost: CostClass::Cheap,
            fallible: false,
            strict_null: false,
        }
    }

    /// The probe scratch arena does not grow with the number of probe chunks.
    #[test]
    fn join_probe_arena_does_not_grow_with_chunks() -> Result<()> {
        let dialect = LongStrings(
            StandardDialect::new(),
            vec![meta(LONG, DataType::String), meta(TRUTH, DataType::Bool)],
        );
        let ledger: Arc<dyn sagax_core::Ledger> = Arc::new(UnlimitedLedger::default());
        let mut table = HashJoinTable::new(Shared::owned(ledger), 1);
        for k in 0..4 {
            table.push_build_row(vec![ScalarValue::Int64(k)], vec![ScalarValue::Int64(k)])?;
        }
        table.seal()?;
        let on = ExprCode {
            num_regs: 3,
            reg_types: vec![DataType::Int64, DataType::String, DataType::Bool],
            insts: vec![
                RegInst::LoadCol {
                    dst: RegId(0),
                    col: 0,
                },
                RegInst::CallDialect {
                    dst: RegId(1),
                    func: FuncId(LONG),
                    args: vec![RegId(0)],
                    ret_type: DataType::String,
                    fallible: false,
                },
                RegInst::CallDialect {
                    dst: RegId(2),
                    func: FuncId(TRUTH),
                    args: vec![RegId(1)],
                    ret_type: DataType::Bool,
                    fallible: false,
                },
            ],
            result_reg: RegId(2),
            result_type: DataType::Bool,
            cost: CostClass::Cheap,
            fallible: false,
        };
        let probe: Vec<_> = (0..64)
            .map(|i| {
                (
                    vec![ScalarValue::Int64(i % 4)],
                    vec![ScalarValue::Int64(i % 4)],
                )
            })
            .collect();
        let schema = [DataType::Int64];
        let simd = SimdTable::scalar();
        let mut tables = PreparedParamTables::default();
        let mut cache = ParamCache::default();
        cache.reset(0);
        let mut js = JoinScratch::default();
        let mut arena = ChunkArena::default();
        let mut caps = Vec::new();
        for _ in 0..40 {
            eval_hash_join_over_table(
                &mut table,
                &probe,
                Some(&on),
                JoinKind::Inner,
                &schema,
                &schema,
                cache.args(&[]),
                &dialect,
                &simd,
                &mut tables,
                &mut js,
                &mut arena,
            )?;
            caps.push(arena.capacity_bytes());
        }
        assert!(caps[0] > 0, "the ON filter must allocate in the arena");
        assert!(
            caps.iter().all(|c| *c == caps[0]),
            "arena capacity grew across chunks: {caps:?}"
        );
        Ok(())
    }
}
