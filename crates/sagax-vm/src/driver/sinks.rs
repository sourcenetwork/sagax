//! Blocking sink ingestion, vectorized hash-join probe helper, and chunk/row conversion.

use core::ops::Deref;

use sagax_core::{DataType, Dialect, NullOrder, Result, SagaxError, ScalarValue, SortDir};
use sagax_data::vector::ColumnData;
use sagax_data::{ChunkArena, ColumnVector, DataChunk, SelectionVector, SortKeyEncoder};
use sagax_plan::{JoinKind, UnnestMode};
use sagax_simd::SimdTable;

use super::{BlockingSinkState, PipelineDriver};
use crate::blocking::{
    ExternalHashGroupBy, HashJoinTable, HashableKey, encode_composite_sort_key,
    encode_prefixed_sort_key,
};
use crate::bytecode::{ExprCode, PipelineCode, PipelineSink, RegInst, StageOp};
use crate::interpreter::eval_expr_chunk_in_arena;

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
    params: &[ScalarValue],
    dialect: &dyn Dialect,
    simd: &SimdTable,
    arena: &mut ChunkArena,
) -> Result<ColRef<'a>> {
    if let [RegInst::LoadCol { dst, col }] = expr.insts.as_slice()
        && *dst == expr.result_reg
    {
        return Ok(ColRef::Borrowed(&chunk.columns[*col as usize]));
    }
    Ok(ColRef::Owned(eval_expr_chunk_in_arena(
        expr, chunk, params, dialect, simd, arena, false,
    )?))
}

impl PipelineDriver {
    pub(super) fn feed_blocking_sink_inner(
        &mut self,
        chunk: &DataChunk,
        pipe_sink: PipelineSink,
    ) -> Result<()> {
        match pipe_sink {
            PipelineSink::Emit { .. } => Ok(()),
            PipelineSink::Sort { buf_id, keys, .. } => {
                let mut eval_arena = ChunkArena::default();
                let mut key_cols = Vec::with_capacity(keys.len());
                for k in &keys {
                    key_cols.push(borrow_or_eval_col(
                        &k.expr,
                        chunk,
                        &self.scratch.params,
                        &*self.dialect,
                        &self.simd,
                        &mut eval_arena,
                    )?);
                }
                let rows = chunk_to_rows(chunk);
                let Some(BlockingSinkState::Sort(sorter, specs, prefix_sorted_len)) =
                    &mut self.active_sink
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
                    self.scratch.buffers[buf_id as usize].extend(ready);
                }
                Ok(())
            }
            PipelineSink::TopK { keys, .. } => {
                let mut eval_arena = ChunkArena::default();
                let mut key_cols = Vec::with_capacity(keys.len());
                for k in &keys {
                    key_cols.push(borrow_or_eval_col(
                        &k.expr,
                        chunk,
                        &self.scratch.params,
                        &*self.dialect,
                        &self.simd,
                        &mut eval_arena,
                    )?);
                }
                let Some(BlockingSinkState::TopK(topk, specs)) = &mut self.active_sink else {
                    return Err(SagaxError::Execution("missing TopK state".to_owned()));
                };
                let key_buf = &mut self.scratch.sort_key_buf;
                let tie_buf = &mut self.scratch.sort_tie_buf;
                let kvals = &mut self.scratch.sort_kvals;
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
                                _ => unreachable!(),
                            }
                        }
                    } else {
                        kvals.clear();
                        for kv in &key_cols {
                            kvals.push(unsafe { kv.get_scalar(phys) });
                        }
                        encode_prefixed_sort_key(kvals, specs, 24, key_buf, tie_buf);
                    }
                    if !topk.would_accept(key_buf, tie_buf) {
                        continue;
                    }
                    let row: Vec<ScalarValue> = chunk
                        .columns
                        .iter()
                        .map(|c| unsafe { c.get_scalar(phys) })
                        .collect();
                    topk.push_full(key_buf.clone(), tie_buf.clone(), row)?;
                }
                Ok(())
            }
            PipelineSink::Aggregate {
                group_by,
                aggs,
                keep_group_members,
                ..
            } => {
                let mut eval_arena = ChunkArena::default();
                let mut gcols = Vec::with_capacity(group_by.len());
                for g in &group_by {
                    gcols.push(borrow_or_eval_col(
                        g,
                        chunk,
                        &self.scratch.params,
                        &*self.dialect,
                        &self.simd,
                        &mut eval_arena,
                    )?);
                }
                let mut acols = Vec::with_capacity(aggs.len());
                for agg in &aggs {
                    let expr_col = agg
                        .expr
                        .as_ref()
                        .map(|e| {
                            borrow_or_eval_col(
                                e,
                                chunk,
                                &self.scratch.params,
                                &*self.dialect,
                                &self.simd,
                                &mut eval_arena,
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
                                &self.scratch.params,
                                &*self.dialect,
                                &self.simd,
                                &mut eval_arena,
                            )
                        })
                        .transpose()?;
                    acols.push((expr_col, filt_col));
                }
                let Some(BlockingSinkState::Aggregate(agg_state)) = &mut self.active_sink else {
                    return Err(SagaxError::Execution("missing Aggregate state".to_owned()));
                };

                if gcols.is_empty() && !keep_group_members {
                    let borrowed: Vec<(Option<&ColumnVector>, Option<&ColumnVector>)> = acols
                        .iter()
                        .map(|(e, f)| (e.as_deref(), f.as_deref()))
                        .collect();
                    return agg_state.push_ungrouped_chunk(chunk, &borrowed, &*self.dialect);
                }

                let agg_inputs = &mut self.scratch.agg_inputs;
                if gcols.len() == 1 && !keep_group_members {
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
                            agg_state.push_str_key_fast(key, agg_inputs, &*self.dialect)?;
                        }
                        return Ok(());
                    }
                    if let ColumnData::Int64(vals) | ColumnData::Timestamp(vals) = &gcol.data {
                        let is_ts = matches!(&gcol.data, ColumnData::Timestamp(_));
                        let pre_hashes = &mut self.scratch.pre_hashes;
                        let used_native_hash = !is_ts
                            && chunk.selection.is_flat()
                            && gcol.validity.is_all_valid()
                            && ExternalHashGroupBy::hash_i64_batch(
                                &vals[..chunk.row_count],
                                &self.scratch.state.native,
                                pre_hashes,
                            );
                        for pos in 0..chunk.selection.len() {
                            let phys = chunk.selection.get(pos) as usize;
                            fill_agg_inputs(&acols, phys, agg_inputs);
                            let (key, ph) = if gcol.validity.is_valid(phys) {
                                (Some(vals[phys]), used_native_hash.then(|| pre_hashes[phys]))
                            } else {
                                (None, None)
                            };
                            agg_state.push_i64_key_fast(
                                key,
                                is_ts,
                                ph,
                                agg_inputs,
                                &*self.dialect,
                            )?;
                        }
                        return Ok(());
                    }
                }

                let full_rows = if keep_group_members {
                    Some(chunk_to_rows(chunk))
                } else {
                    None
                };

                // Optional NativeHooks::key_hash fast path for single `Int64`/`Timestamp` group key.
                let pre_hashes = &mut self.scratch.pre_hashes;
                let mut used_native_hash = false;
                if gcols.len() == 1
                    && chunk.selection.is_flat()
                    && gcols[0].validity.is_all_valid()
                    && let ColumnData::Int64(vals) | ColumnData::Timestamp(vals) = &gcols[0].data
                {
                    used_native_hash = ExternalHashGroupBy::hash_i64_batch(
                        &vals[..chunk.row_count],
                        &self.scratch.state.native,
                        pre_hashes,
                    );
                }

                for pos in 0..chunk.selection.len() {
                    let phys = chunk.selection.get(pos) as usize;
                    let key: Vec<ScalarValue> = gcols
                        .iter()
                        .map(|gc| unsafe { gc.get_scalar(phys) })
                        .collect();
                    fill_agg_inputs(&acols, phys, agg_inputs);
                    let fr = full_rows.as_ref().map(|r| r[pos].clone());
                    if used_native_hash {
                        agg_state.push_with_hash(
                            HashableKey(key),
                            pre_hashes[phys],
                            agg_inputs,
                            fr,
                            &*self.dialect,
                        )?;
                    } else {
                        agg_state.push(key, agg_inputs, fr, &*self.dialect)?;
                    }
                }
                Ok(())
            }
            PipelineSink::HashJoinBuild { right_keys, .. } => {
                let mut eval_arena = ChunkArena::default();
                let mut kcols = Vec::with_capacity(right_keys.len());
                for rk in &right_keys {
                    kcols.push(eval_expr_chunk_in_arena(
                        rk,
                        chunk,
                        &self.scratch.params,
                        &*self.dialect,
                        &self.simd,
                        &mut eval_arena,
                        false,
                    )?);
                }
                let rows = chunk_to_rows(chunk);
                let Some(BlockingSinkState::HashBuild(tbl)) = &mut self.active_sink else {
                    return Err(SagaxError::Execution("missing HashBuild state".to_owned()));
                };
                let mut pre_hashes = Vec::new();
                let mut used_native_hash = false;
                if kcols.len() == 1
                    && chunk.selection.is_flat()
                    && kcols[0].validity.is_all_valid()
                    && let ColumnData::Int64(vals) | ColumnData::Timestamp(vals) = &kcols[0].data
                {
                    used_native_hash = HashJoinTable::hash_i64_batch(
                        &vals[..chunk.row_count],
                        &self.scratch.state.native,
                        &mut pre_hashes,
                    );
                }
                for (pos, row) in rows.into_iter().enumerate() {
                    let phys = chunk.selection.get(pos) as usize;
                    let key: Vec<ScalarValue> = kcols
                        .iter()
                        .map(|kc| unsafe { kc.get_scalar(phys) })
                        .collect();
                    if used_native_hash && !key.iter().any(ScalarValue::is_null) {
                        tbl.push_build_row_with_hash(key, pre_hashes[phys], row)?;
                    } else {
                        tbl.push_build_row(key, row)?;
                    }
                }
                Ok(())
            }
            PipelineSink::NestJoinChild {
                child_key,
                child_sort,
                ..
            } => {
                let mut eval_arena = ChunkArena::default();
                let kcol = eval_expr_chunk_in_arena(
                    &child_key,
                    chunk,
                    &self.scratch.params,
                    &*self.dialect,
                    &self.simd,
                    &mut eval_arena,
                    false,
                )?;
                let mut scols = Vec::with_capacity(child_sort.len());
                for sk in &child_sort {
                    scols.push((
                        eval_expr_chunk_in_arena(
                            &sk.expr,
                            chunk,
                            &self.scratch.params,
                            &*self.dialect,
                            &self.simd,
                            &mut eval_arena,
                            false,
                        )?,
                        sk.dir,
                        sk.nulls,
                    ));
                }
                let specs: Vec<(SortDir, NullOrder)> =
                    child_sort.iter().map(|s| (s.dir, s.nulls)).collect();
                let rows = chunk_to_rows(chunk);
                let Some(BlockingSinkState::NestChild(state, _, _, _)) = &mut self.active_sink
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
                let mut eval_arena = ChunkArena::default();
                let pcol = eval_expr_chunk_in_arena(
                    &parent_key,
                    chunk,
                    &self.scratch.params,
                    &*self.dialect,
                    &self.simd,
                    &mut eval_arena,
                    false,
                )?;
                let rows = chunk_to_rows(chunk);
                let state = self.nest_states[nest_id as usize].as_ref().ok_or_else(|| {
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
                    self.scratch.buffers[buf_id as usize].push(prow);
                }
                Ok(())
            }
            PipelineSink::Distinct { .. } => {
                let rows = chunk_to_rows(chunk);
                let Some(BlockingSinkState::Distinct(dist)) = &mut self.active_sink else {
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
                let Some(st) = &mut self.set_states[set_id as usize] else {
                    return Err(SagaxError::Execution("missing SetOpState".to_owned()));
                };
                for row in rows {
                    st.push(is_left, row)?;
                }
                Ok(())
            }
            PipelineSink::RankFusionSide { rf_id, is_left, .. } => {
                let rows = chunk_to_rows(chunk);
                let Some(rf) = &mut self.rf_states[rf_id as usize] else {
                    return Err(SagaxError::Execution("missing RankFusionState".to_owned()));
                };
                for row in rows {
                    rf.push(is_left, row)?;
                }
                Ok(())
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_hash_join_over_table(
    table: &mut HashJoinTable,
    probe_rows: &[(Vec<ScalarValue>, Vec<ScalarValue>)],
    on_filter: Option<&ExprCode>,
    kind: JoinKind,
    left_schema: &[DataType],
    right_schema: &[DataType],
    params: &[ScalarValue],
    dialect: &dyn Dialect,
    simd: &SimdTable,
) -> Result<(Vec<Vec<ScalarValue>>, usize, usize)> {
    let mut cand_pairs: Vec<(usize, usize, Vec<ScalarValue>)> = Vec::new();
    let mut pair_ranges: Vec<(usize, usize)> = Vec::with_capacity(probe_rows.len());
    for (p_idx, (key, lrow)) in probe_rows.iter().enumerate() {
        let start = cand_pairs.len();
        for (r_idx, rrow) in table.probe_indices(key) {
            let mut combined = lrow.clone();
            combined.extend(rrow.iter().cloned());
            cand_pairs.push((p_idx, r_idx, combined));
        }
        pair_ranges.push((start, cand_pairs.len()));
    }

    let mut pair_passed = vec![true; cand_pairs.len()];
    if let Some(on) = on_filter
        && !cand_pairs.is_empty()
    {
        let mut comb_schema = left_schema.to_vec();
        comb_schema.extend(right_schema.iter().cloned());
        let all_comb: Vec<Vec<ScalarValue>> =
            cand_pairs.iter().map(|(_, _, c)| c.clone()).collect();
        let tmp_chunk = rows_to_chunk(&all_comb, &comb_schema)?;
        let mut eval_arena = ChunkArena::default();
        let fv = eval_expr_chunk_in_arena(
            on,
            &tmp_chunk,
            params,
            dialect,
            simd,
            &mut eval_arena,
            false,
        )?;
        for (i, slot) in pair_passed.iter_mut().enumerate() {
            *slot = matches!(unsafe { fv.get_scalar(i) }, ScalarValue::Bool(true));
        }
    }

    let mut out_rows = Vec::new();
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
    Ok((out_rows, hits, misses))
}

pub(super) fn schema_for_pipeline(pipe: &PipelineCode, stage_count: usize) -> Vec<DataType> {
    let mut schema = pipe.source.schema().to_vec();
    for st in pipe.stages.iter().take(stage_count) {
        match st {
            StageOp::Filter { .. } | StageOp::Limit { .. } => {}
            StageOp::Project { exprs, .. } => {
                schema = exprs.iter().map(|e| e.result_type.clone()).collect();
            }
            StageOp::LookupJoin {
                right_schema, kind, ..
            }
            | StageOp::HashJoinProbe {
                right_schema, kind, ..
            } => {
                if matches!(
                    kind,
                    JoinKind::Inner | JoinKind::Left | JoinKind::Right | JoinKind::Full
                ) {
                    schema.extend(right_schema.iter().cloned());
                }
            }
            StageOp::Unnest { col_idx, mode, .. } => {
                schema[*col_idx as usize] = unnest_col_type(*mode, &schema[*col_idx as usize]);
            }
            StageOp::HostStep { output_cols, .. } => {
                schema.extend(output_cols.iter().cloned());
            }
        }
    }
    schema
}

pub(super) fn unnest_col_type(mode: UnnestMode, ty: &DataType) -> DataType {
    match (mode, ty) {
        (UnnestMode::List, DataType::List(inner)) => (**inner).clone(),
        (UnnestMode::JsonLeaves, DataType::Json) => DataType::Json,
        (UnnestMode::Tokens, DataType::String | DataType::Json) => DataType::String,
        (UnnestMode::Tokens, DataType::List(inner)) if **inner == DataType::String => {
            DataType::String
        }
        (_, other) => other.clone(),
    }
}

pub(super) fn fill_meta_cols(
    chunk: &mut DataChunk,
    base_col: usize,
    entries: &[sagax_data::RowEntry<'_>],
) -> Result<()> {
    chunk.columns[base_col].clear();
    chunk.columns[base_col + 1].clear();
    chunk.columns[base_col + 2].clear();
    for entry in entries {
        let doc_id = entry.doc_id.unwrap_or(&[]);
        chunk.columns[base_col]
            .push_scalar(&ScalarValue::Bytes(doc_id.to_vec()), &mut chunk.arena)?;
        chunk.columns[base_col + 1]
            .push_scalar(&ScalarValue::Bool(entry.deleted), &mut chunk.arena)?;
        chunk.columns[base_col + 2]
            .push_scalar(&ScalarValue::Int64(entry.version as i64), &mut chunk.arena)?;
    }
    Ok(())
}

pub(super) fn rows_to_chunk(rows: &[Vec<ScalarValue>], schema: &[DataType]) -> Result<DataChunk> {
    let mut chunk = DataChunk::with_schema(schema, rows.len().max(1));
    for row in rows {
        for (col, val) in chunk.columns.iter_mut().zip(row.iter()) {
            col.push_scalar(val, &mut chunk.arena)?;
        }
    }
    chunk.row_count = rows.len();
    chunk.selection = SelectionVector::new_flat(rows.len());
    Ok(chunk)
}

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
