//! Blocking sink ingestion and chunk/row conversion.

use core::ops::Deref;
use std::borrow::Cow;

use sagax_core::{DataType, Dialect, NullOrder, Result, SagaxError, ScalarValue, SortDir};
use sagax_data::vector::ColumnData;
use sagax_data::{ChunkArena, ColumnVector, DataChunk, RowEntry, SortKeyEncoder, StringView};
use sagax_plan::{JoinKind, UnnestMode};
use sagax_simd::SimdTable;

use super::{BlockingSinkState, DriverCore, topk_rank};
use crate::blocking::{HashableKey, encode_composite_sort_key, encode_prefixed_sort_key};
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

/// The input column an expression reads and returns as it is, when it does nothing else.
pub(super) fn plain_column(expr: &ExprCode) -> Option<usize> {
    match expr.insts.as_slice() {
        [RegInst::LoadCol { dst, col }] if *dst == expr.result_reg => Some(usize::from(*col)),
        _ => None,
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
    if let Some(col) = plain_column(expr) {
        return Ok(ColRef::Borrowed(&chunk.columns[col]));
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
        chunk: &mut DataChunk,
        pipe_sink: &PipelineSink,
    ) -> Result<()> {
        // An aggregate on the group table lends the arena itself.
        if matches!(pipe_sink, PipelineSink::Aggregate { .. })
            && matches!(self.scratch.active_sink, Some(BlockingSinkState::Group(_)))
        {
            return self.feed_group_sink(chunk, pipe_sink);
        }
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

                let agg_inputs = &mut self.scratch.agg_inputs;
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
            // The build side takes pages from the ledger, which the lent arena of this call
            // forbids, so `feed_slot_to_blocking_sink` hands its chunks to `feed_join_build`.
            PipelineSink::HashJoinBuild { .. } => Err(SagaxError::Execution(
                "a join build chunk reached the generic sink feed".to_owned(),
            )),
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
        StageOp::AccessGate { .. } => prev.iter().all(|t| visit(Cow::Borrowed(t))),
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
    if rows.len() > u16::MAX as usize {
        return Err(SagaxError::Execution(format!(
            "chunk fan-out produced {} rows, exceeding single-chunk limit {}",
            rows.len(),
            u16::MAX
        )));
    }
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
