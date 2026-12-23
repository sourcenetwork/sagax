//! Executable row-at-a-time reference evaluator.
//!
//! Serves as the ground-truth mathematical oracle for differential testing against
//! both the vectorized interpreter and the Cranelift native tier.

mod expr;
use self::expr::*;
pub use self::expr::{
    cast_value, eval_agg_values, eval_binary_non_null, eval_distance, like_match,
};

use core::cmp::Ordering;

use rapidhash::RapidHashMap;
use sagax_core::{
    CollectionId, Dialect, FieldId, HostStepId, IndexId, ParamValue, Result, SagaxError,
    ScalarValue, SourceId, sort_cmp_column_scalar,
};

use crate::ir::{Expr, JoinKind, PlanNode, PlanSpec, SetOpKind, SinkMode, SortKeySpec, UnnestMode};

/// Row-oriented host callback interface used exclusively by [`ReferenceEvaluator`].
pub trait ReferenceHost {
    /// Return all rows of `collection` projected to `projection` (with optional `_doc_id, _deleted, _version`).
    fn scan_collection(
        &self,
        collection: CollectionId,
        projection: &[FieldId],
        reverse: bool,
        include_meta: bool,
    ) -> Result<Vec<Vec<ScalarValue>>>;

    /// Scan `index` over `key_fields`.
    fn scan_index(
        &self,
        collection: CollectionId,
        index: IndexId,
        key_fields: &[FieldId],
        reverse: bool,
        bounds: Option<(&ScalarValue, &ScalarValue)>,
        fetch_docs: bool,
    ) -> Result<Vec<Vec<ScalarValue>>>;

    /// Lookup documents by key(s).
    fn lookup_keys(
        &self,
        collection: CollectionId,
        keys: &[ScalarValue],
        projection: &[FieldId],
    ) -> Result<Vec<(ScalarValue, Vec<ScalarValue>)>>;

    /// Return rows from a host source.
    fn host_source(&self, source_id: SourceId) -> Result<Vec<Vec<ScalarValue>>>;

    /// Apply a host step to a batch of input rows, returning appended output columns per row.
    fn host_step(
        &self,
        step_id: HostStepId,
        rows: &[Vec<ScalarValue>],
    ) -> Result<Vec<Vec<ScalarValue>>>;

    /// Access decision for a single row identifier in [`PlanNode::AccessGate`].
    /// Fails closed by default (matching the VM's `AccessGateMode::Filter`).
    fn access_allow(&self, _row_id: i64) -> Result<bool> {
        Ok(false)
    }
}

/// Simple, unoptimized row-at-a-time evaluator acting as the executable specification.
pub struct ReferenceEvaluator<'a> {
    dialect: &'a dyn Dialect,
    host: &'a dyn ReferenceHost,
}

impl<'a> ReferenceEvaluator<'a> {
    /// Construct a [`ReferenceEvaluator`] backed by `dialect` and `host`.
    pub fn new(dialect: &'a dyn Dialect, host: &'a dyn ReferenceHost) -> Self {
        Self { dialect, host }
    }

    /// Execute `plan` with `params` and optional `kept_rows` (for `PlanNode::KeptInput`), returning all output rows.
    pub fn eval(
        &self,
        plan: &PlanSpec,
        params: &[ParamValue<'_>],
        kept_rows: Option<&[Vec<ScalarValue>]>,
    ) -> Result<Vec<Vec<ScalarValue>>> {
        if params.len() != plan.param_types.len() {
            return Err(SagaxError::ParamMismatch {
                slot: 0,
                reason: format!(
                    "expected {} parameters, got {}",
                    plan.param_types.len(),
                    params.len()
                ),
            });
        }
        let mut owned_params = Vec::with_capacity(params.len());
        for (idx, (p, expected)) in params.iter().zip(plan.param_types.iter()).enumerate() {
            if !p.matches_type(expected) {
                return Err(SagaxError::ParamMismatch {
                    slot: idx as u16,
                    reason: format!("expected type {expected:?}"),
                });
            }
            owned_params.push(p.to_owned());
        }
        self.eval_node(&plan.root, &owned_params, kept_rows)
    }

    fn eval_node(
        &self,
        node: &PlanNode,
        params: &[ScalarValue],
        kept_rows: Option<&[Vec<ScalarValue>]>,
    ) -> Result<Vec<Vec<ScalarValue>>> {
        match node {
            PlanNode::Scan {
                collection,
                projection,
                reverse,
                include_meta,
            } => self
                .host
                .scan_collection(*collection, projection, *reverse, *include_meta),
            PlanNode::IndexScan {
                collection,
                index,
                key_fields,
                reverse,
                bound_params,
                fetch_docs,
            } => {
                let bounds =
                    bound_params.map(|(lo, hi)| (&params[lo as usize], &params[hi as usize]));
                self.host.scan_index(
                    *collection,
                    *index,
                    key_fields,
                    *reverse,
                    bounds,
                    *fetch_docs,
                )
            }
            PlanNode::KeyLookup {
                collection,
                key_param,
                projection,
            } => {
                let keys = match &params[*key_param as usize] {
                    ScalarValue::List(items) => items.clone(),
                    single => vec![single.clone()],
                };
                let pairs = self.host.lookup_keys(*collection, &keys, projection)?;
                Ok(pairs.into_iter().map(|(_, row)| row).collect())
            }
            PlanNode::HostSource { source_id, .. } => self.host.host_source(*source_id),
            PlanNode::KeptInput { .. } => Ok(kept_rows.unwrap_or(&[]).to_vec()),
            PlanNode::Filter { input, predicates } => {
                let rows = self.eval_node(input, params, kept_rows)?;
                let mut out = Vec::new();
                for row in rows {
                    let mut keep = true;
                    for pred in predicates {
                        match self.eval_expr(pred, &row, params)? {
                            ScalarValue::Bool(true) => {}
                            ScalarValue::Bool(false) | ScalarValue::Null => {
                                keep = false;
                                break;
                            }
                            other => {
                                return Err(SagaxError::Execution(format!(
                                    "filter predicate returned non-bool {other:?}"
                                )));
                            }
                        }
                    }
                    if keep {
                        out.push(row);
                    }
                }
                Ok(out)
            }
            PlanNode::Project { input, exprs } => {
                let rows = self.eval_node(input, params, kept_rows)?;
                let mut out = Vec::with_capacity(rows.len());
                for row in &rows {
                    let mut proj = Vec::with_capacity(exprs.len());
                    for e in exprs {
                        proj.push(self.eval_expr(e, row, params)?);
                    }
                    out.push(proj);
                }
                Ok(out)
            }
            PlanNode::Limit {
                input,
                limit_param,
                offset_param,
            } => {
                let rows = self.eval_node(input, params, kept_rows)?;
                let limit = expect_i64(&params[*limit_param as usize])?;
                let offset = expect_i64(&params[*offset_param as usize])?.max(0) as usize;
                let iter = rows.into_iter().skip(offset);
                if limit < 0 {
                    Ok(iter.collect())
                } else {
                    Ok(iter.take(limit as usize).collect())
                }
            }
            PlanNode::Sort { input, keys, .. } => {
                let rows = self.eval_node(input, params, kept_rows)?;
                self.sort_rows(rows, keys, params)
            }
            PlanNode::TopK {
                input,
                keys,
                limit_param,
                offset_param,
            } => {
                let rows = self.eval_node(input, params, kept_rows)?;
                let sorted = self.sort_rows(rows, keys, params)?;
                let limit = expect_i64(&params[*limit_param as usize])?;
                let offset = expect_i64(&params[*offset_param as usize])?.max(0) as usize;
                let iter = sorted.into_iter().skip(offset);
                if limit < 0 {
                    Ok(iter.collect())
                } else {
                    Ok(iter.take(limit as usize).collect())
                }
            }
            PlanNode::Aggregate {
                input,
                group_by,
                aggs,
                keep_group_members,
            } => {
                let rows = self.eval_node(input, params, kept_rows)?;
                self.eval_aggregate(rows, group_by, aggs, *keep_group_members, params)
            }
            PlanNode::LookupJoin {
                left,
                right_collection,
                left_key_col,
                right_projection,
                kind,
            } => {
                let left_rows = self.eval_node(left, params, kept_rows)?;
                let keys: Vec<ScalarValue> = left_rows
                    .iter()
                    .map(|r| r[*left_key_col as usize].clone())
                    .collect();
                let fetched = self
                    .host
                    .lookup_keys(*right_collection, &keys, right_projection)?;
                let mut map: RapidHashMap<KeyWrap, Vec<Vec<ScalarValue>>> = RapidHashMap::default();
                for (k, rrow) in fetched {
                    map.entry(KeyWrap(k)).or_default().push(rrow);
                }
                let mut out = Vec::new();
                for lrow in left_rows {
                    let lk = &lrow[*left_key_col as usize];
                    let matches = if lk.is_null() {
                        None
                    } else {
                        map.get(&KeyWrap(lk.clone()))
                    };
                    match (kind, matches) {
                        (JoinKind::Inner, Some(rrows)) => {
                            for rr in rrows {
                                let mut combined = lrow.clone();
                                combined.extend(rr.iter().cloned());
                                out.push(combined);
                            }
                        }
                        (JoinKind::Inner, None) => {}
                        (JoinKind::Left | JoinKind::Full, Some(rrows)) => {
                            for rr in rrows {
                                let mut combined = lrow.clone();
                                combined.extend(rr.iter().cloned());
                                out.push(combined);
                            }
                        }
                        (JoinKind::Left | JoinKind::Full, None) => {
                            let mut combined = lrow;
                            combined
                                .resize(combined.len() + right_projection.len(), ScalarValue::Null);
                            out.push(combined);
                        }
                        (JoinKind::Right, Some(rrows)) => {
                            for rr in rrows {
                                let mut combined = lrow.clone();
                                combined.extend(rr.iter().cloned());
                                out.push(combined);
                            }
                        }
                        (JoinKind::Right, None) => {}
                        (JoinKind::Semi, Some(_)) => out.push(lrow),
                        (JoinKind::Semi, None) => {}
                        (JoinKind::Anti, None) => out.push(lrow),
                        (JoinKind::Anti, Some(_)) => {}
                    }
                }
                Ok(out)
            }
            PlanNode::HashJoin {
                left,
                right,
                left_keys,
                right_keys,
                on_filter,
                kind,
            } => {
                let left_rows = self.eval_node(left, params, kept_rows)?;
                let right_rows = self.eval_node(right, params, kept_rows)?;
                let l_width = left_rows
                    .first()
                    .map(Vec::len)
                    .or_else(|| node_output_width(left))
                    .unwrap_or(0);
                let r_width = right_rows
                    .first()
                    .map(Vec::len)
                    .or_else(|| node_output_width(right))
                    .unwrap_or(0);

                // Track whether each right row (by index) matched at least once (for Right/Full joins).
                let right_count = right_rows.len();
                let mut right_matched = vec![false; right_count];
                let mut map: RapidHashMap<Vec<KeyWrap>, Vec<usize>> = RapidHashMap::default();
                for (r_idx, rr) in right_rows.iter().enumerate() {
                    let mut key = Vec::with_capacity(right_keys.len());
                    let mut has_null = false;
                    for rk in right_keys {
                        let v = self.eval_expr(rk, rr, params)?;
                        if v.is_null() {
                            has_null = true;
                        }
                        key.push(KeyWrap(v));
                    }
                    if !has_null {
                        map.entry(key).or_default().push(r_idx);
                    }
                }
                let mut out = Vec::new();
                for lr in left_rows {
                    let mut key = Vec::with_capacity(left_keys.len());
                    let mut has_null = false;
                    for lk in left_keys {
                        let v = self.eval_expr(lk, &lr, params)?;
                        if v.is_null() {
                            has_null = true;
                        }
                        key.push(KeyWrap(v));
                    }
                    let candidates = if has_null { None } else { map.get(&key) };
                    let mut matched = Vec::new();
                    if let Some(r_indices) = candidates {
                        for &r_idx in r_indices {
                            let rr = &right_rows[r_idx];
                            let mut combined = lr.clone();
                            combined.extend(rr.iter().cloned());
                            if let Some(on) = on_filter
                                && !matches!(
                                    self.eval_expr(on, &combined, params)?,
                                    ScalarValue::Bool(true)
                                )
                            {
                                continue;
                            }
                            right_matched[r_idx] = true;
                            matched.push(combined);
                        }
                    }
                    match kind {
                        JoinKind::Inner | JoinKind::Right => out.extend(matched),
                        JoinKind::Left | JoinKind::Full => {
                            if matched.is_empty() {
                                let mut combined = lr;
                                combined.resize(combined.len() + r_width, ScalarValue::Null);
                                out.push(combined);
                            } else {
                                out.extend(matched);
                            }
                        }
                        JoinKind::Semi => {
                            if !matched.is_empty() {
                                out.push(lr);
                            }
                        }
                        JoinKind::Anti => {
                            if matched.is_empty() {
                                out.push(lr);
                            }
                        }
                    }
                }
                if matches!(kind, JoinKind::Right | JoinKind::Full) {
                    for (r_idx, rr) in right_rows.into_iter().enumerate() {
                        if !right_matched[r_idx] {
                            let mut combined = vec![ScalarValue::Null; l_width];
                            combined.extend(rr);
                            out.push(combined);
                        }
                    }
                }
                Ok(out)
            }
            PlanNode::NestJoin {
                parent,
                child,
                parent_key,
                child_key,
                child_sort,
                child_limit_param,
                child_offset_param,
            } => {
                let parents = self.eval_node(parent, params, kept_rows)?;
                let children = self.eval_node(child, params, kept_rows)?;
                let mut map: RapidHashMap<KeyWrap, Vec<Vec<ScalarValue>>> = RapidHashMap::default();
                for c in children {
                    let k = self.eval_expr(child_key, &c, params)?;
                    if !k.is_null() {
                        map.entry(KeyWrap(k)).or_default().push(c);
                    }
                }
                let child_limit = child_limit_param
                    .map(|p| expect_i64(&params[p as usize]))
                    .transpose()?;
                let child_offset = child_offset_param
                    .map(|p| expect_i64(&params[p as usize]))
                    .transpose()?
                    .unwrap_or(0)
                    .max(0) as usize;
                let mut out = Vec::with_capacity(parents.len());
                for mut p in parents {
                    let pk = self.eval_expr(parent_key, &p, params)?;
                    let mut group = if pk.is_null() {
                        Vec::new()
                    } else {
                        map.get(&KeyWrap(pk)).cloned().unwrap_or_default()
                    };
                    if !child_sort.is_empty() {
                        group = self.sort_rows(group, child_sort, params)?;
                    }
                    if child_offset > 0 {
                        if child_offset >= group.len() {
                            group.clear();
                        } else {
                            group.drain(..child_offset);
                        }
                    }
                    if let Some(lim) = child_limit
                        && lim >= 0
                    {
                        group.truncate(lim as usize);
                    }
                    let encoded_children: Vec<ScalarValue> =
                        group.into_iter().map(ScalarValue::List).collect();
                    p.push(ScalarValue::List(encoded_children));
                    out.push(p);
                }
                Ok(out)
            }
            PlanNode::Unnest {
                input,
                col_idx,
                mode,
            } => {
                let rows = self.eval_node(input, params, kept_rows)?;
                let mut out = Vec::new();
                for row in rows {
                    let val = &row[*col_idx as usize];
                    match (mode, val) {
                        (UnnestMode::List, ScalarValue::List(items)) => {
                            for item in items {
                                let mut r = row.clone();
                                r[*col_idx as usize] = item.clone();
                                out.push(r);
                            }
                        }
                        (UnnestMode::JsonLeaves, ScalarValue::Json(j)) => {
                            let mut leaves = Vec::new();
                            collect_json_leaves(j, &mut leaves);
                            for leaf in leaves {
                                let mut r = row.clone();
                                r[*col_idx as usize] = ScalarValue::Json(leaf);
                                out.push(r);
                            }
                        }
                        (UnnestMode::Tokens, ScalarValue::String(s)) => {
                            for tok in tokenize_text(s) {
                                let mut r = row.clone();
                                r[*col_idx as usize] = ScalarValue::String(tok);
                                out.push(r);
                            }
                        }
                        (UnnestMode::Tokens, ScalarValue::List(items)) => {
                            for item in items {
                                if let ScalarValue::String(s) = item {
                                    for tok in tokenize_text(s) {
                                        let mut r = row.clone();
                                        r[*col_idx as usize] = ScalarValue::String(tok);
                                        out.push(r);
                                    }
                                }
                            }
                        }
                        (UnnestMode::Tokens, ScalarValue::Json(j)) => {
                            let mut leaves = Vec::new();
                            collect_json_leaves(j, &mut leaves);
                            for leaf in leaves {
                                if let sagax_core::JsonValue::String(s) = leaf {
                                    for tok in tokenize_text(&s) {
                                        let mut r = row.clone();
                                        r[*col_idx as usize] = ScalarValue::String(tok);
                                        out.push(r);
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
                Ok(out)
            }
            PlanNode::Distinct { input, key_cols } => {
                let rows = self.eval_node(input, params, kept_rows)?;
                let mut seen: rapidhash::RapidHashSet<Vec<KeyWrap>> =
                    rapidhash::RapidHashSet::default();
                let mut out = Vec::new();
                for row in rows {
                    let key: Vec<KeyWrap> = if key_cols.is_empty() {
                        row.iter().cloned().map(KeyWrap).collect()
                    } else {
                        key_cols
                            .iter()
                            .map(|&c| KeyWrap(row[c as usize].clone()))
                            .collect()
                    };
                    if seen.insert(key) {
                        out.push(row);
                    }
                }
                Ok(out)
            }
            PlanNode::SetOp { left, right, kind } => {
                let l = self.eval_node(left, params, kept_rows)?;
                let r = self.eval_node(right, params, kept_rows)?;
                match kind {
                    SetOpKind::UnionAll => {
                        let mut out = l;
                        out.extend(r);
                        Ok(out)
                    }
                    SetOpKind::Union => {
                        let mut seen = rapidhash::RapidHashSet::default();
                        let mut out = Vec::new();
                        for row in l.into_iter().chain(r) {
                            let key: Vec<KeyWrap> = row.iter().cloned().map(KeyWrap).collect();
                            if seen.insert(key) {
                                out.push(row);
                            }
                        }
                        Ok(out)
                    }
                    SetOpKind::Intersect => {
                        let r_set: rapidhash::RapidHashSet<Vec<KeyWrap>> = r
                            .into_iter()
                            .map(|row| row.into_iter().map(KeyWrap).collect())
                            .collect();
                        let mut seen = rapidhash::RapidHashSet::default();
                        let mut out = Vec::new();
                        for row in l {
                            let key: Vec<KeyWrap> = row.iter().cloned().map(KeyWrap).collect();
                            if r_set.contains(&key) && seen.insert(key) {
                                out.push(row);
                            }
                        }
                        Ok(out)
                    }
                    SetOpKind::Except => {
                        let r_set: rapidhash::RapidHashSet<Vec<KeyWrap>> = r
                            .into_iter()
                            .map(|row| row.into_iter().map(KeyWrap).collect())
                            .collect();
                        let mut seen = rapidhash::RapidHashSet::default();
                        let mut out = Vec::new();
                        for row in l {
                            let key: Vec<KeyWrap> = row.iter().cloned().map(KeyWrap).collect();
                            if !r_set.contains(&key) && seen.insert(key) {
                                out.push(row);
                            }
                        }
                        Ok(out)
                    }
                }
            }
            PlanNode::RankFusion {
                left,
                right,
                id_col,
                score_col,
                k_param,
            } => {
                let mut l = self.eval_node(left, params, kept_rows)?;
                let mut r = self.eval_node(right, params, kept_rows)?;
                let k = expect_i64(&params[*k_param as usize])?.max(1) as f64;
                let id_c = *id_col as usize;
                let sc_c = *score_col as usize;
                let sort_ranked = |rows: &mut Vec<Vec<ScalarValue>>| {
                    rows.sort_by(|a, b| {
                        let sa = match a.get(sc_c) {
                            Some(ScalarValue::Float64(f)) => *f,
                            Some(ScalarValue::Int64(i)) => *i as f64,
                            _ => f64::NEG_INFINITY,
                        };
                        let sb = match b.get(sc_c) {
                            Some(ScalarValue::Float64(f)) => *f,
                            Some(ScalarValue::Int64(i)) => *i as f64,
                            _ => f64::NEG_INFINITY,
                        };
                        sb.total_cmp(&sa).then_with(|| a[id_c].total_cmp(&b[id_c]))
                    });
                };
                sort_ranked(&mut l);
                sort_ranked(&mut r);

                let mut scores: RapidHashMap<KeyWrap, (f64, Vec<ScalarValue>)> =
                    RapidHashMap::default();
                let mut add_ranked = |rows: Vec<Vec<ScalarValue>>| {
                    let mut seen_in_input: rapidhash::RapidHashSet<KeyWrap> =
                        rapidhash::RapidHashSet::default();
                    for (rank, row) in rows.into_iter().enumerate() {
                        let id = KeyWrap(row[id_c].clone());
                        if !seen_in_input.insert(id.clone()) {
                            continue;
                        }
                        let rrf = 1.0 / (k + (rank as f64) + 1.0);
                        scores
                            .entry(id)
                            .and_modify(|(s, _)| *s += rrf)
                            .or_insert((rrf, row));
                    }
                };
                add_ranked(l);
                add_ranked(r);
                let mut merged: Vec<(f64, Vec<ScalarValue>)> = scores
                    .into_values()
                    .map(|(s, mut row)| {
                        row[sc_c] = ScalarValue::Float64(s);
                        (s, row)
                    })
                    .collect();
                merged.sort_by(|a, b| {
                    b.0.total_cmp(&a.0)
                        .then_with(|| a.1[id_c].total_cmp(&b.1[id_c]))
                });
                Ok(merged.into_iter().map(|(_, r)| r).collect())
            }
            PlanNode::HostStep { input, step_id, .. } => {
                let rows = self.eval_node(input, params, kept_rows)?;
                let extra = self.host.host_step(*step_id, &rows)?;
                if extra.len() != rows.len() {
                    return Err(SagaxError::Protocol(format!(
                        "host step {:?} returned {} rows for {} inputs",
                        step_id,
                        extra.len(),
                        rows.len()
                    )));
                }
                Ok(rows
                    .into_iter()
                    .zip(extra)
                    .map(|(mut base, add)| {
                        base.extend(add);
                        base
                    })
                    .collect())
            }
            PlanNode::AccessGate { input, id_col } => {
                let rows = self.eval_node(input, params, kept_rows)?;
                let mut out = Vec::with_capacity(rows.len());
                for row in rows {
                    let id = match row.get(*id_col as usize) {
                        Some(ScalarValue::Int64(v)) => *v,
                        _ => continue,
                    };
                    if self.host.access_allow(id)? {
                        out.push(row);
                    }
                }
                Ok(out)
            }
            PlanNode::Sink { input, mode } => {
                let rows = self.eval_node(input, params, kept_rows)?;
                match mode {
                    SinkMode::Rows | SinkMode::IndexKeys => Ok(rows),
                    SinkMode::DocIds => Ok(rows
                        .into_iter()
                        .map(|r| vec![r.into_iter().next().unwrap_or(ScalarValue::Null)])
                        .collect()),
                }
            }
        }
    }

    fn sort_rows(
        &self,
        rows: Vec<Vec<ScalarValue>>,
        keys: &[SortKeySpec],
        params: &[ScalarValue],
    ) -> Result<Vec<Vec<ScalarValue>>> {
        let mut keyed = Vec::with_capacity(rows.len());
        for row in rows {
            let mut kvals = Vec::with_capacity(keys.len());
            for k in keys {
                kvals.push(self.eval_expr(&k.expr, &row, params)?);
            }
            keyed.push((kvals, row));
        }
        keyed.sort_by(|(ka, _), (kb, _)| {
            for (i, spec) in keys.iter().enumerate() {
                let a = &ka[i];
                let b = &kb[i];
                let ord = sort_cmp_column_scalar(self.dialect, spec.dir, spec.nulls, a, b);
                if ord != Ordering::Equal {
                    return ord;
                }
            }
            Ordering::Equal
        });
        Ok(keyed.into_iter().map(|(_, r)| r).collect())
    }

    fn eval_aggregate(
        &self,
        rows: Vec<Vec<ScalarValue>>,
        group_by: &[Expr],
        aggs: &[crate::ir::AggSpec],
        keep_group_members: bool,
        params: &[ScalarValue],
    ) -> Result<Vec<Vec<ScalarValue>>> {
        let mut order: Vec<Vec<KeyWrap>> = Vec::new();
        let mut buckets: RapidHashMap<Vec<KeyWrap>, Vec<Vec<ScalarValue>>> =
            RapidHashMap::default();
        if rows.is_empty() && group_by.is_empty() {
            order.push(Vec::new());
            buckets.insert(Vec::new(), Vec::new());
        } else {
            for row in rows {
                let mut key = Vec::with_capacity(group_by.len());
                for g in group_by {
                    key.push(KeyWrap(self.eval_expr(g, &row, params)?));
                }
                if !buckets.contains_key(&key) {
                    order.push(key.clone());
                    buckets.insert(key.clone(), Vec::new());
                }
                if let Some(bucket) = buckets.get_mut(&key) {
                    bucket.push(row);
                }
            }
        }

        let mut out = Vec::with_capacity(order.len());
        for key in order {
            let group_rows = buckets.remove(&key).unwrap_or_default();
            let mut row_out: Vec<ScalarValue> = key.into_iter().map(|k| k.0).collect();
            for agg in aggs {
                let mut filtered_vals = Vec::new();
                for r in &group_rows {
                    if let Some(f) = &agg.filter
                        && !matches!(self.eval_expr(f, r, params)?, ScalarValue::Bool(true))
                    {
                        continue;
                    }
                    let v = match &agg.expr {
                        Some(e) => self.eval_expr(e, r, params)?,
                        None => ScalarValue::Int64(1),
                    };
                    if !v.is_null() {
                        filtered_vals.push(v);
                    }
                }
                let val = eval_agg_values(agg.kind, self.dialect, filtered_vals)?;
                row_out.push(val);
            }
            if keep_group_members {
                let members: Vec<ScalarValue> =
                    group_rows.into_iter().map(ScalarValue::List).collect();
                row_out.push(ScalarValue::List(members));
            }
            out.push(row_out);
        }
        Ok(out)
    }
}

/// Infer the exact static column count produced by `node` when known from the plan IR.
fn node_output_width(node: &PlanNode) -> Option<usize> {
    match node {
        PlanNode::Scan {
            projection,
            include_meta,
            ..
        } => Some(projection.len() + if *include_meta { 3 } else { 0 }),
        PlanNode::IndexScan { key_fields, .. } => Some(key_fields.len()),
        PlanNode::KeyLookup { projection, .. } => Some(projection.len()),
        PlanNode::HostSource { schema, .. } | PlanNode::KeptInput { schema } => Some(schema.len()),
        PlanNode::Filter { input, .. }
        | PlanNode::Limit { input, .. }
        | PlanNode::Sort { input, .. }
        | PlanNode::TopK { input, .. }
        | PlanNode::Unnest { input, .. }
        | PlanNode::Distinct { input, .. }
        | PlanNode::Sink { input, .. } => node_output_width(input),
        PlanNode::Project { exprs, .. } => Some(exprs.len()),
        PlanNode::Aggregate {
            group_by,
            aggs,
            keep_group_members,
            ..
        } => Some(group_by.len() + aggs.len() + usize::from(*keep_group_members)),
        PlanNode::LookupJoin {
            left,
            right_projection,
            kind,
            ..
        } => {
            let lw = node_output_width(left)?;
            match kind {
                JoinKind::Inner | JoinKind::Left | JoinKind::Right | JoinKind::Full => {
                    Some(lw + right_projection.len())
                }
                JoinKind::Semi | JoinKind::Anti => Some(lw),
            }
        }
        PlanNode::HashJoin {
            left, right, kind, ..
        } => {
            let lw = node_output_width(left)?;
            match kind {
                JoinKind::Inner | JoinKind::Left | JoinKind::Right | JoinKind::Full => {
                    Some(lw + node_output_width(right)?)
                }
                JoinKind::Semi | JoinKind::Anti => Some(lw),
            }
        }
        PlanNode::NestJoin { parent, .. } => node_output_width(parent).map(|w| w + 1),
        PlanNode::SetOp { left, .. } | PlanNode::RankFusion { left, .. } => node_output_width(left),
        PlanNode::HostStep {
            input, output_cols, ..
        } => node_output_width(input).map(|w| w + output_cols.len()),
        PlanNode::AccessGate { input, .. } => node_output_width(input),
    }
}

/// Split UTF-8 text into lowercase alphanumeric tokens (used by `UnnestMode::Tokens`).
pub fn tokenize_text(s: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    for ch in s.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                cur.push(lc);
            }
        } else if !cur.is_empty() {
            tokens.push(core::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    tokens
}
