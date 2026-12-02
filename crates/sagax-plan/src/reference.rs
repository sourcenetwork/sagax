//! Executable row-at-a-time reference evaluator.
//!
//! Serves as the ground-truth mathematical oracle for differential testing against
//! both the vectorized interpreter and the Cranelift native tier.

use core::cmp::Ordering;

use rapidhash::RapidHashMap;
use sagax_core::{
    AggregateKind, CollectionId, Dialect, FieldId, HostStepId, IndexId, JsonValue, NullOrder,
    ParamValue, Result, SagaxError, ScalarValue, SortDir, SourceId,
};

use crate::ir::{
    BinaryOp, DistanceMetric, Expr, JoinKind, ListPredKind, PlanNode, PlanSpec, SetOpKind,
    SinkMode, SortKeySpec, TimeUnit, UnaryOp, UnnestMode,
};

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
                let bounds = bound_params.map(|(lo, hi)| (&params[lo as usize], &params[hi as usize]));
                self.host
                    .scan_index(*collection, *index, key_fields, *reverse, bounds, *fetch_docs)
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
                let fetched = self.host.lookup_keys(*right_collection, &keys, right_projection)?;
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
                        (JoinKind::Left, Some(rrows)) => {
                            for rr in rrows {
                                let mut combined = lrow.clone();
                                combined.extend(rr.iter().cloned());
                                out.push(combined);
                            }
                        }
                        (JoinKind::Left, None) => {
                            let mut combined = lrow;
                            combined.resize(combined.len() + right_projection.len(), ScalarValue::Null);
                            out.push(combined);
                        }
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
                let r_width = right_rows.first().map_or(0, Vec::len);
                let mut map: RapidHashMap<Vec<KeyWrap>, Vec<Vec<ScalarValue>>> =
                    RapidHashMap::default();
                for rr in right_rows {
                    let mut key = Vec::with_capacity(right_keys.len());
                    let mut has_null = false;
                    for rk in right_keys {
                        let v = self.eval_expr(rk, &rr, params)?;
                        if v.is_null() {
                            has_null = true;
                        }
                        key.push(KeyWrap(v));
                    }
                    if !has_null {
                        map.entry(key).or_default().push(rr);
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
                    if let Some(rrows) = candidates {
                        for rr in rrows {
                            let mut combined = lr.clone();
                            combined.extend(rr.iter().cloned());
                            if let Some(on) = on_filter {
                                if !matches!(
                                    self.eval_expr(on, &combined, params)?,
                                    ScalarValue::Bool(true)
                                ) {
                                    continue;
                                }
                            }
                            matched.push(combined);
                        }
                    }
                    match kind {
                        JoinKind::Inner => out.extend(matched),
                        JoinKind::Left => {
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
                Ok(out)
            }
            PlanNode::NestJoin {
                parent,
                child,
                parent_key,
                child_key,
                child_sort,
                child_limit_param,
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
                    if let Some(lim) = child_limit {
                        if lim >= 0 {
                            group.truncate(lim as usize);
                        }
                    }
                    let encoded_children: Vec<ScalarValue> = group
                        .into_iter()
                        .map(|row| ScalarValue::List(row))
                        .collect();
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
                        _ => {}
                    }
                }
                Ok(out)
            }
            PlanNode::Distinct { input, key_cols } => {
                let rows = self.eval_node(input, params, kept_rows)?;
                let mut seen: rapidhash::RapidHashSet<Vec<KeyWrap>> = rapidhash::RapidHashSet::default();
                let mut out = Vec::new();
                for row in rows {
                    let key: Vec<KeyWrap> = if key_cols.is_empty() {
                        row.iter().cloned().map(KeyWrap).collect()
                    } else {
                        key_cols.iter().map(|&c| KeyWrap(row[c as usize].clone())).collect()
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
                let l = self.eval_node(left, params, kept_rows)?;
                let r = self.eval_node(right, params, kept_rows)?;
                let k = expect_i64(&params[*k_param as usize])?.max(1) as f64;
                let mut scores: RapidHashMap<KeyWrap, (f64, Vec<ScalarValue>)> =
                    RapidHashMap::default();
                for (rank, row) in l.into_iter().enumerate() {
                    let id = KeyWrap(row[*id_col as usize].clone());
                    let rrf = 1.0 / (k + (rank as f64) + 1.0);
                    scores
                        .entry(id)
                        .and_modify(|(s, _)| *s += rrf)
                        .or_insert((rrf, row));
                }
                for (rank, row) in r.into_iter().enumerate() {
                    let id = KeyWrap(row[*id_col as usize].clone());
                    let rrf = 1.0 / (k + (rank as f64) + 1.0);
                    scores
                        .entry(id)
                        .and_modify(|(s, _)| *s += rrf)
                        .or_insert((rrf, row));
                }
                let mut merged: Vec<(f64, Vec<ScalarValue>)> = scores
                    .into_values()
                    .map(|(s, mut row)| {
                        row[*score_col as usize] = ScalarValue::Float64(s);
                        (s, row)
                    })
                    .collect();
                merged.sort_by(|a, b| b.0.total_cmp(&a.0));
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
                let ord = match (a.is_null(), b.is_null()) {
                    (true, true) => Ordering::Equal,
                    (true, false) => match spec.nulls {
                        NullOrder::NullsFirst => Ordering::Less,
                        NullOrder::NullsLast => Ordering::Greater,
                    },
                    (false, true) => match spec.nulls {
                        NullOrder::NullsFirst => Ordering::Greater,
                        NullOrder::NullsLast => Ordering::Less,
                    },
                    (false, false) => {
                        let c = self.dialect.compare(a, b);
                        match spec.dir {
                            SortDir::Asc => c,
                            SortDir::Desc => c.reverse(),
                        }
                    }
                };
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
                    if let Some(f) = &agg.filter {
                        if !matches!(self.eval_expr(f, r, params)?, ScalarValue::Bool(true)) {
                            continue;
                        }
                    }
                    let v = match &agg.expr {
                        Some(e) => self.eval_expr(e, r, params)?,
                        None => ScalarValue::Int64(1),
                    };
                    if !v.is_null() {
                        filtered_vals.push(v);
                    }
                }
                let val = match agg.kind {
                    AggregateKind::Count => ScalarValue::Int64(filtered_vals.len() as i64),
                    AggregateKind::CountDistinct => {
                        let set: rapidhash::RapidHashSet<KeyWrap> =
                            filtered_vals.into_iter().map(KeyWrap).collect();
                        ScalarValue::Int64(set.len() as i64)
                    }
                    AggregateKind::Sum => {
                        if filtered_vals.is_empty() {
                            ScalarValue::Null
                        } else if filtered_vals
                            .iter()
                            .any(|v| matches!(v, ScalarValue::Float64(_)))
                        {
                            let mut s = 0.0f64;
                            for v in filtered_vals {
                                s += as_f64(&v)?;
                            }
                            ScalarValue::Float64(s)
                        } else {
                            let mut s = 0i64;
                            for v in filtered_vals {
                                s = s.checked_add(expect_i64(&v)?).ok_or_else(|| {
                                    SagaxError::Execution("sum overflow".to_owned())
                                })?;
                            }
                            ScalarValue::Int64(s)
                        }
                    }
                    AggregateKind::Avg => {
                        if filtered_vals.is_empty() {
                            ScalarValue::Null
                        } else {
                            let count = filtered_vals.len() as f64;
                            let mut s = 0.0f64;
                            for v in filtered_vals {
                                s += as_f64(&v)?;
                            }
                            ScalarValue::Float64(s / count)
                        }
                    }
                    AggregateKind::Min => {
                        let mut best: Option<ScalarValue> = None;
                        for v in filtered_vals {
                            if best
                                .as_ref()
                                .is_none_or(|b| self.dialect.compare(&v, b) == Ordering::Less)
                            {
                                best = Some(v);
                            }
                        }
                        best.unwrap_or(ScalarValue::Null)
                    }
                    AggregateKind::Max => {
                        let mut best: Option<ScalarValue> = None;
                        for v in filtered_vals {
                            if best
                                .as_ref()
                                .is_none_or(|b| self.dialect.compare(&v, b) == Ordering::Greater)
                            {
                                best = Some(v);
                            }
                        }
                        best.unwrap_or(ScalarValue::Null)
                    }
                };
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

    fn eval_expr(
        &self,
        expr: &Expr,
        row: &[ScalarValue],
        params: &[ScalarValue],
    ) -> Result<ScalarValue> {
        match expr {
            Expr::Column(c) => row.get(*c as usize).cloned().ok_or_else(|| {
                SagaxError::Execution(format!("column {c} missing in row len {}", row.len()))
            }),
            Expr::Param(p) => params.get(*p as usize).cloned().ok_or_else(|| {
                SagaxError::Execution(format!("param {p} out of range"))
            }),
            Expr::Null(_) => Ok(ScalarValue::Null),
            Expr::Binary { op, left, right } => {
                match op {
                    BinaryOp::And => {
                        let lv = self.eval_expr(left, row, params)?;
                        if matches!(lv, ScalarValue::Bool(false)) {
                            return Ok(ScalarValue::Bool(false));
                        }
                        let rv = self.eval_expr(right, row, params)?;
                        match (lv, rv) {
                            (ScalarValue::Bool(true), ScalarValue::Bool(true)) => {
                                Ok(ScalarValue::Bool(true))
                            }
                            (_, ScalarValue::Bool(false)) => Ok(ScalarValue::Bool(false)),
                            _ => Ok(ScalarValue::Null),
                        }
                    }
                    BinaryOp::Or => {
                        let lv = self.eval_expr(left, row, params)?;
                        if matches!(lv, ScalarValue::Bool(true)) {
                            return Ok(ScalarValue::Bool(true));
                        }
                        let rv = self.eval_expr(right, row, params)?;
                        match (lv, rv) {
                            (ScalarValue::Bool(false), ScalarValue::Bool(false)) => {
                                Ok(ScalarValue::Bool(false))
                            }
                            (_, ScalarValue::Bool(true)) => Ok(ScalarValue::Bool(true)),
                            _ => Ok(ScalarValue::Null),
                        }
                    }
                    _ => {
                        let lv = self.eval_expr(left, row, params)?;
                        let rv = self.eval_expr(right, row, params)?;
                        if lv.is_null() || rv.is_null() {
                            return Ok(ScalarValue::Null);
                        }
                        eval_binary_non_null(self.dialect, *op, &lv, &rv)
                    }
                }
            }
            Expr::Unary { op, expr } => {
                let v = self.eval_expr(expr, row, params)?;
                match op {
                    UnaryOp::IsNull => Ok(ScalarValue::Bool(v.is_null())),
                    UnaryOp::IsNotNull => Ok(ScalarValue::Bool(!v.is_null())),
                    UnaryOp::Not => match v {
                        ScalarValue::Null => Ok(ScalarValue::Null),
                        ScalarValue::Bool(b) => Ok(ScalarValue::Bool(!b)),
                        other => Err(SagaxError::Execution(format!("NOT on {other:?}"))),
                    },
                    UnaryOp::Neg => match v {
                        ScalarValue::Null => Ok(ScalarValue::Null),
                        ScalarValue::Int64(i) => i
                            .checked_neg()
                            .map(ScalarValue::Int64)
                            .ok_or_else(|| SagaxError::Execution("negate overflow".to_owned())),
                        ScalarValue::Float64(f) => Ok(ScalarValue::Float64(-f)),
                        other => Err(SagaxError::Execution(format!("NEG on {other:?}"))),
                    },
                }
            }
            Expr::Call { func, args } => {
                let mut evaluated = Vec::with_capacity(args.len());
                for a in args {
                    evaluated.push(self.eval_expr(a, row, params)?);
                }
                self.dialect.eval_scalar(*func, &evaluated)
            }
            Expr::InList { expr, list_param } => {
                let v = self.eval_expr(expr, row, params)?;
                if v.is_null() {
                    return Ok(ScalarValue::Null);
                }
                let list = match &params[*list_param as usize] {
                    ScalarValue::List(items) => items,
                    ScalarValue::Null => return Ok(ScalarValue::Null),
                    other => {
                        return Err(SagaxError::Execution(format!(
                            "InList param is not a list: {other:?}"
                        )));
                    }
                };
                let mut saw_null = false;
                for item in list {
                    if item.is_null() {
                        saw_null = true;
                    } else if self.dialect.equals(&v, item, true) == Some(true) {
                        return Ok(ScalarValue::Bool(true));
                    }
                }
                if saw_null {
                    Ok(ScalarValue::Null)
                } else {
                    Ok(ScalarValue::Bool(false))
                }
            }
            Expr::Like {
                expr,
                pattern_param,
                case_insensitive,
            } => {
                let v = self.eval_expr(expr, row, params)?;
                let p = &params[*pattern_param as usize];
                match (v, p) {
                    (ScalarValue::Null, _) | (_, ScalarValue::Null) => Ok(ScalarValue::Null),
                    (ScalarValue::String(s), ScalarValue::String(pat)) => {
                        Ok(ScalarValue::Bool(like_match(&s, pat, *case_insensitive)))
                    }
                    (other, _) => Err(SagaxError::Execution(format!("Like on {other:?}"))),
                }
            }
            Expr::Case {
                when_then,
                else_expr,
            } => {
                for (w, t) in when_then {
                    if matches!(self.eval_expr(w, row, params)?, ScalarValue::Bool(true)) {
                        return self.eval_expr(t, row, params);
                    }
                }
                self.eval_expr(else_expr, row, params)
            }
            Expr::Cast { expr, target } => {
                let v = self.eval_expr(expr, row, params)?;
                cast_value(&v, target)
            }
            Expr::JsonPath { expr, path } => match self.eval_expr(expr, row, params)? {
                ScalarValue::Null => Ok(ScalarValue::Null),
                ScalarValue::Json(j) => Ok(j
                    .get_path(path)
                    .cloned()
                    .map_or(ScalarValue::Null, ScalarValue::Json)),
                other => Err(SagaxError::Execution(format!("JsonPath on {other:?}"))),
            },
            Expr::JsonHasKey { expr, key_param } => {
                let v = self.eval_expr(expr, row, params)?;
                match (v, &params[*key_param as usize]) {
                    (ScalarValue::Null, _) | (_, ScalarValue::Null) => Ok(ScalarValue::Null),
                    (ScalarValue::Json(j), ScalarValue::String(k)) => {
                        Ok(ScalarValue::Bool(j.has_key(k)))
                    }
                    (other, _) => Err(SagaxError::Execution(format!("JsonHasKey on {other:?}"))),
                }
            }
            Expr::JsonContains { expr, needle_param } => {
                let v = self.eval_expr(expr, row, params)?;
                match (v, &params[*needle_param as usize]) {
                    (ScalarValue::Null, _) | (_, ScalarValue::Null) => Ok(ScalarValue::Null),
                    (ScalarValue::Json(j), ScalarValue::Json(n)) => {
                        Ok(ScalarValue::Bool(j.contains(n)))
                    }
                    (other, _) => Err(SagaxError::Execution(format!("JsonContains on {other:?}"))),
                }
            }
            Expr::ListPred {
                kind,
                list_expr,
                item_pred,
            } => match self.eval_expr(list_expr, row, params)? {
                ScalarValue::Null => Ok(ScalarValue::Null),
                ScalarValue::List(items) => {
                    let mut any_true = false;
                    let mut all_true = true;
                    for item in items {
                        let single_row = [item];
                        let res = self.eval_expr(item_pred, &single_row, params)?;
                        match res {
                            ScalarValue::Bool(true) => any_true = true,
                            ScalarValue::Bool(false) | ScalarValue::Null => all_true = false,
                            other => {
                                return Err(SagaxError::Execution(format!(
                                    "ListPred arm returned {other:?}"
                                )));
                            }
                        }
                    }
                    Ok(ScalarValue::Bool(match kind {
                        ListPredKind::Any => any_true,
                        ListPredKind::All => all_true,
                        ListPredKind::None => !any_true,
                    }))
                }
                other => Err(SagaxError::Execution(format!("ListPred on {other:?}"))),
            },
            Expr::Distance {
                metric,
                left,
                right,
            } => {
                let lv = self.eval_expr(left, row, params)?;
                let rv = self.eval_expr(right, row, params)?;
                match (lv, rv) {
                    (ScalarValue::Null, _) | (_, ScalarValue::Null) => Ok(ScalarValue::Null),
                    (ScalarValue::FixedVector(a), ScalarValue::FixedVector(b)) => {
                        if a.len() != b.len() {
                            return Err(SagaxError::Execution(
                                "vector dimensions do not match".to_owned(),
                            ));
                        }
                        Ok(ScalarValue::Float64(eval_distance(*metric, &a, &b)))
                    }
                    (l, r) => Err(SagaxError::Execution(format!(
                        "Distance invalid args {l:?}, {r:?}"
                    ))),
                }
            }
            Expr::TupleCmp { op, left, right } => {
                for (l, r) in left.iter().zip(right.iter()) {
                    let lv = self.eval_expr(l, row, params)?;
                    let rv = self.eval_expr(r, row, params)?;
                    if lv.is_null() || rv.is_null() {
                        return Ok(ScalarValue::Null);
                    }
                    let ord = self.dialect.compare(&lv, &rv);
                    if ord != Ordering::Equal {
                        let res = match op {
                            BinaryOp::Eq => false,
                            BinaryOp::Ne => true,
                            BinaryOp::Lt => ord == Ordering::Less,
                            BinaryOp::Le => ord == Ordering::Less,
                            BinaryOp::Gt => ord == Ordering::Greater,
                            BinaryOp::Ge => ord == Ordering::Greater,
                            _ => {
                                return Err(SagaxError::Execution(
                                    "invalid TupleCmp operator".to_owned(),
                                ));
                            }
                        };
                        return Ok(ScalarValue::Bool(res));
                    }
                }
                let res = matches!(op, BinaryOp::Eq | BinaryOp::Le | BinaryOp::Ge);
                Ok(ScalarValue::Bool(res))
            }
            Expr::TimeBucket {
                expr,
                unit,
                width_param,
            } => {
                let v = self.eval_expr(expr, row, params)?;
                let w = expect_i64(&params[*width_param as usize])?;
                if w <= 0 {
                    return Err(SagaxError::Execution(
                        "TimeBucket width must be positive".to_owned(),
                    ));
                }
                match v {
                    ScalarValue::Null => Ok(ScalarValue::Null),
                    ScalarValue::Timestamp(ns) => {
                        let unit_ns: i64 = match unit {
                            TimeUnit::Second => 1_000_000_000,
                            TimeUnit::Minute => 60_000_000_000,
                            TimeUnit::Hour => 3_600_000_000_000,
                            TimeUnit::Day => 86_400_000_000_000,
                        };
                        let step = unit_ns.saturating_mul(w);
                        Ok(ScalarValue::Timestamp(ns.div_euclid(step).saturating_mul(step)))
                    }
                    other => Err(SagaxError::Execution(format!("TimeBucket on {other:?}"))),
                }
            }
        }
    }
}

/// Evaluate binary operator on two non-null scalar values using `dialect`.
pub fn eval_binary_non_null(
    dialect: &dyn Dialect,
    op: BinaryOp,
    lv: &ScalarValue,
    rv: &ScalarValue,
) -> Result<ScalarValue> {
    match op {
        BinaryOp::Eq => Ok(ScalarValue::Bool(dialect.equals(lv, rv, true) == Some(true))),
        BinaryOp::Ne => Ok(ScalarValue::Bool(dialect.equals(lv, rv, true) == Some(false))),
        BinaryOp::StrictEq => Ok(ScalarValue::Bool(dialect.equals(lv, rv, false) == Some(true))),
        BinaryOp::Lt => Ok(ScalarValue::Bool(dialect.compare(lv, rv) == Ordering::Less)),
        BinaryOp::Le => Ok(ScalarValue::Bool(
            dialect.compare(lv, rv) != Ordering::Greater,
        )),
        BinaryOp::Gt => Ok(ScalarValue::Bool(
            dialect.compare(lv, rv) == Ordering::Greater,
        )),
        BinaryOp::Ge => Ok(ScalarValue::Bool(dialect.compare(lv, rv) != Ordering::Less)),
        BinaryOp::Add => match (lv, rv) {
            (ScalarValue::Int64(a), ScalarValue::Int64(b)) => a
                .checked_add(*b)
                .map(ScalarValue::Int64)
                .ok_or_else(|| SagaxError::Execution("integer add overflow".to_owned())),
            (a, b) => Ok(ScalarValue::Float64(as_f64(a)? + as_f64(b)?)),
        },
        BinaryOp::Sub => match (lv, rv) {
            (ScalarValue::Int64(a), ScalarValue::Int64(b)) => a
                .checked_sub(*b)
                .map(ScalarValue::Int64)
                .ok_or_else(|| SagaxError::Execution("integer sub overflow".to_owned())),
            (a, b) => Ok(ScalarValue::Float64(as_f64(a)? - as_f64(b)?)),
        },
        BinaryOp::Mul => match (lv, rv) {
            (ScalarValue::Int64(a), ScalarValue::Int64(b)) => a
                .checked_mul(*b)
                .map(ScalarValue::Int64)
                .ok_or_else(|| SagaxError::Execution("integer mul overflow".to_owned())),
            (a, b) => Ok(ScalarValue::Float64(as_f64(a)? * as_f64(b)?)),
        },
        BinaryOp::Div => match (lv, rv) {
            (ScalarValue::Int64(a), ScalarValue::Int64(b)) => {
                if *b == 0 {
                    return Err(SagaxError::Execution("division by zero".to_owned()));
                }
                a.checked_div(*b)
                    .map(ScalarValue::Int64)
                    .ok_or_else(|| SagaxError::Execution("integer div overflow".to_owned()))
            }
            (a, b) => Ok(ScalarValue::Float64(as_f64(a)? / as_f64(b)?)),
        },
        BinaryOp::Rem => match (lv, rv) {
            (ScalarValue::Int64(a), ScalarValue::Int64(b)) => {
                if *b == 0 {
                    return Err(SagaxError::Execution("remainder by zero".to_owned()));
                }
                a.checked_rem(*b)
                    .map(ScalarValue::Int64)
                    .ok_or_else(|| SagaxError::Execution("integer rem overflow".to_owned()))
            }
            (a, b) => Ok(ScalarValue::Float64(as_f64(a)? % as_f64(b)?)),
        },
        BinaryOp::And | BinaryOp::Or => Err(SagaxError::Execution(
            "logical operators handled separately".to_owned(),
        )),
    }
}

/// Evaluate SQL LIKE matching with `%` and `_` wildcards.
pub fn like_match(text: &str, pattern: &str, case_insensitive: bool) -> bool {
    let s: Vec<char> = if case_insensitive {
        text.chars().flat_map(|c| c.to_lowercase()).collect()
    } else {
        text.chars().collect()
    };
    let p: Vec<char> = if case_insensitive {
        pattern.chars().flat_map(|c| c.to_lowercase()).collect()
    } else {
        pattern.chars().collect()
    };
    let (mut si, mut pi) = (0usize, 0usize);
    let (mut star_pi, mut match_si) = (None, 0usize);
    while si < s.len() {
        if pi < p.len() && (p[pi] == '_' || p[pi] == s[si]) {
            si += 1;
            pi += 1;
        } else if pi < p.len() && p[pi] == '%' {
            star_pi = Some(pi);
            match_si = si;
            pi += 1;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            match_si += 1;
            si = match_si;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '%' {
        pi += 1;
    }
    pi == p.len()
}

/// Evaluate vector distance metric over two equal-length `f32` slices.
pub fn eval_distance(metric: DistanceMetric, a: &[f32], b: &[f32]) -> f64 {
    match metric {
        DistanceMetric::Dot => a
            .iter()
            .zip(b.iter())
            .map(|(&x, &y)| f64::from(x) * f64::from(y))
            .sum(),
        DistanceMetric::Euclidean => {
            let sum_sq: f64 = a
                .iter()
                .zip(b.iter())
                .map(|(&x, &y)| {
                    let d = f64::from(x) - f64::from(y);
                    d * d
                })
                .sum();
            sum_sq.sqrt()
        }
        DistanceMetric::Cosine => {
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for (&x, &y) in a.iter().zip(b.iter()) {
                let fx = f64::from(x);
                let fy = f64::from(y);
                dot += fx * fy;
                na += fx * fx;
                nb += fy * fy;
            }
            let denom = na.sqrt() * nb.sqrt();
            if denom == 0.0 {
                1.0
            } else {
                1.0 - (dot / denom)
            }
        }
    }
}

/// Cast a scalar value to `target`.
pub fn cast_value(val: &ScalarValue, target: &sagax_core::DataType) -> Result<ScalarValue> {
    use sagax_core::DataType;
    if val.is_null() {
        return Ok(ScalarValue::Null);
    }
    match (val, target) {
        (v, dt) if v.matches_type(dt) => Ok(v.clone()),
        (ScalarValue::Int64(i), DataType::Float64) => Ok(ScalarValue::Float64(*i as f64)),
        (ScalarValue::Float64(f), DataType::Int64) => Ok(ScalarValue::Int64(*f as i64)),
        (ScalarValue::Int64(i), DataType::Timestamp) => Ok(ScalarValue::Timestamp(*i)),
        (ScalarValue::Timestamp(t), DataType::Int64) => Ok(ScalarValue::Int64(*t)),
        (ScalarValue::Int64(i), DataType::String) => Ok(ScalarValue::String(i.to_string())),
        (ScalarValue::Float64(f), DataType::String) => Ok(ScalarValue::String(f.to_string())),
        (ScalarValue::Bool(b), DataType::String) => Ok(ScalarValue::String(b.to_string())),
        (ScalarValue::String(s), DataType::Int64) => s
            .parse::<i64>()
            .map(ScalarValue::Int64)
            .map_err(|_| SagaxError::Execution(format!("cannot cast '{s}' to Int64"))),
        (ScalarValue::String(s), DataType::Float64) => s
            .parse::<f64>()
            .map(ScalarValue::Float64)
            .map_err(|_| SagaxError::Execution(format!("cannot cast '{s}' to Float64"))),
        (ScalarValue::String(s), DataType::Bytes) => {
            Ok(ScalarValue::Bytes(s.as_bytes().to_vec()))
        }
        (ScalarValue::Bytes(b), DataType::String) => String::from_utf8(b.clone())
            .map(ScalarValue::String)
            .map_err(|_| SagaxError::Execution("invalid UTF-8 in cast to String".to_owned())),
        (other, dt) => Err(SagaxError::Execution(format!(
            "unsupported cast from {other:?} to {dt:?}"
        ))),
    }
}

fn expect_i64(val: &ScalarValue) -> Result<i64> {
    match val {
        ScalarValue::Int64(i) => Ok(*i),
        other => Err(SagaxError::Execution(format!("expected Int64, got {other:?}"))),
    }
}

fn as_f64(val: &ScalarValue) -> Result<f64> {
    match val {
        ScalarValue::Float64(f) => Ok(*f),
        ScalarValue::Int64(i) => Ok(*i as f64),
        other => Err(SagaxError::Execution(format!(
            "expected numeric value, got {other:?}"
        ))),
    }
}

fn collect_json_leaves(j: &JsonValue, out: &mut Vec<JsonValue>) {
    match j {
        JsonValue::Array(items) => {
            for item in items {
                collect_json_leaves(item, out);
            }
        }
        JsonValue::Object(entries) => {
            for (_, v) in entries {
                collect_json_leaves(v, out);
            }
        }
        leaf => out.push(leaf.clone()),
    }
}

#[derive(Clone, Debug)]
struct KeyWrap(ScalarValue);

impl PartialEq for KeyWrap {
    fn eq(&self, other: &Self) -> bool {
        self.0.total_cmp(&other.0) == Ordering::Equal
    }
}

impl Eq for KeyWrap {}

impl core::hash::Hash for KeyWrap {
    fn hash<H>(&self, state: &mut H)
    where
        H: core::hash::Hasher,
    {
        self.0.hash_into(state);
    }
}
