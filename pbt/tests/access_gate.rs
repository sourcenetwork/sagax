//! Property tests for `PlanNode::AccessGate`, `ResumeInput::MaskedPage`, `AccessGateMode`,
//! and per-page mixing of `Page`, `MaskedPage`, and `Batch` inputs against `ReferenceEvaluator`.
//!
//! The model treats every `MaskedPage` bitmask as binding at scan decode across all plan shapes
//! and modes, and asserts both:
//! 1. No returned row was denied by any `AccessGate` or by any `MaskedPage` bitmask.
//! 2. The returned rows equal `ReferenceEvaluator` on the mask-allowed input (and are empty under
//!    `AccessGateMode::DenyAll` regardless of whether the plan contains a gate).

use std::sync::Arc;

use ephyra::{Config, Source};
use sagax::{
    AccessGateMode, AggSpec, AggregateKind, BinaryOp, CappedLedger, CollectionId, ColumnBatch,
    DataType, ExecutionKnobs, Expr, FieldId, HostStepId, IndexId, JoinKind, MemoryRowSink,
    MemorySpillStore, NativeHooks, PipelineDriver, PlanLowerer, PlanNode, PlanSpec,
    ReferenceEvaluator, ReferenceHost, Result, ResumeInput, RowEntry, RowPage, SagaxError,
    ScalarValue, SimdTable, SourceId, StandardDialect, Step, UnnestMode,
};
use sagax_pbt::{OwnedColumns, SampleHost, borrow_params, check_source, gen_rows, sample_catalog};

struct GatedHost {
    inner: SampleHost,
    salt: u64,
    threshold: u64,
    mode: AccessGateMode,
    /// Per-row binding page mask verdict: `false` when the row was delivered in a `MaskedPage`
    /// with bit 0.
    page_allowed: Vec<bool>,
}

impl GatedHost {
    fn raw_allow(&self, row_id: i64) -> bool {
        let mixed = (row_id as u64)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(self.salt)
            ^ ((row_id as u64).rotate_left(17));
        (mixed % 100) < self.threshold
    }

    fn effective_allow(&self, row_id: i64) -> bool {
        match self.mode {
            AccessGateMode::AllowAll => true,
            AccessGateMode::DenyAll => false,
            AccessGateMode::Filter => self.raw_allow(row_id),
            _ => self.raw_allow(row_id),
        }
    }
}

impl ReferenceHost for GatedHost {
    fn scan_collection(
        &self,
        collection: CollectionId,
        projection: &[FieldId],
        reverse: bool,
        include_meta: bool,
    ) -> Result<Vec<Vec<ScalarValue>>> {
        let all = self
            .inner
            .scan_collection(collection, projection, false, include_meta)?;
        let mut filtered: Vec<Vec<ScalarValue>> = all
            .into_iter()
            .enumerate()
            .filter(|(i, _)| self.page_allowed.get(*i).copied().unwrap_or(true))
            .map(|(_, r)| r)
            .collect();
        if reverse {
            filtered.reverse();
        }
        Ok(filtered)
    }

    fn scan_index(
        &self,
        collection: CollectionId,
        index: IndexId,
        key_fields: &[FieldId],
        reverse: bool,
        bounds: Option<(&ScalarValue, &ScalarValue)>,
        fetch_docs: bool,
    ) -> Result<Vec<Vec<ScalarValue>>> {
        self.inner
            .scan_index(collection, index, key_fields, reverse, bounds, fetch_docs)
    }

    fn lookup_keys(
        &self,
        collection: CollectionId,
        keys: &[ScalarValue],
        projection: &[FieldId],
    ) -> Result<Vec<(ScalarValue, Vec<ScalarValue>)>> {
        self.inner.lookup_keys(collection, keys, projection)
    }

    fn host_source(&self, source_id: SourceId) -> Result<Vec<Vec<ScalarValue>>> {
        self.inner.host_source(source_id)
    }

    fn host_step(
        &self,
        step_id: HostStepId,
        rows: &[Vec<ScalarValue>],
    ) -> Result<Vec<Vec<ScalarValue>>> {
        self.inner.host_step(step_id, rows)
    }

    fn access_allow(&self, row_id: i64) -> Result<bool> {
        Ok(self.effective_allow(row_id))
    }
}

/// Split `0..n` into random consecutive ranges.
fn cut_ranges(g: &mut Source, n: usize) -> Vec<(usize, usize)> {
    if n == 0 {
        return Vec::new();
    }
    let max = g.int(1usize..=n.min(150));
    let mut out = Vec::new();
    let mut at = 0;
    while at < n {
        let end = (at + g.int(1usize..=max)).min(n);
        out.push((at, end));
        at = end;
    }
    out
}

/// Information about a generated plan used to verify invariants.
struct GenGatedPlan {
    spec: PlanSpec,
    params: Vec<ScalarValue>,
    include_meta: bool,
    unordered: bool,
    /// Output columns constrained by an `AccessGate` on every surviving non-NULL row.
    checked_gate_cols: Vec<usize>,
    /// Output columns carrying the source row's `_version` (row index) when `include_meta` is
    /// true, used to verify no page-masked row ever survives in any mode.
    checked_mask_cols: Vec<usize>,
}

fn strip_access_gates(node: &PlanNode) -> PlanNode {
    match node {
        PlanNode::AccessGate { input, .. } => strip_access_gates(input),
        PlanNode::Filter { input, predicates } => PlanNode::Filter {
            input: Box::new(strip_access_gates(input)),
            predicates: predicates.clone(),
        },
        PlanNode::Project { input, exprs } => PlanNode::Project {
            input: Box::new(strip_access_gates(input)),
            exprs: exprs.clone(),
        },
        PlanNode::Limit {
            input,
            limit_param,
            offset_param,
        } => PlanNode::Limit {
            input: Box::new(strip_access_gates(input)),
            limit_param: *limit_param,
            offset_param: *offset_param,
        },
        PlanNode::Aggregate {
            input,
            group_by,
            aggs,
            keep_group_members,
        } => PlanNode::Aggregate {
            input: Box::new(strip_access_gates(input)),
            group_by: group_by.clone(),
            aggs: aggs.clone(),
            keep_group_members: *keep_group_members,
        },
        PlanNode::HashJoin {
            left,
            right,
            left_keys,
            right_keys,
            on_filter,
            kind,
        } => PlanNode::HashJoin {
            left: Box::new(strip_access_gates(left)),
            right: Box::new(strip_access_gates(right)),
            left_keys: left_keys.clone(),
            right_keys: right_keys.clone(),
            on_filter: on_filter.clone(),
            kind: *kind,
        },
        PlanNode::Unnest {
            input,
            col_idx,
            mode,
        } => PlanNode::Unnest {
            input: Box::new(strip_access_gates(input)),
            col_idx: *col_idx,
            mode: *mode,
        },
        other => other.clone(),
    }
}

fn maybe_gate(
    g: &mut Source,
    node: PlanNode,
    candidate_cols: &[u16],
    budget: &mut usize,
    applied: &mut Vec<u16>,
) -> PlanNode {
    if *budget == 0 || candidate_cols.is_empty() || !g.bool_with(0.6) {
        return node;
    }
    let col = *g.pick(candidate_cols);
    *budget -= 1;
    applied.push(col);
    PlanNode::AccessGate {
        input: Box::new(node),
        id_col: col,
    }
}

fn gen_gated_plan(g: &mut Source) -> GenGatedPlan {
    let include_meta = g.bool();
    // Columns of Scan([0,1,2,3], include_meta):
    // 0: id (String), 1: age (Int64), 2: score (Float64), 3: active (Bool)
    // if include_meta: 4: _doc_id (Bytes), 5: _deleted (Bool), 6: _version (Int64)
    let id_cols: Vec<u16> = if include_meta { vec![1, 6] } else { vec![1] };
    let scan = || PlanNode::Scan {
        collection: CollectionId(1),
        projection: vec![FieldId(0), FieldId(1), FieldId(2), FieldId(3)],
        reverse: false,
        include_meta,
    };

    let mut gate_budget = g.int(0usize..=3);
    let shape = g.int(0u8..=5);

    match shape {
        0 => {
            // Scan -> [Gate] -> Filter -> [Gate] -> [Gate] -> Project(id, age, [version])
            let mut applied = Vec::new();
            let mut n = scan();
            n = maybe_gate(g, n, &id_cols, &mut gate_budget, &mut applied);
            let p0 = g.int(-200i64..=200);
            n = PlanNode::Filter {
                input: Box::new(n),
                predicates: vec![Expr::Binary {
                    op: BinaryOp::Ge,
                    left: Box::new(Expr::Column(1)),
                    right: Box::new(Expr::Param(0)),
                }],
            };
            n = maybe_gate(g, n, &id_cols, &mut gate_budget, &mut applied);
            n = maybe_gate(g, n, &id_cols, &mut gate_budget, &mut applied);

            let (exprs, checked_gate, checked_mask) = if include_meta {
                let mut c = Vec::new();
                if applied.contains(&1) {
                    c.push(1);
                }
                if applied.contains(&6) {
                    c.push(2);
                }
                (
                    vec![Expr::Column(0), Expr::Column(1), Expr::Column(6)],
                    c,
                    vec![2],
                )
            } else {
                let mut c = Vec::new();
                if applied.contains(&1) {
                    c.push(1);
                }
                (vec![Expr::Column(0), Expr::Column(1)], c, vec![])
            };
            GenGatedPlan {
                spec: PlanSpec {
                    param_types: vec![DataType::Int64],
                    root: PlanNode::Project {
                        input: Box::new(n),
                        exprs,
                    },
                },
                params: vec![ScalarValue::Int64(p0)],
                include_meta,
                unordered: false,
                checked_gate_cols: checked_gate,
                checked_mask_cols: checked_mask,
            }
        }
        1 => {
            // Scan -> [Gate] -> Limit -> [Gate] -> [Gate] -> Project(id, age, [version])
            let mut applied = Vec::new();
            let mut n = scan();
            n = maybe_gate(g, n, &id_cols, &mut gate_budget, &mut applied);
            n = PlanNode::Limit {
                input: Box::new(n),
                limit_param: 0,
                offset_param: 1,
            };
            n = maybe_gate(g, n, &id_cols, &mut gate_budget, &mut applied);
            n = maybe_gate(g, n, &id_cols, &mut gate_budget, &mut applied);
            let lim = g.int(0i64..=40);
            let off = g.int(0i64..=15);
            let (exprs, checked_gate, checked_mask) = if include_meta {
                let mut c = Vec::new();
                if applied.contains(&1) {
                    c.push(1);
                }
                if applied.contains(&6) {
                    c.push(2);
                }
                (
                    vec![Expr::Column(0), Expr::Column(1), Expr::Column(6)],
                    c,
                    vec![2],
                )
            } else {
                let mut c = Vec::new();
                if applied.contains(&1) {
                    c.push(1);
                }
                (vec![Expr::Column(0), Expr::Column(1)], c, vec![])
            };
            GenGatedPlan {
                spec: PlanSpec {
                    param_types: vec![DataType::Int64, DataType::Int64],
                    root: PlanNode::Project {
                        input: Box::new(n),
                        exprs,
                    },
                },
                params: vec![ScalarValue::Int64(lim), ScalarValue::Int64(off)],
                include_meta,
                unordered: false,
                checked_gate_cols: checked_gate,
                checked_mask_cols: checked_mask,
            }
        }
        2 => {
            // Scan -> [Gate] -> Aggregate(group_by age, COUNT(*)) -> [Gate on group key 0]
            let mut applied = Vec::new();
            let mut n = scan();
            n = maybe_gate(g, n, &id_cols, &mut gate_budget, &mut applied);
            n = PlanNode::Aggregate {
                input: Box::new(n),
                group_by: vec![Expr::Column(1)],
                aggs: vec![AggSpec {
                    kind: AggregateKind::Count,
                    expr: None,
                    filter: None,
                }],
                keep_group_members: false,
            };
            let mut above = Vec::new();
            n = maybe_gate(g, n, &[0], &mut gate_budget, &mut above);
            let mut checked_gate = Vec::new();
            if applied.contains(&1) || !above.is_empty() {
                checked_gate.push(0);
            }
            GenGatedPlan {
                spec: PlanSpec {
                    param_types: vec![],
                    root: n,
                },
                params: vec![],
                include_meta,
                unordered: true,
                checked_gate_cols: checked_gate,
                checked_mask_cols: vec![],
            }
        }
        3 => {
            // HashJoin across all 4 join kinds with optional Limit below left and/or above join,
            // and optional gates on left, right, or above join.
            let mut applied_l = Vec::new();
            let mut applied_r = Vec::new();
            let mut applied_top = Vec::new();
            let mut param_types = Vec::new();
            let mut params = Vec::new();

            let mut left = maybe_gate(g, scan(), &id_cols, &mut gate_budget, &mut applied_l);
            if g.bool_with(0.45) {
                let lim_idx = param_types.len() as u16;
                param_types.push(DataType::Int64);
                params.push(ScalarValue::Int64(g.int(0i64..=12)));
                let off_idx = param_types.len() as u16;
                param_types.push(DataType::Int64);
                params.push(ScalarValue::Int64(g.int(0i64..=3)));
                left = PlanNode::Limit {
                    input: Box::new(left),
                    limit_param: lim_idx,
                    offset_param: off_idx,
                };
            }
            let right = maybe_gate(g, scan(), &id_cols, &mut gate_budget, &mut applied_r);
            let w = if include_meta { 7u16 } else { 4u16 };
            let mut top_cols = vec![1, w + 1];
            if include_meta {
                top_cols.push(6);
                top_cols.push(w + 6);
            }
            let kind = *g.pick(&[
                JoinKind::Inner,
                JoinKind::Left,
                JoinKind::Right,
                JoinKind::Full,
            ]);
            let mut joined = PlanNode::HashJoin {
                left: Box::new(left),
                right: Box::new(right),
                left_keys: vec![Expr::Column(0)],
                right_keys: vec![Expr::Column(0)],
                on_filter: None,
                kind,
            };
            joined = maybe_gate(g, joined, &top_cols, &mut gate_budget, &mut applied_top);
            let mut checked_gate = Vec::new();
            let mut checked_mask = Vec::new();
            if kind == JoinKind::Inner {
                if applied_l.contains(&1) || applied_top.contains(&1) {
                    checked_gate.push(1);
                }
                if applied_r.contains(&1) || applied_top.contains(&(w + 1)) {
                    checked_gate.push(2);
                }
            }
            let exprs = if include_meta {
                if kind == JoinKind::Inner {
                    if applied_l.contains(&6) || applied_top.contains(&6) {
                        checked_gate.push(3);
                    }
                    if applied_r.contains(&6) || applied_top.contains(&(w + 6)) {
                        checked_gate.push(4);
                    }
                }
                checked_mask.push(3);
                checked_mask.push(4);
                vec![
                    Expr::Column(0),
                    Expr::Column(1),
                    Expr::Column(w + 1),
                    Expr::Column(6),
                    Expr::Column(w + 6),
                ]
            } else {
                vec![Expr::Column(0), Expr::Column(1), Expr::Column(w + 1)]
            };
            let mut root = PlanNode::Project {
                input: Box::new(joined),
                exprs,
            };
            if kind == JoinKind::Inner && g.bool_with(0.35) {
                // Only place a Limit above an already-ordered / non-ambiguous case when checking
                // exact row-set equality: skip Limit above unordered HashJoin unless Inner? Even
                // Inner HashJoin order can differ from ReferenceEvaluator, so keep Limit BELOW
                // HashJoin and check Limit above Sort/Scan in shapes 1 & 4.
                let _ = &mut root;
            }
            GenGatedPlan {
                spec: PlanSpec { param_types, root },
                params,
                include_meta,
                unordered: true,
                checked_gate_cols: checked_gate,
                checked_mask_cols: checked_mask,
            }
        }
        4 => {
            // Scan -> [Gate] -> Unnest(Tokens on id col 0) -> [Gate] -> Project(token, age, [version])
            let mut applied = Vec::new();
            let mut n = scan();
            n = maybe_gate(g, n, &id_cols, &mut gate_budget, &mut applied);
            n = PlanNode::Unnest {
                input: Box::new(n),
                col_idx: 0,
                mode: UnnestMode::Tokens,
            };
            n = maybe_gate(g, n, &id_cols, &mut gate_budget, &mut applied);
            let (exprs, checked_gate, checked_mask) = if include_meta {
                let mut c = Vec::new();
                if applied.contains(&1) {
                    c.push(1);
                }
                if applied.contains(&6) {
                    c.push(2);
                }
                (
                    vec![Expr::Column(0), Expr::Column(1), Expr::Column(6)],
                    c,
                    vec![2],
                )
            } else {
                let mut c = Vec::new();
                if applied.contains(&1) {
                    c.push(1);
                }
                (vec![Expr::Column(0), Expr::Column(1)], c, vec![])
            };
            GenGatedPlan {
                spec: PlanSpec {
                    param_types: vec![],
                    root: PlanNode::Project {
                        input: Box::new(n),
                        exprs,
                    },
                },
                params: vec![],
                include_meta,
                unordered: false,
                checked_gate_cols: checked_gate,
                checked_mask_cols: checked_mask,
            }
        }
        _ => {
            // Pure Scan -> 0..3 stacked AccessGates (including 0 = ungated plan) -> Project
            let mut applied = Vec::new();
            let mut n = scan();
            for _ in 0..3 {
                n = maybe_gate(g, n, &id_cols, &mut gate_budget, &mut applied);
            }
            let (exprs, checked_gate, checked_mask) = if include_meta {
                let mut c = Vec::new();
                if applied.contains(&1) {
                    c.push(1);
                }
                if applied.contains(&6) {
                    c.push(2);
                }
                (
                    vec![Expr::Column(0), Expr::Column(1), Expr::Column(6)],
                    c,
                    vec![2],
                )
            } else {
                let mut c = Vec::new();
                if applied.contains(&1) {
                    c.push(1);
                }
                (vec![Expr::Column(0), Expr::Column(1)], c, vec![])
            };
            GenGatedPlan {
                spec: PlanSpec {
                    param_types: vec![],
                    root: PlanNode::Project {
                        input: Box::new(n),
                        exprs,
                    },
                },
                params: vec![],
                include_meta,
                unordered: false,
                checked_gate_cols: checked_gate,
                checked_mask_cols: checked_mask,
            }
        }
    }
}

#[derive(Clone, Copy)]
enum PageDelivery {
    Page,
    MaskedPage,
    Batch,
}

fn sort_rows_canonical(rows: &mut [Vec<ScalarValue>]) {
    rows.sort_by(|a, b| {
        for (x, y) in a.iter().zip(b.iter()) {
            let o = x.total_cmp(y);
            if o != core::cmp::Ordering::Equal {
                return o;
            }
        }
        a.len().cmp(&b.len())
    });
}

#[allow(clippy::too_many_arguments)]
fn drive_mixed(
    driver: &mut PipelineDriver<'_>,
    host: &GatedHost,
    all_entries: &[RowEntry<'_>],
    ranges: &[(usize, usize)],
    deliveries: &[PageDelivery],
    masks: &[Vec<u64>],
    batch_cols: &[OwnedColumns],
    budget: usize,
    sink: &mut MemoryRowSink,
) -> Result<()> {
    let refs: Vec<_> = batch_cols.iter().map(OwnedColumns::as_refs).collect();
    let mut cur_page: Option<usize> = None;
    let mut pending_eof = false;
    let mut pending_mask = false;
    let mut mask_buf: Vec<u64> = Vec::new();

    for _ in 0..200_000 {
        let input = if pending_mask {
            pending_mask = false;
            Some(ResumeInput::AccessMask(&mask_buf))
        } else if pending_eof {
            pending_eof = false;
            Some(ResumeInput::DecodedRows {
                rows: Vec::new(),
                eof: true,
            })
        } else if let Some(pi) = cur_page {
            let (s, e) = ranges[pi];
            match deliveries[pi] {
                PageDelivery::Page => Some(ResumeInput::Page(RowPage {
                    page_id: (pi + 1) as u64,
                    entries: &all_entries[s..e],
                })),
                PageDelivery::MaskedPage => Some(ResumeInput::MaskedPage {
                    page: RowPage {
                        page_id: (pi + 1) as u64,
                        entries: &all_entries[s..e],
                    },
                    mask: &masks[pi],
                }),
                PageDelivery::Batch => Some(ResumeInput::Batch(ColumnBatch {
                    columns: &refs[pi],
                    len: batch_cols[pi].len,
                })),
            }
        } else {
            None
        };

        match driver.resume(input, budget, sink)? {
            Step::NeedPage(req) => {
                let idx = req.cursor as usize;
                if idx < ranges.len() {
                    cur_page = Some(idx);
                } else {
                    cur_page = None;
                    pending_eof = true;
                }
            }
            Step::NeedAccessMask(req) => {
                let ids = driver.pending_access_ids();
                if ids.len() != req.row_count {
                    return Err(SagaxError::Execution(format!(
                        "row_count mismatch: {} vs {}",
                        ids.len(),
                        req.row_count
                    )));
                }
                mask_buf.clear();
                mask_buf.resize(ids.len().div_ceil(64), 0);
                for (i, &id) in ids.iter().enumerate() {
                    if host.raw_allow(id as i64) {
                        mask_buf[i / 64] |= 1u64 << (i % 64);
                    }
                }
                pending_mask = true;
            }
            Step::Yield => {}
            Step::Done => return Ok(()),
            other => return Err(SagaxError::Protocol(format!("unexpected step {other:?}"))),
        }
    }
    Err(SagaxError::Execution("run did not finish".to_owned()))
}

#[test]
fn prop_access_gate_random_plans_modes_and_mixed_inputs_match_reference() {
    let cat = sample_catalog(1);
    let dialect = StandardDialect::new();
    let modes = [
        AccessGateMode::Filter,
        AccessGateMode::AllowAll,
        AccessGateMode::DenyAll,
    ];
    let caps = [1usize, 2, 3, 7, 16, 64, 128];

    check_source(&Config::default().tests(1500), |g: &mut Source| {
        let rows = gen_rows(g, 150);
        let plan = gen_gated_plan(g);
        let mode = *g.pick(&modes);
        let salt = g.int(0u64..=u64::MAX);
        let threshold = *g.pick(&[0u64, 15, 50, 85, 100]);

        let inner = SampleHost::new(rows);
        let n_rows = inner.encoded.len();
        let ranges = cut_ranges(g, n_rows);
        let mut deliveries = Vec::with_capacity(ranges.len());
        let mut masks = Vec::with_capacity(ranges.len());
        let mut batch_cols = Vec::with_capacity(ranges.len());
        let mut page_allowed = vec![true; n_rows];

        // Compute binding per-page masks before creating `GatedHost` so the reference evaluator
        // sees the exact mask-allowed input on every plan shape and in every mode.
        let tmp_host = GatedHost {
            inner,
            salt,
            threshold,
            mode,
            page_allowed: Vec::new(),
        };
        for &(s, e) in &ranges {
            let delivery = if plan.include_meta {
                if g.bool() {
                    PageDelivery::MaskedPage
                } else {
                    PageDelivery::Page
                }
            } else {
                match g.int(0u8..=2) {
                    0 => PageDelivery::Page,
                    1 => PageDelivery::MaskedPage,
                    _ => PageDelivery::Batch,
                }
            };
            deliveries.push(delivery);

            let len = e - s;
            let mut m = vec![0u64; len.div_ceil(64)];
            for i in 0..len {
                let allowed = tmp_host.raw_allow((s + i) as i64);
                if allowed {
                    m[i / 64] |= 1u64 << (i % 64);
                }
                if matches!(delivery, PageDelivery::MaskedPage) {
                    page_allowed[s + i] = allowed;
                }
            }
            masks.push(m);
            batch_cols.push(OwnedColumns::from_rows(&tmp_host.inner.rows[s..e]));
        }
        let host = GatedHost {
            page_allowed,
            ..tmp_host
        };

        let p_refs = borrow_params(&plan.params);
        let mut expected = if mode == AccessGateMode::DenyAll {
            Vec::new()
        } else {
            let ref_spec = if mode == AccessGateMode::AllowAll {
                PlanSpec {
                    param_types: plan.spec.param_types.clone(),
                    root: strip_access_gates(&plan.spec.root),
                }
            } else {
                plan.spec.clone()
            };
            ReferenceEvaluator::new(&dialect, &host)
                .eval(&ref_spec, &p_refs, None)
                .map_err(|e| e.to_string())?
        };
        let prog =
            Arc::new(PlanLowerer::lower(&plan.spec, &cat, &dialect).map_err(|e| e.to_string())?);

        let all_entries: Vec<RowEntry<'_>> = host
            .inner
            .encoded
            .iter()
            .enumerate()
            .map(|(i, b)| RowEntry {
                key: &[],
                value: b,
                doc_id: None,
                deleted: false,
                version: i as u64,
            })
            .collect();

        let cap = *g.pick(&caps);
        let budget = g.int(1usize..=40);
        let mut drv = PipelineDriver::new(
            Arc::clone(&prog),
            &p_refs,
            Arc::new(StandardDialect::new()),
            host.inner.registry(),
            None,
            Arc::new(CappedLedger::new(16 * 1024 * 1024)),
            Arc::new(MemorySpillStore::new()),
            SimdTable::scalar(),
            ExecutionKnobs {
                chunk_cap: cap,
                ..ExecutionKnobs::default()
            },
            NativeHooks::default(),
            65536,
        )
        .map_err(|e| e.to_string())?;
        drv.set_access_mode(mode).unwrap();

        let mut sink = MemoryRowSink::new();
        drive_mixed(
            &mut drv,
            &host,
            &all_entries,
            &ranges,
            &deliveries,
            &masks,
            &batch_cols,
            budget,
            &mut sink,
        )
        .map_err(|e| e.to_string())?;

        // Invariant 1a: zero rows denied by a gate ever emitted in Filter/DenyAll modes.
        if mode != AccessGateMode::AllowAll {
            for row in &sink.rows {
                for &col in &plan.checked_gate_cols {
                    match row.get(col) {
                        Some(ScalarValue::Int64(v)) => {
                            if !host.effective_allow(*v) {
                                return Err(format!(
                                    "unauthorized row leaked in mode {mode:?}: col {col} = {v}"
                                ));
                            }
                        }
                        Some(ScalarValue::Null) => {
                            return Err(format!(
                                "NULL id leaked through AccessGate in mode {mode:?}: col {col}"
                            ));
                        }
                        other => {
                            return Err(format!("unexpected type at checked col {col}: {other:?}"));
                        }
                    }
                }
            }
        }

        // Invariant 1b: zero rows denied by a MaskedPage bitmask ever emitted in ANY mode.
        for row in &sink.rows {
            for &col in &plan.checked_mask_cols {
                if let Some(ScalarValue::Int64(v)) = row.get(col) {
                    let idx = *v as usize;
                    if !host.page_allowed.get(idx).copied().unwrap_or(true) {
                        return Err(format!(
                            "page-masked row {idx} leaked in mode {mode:?} at col {col}"
                        ));
                    }
                }
            }
        }

        // Invariant 2: exact parity with ReferenceEvaluator on the mask-allowed input.
        let mut got = sink.rows;
        if plan.unordered {
            sort_rows_canonical(&mut got);
            sort_rows_canonical(&mut expected);
        }
        if got != expected {
            return Err(format!(
                "mismatch in mode {mode:?}: got {} rows, want {} rows",
                got.len(),
                expected.len()
            ));
        }
        Ok(())
    })
    .assert_passed();
}
