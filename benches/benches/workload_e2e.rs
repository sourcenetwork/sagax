//! End-to-end query workload benchmarks across `Engine`, `Workspace`, blocking
//! operators (`GROUP BY`, `HashJoin`, `TopK`), and warm 1-row hot cache hits.

use core::hint::black_box;
use std::sync::Arc;

use sagax::{
    AggSpec, AggregateKind, CacheConfig, CappedLedger, CollectionId, CollectionSchema,
    ColumnBatch, ColumnBufferRef, DataType, Engine, Expr, FieldId, FieldSchema, JoinKind,
    LayoutEncoder, LayoutRegistry, Ledger, MemoryCatalog, MemorySpillStore, NullOrder,
    ParamValue, PlanNode, PlanSpec, ResumeInput, RowEntry, RowPage, RowSink, ScalarValue,
    SimdTier, SinkStatus, SortDir, SortKeySpec, SpillStore, StandardDialect, Step, encode_plan,
};
use sagax_benches::row_shapes::{Kind, make_catalog, make_spec};
use sagax_benches::{FastRng, run_bench};

#[derive(Default)]
struct CountingSink {
    rows: u64,
}

impl RowSink for CountingSink {
    fn emit_row(&mut self, row: &[ScalarValue]) -> sagax::Result<SinkStatus> {
        self.rows = self.rows.wrapping_add(row.len() as u64 + 1);
        Ok(SinkStatus::Ok)
    }
}

fn encode_spec(spec: &PlanSpec) -> Vec<u8> {
    let mut out = Vec::new();
    encode_plan(spec, &mut out).expect("encode plan");
    out
}

fn drive_rows_map(
    eng: &Engine,
    ws: &mut sagax::Workspace,
    plan_bytes: &[u8],
    params: &[ParamValue<'_>],
    left_rows: &[Vec<ScalarValue>],
    right_rows: &[Vec<ScalarValue>],
) -> u64 {
    let prep = eng.prepare(ws, plan_bytes).expect("prepare");
    let mut run = prep.start_in_workspace(ws, params).expect("start");
    let mut sink = CountingSink::default();
    let mut pending: Option<(usize, usize, bool)> = None;
    let mut eof_flag = false;
    let page = 1024usize;
    loop {
        let step = if let Some((s, e, is_left)) = pending.take() {
            let src = if is_left { left_rows } else { right_rows };
            run.resume(
                Some(ResumeInput::DecodedRows {
                    rows: src[s..e].to_vec(),
                    eof: e == src.len(),
                }),
                4096,
                &mut sink,
            )
            .expect("resume rows")
        } else if eof_flag {
            eof_flag = false;
            run.resume(
                Some(ResumeInput::DecodedRows {
                    rows: Vec::new(),
                    eof: true,
                }),
                4096,
                &mut sink,
            )
            .expect("resume eof")
        } else {
            run.resume(None, 4096, &mut sink).expect("resume")
        };
        match step {
            Step::NeedPage(req) => {
                let is_left = req.collection != Some(CollectionId(2));
                let src = if is_left { left_rows } else { right_rows };
                let s = (req.cursor as usize) * page;
                if s >= src.len() {
                    eof_flag = true;
                } else {
                    pending = Some((s, (s + page).min(src.len()), is_left));
                }
            }
            Step::Yield => {}
            Step::Done => {
                run.recycle_into(ws);
                return sink.rows;
            }
            other => panic!("unexpected step: {other:?}"),
        }
    }
}

/// Catalog of the join and group lines: `events` (id, grp, val) and `dim` (grp, weight).
fn events_dim_catalog() -> MemoryCatalog {
    let mut cat = MemoryCatalog::new(1);
    cat.insert_collection(CollectionSchema {
        id: CollectionId(1),
        name: "events".to_owned(),
        fields: vec![
            FieldSchema { id: FieldId(0), name: "id".to_owned(), data_type: DataType::Int64, nullable: false },
            FieldSchema { id: FieldId(1), name: "grp".to_owned(), data_type: DataType::Int64, nullable: false },
            FieldSchema { id: FieldId(2), name: "val".to_owned(), data_type: DataType::Int64, nullable: false },
        ],
    });
    cat.insert_collection(CollectionSchema {
        id: CollectionId(2),
        name: "dim".to_owned(),
        fields: vec![
            FieldSchema { id: FieldId(10), name: "grp".to_owned(), data_type: DataType::Int64, nullable: false },
            FieldSchema { id: FieldId(11), name: "weight".to_owned(), data_type: DataType::Int64, nullable: false },
        ],
    });
    cat
}

/// Drives `plan_bytes` over DFV row pages (the DefraDB shape) and returns the sink's count.
fn drive_pages(eng: &Engine, ws: &mut sagax::Workspace, plan_bytes: &[u8], entries: &[RowEntry<'_>]) -> u64 {
    let prep = eng.prepare(ws, plan_bytes).expect("prepare");
    let mut run = prep.start_in_workspace(ws, &[]).expect("start");
    let mut sink = CountingSink::default();
    let mut current: Option<RowPage<'_>> = None;
    let mut answer: Option<ResumeInput<'_>> = None;
    loop {
        let input = answer.take().or_else(|| current.take().map(ResumeInput::Page));
        match run.resume(input, 1_000_000, &mut sink).expect("resume pages") {
            Step::NeedPage(req) => {
                let s = (req.cursor as usize) * DFV_PAGE;
                if s >= entries.len() {
                    answer = Some(ResumeInput::DecodedRows { rows: Vec::new(), eof: true });
                } else {
                    let e = (s + DFV_PAGE).min(entries.len());
                    current = Some(RowPage { page_id: req.cursor + 1, entries: &entries[s..e] });
                }
            }
            Step::Yield => {}
            Step::Done => {
                run.recycle_into(ws);
                return sink.rows;
            }
            other => panic!("unexpected step: {other:?}"),
        }
    }
}

/// Documents per DFV row page.
const DFV_PAGE: usize = 256;

/// Plan: scan of the DFV collection (fields 0 to 2) into one `Aggregate`.
fn dfv_agg_plan(group_by: Vec<Expr>, aggs: Vec<(AggregateKind, Option<u16>)>) -> Vec<u8> {
    encode_spec(&PlanSpec {
        param_types: vec![],
        root: PlanNode::Aggregate {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(1),
                projection: vec![FieldId(0), FieldId(1), FieldId(2)],
                reverse: false,
                include_meta: false,
            }),
            group_by,
            aggs: aggs
                .into_iter()
                .map(|(kind, col)| AggSpec { kind, expr: col.map(Expr::Column), filter: None })
                .collect(),
            keep_group_members: false,
        },
    })
}

/// Plan: `events` scan into `Aggregate` over (grp, val), grouped by `grp`.
fn events_agg_plan(aggs: Vec<AggSpec>) -> Vec<u8> {
    encode_spec(&PlanSpec {
        param_types: vec![],
        root: PlanNode::Aggregate {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(1),
                projection: vec![FieldId(0), FieldId(1), FieldId(2)],
                reverse: false,
                include_meta: false,
            }),
            group_by: vec![Expr::Column(1)],
            aggs,
            keep_group_members: false,
        },
    })
}

/// Plan: inner `events` x `dim` join on `grp`.
fn events_dim_join_plan() -> Vec<u8> {
    encode_spec(&PlanSpec {
        param_types: vec![],
        root: PlanNode::HashJoin {
            left: Box::new(PlanNode::Scan {
                collection: CollectionId(1),
                projection: vec![FieldId(0), FieldId(1)],
                reverse: false,
                include_meta: false,
            }),
            right: Box::new(PlanNode::Scan {
                collection: CollectionId(2),
                projection: vec![FieldId(10), FieldId(11)],
                reverse: false,
                include_meta: false,
            }),
            left_keys: vec![Expr::Column(1)],
            right_keys: vec![Expr::Column(0)],
            on_filter: None,
            kind: JoinKind::Inner,
        },
    })
}

/// An engine over `cat` whose ledger grants at most `grant` bytes (the whole run when `None`), with
/// its spill store returned so a line can check that it spilled.
fn engine_with_grant(
    cat: Arc<MemoryCatalog>,
    layouts: Option<Arc<LayoutRegistry>>,
    grant: Option<usize>,
) -> (Engine, Arc<MemorySpillStore>) {
    let spill = Arc::new(MemorySpillStore::new());
    let mut b = Engine::builder()
        .catalog(cat)
        .dialect(Arc::new(StandardDialect::new()))
        .cache(CacheConfig::memory().max_memory(16 * 1024 * 1024).build().expect("mem cache"))
        .max_simd(SimdTier::Avx512)
        .compile_threshold_ns(u64::MAX)
        .spill_store(Arc::clone(&spill) as Arc<dyn SpillStore>);
    if let Some(g) = grant {
        b = b.ledger(Arc::new(CappedLedger::new(g)) as Arc<dyn Ledger>);
    }
    if let Some(l) = layouts {
        b = b.layouts(l);
    }
    (b.build().expect("engine"), spill)
}

/// Handles the spill store has handed out: zero means the run never spilled.
fn spill_handles(spill: &MemorySpillStore) -> usize {
    let s = format!("{spill:?}");
    s.split_once("allocated_handles: ")
        .and_then(|(_, t)| t.trim_end_matches(" }").parse().ok())
        .unwrap_or(0)
}

fn row_entries(rows: &[Vec<u8>]) -> Vec<RowEntry<'_>> {
    rows.iter()
        .enumerate()
        .map(|(i, b)| RowEntry { key: &[], value: b, doc_id: None, deleted: false, version: i as u64 })
        .collect()
}

/// Aggregate lines over DFV row pages of 256 documents, and join and group lines at several
/// grants, build-key shapes and Count Distinct.
fn run_join_group_lines() {
    // DFV row pages: Int64 `v` (field 0), String key (field 1), Float64 `f` (field 2), Bool.
    let n_docs = 65_536usize;
    let spec = make_spec(Kind::Dfv1, 4);
    let mut layouts = LayoutRegistry::new();
    layouts.register(spec.clone());
    let layouts = Arc::new(layouts);
    let dfv_cat = Arc::new(make_catalog(4));
    let (dfv_engine, _) = engine_with_grant(Arc::clone(&dfv_cat), Some(Arc::clone(&layouts)), None);
    let mut dfv_ws = dfv_engine.workspace();
    let mut rng = FastRng::new(0xDF5A_2026_1204);
    let docs = |key: &dyn Fn(usize) -> String, rng: &mut FastRng| -> Vec<Vec<u8>> {
        (0..n_docs)
            .map(|_| {
                let vals = [
                    ScalarValue::Int64(rng.bound(1_000_000) as i64),
                    ScalarValue::String(key(rng.bound(1_000))),
                    ScalarValue::Float64(rng.bound(10_000) as f64 * 0.25),
                    ScalarValue::Bool(rng.bound(2) == 0),
                ];
                let mut buf = Vec::with_capacity(96);
                LayoutEncoder::encode_row(&spec, &vals, &mut buf).expect("encode doc");
                buf
            })
            .collect()
    };
    let short_docs = docs(&|k| format!("k{k:04}"), &mut rng);
    let long_docs = docs(&|k| format!("customer-segment-{k:04}-{:0>16}", k * 7919), &mut rng);
    let short_entries = row_entries(&short_docs);
    let long_entries = row_entries(&long_docs);

    use AggregateKind::{Avg, Count, CountDistinct, Max, Min, Sum};
    let five = vec![(Count, None), (Sum, Some(0)), (Avg, Some(2)), (Min, Some(0)), (Max, Some(0))];
    let key = vec![Expr::Column(1)];
    let lines: [(&'static str, Vec<u8>, &[RowEntry<'_>]); 6] = [
        ("e2e_dfv_groupby_string_key_1k_groups_5aggs", dfv_agg_plan(key.clone(), five.clone()), &short_entries),
        ("e2e_dfv_groupby_string_key40_1k_groups_5aggs", dfv_agg_plan(key.clone(), five.clone()), &long_entries),
        (
            "e2e_dfv_groupby_string_key_strminmax",
            dfv_agg_plan(key.clone(), vec![(Count, None), (Min, Some(1)), (Max, Some(1))]),
            &long_entries,
        ),
        ("e2e_dfv_ungrouped_5aggs", dfv_agg_plan(vec![], five), &short_entries),
        (
            "e2e_dfv_groupby_string_key_count_distinct",
            dfv_agg_plan(key.clone(), vec![(Count, None), (CountDistinct, Some(0))]),
            &short_entries,
        ),
        ("e2e_dfv_ungrouped_count_distinct", dfv_agg_plan(vec![], vec![(CountDistinct, Some(0))]), &short_entries),
    ];
    for (name, plan, entries) in &lines {
        let _ = drive_pages(&dfv_engine, &mut dfv_ws, plan, entries);
        run_bench(name, n_docs as u64, 1, 9, 1, || drive_pages(&dfv_engine, &mut dfv_ws, plan, entries));
    }

    // Join lines: build keys that repeat (100 build rows per key) and keys that are unique.
    let cat = Arc::new(events_dim_catalog());
    let (engine, _) = engine_with_grant(Arc::clone(&cat), None, None);
    let mut ws = engine.workspace();
    let join_plan = events_dim_join_plan();
    let probe = |n: usize, keys: usize, rng: &mut FastRng| -> Vec<Vec<ScalarValue>> {
        (0..n)
            .map(|i| vec![ScalarValue::Int64(i as i64), ScalarValue::Int64(rng.bound(keys) as i64)])
            .collect()
    };
    let build = |n: usize, per_key: usize| -> Vec<Vec<ScalarValue>> {
        (0..n)
            .map(|i| vec![ScalarValue::Int64((i / per_key) as i64), ScalarValue::Int64(i as i64)])
            .collect()
    };
    let rep_build = build(10_000, 100);
    let rep_probe = probe(2_000, 100, &mut rng);
    run_bench("e2e_hash_join_10k_build_100_rows_per_key_probe_2k", 2_000, 2, 9, 1, || {
        drive_rows_map(&engine, &mut ws, &join_plan, &[], &rep_probe, &rep_build)
    });
    let uni_build = build(10_000, 1);
    let uni_probe = probe(20_000, 20_000, &mut rng);
    run_bench("e2e_hash_join_10k_build_unique_keys_probe_20k", 20_000, 2, 9, 1, || {
        drive_rows_map(&engine, &mut ws, &join_plan, &[], &uni_probe, &uni_build)
    });

    // A join and a group at grants that force one spill and several segments or passes.
    let sp_build = build(50_000, 1);
    let sp_probe = probe(100_000, 50_000, &mut rng);
    let sp_events: Vec<Vec<ScalarValue>> = (0..100_000usize)
        .map(|i| {
            vec![
                ScalarValue::Int64(i as i64),
                ScalarValue::Int64((i % 50_000) as i64),
                ScalarValue::Int64(rng.bound(100_000) as i64),
            ]
        })
        .collect();
    let agg_plan = events_agg_plan(vec![
        AggSpec { kind: Count, expr: None, filter: None },
        AggSpec { kind: Sum, expr: Some(Expr::Column(2)), filter: None },
    ]);
    for (tag, grant) in [("one_spill", 4 * 1024 * 1024usize), ("many_segments", 256 * 1024)] {
        let (eng, spill) = engine_with_grant(Arc::clone(&cat), None, Some(grant));
        let mut w = eng.workspace();
        let join_name: &'static str = Box::leak(format!("e2e_hash_join_50k_build_100k_probe_{tag}").into_boxed_str());
        let _ = drive_rows_map(&eng, &mut w, &join_plan, &[], &sp_probe, &sp_build);
        assert!(spill_handles(&spill) > 0, "{join_name} did not spill: raise the grant pressure");
        run_bench(join_name, 100_000, 1, 7, 1, || {
            drive_rows_map(&eng, &mut w, &join_plan, &[], &sp_probe, &sp_build)
        });
        let before = spill_handles(&spill);
        let group_name: &'static str = Box::leak(format!("e2e_groupby_50k_groups_100k_rows_{tag}").into_boxed_str());
        let _ = drive_rows_map(&eng, &mut w, &agg_plan, &[], &sp_events, &sp_build);
        assert!(spill_handles(&spill) > before, "{group_name} did not spill: raise the grant pressure");
        run_bench(group_name, 100_000, 1, 7, 1, || {
            drive_rows_map(&eng, &mut w, &agg_plan, &[], &sp_events, &sp_build)
        });
    }
}

fn main() {
    println!("=== sagax end-to-end Engine + Workspace workload benchmarks ===");
    // `join_group` runs only the join and group lines.
    if std::env::args().skip(1).any(|a| a == "join_group") {
        run_join_group_lines();
        return;
    }
    let n_main = 10_000usize;
    let n_build = 2_000usize;

    let cat = events_dim_catalog();

    let mut rng = FastRng::new(0x5A9A_2026_u64);
    let main_rows: Vec<Vec<ScalarValue>> = (0..n_main)
        .map(|i| {
            vec![
                ScalarValue::Int64(i as i64),
                ScalarValue::Int64(rng.bound(256) as i64),
                ScalarValue::Int64(rng.bound(100_000) as i64),
            ]
        })
        .collect();
    let join_left: Vec<Vec<ScalarValue>> = main_rows[..5_000]
        .iter()
        .map(|r| vec![r[0].clone(), r[1].clone()])
        .collect();
    let build_rows: Vec<Vec<ScalarValue>> = (0..n_build)
        .map(|i| {
            vec![
                ScalarValue::Int64((i % 256) as i64),
                ScalarValue::Int64((i * 3) as i64),
            ]
        })
        .collect();

    let engine = Engine::builder()
        .catalog(Arc::new(cat))
        .dialect(Arc::new(StandardDialect::new()))
        .cache(
            CacheConfig::memory()
                .max_memory(16 * 1024 * 1024)
                .build()
                .expect("mem cache"),
        )
        .max_simd(SimdTier::Avx512)
        .compile_threshold_ns(1)
        .force_jit_multi_filter(true)
        .build()
        .expect("engine");
    let mut ws = engine.workspace();

    // 1. E2E Filter + Project over 10k rows via Engine.
    let fp_plan = encode_spec(&PlanSpec {
        param_types: vec![DataType::Int64],
        root: PlanNode::Project {
            input: Box::new(PlanNode::Filter {
                input: Box::new(PlanNode::Scan {
                    collection: CollectionId(1),
                    projection: vec![FieldId(0), FieldId(1), FieldId(2)],
                    reverse: false,
                    include_meta: false,
                }),
                predicates: vec![Expr::Binary {
                    op: sagax::BinaryOp::Ge,
                    left: Box::new(Expr::Column(2)),
                    right: Box::new(Expr::Param(0)),
                }],
            }),
            exprs: vec![Expr::Column(0), Expr::Column(2)],
        },
    });
    let _ = drive_rows_map(
        &engine,
        &mut ws,
        &fp_plan,
        &[ParamValue::Int64(25_000)],
        &main_rows,
        &build_rows,
    );
    while engine.run_job() {}
    run_bench("e2e_filter_project_10k", n_main as u64, 3, 15, 1, || {
        drive_rows_map(
            &engine,
            &mut ws,
            &fp_plan,
            &[ParamValue::Int64(25_000)],
            &main_rows,
            &build_rows,
        )
    });

    // 2. E2E Grouped Aggregate over 10k rows via Engine.
    let agg_plan = encode_spec(&PlanSpec {
        param_types: vec![],
        root: PlanNode::Aggregate {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(1),
                projection: vec![FieldId(0), FieldId(1), FieldId(2)],
                reverse: false,
                include_meta: false,
            }),
            group_by: vec![Expr::Column(1)],
            aggs: vec![
                AggSpec { kind: AggregateKind::Count, expr: None, filter: None },
                AggSpec { kind: AggregateKind::Sum, expr: Some(Expr::Column(2)), filter: None },
            ],
            keep_group_members: false,
        },
    });
    let agg_rows: Vec<Vec<ScalarValue>> = main_rows
        .iter()
        .map(|r| vec![r[1].clone(), r[2].clone()])
        .collect();
    run_bench("e2e_groupby_sum_10k", n_main as u64, 3, 15, 1, || {
        drive_rows_map(&engine, &mut ws, &agg_plan, &[], &agg_rows, &build_rows)
    });

    // 3. E2E HashJoin 5k x 2k via Engine.
    let join_plan = encode_spec(&PlanSpec {
        param_types: vec![],
        root: PlanNode::HashJoin {
            left: Box::new(PlanNode::Scan {
                collection: CollectionId(1),
                projection: vec![FieldId(0), FieldId(1)],
                reverse: false,
                include_meta: false,
            }),
            right: Box::new(PlanNode::Scan {
                collection: CollectionId(2),
                projection: vec![FieldId(10), FieldId(11)],
                reverse: false,
                include_meta: false,
            }),
            left_keys: vec![Expr::Column(1)],
            right_keys: vec![Expr::Column(0)],
            on_filter: None,
            kind: JoinKind::Inner,
        },
    });
    run_bench("e2e_hash_join_5kx2k", 5_000, 3, 12, 1, || {
        drive_rows_map(&engine, &mut ws, &join_plan, &[], &join_left, &build_rows)
    });

    // 4. E2E TopK 10k rows (LIMIT 25) via Engine.
    let topk_plan = encode_spec(&PlanSpec {
        param_types: vec![DataType::Int64, DataType::Int64],
        root: PlanNode::TopK {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(1),
                projection: vec![FieldId(0), FieldId(1), FieldId(2)],
                reverse: false,
                include_meta: false,
            }),
            keys: vec![SortKeySpec {
                expr: Expr::Column(2),
                dir: SortDir::Desc,
                nulls: NullOrder::NullsLast,
            }],
            limit_param: 0,
            offset_param: 1,
        },
    });
    run_bench("e2e_topk_25_of_10k", n_main as u64, 3, 15, 1, || {
        drive_rows_map(
            &engine,
            &mut ws,
            &topk_plan,
            &[ParamValue::Int64(25), ParamValue::Int64(0)],
            &main_rows,
            &build_rows,
        )
    });

    // 5. Warm Workspace 1-row hot hit (zero-alloc column-batch path).
    let hot_root = PlanNode::Project {
        input: Box::new(PlanNode::Filter {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(1),
                projection: vec![FieldId(0), FieldId(2)],
                reverse: false,
                include_meta: false,
            }),
            predicates: vec![Expr::Binary {
                op: sagax::BinaryOp::Ge,
                left: Box::new(Expr::Column(1)),
                right: Box::new(Expr::Param(0)),
            }],
        }),
        exprs: vec![Expr::Column(0), Expr::Column(1)],
    };
    {
        let pb = ws.plan_builder(&[DataType::Int64]).expect("pb");
        let _ = pb.finish_node(&hot_root).expect("finish");
    }
    let _ = engine.prepare_workspace(&mut ws).expect("prep");
    while engine.run_job() {}

    let c0 = [1i64];
    let c2 = [42i64];
    let cols = [
        (FieldId(0), ColumnBufferRef::Int64 { values: &c0, validity: &[] }),
        (FieldId(2), ColumnBufferRef::Int64 { values: &c2, validity: &[] }),
    ];
    let p_hot = [ParamValue::Int64(18)];
    let mut hot_sink = CountingSink::default();

    run_bench("e2e_warm_workspace_1row_hot_hit", 1, 200, 100, 200, || {
        let pb = ws.plan_builder(&[DataType::Int64]).expect("pb");
        let _ = pb.finish_node(&hot_root).expect("finish");
        let prep = engine.prepare_workspace(&mut ws).expect("prep");
        let mut run = prep.start_in_workspace(&mut ws, &p_hot).expect("start");
        let mut inp = Some(ResumeInput::Batch(ColumnBatch {
            columns: &cols,
            len: 1,
        }));
        loop {
            match run.resume(inp.take(), 64, &mut hot_sink).expect("resume") {
                Step::NeedPage(_) => {
                    inp = Some(ResumeInput::DecodedRows {
                        rows: Vec::new(),
                        eof: true,
                    });
                }
                Step::Yield => {}
                Step::Done => break,
                other => panic!("unexpected {other:?}"),
            }
        }
        run.recycle_into(&mut ws);
        black_box(hot_sink.rows)
    });

    run_join_group_lines();
}
