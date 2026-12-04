//! End-to-end query workload benchmarks across `Engine`, `Workspace`, blocking
//! operators (`GROUP BY`, `HashJoin`, `TopK`), and warm 1-row hot cache hits.

use core::hint::black_box;
use std::sync::Arc;

use sagax::{
    AggSpec, AggregateKind, CacheConfig, CollectionId, CollectionSchema, ColumnBatch,
    ColumnBufferRef, DataType, Engine, Expr, FieldId, FieldSchema, JoinKind, MemoryCatalog,
    NullOrder, ParamValue, PlanNode, PlanSpec, ResumeInput, RowSink, ScalarValue, SimdTier,
    SinkStatus, SortDir, SortKeySpec, StandardDialect, Step, encode_plan,
};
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
    let mut prep = eng.prepare(ws, plan_bytes).expect("prepare");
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

fn main() {
    println!("=== sagax end-to-end Engine + Workspace workload benchmarks ===");
    let n_main = 10_000usize;
    let n_build = 2_000usize;

    let mut cat = MemoryCatalog::new(1);
    cat.insert_collection(CollectionSchema {
        id: CollectionId(1),
        name: "events".to_owned(),
        fields: vec![
            FieldSchema {
                id: FieldId(0),
                name: "id".to_owned(),
                data_type: DataType::Int64,
                nullable: false,
            },
            FieldSchema {
                id: FieldId(1),
                name: "grp".to_owned(),
                data_type: DataType::Int64,
                nullable: false,
            },
            FieldSchema {
                id: FieldId(2),
                name: "val".to_owned(),
                data_type: DataType::Int64,
                nullable: false,
            },
        ],
    });
    cat.insert_collection(CollectionSchema {
        id: CollectionId(2),
        name: "dim".to_owned(),
        fields: vec![
            FieldSchema {
                id: FieldId(10),
                name: "grp".to_owned(),
                data_type: DataType::Int64,
                nullable: false,
            },
            FieldSchema {
                id: FieldId(11),
                name: "weight".to_owned(),
                data_type: DataType::Int64,
                nullable: false,
            },
        ],
    });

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
                AggSpec {
                    kind: AggregateKind::Count,
                    expr: None,
                    filter: None,
                },
                AggSpec {
                    kind: AggregateKind::Sum,
                    expr: Some(Expr::Column(2)),
                    filter: None,
                },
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
        (
            FieldId(0),
            ColumnBufferRef::Int64 {
                values: &c0,
                validity: &[],
            },
        ),
        (
            FieldId(2),
            ColumnBufferRef::Int64 {
                values: &c2,
                validity: &[],
            },
        ),
    ];
    let p_hot = [ParamValue::Int64(18)];
    let mut hot_sink = CountingSink::default();

    run_bench("e2e_warm_workspace_1row_hot_hit", 1, 200, 100, 200, || {
        let pb = ws.plan_builder(&[DataType::Int64]).expect("pb");
        let _ = pb.finish_node(&hot_root).expect("finish");
        let mut prep = engine.prepare_workspace(&mut ws).expect("prep");
        let mut run = prep.start_in_workspace(&mut ws, &p_hot).expect("start");
        let mut fed = false;
        let mut current: Option<ColumnBatch<'_>> = None;
        loop {
            match run
                .resume(current.map(ResumeInput::Batch), 64, &mut hot_sink)
                .expect("resume")
            {
                Step::NeedPage(_) => {
                    current = Some(ColumnBatch {
                        columns: &cols,
                        len: usize::from(!fed),
                    });
                    fed = true;
                }
                Step::Yield => {}
                Step::Done => break,
                other => panic!("unexpected {other:?}"),
            }
        }
        run.recycle_into(&mut ws);
        black_box(hot_sink.rows)
    });
}
