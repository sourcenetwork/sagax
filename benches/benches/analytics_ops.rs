//! Real-life blocking analytical operator benchmarks:
//! - 50k-row `GROUP BY` (1,000 groups, `COUNT` + `SUM` + `AVG`)
//! - 50k x 10k `HashJoin` build + probe
//! - 50k-row full `Sort` vs bounded `TopK (LIMIT 50)`

use std::sync::Arc;

use sagax::{
    AggSpec, AggregateKind, CacheConfig, CollectionId, CollectionSchema, ColumnBufferRef, DataType,
    Engine, ExecutionKnobs, Expr, FieldId, FieldSchema, JoinKind, MemoryCatalog, MemorySpillStore,
    NativeHooks, NullOrder, ParamValue, PipelineDriver, PlanLowerer, PlanNode, PlanSpec,
    ScalarValue, SimdTable, SimdTier, SortDir, SortKeySpec, StandardDialect, UnlimitedLedger,
};
use sagax_benches::{FastRng, drive_column_batches, drive_decoded_pages, run_bench};

fn main() {
    println!("=== sagax blocking analytics benchmarks (50k rows) ===");
    let n_orders = 50_000usize;
    let n_customers = 10_000usize;

    let mut cat = MemoryCatalog::new(1);
    cat.insert_collection(CollectionSchema {
        id: CollectionId(1),
        name: "orders".to_owned(),
        fields: vec![
            FieldSchema {
                id: FieldId(0),
                name: "cust_id".to_owned(),
                data_type: DataType::Int64,
                nullable: false,
            },
            FieldSchema {
                id: FieldId(1),
                name: "dept".to_owned(),
                data_type: DataType::Int64,
                nullable: false,
            },
            FieldSchema {
                id: FieldId(2),
                name: "amount".to_owned(),
                data_type: DataType::Float64,
                nullable: false,
            },
        ],
    });
    cat.insert_collection(CollectionSchema {
        id: CollectionId(2),
        name: "customers".to_owned(),
        fields: vec![
            FieldSchema {
                id: FieldId(0),
                name: "cust_id".to_owned(),
                data_type: DataType::Int64,
                nullable: false,
            },
            FieldSchema {
                id: FieldId(1),
                name: "tier".to_owned(),
                data_type: DataType::Int64,
                nullable: false,
            },
        ],
    });

    let mut rng = FastRng::new(0xBEEF_CAFE_2026);
    let orders: Vec<Vec<ScalarValue>> = (0..n_orders)
        .map(|_| {
            vec![
                ScalarValue::Int64(rng.bound(n_customers) as i64),
                ScalarValue::Int64(rng.bound(1_000) as i64),
                ScalarValue::Float64(((rng.bound(50_000) as f64) * 0.01).round()),
            ]
        })
        .collect();
    let customers: Vec<Vec<ScalarValue>> = (0..n_customers)
        .map(|i| {
            vec![
                ScalarValue::Int64(i as i64),
                ScalarValue::Int64((i % 5) as i64),
            ]
        })
        .collect();

    let dialect = Arc::new(StandardDialect::new());
    let layouts = Arc::new(sagax::LayoutRegistry::new());
    let ledger: Arc<dyn sagax::Ledger> = Arc::new(UnlimitedLedger::new());
    let spill: Arc<dyn sagax::SpillStore> = Arc::new(MemorySpillStore::new());
    let simd = SimdTable::detect(SimdTier::Avx512);

    // 1. 50k-row GROUP BY dept (1,000 groups, 3 aggregates).
    let group_plan = PlanSpec {
        param_types: vec![],
        root: PlanNode::Aggregate {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(1),
                projection: vec![FieldId(1), FieldId(2)],
                reverse: false,
                include_meta: false,
            }),
            group_by: vec![Expr::Column(0)],
            aggs: vec![
                AggSpec {
                    kind: AggregateKind::Count,
                    expr: None,
                    filter: None,
                },
                AggSpec {
                    kind: AggregateKind::Sum,
                    expr: Some(Expr::Column(1)),
                    filter: None,
                },
                AggSpec {
                    kind: AggregateKind::Avg,
                    expr: Some(Expr::Column(1)),
                    filter: None,
                },
            ],
            keep_group_members: false,
        },
    };
    let group_proj: Vec<Vec<ScalarValue>> = orders
        .iter()
        .map(|r| vec![r[1].clone(), r[2].clone()])
        .collect();
    let group_prog = Arc::new(PlanLowerer::lower(&group_plan, &cat, &*dialect).expect("lower gb"));
    run_bench(
        "agg_groupby_50k_rows_1k_groups_3aggs",
        n_orders as u64,
        2,
        10,
        1,
        || {
            let mut drv = PipelineDriver::new(
                Arc::clone(&group_prog),
                &[],
                Arc::clone(&dialect) as Arc<dyn sagax::Dialect>,
                Arc::clone(&layouts),
                None,
                Arc::clone(&ledger),
                Arc::clone(&spill),
                simd,
                ExecutionKnobs::default(),
                NativeHooks::default(),
                64 * 1024 * 1024,
            )
            .expect("gb drv");
            let (cnt, chk) = drive_decoded_pages(&mut drv, &[&group_proj], 2048);
            cnt ^ chk
        },
    );

    // 2. 50k x 10k HashJoin build + probe.
    let join_plan = PlanSpec {
        param_types: vec![],
        root: PlanNode::HashJoin {
            left: Box::new(PlanNode::Scan {
                collection: CollectionId(1),
                projection: vec![FieldId(0), FieldId(1), FieldId(2)],
                reverse: false,
                include_meta: false,
            }),
            right: Box::new(PlanNode::Scan {
                collection: CollectionId(2),
                projection: vec![FieldId(0), FieldId(1)],
                reverse: false,
                include_meta: false,
            }),
            left_keys: vec![Expr::Column(0)],
            right_keys: vec![Expr::Column(0)],
            on_filter: None,
            kind: JoinKind::Inner,
        },
    };
    let join_prog = Arc::new(PlanLowerer::lower(&join_plan, &cat, &*dialect).expect("lower hj"));
    run_bench(
        "hash_join_50k_orders_x_10k_customers",
        n_orders as u64,
        2,
        10,
        1,
        || {
            let mut drv = PipelineDriver::new(
                Arc::clone(&join_prog),
                &[],
                Arc::clone(&dialect) as Arc<dyn sagax::Dialect>,
                Arc::clone(&layouts),
                None,
                Arc::clone(&ledger),
                Arc::clone(&spill),
                simd,
                ExecutionKnobs::default(),
                NativeHooks::default(),
                64 * 1024 * 1024,
            )
            .expect("hj drv");
            let (cnt, chk) = drive_decoded_pages(&mut drv, &[&orders, &customers], 2048);
            cnt ^ chk
        },
    );

    // 3. 50k full Sort vs TopK (LIMIT 50).
    let sort_plan = PlanSpec {
        param_types: vec![],
        root: PlanNode::Sort {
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
            prefix_sorted_len: 0,
        },
    };
    let sort_prog = Arc::new(PlanLowerer::lower(&sort_plan, &cat, &*dialect).expect("lower sort"));
    run_bench("sort_full_50k_rows_desc", n_orders as u64, 2, 8, 1, || {
        let mut drv = PipelineDriver::new(
            Arc::clone(&sort_prog),
            &[],
            Arc::clone(&dialect) as Arc<dyn sagax::Dialect>,
            Arc::clone(&layouts),
            None,
            Arc::clone(&ledger),
            Arc::clone(&spill),
            simd,
            ExecutionKnobs::default(),
            NativeHooks::default(),
            64 * 1024 * 1024,
        )
        .expect("sort drv");
        let (cnt, chk) = drive_decoded_pages(&mut drv, &[&orders], 2048);
        cnt ^ chk
    });

    let topk_plan = PlanSpec {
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
    };
    let topk_prog = Arc::new(PlanLowerer::lower(&topk_plan, &cat, &*dialect).expect("lower topk"));
    let topk_params = [ParamValue::Int64(50), ParamValue::Int64(0)];
    run_bench(
        "topk_50k_rows_limit_50_desc",
        n_orders as u64,
        2,
        10,
        1,
        || {
            let mut drv = PipelineDriver::new(
                Arc::clone(&topk_prog),
                &topk_params,
                Arc::clone(&dialect) as Arc<dyn sagax::Dialect>,
                Arc::clone(&layouts),
                None,
                Arc::clone(&ledger),
                Arc::clone(&spill),
                simd,
                ExecutionKnobs::default(),
                NativeHooks::default(),
                64 * 1024 * 1024,
            )
            .expect("topk drv");
            let (cnt, chk) = drive_decoded_pages(&mut drv, &[&orders], 2048);
            cnt ^ chk
        },
    );

    // Top-k over lent column batches: many 8,192-row pages, nearly every row rejected by the heap.
    let n_lent = 1_000_000usize;
    let page_rows = 8_192usize;
    let mut lent_cat = MemoryCatalog::new(1);
    lent_cat.insert_collection(CollectionSchema {
        id: CollectionId(3),
        name: "wide".to_owned(),
        fields: [
            DataType::Int64,
            DataType::Int64,
            DataType::Float64,
            DataType::Int64,
        ]
        .into_iter()
        .enumerate()
        .map(|(i, data_type)| FieldSchema {
            id: FieldId(i as u32),
            name: format!("c{i}"),
            data_type,
            nullable: false,
        })
        .collect(),
    });
    let mut rng = FastRng::new(0x709C_2026);
    let c0: Vec<i64> = (0..n_lent).map(|_| rng.bound(1_000_000) as i64).collect();
    let c1: Vec<i64> = (0..n_lent).map(|_| rng.bound(1_000) as i64).collect();
    let c2: Vec<f64> = (0..n_lent)
        .map(|_| rng.bound(1_000_000_000) as f64 * 0.01)
        .collect();
    let c3: Vec<i64> = (0..n_lent).map(|_| rng.bound(100) as i64).collect();
    let page_cols: Vec<[(FieldId, ColumnBufferRef<'_>); 4]> = (0..n_lent.div_ceil(page_rows))
        .map(|p| {
            let r = p * page_rows..((p + 1) * page_rows).min(n_lent);
            [
                (
                    FieldId(0),
                    ColumnBufferRef::Int64 {
                        values: &c0[r.clone()],
                        validity: &[],
                    },
                ),
                (
                    FieldId(1),
                    ColumnBufferRef::Int64 {
                        values: &c1[r.clone()],
                        validity: &[],
                    },
                ),
                (
                    FieldId(2),
                    ColumnBufferRef::Float64 {
                        values: &c2[r.clone()],
                        validity: &[],
                    },
                ),
                (
                    FieldId(3),
                    ColumnBufferRef::Int64 {
                        values: &c3[r],
                        validity: &[],
                    },
                ),
            ]
        })
        .collect();
    let pages: Vec<(&[(FieldId, ColumnBufferRef<'_>)], usize)> = page_cols
        .iter()
        .enumerate()
        .map(|(p, cols)| (&cols[..], page_rows.min(n_lent - p * page_rows)))
        .collect();
    let lent_root = PlanNode::TopK {
        input: Box::new(PlanNode::Scan {
            collection: CollectionId(3),
            projection: (0..4).map(FieldId).collect(),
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
    };
    let engine = Engine::builder()
        .catalog(Arc::new(lent_cat) as Arc<dyn sagax::Catalog>)
        .dialect(Arc::clone(&dialect) as Arc<dyn sagax::Dialect>)
        .layouts(Arc::clone(&layouts))
        .cache(
            CacheConfig::memory()
                .max_memory(32 * 1024 * 1024)
                .build()
                .expect("mem cache"),
        )
        .max_simd(SimdTier::Avx512)
        .build()
        .expect("build engine");
    let mut ws = engine.workspace();
    let plan_bytes = ws
        .plan_builder(&[DataType::Int64, DataType::Int64])
        .expect("plan builder")
        .finish_node(&lent_root)
        .expect("finish plan")
        .as_bytes()
        .to_vec();
    let _ = engine
        .prepare(&mut ws, &plan_bytes)
        .expect("prepare lent topk");
    while engine.run_job() {}
    let mut prepared = engine
        .prepare(&mut ws, &plan_bytes)
        .expect("re-prepare lent topk");
    let lent_params = [ParamValue::Int64(50), ParamValue::Int64(0)];
    {
        let mut run = prepared.start(&ws, &lent_params).expect("start lent topk");
        let (cnt, _) = drive_column_batches(&mut run, &pages);
        assert_eq!(cnt, 50, "lent top-k must emit exactly the limit");
    }
    run_bench(
        "topk_lent_batches_1m_rows_limit_50_desc",
        n_lent as u64,
        2,
        10,
        1,
        || {
            let mut run = prepared.start(&ws, &lent_params).expect("start lent topk");
            let (cnt, chk) = drive_column_batches(&mut run, &pages);
            cnt ^ chk
        },
    );
}
