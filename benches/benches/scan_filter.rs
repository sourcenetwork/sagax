//! Real-life 100k-row `DFV\x01` document row pages vs zero-copy lent Arrow-style
//! `ColumnBatch` execution across 1%, 10%, and 50% selectivity filters + Cranelift JIT.

use std::sync::Arc;

use sagax::{
    BinaryOp, CacheConfig, CollectionId, ColumnBatch, ColumnBufferRef, DataChunk, DataType, Engine, ExecutionKnobs, Expr, FieldId,
    ParamValue, PlanBuilder, PlanNode, RowEntry, SimdTier, StandardDialect,
};
use sagax_benches::{
    DfvUserDataset, build_user_filter_plan, drive_column_batch, drive_dfv_pages, run_bench,
};

fn build_pure_i64_filter_plan() -> Vec<u8> {
    let mut buf = Vec::new();
    let root = PlanNode::Project {
        input: Box::new(PlanNode::Filter {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(1),
                projection: vec![FieldId(1), FieldId(4), FieldId(5)],
                reverse: false,
                include_meta: false,
            }),
            predicates: vec![
                Expr::Binary {
                    op: BinaryOp::Ge,
                    left: Box::new(Expr::Column(0)),
                    right: Box::new(Expr::Param(0)),
                },
                Expr::Binary {
                    op: BinaryOp::Lt,
                    left: Box::new(Expr::Column(1)),
                    right: Box::new(Expr::Param(1)),
                },
                Expr::Binary {
                    op: BinaryOp::Eq,
                    left: Box::new(Expr::Column(2)),
                    right: Box::new(Expr::Param(2)),
                },
            ],
        }),
        exprs: vec![Expr::Column(0), Expr::Column(1)],
    };
    let pb = PlanBuilder::new(
        &mut buf,
        &[DataType::Int64, DataType::Int64, DataType::Int64],
    )
    .expect("i64 filter plan init");
    let _ = pb.finish_node(&root).expect("i64 filter plan finish");
    buf
}

/// `age >= $0` over the user rows, emitting only columns the filter does not read.
fn build_full_pass_plan() -> Vec<u8> {
    let mut buf = Vec::new();
    let root = PlanNode::Project {
        input: Box::new(PlanNode::Filter {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(1),
                projection: vec![FieldId(0), FieldId(1), FieldId(2), FieldId(3), FieldId(6)],
                reverse: false,
                include_meta: false,
            }),
            predicates: vec![Expr::Binary {
                op: BinaryOp::Ge,
                left: Box::new(Expr::Column(1)),
                right: Box::new(Expr::Param(0)),
            }],
        }),
        exprs: vec![
            Expr::Column(0),
            Expr::Column(2),
            Expr::Column(3),
            Expr::Column(4),
        ],
    };
    let pb = PlanBuilder::new(&mut buf, &[DataType::Int64]).expect("full pass plan init");
    let _ = pb.finish_node(&root).expect("full pass plan finish");
    buf
}

fn main() {
    println!("=== sagax 100k real-life scan + filter + project benchmarks ===");
    let n = 100_000usize;
    let ds = DfvUserDataset::generate(n);
    let dialect = Arc::new(StandardDialect::new());

    let entries: Vec<RowEntry<'_>> = ds
        .encoded_rows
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
    let col_refs = ds.column_refs();

    let engine = Engine::builder()
        .catalog(Arc::clone(&ds.catalog) as Arc<dyn sagax::Catalog>)
        .dialect(Arc::clone(&dialect) as Arc<dyn sagax::Dialect>)
        .layouts(Arc::clone(&ds.layouts))
        .cache(
            CacheConfig::memory()
                .max_memory(32 * 1024 * 1024)
                .build()
                .expect("mem cache"),
        )
        .max_simd(SimdTier::Avx512)
        .knobs(ExecutionKnobs {
            chunk_cap: 1024,
            ..ExecutionKnobs::default()
        })
        .compile_policy(sagax::CompilePolicy::FirstRun)
        .force_jit_multi_filter(true)
        .build()
        .expect("build engine");

    let mut ws = engine.workspace();
    let doc_plan = build_user_filter_plan(0, 1, 2);
    let _ = engine.prepare(&mut ws, &doc_plan).expect("prepare doc");
    while engine.run_job() {}
    // Refresh after background add so `start` uses the shared cached record.
    let prepared_doc = engine.prepare(&mut ws, &doc_plan).expect("re-prepare doc");

    // Mixed Int64 + Float64 + String selectivity sweeps over DFV rows vs lent ColumnBatch:
    // ~1% selectivity: age >= 90 AND score >= 500 AND country == "US"
    // ~10% selectivity: age >= 18 AND score >= 0 AND country == "US"
    // ~50% selectivity: age >= 50 AND score >= 100 AND country != "XX" -> test eq "US" vs wide range.
    let cases = [
        ("sel_~1pct", 90i64, 500.0f64, "US"),
        ("sel_~10pct", 18i64, 0.0f64, "US"),
        ("sel_~45pct_scores_only", 63i64, 0.0f64, "DE"),
    ];

    for (label, min_age, min_score, country) in cases {
        let params = [
            ParamValue::Int64(min_age),
            ParamValue::Float64(min_score),
            ParamValue::String(country),
        ];

        let row_name: &'static str =
            Box::leak(format!("dfv_row_pages_100k_{label}").into_boxed_str());
        run_bench(row_name, n as u64, 2, 10, 1, || {
            let mut run = prepared_doc.start(&ws, &params).expect("start row run");
            let (cnt, chk) = drive_dfv_pages(&mut run, &entries, 1024);
            cnt ^ chk
        });

        let col_name: &'static str =
            Box::leak(format!("lent_col_batch_100k_{label}").into_boxed_str());
        run_bench(col_name, n as u64, 2, 10, 1, || {
            let mut run = prepared_doc.start(&ws, &params).expect("start col run");
            let (cnt, chk) = drive_column_batch(&mut run, &col_refs, n);
            cnt ^ chk
        });
    }

    // The same row-page runs through an engine that selects the generated layout walk
    // (measure_native), so the whole-run decode of the walk reads against the interpreter lines
    // above. The line checks that both tiers leave the same count and checksum first.
    let walk_engine = Engine::builder()
        .catalog(Arc::clone(&ds.catalog) as Arc<dyn sagax::Catalog>)
        .dialect(Arc::clone(&dialect) as Arc<dyn sagax::Dialect>)
        .layouts(Arc::clone(&ds.layouts))
        .cache(
            CacheConfig::memory()
                .max_memory(32 * 1024 * 1024)
                .build()
                .expect("walk cache"),
        )
        .knobs(ExecutionKnobs {
            chunk_cap: 1024,
            ..ExecutionKnobs::default()
        })
        .compile_policy(sagax::CompilePolicy::FirstRun)
        .measure_native(&[sagax::KernelClass::LayoutWalk])
        .build()
        .expect("walk engine");
    let mut wws = walk_engine.workspace();
    let _ = walk_engine.prepare(&mut wws, &doc_plan).expect("prepare walk");
    while walk_engine.run_job() {}
    let walk_prep = walk_engine.prepare(&mut wws, &doc_plan).expect("re-prepare walk");
    {
        let params = [
            ParamValue::Int64(18),
            ParamValue::Float64(0.0),
            ParamValue::String("US"),
        ];
        let mut warm = walk_prep.start(&wws, &params).expect("warm walk run");
        let _ = drive_dfv_pages(&mut warm, &entries, 1024);
    }
    while walk_engine.run_job() {}
    let walk_prep = walk_engine.prepare(&mut wws, &doc_plan).expect("walk with code");
    println!("layout walk active: {}", walk_prep.has_native_code());
    {
        let params = [
            ParamValue::Int64(18),
            ParamValue::Float64(0.0),
            ParamValue::String("US"),
        ];
        let mut a = prepared_doc.start(&ws, &params).expect("interpreter run");
        let mut b = walk_prep.start(&wws, &params).expect("walk run");
        assert_eq!(
            drive_dfv_pages(&mut a, &entries, 1024),
            drive_dfv_pages(&mut b, &entries, 1024),
            "the walk tier disagrees with the engine without it"
        );
    }
    run_bench("dfv_row_pages_100k_sel_~10pct_layout_walk", n as u64, 2, 10, 1, || {
        let params = [
            ParamValue::Int64(18),
            ParamValue::Float64(0.0),
            ParamValue::String("US"),
        ];
        let mut run = walk_prep.start(&wws, &params).expect("start walk run");
        let (cnt, chk) = drive_dfv_pages(&mut run, &entries, 1024);
        cnt ^ chk
    });

    // Pure Int64 3-predicate short-circuiting MultiFilter: Interpreter SIMD vs Cranelift Native.
    let i64_plan = build_pure_i64_filter_plan();
    let interp_engine = Engine::builder()
        .catalog(Arc::clone(&ds.catalog) as Arc<dyn sagax::Catalog>)
        .dialect(Arc::clone(&dialect) as Arc<dyn sagax::Dialect>)
        .layouts(Arc::clone(&ds.layouts))
        .cache(
            CacheConfig::memory()
                .max_memory(32 * 1024 * 1024)
                .load_mode(sagax::LoadMode::InterpreterOnly)
                .build()
                .expect("interp cache"),
        )
        .build()
        .expect("interp engine");
    let mut iws = interp_engine.workspace();
    let interp_prep = interp_engine.prepare(&mut iws, &i64_plan).expect("prep");
    while interp_engine.run_job() {}
    let i64_params = [
        ParamValue::Int64(30),
        ParamValue::Int64(50),
        ParamValue::Int64(3),
    ];

    run_bench(
        "col_batch_100k_3pred_i64_simd_interp",
        n as u64,
        3,
        15,
        1,
        || {
            let mut run = interp_prep.start(&iws, &i64_params).expect("start interp");
            let (cnt, chk) = drive_column_batch(&mut run, &col_refs, n);
            cnt ^ chk
        },
    );

    // Trigger Cranelift compilation via run_job on `engine` (compile_policy = FirstRun).
    let _ = engine.prepare(&mut ws, &i64_plan).expect("jit prep");
    while engine.run_job() {}
    let mut jit_prep = engine.prepare(&mut ws, &i64_plan).expect("jit prep2");
    {
        let mut warmup_run = jit_prep.start(&ws, &i64_params).expect("warmup jit");
        let _ = drive_column_batch(&mut warmup_run, &col_refs, n);
    }
    while engine.run_job() {}
    jit_prep = engine.prepare(&mut ws, &i64_plan).expect("jit prep3");
    println!(
        "cranelift native MultiFilter active: {}",
        jit_prep.has_native_code()
    );

    run_bench(
        "col_batch_100k_3pred_i64_cranelift_native",
        n as u64,
        3,
        15,
        1,
        || {
            let mut run = jit_prep.start(&ws, &i64_params).expect("start jit");
            let (cnt, chk) = drive_column_batch(&mut run, &col_refs, n);
            cnt ^ chk
        },
    );

    // Every row passes and every emitted column is decoded after the filter: what deferring
    // the decode costs when it saves nothing.
    let full_plan = build_full_pass_plan();
    let _ = engine.prepare(&mut ws, &full_plan).expect("prepare full pass");
    while engine.run_job() {}
    let full_prep = engine
        .prepare(&mut ws, &full_plan)
        .expect("re-prepare full pass");
    let full_params = [ParamValue::Int64(18)];

    run_bench(
        "dfv_row_pages_100k_sel_100pct_late_cols",
        n as u64,
        2,
        10,
        1,
        || {
            let mut run = full_prep.start(&ws, &full_params).expect("start full rows");
            let (cnt, chk) = drive_dfv_pages(&mut run, &entries, 1024);
            cnt ^ chk
        },
    );

    run_bench(
        "lent_col_batch_100k_sel_100pct_late_cols",
        n as u64,
        2,
        10,
        1,
        || {
            let mut run = full_prep.start(&ws, &full_params).expect("start full cols");
            let (cnt, chk) = drive_column_batch(&mut run, &col_refs, n);
            cnt ^ chk
        },
    );

    // Binding a lent Utf8 column of 8,192 rows through the public batch path.
    let rows = 8_192usize;
    for (name, lens) in [
        ("lent_utf8_bind_8192_rows_12_byte_values", &[12usize][..]),
        ("lent_utf8_bind_8192_rows_40_byte_values", &[40usize][..]),
        ("lent_utf8_bind_8192_rows_mixed_values", &[3usize, 12, 40, 7][..]),
    ] {
        let mut offsets = vec![0i32];
        (0..rows).for_each(|i| offsets.push(offsets[i] + lens[i % lens.len()] as i32));
        let data: Vec<u8> = (0..offsets[rows] as usize).map(|i| b'a' + (i % 26) as u8).collect();
        let cols = [(
            FieldId(0),
            ColumnBufferRef::Utf8 {
                offsets: &offsets,
                data: &data,
                validity: &[],
            },
        )];
        let batch = ColumnBatch {
            columns: &cols,
            len: rows,
        };
        let mut chunk = DataChunk::with_schema(&[DataType::String], rows);
        run_bench(name, rows as u64, 2, 10, 50, || {
            // SAFETY: the buffers outlive the chunk and the data is ASCII.
            unsafe { batch.bind_range(&[FieldId(0)], 0, rows, &mut chunk) }.expect("bind utf8");
            chunk.row_count as u64
        });
    }
}
