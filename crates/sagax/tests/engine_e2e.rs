use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;

use sagax::{
    BinaryOp, CacheConfig, CappedLedger, CollectionId, CollectionSchema, ColumnBatch,
    ColumnBufferRef, DataType, Engine, Expr, FieldEncoding, FieldId, FieldSchema, JobNotifier,
    LayoutEncoder, LayoutEncoding, LayoutField, LayoutId, LayoutRegistry, LayoutSpec,
    MemoryCatalog, MemoryRowSink, ParamValue, PlanNode, ResumeInput, RowEntry, RowPage,
    ScalarValue, StandardDialect, Step, TaggedPartHeader,
};

struct RecordingNotifier {
    nudges: AtomicUsize,
}

impl JobNotifier for RecordingNotifier {
    fn nudge(&self) {
        self.nudges.fetch_add(1, Ordering::Relaxed);
    }
}

fn setup_engine(dir: &std::path::Path) -> (Engine, LayoutSpec) {
    let mut cat = MemoryCatalog::new(1);
    cat.insert_collection(CollectionSchema {
        id: CollectionId(1),
        name: "users".to_owned(),
        fields: vec![
            FieldSchema {
                id: FieldId(0),
                name: "id".to_owned(),
                data_type: DataType::String,
                nullable: false,
            },
            FieldSchema {
                id: FieldId(1),
                name: "age".to_owned(),
                data_type: DataType::Int64,
                nullable: true,
            },
        ],
    });
    let layout = LayoutSpec {
        id: LayoutId::CollectionValue(CollectionId(1)),
        encoding: LayoutEncoding::TaggedPartList(TaggedPartHeader {
            magic: b"DFV\x01".to_vec(),
            has_priority: true,
            has_name: false,
        }),
        fields: vec![
            LayoutField {
                field_id: FieldId(0),
                wire_tag: 1,
                data_type: DataType::String,
                encoding: FieldEncoding::LengthPrefixedString,
            },
            LayoutField {
                field_id: FieldId(1),
                wire_tag: 2,
                data_type: DataType::Int64,
                encoding: FieldEncoding::VarIntSigned,
            },
        ],
    };
    let mut reg = LayoutRegistry::new();
    reg.register(layout.clone());

    let cfg = CacheConfig::dir(dir)
        .segment_size(32 * 1024)
        .max_bytes(4 * 32 * 1024)
        .max_memory(1024 * 1024)
        .build()
        .unwrap();

    let engine = Engine::builder()
        .catalog(Arc::new(cat))
        .dialect(Arc::new(StandardDialect::new()))
        .layouts(Arc::new(reg))
        .ledger(Arc::new(CappedLedger::new(16 * 1024 * 1024)))
        .jobs(Arc::new(RecordingNotifier {
            nudges: AtomicUsize::new(0),
        }))
        .cache(cfg)
        .compile_policy(sagax::CompilePolicy::FirstRun)
        .build()
        .unwrap();

    (engine, layout)
}

#[test]
fn plan_reuse_across_values_and_row_vs_column_parity() {
    let dir = std::env::temp_dir().join(format!("sagax_e2e_reuse_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let (engine, layout) = setup_engine(&dir);

    let mut ws = engine.workspace();
    let plan_node = PlanNode::Filter {
        input: Box::new(PlanNode::Scan {
            collection: CollectionId(1),
            projection: vec![FieldId(0), FieldId(1)],
            reverse: false,
            include_meta: false,
        }),
        predicates: vec![Expr::Binary {
            op: BinaryOp::Gt,
            left: Box::new(Expr::Column(1)),
            right: Box::new(Expr::Param(0)),
        }],
    };
    let builder = ws.plan_builder(&[DataType::Int64]).unwrap();
    let _ = builder.finish_node(&plan_node).unwrap();
    let plan_bytes = ws.plan_bytes().to_vec();

    // First prepare misses and queues AddRecord; run_job inserts it.
    let p1 = engine.prepare(&mut ws, &plan_bytes).unwrap();
    while engine.run_job() {}

    // Second prepare hits the exact same shared record!
    let p2 = engine.prepare(&mut ws, &plan_bytes).unwrap();
    assert_eq!(ws.metrics().hits, 1);

    let mut r0 = Vec::new();
    let mut r1 = Vec::new();
    LayoutEncoder::encode_row(
        &layout,
        &[ScalarValue::String("a".to_owned()), ScalarValue::Int64(15)],
        &mut r0,
    )
    .unwrap();
    LayoutEncoder::encode_row(
        &layout,
        &[ScalarValue::String("b".to_owned()), ScalarValue::Int64(30)],
        &mut r1,
    )
    .unwrap();

    // Execute with param=20 on RowPage.
    let mut run1 = p1.start(&ws, &[ParamValue::Int64(20)]).unwrap();
    let mut sink1 = MemoryRowSink::new();
    assert!(matches!(
        run1.resume(None, 100, &mut sink1).unwrap(),
        Step::NeedPage(_)
    ));
    let entries = [
        RowEntry {
            key: &[],
            value: &r0,
            doc_id: None,
            deleted: false,
            version: 1,
        },
        RowEntry {
            key: &[],
            value: &r1,
            doc_id: None,
            deleted: false,
            version: 2,
        },
    ];
    assert!(matches!(
        run1.resume(
            Some(ResumeInput::Page(RowPage {
                page_id: 1,
                entries: &entries
            })),
            100,
            &mut sink1
        )
        .unwrap(),
        Step::NeedPage(_)
    ));
    assert!(matches!(
        run1.resume(
            Some(ResumeInput::DecodedRows {
                rows: Vec::new(),
                eof: true
            }),
            100,
            &mut sink1
        )
        .unwrap(),
        Step::Done
    ));
    assert_eq!(
        sink1.rows,
        vec![vec![
            ScalarValue::String("b".to_owned()),
            ScalarValue::Int64(30)
        ]]
    );

    // Drain background compile job triggered by run1!
    while engine.run_job() {}

    // Execute same plan with different parameter (param=10) on lent ColumnBatch!
    let mut run2 = p2.start(&ws, &[ParamValue::Int64(10)]).unwrap();
    let mut sink2 = MemoryRowSink::new();
    assert!(matches!(
        run2.resume(None, 100, &mut sink2).unwrap(),
        Step::NeedPage(_)
    ));
    let offsets = [0i32, 1, 2];
    let ages = [15i64, 30];
    let cols = [
        (
            FieldId(0),
            ColumnBufferRef::Utf8 {
                offsets: &offsets,
                data: b"ab",
                validity: &[],
            },
        ),
        (
            FieldId(1),
            ColumnBufferRef::Int64 {
                values: &ages,
                validity: &[],
            },
        ),
    ];
    let batch = ColumnBatch {
        columns: &cols,
        len: 2,
    };
    assert!(matches!(
        run2.resume(Some(ResumeInput::Batch(batch)), 100, &mut sink2)
            .unwrap(),
        Step::NeedPage(_)
    ));
    assert!(matches!(
        run2.resume(
            Some(ResumeInput::DecodedRows {
                rows: Vec::new(),
                eof: true
            }),
            100,
            &mut sink2
        )
        .unwrap(),
        Step::Done
    ));
    assert_eq!(sink2.rows.len(), 2);

    drop(run2);
    drop(run1);
    drop(p2);
    drop(p1);
    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn multi_worker_concurrent_prepare_and_job_execution() {
    let dir = std::env::temp_dir().join(format!("sagax_e2e_mt_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let (engine, _) = setup_engine(&dir);

    let stop = Arc::new(AtomicBool::new(false));
    let job_engine = engine.clone();
    let stop_flag = Arc::clone(&stop);
    let bg = thread::spawn(move || {
        while !stop_flag.load(Ordering::Acquire) {
            if !job_engine.run_job() {
                thread::yield_now();
            }
        }
        while job_engine.run_job() {}
    });

    let mut ws = engine.workspace();
    let plan_node = PlanNode::Scan {
        collection: CollectionId(1),
        projection: vec![FieldId(0), FieldId(1)],
        reverse: false,
        include_meta: false,
    };
    ws.plan_builder(&[])
        .unwrap()
        .finish_node(&plan_node)
        .unwrap();
    let plan_bytes = Arc::new(ws.plan_bytes().to_vec());

    let mut workers = Vec::new();
    for _ in 0..8 {
        let eng = engine.clone();
        let pb = Arc::clone(&plan_bytes);
        workers.push(thread::spawn(move || {
            let mut w = eng.workspace();
            for _ in 0..50 {
                let prep = eng.prepare(&mut w, &pb).unwrap();
                let mut run = prep.start(&w, &[]).unwrap();
                let mut sink = MemoryRowSink::new();
                let _ = run.resume(None, 100, &mut sink).unwrap();
                let _ = run
                    .resume(
                        Some(ResumeInput::DecodedRows {
                            rows: vec![vec![
                                ScalarValue::String("x".to_owned()),
                                ScalarValue::Int64(1),
                            ]],
                            eof: true,
                        }),
                        100,
                        &mut sink,
                    )
                    .unwrap();
                assert_eq!(sink.rows.len(), 1);
            }
        }));
    }
    for w in workers {
        w.join().unwrap();
    }
    stop.store(true, Ordering::Release);
    bg.join().unwrap();

    // Exactly 1 record in the shared index for that plan!
    assert_eq!(engine.metrics().cache.index_len, 1);
    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
}

/// `SELECT age WHERE age > $0` over a nullable `Int64` column, native filter forced.
#[cfg(feature = "jit")]
fn filter_engine(dir: &std::path::Path) -> Engine {
    let mut cat = MemoryCatalog::new(1);
    cat.insert_collection(CollectionSchema {
        id: CollectionId(1),
        name: "users".to_owned(),
        fields: vec![FieldSchema {
            id: FieldId(1),
            name: "age".to_owned(),
            data_type: DataType::Int64,
            nullable: true,
        }],
    });
    Engine::builder()
        .catalog(Arc::new(cat))
        .dialect(Arc::new(StandardDialect::new()))
        .cache(
            CacheConfig::dir(dir)
                .segment_size(32 * 1024)
                .max_bytes(4 * 32 * 1024)
                .max_memory(1024 * 1024)
                .build()
                .unwrap(),
        )
        .compile_policy(sagax::CompilePolicy::FirstRun)
        .force_jit_multi_filter(true)
        .build()
        .unwrap()
}

/// Run the filter plan over one column and return the rows it emits, and whether the prepared
/// plan had native code when it started.
#[cfg(feature = "jit")]
fn filter_rows(engine: &Engine, values: &[i64], validity: &[u8]) -> (Vec<Vec<ScalarValue>>, bool) {
    let mut ws = engine.workspace();
    let node = PlanNode::Filter {
        input: Box::new(PlanNode::Scan {
            collection: CollectionId(1),
            projection: vec![FieldId(1)],
            reverse: false,
            include_meta: false,
        }),
        predicates: vec![Expr::Binary {
            op: BinaryOp::Gt,
            left: Box::new(Expr::Column(0)),
            right: Box::new(Expr::Param(0)),
        }],
    };
    ws.plan_builder(&[DataType::Int64])
        .unwrap()
        .finish_node(&node)
        .unwrap();
    let bytes = ws.plan_bytes().to_vec();
    let prepared = engine.prepare(&mut ws, &bytes).unwrap();
    let native = prepared.has_native_code();
    let mut run = prepared.start(&ws, &[ParamValue::Int64(20)]).unwrap();
    let mut sink = MemoryRowSink::new();
    assert!(matches!(
        run.resume(None, 1000, &mut sink).unwrap(),
        Step::NeedPage(_)
    ));
    let cols = [(FieldId(1), ColumnBufferRef::Int64 { values, validity })];
    let batch = ColumnBatch {
        columns: &cols,
        len: values.len(),
    };
    assert!(matches!(
        run.resume(Some(ResumeInput::Batch(batch)), 1000, &mut sink)
            .unwrap(),
        Step::NeedPage(_)
    ));
    assert!(matches!(
        run.resume(
            Some(ResumeInput::DecodedRows {
                rows: Vec::new(),
                eof: true
            }),
            1000,
            &mut sink
        )
        .unwrap(),
        Step::Done
    ));
    (sink.rows, native)
}

#[cfg(feature = "jit")]
#[test]
fn a_placed_filter_kernel_stored_and_loaded_again_matches_the_interpreter() {
    let dir = std::env::temp_dir().join(format!("sagax_e2e_placed_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let values: Vec<i64> = (0..77).map(|i| (i * 7) % 41).collect();
    // Every fifth row is NULL.
    let mut validity = vec![0xFFu8; values.len().div_ceil(8)];
    (0..values.len())
        .filter(|i| i % 5 == 0)
        .for_each(|i| validity[i / 8] &= !(1 << (i % 8)));

    // The first run misses and is interpreted: its rows are the reference.
    let engine = filter_engine(&dir);
    let (want_all, native) = filter_rows(&engine, &values, &[]);
    assert!(!native, "the first run is interpreted");
    let (want_null, _) = filter_rows(&engine, &values, &validity);
    assert!(want_null.len() < want_all.len() && !want_null.is_empty());

    let warm = |engine: &Engine| {
        for _ in 0..200 {
            while engine.run_job() {}
            if filter_rows(engine, &values, &[]).1 {
                return;
            }
        }
        panic!("the plan never got native code");
    };
    warm(&engine);
    assert_eq!(filter_rows(&engine, &values, &[]).0, want_all);
    assert_eq!(filter_rows(&engine, &values, &validity).0, want_null);
    drop(engine);

    // A new engine on the same directory gets the stored code back.
    let engine = filter_engine(&dir);
    warm(&engine);
    assert_eq!(filter_rows(&engine, &values, &[]).0, want_all);
    assert_eq!(filter_rows(&engine, &values, &validity).0, want_null);
    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
}
