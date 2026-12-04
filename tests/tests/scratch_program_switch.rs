//! One workspace (one `DriverScratch`) runs different programs back to back; the pooled chunks and
//! cached projections must follow the program, not the address it happens to sit at.

use std::sync::Arc;

use sagax::{
    CacheConfig, CollectionId, CollectionSchema, DataType, Engine, Expr, FieldId, FieldSchema,
    MemoryCatalog, MemoryRowSink, PlanNode, ResumeInput, ScalarValue, StandardDialect, Step,
    Workspace,
};

fn engine() -> Engine {
    let mut catalog = MemoryCatalog::new(1);
    catalog.insert_collection(CollectionSchema {
        id: CollectionId(9),
        name: "Docs".to_owned(),
        fields: vec![
            FieldSchema {
                id: FieldId(1),
                name: "age".to_owned(),
                data_type: DataType::Int64,
                nullable: true,
            },
            FieldSchema {
                id: FieldId(2),
                name: "name".to_owned(),
                data_type: DataType::String,
                nullable: true,
            },
        ],
    });
    Engine::builder()
        .catalog(Arc::new(catalog))
        .dialect(Arc::new(StandardDialect::new()))
        .cache(
            CacheConfig::memory()
                .max_memory(1 << 20)
                .load_mode(sagax::LoadMode::InterpreterOnly)
                .build()
                .unwrap(),
        )
        .build()
        .unwrap()
}

fn plan(exprs: Vec<Expr>) -> PlanNode {
    PlanNode::Project {
        input: Box::new(PlanNode::Scan {
            collection: CollectionId(9),
            projection: vec![FieldId(1), FieldId(2)],
            reverse: false,
            include_meta: false,
        }),
        exprs,
    }
}

fn run(engine: &Engine, ws: &mut Workspace, root: &PlanNode) -> Vec<Vec<ScalarValue>> {
    let pb = ws.plan_builder(&[]).unwrap();
    let _ = pb.finish_node(root).unwrap();
    let prepared = engine.prepare_workspace(ws).unwrap();
    let mut run = prepared.start_in_workspace(ws, &[]).unwrap();
    let rows = vec![
        vec![ScalarValue::Int64(1), ScalarValue::String("a".to_owned())],
        vec![ScalarValue::Int64(2), ScalarValue::String("b".to_owned())],
    ];
    let mut sink = MemoryRowSink::default();
    let mut fed = false;
    let mut inp = None;
    loop {
        match run.resume(inp.take(), 64, &mut sink).unwrap() {
            Step::NeedPage(_) => {
                inp = Some(ResumeInput::DecodedRows {
                    rows: if fed { Vec::new() } else { rows.clone() },
                    eof: true,
                });
                fed = true;
            }
            Step::Yield => {}
            Step::Done => break,
            other => panic!("unexpected {other:?}"),
        }
    }
    run.recycle_into(ws);
    sink.rows
}

#[test]
fn different_programs_through_one_scratch_each_get_their_own_result() {
    let engine = engine();
    let mut ws = engine.workspace();
    let names = plan(vec![Expr::Column(1)]);
    let both = plan(vec![Expr::Column(1), Expr::Column(0)]);
    let ages = plan(vec![Expr::Column(0)]);
    let want_names = vec![
        vec![ScalarValue::String("a".to_owned())],
        vec![ScalarValue::String("b".to_owned())],
    ];
    let want_both = vec![
        vec![ScalarValue::String("a".to_owned()), ScalarValue::Int64(1)],
        vec![ScalarValue::String("b".to_owned()), ScalarValue::Int64(2)],
    ];
    let want_ages = vec![vec![ScalarValue::Int64(1)], vec![ScalarValue::Int64(2)]];
    for _ in 0..3 {
        assert_eq!(run(&engine, &mut ws, &names), want_names);
        assert_eq!(run(&engine, &mut ws, &both), want_both);
        assert_eq!(run(&engine, &mut ws, &ages), want_ages);
        assert_eq!(run(&engine, &mut ws, &both), want_both);
    }
}
