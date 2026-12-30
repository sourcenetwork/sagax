//! A hash join probe key that fails to evaluate (NEG of i64::MIN) on one page must hand the lent
//! arena back and end the run: the same page again and a corrected page get the same error, nothing
//! is emitted, and a second run on the same workspace succeeds.
use std::sync::Arc;

use sagax::{
    CacheConfig, CollectionId, CollectionSchema, DataType, Engine, Expr, FieldId, FieldSchema,
    JoinKind, MemoryCatalog, MemoryRowSink, ParamValue, PlanNode, PlanSpec, ResumeInput,
    ScalarValue, StandardDialect, Step, UnaryOp,
};

const LEFT: CollectionId = CollectionId(1);
const RIGHT: CollectionId = CollectionId(2);

fn schema(id: CollectionId, name: &str) -> CollectionSchema {
    let field = |fid: u32, n: &str| FieldSchema {
        id: FieldId(fid),
        name: n.to_owned(),
        data_type: DataType::Int64,
        nullable: false,
    };
    CollectionSchema {
        id,
        name: name.to_owned(),
        fields: vec![field(1, "a"), field(2, "b")],
    }
}

fn engine() -> Engine {
    let mut catalog = MemoryCatalog::new(1);
    catalog.insert_collection(schema(LEFT, "left"));
    catalog.insert_collection(schema(RIGHT, "right"));
    Engine::builder()
        .catalog(Arc::new(catalog) as Arc<dyn sagax::Catalog>)
        .dialect(Arc::new(StandardDialect::new()) as Arc<dyn sagax::Dialect>)
        .cache(
            CacheConfig::memory()
                .max_memory(4 * 1024 * 1024)
                .load_mode(sagax::LoadMode::InterpreterOnly)
                .build()
                .unwrap(),
        )
        .build()
        .unwrap()
}

fn scan(c: CollectionId) -> PlanNode {
    PlanNode::Scan {
        collection: c,
        projection: vec![FieldId(1), FieldId(2)],
        reverse: false,
        include_meta: false,
    }
}

fn int(v: i64) -> ScalarValue {
    ScalarValue::Int64(v)
}

fn spec() -> PlanSpec {
    PlanSpec {
        param_types: vec![],
        root: PlanNode::HashJoin {
            left: Box::new(scan(LEFT)),
            right: Box::new(scan(RIGHT)),
            left_keys: vec![Expr::Unary {
                op: UnaryOp::Neg,
                expr: Box::new(Expr::Column(0)),
            }],
            right_keys: vec![Expr::Column(0)],
            on_filter: None,
            kind: JoinKind::Inner,
        },
    }
}

type Rows = Vec<Vec<ScalarValue>>;

/// One run: the build side, then each of `left_attempts` passed for the probe's first page
/// request, in order, recording each outcome (after an error, the later attempts are calls of a
/// failed run); returns the outcomes and the rows emitted.
fn one_run(eng: &Engine, ws: &mut sagax::Workspace, left_attempts: &[Rows]) -> (Vec<String>, Rows) {
    let right: Rows = (0..10).map(|i| vec![int(-i), int(100 + i)]).collect();
    let mut bytes = Vec::new();
    sagax::encode_plan(&spec(), &mut bytes).unwrap();
    let prep = eng.prepare(ws, &bytes).unwrap();
    let mut run = prep
        .start_in_workspace(ws, &[] as &[ParamValue<'_>])
        .unwrap();
    let mut sink = MemoryRowSink::default();
    let mut outcomes = Vec::new();
    let mut step = run.resume(None, 1 << 20, &mut sink).unwrap();
    let mut attempts = left_attempts.iter();
    loop {
        step = match step {
            Step::NeedPage(req) => {
                let cid = req.collection.expect("collection scan");
                let input = if cid == RIGHT {
                    ResumeInput::DecodedRows {
                        rows: if req.cursor == 0 {
                            right.clone()
                        } else {
                            Vec::new()
                        },
                        eof: true,
                    }
                } else {
                    let Some(rows) = attempts.next() else {
                        outcomes.push("no more attempts".to_owned());
                        break;
                    };
                    ResumeInput::DecodedRows {
                        rows: rows.clone(),
                        eof: true,
                    }
                };
                let r = run.resume(Some(input), 1 << 20, &mut sink);
                if let Err(e) = &r {
                    // The failed run is over: every attempt after it gets the same answer.
                    outcomes.push(format!("Err({e})"));
                    for rows in attempts {
                        let again = run.resume(
                            Some(ResumeInput::DecodedRows {
                                rows: rows.clone(),
                                eof: true,
                            }),
                            1 << 20,
                            &mut sink,
                        );
                        outcomes.push(match again {
                            Ok(_) => "Ok".to_owned(),
                            Err(e) => format!("Err({e})"),
                        });
                    }
                    run.recycle_into(ws);
                    return (outcomes, sink.rows);
                }
                if cid == LEFT {
                    outcomes.push("Ok".to_owned());
                }
                r.unwrap()
            }
            Step::Yield => run.resume(None, 1 << 20, &mut sink).unwrap(),
            Step::Done => break,
            other => panic!("unexpected step: {other:?}"),
        };
    }
    run.recycle_into(ws);
    (outcomes, sink.rows)
}

#[test]
fn a_failed_join_probe_key_returns_the_lent_arena() {
    let eng = engine();
    let mut ws = eng.workspace();
    let bad: Rows = vec![vec![int(3), int(1)], vec![int(i64::MIN), int(2)]];
    let good: Rows = vec![vec![int(3), int(1)], vec![int(4), int(2)]];

    let (outcomes, rows) = one_run(&eng, &mut ws, &[bad.clone(), bad.clone(), good.clone()]);
    assert_eq!(outcomes.len(), 3, "{outcomes:?}");
    assert!(outcomes[0].starts_with("Err("), "{outcomes:?}");
    assert_eq!(
        outcomes[0], outcomes[1],
        "the same page failed differently the second time"
    );
    assert_eq!(
        outcomes[0], outcomes[2],
        "the corrected page of a failed run got another answer"
    );
    assert!(rows.is_empty(), "a failed run emitted {rows:?}");

    let (outcomes2, rows2) = one_run(&eng, &mut ws, std::slice::from_ref(&good));
    assert_eq!(outcomes2, ["Ok"]);
    assert_eq!(
        rows2,
        vec![
            vec![int(3), int(1), int(-3), int(103)],
            vec![int(4), int(2), int(-4), int(104)],
        ]
    );
}
