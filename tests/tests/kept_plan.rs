//! A `KeptPlan` outlives the borrow that prepared it and runs on another thread, with the rows
//! of the `ReferenceEvaluator`.

mod common;

use sagax::{
    BinaryOp, CollectionId, DataType, Expr, FieldId, KeptPlan, ParamValue, PlanNode, PlanSpec,
    Workspace,
};

fn assert_send_sync<T: Send + Sync>() {}

#[test]
fn kept_plan_runs_after_its_borrow_ended_and_from_another_thread() {
    assert_send_sync::<KeptPlan>();
    let fx = common::TestFixture::build(16);
    let spec = PlanSpec {
        param_types: vec![DataType::Int64],
        root: PlanNode::Filter {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(3),
                projection: vec![FieldId(20), FieldId(21)],
                reverse: false,
                include_meta: false,
            }),
            predicates: vec![Expr::Binary {
                op: BinaryOp::Ge,
                left: Box::new(Expr::Column(0)),
                right: Box::new(Expr::Param(0)),
            }],
        },
    };
    let bytes = common::encode_spec(&spec);
    let expected = common::assert_three_way_parity(&fx, &spec, &[ParamValue::Int64(5)]);

    let engine = sagax::Engine::builder()
        .catalog(std::sync::Arc::clone(&fx.catalog) as std::sync::Arc<dyn sagax::Catalog>)
        .dialect(std::sync::Arc::clone(&fx.dialect) as std::sync::Arc<dyn sagax::Dialect>)
        .layouts(std::sync::Arc::clone(&fx.layouts))
        .cache(
            sagax::CacheConfig::memory()
                .max_memory(4 * 1024 * 1024)
                .build()
                .unwrap(),
        )
        .build()
        .unwrap();
    let kept = {
        let mut ws = engine.workspace();
        engine.prepare(&mut ws, &bytes).unwrap().keep()
    };
    // The kept plan owns its engine handle, so the engine value itself may go first.
    drop(engine);

    let rows = std::thread::spawn(move || {
        let mut kept = kept;
        let mut ws = Workspace::new();
        let params = [ParamValue::Int64(5)];
        let first = {
            let run = kept.start_in_workspace(&mut ws, &params).unwrap();
            common::drive_run(run, &mut ws, &fx, 8)
        };
        let again = {
            let run = kept.start(&ws, &params).unwrap();
            common::drive_run(run, &mut ws, &fx, 8)
        };
        (first, again)
    })
    .join()
    .unwrap();
    assert_eq!(rows.0, expected);
    assert_eq!(rows.1, expected);
}
