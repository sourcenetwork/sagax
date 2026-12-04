//! A kept plan runs on the layout snapshot its record pins, on the interpreter and on native code,
//! after the engine's layouts changed.

mod common;

use std::sync::Arc;

use sagax::{
    CollectionId, DataType, FieldId, LayoutId, LayoutRegistry, ParamValue, PlanNode, PlanSpec,
    ReferenceEvaluator, SimdTier,
};

#[test]
fn a_kept_plan_decodes_with_its_pinned_layouts_after_they_change() {
    let fx = common::TestFixture::build(64);
    let spec = PlanSpec {
        param_types: Vec::<DataType>::new(),
        root: PlanNode::Scan {
            collection: CollectionId(1),
            projection: vec![FieldId(1), FieldId(2)],
            reverse: false,
            include_meta: false,
        },
    };
    let bytes = common::encode_spec(&spec);
    let host = fx.host();
    let expected = ReferenceEvaluator::new(&*fx.dialect, &host)
        .eval(&spec, &[] as &[ParamValue<'_>], Some(&host.kept_rows))
        .expect("reference eval");

    let eng = sagax::Engine::builder()
        .catalog(Arc::clone(&fx.catalog) as Arc<dyn sagax::Catalog>)
        .dialect(Arc::clone(&fx.dialect) as Arc<dyn sagax::Dialect>)
        .layouts(Arc::clone(&fx.layouts))
        .cache(
            sagax::CacheConfig::memory()
                .max_memory(8 * 1024 * 1024)
                .build()
                .unwrap(),
        )
        .max_simd(SimdTier::Avx512)
        .compile_policy(sagax::CompilePolicy::FirstRun)
        .build()
        .unwrap();
    let mut ws = eng.workspace();
    let mut kept = eng.prepare(&mut ws, &bytes).unwrap().keep();
    while eng.run_job() {}

    let run_kept = |kept: &mut sagax::KeptPlan, ws: &mut sagax::Workspace| {
        let run = kept.start_in_workspace(ws, &[]).unwrap();
        common::drive_run(run, ws, &fx, 16)
    };
    // The new layouts swap the wire tags of the two scanned fields.
    let mut swapped = LayoutRegistry::new();
    let mut dfv = fx
        .layouts
        .get(LayoutId::CollectionValue(CollectionId(1)))
        .unwrap()
        .clone();
    for f in dfv.fields.iter_mut().filter(|f| f.field_id.0 <= 2) {
        f.wire_tag = 3 - f.wire_tag;
    }
    swapped.register(dfv);
    swapped.register(
        fx.layouts
            .get(LayoutId::CollectionValue(CollectionId(3)))
            .unwrap()
            .clone(),
    );
    eng.update_layouts(Arc::new(swapped));

    // Interpreter run (nothing compiled yet), which ends past the compile threshold and asks for native code.
    assert_eq!(run_kept(&mut kept, &mut ws), expected);
    while eng.run_job() {}
    assert!(kept.has_native_code(), "the plan compiled");
    // Native run.
    assert_eq!(run_kept(&mut kept, &mut ws), expected);
}
