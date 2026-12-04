//! Plan lookups are counted in the worker's `Workspace`, and `Engine::metrics` reports none.

use std::sync::Arc;

use sagax::{
    CacheConfig, CollectionId, CollectionSchema, DataType, Engine, FieldId, FieldSchema,
    MemoryCatalog, PlanNode, StandardDialect, Workspace, WorkspaceMetrics,
};

fn plan(ws: &mut Workspace) -> Vec<u8> {
    let node = PlanNode::Scan {
        collection: CollectionId(1),
        projection: vec![FieldId(0)],
        reverse: false,
        include_meta: false,
    };
    ws.plan_builder(&[]).unwrap().finish_node(&node).unwrap();
    ws.plan_bytes().to_vec()
}

#[test]
fn workspace_counts_its_prepares_and_the_engine_counts_none() {
    let mut cat = MemoryCatalog::new(1);
    cat.insert_collection(CollectionSchema {
        id: CollectionId(1),
        name: "t".to_owned(),
        fields: vec![FieldSchema {
            id: FieldId(0),
            name: "a".to_owned(),
            data_type: DataType::Int64,
            nullable: false,
        }],
    });
    let engine = Engine::builder()
        .catalog(Arc::new(cat))
        .dialect(Arc::new(StandardDialect::new()))
        .cache(
            CacheConfig::memory()
                .max_memory(1024 * 1024)
                .build()
                .unwrap(),
        )
        .build()
        .unwrap();
    let mut a = engine.workspace();
    let mut b = engine.workspace();
    assert_eq!(a.metrics(), WorkspaceMetrics::default());
    let bytes = plan(&mut a);

    let _ = engine.prepare(&mut a, &bytes).unwrap();
    while engine.run_job() {}
    for _ in 0..3 {
        let _ = engine.prepare(&mut a, &bytes).unwrap();
    }
    let _ = engine.prepare(&mut b, &bytes).unwrap();
    assert_eq!(a.metrics(), WorkspaceMetrics { hits: 3, misses: 1 });
    assert_eq!(b.metrics(), WorkspaceMetrics { hits: 1, misses: 0 });

    // The engine's own snapshot does not move with lookups.
    let before = engine.metrics();
    for _ in 0..5 {
        let _ = engine.prepare(&mut a, &bytes).unwrap();
    }
    assert_eq!(engine.metrics(), before);
    assert_eq!(a.metrics().hits, 8);
}
