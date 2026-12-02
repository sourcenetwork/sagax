// Expected behaviour: master plan 2.6, 2.7, 6.1 (concurrent prepares from many worker
// threads plus job runner converge to exactly 1 record in the shared index).

use std::sync::Arc;
use std::thread;

use ephyra::{Config, Source};
use sagax::{CacheConfig, CollectionId, Engine, FieldId, PlanNode, StandardDialect};
use sagax_pbt::{check_source, sample_catalog};

#[test]
fn prop_cache_find_converges_to_one_record() {
    check_source(&Config::default().tests(25), |g: &mut Source| {
        let num_workers = g.int(2usize..=6);
        let cfg = CacheConfig::memory()
            .max_memory(1024 * 1024)
            .build()
            .map_err(|e| e.to_string())?;
        let engine = Engine::builder()
            .catalog(Arc::new(sample_catalog(1)))
            .dialect(Arc::new(StandardDialect::new()))
            .cache(cfg)
            .build()
            .map_err(|e| e.to_string())?;

        let mut ws = engine.workspace();
        let node = PlanNode::Scan {
            collection: CollectionId(1),
            projection: vec![FieldId(0), FieldId(1)],
            reverse: false,
            include_meta: false,
        };
        ws.plan_builder(&[])
            .map_err(|e| e.to_string())?
            .finish_node(&node)
            .map_err(|e| e.to_string())?;
        let plan_bytes = Arc::new(ws.plan_bytes().to_vec());

        let mut handles = Vec::with_capacity(num_workers);
        for _ in 0..num_workers {
            let eng = engine.clone();
            let pb = Arc::clone(&plan_bytes);
            handles.push(thread::spawn(move || {
                let mut w = eng.workspace();
                let _ = eng.prepare(&mut w, &pb).unwrap();
            }));
        }
        for h in handles {
            h.join().map_err(|_| "worker panicked".to_owned())?;
        }
        while engine.run_job() {}

        let m = engine.metrics();
        if m.cache.index_len != 1 {
            return Err(format!("expected 1 index entry, got {}", m.cache.index_len));
        }
        // Any subsequent prepare hits!
        let _ = engine
            .prepare(&mut ws, &plan_bytes)
            .map_err(|e| e.to_string())?;
        if engine.metrics().cache.hits == 0 {
            return Err("expected hit after AddRecord job completed".to_owned());
        }
        Ok(())
    })
    .assert_passed();
}
