// Expected behaviour: master plan 2.6 & 6.1 (random sequence of add, find, close, reopen
// keeps disk bytes <= max_bytes and memory bytes <= max_memory).

use std::sync::Arc;

use ephyra::{Config, Source};
use sagax::{
    BinaryOp, CacheConfig, CollectionId, DataType, Engine, Expr, FieldId, PlanNode, StandardDialect,
};
use sagax_pbt::{check_source, sample_catalog};

#[test]
fn prop_cache_model_bounds_and_reopen() {
    check_source(&Config::default().tests(15), |g: &mut Source| {
        let dir = std::env::temp_dir().join(format!(
            "sagax_pbt_model_{}_{}",
            std::process::id(),
            g.int(0u64..=1_000_000)
        ));
        let _ = std::fs::remove_dir_all(&dir);

        let seg_size = 32 * 1024;
        let max_bytes = (4 * seg_size) as u64;
        let max_mem = 4096u64;

        let cfg = CacheConfig::dir(&dir)
            .segment_size(seg_size)
            .max_bytes(max_bytes)
            .max_memory(max_mem)
            .build()
            .map_err(|e| e.to_string())?;

        let cat = Arc::new(sample_catalog(1));
        let dia = Arc::new(StandardDialect::new());

        {
            let engine = Engine::builder()
                .catalog(Arc::clone(&cat) as Arc<dyn sagax::Catalog>)
                .dialect(Arc::clone(&dia) as Arc<dyn sagax::Dialect>)
                .cache(cfg.clone())
                .compile_policy(sagax::CompilePolicy::FirstRun)
                .build()
                .map_err(|e| e.to_string())?;
            let mut ws = engine.workspace();

            for _ in 0..12 {
                let col = g.pick(&[1u16, 2u16]);
                let ops = [BinaryOp::Eq, BinaryOp::Gt, BinaryOp::Lt];
                let op = *g.pick(&ops);
                let node = PlanNode::Filter {
                    input: Box::new(PlanNode::Scan {
                        collection: CollectionId(1),
                        projection: vec![FieldId(0), FieldId(1), FieldId(2)],
                        reverse: false,
                        include_meta: false,
                    }),
                    predicates: vec![Expr::Binary {
                        op,
                        left: Box::new(Expr::Column(*col)),
                        right: Box::new(Expr::Param(0)),
                    }],
                };
                let pty = if *col == 1 {
                    DataType::Int64
                } else {
                    DataType::Float64
                };
                ws.plan_builder(&[pty])
                    .map_err(|e| e.to_string())?
                    .finish_node(&node)
                    .map_err(|e| e.to_string())?;
                let pb = ws.plan_bytes().to_vec();
                let _ = engine.prepare(&mut ws, &pb).map_err(|e| e.to_string())?;
                while engine.run_job() {}

                let m = engine.metrics();
                if m.cache.memory_bytes > max_mem {
                    return Err(format!(
                        "memory_bytes {} exceeded max_memory {}",
                        m.cache.memory_bytes, max_mem
                    ));
                }
                if m.cache.disk_bytes > max_bytes {
                    return Err(format!(
                        "disk_bytes {} exceeded max_bytes {}",
                        m.cache.disk_bytes, max_bytes
                    ));
                }
            }
        }

        // Reopen and drain recovery jobs cleanly.
        let reopened = Engine::builder()
            .catalog(cat)
            .dialect(dia)
            .cache(cfg)
            .build()
            .map_err(|e| e.to_string())?;
        while reopened.run_job() {}
        if reopened.metrics().cache.disk_bytes > max_bytes {
            return Err("reopened disk_bytes exceeded max_bytes".to_owned());
        }
        drop(reopened);
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    })
    .assert_passed();
}
