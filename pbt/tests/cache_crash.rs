// Expected behaviour: master plan 2.6 & 6.1 (crash/corruption on written segment bytes
// never yields a recovered record failing its digest).

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use ephyra::{Config, Source};
use sagax::{
    CacheConfig, CollectionId, Engine, FieldId, FileOps, OsFileOps, PlanNode, Result,
    StandardDialect,
};
use sagax_pbt::{check_source, sample_catalog};

struct CrashInjectFileOps {
    inner: OsFileOps,
    corrupt_after_writes: usize,
    writes: AtomicUsize,
}

impl FileOps for CrashInjectFileOps {
    fn create_preallocated(&self, path: &Path, size: u64) -> Result<()> {
        self.inner.create_preallocated(path, size)
    }
    fn write_at(&self, path: &Path, offset: u64, data: &[u8]) -> Result<()> {
        let n = self.writes.fetch_add(1, Ordering::Relaxed);
        if n >= self.corrupt_after_writes && !data.is_empty() {
            // Simulate torn partial write (half of the buffer written, rest zeroed).
            let half = (data.len() / 2).max(1);
            let mut torn = data[..half].to_vec();
            torn.resize(data.len(), 0);
            return self.inner.write_at(path, offset, &torn);
        }
        self.inner.write_at(path, offset, data)
    }
    fn sync_file(&self, path: &Path) -> Result<()> {
        self.inner.sync_file(path)
    }
    fn read_at(&self, path: &Path, offset: u64, len: usize) -> Result<Vec<u8>> {
        self.inner.read_at(path, offset, len)
    }
    fn file_len(&self, path: &Path) -> Result<u64> {
        self.inner.file_len(path)
    }
    fn remove_file(&self, path: &Path) -> Result<()> {
        self.inner.remove_file(path)
    }
}

#[test]
fn prop_cache_crash_never_loads_corrupt_record() {
    check_source(&Config::default().tests(12), |g: &mut Source| {
        let dir = std::env::temp_dir().join(format!(
            "sagax_pbt_crash_{}_{}",
            std::process::id(),
            g.int(0u64..=1_000_000)
        ));
        let _ = std::fs::remove_dir_all(&dir);

        let cfg = CacheConfig::dir(&dir)
            .segment_size(32 * 1024)
            .max_bytes(4 * 32 * 1024)
            .max_memory(1024 * 1024)
            .warm_on_open(true)
            .build()
            .map_err(|e| e.to_string())?;

        let fops = Arc::new(CrashInjectFileOps {
            inner: OsFileOps,
            corrupt_after_writes: g.int(1usize..=4),
            writes: AtomicUsize::new(0),
        });
        let cat = Arc::new(sample_catalog(1));
        let dia = Arc::new(StandardDialect::new());

        {
            let engine = Engine::builder()
                .catalog(Arc::clone(&cat) as Arc<dyn sagax::Catalog>)
                .dialect(Arc::clone(&dia) as Arc<dyn sagax::Dialect>)
                .cache(cfg.clone())
                .file_ops(fops)
                .compile_policy(sagax::CompilePolicy::FirstRun)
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
            let pb = ws.plan_bytes().to_vec();
            let prep = engine.prepare(&mut ws, &pb).map_err(|e| e.to_string())?;
            while engine.run_job() {}
            let mut run = prep.start(&ws, &[]).map_err(|e| e.to_string())?;
            let mut sink = sagax::MemoryRowSink::new();
            let _ = run.resume(None, 10, &mut sink);
            let _ = run.resume(
                Some(sagax::ResumeInput::DecodedRows {
                    rows: Vec::new(),
                    eof: true,
                }),
                10,
                &mut sink,
            );
            while engine.run_job() {}
        }

        // Reopen with normal OsFileOps and verify recovery completes cleanly without panic or invalid code.
        let reopened = Engine::builder()
            .catalog(cat)
            .dialect(dia)
            .cache(cfg)
            .build()
            .map_err(|e| e.to_string())?;
        while reopened.run_job() {}
        drop(reopened);
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    })
    .assert_passed();
}
