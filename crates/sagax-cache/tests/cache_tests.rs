use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use sagax_cache::{
    CacheConfig, EntryRef, FileOps, Gate, NativeEntry, OsFileOps, PlanRecord, QueryCache,
    RecordPins, SegmentHeader, SegmentRecord,
};
use sagax_core::{
    CappedLedger, CollectionId, CollectionSchema, DataType, Dialect, FieldId, FieldSchema, Ledger,
    MemoryCatalog, NoopNotifier, Result, SGAX_FORMAT_VERSION, SagaxError, SimdTier,
    StandardDialect,
};
use sagax_data::LayoutRegistry;
use sagax_data::native::{InputForm, KernelClass};
use sagax_jit::JitCompiler;
use sagax_plan::{BinaryOp, Expr, PlanKey, PlanNode, PlanSpec, encode_plan};
use sagax_vm::PlanLowerer;

fn plugs() -> (Arc<dyn Dialect>, Arc<LayoutRegistry>) {
    (
        Arc::new(StandardDialect::new()),
        Arc::new(LayoutRegistry::new()),
    )
}

fn make_test_record(
    cat_ver: u64,
    dialect: &Arc<dyn Dialect>,
    layouts: &Arc<LayoutRegistry>,
    col: u16,
) -> Arc<PlanRecord> {
    make_test_record_with(cat_ver, dialect, layouts, col, BinaryOp::Gt, 1)
}

/// A record of `terms` equal predicates `col <op> $0`: a distinct plan for each (col, op, terms).
fn make_test_record_with(
    cat_ver: u64,
    dialect: &Arc<dyn Dialect>,
    layouts: &Arc<LayoutRegistry>,
    col: u16,
    op: BinaryOp,
    terms: usize,
) -> Arc<PlanRecord> {
    let mut cat = MemoryCatalog::new(cat_ver);
    cat.insert_collection(CollectionSchema {
        id: CollectionId(1),
        name: "t".to_owned(),
        fields: vec![
            FieldSchema {
                id: FieldId(0),
                name: "a".to_owned(),
                data_type: DataType::Int64,
                nullable: false,
            },
            FieldSchema {
                id: FieldId(1),
                name: "b".to_owned(),
                data_type: DataType::Int64,
                nullable: false,
            },
        ],
    });
    let plan = PlanSpec {
        param_types: vec![DataType::Int64],
        root: PlanNode::Filter {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(1),
                projection: vec![FieldId(0), FieldId(1)],
                reverse: false,
                include_meta: false,
            }),
            predicates: (0..terms)
                .map(|_| Expr::Binary {
                    op,
                    left: Box::new(Expr::Column(col)),
                    right: Box::new(Expr::Param(0)),
                })
                .collect(),
        },
    };
    let mut plan_bytes = Vec::new();
    encode_plan(&plan, &mut plan_bytes).unwrap();
    let mut key_bytes = Vec::new();
    PlanKey::write_into(
        &mut key_bytes,
        cat_ver,
        layouts.digest(),
        dialect.digest(),
        &plan_bytes,
    );
    let key = PlanKey::from_bytes(&key_bytes);
    let prog = Arc::new(PlanLowerer::lower(&plan, &cat, &**dialect).unwrap());
    let mut bc = Vec::new();
    prog.encode(&mut bc).unwrap();
    Arc::new(PlanRecord::new(
        key,
        plan_bytes.into_boxed_slice(),
        prog,
        bc.len(),
        RecordPins {
            dialect: Arc::clone(dialect),
            layouts: Arc::clone(layouts),
        },
    ))
}

#[test]
fn cache_config_requires_bounds_and_four_segments() {
    let tmp = std::env::temp_dir().join("sagax_cfg_test");
    assert!(CacheConfig::dir(&tmp).build().is_err());
    assert!(CacheConfig::dir(&tmp).max_bytes(1024).build().is_err());
    assert!(
        CacheConfig::dir(&tmp)
            .segment_size(32 * 1024)
            .max_bytes(3 * 32 * 1024)
            .max_memory(1024 * 1024)
            .build()
            .is_err()
    );
    assert!(
        CacheConfig::dir(&tmp)
            .segment_size(32 * 1024)
            .max_bytes(4 * 32 * 1024)
            .max_memory(1024 * 1024)
            .build()
            .is_ok()
    );
}

#[cfg(feature = "jit")]
#[test]
fn sgax_persistence_restart_recovery_and_eviction() {
    let dir = std::env::temp_dir().join(format!("sagax_cache_e2e_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);

    let layouts = Arc::new(LayoutRegistry::new());
    let dialect: Arc<dyn Dialect> = Arc::new(StandardDialect::new());
    let enc_key = [7u8; 32];
    let mac_key = [9u8; 32];

    let cfg = CacheConfig::dir(&dir)
        .segment_size(32 * 1024)
        .max_bytes(4 * 32 * 1024)
        .max_memory(64 * 1024)
        .integrity_key(mac_key)
        .plan_encryption_key(enc_key)
        .warm_on_open(true)
        .build()
        .unwrap();

    // Directory lock prevents second process/owner on same directory.
    let cache = QueryCache::open(
        cfg.clone(),
        Arc::new(CappedLedger::new(8 * 1024 * 1024)),
        Arc::new(NoopNotifier),
        None,
    )
    .unwrap();
    assert!(matches!(
        QueryCache::open(
            cfg.clone(),
            Arc::new(CappedLedger::new(8 * 1024 * 1024)),
            Arc::new(NoopNotifier),
            None
        ),
        Err(SagaxError::DirectoryLocked(_))
    ));

    let compiler = JitCompiler::new().ok();
    // Five terms: more than four ship native on every tier.
    let rec0 = make_test_record_with(1, &dialect, &layouts, 0, BinaryOp::Gt, 5);
    let rec1 = make_test_record(1, &dialect, &layouts, 1);
    let key0 = rec0.key.clone();
    let key1 = rec1.key.clone();

    assert!(cache.submit_add(Arc::clone(&rec0)));
    assert!(cache.submit_add(Arc::clone(&rec1)));
    while cache.run_job(compiler.as_ref(), 1, &dialect, &layouts) {}

    let hit0 = cache.lookup(key0.as_bytes()).unwrap();
    assert!(hit0.in_index.load(Ordering::Acquire));

    if compiler.is_some() {
        assert!(cache.request_compile(Arc::clone(&hit0)));
        while cache.run_job(compiler.as_ref(), 1, &dialect, &layouts) {}
        assert!(hit0.native_slot.load().is_some());
    }

    drop(cache);

    // Reopen cache from disk and verify record recovers and native code loads under warm_on_open!
    let reopened = QueryCache::open(
        cfg,
        Arc::new(CappedLedger::new(8 * 1024 * 1024)),
        Arc::new(NoopNotifier),
        None,
    )
    .unwrap();
    while reopened.run_job(compiler.as_ref(), 1, &dialect, &layouts) {}

    let recovered0 = reopened.lookup(key0.as_bytes()).unwrap();
    assert!(
        reopened.lookup(key1.as_bytes()).is_none() || recovered0.in_index.load(Ordering::Acquire)
    );
    if compiler.is_some() {
        assert!(recovered0.native_slot.load().is_some());
    }
    drop(reopened);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn torn_or_flipped_segment_record_is_never_loaded() {
    let dir = std::env::temp_dir().join(format!("sagax_corrupt_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let seg_path = dir.join("0000000000000001.sgax");
    let seg_size = 32 * 1024u64;
    let fops = OsFileOps;
    fops.create_preallocated(&seg_path, seg_size).unwrap();
    let hdr = SegmentHeader {
        format_version: SGAX_FORMAT_VERSION,
        endianness: 0,
        segment_id: 1,
        page_size: 4096,
        segment_size: seg_size,
    }
    .encode(None);
    fops.write_at(&seg_path, 0, &hdr).unwrap();

    let rec = make_test_record(1, &plugs().0, &plugs().1, 0);
    let mut bc = Vec::new();
    rec.program.encode(&mut bc).unwrap();
    let mut seg_rec = SegmentRecord {
        segment_id: 1,
        record_offset: 0,
        plan_key: rec.key.clone(),
        plan_bytes: rec.plan_bytes.to_vec(),
        bytecode_bytes: bc,
        native: None,
        code_dropped: false,
    };
    let probe_len = seg_rec.encode(None, None).unwrap().len() as u64;
    let rec_offset = seg_size - probe_len;
    seg_rec.record_offset = rec_offset;
    let mut encoded = seg_rec.encode(None, None).unwrap();
    // Flip a bit in the payload!
    encoded[12] ^= 0x01;
    fops.write_at(&seg_path, rec_offset, &encoded).unwrap();
    fops.sync_file(&seg_path).unwrap();

    let cfg = CacheConfig::dir(&dir)
        .segment_size(32 * 1024)
        .max_bytes(4 * 32 * 1024)
        .max_memory(64 * 1024)
        .build()
        .unwrap();
    let cache = QueryCache::open(
        cfg,
        Arc::new(CappedLedger::new(1024 * 1024)),
        Arc::new(NoopNotifier),
        None,
    )
    .unwrap();
    while cache.run_job(None, 1, &plugs().0, &plugs().1) {}
    assert!(cache.lookup(rec.key.as_bytes()).is_none());
    drop(cache);
    let _ = std::fs::remove_dir_all(&dir);
}

struct FailingWriteOps {
    inner: OsFileOps,
    fail_writes: AtomicBool,
}

impl FileOps for FailingWriteOps {
    fn create_preallocated(&self, path: &Path, size: u64) -> Result<()> {
        self.inner.create_preallocated(path, size)
    }
    fn write_at(&self, path: &Path, offset: u64, data: &[u8]) -> Result<()> {
        if self.fail_writes.load(Ordering::Acquire) && offset >= 4096 {
            return Err(SagaxError::CacheIo("injected write error".to_owned()));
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
fn failed_write_stops_repeated_compiles() {
    let dir = std::env::temp_dir().join(format!("sagax_fail_write_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let Ok(comp) = JitCompiler::new() else {
        return;
    };

    let fops = Arc::new(FailingWriteOps {
        inner: OsFileOps,
        fail_writes: AtomicBool::new(true),
    });
    let cfg = CacheConfig::dir(&dir)
        .segment_size(32 * 1024)
        .max_bytes(4 * 32 * 1024)
        .max_memory(64 * 1024)
        .build()
        .unwrap();
    let cache = QueryCache::open(
        cfg,
        Arc::new(CappedLedger::new(8 * 1024 * 1024)),
        Arc::new(NoopNotifier),
        Some(fops),
    )
    .unwrap();

    let rec = make_test_record_with(1, &plugs().0, &plugs().1, 0, BinaryOp::Gt, 5);
    assert!(cache.submit_add(Arc::clone(&rec)));
    while cache.run_job(None, 1, &plugs().0, &plugs().1) {}
    assert!(cache.request_compile(Arc::clone(&rec)));
    while cache.run_job(Some(&comp), 1, &plugs().0, &plugs().1) {}

    // A second request_compile must be a no-op because `compile_requested` remains set.
    assert!(!cache.request_compile(Arc::clone(&rec)));
    assert_eq!(cache.metrics().write_failures, 1);
    drop(cache);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Write one segment holding a plan record whose stored kernel carries `tag`, reopen the cache
/// and return the metrics and the native slot: `None` when empty, else whether its tag is current.
/// Reopen a cache over one stored record whose code carries `tag` and the table of the plan the
/// gate selects (`force` ships the multi-part filter on every tier): its metrics, and whether the
/// code of the recovered record loaded under the tag of `comp`.
fn reopen_with_stored_tag(
    name: &str,
    comp: &JitCompiler,
    tag: sagax_jit::CodeTag,
    force: bool,
) -> (sagax_cache::CacheMetrics, Option<bool>) {
    let dir = std::env::temp_dir().join(format!("sagax_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let seg_path = dir.join("0000000000000001.sgax");
    let seg_size = 32 * 1024u64;
    let fops = OsFileOps;
    fops.create_preallocated(&seg_path, seg_size).unwrap();
    let hdr = SegmentHeader {
        format_version: SGAX_FORMAT_VERSION,
        endianness: 0,
        segment_id: 1,
        page_size: 4096,
        segment_size: seg_size,
    }
    .encode(None);
    fops.write_at(&seg_path, 0, &hdr).unwrap();

    let (dialect, layouts) = plugs();
    let rec = make_test_record(1, &dialect, &layouts, 0);
    let (_, terms) = sagax_cache::infer_multi_filter_terms(&rec.program).unwrap();
    let kernel = comp.compile_multi_filter(&terms).unwrap();
    let plan = sagax_cache::select_native(
        &rec.program,
        &layouts,
        SimdTier::Avx512,
        &Gate::for_tier(SimdTier::Avx512, force),
    );
    let mut entries: Vec<EntryRef> = plan
        .entries
        .iter()
        .map(|s| EntryRef {
            op_index: s.op_index,
            class: s.class,
            form: s.form,
            offset: 0,
        })
        .collect();
    if entries.is_empty() {
        // A plan the gate does not select: the stored table names a stage it no longer has.
        entries.push(EntryRef {
            op_index: 0,
            class: kernel.class,
            form: InputForm::LentBatch,
            offset: 0,
        });
    }
    let code_offset = 4096u64;
    fops.write_at(&seg_path, code_offset, &kernel.code).unwrap();
    let mut bc = Vec::new();
    rec.program.encode(&mut bc).unwrap();
    let mut seg_rec = SegmentRecord {
        segment_id: 1,
        record_offset: 0,
        plan_key: rec.key.clone(),
        plan_bytes: rec.plan_bytes.to_vec(),
        bytecode_bytes: bc,
        native: Some(sagax_cache::sgax_file::SegmentNativeRef {
            tag,
            entries,
            code_offset,
            code_len: kernel.code.len() as u32,
            code_digest: sagax_cache::sgax_file::compute_digest(None, &kernel.code),
        }),
        code_dropped: false,
    };
    let probe_len = seg_rec.encode(None, None).unwrap().len() as u64;
    seg_rec.record_offset = seg_size - probe_len;
    let encoded = seg_rec.encode(None, None).unwrap();
    fops.write_at(&seg_path, seg_rec.record_offset, &encoded)
        .unwrap();
    fops.sync_file(&seg_path).unwrap();

    let cfg = CacheConfig::dir(&dir)
        .segment_size(32 * 1024)
        .max_bytes(4 * 32 * 1024)
        .max_memory(64 * 1024)
        .warm_on_open(true)
        .build()
        .unwrap();
    let cache = QueryCache::open(
        cfg,
        Arc::new(CappedLedger::new(8 * 1024 * 1024)),
        Arc::new(NoopNotifier),
        None,
    )
    .unwrap()
    .with_native_tier(SimdTier::Avx512, force);
    while cache.run_job(Some(comp), 1, &dialect, &layouts) {}
    let recovered = cache.lookup(rec.key.as_bytes()).unwrap();
    let native = recovered
        .native_slot
        .load()
        .map(|k| k.tag.matches(comp.tag()));
    let metrics = cache.metrics();
    drop(cache);
    let _ = std::fs::remove_dir_all(&dir);
    (metrics, native)
}

#[test]
fn code_stored_under_the_old_epoch_is_refused_not_loaded() {
    let Ok(comp) = JitCompiler::new() else {
        return;
    };
    let (current, loaded) =
        reopen_with_stored_tag("epoch_current", &comp, comp.tag().clone(), true);
    assert_eq!(loaded, Some(true));
    assert_eq!(current.stale_tag_recompiles, 0);
    assert_eq!(current.disk_verifications, 1);

    let mut old = comp.tag().clone();
    old.codegen_epoch = sagax_core::CODEGEN_EPOCH - 1;
    let (stale, native) = reopen_with_stored_tag("epoch_old", &comp, old, false);
    assert_eq!(stale.stale_tag_recompiles, 1);
    assert_eq!(stale.disk_verifications, 0);
    // The one-term Int64 plan is not shipped native (it is faster interpreted), so the old code
    // is dropped and nothing replaces it: the old kernel is never what runs.
    assert!(native.is_none());
}

#[test]
fn epoch_advances_once_per_job_that_works() {
    let cache = QueryCache::open(
        CacheConfig::memory()
            .max_memory(1024 * 1024)
            .build()
            .unwrap(),
        Arc::new(CappedLedger::new(1024 * 1024)),
        Arc::new(NoopNotifier),
        None,
    )
    .unwrap();
    let start = cache.epoch();
    assert!(!cache.run_job(None, 1, &plugs().0, &plugs().1));
    assert_eq!(cache.epoch(), start, "an idle call leaves the epoch alone");

    for (i, col) in [0u16, 1].into_iter().enumerate() {
        assert!(cache.submit_add(make_test_record(1, &plugs().0, &plugs().1, col)));
        assert!(cache.run_job(None, 1, &plugs().0, &plugs().1));
        assert_eq!(cache.epoch(), start + 1 + i as u64);
    }
    // A lookup is a read: it never moves the epoch.
    let key = make_test_record(1, &plugs().0, &plugs().1, 0);
    assert!(cache.lookup(key.key.as_bytes()).is_some());
    assert_eq!(cache.epoch(), start + 2);
}

#[test]
fn a_record_queues_one_disk_verification() {
    let cache = QueryCache::open(
        CacheConfig::memory()
            .max_memory(1024 * 1024)
            .build()
            .unwrap(),
        Arc::new(CappedLedger::new(1024 * 1024)),
        Arc::new(NoopNotifier),
        None,
    )
    .unwrap();
    let (dialect, layouts) = plugs();
    let rec = make_test_record(1, &dialect, &layouts, 0);
    let can_load = cache.load_mode() != sagax_jit::LoadMode::InterpreterOnly;
    assert_eq!(cache.request_verify_disk(&rec), can_load);
    assert!(
        !cache.request_verify_disk(&rec),
        "the request is claimed once"
    );
    assert_eq!(Arc::strong_count(&rec), if can_load { 2 } else { 1 });
}

/// The `i`th of 24 distinct plans of at most two Int64 terms, none of which ships native.
fn stale_variant(
    i: usize,
    dialect: &Arc<dyn Dialect>,
    layouts: &Arc<LayoutRegistry>,
) -> Arc<PlanRecord> {
    const OPS: [BinaryOp; 6] = [
        BinaryOp::Gt,
        BinaryOp::Ge,
        BinaryOp::Lt,
        BinaryOp::Le,
        BinaryOp::Eq,
        BinaryOp::Ne,
    ];
    make_test_record_with(
        1,
        dialect,
        layouts,
        ((i / 6) % 2) as u16,
        OPS[i % 6],
        1 + i / 12,
    )
}

/// Write the segment `seg_id` of `dir`: every record of `recs`, newest last, each with stored
/// code that carries `tag`, packed backward from the end as the store writes them.
fn write_segment(dir: &Path, seg_id: u64, recs: &[Arc<PlanRecord>], tag: &sagax_jit::CodeTag) {
    write_segment_with(dir, seg_id, recs, tag, &|enc| enc);
}

/// [`write_segment`], each encoded record passed through `patch` before it is written.
fn write_segment_with(
    dir: &Path,
    seg_id: u64,
    recs: &[Arc<PlanRecord>],
    tag: &sagax_jit::CodeTag,
    patch: &dyn Fn(Vec<u8>) -> Vec<u8>,
) {
    let seg_path = dir.join(sagax_cache::segment_filename(seg_id));
    let seg_size = 32 * 1024u64;
    let fops = OsFileOps;
    fops.create_preallocated(&seg_path, seg_size).unwrap();
    let hdr = SegmentHeader {
        format_version: SGAX_FORMAT_VERSION,
        endianness: 0,
        segment_id: seg_id,
        page_size: 4096,
        segment_size: seg_size,
    }
    .encode(None);
    fops.write_at(&seg_path, 0, &hdr).unwrap();
    let code = [0xC3u8; 16];
    fops.write_at(&seg_path, 4096, &code).unwrap();
    let mut cursor = seg_size;
    for rec in recs {
        let mut bc = Vec::new();
        rec.program.encode(&mut bc).unwrap();
        let mut seg_rec = SegmentRecord {
            segment_id: seg_id,
            record_offset: 0,
            plan_key: rec.key.clone(),
            plan_bytes: rec.plan_bytes.to_vec(),
            bytecode_bytes: bc,
            native: Some(sagax_cache::sgax_file::SegmentNativeRef {
                tag: tag.clone(),
                entries: vec![EntryRef {
                    op_index: 0,
                    class: KernelClass::MultiFilter,
                    form: InputForm::LentBatch,
                    offset: 0,
                }],
                code_offset: 4096,
                code_len: code.len() as u32,
                code_digest: sagax_cache::sgax_file::compute_digest(None, &code),
            }),
            code_dropped: false,
        };
        let probe_len = seg_rec.encode(None, None).unwrap().len() as u64;
        seg_rec.record_offset = cursor - probe_len;
        let encoded = patch(seg_rec.encode(None, None).unwrap());
        fops.write_at(&seg_path, seg_rec.record_offset, &encoded)
            .unwrap();
        cursor = seg_rec.record_offset;
    }
    fops.sync_file(&seg_path).unwrap();
}

fn dir_config(dir: &Path) -> CacheConfig {
    CacheConfig::dir(dir)
        .segment_size(32 * 1024)
        .max_bytes(4 * 32 * 1024)
        .max_memory(1024 * 1024)
        .job_queue_cap(16)
        .build()
        .unwrap()
}

#[test]
fn a_segment_with_more_stale_records_than_the_queue_holds_leaves_every_one_earned() {
    let Ok(comp) = JitCompiler::new() else {
        return;
    };
    let dir = std::env::temp_dir().join(format!("sagax_earned_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let (dialect, layouts) = plugs();
    let mut old = comp.tag().clone();
    old.codegen_epoch = sagax_core::CODEGEN_EPOCH - 1;
    let recs: Vec<_> = (0..20)
        .map(|i| stale_variant(i, &dialect, &layouts))
        .collect();
    write_segment(&dir, 1, &recs, &old);

    let cache = QueryCache::open(
        dir_config(&dir),
        Arc::new(CappedLedger::new(8 * 1024 * 1024)),
        Arc::new(NoopNotifier),
        None,
    )
    .unwrap();

    // Recovery hands over every record before the queued requests run, so only the queue's
    // capacity of them is queued and the rest are dropped and counted.
    for _ in 0..recs.len() {
        assert!(cache.run_job(Some(&comp), 1, &dialect, &layouts));
    }
    let metrics = cache.metrics();
    assert_eq!(metrics.stale_tag_recompiles, 20);
    assert_eq!(metrics.dropped_jobs, 20 - 16);
    let mut released = 0;
    for rec in &recs {
        let live = cache.lookup(rec.key.as_bytes()).unwrap();
        assert!(
            live.earned.load(Ordering::Acquire),
            "a record whose code recovery dropped stays earned until code is published"
        );
        if !live.compile_requested.load(Ordering::Acquire) {
            // Its request was dropped, so the claim is free and its next run end asks again.
            released += 1;
        }
    }
    assert_eq!(released, 4);
    drop(cache);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn recovery_holds_at_most_one_segment_of_records() {
    let dir = std::env::temp_dir().join(format!("sagax_recover_one_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let (dialect, layouts) = plugs();
    let tag = sagax_jit::CodeTag::current("", "", "");
    for seg in 1..=3u64 {
        let recs: Vec<_> = (0..4)
            .map(|i| stale_variant(i + 4 * (seg as usize - 1), &dialect, &layouts))
            .collect();
        write_segment(&dir, seg, &recs, &tag);
    }
    let mut store = sagax_cache::SegmentStore::open(
        dir_config(&dir),
        Arc::new(OsFileOps),
        sagax_jit::LoadMode::Copied,
        Arc::new(kovan_queue::array_queue::ArrayQueue::new(16)),
        Arc::new(std::sync::atomic::AtomicU64::new(0)),
    )
    .unwrap();
    assert_eq!(store.recovering_len(), 0, "open reads no record");

    let first = store.next_recovered().unwrap();
    assert_eq!(
        first.record.segment_id, 3,
        "the newest segment is read first"
    );
    assert_eq!(
        store.recovering_len(),
        3,
        "only the records of the segment being read are held"
    );
    let mut segments = vec![first.record.segment_id];
    while let Some(rec) = store.next_recovered() {
        assert!(store.recovering_len() <= 3);
        segments.push(rec.record.segment_id);
    }
    assert_eq!(segments, [3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1]);
    drop(store);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Rewrite the class byte of the last entry of an encoded record that holds one entry, and its
/// digest (no integrity key).
fn with_class_byte(mut enc: Vec<u8>, byte: u8) -> Vec<u8> {
    // The entry ends the body: class (1), form (1), offset (4), then the trailer (36).
    let at = enc.len() - 36 - 4 - 1 - 1;
    enc[at] = byte;
    let end = enc.len() - 32;
    let digest = sagax_cache::sgax_file::compute_digest(None, &enc[..end]);
    enc[end..].copy_from_slice(digest.as_bytes());
    enc
}

/// The body of a record as the format 1 writer encoded it: one class byte in place of the entry
/// table (no integrity key, no plan encryption).
fn encode_v1(
    seg_id: u64,
    offset: u64,
    rec: &PlanRecord,
    tag: &sagax_jit::CodeTag,
    code: &[u8],
) -> Vec<u8> {
    fn put(out: &mut Vec<u8>, bytes: &[u8]) {
        out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(bytes);
    }
    let mut bc = Vec::new();
    rec.program.encode(&mut bc).unwrap();
    let mut body = Vec::new();
    body.extend_from_slice(&sagax_cache::sgax_file::RECORD_MAGIC);
    body.extend_from_slice(&seg_id.to_le_bytes());
    body.extend_from_slice(&offset.to_le_bytes());
    put(&mut body, rec.key.as_bytes());
    put(&mut body, &rec.plan_bytes);
    put(&mut body, &bc);
    body.push(1);
    tag.encode(&mut body);
    body.push(KernelClass::MultiFilter as u8);
    body.extend_from_slice(&4096u64.to_le_bytes());
    body.extend_from_slice(&(code.len() as u32).to_le_bytes());
    body.extend_from_slice(sagax_cache::sgax_file::compute_digest(None, code).as_bytes());
    let len = body.len() as u32;
    body.extend_from_slice(&len.to_le_bytes());
    let digest = sagax_cache::sgax_file::compute_digest(None, &body);
    body.extend_from_slice(digest.as_bytes());
    body
}

/// A format 1 segment of `recs`, newest last, each with stored code under `tag`.
fn write_v1_segment(dir: &Path, seg_id: u64, recs: &[Arc<PlanRecord>], tag: &sagax_jit::CodeTag) {
    let seg_path = dir.join(sagax_cache::segment_filename(seg_id));
    let seg_size = 32 * 1024u64;
    let fops = OsFileOps;
    fops.create_preallocated(&seg_path, seg_size).unwrap();
    let hdr = SegmentHeader {
        format_version: 1,
        endianness: 0,
        segment_id: seg_id,
        page_size: 4096,
        segment_size: seg_size,
    }
    .encode(None);
    fops.write_at(&seg_path, 0, &hdr).unwrap();
    let code = [0xC3u8; 16];
    fops.write_at(&seg_path, 4096, &code).unwrap();
    let mut cursor = seg_size;
    for rec in recs {
        let len = encode_v1(seg_id, 0, rec, tag, &code).len() as u64;
        let offset = cursor - len;
        let encoded = encode_v1(seg_id, offset, rec, tag, &code);
        fops.write_at(&seg_path, offset, &encoded).unwrap();
        cursor = offset;
    }
    fops.sync_file(&seg_path).unwrap();
}

fn open_dir_cache(dir: &Path) -> QueryCache {
    QueryCache::open(
        dir_config(dir),
        Arc::new(CappedLedger::new(8 * 1024 * 1024)),
        Arc::new(NoopNotifier),
        None,
    )
    .unwrap()
}

#[test]
fn a_format_1_segment_opens_with_every_bytecode_and_no_code_and_its_records_ask_again_newest_first()
{
    let dir = std::env::temp_dir().join(format!("sagax_v1_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let (dialect, layouts) = plugs();
    let tag = sagax_jit::CodeTag::current("", "", "");
    let recs: Vec<_> = (0..3)
        .map(|i| stale_variant(i, &dialect, &layouts))
        .collect();
    write_v1_segment(&dir, 1, &recs, &tag);

    let mut store = sagax_cache::SegmentStore::open(
        dir_config(&dir),
        Arc::new(OsFileOps),
        sagax_jit::LoadMode::Copied,
        Arc::new(kovan_queue::array_queue::ArrayQueue::new(16)),
        Arc::new(std::sync::atomic::AtomicU64::new(0)),
    )
    .unwrap();
    // The segment is kept, not deleted, and its records come newest first.
    for want in recs.iter() {
        let got = store
            .next_recovered()
            .expect("a format 1 record is recovered");
        assert_eq!(got.record.plan_key.as_bytes(), want.key.as_bytes());
        assert!(got.record.code_dropped);
        assert!(
            got.disk_loc.is_none(),
            "the code of a format 1 record is dropped"
        );
        assert!(!got.record.bytecode_bytes.is_empty());
    }
    assert!(store.next_recovered().is_none());
    drop(store);

    let Ok(comp) = JitCompiler::new() else {
        let _ = std::fs::remove_dir_all(&dir);
        return;
    };
    let cache = open_dir_cache(&dir);
    for _ in 0..recs.len() {
        assert!(cache.run_job(Some(&comp), 1, &dialect, &layouts));
    }
    assert_eq!(cache.metrics().unusable_code_recompiles, 3);
    for rec in &recs {
        let live = cache
            .lookup(rec.key.as_bytes())
            .expect("the record keeps its bytecode");
        assert!(live.native_slot.load().is_none());
        assert!(live.earned.load(Ordering::Acquire), "it is owed a compile");
    }
    drop(cache);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn an_unknown_class_id_drops_the_code_and_keeps_the_record() {
    let Ok(comp) = JitCompiler::new() else {
        return;
    };
    let dir = std::env::temp_dir().join(format!("sagax_unknown_class_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let (dialect, layouts) = plugs();
    let recs = vec![stale_variant(0, &dialect, &layouts)];
    // A class byte no class of this build uses, as a newer build would write.
    write_segment_with(&dir, 1, &recs, comp.tag(), &|enc| with_class_byte(enc, 9));

    let cache = open_dir_cache(&dir);
    while cache.run_job(Some(&comp), 1, &dialect, &layouts) {}
    let live = cache
        .lookup(recs[0].key.as_bytes())
        .expect("the record is kept");
    assert!(live.native_slot.load().is_none());
    assert!(live.disk_loc.load().is_none());
    let metrics = cache.metrics();
    assert_eq!(metrics.unusable_code_recompiles, 1);
    assert_eq!(metrics.disk_verifications, 0);
    drop(cache);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A record that filters one string column against a string parameter.
fn string_filter_record(
    dialect: &Arc<dyn Dialect>,
    layouts: &Arc<LayoutRegistry>,
) -> Arc<PlanRecord> {
    let mut cat = MemoryCatalog::new(1);
    cat.insert_collection(CollectionSchema {
        id: CollectionId(1),
        name: "t".to_owned(),
        fields: vec![FieldSchema {
            id: FieldId(0),
            name: "s".to_owned(),
            data_type: DataType::String,
            nullable: false,
        }],
    });
    let plan = PlanSpec {
        param_types: vec![DataType::String],
        root: PlanNode::Filter {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(1),
                projection: vec![FieldId(0)],
                reverse: false,
                include_meta: false,
            }),
            predicates: vec![Expr::Binary {
                op: BinaryOp::Eq,
                left: Box::new(Expr::Column(0)),
                right: Box::new(Expr::Param(0)),
            }],
        },
    };
    let mut plan_bytes = Vec::new();
    encode_plan(&plan, &mut plan_bytes).unwrap();
    let mut key_bytes = Vec::new();
    PlanKey::write_into(
        &mut key_bytes,
        1,
        layouts.digest(),
        dialect.digest(),
        &plan_bytes,
    );
    let prog = Arc::new(PlanLowerer::lower(&plan, &cat, &**dialect).unwrap());
    let mut bc = Vec::new();
    prog.encode(&mut bc).unwrap();
    Arc::new(PlanRecord::new(
        PlanKey::from_bytes(&key_bytes),
        plan_bytes.into_boxed_slice(),
        prog,
        bc.len(),
        RecordPins {
            dialect: Arc::clone(dialect),
            layouts: Arc::clone(layouts),
        },
    ))
}

/// A test gate with the generated filter loop on for lent batches.
static FILTER_LOOP_ON: [NativeEntry; 1] = [NativeEntry {
    class: KernelClass::FilterLoop,
    form: InputForm::LentBatch,
    on: true,
    min_rows: 1,
    cite: "test gate",
}];

fn drain_jobs(
    cache: &QueryCache,
    comp: &JitCompiler,
    dialect: &Arc<dyn Dialect>,
    layouts: &Arc<LayoutRegistry>,
) {
    while cache.run_job(Some(comp), 1, dialect, layouts) {}
}

#[test]
fn a_plan_with_two_selected_stages_gets_one_blob_holding_both() {
    let Ok(comp) = JitCompiler::new() else {
        return;
    };
    let (dialect, layouts) = plugs();
    let cache = QueryCache::open(
        sagax_cache::CacheConfig::memory()
            .max_memory(1024 * 1024)
            .load_mode(sagax_jit::LoadMode::Copied)
            .build()
            .unwrap(),
        Arc::new(CappedLedger::new(8 * 1024 * 1024)),
        Arc::new(NoopNotifier),
        None,
    )
    .unwrap()
    .with_native_tier(SimdTier::Avx512, true)
    .with_gate_entries(&FILTER_LOOP_ON);
    let rec = string_filter_record(&dialect, &layouts);
    assert!(cache.submit_add(Arc::clone(&rec)));
    drain_jobs(&cache, &comp, &dialect, &layouts);
    let hit = cache.lookup(rec.key.as_bytes()).unwrap();
    let classes: Vec<_> = hit
        .native_plan()
        .unwrap()
        .entries
        .iter()
        .map(|s| s.class)
        .collect();
    assert_eq!(classes, [KernelClass::FilterLoop, KernelClass::MultiFilter]);

    assert!(cache.request_compile(Arc::clone(&hit)));
    drain_jobs(&cache, &comp, &dialect, &layouts);
    let kernel = hit.native_slot.load().expect("the plan is compiled");
    assert_eq!(kernel.entries.len(), 2, "one blob holds both stages");
    assert_eq!(kernel.entries[0].class, KernelClass::FilterLoop);
    assert_eq!(kernel.entries[1].class, KernelClass::MultiFilter);
    assert_eq!(kernel.entries[0].offset, 0);
    assert!(kernel.entries[1].offset > 0 && (kernel.entries[1].offset as usize) < kernel.code_len);
    drop(kernel);
    let metrics = cache.metrics();
    assert_eq!(metrics.compiles, 1);
    assert_eq!(metrics.compile_rejections, 0);
}

#[test]
fn code_written_under_one_gate_is_compiled_again_under_another_and_never_runs() {
    let Ok(comp) = JitCompiler::new() else {
        return;
    };
    let dir = std::env::temp_dir().join(format!("sagax_gate_change_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let (dialect, layouts) = plugs();
    let rec = string_filter_record(&dialect, &layouts);

    // Under the first gate the plan selects the multi-part filter only (a string part ships
    // under its old rule on every tier).
    let first = open_dir_cache(&dir).with_native_tier(SimdTier::Avx512, true);
    assert!(first.submit_add(Arc::clone(&rec)));
    drain_jobs(&first, &comp, &dialect, &layouts);
    let hit = first.lookup(rec.key.as_bytes()).unwrap();
    assert!(first.request_compile(Arc::clone(&hit)));
    drain_jobs(&first, &comp, &dialect, &layouts);
    assert_eq!(hit.native_slot.load().unwrap().entries.len(), 1);
    drop(hit);
    drop(first);

    // Under the second it selects the generated filter loop as well: the stored code is for
    // another plan, so it is dropped unread and the record is compiled again.
    let second = open_dir_cache(&dir)
        .with_native_tier(SimdTier::Avx512, false)
        .with_gate_entries(&FILTER_LOOP_ON);
    drain_jobs(&second, &comp, &dialect, &layouts);
    let live = second
        .lookup(rec.key.as_bytes())
        .expect("the record is recovered");
    let metrics = second.metrics();
    assert_eq!(metrics.unusable_code_recompiles, 1);
    assert_eq!(
        metrics.disk_verifications, 0,
        "the old code is never loaded"
    );
    let kernel = live
        .native_slot
        .load()
        .expect("the record is compiled again");
    assert_eq!(kernel.entries.len(), 2);
    assert_eq!(kernel.entries[0].class, KernelClass::FilterLoop);
    drop(kernel);
    drop(live);
    drop(second);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A ledger that logs every call and refuses one request size.
struct LoggedLedger {
    inner: CappedLedger,
    refuse: usize,
    log: std::sync::Mutex<Vec<(bool, usize)>>,
}

impl Ledger for LoggedLedger {
    fn try_reserve(&self, bytes: usize) -> Result<()> {
        self.log.lock().unwrap().push((true, bytes));
        if bytes == self.refuse {
            return Err(SagaxError::MemoryBudgetExceeded {
                requested: bytes,
                available: 0,
            });
        }
        self.inner.try_reserve(bytes)
    }
    fn release(&self, bytes: usize) {
        self.log.lock().unwrap().push((false, bytes));
        self.inner.release(bytes);
    }
    fn used_bytes(&self) -> usize {
        self.inner.used_bytes()
    }
}

/// A copied-mode cache over `ledger` that charges `working` bytes for a filter loop compile.
fn working_cache(ledger: Arc<LoggedLedger>, working: usize) -> QueryCache {
    let mut bytes = [0usize; KernelClass::COUNT];
    bytes[KernelClass::FilterLoop.index()] = working;
    QueryCache::open(
        sagax_cache::CacheConfig::memory()
            .max_memory(1024 * 1024)
            .load_mode(sagax_jit::LoadMode::Copied)
            .build()
            .unwrap(),
        ledger,
        Arc::new(NoopNotifier),
        None,
    )
    .unwrap()
    .with_native_tier(SimdTier::Avx512, false)
    .with_gate_entries(&FILTER_LOOP_ON)
    .with_compile_working_bytes(bytes)
}

#[test]
fn a_compile_holds_the_working_memory_of_its_classes_in_the_ledger_while_it_runs() {
    let Ok(comp) = JitCompiler::new() else {
        return;
    };
    const WORKING: usize = 777_001;
    let (dialect, layouts) = plugs();
    let ledger = Arc::new(LoggedLedger {
        inner: CappedLedger::new(8 * 1024 * 1024),
        refuse: usize::MAX,
        log: std::sync::Mutex::new(Vec::new()),
    });
    let cache = working_cache(Arc::clone(&ledger), WORKING);
    let rec = string_filter_record(&dialect, &layouts);
    assert!(cache.submit_add(Arc::clone(&rec)));
    drain_jobs(&cache, &comp, &dialect, &layouts);
    let hit = cache.lookup(rec.key.as_bytes()).unwrap();
    ledger.log.lock().unwrap().clear();
    assert!(cache.request_compile(Arc::clone(&hit)));
    drain_jobs(&cache, &comp, &dialect, &layouts);
    assert!(hit.native_slot.load().is_some());

    let log = ledger.log.lock().unwrap().clone();
    let reserve = log
        .iter()
        .position(|e| *e == (true, WORKING))
        .expect("reserved");
    let release = log
        .iter()
        .position(|e| *e == (false, WORKING))
        .expect("released");
    // The code mapping is reserved after the compile and before the job ends: the working memory
    // was held across both.
    let mapping = log
        .iter()
        .position(|(r, n)| *r && *n != WORKING)
        .expect("mapped");
    assert!(reserve < mapping && mapping < release, "{log:?}");
}

#[test]
fn a_ledger_that_refuses_the_working_memory_stops_the_compile_and_frees_the_claim() {
    let Ok(comp) = JitCompiler::new() else {
        return;
    };
    const WORKING: usize = 777_002;
    let (dialect, layouts) = plugs();
    let ledger = Arc::new(LoggedLedger {
        inner: CappedLedger::new(8 * 1024 * 1024),
        refuse: WORKING,
        log: std::sync::Mutex::new(Vec::new()),
    });
    let cache = working_cache(Arc::clone(&ledger), WORKING);
    let rec = string_filter_record(&dialect, &layouts);
    assert!(cache.submit_add(Arc::clone(&rec)));
    drain_jobs(&cache, &comp, &dialect, &layouts);
    let hit = cache.lookup(rec.key.as_bytes()).unwrap();
    assert!(cache.request_compile(Arc::clone(&hit)));
    drain_jobs(&cache, &comp, &dialect, &layouts);
    let metrics = cache.metrics();
    assert!(hit.native_slot.load().is_none());
    assert_eq!(metrics.compiles, 0);
    assert_eq!(
        metrics.dropped_jobs, 0,
        "a refusal is not a dropped request"
    );
    assert_eq!(metrics.compile_working_refusals, 1);
    assert!(
        cache.request_compile(Arc::clone(&hit)),
        "a later run must be able to ask again"
    );
}
