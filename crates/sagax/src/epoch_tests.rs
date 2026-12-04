//! Coldest-first trimming under the cache epoch: a worker stores the epoch it reads into its
//! record at the end of a query, and each job that works advances it.

use std::sync::Arc;

use sagax_cache::CacheConfig;
use sagax_core::{
    CollectionId, CollectionSchema, CostClass, DataType, FieldId, FieldSchema, FuncId, FuncMeta,
    MemoryCatalog,
};

use crate::{Engine, MemoryRowSink, PlanNode, ResumeInput, StandardDialect, Step, Workspace};

fn engine(max_memory: u64) -> Engine {
    let mut cat = MemoryCatalog::new(1);
    cat.insert_collection(CollectionSchema {
        id: CollectionId(1),
        name: "t".to_owned(),
        fields: (0..3)
            .map(|i| FieldSchema {
                id: FieldId(i),
                name: format!("f{i}"),
                data_type: DataType::Int64,
                nullable: false,
            })
            .collect(),
    });
    Engine::builder()
        .catalog(Arc::new(cat))
        .dialect(Arc::new(StandardDialect::new()))
        .cache(
            CacheConfig::memory()
                .max_memory(max_memory)
                .build()
                .unwrap(),
        )
        .build()
        .unwrap()
}

/// The canonical bytes of a scan of field `field`: one distinct plan per field.
fn plan(ws: &mut Workspace, field: u32) -> Vec<u8> {
    let node = PlanNode::Scan {
        collection: CollectionId(1),
        projection: vec![FieldId(field)],
        reverse: false,
        include_meta: false,
    };
    ws.plan_builder(&[]).unwrap().finish_node(&node).unwrap();
    ws.plan_bytes().to_vec()
}

/// Prepare `bytes` and run it over an empty input to its end.
fn run_once(engine: &Engine, ws: &mut Workspace, bytes: &[u8]) {
    let prep = engine.prepare(ws, bytes).unwrap();
    let mut run = prep.start_in_workspace(ws, &[]).unwrap();
    let mut sink = MemoryRowSink::default();
    assert!(matches!(
        run.resume(None, 64, &mut sink).unwrap(),
        Step::NeedPage(_)
    ));
    let done = run
        .resume(
            Some(ResumeInput::DecodedRows {
                rows: Vec::new(),
                eof: true,
            }),
            64,
            &mut sink,
        )
        .unwrap();
    assert!(matches!(done, Step::Done));
    run.recycle_into(ws);
}

#[test]
fn run_end_stores_the_epoch_it_read_in_its_record() {
    let engine = engine(1 << 20);
    let mut ws = engine.workspace();
    let bytes = plan(&mut ws, 0);
    let _ = engine.prepare(&mut ws, &bytes).unwrap();
    while engine.run_job() {}
    let epoch = engine.inner.cache.epoch();
    assert!(epoch > 1, "the add job advanced the epoch");

    run_once(&engine, &mut ws, &bytes);
    let prep = engine.prepare(&mut ws, &bytes).unwrap();
    assert_eq!(
        prep.record
            .counts
            .last_used_tick
            .load(core::sync::atomic::Ordering::Relaxed),
        epoch
    );
}

#[test]
fn trimming_evicts_the_record_used_longest_ago() {
    // Two records fit and three do not: the third add trims one, the coldest.
    let probe = engine(1 << 20);
    let mut pws = probe.workspace();
    for f in 0..2 {
        let bytes = plan(&mut pws, f);
        let _ = probe.prepare(&mut pws, &bytes).unwrap();
    }
    let cap = probe.metrics().cache.memory_bytes + 8;

    // Both orders, so a tie broken by the index's iteration order cannot pass by luck.
    for (old, new) in [(0u32, 1u32), (1, 0)] {
        let engine = engine(cap);
        let mut ws = engine.workspace();
        for field in [old, new] {
            let bytes = plan(&mut ws, field);
            let _ = engine.prepare(&mut ws, &bytes).unwrap();
            while engine.run_job() {}
            run_once(&engine, &mut ws, &bytes);
        }
        let third = plan(&mut ws, 2);
        let _ = engine.prepare(&mut ws, &third).unwrap();
        while engine.run_job() {}
        assert_eq!(engine.metrics().cache.index_len, 2);

        let before = ws.metrics();
        let new_bytes = plan(&mut ws, new);
        let _ = engine.prepare(&mut ws, &new_bytes).unwrap();
        assert_eq!(ws.metrics().hits, before.hits + 1, "the newer record stays");
        let old_bytes = plan(&mut ws, old);
        let _ = engine.prepare(&mut ws, &old_bytes).unwrap();
        assert_eq!(
            ws.metrics().misses,
            before.misses + 1,
            "the older record was trimmed"
        );
    }
}

#[test]
fn a_miss_that_coalesces_onto_a_recovered_record_runs_on_it() {
    let engine = engine(1 << 20);
    let mut ws = engine.workspace();
    let bytes = plan(&mut ws, 0);
    // The record a recovery job made for this plan while the miss was lowering it.
    let donor = self::engine(1 << 20);
    let made = donor.prepare(&mut ws, &bytes).unwrap();
    let recovered = Arc::new(sagax_cache::PlanRecord::new(
        made.record.key.clone(),
        made.record.plan_bytes.clone(),
        Arc::clone(&made.record.program),
        0,
        sagax_cache::RecordPins {
            dialect: engine.inner.dialect.load().clone(),
            layouts: engine.inner.layouts.load().clone(),
        },
    ));
    let recovered = engine.inner.cache.register_or_get(recovered);

    let cat = engine.inner.catalog.load();
    let prep = engine
        .prepare_miss(
            &bytes,
            made.record.key.as_bytes(),
            &**cat,
            &engine.inner.dialect.load(),
            &engine.inner.layouts.load(),
        )
        .unwrap();
    assert!(Arc::ptr_eq(&prep.record, &recovered));
    let run = prep.start_in_workspace(&mut ws, &[]).unwrap();
    run.recycle_into(&mut ws);
}

/// A dialect whose digest differs from the standard one.
fn other_dialect() -> Arc<StandardDialect> {
    let mut d = StandardDialect::new();
    d.register(FuncMeta {
        id: FuncId(900_000),
        name: "other".to_owned(),
        arg_types: Vec::new(),
        return_type: DataType::Int64,
        cost: CostClass::Cheap,
        fallible: false,
        strict_null: false,
    });
    Arc::new(d)
}

#[test]
fn replacing_the_dialect_drops_the_plans_pinned_to_the_old_one() {
    let engine = engine(1 << 20);
    let mut ws = engine.workspace();
    let bytes = plan(&mut ws, 0);
    let _ = engine.prepare(&mut ws, &bytes).unwrap();
    while engine.run_job() {}
    assert_eq!(engine.metrics().cache.index_len, 1);

    engine.update_dialect(other_dialect());
    while engine.run_job() {}
    assert_eq!(
        engine.metrics().cache.index_len,
        0,
        "the plan under the old dialect left the cache"
    );
    assert_eq!(engine.metrics().cache.memory_bytes, 0);
}

#[test]
fn a_plan_a_handle_holds_stays_when_the_dialect_changes() {
    let engine = engine(1 << 20);
    let mut ws = engine.workspace();
    let bytes = plan(&mut ws, 0);
    let held = engine.prepare(&mut ws, &bytes).unwrap().keep();
    while engine.run_job() {}

    engine.update_dialect(other_dialect());
    while engine.run_job() {}
    assert_eq!(engine.metrics().cache.index_len, 1, "a held plan is kept");
    drop(held);
}

#[test]
fn one_plan_handle_starts_two_runs_at_once() {
    let engine = engine(1 << 20);
    let mut ws = engine.workspace();
    let mut other = engine.workspace();
    let bytes = plan(&mut ws, 0);
    let prep = engine.prepare(&mut ws, &bytes).unwrap();
    let first = prep.start_in_workspace(&mut ws, &[]).unwrap();
    let second = prep.start_in_workspace(&mut other, &[]).unwrap();
    first.recycle_into(&mut ws);
    second.recycle_into(&mut other);
}

/// A copy of `prep`'s record, not in the index, then an indexed record of the same key.
fn plan_with_a_replaced_record<'e>(
    engine: &'e Engine,
    ws: &mut Workspace,
    bytes: &[u8],
) -> (crate::PreparedPlan<'e>, Arc<sagax_cache::PlanRecord>) {
    let mut prep = engine.prepare(ws, bytes).unwrap();
    let own = Arc::new(sagax_cache::PlanRecord::new(
        prep.record.key.clone(),
        prep.record.plan_bytes.clone(),
        Arc::clone(&prep.record.program),
        0,
        sagax_cache::RecordPins {
            dialect: engine.inner.dialect.load().clone(),
            layouts: engine.inner.layouts.load().clone(),
        },
    ));
    let indexed = Arc::clone(&prep.record);
    assert!(indexed.in_index.load(std::sync::atomic::Ordering::Acquire));
    prep.record = own;
    (prep, indexed)
}

#[test]
fn runs_of_a_plan_with_a_replaced_record_clone_no_handles() {
    let engine = engine(1 << 20);
    let mut ws = engine.workspace();
    let bytes = plan(&mut ws, 0);
    let (prep, indexed) = plan_with_a_replaced_record(&engine, &mut ws, &bytes);

    // The first start settles on the indexed record and stores it in the handle.
    prep.start_in_workspace(&mut ws, &[])
        .unwrap()
        .recycle_into(&mut ws);
    let record_refs = Arc::strong_count(&indexed);
    let program_refs = Arc::strong_count(&indexed.program);

    let first = prep.start_in_workspace(&mut ws, &[]).unwrap();
    let second = prep.start_in_workspace(&mut ws, &[]).unwrap();
    assert_eq!(Arc::strong_count(&indexed), record_refs);
    assert_eq!(Arc::strong_count(&indexed.program), program_refs);
    first.recycle_into(&mut ws);
    second.recycle_into(&mut ws);
}

#[test]
fn shadow_sampling_counts_runs_per_workspace() {
    use crate::engine::take_shadow_sample;
    use std::cell::Cell;

    let (a, b) = (Cell::new(0), Cell::new(0));
    let picks = |c: &Cell<u64>| (0..7).map(|_| take_shadow_sample(c, 3)).collect::<Vec<_>>();
    let expect = [true, false, false, true, false, false, true];
    assert_eq!(picks(&a), expect);
    assert_eq!(
        picks(&b),
        expect,
        "another workspace counts from its own start"
    );
    assert!(
        take_shadow_sample(&Cell::new(0), 1_000_000),
        "a fresh workspace samples its first run"
    );
}

#[test]
fn a_settled_record_the_index_trimmed_is_queued_again_by_the_plan() {
    let probe = engine(1 << 20);
    let mut pws = probe.workspace();
    for f in 0..2 {
        let bytes = plan(&mut pws, f);
        let _ = probe.prepare(&mut pws, &bytes).unwrap();
    }
    let cap = probe.metrics().cache.memory_bytes + 8;

    let engine = engine(cap);
    let mut ws = engine.workspace();
    let bytes = plan(&mut ws, 0);
    let (prep, indexed) = plan_with_a_replaced_record(&engine, &mut ws, &bytes);
    while engine.run_job() {}
    prep.start_in_workspace(&mut ws, &[])
        .unwrap()
        .recycle_into(&mut ws);
    for field in [1, 2] {
        let other = plan(&mut ws, field);
        let _ = engine.prepare(&mut ws, &other).unwrap();
        while engine.run_job() {}
        run_once(&engine, &mut ws, &other);
    }
    assert!(
        !indexed.in_index.load(std::sync::atomic::Ordering::Acquire),
        "memory trim removed the settled record"
    );

    prep.start_in_workspace(&mut ws, &[])
        .unwrap()
        .recycle_into(&mut ws);
    while engine.run_job() {}
    let hits = ws.metrics().hits;
    let again = engine.prepare(&mut ws, &bytes).unwrap();
    assert_eq!(
        ws.metrics().hits,
        hits + 1,
        "the plan's own record is indexed again"
    );
    assert!(Arc::ptr_eq(&again.record, &prep.record));
}

struct Rows(Vec<Vec<crate::ScalarValue>>);

impl crate::ReferenceHost for Rows {
    fn scan_collection(
        &self,
        _: CollectionId,
        _: &[FieldId],
        _: bool,
        _: bool,
    ) -> crate::Result<Vec<Vec<crate::ScalarValue>>> {
        Ok(self.0.clone())
    }
    fn scan_index(
        &self,
        _: CollectionId,
        _: crate::IndexId,
        _: &[FieldId],
        _: bool,
        _: Option<(&crate::ScalarValue, &crate::ScalarValue)>,
        _: bool,
    ) -> crate::Result<Vec<Vec<crate::ScalarValue>>> {
        Ok(Vec::new())
    }
    fn lookup_keys(
        &self,
        _: CollectionId,
        _: &[crate::ScalarValue],
        _: &[FieldId],
    ) -> crate::Result<Vec<(crate::ScalarValue, Vec<crate::ScalarValue>)>> {
        Ok(Vec::new())
    }
    fn host_source(&self, _: crate::SourceId) -> crate::Result<Vec<Vec<crate::ScalarValue>>> {
        Ok(Vec::new())
    }
    fn host_step(
        &self,
        _: crate::HostStepId,
        _: &[Vec<crate::ScalarValue>],
    ) -> crate::Result<Vec<Vec<crate::ScalarValue>>> {
        Ok(Vec::new())
    }
}

/// Start `prep` once, feed it `rows` as the whole input and return what it emits.
fn run_rows(
    prep: &crate::PreparedPlan<'_>,
    ws: &mut Workspace,
    rows: &[Vec<crate::ScalarValue>],
) -> Vec<Vec<crate::ScalarValue>> {
    let mut run = prep.start_in_workspace(ws, &[]).unwrap();
    let mut sink = MemoryRowSink::default();
    assert!(matches!(
        run.resume(None, 64, &mut sink).unwrap(),
        Step::NeedPage(_)
    ));
    let input = ResumeInput::DecodedRows {
        rows: rows.to_vec(),
        eof: true,
    };
    assert!(matches!(
        run.resume(Some(input), 64, &mut sink).unwrap(),
        Step::Done
    ));
    run.recycle_into(ws);
    sink.rows
}

#[test]
fn a_handle_whose_settled_record_was_trimmed_takes_the_shared_record_again() {
    let probe = engine(1 << 20);
    let mut pws = probe.workspace();
    for f in 0..2 {
        let bytes = plan(&mut pws, f);
        let _ = probe.prepare(&mut pws, &bytes).unwrap();
    }
    let cap = probe.metrics().cache.memory_bytes + 8;

    let engine = engine(cap);
    let mut ws = engine.workspace();
    let bytes = plan(&mut ws, 0);
    let (prep, indexed) = plan_with_a_replaced_record(&engine, &mut ws, &bytes);
    while engine.run_job() {}
    prep.start_in_workspace(&mut ws, &[])
        .unwrap()
        .recycle_into(&mut ws);
    for field in [1, 2] {
        let other = plan(&mut ws, field);
        let _ = engine.prepare(&mut ws, &other).unwrap();
        while engine.run_job() {}
        run_once(&engine, &mut ws, &other);
    }
    assert!(
        !indexed.in_index.load(std::sync::atomic::Ordering::Acquire),
        "memory trim removed the settled record"
    );

    // Another record of the same key is indexed before the handle starts again.
    let shared = engine.prepare(&mut ws, &bytes).unwrap();
    while engine.run_job() {}
    assert!(
        shared
            .record
            .in_index
            .load(std::sync::atomic::Ordering::Acquire)
    );
    assert!(!Arc::ptr_eq(&shared.record, &indexed));
    assert!(!Arc::ptr_eq(&shared.record, &prep.record));

    let (record_refs, program_refs) = (
        Arc::strong_count(&shared.record),
        Arc::strong_count(&shared.record.program),
    );
    let uses = shared
        .record
        .counts
        .use_count
        .load(std::sync::atomic::Ordering::Relaxed);
    let rows: Vec<Vec<crate::ScalarValue>> =
        (5..8).map(|v| vec![crate::ScalarValue::Int64(v)]).collect();
    let got = run_rows(&prep, &mut ws, &rows);
    let spec = crate::PlanSpec {
        param_types: Vec::new(),
        root: PlanNode::Scan {
            collection: CollectionId(1),
            projection: vec![FieldId(0)],
            reverse: false,
            include_meta: false,
        },
    };
    let dialect = StandardDialect::new();
    let want = crate::ReferenceEvaluator::new(&dialect, &Rows(rows))
        .eval(&spec, &[], None)
        .unwrap();
    assert_eq!(got, want);
    assert_eq!(
        shared
            .record
            .counts
            .use_count
            .load(std::sync::atomic::Ordering::Relaxed),
        uses + 1,
        "the start ran the record another handle indexed"
    );
    assert_eq!(Arc::strong_count(&shared.record), record_refs);
    assert_eq!(Arc::strong_count(&shared.record.program), program_refs);
}

#[test]
fn a_start_that_finds_the_settled_cell_mid_store_runs_the_found_record_and_gives_it_back() {
    let engine = engine(1 << 20);
    let mut ws = engine.workspace();
    let bytes = plan(&mut ws, 0);
    let (mut prep, indexed) = plan_with_a_replaced_record(&engine, &mut ws, &bytes);
    prep.settled = crate::settled::SetOnce::storing();
    let (record_refs, program_refs) = (
        Arc::strong_count(&indexed),
        Arc::strong_count(&indexed.program),
    );
    let uses = indexed
        .counts
        .use_count
        .load(std::sync::atomic::Ordering::Relaxed);
    let rows: Vec<Vec<crate::ScalarValue>> =
        (5..8).map(|v| vec![crate::ScalarValue::Int64(v)]).collect();
    let got = run_rows(&prep, &mut ws, &rows);
    let spec = crate::PlanSpec {
        param_types: Vec::new(),
        root: PlanNode::Scan {
            collection: CollectionId(1),
            projection: vec![FieldId(0)],
            reverse: false,
            include_meta: false,
        },
    };
    let dialect = StandardDialect::new();
    let want = crate::ReferenceEvaluator::new(&dialect, &Rows(rows))
        .eval(&spec, &[], None)
        .unwrap();
    assert_eq!(got, want);
    assert_eq!(
        indexed
            .counts
            .use_count
            .load(std::sync::atomic::Ordering::Relaxed),
        uses + 1,
        "the start ran the indexed record"
    );
    assert!(prep.settled.get().is_none());
    assert_eq!(Arc::strong_count(&indexed), record_refs);
    assert_eq!(Arc::strong_count(&indexed.program), program_refs);
}
