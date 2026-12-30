//! A ledger that refuses the memory of a run's stage table leaves the run, or the one-document
//! call, interpreted with the answer the interpreter gives, and counts the refusal once.

use core::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use sagax_vm::state::STAGE_ROW_BYTES;

use crate::run_count_tests::{entry, indexed, setup_ledger};
use crate::{CappedLedger, Ledger, MemoryRowSink, ParamValue, Result, SagaxError};

/// Refuses every reservation that is a few stage rows while `refuse` is set.
struct StageRefusingLedger {
    inner: CappedLedger,
    refuse: AtomicBool,
}

impl Ledger for StageRefusingLedger {
    fn try_reserve(&self, bytes: usize) -> Result<()> {
        let rows = bytes / STAGE_ROW_BYTES;
        if self.refuse.load(Ordering::Relaxed)
            && bytes.is_multiple_of(STAGE_ROW_BYTES)
            && (1..=8).contains(&rows)
        {
            return Err(SagaxError::MemoryBudgetExceeded {
                requested: bytes,
                available: 0,
            });
        }
        self.inner.try_reserve(bytes)
    }
    fn release(&self, bytes: usize) {
        self.inner.release(bytes);
    }
    fn used_bytes(&self) -> usize {
        self.inner.used_bytes()
    }
}

fn refusing() -> Arc<StageRefusingLedger> {
    Arc::new(StageRefusingLedger {
        inner: CappedLedger::new(64 * 1024 * 1024),
        refuse: AtomicBool::new(false),
    })
}

#[test]
fn a_refused_stage_table_leaves_a_run_interpreted_and_counts_the_refusal_once() {
    let ledger = refusing();
    let walk = [crate::KernelClass::LayoutWalk];
    let (engine, bytes, raw) = setup_ledger(
        false,
        crate::CompilePolicy::FirstRun,
        &walk,
        Some(Arc::clone(&ledger) as Arc<dyn Ledger>),
    );
    let mut ws = engine.workspace();
    let prep = indexed(&engine, &mut ws, &bytes);
    let params = [ParamValue::Int64(2)];
    let expected = prep
        .eval_single_doc(&mut ws, &params, &entry(&raw))
        .unwrap();
    while engine.run_job() {}
    assert!(prep.has_native_code());

    ledger.refuse.store(true, Ordering::Relaxed);
    let mut fresh = engine.workspace();
    let first = [entry(&raw)];
    let mut sink = MemoryRowSink::default();
    let mut run = prep.start_in_workspace(&mut fresh, &params).unwrap();
    let mut pages = 0u64;
    let mut current: Option<crate::RowPage<'_>> = None;
    let mut resumes = 0;
    loop {
        resumes += 1;
        match run
            .resume(current.map(crate::ResumeInput::Page), 1_000, &mut sink)
            .unwrap()
        {
            crate::Step::Done => break,
            crate::Step::NeedPage(_) => {
                let entries: &[crate::RowEntry<'_>] = if pages == 0 { &first } else { &[] };
                pages += 1;
                current = Some(crate::RowPage {
                    page_id: pages,
                    entries,
                });
            }
            crate::Step::Yield => {}
            other => panic!("unexpected step {other:?}"),
        }
    }
    drop(run);
    assert!(resumes > 1);
    assert_eq!(sink.rows.len(), usize::from(expected));
    assert_eq!(
        engine.metrics().cache.native_load_refusals,
        1,
        "counted at the start, not again at each resume"
    );
}

#[test]
fn a_refused_stage_table_leaves_a_single_document_call_interpreted() {
    let ledger = refusing();
    let walk = [crate::KernelClass::LayoutWalk];
    let (engine, bytes, raw) = setup_ledger(
        false,
        crate::CompilePolicy::FirstRun,
        &walk,
        Some(Arc::clone(&ledger) as Arc<dyn Ledger>),
    );
    let mut ws = engine.workspace();
    let prep = indexed(&engine, &mut ws, &bytes);
    let params = [ParamValue::Int64(2)];
    let expected = prep
        .eval_single_doc(&mut ws, &params, &entry(&raw))
        .unwrap();
    while engine.run_job() {}
    assert!(prep.has_native_code());

    ledger.refuse.store(true, Ordering::Relaxed);
    let mut fresh = engine.workspace();
    let got = prep
        .eval_single_doc(&mut fresh, &params, &entry(&raw))
        .unwrap();
    assert_eq!(got, expected);
    assert!(engine.metrics().cache.native_load_refusals >= 1);
    assert_eq!(fresh.scratch.as_ref().map(|s| s.native_calls()), Some(0));
}

#[cfg(all(feature = "jit", unix))]
#[test]
fn a_plan_whose_code_has_an_entry_out_of_bounds_runs_interpreted() {
    use crate::cache::record::{EntryRef, LoadedKernel, ReleaseQueue, SegmentMapping};
    use crate::jit::{CodeTag, ExecutableMapping};

    let ledger = refusing();
    let walk = [crate::KernelClass::LayoutWalk];
    let (engine, bytes, raw) = setup_ledger(
        false,
        crate::CompilePolicy::FirstRun,
        &walk,
        Some(Arc::clone(&ledger) as Arc<dyn Ledger>),
    );
    let mut ws = engine.workspace();
    let prep = indexed(&engine, &mut ws, &bytes);
    let params = [ParamValue::Int64(2)];
    let expected = prep
        .eval_single_doc(&mut ws, &params, &entry(&raw))
        .unwrap();
    while engine.run_job() {}
    assert!(prep.has_native_code());
    let class = prep.record.native_plan().unwrap().entries[0].class;
    let form = prep.record.native_plan().unwrap().entries[0].form;

    // Its code goes, and the next code offered has an entry past its mapping: it is refused.
    prep.record.native_slot.store_none();
    let map = ExecutableMapping::from_copied_bytes(&[0xC3u8; 8]).unwrap();
    let seg_map = Arc::new(SegmentMapping::new(
        map,
        0,
        None,
        Arc::new(ReleaseQueue::new(4)),
    ));
    let bad = EntryRef {
        op_index: 0,
        class,
        form,
        offset: 64,
    };
    let published = prep.record.publish_kernel(LoadedKernel::new(
        seg_map,
        8,
        CodeTag::current("", "", ""),
        Box::new([bad]),
    ));
    assert!(published.is_err());
    assert!(!prep.has_native_code());

    let mut fresh = engine.workspace();
    let got = prep
        .eval_single_doc(&mut fresh, &params, &entry(&raw))
        .unwrap();
    assert_eq!(
        got, expected,
        "an invalid entry must fall back to the interpreter"
    );
    assert_eq!(fresh.scratch.as_ref().map(|s| s.native_calls()), Some(0));

    // A normal run of the invalid kernel also finishes interpreted and wrong-entry-free.
    let mut sink = MemoryRowSink::default();
    let mut run = prep.start_in_workspace(&mut ws, &params).unwrap();
    let mut pages = 0u64;
    let first = [entry(&raw)];
    let mut input: Option<crate::ResumeInput<'_>> = None;
    loop {
        let step = run.resume(input.take(), 1_000, &mut sink).unwrap();
        match step {
            crate::Step::Done => break,
            crate::Step::NeedPage(_) => {
                let entries: &[crate::RowEntry<'_>] = if pages == 0 { &first } else { &[] };
                pages += 1;
                input = Some(crate::ResumeInput::Page(crate::RowPage {
                    page_id: pages,
                    entries,
                }));
            }
            crate::Step::Yield => {}
            other => panic!("unexpected step {other:?}"),
        }
    }
    drop(run);
    assert_eq!(sink.rows.len(), usize::from(expected));
}
