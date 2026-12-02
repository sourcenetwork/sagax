// Expected behaviour: master plan 2.4 & 6.1 (driver output does not depend on page cuts,
// row budget, sink yields, or dropping mid-run without leaking ledger memory).

use std::sync::Arc;

use ephyra::{Config, Source, check};
use sagax::{
    CappedLedger, ExecutionKnobs, Ledger, MemoryRowSink, MemorySpillStore, NativeHooks,
    PipelineDriver, PlanLowerer, ReferenceEvaluator, SimdTable, StandardDialect,
};
use sagax_pbt::{
    SampleHost, borrow_params, drive_row_pages, gen_filter_plan, gen_rows, sample_catalog,
};

#[test]
fn prop_driver_page_cut_budget_and_cancel_safety() {
    let cat = sample_catalog(1);
    let dialect = Arc::new(StandardDialect::new());

    check(&Config::default().tests(100), |g: &mut Source| {
        let rows = gen_rows(g, 24);
        let host = SampleHost::new(rows);
        let (plan, params) = gen_filter_plan(g);
        let p_refs = borrow_params(&params);
        let expected = ReferenceEvaluator::new(&*dialect, &host)
            .eval(&plan, &p_refs, None)
            .map_err(|e| e.to_string())?;
        let prog = Arc::new(
            PlanLowerer::lower(&plan, &cat, &*dialect).map_err(|e| e.to_string())?,
        );

        let page_cut = g.int(1usize..=12);
        let budget = g.int(1usize..=7);
        let yield_every = g.int(1usize..=5);

        let ledger: Arc<dyn Ledger> = Arc::new(CappedLedger::new(1024 * 1024));
        let mut driver = PipelineDriver::new(
            Arc::clone(&prog),
            &p_refs,
            Arc::clone(&dialect) as Arc<dyn sagax::Dialect>,
            host.registry(),
            None,
            Arc::clone(&ledger),
            Arc::new(MemorySpillStore::new()),
            SimdTable::scalar(),
            ExecutionKnobs::default(),
            NativeHooks::default(),
            4096,
        )
        .map_err(|e| e.to_string())?;

        let mut sink = MemoryRowSink::with_yield_every(yield_every);
        drive_row_pages(&mut driver, &host, page_cut, budget, &mut sink)
            .map_err(|e| e.to_string())?;
        if sink.rows != expected {
            return Err("cut/budget/yield changed output".to_owned());
        }
        drop(driver);
        if ledger.used_bytes() != 0 {
            return Err(format!("ledger leaked {} bytes", ledger.used_bytes()));
        }

        // Dropping mid-run leaks nothing.
        let mut early = PipelineDriver::new(
            prog,
            &p_refs,
            dialect.clone(),
            host.registry(),
            None,
            Arc::clone(&ledger),
            Arc::new(MemorySpillStore::new()),
            SimdTable::scalar(),
            ExecutionKnobs::default(),
            NativeHooks::default(),
            4096,
        )
        .map_err(|e| e.to_string())?;
        let mut tmp_sink = MemoryRowSink::new();
        let _ = early.resume(None, 1, &mut tmp_sink);
        drop(early);
        if ledger.used_bytes() != 0 {
            return Err("cancelled run leaked ledger bytes".to_owned());
        }
        Ok(())
    })
    .assert_passed();
}
