// Expected behaviour: master plan 2.5 & 6 (interpreter matches ReferenceEvaluator
// on generated plans and random data including nulls and extreme values).

use std::sync::Arc;

use ephyra::{Config, Source, check};
use sagax::{
    CappedLedger, ExecutionKnobs, MemoryRowSink, MemorySpillStore, NativeHooks, PipelineDriver,
    PlanLowerer, ReferenceEvaluator, SimdTable, StandardDialect,
};
use sagax_pbt::{
    SampleHost, borrow_params, drive_row_pages, gen_filter_plan, gen_rows, sample_catalog,
};

#[test]
fn prop_interpreter_matches_reference_evaluator() {
    let cat = sample_catalog(1);
    let dialect = Arc::new(StandardDialect::new());

    check(&Config::default().tests(120), |g: &mut Source| {
        let rows = gen_rows(g, 32);
        let host = SampleHost::new(rows);
        let (plan, params) = gen_filter_plan(g);

        let ref_eval = ReferenceEvaluator::new(&*dialect, &host);
        let p_refs = borrow_params(&params);
        let expected = ref_eval
            .eval(&plan, &p_refs, None)
            .map_err(|e| e.to_string())?;

        let prog = Arc::new(
            PlanLowerer::lower(&plan, &cat, &*dialect).map_err(|e| e.to_string())?,
        );
        let mut driver = PipelineDriver::new(
            prog,
            &p_refs,
            Arc::clone(&dialect) as Arc<dyn sagax::Dialect>,
            host.registry(),
            None,
            Arc::new(CappedLedger::new(4 * 1024 * 1024)),
            Arc::new(MemorySpillStore::new()),
            SimdTable::detect(sagax::SimdTier::Avx512),
            ExecutionKnobs::default(),
            NativeHooks::default(),
            64 * 1024,
        )
        .map_err(|e| e.to_string())?;

        let mut sink = MemoryRowSink::new();
        drive_row_pages(&mut driver, &host, 8, 64, &mut sink).map_err(|e| e.to_string())?;
        if sink.rows != expected {
            return Err(format!(
                "interpreter mismatch: got {:?}, expected {:?}",
                sink.rows, expected
            ));
        }
        Ok(())
    })
    .assert_passed();
}
