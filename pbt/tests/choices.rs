// Expected behaviour: master plan 2.12 & 6.1 (results never depend on chunk size,
// filter evaluation order, selection representation, or compaction threshold).

use std::sync::Arc;

use ephyra::{Config, Source};
use sagax::{
    CappedLedger, ExecutionKnobs, MemoryRowSink, MemorySpillStore, NativeHooks, PipelineDriver,
    PlanLowerer, SelectionMode, SimdTable, StandardDialect,
};
use sagax_pbt::{
    SampleHost, borrow_params, check_source, drive_row_pages, gen_filter_plan, gen_rows,
    sample_catalog,
};

#[test]
fn prop_choices_do_not_affect_results() {
    let cat = sample_catalog(1);
    let dialect = Arc::new(StandardDialect::new());

    check_source(&Config::default().tests(80), |g: &mut Source| {
        let rows = gen_rows(g, 40);
        let host = SampleHost::new(rows);
        let (plan, params) = gen_filter_plan(g);
        let p_refs = borrow_params(&params);
        let prog = Arc::new(PlanLowerer::lower(&plan, &cat, &*dialect).map_err(|e| e.to_string())?);

        let knobs_a = ExecutionKnobs {
            chunk_cap: *g.pick(&[2usize, 7, 16, 1024]),
            compact_threshold: 0.0,
            bitmap_threshold: 1.0,
            selection_mode: SelectionMode::Indices,
        };
        let knobs_b = ExecutionKnobs {
            chunk_cap: *g.pick(&[3usize, 11, 256, 4096]),
            compact_threshold: 0.9,
            bitmap_threshold: 0.1,
            selection_mode: SelectionMode::Bitmap,
        };

        let mut d_a = PipelineDriver::new(
            Arc::clone(&prog),
            &p_refs,
            Arc::clone(&dialect) as Arc<dyn sagax::Dialect>,
            host.registry(),
            None,
            Arc::new(CappedLedger::new(4 * 1024 * 1024)),
            Arc::new(MemorySpillStore::new()),
            SimdTable::scalar(),
            knobs_a,
            NativeHooks::default(),
            65536,
        )
        .map_err(|e| e.to_string())?;
        let mut s_a = MemoryRowSink::new();
        drive_row_pages(&mut d_a, &host, 13, 100, &mut s_a).map_err(|e| e.to_string())?;

        let mut d_b = PipelineDriver::new(
            prog,
            &p_refs,
            dialect.clone(),
            host.registry(),
            None,
            Arc::new(CappedLedger::new(4 * 1024 * 1024)),
            Arc::new(MemorySpillStore::new()),
            SimdTable::scalar(),
            knobs_b,
            NativeHooks::default(),
            65536,
        )
        .map_err(|e| e.to_string())?;
        let mut s_b = MemoryRowSink::new();
        drive_row_pages(&mut d_b, &host, 5, 100, &mut s_b).map_err(|e| e.to_string())?;

        if s_a.rows != s_b.rows {
            return Err("adaptive execution choices changed output".to_owned());
        }
        Ok(())
    })
    .assert_passed();
}
