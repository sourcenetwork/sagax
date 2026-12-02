// Expected behaviour: master plan 2.3 & 6.1 (same plan over same data produces equal
// results whether fed as row pages or lent column batches).

use std::sync::Arc;

use ephyra::{Config, Source, check};
use sagax::{
    CappedLedger, ExecutionKnobs, MemoryRowSink, MemorySpillStore, NativeHooks, PipelineDriver,
    PlanLowerer, SimdTable, StandardDialect,
};
use sagax_pbt::{
    OwnedColumns, SampleHost, borrow_params, drive_column_batches, drive_row_pages,
    gen_filter_plan, gen_rows, sample_catalog,
};

#[test]
fn prop_row_pages_equal_column_batches() {
    let cat = sample_catalog(1);
    let dialect = Arc::new(StandardDialect::new());

    check(&Config::default().tests(100), |g: &mut Source| {
        let rows = gen_rows(g, 32);
        let host = SampleHost::new(rows.clone());
        let cols = OwnedColumns::from_rows(&rows);
        let (plan, params) = gen_filter_plan(g);
        let p_refs = borrow_params(&params);
        let prog = Arc::new(
            PlanLowerer::lower(&plan, &cat, &*dialect).map_err(|e| e.to_string())?,
        );

        let mut d_row = PipelineDriver::new(
            Arc::clone(&prog),
            &p_refs,
            Arc::clone(&dialect) as Arc<dyn sagax::Dialect>,
            host.registry(),
            None,
            Arc::new(CappedLedger::new(4 * 1024 * 1024)),
            Arc::new(MemorySpillStore::new()),
            SimdTable::scalar(),
            ExecutionKnobs::default(),
            NativeHooks::default(),
            65536,
        )
        .map_err(|e| e.to_string())?;
        let mut s_row = MemoryRowSink::new();
        drive_row_pages(&mut d_row, &host, 7, 100, &mut s_row).map_err(|e| e.to_string())?;

        let mut d_col = PipelineDriver::new(
            prog,
            &p_refs,
            dialect.clone(),
            host.registry(),
            None,
            Arc::new(CappedLedger::new(4 * 1024 * 1024)),
            Arc::new(MemorySpillStore::new()),
            SimdTable::scalar(),
            ExecutionKnobs::default(),
            NativeHooks::default(),
            65536,
        )
        .map_err(|e| e.to_string())?;
        let mut s_col = MemoryRowSink::new();
        drive_column_batches(&mut d_col, &cols, 5, 100, &mut s_col)
            .map_err(|e| e.to_string())?;

        if s_row.rows != s_col.rows {
            return Err(format!(
                "row vs column mismatch: {:?} vs {:?}",
                s_row.rows, s_col.rows
            ));
        }
        Ok(())
    })
    .assert_passed();
}
