// Expected behaviour: master plan 2.4, 2.14 & 6.1 (nested NestJoin results match
// ReferenceEvaluator regardless of page cut or child ordering/limit).

use std::sync::Arc;

use ephyra::{Config, Source};
use sagax::{
    CappedLedger, CollectionId, ExecutionKnobs, Expr, FieldId, MemoryRowSink, MemorySpillStore,
    NativeHooks, NullOrder, PipelineDriver, PlanLowerer, PlanNode, PlanSpec, ReferenceEvaluator,
    SimdTable, SortDir, SortKeySpec, StandardDialect,
};
use sagax_pbt::{SampleHost, check_source, drive_row_pages, gen_rows, sample_catalog};

#[test]
fn prop_nested_join_matches_reference() {
    let cat = sample_catalog(1);
    let dialect = Arc::new(StandardDialect::new());

    check_source(&Config::default().tests(60), |g: &mut Source| {
        let rows = gen_rows(g, 16);
        let host = SampleHost::new(rows);
        let lim = g.int(0i64..=5);

        let plan = PlanSpec {
            param_types: vec![sagax::DataType::Int64],
            root: PlanNode::NestJoin {
                parent: Box::new(PlanNode::Scan {
                    collection: CollectionId(1),
                    projection: vec![FieldId(0), FieldId(1)],
                    reverse: false,
                    include_meta: false,
                }),
                child: Box::new(PlanNode::Scan {
                    collection: CollectionId(1),
                    projection: vec![FieldId(0), FieldId(1)],
                    reverse: false,
                    include_meta: false,
                }),
                parent_key: Expr::Column(1),
                child_key: Expr::Column(1),
                child_sort: vec![SortKeySpec {
                    expr: Expr::Column(0),
                    dir: SortDir::Asc,
                    nulls: NullOrder::NullsLast,
                }],
                child_limit_param: Some(0),
                child_offset_param: None,
            },
        };

        let p_refs = [sagax::ParamValue::Int64(lim)];
        let expected = ReferenceEvaluator::new(&*dialect, &host)
            .eval(&plan, &p_refs, None)
            .map_err(|e| e.to_string())?;

        let prog = Arc::new(PlanLowerer::lower(&plan, &cat, &*dialect).map_err(|e| e.to_string())?);
        let mut driver = PipelineDriver::new(
            prog,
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
        let mut sink = MemoryRowSink::new();
        let page_cut = g.int(1usize..=8);
        drive_row_pages(&mut driver, &host, page_cut, 5, &mut sink).map_err(|e| e.to_string())?;

        if sink.rows != expected {
            return Err("NestJoin mismatch against reference".to_owned());
        }
        Ok(())
    })
    .assert_passed();
}
