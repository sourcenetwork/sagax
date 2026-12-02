// Expected behaviour: master plan 5 & 6.1 (Sort, Aggregate, and HashJoin match
// ReferenceEvaluator under tight memory budgets forcing real spills, with zero leaked memory).

use std::sync::Arc;

use ephyra::{Config, Source, check};
use sagax::{
    AggSpec, AggregateKind, CappedLedger, CollectionId, ExecutionKnobs, Expr, FieldId, JoinKind,
    Ledger, MemoryRowSink, MemorySpillStore, NativeHooks, NullOrder, PipelineDriver, PlanLowerer,
    PlanNode, PlanSpec, ReferenceEvaluator, SimdTable, SortDir, SortKeySpec, StandardDialect,
};
use sagax_pbt::{SampleHost, drive_row_pages, gen_rows, sample_catalog};

#[test]
fn prop_sort_group_and_join_match_under_spill_budget() {
    let cat = sample_catalog(1);
    let dialect = Arc::new(StandardDialect::new());

    check(&Config::default().tests(40), |g: &mut Source| {
        let rows = gen_rows(g, 24);
        let host = SampleHost::new(rows);
        let soft_budget = g.int(128usize..=512);

        // Sort + Aggregate pipeline.
        let plan = PlanSpec {
            param_types: vec![],
            root: PlanNode::Sort {
                input: Box::new(PlanNode::Aggregate {
                    input: Box::new(PlanNode::Scan {
                        collection: CollectionId(1),
                        projection: vec![FieldId(1), FieldId(3)],
                        reverse: false,
                        include_meta: false,
                    }),
                    group_by: vec![Expr::Column(1)],
                    aggs: vec![
                        AggSpec {
                            kind: AggregateKind::Count,
                            expr: Some(Expr::Column(0)),
                            filter: None,
                        },
                        AggSpec {
                            kind: AggregateKind::Min,
                            expr: Some(Expr::Column(0)),
                            filter: None,
                        },
                    ],
                    keep_group_members: false,
                }),
                keys: vec![SortKeySpec {
                    expr: Expr::Column(0),
                    dir: SortDir::Asc,
                    nulls: NullOrder::NullsFirst,
                }],
                prefix_sorted_len: 0,
            },
        };

        let expected = ReferenceEvaluator::new(&*dialect, &host)
            .eval(&plan, &[], None)
            .map_err(|e| e.to_string())?;
        let prog = Arc::new(
            PlanLowerer::lower(&plan, &cat, &*dialect).map_err(|e| e.to_string())?,
        );
        let ledger: Arc<dyn Ledger> = Arc::new(CappedLedger::new(8 * 1024 * 1024));
        let mut driver = PipelineDriver::new(
            prog,
            &[],
            Arc::clone(&dialect) as Arc<dyn sagax::Dialect>,
            host.registry(),
            None,
            Arc::clone(&ledger),
            Arc::new(MemorySpillStore::new()),
            SimdTable::scalar(),
            ExecutionKnobs::default(),
            NativeHooks::default(),
            soft_budget,
        )
        .map_err(|e| e.to_string())?;

        let mut sink = MemoryRowSink::new();
        drive_row_pages(&mut driver, &host, 6, 100, &mut sink).map_err(|e| e.to_string())?;
        drop(driver);
        if ledger.used_bytes() != 0 {
            return Err(format!("ledger leaked {} bytes", ledger.used_bytes()));
        }
        if sink.rows != expected {
            return Err("sort/group spill result mismatch".to_owned());
        }

        // Semi HashJoin parity.
        let join_plan = PlanSpec {
            param_types: vec![],
            root: PlanNode::HashJoin {
                left: Box::new(PlanNode::Scan {
                    collection: CollectionId(1),
                    projection: vec![FieldId(0), FieldId(1)],
                    reverse: false,
                    include_meta: false,
                }),
                right: Box::new(PlanNode::Scan {
                    collection: CollectionId(1),
                    projection: vec![FieldId(1)],
                    reverse: false,
                    include_meta: false,
                }),
                left_keys: vec![Expr::Column(1)],
                right_keys: vec![Expr::Column(0)],
                on_filter: None,
                kind: JoinKind::Semi,
            },
        };
        let exp_join = ReferenceEvaluator::new(&*dialect, &host)
            .eval(&join_plan, &[], None)
            .map_err(|e| e.to_string())?;
        let jprog = Arc::new(
            PlanLowerer::lower(&join_plan, &cat, &*dialect).map_err(|e| e.to_string())?,
        );
        let mut jdrv = PipelineDriver::new(
            jprog,
            &[],
            dialect.clone(),
            host.registry(),
            None,
            Arc::clone(&ledger),
            Arc::new(MemorySpillStore::new()),
            SimdTable::scalar(),
            ExecutionKnobs::default(),
            NativeHooks::default(),
            soft_budget,
        )
        .map_err(|e| e.to_string())?;
        let mut jsink = MemoryRowSink::new();
        drive_row_pages(&mut jdrv, &host, 6, 100, &mut jsink).map_err(|e| e.to_string())?;
        if jsink.rows != exp_join {
            return Err("HashJoin Semi mismatch".to_owned());
        }
        Ok(())
    })
    .assert_passed();
}
