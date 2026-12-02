// Expected behaviour: master plan 2.4, 2.14 & 6.1 (a kept plan run over host-provided
// rows equals the same filter/project plan run over a scan of those rows).

use std::sync::Arc;

use ephyra::{Config, Source, check};
use sagax::{
    BinaryOp, CappedLedger, CollectionId, DataType, ExecutionKnobs, Expr, FieldId, MemoryRowSink,
    MemorySpillStore, NativeHooks, ParamValue, PipelineDriver, PlanLowerer, PlanNode, PlanSpec,
    ReferenceEvaluator, ResumeInput, SimdTable, StandardDialect, Step,
};
use sagax_pbt::{SampleHost, drive_row_pages, gen_rows, sample_catalog};

#[test]
fn prop_kept_plan_equals_scan() {
    let cat = sample_catalog(1);
    let dialect = Arc::new(StandardDialect::new());

    check(&Config::default().tests(80), |g: &mut Source| {
        let rows = gen_rows(g, 20);
        let host = SampleHost::new(rows.clone());
        let thresh = g.int(-100i64..=100);

        let scan_plan = PlanSpec {
            param_types: vec![DataType::Int64],
            root: PlanNode::Filter {
                input: Box::new(PlanNode::Scan {
                    collection: CollectionId(1),
                    projection: vec![FieldId(0), FieldId(1), FieldId(2), FieldId(3)],
                    reverse: false,
                    include_meta: false,
                }),
                predicates: vec![Expr::Binary {
                    op: BinaryOp::Ge,
                    left: Box::new(Expr::Column(1)),
                    right: Box::new(Expr::Param(0)),
                }],
            },
        };
        let kept_plan = PlanSpec {
            param_types: vec![DataType::Int64],
            root: PlanNode::Filter {
                input: Box::new(PlanNode::KeptInput {
                    schema: vec![
                        DataType::String,
                        DataType::Int64,
                        DataType::Float64,
                        DataType::Bool,
                    ],
                }),
                predicates: vec![Expr::Binary {
                    op: BinaryOp::Ge,
                    left: Box::new(Expr::Column(1)),
                    right: Box::new(Expr::Param(0)),
                }],
            },
        };

        let expected = ReferenceEvaluator::new(&*dialect, &host)
            .eval(&scan_plan, &[ParamValue::Int64(thresh)], None)
            .map_err(|e| e.to_string())?;

        let scan_prog = Arc::new(
            PlanLowerer::lower(&scan_plan, &cat, &*dialect).map_err(|e| e.to_string())?,
        );
        let mut scan_drv = PipelineDriver::new(
            scan_prog,
            &[ParamValue::Int64(thresh)],
            Arc::clone(&dialect) as Arc<dyn sagax::Dialect>,
            host.registry(),
            None,
            Arc::new(CappedLedger::new(1024 * 1024)),
            Arc::new(MemorySpillStore::new()),
            SimdTable::scalar(),
            ExecutionKnobs::default(),
            NativeHooks::default(),
            65536,
        )
        .map_err(|e| e.to_string())?;
        let mut scan_sink = MemoryRowSink::new();
        drive_row_pages(&mut scan_drv, &host, 6, 100, &mut scan_sink)
            .map_err(|e| e.to_string())?;

        let kept_prog = Arc::new(
            PlanLowerer::lower(&kept_plan, &cat, &*dialect).map_err(|e| e.to_string())?,
        );
        let mut kept_drv = PipelineDriver::new(
            kept_prog,
            &[ParamValue::Int64(thresh)],
            dialect.clone(),
            host.registry(),
            None,
            Arc::new(CappedLedger::new(1024 * 1024)),
            Arc::new(MemorySpillStore::new()),
            SimdTable::scalar(),
            ExecutionKnobs::default(),
            NativeHooks::default(),
            65536,
        )
        .map_err(|e| e.to_string())?;
        let mut kept_sink = MemoryRowSink::new();
        assert!(matches!(
            kept_drv
                .resume(None, 100, &mut kept_sink)
                .map_err(|e| e.to_string())?,
            Step::NeedPage(_)
        ));
        let step = kept_drv
            .resume(
                Some(ResumeInput::DecodedRows { rows, eof: true }),
                100,
                &mut kept_sink,
            )
            .map_err(|e| e.to_string())?;
        if !matches!(step, Step::Done) {
            return Err("expected Step::Done for kept plan".to_owned());
        }

        if scan_sink.rows != expected || kept_sink.rows != expected {
            return Err("kept plan differed from scan".to_owned());
        }
        Ok(())
    })
    .assert_passed();
}
