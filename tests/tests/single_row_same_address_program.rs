//! A new program that reuses a dropped program's address must not inherit the single-row
//! cache of the old one, even when only the predicate's projection position differs.

use sagax::{
    BinaryOp, CollectionId, CollectionSchema, DataType, DriverScratch, Expr, FieldEncoding,
    FieldId, FieldSchema, LayoutEncoder, LayoutEncoding, LayoutField, LayoutId, LayoutRegistry,
    LayoutSpec, MemoryCatalog, ParamValue, PlanLowerer, PlanNode, PlanSpec, RowEntry, ScalarValue,
    SimdTable, SimdTier, StandardDialect,
};
use sagax_vm::{eval_single_row_filter, state::ExecutionKnobs};

fn field(id: u32, tag: u32, name: &str) -> (FieldSchema, LayoutField) {
    (
        FieldSchema {
            id: FieldId(id),
            name: name.to_owned(),
            data_type: DataType::Int64,
            nullable: true,
        },
        LayoutField {
            field_id: FieldId(id),
            wire_tag: tag,
            data_type: DataType::Int64,
            encoding: FieldEncoding::DefraCborScalar,
        },
    )
}

/// `Filter(Column(col) >= $0)` over a scan of the given fields.
fn spec(projection: Vec<FieldId>, col: u16) -> PlanSpec {
    PlanSpec {
        param_types: vec![DataType::Int64],
        root: PlanNode::Filter {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(9),
                projection,
                reverse: false,
                include_meta: false,
            }),
            predicates: vec![Expr::Binary {
                op: BinaryOp::Ge,
                left: Box::new(Expr::Column(col)),
                right: Box::new(Expr::Param(0)),
            }],
        },
    }
}

#[test]
fn same_address_program_with_moved_predicate_column_is_not_stale() {
    let (age_schema, age_layout) = field(1, 1, "age");
    let (score_schema, score_layout) = field(2, 2, "score");
    let mut catalog = MemoryCatalog::new(1);
    catalog.insert_collection(CollectionSchema {
        id: CollectionId(9),
        name: "Docs".to_owned(),
        fields: vec![age_schema, score_schema],
    });
    let layout = LayoutSpec {
        id: LayoutId::CollectionValue(CollectionId(9)),
        encoding: LayoutEncoding::DefraDfv1(vec!["age".to_owned(), "score".to_owned()]),
        fields: vec![age_layout, score_layout],
    };
    let mut layouts = LayoutRegistry::new();
    layouts.register(layout.clone());
    let dialect = StandardDialect::new();
    let simd = SimdTable::detect(SimdTier::Scalar);
    let knobs = ExecutionKnobs::default();

    let p1 =
        PlanLowerer::lower(&spec(vec![FieldId(1), FieldId(2)], 0), &catalog, &dialect).unwrap();
    let p2 =
        PlanLowerer::lower(&spec(vec![FieldId(2), FieldId(1)], 1), &catalog, &dialect).unwrap();

    // (age, score, expected for `age >= 5`)
    for (age, score, want) in [(10i64, 0i64, true), (0, 10, false)] {
        let mut raw = Vec::new();
        LayoutEncoder::encode_row(
            &layout,
            &[ScalarValue::Int64(age), ScalarValue::Int64(score)],
            &mut raw,
        )
        .unwrap();
        let entry = RowEntry {
            key: &[],
            value: &raw,
            doc_id: None,
            deleted: false,
            version: 1,
        };
        let params = [ParamValue::Int64(5)];
        let mut scratch = DriverScratch::default();
        // One slot reassigned, so the second program lives at the first one's address.
        let mut prog = p1.clone();
        let mut run = |prog: &sagax::BytecodeProgram| {
            eval_single_row_filter(
                prog,
                &params,
                &entry,
                &dialect,
                &layouts,
                None,
                &simd,
                knobs,
                &mut scratch,
            )
            .unwrap()
        };
        assert_eq!(run(&prog), Some(want), "first program");
        prog = p2.clone();
        assert_eq!(run(&prog), Some(want), "second program on the same scratch");
    }
}
