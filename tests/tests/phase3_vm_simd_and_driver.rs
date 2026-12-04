mod common;

use std::sync::Arc;

use sagax::{
    BinaryOp, BytecodeProgram, BytecodeVerifier, CmpKind, CollectionId, DataType, DocIdSink,
    Engine, Expr, FieldId, KeySink, ListPredKind, MemoryRowSink, ParamValue, PipelineDriver,
    PlanNode, PlanSpec, RowSink, ScalarValue, SimdTable, SimdTier, SinkMode, SinkStatus,
    StandardDialect, UnnestMode,
};
use sagax_data::{ColumnBufferRef, RowPage};
use sagax_simd::agg::SumInt;
use sagax_simd::scalar;
use sagax_vm::bytecode::{PipelineCode, PipelineSink, PipelineSource, RegId, RegInst, StageOp};

#[test]
fn simd_matches_scalar_across_lengths_and_ops() {
    let tier_table = SimdTable::detect(SimdTier::Avx512);
    let scalar_table = SimdTable::detect(SimdTier::Scalar);
    for len in [0usize, 1, 7, 15, 31, 64, 128, 1024, 1031] {
        let a: Vec<i64> = (0..len).map(|i| ((i as i64) * 3) - 500).collect();
        let b: Vec<i64> = (0..len).map(|i| ((i as i64) * 2) - 250).collect();
        let mut out_t = vec![0i64; len];
        let mut out_s = vec![0i64; len];
        (tier_table.checked_add_i64)(&a, &b, &mut out_t).unwrap();
        (scalar_table.checked_add_i64)(&a, &b, &mut out_s).unwrap();
        assert_eq!(out_t, out_s);

        for ck in [
            CmpKind::Eq,
            CmpKind::Ne,
            CmpKind::Lt,
            CmpKind::Le,
            CmpKind::Gt,
            CmpKind::Ge,
        ] {
            let mut idx_t = Vec::new();
            let mut idx_s = Vec::new();
            (tier_table.filter_i64_param)(&a, ck, 0, &mut idx_t);
            (scalar_table.filter_i64_param)(&a, ck, 0, &mut idx_s);
            assert_eq!(idx_t, idx_s, "mismatch len={len} ck={ck:?}");
        }
        let (mut sum_t, mut sum_s) = (SumInt::default(), SumInt::default());
        (tier_table.agg.sum_int_reduce)(&a, None, None, &mut sum_t);
        (scalar_table.agg.sum_int_reduce)(&a, None, None, &mut sum_s);
        assert_eq!(sum_t, sum_s);
        let fa: Vec<f32> = (0..len).map(|i| i as f32 * 0.1).collect();
        let fb: Vec<f32> = (0..len).map(|i| (len - i) as f32 * 0.1).collect();
        assert!(((tier_table.dot_f32)(&fa, &fb) - scalar::dot_f32(&fa, &fb)).abs() < 1e-2);
    }
}

#[test]
fn bytecode_verifier_rejects_def_before_use_and_schema_mismatch() {
    let mut bad = BytecodeProgram {
        version: sagax_core::BYTECODE_VERSION,
        param_types: vec![],
        num_ops: 1,
        num_buffers: 1,
        num_join_tables: 0,
        num_nest_states: 0,
        num_set_states: 0,
        num_rf_states: 0,
        final_schema: vec![DataType::Int64],
        pipelines: vec![],
    };
    bad.pipelines.push(PipelineCode {
        source: PipelineSource::KeptInput {
            schema: vec![DataType::Int64],
        },
        stages: vec![StageOp::Project {
            op_index: 0,
            exprs: vec![sagax_vm::bytecode::ExprCode {
                num_regs: 1,
                reg_types: vec![DataType::Int64],
                result_reg: RegId(0),
                result_type: DataType::Int64,
                cost: sagax_core::CostClass::Cheap,
                fallible: false,
                insts: vec![RegInst::Unary {
                    dst: RegId(0),
                    op: sagax::UnaryOp::Neg,
                    src: RegId(5), // undefined register
                }],
            }],
        }],
        sink: PipelineSink::Emit {
            mode: SinkMode::Rows,
        },
        output_schema: vec![DataType::Int64],
    });
    assert!(BytecodeVerifier::verify(&bad).is_err());

    let mut bad_final = bad.clone();
    bad_final.pipelines[0].stages.clear();
    bad_final.final_schema = vec![DataType::String];
    assert!(BytecodeVerifier::verify(&bad_final).is_err());
}

#[test]
fn adaptive_filter_reordering_inlist_like_listpred_unnest_tokens_and_sinks() {
    let fx = common::TestFixture::build(24);
    let spec = PlanSpec {
        param_types: vec![
            DataType::List(Box::new(DataType::Int64)),
            DataType::String,
            DataType::String,
        ],
        root: PlanNode::Filter {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(1),
                projection: vec![FieldId(1), FieldId(5), FieldId(6)],
                reverse: false,
                include_meta: false,
            }),
            predicates: vec![
                Expr::InList {
                    expr: Box::new(Expr::Column(0)),
                    list_param: 0,
                },
                Expr::Like {
                    expr: Box::new(Expr::Column(1)),
                    pattern_param: 1,
                    case_insensitive: false,
                },
                Expr::ListPred {
                    kind: ListPredKind::Any,
                    list_expr: Box::new(Expr::Column(2)),
                    item_pred: Box::new(Expr::Binary {
                        op: BinaryOp::Eq,
                        left: Box::new(Expr::Column(0)),
                        right: Box::new(Expr::Param(2)),
                    }),
                },
            ],
        },
    };
    let in_list = vec![
        ScalarValue::Int64(1),
        ScalarValue::Int64(2),
        ScalarValue::Int64(4),
    ];
    let params = [
        ParamValue::List(&in_list),
        ParamValue::String("%"),
        ParamValue::String("all"),
    ];
    let rows = common::assert_three_way_parity(&fx, &spec, &params);
    assert_eq!(rows.len(), 3);

    // Unnest(Tokens) test
    let tok_spec = PlanSpec {
        param_types: vec![],
        root: PlanNode::Unnest {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(2),
                projection: vec![FieldId(10), FieldId(13)],
                reverse: false,
                include_meta: false,
            }),
            col_idx: 1,
            mode: UnnestMode::Tokens,
        },
    };
    let tok_rows = common::assert_three_way_parity(&fx, &tok_spec, &[]);
    assert!(tok_rows.len() > fx.posts_rows.len());

    // DocIdSink + KeySink with max_bytes backpressure
    let mut doc_sink = DocIdSink::with_max_bytes(32);
    assert_eq!(
        doc_sink
            .emit_row(&[ScalarValue::Bytes(vec![1; 40]), ScalarValue::Int64(2)])
            .unwrap(),
        SinkStatus::Full
    );
    assert_eq!(doc_sink.doc_ids.len(), 1);
    let mut key_sink = KeySink::with_max_bytes(24);
    assert_eq!(
        key_sink
            .emit_row(&[ScalarValue::String("abcdefghijklmno".to_owned())])
            .unwrap(),
        SinkStatus::Full
    );
}

#[test]
fn two_input_row_page_vs_column_batch_parity() {
    let fx = common::TestFixture::build(32);
    let eng = Engine::builder()
        .catalog(Arc::clone(&fx.catalog) as Arc<dyn sagax::Catalog>)
        .dialect(Arc::clone(&fx.dialect) as Arc<dyn sagax::Dialect>)
        .layouts(Arc::clone(&fx.layouts))
        .cache(
            sagax::CacheConfig::memory()
                .max_memory(4 * 1024 * 1024)
                .load_mode(sagax::LoadMode::InterpreterOnly)
                .build()
                .unwrap(),
        )
        .build()
        .unwrap();
    let spec = PlanSpec {
        param_types: vec![DataType::Int64],
        root: PlanNode::Project {
            input: Box::new(PlanNode::Filter {
                input: Box::new(PlanNode::Scan {
                    collection: CollectionId(1),
                    projection: vec![FieldId(1), FieldId(2), FieldId(5)],
                    reverse: false,
                    include_meta: false,
                }),
                predicates: vec![Expr::Binary {
                    op: BinaryOp::Gt,
                    left: Box::new(Expr::Column(0)),
                    right: Box::new(Expr::Param(0)),
                }],
            }),
            exprs: vec![Expr::Column(0), Expr::Column(2)],
        },
    };
    let mut ws = eng.workspace();
    let bytes = common::encode_spec(&spec);
    let row_out = common::drive_engine(&eng, &mut ws, &bytes, &[ParamValue::Int64(10)], &fx, 16);

    let ids: Vec<i64> = fx
        .users_rows
        .iter()
        .map(|r| match r[0] {
            ScalarValue::Int64(v) => v,
            _ => 0,
        })
        .collect();
    let ages_vals: Vec<i64> = fx
        .users_rows
        .iter()
        .map(|r| match r[1] {
            ScalarValue::Int64(v) => v,
            _ => 0,
        })
        .collect();
    let mut age_valid = vec![0u8; 4];
    for (i, r) in fx.users_rows.iter().enumerate() {
        if !r[1].is_null() {
            age_valid[i / 8] |= 1 << (i % 8);
        }
    }
    let mut reg_offsets = vec![0i32];
    let mut reg_data = Vec::new();
    for r in &fx.users_rows {
        if let ScalarValue::String(s) = &r[4] {
            reg_data.extend_from_slice(s.as_bytes());
        }
        reg_offsets.push(reg_data.len() as i32);
    }
    let cols = [
        (
            FieldId(1),
            ColumnBufferRef::Int64 {
                values: &ids,
                validity: &[],
            },
        ),
        (
            FieldId(2),
            ColumnBufferRef::Int64 {
                values: &ages_vals,
                validity: &age_valid,
            },
        ),
        (
            FieldId(5),
            ColumnBufferRef::Utf8 {
                offsets: &reg_offsets,
                data: &reg_data,
                validity: &[],
            },
        ),
    ];
    let col_out = common::drive_col_batch_simple(
        &eng,
        &mut ws,
        &spec,
        &cols,
        fx.users_rows.len(),
        &[ParamValue::Int64(10)],
    );
    assert_eq!(row_out, col_out);

    let _unused: Option<(
        &StandardDialect,
        &PipelineDriver,
        &RowPage<'_>,
        &MemoryRowSink,
    )> = None;
}
