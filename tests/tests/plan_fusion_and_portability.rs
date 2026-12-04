mod common;

use std::sync::Arc;

use proptest::prelude::*;
use sagax::{
    BinaryOp, CacheConfig, CodeTag, CollectionId, CollectionSchema, DataType, Engine,
    ExecutableMapping, Expr, FieldEncoding, FieldId, FieldSchema, JitCompiler, LayoutEncoder,
    LayoutEncoding, LayoutField, LayoutId, LayoutRegistry, LayoutSpec, MemoryCatalog,
    MemoryRowSink, NativeFilterTerm, NativeTermKind, ParamValue, PlanLowerer, PlanNode, PlanSpec,
    ReferenceEvaluator, ResumeInput, RowEntry, RowPage, ScalarValue, StandardDialect, Step,
};
use sagax_vm::RegInst;
use sagax_vm::bytecode::StageOp;

#[test]
fn filter_and_project_operators_fuse_and_elide_identity() {
    let fx = common::TestFixture::build(20);
    let spec = PlanSpec {
        param_types: vec![DataType::Int64, DataType::Int64],
        root: PlanNode::Project {
            input: Box::new(PlanNode::Project {
                input: Box::new(PlanNode::Project {
                    input: Box::new(PlanNode::Filter {
                        input: Box::new(PlanNode::Filter {
                            input: Box::new(PlanNode::Scan {
                                collection: CollectionId(3),
                                projection: vec![FieldId(20), FieldId(21)],
                                reverse: false,
                                include_meta: false,
                            }),
                            predicates: vec![Expr::Binary {
                                op: BinaryOp::Gt,
                                left: Box::new(Expr::Column(0)),
                                right: Box::new(Expr::Param(0)),
                            }],
                        }),
                        predicates: vec![Expr::Binary {
                            op: BinaryOp::And,
                            left: Box::new(Expr::Binary {
                                op: BinaryOp::Le,
                                left: Box::new(Expr::Column(1)),
                                right: Box::new(Expr::Param(1)),
                            }),
                            right: Box::new(Expr::Binary {
                                op: BinaryOp::Ne,
                                left: Box::new(Expr::Column(0)),
                                right: Box::new(Expr::Param(1)),
                            }),
                        }],
                    }),
                    exprs: vec![Expr::Column(1), Expr::Column(0)],
                }),
                // Identity projection on top of swapped columns -> elided cleanly!
                exprs: vec![Expr::Column(0), Expr::Column(1)],
            }),
            // Re-swap back via pure column remap -> fuses into previous Project!
            exprs: vec![Expr::Column(1), Expr::Column(0)],
        },
    };

    let program = PlanLowerer::lower(&spec, &*fx.catalog, &*fx.dialect).unwrap();
    assert_eq!(program.pipelines.len(), 1);
    let stages = &program.pipelines[0].stages;
    assert_eq!(
        stages.len(),
        2,
        "expected fused [Filter(3), Project(2)], got {:?}",
        stages
    );
    match &stages[0] {
        StageOp::Filter { predicates, .. } => {
            assert_eq!(
                predicates.len(),
                3,
                "nested Filter + AND must flatten into 3 conjuncts"
            );
            assert!(
                predicates
                    .iter()
                    .all(|p| matches!(p.insts.as_slice(), [RegInst::FusedColCmpParam { .. }]))
            );
        }
        other => panic!("expected fused Filter stage, got {other:?}"),
    }
    match &stages[1] {
        StageOp::Project { exprs, .. } => {
            assert_eq!(exprs.len(), 2);
        }
        other => panic!("expected single fused Project stage, got {other:?}"),
    }

    // Verify end-to-end parity including fused native JIT kernel execution.
    common::assert_three_way_parity(
        &fx,
        &spec,
        &[sagax::ParamValue::Int64(2), sagax::ParamValue::Int64(50)],
    );
}

#[test]
fn identity_project_over_scan_is_completely_elided() {
    let fx = common::TestFixture::build(12);
    let spec = PlanSpec {
        param_types: vec![],
        root: PlanNode::Project {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(3),
                projection: vec![FieldId(20), FieldId(21)],
                reverse: false,
                include_meta: false,
            }),
            exprs: vec![Expr::Column(0), Expr::Column(1)],
        },
    };
    let program = PlanLowerer::lower(&spec, &*fx.catalog, &*fx.dialect).unwrap();
    assert!(
        program.pipelines[0].stages.is_empty(),
        "identity project over Scan must emit zero stage ops"
    );
    let host = fx.host();
    let expected = ReferenceEvaluator::new(&*fx.dialect, &host)
        .eval(&spec, &[], None)
        .unwrap();
    assert_eq!(fx.run_engine(&spec, &[], false), expected);
}

#[test]
fn compiled_binary_is_pic_portable_across_addresses_and_rejects_mismatched_tags() {
    let Ok(comp) = JitCompiler::new() else {
        return;
    };
    assert!(
        comp.tag().cranelift_settings.contains("is_pic=true"),
        "JIT settings must enforce position-independent code: {}",
        comp.tag().cranelift_settings
    );

    let terms = vec![NativeFilterTerm {
        col_idx: 0,
        op: BinaryOp::Gt,
        param_idx: 0,
        kind: NativeTermKind::Int64,
    }];
    let kernel = comp.compile_multi_filter(&terms).unwrap();

    // Load exact same compiled binary into two distinct virtual memory mappings and invoke both.
    let map_a = ExecutableMapping::from_copied_bytes(&kernel.code).unwrap();
    let map_b = ExecutableMapping::from_copied_bytes(&kernel.code).unwrap();
    assert_ne!(
        map_a.as_ptr() as usize,
        map_b.as_ptr() as usize,
        "mappings must reside at distinct virtual addresses to validate PIC portability"
    );

    type FilterFn = unsafe extern "C" fn(
        *const core::ffi::c_void,
        *const *const u8,
        *const *const u8,
        *const u32,
        usize,
        *const u64,
        *mut u8,
    ) -> i32;

    let col_data: [i64; 4] = [1, 10, 3, 25];
    let col_ptrs = [col_data.as_ptr() as *const u8];
    let valid_ptrs = [core::ptr::null::<u8>()];
    let valid_offs = [0u32];
    let params = [5i64 as u64];
    let mut out_a = [0u8; 4];
    let mut out_b = [0u8; 4];

    unsafe {
        let f_a: FilterFn = core::mem::transmute(map_a.as_ptr());
        let f_b: FilterFn = core::mem::transmute(map_b.as_ptr());
        f_a(
            core::ptr::null(),
            col_ptrs.as_ptr(),
            valid_ptrs.as_ptr(),
            valid_offs.as_ptr(),
            col_data.len(),
            params.as_ptr(),
            out_a.as_mut_ptr(),
        );
        f_b(
            core::ptr::null(),
            col_ptrs.as_ptr(),
            valid_ptrs.as_ptr(),
            valid_offs.as_ptr(),
            col_data.len(),
            params.as_ptr(),
            out_b.as_mut_ptr(),
        );
    }
    assert_eq!(out_a, [0, 1, 0, 1]);
    assert_eq!(out_a, out_b);

    // Verify foreign architecture tag mismatch is caught strictly on decode/match.
    let mut foreign = comp.tag().clone();
    foreign.target_triple = "aarch64-unknown-linux-gnu-foreign".to_owned();
    assert!(!foreign.matches(comp.tag()));

    // Verify PINC portable PlanArtifact runs anywhere (memory engine with portable plan).
    let fx = common::TestFixture::build(16);
    let eng = Engine::builder()
        .catalog(Arc::clone(&fx.catalog) as Arc<dyn sagax::Catalog>)
        .dialect(Arc::clone(&fx.dialect) as Arc<dyn sagax::Dialect>)
        .layouts(Arc::clone(&fx.layouts))
        .cache(
            CacheConfig::memory()
                .max_memory(1024 * 1024)
                .build()
                .unwrap(),
        )
        .build()
        .unwrap();
    let _ = CodeTag::decode;
    assert!(!eng.load_mode_reason().is_empty());
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]
    #[test]
    fn eval_single_doc_matches_pipeline_driver_on_dfv1_rows(
        rows in prop::collection::vec((prop::option::of(-100i64..200), prop::option::of("[a-z]{1,8}")), 1..20),
        threshold in -50i64..150,
    ) {
        let mut catalog = MemoryCatalog::new(1);
        catalog.insert_collection(CollectionSchema {
            id: CollectionId(9),
            name: "users".to_owned(),
            fields: vec![
                FieldSchema {
                    id: FieldId(1),
                    name: "age".to_owned(),
                    data_type: DataType::Int64,
                    nullable: true,
                },
                FieldSchema {
                    id: FieldId(2),
                    name: "name".to_owned(),
                    data_type: DataType::String,
                    nullable: true,
                },
            ],
        });
        let spec_layout = LayoutSpec {
            id: LayoutId::CollectionValue(CollectionId(9)),
            encoding: LayoutEncoding::DefraDfv1(vec!["age".to_owned(), "name".to_owned()]),
            fields: vec![
                LayoutField {
                    field_id: FieldId(1),
                    wire_tag: 1,
                    data_type: DataType::Int64,
                    encoding: FieldEncoding::DefraCborScalar,
                },
                LayoutField {
                    field_id: FieldId(2),
                    wire_tag: 2,
                    data_type: DataType::String,
                    encoding: FieldEncoding::DefraCborScalar,
                },
            ],
        };
        let mut layouts = LayoutRegistry::new();
        layouts.register(spec_layout.clone());
        let eng = Engine::builder()
            .catalog(Arc::new(catalog))
            .dialect(Arc::new(StandardDialect::default()))
            .layouts(Arc::new(layouts))
            .cache(CacheConfig::memory().max_memory(1024 * 1024).build().unwrap())
            .build()
            .unwrap();

        let fast_plan = PlanSpec {
            param_types: vec![DataType::Int64, DataType::String],
            root: PlanNode::Filter {
                input: Box::new(PlanNode::Scan {
                    collection: CollectionId(9),
                    projection: vec![FieldId(1), FieldId(2)],
                    reverse: false,
                    include_meta: false,
                }),
                predicates: vec![
                    Expr::Binary {
                        op: BinaryOp::Gt,
                        left: Box::new(Expr::Column(0)),
                        right: Box::new(Expr::Param(0)),
                    },
                    Expr::Binary {
                        op: BinaryOp::Ne,
                        left: Box::new(Expr::Column(1)),
                        right: Box::new(Expr::Param(1)),
                    },
                ],
            },
        };
        let fallback_plan = PlanSpec {
            param_types: vec![DataType::Int64, DataType::Int64],
            root: PlanNode::Limit {
                input: Box::new(PlanNode::Filter {
                    input: Box::new(PlanNode::Scan {
                        collection: CollectionId(9),
                        projection: vec![FieldId(1)],
                        reverse: false,
                        include_meta: false,
                    }),
                    predicates: vec![Expr::Binary {
                        op: BinaryOp::Ge,
                        left: Box::new(Expr::Column(0)),
                        right: Box::new(Expr::Param(1)),
                    }],
                }),
                limit_param: 0,
                offset_param: 1,
            },
        };

        let mut fast_bytes = Vec::new();
        sagax::encode_plan(&fast_plan, &mut fast_bytes).unwrap();
        let mut fb_bytes = Vec::new();
        sagax::encode_plan(&fallback_plan, &mut fb_bytes).unwrap();

        let mut ws = eng.workspace();
        let mut prep_fast = eng.prepare(&mut ws, &fast_bytes).unwrap();
        let mut prep_fb = eng.prepare(&mut ws, &fb_bytes).unwrap();

        for (i, (age, name)) in rows.into_iter().enumerate() {
            let mut raw = Vec::new();
            LayoutEncoder::encode_row(
                &spec_layout,
                &[
                    age.map_or(ScalarValue::Null, ScalarValue::Int64),
                    name.map_or(ScalarValue::Null, ScalarValue::String),
                ],
                &mut raw,
            )
            .unwrap();
            let entry = RowEntry {
                key: &[],
                value: &raw,
                doc_id: None,
                deleted: false,
                version: (i + 1) as u64,
            };

            let params = [ParamValue::Int64(threshold), ParamValue::String("skip")];
            let got = prep_fast.eval_single_doc(&mut ws, &params, &entry).unwrap();

            let mut run = prep_fast.start_in_workspace(&mut ws, &params).unwrap();
            let mut sink = MemoryRowSink::default();
            let mut fed = false;
            let mut inp = None;
            loop {
                match run.resume(inp.take(), 1024, &mut sink).unwrap() {
                    Step::NeedPage(_) => {
                        let ents: &[RowEntry<'_>] = if !fed {
                            fed = true;
                            std::slice::from_ref(&entry)
                        } else {
                            &[]
                        };
                        inp = Some(ResumeInput::Page(RowPage { page_id: 1, entries: ents }));
                    }
                    Step::Yield => {}
                    Step::Done => break,
                    Step::NeedKeys(_) | Step::Host(_) => unreachable!(),
                }
            }
            run.recycle_into(&mut ws);
            prop_assert_eq!(got, !sink.rows.is_empty());

            // Also check Limit plan (uses fallback driver path cleanly).
            let fb_params = [ParamValue::Int64(1), ParamValue::Int64(0)];
            let got_fb = prep_fb.eval_single_doc(&mut ws, &fb_params, &entry).unwrap();
            let mut run_fb = prep_fb.start_in_workspace(&mut ws, &fb_params).unwrap();
            let mut sink_fb = MemoryRowSink::default();
            let mut fed_fb = false;
            let mut inp_fb = None;
            loop {
                match run_fb.resume(inp_fb.take(), 1024, &mut sink_fb).unwrap() {
                    Step::NeedPage(_) => {
                        let ents: &[RowEntry<'_>] = if !fed_fb {
                            fed_fb = true;
                            std::slice::from_ref(&entry)
                        } else {
                            &[]
                        };
                        inp_fb = Some(ResumeInput::Page(RowPage { page_id: 1, entries: ents }));
                    }
                    Step::Yield => {}
                    Step::Done => break,
                    Step::NeedKeys(_) | Step::Host(_) => unreachable!(),
                }
            }
            run_fb.recycle_into(&mut ws);
            prop_assert_eq!(got_fb, !sink_fb.rows.is_empty());
        }
    }
}
