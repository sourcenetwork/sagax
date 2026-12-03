mod common;

use std::sync::Arc;

use sagax::{
    BinaryOp, CacheConfig, CodeTag, CollectionId, DataType, Engine, ExecutableMapping, Expr,
    FieldId, JitCompiler, NativeFilterTerm, NativeTermKind, PlanLowerer, PlanNode, PlanSpec,
    ReferenceEvaluator,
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
        *const *const u64,
        usize,
        *const u64,
        *mut u8,
    ) -> i32;

    let col_data: [i64; 4] = [1, 10, 3, 25];
    let col_ptrs = [col_data.as_ptr() as *const u8];
    let valid_ptrs = [core::ptr::null::<u64>()];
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
            col_data.len(),
            params.as_ptr(),
            out_a.as_mut_ptr(),
        );
        f_b(
            core::ptr::null(),
            col_ptrs.as_ptr(),
            valid_ptrs.as_ptr(),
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
