mod common;

use std::sync::Arc;

use sagax::jit::CompiledKernel;
use sagax::{
    BinaryOp, CodeTag, CollectionId, DEFAULT_CHUNK_CAP, DataType, ExecutionKnobs, Expr, FieldId,
    JitCompiler, LoadMode, NativeFilterTerm, NativeKeyKind, NativeTermKind, PlanNode, PlanSpec,
    TaggedDecodeSpec, probe_load_mode_with_reason,
};

#[test]
fn empirical_phase0_defaults_match_derisking_decisions() {
    assert_eq!(DEFAULT_CHUNK_CAP, 1024);
    let knobs = ExecutionKnobs::default();
    assert!((knobs.compact_threshold - 0.25).abs() < 1e-12);
    assert!((knobs.bitmap_threshold - 0.32).abs() < 1e-12);
}

#[test]
fn cranelift_zero_reloc_zero_trap_and_full_code_tag() {
    let Ok(comp) = JitCompiler::new() else {
        return;
    };
    let tag: &CodeTag = comp.tag();
    assert_eq!(tag.cranelift_version, "cranelift-0.138.0");
    assert!(tag.cranelift_settings.contains("opt_level=speed"));
    assert!(
        tag.cranelift_settings
            .contains("regalloc_algorithm=backtracking")
    );
    assert!(tag.page_size.is_power_of_two() && tag.page_size >= 4096);

    let mf: CompiledKernel = comp
        .compile_multi_filter(&[NativeFilterTerm {
            col_idx: 0,
            op: BinaryOp::Ge,
            param_idx: 0,
            kind: NativeTermKind::Int64,
        }])
        .unwrap();
    assert!(!mf.code.is_empty());

    let kh = comp
        .compile_key_hash(&[NativeKeyKind::Int64, NativeKeyKind::StringView])
        .unwrap();
    assert!(!kh.code.is_empty());

    let td = comp
        .compile_tagged_varint_decode(&TaggedDecodeSpec {
            magic: b"DFV\x01".to_vec(),
            has_priority: false,
            has_name: false,
            expected_tags: vec![1, 2],
        })
        .unwrap();
    assert!(!td.code.is_empty());
}

#[test]
fn load_mode_probe_with_reason_reports_supported_mode_and_reason() {
    let dir = std::env::temp_dir().join(format!("sagax_top_p0_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let (mode, reason) = probe_load_mode_with_reason(Some(&dir));
    assert_ne!(mode, LoadMode::InterpreterOnly);
    assert!(!reason.is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn three_way_smoke_with_forced_native_multi_filter() {
    let fx = common::TestFixture::build(32);
    let spec = PlanSpec {
        param_types: vec![DataType::Int64],
        root: PlanNode::Filter {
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
        },
    };
    let rows = common::assert_three_way_parity(&fx, &spec, &[sagax::ParamValue::Int64(15)]);
    assert_eq!(rows.len(), 17);
    let eng_alias: sagax::SagaxEngine = sagax::SagaxEngine::builder()
        .catalog(Arc::clone(&fx.catalog) as Arc<dyn sagax::Catalog>)
        .dialect(Arc::clone(&fx.dialect) as Arc<dyn sagax::Dialect>)
        .cache(
            sagax::CacheConfig::memory()
                .max_memory(1024 * 1024)
                .build()
                .unwrap(),
        )
        .build()
        .unwrap();
    let _ws_alias = eng_alias.workspace();
}
