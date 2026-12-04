//! A generated decode is selected, compiled and looked up under one key per pipeline, so it can
//! run only on the pipeline and projection it was built for; and no native code is selected for a
//! join build.

use sagax_cache::{Gate, StageInput, measured_entries, select_native, stage_inputs};
use sagax_core::{
    CollectionId, CollectionSchema, DataType, FieldId, FieldSchema, MemoryCatalog, SimdTier,
    StandardDialect,
};
use sagax_data::native::KernelClass;
use sagax_data::{
    FieldEncoding, LayoutEncoding, LayoutField, LayoutId, LayoutRegistry, LayoutSpec,
    TaggedPartHeader,
};
use sagax_plan::{Expr, JoinKind, PlanNode, PlanSpec};
use sagax_vm::{BytecodeProgram, PlanLowerer};

const INT_FIELDS: [u32; 4] = [1, 2, 3, 4];
const STRING_FIELD: u32 = 5;

fn catalog() -> MemoryCatalog {
    let mut cat = MemoryCatalog::new(1);
    cat.insert_collection(CollectionSchema {
        id: CollectionId(1),
        name: "t".to_owned(),
        fields: INT_FIELDS
            .iter()
            .map(|&f| (f, DataType::Int64))
            .chain([(STRING_FIELD, DataType::String)])
            .map(|(f, data_type)| FieldSchema {
                id: FieldId(f),
                name: format!("f{f}"),
                data_type,
                nullable: true,
            })
            .collect(),
    });
    cat
}

fn layouts() -> LayoutRegistry {
    let mut layouts = LayoutRegistry::new();
    layouts.register(LayoutSpec {
        id: LayoutId::CollectionValue(CollectionId(1)),
        encoding: LayoutEncoding::TaggedPartList(TaggedPartHeader {
            magic: vec![],
            has_priority: false,
            has_name: false,
        }),
        fields: INT_FIELDS
            .iter()
            .map(|&f| (f, DataType::Int64, FieldEncoding::FixedI64Le))
            .chain([(
                STRING_FIELD,
                DataType::String,
                FieldEncoding::LengthPrefixedString,
            )])
            .map(|(f, data_type, encoding)| LayoutField {
                field_id: FieldId(f),
                wire_tag: f + 10,
                data_type,
                encoding,
            })
            .collect(),
    });
    layouts
}

fn scan(fields: &[u32]) -> PlanNode {
    PlanNode::Scan {
        collection: CollectionId(1),
        projection: fields.iter().map(|&f| FieldId(f)).collect(),
        reverse: false,
        include_meta: false,
    }
}

/// `left` is the probe side and `right` the build side, which the lowering runs first.
fn join(left: &[u32], right: &[u32]) -> BytecodeProgram {
    let plan = PlanSpec {
        param_types: vec![],
        root: PlanNode::HashJoin {
            left: Box::new(scan(left)),
            right: Box::new(scan(right)),
            left_keys: vec![Expr::Column(0)],
            right_keys: vec![Expr::Column(0)],
            on_filter: None,
            kind: JoinKind::Inner,
        },
    };
    PlanLowerer::lower(&plan, &catalog(), &StandardDialect::new()).unwrap()
}

fn select(program: &BytecodeProgram, measured: &[KernelClass]) -> sagax_data::native::NativePlan {
    let gate = Gate {
        entries: measured_entries(measured),
        force_multi_filter: false,
    };
    select_native(program, &layouts(), SimdTier::Avx2, &gate)
}

#[test]
fn every_decode_entry_is_keyed_by_its_pipeline_and_sized_for_its_scan() {
    let program = join(&[1, 2, 3, 4], &[1, 5]);
    assert_eq!(program.pipelines.len(), 2);
    let plan = select(&program, &[KernelClass::LayoutWalk]);
    let ops: Vec<u16> = (0..program.num_ops).collect();
    let decodes: Vec<_> = plan
        .entries
        .iter()
        .filter(|s| matches!(s.class, KernelClass::LayoutWalk | KernelClass::LayoutDecode))
        .collect();
    assert!(!decodes.is_empty(), "{plan:?}");
    for stage in &decodes {
        assert!(
            !ops.contains(&stage.op_index),
            "a decode key is no operator's: {stage:?}"
        );
    }
    let keys: Vec<Option<u16>> = (0..2).map(|i| program.decode_key(i)).collect();
    assert_ne!(keys[0], keys[1], "one key per pipeline");
    // The walk is for the pipeline with stages, with as many slots as it projects.
    let probe = program
        .pipelines
        .iter()
        .position(|p| !p.stages.is_empty())
        .unwrap();
    let walk = decodes
        .iter()
        .find(|s| s.class == KernelClass::LayoutWalk)
        .unwrap();
    assert_eq!(Some(walk.op_index), keys[probe]);
    assert_eq!(walk.width, 4);
    let inputs = stage_inputs(&program, &layouts(), &plan).unwrap();
    for (stage, input) in plan.entries.iter().zip(&inputs) {
        match input {
            StageInput::LayoutWalk(shape) => {
                assert_eq!(shape.slots.len(), usize::from(stage.width));
            }
            StageInput::LayoutDecode(spec) => {
                assert_eq!(spec.expected_tags.len(), usize::from(stage.width));
            }
            _ => {}
        }
    }
}

#[test]
fn a_tagged_decode_is_compiled_for_the_scan_it_is_keyed_to() {
    // Both scans read only integers; the decode belongs to the first pipeline that fits.
    let program = join(&[2], &[1, 2]);
    let plan = select(&program, &[]);
    let decode = plan
        .entries
        .iter()
        .find(|s| s.class == KernelClass::LayoutDecode)
        .expect("a tagged decode is selected");
    let pipe_idx = usize::from(decode.op_index - program.num_ops);
    assert_eq!(program.decode_key(pipe_idx), Some(decode.op_index));
    let want = match &program.pipelines[pipe_idx].source {
        sagax_vm::bytecode::PipelineSource::Scan { projection, .. } => projection.len(),
        other => panic!("{other:?}"),
    };
    assert_eq!(usize::from(decode.width), want);
    let inputs = stage_inputs(&program, &layouts(), &plan).unwrap();
    let Some(StageInput::LayoutDecode(spec)) = inputs
        .iter()
        .find(|i| matches!(i, StageInput::LayoutDecode(_)))
    else {
        panic!("no decode input");
    };
    assert_eq!(spec.expected_tags.len(), want);
}

#[test]
fn no_native_code_is_selected_for_a_join_build() {
    let program = join(&[1, 2], &[1, 5]);
    let plan = select(&program, &[]);
    assert!(
        plan.entries.iter().all(|s| s.class != KernelClass::KeyLoop),
        "{plan:?}"
    );
    let build = program
        .pipelines
        .iter()
        .position(|p| p.stages.is_empty())
        .unwrap();
    let build_key = program.decode_key(build).unwrap();
    assert!(
        plan.entries.iter().all(|s| s.op_index != build_key),
        "nothing is selected for the build pipeline: {plan:?}"
    );
    // A probe that is not all Int64 selects nothing at all.
    let plan = select(&join(&[1, 3, 5], &[1, 5]), &[]);
    assert!(plan.entries.is_empty(), "{plan:?}");
}
