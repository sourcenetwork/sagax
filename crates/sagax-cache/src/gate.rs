//! The gate of the native tier and the selection of a plan's native stages.
//!
//! A class of generated code is selected for a stage only where a recorded measurement shows the
//! run with that stage faster than the same run interpreted: an entry of a gate table says so,
//! per class, input form, target and CPU tier, and carries the chunk size below which the
//! interpreter runs instead. No measurement means no entry, so every table below starts empty and
//! a plan selects nothing from it. [`select_native`] is the one pure function from a program, its
//! layouts, the tier and a gate to the [`NativePlan`] a record keeps; the add job runs it once per
//! record and workers only read the result.
//!
//! The two classes that shipped before the gate (`MultiFilter` and the tagged row decode) keep
//! their old ship rule inside [`select_native`], so no line gets slower while their replacements
//! are measured.

use sagax_core::{DataType, Result, SagaxError, SimdTier};
use sagax_data::layout::{FieldEncoding, LayoutEncoding};
use sagax_data::native::{
    FilterPart, FilterShape, FramingKind, InputForm, KernelClass, KeyKind, KeyShape, NativePlan,
    NativeStage, PartKind, PartOp, WalkShape,
};
use sagax_data::{LayoutId, LayoutRegistry};
use sagax_jit::StageShape;
use sagax_jit::compiler::{NativeFilterTerm, NativeTermKind, TaggedDecodeSpec};
use sagax_plan::BinaryOp;
use sagax_vm::bytecode::{ExprCode, PipelineCode, PipelineSink, PipelineSource, StageOp};
use sagax_vm::{BytecodeProgram, RegInst, walk_shape_of};

/// One row of a gate table: a class on one input form, on or off, with the chunk size it needs and
/// the measurement that says so.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeEntry {
    /// Class the entry is about.
    pub class: KernelClass,
    /// Input form the measurement was taken on.
    pub form: InputForm,
    /// Whether the class is faster than the interpreter on this form, at every measured point at
    /// or above `min_rows`, outside the spread.
    pub on: bool,
    /// Rows a chunk needs for the native stage to run; a smaller chunk runs the interpreter.
    pub min_rows: u32,
    /// The bench line and the decisions row the entry rests on.
    pub cite: &'static str,
}

/// No entry: nothing is measured on this target and tier, so no class is selected from it. An
/// entry is added only with the bench line that shows it faster than the interpreter.
const UNMEASURED: &[NativeEntry] = &[];

/// Entries for x86_64 with AVX-512.
pub const X86_64_AVX512: &[NativeEntry] = UNMEASURED;
/// Entries for x86_64 with AVX2.
pub const X86_64_AVX2: &[NativeEntry] = UNMEASURED;
/// Entries for x86_64 with SSE2.
pub const X86_64_SSE2: &[NativeEntry] = UNMEASURED;
/// Entries for a target with only the scalar tier.
pub const SCALAR: &[NativeEntry] = UNMEASURED;
/// Entries for aarch64 with NEON.
pub const AARCH64_NEON: &[NativeEntry] = UNMEASURED;

/// The seed of each class's expected compile time in nanoseconds, indexed by
/// [`KernelClass::index`], used until the class's first compile in this process. The E4 compile
/// times are not measured yet, so no class has a seed: the first request of a class is answered
/// without the estimate test (Q4(b) of the native tier plan) and its compile starts the average. A
/// seed is added with the E4 line that measured it.
pub const COMPILE_NS_SEED: [Option<u64>; KernelClass::COUNT] = [None; KernelClass::COUNT];

/// A table that turns `classes` on for every input form with no row floor, for a test or a bench
/// that measures a class by hand (`EngineBuilder::measure_native`); it is no measurement and cites
/// none. The table lives as long as the process.
///
/// vertexia: leaks one small table per call, so a process that builds engines in a loop with
/// different class lists grows by a few hundred bytes each; the upgrade path is a table the
/// cache owns.
pub fn measured_entries(classes: &[KernelClass]) -> &'static [NativeEntry] {
    const FORMS: [InputForm; 5] = [
        InputForm::LentBatch,
        InputForm::RowPage(FramingKind::Dfv1),
        InputForm::RowPage(FramingKind::Tagged),
        InputForm::RowPage(FramingKind::Fixed),
        InputForm::RowPage(FramingKind::Key),
    ];
    let entries: Vec<NativeEntry> = classes
        .iter()
        .flat_map(|&class| {
            FORMS.iter().map(move |&form| NativeEntry {
                class,
                form,
                on: true,
                min_rows: 1,
                cite: "forced by measure_native, not a measurement",
            })
        })
        .collect();
    Box::leak(entries.into_boxed_slice())
}

/// The table of `tier`. `Simd128` (wasm32) has no native tier, so its table is empty for good.
pub const fn table_for(tier: SimdTier) -> &'static [NativeEntry] {
    match tier {
        SimdTier::Avx512 => X86_64_AVX512,
        SimdTier::Avx2 => X86_64_AVX2,
        SimdTier::Sse2 => X86_64_SSE2,
        SimdTier::Scalar => SCALAR,
        SimdTier::Neon => AARCH64_NEON,
        SimdTier::Simd128 => UNMEASURED,
    }
}

/// What [`select_native`] reads besides the program: a table of entries and the one switch of the
/// old multi-part filter class.
#[derive(Clone, Copy, Debug)]
pub struct Gate<'a> {
    /// The entries, from [`table_for`] or, in a test, a table of its own.
    pub entries: &'a [NativeEntry],
    /// Ship the multi-part filter class on every eligible plan (`EngineBuilder::force_jit_multi_filter`).
    pub force_multi_filter: bool,
}

impl Gate<'static> {
    /// The gate of `tier`.
    pub const fn for_tier(tier: SimdTier, force_multi_filter: bool) -> Self {
        Self {
            entries: table_for(tier),
            force_multi_filter,
        }
    }
}

impl Gate<'_> {
    /// The entry that turns `class` on for `form`, if one is on.
    pub fn entry(&self, class: KernelClass, form: InputForm) -> Option<&NativeEntry> {
        self.entries
            .iter()
            .find(|e| e.on && e.class == class && e.form == form)
    }
}

/// The input form of a pipeline that starts at `source`: row pages of the layout's framing when
/// the host feeds rows of a declared layout, lent columns otherwise.
fn input_form(source: &PipelineSource, layouts: &LayoutRegistry) -> InputForm {
    let id = match source {
        PipelineSource::Scan { collection, .. } | PipelineSource::KeyLookup { collection, .. } => {
            LayoutId::CollectionValue(*collection)
        }
        PipelineSource::IndexScan { index, .. } => LayoutId::IndexKey(*index),
        _ => return InputForm::LentBatch,
    };
    layouts.get(id).map_or(InputForm::LentBatch, |spec| {
        InputForm::RowPage(match spec.encoding {
            LayoutEncoding::DefraDfv1(_) => FramingKind::Dfv1,
            LayoutEncoding::TaggedPartList(_) => FramingKind::Tagged,
            LayoutEncoding::FixedTuple => FramingKind::Fixed,
            LayoutEncoding::KeyTuple => FramingKind::Key,
        })
    })
}

/// The operator a decode entry carries: a decode has none of its own, so it is the first stage of
/// its pipeline, which the decoded chunk feeds (0 for a pipeline with no stage).
fn decode_op(pipe: &PipelineCode) -> u16 {
    pipe.stages.first().map_or(0, StageOp::op_index)
}

/// The walk shape of the decode `pipe` starts, from the same program the driver builds: `None`
/// when the source has no walkable layout or the scan splits its program.
fn pipe_walk_shape(pipe: &PipelineCode, layouts: &LayoutRegistry) -> Option<WalkShape> {
    let leading_filter = matches!(pipe.stages.first(), Some(StageOp::Filter { .. }));
    walk_shape_of(&pipe.source, leading_filter, layouts)
}

fn is_comparison(op: BinaryOp) -> bool {
    matches!(
        op,
        BinaryOp::Eq
            | BinaryOp::StrictEq
            | BinaryOp::Ne
            | BinaryOp::StrictNe
            | BinaryOp::Lt
            | BinaryOp::Le
            | BinaryOp::Gt
            | BinaryOp::Ge
    )
}

fn dtype_to_term(dt: &DataType) -> Option<NativeTermKind> {
    match dt {
        DataType::Int64 | DataType::Timestamp => Some(NativeTermKind::Int64),
        DataType::Float64 => Some(NativeTermKind::Float64),
        DataType::Bool => Some(NativeTermKind::Bool),
        DataType::String => Some(NativeTermKind::StringView),
        _ => None,
    }
}

/// The first leading `Filter` stage of the program whose predicates are all one comparison of a
/// column against a parameter over a column the multi-part filter class reads: its pipeline, its
/// operator and its terms.
fn first_multi_filter(
    program: &BytecodeProgram,
) -> Option<(&PipelineCode, u16, Vec<NativeFilterTerm>)> {
    for pipe in &program.pipelines {
        let src_schema = pipe.source.schema();
        for stage in &pipe.stages {
            let StageOp::Filter {
                op_index,
                predicates,
            } = stage
            else {
                break;
            };
            if predicates.is_empty() || predicates.len() > 32 {
                continue;
            }
            let mut terms = Vec::with_capacity(predicates.len());
            for pred in predicates {
                if let [RegInst::FusedColCmpParam { col, op, param, .. }] = pred.insts.as_slice()
                    && let Some(kind) = src_schema.get(*col as usize).and_then(dtype_to_term)
                    && is_comparison(*op)
                {
                    terms.push(NativeFilterTerm {
                        col_idx: *col,
                        op: *op,
                        param_idx: *param,
                        kind,
                    });
                } else {
                    break;
                }
            }
            if terms.len() == predicates.len() {
                return Some((pipe, *op_index, terms));
            }
        }
    }
    None
}

/// Extract the first `Filter` stage's operator index and native terms if eligible.
pub fn infer_multi_filter_terms(program: &BytecodeProgram) -> Option<(u16, Vec<NativeFilterTerm>)> {
    first_multi_filter(program).map(|(_, op_index, terms)| (op_index, terms))
}

/// The first scan of the program that decodes a `TaggedPartList` collection into all-`Int64`
/// columns whose fields are fixed little-endian words: its pipeline and the layout the
/// tagged decode class is compiled for.
fn first_tagged_decode<'p>(
    program: &'p BytecodeProgram,
    layouts: &LayoutRegistry,
) -> Option<(&'p PipelineCode, TaggedDecodeSpec)> {
    for pipe in &program.pipelines {
        let PipelineSource::Scan {
            collection,
            projection,
            schema,
            ..
        } = &pipe.source
        else {
            continue;
        };
        let Some(lspec) = layouts.get(LayoutId::CollectionValue(*collection)) else {
            continue;
        };
        let LayoutEncoding::TaggedPartList(hdr) = &lspec.encoding else {
            continue;
        };
        if projection.is_empty()
            || !schema
                .get(..projection.len())
                .is_some_and(|s| s.iter().all(|t| *t == DataType::Int64))
        {
            continue;
        }
        let tags: Option<Vec<u32>> = projection
            .iter()
            .map(|fid| {
                lspec
                    .fields
                    .iter()
                    .find(|f| f.field_id == *fid && f.encoding == FieldEncoding::FixedI64Le)
                    .map(|f| f.wire_tag)
            })
            .collect();
        if let Some(expected_tags) = tags {
            return Some((
                pipe,
                TaggedDecodeSpec {
                    magic: hdr.magic.clone(),
                    has_priority: hdr.has_priority,
                    has_name: hdr.has_name,
                    expected_tags,
                },
            ));
        }
    }
    None
}

/// The layout the tagged row decode class is compiled for, when the program has a scan it fits.
pub fn infer_tagged_decode(
    program: &BytecodeProgram,
    layouts: &LayoutRegistry,
) -> Option<TaggedDecodeSpec> {
    first_tagged_decode(program, layouts).map(|(_, spec)| spec)
}

/// Whether every predicate of a leading `Filter` stage is one comparison of a column against a
/// parameter that the generated filter loop reads, and at least one of them is over a string or
/// bytes column: the stage's operator, if so.
fn filter_loop_stage(stage: &StageOp, schema: &[DataType]) -> Option<u16> {
    let StageOp::Filter {
        op_index,
        predicates,
    } = stage
    else {
        return None;
    };
    let mut variable = false;
    for pred in predicates {
        let [RegInst::FusedColCmpParam { col, op, .. }] = pred.insts.as_slice() else {
            return None;
        };
        let ty = schema.get(*col as usize)?;
        if !is_comparison(*op) {
            return None;
        }
        match ty {
            DataType::String | DataType::Bytes => variable = true,
            DataType::Int64 | DataType::Timestamp | DataType::Float64 | DataType::Bool => {}
            _ => return None,
        }
    }
    variable.then_some(*op_index)
}

fn key_kind_eligible(ty: &DataType) -> bool {
    matches!(
        ty,
        DataType::Int64
            | DataType::Timestamp
            | DataType::Float64
            | DataType::Bool
            | DataType::String
            | DataType::Bytes
    )
}

fn keys_eligible(keys: &[ExprCode]) -> bool {
    !keys.is_empty() && keys.iter().all(|k| key_kind_eligible(&k.result_type))
}

/// Whether the build side of table `table_id` hashes only columns the key loop reads.
fn build_keys_eligible(program: &BytecodeProgram, table_id: u16) -> bool {
    program.pipelines.iter().any(|p| {
        matches!(&p.sink, PipelineSink::HashJoinBuild { table_id: t, right_keys }
            if *t == table_id && keys_eligible(right_keys))
    })
}

fn native_stage(op_index: u16, class: KernelClass, form: InputForm, min_rows: u32) -> NativeStage {
    NativeStage {
        op_index,
        class,
        form,
        min_rows,
    }
}

/// The stages of `program` that get native code under `gate` on `tier`, in operator order: for
/// each generated class, the stages it is eligible for whose input form has an entry that is on;
/// then the one stage of the two classes that ship without an entry.
///
/// A class with no entry that is on selects nothing, so under the empty tables of [`table_for`]
/// only the old classes can appear.
pub fn select_native(
    program: &BytecodeProgram,
    layouts: &LayoutRegistry,
    tier: SimdTier,
    gate: &Gate<'_>,
) -> NativePlan {
    let mut stages: Vec<NativeStage> = Vec::new();
    for pipe in &program.pipelines {
        let form = input_form(&pipe.source, layouts);
        if matches!(form, InputForm::RowPage(_))
            && !pipe.stages.is_empty()
            && pipe_walk_shape(pipe, layouts).is_some()
            && let Some(e) = gate.entry(KernelClass::LayoutWalk, form)
        {
            stages.push(native_stage(
                decode_op(pipe),
                KernelClass::LayoutWalk,
                form,
                e.min_rows,
            ));
        }
        if let Some(e) = gate.entry(KernelClass::FilterLoop, form) {
            let schema = pipe.source.schema();
            for stage in pipe
                .stages
                .iter()
                .take_while(|s| matches!(s, StageOp::Filter { .. }))
            {
                if let Some(op) = filter_loop_stage(stage, schema) {
                    stages.push(native_stage(op, KernelClass::FilterLoop, form, e.min_rows));
                }
            }
        }
        if let Some(e) = gate.entry(KernelClass::KeyLoop, form) {
            for stage in &pipe.stages {
                if let StageOp::HashJoinProbe {
                    op_index,
                    table_id,
                    left_keys,
                    ..
                } = stage
                    && keys_eligible(left_keys)
                    && build_keys_eligible(program, *table_id)
                {
                    stages.push(native_stage(
                        *op_index,
                        KernelClass::KeyLoop,
                        form,
                        e.min_rows,
                    ));
                }
            }
        }
    }

    // vertexia: these two classes ship under the rule they had before the gate existed, not from
    // an entry: the multi-part filter whenever it is eligible, a row-per-call tagged decode of an
    // all-Int64 layout. The rule never measured f64, Bool or string parts or selectivity, so a
    // plan can run slower with the code loaded. A plan gets one of them, with no chunk floor.
    // Upgrade path: delete both rules once the generated filter and layout classes have entries.
    if let Some((pipe, op_index, terms)) = first_multi_filter(program) {
        let all_i64 = terms.iter().all(|t| t.kind == NativeTermKind::Int64);
        if gate.force_multi_filter || tier != SimdTier::Avx512 || !all_i64 || terms.len() > 4 {
            let form = input_form(&pipe.source, layouts);
            stages.push(native_stage(op_index, KernelClass::MultiFilter, form, 1));
        }
    }
    if !stages.iter().any(|s| s.class == KernelClass::MultiFilter)
        && let Some((pipe, _)) = first_tagged_decode(program, layouts)
    {
        stages.push(native_stage(
            decode_op(pipe),
            KernelClass::LayoutDecode,
            InputForm::RowPage(FramingKind::Tagged),
            1,
        ));
    }

    stages.sort_by_key(|s| s.op_index);
    NativePlan {
        entries: stages.into_boxed_slice(),
    }
}

/// What the compiler reads of one selected stage, derived from the record's program: owned data
/// that [`StageInput::shape`] lends to `compile_plan`.
#[derive(Debug)]
pub enum StageInput {
    /// The terms of the multi-part filter class.
    MultiFilter(Vec<NativeFilterTerm>),
    /// The wire layout of the tagged decode class.
    LayoutDecode(TaggedDecodeSpec),
    /// The decode program of a generated layout walk.
    LayoutWalk(WalkShape),
    /// The parts of a generated filter loop.
    FilterLoop(FilterShape),
    /// The key columns of a generated key loop.
    KeyLoop(KeyShape),
}

impl StageInput {
    /// The borrowed shape `JitCompiler::compile_plan` takes.
    pub fn shape(&self) -> StageShape<'_> {
        match self {
            Self::MultiFilter(terms) => StageShape::MultiFilter(terms),
            Self::LayoutDecode(spec) => StageShape::LayoutDecode(spec),
            Self::LayoutWalk(shape) => StageShape::LayoutWalk(shape),
            Self::FilterLoop(shape) => StageShape::FilterLoop(shape),
            Self::KeyLoop(shape) => StageShape::KeyLoop(shape),
        }
    }
}

fn part_kind(ty: &DataType) -> Option<PartKind> {
    match ty {
        DataType::Int64 | DataType::Timestamp => Some(PartKind::Int64),
        DataType::Float64 => Some(PartKind::Float64),
        DataType::Bool => Some(PartKind::Bool),
        DataType::String => Some(PartKind::String),
        DataType::Bytes => Some(PartKind::Bytes),
        _ => None,
    }
}

fn part_op(op: BinaryOp) -> Option<PartOp> {
    match op {
        BinaryOp::Eq | BinaryOp::StrictEq => Some(PartOp::Eq),
        BinaryOp::Ne | BinaryOp::StrictNe => Some(PartOp::Ne),
        BinaryOp::Lt => Some(PartOp::Lt),
        BinaryOp::Le => Some(PartOp::Le),
        BinaryOp::Gt => Some(PartOp::Gt),
        BinaryOp::Ge => Some(PartOp::Ge),
        _ => None,
    }
}

fn key_kind(ty: &DataType) -> Option<KeyKind> {
    match ty {
        DataType::Int64 => Some(KeyKind::Int64),
        DataType::Timestamp => Some(KeyKind::Timestamp),
        DataType::Float64 => Some(KeyKind::Float64),
        DataType::Bool => Some(KeyKind::Bool),
        DataType::String => Some(KeyKind::String),
        DataType::Bytes => Some(KeyKind::Bytes),
        _ => None,
    }
}

fn key_kinds(keys: &[ExprCode]) -> Option<Vec<KeyKind>> {
    keys.iter().map(|k| key_kind(&k.result_type)).collect()
}

/// The parts of the filter stage `op`, one per predicate in plan order: `col` is the input column
/// and `param` the parameter slot of the predicate, as the multi-part filter terms read them.
fn filter_shape(program: &BytecodeProgram, op: u16) -> Option<FilterShape> {
    let (pipe, predicates) = program.pipelines.iter().find_map(|pipe| {
        pipe.stages.iter().find_map(|stage| match stage {
            StageOp::Filter {
                op_index,
                predicates,
            } if *op_index == op => Some((pipe, predicates)),
            _ => None,
        })
    })?;
    let schema = pipe.source.schema();
    let parts = predicates
        .iter()
        .map(|pred| {
            let [RegInst::FusedColCmpParam { col, op, param, .. }] = pred.insts.as_slice() else {
                return None;
            };
            Some(FilterPart {
                col: *col,
                param: *param,
                kind: part_kind(schema.get(usize::from(*col))?)?,
                op: part_op(*op)?,
            })
        })
        .collect::<Option<Vec<_>>>()?;
    Some(FilterShape { parts })
}

/// The key columns of the probe stage `op` and of the build side it probes.
fn key_shape(program: &BytecodeProgram, op: u16) -> Option<KeyShape> {
    let (table_id, left_keys) = program.pipelines.iter().find_map(|pipe| {
        pipe.stages.iter().find_map(|stage| match stage {
            StageOp::HashJoinProbe {
                op_index,
                table_id,
                left_keys,
                ..
            } if *op_index == op => Some((*table_id, left_keys)),
            _ => None,
        })
    })?;
    let right_keys = program.pipelines.iter().find_map(|pipe| match &pipe.sink {
        PipelineSink::HashJoinBuild {
            table_id: t,
            right_keys,
        } if *t == table_id => Some(right_keys),
        _ => None,
    })?;
    Some(KeyShape {
        cols: key_kinds(left_keys)?,
        build_cols: key_kinds(right_keys)?,
    })
}

/// The input of every stage of `plan`, in plan order, derived from `program` and `layouts`.
/// Fails when a stage's input cannot be derived, which discards the compile and leaves the plan
/// interpreted.
pub fn stage_inputs(
    program: &BytecodeProgram,
    layouts: &LayoutRegistry,
    plan: &NativePlan,
) -> Result<Vec<StageInput>> {
    let missing = |class: KernelClass| {
        SagaxError::JitRejected(format!("no input for a {class:?} stage in this plan"))
    };
    plan.entries
        .iter()
        .map(|stage| {
            let input = match stage.class {
                KernelClass::MultiFilter => infer_multi_filter_terms(program)
                    .filter(|(op, _)| *op == stage.op_index)
                    .map(|(_, terms)| StageInput::MultiFilter(terms)),
                KernelClass::LayoutDecode => {
                    infer_tagged_decode(program, layouts).map(StageInput::LayoutDecode)
                }
                KernelClass::FilterLoop => {
                    filter_shape(program, stage.op_index).map(StageInput::FilterLoop)
                }
                KernelClass::KeyLoop => key_shape(program, stage.op_index).map(StageInput::KeyLoop),
                KernelClass::LayoutWalk => program
                    .pipelines
                    .iter()
                    .find(|p| decode_op(p) == stage.op_index && !p.stages.is_empty())
                    .and_then(|p| pipe_walk_shape(p, layouts))
                    .map(StageInput::LayoutWalk),
            };
            input.ok_or_else(|| missing(stage.class))
        })
        .collect()
}

#[cfg(test)]
mod stage_input_tests {
    use super::*;

    #[test]
    fn a_walk_stage_with_no_pipeline_has_no_input_and_names_its_class() {
        let program = BytecodeProgram {
            version: sagax_core::BYTECODE_VERSION,
            param_types: Vec::new(),
            pipelines: Vec::new(),
            num_buffers: 0,
            num_join_tables: 0,
            num_nest_states: 0,
            num_set_states: 0,
            num_rf_states: 0,
            num_ops: 0,
            final_schema: Vec::new(),
        };
        let plan = NativePlan {
            entries: Box::new([NativeStage::new(0, KernelClass::LayoutWalk)]),
        };
        let err = stage_inputs(&program, &LayoutRegistry::new(), &plan).unwrap_err();
        assert!(err.to_string().contains("LayoutWalk"), "{err}");
        let plan = NativePlan {
            entries: Box::new([NativeStage::new(0, KernelClass::FilterLoop)]),
        };
        assert!(stage_inputs(&program, &LayoutRegistry::new(), &plan).is_err());
    }
}
