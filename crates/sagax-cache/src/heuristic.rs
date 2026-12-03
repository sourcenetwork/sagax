//! Compile-eligibility heuristics selecting the highest-value kernel for a [`BytecodeProgram`].

use sagax_core::DataType;
use sagax_jit::compiler::{NativeFilterTerm, NativeKeyKind, NativeTermKind, TaggedDecodeSpec};
use sagax_plan::BinaryOp;
use sagax_vm::bytecode::{PipelineSink, PipelineSource, StageOp};
use sagax_vm::{BytecodeProgram, RegInst};

/// Compilation hint telling the background compiler which kernel shape to compile.
#[derive(Clone, Debug)]
pub enum CompileSpec {
    /// Compile a multi-part filter kernel (`Int64`, `Float64`, `Bool`, `StringView`).
    MultiFilter(Vec<NativeFilterTerm>),
    /// Compile a fixed-width row decode kernel.
    FixedDecode {
        /// Number of `i64` fields.
        num_fields: u16,
    },
    /// Compile a `TaggedPartList` varint+fixed-i64 decode kernel.
    TaggedDecode(TaggedDecodeSpec),
    /// Compile a multi-column key hash kernel.
    KeyHash(Vec<NativeKeyKind>),
}

/// Extract the first `Filter` stage's operator index and native terms if eligible.
pub fn infer_multi_filter_terms(program: &BytecodeProgram) -> Option<(u16, Vec<NativeFilterTerm>)> {
    for pipe in &program.pipelines {
        let src_schema = pipe.source.schema();
        for stage in &pipe.stages {
            if let StageOp::Filter {
                op_index,
                predicates,
            } = stage
            {
                if predicates.is_empty() || predicates.len() > 32 {
                    continue;
                }
                let mut terms = Vec::with_capacity(predicates.len());
                let mut eligible = true;
                for pred in predicates {
                    if let [RegInst::FusedColCmpParam { col, op, param, .. }] =
                        pred.insts.as_slice()
                        && let Some(kind) = src_schema.get(*col as usize).and_then(dtype_to_term)
                        && matches!(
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
                    {
                        terms.push(NativeFilterTerm {
                            col_idx: *col,
                            op: *op,
                            param_idx: *param,
                            kind,
                        });
                    } else {
                        eligible = false;
                        break;
                    }
                }
                if eligible && !terms.is_empty() {
                    return Some((*op_index, terms));
                }
            }
            if !matches!(stage, StageOp::Filter { .. }) {
                break;
            }
        }
    }
    None
}

/// Choose the highest-value [`CompileSpec`] for `program` under the Phase 0 E5 ship policy.
pub fn infer_compile_spec_for_program(
    program: &BytecodeProgram,
    is_avx512: bool,
    force_jit_multi_filter: bool,
) -> Option<CompileSpec> {
    if let Some((_, terms)) = infer_multi_filter_terms(program) {
        let all_i64 = terms.iter().all(|t| t.kind == NativeTermKind::Int64);
        let ship_multi_filter = force_jit_multi_filter || !is_avx512 || !all_i64 || terms.len() > 4;
        if ship_multi_filter {
            return Some(CompileSpec::MultiFilter(terms));
        }
    }
    for pipe in &program.pipelines {
        if let PipelineSource::Scan { schema, .. } = &pipe.source
            && !schema.is_empty()
            && schema.iter().all(|t| *t == DataType::Int64)
        {
            return Some(CompileSpec::FixedDecode {
                num_fields: schema.len() as u16,
            });
        }
        if let PipelineSink::HashJoinBuild { right_keys, .. } = &pipe.sink
            && !right_keys.is_empty()
        {
            let kinds: Option<Vec<NativeKeyKind>> = right_keys
                .iter()
                .map(|e| dtype_to_key(&e.result_type))
                .collect();
            if let Some(k) = kinds {
                return Some(CompileSpec::KeyHash(k));
            }
        }
    }
    None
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

fn dtype_to_key(dt: &DataType) -> Option<NativeKeyKind> {
    match dt {
        DataType::Int64 | DataType::Timestamp => Some(NativeKeyKind::Int64),
        DataType::Float64 => Some(NativeKeyKind::Float64),
        DataType::Bool => Some(NativeKeyKind::Bool),
        DataType::String => Some(NativeKeyKind::StringView),
        _ => None,
    }
}
