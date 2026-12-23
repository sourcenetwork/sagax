//! Structural and type bytecode verifier run once before execution or caching.
//!
//! Ensures every register slot (def-before-use + operand/result types), column slot,
//! parameter slot/type, buffer schema, join table schema, and operator counter index
//! is valid so the interpreter runs without per-instruction safety checks.

mod expr;
use expr::{check_param_in_slice, check_param_type, ensure_bool_or_null, verify_expr};

use sagax_core::{AggregateKind, BYTECODE_VERSION, DataType, Result, SagaxError};
use sagax_plan::JoinKind;

use crate::bytecode::{
    BytecodeProgram, PipelineCode, PipelineSink, PipelineSource, StageOp, unnest_output_type,
};

/// Verifies structural, def-before-use, and type safety of a [`BytecodeProgram`].
pub struct BytecodeVerifier;

struct VerifyState {
    buffer_ready: Vec<bool>,
    buf_schemas: Vec<Option<Vec<DataType>>>,
    table_ready: Vec<bool>,
    table_right_schemas: Vec<Option<Vec<DataType>>>,
    nest_ready: Vec<bool>,
    nest_child_schemas: Vec<Option<Vec<DataType>>>,
    set_left_schemas: Vec<Option<Vec<DataType>>>,
    rf_left_schemas: Vec<Option<Vec<DataType>>>,
}

impl VerifyState {
    fn new(program: &BytecodeProgram) -> Self {
        Self {
            buffer_ready: vec![false; program.num_buffers as usize],
            buf_schemas: vec![None; program.num_buffers as usize],
            table_ready: vec![false; program.num_join_tables as usize],
            table_right_schemas: vec![None; program.num_join_tables as usize],
            nest_ready: vec![false; program.num_nest_states as usize],
            nest_child_schemas: vec![None; program.num_nest_states as usize],
            set_left_schemas: vec![None; program.num_set_states as usize],
            rf_left_schemas: vec![None; program.num_rf_states as usize],
        }
    }
}

impl BytecodeVerifier {
    /// Verify `program`, returning `Err(SagaxError::BytecodeVerify)` on any structural or type defect.
    pub fn verify(program: &BytecodeProgram) -> Result<()> {
        if program.version != BYTECODE_VERSION {
            return Err(SagaxError::BytecodeVerify(format!(
                "version mismatch: got {}, expected {}",
                program.version, BYTECODE_VERSION
            )));
        }
        if program.pipelines.is_empty() {
            return Err(SagaxError::BytecodeVerify(
                "program contains zero pipelines".to_owned(),
            ));
        }

        let mut st = VerifyState::new(program);
        for (p_idx, p) in program.pipelines.iter().enumerate() {
            verify_pipeline(p, p_idx == program.pipelines.len() - 1, program, &mut st)?;
        }
        Ok(())
    }
}

fn verify_pipeline(
    p: &PipelineCode,
    is_last: bool,
    prog: &BytecodeProgram,
    st: &mut VerifyState,
) -> Result<()> {
    let mut cur_schema = verify_source(&p.source, prog, st)?;

    for stage in &p.stages {
        cur_schema = verify_stage(stage, cur_schema, prog, st)?;
    }

    let produced_schema = verify_sink(&p.sink, is_last, &cur_schema, &p.output_schema, prog, st)?;
    if produced_schema != p.output_schema {
        return Err(SagaxError::BytecodeVerify(format!(
            "pipeline output_schema mismatch: computed {produced_schema:?}, declared {:?}",
            p.output_schema
        )));
    }
    Ok(())
}

fn verify_source(
    source: &PipelineSource,
    prog: &BytecodeProgram,
    st: &VerifyState,
) -> Result<Vec<DataType>> {
    match source {
        PipelineSource::Scan {
            projection,
            schema,
            pred_cols,
            out_cols,
            include_meta,
            limit_param,
            ..
        } => {
            let expected = projection.len() + if *include_meta { 3 } else { 0 };
            if schema.len() != expected {
                return Err(SagaxError::BytecodeVerify(
                    "Scan schema length mismatch".to_owned(),
                ));
            }
            for &c in pred_cols.iter().chain(out_cols.iter()) {
                if (c as usize) >= schema.len() {
                    return Err(SagaxError::BytecodeVerify(
                        "Scan staged column index out of bounds".to_owned(),
                    ));
                }
            }
            if let Some(lp) = limit_param {
                check_param_type(*lp, &DataType::Int64, prog, "Scan.limit_param")?;
            }
            Ok(schema.clone())
        }
        PipelineSource::IndexScan {
            key_fields,
            schema,
            bound_params,
            ..
        } => {
            if key_fields.len() != schema.len() {
                return Err(SagaxError::BytecodeVerify(
                    "IndexScan key_fields/schema mismatch".to_owned(),
                ));
            }
            if let Some((lo, hi)) = bound_params {
                check_param(*lo, prog)?;
                check_param(*hi, prog)?;
            }
            Ok(schema.clone())
        }
        PipelineSource::KeyLookup {
            key_param,
            projection,
            schema,
            ..
        } => {
            check_param(*key_param, prog)?;
            if projection.len() != schema.len() {
                return Err(SagaxError::BytecodeVerify(
                    "KeyLookup projection/schema mismatch".to_owned(),
                ));
            }
            Ok(schema.clone())
        }
        PipelineSource::HostSource { schema, .. } | PipelineSource::KeptInput { schema } => {
            Ok(schema.clone())
        }
        PipelineSource::BlockingBuffer { buf_id, schema } => {
            let b = *buf_id as usize;
            if b >= st.buffer_ready.len() || !st.buffer_ready[b] {
                return Err(SagaxError::BytecodeVerify(format!(
                    "BlockingBuffer {b} read before being produced"
                )));
            }
            if let Some(expected) = st.buf_schemas.get(b).and_then(|s| s.as_ref())
                && expected != schema
            {
                return Err(SagaxError::BytecodeVerify(format!(
                    "BlockingBuffer {b} schema mismatch: expected {expected:?}, got {schema:?}"
                )));
            }
            Ok(schema.clone())
        }
    }
}

fn verify_stage(
    stage: &StageOp,
    mut cur_schema: Vec<DataType>,
    prog: &BytecodeProgram,
    st: &VerifyState,
) -> Result<Vec<DataType>> {
    match stage {
        StageOp::Filter {
            op_index,
            predicates,
        } => {
            check_op(*op_index, prog)?;
            for pred in predicates {
                verify_expr(pred, &cur_schema, &prog.param_types)?;
                ensure_bool_or_null(&pred.result_type, "Filter predicate")?;
            }
        }
        StageOp::Project { op_index, exprs } => {
            check_op(*op_index, prog)?;
            let mut next = Vec::with_capacity(exprs.len());
            for e in exprs {
                verify_expr(e, &cur_schema, &prog.param_types)?;
                next.push(e.result_type.clone());
            }
            cur_schema = next;
        }
        StageOp::Limit {
            op_index,
            limit_param,
            offset_param,
        } => {
            check_op(*op_index, prog)?;
            check_param_type(*limit_param, &DataType::Int64, prog, "Limit.limit_param")?;
            check_param_type(*offset_param, &DataType::Int64, prog, "Limit.offset_param")?;
        }
        StageOp::LookupJoin {
            op_index,
            left_key_col,
            right_projection,
            right_schema,
            kind,
            ..
        } => {
            check_op(*op_index, prog)?;
            if (*left_key_col as usize) >= cur_schema.len() {
                return Err(SagaxError::BytecodeVerify(
                    "LookupJoin left_key_col out of range".to_owned(),
                ));
            }
            if right_projection.len() != right_schema.len() {
                return Err(SagaxError::BytecodeVerify(
                    "LookupJoin right projection/schema mismatch".to_owned(),
                ));
            }
            if matches!(
                kind,
                JoinKind::Inner | JoinKind::Left | JoinKind::Right | JoinKind::Full
            ) {
                cur_schema.extend(right_schema.iter().cloned());
            }
        }
        StageOp::HashJoinProbe {
            op_index,
            table_id,
            left_keys,
            on_filter,
            right_schema,
            kind,
        } => {
            check_op(*op_index, prog)?;
            let tid = *table_id as usize;
            if tid >= st.table_ready.len() || !st.table_ready[tid] {
                return Err(SagaxError::BytecodeVerify(format!(
                    "HashJoinProbe reads unbuilt table {tid}"
                )));
            }
            if let Some(build_schema) = st.table_right_schemas.get(tid).and_then(|s| s.as_ref())
                && build_schema != right_schema
            {
                return Err(SagaxError::BytecodeVerify(format!(
                    "HashJoinProbe table {tid} right_schema mismatch"
                )));
            }
            for lk in left_keys {
                verify_expr(lk, &cur_schema, &prog.param_types)?;
            }
            let mut combined = cur_schema.clone();
            combined.extend(right_schema.iter().cloned());
            if let Some(on) = on_filter {
                verify_expr(on, &combined, &prog.param_types)?;
                ensure_bool_or_null(&on.result_type, "HashJoinProbe on_filter")?;
            }
            if matches!(
                kind,
                JoinKind::Inner | JoinKind::Left | JoinKind::Right | JoinKind::Full
            ) {
                cur_schema = combined;
            }
        }
        StageOp::Unnest {
            op_index,
            col_idx,
            mode,
        } => {
            check_op(*op_index, prog)?;
            let idx = *col_idx as usize;
            let col_ty = cur_schema.get(idx).cloned().ok_or_else(|| {
                SagaxError::BytecodeVerify("Unnest col_idx out of range".to_owned())
            })?;
            cur_schema[idx] = unnest_output_type(*mode, &col_ty)
                .ok_or_else(|| {
                    SagaxError::BytecodeVerify(format!(
                        "Unnest {mode:?} on invalid type {col_ty:?}"
                    ))
                })?
                .into_owned();
        }
        StageOp::HostStep {
            op_index,
            output_cols,
            ..
        } => {
            check_op(*op_index, prog)?;
            cur_schema.extend(output_cols.iter().cloned());
        }
        StageOp::AccessGate { op_index, id_col } => {
            check_op(*op_index, prog)?;
            match cur_schema.get(*id_col as usize) {
                Some(DataType::Int64) => {}
                Some(other) => {
                    return Err(SagaxError::BytecodeVerify(format!(
                        "AccessGate id_col {id_col} must be Int64, got {other:?}"
                    )));
                }
                None => {
                    return Err(SagaxError::BytecodeVerify(format!(
                        "AccessGate id_col {id_col} out of range"
                    )));
                }
            }
        }
    }
    Ok(cur_schema)
}

fn verify_sink(
    sink: &PipelineSink,
    is_last: bool,
    cur_schema: &[DataType],
    output_schema: &[DataType],
    prog: &BytecodeProgram,
    st: &mut VerifyState,
) -> Result<Vec<DataType>> {
    match sink {
        PipelineSink::Emit { .. } => {
            if !is_last {
                return Err(SagaxError::BytecodeVerify(
                    "Emit sink may only appear on final pipeline".to_owned(),
                ));
            }
            if output_schema != prog.final_schema.as_slice() {
                return Err(SagaxError::BytecodeVerify(format!(
                    "Emit output_schema {output_schema:?} differs from final_schema {:?}",
                    prog.final_schema
                )));
            }
            Ok(cur_schema.to_vec())
        }
        PipelineSink::Sort { buf_id, keys, .. } => {
            for k in keys {
                verify_expr(&k.expr, cur_schema, &prog.param_types)?;
            }
            mark_buf(*buf_id, cur_schema, st)?;
            Ok(cur_schema.to_vec())
        }
        PipelineSink::TopK {
            buf_id,
            keys,
            limit_param,
            offset_param,
        } => {
            for k in keys {
                verify_expr(&k.expr, cur_schema, &prog.param_types)?;
            }
            check_param_type(*limit_param, &DataType::Int64, prog, "TopK.limit_param")?;
            check_param_type(*offset_param, &DataType::Int64, prog, "TopK.offset_param")?;
            mark_buf(*buf_id, cur_schema, st)?;
            Ok(cur_schema.to_vec())
        }
        PipelineSink::Aggregate {
            buf_id,
            group_by,
            aggs,
            keep_group_members,
        } => {
            let mut agg_schema =
                Vec::with_capacity(group_by.len() + aggs.len() + usize::from(*keep_group_members));
            for g in group_by {
                verify_expr(g, cur_schema, &prog.param_types)?;
                agg_schema.push(g.result_type.clone());
            }
            for a in aggs {
                if let Some(e) = &a.expr {
                    verify_expr(e, cur_schema, &prog.param_types)?;
                }
                if let Some(f) = &a.filter {
                    verify_expr(f, cur_schema, &prog.param_types)?;
                    ensure_bool_or_null(&f.result_type, "Aggregate.filter")?;
                }
                let expected_out = match (a.kind, &a.expr) {
                    (AggregateKind::Count | AggregateKind::CountDistinct, _) => DataType::Int64,
                    (AggregateKind::Avg, _) => DataType::Float64,
                    (AggregateKind::Sum | AggregateKind::Min | AggregateKind::Max, Some(e)) => {
                        e.result_type.clone()
                    }
                    _ => DataType::Null,
                };
                if a.output_type != expected_out {
                    return Err(SagaxError::BytecodeVerify(format!(
                        "Aggregate output_type {:?} mismatches expected {:?}",
                        a.output_type, expected_out
                    )));
                }
                agg_schema.push(a.output_type.clone());
            }
            if *keep_group_members {
                agg_schema.push(DataType::List(Box::new(DataType::Tuple(
                    cur_schema.to_vec(),
                ))));
            }
            mark_buf(*buf_id, &agg_schema, st)?;
            Ok(agg_schema)
        }
        PipelineSink::HashJoinBuild {
            table_id,
            right_keys,
        } => {
            for rk in right_keys {
                verify_expr(rk, cur_schema, &prog.param_types)?;
            }
            let tid = *table_id as usize;
            if tid >= st.table_ready.len() {
                return Err(SagaxError::BytecodeVerify(
                    "table_id out of range".to_owned(),
                ));
            }
            st.table_ready[tid] = true;
            st.table_right_schemas[tid] = Some(cur_schema.to_vec());
            Ok(cur_schema.to_vec())
        }
        PipelineSink::NestJoinChild {
            nest_id,
            child_key,
            child_sort,
            child_limit_param,
            child_offset_param,
        } => {
            verify_expr(child_key, cur_schema, &prog.param_types)?;
            for sk in child_sort {
                verify_expr(&sk.expr, cur_schema, &prog.param_types)?;
            }
            if let Some(lp) = child_limit_param {
                check_param_type(*lp, &DataType::Int64, prog, "NestJoinChild.limit_param")?;
            }
            if let Some(op) = child_offset_param {
                check_param_type(*op, &DataType::Int64, prog, "NestJoinChild.offset_param")?;
            }
            let nid = *nest_id as usize;
            if nid >= st.nest_ready.len() {
                return Err(SagaxError::BytecodeVerify(
                    "nest_id out of range".to_owned(),
                ));
            }
            st.nest_ready[nid] = true;
            st.nest_child_schemas[nid] = Some(cur_schema.to_vec());
            Ok(cur_schema.to_vec())
        }
        PipelineSink::NestJoinParent {
            nest_id,
            buf_id,
            parent_key,
        } => {
            let nid = *nest_id as usize;
            if nid >= st.nest_ready.len() || !st.nest_ready[nid] {
                return Err(SagaxError::BytecodeVerify(
                    "NestJoinParent before NestJoinChild".to_owned(),
                ));
            }
            verify_expr(parent_key, cur_schema, &prog.param_types)?;
            let child_schema = st
                .nest_child_schemas
                .get(nid)
                .and_then(|s| s.as_ref())
                .ok_or_else(|| {
                    SagaxError::BytecodeVerify("missing NestJoin child schema".to_owned())
                })?;
            let mut expected = cur_schema.to_vec();
            expected.push(DataType::List(Box::new(DataType::Tuple(
                child_schema.clone(),
            ))));
            mark_buf(*buf_id, &expected, st)?;
            Ok(expected)
        }
        PipelineSink::Distinct { buf_id, key_cols } => {
            for &c in key_cols {
                if (c as usize) >= cur_schema.len() {
                    return Err(SagaxError::BytecodeVerify(
                        "Distinct key_col out of range".to_owned(),
                    ));
                }
            }
            mark_buf(*buf_id, cur_schema, st)?;
            Ok(cur_schema.to_vec())
        }
        PipelineSink::SetOpSide {
            set_id,
            buf_id,
            is_left,
            ..
        } => {
            let sid = *set_id as usize;
            if sid >= st.set_left_schemas.len() {
                return Err(SagaxError::BytecodeVerify("set_id out of range".to_owned()));
            }
            if *is_left {
                if st.set_left_schemas[sid].is_some() {
                    return Err(SagaxError::BytecodeVerify(format!(
                        "SetOpSide left branch duplicated for set_id {sid}"
                    )));
                }
                st.set_left_schemas[sid] = Some(cur_schema.to_vec());
            } else {
                let left_schema = st.set_left_schemas[sid].as_ref().ok_or_else(|| {
                    SagaxError::BytecodeVerify(format!(
                        "SetOpSide right branch before left for set_id {sid}"
                    ))
                })?;
                if left_schema.as_slice() != cur_schema {
                    return Err(SagaxError::BytecodeVerify(format!(
                        "SetOpSide schema mismatch for set_id {sid}: left {left_schema:?} != right {cur_schema:?}"
                    )));
                }
                mark_buf(*buf_id, cur_schema, st)?;
            }
            Ok(cur_schema.to_vec())
        }
        PipelineSink::RankFusionSide {
            rf_id,
            buf_id,
            is_left,
            id_col,
            score_col,
            k_param,
        } => {
            let rid = *rf_id as usize;
            if rid >= st.rf_left_schemas.len() {
                return Err(SagaxError::BytecodeVerify("rf_id out of range".to_owned()));
            }
            if (*id_col as usize) >= cur_schema.len() {
                return Err(SagaxError::BytecodeVerify(
                    "RankFusion id_col out of range".to_owned(),
                ));
            }
            let score_ty = cur_schema.get(*score_col as usize).ok_or_else(|| {
                SagaxError::BytecodeVerify("RankFusion score_col out of range".to_owned())
            })?;
            if !matches!(score_ty, DataType::Float64 | DataType::Null) {
                return Err(SagaxError::BytecodeVerify(format!(
                    "RankFusion score_col must be Float64, got {score_ty:?}"
                )));
            }
            check_param_type(*k_param, &DataType::Int64, prog, "RankFusion.k_param")?;
            if *is_left {
                if st.rf_left_schemas[rid].is_some() {
                    return Err(SagaxError::BytecodeVerify(format!(
                        "RankFusionSide left branch duplicated for rf_id {rid}"
                    )));
                }
                st.rf_left_schemas[rid] = Some(cur_schema.to_vec());
            } else {
                let left_schema = st.rf_left_schemas[rid].as_ref().ok_or_else(|| {
                    SagaxError::BytecodeVerify(format!(
                        "RankFusionSide right branch before left for rf_id {rid}"
                    ))
                })?;
                if left_schema.as_slice() != cur_schema {
                    return Err(SagaxError::BytecodeVerify(format!(
                        "RankFusionSide schema mismatch for rf_id {rid}: left {left_schema:?} != right {cur_schema:?}"
                    )));
                }
                mark_buf(*buf_id, cur_schema, st)?;
            }
            Ok(cur_schema.to_vec())
        }
    }
}

fn mark_buf(buf_id: u16, schema: &[DataType], st: &mut VerifyState) -> Result<()> {
    let b = buf_id as usize;
    if b >= st.buffer_ready.len() {
        return Err(SagaxError::BytecodeVerify(format!(
            "buffer id {b} exceeds num_buffers {}",
            st.buffer_ready.len()
        )));
    }
    st.buffer_ready[b] = true;
    st.buf_schemas[b] = Some(schema.to_vec());
    Ok(())
}

fn check_param(slot: u16, prog: &BytecodeProgram) -> Result<()> {
    check_param_in_slice(slot, &prog.param_types).map(|_| ())
}

fn check_op(op_index: u16, prog: &BytecodeProgram) -> Result<()> {
    if op_index >= prog.num_ops {
        return Err(SagaxError::BytecodeVerify(format!(
            "op_index {op_index} exceeds num_ops {}",
            prog.num_ops
        )));
    }
    Ok(())
}
