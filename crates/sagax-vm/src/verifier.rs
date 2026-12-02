//! Structural bytecode verifier run once before execution or caching.
//!
//! Ensures every register slot, column slot, parameter slot, buffer id,
//! join table id, and operator counter index is in bounds so the interpreter
//! runs without per-instruction safety checks.

use sagax_core::{BYTECODE_VERSION, DataType, Result, SagaxError};
use sagax_plan::JoinKind;

use crate::bytecode::{
    BytecodeProgram, ExprCode, PipelineCode, PipelineSink, PipelineSource, RegId, RegInst, StageOp,
};

/// Verifies structural and slot safety of a [`BytecodeProgram`].
pub struct BytecodeVerifier;

impl BytecodeVerifier {
    /// Verify `program`, returning `Err(SagaxError::BytecodeVerify)` on any structural defect.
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

        let mut buffer_ready = vec![false; program.num_buffers as usize];
        let mut table_ready = vec![false; program.num_join_tables as usize];
        let mut nest_ready = vec![false; program.num_nest_states as usize];

        for (p_idx, p) in program.pipelines.iter().enumerate() {
            verify_pipeline(
                p,
                p_idx == program.pipelines.len() - 1,
                program,
                &mut buffer_ready,
                &mut table_ready,
                &mut nest_ready,
            )?;
        }
        Ok(())
    }
}

fn verify_pipeline(
    p: &PipelineCode,
    is_last: bool,
    prog: &BytecodeProgram,
    buffer_ready: &mut [bool],
    table_ready: &mut [bool],
    nest_ready: &mut [bool],
) -> Result<()> {
    let mut cur_schema = match &p.source {
        PipelineSource::Scan {
            projection,
            schema,
            pred_cols,
            out_cols,
            include_meta,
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
            schema.clone()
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
            schema.clone()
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
            schema.clone()
        }
        PipelineSource::HostSource { schema, .. } | PipelineSource::KeptInput { schema } => {
            schema.clone()
        }
        PipelineSource::BlockingBuffer { buf_id, schema } => {
            let b = *buf_id as usize;
            if b >= buffer_ready.len() || !buffer_ready[b] {
                return Err(SagaxError::BytecodeVerify(format!(
                    "BlockingBuffer {b} read before being produced"
                )));
            }
            schema.clone()
        }
    };

    for stage in &p.stages {
        match stage {
            StageOp::Filter {
                op_index,
                predicates,
            } => {
                check_op(*op_index, prog)?;
                for pred in predicates {
                    verify_expr(pred, &cur_schema, &prog.param_types)?;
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
                check_param(*limit_param, prog)?;
                check_param(*offset_param, prog)?;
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
                if tid >= table_ready.len() || !table_ready[tid] {
                    return Err(SagaxError::BytecodeVerify(format!(
                        "HashJoinProbe reads unbuilt table {tid}"
                    )));
                }
                for lk in left_keys {
                    verify_expr(lk, &cur_schema, &prog.param_types)?;
                }
                let mut combined = cur_schema.clone();
                combined.extend(right_schema.iter().cloned());
                if let Some(on) = on_filter {
                    verify_expr(on, &combined, &prog.param_types)?;
                }
                if matches!(
                    kind,
                    JoinKind::Inner | JoinKind::Left | JoinKind::Right | JoinKind::Full
                ) {
                    cur_schema = combined;
                }
            }
            StageOp::Unnest {
                op_index, col_idx, ..
            } => {
                check_op(*op_index, prog)?;
                let idx = *col_idx as usize;
                let col_ty = cur_schema.get(idx).cloned().ok_or_else(|| {
                    SagaxError::BytecodeVerify("Unnest col_idx out of range".to_owned())
                })?;
                cur_schema[idx] = match col_ty {
                    DataType::List(inner) => *inner,
                    DataType::Json => DataType::Json,
                    other => {
                        return Err(SagaxError::BytecodeVerify(format!(
                            "Unnest on invalid type {other:?}"
                        )));
                    }
                };
            }
            StageOp::HostStep {
                op_index,
                output_cols,
                ..
            } => {
                check_op(*op_index, prog)?;
                cur_schema.extend(output_cols.iter().cloned());
            }
        }
    }

    match &p.sink {
        PipelineSink::Emit { .. } => {
            if !is_last {
                return Err(SagaxError::BytecodeVerify(
                    "Emit sink may only appear on final pipeline".to_owned(),
                ));
            }
        }
        PipelineSink::Sort { buf_id, keys, .. } => {
            for k in keys {
                verify_expr(&k.expr, &cur_schema, &prog.param_types)?;
            }
            mark_buf(*buf_id, buffer_ready)?;
        }
        PipelineSink::TopK {
            buf_id,
            keys,
            limit_param,
            offset_param,
        } => {
            for k in keys {
                verify_expr(&k.expr, &cur_schema, &prog.param_types)?;
            }
            check_param(*limit_param, prog)?;
            check_param(*offset_param, prog)?;
            mark_buf(*buf_id, buffer_ready)?;
        }
        PipelineSink::Aggregate {
            buf_id,
            group_by,
            aggs,
            ..
        } => {
            for g in group_by {
                verify_expr(g, &cur_schema, &prog.param_types)?;
            }
            for a in aggs {
                if let Some(e) = &a.expr {
                    verify_expr(e, &cur_schema, &prog.param_types)?;
                }
                if let Some(f) = &a.filter {
                    verify_expr(f, &cur_schema, &prog.param_types)?;
                }
            }
            mark_buf(*buf_id, buffer_ready)?;
        }
        PipelineSink::HashJoinBuild {
            table_id,
            right_keys,
        } => {
            for rk in right_keys {
                verify_expr(rk, &cur_schema, &prog.param_types)?;
            }
            let tid = *table_id as usize;
            if tid >= table_ready.len() {
                return Err(SagaxError::BytecodeVerify(
                    "table_id out of range".to_owned(),
                ));
            }
            table_ready[tid] = true;
        }
        PipelineSink::NestJoinChild {
            nest_id,
            child_key,
            child_sort,
            child_limit_param,
            child_offset_param,
        } => {
            verify_expr(child_key, &cur_schema, &prog.param_types)?;
            for sk in child_sort {
                verify_expr(&sk.expr, &cur_schema, &prog.param_types)?;
            }
            if let Some(lp) = child_limit_param {
                check_param(*lp, prog)?;
            }
            if let Some(op) = child_offset_param {
                check_param(*op, prog)?;
            }
            let nid = *nest_id as usize;
            if nid >= nest_ready.len() {
                return Err(SagaxError::BytecodeVerify(
                    "nest_id out of range".to_owned(),
                ));
            }
            nest_ready[nid] = true;
        }
        PipelineSink::NestJoinParent {
            nest_id,
            buf_id,
            parent_key,
        } => {
            let nid = *nest_id as usize;
            if nid >= nest_ready.len() || !nest_ready[nid] {
                return Err(SagaxError::BytecodeVerify(
                    "NestJoinParent before NestJoinChild".to_owned(),
                ));
            }
            verify_expr(parent_key, &cur_schema, &prog.param_types)?;
            mark_buf(*buf_id, buffer_ready)?;
        }
        PipelineSink::Distinct { buf_id, key_cols } => {
            for &c in key_cols {
                if (c as usize) >= cur_schema.len() {
                    return Err(SagaxError::BytecodeVerify(
                        "Distinct key_col out of range".to_owned(),
                    ));
                }
            }
            mark_buf(*buf_id, buffer_ready)?;
        }
        PipelineSink::SetOpSide {
            set_id,
            buf_id,
            is_left,
            ..
        } => {
            if *set_id >= prog.num_set_states {
                return Err(SagaxError::BytecodeVerify("set_id out of range".to_owned()));
            }
            if !*is_left {
                mark_buf(*buf_id, buffer_ready)?;
            }
        }
        PipelineSink::RankFusionSide {
            rf_id,
            buf_id,
            is_left,
            id_col,
            score_col,
            k_param,
        } => {
            if *rf_id >= prog.num_rf_states {
                return Err(SagaxError::BytecodeVerify("rf_id out of range".to_owned()));
            }
            if (*id_col as usize) >= cur_schema.len() || (*score_col as usize) >= cur_schema.len() {
                return Err(SagaxError::BytecodeVerify(
                    "RankFusion column out of range".to_owned(),
                ));
            }
            check_param(*k_param, prog)?;
            if !*is_left {
                mark_buf(*buf_id, buffer_ready)?;
            }
        }
    }
    Ok(())
}

fn mark_buf(buf_id: u16, buffer_ready: &mut [bool]) -> Result<()> {
    let b = buf_id as usize;
    if b >= buffer_ready.len() {
        return Err(SagaxError::BytecodeVerify(format!(
            "buffer id {b} exceeds num_buffers {}",
            buffer_ready.len()
        )));
    }
    buffer_ready[b] = true;
    Ok(())
}

fn check_param(slot: u16, prog: &BytecodeProgram) -> Result<()> {
    if (slot as usize) >= prog.param_types.len() {
        return Err(SagaxError::BytecodeVerify(format!(
            "param slot {slot} out of range (len {})",
            prog.param_types.len()
        )));
    }
    Ok(())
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

fn check_reg(r: RegId, num_regs: u16) -> Result<()> {
    if r.0 >= num_regs {
        return Err(SagaxError::BytecodeVerify(format!(
            "register {} out of bounds ({num_regs})",
            r.0
        )));
    }
    Ok(())
}

fn verify_expr(expr: &ExprCode, schema: &[DataType], params: &[DataType]) -> Result<()> {
    if expr.num_regs == 0 || expr.reg_types.len() != expr.num_regs as usize {
        return Err(SagaxError::BytecodeVerify(
            "reg_types len does not match num_regs".to_owned(),
        ));
    }
    check_reg(expr.result_reg, expr.num_regs)?;
    for inst in &expr.insts {
        match inst {
            RegInst::LoadCol { dst, col } => {
                check_reg(*dst, expr.num_regs)?;
                if (*col as usize) >= schema.len() {
                    return Err(SagaxError::BytecodeVerify(format!(
                        "LoadCol col {col} out of range {}",
                        schema.len()
                    )));
                }
            }
            RegInst::LoadParam { dst, param } => {
                check_reg(*dst, expr.num_regs)?;
                if (*param as usize) >= params.len() {
                    return Err(SagaxError::BytecodeVerify(
                        "LoadParam out of range".to_owned(),
                    ));
                }
            }
            RegInst::LoadNull { dst, .. } => check_reg(*dst, expr.num_regs)?,
            RegInst::FusedColCmpParam {
                dst, col, param, ..
            } => {
                check_reg(*dst, expr.num_regs)?;
                if (*col as usize) >= schema.len() || (*param as usize) >= params.len() {
                    return Err(SagaxError::BytecodeVerify(
                        "FusedColCmpParam col/param out of range".to_owned(),
                    ));
                }
            }
            RegInst::FusedColCmpCol {
                dst,
                left_col,
                right_col,
                ..
            } => {
                check_reg(*dst, expr.num_regs)?;
                if (*left_col as usize) >= schema.len() || (*right_col as usize) >= schema.len() {
                    return Err(SagaxError::BytecodeVerify(
                        "FusedColCmpCol col out of range".to_owned(),
                    ));
                }
            }
            RegInst::Binary {
                dst, left, right, ..
            }
            | RegInst::Distance {
                dst, left, right, ..
            } => {
                check_reg(*dst, expr.num_regs)?;
                check_reg(*left, expr.num_regs)?;
                check_reg(*right, expr.num_regs)?;
            }
            RegInst::Unary { dst, src, .. }
            | RegInst::Cast { dst, src, .. }
            | RegInst::JsonPath { dst, src, .. } => {
                check_reg(*dst, expr.num_regs)?;
                check_reg(*src, expr.num_regs)?;
            }
            RegInst::CallDialect { dst, args, .. } => {
                check_reg(*dst, expr.num_regs)?;
                for a in args {
                    check_reg(*a, expr.num_regs)?;
                }
            }
            RegInst::InList {
                dst,
                src,
                list_param,
            } => {
                check_reg(*dst, expr.num_regs)?;
                check_reg(*src, expr.num_regs)?;
                if (*list_param as usize) >= params.len() {
                    return Err(SagaxError::BytecodeVerify(
                        "InList param out of range".to_owned(),
                    ));
                }
            }
            RegInst::Like {
                dst,
                src,
                pattern_param,
                ..
            } => {
                check_reg(*dst, expr.num_regs)?;
                check_reg(*src, expr.num_regs)?;
                if (*pattern_param as usize) >= params.len() {
                    return Err(SagaxError::BytecodeVerify(
                        "Like param out of range".to_owned(),
                    ));
                }
            }
            RegInst::Case {
                dst,
                arms,
                else_expr,
                ..
            } => {
                check_reg(*dst, expr.num_regs)?;
                for (w, t) in arms {
                    verify_expr(w, schema, params)?;
                    verify_expr(t, schema, params)?;
                }
                verify_expr(else_expr, schema, params)?;
            }
            RegInst::LogicLazy {
                dst, left, right, ..
            } => {
                check_reg(*dst, expr.num_regs)?;
                check_reg(*left, expr.num_regs)?;
                verify_expr(right, schema, params)?;
            }
            RegInst::JsonContainedIn {
                dst,
                src,
                container_param,
            } => {
                check_reg(*dst, expr.num_regs)?;
                check_reg(*src, expr.num_regs)?;
                if (*container_param as usize) >= params.len() {
                    return Err(SagaxError::BytecodeVerify(
                        "JsonContainedIn param out of range".to_owned(),
                    ));
                }
            }
            RegInst::ListAgg { dst, src, .. } => {
                check_reg(*dst, expr.num_regs)?;
                check_reg(*src, expr.num_regs)?;
            }
            RegInst::JsonHasKey {
                dst,
                src,
                key_param,
            } => {
                check_reg(*dst, expr.num_regs)?;
                check_reg(*src, expr.num_regs)?;
                if (*key_param as usize) >= params.len() {
                    return Err(SagaxError::BytecodeVerify(
                        "JsonHasKey param out of range".to_owned(),
                    ));
                }
            }
            RegInst::JsonContains {
                dst,
                src,
                needle_param,
            } => {
                check_reg(*dst, expr.num_regs)?;
                check_reg(*src, expr.num_regs)?;
                if (*needle_param as usize) >= params.len() {
                    return Err(SagaxError::BytecodeVerify(
                        "JsonContains param out of range".to_owned(),
                    ));
                }
            }
            RegInst::ListPred {
                dst,
                kind,
                src,
                item_expr,
            } => {
                check_reg(*dst, expr.num_regs)?;
                check_reg(*src, expr.num_regs)?;
                if *kind > 2 {
                    return Err(SagaxError::BytecodeVerify(
                        "invalid ListPred kind".to_owned(),
                    ));
                }
                let src_ty = &expr.reg_types[src.0 as usize];
                let elem_ty = match src_ty {
                    DataType::List(inner) => (**inner).clone(),
                    _ => DataType::Null,
                };
                verify_expr(item_expr, &[elem_ty], params)?;
            }
            RegInst::TupleCmp {
                dst, left, right, ..
            } => {
                check_reg(*dst, expr.num_regs)?;
                if left.len() != right.len() || left.is_empty() {
                    return Err(SagaxError::BytecodeVerify(
                        "TupleCmp length mismatch".to_owned(),
                    ));
                }
                for l in left {
                    check_reg(*l, expr.num_regs)?;
                }
                for r in right {
                    check_reg(*r, expr.num_regs)?;
                }
            }
            RegInst::TimeBucket {
                dst,
                src,
                width_param,
                ..
            } => {
                check_reg(*dst, expr.num_regs)?;
                check_reg(*src, expr.num_regs)?;
                if (*width_param as usize) >= params.len() {
                    return Err(SagaxError::BytecodeVerify(
                        "TimeBucket param out of range".to_owned(),
                    ));
                }
            }
        }
    }
    Ok(())
}
