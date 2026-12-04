//! Register expression verification (def-before-use, operand/result types, and params).

use sagax_core::{AggregateKind, DataType, Result, SagaxError};
use sagax_plan::{BinaryOp, UnaryOp};

use crate::bytecode::{BytecodeProgram, ExprCode, RegId, RegInst};

pub(super) fn check_param_in_slice(slot: u16, params: &[DataType]) -> Result<&DataType> {
    params.get(slot as usize).ok_or_else(|| {
        SagaxError::BytecodeVerify(format!(
            "param slot {slot} out of range (len {})",
            params.len()
        ))
    })
}

pub(super) fn check_param_type(
    slot: u16,
    expected: &DataType,
    prog: &BytecodeProgram,
    ctx: &str,
) -> Result<()> {
    let actual = check_param_in_slice(slot, &prog.param_types)?;
    if actual != expected {
        return Err(SagaxError::BytecodeVerify(format!(
            "{ctx} param {slot} must be {expected:?}, got {actual:?}"
        )));
    }
    Ok(())
}

pub(super) fn ensure_bool_or_null(ty: &DataType, ctx: &str) -> Result<()> {
    if !matches!(ty, DataType::Bool | DataType::Null) {
        return Err(SagaxError::BytecodeVerify(format!(
            "{ctx} must evaluate to Bool or Null, got {ty:?}"
        )));
    }
    Ok(())
}

fn check_reg(r: RegId, num_regs: u16) -> Result<usize> {
    if r.0 >= num_regs {
        return Err(SagaxError::BytecodeVerify(format!(
            "register {} out of bounds ({num_regs})",
            r.0
        )));
    }
    Ok(r.0 as usize)
}

fn use_reg<'a>(
    r: RegId,
    defined: &[bool],
    reg_types: &'a [DataType],
    num_regs: u16,
) -> Result<&'a DataType> {
    let idx = check_reg(r, num_regs)?;
    if !defined.get(idx).copied().unwrap_or(false) {
        return Err(SagaxError::BytecodeVerify(format!(
            "register {} read before definition",
            r.0
        )));
    }
    reg_types
        .get(idx)
        .ok_or_else(|| SagaxError::BytecodeVerify("missing register type".to_owned()))
}

fn def_reg(
    dst: RegId,
    expected_ty: Option<&DataType>,
    defined: &mut [bool],
    reg_types: &[DataType],
    num_regs: u16,
) -> Result<()> {
    let idx = check_reg(dst, num_regs)?;
    if let Some(exp) = expected_ty
        && let Some(actual) = reg_types.get(idx)
        && actual != exp
    {
        return Err(SagaxError::BytecodeVerify(format!(
            "register {} type mismatch: expected {exp:?}, declared {actual:?}",
            dst.0
        )));
    }
    if let Some(slot) = defined.get_mut(idx) {
        // The interpreter takes the destination out of its pool while it reads the sources.
        if *slot {
            return Err(SagaxError::BytecodeVerify(format!(
                "register {} defined twice",
                dst.0
            )));
        }
        *slot = true;
    }
    Ok(())
}

pub(super) fn verify_expr(expr: &ExprCode, schema: &[DataType], params: &[DataType]) -> Result<()> {
    if expr.num_regs == 0 || expr.reg_types.len() != expr.num_regs as usize {
        return Err(SagaxError::BytecodeVerify(
            "reg_types len does not match num_regs".to_owned(),
        ));
    }
    let res_idx = check_reg(expr.result_reg, expr.num_regs)?;
    if expr.reg_types[res_idx] != expr.result_type {
        return Err(SagaxError::BytecodeVerify(format!(
            "result_reg type {:?} disagrees with declared result_type {:?}",
            expr.reg_types[res_idx], expr.result_type
        )));
    }

    let mut defined = vec![false; expr.num_regs as usize];
    let n = expr.num_regs;
    let rtypes = &expr.reg_types;

    for inst in &expr.insts {
        match inst {
            RegInst::LoadCol { dst, col } => {
                let col_ty = schema.get(*col as usize).ok_or_else(|| {
                    SagaxError::BytecodeVerify(format!(
                        "LoadCol col {col} out of range {}",
                        schema.len()
                    ))
                })?;
                def_reg(*dst, Some(col_ty), &mut defined, rtypes, n)?;
            }
            RegInst::LoadParam { dst, param } => {
                let p_ty = check_param_in_slice(*param, params)?;
                def_reg(*dst, Some(p_ty), &mut defined, rtypes, n)?;
            }
            RegInst::LoadNull { dst, ty } => {
                def_reg(*dst, Some(ty), &mut defined, rtypes, n)?;
            }
            RegInst::FusedColCmpParam {
                dst, col, param, ..
            } => {
                let cty = schema.get(*col as usize).ok_or_else(|| {
                    SagaxError::BytecodeVerify("FusedColCmpParam col out of range".to_owned())
                })?;
                let pty = check_param_in_slice(*param, params)?;
                if cty != pty && !matches!(cty, DataType::Null) && !matches!(pty, DataType::Null) {
                    return Err(SagaxError::BytecodeVerify(format!(
                        "FusedColCmpParam type mismatch: col {cty:?}, param {pty:?}"
                    )));
                }
                def_reg(*dst, Some(&DataType::Bool), &mut defined, rtypes, n)?;
            }
            RegInst::FusedColCmpCol {
                dst,
                left_col,
                right_col,
                ..
            } => {
                let lt = schema.get(*left_col as usize).ok_or_else(|| {
                    SagaxError::BytecodeVerify("FusedColCmpCol left_col out of range".to_owned())
                })?;
                let rt = schema.get(*right_col as usize).ok_or_else(|| {
                    SagaxError::BytecodeVerify("FusedColCmpCol right_col out of range".to_owned())
                })?;
                if lt != rt && !matches!(lt, DataType::Null) && !matches!(rt, DataType::Null) {
                    return Err(SagaxError::BytecodeVerify(format!(
                        "FusedColCmpCol type mismatch: left {lt:?}, right {rt:?}"
                    )));
                }
                def_reg(*dst, Some(&DataType::Bool), &mut defined, rtypes, n)?;
            }
            RegInst::Binary {
                dst,
                op,
                left,
                right,
            } => {
                let lt = use_reg(*left, &defined, rtypes, n)?;
                let rt = use_reg(*right, &defined, rtypes, n)?;
                let expected = match op {
                    BinaryOp::And | BinaryOp::Or => {
                        ensure_bool_or_null(lt, "Binary logic left")?;
                        ensure_bool_or_null(rt, "Binary logic right")?;
                        DataType::Bool
                    }
                    BinaryOp::Eq
                    | BinaryOp::Ne
                    | BinaryOp::StrictEq
                    | BinaryOp::StrictNe
                    | BinaryOp::Lt
                    | BinaryOp::Le
                    | BinaryOp::Gt
                    | BinaryOp::Ge => DataType::Bool,
                    BinaryOp::Add
                    | BinaryOp::Sub
                    | BinaryOp::Mul
                    | BinaryOp::Div
                    | BinaryOp::Rem => {
                        if *lt == DataType::Null {
                            rt.clone()
                        } else if *rt == DataType::Null {
                            lt.clone()
                        } else if *lt == DataType::Float64 || *rt == DataType::Float64 {
                            DataType::Float64
                        } else {
                            DataType::Int64
                        }
                    }
                };
                def_reg(*dst, Some(&expected), &mut defined, rtypes, n)?;
            }
            RegInst::Unary { dst, op, src } => {
                let st = use_reg(*src, &defined, rtypes, n)?;
                let expected = match op {
                    UnaryOp::IsNull | UnaryOp::IsNotNull => DataType::Bool,
                    UnaryOp::Not => {
                        ensure_bool_or_null(st, "Unary::Not operand")?;
                        DataType::Bool
                    }
                    UnaryOp::Neg => {
                        if !matches!(st, DataType::Int64 | DataType::Float64 | DataType::Null) {
                            return Err(SagaxError::BytecodeVerify(format!(
                                "Unary::Neg on unsupported type {st:?}"
                            )));
                        }
                        st.clone()
                    }
                };
                def_reg(*dst, Some(&expected), &mut defined, rtypes, n)?;
            }
            RegInst::CallDialect {
                dst,
                args,
                ret_type,
                ..
            } => {
                for a in args {
                    use_reg(*a, &defined, rtypes, n)?;
                }
                def_reg(*dst, Some(ret_type), &mut defined, rtypes, n)?;
            }
            RegInst::InList {
                dst,
                src,
                list_param,
            } => {
                use_reg(*src, &defined, rtypes, n)?;
                let pty = check_param_in_slice(*list_param, params)?;
                if !matches!(pty, DataType::List(_) | DataType::Null) {
                    return Err(SagaxError::BytecodeVerify(format!(
                        "InList param {list_param} must be List or Null, got {pty:?}"
                    )));
                }
                def_reg(*dst, Some(&DataType::Bool), &mut defined, rtypes, n)?;
            }
            RegInst::Like {
                dst,
                src,
                pattern_param,
                ..
            } => {
                let st = use_reg(*src, &defined, rtypes, n)?;
                if !matches!(st, DataType::String | DataType::Null) {
                    return Err(SagaxError::BytecodeVerify(format!(
                        "Like haystack must be String or Null, got {st:?}"
                    )));
                }
                let pty = check_param_in_slice(*pattern_param, params)?;
                if !matches!(pty, DataType::String | DataType::Null) {
                    return Err(SagaxError::BytecodeVerify(format!(
                        "Like pattern param must be String or Null, got {pty:?}"
                    )));
                }
                def_reg(*dst, Some(&DataType::Bool), &mut defined, rtypes, n)?;
            }
            RegInst::Case {
                dst,
                arms,
                else_expr,
                ret_type,
            } => {
                for (w, t) in arms {
                    verify_expr(w, schema, params)?;
                    ensure_bool_or_null(&w.result_type, "Case WHEN condition")?;
                    verify_expr(t, schema, params)?;
                }
                verify_expr(else_expr, schema, params)?;
                def_reg(*dst, Some(ret_type), &mut defined, rtypes, n)?;
            }
            RegInst::LogicLazy {
                dst, left, right, ..
            } => {
                let lt = use_reg(*left, &defined, rtypes, n)?;
                ensure_bool_or_null(lt, "LogicLazy left")?;
                verify_expr(right, schema, params)?;
                ensure_bool_or_null(&right.result_type, "LogicLazy right")?;
                def_reg(*dst, Some(&DataType::Bool), &mut defined, rtypes, n)?;
            }
            RegInst::JsonContainedIn {
                dst,
                src,
                container_param,
            } => {
                use_reg(*src, &defined, rtypes, n)?;
                check_param_in_slice(*container_param, params)?;
                def_reg(*dst, Some(&DataType::Bool), &mut defined, rtypes, n)?;
            }
            RegInst::ListAgg {
                dst,
                src,
                kind,
                inner_col,
            } => {
                let st = use_reg(*src, &defined, rtypes, n)?;
                if !matches!(st, DataType::List(_) | DataType::Null) {
                    return Err(SagaxError::BytecodeVerify(format!(
                        "ListAgg operand must be List or Null, got {st:?}"
                    )));
                }
                let elem_ty = match st {
                    DataType::List(inner) => match inner_col {
                        Some(col) => match inner.as_ref() {
                            DataType::Tuple(fields) => {
                                fields.get(*col as usize).cloned().unwrap_or(DataType::Null)
                            }
                            _ => DataType::Null,
                        },
                        None => (**inner).clone(),
                    },
                    _ => DataType::Null,
                };
                let expected = match kind {
                    AggregateKind::Count | AggregateKind::CountDistinct => DataType::Int64,
                    AggregateKind::Avg => DataType::Float64,
                    AggregateKind::Sum | AggregateKind::Min | AggregateKind::Max => elem_ty,
                };
                def_reg(*dst, Some(&expected), &mut defined, rtypes, n)?;
            }
            RegInst::Cast { dst, src, target } => {
                use_reg(*src, &defined, rtypes, n)?;
                def_reg(*dst, Some(target), &mut defined, rtypes, n)?;
            }
            RegInst::JsonPath { dst, src, .. } => {
                use_reg(*src, &defined, rtypes, n)?;
                def_reg(*dst, Some(&DataType::Json), &mut defined, rtypes, n)?;
            }
            RegInst::JsonHasKey {
                dst,
                src,
                key_param,
            } => {
                use_reg(*src, &defined, rtypes, n)?;
                let pty = check_param_in_slice(*key_param, params)?;
                if !matches!(pty, DataType::String | DataType::Null) {
                    return Err(SagaxError::BytecodeVerify(format!(
                        "JsonHasKey param must be String or Null, got {pty:?}"
                    )));
                }
                def_reg(*dst, Some(&DataType::Bool), &mut defined, rtypes, n)?;
            }
            RegInst::JsonContains {
                dst,
                src,
                needle_param,
            } => {
                use_reg(*src, &defined, rtypes, n)?;
                check_param_in_slice(*needle_param, params)?;
                def_reg(*dst, Some(&DataType::Bool), &mut defined, rtypes, n)?;
            }
            RegInst::ListPred {
                dst,
                kind,
                src,
                item_expr,
            } => {
                let src_ty = use_reg(*src, &defined, rtypes, n)?;
                if *kind > 2 {
                    return Err(SagaxError::BytecodeVerify(
                        "invalid ListPred kind".to_owned(),
                    ));
                }
                let elem_ty = match src_ty {
                    DataType::List(inner) => (**inner).clone(),
                    DataType::Null => DataType::Null,
                    other => {
                        return Err(SagaxError::BytecodeVerify(format!(
                            "ListPred operand must be List or Null, got {other:?}"
                        )));
                    }
                };
                verify_expr(item_expr, &[elem_ty], params)?;
                ensure_bool_or_null(&item_expr.result_type, "ListPred item_expr")?;
                def_reg(*dst, Some(&DataType::Bool), &mut defined, rtypes, n)?;
            }
            RegInst::Distance {
                dst, left, right, ..
            } => {
                use_reg(*left, &defined, rtypes, n)?;
                use_reg(*right, &defined, rtypes, n)?;
                def_reg(*dst, Some(&DataType::Float64), &mut defined, rtypes, n)?;
            }
            RegInst::TupleCmp {
                dst, left, right, ..
            } => {
                if left.len() != right.len() || left.is_empty() {
                    return Err(SagaxError::BytecodeVerify(
                        "TupleCmp length mismatch".to_owned(),
                    ));
                }
                for l in left {
                    use_reg(*l, &defined, rtypes, n)?;
                }
                for r in right {
                    use_reg(*r, &defined, rtypes, n)?;
                }
                def_reg(*dst, Some(&DataType::Bool), &mut defined, rtypes, n)?;
            }
            RegInst::TimeBucket {
                dst,
                src,
                width_param,
                ..
            } => {
                let st = use_reg(*src, &defined, rtypes, n)?;
                if !matches!(st, DataType::Timestamp | DataType::Int64 | DataType::Null) {
                    return Err(SagaxError::BytecodeVerify(format!(
                        "TimeBucket source must be Timestamp/Int64/Null, got {st:?}"
                    )));
                }
                let pty = check_param_in_slice(*width_param, params)?;
                if !matches!(pty, DataType::Int64 | DataType::Null) {
                    return Err(SagaxError::BytecodeVerify(format!(
                        "TimeBucket width_param must be Int64 or Null, got {pty:?}"
                    )));
                }
                def_reg(*dst, Some(&DataType::Timestamp), &mut defined, rtypes, n)?;
            }
        }
    }

    if !defined[res_idx] {
        return Err(SagaxError::BytecodeVerify(format!(
            "result register {} never defined in expression",
            expr.result_reg.0
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use sagax_core::CostClass;

    fn expr(insts: Vec<RegInst>, num_regs: u16, result: u16) -> ExprCode {
        ExprCode {
            num_regs,
            reg_types: vec![DataType::Int64; num_regs as usize],
            insts,
            result_reg: RegId(result),
            result_type: DataType::Int64,
            cost: CostClass::Cheap,
            fallible: false,
        }
    }

    #[test]
    fn single_assignment_registers_verify() {
        let e = expr(
            vec![
                RegInst::LoadCol {
                    dst: RegId(0),
                    col: 0,
                },
                RegInst::LoadCol {
                    dst: RegId(1),
                    col: 0,
                },
            ],
            2,
            1,
        );
        assert!(verify_expr(&e, &[DataType::Int64], &[]).is_ok());
    }

    #[test]
    fn register_defined_twice_is_rejected() {
        let e = expr(
            vec![
                RegInst::LoadCol {
                    dst: RegId(0),
                    col: 0,
                },
                RegInst::LoadCol {
                    dst: RegId(0),
                    col: 0,
                },
            ],
            1,
            0,
        );
        let err = verify_expr(&e, &[DataType::Int64], &[]).unwrap_err();
        assert!(
            matches!(&err, SagaxError::BytecodeVerify(m) if m.contains("defined twice")),
            "{err:?}"
        );
    }
}
