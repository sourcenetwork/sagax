//! Expression bytecode compiler and scan-predicate staging pass.

use sagax_core::{CostClass, DataType, Dialect, Result, SagaxError};
use sagax_plan::{BinaryOp, Expr, ListPredKind};

use super::OpenPipeline;
use crate::bytecode::{ExprCode, PipelineSource, RegId, RegInst, StageOp};

/// Partition `Scan` projection into predicate columns (decoded first) and remaining output
/// columns (decoded only for rows surviving the leading `Filter` stage).
pub(super) fn stage_scan_predicates(open: &mut OpenPipeline) {
    let PipelineSource::Scan {
        schema,
        pred_cols,
        out_cols,
        ..
    } = &mut open.source
    else {
        return;
    };
    let Some(StageOp::Filter { predicates, .. }) = open.stages.first() else {
        return;
    };
    let mut used = vec![false; schema.len()];
    for pred in predicates {
        collect_expr_cols(pred, &mut used);
    }
    pred_cols.clear();
    out_cols.clear();
    for (idx, is_pred) in used.into_iter().enumerate() {
        if is_pred {
            pred_cols.push(idx as u16);
        } else {
            out_cols.push(idx as u16);
        }
    }
}

fn collect_expr_cols(expr: &ExprCode, used: &mut [bool]) {
    for inst in &expr.insts {
        match inst {
            RegInst::LoadCol { col, .. } | RegInst::FusedColCmpParam { col, .. } => {
                if let Some(slot) = used.get_mut(*col as usize) {
                    *slot = true;
                }
            }
            RegInst::FusedColCmpCol {
                left_col,
                right_col,
                ..
            } => {
                if let Some(s) = used.get_mut(*left_col as usize) {
                    *s = true;
                }
                if let Some(s) = used.get_mut(*right_col as usize) {
                    *s = true;
                }
            }
            _ => {}
        }
    }
}

struct ExprCompiler<'a> {
    schema: &'a [DataType],
    params: &'a [DataType],
    dialect: &'a dyn Dialect,
    reg_types: Vec<DataType>,
    insts: Vec<RegInst>,
    cost: CostClass,
    fallible: bool,
}

impl<'a> ExprCompiler<'a> {
    fn alloc_reg(&mut self, ty: DataType) -> RegId {
        let id = RegId(self.reg_types.len() as u16);
        self.reg_types.push(ty);
        id
    }

    fn bump_cost(&mut self, c: CostClass) {
        if c > self.cost {
            self.cost = c;
        }
    }

    fn compile(&mut self, expr: &Expr) -> Result<(RegId, DataType)> {
        match expr {
            Expr::Column(c) => {
                let ty = self
                    .schema
                    .get(*c as usize)
                    .cloned()
                    .ok_or_else(|| SagaxError::TypeCheck("column out of range".to_owned()))?;
                let dst = self.alloc_reg(ty.clone());
                self.insts.push(RegInst::LoadCol { dst, col: *c });
                Ok((dst, ty))
            }
            Expr::Param(p) => {
                let ty = self
                    .params
                    .get(*p as usize)
                    .cloned()
                    .ok_or_else(|| SagaxError::TypeCheck("param out of range".to_owned()))?;
                let dst = self.alloc_reg(ty.clone());
                self.insts.push(RegInst::LoadParam { dst, param: *p });
                Ok((dst, ty))
            }
            Expr::Null(ty) => {
                let dst = self.alloc_reg(ty.clone());
                self.insts.push(RegInst::LoadNull {
                    dst,
                    ty: ty.clone(),
                });
                Ok((dst, ty.clone()))
            }
            Expr::Binary { op, left, right } => {
                // Fused primitive lowering: Col <cmp> Param, Param <cmp> Col, Col <cmp> Col.
                if is_cmp_op(*op) {
                    if let (Expr::Column(c), Expr::Param(p)) = (left.as_ref(), right.as_ref()) {
                        let cty = &self.schema[*c as usize];
                        let pty = &self.params[*p as usize];
                        if cty == pty
                            && matches!(
                                cty,
                                DataType::Int64 | DataType::Float64 | DataType::Timestamp
                            )
                        {
                            let dst = self.alloc_reg(DataType::Bool);
                            self.insts.push(RegInst::FusedColCmpParam {
                                dst,
                                col: *c,
                                op: *op,
                                param: *p,
                            });
                            return Ok((dst, DataType::Bool));
                        }
                    }
                    if let (Expr::Param(p), Expr::Column(c)) = (left.as_ref(), right.as_ref()) {
                        let cty = &self.schema[*c as usize];
                        let pty = &self.params[*p as usize];
                        if cty == pty
                            && matches!(
                                cty,
                                DataType::Int64 | DataType::Float64 | DataType::Timestamp
                            )
                        {
                            let dst = self.alloc_reg(DataType::Bool);
                            self.insts.push(RegInst::FusedColCmpParam {
                                dst,
                                col: *c,
                                op: flip_cmp_op(*op),
                                param: *p,
                            });
                            return Ok((dst, DataType::Bool));
                        }
                    }
                    if let (Expr::Column(lc), Expr::Column(rc)) = (left.as_ref(), right.as_ref())
                        && self.schema[*lc as usize] == self.schema[*rc as usize]
                    {
                        let dst = self.alloc_reg(DataType::Bool);
                        self.insts.push(RegInst::FusedColCmpCol {
                            dst,
                            left_col: *lc,
                            op: *op,
                            right_col: *rc,
                        });
                        return Ok((dst, DataType::Bool));
                    }
                }
                let (lr, lt) = self.compile(left)?;
                let (rr, rt) = self.compile(right)?;
                let ret_ty = match op {
                    BinaryOp::And
                    | BinaryOp::Or
                    | BinaryOp::Eq
                    | BinaryOp::Ne
                    | BinaryOp::StrictEq
                    | BinaryOp::Lt
                    | BinaryOp::Le
                    | BinaryOp::Gt
                    | BinaryOp::Ge => {
                        if matches!(lt, DataType::String | DataType::Bytes | DataType::Json) {
                            self.bump_cost(CostClass::Medium);
                        }
                        DataType::Bool
                    }
                    BinaryOp::Div | BinaryOp::Rem => {
                        if lt == DataType::Int64 && rt == DataType::Int64 {
                            self.fallible = true;
                        }
                        if lt == DataType::Float64 || rt == DataType::Float64 {
                            DataType::Float64
                        } else {
                            DataType::Int64
                        }
                    }
                    BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul => {
                        if lt == DataType::Int64 && rt == DataType::Int64 {
                            self.fallible = true;
                        }
                        if lt == DataType::Float64 || rt == DataType::Float64 {
                            DataType::Float64
                        } else {
                            DataType::Int64
                        }
                    }
                };
                let dst = self.alloc_reg(ret_ty.clone());
                self.insts.push(RegInst::Binary {
                    dst,
                    op: *op,
                    left: lr,
                    right: rr,
                });
                Ok((dst, ret_ty))
            }
            Expr::Unary { op, expr } => {
                let (sr, st) = self.compile(expr)?;
                let rt = match op {
                    sagax_plan::UnaryOp::Not
                    | sagax_plan::UnaryOp::IsNull
                    | sagax_plan::UnaryOp::IsNotNull => DataType::Bool,
                    sagax_plan::UnaryOp::Neg => {
                        if st == DataType::Int64 {
                            self.fallible = true;
                        }
                        st
                    }
                };
                let dst = self.alloc_reg(rt.clone());
                self.insts.push(RegInst::Unary {
                    dst,
                    op: *op,
                    src: sr,
                });
                Ok((dst, rt))
            }
            Expr::Call { func, args } => {
                let meta = self
                    .dialect
                    .function_meta(*func)
                    .ok_or_else(|| SagaxError::TypeCheck("unknown function".to_owned()))?;
                let mut arg_regs = Vec::with_capacity(args.len());
                for a in args {
                    let (r, _) = self.compile(a)?;
                    arg_regs.push(r);
                }
                self.bump_cost(meta.cost);
                if meta.fallible {
                    self.fallible = true;
                }
                let dst = self.alloc_reg(meta.return_type.clone());
                self.insts.push(RegInst::CallDialect {
                    dst,
                    func: *func,
                    args: arg_regs,
                    ret_type: meta.return_type.clone(),
                    fallible: meta.fallible,
                });
                Ok((dst, meta.return_type.clone()))
            }
            Expr::InList { expr, list_param } => {
                let (sr, _) = self.compile(expr)?;
                self.bump_cost(CostClass::Medium);
                let dst = self.alloc_reg(DataType::Bool);
                self.insts.push(RegInst::InList {
                    dst,
                    src: sr,
                    list_param: *list_param,
                });
                Ok((dst, DataType::Bool))
            }
            Expr::Like {
                expr,
                pattern_param,
                case_insensitive,
            } => {
                let (sr, _) = self.compile(expr)?;
                self.bump_cost(CostClass::Expensive);
                let dst = self.alloc_reg(DataType::Bool);
                self.insts.push(RegInst::Like {
                    dst,
                    src: sr,
                    pattern_param: *pattern_param,
                    case_insensitive: *case_insensitive,
                });
                Ok((dst, DataType::Bool))
            }
            Expr::Case {
                when_then,
                else_expr,
            } => {
                let (else_reg, mut out_ty) = self.compile(else_expr)?;
                let mut arms = Vec::with_capacity(when_then.len());
                for (w, t) in when_then {
                    let (wr, _) = self.compile(w)?;
                    let (tr, tt) = self.compile(t)?;
                    if out_ty == DataType::Null {
                        out_ty = tt;
                    }
                    arms.push((wr, tr));
                }
                let dst = self.alloc_reg(out_ty.clone());
                self.insts.push(RegInst::Case {
                    dst,
                    arms,
                    else_reg,
                    ret_type: out_ty.clone(),
                });
                Ok((dst, out_ty))
            }
            Expr::Cast { expr, target } => {
                let (sr, _) = self.compile(expr)?;
                self.fallible = true;
                let dst = self.alloc_reg(target.clone());
                self.insts.push(RegInst::Cast {
                    dst,
                    src: sr,
                    target: target.clone(),
                });
                Ok((dst, target.clone()))
            }
            Expr::JsonPath { expr, path } => {
                let (sr, _) = self.compile(expr)?;
                self.bump_cost(CostClass::Medium);
                let dst = self.alloc_reg(DataType::Json);
                self.insts.push(RegInst::JsonPath {
                    dst,
                    src: sr,
                    path: path.clone(),
                });
                Ok((dst, DataType::Json))
            }
            Expr::JsonHasKey { expr, key_param } => {
                let (sr, _) = self.compile(expr)?;
                self.bump_cost(CostClass::Medium);
                let dst = self.alloc_reg(DataType::Bool);
                self.insts.push(RegInst::JsonHasKey {
                    dst,
                    src: sr,
                    key_param: *key_param,
                });
                Ok((dst, DataType::Bool))
            }
            Expr::JsonContains { expr, needle_param } => {
                let (sr, _) = self.compile(expr)?;
                self.bump_cost(CostClass::Medium);
                let dst = self.alloc_reg(DataType::Bool);
                self.insts.push(RegInst::JsonContains {
                    dst,
                    src: sr,
                    needle_param: *needle_param,
                });
                Ok((dst, DataType::Bool))
            }
            Expr::ListPred {
                kind,
                list_expr,
                item_pred,
            } => {
                let (sr, lty) = self.compile(list_expr)?;
                let elem_ty = match lty {
                    DataType::List(inner) => *inner,
                    _ => DataType::Null,
                };
                let item_code = lower_expr(item_pred, &[elem_ty], self.params, self.dialect)?;
                self.bump_cost(CostClass::Expensive);
                if item_code.fallible {
                    self.fallible = true;
                }
                let kind_u8 = match kind {
                    ListPredKind::Any => 0,
                    ListPredKind::All => 1,
                    ListPredKind::None => 2,
                };
                let dst = self.alloc_reg(DataType::Bool);
                self.insts.push(RegInst::ListPred {
                    dst,
                    kind: kind_u8,
                    src: sr,
                    item_expr: Box::new(item_code),
                });
                Ok((dst, DataType::Bool))
            }
            Expr::Distance {
                metric,
                left,
                right,
            } => {
                let (lr, _) = self.compile(left)?;
                let (rr, _) = self.compile(right)?;
                self.bump_cost(CostClass::Expensive);
                let dst = self.alloc_reg(DataType::Float64);
                self.insts.push(RegInst::Distance {
                    dst,
                    metric: *metric,
                    left: lr,
                    right: rr,
                });
                Ok((dst, DataType::Float64))
            }
            Expr::TupleCmp { op, left, right } => {
                let mut lregs = Vec::with_capacity(left.len());
                for e in left {
                    lregs.push(self.compile(e)?.0);
                }
                let mut rregs = Vec::with_capacity(right.len());
                for e in right {
                    rregs.push(self.compile(e)?.0);
                }
                let dst = self.alloc_reg(DataType::Bool);
                self.insts.push(RegInst::TupleCmp {
                    dst,
                    op: *op,
                    left: lregs,
                    right: rregs,
                });
                Ok((dst, DataType::Bool))
            }
            Expr::TimeBucket {
                expr,
                unit,
                width_param,
            } => {
                let (sr, _) = self.compile(expr)?;
                self.fallible = true;
                let dst = self.alloc_reg(DataType::Timestamp);
                self.insts.push(RegInst::TimeBucket {
                    dst,
                    src: sr,
                    unit: *unit,
                    width_param: *width_param,
                });
                Ok((dst, DataType::Timestamp))
            }
        }
    }
}

pub(super) fn lower_expr(
    expr: &Expr,
    schema: &[DataType],
    params: &[DataType],
    dialect: &dyn Dialect,
) -> Result<ExprCode> {
    let mut comp = ExprCompiler {
        schema,
        params,
        dialect,
        reg_types: Vec::new(),
        insts: Vec::new(),
        cost: CostClass::Cheap,
        fallible: false,
    };
    let (result_reg, result_type) = comp.compile(expr)?;
    Ok(ExprCode {
        num_regs: comp.reg_types.len() as u16,
        reg_types: comp.reg_types,
        insts: comp.insts,
        result_reg,
        result_type,
        cost: comp.cost,
        fallible: comp.fallible,
    })
}

fn is_cmp_op(op: BinaryOp) -> bool {
    matches!(
        op,
        BinaryOp::Eq | BinaryOp::Ne | BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge
    )
}

fn flip_cmp_op(op: BinaryOp) -> BinaryOp {
    match op {
        BinaryOp::Lt => BinaryOp::Gt,
        BinaryOp::Le => BinaryOp::Ge,
        BinaryOp::Gt => BinaryOp::Lt,
        BinaryOp::Ge => BinaryOp::Le,
        other => other,
    }
}
