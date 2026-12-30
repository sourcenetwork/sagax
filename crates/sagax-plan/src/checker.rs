//! Static type checking of [`PlanSpec`] against [`Catalog`] and [`Dialect`].
//!
//! Runs when a plan is first seen (cache miss); cache hits confirm the same
//! plan bytes already passed type checking under the same catalog and dialect.

use sagax_core::{AggregateKind, Catalog, DataType, Dialect, Result, SagaxError};

use crate::ir::{BinaryOp, Expr, PlanNode, PlanSpec, UnaryOp};

/// Verified output schema produced by [`TypeChecker::check`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TypedPlanInfo {
    /// Output column types emitted by the root node.
    pub output_schema: Vec<DataType>,
    /// Verified parameter types.
    pub param_types: Vec<DataType>,
}

/// Static type checker validating plans before lowering or execution.
pub struct TypeChecker;

impl TypeChecker {
    /// Validate `plan` against `catalog` and `dialect`, returning its output schema.
    pub fn check(
        plan: &PlanSpec,
        catalog: &dyn Catalog,
        dialect: &dyn Dialect,
    ) -> Result<TypedPlanInfo> {
        let output_schema = check_node(&plan.root, &plan.param_types, catalog, dialect)?;
        Ok(TypedPlanInfo {
            output_schema,
            param_types: plan.param_types.clone(),
        })
    }
}

fn check_node(
    node: &PlanNode,
    params: &[DataType],
    catalog: &dyn Catalog,
    dialect: &dyn Dialect,
) -> Result<Vec<DataType>> {
    match node {
        PlanNode::Scan {
            collection,
            projection,
            include_meta,
            ..
        } => {
            let schema = catalog.collection(*collection).ok_or_else(|| {
                SagaxError::TypeCheck(format!("unknown collection {:?}", collection))
            })?;
            let mut out = Vec::with_capacity(projection.len() + if *include_meta { 3 } else { 0 });
            for fid in projection {
                let field = schema.field(*fid).ok_or_else(|| {
                    SagaxError::TypeCheck(format!(
                        "unknown field {:?} in collection {}",
                        fid, schema.name
                    ))
                })?;
                out.push(field.data_type.clone());
            }
            if *include_meta {
                out.push(DataType::Bytes);
                out.push(DataType::Bool);
                out.push(DataType::Int64);
            }
            Ok(out)
        }
        PlanNode::IndexScan {
            collection,
            index,
            key_fields,
            bound_params,
            ..
        } => {
            let col_schema = catalog.collection(*collection).ok_or_else(|| {
                SagaxError::TypeCheck(format!("unknown collection {:?}", collection))
            })?;
            let idx_schema = catalog
                .index(*index)
                .ok_or_else(|| SagaxError::TypeCheck(format!("unknown index {:?}", index)))?;
            if idx_schema.collection != *collection {
                return Err(SagaxError::TypeCheck(format!(
                    "index {:?} belongs to {:?}, not {:?}",
                    index, idx_schema.collection, collection
                )));
            }
            if let Some((lo, hi)) = bound_params {
                let lo_ty = param_type(params, *lo)?;
                let hi_ty = param_type(params, *hi)?;
                if !matches!(lo_ty, DataType::Bytes | DataType::Null)
                    || !matches!(hi_ty, DataType::Bytes | DataType::Null)
                {
                    return Err(SagaxError::TypeCheck(
                        "index bound parameters must be Bytes or Null".to_owned(),
                    ));
                }
            }
            let mut out = Vec::with_capacity(key_fields.len());
            for fid in key_fields {
                if !idx_schema.key_fields.contains(fid) {
                    return Err(SagaxError::TypeCheck(format!(
                        "field {:?} is not in index {}",
                        fid, idx_schema.name
                    )));
                }
                let field = col_schema.field(*fid).ok_or_else(|| {
                    SagaxError::TypeCheck(format!(
                        "unknown field {:?} in collection {}",
                        fid, col_schema.name
                    ))
                })?;
                out.push(field.data_type.clone());
            }
            Ok(out)
        }
        PlanNode::KeyLookup {
            collection,
            key_param,
            projection,
        } => {
            let col_schema = catalog.collection(*collection).ok_or_else(|| {
                SagaxError::TypeCheck(format!("unknown collection {:?}", collection))
            })?;
            let kty = param_type(params, *key_param)?;
            match kty {
                DataType::Bytes | DataType::String => {}
                DataType::List(inner) if matches!(&**inner, DataType::Bytes | DataType::String) => {
                }
                _ => {
                    return Err(SagaxError::TypeCheck(format!(
                        "KeyLookup parameter {} must be Bytes, String, or list thereof, got {:?}",
                        key_param, kty
                    )));
                }
            }
            let mut out = Vec::with_capacity(projection.len());
            for fid in projection {
                let field = col_schema.field(*fid).ok_or_else(|| {
                    SagaxError::TypeCheck(format!("unknown field {:?} in KeyLookup", fid))
                })?;
                out.push(field.data_type.clone());
            }
            Ok(out)
        }
        PlanNode::HostSource {
            schema, has_score, ..
        } => {
            if *has_score && !matches!(schema.last(), Some(DataType::Float64)) {
                return Err(SagaxError::TypeCheck(
                    "HostSource with has_score must end with Float64 column".to_owned(),
                ));
            }
            Ok(schema.clone())
        }
        PlanNode::KeptInput { schema } => Ok(schema.clone()),
        PlanNode::Filter { input, predicates } => {
            let in_schema = check_node(input, params, catalog, dialect)?;
            for pred in predicates {
                let ty = check_expr(pred, &in_schema, params, dialect)?;
                if !matches!(ty, DataType::Bool | DataType::Null) {
                    return Err(SagaxError::TypeCheck(format!(
                        "filter predicate must return Bool, got {ty:?}"
                    )));
                }
            }
            Ok(in_schema)
        }
        PlanNode::Project { input, exprs } => {
            let in_schema = check_node(input, params, catalog, dialect)?;
            let mut out = Vec::with_capacity(exprs.len());
            for e in exprs {
                out.push(check_expr(e, &in_schema, params, dialect)?);
            }
            Ok(out)
        }
        PlanNode::Limit {
            input,
            limit_param,
            offset_param,
        } => {
            let in_schema = check_node(input, params, catalog, dialect)?;
            expect_param_int(params, *limit_param, "limit")?;
            expect_param_int(params, *offset_param, "offset")?;
            Ok(in_schema)
        }
        PlanNode::Sort {
            input,
            keys,
            prefix_sorted_len,
        } => {
            let in_schema = check_node(input, params, catalog, dialect)?;
            if (*prefix_sorted_len as usize) > keys.len() {
                return Err(SagaxError::TypeCheck(
                    "prefix_sorted_len exceeds sort key count".to_owned(),
                ));
            }
            for k in keys {
                let _ = check_expr(&k.expr, &in_schema, params, dialect)?;
            }
            Ok(in_schema)
        }
        PlanNode::TopK {
            input,
            keys,
            limit_param,
            offset_param,
        } => {
            let in_schema = check_node(input, params, catalog, dialect)?;
            expect_param_int(params, *limit_param, "top-k limit")?;
            expect_param_int(params, *offset_param, "top-k offset")?;
            for k in keys {
                let _ = check_expr(&k.expr, &in_schema, params, dialect)?;
            }
            Ok(in_schema)
        }
        PlanNode::Aggregate {
            input,
            group_by,
            aggs,
            keep_group_members,
        } => {
            let in_schema = check_node(input, params, catalog, dialect)?;
            let mut out =
                Vec::with_capacity(group_by.len() + aggs.len() + usize::from(*keep_group_members));
            for g in group_by {
                out.push(check_expr(g, &in_schema, params, dialect)?);
            }
            for agg in aggs {
                if let Some(f) = &agg.filter {
                    let fty = check_expr(f, &in_schema, params, dialect)?;
                    if !matches!(fty, DataType::Bool | DataType::Null) {
                        return Err(SagaxError::TypeCheck(
                            "aggregate FILTER must return Bool".to_owned(),
                        ));
                    }
                }
                let ty = match (agg.kind, &agg.expr) {
                    (AggregateKind::Count, None) => DataType::Int64,
                    (AggregateKind::Count | AggregateKind::CountDistinct, Some(e)) => {
                        let _ = check_expr(e, &in_schema, params, dialect)?;
                        DataType::Int64
                    }
                    (AggregateKind::Sum, Some(e)) => {
                        let ety = check_expr(e, &in_schema, params, dialect)?;
                        if !ety.is_numeric() && ety != DataType::Null {
                            return Err(SagaxError::TypeCheck(format!(
                                "Sum requires numeric input, got {ety:?}"
                            )));
                        }
                        ety
                    }
                    (AggregateKind::Avg, Some(e)) => {
                        let ety = check_expr(e, &in_schema, params, dialect)?;
                        if !ety.is_numeric() && ety != DataType::Null {
                            return Err(SagaxError::TypeCheck(format!(
                                "Avg requires numeric input, got {ety:?}"
                            )));
                        }
                        DataType::Float64
                    }
                    (AggregateKind::Min | AggregateKind::Max, Some(e)) => {
                        check_expr(e, &in_schema, params, dialect)?
                    }
                    (kind, None) => {
                        return Err(SagaxError::TypeCheck(format!(
                            "aggregate {:?} requires an input expression",
                            kind
                        )));
                    }
                };
                out.push(ty);
            }
            if *keep_group_members {
                out.push(DataType::List(Box::new(DataType::Tuple(in_schema))));
            }
            Ok(out)
        }
        PlanNode::LookupJoin {
            left,
            right_collection,
            left_key_col,
            right_projection,
            kind,
        } => {
            let mut out = check_node(left, params, catalog, dialect)?;
            let key_ty = out.get(*left_key_col as usize).ok_or_else(|| {
                SagaxError::TypeCheck("LookupJoin left_key_col out of range".to_owned())
            })?;
            if !matches!(
                key_ty,
                DataType::Bytes
                    | DataType::String
                    | DataType::Int64
                    | DataType::Timestamp
                    | DataType::Null
            ) {
                return Err(SagaxError::TypeCheck(format!(
                    "LookupJoin left_key_col type {key_ty:?} is not a lookup key type"
                )));
            }
            let right_schema = catalog.collection(*right_collection).ok_or_else(|| {
                SagaxError::TypeCheck(format!("unknown collection {:?}", right_collection))
            })?;
            let mut right_tys = Vec::with_capacity(right_projection.len());
            for fid in right_projection {
                let field = right_schema.field(*fid).ok_or_else(|| {
                    SagaxError::TypeCheck(format!("unknown field {:?} in LookupJoin target", fid))
                })?;
                right_tys.push(field.data_type.clone());
            }
            match kind {
                crate::ir::JoinKind::Inner
                | crate::ir::JoinKind::Left
                | crate::ir::JoinKind::Right
                | crate::ir::JoinKind::Full => {
                    out.extend(right_tys);
                }
                crate::ir::JoinKind::Semi | crate::ir::JoinKind::Anti => {}
            }
            Ok(out)
        }
        PlanNode::HashJoin {
            left,
            right,
            left_keys,
            right_keys,
            on_filter,
            kind,
        } => {
            let l_schema = check_node(left, params, catalog, dialect)?;
            let r_schema = check_node(right, params, catalog, dialect)?;
            if left_keys.len() != right_keys.len() || left_keys.is_empty() {
                return Err(SagaxError::TypeCheck(
                    "HashJoin keys must be non-empty and equal length".to_owned(),
                ));
            }
            for (lk, rk) in left_keys.iter().zip(right_keys.iter()) {
                let lt = check_expr(lk, &l_schema, params, dialect)?;
                let rt = check_expr(rk, &r_schema, params, dialect)?;
                if !types_comparable(&lt, &rt) {
                    return Err(SagaxError::TypeCheck(format!(
                        "HashJoin key type mismatch: {lt:?} vs {rt:?}"
                    )));
                }
            }
            let mut combined = l_schema.clone();
            combined.extend(r_schema.iter().cloned());
            if let Some(on) = on_filter {
                let fty = check_expr(on, &combined, params, dialect)?;
                if !matches!(fty, DataType::Bool | DataType::Null) {
                    return Err(SagaxError::TypeCheck(
                        "HashJoin ON filter must return Bool".to_owned(),
                    ));
                }
            }
            match kind {
                crate::ir::JoinKind::Inner
                | crate::ir::JoinKind::Left
                | crate::ir::JoinKind::Right
                | crate::ir::JoinKind::Full => Ok(combined),
                crate::ir::JoinKind::Semi | crate::ir::JoinKind::Anti => Ok(l_schema),
            }
        }
        PlanNode::NestJoin {
            parent,
            child,
            parent_key,
            child_key,
            child_sort,
            child_limit_param,
            child_offset_param,
        } => {
            let mut p_schema = check_node(parent, params, catalog, dialect)?;
            let c_schema = check_node(child, params, catalog, dialect)?;
            let pk_ty = check_expr(parent_key, &p_schema, params, dialect)?;
            let ck_ty = check_expr(child_key, &c_schema, params, dialect)?;
            if !types_comparable(&pk_ty, &ck_ty) {
                return Err(SagaxError::TypeCheck(format!(
                    "NestJoin key mismatch: {pk_ty:?} vs {ck_ty:?}"
                )));
            }
            for sk in child_sort {
                let _ = check_expr(&sk.expr, &c_schema, params, dialect)?;
            }
            if let Some(lp) = child_limit_param {
                expect_param_int(params, *lp, "NestJoin child limit")?;
            }
            if let Some(op) = child_offset_param {
                expect_param_int(params, *op, "NestJoin child offset")?;
            }
            p_schema.push(DataType::List(Box::new(DataType::Tuple(c_schema))));
            Ok(p_schema)
        }
        PlanNode::Unnest {
            input,
            col_idx,
            mode,
        } => {
            let mut in_schema = check_node(input, params, catalog, dialect)?;
            let idx = *col_idx as usize;
            let col_ty = in_schema
                .get(idx)
                .ok_or_else(|| SagaxError::TypeCheck("Unnest col_idx out of range".to_owned()))?
                .clone();
            let elem_ty = match (mode, col_ty) {
                (crate::ir::UnnestMode::List, DataType::List(inner)) => *inner,
                (crate::ir::UnnestMode::JsonLeaves, DataType::Json) => DataType::Json,
                (crate::ir::UnnestMode::Tokens, DataType::String | DataType::Json) => {
                    DataType::String
                }
                (crate::ir::UnnestMode::Tokens, DataType::List(inner))
                    if *inner == DataType::String =>
                {
                    DataType::String
                }
                (_, other) => {
                    return Err(SagaxError::TypeCheck(format!(
                        "Unnest incompatible with column type {other:?}"
                    )));
                }
            };
            in_schema[idx] = elem_ty;
            Ok(in_schema)
        }
        PlanNode::Distinct { input, key_cols } => {
            let in_schema = check_node(input, params, catalog, dialect)?;
            for &c in key_cols {
                if (c as usize) >= in_schema.len() {
                    return Err(SagaxError::TypeCheck(
                        "Distinct key_col out of range".to_owned(),
                    ));
                }
            }
            Ok(in_schema)
        }
        PlanNode::SetOp { left, right, .. } => {
            let l_schema = check_node(left, params, catalog, dialect)?;
            let r_schema = check_node(right, params, catalog, dialect)?;
            if l_schema != r_schema {
                return Err(SagaxError::TypeCheck(format!(
                    "SetOp branch schemas do not match: {l_schema:?} vs {r_schema:?}"
                )));
            }
            Ok(l_schema)
        }
        PlanNode::RankFusion {
            left,
            right,
            id_col,
            score_col,
            k_param,
        } => {
            let l_schema = check_node(left, params, catalog, dialect)?;
            let r_schema = check_node(right, params, catalog, dialect)?;
            if l_schema != r_schema {
                return Err(SagaxError::TypeCheck(
                    "RankFusion branch schemas must match".to_owned(),
                ));
            }
            if (*id_col as usize) >= l_schema.len() || (*score_col as usize) >= l_schema.len() {
                return Err(SagaxError::TypeCheck(
                    "RankFusion column index out of range".to_owned(),
                ));
            }
            if l_schema[*score_col as usize] != DataType::Float64 {
                return Err(SagaxError::TypeCheck(
                    "RankFusion score_col must be Float64".to_owned(),
                ));
            }
            expect_param_int(params, *k_param, "RankFusion k")?;
            Ok(l_schema)
        }
        PlanNode::HostStep {
            input, output_cols, ..
        } => {
            let mut in_schema = check_node(input, params, catalog, dialect)?;
            in_schema.extend(output_cols.iter().cloned());
            Ok(in_schema)
        }
        PlanNode::AccessGate { input, id_col } => {
            let in_schema = check_node(input, params, catalog, dialect)?;
            match in_schema.get(*id_col as usize) {
                Some(DataType::Int64) => Ok(in_schema),
                Some(other) => Err(SagaxError::TypeCheck(format!(
                    "AccessGate id_col {} must be Int64, got {:?}",
                    id_col, other
                ))),
                None => Err(SagaxError::TypeCheck(format!(
                    "AccessGate id_col {} out of range (width {})",
                    id_col,
                    in_schema.len()
                ))),
            }
        }
        PlanNode::Sink { input, mode } => {
            let in_schema = check_node(input, params, catalog, dialect)?;
            if matches!(
                mode,
                crate::ir::SinkMode::DocIds | crate::ir::SinkMode::IndexKeys
            ) && in_schema.is_empty()
            {
                return Err(SagaxError::TypeCheck(format!(
                    "{mode:?} sink requires at least one column"
                )));
            }
            Ok(in_schema)
        }
    }
}

fn param_type(params: &[DataType], slot: u16) -> Result<&DataType> {
    params.get(slot as usize).ok_or_else(|| {
        SagaxError::TypeCheck(format!(
            "parameter slot {} out of bounds (len {})",
            slot,
            params.len()
        ))
    })
}

fn expect_param_int(params: &[DataType], slot: u16, label: &str) -> Result<()> {
    let ty = param_type(params, slot)?;
    if *ty != DataType::Int64 {
        return Err(SagaxError::TypeCheck(format!(
            "{label} parameter slot {slot} must be Int64, got {ty:?}"
        )));
    }
    Ok(())
}

fn types_comparable(a: &DataType, b: &DataType) -> bool {
    a == b || *a == DataType::Null || *b == DataType::Null || (a.is_numeric() && b.is_numeric())
}

fn check_expr(
    expr: &Expr,
    schema: &[DataType],
    params: &[DataType],
    dialect: &dyn Dialect,
) -> Result<DataType> {
    match expr {
        Expr::Column(idx) => schema.get(*idx as usize).cloned().ok_or_else(|| {
            SagaxError::TypeCheck(format!(
                "column index {} out of range (schema len {})",
                idx,
                schema.len()
            ))
        }),
        Expr::Param(slot) => Ok(param_type(params, *slot)?.clone()),
        Expr::Null(ty) => Ok(ty.clone()),
        Expr::Binary { op, left, right } => {
            let lt = check_expr(left, schema, params, dialect)?;
            let rt = check_expr(right, schema, params, dialect)?;
            match op {
                BinaryOp::And | BinaryOp::Or => {
                    if !matches!(lt, DataType::Bool | DataType::Null)
                        || !matches!(rt, DataType::Bool | DataType::Null)
                    {
                        return Err(SagaxError::TypeCheck(format!(
                            "logical {:?} requires Bool operands, got {lt:?} and {rt:?}",
                            op
                        )));
                    }
                    Ok(DataType::Bool)
                }
                BinaryOp::StrictEq | BinaryOp::StrictNe => {
                    if lt != rt && lt != DataType::Null && rt != DataType::Null {
                        return Err(SagaxError::TypeCheck(format!(
                            "strict equality requires matching types, got {lt:?} and {rt:?}"
                        )));
                    }
                    Ok(DataType::Bool)
                }
                BinaryOp::Eq
                | BinaryOp::Ne
                | BinaryOp::Lt
                | BinaryOp::Le
                | BinaryOp::Gt
                | BinaryOp::Ge => {
                    if !types_comparable(&lt, &rt) {
                        return Err(SagaxError::TypeCheck(format!(
                            "cannot compare {lt:?} with {rt:?}"
                        )));
                    }
                    Ok(DataType::Bool)
                }
                BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div | BinaryOp::Rem => {
                    if lt == DataType::Null {
                        if !rt.is_numeric() && rt != DataType::Null {
                            return Err(SagaxError::TypeCheck(format!(
                                "arithmetic {:?} requires numeric types, got Null and {rt:?}",
                                op
                            )));
                        }
                        return Ok(rt);
                    }
                    if rt == DataType::Null {
                        if !lt.is_numeric() {
                            return Err(SagaxError::TypeCheck(format!(
                                "arithmetic {:?} requires numeric types, got {lt:?} and Null",
                                op
                            )));
                        }
                        return Ok(lt);
                    }
                    if !lt.is_numeric() || !rt.is_numeric() {
                        return Err(SagaxError::TypeCheck(format!(
                            "arithmetic {:?} requires numeric types, got {lt:?} and {rt:?}",
                            op
                        )));
                    }
                    if lt == DataType::Float64 || rt == DataType::Float64 {
                        Ok(DataType::Float64)
                    } else {
                        Ok(DataType::Int64)
                    }
                }
            }
        }
        Expr::Unary { op, expr } => {
            let ty = check_expr(expr, schema, params, dialect)?;
            match op {
                UnaryOp::Not => {
                    if !matches!(ty, DataType::Bool | DataType::Null) {
                        return Err(SagaxError::TypeCheck(format!(
                            "logical NOT requires Bool, got {ty:?}"
                        )));
                    }
                    Ok(DataType::Bool)
                }
                UnaryOp::Neg => {
                    if !ty.is_numeric() && ty != DataType::Null {
                        return Err(SagaxError::TypeCheck(format!(
                            "numeric NEG requires numeric type, got {ty:?}"
                        )));
                    }
                    Ok(ty)
                }
                UnaryOp::IsNull | UnaryOp::IsNotNull => Ok(DataType::Bool),
            }
        }
        Expr::Call { func, args } => {
            let meta = dialect
                .function_meta(*func)
                .ok_or_else(|| SagaxError::TypeCheck(format!("unknown function {:?}", func)))?;
            if args.len() != meta.arg_types.len() {
                return Err(SagaxError::TypeCheck(format!(
                    "function {} expected {} args, got {}",
                    meta.name,
                    meta.arg_types.len(),
                    args.len()
                )));
            }
            for (arg, expected) in args.iter().zip(meta.arg_types.iter()) {
                let actual = check_expr(arg, schema, params, dialect)?;
                if actual != *expected && actual != DataType::Null {
                    return Err(SagaxError::TypeCheck(format!(
                        "function {} expected {expected:?}, got {actual:?}",
                        meta.name
                    )));
                }
            }
            Ok(meta.return_type.clone())
        }
        Expr::InList { expr, list_param } => {
            let ety = check_expr(expr, schema, params, dialect)?;
            let pty = param_type(params, *list_param)?;
            match pty {
                DataType::List(elem) if types_comparable(&ety, elem) => Ok(DataType::Bool),
                _ => Err(SagaxError::TypeCheck(format!(
                    "InList parameter {list_param} type {pty:?} incompatible with {ety:?}"
                ))),
            }
        }
        Expr::Like {
            expr,
            pattern_param,
            ..
        } => {
            let ety = check_expr(expr, schema, params, dialect)?;
            let pty = param_type(params, *pattern_param)?;
            if !matches!(ety, DataType::String | DataType::Null)
                || !matches!(pty, DataType::String | DataType::Null)
            {
                return Err(SagaxError::TypeCheck(
                    "Like requires String expression and String pattern".to_owned(),
                ));
            }
            Ok(DataType::Bool)
        }
        Expr::Case {
            when_then,
            else_expr,
        } => {
            let mut result_ty = check_expr(else_expr, schema, params, dialect)?;
            for (w, t) in when_then {
                let wty = check_expr(w, schema, params, dialect)?;
                if !matches!(wty, DataType::Bool | DataType::Null) {
                    return Err(SagaxError::TypeCheck(
                        "Case WHEN condition must be Bool".to_owned(),
                    ));
                }
                let tty = check_expr(t, schema, params, dialect)?;
                if result_ty == DataType::Null {
                    result_ty = tty;
                } else if tty != DataType::Null && tty != result_ty {
                    return Err(SagaxError::TypeCheck(format!(
                        "Case arm type mismatch: {tty:?} vs {result_ty:?}"
                    )));
                }
            }
            Ok(result_ty)
        }
        Expr::Cast { expr, target } => {
            let src = check_expr(expr, schema, params, dialect)?;
            if !is_cast_supported(&src, target) {
                return Err(SagaxError::TypeCheck(format!(
                    "unsupported cast from {src:?} to {target:?}"
                )));
            }
            Ok(target.clone())
        }
        Expr::JsonPath { expr, .. } => {
            let ety = check_expr(expr, schema, params, dialect)?;
            if !matches!(ety, DataType::Json | DataType::Null) {
                return Err(SagaxError::TypeCheck(
                    "JsonPath requires Json input".to_owned(),
                ));
            }
            Ok(DataType::Json)
        }
        Expr::JsonHasKey { expr, key_param } => {
            let ety = check_expr(expr, schema, params, dialect)?;
            let kty = param_type(params, *key_param)?;
            if !matches!(ety, DataType::Json | DataType::Null) || *kty != DataType::String {
                return Err(SagaxError::TypeCheck(
                    "JsonHasKey requires Json input and String parameter".to_owned(),
                ));
            }
            Ok(DataType::Bool)
        }
        Expr::JsonContains { expr, needle_param } => {
            let ety = check_expr(expr, schema, params, dialect)?;
            let nty = param_type(params, *needle_param)?;
            if !matches!(ety, DataType::Json | DataType::Null) || *nty != DataType::Json {
                return Err(SagaxError::TypeCheck(
                    "JsonContains requires Json input and Json needle parameter".to_owned(),
                ));
            }
            Ok(DataType::Bool)
        }
        Expr::ListPred {
            list_expr,
            item_pred,
            ..
        } => {
            let lty = check_expr(list_expr, schema, params, dialect)?;
            let elem_ty = match lty {
                DataType::List(inner) => *inner,
                DataType::Null => DataType::Null,
                other => {
                    return Err(SagaxError::TypeCheck(format!(
                        "ListPred requires List input, got {other:?}"
                    )));
                }
            };
            let item_schema = [elem_ty];
            let pty = check_expr(item_pred, &item_schema, params, dialect)?;
            if !matches!(pty, DataType::Bool | DataType::Null) {
                return Err(SagaxError::TypeCheck(
                    "ListPred item predicate must return Bool".to_owned(),
                ));
            }
            Ok(DataType::Bool)
        }
        Expr::Distance { left, right, .. } => {
            let lt = check_expr(left, schema, params, dialect)?;
            let rt = check_expr(right, schema, params, dialect)?;
            match (&lt, &rt) {
                (DataType::FixedVector(a), DataType::FixedVector(b)) if a == b && *a > 0 => {
                    Ok(DataType::Float64)
                }
                (DataType::Null, DataType::FixedVector(d))
                | (DataType::FixedVector(d), DataType::Null)
                    if *d > 0 =>
                {
                    Ok(DataType::Float64)
                }
                _ => Err(SagaxError::TypeCheck(format!(
                    "Distance requires matching non-zero FixedVector types, got {lt:?} and {rt:?}"
                ))),
            }
        }
        Expr::TupleCmp {
            op,
            left,
            right,
            orders,
        } => {
            if !matches!(
                op,
                BinaryOp::Eq
                    | BinaryOp::Ne
                    | BinaryOp::Lt
                    | BinaryOp::Le
                    | BinaryOp::Gt
                    | BinaryOp::Ge
            ) {
                return Err(SagaxError::TypeCheck(
                    "TupleCmp only supports comparison operators".to_owned(),
                ));
            }
            if left.len() != right.len() || left.is_empty() {
                return Err(SagaxError::TypeCheck(
                    "TupleCmp requires equal non-empty tuples".to_owned(),
                ));
            }
            if !orders.is_empty() && orders.len() != left.len() {
                return Err(SagaxError::TypeCheck(
                    "TupleCmp orders length must match tuple width".to_owned(),
                ));
            }
            for (l, r) in left.iter().zip(right.iter()) {
                let lt = check_expr(l, schema, params, dialect)?;
                let rt = check_expr(r, schema, params, dialect)?;
                if !types_comparable(&lt, &rt) {
                    return Err(SagaxError::TypeCheck(format!(
                        "TupleCmp element type mismatch: {lt:?} vs {rt:?}"
                    )));
                }
            }
            Ok(DataType::Bool)
        }
        Expr::TimeBucket {
            expr, width_param, ..
        } => {
            let ety = check_expr(expr, schema, params, dialect)?;
            expect_param_int(params, *width_param, "TimeBucket width")?;
            if !matches!(ety, DataType::Timestamp | DataType::Null) {
                return Err(SagaxError::TypeCheck(format!(
                    "TimeBucket requires Timestamp input, got {ety:?}"
                )));
            }
            Ok(DataType::Timestamp)
        }
        Expr::JsonContainedIn {
            expr,
            container_param,
        } => {
            let ety = check_expr(expr, schema, params, dialect)?;
            let cty = param_type(params, *container_param)?;
            if !matches!(ety, DataType::Json | DataType::Null) || *cty != DataType::Json {
                return Err(SagaxError::TypeCheck(
                    "JsonContainedIn requires Json input and Json container parameter".to_owned(),
                ));
            }
            Ok(DataType::Bool)
        }
        Expr::ListAgg {
            expr,
            kind,
            inner_col,
        } => {
            let lty = check_expr(expr, schema, params, dialect)?;
            let inner = match lty {
                DataType::List(inner) => *inner,
                DataType::Null => DataType::Null,
                other => {
                    return Err(SagaxError::TypeCheck(format!(
                        "ListAgg requires List input, got {other:?}"
                    )));
                }
            };
            let elem_ty = match inner_col {
                Some(col) => match &inner {
                    DataType::Tuple(fields) => fields
                        .get(*col as usize)
                        .ok_or_else(|| {
                            SagaxError::TypeCheck("ListAgg inner_col out of range".to_owned())
                        })?
                        .clone(),
                    DataType::Null => DataType::Null,
                    other => {
                        return Err(SagaxError::TypeCheck(format!(
                            "ListAgg with inner_col requires List(Tuple), got List({other:?})"
                        )));
                    }
                },
                None => inner,
            };
            match kind {
                AggregateKind::Count | AggregateKind::CountDistinct => Ok(DataType::Int64),
                AggregateKind::Sum => {
                    if !elem_ty.is_numeric() && elem_ty != DataType::Null {
                        return Err(SagaxError::TypeCheck(format!(
                            "ListAgg Sum requires numeric elements, got {elem_ty:?}"
                        )));
                    }
                    Ok(elem_ty)
                }
                AggregateKind::Avg => {
                    if !elem_ty.is_numeric() && elem_ty != DataType::Null {
                        return Err(SagaxError::TypeCheck(format!(
                            "ListAgg Avg requires numeric elements, got {elem_ty:?}"
                        )));
                    }
                    Ok(DataType::Float64)
                }
                AggregateKind::Min | AggregateKind::Max => Ok(elem_ty),
            }
        }
    }
}

fn is_cast_supported(src: &DataType, target: &DataType) -> bool {
    if src == target || *src == DataType::Null || *target == DataType::Null {
        return true;
    }
    matches!(
        (src, target),
        (
            DataType::Int64,
            DataType::Float64 | DataType::Timestamp | DataType::String
        ) | (DataType::Float64, DataType::Int64 | DataType::String)
            | (DataType::Timestamp, DataType::Int64)
            | (DataType::Bool, DataType::String)
            | (
                DataType::String,
                DataType::Int64 | DataType::Float64 | DataType::Bytes
            )
            | (DataType::Bytes, DataType::String)
    )
}
