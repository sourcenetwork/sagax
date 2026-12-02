//! Canonical single-pass plan encoding and decoding.
//!
//! Every `PlanSpec` has exactly one canonical byte string. No padding or
//! ambiguous tags exist, and decode(encode(plan)) == plan by construction.
//! `PlanBuilder` writes directly into a worker scratch buffer in one pass.

use sagax_core::{
    AggregateKind, CollectionId, DataType, FieldId, FuncId, HostStepId, IndexId, NullOrder,
    Result, SagaxError, SortDir, SourceId,
};

use crate::ir::{
    AggSpec, BinaryOp, DistanceMetric, Expr, JoinKind, ListPredKind, PlanNode, PlanSpec,
    SetOpKind, SinkMode, SortKeySpec, TimeUnit, UnaryOp, UnnestMode,
};

pub(super) const PLAN_MAGIC: [u8; 4] = *b"SGPL";
pub(super) const PLAN_FORMAT_VERSION: u8 = 1;

/// Borrowed slice referencing canonical plan bytes inside a worker scratch buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CanonicalPlanRef<'a>(pub &'a [u8]);

impl<'a> CanonicalPlanRef<'a> {
    /// Return raw canonical plan bytes.
    pub fn as_bytes(&self) -> &'a [u8] {
        self.0
    }
}

/// Zero-intermediate-AST plan writer writing canonical bytes straight into scratch memory.
pub struct PlanBuilder<'a> {
    buf: &'a mut Vec<u8>,
}

impl<'a> PlanBuilder<'a> {
    /// Begin writing a canonical plan into `scratch`, clearing previous contents while retaining capacity.
    pub fn new(scratch: &'a mut Vec<u8>, param_types: &[DataType]) -> Result<Self> {
        scratch.clear();
        scratch.extend_from_slice(&PLAN_MAGIC);
        scratch.push(PLAN_FORMAT_VERSION);
        write_u16_len(scratch, param_types.len())?;
        for ty in param_types {
            write_data_type(scratch, ty)?;
        }
        Ok(Self { buf: scratch })
    }

    /// Encode `root` directly into the underlying buffer and return the canonical slice.
    pub fn finish_node(self, root: &PlanNode) -> Result<CanonicalPlanRef<'a>> {
        write_node(self.buf, root)?;
        Ok(CanonicalPlanRef(self.buf.as_slice()))
    }
}


mod decode;
pub use decode::decode_plan;

pub(super) const MAX_NESTING_DEPTH: usize = 64;
            "trailing {} bytes after canonical plan",
            cur.remaining()
        )));
    }
    Ok(PlanSpec { param_types, root })
}


fn write_u16_len(out: &mut Vec<u8>, len: usize) -> Result<()> {
    let v = u16::try_from(len)
        .map_err(|_| SagaxError::InvalidPlan(format!("length {len} exceeds u16::MAX")))?;
    out.extend_from_slice(&v.to_le_bytes());
    Ok(())
}

fn write_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn write_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn write_str(out: &mut Vec<u8>, s: &str) -> Result<()> {
    let len = u32::try_from(s.len())
        .map_err(|_| SagaxError::InvalidPlan("string exceeds u32::MAX".to_owned()))?;
    write_u32(out, len);
    out.extend_from_slice(s.as_bytes());
    Ok(())
}

fn write_data_type(out: &mut Vec<u8>, ty: &DataType) -> Result<()> {
    match ty {
        DataType::Null => out.push(0),
        DataType::Bool => out.push(1),
        DataType::Int64 => out.push(2),
        DataType::Float64 => out.push(3),
        DataType::Timestamp => out.push(4),
        DataType::String => out.push(5),
        DataType::Bytes => out.push(6),
        DataType::Json => out.push(7),
        DataType::List(inner) => {
            out.push(8);
            write_data_type(out, inner)?;
        }
        DataType::FixedVector(dim) => {
            out.push(9);
            write_u32(out, *dim);
        }
    }
    Ok(())
}

fn write_expr(out: &mut Vec<u8>, expr: &Expr) -> Result<()> {
    match expr {
        Expr::Column(c) => {
            out.push(0);
            write_u16(out, *c);
        }
        Expr::Param(p) => {
            out.push(1);
            write_u16(out, *p);
        }
        Expr::Null(ty) => {
            out.push(2);
            write_data_type(out, ty)?;
        }
        Expr::Binary { op, left, right } => {
            out.push(3);
            out.push(*op as u8);
            write_expr(out, left)?;
            write_expr(out, right)?;
        }
        Expr::Unary { op, expr } => {
            out.push(4);
            out.push(*op as u8);
            write_expr(out, expr)?;
        }
        Expr::Call { func, args } => {
            out.push(5);
            write_u32(out, func.0);
            write_u16_len(out, args.len())?;
            for a in args {
                write_expr(out, a)?;
            }
        }
        Expr::InList { expr, list_param } => {
            out.push(6);
            write_expr(out, expr)?;
            write_u16(out, *list_param);
        }
        Expr::Like {
            expr,
            pattern_param,
            case_insensitive,
        } => {
            out.push(7);
            write_expr(out, expr)?;
            write_u16(out, *pattern_param);
            out.push(u8::from(*case_insensitive));
        }
        Expr::Case {
            when_then,
            else_expr,
        } => {
            out.push(8);
            write_u16_len(out, when_then.len())?;
            for (w, t) in when_then {
                write_expr(out, w)?;
                write_expr(out, t)?;
            }
            write_expr(out, else_expr)?;
        }
        Expr::Cast { expr, target } => {
            out.push(9);
            write_expr(out, expr)?;
            write_data_type(out, target)?;
        }
        Expr::JsonPath { expr, path } => {
            out.push(10);
            write_expr(out, expr)?;
            write_u16_len(out, path.len())?;
            for seg in path {
                write_str(out, seg)?;
            }
        }
        Expr::JsonHasKey { expr, key_param } => {
            out.push(11);
            write_expr(out, expr)?;
            write_u16(out, *key_param);
        }
        Expr::JsonContains { expr, needle_param } => {
            out.push(12);
            write_expr(out, expr)?;
            write_u16(out, *needle_param);
        }
        Expr::ListPred {
            kind,
            list_expr,
            item_pred,
        } => {
            out.push(13);
            out.push(*kind as u8);
            write_expr(out, list_expr)?;
            write_expr(out, item_pred)?;
        }
        Expr::Distance {
            metric,
            left,
            right,
        } => {
            out.push(14);
            out.push(*metric as u8);
            write_expr(out, left)?;
            write_expr(out, right)?;
        }
        Expr::TupleCmp { op, left, right } => {
            out.push(15);
            out.push(*op as u8);
            write_u16_len(out, left.len())?;
            for e in left {
                write_expr(out, e)?;
            }
            write_u16_len(out, right.len())?;
            for e in right {
                write_expr(out, e)?;
            }
        }
        Expr::TimeBucket {
            expr,
            unit,
            width_param,
        } => {
            out.push(16);
            write_expr(out, expr)?;
            out.push(*unit as u8);
            write_u16(out, *width_param);
        }
    }
    Ok(())
}

fn write_sort_keys(out: &mut Vec<u8>, keys: &[SortKeySpec]) -> Result<()> {
    write_u16_len(out, keys.len())?;
    for k in keys {
        write_expr(out, &k.expr)?;
        out.push(k.dir as u8);
        out.push(k.nulls as u8);
    }
    Ok(())
}

fn write_field_ids(out: &mut Vec<u8>, fields: &[FieldId]) -> Result<()> {
    write_u16_len(out, fields.len())?;
    for f in fields {
        write_u32(out, f.0);
    }
    Ok(())
}

fn write_types(out: &mut Vec<u8>, tys: &[DataType]) -> Result<()> {
    write_u16_len(out, tys.len())?;
    for ty in tys {
        write_data_type(out, ty)?;
    }
    Ok(())
}

fn write_node(out: &mut Vec<u8>, node: &PlanNode) -> Result<()> {
    match node {
        PlanNode::Scan {
            collection,
            projection,
            reverse,
            include_meta,
        } => {
            out.push(0);
            write_u32(out, collection.0);
            write_field_ids(out, projection)?;
            out.push(u8::from(*reverse));
            out.push(u8::from(*include_meta));
        }
        PlanNode::IndexScan {
            collection,
            index,
            key_fields,
            reverse,
            bound_params,
            fetch_docs,
        } => {
            out.push(1);
            write_u32(out, collection.0);
            write_u32(out, index.0);
            write_field_ids(out, key_fields)?;
            out.push(u8::from(*reverse));
            match bound_params {
                Some((lo, hi)) => {
                    out.push(1);
                    write_u16(out, *lo);
                    write_u16(out, *hi);
                }
                None => out.push(0),
            }
            out.push(u8::from(*fetch_docs));
        }
        PlanNode::KeyLookup {
            collection,
            key_param,
            projection,
        } => {
            out.push(2);
            write_u32(out, collection.0);
            write_u16(out, *key_param);
            write_field_ids(out, projection)?;
        }
        PlanNode::HostSource {
            source_id,
            schema,
            has_score,
        } => {
            out.push(3);
            write_u32(out, source_id.0);
            write_types(out, schema)?;
            out.push(u8::from(*has_score));
        }
        PlanNode::KeptInput { schema } => {
            out.push(4);
            write_types(out, schema)?;
        }
        PlanNode::Filter { input, predicates } => {
            out.push(5);
            write_node(out, input)?;
            write_u16_len(out, predicates.len())?;
            for p in predicates {
                write_expr(out, p)?;
            }
        }
        PlanNode::Project { input, exprs } => {
            out.push(6);
            write_node(out, input)?;
            write_u16_len(out, exprs.len())?;
            for e in exprs {
                write_expr(out, e)?;
            }
        }
        PlanNode::Limit {
            input,
            limit_param,
            offset_param,
        } => {
            out.push(7);
            write_node(out, input)?;
            write_u16(out, *limit_param);
            write_u16(out, *offset_param);
        }
        PlanNode::Sort {
            input,
            keys,
            prefix_sorted_len,
        } => {
            out.push(8);
            write_node(out, input)?;
            write_sort_keys(out, keys)?;
            write_u16(out, *prefix_sorted_len);
        }
        PlanNode::TopK {
            input,
            keys,
            limit_param,
            offset_param,
        } => {
            out.push(9);
            write_node(out, input)?;
            write_sort_keys(out, keys)?;
            write_u16(out, *limit_param);
            write_u16(out, *offset_param);
        }
        PlanNode::Aggregate {
            input,
            group_by,
            aggs,
            keep_group_members,
        } => {
            out.push(10);
            write_node(out, input)?;
            write_u16_len(out, group_by.len())?;
            for g in group_by {
                write_expr(out, g)?;
            }
            write_u16_len(out, aggs.len())?;
            for agg in aggs {
                out.push(agg.kind as u8);
                match &agg.expr {
                    Some(e) => {
                        out.push(1);
                        write_expr(out, e)?;
                    }
                    None => out.push(0),
                }
                match &agg.filter {
                    Some(f) => {
                        out.push(1);
                        write_expr(out, f)?;
                    }
                    None => out.push(0),
                }
            }
            out.push(u8::from(*keep_group_members));
        }
        PlanNode::LookupJoin {
            left,
            right_collection,
            left_key_col,
            right_projection,
            kind,
        } => {
            out.push(11);
            write_node(out, left)?;
            write_u32(out, right_collection.0);
            write_u16(out, *left_key_col);
            write_field_ids(out, right_projection)?;
            out.push(*kind as u8);
        }
        PlanNode::HashJoin {
            left,
            right,
            left_keys,
            right_keys,
            on_filter,
            kind,
        } => {
            out.push(12);
            write_node(out, left)?;
            write_node(out, right)?;
            write_u16_len(out, left_keys.len())?;
            for k in left_keys {
                write_expr(out, k)?;
            }
            write_u16_len(out, right_keys.len())?;
            for k in right_keys {
                write_expr(out, k)?;
            }
            match on_filter {
                Some(e) => {
                    out.push(1);
                    write_expr(out, e)?;
                }
                None => out.push(0),
            }
            out.push(*kind as u8);
        }
        PlanNode::NestJoin {
            parent,
            child,
            parent_key,
            child_key,
            child_sort,
            child_limit_param,
        } => {
            out.push(13);
            write_node(out, parent)?;
            write_node(out, child)?;
            write_expr(out, parent_key)?;
            write_expr(out, child_key)?;
            write_sort_keys(out, child_sort)?;
            match child_limit_param {
                Some(p) => {
                    out.push(1);
                    write_u16(out, *p);
                }
                None => out.push(0),
            }
        }
        PlanNode::Unnest {
            input,
            col_idx,
            mode,
        } => {
            out.push(14);
            write_node(out, input)?;
            write_u16(out, *col_idx);
            out.push(*mode as u8);
        }
        PlanNode::Distinct { input, key_cols } => {
            out.push(15);
            write_node(out, input)?;
            write_u16_len(out, key_cols.len())?;
            for c in key_cols {
                write_u16(out, *c);
            }
        }
        PlanNode::SetOp { left, right, kind } => {
            out.push(16);
            write_node(out, left)?;
            write_node(out, right)?;
            out.push(*kind as u8);
        }
        PlanNode::RankFusion {
            left,
            right,
            id_col,
            score_col,
            k_param,
        } => {
            out.push(17);
            write_node(out, left)?;
            write_node(out, right)?;
            write_u16(out, *id_col);
            write_u16(out, *score_col);
            write_u16(out, *k_param);
        }
        PlanNode::HostStep {
            input,
            step_id,
            output_cols,
        } => {
            out.push(18);
            write_node(out, input)?;
            write_u32(out, step_id.0);
            write_types(out, output_cols)?;
        }
        PlanNode::Sink { input, mode } => {
            out.push(19);
            write_node(out, input)?;
            out.push(*mode as u8);
        }
    }
    Ok(())
}

