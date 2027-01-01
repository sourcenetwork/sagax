//! Canonical single-pass plan encoding and decoding.
//!
//! Every `PlanSpec` has exactly one canonical byte string. No padding or
//! ambiguous tags exist, and decode(encode(plan)) == plan by construction.
//! `PlanBuilder` writes directly into a worker scratch buffer in one pass.

use sagax_core::{DataType, FieldId, Result, SagaxError};

use crate::ir::{Expr, PlanNode, SortKeySpec};
use crate::key::PLAN_KEY_HEADER_LEN;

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
    plan_start: usize,
}

impl<'a> PlanBuilder<'a> {
    /// Begin writing a canonical plan into `scratch`, clearing previous contents while retaining capacity.
    pub fn new(scratch: &'a mut Vec<u8>, param_types: &[DataType]) -> Result<Self> {
        scratch.clear();
        write_plan_header(scratch, param_types)?;
        Ok(Self {
            buf: scratch,
            plan_start: 0,
        })
    }

    /// Begin writing a canonical plan prefixed by a reserved 76-byte [`crate::PlanKey`] header
    /// so `Engine::prepare_workspace` performs zero-copy, zero-allocation cache lookups.
    pub fn new_with_key_header(scratch: &'a mut Vec<u8>, param_types: &[DataType]) -> Result<Self> {
        scratch.clear();
        scratch.resize(PLAN_KEY_HEADER_LEN, 0);
        write_plan_header(scratch, param_types)?;
        Ok(Self {
            buf: scratch,
            plan_start: PLAN_KEY_HEADER_LEN,
        })
    }

    /// Directly emit a `Scan` node in one pass without constructing an intermediate AST node.
    pub fn emit_scan(
        &mut self,
        collection: sagax_core::CollectionId,
        projection: &[FieldId],
        reverse: bool,
        include_meta: bool,
    ) -> Result<&mut Self> {
        self.buf.push(0);
        write_u32(self.buf, collection.0);
        write_field_ids(self.buf, projection)?;
        self.buf.push(u8::from(reverse));
        self.buf.push(u8::from(include_meta));
        Ok(self)
    }

    /// Directly emit a `Filter` tag prefix (caller follows with child node, predicate count, and predicates).
    pub fn emit_filter_prefix(&mut self) -> &mut Self {
        self.buf.push(5);
        self
    }

    /// Directly emit a `Filter` predicate count after the input node has been emitted.
    pub fn emit_count(&mut self, count: usize) -> Result<&mut Self> {
        write_u16_len(self.buf, count)?;
        Ok(self)
    }

    /// Directly emit a `Project` prefix (caller follows with child node, count, and expressions).
    pub fn emit_project_prefix(&mut self) -> &mut Self {
        self.buf.push(6);
        self
    }

    /// Directly emit a `Limit` prefix (caller emits child node, then calls `emit_u16` twice).
    pub fn emit_limit_prefix(&mut self) -> &mut Self {
        self.buf.push(7);
        self
    }

    /// Directly emit a raw `u16` slot.
    pub fn emit_u16(&mut self, v: u16) -> &mut Self {
        write_u16(self.buf, v);
        self
    }

    /// Directly emit a column expression without allocating an `Expr`.
    pub fn emit_expr_col(&mut self, col: u16) -> &mut Self {
        self.buf.push(0);
        write_u16(self.buf, col);
        self
    }

    /// Directly emit a parameter expression without allocating an `Expr`.
    pub fn emit_expr_param(&mut self, slot: u16) -> &mut Self {
        self.buf.push(1);
        write_u16(self.buf, slot);
        self
    }

    /// Directly emit a binary expression tag (caller emits `left` and `right` immediately after).
    pub fn emit_expr_binary_tag(&mut self, op: crate::ir::BinaryOp) -> &mut Self {
        self.buf.push(3);
        self.buf.push(op as u8);
        self
    }

    /// Finish direct streaming writes and return the canonical plan bytes.
    pub fn finish(self) -> CanonicalPlanRef<'a> {
        CanonicalPlanRef(&self.buf[self.plan_start..])
    }

    /// Encode `root` directly into the underlying buffer and return the canonical slice.
    pub fn finish_node(self, root: &PlanNode) -> Result<CanonicalPlanRef<'a>> {
        write_node(self.buf, root, 0)?;
        Ok(CanonicalPlanRef(&self.buf[self.plan_start..]))
    }
}

fn write_plan_header(scratch: &mut Vec<u8>, param_types: &[DataType]) -> Result<()> {
    scratch.extend_from_slice(&PLAN_MAGIC);
    scratch.push(PLAN_FORMAT_VERSION);
    write_u16_len(scratch, param_types.len())?;
    for ty in param_types {
        write_data_type(scratch, ty, 0)?;
    }
    Ok(())
}

mod decode;
pub use decode::{decode_plan, encode_plan};

pub(super) const MAX_NESTING_DEPTH: usize = 64;

fn check_encode_depth(depth: usize) -> Result<()> {
    if depth > MAX_NESTING_DEPTH {
        return Err(SagaxError::InvalidPlan(
            "plan nesting depth exceeds limit".to_owned(),
        ));
    }
    Ok(())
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

fn write_data_type(out: &mut Vec<u8>, ty: &DataType, depth: usize) -> Result<()> {
    check_encode_depth(depth)?;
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
            write_data_type(out, inner, depth + 1)?;
        }
        DataType::FixedVector(dim) => {
            out.push(9);
            write_u32(out, *dim);
        }
        DataType::Tuple(fields) => {
            out.push(10);
            write_u16_len(out, fields.len())?;
            for f in fields {
                write_data_type(out, f, depth + 1)?;
            }
        }
    }
    Ok(())
}

fn write_expr(out: &mut Vec<u8>, expr: &Expr, depth: usize) -> Result<()> {
    check_encode_depth(depth)?;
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
            write_data_type(out, ty, depth + 1)?;
        }
        Expr::Binary { op, left, right } => {
            out.push(3);
            out.push(*op as u8);
            write_expr(out, left, depth + 1)?;
            write_expr(out, right, depth + 1)?;
        }
        Expr::Unary { op, expr } => {
            out.push(4);
            out.push(*op as u8);
            write_expr(out, expr, depth + 1)?;
        }
        Expr::Call { func, args } => {
            out.push(5);
            write_u32(out, func.0);
            write_u16_len(out, args.len())?;
            for a in args {
                write_expr(out, a, depth + 1)?;
            }
        }
        Expr::InList { expr, list_param } => {
            out.push(6);
            write_expr(out, expr, depth + 1)?;
            write_u16(out, *list_param);
        }
        Expr::Like {
            expr,
            pattern_param,
            case_insensitive,
        } => {
            out.push(7);
            write_expr(out, expr, depth + 1)?;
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
                write_expr(out, w, depth + 1)?;
                write_expr(out, t, depth + 1)?;
            }
            write_expr(out, else_expr, depth + 1)?;
        }
        Expr::Cast { expr, target } => {
            out.push(9);
            write_expr(out, expr, depth + 1)?;
            write_data_type(out, target, depth + 1)?;
        }
        Expr::JsonPath { expr, path } => {
            out.push(10);
            write_expr(out, expr, depth + 1)?;
            write_u16_len(out, path.len())?;
            for seg in path {
                write_str(out, seg)?;
            }
        }
        Expr::JsonHasKey { expr, key_param } => {
            out.push(11);
            write_expr(out, expr, depth + 1)?;
            write_u16(out, *key_param);
        }
        Expr::JsonContains { expr, needle_param } => {
            out.push(12);
            write_expr(out, expr, depth + 1)?;
            write_u16(out, *needle_param);
        }
        Expr::ListPred {
            kind,
            list_expr,
            item_pred,
        } => {
            out.push(13);
            out.push(*kind as u8);
            write_expr(out, list_expr, depth + 1)?;
            write_expr(out, item_pred, depth + 1)?;
        }
        Expr::Distance {
            metric,
            left,
            right,
        } => {
            out.push(14);
            out.push(*metric as u8);
            write_expr(out, left, depth + 1)?;
            write_expr(out, right, depth + 1)?;
        }
        Expr::TupleCmp {
            op,
            left,
            right,
            orders,
        } => {
            out.push(15);
            out.push(*op as u8);
            write_u16_len(out, left.len())?;
            for e in left {
                write_expr(out, e, depth + 1)?;
            }
            write_u16_len(out, right.len())?;
            for e in right {
                write_expr(out, e, depth + 1)?;
            }
            write_u16_len(out, orders.len())?;
            for (dir, nulls) in orders {
                out.push(*dir as u8);
                out.push(*nulls as u8);
            }
        }
        Expr::TimeBucket {
            expr,
            unit,
            width_param,
        } => {
            out.push(16);
            write_expr(out, expr, depth + 1)?;
            out.push(*unit as u8);
            write_u16(out, *width_param);
        }
        Expr::JsonContainedIn {
            expr,
            container_param,
        } => {
            out.push(17);
            write_expr(out, expr, depth + 1)?;
            write_u16(out, *container_param);
        }
        Expr::ListAgg {
            expr,
            kind,
            inner_col,
        } => {
            out.push(18);
            write_expr(out, expr, depth + 1)?;
            out.push(*kind as u8);
            match inner_col {
                Some(c) => {
                    out.push(1);
                    write_u16(out, *c);
                }
                None => out.push(0),
            }
        }
    }
    Ok(())
}

fn write_sort_keys(out: &mut Vec<u8>, keys: &[SortKeySpec], depth: usize) -> Result<()> {
    write_u16_len(out, keys.len())?;
    for k in keys {
        write_expr(out, &k.expr, depth + 1)?;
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

fn write_types(out: &mut Vec<u8>, tys: &[DataType], depth: usize) -> Result<()> {
    write_u16_len(out, tys.len())?;
    for ty in tys {
        write_data_type(out, ty, depth + 1)?;
    }
    Ok(())
}

fn write_node(out: &mut Vec<u8>, node: &PlanNode, depth: usize) -> Result<()> {
    check_encode_depth(depth)?;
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
            write_types(out, schema, depth)?;
            out.push(u8::from(*has_score));
        }
        PlanNode::KeptInput { schema } => {
            out.push(4);
            write_types(out, schema, depth)?;
        }
        PlanNode::Filter { input, predicates } => {
            out.push(5);
            write_node(out, input, depth + 1)?;
            write_u16_len(out, predicates.len())?;
            for p in predicates {
                write_expr(out, p, depth + 1)?;
            }
        }
        PlanNode::Project { input, exprs } => {
            out.push(6);
            write_node(out, input, depth + 1)?;
            write_u16_len(out, exprs.len())?;
            for e in exprs {
                write_expr(out, e, depth + 1)?;
            }
        }
        PlanNode::Limit {
            input,
            limit_param,
            offset_param,
        } => {
            out.push(7);
            write_node(out, input, depth + 1)?;
            write_u16(out, *limit_param);
            write_u16(out, *offset_param);
        }
        PlanNode::Sort {
            input,
            keys,
            prefix_sorted_len,
        } => {
            out.push(8);
            write_node(out, input, depth + 1)?;
            write_sort_keys(out, keys, depth)?;
            write_u16(out, *prefix_sorted_len);
        }
        PlanNode::TopK {
            input,
            keys,
            limit_param,
            offset_param,
        } => {
            out.push(9);
            write_node(out, input, depth + 1)?;
            write_sort_keys(out, keys, depth)?;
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
            write_node(out, input, depth + 1)?;
            write_u16_len(out, group_by.len())?;
            for g in group_by {
                write_expr(out, g, depth + 1)?;
            }
            write_u16_len(out, aggs.len())?;
            for agg in aggs {
                out.push(agg.kind as u8);
                match &agg.expr {
                    Some(e) => {
                        out.push(1);
                        write_expr(out, e, depth + 1)?;
                    }
                    None => out.push(0),
                }
                match &agg.filter {
                    Some(f) => {
                        out.push(1);
                        write_expr(out, f, depth + 1)?;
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
            write_node(out, left, depth + 1)?;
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
            write_node(out, left, depth + 1)?;
            write_node(out, right, depth + 1)?;
            write_u16_len(out, left_keys.len())?;
            for k in left_keys {
                write_expr(out, k, depth + 1)?;
            }
            write_u16_len(out, right_keys.len())?;
            for k in right_keys {
                write_expr(out, k, depth + 1)?;
            }
            match on_filter {
                Some(e) => {
                    out.push(1);
                    write_expr(out, e, depth + 1)?;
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
            child_offset_param,
        } => {
            out.push(13);
            write_node(out, parent, depth + 1)?;
            write_node(out, child, depth + 1)?;
            write_expr(out, parent_key, depth + 1)?;
            write_expr(out, child_key, depth + 1)?;
            write_sort_keys(out, child_sort, depth)?;
            match child_limit_param {
                Some(p) => {
                    out.push(1);
                    write_u16(out, *p);
                }
                None => out.push(0),
            }
            match child_offset_param {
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
            write_node(out, input, depth + 1)?;
            write_u16(out, *col_idx);
            out.push(*mode as u8);
        }
        PlanNode::Distinct { input, key_cols } => {
            out.push(15);
            write_node(out, input, depth + 1)?;
            write_u16_len(out, key_cols.len())?;
            for c in key_cols {
                write_u16(out, *c);
            }
        }
        PlanNode::SetOp { left, right, kind } => {
            out.push(16);
            write_node(out, left, depth + 1)?;
            write_node(out, right, depth + 1)?;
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
            write_node(out, left, depth + 1)?;
            write_node(out, right, depth + 1)?;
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
            write_node(out, input, depth + 1)?;
            write_u32(out, step_id.0);
            write_types(out, output_cols, depth)?;
        }
        PlanNode::AccessGate { input, id_col } => {
            out.push(20);
            write_node(out, input, depth + 1)?;
            write_u16(out, *id_col);
        }
        PlanNode::Sink { input, mode } => {
            out.push(19);
            write_node(out, input, depth + 1)?;
            out.push(*mode as u8);
        }
    }
    Ok(())
}
