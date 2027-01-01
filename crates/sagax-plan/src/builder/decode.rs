//! Canonical plan binary decoder.

use sagax_core::{
    AggregateKind, CollectionId, DataType, FieldId, FuncId, HostStepId, IndexId, NullOrder, Result,
    SagaxError, SortDir, SourceId,
};

use super::{MAX_NESTING_DEPTH, PLAN_FORMAT_VERSION, PLAN_MAGIC, PlanBuilder};
use crate::ir::{
    AggSpec, BinaryOp, DistanceMetric, Expr, JoinKind, ListPredKind, PlanNode, PlanSpec, SetOpKind,
    SinkMode, SortKeySpec, TimeUnit, UnaryOp, UnnestMode,
};

/// Encode a complete [`PlanSpec`] into `out` in canonical binary form.
pub fn encode_plan(plan: &PlanSpec, out: &mut Vec<u8>) -> Result<()> {
    let builder = PlanBuilder::new(out, &plan.param_types)?;
    let _ = builder.finish_node(&plan.root)?;
    Ok(())
}

/// Decode canonical plan bytes back into a [`PlanSpec`], rejecting trailing or malformed bytes.
pub fn decode_plan(bytes: &[u8]) -> Result<PlanSpec> {
    let mut cur = Reader::new(bytes);
    let magic = cur.take_exact(4)?;
    if magic != PLAN_MAGIC {
        return Err(SagaxError::InvalidPlan("bad plan magic".to_owned()));
    }
    let version = cur.read_u8()?;
    if version != PLAN_FORMAT_VERSION {
        return Err(SagaxError::InvalidPlan(format!(
            "unsupported plan version {version}"
        )));
    }
    let param_count = cur.read_u16()? as usize;
    let mut param_types = Vec::with_capacity(param_count.min(256));
    for _ in 0..param_count {
        param_types.push(read_data_type(&mut cur, 0)?);
    }
    let root = read_node(&mut cur, 0)?;
    if !cur.is_empty() {
        return Err(SagaxError::InvalidPlan(format!(
            "trailing {} bytes after canonical plan",
            cur.remaining()
        )));
    }
    Ok(PlanSpec { param_types, root })
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn is_empty(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    fn take_exact(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| SagaxError::InvalidPlan("plan length overflow".to_owned()))?;
        if end > self.bytes.len() {
            return Err(SagaxError::InvalidPlan("unexpected EOF in plan".to_owned()));
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.take_exact(1)?[0])
    }

    fn read_bool(&mut self) -> Result<bool> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            other => Err(SagaxError::InvalidPlan(format!(
                "invalid bool byte {other}"
            ))),
        }
    }

    fn read_u16(&mut self) -> Result<u16> {
        let b = self.take_exact(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32> {
        let b = self.take_exact(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_str(&mut self) -> Result<String> {
        let len = self.read_u32()? as usize;
        let raw = self.take_exact(len)?;
        String::from_utf8(raw.to_vec())
            .map_err(|_| SagaxError::InvalidPlan("non-UTF8 string in plan".to_owned()))
    }
}

fn check_depth(depth: usize) -> Result<()> {
    if depth > MAX_NESTING_DEPTH {
        return Err(SagaxError::InvalidPlan(
            "plan nesting depth exceeds limit".to_owned(),
        ));
    }
    Ok(())
}

fn read_data_type(cur: &mut Reader<'_>, depth: usize) -> Result<DataType> {
    check_depth(depth)?;
    match cur.read_u8()? {
        0 => Ok(DataType::Null),
        1 => Ok(DataType::Bool),
        2 => Ok(DataType::Int64),
        3 => Ok(DataType::Float64),
        4 => Ok(DataType::Timestamp),
        5 => Ok(DataType::String),
        6 => Ok(DataType::Bytes),
        7 => Ok(DataType::Json),
        8 => Ok(DataType::List(Box::new(read_data_type(cur, depth + 1)?))),
        9 => Ok(DataType::FixedVector(cur.read_u32()?)),
        10 => {
            let count = cur.read_u16()? as usize;
            let mut fields = Vec::with_capacity(count.min(256));
            for _ in 0..count {
                fields.push(read_data_type(cur, depth + 1)?);
            }
            Ok(DataType::Tuple(fields))
        }
        tag => Err(SagaxError::InvalidPlan(format!(
            "unknown DataType tag {tag}"
        ))),
    }
}

fn read_binary_op(tag: u8) -> Result<BinaryOp> {
    match tag {
        0 => Ok(BinaryOp::And),
        1 => Ok(BinaryOp::Or),
        2 => Ok(BinaryOp::Eq),
        3 => Ok(BinaryOp::Ne),
        4 => Ok(BinaryOp::StrictEq),
        5 => Ok(BinaryOp::Lt),
        6 => Ok(BinaryOp::Le),
        7 => Ok(BinaryOp::Gt),
        8 => Ok(BinaryOp::Ge),
        9 => Ok(BinaryOp::Add),
        10 => Ok(BinaryOp::Sub),
        11 => Ok(BinaryOp::Mul),
        12 => Ok(BinaryOp::Div),
        13 => Ok(BinaryOp::Rem),
        14 => Ok(BinaryOp::StrictNe),
        _ => Err(SagaxError::InvalidPlan(format!("unknown BinaryOp {tag}"))),
    }
}

fn read_unary_op(tag: u8) -> Result<UnaryOp> {
    match tag {
        0 => Ok(UnaryOp::Not),
        1 => Ok(UnaryOp::Neg),
        2 => Ok(UnaryOp::IsNull),
        3 => Ok(UnaryOp::IsNotNull),
        _ => Err(SagaxError::InvalidPlan(format!("unknown UnaryOp {tag}"))),
    }
}

fn read_expr(cur: &mut Reader<'_>, depth: usize) -> Result<Expr> {
    check_depth(depth)?;
    match cur.read_u8()? {
        0 => Ok(Expr::Column(cur.read_u16()?)),
        1 => Ok(Expr::Param(cur.read_u16()?)),
        2 => Ok(Expr::Null(read_data_type(cur, depth + 1)?)),
        3 => {
            let op = read_binary_op(cur.read_u8()?)?;
            let left = Box::new(read_expr(cur, depth + 1)?);
            let right = Box::new(read_expr(cur, depth + 1)?);
            Ok(Expr::Binary { op, left, right })
        }
        4 => {
            let op = read_unary_op(cur.read_u8()?)?;
            let expr = Box::new(read_expr(cur, depth + 1)?);
            Ok(Expr::Unary { op, expr })
        }
        5 => {
            let func = FuncId(cur.read_u32()?);
            let count = cur.read_u16()? as usize;
            let mut args = Vec::with_capacity(count.min(64));
            for _ in 0..count {
                args.push(read_expr(cur, depth + 1)?);
            }
            Ok(Expr::Call { func, args })
        }
        6 => {
            let expr = Box::new(read_expr(cur, depth + 1)?);
            let list_param = cur.read_u16()?;
            Ok(Expr::InList { expr, list_param })
        }
        7 => {
            let expr = Box::new(read_expr(cur, depth + 1)?);
            let pattern_param = cur.read_u16()?;
            let case_insensitive = cur.read_bool()?;
            Ok(Expr::Like {
                expr,
                pattern_param,
                case_insensitive,
            })
        }
        8 => {
            let count = cur.read_u16()? as usize;
            let mut when_then = Vec::with_capacity(count.min(64));
            for _ in 0..count {
                let w = read_expr(cur, depth + 1)?;
                let t = read_expr(cur, depth + 1)?;
                when_then.push((w, t));
            }
            let else_expr = Box::new(read_expr(cur, depth + 1)?);
            Ok(Expr::Case {
                when_then,
                else_expr,
            })
        }
        9 => {
            let expr = Box::new(read_expr(cur, depth + 1)?);
            let target = read_data_type(cur, depth + 1)?;
            Ok(Expr::Cast { expr, target })
        }
        10 => {
            let expr = Box::new(read_expr(cur, depth + 1)?);
            let count = cur.read_u16()? as usize;
            let mut path = Vec::with_capacity(count.min(64));
            for _ in 0..count {
                path.push(cur.read_str()?);
            }
            Ok(Expr::JsonPath { expr, path })
        }
        11 => {
            let expr = Box::new(read_expr(cur, depth + 1)?);
            let key_param = cur.read_u16()?;
            Ok(Expr::JsonHasKey { expr, key_param })
        }
        12 => {
            let expr = Box::new(read_expr(cur, depth + 1)?);
            let needle_param = cur.read_u16()?;
            Ok(Expr::JsonContains { expr, needle_param })
        }
        13 => {
            let kind = match cur.read_u8()? {
                0 => ListPredKind::Any,
                1 => ListPredKind::All,
                2 => ListPredKind::None,
                t => return Err(SagaxError::InvalidPlan(format!("unknown ListPredKind {t}"))),
            };
            let list_expr = Box::new(read_expr(cur, depth + 1)?);
            let item_pred = Box::new(read_expr(cur, depth + 1)?);
            Ok(Expr::ListPred {
                kind,
                list_expr,
                item_pred,
            })
        }
        14 => {
            let metric = match cur.read_u8()? {
                0 => DistanceMetric::Cosine,
                1 => DistanceMetric::Euclidean,
                2 => DistanceMetric::Dot,
                t => {
                    return Err(SagaxError::InvalidPlan(format!(
                        "unknown DistanceMetric {t}"
                    )));
                }
            };
            let left = Box::new(read_expr(cur, depth + 1)?);
            let right = Box::new(read_expr(cur, depth + 1)?);
            Ok(Expr::Distance {
                metric,
                left,
                right,
            })
        }
        15 => {
            let op = read_binary_op(cur.read_u8()?)?;
            let lc = cur.read_u16()? as usize;
            let mut left = Vec::with_capacity(lc.min(64));
            for _ in 0..lc {
                left.push(read_expr(cur, depth + 1)?);
            }
            let rc = cur.read_u16()? as usize;
            let mut right = Vec::with_capacity(rc.min(64));
            for _ in 0..rc {
                right.push(read_expr(cur, depth + 1)?);
            }
            let oc = cur.read_u16()? as usize;
            let mut orders = Vec::with_capacity(oc.min(64));
            for _ in 0..oc {
                let dir = match cur.read_u8()? {
                    0 => SortDir::Asc,
                    1 => SortDir::Desc,
                    t => return Err(SagaxError::InvalidPlan(format!("unknown SortDir {t}"))),
                };
                let nulls = match cur.read_u8()? {
                    0 => NullOrder::NullsFirst,
                    1 => NullOrder::NullsLast,
                    t => return Err(SagaxError::InvalidPlan(format!("unknown NullOrder {t}"))),
                };
                orders.push((dir, nulls));
            }
            Ok(Expr::TupleCmp {
                op,
                left,
                right,
                orders,
            })
        }
        16 => {
            let expr = Box::new(read_expr(cur, depth + 1)?);
            let unit = match cur.read_u8()? {
                0 => TimeUnit::Second,
                1 => TimeUnit::Minute,
                2 => TimeUnit::Hour,
                3 => TimeUnit::Day,
                4 => TimeUnit::Microsecond,
                5 => TimeUnit::Millisecond,
                6 => TimeUnit::Week,
                t => return Err(SagaxError::InvalidPlan(format!("unknown TimeUnit {t}"))),
            };
            let width_param = cur.read_u16()?;
            Ok(Expr::TimeBucket {
                expr,
                unit,
                width_param,
            })
        }
        17 => {
            let expr = Box::new(read_expr(cur, depth + 1)?);
            let container_param = cur.read_u16()?;
            Ok(Expr::JsonContainedIn {
                expr,
                container_param,
            })
        }
        18 => {
            let expr = Box::new(read_expr(cur, depth + 1)?);
            let kind = match cur.read_u8()? {
                0 => AggregateKind::Count,
                1 => AggregateKind::CountDistinct,
                2 => AggregateKind::Sum,
                3 => AggregateKind::Avg,
                4 => AggregateKind::Min,
                5 => AggregateKind::Max,
                t => {
                    return Err(SagaxError::InvalidPlan(format!(
                        "unknown AggregateKind {t}"
                    )));
                }
            };
            let inner_col = if cur.read_bool()? {
                Some(cur.read_u16()?)
            } else {
                None
            };
            Ok(Expr::ListAgg {
                expr,
                kind,
                inner_col,
            })
        }
        tag => Err(SagaxError::InvalidPlan(format!("unknown Expr tag {tag}"))),
    }
}

fn read_field_ids(cur: &mut Reader<'_>) -> Result<Vec<FieldId>> {
    let count = cur.read_u16()? as usize;
    let mut out = Vec::with_capacity(count.min(256));
    for _ in 0..count {
        out.push(FieldId(cur.read_u32()?));
    }
    Ok(out)
}

fn read_types(cur: &mut Reader<'_>, depth: usize) -> Result<Vec<DataType>> {
    let count = cur.read_u16()? as usize;
    let mut out = Vec::with_capacity(count.min(256));
    for _ in 0..count {
        out.push(read_data_type(cur, depth + 1)?);
    }
    Ok(out)
}

fn read_sort_keys(cur: &mut Reader<'_>, depth: usize) -> Result<Vec<SortKeySpec>> {
    let count = cur.read_u16()? as usize;
    let mut out = Vec::with_capacity(count.min(64));
    for _ in 0..count {
        let expr = read_expr(cur, depth + 1)?;
        let dir = match cur.read_u8()? {
            0 => SortDir::Asc,
            1 => SortDir::Desc,
            t => return Err(SagaxError::InvalidPlan(format!("unknown SortDir {t}"))),
        };
        let nulls = match cur.read_u8()? {
            0 => NullOrder::NullsFirst,
            1 => NullOrder::NullsLast,
            t => return Err(SagaxError::InvalidPlan(format!("unknown NullOrder {t}"))),
        };
        out.push(SortKeySpec { expr, dir, nulls });
    }
    Ok(out)
}

fn read_join_kind(tag: u8) -> Result<JoinKind> {
    match tag {
        0 => Ok(JoinKind::Inner),
        1 => Ok(JoinKind::Left),
        2 => Ok(JoinKind::Semi),
        3 => Ok(JoinKind::Anti),
        4 => Ok(JoinKind::Right),
        5 => Ok(JoinKind::Full),
        _ => Err(SagaxError::InvalidPlan(format!("unknown JoinKind {tag}"))),
    }
}

fn read_node(cur: &mut Reader<'_>, depth: usize) -> Result<PlanNode> {
    check_depth(depth)?;
    match cur.read_u8()? {
        0 => Ok(PlanNode::Scan {
            collection: CollectionId(cur.read_u32()?),
            projection: read_field_ids(cur)?,
            reverse: cur.read_bool()?,
            include_meta: cur.read_bool()?,
        }),
        1 => {
            let collection = CollectionId(cur.read_u32()?);
            let index = IndexId(cur.read_u32()?);
            let key_fields = read_field_ids(cur)?;
            let reverse = cur.read_bool()?;
            let bound_params = if cur.read_bool()? {
                Some((cur.read_u16()?, cur.read_u16()?))
            } else {
                None
            };
            let fetch_docs = cur.read_bool()?;
            Ok(PlanNode::IndexScan {
                collection,
                index,
                key_fields,
                reverse,
                bound_params,
                fetch_docs,
            })
        }
        2 => Ok(PlanNode::KeyLookup {
            collection: CollectionId(cur.read_u32()?),
            key_param: cur.read_u16()?,
            projection: read_field_ids(cur)?,
        }),
        3 => Ok(PlanNode::HostSource {
            source_id: SourceId(cur.read_u32()?),
            schema: read_types(cur, depth)?,
            has_score: cur.read_bool()?,
        }),
        4 => Ok(PlanNode::KeptInput {
            schema: read_types(cur, depth)?,
        }),
        5 => {
            let input = Box::new(read_node(cur, depth + 1)?);
            let count = cur.read_u16()? as usize;
            let mut predicates = Vec::with_capacity(count.min(64));
            for _ in 0..count {
                predicates.push(read_expr(cur, depth + 1)?);
            }
            Ok(PlanNode::Filter { input, predicates })
        }
        6 => {
            let input = Box::new(read_node(cur, depth + 1)?);
            let count = cur.read_u16()? as usize;
            let mut exprs = Vec::with_capacity(count.min(256));
            for _ in 0..count {
                exprs.push(read_expr(cur, depth + 1)?);
            }
            Ok(PlanNode::Project { input, exprs })
        }
        7 => Ok(PlanNode::Limit {
            input: Box::new(read_node(cur, depth + 1)?),
            limit_param: cur.read_u16()?,
            offset_param: cur.read_u16()?,
        }),
        8 => Ok(PlanNode::Sort {
            input: Box::new(read_node(cur, depth + 1)?),
            keys: read_sort_keys(cur, depth)?,
            prefix_sorted_len: cur.read_u16()?,
        }),
        9 => Ok(PlanNode::TopK {
            input: Box::new(read_node(cur, depth + 1)?),
            keys: read_sort_keys(cur, depth)?,
            limit_param: cur.read_u16()?,
            offset_param: cur.read_u16()?,
        }),
        10 => {
            let input = Box::new(read_node(cur, depth + 1)?);
            let gc = cur.read_u16()? as usize;
            let mut group_by = Vec::with_capacity(gc.min(64));
            for _ in 0..gc {
                group_by.push(read_expr(cur, depth + 1)?);
            }
            let ac = cur.read_u16()? as usize;
            let mut aggs = Vec::with_capacity(ac.min(64));
            for _ in 0..ac {
                let kind = match cur.read_u8()? {
                    0 => AggregateKind::Count,
                    1 => AggregateKind::CountDistinct,
                    2 => AggregateKind::Sum,
                    3 => AggregateKind::Avg,
                    4 => AggregateKind::Min,
                    5 => AggregateKind::Max,
                    t => {
                        return Err(SagaxError::InvalidPlan(format!(
                            "unknown AggregateKind {t}"
                        )));
                    }
                };
                let expr = if cur.read_bool()? {
                    Some(read_expr(cur, depth + 1)?)
                } else {
                    None
                };
                let filter = if cur.read_bool()? {
                    Some(read_expr(cur, depth + 1)?)
                } else {
                    None
                };
                aggs.push(AggSpec { kind, expr, filter });
            }
            let keep_group_members = cur.read_bool()?;
            Ok(PlanNode::Aggregate {
                input,
                group_by,
                aggs,
                keep_group_members,
            })
        }
        11 => Ok(PlanNode::LookupJoin {
            left: Box::new(read_node(cur, depth + 1)?),
            right_collection: CollectionId(cur.read_u32()?),
            left_key_col: cur.read_u16()?,
            right_projection: read_field_ids(cur)?,
            kind: read_join_kind(cur.read_u8()?)?,
        }),
        12 => {
            let left = Box::new(read_node(cur, depth + 1)?);
            let right = Box::new(read_node(cur, depth + 1)?);
            let lc = cur.read_u16()? as usize;
            let mut left_keys = Vec::with_capacity(lc.min(64));
            for _ in 0..lc {
                left_keys.push(read_expr(cur, depth + 1)?);
            }
            let rc = cur.read_u16()? as usize;
            let mut right_keys = Vec::with_capacity(rc.min(64));
            for _ in 0..rc {
                right_keys.push(read_expr(cur, depth + 1)?);
            }
            let on_filter = if cur.read_bool()? {
                Some(read_expr(cur, depth + 1)?)
            } else {
                None
            };
            let kind = read_join_kind(cur.read_u8()?)?;
            Ok(PlanNode::HashJoin {
                left,
                right,
                left_keys,
                right_keys,
                on_filter,
                kind,
            })
        }
        13 => {
            let parent = Box::new(read_node(cur, depth + 1)?);
            let child = Box::new(read_node(cur, depth + 1)?);
            let parent_key = read_expr(cur, depth + 1)?;
            let child_key = read_expr(cur, depth + 1)?;
            let child_sort = read_sort_keys(cur, depth)?;
            let child_limit_param = if cur.read_bool()? {
                Some(cur.read_u16()?)
            } else {
                None
            };
            let child_offset_param = if cur.read_bool()? {
                Some(cur.read_u16()?)
            } else {
                None
            };
            Ok(PlanNode::NestJoin {
                parent,
                child,
                parent_key,
                child_key,
                child_sort,
                child_limit_param,
                child_offset_param,
            })
        }
        14 => {
            let input = Box::new(read_node(cur, depth + 1)?);
            let col_idx = cur.read_u16()?;
            let mode = match cur.read_u8()? {
                0 => UnnestMode::List,
                1 => UnnestMode::JsonLeaves,
                2 => UnnestMode::Tokens,
                t => return Err(SagaxError::InvalidPlan(format!("unknown UnnestMode {t}"))),
            };
            Ok(PlanNode::Unnest {
                input,
                col_idx,
                mode,
            })
        }
        15 => {
            let input = Box::new(read_node(cur, depth + 1)?);
            let count = cur.read_u16()? as usize;
            let mut key_cols = Vec::with_capacity(count.min(256));
            for _ in 0..count {
                key_cols.push(cur.read_u16()?);
            }
            Ok(PlanNode::Distinct { input, key_cols })
        }
        16 => {
            let left = Box::new(read_node(cur, depth + 1)?);
            let right = Box::new(read_node(cur, depth + 1)?);
            let kind = match cur.read_u8()? {
                0 => SetOpKind::Union,
                1 => SetOpKind::UnionAll,
                2 => SetOpKind::Intersect,
                3 => SetOpKind::Except,
                t => return Err(SagaxError::InvalidPlan(format!("unknown SetOpKind {t}"))),
            };
            Ok(PlanNode::SetOp { left, right, kind })
        }
        17 => Ok(PlanNode::RankFusion {
            left: Box::new(read_node(cur, depth + 1)?),
            right: Box::new(read_node(cur, depth + 1)?),
            id_col: cur.read_u16()?,
            score_col: cur.read_u16()?,
            k_param: cur.read_u16()?,
        }),
        18 => Ok(PlanNode::HostStep {
            input: Box::new(read_node(cur, depth + 1)?),
            step_id: HostStepId(cur.read_u32()?),
            output_cols: read_types(cur, depth)?,
        }),
        20 => Ok(PlanNode::AccessGate {
            input: Box::new(read_node(cur, depth + 1)?),
            id_col: cur.read_u16()?,
        }),
        19 => {
            let input = Box::new(read_node(cur, depth + 1)?);
            let mode = match cur.read_u8()? {
                0 => SinkMode::Rows,
                1 => SinkMode::IndexKeys,
                2 => SinkMode::DocIds,
                t => return Err(SagaxError::InvalidPlan(format!("unknown SinkMode {t}"))),
            };
            Ok(PlanNode::Sink { input, mode })
        }
        tag => Err(SagaxError::InvalidPlan(format!(
            "unknown PlanNode tag {tag}"
        ))),
    }
}
