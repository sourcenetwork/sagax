//! Canonical bytecode deserializer.

use sagax_core::{
    AggregateKind, BYTECODE_VERSION, CollectionId, CostClass, DataType, FieldId, FuncId,
    HostStepId, IndexId, NullOrder, Result, SagaxError, SortDir, SourceId,
};
use sagax_plan::{
    BinaryOp, DistanceMetric, JoinKind, SetOpKind, SinkMode, TimeUnit, UnaryOp, UnnestMode,
};

use super::{
    BC_MAGIC, BytecodeAgg, BytecodeProgram, BytecodeSortKey, ExprCode, PipelineCode, PipelineSink,
    PipelineSource, RegId, RegInst, StageOp,
};

pub(super) fn decode_program(bytes: &[u8]) -> Result<BytecodeProgram> {
    let mut r = BcReader::new(bytes);
    if r.take_exact(4)? != BC_MAGIC {
        return Err(SagaxError::BytecodeVerify("bad bytecode magic".to_owned()));
    }
    let version = r.read_u32()?;
    if version != BYTECODE_VERSION {
        return Err(SagaxError::BytecodeVerify(format!(
            "unsupported bytecode version {version}"
        )));
    }
    let param_types = read_types(&mut r, 0)?;
    let pcount = r.read_u16()? as usize;
    let mut pipelines = Vec::with_capacity(pcount.min(64));
    for _ in 0..pcount {
        pipelines.push(decode_pipeline(&mut r)?);
    }
    let num_buffers = r.read_u16()?;
    let num_join_tables = r.read_u16()?;
    let num_nest_states = r.read_u16()?;
    let num_set_states = r.read_u16()?;
    let num_rf_states = r.read_u16()?;
    let num_ops = r.read_u16()?;
    let final_schema = read_types(&mut r, 0)?;
    if !r.is_empty() {
        return Err(SagaxError::BytecodeVerify(
            "trailing bytes in bytecode".to_owned(),
        ));
    }
    let has_access_gate = BytecodeProgram::compute_has_access_gate(&pipelines);
    Ok(BytecodeProgram {
        version,
        param_types,
        pipelines,
        num_buffers,
        num_join_tables,
        num_nest_states,
        num_set_states,
        num_rf_states,
        num_ops,
        final_schema,
        has_access_gate,
    })
}

struct BcReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> BcReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }
    fn is_empty(&self) -> bool {
        self.pos >= self.bytes.len()
    }
    fn take_exact(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| SagaxError::BytecodeVerify("bytecode offset overflow".to_owned()))?;
        if end > self.bytes.len() {
            return Err(SagaxError::BytecodeVerify(
                "unexpected bytecode EOF".to_owned(),
            ));
        }
        let s = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.take_exact(1)?[0])
    }
    fn read_bool(&mut self) -> Result<bool> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            b => Err(SagaxError::BytecodeVerify(format!("bad bool byte {b}"))),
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
            .map_err(|_| SagaxError::BytecodeVerify("non-UTF8 bytecode string".to_owned()))
    }
}

fn read_data_type(r: &mut BcReader<'_>, depth: usize) -> Result<DataType> {
    if depth > 64 {
        return Err(SagaxError::BytecodeVerify("type depth exceeded".to_owned()));
    }
    match r.read_u8()? {
        0 => Ok(DataType::Null),
        1 => Ok(DataType::Bool),
        2 => Ok(DataType::Int64),
        3 => Ok(DataType::Float64),
        4 => Ok(DataType::Timestamp),
        5 => Ok(DataType::String),
        6 => Ok(DataType::Bytes),
        7 => Ok(DataType::Json),
        8 => Ok(DataType::List(Box::new(read_data_type(r, depth + 1)?))),
        9 => Ok(DataType::FixedVector(r.read_u32()?)),
        10 => Ok(DataType::Tuple(read_types(r, depth + 1)?)),
        t => Err(SagaxError::BytecodeVerify(format!("bad DataType {t}"))),
    }
}

fn read_types(r: &mut BcReader<'_>, depth: usize) -> Result<Vec<DataType>> {
    let n = r.read_u16()? as usize;
    let mut out = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        out.push(read_data_type(r, depth + 1)?);
    }
    Ok(out)
}

fn read_fields(r: &mut BcReader<'_>) -> Result<Vec<FieldId>> {
    let n = r.read_u16()? as usize;
    let mut out = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        out.push(FieldId(r.read_u32()?));
    }
    Ok(out)
}

fn read_u16s(r: &mut BcReader<'_>) -> Result<Vec<u16>> {
    let n = r.read_u16()? as usize;
    let mut out = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        out.push(r.read_u16()?);
    }
    Ok(out)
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
        _ => Err(SagaxError::BytecodeVerify(format!("bad BinaryOp {tag}"))),
    }
}

fn decode_expr(r: &mut BcReader<'_>, depth: usize) -> Result<ExprCode> {
    if depth > 64 {
        return Err(SagaxError::BytecodeVerify("expr depth exceeded".to_owned()));
    }
    let num_regs = r.read_u16()?;
    let reg_types = read_types(r, depth)?;
    let count = r.read_u16()? as usize;
    let mut insts = Vec::with_capacity(count.min(1024));
    for _ in 0..count {
        let inst = match r.read_u8()? {
            0 => RegInst::LoadCol {
                dst: RegId(r.read_u16()?),
                col: r.read_u16()?,
            },
            1 => RegInst::LoadParam {
                dst: RegId(r.read_u16()?),
                param: r.read_u16()?,
            },
            2 => RegInst::LoadNull {
                dst: RegId(r.read_u16()?),
                ty: read_data_type(r, depth + 1)?,
            },
            3 => RegInst::FusedColCmpParam {
                dst: RegId(r.read_u16()?),
                col: r.read_u16()?,
                op: read_binary_op(r.read_u8()?)?,
                param: r.read_u16()?,
            },
            4 => RegInst::FusedColCmpCol {
                dst: RegId(r.read_u16()?),
                left_col: r.read_u16()?,
                op: read_binary_op(r.read_u8()?)?,
                right_col: r.read_u16()?,
            },
            5 => RegInst::Binary {
                dst: RegId(r.read_u16()?),
                op: read_binary_op(r.read_u8()?)?,
                left: RegId(r.read_u16()?),
                right: RegId(r.read_u16()?),
            },
            6 => {
                let dst = RegId(r.read_u16()?);
                let op = match r.read_u8()? {
                    0 => UnaryOp::Not,
                    1 => UnaryOp::Neg,
                    2 => UnaryOp::IsNull,
                    3 => UnaryOp::IsNotNull,
                    t => return Err(SagaxError::BytecodeVerify(format!("bad UnaryOp {t}"))),
                };
                let src = RegId(r.read_u16()?);
                RegInst::Unary { dst, op, src }
            }
            7 => {
                let dst = RegId(r.read_u16()?);
                let func = FuncId(r.read_u32()?);
                let ac = r.read_u16()? as usize;
                let mut args = Vec::with_capacity(ac.min(64));
                for _ in 0..ac {
                    args.push(RegId(r.read_u16()?));
                }
                let ret_type = read_data_type(r, depth + 1)?;
                let fallible = r.read_bool()?;
                RegInst::CallDialect {
                    dst,
                    func,
                    args,
                    ret_type,
                    fallible,
                }
            }
            8 => RegInst::InList {
                dst: RegId(r.read_u16()?),
                src: RegId(r.read_u16()?),
                list_param: r.read_u16()?,
            },
            9 => RegInst::Like {
                dst: RegId(r.read_u16()?),
                src: RegId(r.read_u16()?),
                pattern_param: r.read_u16()?,
                case_insensitive: r.read_bool()?,
            },
            10 => {
                let dst = RegId(r.read_u16()?);
                let ac = r.read_u16()? as usize;
                let mut arms = Vec::with_capacity(ac.min(64));
                for _ in 0..ac {
                    let w = decode_expr(r, depth + 1)?;
                    let t = decode_expr(r, depth + 1)?;
                    arms.push((w, t));
                }
                let else_expr = Box::new(decode_expr(r, depth + 1)?);
                let ret_type = read_data_type(r, depth + 1)?;
                RegInst::Case {
                    dst,
                    arms,
                    else_expr,
                    ret_type,
                }
            }
            11 => RegInst::Cast {
                dst: RegId(r.read_u16()?),
                src: RegId(r.read_u16()?),
                target: read_data_type(r, depth + 1)?,
            },
            12 => {
                let dst = RegId(r.read_u16()?);
                let src = RegId(r.read_u16()?);
                let pc = r.read_u16()? as usize;
                let mut path = Vec::with_capacity(pc.min(64));
                for _ in 0..pc {
                    path.push(r.read_str()?);
                }
                RegInst::JsonPath { dst, src, path }
            }
            13 => RegInst::JsonHasKey {
                dst: RegId(r.read_u16()?),
                src: RegId(r.read_u16()?),
                key_param: r.read_u16()?,
            },
            14 => RegInst::JsonContains {
                dst: RegId(r.read_u16()?),
                src: RegId(r.read_u16()?),
                needle_param: r.read_u16()?,
            },
            15 => RegInst::ListPred {
                dst: RegId(r.read_u16()?),
                kind: r.read_u8()?,
                src: RegId(r.read_u16()?),
                item_expr: Box::new(decode_expr(r, depth + 1)?),
            },
            16 => {
                let dst = RegId(r.read_u16()?);
                let metric = match r.read_u8()? {
                    0 => DistanceMetric::Cosine,
                    1 => DistanceMetric::Euclidean,
                    2 => DistanceMetric::Dot,
                    t => {
                        return Err(SagaxError::BytecodeVerify(format!(
                            "bad DistanceMetric {t}"
                        )));
                    }
                };
                RegInst::Distance {
                    dst,
                    metric,
                    left: RegId(r.read_u16()?),
                    right: RegId(r.read_u16()?),
                }
            }
            17 => {
                let dst = RegId(r.read_u16()?);
                let op = read_binary_op(r.read_u8()?)?;
                let lc = r.read_u16()? as usize;
                let mut left = Vec::with_capacity(lc.min(64));
                for _ in 0..lc {
                    left.push(RegId(r.read_u16()?));
                }
                let rc = r.read_u16()? as usize;
                let mut right = Vec::with_capacity(rc.min(64));
                for _ in 0..rc {
                    right.push(RegId(r.read_u16()?));
                }
                let oc = r.read_u16()? as usize;
                let mut orders = Vec::with_capacity(oc.min(64));
                for _ in 0..oc {
                    orders.push((read_sort_dir(r.read_u8()?)?, read_null_order(r.read_u8()?)?));
                }
                RegInst::TupleCmp {
                    dst,
                    op,
                    left,
                    right,
                    orders,
                }
            }
            18 => {
                let dst = RegId(r.read_u16()?);
                let src = RegId(r.read_u16()?);
                let unit = match r.read_u8()? {
                    0 => TimeUnit::Second,
                    1 => TimeUnit::Minute,
                    2 => TimeUnit::Hour,
                    3 => TimeUnit::Day,
                    4 => TimeUnit::Microsecond,
                    5 => TimeUnit::Millisecond,
                    6 => TimeUnit::Week,
                    t => return Err(SagaxError::BytecodeVerify(format!("bad TimeUnit {t}"))),
                };
                let width_param = r.read_u16()?;
                RegInst::TimeBucket {
                    dst,
                    src,
                    unit,
                    width_param,
                }
            }
            19 => RegInst::LogicLazy {
                dst: RegId(r.read_u16()?),
                is_and: r.read_bool()?,
                left: RegId(r.read_u16()?),
                right: Box::new(decode_expr(r, depth + 1)?),
            },
            20 => RegInst::JsonContainedIn {
                dst: RegId(r.read_u16()?),
                src: RegId(r.read_u16()?),
                container_param: r.read_u16()?,
            },
            21 => RegInst::ListAgg {
                dst: RegId(r.read_u16()?),
                src: RegId(r.read_u16()?),
                kind: read_agg_kind(r.read_u8()?)?,
                inner_col: read_opt_u16(r)?,
            },
            tag => return Err(SagaxError::BytecodeVerify(format!("bad RegInst tag {tag}"))),
        };
        insts.push(inst);
    }
    let result_reg = RegId(r.read_u16()?);
    let result_type = read_data_type(r, depth + 1)?;
    let cost = match r.read_u8()? {
        0 => CostClass::Cheap,
        1 => CostClass::Medium,
        2 => CostClass::Expensive,
        c => return Err(SagaxError::BytecodeVerify(format!("bad CostClass {c}"))),
    };
    let fallible = r.read_bool()?;
    Ok(ExprCode {
        num_regs,
        reg_types,
        insts,
        result_reg,
        result_type,
        cost,
        fallible,
    })
}

fn decode_sort_keys(r: &mut BcReader<'_>) -> Result<Vec<BytecodeSortKey>> {
    let n = r.read_u16()? as usize;
    let mut out = Vec::with_capacity(n.min(64));
    for _ in 0..n {
        let expr = decode_expr(r, 0)?;
        let dir = read_sort_dir(r.read_u8()?)?;
        let nulls = read_null_order(r.read_u8()?)?;
        out.push(BytecodeSortKey { expr, dir, nulls });
    }
    Ok(out)
}

fn read_sort_dir(tag: u8) -> Result<SortDir> {
    match tag {
        0 => Ok(SortDir::Asc),
        1 => Ok(SortDir::Desc),
        t => Err(SagaxError::BytecodeVerify(format!("bad SortDir {t}"))),
    }
}

fn read_null_order(tag: u8) -> Result<NullOrder> {
    match tag {
        0 => Ok(NullOrder::NullsFirst),
        1 => Ok(NullOrder::NullsLast),
        t => Err(SagaxError::BytecodeVerify(format!("bad NullOrder {t}"))),
    }
}

fn read_agg_kind(tag: u8) -> Result<AggregateKind> {
    match tag {
        0 => Ok(AggregateKind::Count),
        1 => Ok(AggregateKind::CountDistinct),
        2 => Ok(AggregateKind::Sum),
        3 => Ok(AggregateKind::Avg),
        4 => Ok(AggregateKind::Min),
        5 => Ok(AggregateKind::Max),
        t => Err(SagaxError::BytecodeVerify(format!("bad AggregateKind {t}"))),
    }
}

fn read_opt_u16(r: &mut BcReader<'_>) -> Result<Option<u16>> {
    if r.read_bool()? {
        Ok(Some(r.read_u16()?))
    } else {
        Ok(None)
    }
}

fn decode_join_kind(tag: u8) -> Result<JoinKind> {
    match tag {
        0 => Ok(JoinKind::Inner),
        1 => Ok(JoinKind::Left),
        2 => Ok(JoinKind::Semi),
        3 => Ok(JoinKind::Anti),
        4 => Ok(JoinKind::Right),
        5 => Ok(JoinKind::Full),
        _ => Err(SagaxError::BytecodeVerify(format!("bad JoinKind {tag}"))),
    }
}

fn decode_pipeline(r: &mut BcReader<'_>) -> Result<PipelineCode> {
    let source = match r.read_u8()? {
        0 => PipelineSource::Scan {
            collection: CollectionId(r.read_u32()?),
            projection: read_fields(r)?,
            schema: read_types(r, 0)?,
            pred_cols: read_u16s(r)?,
            out_cols: read_u16s(r)?,
            reverse: r.read_bool()?,
            include_meta: r.read_bool()?,
            limit_param: read_opt_u16(r)?,
        },
        1 => PipelineSource::IndexScan {
            collection: CollectionId(r.read_u32()?),
            index: IndexId(r.read_u32()?),
            key_fields: read_fields(r)?,
            schema: read_types(r, 0)?,
            reverse: r.read_bool()?,
            bound_params: if r.read_bool()? {
                Some((r.read_u16()?, r.read_u16()?))
            } else {
                None
            },
            fetch_docs: r.read_bool()?,
        },
        2 => PipelineSource::KeyLookup {
            collection: CollectionId(r.read_u32()?),
            key_param: r.read_u16()?,
            projection: read_fields(r)?,
            schema: read_types(r, 0)?,
        },
        3 => PipelineSource::HostSource {
            source_id: SourceId(r.read_u32()?),
            schema: read_types(r, 0)?,
            has_score: r.read_bool()?,
        },
        4 => PipelineSource::KeptInput {
            schema: read_types(r, 0)?,
        },
        5 => PipelineSource::BlockingBuffer {
            buf_id: r.read_u16()?,
            schema: read_types(r, 0)?,
        },
        t => {
            return Err(SagaxError::BytecodeVerify(format!(
                "bad PipelineSource {t}"
            )));
        }
    };

    let stage_count = r.read_u16()? as usize;
    let mut stages = Vec::with_capacity(stage_count.min(256));
    for _ in 0..stage_count {
        let stage = match r.read_u8()? {
            0 => {
                let op_index = r.read_u16()?;
                let n = r.read_u16()? as usize;
                let mut predicates = Vec::with_capacity(n.min(64));
                for _ in 0..n {
                    predicates.push(decode_expr(r, 0)?);
                }
                StageOp::Filter {
                    op_index,
                    predicates,
                }
            }
            1 => {
                let op_index = r.read_u16()?;
                let n = r.read_u16()? as usize;
                let mut exprs = Vec::with_capacity(n.min(256));
                for _ in 0..n {
                    exprs.push(decode_expr(r, 0)?);
                }
                StageOp::Project { op_index, exprs }
            }
            2 => StageOp::Limit {
                op_index: r.read_u16()?,
                limit_param: r.read_u16()?,
                offset_param: r.read_u16()?,
            },
            3 => StageOp::LookupJoin {
                op_index: r.read_u16()?,
                right_collection: CollectionId(r.read_u32()?),
                left_key_col: r.read_u16()?,
                right_projection: read_fields(r)?,
                right_schema: read_types(r, 0)?,
                kind: decode_join_kind(r.read_u8()?)?,
            },
            4 => {
                let op_index = r.read_u16()?;
                let table_id = r.read_u16()?;
                let n = r.read_u16()? as usize;
                let mut left_keys = Vec::with_capacity(n.min(64));
                for _ in 0..n {
                    left_keys.push(decode_expr(r, 0)?);
                }
                let on_filter = if r.read_bool()? {
                    Some(decode_expr(r, 0)?)
                } else {
                    None
                };
                let right_schema = read_types(r, 0)?;
                let kind = decode_join_kind(r.read_u8()?)?;
                StageOp::HashJoinProbe {
                    op_index,
                    table_id,
                    left_keys,
                    on_filter,
                    right_schema,
                    kind,
                }
            }
            5 => StageOp::Unnest {
                op_index: r.read_u16()?,
                col_idx: r.read_u16()?,
                mode: match r.read_u8()? {
                    0 => UnnestMode::List,
                    1 => UnnestMode::JsonLeaves,
                    2 => UnnestMode::Tokens,
                    t => return Err(SagaxError::BytecodeVerify(format!("bad UnnestMode {t}"))),
                },
            },
            6 => StageOp::HostStep {
                op_index: r.read_u16()?,
                step_id: HostStepId(r.read_u32()?),
                output_cols: read_types(r, 0)?,
            },
            7 => StageOp::AccessGate {
                op_index: r.read_u16()?,
                id_col: r.read_u16()?,
            },
            t => return Err(SagaxError::BytecodeVerify(format!("bad StageOp {t}"))),
        };
        stages.push(stage);
    }

    let sink = match r.read_u8()? {
        0 => PipelineSink::Emit {
            mode: match r.read_u8()? {
                0 => SinkMode::Rows,
                1 => SinkMode::IndexKeys,
                2 => SinkMode::DocIds,
                t => return Err(SagaxError::BytecodeVerify(format!("bad SinkMode {t}"))),
            },
        },
        1 => PipelineSink::Sort {
            buf_id: r.read_u16()?,
            keys: decode_sort_keys(r)?,
            prefix_sorted_len: r.read_u16()?,
        },
        2 => PipelineSink::TopK {
            buf_id: r.read_u16()?,
            keys: decode_sort_keys(r)?,
            limit_param: r.read_u16()?,
            offset_param: r.read_u16()?,
        },
        3 => {
            let buf_id = r.read_u16()?;
            let gc = r.read_u16()? as usize;
            let mut group_by = Vec::with_capacity(gc.min(64));
            for _ in 0..gc {
                group_by.push(decode_expr(r, 0)?);
            }
            let ac = r.read_u16()? as usize;
            let mut aggs = Vec::with_capacity(ac.min(64));
            for _ in 0..ac {
                let kind = read_agg_kind(r.read_u8()?)?;
                let expr = if r.read_bool()? {
                    Some(decode_expr(r, 0)?)
                } else {
                    None
                };
                let filter = if r.read_bool()? {
                    Some(decode_expr(r, 0)?)
                } else {
                    None
                };
                let output_type = read_data_type(r, 0)?;
                aggs.push(BytecodeAgg {
                    kind,
                    expr,
                    filter,
                    output_type,
                });
            }
            let keep_group_members = r.read_bool()?;
            PipelineSink::Aggregate {
                buf_id,
                group_by,
                aggs,
                keep_group_members,
            }
        }
        4 => {
            let table_id = r.read_u16()?;
            let kc = r.read_u16()? as usize;
            let mut right_keys = Vec::with_capacity(kc.min(64));
            for _ in 0..kc {
                right_keys.push(decode_expr(r, 0)?);
            }
            PipelineSink::HashJoinBuild {
                table_id,
                right_keys,
            }
        }
        5 => PipelineSink::NestJoinChild {
            nest_id: r.read_u16()?,
            child_key: decode_expr(r, 0)?,
            child_sort: decode_sort_keys(r)?,
            child_limit_param: read_opt_u16(r)?,
            child_offset_param: read_opt_u16(r)?,
        },
        6 => PipelineSink::NestJoinParent {
            nest_id: r.read_u16()?,
            buf_id: r.read_u16()?,
            parent_key: decode_expr(r, 0)?,
        },
        7 => PipelineSink::Distinct {
            buf_id: r.read_u16()?,
            key_cols: read_u16s(r)?,
        },
        8 => PipelineSink::SetOpSide {
            set_id: r.read_u16()?,
            buf_id: r.read_u16()?,
            is_left: r.read_bool()?,
            kind: match r.read_u8()? {
                0 => SetOpKind::Union,
                1 => SetOpKind::UnionAll,
                2 => SetOpKind::Intersect,
                3 => SetOpKind::Except,
                t => return Err(SagaxError::BytecodeVerify(format!("bad SetOpKind {t}"))),
            },
        },
        9 => PipelineSink::RankFusionSide {
            rf_id: r.read_u16()?,
            buf_id: r.read_u16()?,
            is_left: r.read_bool()?,
            id_col: r.read_u16()?,
            score_col: r.read_u16()?,
            k_param: r.read_u16()?,
        },
        t => return Err(SagaxError::BytecodeVerify(format!("bad PipelineSink {t}"))),
    };

    let output_schema = read_types(r, 0)?;
    Ok(PipelineCode::new(source, stages, sink, output_schema))
}
