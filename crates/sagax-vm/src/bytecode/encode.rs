//! Canonical bytecode serializer.

use sagax_core::{DataType, FieldId, Result, SagaxError};

use super::{
    BC_MAGIC, BytecodeProgram, BytecodeSortKey, ExprCode, PipelineCode, PipelineSink,
    PipelineSource, RegInst, StageOp,
};

pub(super) fn encode_program(prog: &BytecodeProgram, out: &mut Vec<u8>) -> Result<()> {
    out.clear();
    out.extend_from_slice(&BC_MAGIC);
    out.extend_from_slice(&prog.version.to_le_bytes());
    write_types(out, &prog.param_types)?;
    write_u16_len(out, prog.pipelines.len())?;
    for p in &prog.pipelines {
        encode_pipeline(out, p)?;
    }
    write_u16(out, prog.num_buffers);
    write_u16(out, prog.num_join_tables);
    write_u16(out, prog.num_nest_states);
    write_u16(out, prog.num_set_states);
    write_u16(out, prog.num_rf_states);
    write_u16(out, prog.num_ops);
    write_types(out, &prog.final_schema)?;
    Ok(())
}

fn write_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn write_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn write_u16_len(out: &mut Vec<u8>, len: usize) -> Result<()> {
    let v = u16::try_from(len)
        .map_err(|_| SagaxError::BytecodeVerify("length exceeds u16::MAX".to_owned()))?;
    write_u16(out, v);
    Ok(())
}

fn write_str(out: &mut Vec<u8>, s: &str) -> Result<()> {
    let len = u32::try_from(s.len())
        .map_err(|_| SagaxError::BytecodeVerify("string exceeds u32::MAX".to_owned()))?;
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
        DataType::Tuple(fields) => {
            out.push(10);
            write_types(out, fields)?;
        }
    }
    Ok(())
}

fn write_opt_u16(out: &mut Vec<u8>, v: Option<u16>) {
    match v {
        Some(p) => {
            out.push(1);
            write_u16(out, p);
        }
        None => out.push(0),
    }
}

fn write_types(out: &mut Vec<u8>, tys: &[DataType]) -> Result<()> {
    write_u16_len(out, tys.len())?;
    for t in tys {
        write_data_type(out, t)?;
    }
    Ok(())
}

fn write_fields(out: &mut Vec<u8>, fields: &[FieldId]) -> Result<()> {
    write_u16_len(out, fields.len())?;
    for f in fields {
        write_u32(out, f.0);
    }
    Ok(())
}

fn write_u16s(out: &mut Vec<u8>, vals: &[u16]) -> Result<()> {
    write_u16_len(out, vals.len())?;
    for v in vals {
        write_u16(out, *v);
    }
    Ok(())
}

fn encode_expr(out: &mut Vec<u8>, e: &ExprCode) -> Result<()> {
    write_u16(out, e.num_regs);
    write_types(out, &e.reg_types)?;
    write_u16_len(out, e.insts.len())?;
    for inst in &e.insts {
        match inst {
            RegInst::LoadCol { dst, col } => {
                out.push(0);
                write_u16(out, dst.0);
                write_u16(out, *col);
            }
            RegInst::LoadParam { dst, param } => {
                out.push(1);
                write_u16(out, dst.0);
                write_u16(out, *param);
            }
            RegInst::LoadNull { dst, ty } => {
                out.push(2);
                write_u16(out, dst.0);
                write_data_type(out, ty)?;
            }
            RegInst::FusedColCmpParam {
                dst,
                col,
                op,
                param,
            } => {
                out.push(3);
                write_u16(out, dst.0);
                write_u16(out, *col);
                out.push(*op as u8);
                write_u16(out, *param);
            }
            RegInst::FusedColCmpCol {
                dst,
                left_col,
                op,
                right_col,
            } => {
                out.push(4);
                write_u16(out, dst.0);
                write_u16(out, *left_col);
                out.push(*op as u8);
                write_u16(out, *right_col);
            }
            RegInst::Binary {
                dst,
                op,
                left,
                right,
            } => {
                out.push(5);
                write_u16(out, dst.0);
                out.push(*op as u8);
                write_u16(out, left.0);
                write_u16(out, right.0);
            }
            RegInst::Unary { dst, op, src } => {
                out.push(6);
                write_u16(out, dst.0);
                out.push(*op as u8);
                write_u16(out, src.0);
            }
            RegInst::CallDialect {
                dst,
                func,
                args,
                ret_type,
                fallible,
            } => {
                out.push(7);
                write_u16(out, dst.0);
                write_u32(out, func.0);
                write_u16_len(out, args.len())?;
                for a in args {
                    write_u16(out, a.0);
                }
                write_data_type(out, ret_type)?;
                out.push(u8::from(*fallible));
            }
            RegInst::InList {
                dst,
                src,
                list_param,
            } => {
                out.push(8);
                write_u16(out, dst.0);
                write_u16(out, src.0);
                write_u16(out, *list_param);
            }
            RegInst::Like {
                dst,
                src,
                pattern_param,
                case_insensitive,
            } => {
                out.push(9);
                write_u16(out, dst.0);
                write_u16(out, src.0);
                write_u16(out, *pattern_param);
                out.push(u8::from(*case_insensitive));
            }
            RegInst::Case {
                dst,
                arms,
                else_expr,
                ret_type,
            } => {
                out.push(10);
                write_u16(out, dst.0);
                write_u16_len(out, arms.len())?;
                for (w, t) in arms {
                    encode_expr(out, w)?;
                    encode_expr(out, t)?;
                }
                encode_expr(out, else_expr)?;
                write_data_type(out, ret_type)?;
            }
            RegInst::LogicLazy {
                dst,
                is_and,
                left,
                right,
            } => {
                out.push(19);
                write_u16(out, dst.0);
                out.push(u8::from(*is_and));
                write_u16(out, left.0);
                encode_expr(out, right)?;
            }
            RegInst::JsonContainedIn {
                dst,
                src,
                container_param,
            } => {
                out.push(20);
                write_u16(out, dst.0);
                write_u16(out, src.0);
                write_u16(out, *container_param);
            }
            RegInst::ListAgg {
                dst,
                src,
                kind,
                inner_col,
            } => {
                out.push(21);
                write_u16(out, dst.0);
                write_u16(out, src.0);
                out.push(*kind as u8);
                write_opt_u16(out, *inner_col);
            }
            RegInst::Cast { dst, src, target } => {
                out.push(11);
                write_u16(out, dst.0);
                write_u16(out, src.0);
                write_data_type(out, target)?;
            }
            RegInst::JsonPath { dst, src, path } => {
                out.push(12);
                write_u16(out, dst.0);
                write_u16(out, src.0);
                write_u16_len(out, path.len())?;
                for seg in path {
                    write_str(out, seg)?;
                }
            }
            RegInst::JsonHasKey {
                dst,
                src,
                key_param,
            } => {
                out.push(13);
                write_u16(out, dst.0);
                write_u16(out, src.0);
                write_u16(out, *key_param);
            }
            RegInst::JsonContains {
                dst,
                src,
                needle_param,
            } => {
                out.push(14);
                write_u16(out, dst.0);
                write_u16(out, src.0);
                write_u16(out, *needle_param);
            }
            RegInst::ListPred {
                dst,
                kind,
                src,
                item_expr,
            } => {
                out.push(15);
                write_u16(out, dst.0);
                out.push(*kind);
                write_u16(out, src.0);
                encode_expr(out, item_expr)?;
            }
            RegInst::Distance {
                dst,
                metric,
                left,
                right,
            } => {
                out.push(16);
                write_u16(out, dst.0);
                out.push(*metric as u8);
                write_u16(out, left.0);
                write_u16(out, right.0);
            }
            RegInst::TupleCmp {
                dst,
                op,
                left,
                right,
                orders,
            } => {
                out.push(17);
                write_u16(out, dst.0);
                out.push(*op as u8);
                write_u16_len(out, left.len())?;
                for r in left {
                    write_u16(out, r.0);
                }
                write_u16_len(out, right.len())?;
                for r in right {
                    write_u16(out, r.0);
                }
                write_u16_len(out, orders.len())?;
                for (dir, nulls) in orders {
                    out.push(*dir as u8);
                    out.push(*nulls as u8);
                }
            }
            RegInst::TimeBucket {
                dst,
                src,
                unit,
                width_param,
            } => {
                out.push(18);
                write_u16(out, dst.0);
                write_u16(out, src.0);
                out.push(*unit as u8);
                write_u16(out, *width_param);
            }
        }
    }
    write_u16(out, e.result_reg.0);
    write_data_type(out, &e.result_type)?;
    out.push(e.cost as u8);
    out.push(u8::from(e.fallible));
    Ok(())
}

fn encode_sort_keys(out: &mut Vec<u8>, keys: &[BytecodeSortKey]) -> Result<()> {
    write_u16_len(out, keys.len())?;
    for k in keys {
        encode_expr(out, &k.expr)?;
        out.push(k.dir as u8);
        out.push(k.nulls as u8);
    }
    Ok(())
}

fn encode_pipeline(out: &mut Vec<u8>, p: &PipelineCode) -> Result<()> {
    match &p.source {
        PipelineSource::Scan {
            collection,
            projection,
            schema,
            pred_cols,
            out_cols,
            reverse,
            include_meta,
            limit_param,
        } => {
            out.push(0);
            write_u32(out, collection.0);
            write_fields(out, projection)?;
            write_types(out, schema)?;
            write_u16s(out, pred_cols)?;
            write_u16s(out, out_cols)?;
            out.push(u8::from(*reverse));
            out.push(u8::from(*include_meta));
            write_opt_u16(out, *limit_param);
        }
        PipelineSource::IndexScan {
            collection,
            index,
            key_fields,
            schema,
            reverse,
            bound_params,
            fetch_docs,
        } => {
            out.push(1);
            write_u32(out, collection.0);
            write_u32(out, index.0);
            write_fields(out, key_fields)?;
            write_types(out, schema)?;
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
        PipelineSource::KeyLookup {
            collection,
            key_param,
            projection,
            schema,
        } => {
            out.push(2);
            write_u32(out, collection.0);
            write_u16(out, *key_param);
            write_fields(out, projection)?;
            write_types(out, schema)?;
        }
        PipelineSource::HostSource {
            source_id,
            schema,
            has_score,
        } => {
            out.push(3);
            write_u32(out, source_id.0);
            write_types(out, schema)?;
            out.push(u8::from(*has_score));
        }
        PipelineSource::KeptInput { schema } => {
            out.push(4);
            write_types(out, schema)?;
        }
        PipelineSource::BlockingBuffer { buf_id, schema } => {
            out.push(5);
            write_u16(out, *buf_id);
            write_types(out, schema)?;
        }
    }

    write_u16_len(out, p.stages.len())?;
    for st in &p.stages {
        match st {
            StageOp::Filter {
                op_index,
                predicates,
            } => {
                out.push(0);
                write_u16(out, *op_index);
                write_u16_len(out, predicates.len())?;
                for pr in predicates {
                    encode_expr(out, pr)?;
                }
            }
            StageOp::Project { op_index, exprs } => {
                out.push(1);
                write_u16(out, *op_index);
                write_u16_len(out, exprs.len())?;
                for e in exprs {
                    encode_expr(out, e)?;
                }
            }
            StageOp::Limit {
                op_index,
                limit_param,
                offset_param,
            } => {
                out.push(2);
                write_u16(out, *op_index);
                write_u16(out, *limit_param);
                write_u16(out, *offset_param);
            }
            StageOp::LookupJoin {
                op_index,
                right_collection,
                left_key_col,
                right_projection,
                right_schema,
                kind,
            } => {
                out.push(3);
                write_u16(out, *op_index);
                write_u32(out, right_collection.0);
                write_u16(out, *left_key_col);
                write_fields(out, right_projection)?;
                write_types(out, right_schema)?;
                out.push(*kind as u8);
            }
            StageOp::HashJoinProbe {
                op_index,
                table_id,
                left_keys,
                on_filter,
                right_schema,
                kind,
            } => {
                out.push(4);
                write_u16(out, *op_index);
                write_u16(out, *table_id);
                write_u16_len(out, left_keys.len())?;
                for lk in left_keys {
                    encode_expr(out, lk)?;
                }
                match on_filter {
                    Some(f) => {
                        out.push(1);
                        encode_expr(out, f)?;
                    }
                    None => out.push(0),
                }
                write_types(out, right_schema)?;
                out.push(*kind as u8);
            }
            StageOp::Unnest {
                op_index,
                col_idx,
                mode,
            } => {
                out.push(5);
                write_u16(out, *op_index);
                write_u16(out, *col_idx);
                out.push(*mode as u8);
            }
            StageOp::HostStep {
                op_index,
                step_id,
                output_cols,
            } => {
                out.push(6);
                write_u16(out, *op_index);
                write_u32(out, step_id.0);
                write_types(out, output_cols)?;
            }
            StageOp::AccessGate { op_index, id_col } => {
                out.push(7);
                write_u16(out, *op_index);
                write_u16(out, *id_col);
            }
        }
    }

    match &p.sink {
        PipelineSink::Emit { mode } => {
            out.push(0);
            out.push(*mode as u8);
        }
        PipelineSink::Sort {
            buf_id,
            keys,
            prefix_sorted_len,
        } => {
            out.push(1);
            write_u16(out, *buf_id);
            encode_sort_keys(out, keys)?;
            write_u16(out, *prefix_sorted_len);
        }
        PipelineSink::TopK {
            buf_id,
            keys,
            limit_param,
            offset_param,
        } => {
            out.push(2);
            write_u16(out, *buf_id);
            encode_sort_keys(out, keys)?;
            write_u16(out, *limit_param);
            write_u16(out, *offset_param);
        }
        PipelineSink::Aggregate {
            buf_id,
            group_by,
            aggs,
            keep_group_members,
        } => {
            out.push(3);
            write_u16(out, *buf_id);
            write_u16_len(out, group_by.len())?;
            for g in group_by {
                encode_expr(out, g)?;
            }
            write_u16_len(out, aggs.len())?;
            for a in aggs {
                out.push(a.kind as u8);
                match &a.expr {
                    Some(e) => {
                        out.push(1);
                        encode_expr(out, e)?;
                    }
                    None => out.push(0),
                }
                match &a.filter {
                    Some(f) => {
                        out.push(1);
                        encode_expr(out, f)?;
                    }
                    None => out.push(0),
                }
                write_data_type(out, &a.output_type)?;
            }
            out.push(u8::from(*keep_group_members));
        }
        PipelineSink::HashJoinBuild {
            table_id,
            right_keys,
        } => {
            out.push(4);
            write_u16(out, *table_id);
            write_u16_len(out, right_keys.len())?;
            for k in right_keys {
                encode_expr(out, k)?;
            }
        }
        PipelineSink::NestJoinChild {
            nest_id,
            child_key,
            child_sort,
            child_limit_param,
            child_offset_param,
        } => {
            out.push(5);
            write_u16(out, *nest_id);
            encode_expr(out, child_key)?;
            encode_sort_keys(out, child_sort)?;
            write_opt_u16(out, *child_limit_param);
            write_opt_u16(out, *child_offset_param);
        }
        PipelineSink::NestJoinParent {
            nest_id,
            buf_id,
            parent_key,
        } => {
            out.push(6);
            write_u16(out, *nest_id);
            write_u16(out, *buf_id);
            encode_expr(out, parent_key)?;
        }
        PipelineSink::Distinct { buf_id, key_cols } => {
            out.push(7);
            write_u16(out, *buf_id);
            write_u16s(out, key_cols)?;
        }
        PipelineSink::SetOpSide {
            set_id,
            buf_id,
            is_left,
            kind,
        } => {
            out.push(8);
            write_u16(out, *set_id);
            write_u16(out, *buf_id);
            out.push(u8::from(*is_left));
            out.push(*kind as u8);
        }
        PipelineSink::RankFusionSide {
            rf_id,
            buf_id,
            is_left,
            id_col,
            score_col,
            k_param,
        } => {
            out.push(9);
            write_u16(out, *rf_id);
            write_u16(out, *buf_id);
            out.push(u8::from(*is_left));
            write_u16(out, *id_col);
            write_u16(out, *score_col);
            write_u16(out, *k_param);
        }
    }

    write_types(out, &p.output_schema)?;
    Ok(())
}
