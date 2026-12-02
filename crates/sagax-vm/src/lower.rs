//! Lowers a type-checked [`PlanSpec`] into a verified [`BytecodeProgram`].
//!
//! Cuts pipelines at blocking operators (`Sort`, `TopK`, `Aggregate`, `HashJoin` build,
//! `NestJoin`, `Distinct`, `SetOp`, `RankFusion`), schedules predicate-only staged row
//! decoding before output fields, and selects fused primitives when expressions match.

use sagax_core::{
    AggregateKind, BYTECODE_VERSION, Catalog, CostClass, DataType, Dialect, Result, SagaxError,
};
use sagax_plan::{
    BinaryOp, Expr, JoinKind, ListPredKind, PlanNode, PlanSpec, SinkMode, SortKeySpec,
};

use crate::bytecode::{
    BytecodeAgg, BytecodeProgram, BytecodeSortKey, ExprCode, PipelineCode, PipelineSink,
    PipelineSource, RegId, RegInst, StageOp,
};
use crate::verifier::BytecodeVerifier;

/// Plan-to-bytecode compiler.
pub struct PlanLowerer;

impl PlanLowerer {
    /// Lower `plan` into a verified [`BytecodeProgram`].
    pub fn lower(
        plan: &PlanSpec,
        catalog: &dyn Catalog,
        dialect: &dyn Dialect,
    ) -> Result<BytecodeProgram> {
        let mut ctx = LowerCtx {
            catalog,
            dialect,
            params: &plan.param_types,
            pipelines: Vec::new(),
            num_buffers: 0,
            num_join_tables: 0,
            num_nest_states: 0,
            num_set_states: 0,
            num_rf_states: 0,
            num_ops: 0,
        };
        let (sink_mode, root_inner) = match &plan.root {
            PlanNode::Sink { input, mode } => (*mode, input.as_ref()),
            other => (SinkMode::Rows, other),
        };
        let mut open = ctx.lower_open(root_inner)?;
        stage_scan_predicates(&mut open);
        let final_schema = open.schema.clone();
        ctx.pipelines.push(PipelineCode {
            source: open.source,
            stages: open.stages,
            sink: PipelineSink::Emit { mode: sink_mode },
            output_schema: final_schema.clone(),
        });

        let prog = BytecodeProgram {
            version: BYTECODE_VERSION,
            param_types: plan.param_types.clone(),
            pipelines: ctx.pipelines,
            num_buffers: ctx.num_buffers,
            num_join_tables: ctx.num_join_tables,
            num_nest_states: ctx.num_nest_states,
            num_set_states: ctx.num_set_states,
            num_rf_states: ctx.num_rf_states,
            num_ops: ctx.num_ops,
            final_schema,
        };
        BytecodeVerifier::verify(&prog)?;
        Ok(prog)
    }
}

struct OpenPipeline {
    source: PipelineSource,
    stages: Vec<StageOp>,
    schema: Vec<DataType>,
}

struct LowerCtx<'a> {
    catalog: &'a dyn Catalog,
    dialect: &'a dyn Dialect,
    params: &'a [DataType],
    pipelines: Vec<PipelineCode>,
    num_buffers: u16,
    num_join_tables: u16,
    num_nest_states: u16,
    num_set_states: u16,
    num_rf_states: u16,
    num_ops: u16,
}

impl<'a> LowerCtx<'a> {
    fn next_buf(&mut self) -> u16 {
        let id = self.num_buffers;
        self.num_buffers += 1;
        id
    }
    fn next_table(&mut self) -> u16 {
        let id = self.num_join_tables;
        self.num_join_tables += 1;
        id
    }
    fn next_nest(&mut self) -> u16 {
        let id = self.num_nest_states;
        self.num_nest_states += 1;
        id
    }
    fn next_set(&mut self) -> u16 {
        let id = self.num_set_states;
        self.num_set_states += 1;
        id
    }
    fn next_rf(&mut self) -> u16 {
        let id = self.num_rf_states;
        self.num_rf_states += 1;
        id
    }
    fn next_op(&mut self) -> u16 {
        let id = self.num_ops;
        self.num_ops += 1;
        id
    }

    fn finish_into(&mut self, mut open: OpenPipeline, sink: PipelineSink, out_schema: Vec<DataType>) {
        stage_scan_predicates(&mut open);
        self.pipelines.push(PipelineCode {
            source: open.source,
            stages: open.stages,
            sink,
            output_schema: out_schema,
        });
    }

    fn lower_open(&mut self, node: &PlanNode) -> Result<OpenPipeline> {
        match node {
            PlanNode::Scan {
                collection,
                projection,
                reverse,
                include_meta,
            } => {
                let col_schema = self.catalog.collection(*collection).ok_or_else(|| {
                    SagaxError::TypeCheck(format!("unknown collection {:?}", collection))
                })?;
                let mut schema = Vec::with_capacity(
                    projection.len() + if *include_meta { 3 } else { 0 },
                );
                for fid in projection {
                    let f = col_schema.field(*fid).ok_or_else(|| {
                        SagaxError::TypeCheck(format!("unknown field {:?}", fid))
                    })?;
                    schema.push(f.data_type.clone());
                }
                if *include_meta {
                    schema.push(DataType::Bytes);
                    schema.push(DataType::Bool);
                    schema.push(DataType::Int64);
                }
                let all_cols: Vec<u16> = (0..schema.len() as u16).collect();
                Ok(OpenPipeline {
                    source: PipelineSource::Scan {
                        collection: *collection,
                        projection: projection.clone(),
                        schema: schema.clone(),
                        pred_cols: all_cols,
                        out_cols: Vec::new(),
                        reverse: *reverse,
                        include_meta: *include_meta,
                    },
                    stages: Vec::new(),
                    schema,
                })
            }
            PlanNode::IndexScan {
                collection,
                index,
                key_fields,
                reverse,
                bound_params,
                fetch_docs,
            } => {
                let col_schema = self.catalog.collection(*collection).ok_or_else(|| {
                    SagaxError::TypeCheck(format!("unknown collection {:?}", collection))
                })?;
                let mut schema = Vec::with_capacity(key_fields.len());
                for fid in key_fields {
                    let f = col_schema.field(*fid).ok_or_else(|| {
                        SagaxError::TypeCheck(format!("unknown field {:?}", fid))
                    })?;
                    schema.push(f.data_type.clone());
                }
                Ok(OpenPipeline {
                    source: PipelineSource::IndexScan {
                        collection: *collection,
                        index: *index,
                        key_fields: key_fields.clone(),
                        schema: schema.clone(),
                        reverse: *reverse,
                        bound_params: *bound_params,
                        fetch_docs: *fetch_docs,
                    },
                    stages: Vec::new(),
                    schema,
                })
            }
            PlanNode::KeyLookup {
                collection,
                key_param,
                projection,
            } => {
                let col_schema = self.catalog.collection(*collection).ok_or_else(|| {
                    SagaxError::TypeCheck(format!("unknown collection {:?}", collection))
                })?;
                let mut schema = Vec::with_capacity(projection.len());
                for fid in projection {
                    let f = col_schema.field(*fid).ok_or_else(|| {
                        SagaxError::TypeCheck(format!("unknown field {:?}", fid))
                    })?;
                    schema.push(f.data_type.clone());
                }
                Ok(OpenPipeline {
                    source: PipelineSource::KeyLookup {
                        collection: *collection,
                        key_param: *key_param,
                        projection: projection.clone(),
                        schema: schema.clone(),
                    },
                    stages: Vec::new(),
                    schema,
                })
            }
            PlanNode::HostSource {
                source_id,
                schema,
                has_score,
            } => Ok(OpenPipeline {
                source: PipelineSource::HostSource {
                    source_id: *source_id,
                    schema: schema.clone(),
                    has_score: *has_score,
                },
                stages: Vec::new(),
                schema: schema.clone(),
            }),
            PlanNode::KeptInput { schema } => Ok(OpenPipeline {
                source: PipelineSource::KeptInput {
                    schema: schema.clone(),
                },
                stages: Vec::new(),
                schema: schema.clone(),
            }),
            PlanNode::Filter { input, predicates } => {
                let mut open = self.lower_open(input)?;
                let mut lowered = Vec::with_capacity(predicates.len());
                for p in predicates {
                    lowered.push(lower_expr(p, &open.schema, self.params, self.dialect)?);
                }
                let op_index = self.next_op();
                open.stages.push(StageOp::Filter {
                    op_index,
                    predicates: lowered,
                });
                Ok(open)
            }
            PlanNode::Project { input, exprs } => {
                let mut open = self.lower_open(input)?;
                let mut lowered = Vec::with_capacity(exprs.len());
                let mut next_schema = Vec::with_capacity(exprs.len());
                for e in exprs {
                    let ec = lower_expr(e, &open.schema, self.params, self.dialect)?;
                    next_schema.push(ec.result_type.clone());
                    lowered.push(ec);
                }
                let op_index = self.next_op();
                open.stages.push(StageOp::Project {
                    op_index,
                    exprs: lowered,
                });
                open.schema = next_schema;
                Ok(open)
            }
            PlanNode::Limit {
                input,
                limit_param,
                offset_param,
            } => {
                let mut open = self.lower_open(input)?;
                let op_index = self.next_op();
                open.stages.push(StageOp::Limit {
                    op_index,
                    limit_param: *limit_param,
                    offset_param: *offset_param,
                });
                Ok(open)
            }
            PlanNode::Sort {
                input,
                keys,
                prefix_sorted_len,
            } => {
                let open = self.lower_open(input)?;
                let bkeys = self.lower_sort_keys(keys, &open.schema)?;
                let schema = open.schema.clone();
                let buf_id = self.next_buf();
                self.finish_into(
                    open,
                    PipelineSink::Sort {
                        buf_id,
                        keys: bkeys,
                        prefix_sorted_len: *prefix_sorted_len,
                    },
                    schema.clone(),
                );
                Ok(OpenPipeline {
                    source: PipelineSource::BlockingBuffer {
                        buf_id,
                        schema: schema.clone(),
                    },
                    stages: Vec::new(),
                    schema,
                })
            }
            PlanNode::TopK {
                input,
                keys,
                limit_param,
                offset_param,
            } => {
                let open = self.lower_open(input)?;
                let bkeys = self.lower_sort_keys(keys, &open.schema)?;
                let schema = open.schema.clone();
                let buf_id = self.next_buf();
                self.finish_into(
                    open,
                    PipelineSink::TopK {
                        buf_id,
                        keys: bkeys,
                        limit_param: *limit_param,
                        offset_param: *offset_param,
                    },
                    schema.clone(),
                );
                Ok(OpenPipeline {
                    source: PipelineSource::BlockingBuffer {
                        buf_id,
                        schema: schema.clone(),
                    },
                    stages: Vec::new(),
                    schema,
                })
            }
            PlanNode::Aggregate {
                input,
                group_by,
                aggs,
                keep_group_members,
            } => {
                let open = self.lower_open(input)?;
                let mut out_schema = Vec::with_capacity(
                    group_by.len() + aggs.len() + usize::from(*keep_group_members),
                );
                let mut lg = Vec::with_capacity(group_by.len());
                for g in group_by {
                    let eg = lower_expr(g, &open.schema, self.params, self.dialect)?;
                    out_schema.push(eg.result_type.clone());
                    lg.push(eg);
                }
                let mut la = Vec::with_capacity(aggs.len());
                for agg in aggs {
                    let expr = agg
                        .expr
                        .as_ref()
                        .map(|e| lower_expr(e, &open.schema, self.params, self.dialect))
                        .transpose()?;
                    let filter = agg
                        .filter
                        .as_ref()
                        .map(|f| lower_expr(f, &open.schema, self.params, self.dialect))
                        .transpose()?;
                    let output_type = match (agg.kind, &expr) {
                        (AggregateKind::Count | AggregateKind::CountDistinct, _) => DataType::Int64,
                        (AggregateKind::Avg, _) => DataType::Float64,
                        (AggregateKind::Sum | AggregateKind::Min | AggregateKind::Max, Some(e)) => {
                            e.result_type.clone()
                        }
                        _ => DataType::Null,
                    };
                    out_schema.push(output_type.clone());
                    la.push(BytecodeAgg {
                        kind: agg.kind,
                        expr,
                        filter,
                        output_type,
                    });
                }
                if *keep_group_members {
                    out_schema.push(DataType::List(Box::new(DataType::Json)));
                }
                let buf_id = self.next_buf();
                self.finish_into(
                    open,
                    PipelineSink::Aggregate {
                        buf_id,
                        group_by: lg,
                        aggs: la,
                        keep_group_members: *keep_group_members,
                    },
                    out_schema.clone(),
                );
                Ok(OpenPipeline {
                    source: PipelineSource::BlockingBuffer {
                        buf_id,
                        schema: out_schema.clone(),
                    },
                    stages: Vec::new(),
                    schema: out_schema,
                })
            }
            PlanNode::LookupJoin {
                left,
                right_collection,
                left_key_col,
                right_projection,
                kind,
            } => {
                let mut open = self.lower_open(left)?;
                let rcol = self.catalog.collection(*right_collection).ok_or_else(|| {
                    SagaxError::TypeCheck(format!("unknown collection {:?}", right_collection))
                })?;
                let mut right_schema = Vec::with_capacity(right_projection.len());
                for fid in right_projection {
                    let f = rcol.field(*fid).ok_or_else(|| {
                        SagaxError::TypeCheck(format!("unknown field {:?}", fid))
                    })?;
                    right_schema.push(f.data_type.clone());
                }
                if matches!(kind, JoinKind::Inner | JoinKind::Left) {
                    open.schema.extend(right_schema.iter().cloned());
                }
                let op_index = self.next_op();
                open.stages.push(StageOp::LookupJoin {
                    op_index,
                    right_collection: *right_collection,
                    left_key_col: *left_key_col,
                    right_projection: right_projection.clone(),
                    right_schema,
                    kind: *kind,
                });
                Ok(open)
            }
            PlanNode::HashJoin {
                left,
                right,
                left_keys,
                right_keys,
                on_filter,
                kind,
            } => {
                let right_open = self.lower_open(right)?;
                let right_schema = right_open.schema.clone();
                let mut rkeys = Vec::with_capacity(right_keys.len());
                for rk in right_keys {
                    rkeys.push(lower_expr(rk, &right_schema, self.params, self.dialect)?);
                }
                let table_id = self.next_table();
                self.finish_into(
                    right_open,
                    PipelineSink::HashJoinBuild {
                        table_id,
                        right_keys: rkeys,
                    },
                    right_schema.clone(),
                );

                let mut left_open = self.lower_open(left)?;
                let mut lkeys = Vec::with_capacity(left_keys.len());
                for lk in left_keys {
                    lkeys.push(lower_expr(lk, &left_open.schema, self.params, self.dialect)?);
                }
                let mut combined = left_open.schema.clone();
                combined.extend(right_schema.iter().cloned());
                let on_code = on_filter
                    .as_ref()
                    .map(|f| lower_expr(f, &combined, self.params, self.dialect))
                    .transpose()?;
                if matches!(kind, JoinKind::Inner | JoinKind::Left) {
                    left_open.schema = combined;
                }
                let op_index = self.next_op();
                left_open.stages.push(StageOp::HashJoinProbe {
                    op_index,
                    table_id,
                    left_keys: lkeys,
                    on_filter: on_code,
                    right_schema,
                    kind: *kind,
                });
                Ok(left_open)
            }
            PlanNode::NestJoin {
                parent,
                child,
                parent_key,
                child_key,
                child_sort,
                child_limit_param,
            } => {
                let child_open = self.lower_open(child)?;
                let c_schema = child_open.schema.clone();
                let ckey = lower_expr(child_key, &c_schema, self.params, self.dialect)?;
                let csort = self.lower_sort_keys(child_sort, &c_schema)?;
                let nest_id = self.next_nest();
                self.finish_into(
                    child_open,
                    PipelineSink::NestJoinChild {
                        nest_id,
                        child_key: ckey,
                        child_sort: csort,
                        child_limit_param: *child_limit_param,
                    },
                    c_schema,
                );

                let parent_open = self.lower_open(parent)?;
                let pkey = lower_expr(parent_key, &parent_open.schema, self.params, self.dialect)?;
                let mut out_schema = parent_open.schema.clone();
                out_schema.push(DataType::List(Box::new(DataType::Json)));
                let buf_id = self.next_buf();
                self.finish_into(
                    parent_open,
                    PipelineSink::NestJoinParent {
                        nest_id,
                        buf_id,
                        parent_key: pkey,
                    },
                    out_schema.clone(),
                );
                Ok(OpenPipeline {
                    source: PipelineSource::BlockingBuffer {
                        buf_id,
                        schema: out_schema.clone(),
                    },
                    stages: Vec::new(),
                    schema: out_schema,
                })
            }
            PlanNode::Unnest {
                input,
                col_idx,
                mode,
            } => {
                let mut open = self.lower_open(input)?;
                let idx = *col_idx as usize;
                open.schema[idx] = match &open.schema[idx] {
                    DataType::List(inner) => (**inner).clone(),
                    DataType::Json => DataType::Json,
                    other => {
                        return Err(SagaxError::TypeCheck(format!(
                            "Unnest unsupported on {other:?}"
                        )));
                    }
                };
                let op_index = self.next_op();
                open.stages.push(StageOp::Unnest {
                    op_index,
                    col_idx: *col_idx,
                    mode: *mode,
                });
                Ok(open)
            }
            PlanNode::Distinct { input, key_cols } => {
                let open = self.lower_open(input)?;
                let schema = open.schema.clone();
                let buf_id = self.next_buf();
                self.finish_into(
                    open,
                    PipelineSink::Distinct {
                        buf_id,
                        key_cols: key_cols.clone(),
                    },
                    schema.clone(),
                );
                Ok(OpenPipeline {
                    source: PipelineSource::BlockingBuffer {
                        buf_id,
                        schema: schema.clone(),
                    },
                    stages: Vec::new(),
                    schema,
                })
            }
            PlanNode::SetOp { left, right, kind } => {
                let left_open = self.lower_open(left)?;
                let schema = left_open.schema.clone();
                let right_open = self.lower_open(right)?;
                let set_id = self.next_set();
                let buf_id = self.next_buf();
                self.finish_into(
                    left_open,
                    PipelineSink::SetOpSide {
                        set_id,
                        buf_id,
                        is_left: true,
                        kind: *kind,
                    },
                    schema.clone(),
                );
                self.finish_into(
                    right_open,
                    PipelineSink::SetOpSide {
                        set_id,
                        buf_id,
                        is_left: false,
                        kind: *kind,
                    },
                    schema.clone(),
                );
                Ok(OpenPipeline {
                    source: PipelineSource::BlockingBuffer {
                        buf_id,
                        schema: schema.clone(),
                    },
                    stages: Vec::new(),
                    schema,
                })
            }
            PlanNode::RankFusion {
                left,
                right,
                id_col,
                score_col,
                k_param,
            } => {
                let left_open = self.lower_open(left)?;
                let schema = left_open.schema.clone();
                let right_open = self.lower_open(right)?;
                let rf_id = self.next_rf();
                let buf_id = self.next_buf();
                self.finish_into(
                    left_open,
                    PipelineSink::RankFusionSide {
                        rf_id,
                        buf_id,
                        is_left: true,
                        id_col: *id_col,
                        score_col: *score_col,
                        k_param: *k_param,
                    },
                    schema.clone(),
                );
                self.finish_into(
                    right_open,
                    PipelineSink::RankFusionSide {
                        rf_id,
                        buf_id,
                        is_left: false,
                        id_col: *id_col,
                        score_col: *score_col,
                        k_param: *k_param,
                    },
                    schema.clone(),
                );
                Ok(OpenPipeline {
                    source: PipelineSource::BlockingBuffer {
                        buf_id,
                        schema: schema.clone(),
                    },
                    stages: Vec::new(),
                    schema,
                })
            }
            PlanNode::HostStep {
                input,
                step_id,
                output_cols,
            } => {
                let mut open = self.lower_open(input)?;
                open.schema.extend(output_cols.iter().cloned());
                let op_index = self.next_op();
                open.stages.push(StageOp::HostStep {
                    op_index,
                    step_id: *step_id,
                    output_cols: output_cols.clone(),
                });
                Ok(open)
            }
            PlanNode::Sink { input, .. } => self.lower_open(input),
        }
    }

    fn lower_sort_keys(
        &self,
        keys: &[SortKeySpec],
        schema: &[DataType],
    ) -> Result<Vec<BytecodeSortKey>> {
        let mut out = Vec::with_capacity(keys.len());
        for k in keys {
            out.push(BytecodeSortKey {
                expr: lower_expr(&k.expr, schema, self.params, self.dialect)?,
                dir: k.dir,
                nulls: k.nulls,
            });
        }
        Ok(out)
    }
}

/// Partition `Scan` projection into predicate columns (decoded first) and remaining output
/// columns (decoded only for rows surviving the leading `Filter` stage).
fn stage_scan_predicates(open: &mut OpenPipeline) {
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
                        if cty == pty && matches!(cty, DataType::Int64 | DataType::Float64 | DataType::Timestamp) {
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
                        if cty == pty && matches!(cty, DataType::Int64 | DataType::Float64 | DataType::Timestamp) {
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
                    if let (Expr::Column(lc), Expr::Column(rc)) = (left.as_ref(), right.as_ref()) {
                        if self.schema[*lc as usize] == self.schema[*rc as usize] {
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

fn lower_expr(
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
