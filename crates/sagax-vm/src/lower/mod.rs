//! Lowers a type-checked [`PlanSpec`] into a verified [`BytecodeProgram`].
//!
//! Cuts pipelines at blocking operators (`Sort`, `TopK`, `Aggregate`, `HashJoin` build,
//! `NestJoin`, `Distinct`, `SetOp`, `RankFusion`), schedules predicate-only staged row
//! decoding before output fields, and selects fused primitives when expressions match.

mod expr;
use expr::{lower_expr, stage_scan_predicates};

use sagax_core::{AggregateKind, BYTECODE_VERSION, Catalog, DataType, Dialect, Result, SagaxError};
use sagax_plan::{
    BinaryOp, Expr, JoinKind, PlanNode, PlanSpec, SinkMode, SortKeySpec, TypeChecker, UnnestMode,
};

/// Lowers the parts of a top-level AND into `out` and reports whether `expr` can return an error.
///
/// An AND evaluates its right side for a NULL left side, while a filter part only sees rows the
/// parts before it kept. A split is therefore kept only where the right side cannot return an
/// error, so the same rows fail as in the written predicate. Each part is lowered once; an AND
/// kept whole is lowered again as a whole. `is_fallible` reads the error flag of a lowered part.
fn flatten_and_conjuncts<L>(
    expr: &Expr,
    lower: &mut dyn FnMut(&Expr) -> Result<L>,
    is_fallible: &dyn Fn(&L) -> bool,
    out: &mut Vec<L>,
) -> Result<bool> {
    match expr {
        Expr::Binary {
            op: BinaryOp::And,
            left,
            right,
        } => {
            let mark = out.len();
            let left_fallible = flatten_and_conjuncts(left, lower, is_fallible, out)?;
            let right_fallible = flatten_and_conjuncts(right, lower, is_fallible, out)?;
            if right_fallible {
                out.truncate(mark);
                out.push(lower(expr)?);
            }
            Ok(left_fallible || right_fallible)
        }
        leaf => {
            let lowered = lower(leaf)?;
            let fallible = is_fallible(&lowered);
            out.push(lowered);
            Ok(fallible)
        }
    }
}

use crate::bytecode::{
    BytecodeAgg, BytecodeProgram, BytecodeSortKey, PipelineCode, PipelineSink, PipelineSource,
    StageOp,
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
        let typed = TypeChecker::check(plan, catalog, dialect)?;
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
        if final_schema != typed.output_schema {
            return Err(SagaxError::InvalidPlan(format!(
                "lowered schema {final_schema:?} differs from checked schema {:?}",
                typed.output_schema
            )));
        }
        ctx.pipelines.push(PipelineCode::new(
            open.source,
            open.stages,
            PipelineSink::Emit { mode: sink_mode },
            final_schema.clone(),
        ));

        let has_access_gate = BytecodeProgram::compute_has_access_gate(&ctx.pipelines);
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
            has_access_gate,
        };
        BytecodeVerifier::verify(&prog)?;
        Ok(prog)
    }
}

pub(super) struct OpenPipeline {
    pub(super) source: PipelineSource,
    pub(super) stages: Vec<StageOp>,
    pub(super) schema: Vec<DataType>,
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

    fn finish_into(
        &mut self,
        mut open: OpenPipeline,
        sink: PipelineSink,
        out_schema: Vec<DataType>,
    ) {
        stage_scan_predicates(&mut open);
        self.pipelines.push(PipelineCode::new(
            open.source,
            open.stages,
            sink,
            out_schema,
        ));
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
                let mut schema =
                    Vec::with_capacity(projection.len() + if *include_meta { 3 } else { 0 });
                for fid in projection {
                    let f = col_schema
                        .field(*fid)
                        .ok_or_else(|| SagaxError::TypeCheck(format!("unknown field {:?}", fid)))?;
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
                        limit_param: None,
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
                    let f = col_schema
                        .field(*fid)
                        .ok_or_else(|| SagaxError::TypeCheck(format!("unknown field {:?}", fid)))?;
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
                    let f = col_schema
                        .field(*fid)
                        .ok_or_else(|| SagaxError::TypeCheck(format!("unknown field {:?}", fid)))?;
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
                let mut lower = |e: &Expr| lower_expr(e, &open.schema, self.params, self.dialect);
                for p in predicates {
                    flatten_and_conjuncts(p, &mut lower, &|c| c.fallible, &mut lowered)?;
                }
                if let Some(StageOp::Filter {
                    predicates: prev, ..
                }) = open.stages.last_mut()
                {
                    prev.extend(lowered);
                } else {
                    let op_index = self.next_op();
                    open.stages.push(StageOp::Filter {
                        op_index,
                        predicates: lowered,
                    });
                }
                Ok(open)
            }
            PlanNode::Project { input, exprs } => {
                let mut open = self.lower_open(input)?;
                let is_identity = exprs.len() == open.schema.len()
                    && exprs
                        .iter()
                        .enumerate()
                        .all(|(i, e)| matches!(e, Expr::Column(c) if usize::from(*c) == i));
                if is_identity {
                    return Ok(open);
                }
                if let Some(StageOp::Project {
                    exprs: prev_exprs, ..
                }) = open.stages.last_mut()
                    && exprs
                        .iter()
                        .all(|e| matches!(e, Expr::Column(c) if usize::from(*c) < prev_exprs.len()))
                {
                    let mut fused = Vec::with_capacity(exprs.len());
                    let mut next_schema = Vec::with_capacity(exprs.len());
                    for e in exprs {
                        let Expr::Column(c) = e else {
                            unreachable!();
                        };
                        let picked = prev_exprs[usize::from(*c)].clone();
                        next_schema.push(picked.result_type.clone());
                        fused.push(picked);
                    }
                    *prev_exprs = fused;
                    open.schema = next_schema;
                    return Ok(open);
                }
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
                if open.stages.is_empty()
                    && let PipelineSource::Scan {
                        limit_param: scan_limit,
                        ..
                    } = &mut open.source
                {
                    *scan_limit = Some(*limit_param);
                }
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
                    out_schema.push(DataType::List(Box::new(DataType::Tuple(
                        open.schema.clone(),
                    ))));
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
                    let f = rcol
                        .field(*fid)
                        .ok_or_else(|| SagaxError::TypeCheck(format!("unknown field {:?}", fid)))?;
                    right_schema.push(f.data_type.clone());
                }
                if matches!(
                    kind,
                    JoinKind::Inner | JoinKind::Left | JoinKind::Right | JoinKind::Full
                ) {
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
                    lkeys.push(lower_expr(
                        lk,
                        &left_open.schema,
                        self.params,
                        self.dialect,
                    )?);
                }
                let mut combined = left_open.schema.clone();
                combined.extend(right_schema.iter().cloned());
                let on_code = on_filter
                    .as_ref()
                    .map(|f| lower_expr(f, &combined, self.params, self.dialect))
                    .transpose()?;
                if matches!(
                    kind,
                    JoinKind::Inner | JoinKind::Left | JoinKind::Right | JoinKind::Full
                ) {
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
                child_offset_param,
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
                        child_offset_param: *child_offset_param,
                    },
                    c_schema.clone(),
                );

                let parent_open = self.lower_open(parent)?;
                let pkey = lower_expr(parent_key, &parent_open.schema, self.params, self.dialect)?;
                let mut out_schema = parent_open.schema.clone();
                out_schema.push(DataType::List(Box::new(DataType::Tuple(c_schema))));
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
                let slot = open.schema.get_mut(idx).ok_or_else(|| {
                    SagaxError::InvalidPlan("Unnest col_idx out of range".to_owned())
                })?;
                *slot = match (mode, &*slot) {
                    (UnnestMode::List, DataType::List(inner)) => (**inner).clone(),
                    (UnnestMode::JsonLeaves, DataType::Json) => DataType::Json,
                    (UnnestMode::Tokens, DataType::String | DataType::Json) => DataType::String,
                    (UnnestMode::Tokens, DataType::List(inner)) if **inner == DataType::String => {
                        DataType::String
                    }
                    (_, other) => {
                        return Err(SagaxError::InvalidPlan(format!(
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
            PlanNode::AccessGate { input, id_col } => {
                let mut open = self.lower_open(input)?;
                let op_index = self.next_op();
                open.stages.push(StageOp::AccessGate {
                    op_index,
                    id_col: *id_col,
                });
                Ok(open)
            }
            PlanNode::Sink { input, .. } => self.lower_open(input),
            other => Err(SagaxError::Unsupported(format!(
                "unsupported plan node: {other:?}"
            ))),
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

#[cfg(test)]
mod tests {
    use super::*;

    fn col(i: u16) -> Expr {
        Expr::Column(i)
    }

    fn and(l: Expr, r: Expr) -> Expr {
        Expr::Binary {
            op: BinaryOp::And,
            left: Box::new(l),
            right: Box::new(r),
        }
    }

    /// Runs the split with `Column(9)` as the only fallible leaf; returns the lowered parts
    /// (as debug strings) and the number of lowering calls.
    fn split(expr: &Expr) -> (Vec<String>, usize) {
        let mut calls = 0;
        let mut out = Vec::new();
        flatten_and_conjuncts(
            expr,
            &mut |e| {
                calls += 1;
                Ok(format!("{e:?}"))
            },
            &|s: &String| s.contains("Column(9)"),
            &mut out,
        )
        .unwrap();
        (out, calls)
    }

    #[test]
    fn infallible_and_chain_lowers_each_part_once() {
        let (out, calls) = split(&and(and(col(1), col(2)), col(3)));
        assert_eq!(calls, 3);
        assert_eq!(
            out,
            [col(1), col(2), col(3)].map(|e| format!("{e:?}")).to_vec()
        );
    }

    #[test]
    fn fallible_right_keeps_and_whole() {
        let whole = and(col(1), col(9));
        let (out, calls) = split(&whole);
        assert_eq!(calls, 3);
        assert_eq!(out, vec![format!("{whole:?}")]);
    }

    #[test]
    fn fallible_inner_left_and_splits_at_outer() {
        let inner = and(col(1), col(9));
        let (out, _) = split(&and(inner.clone(), col(2)));
        assert_eq!(out, vec![format!("{inner:?}"), format!("{:?}", col(2))]);
    }

    #[test]
    fn fallible_inner_right_and_keeps_outer_whole() {
        let whole = and(col(1), and(col(2), col(9)));
        let (out, _) = split(&whole);
        assert_eq!(out, vec![format!("{whole:?}")]);
    }
}
