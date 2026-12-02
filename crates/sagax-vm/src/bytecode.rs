//! Target-independent register bytecode representation and canonical serialization.
//!
//! All register and parameter references use `u16` slot numbers rather than byte
//! offsets or pointer-sized integers, guaranteeing byte-for-byte identity across
//! x86_64, aarch64, macOS, iOS, and wasm32.

use sagax_core::{
    AggregateKind, BYTECODE_VERSION, CollectionId, CostClass, DataType, FieldId, FuncId,
    HostStepId, IndexId, NullOrder, Result, SagaxError, SortDir, SourceId,
};
use sagax_plan::{
    BinaryOp, DistanceMetric, JoinKind, SetOpKind, SinkMode, TimeUnit, UnaryOp, UnnestMode,
};

/// Virtual register index within an expression evaluation frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RegId(pub u16);

/// Single register-machine instruction inside [`ExprCode`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RegInst {
    /// Copy input column `col` into `dst`.
    LoadCol {
        /// Destination register.
        dst: RegId,
        /// Input column slot.
        col: u16,
    },
    /// Broadcast parameter `param` across active chunk rows into `dst`.
    LoadParam {
        /// Destination register.
        dst: RegId,
        /// Parameter slot index.
        param: u16,
    },
    /// Fill `dst` with typed null values.
    LoadNull {
        /// Destination register.
        dst: RegId,
        /// Value type.
        ty: DataType,
    },
    /// Fused SIMD-ready comparison `col <op> param` producing `Bool` register `dst`.
    FusedColCmpParam {
        /// Destination `Bool` register.
        dst: RegId,
        /// Input column index.
        col: u16,
        /// Comparison operator.
        op: BinaryOp,
        /// Parameter slot index.
        param: u16,
    },
    /// Fused comparison between two input columns `left_col <op> right_col`.
    FusedColCmpCol {
        /// Destination `Bool` register.
        dst: RegId,
        /// Left input column.
        left_col: u16,
        /// Comparison operator.
        op: BinaryOp,
        /// Right input column.
        right_col: u16,
    },
    /// Binary operation `dst = left <op> right`.
    Binary {
        /// Destination register.
        dst: RegId,
        /// Operator.
        op: BinaryOp,
        /// Left register.
        left: RegId,
        /// Right register.
        right: RegId,
    },
    /// Unary operation `dst = <op> src`.
    Unary {
        /// Destination register.
        dst: RegId,
        /// Operator.
        op: UnaryOp,
        /// Source register.
        src: RegId,
    },
    /// Invoke host dialect function over registers `args`.
    CallDialect {
        /// Destination register.
        dst: RegId,
        /// Dialect function identifier.
        func: FuncId,
        /// Argument registers.
        args: Vec<RegId>,
        /// Output data type.
        ret_type: DataType,
        /// True if call can fail on bad rows.
        fallible: bool,
    },
    /// List membership `src IN params[list_param]`.
    InList {
        /// Destination `Bool` register.
        dst: RegId,
        /// Probe register.
        src: RegId,
        /// List parameter slot.
        list_param: u16,
    },
    /// SQL LIKE match `src LIKE params[pattern_param]`.
    Like {
        /// Destination `Bool` register.
        dst: RegId,
        /// Haystack string register.
        src: RegId,
        /// Pattern parameter slot.
        pattern_param: u16,
        /// Case sensitivity flag.
        case_insensitive: bool,
    },
    /// Multi-branch conditional expression.
    Case {
        /// Destination register.
        dst: RegId,
        /// `(condition_reg, value_reg)` pairs.
        arms: Vec<(RegId, RegId)>,
        /// Default value register.
        else_reg: RegId,
        /// Output type.
        ret_type: DataType,
    },
    /// Cast register `src` to `target`.
    Cast {
        /// Destination register.
        dst: RegId,
        /// Source register.
        src: RegId,
        /// Destination type.
        target: DataType,
    },
    /// Extract nested path from JSON register `src`.
    JsonPath {
        /// Destination `Json` register.
        dst: RegId,
        /// Source `Json` register.
        src: RegId,
        /// Path segments.
        path: Vec<String>,
    },
    /// Check JSON object key existence.
    JsonHasKey {
        /// Destination `Bool` register.
        dst: RegId,
        /// Source `Json` register.
        src: RegId,
        /// Key parameter slot.
        key_param: u16,
    },
    /// Check JSON structural containment.
    JsonContains {
        /// Destination `Bool` register.
        dst: RegId,
        /// Source `Json` register.
        src: RegId,
        /// Needle parameter slot.
        needle_param: u16,
    },
    /// Quantified predicate over a `List` register using compiled sub-expression `item_expr`.
    ListPred {
        /// Destination `Bool` register.
        dst: RegId,
        /// Quantifier (`0=Any`, `1=All`, `2=None`).
        kind: u8,
        /// Source list register.
        src: RegId,
        /// Sub-expression evaluated with `Column(0)` bound to each element.
        item_expr: Box<ExprCode>,
    },
    /// Vector distance `dst = metric(left, right)`.
    Distance {
        /// Destination `Float64` register.
        dst: RegId,
        /// Distance metric.
        metric: DistanceMetric,
        /// Left `FixedVector` register.
        left: RegId,
        /// Right `FixedVector` register.
        right: RegId,
    },
    /// Lexicographic tuple comparison.
    TupleCmp {
        /// Destination `Bool` register.
        dst: RegId,
        /// Comparison operator.
        op: BinaryOp,
        /// Left registers.
        left: Vec<RegId>,
        /// Right registers.
        right: Vec<RegId>,
    },
    /// Time bucket alignment.
    TimeBucket {
        /// Destination `Timestamp` register.
        dst: RegId,
        /// Source `Timestamp` register.
        src: RegId,
        /// Bucket unit.
        unit: TimeUnit,
        /// Width parameter slot.
        width_param: u16,
    },
}

/// Self-contained compiled expression producing its result in `result_reg`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExprCode {
    /// Total virtual registers allocated by this expression (`0..num_regs`).
    pub num_regs: u16,
    /// Register types matching `0..num_regs`.
    pub reg_types: Vec<DataType>,
    /// Linear instruction list.
    pub insts: Vec<RegInst>,
    /// Final output register.
    pub result_reg: RegId,
    /// Output type.
    pub result_type: DataType,
    /// Declared cost hint for adaptive predicate reordering.
    pub cost: CostClass,
    /// True if evaluating this expression can raise a row-level execution error.
    pub fallible: bool,
}

/// Source descriptor opening a pipeline.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PipelineSource {
    /// Collection scan with staged predicate vs output field split.
    Scan {
        /// Target collection.
        collection: CollectionId,
        /// Full projection list (`predicate_indices` + `output_indices`).
        projection: Vec<FieldId>,
        /// Projected column types.
        schema: Vec<DataType>,
        /// Column indices inside `projection` needed before the first filter.
        pred_cols: Vec<u16>,
        /// Remaining output column indices decoded only for surviving rows.
        out_cols: Vec<u16>,
        /// Reverse scan direction.
        reverse: bool,
        /// Append `(_doc_id, _deleted, _version)`.
        include_meta: bool,
    },
    /// Ordered index scan.
    IndexScan {
        /// Target collection.
        collection: CollectionId,
        /// Target index.
        index: IndexId,
        /// Key fields read from the index key.
        key_fields: Vec<FieldId>,
        /// Output schema.
        schema: Vec<DataType>,
        /// Reverse scan direction.
        reverse: bool,
        /// Optional `(lower_param, upper_param)`.
        bound_params: Option<(u16, u16)>,
        /// Fetch full documents via `NeedKeys` if non-covering.
        fetch_docs: bool,
    },
    /// Direct point lookup by key parameter.
    KeyLookup {
        /// Target collection.
        collection: CollectionId,
        /// Parameter slot holding key(s).
        key_param: u16,
        /// Projected fields.
        projection: Vec<FieldId>,
        /// Output schema.
        schema: Vec<DataType>,
    },
    /// Host-produced source (time travel, postings scan, ranked list).
    HostSource {
        /// Host source id.
        source_id: SourceId,
        /// Output schema.
        schema: Vec<DataType>,
        /// Score column present.
        has_score: bool,
    },
    /// Direct rows passed by the host into `start` / `resume` for kept plans.
    KeptInput {
        /// Input schema.
        schema: Vec<DataType>,
    },
    /// Read rows from an upstream blocking buffer `buf_id`.
    BlockingBuffer {
        /// Buffer slot index produced by an earlier pipeline.
        buf_id: u16,
        /// Schema of rows in the buffer.
        schema: Vec<DataType>,
    },
}

impl PipelineSource {
    /// Output column types emitted by this source.
    pub fn schema(&self) -> &[DataType] {
        match self {
            Self::Scan { schema, .. }
            | Self::IndexScan { schema, .. }
            | Self::KeyLookup { schema, .. }
            | Self::HostSource { schema, .. }
            | Self::KeptInput { schema }
            | Self::BlockingBuffer { schema, .. } => schema,
        }
    }
}

/// Sort key lowered into bytecode.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BytecodeSortKey {
    /// Key expression.
    pub expr: ExprCode,
    /// Sort direction.
    pub dir: SortDir,
    /// Null ordering.
    pub nulls: NullOrder,
}

/// Aggregate lowered into bytecode.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BytecodeAgg {
    /// Aggregate kind.
    pub kind: AggregateKind,
    /// Optional input expression (`None` for `COUNT(*)`).
    pub expr: Option<ExprCode>,
    /// Optional per-aggregate `FILTER` predicate.
    pub filter: Option<ExprCode>,
    /// Output type.
    pub output_type: DataType,
}

/// Streaming stage operator inside a pipeline.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StageOp {
    /// Conjunctive filter stage supporting adaptive predicate reordering.
    Filter {
        /// Operator counter index.
        op_index: u16,
        /// Conjunctive predicates.
        predicates: Vec<ExprCode>,
    },
    /// Column projection computing new output columns.
    Project {
        /// Operator counter index.
        op_index: u16,
        /// Output expressions.
        exprs: Vec<ExprCode>,
    },
    /// Streaming limit and offset.
    Limit {
        /// Operator counter index.
        op_index: u16,
        /// Limit parameter slot.
        limit_param: u16,
        /// Offset parameter slot.
        offset_param: u16,
    },
    /// Keyed lookup join via batched `NeedKeys`.
    LookupJoin {
        /// Operator counter index.
        op_index: u16,
        /// Right collection id.
        right_collection: CollectionId,
        /// Left join key column.
        left_key_col: u16,
        /// Projected fields from right collection.
        right_projection: Vec<FieldId>,
        /// Right projected field types.
        right_schema: Vec<DataType>,
        /// Join kind.
        kind: JoinKind,
    },
    /// Probe against a hash table built by an earlier pipeline (`table_id`).
    HashJoinProbe {
        /// Operator counter index.
        op_index: u16,
        /// Build-side table identifier.
        table_id: u16,
        /// Left key expressions.
        left_keys: Vec<ExprCode>,
        /// Residual ON predicate over combined columns.
        on_filter: Option<ExprCode>,
        /// Right schema.
        right_schema: Vec<DataType>,
        /// Join kind.
        kind: JoinKind,
    },
    /// Explode list or JSON leaves column.
    Unnest {
        /// Operator counter index.
        op_index: u16,
        /// Column index to explode.
        col_idx: u16,
        /// Mode.
        mode: UnnestMode,
    },
    /// Host per-page step (ACP, lens migration, tokenizer).
    HostStep {
        /// Operator counter index.
        op_index: u16,
        /// Step identifier.
        step_id: HostStepId,
        /// Appended output column types.
        output_cols: Vec<DataType>,
    },
}

/// Terminal action of a pipeline.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PipelineSink {
    /// Emit rows directly to the host [`crate::RowSink`].
    Emit {
        /// Output sink mode.
        mode: SinkMode,
    },
    /// Materialize rows into blocking buffer `buf_id` sorted by `keys`.
    Sort {
        /// Destination buffer id.
        buf_id: u16,
        /// Sort keys.
        keys: Vec<BytecodeSortKey>,
        /// Leading keys already ordered upstream.
        prefix_sorted_len: u16,
    },
    /// Materialize bounded top-k rows into blocking buffer `buf_id`.
    TopK {
        /// Destination buffer id.
        buf_id: u16,
        /// Sort keys.
        keys: Vec<BytecodeSortKey>,
        /// Limit parameter slot.
        limit_param: u16,
        /// Offset parameter slot.
        offset_param: u16,
    },
    /// Feed grouped/ungrouped hash aggregation into blocking buffer `buf_id`.
    Aggregate {
        /// Destination buffer id.
        buf_id: u16,
        /// Grouping key expressions.
        group_by: Vec<ExprCode>,
        /// Aggregates.
        aggs: Vec<BytecodeAgg>,
        /// Keep group members as nested list column.
        keep_group_members: bool,
    },
    /// Build hash table `table_id` from all rows of this pipeline.
    HashJoinBuild {
        /// Target hash table slot.
        table_id: u16,
        /// Right equijoin keys.
        right_keys: Vec<ExprCode>,
    },
    /// Materialize nested join child stream keyed by `child_key` into `nest_id`.
    NestJoinChild {
        /// Target nest join state id.
        nest_id: u16,
        /// Child key expression.
        child_key: ExprCode,
        /// Child sort keys.
        child_sort: Vec<BytecodeSortKey>,
        /// Optional child limit parameter slot.
        child_limit_param: Option<u16>,
    },
    /// Emit parent rows joined against `nest_id` child map into `buf_id`.
    NestJoinParent {
        /// Source nest join state id.
        nest_id: u16,
        /// Output blocking buffer id (or final emit if direct).
        buf_id: u16,
        /// Parent key expression.
        parent_key: ExprCode,
    },
    /// Deduplicate rows by `key_cols` into `buf_id`.
    Distinct {
        /// Output blocking buffer id.
        buf_id: u16,
        /// Key columns (empty = whole row).
        key_cols: Vec<u16>,
    },
    /// Feed left or right side of a set operation into `set_id` / `buf_id`.
    SetOpSide {
        /// Set op state id.
        set_id: u16,
        /// Output blocking buffer id (materialized when right side finishes).
        buf_id: u16,
        /// `true` for left branch, `false` for right branch.
        is_left: bool,
        /// Set operation variant.
        kind: SetOpKind,
    },
    /// Feed left or right ranked branch of reciprocal rank fusion.
    RankFusionSide {
        /// Rank fusion state id.
        rf_id: u16,
        /// Output buffer id.
        buf_id: u16,
        /// `true` for left branch, `false` for right branch.
        is_left: bool,
        /// Document ID column index.
        id_col: u16,
        /// Score column index.
        score_col: u16,
        /// `k` constant parameter slot.
        k_param: u16,
    },
}

/// Single lowered streaming pipeline.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PipelineCode {
    /// Pipeline source.
    pub source: PipelineSource,
    /// Ordered streaming stages.
    pub stages: Vec<StageOp>,
    /// Pipeline terminal sink.
    pub sink: PipelineSink,
    /// Schema reaching the sink.
    pub output_schema: Vec<DataType>,
}

/// Complete compiled bytecode program stored in cache records and `.sgax` segments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BytecodeProgram {
    /// Bytecode format version (must match [`BYTECODE_VERSION`]).
    pub version: u32,
    /// Declared parameter types.
    pub param_types: Vec<DataType>,
    /// Ordered pipelines executed sequentially (build/blocking pipelines precede probe/consumer pipelines).
    pub pipelines: Vec<PipelineCode>,
    /// Total blocking buffers allocated across pipelines.
    pub num_buffers: u16,
    /// Total hash join tables allocated.
    pub num_join_tables: u16,
    /// Total nest join states allocated.
    pub num_nest_states: u16,
    /// Total set operation states allocated.
    pub num_set_states: u16,
    /// Total rank fusion states allocated.
    pub num_rf_states: u16,
    /// Total operator counter slots.
    pub num_ops: u16,
    /// Final output schema of the last pipeline.
    pub final_schema: Vec<DataType>,
}

const BC_MAGIC: [u8; 4] = *b"SGBC";

impl BytecodeProgram {
    /// Serialize this program into canonical target-independent bytes.
    pub fn encode(&self, out: &mut Vec<u8>) -> Result<()> {
        out.clear();
        out.extend_from_slice(&BC_MAGIC);
        out.extend_from_slice(&self.version.to_le_bytes());
        write_types(out, &self.param_types)?;
        write_u16_len(out, self.pipelines.len())?;
        for p in &self.pipelines {
            encode_pipeline(out, p)?;
        }
        write_u16(out, self.num_buffers);
        write_u16(out, self.num_join_tables);
        write_u16(out, self.num_nest_states);
        write_u16(out, self.num_set_states);
        write_u16(out, self.num_rf_states);
        write_u16(out, self.num_ops);
        write_types(out, &self.final_schema)?;
        Ok(())
    }

    /// Deserialize a [`BytecodeProgram`] from bytes, checking framing and version bounds.
    pub fn decode(bytes: &[u8]) -> Result<Self> {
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
        Ok(Self {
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
        })
    }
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
    }
    Ok(())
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
                else_reg,
                ret_type,
            } => {
                out.push(10);
                write_u16(out, dst.0);
                write_u16_len(out, arms.len())?;
                for (w, t) in arms {
                    write_u16(out, w.0);
                    write_u16(out, t.0);
                }
                write_u16(out, else_reg.0);
                write_data_type(out, ret_type)?;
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
        } => {
            out.push(0);
            write_u32(out, collection.0);
            write_fields(out, projection)?;
            write_types(out, schema)?;
            write_u16s(out, pred_cols)?;
            write_u16s(out, out_cols)?;
            out.push(u8::from(*reverse));
            out.push(u8::from(*include_meta));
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
        } => {
            out.push(5);
            write_u16(out, *nest_id);
            encode_expr(out, child_key)?;
            encode_sort_keys(out, child_sort)?;
            match child_limit_param {
                Some(p) => {
                    out.push(1);
                    write_u16(out, *p);
                }
                None => out.push(0),
            }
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
            return Err(SagaxError::BytecodeVerify("unexpected bytecode EOF".to_owned()));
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
                    arms.push((RegId(r.read_u16()?), RegId(r.read_u16()?)));
                }
                let else_reg = RegId(r.read_u16()?);
                let ret_type = read_data_type(r, depth + 1)?;
                RegInst::Case {
                    dst,
                    arms,
                    else_reg,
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
                RegInst::TupleCmp {
                    dst,
                    op,
                    left,
                    right,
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
        let dir = match r.read_u8()? {
            0 => SortDir::Asc,
            1 => SortDir::Desc,
            t => return Err(SagaxError::BytecodeVerify(format!("bad SortDir {t}"))),
        };
        let nulls = match r.read_u8()? {
            0 => NullOrder::NullsFirst,
            1 => NullOrder::NullsLast,
            t => return Err(SagaxError::BytecodeVerify(format!("bad NullOrder {t}"))),
        };
        out.push(BytecodeSortKey { expr, dir, nulls });
    }
    Ok(out)
}

fn decode_join_kind(tag: u8) -> Result<JoinKind> {
    match tag {
        0 => Ok(JoinKind::Inner),
        1 => Ok(JoinKind::Left),
        2 => Ok(JoinKind::Semi),
        3 => Ok(JoinKind::Anti),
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
                    t => return Err(SagaxError::BytecodeVerify(format!("bad UnnestMode {t}"))),
                },
            },
            6 => StageOp::HostStep {
                op_index: r.read_u16()?,
                step_id: HostStepId(r.read_u32()?),
                output_cols: read_types(r, 0)?,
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
                let kind = match r.read_u8()? {
                    0 => AggregateKind::Count,
                    1 => AggregateKind::CountDistinct,
                    2 => AggregateKind::Sum,
                    3 => AggregateKind::Avg,
                    4 => AggregateKind::Min,
                    5 => AggregateKind::Max,
                    t => {
                        return Err(SagaxError::BytecodeVerify(format!(
                            "bad AggregateKind {t}"
                        )));
                    }
                };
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
            child_limit_param: if r.read_bool()? {
                Some(r.read_u16()?)
            } else {
                None
            },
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
    Ok(PipelineCode {
        source,
        stages,
        sink,
        output_schema,
    })
}
