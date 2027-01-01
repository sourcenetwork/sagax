//! Target-independent register bytecode representation and canonical serialization.
//!
//! All register and parameter references use `u16` slot numbers rather than byte
//! offsets or pointer-sized integers, guaranteeing byte-for-byte identity across
//! x86_64, aarch64, macOS, iOS, and wasm32.

use std::borrow::Cow;

use sagax_core::{
    AggregateKind, CollectionId, CostClass, DataType, FieldId, FuncId, HostStepId, IndexId,
    NullOrder, Result, SortDir, SourceId,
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
    /// Multi-branch conditional expression with lazily evaluated arms.
    ///
    /// Each `(condition, value)` pair is a self-contained sub-expression over the same
    /// input columns; a value (or later condition) is evaluated only for rows that
    /// reach it, so untaken fallible branches never raise errors.
    Case {
        /// Destination register.
        dst: RegId,
        /// `(condition, value)` sub-expression pairs.
        arms: Vec<(ExprCode, ExprCode)>,
        /// Default value sub-expression.
        else_expr: Box<ExprCode>,
        /// Output type.
        ret_type: DataType,
    },
    /// Short-circuit `AND` / `OR` whose right side is evaluated only for undecided rows.
    LogicLazy {
        /// Destination `Bool` register.
        dst: RegId,
        /// `true` for `AND`, `false` for `OR`.
        is_and: bool,
        /// Left `Bool` register.
        left: RegId,
        /// Right sub-expression over the same input columns.
        right: Box<ExprCode>,
    },
    /// JSON containment `container_param @> src`.
    JsonContainedIn {
        /// Destination `Bool` register.
        dst: RegId,
        /// Source `Json` register.
        src: RegId,
        /// Container parameter slot.
        container_param: u16,
    },
    /// Scalar aggregate over a list register.
    ListAgg {
        /// Destination register.
        dst: RegId,
        /// Source `List` register.
        src: RegId,
        /// Aggregate kind.
        kind: AggregateKind,
        /// Optional tuple column when the list holds tuple rows.
        inner_col: Option<u16>,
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
        /// Per-element `(direction, null order)`; empty means `(Asc, NullsFirst)`.
        orders: Vec<(SortDir, NullOrder)>,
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
        /// Optional pushed-down row limit parameter slot (scan stops after this many rows).
        limit_param: Option<u16>,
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
#[non_exhaustive]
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
    /// Zero-copy bitmask access control gate over an `Int64` row-identifier column.
    AccessGate {
        /// Operator counter index.
        op_index: u16,
        /// Column index holding the `Int64` row identifier.
        id_col: u16,
    },
}

impl StageOp {
    /// The operator counter of the stage: the index its counters and its native entry go by.
    pub fn op_index(&self) -> u16 {
        match self {
            Self::Filter { op_index, .. }
            | Self::Project { op_index, .. }
            | Self::Limit { op_index, .. }
            | Self::LookupJoin { op_index, .. }
            | Self::HashJoinProbe { op_index, .. }
            | Self::Unnest { op_index, .. }
            | Self::HostStep { op_index, .. }
            | Self::AccessGate { op_index, .. } => *op_index,
        }
    }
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
        /// Optional child offset parameter slot.
        child_offset_param: Option<u16>,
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
    /// Stage index of a scan-level `_version` [`StageOp::AccessGate`] reachable without crossing
    /// a `Limit`, join, unnest, host step, or fallible expression, if any.
    pub pre_mask_skip_gate: Option<usize>,
    /// Whether this pipeline contains any [`StageOp::Limit`] stage.
    pub has_limit: bool,
}

impl PipelineCode {
    /// Construct a [`PipelineCode`] with its derived metadata populated.
    pub fn new(
        source: PipelineSource,
        stages: Vec<StageOp>,
        sink: PipelineSink,
        output_schema: Vec<DataType>,
    ) -> Self {
        let pre_mask_skip_gate = Self::compute_pre_mask_skip_gate(&source, &stages);
        let has_limit = stages.iter().any(|s| matches!(s, StageOp::Limit { .. }));
        Self {
            source,
            stages,
            sink,
            output_schema,
            pre_mask_skip_gate,
            has_limit,
        }
    }

    /// Compute the stage index of a scan-level `_version` [`StageOp::AccessGate`] that a
    /// [`crate::ResumeInput::MaskedPage`] may skip in `Filter` mode.
    pub fn compute_pre_mask_skip_gate(
        source: &PipelineSource,
        stages: &[StageOp],
    ) -> Option<usize> {
        let mut version_col: Option<u16> = match source {
            PipelineSource::Scan {
                projection,
                include_meta: true,
                ..
            } => projection
                .len()
                .checked_add(2)
                .and_then(|idx| u16::try_from(idx).ok()),
            _ => None,
        };
        version_col?;

        for (idx, stage) in stages.iter().enumerate() {
            match stage {
                StageOp::Filter { predicates, .. } => {
                    if predicates.iter().any(|p| p.fallible) {
                        break;
                    }
                }
                StageOp::Project { exprs, .. } => {
                    if exprs.iter().any(|e| e.fallible) {
                        break;
                    }
                    version_col = version_col.and_then(|v| {
                        exprs
                            .iter()
                            .position(|e| {
                                matches!(
                                    e.insts.as_slice(),
                                    [RegInst::LoadCol { dst, col }]
                                        if *dst == e.result_reg && *col == v
                                )
                            })
                            .and_then(|pos| u16::try_from(pos).ok())
                    });
                    version_col?;
                }
                StageOp::AccessGate { id_col, .. } => {
                    if version_col == Some(*id_col) {
                        return Some(idx);
                    }
                }
                StageOp::Limit { .. }
                | StageOp::LookupJoin { .. }
                | StageOp::HashJoinProbe { .. }
                | StageOp::Unnest { .. }
                | StageOp::HostStep { .. } => break,
            }
        }

        None
    }
}

/// Complete compiled bytecode program stored in cache records and `.sgax` segments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BytecodeProgram {
    /// Bytecode format version (must match [`sagax_core::BYTECODE_VERSION`]).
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
    /// Whether any pipeline contains a [`StageOp::AccessGate`].
    pub has_access_gate: bool,
}

/// The type an [`StageOp::Unnest`] of `mode` gives the exploded column of type `ty`, or `None`
/// when the mode does not apply to that type. The one definition of the pairing: the verifier
/// rejects `None`, the driver's pooled stage schemas keep the input type for it.
pub(crate) fn unnest_output_type(mode: UnnestMode, ty: &DataType) -> Option<Cow<'_, DataType>> {
    match (mode, ty) {
        (UnnestMode::List, DataType::List(inner)) => Some(Cow::Borrowed(&**inner)),
        (UnnestMode::JsonLeaves, DataType::Json) => Some(Cow::Borrowed(ty)),
        (UnnestMode::Tokens, DataType::String | DataType::Json) => {
            Some(Cow::Owned(DataType::String))
        }
        (UnnestMode::Tokens, DataType::List(inner)) if **inner == DataType::String => {
            Some(Cow::Owned(DataType::String))
        }
        _ => None,
    }
}

mod decode;
mod encode;

pub(super) const BC_MAGIC: [u8; 4] = *b"SGBC";

impl BytecodeProgram {
    /// Serialize this program into canonical target-independent bytes.
    pub fn encode(&self, out: &mut Vec<u8>) -> Result<()> {
        encode::encode_program(self, out)
    }

    /// Deserialize a [`BytecodeProgram`] from bytes, checking framing and version bounds.
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        decode::decode_program(bytes)
    }

    /// Per-pipeline sequence of [`StageOp::AccessGate`] `id_col` values. Used to verify that
    /// imported bytecode preserves every access gate declared by its plan.
    pub fn gate_signature(&self) -> Vec<Vec<u16>> {
        self.pipelines
            .iter()
            .map(|p| {
                p.stages
                    .iter()
                    .filter_map(|s| match s {
                        StageOp::AccessGate { id_col, .. } => Some(*id_col),
                        _ => None,
                    })
                    .collect()
            })
            .collect()
    }

    /// Whether any pipeline in `pipelines` contains a [`StageOp::AccessGate`].
    pub(crate) fn compute_has_access_gate(pipelines: &[PipelineCode]) -> bool {
        pipelines.iter().any(|p| {
            p.stages
                .iter()
                .any(|s| matches!(s, StageOp::AccessGate { .. }))
        })
    }

    /// The key under which the generated decode of pipeline `pipe_idx` is selected, loaded and
    /// looked up: a decode has no operator of its own, so each pipeline gets a key past every
    /// operator index (`num_ops + pipe_idx`), which no stage entry uses and no other pipeline
    /// shares. `None` when the key does not fit, and that pipeline decodes in the interpreter.
    pub fn decode_key(&self, pipe_idx: usize) -> Option<u16> {
        u16::try_from(usize::from(self.num_ops).checked_add(pipe_idx)?).ok()
    }
}

#[cfg(test)]
mod unnest_tests {
    use super::*;

    #[test]
    fn unnest_output_type_pairs() {
        let list = DataType::List(Box::new(DataType::Int64));
        assert_eq!(
            unnest_output_type(UnnestMode::List, &list).as_deref(),
            Some(&DataType::Int64)
        );
        assert_eq!(
            unnest_output_type(UnnestMode::JsonLeaves, &DataType::Json).as_deref(),
            Some(&DataType::Json)
        );
        assert_eq!(
            unnest_output_type(UnnestMode::Tokens, &DataType::Json).as_deref(),
            Some(&DataType::String)
        );
        assert!(unnest_output_type(UnnestMode::JsonLeaves, &list).is_none());
        assert!(unnest_output_type(UnnestMode::List, &DataType::Int64).is_none());
    }
}
