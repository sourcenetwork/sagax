//! Typed relational and expression intermediate representation.
//!
//! Every literal value is excluded from the IR and replaced by a typed parameter
//! slot index (`u16`). Operator choices (sort direction, aggregate kind, time unit,
//! null placement) are explicit variants so plan shapes remain canonical.

use sagax_core::{
    AggregateKind, CollectionId, DataType, FieldId, FuncId, HostStepId, IndexId, NullOrder,
    SortDir, SourceId,
};

/// Binary operators over typed expressions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum BinaryOp {
    /// Logical conjunction.
    And = 0,
    /// Logical disjunction.
    Or = 1,
    /// Equality with dialect coercion.
    Eq = 2,
    /// Inequality with dialect coercion.
    Ne = 3,
    /// Strict equality without coercion.
    StrictEq = 4,
    /// Less than.
    Lt = 5,
    /// Less than or equal.
    Le = 6,
    /// Greater than.
    Gt = 7,
    /// Greater than or equal.
    Ge = 8,
    /// Addition (`Int64` or `Float64`).
    Add = 9,
    /// Subtraction (`Int64` or `Float64`).
    Sub = 10,
    /// Multiplication (`Int64` or `Float64`).
    Mul = 11,
    /// Checked division (`Int64` checked, `Float64` IEEE).
    Div = 12,
    /// Checked remainder (`Int64` checked, `Float64` IEEE).
    Rem = 13,
    /// Strict inequality without coercion.
    StrictNe = 14,
}

/// Unary operators over typed expressions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum UnaryOp {
    /// Logical negation.
    Not = 0,
    /// Numeric negation.
    Neg = 1,
    /// Null check (`IS NULL`).
    IsNull = 2,
    /// Non-null check (`IS NOT NULL`).
    IsNotNull = 3,
}

/// Quantified list predicate kinds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ListPredKind {
    /// True if at least one list element satisfies the predicate.
    Any = 0,
    /// True if every list element satisfies the predicate.
    All = 1,
    /// True if no list element satisfies the predicate.
    None = 2,
}

/// Vector similarity / distance metrics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum DistanceMetric {
    /// Cosine distance (`1.0 - cosine_similarity`).
    Cosine = 0,
    /// Squared Euclidean (L2^2) or L2 distance.
    Euclidean = 1,
    /// Inner dot product (`dot(a, b)`).
    Dot = 2,
}

/// Time bucketing granularity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum TimeUnit {
    /// Seconds.
    Second = 0,
    /// Minutes.
    Minute = 1,
    /// Hours.
    Hour = 2,
    /// Days.
    Day = 3,
    /// Microseconds.
    Microsecond = 4,
    /// Milliseconds.
    Millisecond = 5,
    /// 7-day weeks.
    Week = 6,
}

/// Typed scalar/vector expression node containing no literal values.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Expr {
    /// Input column at zero-based slot `col`.
    Column(u16),
    /// Parameter slot index whose value is provided at `start`.
    Param(u16),
    /// Typed SQL/JSON null value.
    Null(DataType),
    /// Binary expression.
    Binary {
        /// Operator variant.
        op: BinaryOp,
        /// Left operand.
        left: Box<Expr>,
        /// Right operand.
        right: Box<Expr>,
    },
    /// Unary expression.
    Unary {
        /// Operator variant.
        op: UnaryOp,
        /// Operand.
        expr: Box<Expr>,
    },
    /// Host dialect function call.
    Call {
        /// Registered dialect function identifier.
        func: FuncId,
        /// Argument expressions.
        args: Vec<Expr>,
    },
    /// Membership test against a list parameter slot.
    InList {
        /// Probe expression.
        expr: Box<Expr>,
        /// Parameter slot holding `DataType::List(...)`.
        list_param: u16,
    },
    /// Pattern match against a string parameter slot.
    Like {
        /// Haystack string expression.
        expr: Box<Expr>,
        /// Parameter slot holding pattern string.
        pattern_param: u16,
        /// Whether ASCII case folding applies.
        case_insensitive: bool,
    },
    /// Multi-branch conditional expression.
    Case {
        /// `(condition, value)` arms evaluated in order.
        when_then: Vec<(Expr, Expr)>,
        /// Fallback expression when no condition matches.
        else_expr: Box<Expr>,
    },
    /// Type conversion.
    Cast {
        /// Source expression.
        expr: Box<Expr>,
        /// Destination type.
        target: DataType,
    },
    /// Extract nested path from a `DataType::Json` expression.
    JsonPath {
        /// Target JSON expression.
        expr: Box<Expr>,
        /// Object key / array index path segments.
        path: Vec<String>,
    },
    /// Check whether a JSON object contains the key in `key_param`.
    JsonHasKey {
        /// Target JSON expression.
        expr: Box<Expr>,
        /// Parameter slot holding `DataType::String`.
        key_param: u16,
    },
    /// Structural JSON containment check (`expr @> needle_param`).
    JsonContains {
        /// Target JSON expression.
        expr: Box<Expr>,
        /// Parameter slot holding `DataType::Json`.
        needle_param: u16,
    },
    /// Quantified predicate evaluated with element bound to `Column(0)` inside `item_pred`.
    ListPred {
        /// Quantifier (`Any`, `All`, `None`).
        kind: ListPredKind,
        /// List expression.
        list_expr: Box<Expr>,
        /// Predicate where `Column(0)` refers to the current element.
        item_pred: Box<Expr>,
    },
    /// Vector distance calculation over two `FixedVector(dim)` expressions.
    Distance {
        /// Distance metric.
        metric: DistanceMetric,
        /// Left vector expression.
        left: Box<Expr>,
        /// Right vector expression.
        right: Box<Expr>,
    },
    /// Lexicographic tuple comparison used for cursor pagination (`(a, b) > (p0, p1)`).
    TupleCmp {
        /// Comparison operator (`Lt`, `Le`, `Gt`, `Ge`, `Eq`, `Ne`).
        op: BinaryOp,
        /// Left tuple expressions.
        left: Vec<Expr>,
        /// Right tuple expressions.
        right: Vec<Expr>,
        /// Per-element sort direction & null order (empty defaults to `(Asc, NullsFirst)`).
        orders: Vec<(SortDir, NullOrder)>,
    },
    /// Align a `Timestamp` expression down to a bucket boundary of `width_param * unit`.
    TimeBucket {
        /// Timestamp expression.
        expr: Box<Expr>,
        /// Time unit.
        unit: TimeUnit,
        /// Parameter slot holding positive `Int64` bucket width.
        width_param: u16,
    },
    /// Structural JSON contained-in check (`expr <@ container_param`).
    JsonContainedIn {
        /// Target JSON expression.
        expr: Box<Expr>,
        /// Parameter slot holding container `DataType::Json`.
        container_param: u16,
    },
    /// Scalar aggregate over a list or nested relation/group column (`DataType::List`).
    ListAgg {
        /// List or nested `List(Tuple(...))` expression.
        expr: Box<Expr>,
        /// Aggregate kind (`Count`, `CountDistinct`, `Sum`, `Avg`, `Min`, `Max`).
        kind: AggregateKind,
        /// Optional tuple column index when `expr` is a nested `List(Tuple(...))`.
        inner_col: Option<u16>,
    },
}

/// Sort key specification for `Sort`, `TopK`, and `NestJoin` child ordering.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SortKeySpec {
    /// Expression to sort on.
    pub expr: Expr,
    /// Sort direction.
    pub dir: SortDir,
    /// Null ordering.
    pub nulls: NullOrder,
}

/// Aggregate specification inside [`PlanNode::Aggregate`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AggSpec {
    /// Aggregate kind.
    pub kind: AggregateKind,
    /// Input expression (`None` only for `Count` over `*`).
    pub expr: Option<Expr>,
    /// Optional per-aggregate filter predicate (`FILTER (WHERE ...)`).
    pub filter: Option<Expr>,
}

/// Join semantics shared by `LookupJoin` and `HashJoin`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum JoinKind {
    /// Inner join.
    Inner = 0,
    /// Left outer join.
    Left = 1,
    /// Left semi join (emit left row once if at least one right row matches).
    Semi = 2,
    /// Left anti join (emit left row if no right row matches).
    Anti = 3,
    /// Right outer join.
    Right = 4,
    /// Full outer join.
    Full = 5,
}

/// Unnest source mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum UnnestMode {
    /// Unnest elements of a `DataType::List`.
    List = 0,
    /// Unnest leaf values of a `DataType::Json`.
    JsonLeaves = 1,
    /// Unnest whitespace/punctuation tokens of a `DataType::String` or `DataType::List(String)`.
    Tokens = 2,
}

/// Set operation variants.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SetOpKind {
    /// Distinct union.
    Union = 0,
    /// Multiset union preserving duplicates.
    UnionAll = 1,
    /// Distinct intersection.
    Intersect = 2,
    /// Distinct set difference (`left - right`).
    Except = 3,
}

/// Output sink contract mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SinkMode {
    /// Emit materialized or streamed result rows.
    Rows = 0,
    /// Emit index key entries (`key`, `doc_id`).
    IndexKeys = 1,
    /// Emit matching document identifiers only (targets for update/delete/GC).
    DocIds = 2,
}

/// Relational operator node in a `sagax` query plan.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PlanNode {
    /// Full or bounded collection scan yielding projected fields (and optional `_doc_id`, `_deleted`, `_version`).
    Scan {
        /// Target collection.
        collection: CollectionId,
        /// Projected fields (decoder decodes filter fields first, output fields for survivors).
        projection: Vec<FieldId>,
        /// Scan direction (`true` for reverse scan).
        reverse: bool,
        /// Append `(_doc_id: Bytes, _deleted: Bool, _version: Int64)` metadata columns.
        include_meta: bool,
    },
    /// Secondary/ordered index scan yielding key fields (and optionally fetching full documents).
    IndexScan {
        /// Base collection.
        collection: CollectionId,
        /// Index to scan.
        index: IndexId,
        /// Key fields read from the index key layout.
        key_fields: Vec<FieldId>,
        /// Reverse scan direction.
        reverse: bool,
        /// Optional `(lower_bound_param, upper_bound_param)` slots.
        bound_params: Option<(u16, u16)>,
        /// True when base document lookup (`NeedKeys`) is needed for non-covering columns.
        fetch_docs: bool,
    },
    /// Direct point lookup by key list parameter slot (`Bytes` or `List(Bytes)`).
    KeyLookup {
        /// Base collection.
        collection: CollectionId,
        /// Parameter slot containing key(s) to look up.
        key_param: u16,
        /// Fields to decode from fetched documents.
        projection: Vec<FieldId>,
    },
    /// Host-produced row/column stream (time travel, BM25 postings, external ranked results).
    HostSource {
        /// Host source identifier.
        source_id: SourceId,
        /// Output schema columns produced by the host source.
        schema: Vec<DataType>,
        /// True if the last column is a host-computed score (`Float64`).
        has_score: bool,
    },
    /// Direct row input handed by the host for kept plans (subscriptions, event gates, index upkeep).
    KeptInput {
        /// Schema of the rows handed directly into `start` / `resume`.
        schema: Vec<DataType>,
    },
    /// Conjunctive filter predicates evaluated over vectors with adaptive reordering.
    Filter {
        /// Upstream plan node.
        input: Box<PlanNode>,
        /// Conjunctive filter parts.
        predicates: Vec<Expr>,
    },
    /// Column projection and scalar computation.
    Project {
        /// Upstream plan node.
        input: Box<PlanNode>,
        /// Projected output expressions.
        exprs: Vec<Expr>,
    },
    /// Streaming limit and offset bound by parameter slots.
    Limit {
        /// Upstream plan node.
        input: Box<PlanNode>,
        /// `Int64` parameter slot for limit (`< 0` means unlimited).
        limit_param: u16,
        /// `Int64` parameter slot for offset (`<= 0` means zero).
        offset_param: u16,
    },
    /// Blocking sort on normalized byte keys with optional spill and already-ordered prefix length.
    Sort {
        /// Upstream plan node.
        input: Box<PlanNode>,
        /// Ordered sort keys.
        keys: Vec<SortKeySpec>,
        /// Number of leading `keys` already ordered by an upstream index scan.
        prefix_sorted_len: u16,
    },
    /// Bounded top-k sort using a heap bounded by `limit + offset`.
    TopK {
        /// Upstream plan node.
        input: Box<PlanNode>,
        /// Ordered sort keys.
        keys: Vec<SortKeySpec>,
        /// `Int64` parameter slot for `limit`.
        limit_param: u16,
        /// `Int64` parameter slot for `offset`.
        offset_param: u16,
    },
    /// Ungrouped or grouped aggregation with optional `_group` nested member retention.
    Aggregate {
        /// Upstream plan node.
        input: Box<PlanNode>,
        /// Grouping key expressions (empty for ungrouped aggregate).
        group_by: Vec<Expr>,
        /// Aggregate specifications.
        aggs: Vec<AggSpec>,
        /// Keep group member rows as a nested list column (`_group`).
        keep_group_members: bool,
    },
    /// Keyed lookup join issuing one batched `NeedKeys` per parent chunk.
    LookupJoin {
        /// Parent (probe) side.
        left: Box<PlanNode>,
        /// Target child collection.
        right_collection: CollectionId,
        /// Column index on `left` holding lookup key (`Bytes` or `String`).
        left_key_col: u16,
        /// Fields to project from `right_collection`.
        right_projection: Vec<FieldId>,
        /// Join kind (`Inner`, `Left`, `Semi`, `Anti`).
        kind: JoinKind,
    },
    /// In-memory / spilled hash join between two plan branches.
    HashJoin {
        /// Left (probe) side.
        left: Box<PlanNode>,
        /// Right (build) side.
        right: Box<PlanNode>,
        /// Left equijoin key expressions.
        left_keys: Vec<Expr>,
        /// Right equijoin key expressions.
        right_keys: Vec<Expr>,
        /// Optional residual `ON` predicate over combined columns.
        on_filter: Option<Expr>,
        /// Join kind (`Inner`, `Left`, `Semi`, `Anti`).
        kind: JoinKind,
    },
    /// Nested parent-children join emitting a nested list column per parent row.
    NestJoin {
        /// Parent branch.
        parent: Box<PlanNode>,
        /// Child branch.
        child: Box<PlanNode>,
        /// Join key expression evaluated on parent rows.
        parent_key: Expr,
        /// Join key expression evaluated on child rows.
        child_key: Expr,
        /// Ordering applied to each parent's child list.
        child_sort: Vec<SortKeySpec>,
        /// Optional per-parent child limit parameter slot.
        child_limit_param: Option<u16>,
        /// Optional per-parent child offset parameter slot.
        child_offset_param: Option<u16>,
    },
    /// Explode a list or JSON value column into multiple rows.
    Unnest {
        /// Upstream plan node.
        input: Box<PlanNode>,
        /// Column index to unnest.
        col_idx: u16,
        /// Unnest mode (`List` or `JsonLeaves`).
        mode: UnnestMode,
    },
    /// Deduplicate rows by selected key columns.
    Distinct {
        /// Upstream plan node.
        input: Box<PlanNode>,
        /// Columns forming the distinct key (empty means whole row).
        key_cols: Vec<u16>,
    },
    /// Relational set operation (`Union`, `UnionAll`, `Intersect`, `Except`).
    SetOp {
        /// Left branch.
        left: Box<PlanNode>,
        /// Right branch.
        right: Box<PlanNode>,
        /// Set operation variant.
        kind: SetOpKind,
    },
    /// Reciprocal rank fusion across two ranked streams.
    RankFusion {
        /// First ranked branch.
        left: Box<PlanNode>,
        /// Second ranked branch.
        right: Box<PlanNode>,
        /// Document ID column index in both branches.
        id_col: u16,
        /// Score column index in both branches (`Float64`).
        score_col: u16,
        /// `Int64` RRF `k` constant parameter slot.
        k_param: u16,
    },
    /// Host per-page step (access check, lens migration, tokenizer).
    HostStep {
        /// Upstream plan node.
        input: Box<PlanNode>,
        /// Registered host step identifier.
        step_id: HostStepId,
        /// Schema of columns added/replaced by the host step.
        output_cols: Vec<DataType>,
    },
    /// Zero-copy bitmask access control gate over a row-identifier column (`Int64`, e.g. `_version` / short ID).
    ///
    /// Carries no identity or policy parameters so one compiled plan is shared across all callers.
    ///
    /// # Lookup-join (`NeedKeys`) contract
    ///
    /// Rows returned by the host in `ResumeInput::Keys` for the right (inner) side of a
    /// [`PlanNode::LookupJoin`] are **not** automatically filtered by an `AccessGate` placed on
    /// the left (outer) scan:
    /// - For `Semi` and `Anti` joins (which do not project right-side columns) and `Left`/`Full`
    ///   outer joins (where filtering above the join would drop unmatched left rows with `NULL`
    ///   right IDs), the host **must** pre-filter the `NeedKeys` answer before returning it.
    /// - For `Inner` joins, the host may either pre-filter `NeedKeys` answers or place an
    ///   additional `AccessGate` above the `LookupJoin` over the joined row's right-side
    ///   identifier column.
    AccessGate {
        /// Upstream plan node.
        input: Box<PlanNode>,
        /// Column index in `input` holding the `Int64` row identifier passed to the host mask evaluator.
        id_col: u16,
    },
    /// Explicit terminal sink node.
    Sink {
        /// Upstream plan node.
        input: Box<PlanNode>,
        /// Target sink mode.
        mode: SinkMode,
    },
}

/// Complete typed query plan specification: parameter types + root operator tree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanSpec {
    /// Expected runtime parameter types indexed by parameter slot `0..param_types.len()`.
    pub param_types: Vec<DataType>,
    /// Root relational operator node.
    pub root: PlanNode,
}
