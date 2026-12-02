//! Typed relational query plans, canonical binary encoding, plan keys, type checking,
//! and the row-at-a-time reference evaluator.
//!
//! A plan contains no literal argument values; every value is a typed parameter slot
//! (`Expr::Param(slot)`). The canonical plan builder writes the byte key directly into
//! a worker's scratch buffer in a single pass so cache hits allocate and copy nothing.

pub mod builder;
pub mod checker;
pub mod ir;
pub mod key;
pub mod reference;

pub use builder::{CanonicalPlanRef, PlanBuilder, decode_plan, encode_plan};
pub use checker::{TypeChecker, TypedPlanInfo};
pub use ir::{
    AggSpec, BinaryOp, DistanceMetric, Expr, JoinKind, ListPredKind, PlanNode, PlanSpec, SetOpKind,
    SinkMode, SortKeySpec, TimeUnit, UnaryOp, UnnestMode,
};
pub use key::{PLAN_KEY_HEADER_LEN, PlanKey};
pub use reference::{ReferenceEvaluator, ReferenceHost, tokenize_text};
