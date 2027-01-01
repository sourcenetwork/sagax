//! Platform-independent register bytecode, structural verifier, plan lowerer,
//! vectorized interpreter, blocking spill operators, and resumable effect driver.
//!
//! Bytecode contains only slot indices and target-independent opcodes so `.sgax`
//! records produce identical digests on every architecture.

pub mod blocking;
pub mod bytecode;
pub mod driver;
pub mod gate;
mod group_table;
pub mod handle;
mod hash_key;
pub mod interpreter;
pub mod lower;
pub mod state;
pub mod verifier;

pub use bytecode::{
    BytecodeAgg, BytecodeProgram, ExprCode, PipelineCode, PipelineSink, PipelineSource, RegId,
    RegInst, StageOp,
};
pub use driver::{
    AccessGateMode, AccessMaskRequest, DEFAULT_WORKSPACE_RETAINED_BYTES, DocIdSink, DriverEnv,
    DriverScratch, HostStepRequest, KeySink, KeysRequest, MemoryRowSink, PageRequest,
    PipelineDriver, ResumeInput, RowSink, SinkStatus, Step, eval_single_row_filter,
    eval_single_row_filter_with, eval_single_row_filter_with_access, input_form, walk_shape_of,
};
pub use handle::Shared;
pub use lower::PlanLowerer;
pub use state::{NativeHooks, PipelineState};
pub use verifier::BytecodeVerifier;
