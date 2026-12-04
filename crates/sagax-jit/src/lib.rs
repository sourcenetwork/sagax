//! Cranelift native code generation tier, helper table, code identity tags,
//! and platform-aware executable memory loader.
//!
//! Native compilation targets the kernel classes where an interpreter is
//! slowest: row-layout decoding, multi-part string/scalar filters, and
//! multi-column key hashing. A plan compiles as one blob of one function per
//! selected stage ([`JitCompiler::compile_plan`]). Every compiled artifact is
//! checked to guarantee zero relocations and zero hardware trap sites before
//! acceptance.

pub mod compiler;
pub mod helpers;
pub mod loader;
pub mod tag;

pub use compiler::{
    CompiledEntry, CompiledKernel, CompiledPlan, JitCompiler, KernelClass, NativeFilterTerm,
    NativeKeyKind, NativeTermKind, StageShape, TaggedDecodeSpec,
};
pub use helpers::{HelperTable, helper_table_digest};
pub use loader::{
    ExecutableMapping, LoadMode, SegmentReservation, probe_load_mode, probe_load_mode_with_reason,
    synchronize_icache,
};
pub use tag::CodeTag;
