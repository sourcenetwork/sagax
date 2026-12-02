//! Cranelift native code generation tier, helper table, code identity tags,
//! and platform-aware executable memory loader.
//!
//! Native compilation targets the three kernel classes where an interpreter is
//! slowest: row-layout decoding, multi-part string/scalar filters, and
//! multi-column key hashing. Every compiled artifact is checked to guarantee
//! zero relocations and zero hardware trap sites before acceptance.

pub mod compiler;
pub mod helpers;
pub mod loader;
pub mod tag;

pub use compiler::{CompiledKernel, JitCompiler, KernelClass, NativeFilterTerm};
pub use helpers::{HelperTable, helper_table_digest};
pub use loader::{ExecutableMapping, LoadMode, probe_load_mode, synchronize_icache};
pub use tag::CodeTag;
