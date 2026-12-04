//! Cranelift 0.138.0 kernel compiler with mandatory zero-relocation and zero-trap-site checks.

mod decode;
mod filter;
mod hash;

use sagax_core::{Result, SagaxError};
use sagax_plan::BinaryOp;

use crate::tag::CodeTag;

#[cfg(feature = "jit")]
thread_local! {
    /// `Some(_)` while [`JitCompiler::with_ir_digest`] runs on this thread; holds the digest once
    /// the compile reaches the code generator.
    static IR_DIGEST: std::cell::Cell<Option<Option<[u8; 32]>>> = const { std::cell::Cell::new(None) };
}

/// Kernel class targeted by the native tier (the three hotspots where interpretation lags).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum KernelClass {
    /// Compiled fixed/varint row decode kernel for a declared collection layout.
    LayoutDecode = 0,
    /// Compiled short-circuiting multi-part filter loop over `i64` / `f64` / `bool` / `StringView` columns.
    MultiFilter = 1,
    /// Compiled multi-column key hash loop calling `HelperTable` hash primitives.
    KeyHash = 2,
}

/// Output of compiling one native kernel before loading into executable memory.
#[derive(Clone, Debug)]
pub struct CompiledKernel {
    /// Kernel class.
    pub class: KernelClass,
    /// Full [`CodeTag`] describing the exact target, Cranelift settings, and page size.
    pub tag: CodeTag,
    /// Reloc-free, trap-free machine code bytes.
    pub code: Vec<u8>,
}

/// Scalar column representation supported by [`KernelClass::MultiFilter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum NativeTermKind {
    /// 64-bit signed integer (`i64` or `Timestamp`).
    Int64 = 0,
    /// 64-bit IEEE float compared via canonical `canon_f64_cmp`.
    Float64 = 1,
    /// Single-byte boolean (`0` or `1`).
    Bool = 2,
    /// 16-byte [`sagax_data::StringView`].
    StringView = 3,
}

/// Filter predicate descriptor compiled into a [`KernelClass::MultiFilter`] native kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeFilterTerm {
    /// Column index inside `col_ptrs` and `valid_ptrs`.
    pub col_idx: u16,
    /// Comparison operator (`Eq`, `StrictEq`, `Ne`, `StrictNe`, `Lt`, `Le`, `Gt`, `Ge`).
    pub op: BinaryOp,
    /// Parameter index inside `param_words`.
    pub param_idx: u16,
    /// Column & parameter value representation.
    pub kind: NativeTermKind,
}

/// Column key representation supported by multi-column [`KernelClass::KeyHash`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum NativeKeyKind {
    /// 64-bit signed integer (`i64` or `Timestamp`).
    Int64 = 0,
    /// Canonicalized 64-bit float (`canon_f64_bits`).
    Float64 = 1,
    /// Single-byte boolean.
    Bool = 2,
    /// 16-byte [`sagax_data::StringView`].
    StringView = 3,
}

/// Wire layout specification for compiling a [`KernelClass::LayoutDecode`] kernel
/// over a `TaggedPartList` collection (e.g. `DFV\x01`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TaggedDecodeSpec {
    /// Required magic header bytes (empty for magicless layouts).
    pub magic: Vec<u8>,
    /// Whether each tagged part includes a `uvarint` priority before payload/name.
    pub has_priority: bool,
    /// Whether each tagged part includes a length-prefixed UTF-8 field name.
    pub has_name: bool,
    /// Ordered wire tags corresponding to projected `i64` output slots `0..expected_tags.len()`.
    pub expected_tags: Vec<u32>,
}

/// Native compiler wrapping an immutable `Send + Sync` Cranelift `TargetIsa`.
pub struct JitCompiler {
    tag: CodeTag,
    #[cfg(feature = "jit")]
    isa: std::sync::Arc<dyn cranelift_codegen::isa::TargetIsa>,
}

impl JitCompiler {
    /// Initialize a compiler for the host CPU, returning `Err(Unsupported)` when `jit` is disabled.
    pub fn new() -> Result<Self> {
        #[cfg(feature = "jit")]
        {
            use cranelift_codegen::settings::{self, Configurable};
            let mut flag_builder = settings::builder();
            flag_builder
                .set("opt_level", "speed")
                .map_err(|e| SagaxError::JitRejected(e.to_string()))?;
            flag_builder
                .set("regalloc_algorithm", "backtracking")
                .map_err(|e| SagaxError::JitRejected(e.to_string()))?;
            let verifier = if cfg!(debug_assertions) {
                "true"
            } else {
                "false"
            };
            flag_builder
                .set("enable_verifier", verifier)
                .map_err(|e| SagaxError::JitRejected(e.to_string()))?;
            // Emit strictly position-independent baseline-ISA machine code so compiled
            // binaries run cleanly anywhere at any ASLR/virtual address on the architecture.
            flag_builder
                .set("is_pic", "true")
                .map_err(|e| SagaxError::JitRejected(e.to_string()))?;
            let flags = settings::Flags::new(flag_builder);
            let isa_builder = cranelift_native::builder_with_options(false)
                .map_err(|e| SagaxError::Unsupported(e.to_owned()))?;
            let isa = isa_builder
                .finish(flags.clone())
                .map_err(|e| SagaxError::JitRejected(e.to_string()))?;
            let triple = isa.triple().to_string();
            let features = isa
                .isa_flags()
                .iter()
                .filter(|f| f.as_bool() == Some(true))
                .map(|f| f.name)
                .collect::<Vec<_>>()
                .join(",");
            let settings_str = flags
                .iter()
                .map(|f| format!("{}={}", f.name, f.value_string()))
                .collect::<Vec<_>>()
                .join(",");
            let tag = CodeTag::current(&settings_str, &triple, &features);
            Ok(Self { tag, isa })
        }
        #[cfg(not(feature = "jit"))]
        {
            Err(SagaxError::Unsupported(
                "jit feature is disabled on this build".to_owned(),
            ))
        }
    }

    /// Run one compile and also return the BLAKE3 digest of the Cranelift IR text it handed to
    /// the code generator (the codegen digest test). The digest costs one IR print, paid only
    /// inside this call on this thread, so a plain compile pays nothing and the kernel stays
    /// as small as it is.
    pub fn with_ir_digest(
        &self,
        compile: impl FnOnce(&Self) -> Result<CompiledKernel>,
    ) -> Result<(CompiledKernel, [u8; 32])> {
        #[cfg(feature = "jit")]
        {
            IR_DIGEST.with(|c| c.set(Some(None)));
            let kernel = compile(self);
            let digest = IR_DIGEST.with(|c| c.replace(None));
            let kernel = kernel?;
            let digest = digest.flatten().ok_or_else(|| {
                SagaxError::JitRejected("the compile did not reach the code generator".into())
            })?;
            Ok((kernel, digest))
        }
        #[cfg(not(feature = "jit"))]
        {
            let _ = compile;
            Err(SagaxError::JitRejected(
                "native compilation is not built into this binary".into(),
            ))
        }
    }

    /// Return the process [`CodeTag`] stamped onto kernels produced by this compiler.
    pub fn tag(&self) -> &CodeTag {
        &self.tag
    }

    /// Compile a multi-part short-circuiting filter kernel over `i64`/`f64`/`bool`/`StringView` columns:
    /// `extern "C" fn(helpers: *const c_void, cols: *const *const u8, valids: *const [usize; 2], len: usize, param_words: *const u64, out_mask: *mut u8) -> i32`.
    pub fn compile_multi_filter(&self, terms: &[NativeFilterTerm]) -> Result<CompiledKernel> {
        filter::compile_multi_filter_impl(self, terms)
    }

    /// Compile a multi-column key hashing kernel calling `HelperTable` hash primitives indirectly:
    /// `extern "C" fn(helpers: *const c_void, cols: *const *const u8, valids: *const *const u64, len: usize, out_hashes: *mut u64) -> i32`.
    pub fn compile_key_hash(&self, kinds: &[NativeKeyKind]) -> Result<CompiledKernel> {
        hash::compile_key_hash_impl(self, kinds)
    }

    /// Compile a fixed-width little-endian `i64` layout decode kernel with bounds check guard:
    /// `extern "C" fn(helpers: *const c_void, raw: *const u8, raw_len: usize, out_i64: *mut i64, out_valid: *mut u8) -> i32`.
    pub fn compile_fixed_decode(&self, num_fields: u16) -> Result<CompiledKernel> {
        decode::compile_fixed_decode_impl(self, num_fields)
    }

    /// Compile a `TaggedPartList` varint+fixed-i64 layout decode kernel with guard fallback:
    /// `extern "C" fn(helpers: *const c_void, raw: *const u8, raw_len: usize, out_i64: *mut i64, out_valid: *mut u8) -> i32`.
    pub fn compile_tagged_varint_decode(&self, spec: &TaggedDecodeSpec) -> Result<CompiledKernel> {
        decode::compile_tagged_varint_decode_impl(self, spec)
    }

    #[cfg(feature = "jit")]
    pub(super) fn compile_and_verify(
        &self,
        mut ctx: cranelift_codegen::Context,
        class: KernelClass,
    ) -> Result<CompiledKernel> {
        IR_DIGEST.with(|c| {
            if c.get().is_some() {
                let d = *blake3::hash(ctx.func.display().to_string().as_bytes()).as_bytes();
                c.set(Some(Some(d)));
            }
        });
        let mut ctrl = cranelift_codegen::control::ControlPlane::default();
        let compiled = ctx
            .compile(&*self.isa, &mut ctrl)
            .map_err(|e| SagaxError::JitRejected(format!("Cranelift compile error: {e:?}")))?;

        // Hard safety gate: reject any kernel containing a relocation or hardware trap site.
        if !compiled.buffer.relocs().is_empty() {
            return Err(SagaxError::JitRejected(format!(
                "kernel emitted {} relocations",
                compiled.buffer.relocs().len()
            )));
        }
        if !compiled.buffer.traps().is_empty() {
            return Err(SagaxError::JitRejected(format!(
                "kernel emitted {} trap sites",
                compiled.buffer.traps().len()
            )));
        }

        Ok(CompiledKernel {
            class,
            tag: self.tag.clone(),
            code: compiled.buffer.data().to_vec(),
        })
    }
}
