//! Cranelift 0.138.0 kernel compiler with mandatory zero-relocation and zero-trap-site checks.

mod decode;
mod filter;
#[cfg(feature = "jit")]
mod filter_loop;
#[cfg(feature = "jit")]
mod key_loop;
#[cfg(feature = "jit")]
mod layout_walk;
#[cfg(feature = "jit")]
mod place;
#[cfg(feature = "jit")]
mod selection;

use sagax_core::{Result, SagaxError};
pub use sagax_data::native::KernelClass;
use sagax_data::native::{FilterShape, KeyShape, NativePlan, WalkShape};
use sagax_plan::BinaryOp;

use crate::tag::CodeTag;

#[cfg(feature = "jit")]
thread_local! {
    /// `Some(_)` while [`JitCompiler::with_ir_digest`] runs on this thread; holds the digest once
    /// the compile reaches the code generator.
    static IR_DIGEST: std::cell::Cell<Option<Option<[u8; 32]>>> = const { std::cell::Cell::new(None) };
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

/// Output of compiling a whole plan: one blob holding one function per selected stage.
#[derive(Clone, Debug)]
pub struct CompiledPlan {
    /// Full [`CodeTag`] describing the exact target, Cranelift settings, and page size.
    pub tag: CodeTag,
    /// Reloc-free, trap-free machine code of every entry, each starting at a 32-byte boundary.
    pub code: Vec<u8>,
    /// The entry of each stage, in plan order.
    pub entries: Box<[CompiledEntry]>,
}

/// Where the native function of one stage starts inside a [`CompiledPlan`] blob.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompiledEntry {
    /// Pipeline operator the entry runs in place of the interpreter stage.
    pub op_index: u16,
    /// Class of the entry.
    pub class: KernelClass,
    /// Byte offset of the function inside the blob.
    pub offset: u32,
}

/// What a generator needs to know about one stage, in plan order.
#[derive(Clone, Copy, Debug)]
pub enum StageShape<'a> {
    /// The decode program of a [`KernelClass::LayoutWalk`] stage.
    LayoutWalk(&'a WalkShape),
    /// The parts of a [`KernelClass::FilterLoop`] stage.
    FilterLoop(&'a FilterShape),
    /// The key columns of a [`KernelClass::KeyLoop`] stage.
    KeyLoop(&'a KeyShape),
    /// The terms of a [`KernelClass::MultiFilter`] stage.
    MultiFilter(&'a [NativeFilterTerm]),
    /// The wire layout of a [`KernelClass::LayoutDecode`] stage.
    LayoutDecode(&'a TaggedDecodeSpec),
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
            // The block offsets `place` reads to keep loop jumps off 32-byte boundaries.
            flag_builder
                .set("machine_code_cfg_info", "true")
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
    pub fn with_ir_digest<T>(
        &self,
        compile: impl FnOnce(&Self) -> Result<T>,
    ) -> Result<(T, [u8; 32])> {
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

    /// Compile every stage of `plan` into one blob: one function per entry, each checked for
    /// relocations and trap sites, none calling another, so the blob needs no relocation. Any
    /// failure discards the blob and the plan stays interpreted. `shapes[i]` describes
    /// `plan.entries[i]`; the generated entry of a stage is
    /// `extern "C" fn(ctx: *const NativeCtx, args: *const <class argument block>) -> u32`.
    pub fn compile_plan(
        &self,
        plan: &NativePlan,
        shapes: &[StageShape<'_>],
    ) -> Result<CompiledPlan> {
        #[cfg(feature = "jit")]
        {
            if plan.entries.is_empty() {
                return Err(SagaxError::JitRejected(
                    "a plan with no native stage has nothing to compile".to_owned(),
                ));
            }
            if plan.entries.len() != shapes.len() {
                return Err(SagaxError::JitRejected(
                    "the plan and its stage shapes do not match".to_owned(),
                ));
            }
            let mut stages = Vec::with_capacity(shapes.len());
            for (stage, shape) in plan.entries.iter().zip(shapes) {
                let code = match (stage.class, shape) {
                    (KernelClass::LayoutWalk, StageShape::LayoutWalk(walk)) => {
                        self.compile_function(layout_walk::build_layout_walk(self, walk)?, false)?
                    }
                    (KernelClass::FilterLoop, StageShape::FilterLoop(parts)) => {
                        self.compile_function(filter_loop::build_filter_loop(self, parts)?, false)?
                    }
                    (KernelClass::KeyLoop, StageShape::KeyLoop(keys)) => {
                        self.compile_function(key_loop::build_key_loop(self, keys)?, false)?
                    }
                    // The two classes that shipped before the generated ones build and check
                    // their function themselves; their bytes join the blob like any other.
                    (KernelClass::MultiFilter, StageShape::MultiFilter(terms)) => {
                        self.compile_multi_filter(terms)?.code
                    }
                    (KernelClass::LayoutDecode, StageShape::LayoutDecode(spec)) => {
                        self.compile_tagged_varint_decode(spec)?.code
                    }
                    _ => {
                        return Err(SagaxError::JitRejected(
                            "a stage shape does not match its kernel class".to_owned(),
                        ));
                    }
                };
                stages.push((stage.op_index, stage.class, code));
            }
            self.lay_out(stages)
        }
        #[cfg(not(feature = "jit"))]
        {
            let _ = (plan, shapes);
            Err(SagaxError::Unsupported(
                "jit feature is disabled on this build".to_owned(),
            ))
        }
    }

    /// Compile each function of `stages` and lay the results end to end at 32-byte boundaries.
    #[cfg(all(feature = "jit", test))]
    fn assemble(
        &self,
        stages: Vec<(u16, KernelClass, cranelift_codegen::Context)>,
    ) -> Result<CompiledPlan> {
        let mut compiled = Vec::with_capacity(stages.len());
        for (op_index, class, ctx) in stages {
            compiled.push((op_index, class, self.compile_function(ctx, false)?));
        }
        self.lay_out(compiled)
    }

    /// Lay the checked machine code of each stage end to end at 32-byte boundaries.
    #[cfg(feature = "jit")]
    fn lay_out(&self, stages: Vec<(u16, KernelClass, Vec<u8>)>) -> Result<CompiledPlan> {
        let mut code = Vec::new();
        let mut entries = Vec::with_capacity(stages.len());
        for (op_index, class, bytes) in stages {
            code.resize(code.len().next_multiple_of(place::BOUNDARY), 0);
            let offset = u32::try_from(code.len())
                .map_err(|_| SagaxError::JitRejected("the native code is too large".to_owned()))?;
            code.extend_from_slice(&bytes);
            entries.push(CompiledEntry {
                op_index,
                class,
                offset,
            });
        }
        Ok(CompiledPlan {
            tag: self.tag.clone(),
            code,
            entries: entries.into_boxed_slice(),
        })
    }

    #[cfg(feature = "jit")]
    pub(super) fn compile_and_verify(
        &self,
        ctx: cranelift_codegen::Context,
        class: KernelClass,
    ) -> Result<CompiledKernel> {
        // Only the filter kernel is placed: its loop is the one the erratum hits.
        let code = self.compile_function(ctx, class == KernelClass::MultiFilter)?;
        Ok(CompiledKernel {
            class,
            tag: self.tag.clone(),
            code,
        })
    }

    /// Compile one function and reject it if it lists a relocation or a trap site. With `place`
    /// the code is prefixed with no-ops so its loop jumps avoid 32-byte boundaries (see the
    /// `place` module); the entry point stays offset 0, the prefix runs as no-ops.
    #[cfg(feature = "jit")]
    fn compile_function(
        &self,
        mut ctx: cranelift_codegen::Context,
        place: bool,
    ) -> Result<Vec<u8>> {
        IR_DIGEST.with(|c| {
            if let Some(prev) = c.get() {
                let this = *blake3::hash(ctx.func.display().to_string().as_bytes()).as_bytes();
                // The digest of a plan chains its functions in order.
                let d = match prev {
                    Some(p) => *blake3::Hasher::new()
                        .update(&p)
                        .update(&this)
                        .finalize()
                        .as_bytes(),
                    None => this,
                };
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
        let code = compiled.buffer.data().to_vec();
        if !place {
            return Ok(code);
        }
        // The kernels placed emit no constant pool, so no shift needs an alignment.
        Ok(place::place_loops(
            code,
            &compiled.bb_starts,
            &compiled.bb_edges,
            1,
        ))
    }
}

#[cfg(all(test, feature = "jit"))]
mod tests {
    use super::*;
    use cranelift_codegen::ir::types::I64;
    use cranelift_codegen::ir::{
        AbiParam, ExtFuncData, ExternalName, InstBuilder, Signature, UserExternalName, UserFuncName,
    };
    use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};

    /// A function that returns its argument.
    fn identity(c: &JitCompiler) -> cranelift_codegen::Context {
        let mut sig = Signature::new(c.isa.default_call_conv());
        sig.params.push(AbiParam::new(I64));
        sig.returns.push(AbiParam::new(I64));
        let mut ctx = cranelift_codegen::Context::new();
        ctx.func =
            cranelift_codegen::ir::Function::with_name_signature(UserFuncName::user(0, 90), sig);
        let mut fb = FunctionBuilderContext::new();
        {
            let mut b = FunctionBuilder::new(&mut ctx.func, &mut fb);
            let entry = b.create_block();
            b.append_block_params_for_function_params(entry);
            b.switch_to_block(entry);
            let x = b.block_params(entry)[0];
            b.ins().return_(&[x]);
            b.seal_all_blocks();
            b.finalize(c.isa.frontend_config());
        }
        ctx
    }

    /// A function that calls an absolute (non-colocated) function: its code lists a relocation.
    fn absolute_call(c: &JitCompiler) -> cranelift_codegen::Context {
        let mut sig = Signature::new(c.isa.default_call_conv());
        sig.params.push(AbiParam::new(I64));
        sig.returns.push(AbiParam::new(I64));
        let mut ctx = cranelift_codegen::Context::new();
        ctx.func = cranelift_codegen::ir::Function::with_name_signature(
            UserFuncName::user(0, 91),
            sig.clone(),
        );
        let name_ref = ctx
            .func
            .declare_imported_user_function(UserExternalName::new(0, 7));
        let sig_ref = ctx.func.import_signature(sig);
        let callee = ctx.func.import_function(ExtFuncData {
            name: ExternalName::user(name_ref),
            signature: sig_ref,
            colocated: false,
            patchable: false,
        });
        let mut fb = FunctionBuilderContext::new();
        {
            let mut b = FunctionBuilder::new(&mut ctx.func, &mut fb);
            let entry = b.create_block();
            b.append_block_params_for_function_params(entry);
            b.switch_to_block(entry);
            let x = b.block_params(entry)[0];
            let call = b.ins().call(callee, &[x]);
            let r = b.inst_results(call)[0];
            b.ins().return_(&[r]);
            b.seal_all_blocks();
            b.finalize(c.isa.frontend_config());
        }
        ctx
    }

    #[test]
    fn a_blob_in_which_one_function_lists_a_relocation_is_discarded_whole() {
        let Ok(c) = JitCompiler::new() else { return };
        let ok = c
            .assemble(vec![
                (0, KernelClass::LayoutWalk, identity(&c)),
                (1, KernelClass::LayoutWalk, identity(&c)),
            ])
            .expect("two clean functions make a blob");
        assert_eq!(ok.entries.len(), 2);
        assert_eq!(ok.entries[0].offset, 0);
        assert_eq!(ok.entries[1].offset % 16, 0);
        assert!(ok.entries[1].offset > 0);

        let err = c
            .assemble(vec![
                (0, KernelClass::LayoutWalk, identity(&c)),
                (1, KernelClass::LayoutWalk, absolute_call(&c)),
            ])
            .expect_err("a function with a relocation discards the blob");
        assert!(err.to_string().contains("relocation"), "{err}");
    }

    #[test]
    fn a_plan_that_does_not_match_its_shapes_is_rejected() {
        let Ok(c) = JitCompiler::new() else { return };
        let plan = NativePlan {
            entries: vec![sagax_data::native::NativeStage::new(
                0,
                KernelClass::LayoutWalk,
            )]
            .into_boxed_slice(),
        };
        assert!(c.compile_plan(&plan, &[]).is_err());
        assert!(c.compile_plan(&NativePlan::default(), &[]).is_err());
    }
}
