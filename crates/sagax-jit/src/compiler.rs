//! Cranelift 0.137.2 kernel compiler with mandatory zero-relocation and zero-trap-site checks.

use sagax_core::{Result, SagaxError};
use sagax_plan::BinaryOp;

use crate::tag::CodeTag;

/// Kernel class targeted by the native tier (the three hotspots where interpretation lags).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum KernelClass {
    /// Compiled fixed/varint row decode kernel for a declared collection layout.
    LayoutDecode = 0,
    /// Compiled short-circuiting multi-part filter loop over `i64` / `StringView` columns.
    MultiFilter = 1,
    /// Compiled multi-column key hash loop calling `HelperTable::hash_mix_u64`.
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

/// Filter predicate descriptor compiled into a [`KernelClass::MultiFilter`] native kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeFilterTerm {
    /// Column index inside `col_ptrs`.
    pub col_idx: u16,
    /// Comparison operator (`Eq`, `Ne`, `Lt`, `Le`, `Gt`, `Ge`).
    pub op: BinaryOp,
    /// Parameter index inside `params_i64`.
    pub param_idx: u16,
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
            let verifier = if cfg!(debug_assertions) {
                "true"
            } else {
                "false"
            };
            flag_builder
                .set("enable_verifier", verifier)
                .map_err(|e| SagaxError::JitRejected(e.to_string()))?;
            let flags = settings::Flags::new(flag_builder);
            let isa_builder =
                cranelift_native::builder().map_err(|e| SagaxError::Unsupported(e.to_owned()))?;
            let isa = isa_builder
                .finish(flags)
                .map_err(|e| SagaxError::JitRejected(e.to_string()))?;
            let triple = isa.triple().to_string();
            let features = isa
                .isa_flags()
                .iter()
                .filter(|f| f.as_bool() == Some(true))
                .map(|f| f.name)
                .collect::<Vec<_>>()
                .join(",");
            let settings_str = format!("opt_level=speed,enable_verifier={verifier}");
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

    /// Return the process [`CodeTag`] stamped onto kernels produced by this compiler.
    pub fn tag(&self) -> &CodeTag {
        &self.tag
    }

    /// Compile a multi-part short-circuiting `i64` filter kernel:
    /// `extern "C" fn(helpers: *const HelperTable, cols: *const *const i64, len: usize, params: *const i64, out_mask: *mut u8) -> i32`.
    pub fn compile_multi_filter(&self, terms: &[NativeFilterTerm]) -> Result<CompiledKernel> {
        #[cfg(feature = "jit")]
        {
            use cranelift_codegen::ir::condcodes::IntCC;
            use cranelift_codegen::ir::types::{I8, I32, I64};
            use cranelift_codegen::ir::{
                AbiParam, InstBuilder, MemFlagsData, Signature, UserFuncName,
            };
            use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};

            let ptr_ty = self.isa.pointer_type();
            let notrap = MemFlagsData::new().with_notrap();

            let mut sig = Signature::new(self.isa.default_call_conv());
            sig.params.push(AbiParam::new(ptr_ty)); // helpers
            sig.params.push(AbiParam::new(ptr_ty)); // cols: *const *const i64
            sig.params.push(AbiParam::new(ptr_ty)); // len: usize
            sig.params.push(AbiParam::new(ptr_ty)); // params: *const i64
            sig.params.push(AbiParam::new(ptr_ty)); // out_mask: *mut u8
            sig.returns.push(AbiParam::new(I32));

            let mut ctx = cranelift_codegen::Context::new();
            ctx.func =
                cranelift_codegen::ir::Function::with_name_signature(UserFuncName::user(0, 1), sig);
            let mut fn_ctx = FunctionBuilderContext::new();
            {
                let mut b = FunctionBuilder::new(&mut ctx.func, &mut fn_ctx);
                let entry = b.create_block();
                let loop_hdr = b.create_block();
                let loop_body = b.create_block();
                let fail_blk = b.create_block();
                let store_blk = b.create_block();
                let exit_blk = b.create_block();

                b.append_block_params_for_function_params(entry);
                b.switch_to_block(entry);
                b.seal_block(entry);

                let _helpers = b.block_params(entry)[0];
                let cols_ptr = b.block_params(entry)[1];
                let len = b.block_params(entry)[2];
                let params_ptr = b.block_params(entry)[3];
                let out_mask = b.block_params(entry)[4];

                let idx_var = b.declare_var(ptr_ty);
                let zero_idx = b.ins().iconst(ptr_ty, 0);
                b.def_var(idx_var, zero_idx);

                // Pre-load column pointers and parameter constants outside the row loop.
                let mut col_bases = Vec::with_capacity(terms.len());
                let mut param_vals = Vec::with_capacity(terms.len());
                for t in terms {
                    let c_off = i32::from(t.col_idx) * (ptr_ty.bytes() as i32);
                    let c_ptr = b.ins().load(ptr_ty, notrap, cols_ptr, c_off);
                    col_bases.push(c_ptr);
                    let p_off = i32::from(t.param_idx) * 8;
                    let p_val = b.ins().load(I64, notrap, params_ptr, p_off);
                    param_vals.push(p_val);
                }

                b.ins().jump(loop_hdr, &[]);

                b.switch_to_block(loop_hdr);
                let cur_i = b.use_var(idx_var);
                let cont = b.ins().icmp(IntCC::UnsignedLessThan, cur_i, len);
                b.ins().brif(cont, loop_body, &[], exit_blk, &[]);

                b.switch_to_block(loop_body);
                b.seal_block(loop_body);

                let byte_off = b.ins().imul_imm_u(cur_i, 8);
                for (i, t) in terms.iter().enumerate() {
                    let addr = b.ins().iadd(col_bases[i], byte_off);
                    let val = b.ins().load(I64, notrap, addr, 0);
                    let cc = match t.op {
                        BinaryOp::Eq | BinaryOp::StrictEq => IntCC::Equal,
                        BinaryOp::Ne => IntCC::NotEqual,
                        BinaryOp::Lt => IntCC::SignedLessThan,
                        BinaryOp::Le => IntCC::SignedLessThanOrEqual,
                        BinaryOp::Gt => IntCC::SignedGreaterThan,
                        BinaryOp::Ge => IntCC::SignedGreaterThanOrEqual,
                        other => {
                            return Err(SagaxError::JitRejected(format!(
                                "unsupported filter op {other:?}"
                            )));
                        }
                    };
                    let ok = b.ins().icmp(cc, val, param_vals[i]);
                    let next_blk = b.create_block();
                    b.ins().brif(ok, next_blk, &[], fail_blk, &[]);
                    b.switch_to_block(next_blk);
                    b.seal_block(next_blk);
                }
                // All terms matched: write 1 to out_mask[cur_i].
                let one_b = b.ins().iconst(I8, 1);
                let m_addr = b.ins().iadd(out_mask, cur_i);
                b.ins().store(notrap, one_b, m_addr, 0);
                b.ins().jump(store_blk, &[]);

                b.switch_to_block(fail_blk);
                b.seal_block(fail_blk);
                let zero_b = b.ins().iconst(I8, 0);
                let m_addr_f = b.ins().iadd(out_mask, cur_i);
                b.ins().store(notrap, zero_b, m_addr_f, 0);
                b.ins().jump(store_blk, &[]);

                b.switch_to_block(store_blk);
                b.seal_block(store_blk);
                let next_i = b.ins().iadd_imm_u(cur_i, 1);
                b.def_var(idx_var, next_i);
                b.ins().jump(loop_hdr, &[]);
                b.seal_block(loop_hdr);

                b.switch_to_block(exit_blk);
                b.seal_block(exit_blk);
                let ok_ret = b.ins().iconst(I32, 0);
                b.ins().return_(&[ok_ret]);

                b.finalize(self.isa.frontend_config());
            }

            let code = self.compile_and_verify(ctx)?;
            Ok(CompiledKernel {
                class: KernelClass::MultiFilter,
                tag: self.tag.clone(),
                code,
            })
        }
        #[cfg(not(feature = "jit"))]
        {
            let _ = terms;
            Err(SagaxError::Unsupported("jit feature disabled".to_owned()))
        }
    }

    /// Compile a multi-column key hashing kernel calling `HelperTable::hash_mix_u64` indirectly:
    /// `extern "C" fn(helpers: *const HelperTable, vals: *const i64, len: usize, out_hashes: *mut u64) -> i32`.
    pub fn compile_key_hash(&self) -> Result<CompiledKernel> {
        #[cfg(feature = "jit")]
        {
            use cranelift_codegen::ir::condcodes::IntCC;
            use cranelift_codegen::ir::types::{I32, I64};
            use cranelift_codegen::ir::{
                AbiParam, InstBuilder, MemFlagsData, Signature, UserFuncName,
            };
            use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};

            let ptr_ty = self.isa.pointer_type();
            let notrap = MemFlagsData::new().with_notrap();
            let mix_offset = core::mem::offset_of!(crate::HelperTable, hash_mix_u64) as i32;

            let mut sig = Signature::new(self.isa.default_call_conv());
            sig.params.push(AbiParam::new(ptr_ty)); // helpers
            sig.params.push(AbiParam::new(ptr_ty)); // vals: *const i64
            sig.params.push(AbiParam::new(ptr_ty)); // len: usize
            sig.params.push(AbiParam::new(ptr_ty)); // out_hashes: *mut u64
            sig.returns.push(AbiParam::new(I32));

            let mut mix_sig = Signature::new(self.isa.default_call_conv());
            mix_sig.params.push(AbiParam::new(I64));
            mix_sig.params.push(AbiParam::new(I64));
            mix_sig.returns.push(AbiParam::new(I64));

            let mut ctx = cranelift_codegen::Context::new();
            ctx.func =
                cranelift_codegen::ir::Function::with_name_signature(UserFuncName::user(0, 2), sig);
            let mix_sig_ref = ctx.func.import_signature(mix_sig);
            let mut fn_ctx = FunctionBuilderContext::new();
            {
                let mut b = FunctionBuilder::new(&mut ctx.func, &mut fn_ctx);
                let entry = b.create_block();
                let loop_hdr = b.create_block();
                let loop_body = b.create_block();
                let exit_blk = b.create_block();

                b.append_block_params_for_function_params(entry);
                b.switch_to_block(entry);
                b.seal_block(entry);

                let helpers = b.block_params(entry)[0];
                let vals_ptr = b.block_params(entry)[1];
                let len = b.block_params(entry)[2];
                let out_hashes = b.block_params(entry)[3];

                let mix_fn = b.ins().load(ptr_ty, notrap, helpers, mix_offset);
                let seed = b.ins().iconst(I64, 0x517c_c1b7_2722_0a95u64 as i64);

                let idx_var = b.declare_var(ptr_ty);
                let zero = b.ins().iconst(ptr_ty, 0);
                b.def_var(idx_var, zero);
                b.ins().jump(loop_hdr, &[]);

                b.switch_to_block(loop_hdr);
                let cur_i = b.use_var(idx_var);
                let cont = b.ins().icmp(IntCC::UnsignedLessThan, cur_i, len);
                b.ins().brif(cont, loop_body, &[], exit_blk, &[]);

                b.switch_to_block(loop_body);
                b.seal_block(loop_body);
                let off = b.ins().imul_imm_u(cur_i, 8);
                let v_addr = b.ins().iadd(vals_ptr, off);
                let val = b.ins().load(I64, notrap, v_addr, 0);
                let call = b.ins().call_indirect(mix_sig_ref, mix_fn, &[seed, val]);
                let hash = b.inst_results(call)[0];
                let h_addr = b.ins().iadd(out_hashes, off);
                b.ins().store(notrap, hash, h_addr, 0);
                let next_i = b.ins().iadd_imm_u(cur_i, 1);
                b.def_var(idx_var, next_i);
                b.ins().jump(loop_hdr, &[]);
                b.seal_block(loop_hdr);

                b.switch_to_block(exit_blk);
                b.seal_block(exit_blk);
                let ret0 = b.ins().iconst(I32, 0);
                b.ins().return_(&[ret0]);
                b.finalize(self.isa.frontend_config());
            }

            let code = self.compile_and_verify(ctx)?;
            Ok(CompiledKernel {
                class: KernelClass::KeyHash,
                tag: self.tag.clone(),
                code,
            })
        }
        #[cfg(not(feature = "jit"))]
        {
            Err(SagaxError::Unsupported("jit feature disabled".to_owned()))
        }
    }

    /// Compile a fixed-width little-endian `i64` layout decode kernel with bounds check guard:
    /// `extern "C" fn(helpers: *const HelperTable, raw: *const u8, raw_len: usize, out_i64: *mut i64, out_valid: *mut u8) -> i32`.
    pub fn compile_fixed_decode(&self, num_fields: u16) -> Result<CompiledKernel> {
        #[cfg(feature = "jit")]
        {
            use cranelift_codegen::ir::condcodes::IntCC;
            use cranelift_codegen::ir::types::{I8, I32, I64};
            use cranelift_codegen::ir::{
                AbiParam, InstBuilder, MemFlagsData, Signature, UserFuncName,
            };
            use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};

            let ptr_ty = self.isa.pointer_type();
            let notrap = MemFlagsData::new().with_notrap();
            let need_bytes = i64::from(num_fields) * 8;

            let mut sig = Signature::new(self.isa.default_call_conv());
            sig.params.push(AbiParam::new(ptr_ty)); // helpers
            sig.params.push(AbiParam::new(ptr_ty)); // raw
            sig.params.push(AbiParam::new(ptr_ty)); // raw_len
            sig.params.push(AbiParam::new(ptr_ty)); // out_i64
            sig.params.push(AbiParam::new(ptr_ty)); // out_valid
            sig.returns.push(AbiParam::new(I32));

            let mut ctx = cranelift_codegen::Context::new();
            ctx.func =
                cranelift_codegen::ir::Function::with_name_signature(UserFuncName::user(0, 3), sig);
            let mut fn_ctx = FunctionBuilderContext::new();
            {
                let mut b = FunctionBuilder::new(&mut ctx.func, &mut fn_ctx);
                let entry = b.create_block();
                let ok_blk = b.create_block();
                let guard_blk = b.create_block();

                b.append_block_params_for_function_params(entry);
                b.switch_to_block(entry);
                b.seal_block(entry);

                let _helpers = b.block_params(entry)[0];
                let raw = b.block_params(entry)[1];
                let raw_len = b.block_params(entry)[2];
                let out_i64 = b.block_params(entry)[3];
                let out_valid = b.block_params(entry)[4];

                let need = b.ins().iconst(ptr_ty, need_bytes);
                let has_enough = b
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThanOrEqual, raw_len, need);
                b.ins().brif(has_enough, ok_blk, &[], guard_blk, &[]);

                b.switch_to_block(ok_blk);
                b.seal_block(ok_blk);
                let one = b.ins().iconst(I8, 1);
                for f in 0..num_fields {
                    let off = i32::from(f) * 8;
                    let v = b.ins().load(I64, notrap, raw, off);
                    b.ins().store(notrap, v, out_i64, off);
                    b.ins().store(notrap, one, out_valid, i32::from(f));
                }
                let ok_ret = b.ins().iconst(I32, 0);
                b.ins().return_(&[ok_ret]);

                b.switch_to_block(guard_blk);
                b.seal_block(guard_blk);
                let fb_ret = b.ins().iconst(I32, 1);
                b.ins().return_(&[fb_ret]);

                b.finalize(self.isa.frontend_config());
            }

            let code = self.compile_and_verify(ctx)?;
            Ok(CompiledKernel {
                class: KernelClass::LayoutDecode,
                tag: self.tag.clone(),
                code,
            })
        }
        #[cfg(not(feature = "jit"))]
        {
            let _ = num_fields;
            Err(SagaxError::Unsupported("jit feature disabled".to_owned()))
        }
    }

    #[cfg(feature = "jit")]
    fn compile_and_verify(&self, mut ctx: cranelift_codegen::Context) -> Result<Vec<u8>> {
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

        Ok(compiled.buffer.data().to_vec())
    }
}
