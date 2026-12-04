//! Multi-part short-circuiting [`super::KernelClass::MultiFilter`] Cranelift codegen
//! supporting `Int64`, `Float64`, `Bool`, and `StringView` columns with per-column validity bitmaps.

use sagax_core::{Result, SagaxError};
#[cfg(feature = "jit")]
use sagax_plan::BinaryOp;

use super::{CompiledKernel, JitCompiler, NativeFilterTerm};
#[cfg(feature = "jit")]
use super::{KernelClass, NativeTermKind};

pub(super) fn compile_multi_filter_impl(
    compiler: &JitCompiler,
    terms: &[NativeFilterTerm],
) -> Result<CompiledKernel> {
    #[cfg(feature = "jit")]
    {
        use cranelift_codegen::ir::condcodes::IntCC;
        use cranelift_codegen::ir::types::{F64, I8, I32, I64};
        use cranelift_codegen::ir::{AbiParam, InstBuilder, MemFlagsData, Signature, UserFuncName};
        use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};

        if terms.is_empty() {
            return Err(SagaxError::JitRejected(
                "MultiFilter requires at least one term".to_owned(),
            ));
        }

        let ptr_ty = compiler.isa.pointer_type();
        let ptr_bytes = ptr_ty.bytes() as i32;
        let notrap = MemFlagsData::new().with_notrap();
        let cast_flags = MemFlagsData::new();
        let sv_eq_off = core::mem::offset_of!(crate::HelperTable, string_view_eq) as i32;
        let sv_cmp_off = core::mem::offset_of!(crate::HelperTable, string_view_cmp) as i32;
        let f64_cmp_off = core::mem::offset_of!(crate::HelperTable, cmp_canon_f64) as i32;

        let mut sig = Signature::new(compiler.isa.default_call_conv());
        sig.params.push(AbiParam::new(ptr_ty)); // helpers
        sig.params.push(AbiParam::new(ptr_ty)); // col_ptrs: *const *const u8
        sig.params.push(AbiParam::new(ptr_ty)); // valid_ptrs: *const *const u8, null entry when all valid
        sig.params.push(AbiParam::new(ptr_ty)); // valid_bit_offs: *const u32, bit of row 0 in its validity bytes
        sig.params.push(AbiParam::new(ptr_ty)); // len: usize
        sig.params.push(AbiParam::new(ptr_ty)); // param_words: *const u64
        sig.params.push(AbiParam::new(ptr_ty)); // out_mask: *mut u8
        sig.returns.push(AbiParam::new(I32));

        let mut sv_sig = Signature::new(compiler.isa.default_call_conv());
        sv_sig.params.push(AbiParam::new(ptr_ty));
        sv_sig.params.push(AbiParam::new(ptr_ty));
        sv_sig.returns.push(AbiParam::new(I32));

        let mut f64_sig = Signature::new(compiler.isa.default_call_conv());
        f64_sig.params.push(AbiParam::new(F64));
        f64_sig.params.push(AbiParam::new(F64));
        f64_sig.returns.push(AbiParam::new(I32));

        let mut ctx = cranelift_codegen::Context::new();
        ctx.func =
            cranelift_codegen::ir::Function::with_name_signature(UserFuncName::user(0, 1), sig);
        let sv_sig_ref = ctx.func.import_signature(sv_sig);
        let f64_sig_ref = ctx.func.import_signature(f64_sig);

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

            let helpers = b.block_params(entry)[0];
            let cols_ptr = b.block_params(entry)[1];
            let valids_ptr = b.block_params(entry)[2];
            let valid_offs_ptr = b.block_params(entry)[3];
            let len = b.block_params(entry)[4];
            let params_ptr = b.block_params(entry)[5];
            let out_mask = b.block_params(entry)[6];

            let sv_eq_fn = b.ins().load(ptr_ty, notrap, helpers, sv_eq_off);
            let sv_cmp_fn = b.ins().load(ptr_ty, notrap, helpers, sv_cmp_off);
            let f64_cmp_fn = b.ins().load(ptr_ty, notrap, helpers, f64_cmp_off);

            let idx_var = b.declare_var(ptr_ty);
            let zero_idx = b.ins().iconst(ptr_ty, 0);
            b.def_var(idx_var, zero_idx);

            let mut col_bases = Vec::with_capacity(terms.len());
            let mut valid_bases = Vec::with_capacity(terms.len());
            let mut valid_offs = Vec::with_capacity(terms.len());
            let mut param_words = Vec::with_capacity(terms.len());
            for t in terms {
                let c_off = i32::from(t.col_idx) * ptr_bytes;
                col_bases.push(b.ins().load(ptr_ty, notrap, cols_ptr, c_off));
                valid_bases.push(b.ins().load(ptr_ty, notrap, valids_ptr, c_off));
                let o_off = i32::from(t.col_idx) * 4;
                let bit_off = b.ins().load(I32, notrap, valid_offs_ptr, o_off);
                valid_offs.push(if ptr_ty == I64 {
                    b.ins().uextend(I64, bit_off)
                } else {
                    bit_off
                });
                let p_off = i32::from(t.param_idx) * 8;
                param_words.push(b.ins().load(I64, notrap, params_ptr, p_off));
            }

            b.ins().jump(loop_hdr, &[]);

            b.switch_to_block(loop_hdr);
            let cur_i = b.use_var(idx_var);
            let cont = b.ins().icmp(IntCC::UnsignedLessThan, cur_i, len);
            b.ins().brif(cont, loop_body, &[], exit_blk, &[]);

            b.switch_to_block(loop_body);
            b.seal_block(loop_body);

            let zero_ptr = b.ins().iconst(ptr_ty, 0);
            let off_8 = b.ins().imul_imm_u(cur_i, 8);
            let off_16 = b.ins().imul_imm_u(cur_i, 16);

            for (i, t) in terms.iter().enumerate() {
                let has_valid = b.ins().icmp(IntCC::NotEqual, valid_bases[i], zero_ptr);
                let chk_blk = b.create_block();
                let eval_blk = b.create_block();
                b.ins().brif(has_valid, chk_blk, &[], eval_blk, &[]);

                b.switch_to_block(chk_blk);
                b.seal_block(chk_blk);
                // Bit `bit_off + row` of the host bytes: one byte load, one shift, one mask.
                let bit_pos = b.ins().iadd(cur_i, valid_offs[i]);
                let byte_off = b.ins().ushr_imm_u(bit_pos, 3);
                let bit_shift = b.ins().band_imm_u(bit_pos, 7);
                let v_addr = b.ins().iadd(valid_bases[i], byte_off);
                let v_byte = b.ins().load(I8, notrap, v_addr, 0);
                let v_bit = b.ins().ushr(v_byte, bit_shift);
                let v_masked = b.ins().band_imm_u(v_bit, 1);
                let is_valid = b.ins().icmp_imm_s(IntCC::NotEqual, v_masked, 0);
                b.ins().brif(is_valid, eval_blk, &[], fail_blk, &[]);

                b.switch_to_block(eval_blk);
                b.seal_block(eval_blk);

                let ok = match t.kind {
                    NativeTermKind::Int64 => {
                        let addr = b.ins().iadd(col_bases[i], off_8);
                        let val = b.ins().load(I64, notrap, addr, 0);
                        let cc = signed_cc(t.op)?;
                        b.ins().icmp(cc, val, param_words[i])
                    }
                    NativeTermKind::Float64 => {
                        let addr = b.ins().iadd(col_bases[i], off_8);
                        let col_f = b.ins().load(F64, notrap, addr, 0);
                        let p_f = b.ins().bitcast(F64, cast_flags, param_words[i]);
                        let call = b
                            .ins()
                            .call_indirect(f64_sig_ref, f64_cmp_fn, &[col_f, p_f]);
                        let cmp_i32 = b.inst_results(call)[0];
                        let cc = signed_cc(t.op)?;
                        b.ins().icmp_imm_s(cc, cmp_i32, 0)
                    }
                    NativeTermKind::Bool => {
                        let addr = b.ins().iadd(col_bases[i], cur_i);
                        let val = b.ins().load(I8, notrap, addr, 0);
                        let p_i8 = b.ins().ireduce(I8, param_words[i]);
                        let cc = unsigned_cc(t.op)?;
                        b.ins().icmp(cc, val, p_i8)
                    }
                    NativeTermKind::StringView => {
                        let addr = b.ins().iadd(col_bases[i], off_16);
                        let p_sv_ptr = if ptr_ty == I64 {
                            param_words[i]
                        } else {
                            b.ins().ireduce(ptr_ty, param_words[i])
                        };
                        match t.op {
                            BinaryOp::Eq | BinaryOp::StrictEq => {
                                let call =
                                    b.ins()
                                        .call_indirect(sv_sig_ref, sv_eq_fn, &[addr, p_sv_ptr]);
                                let eq = b.inst_results(call)[0];
                                b.ins().icmp_imm_s(IntCC::NotEqual, eq, 0)
                            }
                            BinaryOp::Ne | BinaryOp::StrictNe => {
                                let call =
                                    b.ins()
                                        .call_indirect(sv_sig_ref, sv_eq_fn, &[addr, p_sv_ptr]);
                                let eq = b.inst_results(call)[0];
                                b.ins().icmp_imm_s(IntCC::Equal, eq, 0)
                            }
                            other => {
                                let call =
                                    b.ins()
                                        .call_indirect(sv_sig_ref, sv_cmp_fn, &[addr, p_sv_ptr]);
                                let cmp = b.inst_results(call)[0];
                                let cc = signed_cc(other)?;
                                b.ins().icmp_imm_s(cc, cmp, 0)
                            }
                        }
                    }
                };

                let next_blk = b.create_block();
                b.ins().brif(ok, next_blk, &[], fail_blk, &[]);
                b.switch_to_block(next_blk);
                b.seal_block(next_blk);
            }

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

            b.finalize(compiler.isa.frontend_config());
        }

        let code = compiler.compile_and_verify(ctx)?;
        Ok(CompiledKernel {
            class: KernelClass::MultiFilter,
            tag: compiler.tag().clone(),
            code,
        })
    }
    #[cfg(not(feature = "jit"))]
    {
        let _ = (compiler, terms);
        Err(SagaxError::Unsupported("jit feature disabled".to_owned()))
    }
}

#[cfg(feature = "jit")]
fn signed_cc(op: BinaryOp) -> Result<cranelift_codegen::ir::condcodes::IntCC> {
    use cranelift_codegen::ir::condcodes::IntCC;
    match op {
        BinaryOp::Eq | BinaryOp::StrictEq => Ok(IntCC::Equal),
        BinaryOp::Ne | BinaryOp::StrictNe => Ok(IntCC::NotEqual),
        BinaryOp::Lt => Ok(IntCC::SignedLessThan),
        BinaryOp::Le => Ok(IntCC::SignedLessThanOrEqual),
        BinaryOp::Gt => Ok(IntCC::SignedGreaterThan),
        BinaryOp::Ge => Ok(IntCC::SignedGreaterThanOrEqual),
        other => Err(SagaxError::JitRejected(format!(
            "unsupported filter op {other:?}"
        ))),
    }
}

#[cfg(feature = "jit")]
fn unsigned_cc(op: BinaryOp) -> Result<cranelift_codegen::ir::condcodes::IntCC> {
    use cranelift_codegen::ir::condcodes::IntCC;
    match op {
        BinaryOp::Eq | BinaryOp::StrictEq => Ok(IntCC::Equal),
        BinaryOp::Ne | BinaryOp::StrictNe => Ok(IntCC::NotEqual),
        BinaryOp::Lt => Ok(IntCC::UnsignedLessThan),
        BinaryOp::Le => Ok(IntCC::UnsignedLessThanOrEqual),
        BinaryOp::Gt => Ok(IntCC::UnsignedGreaterThan),
        BinaryOp::Ge => Ok(IntCC::UnsignedGreaterThanOrEqual),
        other => Err(SagaxError::JitRejected(format!(
            "unsupported filter op {other:?}"
        ))),
    }
}
