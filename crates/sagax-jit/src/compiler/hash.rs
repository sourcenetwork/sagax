//! Multi-column [`super::KernelClass::KeyHash`] Cranelift codegen supporting
//! `Int64`, canonical `Float64`, `Bool`, and `StringView` keys with per-column validity bitmaps.

use sagax_core::{Result, SagaxError};

#[cfg(feature = "jit")]
use super::KernelClass;
use super::{CompiledKernel, JitCompiler, NativeKeyKind};

pub(super) fn compile_key_hash_impl(
    compiler: &JitCompiler,
    kinds: &[NativeKeyKind],
) -> Result<CompiledKernel> {
    #[cfg(feature = "jit")]
    {
        use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
        use cranelift_codegen::ir::types::{F64, I8, I32, I64};
        use cranelift_codegen::ir::{AbiParam, InstBuilder, MemFlagsData, Signature, UserFuncName};
        use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};

        if kinds.is_empty() {
            return Err(SagaxError::JitRejected(
                "KeyHash requires at least one key column".to_owned(),
            ));
        }

        let ptr_ty = compiler.isa.pointer_type();
        let ptr_bytes = ptr_ty.bytes() as i32;
        let notrap = MemFlagsData::new().with_notrap();
        let cast_flags = MemFlagsData::new();
        let mix_offset = core::mem::offset_of!(crate::HelperTable, hash_mix_u64) as i32;
        let sv_hash_offset = core::mem::offset_of!(crate::HelperTable, hash_string_view) as i32;

        let mut sig = Signature::new(compiler.isa.default_call_conv());
        sig.params.push(AbiParam::new(ptr_ty)); // helpers
        sig.params.push(AbiParam::new(ptr_ty)); // col_ptrs: *const *const u8
        sig.params.push(AbiParam::new(ptr_ty)); // valid_ptrs: *const *const u64
        sig.params.push(AbiParam::new(ptr_ty)); // len: usize
        sig.params.push(AbiParam::new(ptr_ty)); // out_hashes: *mut u64
        sig.returns.push(AbiParam::new(I32));

        let mut mix_sig = Signature::new(compiler.isa.default_call_conv());
        mix_sig.params.push(AbiParam::new(I64));
        mix_sig.params.push(AbiParam::new(I64));
        mix_sig.returns.push(AbiParam::new(I64));

        let mut sv_sig = Signature::new(compiler.isa.default_call_conv());
        sv_sig.params.push(AbiParam::new(I64));
        sv_sig.params.push(AbiParam::new(ptr_ty));
        sv_sig.returns.push(AbiParam::new(I64));

        let mut ctx = cranelift_codegen::Context::new();
        ctx.func =
            cranelift_codegen::ir::Function::with_name_signature(UserFuncName::user(0, 2), sig);
        let mix_sig_ref = ctx.func.import_signature(mix_sig);
        let sv_sig_ref = ctx.func.import_signature(sv_sig);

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
            let cols_ptr = b.block_params(entry)[1];
            let valids_ptr = b.block_params(entry)[2];
            let len = b.block_params(entry)[3];
            let out_hashes = b.block_params(entry)[4];

            let mix_fn = b.ins().load(ptr_ty, notrap, helpers, mix_offset);
            let sv_hash_fn = b.ins().load(ptr_ty, notrap, helpers, sv_hash_offset);

            let mut col_bases = Vec::with_capacity(kinds.len());
            let mut valid_bases = Vec::with_capacity(kinds.len());
            for k_idx in 0..kinds.len() {
                let off = (k_idx as i32) * ptr_bytes;
                col_bases.push(b.ins().load(ptr_ty, notrap, cols_ptr, off));
                valid_bases.push(b.ins().load(ptr_ty, notrap, valids_ptr, off));
            }

            let idx_var = b.declare_var(ptr_ty);
            let acc_var = b.declare_var(I64);
            let zero = b.ins().iconst(ptr_ty, 0);
            b.def_var(idx_var, zero);
            b.ins().jump(loop_hdr, &[]);

            b.switch_to_block(loop_hdr);
            let cur_i = b.use_var(idx_var);
            let cont = b.ins().icmp(IntCC::UnsignedLessThan, cur_i, len);
            b.ins().brif(cont, loop_body, &[], exit_blk, &[]);

            b.switch_to_block(loop_body);
            b.seal_block(loop_body);

            let seed = b.ins().iconst(I64, 0x517c_c1b7_2722_0a95u64 as i64);
            let null_sentinel = b.ins().iconst(I64, 0x9E37_79B9_7F4A_7C15u64 as i64);
            b.def_var(acc_var, seed);

            let zero_ptr = b.ins().iconst(ptr_ty, 0);
            let sixty_three = b.ins().iconst(ptr_ty, 63);
            let word_idx = b.ins().ushr_imm_u(cur_i, 6);
            let word_byte_off = b.ins().ishl_imm_u(word_idx, 3);
            let bit_idx = b.ins().band(cur_i, sixty_three);
            let bit_shift = if ptr_ty == I64 {
                bit_idx
            } else {
                b.ins().uextend(I64, bit_idx)
            };

            let off_8 = b.ins().imul_imm_u(cur_i, 8);
            let off_16 = b.ins().imul_imm_u(cur_i, 16);
            let f_zero = b.ins().f64const(0.0);
            let i_zero = b.ins().iconst(I64, 0);
            let canon_nan = b.ins().iconst(I64, f64::NAN.to_bits() as i64);

            for (k_idx, kind) in kinds.iter().enumerate() {
                let has_valid = b.ins().icmp(IntCC::NotEqual, valid_bases[k_idx], zero_ptr);
                let chk_blk = b.create_block();
                let null_blk = b.create_block();
                let val_blk = b.create_block();
                let cont_blk = b.create_block();

                b.ins().brif(has_valid, chk_blk, &[], val_blk, &[]);

                b.switch_to_block(chk_blk);
                b.seal_block(chk_blk);
                let v_addr = b.ins().iadd(valid_bases[k_idx], word_byte_off);
                let v_word = b.ins().load(I64, notrap, v_addr, 0);
                let v_bit = b.ins().ushr(v_word, bit_shift);
                let v_masked = b.ins().band_imm_u(v_bit, 1);
                let is_valid = b.ins().icmp_imm_s(IntCC::NotEqual, v_masked, 0);
                b.ins().brif(is_valid, val_blk, &[], null_blk, &[]);

                b.switch_to_block(null_blk);
                b.seal_block(null_blk);
                let cur_acc_n = b.use_var(acc_var);
                let call_n =
                    b.ins()
                        .call_indirect(mix_sig_ref, mix_fn, &[cur_acc_n, null_sentinel]);
                let next_acc_n = b.inst_results(call_n)[0];
                b.def_var(acc_var, next_acc_n);
                b.ins().jump(cont_blk, &[]);

                b.switch_to_block(val_blk);
                b.seal_block(val_blk);
                let cur_acc_v = b.use_var(acc_var);
                let next_acc_v = match kind {
                    NativeKeyKind::Int64 => {
                        let addr = b.ins().iadd(col_bases[k_idx], off_8);
                        let val = b.ins().load(I64, notrap, addr, 0);
                        let call = b
                            .ins()
                            .call_indirect(mix_sig_ref, mix_fn, &[cur_acc_v, val]);
                        b.inst_results(call)[0]
                    }
                    NativeKeyKind::Bool => {
                        let addr = b.ins().iadd(col_bases[k_idx], cur_i);
                        let byte = b.ins().load(I8, notrap, addr, 0);
                        let val = b.ins().uextend(I64, byte);
                        let call = b
                            .ins()
                            .call_indirect(mix_sig_ref, mix_fn, &[cur_acc_v, val]);
                        b.inst_results(call)[0]
                    }
                    NativeKeyKind::Float64 => {
                        let addr = b.ins().iadd(col_bases[k_idx], off_8);
                        let fval = b.ins().load(F64, notrap, addr, 0);
                        let raw_bits = b.ins().bitcast(I64, cast_flags, fval);
                        let is_zero = b.ins().fcmp(FloatCC::Equal, fval, f_zero);
                        let is_nan = b.ins().fcmp(FloatCC::Unordered, fval, fval);
                        let bits_nz = b.ins().select(is_zero, i_zero, raw_bits);
                        let canon_bits = b.ins().select(is_nan, canon_nan, bits_nz);
                        let call =
                            b.ins()
                                .call_indirect(mix_sig_ref, mix_fn, &[cur_acc_v, canon_bits]);
                        b.inst_results(call)[0]
                    }
                    NativeKeyKind::StringView => {
                        let addr = b.ins().iadd(col_bases[k_idx], off_16);
                        let call =
                            b.ins()
                                .call_indirect(sv_sig_ref, sv_hash_fn, &[cur_acc_v, addr]);
                        b.inst_results(call)[0]
                    }
                };
                b.def_var(acc_var, next_acc_v);
                b.ins().jump(cont_blk, &[]);

                b.switch_to_block(cont_blk);
                b.seal_block(cont_blk);
            }

            let final_acc = b.use_var(acc_var);
            let h_addr = b.ins().iadd(out_hashes, off_8);
            b.ins().store(notrap, final_acc, h_addr, 0);
            let next_i = b.ins().iadd_imm_u(cur_i, 1);
            b.def_var(idx_var, next_i);
            b.ins().jump(loop_hdr, &[]);
            b.seal_block(loop_hdr);

            b.switch_to_block(exit_blk);
            b.seal_block(exit_blk);
            let ret0 = b.ins().iconst(I32, 0);
            b.ins().return_(&[ret0]);
            b.finalize(compiler.isa.frontend_config());
        }

        let code = compiler.compile_and_verify(ctx)?;
        Ok(CompiledKernel {
            class: KernelClass::KeyHash,
            tag: compiler.tag().clone(),
            code,
        })
    }
    #[cfg(not(feature = "jit"))]
    {
        let _ = (compiler, kinds);
        Err(SagaxError::Unsupported("jit feature disabled".to_owned()))
    }
}
