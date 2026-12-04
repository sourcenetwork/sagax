//! Multi-part short-circuiting [`super::KernelClass::MultiFilter`] Cranelift codegen
//! supporting `Int64`, `Float64`, `Bool`, and `StringView` columns with per-column validity bitmaps.

use sagax_core::{Result, SagaxError};
#[cfg(feature = "jit")]
use sagax_plan::BinaryOp;

use super::{CompiledKernel, JitCompiler, NativeFilterTerm};
#[cfg(feature = "jit")]
use super::{KernelClass, NativeTermKind};

/// Allocatable integer registers the allocator can hand the row loop, and how many of them a
/// shift pins (x86 shifts by `cl`). A loop that calls a helper may keep a value across the call
/// only in a callee-saved register, so its set is that one (and `cl` is not in it). Other ISAs get
/// the x86 counts: a safe floor.
#[cfg(feature = "jit")]
fn register_budget(has_call: bool) -> (usize, usize) {
    let aarch64 = cfg!(target_arch = "aarch64");
    match (aarch64, has_call) {
        // x19-x28
        (true, true) => (10, 0),
        (true, false) => (26, 0),
        // rbx, r12-r15
        (false, true) => (5, 0),
        (false, false) => (14, 1),
    }
}

/// How many parameter words to hoist out of a row loop that holds `held` registers on an ISA with
/// `regs`: all of them when each fits, else one fewer than the spare, which pays for the pointer
/// the rest are read through.
#[cfg(feature = "jit")]
fn hoisted_params(regs: usize, held: usize, terms: usize) -> usize {
    let spare = regs.saturating_sub(held);
    if spare >= terms {
        terms
    } else {
        spare.saturating_sub(1)
    }
}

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
        // The ISA is the host's (native builder), so the host architecture names it.
        // vertexia: `bytes * 8` needs the top 3 pointer bits clear, so x86_64 only and untagged
        // user pointers only: linear address masking (tagged pointers) reads the wrong byte. Every
        // other ISA takes the two-register form (byte pointer plus bit shift) at one more register
        // per column; masking the tag bits before the shift would lift the ceiling.
        let fused_bit_address = cfg!(target_arch = "x86_64") && ptr_ty == I64;
        let has_call = terms
            .iter()
            .any(|t| matches!(t.kind, NativeTermKind::Float64 | NativeTermKind::StringView));
        let (gp_regs, shift_pins) = register_budget(has_call);
        // Held across the loop whatever the terms: row index, length, output cursor, one scratch.
        let loop_fixed = 4 + shift_pins;
        // Helper pointers loaded once and kept live across the loops: one per distinct helper.
        let helper_regs = {
            let mut used = [false; 3];
            for t in terms {
                match (t.kind, t.op) {
                    (NativeTermKind::Float64, _) => used[2] = true,
                    (NativeTermKind::StringView, BinaryOp::Eq | BinaryOp::StrictEq)
                    | (NativeTermKind::StringView, BinaryOp::Ne | BinaryOp::StrictNe) => {
                        used[0] = true
                    }
                    (NativeTermKind::StringView, _) => used[1] = true,
                    _ => {}
                }
            }
            used.iter().filter(|&&u| u).count()
        };
        let valid_regs = if fused_bit_address { 1 } else { 2 };
        let notrap = MemFlagsData::new().with_notrap();
        let cast_flags = MemFlagsData::new();
        let sv_eq_off = core::mem::offset_of!(crate::HelperTable, string_view_eq) as i32;
        let sv_cmp_off = core::mem::offset_of!(crate::HelperTable, string_view_cmp) as i32;
        let f64_cmp_off = core::mem::offset_of!(crate::HelperTable, cmp_canon_f64) as i32;

        let mut sig = Signature::new(compiler.isa.default_call_conv());
        sig.params.push(AbiParam::new(ptr_ty)); // helpers
        sig.params.push(AbiParam::new(ptr_ty)); // col_ptrs: *const *const u8
        sig.params.push(AbiParam::new(ptr_ty)); // valids: *const [usize; 2] per column: (validity bytes, bit of row 0); null bytes when all valid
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
            let exit_blk = b.create_block();

            b.append_block_params_for_function_params(entry);
            b.switch_to_block(entry);
            b.seal_block(entry);

            let helpers = b.block_params(entry)[0];
            let cols_ptr = b.block_params(entry)[1];
            let valids_ptr = b.block_params(entry)[2];
            let len = b.block_params(entry)[3];
            let params_ptr = b.block_params(entry)[4];
            let out_mask = b.block_params(entry)[5];

            let sv_eq_fn = b.ins().load(ptr_ty, notrap, helpers, sv_eq_off);
            let sv_cmp_fn = b.ins().load(ptr_ty, notrap, helpers, sv_cmp_off);
            let f64_cmp_fn = b.ins().load(ptr_ty, notrap, helpers, f64_cmp_off);

            let mut col_bases = Vec::with_capacity(terms.len());
            let mut valid_bases = Vec::with_capacity(terms.len());
            let mut valid_shifts = Vec::with_capacity(terms.len());
            for t in terms {
                let c_off = i32::from(t.col_idx) * ptr_bytes;
                col_bases.push(b.ins().load(ptr_ty, notrap, cols_ptr, c_off));
                let bytes = b.ins().load(ptr_ty, notrap, valids_ptr, c_off * 2);
                let off = b
                    .ins()
                    .load(ptr_ty, notrap, valids_ptr, c_off * 2 + ptr_bytes);
                let zero = b.ins().iconst(ptr_ty, 0);
                let is_null = b.ins().icmp(IntCC::Equal, bytes, zero);
                if fused_bit_address {
                    // One register per column: the bit address of row 0 (0 when all valid), so a
                    // read is one add, shift, byte load, mask.
                    let bits = b.ins().ishl_imm_u(bytes, 3);
                    let bits = b.ins().iadd(bits, off);
                    valid_bases.push(b.ins().select(is_null, zero, bits));
                } else {
                    // The bit address would overflow (32-bit or tagged pointers): the byte pointer
                    // of the window start and the bit within its first byte, two registers.
                    let byte_off = b.ins().ushr_imm_u(off, 3);
                    let base = b.ins().iadd(bytes, byte_off);
                    valid_bases.push(b.ins().select(is_null, zero, base));
                    valid_shifts.push(b.ins().band_imm_u(off, 7));
                }
            }
            // Row loop, emitted twice: with no validity code when every column is all valid
            // (the usual case), and with it. The budget gives each term a column base and, with
            // validity, its validity registers, then each parameter word one register from what
            // is left; the pointer to the rest stays live only while some word is not hoisted. A
            // term past that reads its word beside the compare. The allocator may still spill a
            // value that is live across both loops, such as a column base.
            let zero_all = b.ins().iconst(ptr_ty, 0);
            let any_validity = valid_bases
                .iter()
                .fold(zero_all, |acc, &v| b.ins().bor(acc, v));
            let fast_pre = b.create_block();
            let general_pre = b.create_block();
            b.ins().brif(any_validity, general_pre, &[], fast_pre, &[]);

            let emit_loop = |b: &mut FunctionBuilder<'_>,
                             pre: cranelift_codegen::ir::Block,
                             with_validity: bool|
             -> Result<()> {
                let held =
                    loop_fixed + terms.len() * (1 + if with_validity { valid_regs } else { 0 });
                let hoisted_params = hoisted_params(gp_regs, held + helper_regs, terms.len());
                let loop_hdr = b.create_block();
                let loop_body = b.create_block();
                let fail_blk = b.create_block();
                let store_blk = b.create_block();

                b.switch_to_block(pre);
                b.seal_block(pre);
                let idx_var = b.declare_var(ptr_ty);
                let zero_idx = b.ins().iconst(ptr_ty, 0);
                b.def_var(idx_var, zero_idx);
                let param_words: Vec<_> = terms[..hoisted_params]
                    .iter()
                    .map(|t| {
                        b.ins()
                            .load(I64, notrap, params_ptr, i32::from(t.param_idx) * 8)
                    })
                    .collect();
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
                    let eval_blk = b.create_block();
                    if with_validity {
                        let has_valid = b.ins().icmp(IntCC::NotEqual, valid_bases[i], zero_ptr);
                        let chk_blk = b.create_block();
                        b.ins().brif(has_valid, chk_blk, &[], eval_blk, &[]);

                        b.switch_to_block(chk_blk);
                        b.seal_block(chk_blk);
                        let (v_byte, bit_shift) = if fused_bit_address {
                            let bit_pos = b.ins().iadd(cur_i, valid_bases[i]);
                            let byte_addr = b.ins().ushr_imm_u(bit_pos, 3);
                            (
                                b.ins().load(I8, notrap, byte_addr, 0),
                                b.ins().band_imm_u(bit_pos, 7),
                            )
                        } else {
                            let bit_pos = b.ins().iadd(cur_i, valid_shifts[i]);
                            let byte_off = b.ins().ushr_imm_u(bit_pos, 3);
                            let v_addr = b.ins().iadd(valid_bases[i], byte_off);
                            (
                                b.ins().load(I8, notrap, v_addr, 0),
                                b.ins().band_imm_u(bit_pos, 7),
                            )
                        };
                        let v_bit = b.ins().ushr(v_byte, bit_shift);
                        let v_masked = b.ins().band_imm_u(v_bit, 1);
                        let is_valid = b.ins().icmp_imm_s(IntCC::NotEqual, v_masked, 0);
                        b.ins().brif(is_valid, eval_blk, &[], fail_blk, &[]);
                    } else {
                        b.ins().jump(eval_blk, &[]);
                    }
                    b.switch_to_block(eval_blk);
                    b.seal_block(eval_blk);

                    let param_word = match param_words.get(i) {
                        Some(&w) => w,
                        None => b
                            .ins()
                            .load(I64, notrap, params_ptr, i32::from(t.param_idx) * 8),
                    };
                    let ok = match t.kind {
                        NativeTermKind::Int64 => {
                            let addr = b.ins().iadd(col_bases[i], off_8);
                            let val = b.ins().load(I64, notrap, addr, 0);
                            let cc = signed_cc(t.op)?;
                            b.ins().icmp(cc, val, param_word)
                        }
                        NativeTermKind::Float64 => {
                            let addr = b.ins().iadd(col_bases[i], off_8);
                            let col_f = b.ins().load(F64, notrap, addr, 0);
                            let p_f = b.ins().bitcast(F64, cast_flags, param_word);
                            let call =
                                b.ins()
                                    .call_indirect(f64_sig_ref, f64_cmp_fn, &[col_f, p_f]);
                            let cmp_i32 = b.inst_results(call)[0];
                            let cc = signed_cc(t.op)?;
                            b.ins().icmp_imm_s(cc, cmp_i32, 0)
                        }
                        NativeTermKind::Bool => {
                            let addr = b.ins().iadd(col_bases[i], cur_i);
                            let val = b.ins().load(I8, notrap, addr, 0);
                            let p_i8 = b.ins().ireduce(I8, param_word);
                            let cc = unsigned_cc(t.op)?;
                            b.ins().icmp(cc, val, p_i8)
                        }
                        NativeTermKind::StringView => {
                            let addr = b.ins().iadd(col_bases[i], off_16);
                            let p_sv_ptr = if ptr_ty == I64 {
                                param_word
                            } else {
                                b.ins().ireduce(ptr_ty, param_word)
                            };
                            match t.op {
                                BinaryOp::Eq | BinaryOp::StrictEq => {
                                    let call = b.ins().call_indirect(
                                        sv_sig_ref,
                                        sv_eq_fn,
                                        &[addr, p_sv_ptr],
                                    );
                                    let eq = b.inst_results(call)[0];
                                    b.ins().icmp_imm_s(IntCC::NotEqual, eq, 0)
                                }
                                BinaryOp::Ne | BinaryOp::StrictNe => {
                                    let call = b.ins().call_indirect(
                                        sv_sig_ref,
                                        sv_eq_fn,
                                        &[addr, p_sv_ptr],
                                    );
                                    let eq = b.inst_results(call)[0];
                                    b.ins().icmp_imm_s(IntCC::Equal, eq, 0)
                                }
                                other => {
                                    let call = b.ins().call_indirect(
                                        sv_sig_ref,
                                        sv_cmp_fn,
                                        &[addr, p_sv_ptr],
                                    );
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

                Ok(())
            };
            emit_loop(&mut b, fast_pre, false)?;
            emit_loop(&mut b, general_pre, true)?;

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

#[cfg(all(test, feature = "jit"))]
mod tests {
    use super::*;

    #[test]
    fn a_loop_that_calls_a_helper_budgets_the_callee_saved_registers() {
        let (plain, _) = register_budget(false);
        let (calling, pins) = register_budget(true);
        assert!(calling < plain);
        assert_eq!(pins, 0);
        // Two column bases, four fixed values, one helper pointer leave nothing to hoist into.
        assert_eq!(hoisted_params(calling, 4 + 2 + 1, 3), 0);
    }

    #[test]
    fn hoisting_spends_the_spare_registers_on_words_and_keeps_one_for_the_pointer() {
        assert_eq!(hoisted_params(14, 7, 3), 3);
        assert_eq!(hoisted_params(14, 10, 4), 4);
        assert_eq!(hoisted_params(14, 11, 4), 2);
        assert_eq!(hoisted_params(14, 14, 4), 0);
        assert_eq!(hoisted_params(14, 20, 4), 0);
    }
}
