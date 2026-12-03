//! Fixed-tuple and tagged-varint [`super::KernelClass::LayoutDecode`] Cranelift codegen
//! with strict bounds/tag guards returning `1` for zero-risk `FallbackDecoder` delegation.

use sagax_core::{Result, SagaxError};

#[cfg(feature = "jit")]
use super::KernelClass;
use super::{CompiledKernel, JitCompiler, TaggedDecodeSpec};

pub(super) fn compile_fixed_decode_impl(
    compiler: &JitCompiler,
    num_fields: u16,
) -> Result<CompiledKernel> {
    #[cfg(feature = "jit")]
    {
        use cranelift_codegen::ir::condcodes::IntCC;
        use cranelift_codegen::ir::types::{I8, I32, I64};
        use cranelift_codegen::ir::{AbiParam, InstBuilder, MemFlagsData, Signature, UserFuncName};
        use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};

        let ptr_ty = compiler.isa.pointer_type();
        let notrap = MemFlagsData::new().with_notrap();
        let need_bytes = i64::from(num_fields) * 8;

        let mut sig = Signature::new(compiler.isa.default_call_conv());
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

            b.finalize(compiler.isa.frontend_config());
        }

        let code = compiler.compile_and_verify(ctx)?;
        Ok(CompiledKernel {
            class: KernelClass::LayoutDecode,
            tag: compiler.tag().clone(),
            code,
        })
    }
    #[cfg(not(feature = "jit"))]
    {
        let _ = (compiler, num_fields);
        Err(SagaxError::Unsupported("jit feature disabled".to_owned()))
    }
}

pub(super) fn compile_tagged_varint_decode_impl(
    compiler: &JitCompiler,
    spec: &TaggedDecodeSpec,
) -> Result<CompiledKernel> {
    #[cfg(feature = "jit")]
    {
        use cranelift_codegen::ir::condcodes::IntCC;
        use cranelift_codegen::ir::types::{I8, I32, I64};
        use cranelift_codegen::ir::{
            AbiParam, InstBuilder, MemFlagsData, Signature, StackSlotData, StackSlotKind,
            UserFuncName,
        };
        use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};

        if spec.expected_tags.is_empty() || spec.expected_tags.len() > 64 {
            return Err(SagaxError::JitRejected(
                "TaggedDecode requires 1..=64 projected fields".to_owned(),
            ));
        }

        let ptr_ty = compiler.isa.pointer_type();
        let notrap = MemFlagsData::new().with_notrap();
        let uvarint_off = core::mem::offset_of!(crate::HelperTable, read_uvarint) as i32;

        let mut sig = Signature::new(compiler.isa.default_call_conv());
        sig.params.push(AbiParam::new(ptr_ty)); // helpers
        sig.params.push(AbiParam::new(ptr_ty)); // raw
        sig.params.push(AbiParam::new(ptr_ty)); // raw_len
        sig.params.push(AbiParam::new(ptr_ty)); // out_i64
        sig.params.push(AbiParam::new(ptr_ty)); // out_valid
        sig.returns.push(AbiParam::new(I32));

        let mut uv_sig = Signature::new(compiler.isa.default_call_conv());
        uv_sig.params.push(AbiParam::new(ptr_ty)); // buf
        uv_sig.params.push(AbiParam::new(ptr_ty)); // len
        uv_sig.params.push(AbiParam::new(ptr_ty)); // *mut pos
        uv_sig.params.push(AbiParam::new(ptr_ty)); // *mut out_val
        uv_sig.returns.push(AbiParam::new(I32));

        let mut ctx = cranelift_codegen::Context::new();
        ctx.func =
            cranelift_codegen::ir::Function::with_name_signature(UserFuncName::user(0, 4), sig);
        let uv_sig_ref = ctx.func.import_signature(uv_sig);

        let mut fn_ctx = FunctionBuilderContext::new();
        {
            let mut b = FunctionBuilder::new(&mut ctx.func, &mut fn_ctx);
            let pos_slot = b.create_sized_stack_slot(StackSlotData::new(
                StackSlotKind::ExplicitSlot,
                ptr_ty.bytes(),
                3,
            ));
            let val_slot =
                b.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 8, 3));

            let entry = b.create_block();
            let magic_ok = b.create_block();
            let loop_hdr = b.create_block();
            let loop_body = b.create_block();
            let done_check = b.create_block();
            let ok_blk = b.create_block();
            let guard_blk = b.create_block();

            b.append_block_params_for_function_params(entry);
            b.switch_to_block(entry);
            b.seal_block(entry);

            let helpers = b.block_params(entry)[0];
            let raw = b.block_params(entry)[1];
            let raw_len = b.block_params(entry)[2];
            let out_i64 = b.block_params(entry)[3];
            let out_valid = b.block_params(entry)[4];

            let uv_fn = b.ins().load(ptr_ty, notrap, helpers, uvarint_off);
            let pos_ptr = b.ins().stack_addr(ptr_ty, pos_slot, 0);
            let val_ptr = b.ins().stack_addr(ptr_ty, val_slot, 0);

            let magic_len = spec.magic.len() as i64;
            let magic_need = b.ins().iconst(ptr_ty, magic_len);
            let has_magic = b
                .ins()
                .icmp(IntCC::UnsignedGreaterThanOrEqual, raw_len, magic_need);
            b.ins().brif(has_magic, magic_ok, &[], guard_blk, &[]);

            b.switch_to_block(magic_ok);
            b.seal_block(magic_ok);

            for (m_i, &m_byte) in spec.magic.iter().enumerate() {
                let got = b.ins().load(I8, notrap, raw, m_i as i32);
                let cmp = b.ins().icmp_imm_u(IntCC::Equal, got, i64::from(m_byte));
                let nxt = b.create_block();
                b.ins().brif(cmp, nxt, &[], guard_blk, &[]);
                b.switch_to_block(nxt);
                b.seal_block(nxt);
            }

            // Initialize pos = magic_len, then read part_count.
            let init_pos = b.ins().iconst(ptr_ty, magic_len);
            b.ins().store(notrap, init_pos, pos_ptr, 0);
            let call_pc =
                b.ins()
                    .call_indirect(uv_sig_ref, uv_fn, &[raw, raw_len, pos_ptr, val_ptr]);
            let rc_pc = b.inst_results(call_pc)[0];
            let pc_ok = b.ins().icmp_imm_s(IntCC::Equal, rc_pc, 0);
            let chk_pc_blk = b.create_block();
            b.ins().brif(pc_ok, chk_pc_blk, &[], guard_blk, &[]);

            b.switch_to_block(chk_pc_blk);
            b.seal_block(chk_pc_blk);
            let part_count = b.ins().load(I64, notrap, val_ptr, 0);
            let pc_sane = b
                .ins()
                .icmp_imm_u(IntCC::UnsignedLessThanOrEqual, part_count, 4096);
            let p_idx_var = b.declare_var(I64);
            let zero_64 = b.ins().iconst(I64, 0);
            b.def_var(p_idx_var, zero_64);
            b.ins().brif(pc_sane, loop_hdr, &[], guard_blk, &[]);

            b.switch_to_block(loop_hdr);
            let cur_p = b.use_var(p_idx_var);
            let more_parts = b.ins().icmp(IntCC::UnsignedLessThan, cur_p, part_count);
            b.ins().brif(more_parts, loop_body, &[], done_check, &[]);

            b.switch_to_block(loop_body);
            b.seal_block(loop_body);

            // 1. Read wire_tag uvarint.
            let c_tag = b
                .ins()
                .call_indirect(uv_sig_ref, uv_fn, &[raw, raw_len, pos_ptr, val_ptr]);
            let rc_tag = b.inst_results(c_tag)[0];
            let ok_tag = b.ins().icmp_imm_s(IntCC::Equal, rc_tag, 0);
            let after_tag = b.create_block();
            b.ins().brif(ok_tag, after_tag, &[], guard_blk, &[]);
            b.switch_to_block(after_tag);
            b.seal_block(after_tag);
            let wire_tag = b.ins().load(I64, notrap, val_ptr, 0);

            // 2. Skip 1-byte kind (check pos < raw_len).
            let p_k = b.ins().load(ptr_ty, notrap, pos_ptr, 0);
            let has_kind = b.ins().icmp(IntCC::UnsignedLessThan, p_k, raw_len);
            let after_kind = b.create_block();
            b.ins().brif(has_kind, after_kind, &[], guard_blk, &[]);
            b.switch_to_block(after_kind);
            b.seal_block(after_kind);
            let p_k1 = b.ins().iadd_imm_u(p_k, 1);
            b.ins().store(notrap, p_k1, pos_ptr, 0);

            // 3. Optional priority uvarint.
            if spec.has_priority {
                let c_pr =
                    b.ins()
                        .call_indirect(uv_sig_ref, uv_fn, &[raw, raw_len, pos_ptr, val_ptr]);
                let rc_pr = b.inst_results(c_pr)[0];
                let ok_pr = b.ins().icmp_imm_s(IntCC::Equal, rc_pr, 0);
                let after_pr = b.create_block();
                b.ins().brif(ok_pr, after_pr, &[], guard_blk, &[]);
                b.switch_to_block(after_pr);
                b.seal_block(after_pr);
            }

            // 4. Optional name (uvarint len + skip). Bail to fallback if present & non-empty/complex,
            // or bounds-check skip cleanly.
            if spec.has_name {
                let c_nl =
                    b.ins()
                        .call_indirect(uv_sig_ref, uv_fn, &[raw, raw_len, pos_ptr, val_ptr]);
                let rc_nl = b.inst_results(c_nl)[0];
                let ok_nl = b.ins().icmp_imm_s(IntCC::Equal, rc_nl, 0);
                let after_nl = b.create_block();
                b.ins().brif(ok_nl, after_nl, &[], guard_blk, &[]);
                b.switch_to_block(after_nl);
                b.seal_block(after_nl);
                let nlen64 = b.ins().load(I64, notrap, val_ptr, 0);
                let nlen = if ptr_ty == I64 {
                    nlen64
                } else {
                    b.ins().ireduce(ptr_ty, nlen64)
                };
                let cur_pos_n = b.ins().load(ptr_ty, notrap, pos_ptr, 0);
                let rem_n = b.ins().isub(raw_len, cur_pos_n);
                let n_fits = b.ins().icmp(IntCC::UnsignedLessThanOrEqual, nlen, rem_n);
                let after_nskip = b.create_block();
                b.ins().brif(n_fits, after_nskip, &[], guard_blk, &[]);
                b.switch_to_block(after_nskip);
                b.seal_block(after_nskip);
                let new_pos_n = b.ins().iadd(cur_pos_n, nlen);
                b.ins().store(notrap, new_pos_n, pos_ptr, 0);
            }

            // 5. Read payload length and check `payload_len <= raw_len - cur_pos`.
            let c_pl = b
                .ins()
                .call_indirect(uv_sig_ref, uv_fn, &[raw, raw_len, pos_ptr, val_ptr]);
            let rc_pl = b.inst_results(c_pl)[0];
            let ok_pl = b.ins().icmp_imm_s(IntCC::Equal, rc_pl, 0);
            let after_pl = b.create_block();
            b.ins().brif(ok_pl, after_pl, &[], guard_blk, &[]);
            b.switch_to_block(after_pl);
            b.seal_block(after_pl);

            let plen64 = b.ins().load(I64, notrap, val_ptr, 0);
            let plen = if ptr_ty == I64 {
                plen64
            } else {
                b.ins().ireduce(ptr_ty, plen64)
            };
            let pay_start = b.ins().load(ptr_ty, notrap, pos_ptr, 0);
            let rem = b.ins().isub(raw_len, pay_start);
            let p_fits = b.ins().icmp(IntCC::UnsignedLessThanOrEqual, plen, rem);
            let dispatch_blk = b.create_block();
            b.ins().brif(p_fits, dispatch_blk, &[], guard_blk, &[]);

            b.switch_to_block(dispatch_blk);
            b.seal_block(dispatch_blk);

            let one_b = b.ins().iconst(I8, 1);
            let next_part_blk = b.create_block();
            for (slot_idx, &exp_tag) in spec.expected_tags.iter().enumerate() {
                let is_tag = b
                    .ins()
                    .icmp_imm_u(IntCC::Equal, wire_tag, i64::from(exp_tag));
                let hit_blk = b.create_block();
                let miss_blk = b.create_block();
                b.ins().brif(is_tag, hit_blk, &[], miss_blk, &[]);

                b.switch_to_block(hit_blk);
                b.seal_block(hit_blk);
                let is_8 = b.ins().icmp_imm_u(IntCC::Equal, plen64, 8);
                let read8_blk = b.create_block();
                b.ins().brif(is_8, read8_blk, &[], guard_blk, &[]);

                b.switch_to_block(read8_blk);
                b.seal_block(read8_blk);
                let pay_addr = b.ins().iadd(raw, pay_start);
                let decoded_i64 = b.ins().load(I64, notrap, pay_addr, 0);
                b.ins()
                    .store(notrap, decoded_i64, out_i64, (slot_idx as i32) * 8);
                b.ins().store(notrap, one_b, out_valid, slot_idx as i32);
                b.ins().jump(next_part_blk, &[]);

                b.switch_to_block(miss_blk);
                b.seal_block(miss_blk);
            }
            b.ins().jump(next_part_blk, &[]);

            b.switch_to_block(next_part_blk);
            b.seal_block(next_part_blk);
            let pay_end = b.ins().iadd(pay_start, plen);
            b.ins().store(notrap, pay_end, pos_ptr, 0);
            let next_p = b.ins().iadd_imm_u(cur_p, 1);
            b.def_var(p_idx_var, next_p);
            b.ins().jump(loop_hdr, &[]);
            b.seal_block(loop_hdr);

            b.switch_to_block(done_check);
            b.seal_block(done_check);
            let final_pos = b.ins().load(ptr_ty, notrap, pos_ptr, 0);
            let at_end = b.ins().icmp(IntCC::Equal, final_pos, raw_len);
            b.ins().brif(at_end, ok_blk, &[], guard_blk, &[]);

            b.switch_to_block(ok_blk);
            b.seal_block(ok_blk);
            let ok_ret = b.ins().iconst(I32, 0);
            b.ins().return_(&[ok_ret]);

            b.switch_to_block(guard_blk);
            b.seal_block(guard_blk);
            let fb_ret = b.ins().iconst(I32, 1);
            b.ins().return_(&[fb_ret]);

            b.finalize(compiler.isa.frontend_config());
        }

        let code = compiler.compile_and_verify(ctx)?;
        Ok(CompiledKernel {
            class: KernelClass::LayoutDecode,
            tag: compiler.tag().clone(),
            code,
        })
    }
    #[cfg(not(feature = "jit"))]
    {
        let _ = (compiler, spec);
        Err(SagaxError::Unsupported("jit feature disabled".to_owned()))
    }
}
