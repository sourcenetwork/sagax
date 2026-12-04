//! [`super::KernelClass::FilterLoop`] Cranelift codegen: one pass over the rows of a filter
//! stage whose parts include a string or bytes comparison.
//!
//! Each selected row enters the parts in the order the run passes in and leaves at the first one
//! it fails, so a row never reads a column past the part that drops it. The stage reads the
//! selection in any of its three forms and writes the form the driver asks for, and adds to the
//! per-part drop and evaluation counters exactly what the part-at-a-time interpreter adds: a
//! part is evaluated by the rows that passed every part before it, and drops those that fail it.
//! The counters come from one histogram of the position each row left at, so a row costs one
//! increment, not one per part.
//!
//! Invariants: no part can fail with an error (each is a comparison, a null cell fails it), so
//! the interpreter's least (position, row) error rule is vacuous here and the output equals the
//! part-at-a-time result; views are compared inline up to their length and 4-byte prefix (and, up
//! to 12 bytes, their inline bytes) before the element function is called; a bad argument block
//! (a row past the domain, a part id out of range) returns status 1 with the counters unwritten.
//! Pointers are 64-bit: a 32-bit target has no native tier.

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::types::{F64, I8, I32, I64};
use cranelift_codegen::ir::{
    AbiParam, Block, InstBuilder, MemFlagsData, SigRef, Signature, UserFuncName, Value,
};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Switch};
use sagax_core::{Result, SagaxError};
use sagax_data::native::{
    FORM_BITMAP, FORM_FLAT, FORM_INDICES, FilterArgs, FilterPart, FilterShape, NativeCtx, PartKind,
    PartOp,
};

use super::JitCompiler;
use crate::HelperTable;

/// Generate the filter stage of `shape`:
/// `extern "C" fn(ctx: *const NativeCtx, args: *const FilterArgs) -> u32`.
pub(super) fn build_filter_loop(
    compiler: &JitCompiler,
    shape: &FilterShape,
) -> Result<cranelift_codegen::Context> {
    if compiler.isa.pointer_type() != I64 {
        return Err(SagaxError::JitRejected(
            "the native filter loop needs 64-bit pointers".to_owned(),
        ));
    }
    if shape.parts.is_empty() {
        return Err(SagaxError::JitRejected(
            "a filter loop needs at least one part".to_owned(),
        ));
    }
    let mut sig = Signature::new(compiler.isa.default_call_conv());
    sig.params.push(AbiParam::new(I64)); // ctx
    sig.params.push(AbiParam::new(I64)); // args
    sig.returns.push(AbiParam::new(I32));
    let mut view_sig = Signature::new(compiler.isa.default_call_conv());
    view_sig.params.push(AbiParam::new(I64));
    view_sig.params.push(AbiParam::new(I64));
    view_sig.returns.push(AbiParam::new(I32));
    let mut f64_sig = Signature::new(compiler.isa.default_call_conv());
    f64_sig.params.push(AbiParam::new(F64));
    f64_sig.params.push(AbiParam::new(F64));
    f64_sig.returns.push(AbiParam::new(I32));

    let mut ctx = cranelift_codegen::Context::new();
    ctx.func = cranelift_codegen::ir::Function::with_name_signature(UserFuncName::user(0, 6), sig);
    let view_sig = ctx.func.import_signature(view_sig);
    let f64_sig = ctx.func.import_signature(f64_sig);

    let mut fn_ctx = FunctionBuilderContext::new();
    {
        let mut b = FunctionBuilder::new(&mut ctx.func, &mut fn_ctx);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        let ctx_p = b.block_params(entry)[0];
        let args = b.block_params(entry)[1];
        let nt = MemFlagsData::new().with_notrap();
        macro_rules! arg {
            ($ty:expr, $field:ident) => {
                b.ins().load(
                    $ty,
                    nt,
                    args,
                    core::mem::offset_of!(FilterArgs, $field) as i32,
                )
            };
        }
        let cols = arg!(I64, cols);
        let valids = arg!(I64, valids);
        let params = arg!(I64, params);
        let order = arg!(I64, order);
        let order_len = arg!(I64, order_len);
        let rows = arg!(I64, rows);
        let in_form = arg!(I32, in_form);
        let out_form = arg!(I32, out_form);
        let in_count = arg!(I64, in_count);
        let in_ptr = arg!(I64, in_ptr);
        let out_ptr = arg!(I64, out_ptr);
        let out_count = arg!(I64, out_count);
        let hist = arg!(I64, hist);
        let drops = arg!(I64, drops);
        let evals = arg!(I64, evals);
        let helpers = b.ins().load(
            I64,
            nt,
            ctx_p,
            core::mem::offset_of!(NativeCtx, helpers) as i32,
        );
        let sv_eq_fn = b.ins().load(
            I64,
            nt,
            helpers,
            core::mem::offset_of!(HelperTable, string_view_eq) as i32,
        );
        let sv_cmp_fn = b.ins().load(
            I64,
            nt,
            helpers,
            core::mem::offset_of!(HelperTable, string_view_cmp) as i32,
        );
        let f64_cmp_fn = b.ins().load(
            I64,
            nt,
            helpers,
            core::mem::offset_of!(HelperTable, cmp_canon_f64) as i32,
        );

        let row = b.declare_var(I64);
        let pos = b.declare_var(I64);
        let wi = b.declare_var(I64);
        let word = b.declare_var(I64);
        let out_n = b.declare_var(I64);
        let p = b.declare_var(I64);
        let (fetch, body, done, bad) = (
            b.create_block(),
            b.create_block(),
            b.create_block(),
            b.create_block(),
        );

        let zero = b.ins().iconst(I64, 0);
        for v in [pos, word, out_n] {
            b.def_var(v, zero);
        }
        let minus1 = b.ins().iconst(I64, -1);
        b.def_var(wi, minus1);

        // Clear the leave histogram (order_len + 1 words) and, for a bitmap output, its words.
        let one = b.ins().iconst(I64, 1);
        let hist_n = b.ins().iadd(order_len, one);
        zero_words(&mut b, nt, hist, hist_n);
        let c63 = b.ins().iconst(I64, 63);
        let sum = b.ins().iadd(rows, c63);
        let six = b.ins().iconst(I64, 6);
        let nwords = b.ins().ushr(sum, six);
        let bm = b.ins().iconst(I32, i64::from(FORM_BITMAP));
        let out_bm = b.ins().icmp(IntCC::Equal, out_form, bm);
        let (clear_out, started) = (b.create_block(), b.create_block());
        b.ins().brif(out_bm, clear_out, &[], started, &[]);
        b.switch_to_block(clear_out);
        zero_words(&mut b, nt, out_ptr, nwords);
        b.ins().jump(started, &[]);
        b.switch_to_block(started);
        b.ins().jump(fetch, &[]);

        // Fetch the next selected row into `row`, or finish.
        b.switch_to_block(fetch);
        let (f_flat, f_idx, f_bm, f_check) = (
            b.create_block(),
            b.create_block(),
            b.create_block(),
            b.create_block(),
        );
        let flat_c = b.ins().iconst(I32, i64::from(FORM_FLAT));
        let idx_c = b.ins().iconst(I32, i64::from(FORM_INDICES));
        let is_flat = b.ins().icmp(IntCC::Equal, in_form, flat_c);
        let not_flat = b.create_block();
        b.ins().brif(is_flat, f_flat, &[], not_flat, &[]);
        b.switch_to_block(not_flat);
        let is_idx = b.ins().icmp(IntCC::Equal, in_form, idx_c);
        b.ins().brif(is_idx, f_idx, &[], f_bm, &[]);

        b.switch_to_block(f_flat);
        let pv = b.use_var(pos);
        let more = b.ins().icmp(IntCC::UnsignedLessThan, pv, in_count);
        let take = b.create_block();
        b.ins().brif(more, take, &[], done, &[]);
        b.switch_to_block(take);
        let pv = b.use_var(pos);
        b.def_var(row, pv);
        let np = b.ins().iadd(pv, one);
        b.def_var(pos, np);
        b.ins().jump(f_check, &[]);

        b.switch_to_block(f_idx);
        let pv = b.use_var(pos);
        let more = b.ins().icmp(IntCC::UnsignedLessThan, pv, in_count);
        let take = b.create_block();
        b.ins().brif(more, take, &[], done, &[]);
        b.switch_to_block(take);
        let pv = b.use_var(pos);
        let two = b.ins().iconst(I64, 2);
        let off = b.ins().imul(pv, two);
        let a = b.ins().iadd(in_ptr, off);
        let r16 = b.ins().load(cranelift_codegen::ir::types::I16, nt, a, 0);
        let r = b.ins().uextend(I64, r16);
        b.def_var(row, r);
        let np = b.ins().iadd(pv, one);
        b.def_var(pos, np);
        b.ins().jump(f_check, &[]);

        // A row of the flat or index form past the domain is a bad argument block.
        b.switch_to_block(f_check);
        let r = b.use_var(row);
        let inside = b.ins().icmp(IntCC::UnsignedLessThan, r, rows);
        b.ins().brif(inside, body, &[], bad, &[]);

        // Bitmap: the lowest set bit of the current word, then the next word.
        b.switch_to_block(f_bm);
        let (bm_loop, bm_take, bm_adv, bm_load) = (
            b.create_block(),
            b.create_block(),
            b.create_block(),
            b.create_block(),
        );
        b.ins().jump(bm_loop, &[]);
        b.switch_to_block(bm_loop);
        let w = b.use_var(word);
        let z = b.ins().iconst(I64, 0);
        let has = b.ins().icmp(IntCC::NotEqual, w, z);
        b.ins().brif(has, bm_take, &[], bm_adv, &[]);
        b.switch_to_block(bm_take);
        let w = b.use_var(word);
        let tz = b.ins().ctz(w);
        let wm1 = b.ins().isub(w, one);
        let rest = b.ins().band(w, wm1);
        b.def_var(word, rest);
        let wv = b.use_var(wi);
        let base = b.ins().ishl_imm_u(wv, 6);
        let r = b.ins().iadd(base, tz);
        b.def_var(row, r);
        let inside = b.ins().icmp(IntCC::UnsignedLessThan, r, rows);
        b.ins().brif(inside, body, &[], done, &[]);
        b.switch_to_block(bm_adv);
        let wv = b.use_var(wi);
        let nw = b.ins().iadd(wv, one);
        b.def_var(wi, nw);
        let more = b.ins().icmp(IntCC::UnsignedLessThan, nw, nwords);
        b.ins().brif(more, bm_load, &[], done, &[]);
        b.switch_to_block(bm_load);
        let wv = b.use_var(wi);
        let eight = b.ins().iconst(I64, 8);
        let off = b.ins().imul(wv, eight);
        let a = b.ins().iadd(in_ptr, off);
        let w = b.ins().load(I64, nt, a, 0);
        b.def_var(word, w);
        b.ins().jump(bm_loop, &[]);

        // Row: parts in the run's order until one fails.
        b.switch_to_block(body);
        let z = b.ins().iconst(I64, 0);
        b.def_var(p, z);
        let (part_hdr, part_next, leave, survive, row_done) = (
            b.create_block(),
            b.create_block(),
            b.create_block(),
            b.create_block(),
            b.create_block(),
        );
        b.ins().jump(part_hdr, &[]);
        b.switch_to_block(part_hdr);
        let pv = b.use_var(p);
        let more = b.ins().icmp(IntCC::UnsignedLessThan, pv, order_len);
        let dispatch = b.create_block();
        b.ins().brif(more, dispatch, &[], survive, &[]);
        b.switch_to_block(dispatch);
        let pv = b.use_var(p);
        let four = b.ins().iconst(I64, 4);
        let off = b.ins().imul(pv, four);
        let a = b.ins().iadd(order, off);
        let id32 = b.ins().load(I32, nt, a, 0);
        let id = b.ins().uextend(I64, id32);
        let mut sw = Switch::new();
        let mut part_blocks = Vec::with_capacity(shape.parts.len());
        for i in 0..shape.parts.len() {
            let blk = b.create_block();
            sw.set_entry(i as u128, blk);
            part_blocks.push(blk);
        }
        sw.emit(&mut b, id, bad);
        for (part, blk) in shape.parts.iter().zip(part_blocks) {
            b.switch_to_block(blk);
            emit_part(
                &mut b,
                nt,
                part,
                &Env {
                    cols,
                    valids,
                    params,
                    row,
                    view_sig,
                    f64_sig,
                    sv_eq_fn,
                    sv_cmp_fn,
                    f64_cmp_fn,
                    pass: part_next,
                    fail: leave,
                },
            );
        }
        b.switch_to_block(part_next);
        let pv = b.use_var(p);
        let np = b.ins().iadd(pv, one);
        b.def_var(p, np);
        b.ins().jump(part_hdr, &[]);

        // Left at position p: one histogram increment.
        b.switch_to_block(leave);
        let pv = b.use_var(p);
        bump(&mut b, nt, hist, pv, one);
        b.ins().jump(row_done, &[]);

        // Passed every part: keep the row in the asked form.
        b.switch_to_block(survive);
        bump(&mut b, nt, hist, order_len, one);
        let r = b.use_var(row);
        let (keep_idx, keep_bm, kept) = (b.create_block(), b.create_block(), b.create_block());
        b.ins().brif(out_bm, keep_bm, &[], keep_idx, &[]);
        b.switch_to_block(keep_idx);
        let n = b.use_var(out_n);
        let two = b.ins().iconst(I64, 2);
        let off = b.ins().imul(n, two);
        let a = b.ins().iadd(out_ptr, off);
        let r16 = b.ins().ireduce(cranelift_codegen::ir::types::I16, r);
        b.ins().store(nt, r16, a, 0);
        b.ins().jump(kept, &[]);
        b.switch_to_block(keep_bm);
        let wsel = b.ins().ushr_imm_u(r, 6);
        let eight = b.ins().iconst(I64, 8);
        let off = b.ins().imul(wsel, eight);
        let a = b.ins().iadd(out_ptr, off);
        let cur = b.ins().load(I64, nt, a, 0);
        let bit = b.ins().band_imm_u(r, 63);
        let mask = b.ins().ishl(one, bit);
        let set = b.ins().bor(cur, mask);
        b.ins().store(nt, set, a, 0);
        b.ins().jump(kept, &[]);
        b.switch_to_block(kept);
        // A bitmap counts distinct rows: a repeated index sets its bit once.
        let n = b.use_var(out_n);
        let nn = b.ins().iadd(n, one);
        b.def_var(out_n, nn);
        b.ins().jump(row_done, &[]);

        b.switch_to_block(row_done);
        b.ins().jump(fetch, &[]);

        // Finished: the kept count, then each part's counters from the histogram.
        b.switch_to_block(done);
        let n = b.use_var(out_n);
        b.ins().store(nt, n, out_count, 0);
        let reach = b.declare_var(I64);
        let eight = b.ins().iconst(I64, 8);
        let last_off = b.ins().imul(order_len, eight);
        let last_addr = b.ins().iadd(hist, last_off);
        let kept_rows = b.ins().load(I64, nt, last_addr, 0);
        b.def_var(reach, kept_rows);
        let i = b.declare_var(I64);
        let z = b.ins().iconst(I64, 0);
        b.def_var(i, z);
        let (fold_hdr, fold_body, fold_end) =
            (b.create_block(), b.create_block(), b.create_block());
        b.ins().jump(fold_hdr, &[]);
        b.switch_to_block(fold_hdr);
        let iv = b.use_var(i);
        let go = b.ins().icmp(IntCC::UnsignedLessThan, iv, order_len);
        b.ins().brif(go, fold_body, &[], fold_end, &[]);
        b.switch_to_block(fold_body);
        let iv = b.use_var(i);
        let top = b.ins().isub(order_len, one);
        let q = b.ins().isub(top, iv);
        let off8 = b.ins().imul(q, eight);
        let ha = b.ins().iadd(hist, off8);
        let left = b.ins().load(I64, nt, ha, 0);
        let rv = b.use_var(reach);
        let rv = b.ins().iadd(rv, left);
        b.def_var(reach, rv);
        let four = b.ins().iconst(I64, 4);
        let off4 = b.ins().imul(q, four);
        let oa = b.ins().iadd(order, off4);
        let pid32 = b.ins().load(I32, nt, oa, 0);
        let pid = b.ins().uextend(I64, pid32);
        let poff = b.ins().imul(pid, eight);
        bump_at(&mut b, nt, evals, poff, rv);
        bump_at(&mut b, nt, drops, poff, left);
        let ni = b.ins().iadd(iv, one);
        b.def_var(i, ni);
        b.ins().jump(fold_hdr, &[]);
        b.switch_to_block(fold_end);
        let ok = b.ins().iconst(I32, 0);
        b.ins().return_(&[ok]);

        b.switch_to_block(bad);
        let rc = b.ins().iconst(I32, 1);
        b.ins().return_(&[rc]);

        b.seal_all_blocks();
        b.finalize(compiler.isa.frontend_config());
    }
    Ok(ctx)
}

/// `base[i] += by` for the 64-bit word index `i`.
fn bump(b: &mut FunctionBuilder<'_>, nt: MemFlagsData, base: Value, i: Value, by: Value) {
    let eight = b.ins().iconst(I64, 8);
    let off = b.ins().imul(i, eight);
    bump_at(b, nt, base, off, by);
}

/// `*(base + byte_off) += by`.
fn bump_at(b: &mut FunctionBuilder<'_>, nt: MemFlagsData, base: Value, byte_off: Value, by: Value) {
    let a = b.ins().iadd(base, byte_off);
    let cur = b.ins().load(I64, nt, a, 0);
    let sum = b.ins().iadd(cur, by);
    b.ins().store(nt, sum, a, 0);
}

/// Set `n` 64-bit words at `base` to zero.
fn zero_words(b: &mut FunctionBuilder<'_>, nt: MemFlagsData, base: Value, n: Value) {
    let i = b.declare_var(I64);
    let z = b.ins().iconst(I64, 0);
    b.def_var(i, z);
    let (hdr, body, end) = (b.create_block(), b.create_block(), b.create_block());
    b.ins().jump(hdr, &[]);
    b.switch_to_block(hdr);
    let iv = b.use_var(i);
    let go = b.ins().icmp(IntCC::UnsignedLessThan, iv, n);
    b.ins().brif(go, body, &[], end, &[]);
    b.switch_to_block(body);
    let iv = b.use_var(i);
    let eight = b.ins().iconst(I64, 8);
    let off = b.ins().imul(iv, eight);
    let a = b.ins().iadd(base, off);
    let zero = b.ins().iconst(I64, 0);
    b.ins().store(nt, zero, a, 0);
    let one = b.ins().iconst(I64, 1);
    let ni = b.ins().iadd(iv, one);
    b.def_var(i, ni);
    b.ins().jump(hdr, &[]);
    b.switch_to_block(end);
}

/// What a part block reads and where it continues.
struct Env {
    cols: Value,
    valids: Value,
    params: Value,
    row: cranelift_frontend::Variable,
    view_sig: SigRef,
    f64_sig: SigRef,
    sv_eq_fn: Value,
    sv_cmp_fn: Value,
    f64_cmp_fn: Value,
    pass: Block,
    fail: Block,
}

fn signed_cc(op: PartOp) -> IntCC {
    match op {
        PartOp::Eq => IntCC::Equal,
        PartOp::Ne => IntCC::NotEqual,
        PartOp::Lt => IntCC::SignedLessThan,
        PartOp::Le => IntCC::SignedLessThanOrEqual,
        PartOp::Gt => IntCC::SignedGreaterThan,
        PartOp::Ge => IntCC::SignedGreaterThanOrEqual,
    }
}

fn unsigned_cc(op: PartOp) -> IntCC {
    match op {
        PartOp::Eq => IntCC::Equal,
        PartOp::Ne => IntCC::NotEqual,
        PartOp::Lt => IntCC::UnsignedLessThan,
        PartOp::Le => IntCC::UnsignedLessThanOrEqual,
        PartOp::Gt => IntCC::UnsignedGreaterThan,
        PartOp::Ge => IntCC::UnsignedGreaterThanOrEqual,
    }
}

/// One part for the row in `env.row`: a null cell or a failed comparison goes to `env.fail`,
/// a pass to `env.pass`.
fn emit_part(b: &mut FunctionBuilder<'_>, nt: MemFlagsData, part: &FilterPart, env: &Env) {
    let row = b.use_var(env.row);
    let c_off = i32::from(part.col) * 8;
    let v_off = i32::from(part.col) * 16;
    let base = b.ins().load(I64, nt, env.cols, c_off);
    let vbytes = b.ins().load(I64, nt, env.valids, v_off);
    let voff = b.ins().load(I64, nt, env.valids, v_off + 8);
    let param = b.ins().load(I64, nt, env.params, i32::from(part.param) * 8);

    // Validity: a null pointer means every cell is valid.
    let zero = b.ins().iconst(I64, 0);
    let all_valid = b.ins().icmp(IntCC::Equal, vbytes, zero);
    let (chk, eval) = (b.create_block(), b.create_block());
    b.ins().brif(all_valid, eval, &[], chk, &[]);
    b.switch_to_block(chk);
    let bit_pos = b.ins().iadd(row, voff);
    let byte_idx = b.ins().ushr_imm_u(bit_pos, 3);
    let byte_addr = b.ins().iadd(vbytes, byte_idx);
    let byte = b.ins().load(I8, nt, byte_addr, 0);
    let shift = b.ins().band_imm_u(bit_pos, 7);
    let shift = b.ins().ireduce(I8, shift);
    let bit = b.ins().ushr(byte, shift);
    let bit = b.ins().band_imm_u(bit, 1);
    let valid = b.ins().icmp_imm_s(IntCC::NotEqual, bit, 0);
    b.ins().brif(valid, eval, &[], env.fail, &[]);

    b.switch_to_block(eval);
    let ok = match part.kind {
        PartKind::Int64 => {
            let off = b.ins().imul_imm_u(row, 8);
            let a = b.ins().iadd(base, off);
            let v = b.ins().load(I64, nt, a, 0);
            b.ins().icmp(signed_cc(part.op), v, param)
        }
        PartKind::Float64 => {
            let off = b.ins().imul_imm_u(row, 8);
            let a = b.ins().iadd(base, off);
            let v = b.ins().load(F64, nt, a, 0);
            let pf = b.ins().bitcast(F64, MemFlagsData::new(), param);
            let call = b.ins().call_indirect(env.f64_sig, env.f64_cmp_fn, &[v, pf]);
            let c = b.inst_results(call)[0];
            b.ins().icmp_imm_s(signed_cc(part.op), c, 0)
        }
        PartKind::Bool => {
            let a = b.ins().iadd(base, row);
            let v = b.ins().load(I8, nt, a, 0);
            let pv = b.ins().ireduce(I8, param);
            b.ins().icmp(unsigned_cc(part.op), v, pv)
        }
        PartKind::String | PartKind::Bytes => {
            let off = b.ins().imul_imm_u(row, 16);
            let a = b.ins().iadd(base, off);
            match part.op {
                PartOp::Eq | PartOp::Ne => {
                    let eq = view_eq(b, nt, env, a, param);
                    let want = i64::from(part.op == PartOp::Eq);
                    b.ins().icmp_imm_s(IntCC::Equal, eq, want)
                }
                op => {
                    let c = view_cmp(b, nt, env, a, param);
                    b.ins().icmp_imm_s(signed_cc(op), c, 0)
                }
            }
        }
    };
    b.ins().brif(ok, env.pass, &[], env.fail, &[]);
}

/// Equality of the view at `a` and the view at `bptr` as an `I8` 0 or 1: length first, then the
/// 4-byte prefix, then (up to 12 bytes) the inline bytes; only two long views with equal prefix
/// call the element function.
fn view_eq(
    b: &mut FunctionBuilder<'_>,
    nt: MemFlagsData,
    env: &Env,
    a: Value,
    bptr: Value,
) -> Value {
    let res = b.declare_var(I8);
    let no = b.ins().iconst(I8, 0);
    b.def_var(res, no);
    let la = b.ins().load(I32, nt, a, 0);
    let lb = b.ins().load(I32, nt, bptr, 0);
    let same_len = b.ins().icmp(IntCC::Equal, la, lb);
    let (len_ok, short, long, prefix_ok, join) = (
        b.create_block(),
        b.create_block(),
        b.create_block(),
        b.create_block(),
        b.create_block(),
    );
    b.ins().brif(same_len, len_ok, &[], join, &[]);
    b.switch_to_block(len_ok);
    let c12 = b.ins().iconst(I32, 12);
    let is_short = b.ins().icmp(IntCC::UnsignedLessThanOrEqual, la, c12);
    b.ins().brif(is_short, short, &[], long, &[]);

    // At most 12 bytes: the 12 inline bytes are zero padded, so all of them are compared.
    b.switch_to_block(short);
    let a_lo = b.ins().load(I64, nt, a, 4);
    let b_lo = b.ins().load(I64, nt, bptr, 4);
    let a_hi = b.ins().load(I32, nt, a, 12);
    let b_hi = b.ins().load(I32, nt, bptr, 12);
    let lo = b.ins().icmp(IntCC::Equal, a_lo, b_lo);
    let hi = b.ins().icmp(IntCC::Equal, a_hi, b_hi);
    let both = b.ins().band(lo, hi);
    b.def_var(res, both);
    b.ins().jump(join, &[]);

    b.switch_to_block(long);
    let pa = b.ins().load(I32, nt, a, 4);
    let pb = b.ins().load(I32, nt, bptr, 4);
    let same_prefix = b.ins().icmp(IntCC::Equal, pa, pb);
    b.ins().brif(same_prefix, prefix_ok, &[], join, &[]);
    b.switch_to_block(prefix_ok);
    let call = b
        .ins()
        .call_indirect(env.view_sig, env.sv_eq_fn, &[a, bptr]);
    let rc = b.inst_results(call)[0];
    let eq = b.ins().icmp_imm_s(IntCC::NotEqual, rc, 0);
    b.def_var(res, eq);
    b.ins().jump(join, &[]);

    b.switch_to_block(join);
    b.use_var(res)
}

/// Lexicographic comparison of the views as an `I32` of -1, 0 or 1: the zero-padded 4-byte
/// prefixes as big-endian words, then (both up to 12 bytes) the rest of the inline bytes, then
/// the lengths; the element function is called when a view is longer than 12 bytes and the
/// prefixes are equal.
fn view_cmp(
    b: &mut FunctionBuilder<'_>,
    nt: MemFlagsData,
    env: &Env,
    a: Value,
    bptr: Value,
) -> Value {
    let res = b.declare_var(I32);
    let la = b.ins().load(I32, nt, a, 0);
    let lb = b.ins().load(I32, nt, bptr, 0);
    let pa = b.ins().load(I32, nt, a, 4);
    let pa = b.ins().bswap(pa);
    let pb = b.ins().load(I32, nt, bptr, 4);
    let pb = b.ins().bswap(pb);
    let (prefix_differs, same_prefix, inline_both, call_it, rest_differs, by_len, join) = (
        b.create_block(),
        b.create_block(),
        b.create_block(),
        b.create_block(),
        b.create_block(),
        b.create_block(),
        b.create_block(),
    );
    let differs = b.ins().icmp(IntCC::NotEqual, pa, pb);
    b.ins().brif(differs, prefix_differs, &[], same_prefix, &[]);

    b.switch_to_block(prefix_differs);
    let lt = b.ins().icmp(IntCC::UnsignedLessThan, pa, pb);
    let neg = b.ins().iconst(I32, -1);
    let pos = b.ins().iconst(I32, 1);
    let r = b.ins().select(lt, neg, pos);
    b.def_var(res, r);
    b.ins().jump(join, &[]);

    b.switch_to_block(same_prefix);
    let c12 = b.ins().iconst(I32, 12);
    let a_short = b.ins().icmp(IntCC::UnsignedLessThanOrEqual, la, c12);
    let b_short = b.ins().icmp(IntCC::UnsignedLessThanOrEqual, lb, c12);
    let both = b.ins().band(a_short, b_short);
    b.ins().brif(both, inline_both, &[], call_it, &[]);

    b.switch_to_block(call_it);
    let call = b
        .ins()
        .call_indirect(env.view_sig, env.sv_cmp_fn, &[a, bptr]);
    let c = b.inst_results(call)[0];
    b.def_var(res, c);
    b.ins().jump(join, &[]);

    // Inline bytes 4..12 sit at offset 8 of the view.
    b.switch_to_block(inline_both);
    let wa = b.ins().load(I64, nt, a, 8);
    let wa = b.ins().bswap(wa);
    let wb = b.ins().load(I64, nt, bptr, 8);
    let wb = b.ins().bswap(wb);
    let diff = b.ins().icmp(IntCC::NotEqual, wa, wb);
    b.ins().brif(diff, rest_differs, &[], by_len, &[]);
    b.switch_to_block(rest_differs);
    let lt = b.ins().icmp(IntCC::UnsignedLessThan, wa, wb);
    let neg = b.ins().iconst(I32, -1);
    let pos = b.ins().iconst(I32, 1);
    let r = b.ins().select(lt, neg, pos);
    b.def_var(res, r);
    b.ins().jump(join, &[]);
    // Equal padded bytes: the shorter is the lesser.
    b.switch_to_block(by_len);
    let lt = b.ins().icmp(IntCC::UnsignedLessThan, la, lb);
    let gt = b.ins().icmp(IntCC::UnsignedGreaterThan, la, lb);
    let neg = b.ins().iconst(I32, -1);
    let pos = b.ins().iconst(I32, 1);
    let zero = b.ins().iconst(I32, 0);
    let r = b.ins().select(gt, pos, zero);
    let r = b.ins().select(lt, neg, r);
    b.def_var(res, r);
    b.ins().jump(join, &[]);

    b.switch_to_block(join);
    b.use_var(res)
}
