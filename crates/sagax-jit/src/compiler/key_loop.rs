//! [`super::KernelClass::KeyLoop`] Cranelift codegen: the hash of the key columns of one key
//! shape in one pass over the rows, and the key equality of a probe.
//!
//! Hash mode writes, for each selected row, the hash `hash_key_columns` writes: the start hash,
//! then each key column mixed in with `hash_word` (a NULL cell mixes `NULL_WORD`; an `f64` mixes
//! the word of `f64_key_word`; a string or bytes view mixes its bytes with the element function).
//! `hash_word` is lowered inline: it is the 64x64 multiply of the rapidhash v3 nano form on the
//! two factors `w ^ secret[1]` and `w ^ (h ^ 8)`, folded `lo ^ hi`. A row runs every column
//! before the next row starts; that equals updating the hash array one column at a time because
//! each row's hash depends on that row alone (`KeyLoop.lean`). The selection is read in any of its
//! three forms; the rows not selected are not written.
//!
//! Equality mode compares the key of each (probe row, build row) pair column by column and writes
//! one byte per pair, by the `total_cmp` rule: same-kind fixed-width columns compare words (an
//! `f64` by its canonical bits), an Int64 column equals a Float64 column when the float is an
//! exact integer of the same value, views compare length, 4-byte prefix and inline bytes in the
//! generated code and call the element function only for two long views with equal prefix, and
//! any other pair of kinds never matches. A NULL cell never matches, except that with
//! `null_equal` set two NULL cells match (a group by), as the reference's key wrapper does.
//!
//! Invariants: no part of the stage can fail with an error; a bad argument block (a row at or past
//! the domain, a pair outside either side's rows) returns status 1 with the output partly written;
//! a null cell's data is never dereferenced (a view of a null cell is never hashed or compared);
//! the code holds no address of its own. Pointers are 64-bit: a 32-bit target has no native tier.

use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::types::{F64, I8, I32, I64};
use cranelift_codegen::ir::{
    AbiParam, Block, InstBuilder, MemFlagsData, SigRef, Signature, UserFuncName, Value,
};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use sagax_core::hash::{HASH_SECRETS, HASH_START, NULL_WORD};
use sagax_core::{Result, SagaxError};
use sagax_data::native::{KEY_MODE_EQ, KeyArgs, KeyKind, KeyShape, NativeCtx};

use super::JitCompiler;
use super::filter_loop::view_eq;
use super::selection::Selection;
use crate::HelperTable;

/// Where one key column of one side is read: its data, and its validity bytes and bit offset
/// (a null bytes pointer means every cell is valid).
struct Side {
    base: Value,
    vbytes: Value,
    voff: Value,
}

/// What the equality blocks need besides the sides.
struct EqEnv<'a> {
    probe: &'a [Side],
    build: &'a [Side],
    shape: &'a KeyShape,
    null_equal: Value,
    view_sig: SigRef,
    sv_eq_fn: Value,
    fail: Block,
}

/// Generate the stage of `shape`:
/// `extern "C" fn(ctx: *const NativeCtx, args: *const KeyArgs) -> u32`.
pub(super) fn build_key_loop(
    compiler: &JitCompiler,
    shape: &KeyShape,
) -> Result<cranelift_codegen::Context> {
    if compiler.isa.pointer_type() != I64 {
        return Err(SagaxError::JitRejected(
            "the native key loop needs 64-bit pointers".to_owned(),
        ));
    }
    if shape.cols.is_empty() {
        return Err(SagaxError::JitRejected(
            "a key loop needs at least one key column".to_owned(),
        ));
    }
    if shape.cols.len() != shape.build_cols.len() {
        return Err(SagaxError::JitRejected(
            "the key shape has a different number of columns on its two sides".to_owned(),
        ));
    }
    let n = shape.cols.len();
    let mut sig = Signature::new(compiler.isa.default_call_conv());
    sig.params.push(AbiParam::new(I64)); // ctx
    sig.params.push(AbiParam::new(I64)); // args
    sig.returns.push(AbiParam::new(I32));
    let mut view_sig = Signature::new(compiler.isa.default_call_conv());
    view_sig.params.push(AbiParam::new(I64));
    view_sig.params.push(AbiParam::new(I64));
    view_sig.returns.push(AbiParam::new(I32));
    let mut hash_sig = Signature::new(compiler.isa.default_call_conv());
    hash_sig.params.push(AbiParam::new(I64));
    hash_sig.params.push(AbiParam::new(I64));
    hash_sig.returns.push(AbiParam::new(I64));

    let mut ctx = cranelift_codegen::Context::new();
    ctx.func = cranelift_codegen::ir::Function::with_name_signature(UserFuncName::user(0, 7), sig);
    let view_sig = ctx.func.import_signature(view_sig);
    let hash_sig = ctx.func.import_signature(hash_sig);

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
                    core::mem::offset_of!(KeyArgs, $field) as i32,
                )
            };
        }
        let mode = arg!(I32, mode);
        let in_form = arg!(I32, in_form);
        let null_equal = arg!(I32, null_equal);
        let cols = arg!(I64, cols);
        let valids = arg!(I64, valids);
        let rows = arg!(I64, rows);
        let in_count = arg!(I64, in_count);
        let in_ptr = arg!(I64, in_ptr);
        let hashes = arg!(I64, hashes);
        let build_cols = arg!(I64, build_cols);
        let build_valids = arg!(I64, build_valids);
        let build_rows = arg!(I64, build_rows);
        let pairs = arg!(I64, pairs);
        let probe_idx = arg!(I64, probe_idx);
        let build_idx = arg!(I64, build_idx);
        let matches = arg!(I64, matches);
        let helpers = b.ins().load(
            I64,
            nt,
            ctx_p,
            core::mem::offset_of!(NativeCtx, helpers) as i32,
        );
        let hash_view_fn = b.ins().load(
            I64,
            nt,
            helpers,
            core::mem::offset_of!(HelperTable, hash_view) as i32,
        );
        let sv_eq_fn = b.ins().load(
            I64,
            nt,
            helpers,
            core::mem::offset_of!(HelperTable, string_view_eq) as i32,
        );

        let (hash_start, eq_start, done, bad) = (
            b.create_block(),
            b.create_block(),
            b.create_block(),
            b.create_block(),
        );
        let is_eq = b
            .ins()
            .icmp_imm_s(IntCC::Equal, mode, i64::from(KEY_MODE_EQ));
        b.ins().brif(is_eq, eq_start, &[], hash_start, &[]);

        // Hash mode: each selected row gets its hash.
        b.switch_to_block(hash_start);
        let probe = load_sides(&mut b, nt, cols, valids, n);
        let c63 = b.ins().iconst(I64, 63);
        let sum = b.ins().iadd(rows, c63);
        let nwords = b.ins().ushr_imm_u(sum, 6);
        let sel = Selection::new(&mut b, in_form, in_count, in_ptr, rows, nwords);
        let hash_body = b.create_block();
        b.ins().jump(sel.fetch, &[]);
        sel.emit_fetch(&mut b, nt, hash_body, done, bad);

        b.switch_to_block(hash_body);
        let acc = b.declare_var(I64);
        let start = b.ins().iconst(I64, HASH_START as i64);
        b.def_var(acc, start);
        let null_w = b.ins().iconst(I64, NULL_WORD as i64);
        let row = b.use_var(sel.row);
        for (kind, side) in shape.cols.iter().zip(&probe) {
            let valid = cell_valid(&mut b, nt, side, row);
            match kind {
                KeyKind::String | KeyKind::Bytes => {
                    let (hash_it, null_it, next) =
                        (b.create_block(), b.create_block(), b.create_block());
                    b.ins().brif(valid, hash_it, &[], null_it, &[]);
                    b.switch_to_block(hash_it);
                    let addr = cell_addr(&mut b, side.base, row, 16);
                    let h = b.use_var(acc);
                    let call = b.ins().call_indirect(hash_sig, hash_view_fn, &[h, addr]);
                    let r = b.inst_results(call)[0];
                    b.def_var(acc, r);
                    b.ins().jump(next, &[]);
                    b.switch_to_block(null_it);
                    let h = b.use_var(acc);
                    let r = hash_word(&mut b, h, null_w);
                    b.def_var(acc, r);
                    b.ins().jump(next, &[]);
                    b.switch_to_block(next);
                }
                KeyKind::Int64 | KeyKind::Timestamp | KeyKind::Float64 | KeyKind::Bool => {
                    let w = match kind {
                        KeyKind::Float64 => {
                            let f = load_f64(&mut b, nt, side.base, row);
                            f64_key_word(&mut b, f)
                        }
                        KeyKind::Bool => {
                            let byte = load_u8(&mut b, nt, side.base, row);
                            let on = b.ins().icmp_imm_s(IntCC::NotEqual, byte, 0);
                            b.ins().uextend(I64, on)
                        }
                        _ => load_i64(&mut b, nt, side.base, row),
                    };
                    let w = b.ins().select(valid, w, null_w);
                    let h = b.use_var(acc);
                    let r = hash_word(&mut b, h, w);
                    b.def_var(acc, r);
                }
            }
        }
        let h = b.use_var(acc);
        let slot = cell_addr(&mut b, hashes, row, 8);
        b.ins().store(nt, h, slot, 0);
        b.ins().jump(sel.fetch, &[]);

        // Equality mode: one byte per (probe row, build row) pair.
        b.switch_to_block(eq_start);
        let probe = load_sides(&mut b, nt, cols, valids, n);
        let build = load_sides(&mut b, nt, build_cols, build_valids, n);
        let null_eq = b.ins().icmp_imm_s(IntCC::NotEqual, null_equal, 0);
        let i = b.declare_var(I64);
        let zero = b.ins().iconst(I64, 0);
        b.def_var(i, zero);
        let res = b.declare_var(I8);
        let (hdr, pair_body, pair_cols, ok_blk, fail_blk, store_blk) = (
            b.create_block(),
            b.create_block(),
            b.create_block(),
            b.create_block(),
            b.create_block(),
            b.create_block(),
        );
        b.ins().jump(hdr, &[]);
        b.switch_to_block(hdr);
        let iv = b.use_var(i);
        let more = b.ins().icmp(IntCC::UnsignedLessThan, iv, pairs);
        b.ins().brif(more, pair_body, &[], done, &[]);

        b.switch_to_block(pair_body);
        let iv = b.use_var(i);
        let off4 = b.ins().imul_imm_u(iv, 4);
        let pa_addr = b.ins().iadd(probe_idx, off4);
        let pa32 = b.ins().load(I32, nt, pa_addr, 0);
        let pa = b.ins().uextend(I64, pa32);
        let pb_addr = b.ins().iadd(build_idx, off4);
        let pb32 = b.ins().load(I32, nt, pb_addr, 0);
        let pb = b.ins().uextend(I64, pb32);
        let in_a = b.ins().icmp(IntCC::UnsignedLessThan, pa, rows);
        let in_b = b.ins().icmp(IntCC::UnsignedLessThan, pb, build_rows);
        let inside = b.ins().band(in_a, in_b);
        b.ins().brif(inside, pair_cols, &[], bad, &[]);

        b.switch_to_block(pair_cols);
        let env = EqEnv {
            probe: &probe,
            build: &build,
            shape,
            null_equal: null_eq,
            view_sig,
            sv_eq_fn,
            fail: fail_blk,
        };
        for k in 0..n {
            emit_eq_column(&mut b, nt, &env, k, pa, pb);
        }
        b.ins().jump(ok_blk, &[]);
        b.switch_to_block(ok_blk);
        let yes = b.ins().iconst(I8, 1);
        b.def_var(res, yes);
        b.ins().jump(store_blk, &[]);
        b.switch_to_block(fail_blk);
        let no = b.ins().iconst(I8, 0);
        b.def_var(res, no);
        b.ins().jump(store_blk, &[]);
        b.switch_to_block(store_blk);
        let iv = b.use_var(i);
        let out = b.ins().iadd(matches, iv);
        let r = b.use_var(res);
        b.ins().store(nt, r, out, 0);
        let one = b.ins().iconst(I64, 1);
        let ni = b.ins().iadd(iv, one);
        b.def_var(i, ni);
        b.ins().jump(hdr, &[]);

        b.switch_to_block(done);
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

/// Load the data pointer, validity bytes pointer and bit offset of the first `n` key columns.
fn load_sides(
    b: &mut FunctionBuilder<'_>,
    nt: MemFlagsData,
    cols: Value,
    valids: Value,
    n: usize,
) -> Vec<Side> {
    (0..n)
        .map(|k| {
            let c = (k * 8) as i32;
            let v = (k * 16) as i32;
            Side {
                base: b.ins().load(I64, nt, cols, c),
                vbytes: b.ins().load(I64, nt, valids, v),
                voff: b.ins().load(I64, nt, valids, v + 8),
            }
        })
        .collect()
}

/// `base + row * width`.
fn cell_addr(b: &mut FunctionBuilder<'_>, base: Value, row: Value, width: i64) -> Value {
    let w = b.ins().iconst(I64, width);
    let off = b.ins().imul(row, w);
    b.ins().iadd(base, off)
}

fn load_i64(b: &mut FunctionBuilder<'_>, nt: MemFlagsData, base: Value, row: Value) -> Value {
    let a = cell_addr(b, base, row, 8);
    b.ins().load(I64, nt, a, 0)
}

fn load_f64(b: &mut FunctionBuilder<'_>, nt: MemFlagsData, base: Value, row: Value) -> Value {
    let a = cell_addr(b, base, row, 8);
    b.ins().load(F64, nt, a, 0)
}

fn load_u8(b: &mut FunctionBuilder<'_>, nt: MemFlagsData, base: Value, row: Value) -> Value {
    let a = b.ins().iadd(base, row);
    b.ins().load(I8, nt, a, 0)
}

/// Whether the cell of `row` is valid, as an `I8` 0 or 1: a null validity pointer means every cell
/// is valid, else the bit `voff + row` of the bytes.
fn cell_valid(b: &mut FunctionBuilder<'_>, nt: MemFlagsData, side: &Side, row: Value) -> Value {
    let res = b.declare_var(I8);
    let yes = b.ins().iconst(I8, 1);
    b.def_var(res, yes);
    let zero = b.ins().iconst(I64, 0);
    let has_bits = b.ins().icmp(IntCC::NotEqual, side.vbytes, zero);
    let (chk, join) = (b.create_block(), b.create_block());
    b.ins().brif(has_bits, chk, &[], join, &[]);
    b.switch_to_block(chk);
    let bit_pos = b.ins().iadd(row, side.voff);
    let byte_idx = b.ins().ushr_imm_u(bit_pos, 3);
    let byte_addr = b.ins().iadd(side.vbytes, byte_idx);
    let byte = b.ins().load(I8, nt, byte_addr, 0);
    let shift = b.ins().band_imm_u(bit_pos, 7);
    let shift = b.ins().ireduce(I8, shift);
    let bit = b.ins().ushr(byte, shift);
    let bit = b.ins().band_imm_u(bit, 1);
    let valid = b.ins().icmp_imm_s(IntCC::NotEqual, bit, 0);
    b.def_var(res, valid);
    b.ins().jump(join, &[]);
    b.switch_to_block(join);
    b.use_var(res)
}

/// `hash_word(h, w)` of `sagax_core::hash`, inline: the 128-bit product of `w ^ secret[1]` and
/// `w ^ (h ^ 8)`, folded `lo ^ hi`.
fn hash_word(b: &mut FunctionBuilder<'_>, h: Value, w: Value) -> Value {
    let s1 = b.ins().iconst(I64, HASH_SECRETS[1] as i64);
    let a = b.ins().bxor(w, s1);
    let eight = b.ins().iconst(I64, 8);
    let h8 = b.ins().bxor(h, eight);
    let bb = b.ins().bxor(w, h8);
    let lo = b.ins().imul(a, bb);
    let hi = b.ins().umulhi(a, bb);
    b.ins().bxor(lo, hi)
}

/// Whether the `f64` is an exact `i64` (finite, no fraction, inside the `i64` range), as an `I8`,
/// and that integer: the test of `exact_f64_as_i64`. The conversion saturates, so an out-of-range
/// or NaN input neither traps nor passes the range test.
fn exact_i64(b: &mut FunctionBuilder<'_>, f: Value) -> (Value, Value) {
    let lo = b.ins().f64const(i64::MIN as f64);
    let hi = b.ins().f64const(-(i64::MIN as f64));
    let ge = b.ins().fcmp(FloatCC::GreaterThanOrEqual, f, lo);
    let lt = b.ins().fcmp(FloatCC::LessThan, f, hi);
    let in_range = b.ins().band(ge, lt);
    let i = b.ins().fcvt_to_sint_sat(I64, f);
    let back = b.ins().fcvt_from_sint(F64, i);
    let whole = b.ins().fcmp(FloatCC::Equal, back, f);
    (b.ins().band(in_range, whole), i)
}

/// `canon_f64_bits`: 0 for either zero, one NaN for every NaN, the bits otherwise.
fn canon_bits(b: &mut FunctionBuilder<'_>, f: Value) -> Value {
    let bits = b.ins().bitcast(I64, MemFlagsData::new(), f);
    let zero_f = b.ins().f64const(0.0);
    let is_zero = b.ins().fcmp(FloatCC::Equal, f, zero_f);
    let is_nan = b.ins().fcmp(FloatCC::Unordered, f, f);
    let zero = b.ins().iconst(I64, 0);
    let nan = b.ins().iconst(I64, f64::NAN.to_bits() as i64);
    let nz = b.ins().select(is_zero, zero, bits);
    b.ins().select(is_nan, nan, nz)
}

/// `f64_key_word`: an exact `i64` as that integer, else the canonical bits.
fn f64_key_word(b: &mut FunctionBuilder<'_>, f: Value) -> Value {
    let (exact, i) = exact_i64(b, f);
    let canon = canon_bits(b, f);
    b.ins().select(exact, i, canon)
}

/// Key column `k` of the pair `(pa, pb)`: a mismatch goes to `env.fail`, a match falls through to
/// the block the builder is left in.
fn emit_eq_column(
    b: &mut FunctionBuilder<'_>,
    nt: MemFlagsData,
    env: &EqEnv<'_>,
    k: usize,
    pa: Value,
    pb: Value,
) {
    let (a, bs) = (&env.probe[k], &env.build[k]);
    let va = cell_valid(b, nt, a, pa);
    let vb = cell_valid(b, nt, bs, pb);
    let both = b.ins().band(va, vb);
    let (eval, nulls, next) = (b.create_block(), b.create_block(), b.create_block());
    b.ins().brif(both, eval, &[], nulls, &[]);

    // At least one NULL: a match only when both are NULL and NULLs are equal.
    b.switch_to_block(nulls);
    let any = b.ins().bor(va, vb);
    let neither = b.ins().icmp_imm_s(IntCC::Equal, any, 0);
    let ok = b.ins().band(neither, env.null_equal);
    b.ins().brif(ok, next, &[], env.fail, &[]);

    b.switch_to_block(eval);
    let eq = column_eq(b, nt, env, k, pa, pb);
    b.ins().brif(eq, next, &[], env.fail, &[]);
    b.switch_to_block(next);
}

/// `total_cmp` equality of two valid cells, as an `I8`, resolved by the two column kinds.
fn column_eq(
    b: &mut FunctionBuilder<'_>,
    nt: MemFlagsData,
    env: &EqEnv<'_>,
    k: usize,
    pa: Value,
    pb: Value,
) -> Value {
    let (a, bs) = (&env.probe[k], &env.build[k]);
    match (env.shape.cols[k], env.shape.build_cols[k]) {
        (KeyKind::Int64, KeyKind::Int64) | (KeyKind::Timestamp, KeyKind::Timestamp) => {
            let x = load_i64(b, nt, a.base, pa);
            let y = load_i64(b, nt, bs.base, pb);
            b.ins().icmp(IntCC::Equal, x, y)
        }
        (KeyKind::Float64, KeyKind::Float64) => {
            let x = load_f64(b, nt, a.base, pa);
            let y = load_f64(b, nt, bs.base, pb);
            let (x, y) = (canon_bits(b, x), canon_bits(b, y));
            b.ins().icmp(IntCC::Equal, x, y)
        }
        (KeyKind::Int64, KeyKind::Float64) => {
            let x = load_i64(b, nt, a.base, pa);
            let f = load_f64(b, nt, bs.base, pb);
            int_equals_float(b, x, f)
        }
        (KeyKind::Float64, KeyKind::Int64) => {
            let f = load_f64(b, nt, a.base, pa);
            let y = load_i64(b, nt, bs.base, pb);
            int_equals_float(b, y, f)
        }
        (KeyKind::Bool, KeyKind::Bool) => {
            let x = load_u8(b, nt, a.base, pa);
            let y = load_u8(b, nt, bs.base, pb);
            let x = b.ins().icmp_imm_s(IntCC::NotEqual, x, 0);
            let y = b.ins().icmp_imm_s(IntCC::NotEqual, y, 0);
            b.ins().icmp(IntCC::Equal, x, y)
        }
        (KeyKind::String, KeyKind::String) | (KeyKind::Bytes, KeyKind::Bytes) => {
            let x = cell_addr(b, a.base, pa, 16);
            let y = cell_addr(b, bs.base, pb, 16);
            view_eq(b, nt, env.view_sig, env.sv_eq_fn, x, y)
        }
        // Values of two other types never compare equal: they order by type.
        _ => b.ins().iconst(I8, 0),
    }
}

/// `cmp_i64_f64(i, f) == Equal`: the float is an exact integer of the same value.
fn int_equals_float(b: &mut FunctionBuilder<'_>, i: Value, f: Value) -> Value {
    let (exact, fi) = exact_i64(b, f);
    let same = b.ins().icmp(IntCC::Equal, i, fi);
    b.ins().band(exact, same)
}
