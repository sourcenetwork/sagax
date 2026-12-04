//! [`super::KernelClass::LayoutWalk`] Cranelift codegen: the row walk of one decode program.
//!
//! The generated stage frames every selected row of a page for the program's layout (the four
//! framings of the interpreter's walk), records the byte range and part kind of every wanted
//! field into the slot table, classifies a row that cannot be framed with the one-byte reason of
//! the interpreter's miss, and then calls `NativeCtx::convert_slot` once per slot of the stage
//! being run, which converts the slot with the interpreter's own primitive. The first decode
//! stage frames and converts its slots; the second only converts its own.
//!
//! Invariants: the stage writes exactly what the interpreter's walk writes (a slot's range is
//! first set empty, then set by the matching part, a miss leaves the ranges written before it),
//! every read is bounds checked against the row's length with the interpreter's order of checks
//! and reason on failure, and the generated code holds no address of its own: the program's
//! names and tags are immediates, everything else comes through the argument block and context.
//! Pointers are 64-bit: a 32-bit target has no native tier.

use std::collections::BTreeMap;

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::types::{I8, I16, I32, I64};
use cranelift_codegen::ir::{
    AbiParam, Block, InstBuilder, MemFlagsData, SigRef, Signature, StackSlotData, StackSlotKind,
    UserFuncName, Value,
};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Switch, Variable};
use sagax_core::{Result, SagaxError};
use sagax_data::layout::{FieldEncoding, walk_miss as wm};
use sagax_data::native::{NativeCtx, WalkArgs, WalkFraming, WalkShape, WalkSlotKey};

use super::JitCompiler;
use crate::HelperTable;

/// `DFV\x01` as the little-endian word its four bytes load as.
const DFV_MAGIC_WORD: i64 = 0x0156_4644;

/// Generate the walk stage of `shape`:
/// `extern "C" fn(ctx: *const NativeCtx, args: *const WalkArgs) -> u32`.
pub(super) fn build_layout_walk(
    compiler: &JitCompiler,
    shape: &WalkShape,
) -> Result<cranelift_codegen::Context> {
    if compiler.isa.pointer_type() != I64 {
        return Err(SagaxError::JitRejected(
            "the native row walk needs 64-bit pointers".to_owned(),
        ));
    }
    let mut sig = Signature::new(compiler.isa.default_call_conv());
    sig.params.push(AbiParam::new(I64)); // ctx
    sig.params.push(AbiParam::new(I64)); // args
    sig.returns.push(AbiParam::new(I32));

    let mut uv_sig = Signature::new(compiler.isa.default_call_conv());
    for _ in 0..4 {
        uv_sig.params.push(AbiParam::new(I64)); // buf, len, *pos, *out
    }
    uv_sig.returns.push(AbiParam::new(I32));
    let mut utf8_sig = Signature::new(compiler.isa.default_call_conv());
    utf8_sig.params.push(AbiParam::new(I64));
    utf8_sig.params.push(AbiParam::new(I64));
    utf8_sig.returns.push(AbiParam::new(I32));
    let mut conv_sig = Signature::new(compiler.isa.default_call_conv());
    conv_sig.params.push(AbiParam::new(I64)); // state
    conv_sig.params.push(AbiParam::new(I32)); // slot

    let mut ctx = cranelift_codegen::Context::new();
    ctx.func = cranelift_codegen::ir::Function::with_name_signature(UserFuncName::user(0, 5), sig);
    let uv_sig_ref = ctx.func.import_signature(uv_sig);
    let utf8_sig_ref = ctx.func.import_signature(utf8_sig);
    let conv_sig_ref = ctx.func.import_signature(conv_sig);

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
                    core::mem::offset_of!(WalkArgs, $field) as i32,
                )
            };
        }
        let entries = arg!(I64, entries);
        let entry_count = arg!(I64, entry_count);
        let stride = arg!(I64, stride);
        let raw_ptr_off = arg!(I64, raw_ptr_off);
        let raw_len_off = arg!(I64, raw_len_off);
        let target = arg!(I32, target);
        let stage = arg!(I32, stage);
        let valid = arg!(I64, valid);
        let sel = arg!(I64, sel);
        let rows = arg!(I64, rows);
        let start = arg!(I64, start);
        let end = arg!(I64, end);
        let kind = arg!(I64, kind);
        let row_state = arg!(I64, row_state);
        let reason = arg!(I64, reason);
        let reason_arg = arg!(I64, reason_arg);
        let convert = arg!(I64, convert);

        let helpers = b.ins().load(
            I64,
            nt,
            ctx_p,
            core::mem::offset_of!(NativeCtx, helpers) as i32,
        );
        let conv_fn = b.ins().load(
            I64,
            nt,
            ctx_p,
            core::mem::offset_of!(NativeCtx, convert_slot) as i32,
        );
        let uv_fn = b.ins().load(
            I64,
            nt,
            helpers,
            core::mem::offset_of!(HelperTable, read_uvarint_ex) as i32,
        );
        let utf8_fn = b.ins().load(
            I64,
            nt,
            helpers,
            core::mem::offset_of!(HelperTable, utf8_valid) as i32,
        );
        let pos_slot = b.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            8,
            3,
        ));
        let val_slot = b.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            8,
            3,
        ));
        let pos_slot = b.ins().stack_addr(I64, pos_slot, 0);
        let val_slot = b.ins().stack_addr(I64, val_slot, 0);

        let pos = b.declare_var(I64);
        let r = b.declare_var(I64);
        let p = b.declare_var(I64);
        let miss_code = b.declare_var(I32);
        let miss_arg = b.declare_var(I32);
        let uv = b.declare_var(I64);
        let miss_blk = b.create_block();
        let row_ok = b.create_block();
        let next = b.create_block();
        let hdr = b.create_block();
        let body = b.create_block();
        let first_convert = b.create_block();
        let second_convert = b.create_block();
        let walk_init = b.create_block();

        let mut g = Gen {
            b: &mut b,
            nt,
            raw: entry_count,
            rawlen: entry_count,
            pos,
            r,
            uv,
            miss_code,
            miss_arg,
            miss_blk,
            stubs: BTreeMap::new(),
            start,
            end,
            kind,
            rows,
            uv_sig: uv_sig_ref,
            uv_fn,
            utf8_sig: utf8_sig_ref,
            utf8_fn,
            pos_slot,
            val_slot,
        };

        let zero32 = g.k32(0);
        let c = g.b.ins().icmp(IntCC::Equal, stage, zero32);
        g.b.ins().brif(c, walk_init, &[], second_convert, &[]);

        // Walk loop over the valid selection positions.
        g.b.switch_to_block(walk_init);
        let z = g.k(0);
        g.b.def_var(p, z);
        g.b.ins().jump(hdr, &[]);

        g.b.switch_to_block(hdr);
        let pv = g.b.use_var(p);
        let more = g.b.ins().icmp(IntCC::UnsignedLessThan, pv, valid);
        g.b.ins().brif(more, body, &[], first_convert, &[]);

        g.b.switch_to_block(body);
        let r_all = g.b.create_block();
        let r_sel = g.b.create_block();
        let r_ready = g.b.create_block();
        let is_all = g.b.ins().icmp(IntCC::Equal, target, zero32);
        g.b.ins().brif(is_all, r_all, &[], r_sel, &[]);
        g.b.switch_to_block(r_all);
        let pv = g.b.use_var(p);
        g.b.def_var(r, pv);
        g.b.ins().jump(r_ready, &[]);
        g.b.switch_to_block(r_sel);
        let pv = g.b.use_var(p);
        let two = g.k(2);
        let off = g.b.ins().imul(pv, two);
        let addr = g.b.ins().iadd(sel, off);
        let row16 = g.b.ins().load(I16, nt, addr, 0);
        let row = g.b.ins().uextend(I64, row16);
        g.b.def_var(r, row);
        g.b.ins().jump(r_ready, &[]);

        g.b.switch_to_block(r_ready);
        let rv = g.b.use_var(r);
        let have = g.b.ins().icmp(IntCC::UnsignedLessThan, rv, entry_count);
        let have_row = g.b.create_block();
        g.b.ins().brif(have, have_row, &[], first_convert, &[]);

        g.b.switch_to_block(have_row);
        // Every slot starts absent (start 1, end 0), as the interpreter's walk sets it.
        for slot in 0..shape.slots.len() {
            let (one, zero) = (g.k32(1), g.k32(0));
            g.put_raw(slot, one, zero, 0);
        }
        let rv = g.b.use_var(r);
        let off = g.b.ins().imul(rv, stride);
        let entry_addr = g.b.ins().iadd(entries, off);
        let pa = g.b.ins().iadd(entry_addr, raw_ptr_off);
        let la = g.b.ins().iadd(entry_addr, raw_len_off);
        g.raw = g.b.ins().load(I64, nt, pa, 0);
        g.rawlen = g.b.ins().load(I64, nt, la, 0);
        let max_len = g.k(i64::from(u32::MAX));
        let fits = g.b.ins().icmp(IntCC::UnsignedLessThanOrEqual, g.rawlen, max_len);
        g.ensure(fits, wm::ROW_LEN);
        let z = g.k(0);
        g.b.def_var(pos, z);

        match &shape.framing {
            WalkFraming::Dfv1 => g.walk_dfv1(shape)?,
            WalkFraming::Tagged {
                magic,
                has_priority,
                has_name,
            } => g.walk_tagged(shape, magic, *has_priority, *has_name)?,
            WalkFraming::Fixed { bitmap } => g.walk_stream(shape, Some(*bitmap))?,
            WalkFraming::Key => g.walk_stream(shape, None)?,
        }
        g.b.ins().jump(row_ok, &[]);

        // A row framed: pending.
        g.b.switch_to_block(row_ok);
        let rv = g.b.use_var(r);
        let pending = g.b.ins().iconst(I8, 1);
        let a = g.b.ins().iadd(row_state, rv);
        g.b.ins().store(nt, pending, a, 0);
        g.b.ins().jump(next, &[]);

        // A row that missed: state, reason and its argument.
        g.b.switch_to_block(miss_blk);
        let rv = g.b.use_var(r);
        let missed = g.b.ins().iconst(I8, 2);
        let a = g.b.ins().iadd(row_state, rv);
        g.b.ins().store(nt, missed, a, 0);
        let code = g.b.use_var(miss_code);
        let code = g.b.ins().ireduce(I8, code);
        let a = g.b.ins().iadd(reason, rv);
        g.b.ins().store(nt, code, a, 0);
        let arg = g.b.use_var(miss_arg);
        let arg = g.b.ins().ireduce(I8, arg);
        let a = g.b.ins().iadd(reason_arg, rv);
        g.b.ins().store(nt, arg, a, 0);
        g.b.ins().jump(next, &[]);

        g.b.switch_to_block(next);
        let pv = g.b.use_var(p);
        let one = g.k(1);
        let np = g.b.ins().iadd(pv, one);
        g.b.def_var(p, np);
        g.b.ins().jump(hdr, &[]);

        // Conversion: one call per slot of the stage, the interpreter's primitive.
        for (blk, slots) in [
            (first_convert, 0..shape.stage1.min(shape.slots.len())),
            (second_convert, shape.stage1.min(shape.slots.len())..shape.slots.len()),
        ] {
            g.b.switch_to_block(blk);
            for slot in slots {
                let s = g.k32(slot as i64);
                g.b.ins()
                    .call_indirect(conv_sig_ref, conv_fn, &[convert, s]);
            }
            let ok = g.k32(0);
            g.b.ins().return_(&[ok]);
        }

        g.finish_stubs();
        b.seal_all_blocks();
        b.finalize(compiler.isa.frontend_config());
    }
    Ok(ctx)
}

/// The generator state: the function builder and the values of the row being walked.
struct Gen<'a, 'f> {
    b: &'a mut FunctionBuilder<'f>,
    nt: MemFlagsData,
    /// Data pointer and length of the framed slice of the current row.
    raw: Value,
    rawlen: Value,
    /// Byte position in the row, the physical row, and the scratch variable of a varint.
    pos: Variable,
    r: Variable,
    uv: Variable,
    /// Reason and argument a miss is written with.
    miss_code: Variable,
    miss_arg: Variable,
    miss_blk: Block,
    /// One stub per reason, filled at the end, that sets the reason and jumps to the miss block.
    stubs: BTreeMap<u8, Block>,
    start: Value,
    end: Value,
    kind: Value,
    rows: Value,
    uv_sig: SigRef,
    uv_fn: Value,
    utf8_sig: SigRef,
    utf8_fn: Value,
    pos_slot: Value,
    val_slot: Value,
}

impl Gen<'_, '_> {
    fn k(&mut self, v: i64) -> Value {
        self.b.ins().iconst(I64, v)
    }

    fn k32(&mut self, v: i64) -> Value {
        self.b.ins().iconst(I32, v)
    }

    fn ld(&mut self, ty: cranelift_codegen::ir::Type, base: Value, idx: Value) -> Value {
        let a = self.b.ins().iadd(base, idx);
        self.b.ins().load(ty, self.nt, a, 0)
    }

    fn pos(&mut self) -> Value {
        self.b.use_var(self.pos)
    }

    fn advance_to(&mut self, p: Value) {
        self.b.def_var(self.pos, p);
    }

    fn advance(&mut self, n: i64) {
        let p = self.pos();
        let n = self.k(n);
        let np = self.b.ins().iadd(p, n);
        self.advance_to(np);
    }

    /// The stub block that records reason `code` and ends the row.
    fn stub(&mut self, code: u8) -> Block {
        if let Some(&blk) = self.stubs.get(&code) {
            return blk;
        }
        let blk = self.b.create_block();
        self.stubs.insert(code, blk);
        blk
    }

    fn finish_stubs(&mut self) {
        for (code, blk) in core::mem::take(&mut self.stubs) {
            self.b.switch_to_block(blk);
            let c = self.k32(i64::from(code));
            let a = self.k32(0);
            self.b.def_var(self.miss_code, c);
            self.b.def_var(self.miss_arg, a);
            self.b.ins().jump(self.miss_blk, &[]);
        }
    }

    /// Continue when `ok` holds, else end the row with reason `code`.
    fn ensure(&mut self, ok: Value, code: u8) {
        let cont = self.b.create_block();
        let stub = self.stub(code);
        self.b.ins().brif(ok, cont, &[], stub, &[]);
        self.b.switch_to_block(cont);
    }

    /// Continue when `end <= rawlen`, else end the row with reason `code`.
    fn ensure_within(&mut self, end: Value, code: u8) {
        let ok = self
            .b
            .ins()
            .icmp(IntCC::UnsignedLessThanOrEqual, end, self.rawlen);
        self.ensure(ok, code);
    }

    /// Continue when `a + b` did not wrap (`sum >= a`), else end the row with reason `code`.
    fn ensure_no_wrap(&mut self, sum: Value, a: Value, code: u8) {
        let ok = self
            .b
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, sum, a);
        self.ensure(ok, code);
    }

    /// Record `[start, end)` and `kind` as the range of `slot` in the current row; `start` and
    /// `end` are 32-bit values.
    fn put_raw(&mut self, slot: usize, start: Value, end: Value, kind: i64) {
        let r = self.b.use_var(self.r);
        let stride = self.rows;
        let slot_off = self.k(slot as i64);
        let col = self.b.ins().imul(stride, slot_off);
        let idx = self.b.ins().iadd(r, col);
        let four = self.k(4);
        let byte_off = self.b.ins().imul(idx, four);
        let sa = self.b.ins().iadd(self.start, byte_off);
        self.b.ins().store(self.nt, start, sa, 0);
        let ea = self.b.ins().iadd(self.end, byte_off);
        self.b.ins().store(self.nt, end, ea, 0);
        let ka = self.b.ins().iadd(self.kind, idx);
        let kv = self.b.ins().iconst(I8, kind);
        self.b.ins().store(self.nt, kv, ka, 0);
    }

    /// Record the range of `slot` from 64-bit offsets and a kind value.
    fn put(&mut self, slot: usize, start: Value, end: Value, kind: Option<Value>) {
        let r = self.b.use_var(self.r);
        let slot_off = self.k(slot as i64);
        let col = self.b.ins().imul(self.rows, slot_off);
        let idx = self.b.ins().iadd(r, col);
        let four = self.k(4);
        let byte_off = self.b.ins().imul(idx, four);
        let s32 = self.b.ins().ireduce(I32, start);
        let e32 = self.b.ins().ireduce(I32, end);
        let sa = self.b.ins().iadd(self.start, byte_off);
        self.b.ins().store(self.nt, s32, sa, 0);
        let ea = self.b.ins().iadd(self.end, byte_off);
        self.b.ins().store(self.nt, e32, ea, 0);
        let kv = match kind {
            Some(k) => k,
            None => self.b.ins().iconst(I8, 0),
        };
        let ka = self.b.ins().iadd(self.kind, idx);
        self.b.ins().store(self.nt, kv, ka, 0);
    }

    /// Read one byte at the position and advance; the row ends with `UNEXPECTED_EOF` at its end.
    fn read_byte(&mut self) -> Value {
        let p = self.pos();
        let ok = self.b.ins().icmp(IntCC::UnsignedLessThan, p, self.rawlen);
        self.ensure(ok, wm::UNEXPECTED_EOF);
        let p = self.pos();
        let byte = self.ld(I8, self.raw, p);
        self.advance(1);
        self.b.ins().uextend(I64, byte)
    }

    /// Read a LEB128 varint at the position and advance: the one-byte case inline, the rest
    /// through the helper, which reports the interpreter's two misses.
    fn uvarint(&mut self) -> Value {
        let p = self.pos();
        let ok = self.b.ins().icmp(IntCC::UnsignedLessThan, p, self.rawlen);
        self.ensure(ok, wm::UNEXPECTED_EOF);
        let p = self.pos();
        let byte = self.ld(I8, self.raw, p);
        let b64 = self.b.ins().uextend(I64, byte);
        let limit = self.k(0x80);
        let small = self.b.ins().icmp(IntCC::UnsignedLessThan, b64, limit);
        let (fast, slow, join) = (
            self.b.create_block(),
            self.b.create_block(),
            self.b.create_block(),
        );
        self.b.ins().brif(small, fast, &[], slow, &[]);

        self.b.switch_to_block(fast);
        self.advance(1);
        self.b.def_var(self.uv, b64);
        self.b.ins().jump(join, &[]);

        self.b.switch_to_block(slow);
        let p = self.pos();
        self.b.ins().store(self.nt, p, self.pos_slot, 0);
        let call = self.b.ins().call_indirect(
            self.uv_sig,
            self.uv_fn,
            &[self.raw, self.rawlen, self.pos_slot, self.val_slot],
        );
        let rc = self.b.inst_results(call)[0];
        let zero = self.k32(0);
        let good_rc = self.b.ins().icmp(IntCC::Equal, rc, zero);
        let (good, bad) = (self.b.create_block(), self.b.create_block());
        self.b.ins().brif(good_rc, good, &[], bad, &[]);
        self.b.switch_to_block(good);
        let np = self.b.ins().load(I64, self.nt, self.pos_slot, 0);
        let v = self.b.ins().load(I64, self.nt, self.val_slot, 0);
        self.advance_to(np);
        self.b.def_var(self.uv, v);
        self.b.ins().jump(join, &[]);
        self.b.switch_to_block(bad);
        let one = self.k32(1);
        let eof = self.b.ins().icmp(IntCC::Equal, rc, one);
        let (eof_stub, long_stub) = (self.stub(wm::UNEXPECTED_EOF), self.stub(wm::VARINT_LONG));
        self.b.ins().brif(eof, eof_stub, &[], long_stub, &[]);

        self.b.switch_to_block(join);
        self.b.use_var(self.uv)
    }

    /// Read a big-endian `u32` at the position and advance, ending the row with `code` when the
    /// row holds fewer than four bytes there.
    fn u32_be(&mut self, code: u8) -> Value {
        let p = self.pos();
        let four = self.k(4);
        let end = self.b.ins().iadd(p, four);
        self.ensure_within(end, code);
        let p = self.pos();
        let w = self.ld(I32, self.raw, p);
        let w = self.b.ins().bswap(w);
        self.advance_to(end);
        self.b.ins().uextend(I64, w)
    }

    /// Whether `len` bytes at `ptr` equal `want`; `len` is compared first.
    fn bytes_equal(&mut self, ptr: Value, len: Value, want: &[u8]) -> Value {
        let n = self.k(want.len() as i64);
        let len_ok = self.b.ins().icmp(IntCC::Equal, len, n);
        if want.is_empty() {
            return len_ok;
        }
        let res = self.b.declare_var(I8);
        let zero = self.b.ins().iconst(I8, 0);
        self.b.def_var(res, zero);
        let (cmp, join) = (self.b.create_block(), self.b.create_block());
        self.b.ins().brif(len_ok, cmp, &[], join, &[]);
        self.b.switch_to_block(cmp);
        let mut all: Option<Value> = None;
        let mut at = 0usize;
        for (width, ty) in [(8usize, I64), (4, I32), (2, I16), (1, I8)] {
            while at + width <= want.len() {
                let mut word = 0u64;
                for (i, byte) in want[at..at + width].iter().enumerate() {
                    word |= u64::from(*byte) << (8 * i);
                }
                let imm = self.b.ins().iconst(ty, word as i64);
                let off = self.k(at as i64);
                let a = self.b.ins().iadd(ptr, off);
                let got = self.b.ins().load(ty, self.nt, a, 0);
                let eq = self.b.ins().icmp(IntCC::Equal, got, imm);
                all = Some(match all {
                    Some(prev) => self.b.ins().band(prev, eq),
                    None => eq,
                });
                at += width;
            }
        }
        if let Some(v) = all {
            self.b.def_var(res, v);
        }
        self.b.ins().jump(join, &[]);
        self.b.switch_to_block(join);
        self.b.use_var(res)
    }

    /// `DFV\x01` documents.
    fn walk_dfv1(&mut self, shape: &WalkShape) -> Result<()> {
        let eight = self.k(8);
        let long_enough = self
            .b
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, self.rawlen, eight);
        self.ensure(long_enough, wm::DFV_MAGIC);
        let zero = self.k(0);
        let w = self.ld(I32, self.raw, zero);
        let want = self.b.ins().iconst(I32, DFV_MAGIC_WORD);
        let magic = self.b.ins().icmp(IntCC::Equal, w, want);
        self.ensure(magic, wm::DFV_MAGIC);
        let four = self.k(4);
        self.advance_to(four);
        let count = self.u32_be(wm::DFV_U32);
        // `count > (rawlen - pos) / 21` without a division: count * 21 > rawlen - pos.
        let p = self.pos();
        let left_bytes = self.b.ins().isub(self.rawlen, p);
        let k21 = self.k(21);
        let need = self.b.ins().imul(count, k21);
        let bounded = self
            .b
            .ins()
            .icmp(IntCC::UnsignedLessThanOrEqual, need, left_bytes);
        self.ensure(bounded, wm::DFV_COUNT);

        let n = shape.slots.len();
        let words = n.div_ceil(64).max(1);
        let unmatched: Vec<Variable> = (0..words).map(|_| self.b.declare_var(I64)).collect();
        for (w, v) in unmatched.iter().enumerate() {
            let used = n.saturating_sub(w * 64).min(64);
            let mask = if used == 64 {
                u64::MAX
            } else {
                (1u64 << used) - 1
            };
            let m = self.k(mask as i64);
            self.b.def_var(*v, m);
        }
        let left = self.b.declare_var(I64);
        let nv = self.k(n as i64);
        self.b.def_var(left, nv);

        // Slots by bucket, in slot order inside a bucket.
        let mut groups: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        for (slot, key) in shape.slots.iter().enumerate() {
            if let WalkSlotKey::Name(name) = key {
                groups.entry(bucket(name)).or_default().push(slot);
            }
        }

        let i = self.b.declare_var(I64);
        let zero = self.k(0);
        self.b.def_var(i, zero);
        let (hdr, part, part_next, done) = (
            self.b.create_block(),
            self.b.create_block(),
            self.b.create_block(),
            self.b.create_block(),
        );
        self.b.ins().jump(hdr, &[]);
        self.b.switch_to_block(hdr);
        let iv = self.b.use_var(i);
        let go = self.b.ins().icmp(IntCC::UnsignedLessThan, iv, count);
        self.b.ins().brif(go, part, &[], done, &[]);

        self.b.switch_to_block(part);
        // id: u32 BE, which must leave at least one more byte.
        let p = self.pos();
        let four = self.k(4);
        let end_id = self.b.ins().iadd(p, four);
        let ok = self
            .b
            .ins()
            .icmp(IntCC::UnsignedLessThan, end_id, self.rawlen);
        self.ensure(ok, wm::DFV_TRUNC_ID);
        let kind_byte = self.ld(I8, self.raw, end_id);
        let kind = self.b.ins().uextend(I64, kind_byte);
        let one = self.k(1);
        let after_kind = self.b.ins().iadd(end_id, one);
        self.advance_to(after_kind);
        // custom part: a one-byte name length and the name
        let six = self.k(6);
        let is_custom = self.b.ins().icmp(IntCC::Equal, kind, six);
        let (custom, after_custom) = (self.b.create_block(), self.b.create_block());
        self.b.ins().brif(is_custom, custom, &[], after_custom, &[]);
        self.b.switch_to_block(custom);
        let p = self.pos();
        let have = self.b.ins().icmp(IntCC::UnsignedLessThan, p, self.rawlen);
        self.ensure(have, wm::DFV_CUSTOM_LEN);
        let p = self.pos();
        let clen = self.ld(I8, self.raw, p);
        let clen = self.b.ins().uextend(I64, clen);
        let one = self.k(1);
        let skip = self.b.ins().iadd(clen, one);
        let p = self.pos();
        let np = self.b.ins().iadd(p, skip);
        self.ensure_within(np, wm::DFV_CUSTOM_NAME);
        self.advance_to(np);
        self.b.ins().jump(after_custom, &[]);
        self.b.switch_to_block(after_custom);
        // priority: u64 BE
        let p = self.pos();
        let eight = self.k(8);
        let end_prio = self.b.ins().iadd(p, eight);
        self.ensure_within(end_prio, wm::DFV_PRIORITY);
        self.advance_to(end_prio);
        // name
        let name_len = self.u32_be(wm::DFV_U32);
        let name_start = self.pos();
        let name_end = self.b.ins().iadd(name_start, name_len);
        self.ensure_within(name_end, wm::DFV_NAME);
        self.advance_to(name_end);
        let val_len = self.u32_be(wm::DFV_U32);
        let val_start = self.pos();
        let val_end = self.b.ins().iadd(val_start, val_len);
        self.ensure_within(val_end, wm::DFV_VALUE);
        self.advance_to(val_end);

        let lv = self.b.use_var(left);
        let zero = self.k(0);
        let none_left = self.b.ins().icmp(IntCC::Equal, lv, zero);
        let lookup = self.b.create_block();
        self.b.ins().brif(none_left, part_next, &[], lookup, &[]);
        self.b.switch_to_block(lookup);
        if !groups.is_empty() {
            let name_ptr = {
                let a = self.b.ins().iadd(self.raw, name_start);
                a
            };
            // bucket = (len * 31 + first + 7 * last) & 255, 0 for the empty name
            let bucket_var = self.b.declare_var(I64);
            let zero = self.k(0);
            self.b.def_var(bucket_var, zero);
            let (nonempty, have_bucket) = (self.b.create_block(), self.b.create_block());
            let is_empty = self.b.ins().icmp(IntCC::Equal, name_len, zero);
            self.b.ins().brif(is_empty, have_bucket, &[], nonempty, &[]);
            self.b.switch_to_block(nonempty);
            let zero = self.k(0);
            let first = self.ld(I8, name_ptr, zero);
            let first = self.b.ins().uextend(I64, first);
            let one = self.k(1);
            let last_off = self.b.ins().isub(name_len, one);
            let last = self.ld(I8, name_ptr, last_off);
            let last = self.b.ins().uextend(I64, last);
            let k31 = self.k(31);
            let k7 = self.k(7);
            let a = self.b.ins().imul(name_len, k31);
            let b2 = self.b.ins().imul(last, k7);
            let s1 = self.b.ins().iadd(a, first);
            let s2 = self.b.ins().iadd(s1, b2);
            let k255 = self.k(255);
            let bk = self.b.ins().band(s2, k255);
            self.b.def_var(bucket_var, bk);
            self.b.ins().jump(have_bucket, &[]);
            self.b.switch_to_block(have_bucket);
            let bk = self.b.use_var(bucket_var);

            let mut sw = Switch::new();
            let mut arms = Vec::new();
            for (bk_id, slots) in &groups {
                let blk = self.b.create_block();
                sw.set_entry(u128::from(*bk_id), blk);
                arms.push((blk, slots.clone()));
            }
            sw.emit(self.b, bk, part_next);
            for (blk, slots) in arms {
                self.b.switch_to_block(blk);
                for slot in slots {
                    let WalkSlotKey::Name(name) = &shape.slots[slot] else {
                        continue;
                    };
                    let (w, bit) = (slot / 64, slot % 64);
                    let (check, test, hit, skip) = (
                        self.b.create_block(),
                        self.b.create_block(),
                        self.b.create_block(),
                        self.b.create_block(),
                    );
                    self.b.ins().jump(check, &[]);
                    self.b.switch_to_block(check);
                    let open = self.b.use_var(unmatched[w]);
                    let mask = self.k((1u64 << bit) as i64);
                    let open = self.b.ins().band(open, mask);
                    let zero = self.k(0);
                    let is_open = self.b.ins().icmp(IntCC::NotEqual, open, zero);
                    self.b.ins().brif(is_open, test, &[], skip, &[]);
                    self.b.switch_to_block(test);
                    let eq = self.bytes_equal(name_ptr, name_len, name);
                    self.b.ins().brif(eq, hit, &[], skip, &[]);
                    self.b.switch_to_block(hit);
                    let kind8 = kind_i8(self.b, kind);
                    self.put(slot, val_start, val_end, Some(kind8));
                    let open = self.b.use_var(unmatched[w]);
                    let clear = self.k(!(1u64 << bit) as i64);
                    let open = self.b.ins().band(open, clear);
                    self.b.def_var(unmatched[w], open);
                    let lv = self.b.use_var(left);
                    let one = self.k(1);
                    let nl = self.b.ins().isub(lv, one);
                    self.b.def_var(left, nl);
                    self.b.ins().jump(skip, &[]);
                    self.b.switch_to_block(skip);
                }
                self.b.ins().jump(part_next, &[]);
            }
        } else {
            self.b.ins().jump(part_next, &[]);
        }

        self.b.switch_to_block(part_next);
        let iv = self.b.use_var(i);
        let one = self.k(1);
        let ni = self.b.ins().iadd(iv, one);
        self.b.def_var(i, ni);
        self.b.ins().jump(hdr, &[]);

        self.b.switch_to_block(done);
        let p = self.pos();
        let at_end = self.b.ins().icmp(IntCC::Equal, p, self.rawlen);
        self.ensure(at_end, wm::DFV_TRAILING);
        Ok(())
    }

    /// Tagged part lists.
    fn walk_tagged(
        &mut self,
        shape: &WalkShape,
        magic: &[u8],
        has_priority: bool,
        has_name: bool,
    ) -> Result<()> {
        if !magic.is_empty() {
            let n = self.k(magic.len() as i64);
            let long_enough = self
                .b
                .ins()
                .icmp(IntCC::UnsignedGreaterThanOrEqual, self.rawlen, n);
            self.ensure(long_enough, wm::TAG_MAGIC);
            let zero = self.k(0);
            let same = self.bytes_equal(self.raw, n, magic);
            let _ = zero;
            self.ensure(same, wm::TAG_MAGIC);
            self.advance_to(n);
        }
        let count = self.uvarint();
        let limit = self.k(65_536);
        let sane = self
            .b
            .ins()
            .icmp(IntCC::UnsignedLessThanOrEqual, count, limit);
        self.ensure(sane, wm::TAG_COUNT);

        let mut by_tag: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        for (slot, key) in shape.slots.iter().enumerate() {
            if let WalkSlotKey::Tag(t) = key {
                by_tag.entry(*t).or_default().push(slot);
            }
        }

        let i = self.b.declare_var(I64);
        let zero = self.k(0);
        self.b.def_var(i, zero);
        let (hdr, part, part_next, done) = (
            self.b.create_block(),
            self.b.create_block(),
            self.b.create_block(),
            self.b.create_block(),
        );
        self.b.ins().jump(hdr, &[]);
        self.b.switch_to_block(hdr);
        let iv = self.b.use_var(i);
        let go = self.b.ins().icmp(IntCC::UnsignedLessThan, iv, count);
        self.b.ins().brif(go, part, &[], done, &[]);

        self.b.switch_to_block(part);
        let tag = self.uvarint();
        let low32 = self.k(0xFFFF_FFFF);
        let tag = self.b.ins().band(tag, low32);
        let _kind = self.read_byte();
        if has_priority {
            let _ = self.uvarint();
        }
        if has_name {
            let name_len = self.uvarint();
            let p = self.pos();
            let name_end = self.b.ins().iadd(p, name_len);
            self.ensure_no_wrap(name_end, p, wm::TAG_NAME_OVERFLOW);
            self.ensure_within(name_end, wm::TAG_NAME_TRUNC);
            let p = self.pos();
            let a = self.b.ins().iadd(self.raw, p);
            let call = self
                .b
                .ins()
                .call_indirect(self.utf8_sig, self.utf8_fn, &[a, name_len]);
            let rc = self.b.inst_results(call)[0];
            let zero = self.k32(0);
            let valid = self.b.ins().icmp(IntCC::NotEqual, rc, zero);
            self.ensure(valid, wm::TAG_NAME_UTF8);
            self.advance_to(name_end);
        }
        let len = self.uvarint();
        let p = self.pos();
        let end = self.b.ins().iadd(p, len);
        self.ensure_no_wrap(end, p, wm::TAG_LEN_OVERFLOW);
        self.ensure_within(end, wm::TAG_PAYLOAD);
        let start = self.pos();
        self.advance_to(end);

        // The last occurrence of a tag wins, so every part is looked up.
        if by_tag.is_empty() {
            self.b.ins().jump(part_next, &[]);
        } else {
            let mut sw = Switch::new();
            let mut arms = Vec::new();
            for (t, slots) in &by_tag {
                let blk = self.b.create_block();
                sw.set_entry(u128::from(*t), blk);
                arms.push((blk, slots.clone()));
            }
            sw.emit(self.b, tag, part_next);
            for (blk, slots) in arms {
                self.b.switch_to_block(blk);
                for slot in slots {
                    self.put(slot, start, end, None);
                }
                self.b.ins().jump(part_next, &[]);
            }
        }

        self.b.switch_to_block(part_next);
        let iv = self.b.use_var(i);
        let one = self.k(1);
        let ni = self.b.ins().iadd(iv, one);
        self.b.def_var(i, ni);
        self.b.ins().jump(hdr, &[]);

        self.b.switch_to_block(done);
        let p = self.pos();
        let at_end = self.b.ins().icmp(IntCC::Equal, p, self.rawlen);
        self.ensure(at_end, wm::TAG_TRAILING);
        Ok(())
    }

    /// Fixed tuples (`bitmap` is the presence bitmap size) and key tuples (`None`).
    fn walk_stream(&mut self, shape: &WalkShape, bitmap: Option<usize>) -> Result<()> {
        if let Some(bytes) = bitmap {
            let n = self.k(bytes as i64);
            let ok = self
                .b
                .ins()
                .icmp(IntCC::UnsignedGreaterThanOrEqual, self.rawlen, n);
            self.ensure(ok, wm::FIXED_BITMAP);
            self.advance_to(n);
        }
        if shape.walk_limit == 0 {
            return Ok(());
        }
        let mut cur = 0usize;
        for (idx, &enc) in shape.stream.iter().enumerate() {
            let wanted: Vec<u32> = shape
                .by_pos
                .iter()
                .skip(cur)
                .take_while(|(at, _)| *at as usize == idx)
                .map(|(_, slot)| *slot)
                .collect();
            cur += wanted.len();
            let join = self.b.create_block();
            if bitmap.is_some() {
                // presence bit idx of the bitmap at the start of the row
                let off = self.k((idx / 8) as i64);
                let byte = self.ld(I8, self.raw, off);
                let byte = self.b.ins().uextend(I64, byte);
                let mask = self.k(1 << (idx % 8));
                let bit = self.b.ins().band(byte, mask);
                let zero = self.k(0);
                let present = self.b.ins().icmp(IntCC::NotEqual, bit, zero);
                let read = self.b.create_block();
                self.b.ins().brif(present, read, &[], join, &[]);
                self.b.switch_to_block(read);
            }
            let (s, e) = self.field_range(enc)?;
            for slot in wanted {
                self.put(slot as usize, s, e, None);
            }
            self.b.ins().jump(join, &[]);
            self.b.switch_to_block(join);
        }
        if shape.walk_limit == shape.n_fields {
            let p = self.pos();
            let at_end = self.b.ins().icmp(IntCC::Equal, p, self.rawlen);
            self.ensure(
                at_end,
                if bitmap.is_some() {
                    wm::FIXED_TAIL
                } else {
                    wm::KEY_TAIL
                },
            );
        }
        Ok(())
    }

    /// Frame one field of encoding `enc` at the position, as the interpreter's stream reader:
    /// the byte range of its payload.
    fn field_range(&mut self, enc: FieldEncoding) -> Result<(Value, Value)> {
        use FieldEncoding as E;
        let start = self.pos();
        Ok(match enc {
            E::BoolByte => {
                let _ = self.read_byte();
                (start, self.pos())
            }
            E::FixedI64Le | E::FixedI64Be | E::FixedF64Le | E::FixedF64Be => {
                let eight = self.k(8);
                let end = self.b.ins().iadd(start, eight);
                self.ensure_within(end, wm::TRUNC_8);
                self.advance_to(end);
                (start, end)
            }
            E::VarIntUnsigned | E::VarIntSigned => {
                let _ = self.uvarint();
                (start, self.pos())
            }
            E::LengthPrefixedString
            | E::LengthPrefixedBytes
            | E::JsonBytes
            | E::OpaqueHostStep(_)
            | E::List => {
                let len = self.uvarint();
                let body = self.pos();
                let end = self.b.ins().iadd(body, len);
                self.ensure_no_wrap(end, body, wm::LEN_OVERFLOW);
                self.ensure_within(end, wm::TRUNC_LP);
                self.advance_to(end);
                (body, end)
            }
            E::FixedFloat32Vec(dim) => {
                let bytes = self.k(i64::from(dim) * 4);
                let end = self.b.ins().iadd(start, bytes);
                self.ensure_within(end, wm::TRUNC_VEC);
                self.advance_to(end);
                (start, end)
            }
            E::SelfDescribingScalar => {
                let tag = self.read_byte();
                let (none, one_byte, eight, string, unknown, join) = (
                    self.b.create_block(),
                    self.b.create_block(),
                    self.b.create_block(),
                    self.b.create_block(),
                    self.b.create_block(),
                    self.b.create_block(),
                );
                let mut sw = Switch::new();
                sw.set_entry(0, none);
                for t in [1u128, 2] {
                    sw.set_entry(t, one_byte);
                }
                for t in 3u128..=6 {
                    sw.set_entry(t, eight);
                }
                for t in [7u128, 8] {
                    sw.set_entry(t, string);
                }
                sw.emit(self.b, tag, unknown);
                self.b.switch_to_block(none);
                self.b.ins().jump(join, &[]);
                self.b.switch_to_block(one_byte);
                let _ = self.read_byte();
                self.b.ins().jump(join, &[]);
                self.b.switch_to_block(eight);
                let p = self.pos();
                let k8 = self.k(8);
                let end = self.b.ins().iadd(p, k8);
                self.ensure_within(end, wm::TRUNC_SCALAR);
                self.advance_to(end);
                self.b.ins().jump(join, &[]);
                self.b.switch_to_block(string);
                let len = self.uvarint();
                let p = self.pos();
                let end = self.b.ins().iadd(p, len);
                self.ensure_no_wrap(end, p, wm::SCALAR_STR_OVERFLOW);
                self.ensure_within(end, wm::TRUNC_SCALAR_STR);
                self.advance_to(end);
                self.b.ins().jump(join, &[]);
                self.b.switch_to_block(unknown);
                let code = self.k32(i64::from(wm::UNKNOWN_SCALAR_TAG));
                let arg = self.b.ins().ireduce(I32, tag);
                self.b.def_var(self.miss_code, code);
                self.b.def_var(self.miss_arg, arg);
                self.b.ins().jump(self.miss_blk, &[]);
                self.b.switch_to_block(join);
                (start, self.pos())
            }
            E::DefraCborScalar => {
                let stub = self.stub(wm::CBOR_ONLY);
                self.b.ins().jump(stub, &[]);
                // Nothing after this reads a position: continue in a block no path reaches.
                let dead = self.b.create_block();
                self.b.switch_to_block(dead);
                let z = self.k(0);
                (z, z)
            }
        })
    }
}

/// Bucket of a DFV1 name: the interpreter's function of its length and two bytes.
fn bucket(name: &[u8]) -> u32 {
    match (name.first(), name.last()) {
        (Some(&f), Some(&l)) => {
            ((name.len().wrapping_mul(31) + usize::from(f) + 7 * usize::from(l)) & 255) as u32
        }
        _ => 0,
    }
}

/// The low byte of a 64-bit kind value, as the byte written into the slot table.
fn kind_i8(b: &mut FunctionBuilder<'_>, kind: Value) -> Value {
    b.ins().ireduce(I8, kind)
}
