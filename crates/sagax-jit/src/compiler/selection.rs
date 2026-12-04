//! The row fetch loop shared by the generated stages that read a selection: it walks a flat
//! domain, an index list or a bitmap and hands each selected row to a body block.
//!
//! Invariants: a row of the flat or index form at or past the domain goes to the `bad` block (a bad
//! argument block); a bitmap bit at or past the domain ends the walk; rows come in selection order
//! (ascending for a flat domain and a bitmap, list order for an index list).

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::types::{I16, I32, I64};
use cranelift_codegen::ir::{Block, InstBuilder, MemFlagsData, Value};
use cranelift_frontend::{FunctionBuilder, Variable};
use sagax_data::native::{FORM_FLAT, FORM_INDICES};

/// The state of one selection walk and the block that advances it.
pub(super) struct Selection {
    /// The row the body works on, defined by the fetch block before each jump to the body.
    pub(super) row: Variable,
    /// Block that fetches the next selected row: jump to it to start and after each row.
    pub(super) fetch: Block,
    pos: Variable,
    wi: Variable,
    word: Variable,
    in_form: Value,
    in_count: Value,
    in_ptr: Value,
    rows: Value,
    nwords: Value,
}

impl Selection {
    /// Declare the walk state and set it to the start; `nwords` is `rows.div_ceil(64)`. Does not
    /// jump to the fetch block.
    pub(super) fn new(
        b: &mut FunctionBuilder<'_>,
        in_form: Value,
        in_count: Value,
        in_ptr: Value,
        rows: Value,
        nwords: Value,
    ) -> Self {
        let sel = Self {
            row: b.declare_var(I64),
            fetch: b.create_block(),
            pos: b.declare_var(I64),
            wi: b.declare_var(I64),
            word: b.declare_var(I64),
            in_form,
            in_count,
            in_ptr,
            rows,
            nwords,
        };
        let zero = b.ins().iconst(I64, 0);
        b.def_var(sel.pos, zero);
        b.def_var(sel.word, zero);
        let minus1 = b.ins().iconst(I64, -1);
        b.def_var(sel.wi, minus1);
        sel
    }

    /// Emit the fetch block: the next selected row into [`Self::row`] and a jump to `body`, or a
    /// jump to `done` when the selection is exhausted, or to `bad` for a row outside the domain.
    pub(super) fn emit_fetch(
        &self,
        b: &mut FunctionBuilder<'_>,
        nt: MemFlagsData,
        body: Block,
        done: Block,
        bad: Block,
    ) {
        let (row, pos, wi, word) = (self.row, self.pos, self.wi, self.word);
        let (in_form, in_count, in_ptr, rows, nwords) = (
            self.in_form,
            self.in_count,
            self.in_ptr,
            self.rows,
            self.nwords,
        );
        b.switch_to_block(self.fetch);
        let one = b.ins().iconst(I64, 1);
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
        let r16 = b.ins().load(I16, nt, a, 0);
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
    }
}
