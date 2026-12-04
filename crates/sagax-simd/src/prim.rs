//! The selection-aware vector primitives: compare and arithmetic over whole vectors with a
//! selection, reached through one C-ABI table that the interpreter and generated code both call.
//!
//! Every primitive is one element function, a selection driver and a body per tier. The `Idx`
//! selection runs the indexed body (per selected row); `All` and `Bits` run the block body (64
//! rows per step: mask = selection word AND validity words, a zero mask skips the word). A row
//! takes part only where it is selected and every operand is valid, so a value under a NULL or an
//! unselected row is never read for an answer and never reported as an error.
//!
//! Invariants: a table entry returns [`PRIM_BAD`] (never panics, never traps) for a shape its
//! arguments do not satisfy; the safe wrappers on [`SimdTable`](crate::SimdTable) check every length once, so an
//! entry reached through them reads and writes inside the slices it was given. The scalar bodies
//! here are the reference for every tier body (tests call each body directly).

use sagax_core::vector::{BitsRef, CastFail, OverflowOp, PrimErrorKind, word_at};

use crate::{CmpKind, scalar};

/// Most rows one call covers: indices are `u16`, and a chunk is at most 1,024 rows.
pub const MAX_ROWS: usize = 1 << 16;

/// Entry status: the work was done (arithmetic) or `count` is the kept rows (compare).
pub const PRIM_OK: u32 = 0;
/// Arithmetic entry status: a selected row with valid operands failed; the row and kind are in
/// the entry's error slot.
pub const PRIM_ERR: u32 = 1;
/// Entry status: the arguments do not satisfy the contract (a row index past the chunk, an
/// unknown operator byte, an unknown form tag).
pub const PRIM_BAD: u32 = u32::MAX;

/// Selection form tag: rows `0..len`.
pub const SEL_ALL: u32 = 0;
/// Selection form tag: ascending `u16` row indices.
pub const SEL_IDX: u32 = 1;
/// Selection form tag: one bit per row of the chunk, in `u64` words.
pub const SEL_BITS: u32 = 2;

/// Output form tag: ascending `u16` indices of the kept rows.
pub const OUT_IDX: u32 = 0;
/// Output form tag: the kept rows as `u64` words.
pub const OUT_BITS: u32 = 1;
/// Output form tag: Bool value words (`a`) and validity words (`b`).
pub const OUT_BOOL: u32 = 2;

/// The selection of a call, in C layout.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SelArg {
    /// One of [`SEL_ALL`], [`SEL_IDX`], [`SEL_BITS`].
    pub kind: u32,
    /// Rows of the chunk (the length of every column operand).
    pub rows: u32,
    /// `All`: the selected prefix length. `Idx`: the index count. `Bits`: unused.
    pub len: u32,
    /// `Idx`: `*const u16`. `Bits`: `*const u64` with `rows.div_ceil(64)` words. `All`: unused.
    pub ptr: *const u8,
}

/// One operand in C layout: a column (`stride` 1) or one value for every row (`stride` 0, `vals`
/// pointing at that value).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NumArg<T: Copy> {
    /// First value, readable at `r * stride` for every row below `SelArg::rows`.
    pub vals: *const T,
    /// 1 for a column, 0 for an argument.
    pub stride: u32,
    /// Validity of the operand over `rows` rows (a null pointer is all valid).
    pub valid: BitsRef,
}

/// Where a compare writes, in C layout.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct OutArg {
    /// One of [`OUT_IDX`], [`OUT_BITS`], [`OUT_BOOL`].
    pub kind: u32,
    /// Slots at `a` (and at `b` for Bool): `u16` indices for `Idx`, `u64` words otherwise.
    pub cap: u32,
    /// `Idx`: `*mut u16`. `Bits`: `*mut u64`. `Bool`: the value words, `*mut u64`.
    pub a: *mut u8,
    /// `Bool`: the validity words. Otherwise null.
    pub b: *mut u64,
}

/// Arguments of a compare entry.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CmpArgs<T: Copy> {
    /// A [`CmpKind`] discriminant.
    pub op: u8,
    /// Rows of the chunk.
    pub rows: u32,
    /// Left operand.
    pub a: NumArg<T>,
    /// Right operand.
    pub b: NumArg<T>,
    /// Selected rows.
    pub sel: SelArg,
    /// Output.
    pub out: OutArg,
}

/// The failing row an arithmetic entry reports, in C layout.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RawErr {
    /// Row inside the chunk.
    pub row: u32,
    /// A [`PrimErrorKind`] as [`encode_kind`] writes it.
    pub kind: u32,
}

/// Arguments of an arithmetic entry.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ArithArgs<T: Copy> {
    /// An [`ArithKind`] discriminant.
    pub op: u8,
    /// Rows of the chunk.
    pub rows: u32,
    /// Left operand (the only operand of `Neg`).
    pub a: NumArg<T>,
    /// Right operand (ignored by `Neg`).
    pub b: NumArg<T>,
    /// Selected rows.
    pub sel: SelArg,
    /// `rows` result slots; a row that is not active holds zero.
    pub out: *mut T,
    /// `rows.div_ceil(64)` words: row `r` is set when selected and every operand is valid.
    pub out_valid: *mut u64,
    /// Written when the entry returns [`PRIM_ERR`].
    pub err: *mut RawErr,
}

/// An arithmetic operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ArithKind {
    /// `a + b`
    Add = 0,
    /// `a - b`
    Sub = 1,
    /// `a * b`
    Mul = 2,
    /// `a / b`
    Div = 3,
    /// `a % b`
    Rem = 4,
    /// `-a`
    Neg = 5,
}

/// Output of an arithmetic primitive: `rows` values and the validity words of the result.
#[derive(Debug)]
pub struct ArithOut<'a, T> {
    /// Result values; a row that is not active holds zero.
    pub vals: &'a mut [T],
    /// Result validity: selected and every operand valid.
    pub valid: &'a mut [u64],
}

/// One C-ABI table of the primitives of a tier.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PrimTable {
    /// Compare two `i64` operands (Int64 and Timestamp).
    pub cmp_i64: unsafe extern "C" fn(*const CmpArgs<i64>) -> u32,
    /// Compare two `f64` operands in the canonical order.
    pub cmp_f64: unsafe extern "C" fn(*const CmpArgs<f64>) -> u32,
    /// Checked `i64` arithmetic.
    pub arith_i64: unsafe extern "C" fn(*const ArithArgs<i64>) -> u32,
    /// IEEE `f64` arithmetic.
    pub arith_f64: unsafe extern "C" fn(*const ArithArgs<f64>) -> u32,
    /// `(words, rows, out)`: the set rows below `rows` as ascending `u16` indices; returns the count.
    pub mask_to_idx: unsafe extern "C" fn(*const u64, u32, *mut u16) -> u32,
    /// `(a, b, words, out)`: `out[w] = word_at(a, w) & word_at(b, w)`; returns the set bits.
    pub validity_and: unsafe extern "C" fn(BitsRef, BitsRef, u32, *mut u64) -> u32,
}

pub(crate) const fn kind_of(k: u8) -> CmpKind {
    match k {
        1 => CmpKind::Ne,
        2 => CmpKind::Lt,
        3 => CmpKind::Le,
        4 => CmpKind::Gt,
        5 => CmpKind::Ge,
        _ => CmpKind::Eq,
    }
}

pub(crate) const fn arith_of(k: u8) -> ArithKind {
    match k {
        1 => ArithKind::Sub,
        2 => ArithKind::Mul,
        3 => ArithKind::Div,
        4 => ArithKind::Rem,
        5 => ArithKind::Neg,
        _ => ArithKind::Add,
    }
}

/// A [`PrimErrorKind`] as a C-ABI code (never zero).
pub const fn encode_kind(k: PrimErrorKind) -> u32 {
    match k {
        PrimErrorKind::DivZero => 1,
        PrimErrorKind::RemZero => 2,
        PrimErrorKind::Overflow(OverflowOp::Add) => 3,
        PrimErrorKind::Overflow(OverflowOp::Sub) => 4,
        PrimErrorKind::Overflow(OverflowOp::Mul) => 5,
        PrimErrorKind::Overflow(OverflowOp::Div) => 6,
        PrimErrorKind::Overflow(OverflowOp::Rem) => 7,
        PrimErrorKind::Overflow(OverflowOp::Neg) => 8,
        PrimErrorKind::Cast(CastFail::StringToInt64) => 9,
        PrimErrorKind::Cast(CastFail::StringToFloat64) => 10,
        PrimErrorKind::Cast(CastFail::BytesToString) => 11,
    }
}

/// The [`PrimErrorKind`] of a C-ABI code, `None` for a code [`encode_kind`] never writes.
pub const fn decode_kind(code: u32) -> Option<PrimErrorKind> {
    Some(match code {
        1 => PrimErrorKind::DivZero,
        2 => PrimErrorKind::RemZero,
        3 => PrimErrorKind::Overflow(OverflowOp::Add),
        4 => PrimErrorKind::Overflow(OverflowOp::Sub),
        5 => PrimErrorKind::Overflow(OverflowOp::Mul),
        6 => PrimErrorKind::Overflow(OverflowOp::Div),
        7 => PrimErrorKind::Overflow(OverflowOp::Rem),
        8 => PrimErrorKind::Overflow(OverflowOp::Neg),
        9 => PrimErrorKind::Cast(CastFail::StringToInt64),
        10 => PrimErrorKind::Cast(CastFail::StringToFloat64),
        11 => PrimErrorKind::Cast(CastFail::BytesToString),
        _ => return None,
    })
}

/// The reference evaluator's message for a failed row.
pub const fn error_message(kind: PrimErrorKind) -> &'static str {
    match kind {
        PrimErrorKind::DivZero => "division by zero",
        PrimErrorKind::RemZero => "remainder by zero",
        PrimErrorKind::Overflow(OverflowOp::Add) => "integer add overflow",
        PrimErrorKind::Overflow(OverflowOp::Sub) => "integer sub overflow",
        PrimErrorKind::Overflow(OverflowOp::Mul) => "integer mul overflow",
        PrimErrorKind::Overflow(OverflowOp::Div) => "integer div overflow",
        PrimErrorKind::Overflow(OverflowOp::Rem) => "integer rem overflow",
        PrimErrorKind::Overflow(OverflowOp::Neg) => "negate overflow",
        PrimErrorKind::Cast(CastFail::StringToInt64) => "cannot cast a string to Int64",
        PrimErrorKind::Cast(CastFail::StringToFloat64) => "cannot cast a string to Float64",
        PrimErrorKind::Cast(CastFail::BytesToString) => "invalid UTF-8 in cast to String",
    }
}

// ---------------------------------------------------------------------------------------------
// Element functions

/// An element type a compare primitive works on.
pub(crate) trait CmpElem: Copy {
    /// A filler for lanes a body does not read.
    const ZERO: Self;
    /// The compare of one pair; the reference's `compare_scalar` for the type.
    fn test(a: Self, b: Self, op: CmpKind) -> bool;
}

impl CmpElem for i64 {
    const ZERO: Self = 0;

    #[inline(always)]
    fn test(a: Self, b: Self, op: CmpKind) -> bool {
        scalar::cmp_i64_op(a, b, op)
    }
}

impl CmpElem for f64 {
    const ZERO: Self = 0.0;

    #[inline(always)]
    fn test(a: Self, b: Self, op: CmpKind) -> bool {
        scalar::cmp_f64_op(a, b, op)
    }
}

/// An element type an arithmetic primitive works on.
pub(crate) trait ArithElem: Copy {
    /// The value written for a row that is not active.
    const ZERO: Self;
    /// The result of one lane and whether it fails. An inactive lane must not trap: its operands
    /// are replaced by safe ones, and its failure flag is ignored by the caller.
    fn lane(op: ArithKind, a: Self, b: Self, active: bool) -> (Self, bool);
    /// Why a lane that failed failed; `None` when it does not fail.
    fn fail_kind(op: ArithKind, a: Self, b: Self) -> Option<PrimErrorKind>;
}

impl ArithElem for i64 {
    const ZERO: Self = 0;

    #[inline(always)]
    fn lane(op: ArithKind, a: Self, b: Self, active: bool) -> (Self, bool) {
        match op {
            ArithKind::Add => a.overflowing_add(b),
            ArithKind::Sub => a.overflowing_sub(b),
            ArithKind::Mul => a.overflowing_mul(b),
            ArithKind::Div => {
                let bad = b == 0 || (a == i64::MIN && b == -1);
                let d = if bad || !active { 1 } else { b };
                (a.checked_div(d).unwrap_or(0), bad)
            }
            ArithKind::Rem => {
                let bad = b == 0 || (a == i64::MIN && b == -1);
                let d = if bad || !active { 1 } else { b };
                (a.checked_rem(d).unwrap_or(0), bad)
            }
            ArithKind::Neg => a.overflowing_neg(),
        }
    }

    fn fail_kind(op: ArithKind, a: Self, b: Self) -> Option<PrimErrorKind> {
        match op {
            ArithKind::Add => a
                .checked_add(b)
                .is_none()
                .then_some(PrimErrorKind::Overflow(OverflowOp::Add)),
            ArithKind::Sub => a
                .checked_sub(b)
                .is_none()
                .then_some(PrimErrorKind::Overflow(OverflowOp::Sub)),
            ArithKind::Mul => a
                .checked_mul(b)
                .is_none()
                .then_some(PrimErrorKind::Overflow(OverflowOp::Mul)),
            ArithKind::Div if b == 0 => Some(PrimErrorKind::DivZero),
            ArithKind::Div => {
                (a == i64::MIN && b == -1).then_some(PrimErrorKind::Overflow(OverflowOp::Div))
            }
            ArithKind::Rem if b == 0 => Some(PrimErrorKind::RemZero),
            ArithKind::Rem => {
                (a == i64::MIN && b == -1).then_some(PrimErrorKind::Overflow(OverflowOp::Rem))
            }
            ArithKind::Neg => (a == i64::MIN).then_some(PrimErrorKind::Overflow(OverflowOp::Neg)),
        }
    }
}

impl ArithElem for f64 {
    const ZERO: Self = 0.0;

    #[inline(always)]
    fn lane(op: ArithKind, a: Self, b: Self, _active: bool) -> (Self, bool) {
        let v = match op {
            ArithKind::Add => a + b,
            ArithKind::Sub => a - b,
            ArithKind::Mul => a * b,
            ArithKind::Div => a / b,
            ArithKind::Rem => a % b,
            ArithKind::Neg => -a,
        };
        (v, false)
    }

    fn fail_kind(_op: ArithKind, _a: Self, _b: Self) -> Option<PrimErrorKind> {
        None
    }
}

// ---------------------------------------------------------------------------------------------
// Scalar bodies (the reference of every tier body)

/// Bits `0..n` of word `w` of a bit vector, as a mask.
#[inline(always)]
pub(crate) fn range_mask(n: usize, w: usize) -> u64 {
    let rem = n.saturating_sub(w * 64);
    if rem >= 64 {
        u64::MAX
    } else {
        (1u64 << rem) - 1
    }
}

/// Selection word `w` of an `All` or `Bits` selection.
///
/// # Safety
/// For `Bits`, `sel.ptr` must hold `rows.div_ceil(64)` words and `w` must be below that.
#[inline(always)]
pub(crate) unsafe fn sel_word(sel: &SelArg, w: usize) -> u64 {
    if sel.kind == SEL_BITS {
        // SAFETY: the caller guarantees word `w` exists.
        unsafe { *sel.ptr.cast::<u64>().add(w) & range_mask(sel.rows as usize, w) }
    } else {
        range_mask(sel.len as usize, w)
    }
}

/// Bit `r` of a validity window.
///
/// # Safety
/// `r` must be below `b.len`, and a non-null `b.ptr` must be readable for the whole window.
#[inline(always)]
pub(crate) unsafe fn bit_of(b: BitsRef, r: usize) -> bool {
    if b.ptr.is_null() {
        return true;
    }
    let p = b.bit_offset as usize + r;
    // SAFETY: `p / 8` is inside the window by the caller's contract.
    unsafe { (*b.ptr.add(p / 8) >> (p % 8)) & 1 == 1 }
}

/// Write the set rows of `word` (rows `64 * w ..`) as indices after `n` already written; the
/// caller guarantees room for `n + word.count_ones()` slots.
///
/// # Safety
/// `out` must be writable for `n + word.count_ones()` `u16` slots.
#[inline(always)]
unsafe fn push_word_idx(mut word: u64, w: usize, out: *mut u16, mut n: usize) {
    while word != 0 {
        // SAFETY: room for `n + popcount` slots is the caller's contract.
        unsafe { *out.add(n) = (w * 64 + word.trailing_zeros() as usize) as u16 };
        n += 1;
        word &= word - 1;
    }
}

/// Write one finished word of a compare into its output; returns nothing, the caller counts.
///
/// # Safety
/// `out` must hold the slots its `kind` and `cap` state, with `w` and `count` inside them.
#[inline(always)]
pub(crate) unsafe fn emit_word(out: &OutArg, w: usize, pass: u64, valid: u64, count: usize) {
    // SAFETY: per the caller's contract; the wrappers size every output to the chunk.
    unsafe {
        match out.kind {
            OUT_IDX => push_word_idx(pass, w, out.a.cast::<u16>(), count),
            OUT_BITS => *out.a.cast::<u64>().add(w) = pass,
            _ => {
                *out.a.cast::<u64>().add(w) = pass;
                *out.b.add(w) = valid;
            }
        }
    }
}

/// Zero the word outputs of a compare before an indexed body sets bits one at a time.
///
/// # Safety
/// As [`emit_word`], for every word below `words`.
#[inline(always)]
pub(crate) unsafe fn zero_words(out: &OutArg, words: usize) {
    // SAFETY: per the caller's contract.
    unsafe {
        match out.kind {
            OUT_BITS => core::ptr::write_bytes(out.a.cast::<u64>(), 0, words),
            OUT_BOOL => {
                core::ptr::write_bytes(out.a.cast::<u64>(), 0, words);
                core::ptr::write_bytes(out.b, 0, words);
            }
            _ => {}
        }
    }
}

/// The 64-row compare body of a tier: the kept rows of one block, dense (no selection, no
/// validity; the driver applies both).
pub(crate) trait CmpBlock<T: CmpElem> {
    /// Whether the body is a vector body; a vector body also runs an index selection, in blocks
    /// of up to 64 selected rows gathered into stack buffers.
    const VECTOR: bool;
    /// Bit `k` is set when row `k` of the block passes, for `k < lanes` (`lanes <= 64`). `a` and
    /// `b` point at the block's first value when `AC` and `BC` are true, else at the one value.
    ///
    /// # Safety
    /// A column operand must be readable for `lanes` values; a tier body is called only on a CPU
    /// that has its features.
    unsafe fn block<const OP: u8, const AC: bool, const BC: bool>(
        a: *const T,
        b: *const T,
        lanes: usize,
    ) -> u64;
}

/// The 64-row arithmetic body of a tier.
pub(crate) trait ArithBlock<T: ArithElem> {
    /// As [`CmpBlock::VECTOR`].
    const VECTOR: bool;
    /// Compute rows `0..lanes` of one block into `out` (a row that is not in `active` gets
    /// zero) and return the rows of `active` that fail. `active` has no bit at or above `lanes`.
    ///
    /// # Safety
    /// As [`CmpBlock::block`], with `out` writable for `lanes` values.
    unsafe fn block<const OP: u8, const AC: bool, const BC: bool>(
        a: *const T,
        b: *const T,
        out: *mut T,
        active: u64,
        lanes: usize,
    ) -> u64;
}

/// The scalar body of both traits: one element function per row.
pub(crate) struct ScalarK;

impl<T: CmpElem> CmpBlock<T> for ScalarK {
    const VECTOR: bool = false;

    #[inline(always)]
    unsafe fn block<const OP: u8, const AC: bool, const BC: bool>(
        a: *const T,
        b: *const T,
        lanes: usize,
    ) -> u64 {
        let op = kind_of(OP);
        let mut pass = 0u64;
        for k in 0..lanes {
            // SAFETY: a column operand is readable for `lanes` values; an argument at index 0.
            let (x, y) = unsafe {
                (
                    *a.add(if AC { k } else { 0 }),
                    *b.add(if BC { k } else { 0 }),
                )
            };
            pass |= u64::from(T::test(x, y, op)) << k;
        }
        pass
    }
}

impl<T: ArithElem> ArithBlock<T> for ScalarK {
    const VECTOR: bool = false;

    #[inline(always)]
    unsafe fn block<const OP: u8, const AC: bool, const BC: bool>(
        a: *const T,
        b: *const T,
        out: *mut T,
        active: u64,
        lanes: usize,
    ) -> u64 {
        let op = arith_of(OP);
        let mut fail = 0u64;
        for k in 0..lanes {
            let on = (active >> k) & 1 == 1;
            // SAFETY: as for the compare body, and `out` is writable for `lanes` values.
            unsafe {
                let (x, y) = (
                    *a.add(if AC { k } else { 0 }),
                    *b.add(if BC { k } else { 0 }),
                );
                let (v, failed) = T::lane(op, x, y, on);
                fail |= u64::from(failed) << k;
                *out.add(k) = if on { v } else { T::ZERO };
            }
        }
        fail & active
    }
}

/// One compare block at row `base` of a chunk, with the operand forms picked from the strides.
///
/// # Safety
/// As [`CmpBlock::block`] for the rows `base..base + lanes` of `a`.
#[inline(always)]
unsafe fn cmp_blk<T: CmpElem, K: CmpBlock<T>, const OP: u8>(
    a: &CmpArgs<T>,
    base: usize,
    lanes: usize,
) -> u64 {
    // SAFETY: a stride of 0 keeps the pointer at the one value; of 1 it reaches row `base`.
    unsafe {
        let pa = a.a.vals.add(base * a.a.stride as usize);
        let pb = a.b.vals.add(base * a.b.stride as usize);
        match (a.a.stride == 1, a.b.stride == 1) {
            (true, true) => K::block::<OP, true, true>(pa, pb, lanes),
            (true, false) => K::block::<OP, true, false>(pa, pb, lanes),
            (false, true) => K::block::<OP, false, true>(pa, pb, lanes),
            (false, false) => K::block::<OP, false, false>(pa, pb, lanes),
        }
    }
}

/// One arithmetic block, as [`cmp_blk`].
///
/// # Safety
/// As [`ArithBlock::block`] for the rows `base..base + lanes`; `out` points at row `base`.
#[inline(always)]
unsafe fn arith_blk<T: ArithElem, K: ArithBlock<T>, const OP: u8>(
    a: &ArithArgs<T>,
    base: usize,
    out: *mut T,
    active: u64,
    lanes: usize,
) -> u64 {
    // SAFETY: as for `cmp_blk`.
    unsafe {
        let pa = a.a.vals.add(base * a.a.stride as usize);
        let pb = a.b.vals.add(base * a.b.stride as usize);
        match (a.a.stride == 1, a.b.stride == 1) {
            (true, true) => K::block::<OP, true, true>(pa, pb, out, active, lanes),
            (true, false) => K::block::<OP, true, false>(pa, pb, out, active, lanes),
            (false, true) => K::block::<OP, false, true>(pa, pb, out, active, lanes),
            (false, false) => K::block::<OP, false, false>(pa, pb, out, active, lanes),
        }
    }
}

/// Record row `r` of an indexed compare: `hit` says whether it passed; `count` is the passing
/// rows before it.
///
/// # Safety
/// `out` must hold the slots its `kind` states, with `r` and `count` inside them, and its bit
/// words must be zeroed before the first row.
#[inline(always)]
pub(crate) unsafe fn emit_row(out: &OutArg, r: usize, hit: bool, count: usize) {
    // SAFETY: per the caller's contract.
    unsafe {
        match out.kind {
            OUT_IDX => {
                if hit {
                    *out.a.cast::<u16>().add(count) = r as u16;
                }
            }
            OUT_BITS => *out.a.cast::<u64>().add(r / 64) |= u64::from(hit) << (r % 64),
            _ => {
                *out.a.cast::<u64>().add(r / 64) |= u64::from(hit) << (r % 64);
                *out.b.add(r / 64) |= 1u64 << (r % 64);
            }
        }
    }
}

/// The indexed compare of a vector body: selected rows with valid operands are gathered 64 at a
/// time into stack buffers and compared as one dense block.
///
/// # Safety
/// As [`cmp_run`].
#[inline(always)]
unsafe fn cmp_idx_blocks<T: CmpElem, K: CmpBlock<T>, const OP: u8>(
    a: &CmpArgs<T>,
    idx: &[u16],
) -> u32 {
    let rows = a.rows as usize;
    let (sa, sb) = (a.a.stride as usize, a.b.stride as usize);
    let mut count = 0usize;
    let mut rowbuf = [0u16; 64];
    let mut abuf = [T::ZERO; 64];
    let mut bbuf = [T::ZERO; 64];
    let mut i = 0;
    while i < idx.len() {
        let mut m = 0usize;
        while i < idx.len() && m < 64 {
            let r = idx[i] as usize;
            i += 1;
            if r >= rows {
                return PRIM_BAD;
            }
            // SAFETY: `r < rows`: the operands and their validity are readable there.
            unsafe {
                if !(bit_of(a.a.valid, r) && bit_of(a.b.valid, r)) {
                    continue;
                }
                rowbuf[m] = r as u16;
                abuf[m] = *a.a.vals.add(r * sa);
                bbuf[m] = *a.b.vals.add(r * sb);
            }
            m += 1;
        }
        if m == 0 {
            continue;
        }
        // SAFETY: the buffers hold `m` values each.
        let pass = unsafe { K::block::<OP, true, true>(abuf.as_ptr(), bbuf.as_ptr(), m) };
        for (k, &r) in rowbuf[..m].iter().enumerate() {
            let hit = (pass >> k) & 1 == 1;
            // SAFETY: the output was sized to the chunk and zeroed by the caller.
            unsafe { emit_row(&a.out, r as usize, hit, count) };
            count += usize::from(hit);
        }
    }
    count as u32
}

/// The compare body for one operator.
///
/// # Safety
/// Every pointer in `a` must satisfy the contracts of its type (see the wrappers on [`SimdTable`](crate::SimdTable),
/// which establish them from slices).
#[inline(always)]
pub(crate) unsafe fn cmp_run<T: CmpElem, K: CmpBlock<T>, const OP: u8>(a: &CmpArgs<T>) -> u32 {
    let op = kind_of(OP);
    let rows = a.rows as usize;
    let words = rows.div_ceil(64);
    let (sa, sb) = (a.a.stride as usize, a.b.stride as usize);
    let mut count = 0usize;
    // SAFETY: the wrappers (and any other caller) uphold the argument contracts documented on the
    // types: columns hold `rows` values, windows cover `rows` rows, outputs hold `rows` slots.
    unsafe {
        if a.sel.kind == SEL_IDX {
            zero_words(&a.out, words);
            let idx = core::slice::from_raw_parts(a.sel.ptr.cast::<u16>(), a.sel.len as usize);
            if K::VECTOR {
                return cmp_idx_blocks::<T, K, OP>(a, idx);
            }
            for &i in idx {
                let r = i as usize;
                if r >= rows {
                    return PRIM_BAD;
                }
                if !(bit_of(a.a.valid, r) && bit_of(a.b.valid, r)) {
                    continue;
                }
                let pass = T::test(*a.a.vals.add(r * sa), *a.b.vals.add(r * sb), op);
                emit_row(&a.out, r, pass, count);
                count += usize::from(pass);
            }
            return count as u32;
        }
        for w in 0..words {
            let sw = sel_word(&a.sel, w);
            let mask = if sw == 0 {
                0
            } else {
                sw & word_at(a.a.valid, w) & word_at(a.b.valid, w)
            };
            let mut pass = 0u64;
            if mask != 0 {
                let base = w * 64;
                let lanes = (rows - base).min(64);
                pass = cmp_blk::<T, K, OP>(a, base, lanes) & mask;
            }
            emit_word(&a.out, w, pass, mask, count);
            count += pass.count_ones() as usize;
        }
    }
    count as u32
}

/// Dispatch a body generic over the operator on the operator byte of the arguments; an unknown
/// byte is `PRIM_BAD`. The call must be inside an `unsafe` block.
macro_rules! by_op {
    ($op:expr, $f:ident, $arg:expr) => {
        match $op {
            0 => $f::<0>($arg),
            1 => $f::<1>($arg),
            2 => $f::<2>($arg),
            3 => $f::<3>($arg),
            4 => $f::<4>($arg),
            5 => $f::<5>($arg),
            _ => $crate::prim::PRIM_BAD,
        }
    };
}
pub(crate) use by_op;

unsafe fn scalar_cmp_i64_op<const OP: u8>(a: &CmpArgs<i64>) -> u32 {
    // SAFETY: the caller of the entry guarantees the arguments.
    unsafe { cmp_run::<i64, ScalarK, OP>(a) }
}

unsafe fn scalar_cmp_f64_op<const OP: u8>(a: &CmpArgs<f64>) -> u32 {
    // SAFETY: the caller of the entry guarantees the arguments.
    unsafe { cmp_run::<f64, ScalarK, OP>(a) }
}

unsafe fn scalar_arith_i64_op<const OP: u8>(a: &ArithArgs<i64>) -> u32 {
    // SAFETY: the caller of the entry guarantees the arguments.
    unsafe { arith_run::<i64, ScalarK, OP>(a) }
}

unsafe fn scalar_arith_f64_op<const OP: u8>(a: &ArithArgs<f64>) -> u32 {
    // SAFETY: the caller of the entry guarantees the arguments.
    unsafe { arith_run::<f64, ScalarK, OP>(a) }
}

/// Scalar compare of two `i64` operands. See [`CmpArgs`].
///
/// # Safety
/// `args` must point at arguments that satisfy the contracts of [`CmpArgs`].
pub unsafe extern "C" fn cmp_i64(args: *const CmpArgs<i64>) -> u32 {
    // SAFETY: the caller guarantees `args` and what it points at.
    unsafe {
        let a = &*args;
        by_op!(a.op, scalar_cmp_i64_op, a)
    }
}

/// Scalar compare of two `f64` operands in the canonical order. See [`CmpArgs`].
///
/// # Safety
/// `args` must point at arguments that satisfy the contracts of [`CmpArgs`].
pub unsafe extern "C" fn cmp_f64(args: *const CmpArgs<f64>) -> u32 {
    // SAFETY: the caller guarantees `args` and what it points at.
    unsafe {
        let a = &*args;
        by_op!(a.op, scalar_cmp_f64_op, a)
    }
}

/// Report the failing row `r` of an arithmetic call.
///
/// # Safety
/// `a.err` must be writable, `r` below the rows, the operands readable at `r`.
#[cold]
unsafe fn fail_at<T: ArithElem>(a: &ArithArgs<T>, op: ArithKind, r: usize) -> u32 {
    // SAFETY: per the caller's contract.
    unsafe {
        let x = *a.a.vals.add(r * a.a.stride as usize);
        let y = *a.b.vals.add(r * a.b.stride as usize);
        let Some(kind) = T::fail_kind(op, x, y) else {
            return PRIM_BAD;
        };
        *a.err = RawErr {
            row: r as u32,
            kind: encode_kind(kind),
        };
    }
    PRIM_ERR
}

/// The indexed arithmetic of a vector body: as [`cmp_idx_blocks`], scattering the values back.
///
/// # Safety
/// As [`arith_run`], with `out` and `out_valid` already cleared by the caller.
#[inline(always)]
unsafe fn arith_idx_blocks<T: ArithElem, K: ArithBlock<T>, const OP: u8>(
    a: &ArithArgs<T>,
    idx: &[u16],
) -> u32 {
    let rows = a.rows as usize;
    let (sa, sb) = (a.a.stride as usize, a.b.stride as usize);
    let mut rowbuf = [0u16; 64];
    let mut abuf = [T::ZERO; 64];
    let mut bbuf = [T::ZERO; 64];
    let mut obuf = [T::ZERO; 64];
    let mut i = 0;
    while i < idx.len() {
        let mut m = 0usize;
        while i < idx.len() && m < 64 {
            let r = idx[i] as usize;
            i += 1;
            if r >= rows {
                return PRIM_BAD;
            }
            // SAFETY: `r < rows`: the operands and their validity are readable there.
            unsafe {
                if !(bit_of(a.a.valid, r) && bit_of(a.b.valid, r)) {
                    continue;
                }
                rowbuf[m] = r as u16;
                abuf[m] = *a.a.vals.add(r * sa);
                bbuf[m] = *a.b.vals.add(r * sb);
            }
            m += 1;
        }
        if m == 0 {
            continue;
        }
        let active = if m == 64 { u64::MAX } else { (1u64 << m) - 1 };
        // SAFETY: the buffers hold `m` values each; the output slots are written below.
        let fail = unsafe {
            K::block::<OP, true, true>(abuf.as_ptr(), bbuf.as_ptr(), obuf.as_mut_ptr(), active, m)
        };
        if fail != 0 {
            let r = rowbuf[fail.trailing_zeros() as usize] as usize;
            // SAFETY: `r` is a selected row inside the chunk; `err` is writable by the contract.
            return unsafe { fail_at(a, arith_of(OP), r) };
        }
        for (k, &r) in rowbuf[..m].iter().enumerate() {
            let r = r as usize;
            // SAFETY: `r < rows`; the outputs hold `rows` values and `words` validity words.
            unsafe {
                *a.out.add(r) = obuf[k];
                *a.out_valid.add(r / 64) |= 1u64 << (r % 64);
            }
        }
    }
    PRIM_OK
}

/// The arithmetic body for one operator.
///
/// # Safety
/// As [`cmp_run`], with `out` holding `rows` values and `out_valid` the validity words.
#[inline(always)]
pub(crate) unsafe fn arith_run<T: ArithElem, K: ArithBlock<T>, const OP: u8>(
    a: &ArithArgs<T>,
) -> u32 {
    let op = arith_of(OP);
    let rows = a.rows as usize;
    let words = rows.div_ceil(64);
    let (sa, sb) = (a.a.stride as usize, a.b.stride as usize);
    // SAFETY: the argument contracts documented on the types, upheld by the wrappers.
    unsafe {
        if a.sel.kind == SEL_IDX {
            // vertexia: the indexed body clears all `rows` result slots, not just the selected
            // ones, so a row that is not active reads zero; the cost is O(rows) stores per call
            // (at most 1,024). Leave them unspecified once every consumer reads through validity.
            for r in 0..rows {
                *a.out.add(r) = T::ZERO;
            }
            core::ptr::write_bytes(a.out_valid, 0, words);
            let idx = core::slice::from_raw_parts(a.sel.ptr.cast::<u16>(), a.sel.len as usize);
            if K::VECTOR {
                return arith_idx_blocks::<T, K, OP>(a, idx);
            }
            for &i in idx {
                let r = i as usize;
                if r >= rows {
                    return PRIM_BAD;
                }
                if !(bit_of(a.a.valid, r) && bit_of(a.b.valid, r)) {
                    continue;
                }
                let (v, failed) = T::lane(op, *a.a.vals.add(r * sa), *a.b.vals.add(r * sb), true);
                if failed {
                    return fail_at(a, op, r);
                }
                *a.out.add(r) = v;
                *a.out_valid.add(r / 64) |= 1u64 << (r % 64);
            }
            return PRIM_OK;
        }
        for w in 0..words {
            let sw = sel_word(&a.sel, w);
            let mask = if sw == 0 {
                0
            } else {
                sw & word_at(a.a.valid, w) & word_at(a.b.valid, w)
            };
            *a.out_valid.add(w) = mask;
            let base = w * 64;
            let lanes = (rows - base).min(64);
            if mask == 0 {
                for k in 0..lanes {
                    *a.out.add(base + k) = T::ZERO;
                }
                continue;
            }
            let bad = arith_blk::<T, K, OP>(a, base, a.out.add(base), mask, lanes);
            if bad != 0 {
                return fail_at(a, op, base + bad.trailing_zeros() as usize);
            }
        }
    }
    PRIM_OK
}

/// Scalar checked `i64` arithmetic. See [`ArithArgs`].
///
/// # Safety
/// `args` must point at arguments that satisfy the contracts of [`ArithArgs`].
pub unsafe extern "C" fn arith_i64(args: *const ArithArgs<i64>) -> u32 {
    // SAFETY: the caller guarantees `args` and what it points at.
    unsafe {
        let a = &*args;
        by_op!(a.op, scalar_arith_i64_op, a)
    }
}

/// Scalar IEEE `f64` arithmetic. See [`ArithArgs`].
///
/// # Safety
/// `args` must point at arguments that satisfy the contracts of [`ArithArgs`].
pub unsafe extern "C" fn arith_f64(args: *const ArithArgs<f64>) -> u32 {
    // SAFETY: the caller guarantees `args` and what it points at.
    unsafe {
        let a = &*args;
        by_op!(a.op, scalar_arith_f64_op, a)
    }
}

/// Scalar mask to indices: the set rows below `rows` as ascending `u16` indices.
///
/// # Safety
/// `words` must hold `rows.div_ceil(64)` words and `out` must have room for `rows` indices.
pub unsafe extern "C" fn mask_to_idx(words: *const u64, rows: u32, out: *mut u16) -> u32 {
    let rows = rows as usize;
    let mut n = 0usize;
    for w in 0..rows.div_ceil(64) {
        // SAFETY: word `w` exists and `n + popcount <= rows` by the caller's contract.
        unsafe {
            let word = *words.add(w) & range_mask(rows, w);
            push_word_idx(word, w, out, n);
            n += word.count_ones() as usize;
        }
    }
    n as u32
}

/// Scalar validity AND: `out[w] = word_at(a, w) & word_at(b, w)` for `words` words.
///
/// # Safety
/// Both windows must satisfy [`word_at`]'s contract and `out` must hold `words` words.
pub unsafe extern "C" fn validity_and(a: BitsRef, b: BitsRef, words: u32, out: *mut u64) -> u32 {
    let mut set = 0u32;
    for w in 0..words as usize {
        // SAFETY: the windows are readable and `out` has `words` slots, by the caller's contract.
        unsafe {
            let v = word_at(a, w) & word_at(b, w);
            *out.add(w) = v;
            set += v.count_ones();
        }
    }
    set
}

/// The scalar [`PrimTable`].
pub const fn scalar_prim_table() -> PrimTable {
    PrimTable {
        cmp_i64,
        cmp_f64,
        arith_i64,
        arith_f64,
        mask_to_idx,
        validity_and,
    }
}
