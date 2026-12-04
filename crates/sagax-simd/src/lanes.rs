//! The vector bodies of the selection-aware primitives, written once over a tier's 64-bit lanes.
//!
//! A tier (SSE2, AVX2, AVX-512, NEON) implements [`Lanes`]: a handful of one-instruction
//! operations on 2, 4 or 8 lanes of 64 bits, with masks as plain bit integers. [`Vector`] turns
//! them into the compare and arithmetic bodies the drivers in [`prim`](crate::prim) call, and
//! [`tier_prims!`] builds the C-ABI entries of one tier from them, compiled with the tier's
//! target features so every operation inlines to its instruction.
//!
//! Invariants: a body reads and writes only the `lanes` rows it is given (the last partial vector
//! runs on a zero-padded stack copy); an inactive lane never traps and never reports (its divisor
//! is forced to 1 and its result is zero); every lane a vector instruction cannot decide exactly
//! is decided by the element function, so the result equals the scalar body on every input.

use core::marker::PhantomData;

use sagax_core::vector::BitsRef;

use crate::CmpKind;
use crate::prim::{ArithBlock, ArithElem, CmpBlock, arith_of, kind_of, range_mask};

/// One tier's 64-bit lane operations. Masks are bit integers: bit `k` is lane `k`.
///
/// # Safety
/// Every method must be called only on a CPU that has the tier's features, from a function that
/// has them enabled (the entries [`tier_prims!`] builds); pointers must be readable or writable
/// for the lanes the method touches.
pub(crate) trait Lanes {
    /// Lanes per vector (2, 4 or 8).
    const N: usize;
    /// `N` lanes of `i64`.
    type I: Copy;
    /// `N` lanes of `f64`.
    type F: Copy;

    unsafe fn load_i(p: *const i64) -> Self::I;
    unsafe fn store_i(p: *mut i64, v: Self::I);
    unsafe fn load_f(p: *const f64) -> Self::F;
    unsafe fn store_f(p: *mut f64, v: Self::F);
    unsafe fn splat_i(x: i64) -> Self::I;
    unsafe fn splat_f(x: f64) -> Self::F;
    unsafe fn add_i(a: Self::I, b: Self::I) -> Self::I;
    unsafe fn sub_i(a: Self::I, b: Self::I) -> Self::I;
    unsafe fn and_i(a: Self::I, b: Self::I) -> Self::I;
    unsafe fn xor_i(a: Self::I, b: Self::I) -> Self::I;
    /// Logical shift right of every lane by `K` bits.
    unsafe fn srl_i<const K: i32>(a: Self::I) -> Self::I;
    /// Lanes where `a > b` as signed integers.
    unsafe fn gt_i(a: Self::I, b: Self::I) -> u32;
    /// Lanes where `a == b`.
    unsafe fn eq_i(a: Self::I, b: Self::I) -> u32;
    /// Lanes whose sign bit is set.
    unsafe fn sign_i(a: Self::I) -> u32;
    /// Lane `k` from `a` where bit `k` of `m` is set, else from `b`.
    unsafe fn sel_i(m: u32, a: Self::I, b: Self::I) -> Self::I;
    /// As [`Lanes::sel_i`] on floats.
    unsafe fn sel_f(m: u32, a: Self::F, b: Self::F) -> Self::F;
    unsafe fn add_f(a: Self::F, b: Self::F) -> Self::F;
    unsafe fn sub_f(a: Self::F, b: Self::F) -> Self::F;
    unsafe fn mul_f(a: Self::F, b: Self::F) -> Self::F;
    unsafe fn div_f(a: Self::F, b: Self::F) -> Self::F;
    /// Lanes where `a == b`, false when either is NaN.
    unsafe fn eq_f(a: Self::F, b: Self::F) -> u32;
    /// Lanes where `a < b`, false when either is NaN.
    unsafe fn lt_f(a: Self::F, b: Self::F) -> u32;
    /// Lanes where `a` is NaN.
    unsafe fn nan_f(a: Self::F) -> u32;
    /// The bits of the integer lanes as floats.
    unsafe fn i_as_f(a: Self::I) -> Self::F;
    /// The bits of the float lanes as integers.
    unsafe fn f_as_i(a: Self::F) -> Self::I;
    /// The signed product of the low 32 bits of every lane pair, as 64 bits. Exact only where
    /// both operands fit in `i32`.
    unsafe fn mul_lo32(a: Self::I, b: Self::I) -> Self::I;
    /// Write the 8 `u16` of `lut` plus `base` to `out`.
    unsafe fn idx_store(out: *mut u16, lut: *const u16, base: u16);
    /// Write the 16 bytes `a & b` to `out`.
    unsafe fn and128(a: *const u8, b: *const u8, out: *mut u8);
}

/// The vector bodies of tier `L`.
pub(crate) struct Vector<L>(PhantomData<L>);

/// Value `k` of an operand: a column's own value, or the one argument.
#[inline(always)]
unsafe fn el<T: Copy, const COL: bool>(p: *const T, k: usize) -> T {
    // SAFETY: a column is readable at `k`, an argument at 0 (the callers' contract).
    unsafe { *p.add(if COL { k } else { 0 }) }
}

#[inline(always)]
unsafe fn ld_i<L: Lanes, const COL: bool>(p: *const i64, k: usize) -> L::I {
    // SAFETY: as for `el`, `N` lanes at `k` for a column.
    unsafe {
        if COL {
            L::load_i(p.add(k))
        } else {
            L::splat_i(*p)
        }
    }
}

#[inline(always)]
unsafe fn ld_f<L: Lanes, const COL: bool>(p: *const f64, k: usize) -> L::F {
    // SAFETY: as for `ld_i`.
    unsafe {
        if COL {
            L::load_f(p.add(k))
        } else {
            L::splat_f(*p)
        }
    }
}

/// Bits `0..lanes` set.
#[inline(always)]
fn low_bits(lanes: usize) -> u64 {
    if lanes >= 64 {
        u64::MAX
    } else {
        (1u64 << lanes) - 1
    }
}

#[inline(always)]
fn full<L: Lanes>() -> u32 {
    ((1u64 << L::N) - 1) as u32
}

// ---------------------------------------------------------------------------------------------
// Compare

#[inline(always)]
unsafe fn cmp_step_i<L: Lanes, const OP: u8>(a: L::I, b: L::I) -> u32 {
    // SAFETY: a tier operation, see [`Lanes`].
    unsafe {
        match kind_of(OP) {
            CmpKind::Eq => L::eq_i(a, b),
            CmpKind::Ne => !L::eq_i(a, b) & full::<L>(),
            CmpKind::Lt => L::gt_i(b, a),
            CmpKind::Le => !L::gt_i(a, b) & full::<L>(),
            CmpKind::Gt => L::gt_i(a, b),
            CmpKind::Ge => !L::gt_i(b, a) & full::<L>(),
        }
    }
}

/// The canonical `f64` order: `-0.0` equals `0.0` and every NaN equals every NaN and is greater
/// than every other value.
#[inline(always)]
unsafe fn cmp_step_f<L: Lanes, const OP: u8>(a: L::F, b: L::F) -> u32 {
    let all = full::<L>();
    // SAFETY: a tier operation, see [`Lanes`].
    unsafe {
        let (na, nb) = (L::nan_f(a), L::nan_f(b));
        let eq = L::eq_f(a, b) | (na & nb);
        let lt = L::lt_f(a, b) | (!na & nb & all);
        let gt = L::lt_f(b, a) | (na & !nb & all);
        match kind_of(OP) {
            CmpKind::Eq => eq,
            CmpKind::Ne => !eq & all,
            CmpKind::Lt => lt,
            CmpKind::Le => lt | eq,
            CmpKind::Gt => gt,
            CmpKind::Ge => gt | eq,
        }
    }
}

macro_rules! cmp_lanes {
    ($name:ident, $t:ty, $ld:ident, $step:ident) => {
        /// Pass bits of rows `0..lanes` of one block.
        #[inline(always)]
        unsafe fn $name<L: Lanes, const OP: u8, const AC: bool, const BC: bool>(
            a: *const $t,
            b: *const $t,
            lanes: usize,
        ) -> u64 {
            let mut bits = 0u64;
            let mut k = 0usize;
            // SAFETY: full vectors lie inside `lanes` rows; the tail is read element by element.
            unsafe {
                while k + L::N <= lanes {
                    let (va, vb) = ($ld::<L, AC>(a, k), $ld::<L, BC>(b, k));
                    bits |= u64::from($step::<L, OP>(va, vb)) << k;
                    k += L::N;
                }
                if k < lanes {
                    let mut ta = [<$t>::default(); 8];
                    let mut tb = [<$t>::default(); 8];
                    let pads = ta.iter_mut().zip(tb.iter_mut()).take(lanes - k);
                    for (j, (x, y)) in pads.enumerate() {
                        *x = el::<$t, AC>(a, k + j);
                        *y = el::<$t, BC>(b, k + j);
                    }
                    let (va, vb) = (
                        $ld::<L, true>(ta.as_ptr(), 0),
                        $ld::<L, true>(tb.as_ptr(), 0),
                    );
                    bits |= u64::from($step::<L, OP>(va, vb)) << k;
                }
            }
            bits & low_bits(lanes)
        }
    };
}

cmp_lanes!(cmp_lanes_i, i64, ld_i, cmp_step_i);
cmp_lanes!(cmp_lanes_f, f64, ld_f, cmp_step_f);

impl<L: Lanes> CmpBlock<i64> for Vector<L> {
    const VECTOR: bool = true;

    #[inline(always)]
    unsafe fn block<const OP: u8, const AC: bool, const BC: bool>(
        a: *const i64,
        b: *const i64,
        lanes: usize,
    ) -> u64 {
        // SAFETY: the contract of the trait.
        unsafe { cmp_lanes_i::<L, OP, AC, BC>(a, b, lanes) }
    }
}

impl<L: Lanes> CmpBlock<f64> for Vector<L> {
    const VECTOR: bool = true;

    #[inline(always)]
    unsafe fn block<const OP: u8, const AC: bool, const BC: bool>(
        a: *const f64,
        b: *const f64,
        lanes: usize,
    ) -> u64 {
        // SAFETY: the contract of the trait.
        unsafe { cmp_lanes_f::<L, OP, AC, BC>(a, b, lanes) }
    }
}

// ---------------------------------------------------------------------------------------------
// Arithmetic

/// The bits of `1.5 * 2^52`: adding it to a double below `2^51` in magnitude rounds to an integer,
/// and adding it to an integer below `2^51` in magnitude as bits makes that integer a double.
const MAGIC_BITS: i64 = 0x4338_0000_0000_0000;
const MAGIC: f64 = 6_755_399_441_055_744.0;

/// Lanes holding an `i64` in `[-2^k, 2^k)` for `k = 31` (`SHIFT` 32) or `k = 50` (`SHIFT` 51).
#[inline(always)]
unsafe fn fits<L: Lanes, const SHIFT: i32>(x: L::I) -> u32 {
    // SAFETY: a tier operation, see [`Lanes`].
    unsafe {
        let bias = L::splat_i(1i64 << (SHIFT - 1));
        L::eq_i(L::srl_i::<SHIFT>(L::add_i(x, bias)), L::splat_i(0))
    }
}

/// One vector of checked `i64` arithmetic: stores the (zeroed where inactive) result at `po` and
/// returns the failing lanes of `act`. `pa` and `pb` point at the vector's first value (a column,
/// `AC` and `BC`) or at the one argument. Mul, Div and Rem decide in SIMD the lanes whose
/// operands are small enough to be exact and pass the rest to the element function.
#[inline(always)]
unsafe fn arith_step_i<L: Lanes, const OP: u8, const AC: bool, const BC: bool>(
    pa: *const i64,
    pb: *const i64,
    po: *mut i64,
    act: u32,
) -> u32 {
    let all = full::<L>();
    // SAFETY: a tier operation, see [`Lanes`]; the pointers cover `N` lanes for a column.
    unsafe {
        let va = ld_i::<L, AC>(pa, 0);
        let vb = if OP == 5 { va } else { ld_i::<L, BC>(pb, 0) };
        let zero = L::splat_i(0);
        // The result lanes, the lanes that fail in SIMD, the lanes left to the element function.
        let (r, ov, fix) = match OP {
            0 => {
                let r = L::add_i(va, vb);
                (r, L::sign_i(L::and_i(L::xor_i(va, r), L::xor_i(vb, r))), 0)
            }
            1 => {
                let r = L::sub_i(va, vb);
                (r, L::sign_i(L::and_i(L::xor_i(va, vb), L::xor_i(va, r))), 0)
            }
            2 => {
                let ok = fits::<L, 32>(va) & fits::<L, 32>(vb);
                (L::mul_lo32(va, vb), 0, !ok & all)
            }
            3 | 4 => {
                // Both operands below 2^50 in magnitude and a divisor that is not zero: the
                // quotient through f64 is within one of the truncated one, and one remainder
                // step makes it exact. Every intermediate is below 2^51, so f64 holds it exactly.
                let dec = fits::<L, 51>(va) & fits::<L, 51>(vb) & !L::eq_i(vb, zero) & all;
                let a1 = L::sel_i(dec, va, zero);
                let b1 = L::sel_i(dec, vb, L::splat_i(1));
                let magic = L::splat_f(MAGIC);
                let to_f =
                    |x: L::I| L::sub_f(L::i_as_f(L::add_i(x, L::splat_i(MAGIC_BITS))), magic);
                let (af, bf) = (to_f(a1), to_f(b1));
                let q = L::sub_f(L::add_f(L::div_f(af, bf), magic), magic);
                let rem = L::sub_f(af, L::mul_f(q, bf));
                let sign = L::and_i(L::xor_i(a1, b1), L::splat_i(i64::MIN));
                let s = L::i_as_f(L::xor_i(L::splat_i(0x3FF0_0000_0000_0000), sign));
                let over = L::lt_f(L::mul_f(rem, af), L::splat_f(0.0));
                let q1 = L::sel_f(over, L::sub_f(q, s), q);
                let r1 = L::sel_f(over, L::add_f(rem, L::mul_f(s, bf)), rem);
                let res = if OP == 3 { q1 } else { r1 };
                let r = L::sub_i(L::f_as_i(L::add_f(res, magic)), L::splat_i(MAGIC_BITS));
                (r, 0, !dec & all)
            }
            _ => (L::sub_i(zero, va), L::eq_i(va, L::splat_i(i64::MIN)), 0),
        };
        L::store_i(po, L::sel_i(act, r, zero));
        let mut fail = ov & act;
        let mut todo = fix & act;
        while todo != 0 {
            let j = todo.trailing_zeros() as usize;
            todo &= todo - 1;
            let x = el::<i64, AC>(pa, j);
            let y = if OP == 5 { 0 } else { el::<i64, BC>(pb, j) };
            let (v, failed) = <i64 as ArithElem>::lane(arith_of(OP), x, y, true);
            *po.add(j) = v;
            fail |= u32::from(failed) << j;
        }
        fail
    }
}

/// One vector of IEEE `f64` arithmetic, as [`arith_step_i`]; it never fails. The vector
/// instruction sets have no remainder, so Rem runs the element function per lane.
#[inline(always)]
unsafe fn arith_step_f<L: Lanes, const OP: u8, const AC: bool, const BC: bool>(
    pa: *const f64,
    pb: *const f64,
    po: *mut f64,
    act: u32,
) -> u32 {
    // SAFETY: a tier operation, see [`Lanes`]; the pointers cover `N` lanes for a column.
    unsafe {
        if OP == 4 {
            for j in 0..L::N {
                let on = (act >> j) & 1 == 1;
                *po.add(j) = if on {
                    el::<f64, AC>(pa, j) % el::<f64, BC>(pb, j)
                } else {
                    0.0
                };
            }
            return 0;
        }
        let va = ld_f::<L, AC>(pa, 0);
        let vb = if OP == 5 { va } else { ld_f::<L, BC>(pb, 0) };
        let r = match OP {
            0 => L::add_f(va, vb),
            1 => L::sub_f(va, vb),
            2 => L::mul_f(va, vb),
            3 => L::div_f(va, vb),
            _ => L::i_as_f(L::xor_i(L::f_as_i(va), L::splat_i(i64::MIN))),
        };
        L::store_f(po, L::sel_f(act, r, L::splat_f(0.0)));
        0
    }
}

macro_rules! arith_lanes {
    ($name:ident, $t:ty, $step:ident) => {
        /// Compute rows `0..lanes` of one block; the failing rows of `active`.
        #[inline(always)]
        unsafe fn $name<L: Lanes, const OP: u8, const AC: bool, const BC: bool>(
            a: *const $t,
            b: *const $t,
            out: *mut $t,
            active: u64,
            lanes: usize,
        ) -> u64 {
            let mut fail = 0u64;
            let mut k = 0usize;
            // SAFETY: full vectors lie inside `lanes` rows; the tail runs on stack copies.
            unsafe {
                while k + L::N <= lanes {
                    let act = (active >> k) as u32 & full::<L>();
                    let pa = a.add(if AC { k } else { 0 });
                    let pb = b.add(if BC { k } else { 0 });
                    fail |= u64::from($step::<L, OP, AC, BC>(pa, pb, out.add(k), act)) << k;
                    k += L::N;
                }
                if k < lanes {
                    let n = lanes - k;
                    let mut ta = [<$t>::default(); 8];
                    let mut tb = [<$t>::default(); 8];
                    let mut to = [<$t>::default(); 8];
                    let pads = ta.iter_mut().zip(tb.iter_mut()).take(n);
                    for (j, (x, y)) in pads.enumerate() {
                        *x = el::<$t, AC>(a, k + j);
                        *y = el::<$t, BC>(b, k + j);
                    }
                    let act = (active >> k) as u32 & full::<L>();
                    let f =
                        $step::<L, OP, true, true>(ta.as_ptr(), tb.as_ptr(), to.as_mut_ptr(), act);
                    fail |= u64::from(f) << k;
                    for (j, v) in to.iter().take(n).enumerate() {
                        *out.add(k + j) = *v;
                    }
                }
            }
            fail & active
        }
    };
}

arith_lanes!(arith_lanes_i, i64, arith_step_i);
arith_lanes!(arith_lanes_f, f64, arith_step_f);

impl<L: Lanes> ArithBlock<i64> for Vector<L> {
    const VECTOR: bool = true;

    #[inline(always)]
    unsafe fn block<const OP: u8, const AC: bool, const BC: bool>(
        a: *const i64,
        b: *const i64,
        out: *mut i64,
        active: u64,
        lanes: usize,
    ) -> u64 {
        // SAFETY: the contract of the trait.
        unsafe { arith_lanes_i::<L, OP, AC, BC>(a, b, out, active, lanes) }
    }
}

impl<L: Lanes> ArithBlock<f64> for Vector<L> {
    const VECTOR: bool = true;

    #[inline(always)]
    unsafe fn block<const OP: u8, const AC: bool, const BC: bool>(
        a: *const f64,
        b: *const f64,
        out: *mut f64,
        active: u64,
        lanes: usize,
    ) -> u64 {
        // SAFETY: the contract of the trait.
        unsafe { arith_lanes_f::<L, OP, AC, BC>(a, b, out, active, lanes) }
    }
}

// ---------------------------------------------------------------------------------------------
// Mask to indices and validity AND

/// For every byte value, the positions of its set bits (the tail of a row is never read).
const fn idx_lut() -> [[u16; 8]; 256] {
    let mut t = [[0u16; 8]; 256];
    let mut b = 0usize;
    while b < 256 {
        let mut n = 0usize;
        let mut bit = 0usize;
        while bit < 8 {
            if (b >> bit) & 1 == 1 {
                t[b][n] = bit as u16;
                n += 1;
            }
            bit += 1;
        }
        b += 1;
    }
    t
}

static IDX_LUT: [[u16; 8]; 256] = idx_lut();

/// The set rows below `rows` as ascending `u16` indices, a byte at a time: the byte's positions
/// come from a table and one vector add moves them to the byte's rows. A store writes 8 slots,
/// so it runs only while 8 slots remain in the output; the last rows go one by one.
///
/// # Safety
/// `words` must hold `rows.div_ceil(64)` words and `out` must have room for `rows` indices.
#[inline(always)]
pub(crate) unsafe fn mask_to_idx_vec<L: Lanes>(words: *const u64, rows: u32, out: *mut u16) -> u32 {
    let rows = rows as usize;
    let mut n = 0usize;
    // SAFETY: word `w` exists; `n + popcount <= rows` bounds every write.
    unsafe {
        for w in 0..rows.div_ceil(64) {
            let word = *words.add(w) & range_mask(rows, w);
            if word == 0 {
                continue;
            }
            for byte_no in 0..8usize {
                let byte = ((word >> (8 * byte_no)) & 0xFF) as usize;
                if byte == 0 {
                    continue;
                }
                let base = w * 64 + 8 * byte_no;
                if n + 8 <= rows {
                    L::idx_store(out.add(n), IDX_LUT[byte].as_ptr(), base as u16);
                } else {
                    for (i, &pos) in IDX_LUT[byte][..byte.count_ones() as usize]
                        .iter()
                        .enumerate()
                    {
                        *out.add(n + i) = base as u16 + pos;
                    }
                }
                n += byte.count_ones() as usize;
            }
        }
    }
    n as u32
}

/// `out[w] = word_at(a, w) & word_at(b, w)`: two windows that start on a byte boundary are ANDed
/// 128 rows at a time straight from their bytes; every other word goes through `word_at`.
///
/// # Safety
/// Both windows must satisfy [`sagax_core::vector::word_at`]'s contract and `out` must hold
/// `words` words.
#[inline(always)]
pub(crate) unsafe fn validity_and_vec<L: Lanes>(
    a: BitsRef,
    b: BitsRef,
    words: u32,
    out: *mut u64,
) -> u32 {
    let words = words as usize;
    let mut w = 0usize;
    // SAFETY: a pair of words `w, w + 1` below `len / 64` lies inside both windows, whose
    // readable bytes start at `ptr + bit_offset / 8` and cover `bit_offset % 8 + len` bits.
    unsafe {
        if !a.ptr.is_null()
            && !b.ptr.is_null()
            && a.bit_offset.is_multiple_of(8)
            && b.bit_offset.is_multiple_of(8)
        {
            let full_words = (a.len.min(b.len) / 64) as usize;
            let pa = a.ptr.add((a.bit_offset / 8) as usize);
            let pb = b.ptr.add((b.bit_offset / 8) as usize);
            while w + 2 <= full_words.min(words) {
                L::and128(pa.add(w * 8), pb.add(w * 8), out.add(w).cast());
                w += 2;
            }
        }
        for i in w..words {
            *out.add(i) = sagax_core::vector::word_at(a, i) & sagax_core::vector::word_at(b, i);
        }
        (0..words).map(|i| (*out.add(i)).count_ones()).sum()
    }
}

// ---------------------------------------------------------------------------------------------
// The entries of one tier

/// Build the module `$m` of one tier: the C-ABI entries of every primitive, compiled with the
/// target features `$feat`, over the [`Lanes`] implementation `$lane` of the parent module, and
/// `$m::table()` collecting them. A table built here must be reached only on a CPU that has
/// `$feat` (the tier's detection in `SimdTable::detect` and `SimdTable::for_tier`).
macro_rules! tier_prims {
    ($m:ident, $feat:literal, $lane:ident) => {
        pub(crate) mod $m {
            use sagax_core::vector::BitsRef;
            use $crate::lanes::{Vector, mask_to_idx_vec, validity_and_vec};
            use $crate::prim::{ArithArgs, CmpArgs, PrimTable, arith_run, by_op, cmp_run};

            type K = Vector<super::$lane>;

            #[target_feature(enable = $feat)]
            unsafe fn cmp_i64_op<const OP: u8>(a: &CmpArgs<i64>) -> u32 {
                // SAFETY: the entry's caller guarantees the arguments; the CPU has `$feat`.
                unsafe { cmp_run::<i64, K, OP>(a) }
            }

            #[target_feature(enable = $feat)]
            unsafe fn cmp_f64_op<const OP: u8>(a: &CmpArgs<f64>) -> u32 {
                // SAFETY: as `cmp_i64_op`.
                unsafe { cmp_run::<f64, K, OP>(a) }
            }

            #[target_feature(enable = $feat)]
            unsafe fn arith_i64_op<const OP: u8>(a: &ArithArgs<i64>) -> u32 {
                // SAFETY: as `cmp_i64_op`.
                unsafe { arith_run::<i64, K, OP>(a) }
            }

            #[target_feature(enable = $feat)]
            unsafe fn arith_f64_op<const OP: u8>(a: &ArithArgs<f64>) -> u32 {
                // SAFETY: as `cmp_i64_op`.
                unsafe { arith_run::<f64, K, OP>(a) }
            }

            unsafe extern "C" fn cmp_i64(args: *const CmpArgs<i64>) -> u32 {
                // SAFETY: the caller guarantees `args` and what it points at.
                unsafe {
                    let a = &*args;
                    by_op!(a.op, cmp_i64_op, a)
                }
            }

            unsafe extern "C" fn cmp_f64(args: *const CmpArgs<f64>) -> u32 {
                // SAFETY: the caller guarantees `args` and what it points at.
                unsafe {
                    let a = &*args;
                    by_op!(a.op, cmp_f64_op, a)
                }
            }

            unsafe extern "C" fn arith_i64(args: *const ArithArgs<i64>) -> u32 {
                // SAFETY: the caller guarantees `args` and what it points at.
                unsafe {
                    let a = &*args;
                    by_op!(a.op, arith_i64_op, a)
                }
            }

            unsafe extern "C" fn arith_f64(args: *const ArithArgs<f64>) -> u32 {
                // SAFETY: the caller guarantees `args` and what it points at.
                unsafe {
                    let a = &*args;
                    by_op!(a.op, arith_f64_op, a)
                }
            }

            #[target_feature(enable = $feat)]
            unsafe fn mask_to_idx_t(words: *const u64, rows: u32, out: *mut u16) -> u32 {
                // SAFETY: as `cmp_i64_op`.
                unsafe { mask_to_idx_vec::<super::$lane>(words, rows, out) }
            }

            unsafe extern "C" fn mask_to_idx(words: *const u64, rows: u32, out: *mut u16) -> u32 {
                // SAFETY: the caller guarantees the buffers; the CPU has `$feat`.
                unsafe { mask_to_idx_t(words, rows, out) }
            }

            #[target_feature(enable = $feat)]
            unsafe fn validity_and_t(a: BitsRef, b: BitsRef, words: u32, out: *mut u64) -> u32 {
                // SAFETY: as `cmp_i64_op`.
                unsafe { validity_and_vec::<super::$lane>(a, b, words, out) }
            }

            unsafe extern "C" fn validity_and(
                a: BitsRef,
                b: BitsRef,
                words: u32,
                out: *mut u64,
            ) -> u32 {
                // SAFETY: the caller guarantees the windows and `out`; the CPU has `$feat`.
                unsafe { validity_and_t(a, b, words, out) }
            }

            /// The tier's vector entries.
            pub(crate) fn table() -> PrimTable {
                PrimTable {
                    cmp_i64,
                    cmp_f64,
                    arith_i64,
                    arith_f64,
                    mask_to_idx,
                    validity_and,
                }
            }
        }
    };
}
pub(crate) use tier_prims;
