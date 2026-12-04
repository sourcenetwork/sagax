//! x86_64 SSE2 128-bit SIMD primitive implementations.
//!
//! Every entry function here is reachable only through the table built by [`sse2_table`], and
//! `SimdTable::detect` and `SimdTable::for_tier` build that table only after
//! `is_x86_feature_detected!` confirms the SSE2 features, so the `#[target_feature]` kernels
//! never run on a CPU without them.

use core::arch::x86_64::*;

use sagax_core::{Result, SagaxError, SimdTier};

use crate::{CmpKind, SimdTable, scalar};

/// Construct the SSE2 primitive table with all primitives vectorized.
pub(crate) fn sse2_table() -> SimdTable {
    SimdTable {
        tier: SimdTier::Sse2,
        add_i64: add_i64_entry,
        sub_i64: sub_i64_entry,
        mul_i64: mul_i64_entry,
        checked_add_i64: checked_add_i64_entry,
        checked_sub_i64: checked_sub_i64_entry,
        checked_mul_i64: scalar::checked_mul_i64,
        add_f64: add_f64_entry,
        sub_f64: sub_f64_entry,
        mul_f64: mul_f64_entry,
        filter_i64_param: scalar::filter_i64_param,
        filter_f64_param: filter_f64_param_entry,
        filter_i64_param_bitmap: filter_i64_param_bitmap_entry,
        filter_f64_param_bitmap: filter_f64_param_bitmap_entry,
        filter_i64_col: scalar::filter_i64_col,
        filter_f64_col: filter_f64_col_entry,
        filter_i64_selected: scalar::filter_i64_selected,
        filter_f64_selected: scalar::filter_f64_selected,
        bitmap_and: bitmap_and_entry,
        bitmap_or: bitmap_or_entry,
        dot_f32: dot_f32_entry,
        euclidean_f32: euclidean_f32_entry,
        cosine_f32: cosine_f32_entry,
        hash_i64: hash_i64_entry,
        hash_f64: hash_f64_entry,
        hash_ts: hash_ts_entry,
        hash_bool: hash_bool_entry,
        hash_view: hash_view_entry,
        agg: crate::agg::SCALAR,
        prims: crate::gate::pick(SimdTier::Sse2, prims::table()),
    }
}

fn add_i64_entry(a: &[i64], b: &[i64], out: &mut [i64]) {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { add_i64_sse2(a, b, out) }
}
fn sub_i64_entry(a: &[i64], b: &[i64], out: &mut [i64]) {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { sub_i64_sse2(a, b, out) }
}
fn mul_i64_entry(a: &[i64], b: &[i64], out: &mut [i64]) {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { mul_i64_sse2(a, b, out) }
}
fn checked_add_i64_entry(a: &[i64], b: &[i64], out: &mut [i64]) -> Result<()> {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { checked_add_i64_sse2(a, b, out) }
}
fn checked_sub_i64_entry(a: &[i64], b: &[i64], out: &mut [i64]) -> Result<()> {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { checked_sub_i64_sse2(a, b, out) }
}
fn add_f64_entry(a: &[f64], b: &[f64], out: &mut [f64]) {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { add_f64_sse2(a, b, out) }
}
fn sub_f64_entry(a: &[f64], b: &[f64], out: &mut [f64]) {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { sub_f64_sse2(a, b, out) }
}
fn mul_f64_entry(a: &[f64], b: &[f64], out: &mut [f64]) {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { mul_f64_sse2(a, b, out) }
}
fn filter_f64_param_entry(vals: &[f64], op: CmpKind, param: f64, out_idx: &mut Vec<u16>) {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { dispatch_cmp!(op, filter_f64_param_sse2(vals, param, out_idx)) }
}
fn filter_i64_param_bitmap_entry(vals: &[i64], op: CmpKind, param: i64, out_words: &mut [u64]) {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { dispatch_cmp!(op, filter_i64_param_bitmap_sse2(vals, param, out_words)) }
}
fn filter_f64_param_bitmap_entry(vals: &[f64], op: CmpKind, param: f64, out_words: &mut [u64]) {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { dispatch_cmp!(op, filter_f64_param_bitmap_sse2(vals, param, out_words)) }
}
fn filter_f64_col_entry(a: &[f64], op: CmpKind, b: &[f64], out_idx: &mut Vec<u16>) {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { dispatch_cmp!(op, filter_f64_col_sse2(a, b, out_idx)) }
}
fn bitmap_and_entry(dst: &mut [u64], src: &[u64]) {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { bitmap_and_sse2(dst, src) }
}
fn bitmap_or_entry(dst: &mut [u64], src: &[u64]) {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { bitmap_or_sse2(dst, src) }
}
fn dot_f32_entry(a: &[f32], b: &[f32]) -> f64 {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { dot_f32_sse2(a, b) }
}
fn euclidean_f32_entry(a: &[f32], b: &[f32]) -> f64 {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { euclidean_f32_sse2(a, b) }
}
fn cosine_f32_entry(a: &[f32], b: &[f32]) -> f64 {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { cosine_f32_sse2(a, b) }
}

#[target_feature(enable = "sse2")]
unsafe fn add_i64_sse2(a: &[i64], b: &[i64], out: &mut [i64]) {
    let n = a.len().min(b.len()).min(out.len());
    let mut i = 0;
    while i + 2 <= n {
        unsafe {
            let va = _mm_loadu_si128(a.as_ptr().add(i).cast::<__m128i>());
            let vb = _mm_loadu_si128(b.as_ptr().add(i).cast::<__m128i>());
            _mm_storeu_si128(
                out.as_mut_ptr().add(i).cast::<__m128i>(),
                _mm_add_epi64(va, vb),
            );
        }
        i += 2;
    }
    scalar::add_i64(&a[i..n], &b[i..n], &mut out[i..n]);
}

#[target_feature(enable = "sse2")]
unsafe fn sub_i64_sse2(a: &[i64], b: &[i64], out: &mut [i64]) {
    let n = a.len().min(b.len()).min(out.len());
    let mut i = 0;
    while i + 2 <= n {
        unsafe {
            let va = _mm_loadu_si128(a.as_ptr().add(i).cast::<__m128i>());
            let vb = _mm_loadu_si128(b.as_ptr().add(i).cast::<__m128i>());
            _mm_storeu_si128(
                out.as_mut_ptr().add(i).cast::<__m128i>(),
                _mm_sub_epi64(va, vb),
            );
        }
        i += 2;
    }
    scalar::sub_i64(&a[i..n], &b[i..n], &mut out[i..n]);
}

#[target_feature(enable = "sse2")]
unsafe fn mul_i64_sse2(a: &[i64], b: &[i64], out: &mut [i64]) {
    let n = a.len().min(b.len()).min(out.len());
    let mut i = 0;
    while i + 2 <= n {
        unsafe {
            let va = _mm_loadu_si128(a.as_ptr().add(i).cast::<__m128i>());
            let vb = _mm_loadu_si128(b.as_ptr().add(i).cast::<__m128i>());
            let a_hi = _mm_srli_epi64::<32>(va);
            let b_hi = _mm_srli_epi64::<32>(vb);
            let lo = _mm_mul_epu32(va, vb);
            let h1 = _mm_mul_epu32(a_hi, vb);
            let h2 = _mm_mul_epu32(va, b_hi);
            let hi = _mm_slli_epi64::<32>(_mm_add_epi64(h1, h2));
            _mm_storeu_si128(
                out.as_mut_ptr().add(i).cast::<__m128i>(),
                _mm_add_epi64(lo, hi),
            );
        }
        i += 2;
    }
    scalar::mul_i64(&a[i..n], &b[i..n], &mut out[i..n]);
}

#[target_feature(enable = "sse2")]
unsafe fn checked_add_i64_sse2(a: &[i64], b: &[i64], out: &mut [i64]) -> Result<()> {
    let n = a.len().min(b.len()).min(out.len());
    let mut i = 0;
    while i + 2 <= n {
        let ovf = unsafe {
            let va = _mm_loadu_si128(a.as_ptr().add(i).cast::<__m128i>());
            let vb = _mm_loadu_si128(b.as_ptr().add(i).cast::<__m128i>());
            let sum = _mm_add_epi64(va, vb);
            _mm_storeu_si128(out.as_mut_ptr().add(i).cast::<__m128i>(), sum);
            let sign_ovf = _mm_and_si128(_mm_xor_si128(va, sum), _mm_xor_si128(vb, sum));
            _mm_movemask_pd(_mm_castsi128_pd(sign_ovf))
        };
        if ovf != 0 {
            return Err(SagaxError::Execution("integer add overflow".to_owned()));
        }
        i += 2;
    }
    scalar::checked_add_i64(&a[i..n], &b[i..n], &mut out[i..n])
}

#[target_feature(enable = "sse2")]
unsafe fn checked_sub_i64_sse2(a: &[i64], b: &[i64], out: &mut [i64]) -> Result<()> {
    let n = a.len().min(b.len()).min(out.len());
    let mut i = 0;
    while i + 2 <= n {
        let ovf = unsafe {
            let va = _mm_loadu_si128(a.as_ptr().add(i).cast::<__m128i>());
            let vb = _mm_loadu_si128(b.as_ptr().add(i).cast::<__m128i>());
            let diff = _mm_sub_epi64(va, vb);
            _mm_storeu_si128(out.as_mut_ptr().add(i).cast::<__m128i>(), diff);
            let sign_ovf = _mm_and_si128(_mm_xor_si128(va, vb), _mm_xor_si128(va, diff));
            _mm_movemask_pd(_mm_castsi128_pd(sign_ovf))
        };
        if ovf != 0 {
            return Err(SagaxError::Execution("integer sub overflow".to_owned()));
        }
        i += 2;
    }
    scalar::checked_sub_i64(&a[i..n], &b[i..n], &mut out[i..n])
}

#[target_feature(enable = "sse2")]
unsafe fn add_f64_sse2(a: &[f64], b: &[f64], out: &mut [f64]) {
    let n = a.len().min(b.len()).min(out.len());
    let mut i = 0;
    while i + 2 <= n {
        unsafe {
            let va = _mm_loadu_pd(a.as_ptr().add(i));
            let vb = _mm_loadu_pd(b.as_ptr().add(i));
            _mm_storeu_pd(out.as_mut_ptr().add(i), _mm_add_pd(va, vb));
        }
        i += 2;
    }
    scalar::add_f64(&a[i..n], &b[i..n], &mut out[i..n]);
}

#[target_feature(enable = "sse2")]
unsafe fn sub_f64_sse2(a: &[f64], b: &[f64], out: &mut [f64]) {
    let n = a.len().min(b.len()).min(out.len());
    let mut i = 0;
    while i + 2 <= n {
        unsafe {
            let va = _mm_loadu_pd(a.as_ptr().add(i));
            let vb = _mm_loadu_pd(b.as_ptr().add(i));
            _mm_storeu_pd(out.as_mut_ptr().add(i), _mm_sub_pd(va, vb));
        }
        i += 2;
    }
    scalar::sub_f64(&a[i..n], &b[i..n], &mut out[i..n]);
}

#[target_feature(enable = "sse2")]
unsafe fn mul_f64_sse2(a: &[f64], b: &[f64], out: &mut [f64]) {
    let n = a.len().min(b.len()).min(out.len());
    let mut i = 0;
    while i + 2 <= n {
        unsafe {
            let va = _mm_loadu_pd(a.as_ptr().add(i));
            let vb = _mm_loadu_pd(b.as_ptr().add(i));
            _mm_storeu_pd(out.as_mut_ptr().add(i), _mm_mul_pd(va, vb));
        }
        i += 2;
    }
    scalar::mul_f64(&a[i..n], &b[i..n], &mut out[i..n]);
}

#[target_feature(enable = "sse2")]
#[inline]
unsafe fn cmp_mask2_i64_sse2(v: __m128i, p: __m128i, op: CmpKind) -> u32 {
    if matches!(op, CmpKind::Eq | CmpKind::Ne) {
        let eq32 = _mm_cmpeq_epi32(v, p);
        let eq64 = _mm_and_si128(eq32, _mm_shuffle_epi32::<0xB1>(eq32));
        let mut mask = _mm_movemask_pd(_mm_castsi128_pd(eq64)) as u32;
        if op == CmpKind::Ne {
            mask ^= 0b11;
        }
        return mask;
    }
    // 64-bit signed compare in pure SSE2 using high-dword signed compare + unsigned low-dword compare.
    let (lhs, rhs, invert) = match op {
        CmpKind::Gt => (v, p, false),
        CmpKind::Le => (v, p, true),
        CmpKind::Lt => (p, v, false),
        CmpKind::Ge => (p, v, true),
        CmpKind::Eq | CmpKind::Ne => unreachable!(),
    };
    let lo_flip = _mm_set_epi32(0, i32::MIN, 0, i32::MIN);
    let gt_raw = _mm_cmpgt_epi32(_mm_xor_si128(lhs, lo_flip), _mm_xor_si128(rhs, lo_flip));
    let eq_hi = _mm_cmpeq_epi32(lhs, rhs);
    let gt_hi = _mm_shuffle_epi32::<0xF5>(gt_raw);
    let eq_hi_b = _mm_shuffle_epi32::<0xF5>(eq_hi);
    let gt_lo_b = _mm_shuffle_epi32::<0xA0>(gt_raw);
    let res = _mm_or_si128(gt_hi, _mm_and_si128(eq_hi_b, gt_lo_b));
    let mut mask = _mm_movemask_pd(_mm_castsi128_pd(res)) as u32;
    if invert {
        mask ^= 0b11;
    }
    mask
}

#[target_feature(enable = "sse2")]
unsafe fn filter_i64_param_bitmap_sse2<const OP: u8>(
    vals: &[i64],
    param: i64,
    out_words: &mut [u64],
) {
    let op = const { CmpKind::from_u8(OP) };
    for w in out_words.iter_mut() {
        *w = 0;
    }
    let n = vals.len();
    let vp = _mm_set1_epi64x(param);
    let mut i = 0usize;
    while i + 2 <= n && (i / 64) < out_words.len() {
        let mask = unsafe {
            let v = _mm_loadu_si128(vals.as_ptr().add(i).cast::<__m128i>());
            cmp_mask2_i64_sse2(v, vp, op) as u64
        };
        out_words[i / 64] |= mask << (i % 64);
        i += 2;
    }
    if i < vals.len() {
        scalar::or_i64_param_bits(vals, i, op, param, out_words);
    }
}

#[target_feature(enable = "sse2")]
#[inline]
unsafe fn cmp_mask2_f64_sse2(va: __m128d, vb: __m128d, op: CmpKind) -> (u32, u32) {
    let unord = _mm_movemask_pd(_mm_cmpunord_pd(va, vb)) as u32;
    let cmp = match op {
        CmpKind::Eq => _mm_cmpeq_pd(va, vb),
        CmpKind::Ne => _mm_cmpneq_pd(va, vb),
        CmpKind::Lt => _mm_cmplt_pd(va, vb),
        CmpKind::Le => _mm_cmple_pd(va, vb),
        CmpKind::Gt => _mm_cmpgt_pd(va, vb),
        CmpKind::Ge => _mm_cmpge_pd(va, vb),
    };
    (_mm_movemask_pd(cmp) as u32, unord)
}

#[target_feature(enable = "sse2")]
unsafe fn filter_f64_param_sse2<const OP: u8>(vals: &[f64], param: f64, out_idx: &mut Vec<u16>) {
    let op = const { CmpKind::from_u8(OP) };
    if param.is_nan() {
        scalar::filter_f64_param(vals, op, param, out_idx);
        return;
    }
    out_idx.clear();
    let n = vals.len().min(u16::MAX as usize);
    let vp = _mm_set1_pd(param);
    let mut i = 0usize;
    while i + 2 <= n {
        let (mut mask, unord) = unsafe {
            let va = _mm_loadu_pd(vals.as_ptr().add(i));
            cmp_mask2_f64_sse2(va, vp, op)
        };
        if unord != 0 {
            mask = scalar::fix_f64_lanes(mask, unord, |l| vals[i + l], |_| param, op);
        }
        while mask != 0 {
            let lane = mask.trailing_zeros() as usize;
            out_idx.push((i + lane) as u16);
            mask &= mask - 1;
        }
        i += 2;
    }
    if i < n {
        scalar::append_f64_param(&vals[..n], i, op, param, out_idx);
    }
}

#[target_feature(enable = "sse2")]
unsafe fn filter_f64_param_bitmap_sse2<const OP: u8>(
    vals: &[f64],
    param: f64,
    out_words: &mut [u64],
) {
    let op = const { CmpKind::from_u8(OP) };
    if param.is_nan() {
        scalar::filter_f64_param_bitmap(vals, op, param, out_words);
        return;
    }
    for w in out_words.iter_mut() {
        *w = 0;
    }
    let n = vals.len();
    let vp = _mm_set1_pd(param);
    let mut i = 0usize;
    while i + 2 <= n && (i / 64) < out_words.len() {
        let (mut mask, unord) = unsafe {
            let va = _mm_loadu_pd(vals.as_ptr().add(i));
            cmp_mask2_f64_sse2(va, vp, op)
        };
        if unord != 0 {
            mask = scalar::fix_f64_lanes(mask, unord, |l| vals[i + l], |_| param, op);
        }
        out_words[i / 64] |= u64::from(mask) << (i % 64);
        i += 2;
    }
    if i < vals.len() {
        scalar::or_f64_param_bits(vals, i, op, param, out_words);
    }
}

#[target_feature(enable = "sse2")]
unsafe fn filter_f64_col_sse2<const OP: u8>(a: &[f64], b: &[f64], out_idx: &mut Vec<u16>) {
    let op = const { CmpKind::from_u8(OP) };
    out_idx.clear();
    let n = a.len().min(b.len()).min(u16::MAX as usize);
    let mut i = 0usize;
    while i + 2 <= n {
        let (mut mask, unord) = unsafe {
            let va = _mm_loadu_pd(a.as_ptr().add(i));
            let vb = _mm_loadu_pd(b.as_ptr().add(i));
            cmp_mask2_f64_sse2(va, vb, op)
        };
        if unord != 0 {
            mask = scalar::fix_f64_lanes(mask, unord, |l| a[i + l], |l| b[i + l], op);
        }
        while mask != 0 {
            let lane = mask.trailing_zeros() as usize;
            out_idx.push((i + lane) as u16);
            mask &= mask - 1;
        }
        i += 2;
    }
    if i < n {
        scalar::append_f64_col(&a[..n], &b[..n], i, op, out_idx);
    }
}

#[target_feature(enable = "sse2")]
unsafe fn bitmap_and_sse2(dst: &mut [u64], src: &[u64]) {
    let n = dst.len().min(src.len());
    let mut i = 0;
    while i + 2 <= n {
        unsafe {
            let a = _mm_loadu_si128(dst.as_ptr().add(i).cast::<__m128i>());
            let b = _mm_loadu_si128(src.as_ptr().add(i).cast::<__m128i>());
            _mm_storeu_si128(
                dst.as_mut_ptr().add(i).cast::<__m128i>(),
                _mm_and_si128(a, b),
            );
        }
        i += 2;
    }
    scalar::bitmap_and(&mut dst[i..n], &src[i..n]);
}

#[target_feature(enable = "sse2")]
unsafe fn bitmap_or_sse2(dst: &mut [u64], src: &[u64]) {
    let n = dst.len().min(src.len());
    let mut i = 0;
    while i + 2 <= n {
        unsafe {
            let a = _mm_loadu_si128(dst.as_ptr().add(i).cast::<__m128i>());
            let b = _mm_loadu_si128(src.as_ptr().add(i).cast::<__m128i>());
            _mm_storeu_si128(
                dst.as_mut_ptr().add(i).cast::<__m128i>(),
                _mm_or_si128(a, b),
            );
        }
        i += 2;
    }
    scalar::bitmap_or(&mut dst[i..n], &src[i..n]);
}

#[target_feature(enable = "sse2")]
unsafe fn dot_f32_sse2(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let mut i = 0;
    let mut acc = _mm_setzero_pd();
    while i + 4 <= n {
        unsafe {
            let va = _mm_loadu_ps(a.as_ptr().add(i));
            let vb = _mm_loadu_ps(b.as_ptr().add(i));
            // Widen to f64 BEFORE multiplying so large inputs match AVX2/AVX512/scalar overflow & precision.
            let a_lo = _mm_cvtps_pd(va);
            let b_lo = _mm_cvtps_pd(vb);
            let a_hi = _mm_cvtps_pd(_mm_movehl_ps(va, va));
            let b_hi = _mm_cvtps_pd(_mm_movehl_ps(vb, vb));
            acc = _mm_add_pd(acc, _mm_mul_pd(a_lo, b_lo));
            acc = _mm_add_pd(acc, _mm_mul_pd(a_hi, b_hi));
        }
        i += 4;
    }
    let mut tmp = [0.0f64; 2];
    unsafe { _mm_storeu_pd(tmp.as_mut_ptr(), acc) };
    tmp[0] + tmp[1] + scalar::dot_f32(&a[i..n], &b[i..n])
}

#[target_feature(enable = "sse2")]
unsafe fn euclidean_f32_sse2(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let mut i = 0;
    let mut acc = _mm_setzero_pd();
    while i + 4 <= n {
        unsafe {
            let va = _mm_loadu_ps(a.as_ptr().add(i));
            let vb = _mm_loadu_ps(b.as_ptr().add(i));
            let d_lo = _mm_sub_pd(_mm_cvtps_pd(va), _mm_cvtps_pd(vb));
            let d_hi = _mm_sub_pd(
                _mm_cvtps_pd(_mm_movehl_ps(va, va)),
                _mm_cvtps_pd(_mm_movehl_ps(vb, vb)),
            );
            acc = _mm_add_pd(acc, _mm_mul_pd(d_lo, d_lo));
            acc = _mm_add_pd(acc, _mm_mul_pd(d_hi, d_hi));
        }
        i += 4;
    }
    let mut tmp = [0.0f64; 2];
    unsafe { _mm_storeu_pd(tmp.as_mut_ptr(), acc) };
    let mut total = tmp[0] + tmp[1];
    for (&x, &y) in a[i..n].iter().zip(b[i..n].iter()) {
        let d = f64::from(x) - f64::from(y);
        total += d * d;
    }
    total.sqrt()
}

#[target_feature(enable = "sse2")]
unsafe fn cosine_f32_sse2(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let mut i = 0;
    let mut dot = _mm_setzero_pd();
    let mut na = _mm_setzero_pd();
    let mut nb = _mm_setzero_pd();
    while i + 2 <= n {
        unsafe {
            let va = _mm_cvtps_pd(_mm_loadu_ps(a.as_ptr().add(i)));
            let vb = _mm_cvtps_pd(_mm_loadu_ps(b.as_ptr().add(i)));
            dot = _mm_add_pd(dot, _mm_mul_pd(va, vb));
            na = _mm_add_pd(na, _mm_mul_pd(va, va));
            nb = _mm_add_pd(nb, _mm_mul_pd(vb, vb));
        }
        i += 2;
    }
    let mut tdot = [0.0f64; 2];
    let mut tna = [0.0f64; 2];
    let mut tnb = [0.0f64; 2];
    unsafe {
        _mm_storeu_pd(tdot.as_mut_ptr(), dot);
        _mm_storeu_pd(tna.as_mut_ptr(), na);
        _mm_storeu_pd(tnb.as_mut_ptr(), nb);
    }
    let mut s_dot = tdot[0] + tdot[1];
    let mut s_na = tna[0] + tna[1];
    let mut s_nb = tnb[0] + tnb[1];
    for (&x, &y) in a[i..n].iter().zip(b[i..n].iter()) {
        let fx = f64::from(x);
        let fy = f64::from(y);
        s_dot += fx * fy;
        s_na += fx * fx;
        s_nb += fy * fy;
    }
    let denom = s_na.sqrt() * s_nb.sqrt();
    if denom == 0.0 {
        1.0
    } else {
        1.0 - (s_dot / denom)
    }
}

crate::hash_drive::hash_entries!(
    mum_xor_sse2,
    hash_i64_entry,
    hash_f64_entry,
    hash_ts_entry,
    hash_bool_entry,
    hash_view_entry
);

/// `a[i] = mum_xor(a[i], b[i])`: the 64x64 to 128 bit product of each pair folded to 64 bits,
/// from 32x32 to 64 bit partial products (`lo` is the low and `hi` the high word of the product).
#[target_feature(enable = "sse2")]
unsafe fn mum_xor_sse2(a: &mut [u64], b: &[u64]) {
    let n = a.len().min(b.len());
    let mut i = 0;
    while i + 2 <= n {
        unsafe {
            let va = _mm_loadu_si128(a.as_ptr().add(i).cast::<__m128i>());
            let vb = _mm_loadu_si128(b.as_ptr().add(i).cast::<__m128i>());
            let mask = _mm_set1_epi64x(0xffff_ffff);
            let a_hi = _mm_srli_epi64::<32>(va);
            let b_hi = _mm_srli_epi64::<32>(vb);
            let p00 = _mm_mul_epu32(va, vb);
            let p01 = _mm_mul_epu32(va, b_hi);
            let p10 = _mm_mul_epu32(a_hi, vb);
            let p11 = _mm_mul_epu32(a_hi, b_hi);
            let mid = _mm_add_epi64(
                _mm_add_epi64(_mm_srli_epi64::<32>(p00), _mm_and_si128(p01, mask)),
                _mm_and_si128(p10, mask),
            );
            let lo = _mm_add_epi64(p00, _mm_slli_epi64::<32>(_mm_add_epi64(p01, p10)));
            let hi = _mm_add_epi64(
                _mm_add_epi64(p11, _mm_srli_epi64::<32>(p01)),
                _mm_add_epi64(_mm_srli_epi64::<32>(p10), _mm_srli_epi64::<32>(mid)),
            );
            _mm_storeu_si128(
                a.as_mut_ptr().add(i).cast::<__m128i>(),
                _mm_xor_si128(lo, hi),
            );
        }
        i += 2;
    }
    for (x, &y) in a[i..n].iter_mut().zip(&b[i..n]) {
        *x = sagax_core::hash::mum_xor(*x, y);
    }
}

/// The SSE2 lanes: two `i64` or `f64` per 128-bit register.
///
/// SAFETY of every method: reached only from the `#[target_feature]` entries of `prims`, which
/// run only on a CPU that has SSE2 (the module invariant); pointers are valid per the trait.
struct Sse2L;

/// Lane `k` of the result is all ones where bit `k` of `m` is set.
#[inline(always)]
#[allow(unused_unsafe)]
unsafe fn lane_mask(m: u32) -> __m128i {
    // SAFETY: SSE2 is on x86_64.
    unsafe { _mm_set_epi64x(-(((m >> 1) & 1) as i64), -((m & 1) as i64)) }
}

// SSE2 is part of the x86_64 baseline, so most of its intrinsics are safe to call here.
#[allow(unused_unsafe)]
impl crate::lanes::Lanes for Sse2L {
    const N: usize = 2;
    type I = __m128i;
    type F = __m128d;

    #[inline(always)]
    unsafe fn load_i(p: *const i64) -> __m128i {
        unsafe { _mm_loadu_si128(p.cast()) }
    }
    #[inline(always)]
    unsafe fn store_i(p: *mut i64, v: __m128i) {
        unsafe { _mm_storeu_si128(p.cast(), v) }
    }
    #[inline(always)]
    unsafe fn load_f(p: *const f64) -> __m128d {
        unsafe { _mm_loadu_pd(p) }
    }
    #[inline(always)]
    unsafe fn store_f(p: *mut f64, v: __m128d) {
        unsafe { _mm_storeu_pd(p, v) }
    }
    #[inline(always)]
    unsafe fn splat_i(x: i64) -> __m128i {
        unsafe { _mm_set1_epi64x(x) }
    }
    #[inline(always)]
    unsafe fn splat_f(x: f64) -> __m128d {
        unsafe { _mm_set1_pd(x) }
    }
    #[inline(always)]
    unsafe fn add_i(a: __m128i, b: __m128i) -> __m128i {
        unsafe { _mm_add_epi64(a, b) }
    }
    #[inline(always)]
    unsafe fn sub_i(a: __m128i, b: __m128i) -> __m128i {
        unsafe { _mm_sub_epi64(a, b) }
    }
    #[inline(always)]
    unsafe fn and_i(a: __m128i, b: __m128i) -> __m128i {
        unsafe { _mm_and_si128(a, b) }
    }
    #[inline(always)]
    unsafe fn xor_i(a: __m128i, b: __m128i) -> __m128i {
        unsafe { _mm_xor_si128(a, b) }
    }
    #[inline(always)]
    unsafe fn srl_i<const K: i32>(a: __m128i) -> __m128i {
        unsafe { _mm_srli_epi64::<K>(a) }
    }
    // There is no 64-bit compare before SSE4.1 and SSE4.2: equality is both 32-bit halves equal,
    // and `a > b` is the sign of `b - a` corrected for the overflow of the subtraction.
    #[inline(always)]
    unsafe fn gt_i(a: __m128i, b: __m128i) -> u32 {
        unsafe {
            let d = _mm_sub_epi64(b, a);
            let r = _mm_xor_si128(d, _mm_and_si128(_mm_xor_si128(a, b), _mm_xor_si128(d, b)));
            _mm_movemask_pd(_mm_castsi128_pd(r)) as u32
        }
    }
    #[inline(always)]
    unsafe fn eq_i(a: __m128i, b: __m128i) -> u32 {
        unsafe {
            let e = _mm_cmpeq_epi32(a, b);
            let both = _mm_and_si128(e, _mm_shuffle_epi32::<0xB1>(e));
            _mm_movemask_pd(_mm_castsi128_pd(both)) as u32
        }
    }
    #[inline(always)]
    unsafe fn sign_i(a: __m128i) -> u32 {
        unsafe { _mm_movemask_pd(_mm_castsi128_pd(a)) as u32 }
    }
    #[inline(always)]
    unsafe fn sel_i(m: u32, a: __m128i, b: __m128i) -> __m128i {
        unsafe {
            let mk = lane_mask(m);
            _mm_or_si128(_mm_and_si128(mk, a), _mm_andnot_si128(mk, b))
        }
    }
    #[inline(always)]
    unsafe fn sel_f(m: u32, a: __m128d, b: __m128d) -> __m128d {
        unsafe {
            let mk = _mm_castsi128_pd(lane_mask(m));
            _mm_or_pd(_mm_and_pd(mk, a), _mm_andnot_pd(mk, b))
        }
    }
    #[inline(always)]
    unsafe fn add_f(a: __m128d, b: __m128d) -> __m128d {
        unsafe { _mm_add_pd(a, b) }
    }
    #[inline(always)]
    unsafe fn sub_f(a: __m128d, b: __m128d) -> __m128d {
        unsafe { _mm_sub_pd(a, b) }
    }
    #[inline(always)]
    unsafe fn mul_f(a: __m128d, b: __m128d) -> __m128d {
        unsafe { _mm_mul_pd(a, b) }
    }
    #[inline(always)]
    unsafe fn div_f(a: __m128d, b: __m128d) -> __m128d {
        unsafe { _mm_div_pd(a, b) }
    }
    #[inline(always)]
    unsafe fn eq_f(a: __m128d, b: __m128d) -> u32 {
        unsafe { _mm_movemask_pd(_mm_cmpeq_pd(a, b)) as u32 }
    }
    #[inline(always)]
    unsafe fn lt_f(a: __m128d, b: __m128d) -> u32 {
        unsafe { _mm_movemask_pd(_mm_cmplt_pd(a, b)) as u32 }
    }
    #[inline(always)]
    unsafe fn nan_f(a: __m128d) -> u32 {
        unsafe { _mm_movemask_pd(_mm_cmpunord_pd(a, a)) as u32 }
    }
    #[inline(always)]
    unsafe fn i_as_f(a: __m128i) -> __m128d {
        unsafe { _mm_castsi128_pd(a) }
    }
    #[inline(always)]
    unsafe fn f_as_i(a: __m128d) -> __m128i {
        unsafe { _mm_castpd_si128(a) }
    }
    // `_mm_mul_epu32` multiplies the low halves as unsigned; a negative operand is its low half
    // minus 2^32, so the signed product is that one minus `2^32 * (other low half)` for each
    // negative operand (the operands fit in `i32`, so the high halves are the sign).
    #[inline(always)]
    unsafe fn mul_lo32(a: __m128i, b: __m128i) -> __m128i {
        unsafe {
            let p = _mm_mul_epu32(a, b);
            let an = _mm_shuffle_epi32::<0xF5>(_mm_srai_epi32::<31>(a));
            let bn = _mm_shuffle_epi32::<0xF5>(_mm_srai_epi32::<31>(b));
            let corr = _mm_add_epi64(
                _mm_and_si128(an, _mm_slli_epi64::<32>(b)),
                _mm_and_si128(bn, _mm_slli_epi64::<32>(a)),
            );
            _mm_sub_epi64(p, corr)
        }
    }
    #[inline(always)]
    unsafe fn idx_store(out: *mut u16, lut: *const u16, base: u16) {
        unsafe {
            let v = _mm_add_epi16(_mm_loadu_si128(lut.cast()), _mm_set1_epi16(base as i16));
            _mm_storeu_si128(out.cast(), v);
        }
    }
    #[inline(always)]
    unsafe fn and128(a: *const u8, b: *const u8, out: *mut u8) {
        unsafe {
            let v = _mm_and_si128(_mm_loadu_si128(a.cast()), _mm_loadu_si128(b.cast()));
            _mm_storeu_si128(out.cast(), v);
        }
    }
}

crate::lanes::tier_prims!(prims, "sse2", Sse2L);
