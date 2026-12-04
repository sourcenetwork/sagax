//! x86_64 AVX2 256-bit SIMD primitive implementations.
//!
//! Every entry function here is reachable only through the table built by [`avx2_table`], and
//! `SimdTable::detect` and `SimdTable::for_tier` build that table only after
//! `is_x86_feature_detected!` confirms the AVX2 features, so the `#[target_feature]` kernels
//! never run on a CPU without them.

use core::arch::x86_64::*;

use sagax_core::{Result, SagaxError, SimdTier};

use crate::{CmpKind, SimdTable, scalar};

/// Construct the AVX2 primitive table with all primitives vectorized.
pub(crate) fn avx2_table() -> SimdTable {
    SimdTable {
        tier: SimdTier::Avx2,
        add_i64: add_i64_entry,
        sub_i64: sub_i64_entry,
        mul_i64: mul_i64_entry,
        checked_add_i64: checked_add_i64_entry,
        checked_sub_i64: checked_sub_i64_entry,
        checked_mul_i64: scalar::checked_mul_i64,
        add_f64: add_f64_entry,
        sub_f64: sub_f64_entry,
        mul_f64: mul_f64_entry,
        filter_i64_param: filter_i64_param_entry,
        filter_f64_param: filter_f64_param_entry,
        filter_i64_param_bitmap: filter_i64_param_bitmap_entry,
        filter_f64_param_bitmap: filter_f64_param_bitmap_entry,
        filter_i64_col: filter_i64_col_entry,
        filter_f64_col: filter_f64_col_entry,
        filter_i64_selected: scalar::filter_i64_selected,
        filter_f64_selected: scalar::filter_f64_selected,
        bitmap_and: bitmap_and_entry,
        bitmap_or: bitmap_or_entry,
        sum_i64: sum_i64_entry,
        min_i64: min_i64_entry,
        max_i64: max_i64_entry,
        sum_f64: sum_f64_entry,
        min_f64: min_f64_entry,
        max_f64: max_f64_entry,
        dot_f32: dot_f32_entry,
        euclidean_f32: euclidean_f32_entry,
        cosine_f32: cosine_f32_entry,
        hash_i64: hash_i64_entry,
        hash_f64: hash_f64_entry,
        hash_ts: hash_ts_entry,
        hash_bool: hash_bool_entry,
        hash_view: hash_view_entry,
    }
}

fn add_i64_entry(a: &[i64], b: &[i64], out: &mut [i64]) {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { add_i64_avx2(a, b, out) }
}
fn sub_i64_entry(a: &[i64], b: &[i64], out: &mut [i64]) {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { sub_i64_avx2(a, b, out) }
}
fn mul_i64_entry(a: &[i64], b: &[i64], out: &mut [i64]) {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { mul_i64_avx2(a, b, out) }
}
fn checked_add_i64_entry(a: &[i64], b: &[i64], out: &mut [i64]) -> Result<()> {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { checked_add_i64_avx2(a, b, out) }
}
fn checked_sub_i64_entry(a: &[i64], b: &[i64], out: &mut [i64]) -> Result<()> {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { checked_sub_i64_avx2(a, b, out) }
}
fn add_f64_entry(a: &[f64], b: &[f64], out: &mut [f64]) {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { add_f64_avx2(a, b, out) }
}
fn sub_f64_entry(a: &[f64], b: &[f64], out: &mut [f64]) {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { sub_f64_avx2(a, b, out) }
}
fn mul_f64_entry(a: &[f64], b: &[f64], out: &mut [f64]) {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { mul_f64_avx2(a, b, out) }
}
fn filter_i64_param_entry(vals: &[i64], op: CmpKind, param: i64, out_idx: &mut Vec<u16>) {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { dispatch_cmp!(op, filter_i64_param_avx2(vals, param, out_idx)) }
}
fn filter_f64_param_entry(vals: &[f64], op: CmpKind, param: f64, out_idx: &mut Vec<u16>) {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { dispatch_cmp!(op, filter_f64_param_avx2(vals, param, out_idx)) }
}
fn filter_i64_param_bitmap_entry(vals: &[i64], op: CmpKind, param: i64, out_words: &mut [u64]) {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { dispatch_cmp!(op, filter_i64_param_bitmap_avx2(vals, param, out_words)) }
}
fn filter_f64_param_bitmap_entry(vals: &[f64], op: CmpKind, param: f64, out_words: &mut [u64]) {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { dispatch_cmp!(op, filter_f64_param_bitmap_avx2(vals, param, out_words)) }
}
fn filter_i64_col_entry(a: &[i64], op: CmpKind, b: &[i64], out_idx: &mut Vec<u16>) {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { dispatch_cmp!(op, filter_i64_col_avx2(a, b, out_idx)) }
}
fn filter_f64_col_entry(a: &[f64], op: CmpKind, b: &[f64], out_idx: &mut Vec<u16>) {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { dispatch_cmp!(op, filter_f64_col_avx2(a, b, out_idx)) }
}
fn bitmap_and_entry(dst: &mut [u64], src: &[u64]) {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { bitmap_and_avx2(dst, src) }
}
fn bitmap_or_entry(dst: &mut [u64], src: &[u64]) {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { bitmap_or_avx2(dst, src) }
}
fn sum_i64_entry(vals: &[i64]) -> i64 {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { sum_i64_avx2(vals) }
}
fn min_i64_entry(vals: &[i64]) -> Option<i64> {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { min_i64_avx2(vals) }
}
fn max_i64_entry(vals: &[i64]) -> Option<i64> {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { max_i64_avx2(vals) }
}
fn sum_f64_entry(vals: &[f64]) -> f64 {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { sum_f64_avx2(vals) }
}
fn min_f64_entry(vals: &[f64]) -> Option<f64> {
    scalar::min_f64(vals)
}
fn max_f64_entry(vals: &[f64]) -> Option<f64> {
    scalar::max_f64(vals)
}
fn dot_f32_entry(a: &[f32], b: &[f32]) -> f64 {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { dot_f32_avx2(a, b) }
}
fn euclidean_f32_entry(a: &[f32], b: &[f32]) -> f64 {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { euclidean_f32_avx2(a, b) }
}
fn cosine_f32_entry(a: &[f32], b: &[f32]) -> f64 {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { cosine_f32_avx2(a, b) }
}

#[target_feature(enable = "avx2")]
unsafe fn add_i64_avx2(a: &[i64], b: &[i64], out: &mut [i64]) {
    let n = a.len().min(b.len()).min(out.len());
    let mut i = 0;
    while i + 4 <= n {
        unsafe {
            let va = _mm256_loadu_si256(a.as_ptr().add(i).cast::<__m256i>());
            let vb = _mm256_loadu_si256(b.as_ptr().add(i).cast::<__m256i>());
            _mm256_storeu_si256(
                out.as_mut_ptr().add(i).cast::<__m256i>(),
                _mm256_add_epi64(va, vb),
            );
        }
        i += 4;
    }
    scalar::add_i64(&a[i..n], &b[i..n], &mut out[i..n]);
}

#[target_feature(enable = "avx2")]
unsafe fn sub_i64_avx2(a: &[i64], b: &[i64], out: &mut [i64]) {
    let n = a.len().min(b.len()).min(out.len());
    let mut i = 0;
    while i + 4 <= n {
        unsafe {
            let va = _mm256_loadu_si256(a.as_ptr().add(i).cast::<__m256i>());
            let vb = _mm256_loadu_si256(b.as_ptr().add(i).cast::<__m256i>());
            _mm256_storeu_si256(
                out.as_mut_ptr().add(i).cast::<__m256i>(),
                _mm256_sub_epi64(va, vb),
            );
        }
        i += 4;
    }
    scalar::sub_i64(&a[i..n], &b[i..n], &mut out[i..n]);
}

#[target_feature(enable = "avx2")]
unsafe fn mul_i64_avx2(a: &[i64], b: &[i64], out: &mut [i64]) {
    let n = a.len().min(b.len()).min(out.len());
    let mut i = 0;
    while i + 4 <= n {
        unsafe {
            let va = _mm256_loadu_si256(a.as_ptr().add(i).cast::<__m256i>());
            let vb = _mm256_loadu_si256(b.as_ptr().add(i).cast::<__m256i>());
            let a_hi = _mm256_srli_epi64::<32>(va);
            let b_hi = _mm256_srli_epi64::<32>(vb);
            let lo = _mm256_mul_epu32(va, vb);
            let h1 = _mm256_mul_epu32(a_hi, vb);
            let h2 = _mm256_mul_epu32(va, b_hi);
            let hi = _mm256_slli_epi64::<32>(_mm256_add_epi64(h1, h2));
            _mm256_storeu_si256(
                out.as_mut_ptr().add(i).cast::<__m256i>(),
                _mm256_add_epi64(lo, hi),
            );
        }
        i += 4;
    }
    scalar::mul_i64(&a[i..n], &b[i..n], &mut out[i..n]);
}

#[target_feature(enable = "avx2")]
unsafe fn checked_add_i64_avx2(a: &[i64], b: &[i64], out: &mut [i64]) -> Result<()> {
    let n = a.len().min(b.len()).min(out.len());
    let mut i = 0;
    while i + 4 <= n {
        let ovf = unsafe {
            let va = _mm256_loadu_si256(a.as_ptr().add(i).cast::<__m256i>());
            let vb = _mm256_loadu_si256(b.as_ptr().add(i).cast::<__m256i>());
            let sum = _mm256_add_epi64(va, vb);
            _mm256_storeu_si256(out.as_mut_ptr().add(i).cast::<__m256i>(), sum);
            let sign_ovf = _mm256_and_si256(_mm256_xor_si256(va, sum), _mm256_xor_si256(vb, sum));
            _mm256_movemask_pd(_mm256_castsi256_pd(sign_ovf))
        };
        if ovf != 0 {
            return Err(SagaxError::Execution("integer add overflow".to_owned()));
        }
        i += 4;
    }
    scalar::checked_add_i64(&a[i..n], &b[i..n], &mut out[i..n])
}

#[target_feature(enable = "avx2")]
unsafe fn checked_sub_i64_avx2(a: &[i64], b: &[i64], out: &mut [i64]) -> Result<()> {
    let n = a.len().min(b.len()).min(out.len());
    let mut i = 0;
    while i + 4 <= n {
        let ovf = unsafe {
            let va = _mm256_loadu_si256(a.as_ptr().add(i).cast::<__m256i>());
            let vb = _mm256_loadu_si256(b.as_ptr().add(i).cast::<__m256i>());
            let diff = _mm256_sub_epi64(va, vb);
            _mm256_storeu_si256(out.as_mut_ptr().add(i).cast::<__m256i>(), diff);
            let sign_ovf = _mm256_and_si256(_mm256_xor_si256(va, vb), _mm256_xor_si256(va, diff));
            _mm256_movemask_pd(_mm256_castsi256_pd(sign_ovf))
        };
        if ovf != 0 {
            return Err(SagaxError::Execution("integer sub overflow".to_owned()));
        }
        i += 4;
    }
    scalar::checked_sub_i64(&a[i..n], &b[i..n], &mut out[i..n])
}

#[target_feature(enable = "avx2")]
unsafe fn add_f64_avx2(a: &[f64], b: &[f64], out: &mut [f64]) {
    let n = a.len().min(b.len()).min(out.len());
    let mut i = 0;
    while i + 4 <= n {
        unsafe {
            let va = _mm256_loadu_pd(a.as_ptr().add(i));
            let vb = _mm256_loadu_pd(b.as_ptr().add(i));
            _mm256_storeu_pd(out.as_mut_ptr().add(i), _mm256_add_pd(va, vb));
        }
        i += 4;
    }
    scalar::add_f64(&a[i..n], &b[i..n], &mut out[i..n]);
}

#[target_feature(enable = "avx2")]
unsafe fn sub_f64_avx2(a: &[f64], b: &[f64], out: &mut [f64]) {
    let n = a.len().min(b.len()).min(out.len());
    let mut i = 0;
    while i + 4 <= n {
        unsafe {
            let va = _mm256_loadu_pd(a.as_ptr().add(i));
            let vb = _mm256_loadu_pd(b.as_ptr().add(i));
            _mm256_storeu_pd(out.as_mut_ptr().add(i), _mm256_sub_pd(va, vb));
        }
        i += 4;
    }
    scalar::sub_f64(&a[i..n], &b[i..n], &mut out[i..n]);
}

#[target_feature(enable = "avx2")]
unsafe fn mul_f64_avx2(a: &[f64], b: &[f64], out: &mut [f64]) {
    let n = a.len().min(b.len()).min(out.len());
    let mut i = 0;
    while i + 4 <= n {
        unsafe {
            let va = _mm256_loadu_pd(a.as_ptr().add(i));
            let vb = _mm256_loadu_pd(b.as_ptr().add(i));
            _mm256_storeu_pd(out.as_mut_ptr().add(i), _mm256_mul_pd(va, vb));
        }
        i += 4;
    }
    scalar::mul_f64(&a[i..n], &b[i..n], &mut out[i..n]);
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn cmp_vec4_i64_avx2(v: __m256i, p: __m256i, op: CmpKind) -> __m256i {
    let all_ones = _mm256_set1_epi64x(-1);
    match op {
        CmpKind::Eq => _mm256_cmpeq_epi64(v, p),
        CmpKind::Ne => _mm256_xor_si256(_mm256_cmpeq_epi64(v, p), all_ones),
        CmpKind::Gt => _mm256_cmpgt_epi64(v, p),
        CmpKind::Le => _mm256_xor_si256(_mm256_cmpgt_epi64(v, p), all_ones),
        CmpKind::Lt => _mm256_cmpgt_epi64(p, v),
        CmpKind::Ge => _mm256_xor_si256(_mm256_cmpgt_epi64(p, v), all_ones),
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn cmp_mask4_avx2(v: __m256i, p: __m256i, op: CmpKind) -> u32 {
    _mm256_movemask_pd(_mm256_castsi256_pd(unsafe { cmp_vec4_i64_avx2(v, p, op) })) as u32
}

#[target_feature(enable = "avx2")]
unsafe fn filter_i64_param_avx2<const OP: u8>(vals: &[i64], param: i64, out_idx: &mut Vec<u16>) {
    let op = const { CmpKind::from_u8(OP) };
    out_idx.clear();
    let n = vals.len().min(u16::MAX as usize);
    let vp = _mm256_set1_epi64x(param);
    let mut i = 0usize;
    while i + 4 <= n {
        let mut mask = unsafe {
            let v = _mm256_loadu_si256(vals.as_ptr().add(i).cast::<__m256i>());
            cmp_mask4_avx2(v, vp, op)
        };
        while mask != 0 {
            let lane = mask.trailing_zeros() as usize;
            out_idx.push((i + lane) as u16);
            mask &= mask - 1;
        }
        i += 4;
    }
    if i < n {
        scalar::append_i64_param(&vals[..n], i, op, param, out_idx);
    }
}

#[target_feature(enable = "avx2")]
unsafe fn filter_i64_param_bitmap_avx2<const OP: u8>(
    vals: &[i64],
    param: i64,
    out_words: &mut [u64],
) {
    let op = const { CmpKind::from_u8(OP) };
    for w in out_words.iter_mut() {
        *w = 0;
    }
    let n = vals.len();
    let vp = _mm256_set1_epi64x(param);
    let mut i = 0usize;
    while i + 4 <= n && (i / 64) < out_words.len() {
        let mask = unsafe {
            let v = _mm256_loadu_si256(vals.as_ptr().add(i).cast::<__m256i>());
            cmp_mask4_avx2(v, vp, op) as u64
        };
        out_words[i / 64] |= mask << (i % 64);
        i += 4;
    }
    if i < vals.len() {
        scalar::or_i64_param_bits(vals, i, op, param, out_words);
    }
}

#[target_feature(enable = "avx2")]
unsafe fn filter_i64_col_avx2<const OP: u8>(a: &[i64], b: &[i64], out_idx: &mut Vec<u16>) {
    let op = const { CmpKind::from_u8(OP) };
    out_idx.clear();
    let n = a.len().min(b.len()).min(u16::MAX as usize);
    let mut i = 0usize;
    while i + 4 <= n {
        let mut mask = unsafe {
            let va = _mm256_loadu_si256(a.as_ptr().add(i).cast::<__m256i>());
            let vb = _mm256_loadu_si256(b.as_ptr().add(i).cast::<__m256i>());
            cmp_mask4_avx2(va, vb, op)
        };
        while mask != 0 {
            let lane = mask.trailing_zeros() as usize;
            out_idx.push((i + lane) as u16);
            mask &= mask - 1;
        }
        i += 4;
    }
    if i < n {
        scalar::append_i64_col(&a[..n], &b[..n], i, op, out_idx);
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn cmp_mask4_f64_avx2(va: __m256d, vb: __m256d, op: CmpKind) -> (u32, u32) {
    let unord = _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_UNORD_Q>(va, vb)) as u32;
    let cmp = match op {
        CmpKind::Eq => _mm256_cmp_pd::<_CMP_EQ_OQ>(va, vb),
        CmpKind::Ne => _mm256_cmp_pd::<_CMP_NEQ_UQ>(va, vb),
        CmpKind::Lt => _mm256_cmp_pd::<_CMP_LT_OQ>(va, vb),
        CmpKind::Le => _mm256_cmp_pd::<_CMP_LE_OQ>(va, vb),
        CmpKind::Gt => _mm256_cmp_pd::<_CMP_GT_OQ>(va, vb),
        CmpKind::Ge => _mm256_cmp_pd::<_CMP_GE_OQ>(va, vb),
    };
    (_mm256_movemask_pd(cmp) as u32, unord)
}

#[target_feature(enable = "avx2")]
unsafe fn filter_f64_param_avx2<const OP: u8>(vals: &[f64], param: f64, out_idx: &mut Vec<u16>) {
    let op = const { CmpKind::from_u8(OP) };
    if param.is_nan() {
        scalar::filter_f64_param(vals, op, param, out_idx);
        return;
    }
    out_idx.clear();
    let n = vals.len().min(u16::MAX as usize);
    let vp = _mm256_set1_pd(param);
    let mut i = 0usize;
    while i + 4 <= n {
        let (mut mask, unord) = unsafe {
            let va = _mm256_loadu_pd(vals.as_ptr().add(i));
            cmp_mask4_f64_avx2(va, vp, op)
        };
        if unord != 0 {
            mask = scalar::fix_f64_lanes(mask, unord, |l| vals[i + l], |_| param, op);
        }
        while mask != 0 {
            let lane = mask.trailing_zeros() as usize;
            out_idx.push((i + lane) as u16);
            mask &= mask - 1;
        }
        i += 4;
    }
    if i < n {
        scalar::append_f64_param(&vals[..n], i, op, param, out_idx);
    }
}

#[target_feature(enable = "avx2")]
unsafe fn filter_f64_param_bitmap_avx2<const OP: u8>(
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
    let vp = _mm256_set1_pd(param);
    let mut i = 0usize;
    while i + 4 <= n && (i / 64) < out_words.len() {
        let (mut mask, unord) = unsafe {
            let va = _mm256_loadu_pd(vals.as_ptr().add(i));
            cmp_mask4_f64_avx2(va, vp, op)
        };
        if unord != 0 {
            mask = scalar::fix_f64_lanes(mask, unord, |l| vals[i + l], |_| param, op);
        }
        out_words[i / 64] |= u64::from(mask) << (i % 64);
        i += 4;
    }
    if i < vals.len() {
        scalar::or_f64_param_bits(vals, i, op, param, out_words);
    }
}

#[target_feature(enable = "avx2")]
unsafe fn filter_f64_col_avx2<const OP: u8>(a: &[f64], b: &[f64], out_idx: &mut Vec<u16>) {
    let op = const { CmpKind::from_u8(OP) };
    out_idx.clear();
    let n = a.len().min(b.len()).min(u16::MAX as usize);
    let mut i = 0usize;
    while i + 4 <= n {
        let (mut mask, unord) = unsafe {
            let va = _mm256_loadu_pd(a.as_ptr().add(i));
            let vb = _mm256_loadu_pd(b.as_ptr().add(i));
            cmp_mask4_f64_avx2(va, vb, op)
        };
        if unord != 0 {
            mask = scalar::fix_f64_lanes(mask, unord, |l| a[i + l], |l| b[i + l], op);
        }
        while mask != 0 {
            let lane = mask.trailing_zeros() as usize;
            out_idx.push((i + lane) as u16);
            mask &= mask - 1;
        }
        i += 4;
    }
    if i < n {
        scalar::append_f64_col(&a[..n], &b[..n], i, op, out_idx);
    }
}

#[target_feature(enable = "avx2")]
unsafe fn bitmap_and_avx2(dst: &mut [u64], src: &[u64]) {
    let n = dst.len().min(src.len());
    let mut i = 0;
    while i + 4 <= n {
        unsafe {
            let a = _mm256_loadu_si256(dst.as_ptr().add(i).cast::<__m256i>());
            let b = _mm256_loadu_si256(src.as_ptr().add(i).cast::<__m256i>());
            _mm256_storeu_si256(
                dst.as_mut_ptr().add(i).cast::<__m256i>(),
                _mm256_and_si256(a, b),
            );
        }
        i += 4;
    }
    scalar::bitmap_and(&mut dst[i..n], &src[i..n]);
}

#[target_feature(enable = "avx2")]
unsafe fn bitmap_or_avx2(dst: &mut [u64], src: &[u64]) {
    let n = dst.len().min(src.len());
    let mut i = 0;
    while i + 4 <= n {
        unsafe {
            let a = _mm256_loadu_si256(dst.as_ptr().add(i).cast::<__m256i>());
            let b = _mm256_loadu_si256(src.as_ptr().add(i).cast::<__m256i>());
            _mm256_storeu_si256(
                dst.as_mut_ptr().add(i).cast::<__m256i>(),
                _mm256_or_si256(a, b),
            );
        }
        i += 4;
    }
    scalar::bitmap_or(&mut dst[i..n], &src[i..n]);
}

#[target_feature(enable = "avx2")]
unsafe fn sum_i64_avx2(vals: &[i64]) -> i64 {
    let n = vals.len();
    let mut i = 0;
    let mut acc = _mm256_setzero_si256();
    while i + 4 <= n {
        unsafe {
            let v = _mm256_loadu_si256(vals.as_ptr().add(i).cast::<__m256i>());
            acc = _mm256_add_epi64(acc, v);
        }
        i += 4;
    }
    let mut tmp = [0i64; 4];
    unsafe { _mm256_storeu_si256(tmp.as_mut_ptr().cast::<__m256i>(), acc) };
    tmp[0]
        .wrapping_add(tmp[1])
        .wrapping_add(tmp[2])
        .wrapping_add(tmp[3])
        .wrapping_add(scalar::sum_i64(&vals[i..n]))
}

#[target_feature(enable = "avx2")]
unsafe fn min_i64_avx2(vals: &[i64]) -> Option<i64> {
    if vals.len() < 4 {
        return scalar::min_i64(vals);
    }
    let mut acc = unsafe { _mm256_loadu_si256(vals.as_ptr().cast::<__m256i>()) };
    let mut i = 4usize;
    while i + 4 <= vals.len() {
        unsafe {
            let v = _mm256_loadu_si256(vals.as_ptr().add(i).cast::<__m256i>());
            let is_lt = _mm256_cmpgt_epi64(acc, v);
            acc = _mm256_blendv_epi8(acc, v, is_lt);
        }
        i += 4;
    }
    let mut tmp = [0i64; 4];
    unsafe { _mm256_storeu_si256(tmp.as_mut_ptr().cast::<__m256i>(), acc) };
    let mut best = tmp[0].min(tmp[1]).min(tmp[2]).min(tmp[3]);
    for &v in &vals[i..] {
        best = best.min(v);
    }
    Some(best)
}

#[target_feature(enable = "avx2")]
unsafe fn max_i64_avx2(vals: &[i64]) -> Option<i64> {
    if vals.len() < 4 {
        return scalar::max_i64(vals);
    }
    let mut acc = unsafe { _mm256_loadu_si256(vals.as_ptr().cast::<__m256i>()) };
    let mut i = 4usize;
    while i + 4 <= vals.len() {
        unsafe {
            let v = _mm256_loadu_si256(vals.as_ptr().add(i).cast::<__m256i>());
            let is_gt = _mm256_cmpgt_epi64(v, acc);
            acc = _mm256_blendv_epi8(acc, v, is_gt);
        }
        i += 4;
    }
    let mut tmp = [0i64; 4];
    unsafe { _mm256_storeu_si256(tmp.as_mut_ptr().cast::<__m256i>(), acc) };
    let mut best = tmp[0].max(tmp[1]).max(tmp[2]).max(tmp[3]);
    for &v in &vals[i..] {
        best = best.max(v);
    }
    Some(best)
}

#[target_feature(enable = "avx2")]
unsafe fn sum_f64_avx2(vals: &[f64]) -> f64 {
    let n = vals.len();
    let mut i = 0;
    let mut acc = _mm256_setzero_pd();
    while i + 4 <= n {
        unsafe {
            let v = _mm256_loadu_pd(vals.as_ptr().add(i));
            acc = _mm256_add_pd(acc, v);
        }
        i += 4;
    }
    let mut tmp = [0.0f64; 4];
    unsafe { _mm256_storeu_pd(tmp.as_mut_ptr(), acc) };
    tmp[0] + tmp[1] + tmp[2] + tmp[3] + scalar::sum_f64(&vals[i..n])
}

#[target_feature(enable = "avx2")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let mut i = 0;
    let mut acc0 = _mm256_setzero_pd();
    let mut acc1 = _mm256_setzero_pd();
    while i + 8 <= n {
        unsafe {
            let va = _mm256_loadu_ps(a.as_ptr().add(i));
            let vb = _mm256_loadu_ps(b.as_ptr().add(i));
            let a_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(va));
            let b_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(vb));
            let a_hi = _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(va));
            let b_hi = _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(vb));
            acc0 = _mm256_add_pd(acc0, _mm256_mul_pd(a_lo, b_lo));
            acc1 = _mm256_add_pd(acc1, _mm256_mul_pd(a_hi, b_hi));
        }
        i += 8;
    }
    let sum = _mm256_add_pd(acc0, acc1);
    let mut tmp = [0.0f64; 4];
    unsafe { _mm256_storeu_pd(tmp.as_mut_ptr(), sum) };
    tmp[0] + tmp[1] + tmp[2] + tmp[3] + scalar::dot_f32(&a[i..n], &b[i..n])
}

#[target_feature(enable = "avx2")]
unsafe fn euclidean_f32_avx2(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let mut i = 0;
    let mut acc0 = _mm256_setzero_pd();
    let mut acc1 = _mm256_setzero_pd();
    while i + 8 <= n {
        unsafe {
            let va = _mm256_loadu_ps(a.as_ptr().add(i));
            let vb = _mm256_loadu_ps(b.as_ptr().add(i));
            let d_lo = _mm256_sub_pd(
                _mm256_cvtps_pd(_mm256_castps256_ps128(va)),
                _mm256_cvtps_pd(_mm256_castps256_ps128(vb)),
            );
            let d_hi = _mm256_sub_pd(
                _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(va)),
                _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(vb)),
            );
            acc0 = _mm256_add_pd(acc0, _mm256_mul_pd(d_lo, d_lo));
            acc1 = _mm256_add_pd(acc1, _mm256_mul_pd(d_hi, d_hi));
        }
        i += 8;
    }
    let sum = _mm256_add_pd(acc0, acc1);
    let mut tmp = [0.0f64; 4];
    unsafe { _mm256_storeu_pd(tmp.as_mut_ptr(), sum) };
    let mut total = tmp[0] + tmp[1] + tmp[2] + tmp[3];
    for (&x, &y) in a[i..n].iter().zip(b[i..n].iter()) {
        let d = f64::from(x) - f64::from(y);
        total += d * d;
    }
    total.sqrt()
}

#[target_feature(enable = "avx2")]
unsafe fn cosine_f32_avx2(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let mut i = 0;
    let mut dot = _mm256_setzero_pd();
    let mut na = _mm256_setzero_pd();
    let mut nb = _mm256_setzero_pd();
    while i + 8 <= n {
        unsafe {
            let va8 = _mm256_loadu_ps(a.as_ptr().add(i));
            let vb8 = _mm256_loadu_ps(b.as_ptr().add(i));
            let va_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(va8));
            let vb_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(vb8));
            let va_hi = _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(va8));
            let vb_hi = _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(vb8));
            dot = _mm256_add_pd(
                dot,
                _mm256_add_pd(_mm256_mul_pd(va_lo, vb_lo), _mm256_mul_pd(va_hi, vb_hi)),
            );
            na = _mm256_add_pd(
                na,
                _mm256_add_pd(_mm256_mul_pd(va_lo, va_lo), _mm256_mul_pd(va_hi, va_hi)),
            );
            nb = _mm256_add_pd(
                nb,
                _mm256_add_pd(_mm256_mul_pd(vb_lo, vb_lo), _mm256_mul_pd(vb_hi, vb_hi)),
            );
        }
        i += 8;
    }
    let mut tdot = [0.0f64; 4];
    let mut tna = [0.0f64; 4];
    let mut tnb = [0.0f64; 4];
    unsafe {
        _mm256_storeu_pd(tdot.as_mut_ptr(), dot);
        _mm256_storeu_pd(tna.as_mut_ptr(), na);
        _mm256_storeu_pd(tnb.as_mut_ptr(), nb);
    }
    let mut s_dot = tdot[0] + tdot[1] + tdot[2] + tdot[3];
    let mut s_na = tna[0] + tna[1] + tna[2] + tna[3];
    let mut s_nb = tnb[0] + tnb[1] + tnb[2] + tnb[3];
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

crate::hash::hash_entries!(mum_xor_avx2, hash_i64_entry, hash_f64_entry, hash_ts_entry, hash_bool_entry, hash_view_entry);

/// `a[i] = mum_xor(a[i], b[i])`: the 64x64 to 128 bit product of each pair folded to 64 bits,
/// from 32x32 to 64 bit partial products (`lo` is the low and `hi` the high word of the product).
#[target_feature(enable = "avx2")]
unsafe fn mum_xor_avx2(a: &mut [u64], b: &[u64]) {
    let n = a.len().min(b.len());
    let mut i = 0;
    while i + 4 <= n {
        unsafe {
            let va = _mm256_loadu_si256(a.as_ptr().add(i).cast::<__m256i>());
            let vb = _mm256_loadu_si256(b.as_ptr().add(i).cast::<__m256i>());
            let mask = _mm256_set1_epi64x(0xffff_ffff);
            let a_hi = _mm256_srli_epi64::<32>(va);
            let b_hi = _mm256_srli_epi64::<32>(vb);
            let p00 = _mm256_mul_epu32(va, vb);
            let p01 = _mm256_mul_epu32(va, b_hi);
            let p10 = _mm256_mul_epu32(a_hi, vb);
            let p11 = _mm256_mul_epu32(a_hi, b_hi);
            let mid = _mm256_add_epi64(
                _mm256_add_epi64(_mm256_srli_epi64::<32>(p00), _mm256_and_si256(p01, mask)),
                _mm256_and_si256(p10, mask),
            );
            let lo = _mm256_add_epi64(p00, _mm256_slli_epi64::<32>(_mm256_add_epi64(p01, p10)));
            let hi = _mm256_add_epi64(
                _mm256_add_epi64(p11, _mm256_srli_epi64::<32>(p01)),
                _mm256_add_epi64(_mm256_srli_epi64::<32>(p10), _mm256_srli_epi64::<32>(mid)),
            );
            _mm256_storeu_si256(a.as_mut_ptr().add(i).cast::<__m256i>(), _mm256_xor_si256(lo, hi));
        }
        i += 4;
    }
    for (x, &y) in a[i..n].iter_mut().zip(&b[i..n]) {
        *x = sagax_core::hash::mum_xor(*x, y);
    }
}
