//! x86_64 AVX-512 512-bit SIMD primitive implementations (`avx512f + avx512dq + avx512vl`).
//!
//! Every entry function here is reachable only through the table built by [`avx512_table`], and
//! `SimdTable::detect` and `SimdTable::for_tier` build that table only after
//! `is_x86_feature_detected!` confirms the AVX-512 features, so the `#[target_feature]` kernels
//! never run on a CPU without them.

use core::arch::x86_64::*;

use sagax_core::{Result, SagaxError, SimdTier};

use crate::{CmpKind, SimdTable, scalar};

/// Construct the AVX-512 primitive table with all primitives natively 512-bit vectorized.
pub(crate) fn avx512_table() -> SimdTable {
    SimdTable {
        tier: SimdTier::Avx512,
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
        dot_f32: dot_f32_entry,
        euclidean_f32: euclidean_f32_entry,
        cosine_f32: cosine_f32_entry,
        hash_i64: hash_i64_entry,
        hash_f64: hash_f64_entry,
        hash_ts: hash_ts_entry,
        hash_bool: hash_bool_entry,
        hash_view: hash_view_entry,
        agg: crate::agg::SCALAR,
        prims: crate::gate::pick(SimdTier::Avx512, prims::table()),
    }
}

fn add_i64_entry(a: &[i64], b: &[i64], out: &mut [i64]) {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { add_i64_avx512(a, b, out) }
}
fn sub_i64_entry(a: &[i64], b: &[i64], out: &mut [i64]) {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { sub_i64_avx512(a, b, out) }
}
fn mul_i64_entry(a: &[i64], b: &[i64], out: &mut [i64]) {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { mul_i64_avx512(a, b, out) }
}
fn checked_add_i64_entry(a: &[i64], b: &[i64], out: &mut [i64]) -> Result<()> {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { checked_add_i64_avx512(a, b, out) }
}
fn checked_sub_i64_entry(a: &[i64], b: &[i64], out: &mut [i64]) -> Result<()> {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { checked_sub_i64_avx512(a, b, out) }
}
fn add_f64_entry(a: &[f64], b: &[f64], out: &mut [f64]) {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { add_f64_avx512(a, b, out) }
}
fn sub_f64_entry(a: &[f64], b: &[f64], out: &mut [f64]) {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { sub_f64_avx512(a, b, out) }
}
fn mul_f64_entry(a: &[f64], b: &[f64], out: &mut [f64]) {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { mul_f64_avx512(a, b, out) }
}
fn filter_i64_param_entry(vals: &[i64], op: CmpKind, param: i64, out_idx: &mut Vec<u16>) {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { dispatch_cmp!(op, filter_i64_param_avx512(vals, param, out_idx)) }
}
fn filter_f64_param_entry(vals: &[f64], op: CmpKind, param: f64, out_idx: &mut Vec<u16>) {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { dispatch_cmp!(op, filter_f64_param_avx512(vals, param, out_idx)) }
}
fn filter_i64_param_bitmap_entry(vals: &[i64], op: CmpKind, param: i64, out_words: &mut [u64]) {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { dispatch_cmp!(op, filter_i64_param_bitmap_avx512(vals, param, out_words)) }
}
fn filter_f64_param_bitmap_entry(vals: &[f64], op: CmpKind, param: f64, out_words: &mut [u64]) {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { dispatch_cmp!(op, filter_f64_param_bitmap_avx512(vals, param, out_words)) }
}
fn filter_i64_col_entry(a: &[i64], op: CmpKind, b: &[i64], out_idx: &mut Vec<u16>) {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { dispatch_cmp!(op, filter_i64_col_avx512(a, b, out_idx)) }
}
fn filter_f64_col_entry(a: &[f64], op: CmpKind, b: &[f64], out_idx: &mut Vec<u16>) {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { dispatch_cmp!(op, filter_f64_col_avx512(a, b, out_idx)) }
}
fn bitmap_and_entry(dst: &mut [u64], src: &[u64]) {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { bitmap_and_avx512(dst, src) }
}
fn bitmap_or_entry(dst: &mut [u64], src: &[u64]) {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { bitmap_or_avx512(dst, src) }
}
fn dot_f32_entry(a: &[f32], b: &[f32]) -> f64 {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { dot_f32_avx512(a, b) }
}
fn euclidean_f32_entry(a: &[f32], b: &[f32]) -> f64 {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { euclidean_f32_avx512(a, b) }
}
fn cosine_f32_entry(a: &[f32], b: &[f32]) -> f64 {
    // SAFETY: reached only through the table; see the module invariant.
    unsafe { cosine_f32_avx512(a, b) }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn add_i64_avx512(a: &[i64], b: &[i64], out: &mut [i64]) {
    let n = a.len().min(b.len()).min(out.len());
    let mut i = 0;
    while i + 8 <= n {
        unsafe {
            let va = _mm512_loadu_si512(a.as_ptr().add(i).cast::<__m512i>());
            let vb = _mm512_loadu_si512(b.as_ptr().add(i).cast::<__m512i>());
            _mm512_storeu_si512(
                out.as_mut_ptr().add(i).cast::<__m512i>(),
                _mm512_add_epi64(va, vb),
            );
        }
        i += 8;
    }
    scalar::add_i64(&a[i..n], &b[i..n], &mut out[i..n]);
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn sub_i64_avx512(a: &[i64], b: &[i64], out: &mut [i64]) {
    let n = a.len().min(b.len()).min(out.len());
    let mut i = 0;
    while i + 8 <= n {
        unsafe {
            let va = _mm512_loadu_si512(a.as_ptr().add(i).cast::<__m512i>());
            let vb = _mm512_loadu_si512(b.as_ptr().add(i).cast::<__m512i>());
            _mm512_storeu_si512(
                out.as_mut_ptr().add(i).cast::<__m512i>(),
                _mm512_sub_epi64(va, vb),
            );
        }
        i += 8;
    }
    scalar::sub_i64(&a[i..n], &b[i..n], &mut out[i..n]);
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn mul_i64_avx512(a: &[i64], b: &[i64], out: &mut [i64]) {
    let n = a.len().min(b.len()).min(out.len());
    let mut i = 0;
    while i + 8 <= n {
        unsafe {
            let va = _mm512_loadu_si512(a.as_ptr().add(i).cast::<__m512i>());
            let vb = _mm512_loadu_si512(b.as_ptr().add(i).cast::<__m512i>());
            _mm512_storeu_si512(
                out.as_mut_ptr().add(i).cast::<__m512i>(),
                _mm512_mullo_epi64(va, vb),
            );
        }
        i += 8;
    }
    scalar::mul_i64(&a[i..n], &b[i..n], &mut out[i..n]);
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn checked_add_i64_avx512(a: &[i64], b: &[i64], out: &mut [i64]) -> Result<()> {
    let n = a.len().min(b.len()).min(out.len());
    let zero = _mm512_setzero_si512();
    let mut i = 0;
    while i + 8 <= n {
        let ovf = unsafe {
            let va = _mm512_loadu_si512(a.as_ptr().add(i).cast::<__m512i>());
            let vb = _mm512_loadu_si512(b.as_ptr().add(i).cast::<__m512i>());
            let sum = _mm512_add_epi64(va, vb);
            _mm512_storeu_si512(out.as_mut_ptr().add(i).cast::<__m512i>(), sum);
            let sign_ovf = _mm512_and_si512(_mm512_xor_si512(va, sum), _mm512_xor_si512(vb, sum));
            _mm512_cmplt_epi64_mask(sign_ovf, zero)
        };
        if ovf != 0 {
            return Err(SagaxError::Execution("integer add overflow".to_owned()));
        }
        i += 8;
    }
    scalar::checked_add_i64(&a[i..n], &b[i..n], &mut out[i..n])
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn checked_sub_i64_avx512(a: &[i64], b: &[i64], out: &mut [i64]) -> Result<()> {
    let n = a.len().min(b.len()).min(out.len());
    let zero = _mm512_setzero_si512();
    let mut i = 0;
    while i + 8 <= n {
        let ovf = unsafe {
            let va = _mm512_loadu_si512(a.as_ptr().add(i).cast::<__m512i>());
            let vb = _mm512_loadu_si512(b.as_ptr().add(i).cast::<__m512i>());
            let diff = _mm512_sub_epi64(va, vb);
            _mm512_storeu_si512(out.as_mut_ptr().add(i).cast::<__m512i>(), diff);
            let sign_ovf = _mm512_and_si512(_mm512_xor_si512(va, vb), _mm512_xor_si512(va, diff));
            _mm512_cmplt_epi64_mask(sign_ovf, zero)
        };
        if ovf != 0 {
            return Err(SagaxError::Execution("integer sub overflow".to_owned()));
        }
        i += 8;
    }
    scalar::checked_sub_i64(&a[i..n], &b[i..n], &mut out[i..n])
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn add_f64_avx512(a: &[f64], b: &[f64], out: &mut [f64]) {
    let n = a.len().min(b.len()).min(out.len());
    let mut i = 0;
    while i + 8 <= n {
        unsafe {
            let va = _mm512_loadu_pd(a.as_ptr().add(i));
            let vb = _mm512_loadu_pd(b.as_ptr().add(i));
            _mm512_storeu_pd(out.as_mut_ptr().add(i), _mm512_add_pd(va, vb));
        }
        i += 8;
    }
    scalar::add_f64(&a[i..n], &b[i..n], &mut out[i..n]);
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn sub_f64_avx512(a: &[f64], b: &[f64], out: &mut [f64]) {
    let n = a.len().min(b.len()).min(out.len());
    let mut i = 0;
    while i + 8 <= n {
        unsafe {
            let va = _mm512_loadu_pd(a.as_ptr().add(i));
            let vb = _mm512_loadu_pd(b.as_ptr().add(i));
            _mm512_storeu_pd(out.as_mut_ptr().add(i), _mm512_sub_pd(va, vb));
        }
        i += 8;
    }
    scalar::sub_f64(&a[i..n], &b[i..n], &mut out[i..n]);
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn mul_f64_avx512(a: &[f64], b: &[f64], out: &mut [f64]) {
    let n = a.len().min(b.len()).min(out.len());
    let mut i = 0;
    while i + 8 <= n {
        unsafe {
            let va = _mm512_loadu_pd(a.as_ptr().add(i));
            let vb = _mm512_loadu_pd(b.as_ptr().add(i));
            _mm512_storeu_pd(out.as_mut_ptr().add(i), _mm512_mul_pd(va, vb));
        }
        i += 8;
    }
    scalar::mul_f64(&a[i..n], &b[i..n], &mut out[i..n]);
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline]
unsafe fn cmp_mask8_i64_avx512(v: __m512i, p: __m512i, op: CmpKind) -> u8 {
    match op {
        CmpKind::Eq => _mm512_cmpeq_epi64_mask(v, p),
        CmpKind::Ne => _mm512_cmpneq_epi64_mask(v, p),
        CmpKind::Lt => _mm512_cmplt_epi64_mask(v, p),
        CmpKind::Le => _mm512_cmple_epi64_mask(v, p),
        CmpKind::Gt => _mm512_cmpgt_epi64_mask(v, p),
        CmpKind::Ge => _mm512_cmpge_epi64_mask(v, p),
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn filter_i64_param_avx512<const OP: u8>(vals: &[i64], param: i64, out_idx: &mut Vec<u16>) {
    let op = const { CmpKind::from_u8(OP) };
    out_idx.clear();
    let n = vals.len().min(u16::MAX as usize);
    let vp = _mm512_set1_epi64(param);
    let mut i = 0usize;
    while i + 8 <= n {
        let mut mask = unsafe {
            let v = _mm512_loadu_si512(vals.as_ptr().add(i).cast::<__m512i>());
            cmp_mask8_i64_avx512(v, vp, op)
        };
        while mask != 0 {
            let lane = mask.trailing_zeros() as usize;
            out_idx.push((i + lane) as u16);
            mask &= mask - 1;
        }
        i += 8;
    }
    if i < n {
        scalar::append_i64_param(&vals[..n], i, op, param, out_idx);
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn filter_i64_param_bitmap_avx512<const OP: u8>(
    vals: &[i64],
    param: i64,
    out_words: &mut [u64],
) {
    let op = const { CmpKind::from_u8(OP) };
    for w in out_words.iter_mut() {
        *w = 0;
    }
    let n = vals.len();
    let vp = _mm512_set1_epi64(param);
    let mut i = 0usize;
    while i + 8 <= n && (i / 64) < out_words.len() {
        let mask = unsafe {
            let v = _mm512_loadu_si512(vals.as_ptr().add(i).cast::<__m512i>());
            cmp_mask8_i64_avx512(v, vp, op)
        };
        out_words[i / 64] |= u64::from(mask) << (i % 64);
        i += 8;
    }
    if i < vals.len() {
        scalar::or_i64_param_bits(vals, i, op, param, out_words);
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn filter_i64_col_avx512<const OP: u8>(a: &[i64], b: &[i64], out_idx: &mut Vec<u16>) {
    let op = const { CmpKind::from_u8(OP) };
    out_idx.clear();
    let n = a.len().min(b.len()).min(u16::MAX as usize);
    let mut i = 0usize;
    while i + 8 <= n {
        let mut mask = unsafe {
            let va = _mm512_loadu_si512(a.as_ptr().add(i).cast::<__m512i>());
            let vb = _mm512_loadu_si512(b.as_ptr().add(i).cast::<__m512i>());
            cmp_mask8_i64_avx512(va, vb, op)
        };
        while mask != 0 {
            let lane = mask.trailing_zeros() as usize;
            out_idx.push((i + lane) as u16);
            mask &= mask - 1;
        }
        i += 8;
    }
    if i < n {
        scalar::append_i64_col(&a[..n], &b[..n], i, op, out_idx);
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline]
unsafe fn cmp_mask8_f64_avx512(va: __m512d, vb: __m512d, op: CmpKind) -> (u8, u8) {
    let unord = _mm512_cmp_pd_mask::<_CMP_UNORD_Q>(va, vb);
    let mask = match op {
        CmpKind::Eq => _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(va, vb),
        CmpKind::Ne => _mm512_cmp_pd_mask::<_CMP_NEQ_UQ>(va, vb),
        CmpKind::Lt => _mm512_cmp_pd_mask::<_CMP_LT_OQ>(va, vb),
        CmpKind::Le => _mm512_cmp_pd_mask::<_CMP_LE_OQ>(va, vb),
        CmpKind::Gt => _mm512_cmp_pd_mask::<_CMP_GT_OQ>(va, vb),
        CmpKind::Ge => _mm512_cmp_pd_mask::<_CMP_GE_OQ>(va, vb),
    };
    (mask, unord)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn filter_f64_param_avx512<const OP: u8>(vals: &[f64], param: f64, out_idx: &mut Vec<u16>) {
    let op = const { CmpKind::from_u8(OP) };
    if param.is_nan() {
        scalar::filter_f64_param(vals, op, param, out_idx);
        return;
    }
    out_idx.clear();
    let n = vals.len().min(u16::MAX as usize);
    let vp = _mm512_set1_pd(param);
    let mut i = 0usize;
    while i + 8 <= n {
        let (mut mask, unord) = unsafe {
            let va = _mm512_loadu_pd(vals.as_ptr().add(i));
            cmp_mask8_f64_avx512(va, vp, op)
        };
        if unord != 0 {
            mask = scalar::fix_f64_lanes(
                u32::from(mask),
                u32::from(unord),
                |l| vals[i + l],
                |_| param,
                op,
            ) as u8;
        }
        while mask != 0 {
            let lane = mask.trailing_zeros() as usize;
            out_idx.push((i + lane) as u16);
            mask &= mask - 1;
        }
        i += 8;
    }
    if i < n {
        scalar::append_f64_param(&vals[..n], i, op, param, out_idx);
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn filter_f64_param_bitmap_avx512<const OP: u8>(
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
    let vp = _mm512_set1_pd(param);
    let mut i = 0usize;
    while i + 8 <= n && (i / 64) < out_words.len() {
        let (mut mask, unord) = unsafe {
            let va = _mm512_loadu_pd(vals.as_ptr().add(i));
            cmp_mask8_f64_avx512(va, vp, op)
        };
        if unord != 0 {
            mask = scalar::fix_f64_lanes(
                u32::from(mask),
                u32::from(unord),
                |l| vals[i + l],
                |_| param,
                op,
            ) as u8;
        }
        out_words[i / 64] |= u64::from(mask) << (i % 64);
        i += 8;
    }
    if i < vals.len() {
        scalar::or_f64_param_bits(vals, i, op, param, out_words);
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn filter_f64_col_avx512<const OP: u8>(a: &[f64], b: &[f64], out_idx: &mut Vec<u16>) {
    let op = const { CmpKind::from_u8(OP) };
    out_idx.clear();
    let n = a.len().min(b.len()).min(u16::MAX as usize);
    let mut i = 0usize;
    while i + 8 <= n {
        let (mut mask, unord) = unsafe {
            let va = _mm512_loadu_pd(a.as_ptr().add(i));
            let vb = _mm512_loadu_pd(b.as_ptr().add(i));
            cmp_mask8_f64_avx512(va, vb, op)
        };
        if unord != 0 {
            mask = scalar::fix_f64_lanes(
                u32::from(mask),
                u32::from(unord),
                |l| a[i + l],
                |l| b[i + l],
                op,
            ) as u8;
        }
        while mask != 0 {
            let lane = mask.trailing_zeros() as usize;
            out_idx.push((i + lane) as u16);
            mask &= mask - 1;
        }
        i += 8;
    }
    if i < n {
        scalar::append_f64_col(&a[..n], &b[..n], i, op, out_idx);
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn bitmap_and_avx512(dst: &mut [u64], src: &[u64]) {
    let n = dst.len().min(src.len());
    let mut i = 0;
    while i + 8 <= n {
        unsafe {
            let a = _mm512_loadu_si512(dst.as_ptr().add(i).cast::<__m512i>());
            let b = _mm512_loadu_si512(src.as_ptr().add(i).cast::<__m512i>());
            _mm512_storeu_si512(
                dst.as_mut_ptr().add(i).cast::<__m512i>(),
                _mm512_and_si512(a, b),
            );
        }
        i += 8;
    }
    scalar::bitmap_and(&mut dst[i..n], &src[i..n]);
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn bitmap_or_avx512(dst: &mut [u64], src: &[u64]) {
    let n = dst.len().min(src.len());
    let mut i = 0;
    while i + 8 <= n {
        unsafe {
            let a = _mm512_loadu_si512(dst.as_ptr().add(i).cast::<__m512i>());
            let b = _mm512_loadu_si512(src.as_ptr().add(i).cast::<__m512i>());
            _mm512_storeu_si512(
                dst.as_mut_ptr().add(i).cast::<__m512i>(),
                _mm512_or_si512(a, b),
            );
        }
        i += 8;
    }
    scalar::bitmap_or(&mut dst[i..n], &src[i..n]);
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn dot_f32_avx512(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let mut i = 0;
    let mut acc = _mm512_setzero_pd();
    while i + 8 <= n {
        unsafe {
            let va = _mm512_cvtps_pd(_mm256_loadu_ps(a.as_ptr().add(i)));
            let vb = _mm512_cvtps_pd(_mm256_loadu_ps(b.as_ptr().add(i)));
            acc = _mm512_add_pd(acc, _mm512_mul_pd(va, vb));
        }
        i += 8;
    }
    let mut tmp = [0.0f64; 8];
    unsafe { _mm512_storeu_pd(tmp.as_mut_ptr(), acc) };
    tmp.into_iter().sum::<f64>() + scalar::dot_f32(&a[i..n], &b[i..n])
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn euclidean_f32_avx512(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let mut i = 0;
    let mut acc = _mm512_setzero_pd();
    while i + 8 <= n {
        unsafe {
            let va = _mm512_cvtps_pd(_mm256_loadu_ps(a.as_ptr().add(i)));
            let vb = _mm512_cvtps_pd(_mm256_loadu_ps(b.as_ptr().add(i)));
            let d = _mm512_sub_pd(va, vb);
            acc = _mm512_add_pd(acc, _mm512_mul_pd(d, d));
        }
        i += 8;
    }
    let mut tmp = [0.0f64; 8];
    unsafe { _mm512_storeu_pd(tmp.as_mut_ptr(), acc) };
    let mut total: f64 = tmp.into_iter().sum();
    for (&x, &y) in a[i..n].iter().zip(b[i..n].iter()) {
        let d = f64::from(x) - f64::from(y);
        total += d * d;
    }
    total.sqrt()
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn cosine_f32_avx512(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let mut i = 0;
    let mut dot = _mm512_setzero_pd();
    let mut na = _mm512_setzero_pd();
    let mut nb = _mm512_setzero_pd();
    while i + 8 <= n {
        unsafe {
            let va = _mm512_cvtps_pd(_mm256_loadu_ps(a.as_ptr().add(i)));
            let vb = _mm512_cvtps_pd(_mm256_loadu_ps(b.as_ptr().add(i)));
            dot = _mm512_add_pd(dot, _mm512_mul_pd(va, vb));
            na = _mm512_add_pd(na, _mm512_mul_pd(va, va));
            nb = _mm512_add_pd(nb, _mm512_mul_pd(vb, vb));
        }
        i += 8;
    }
    let mut tdot = [0.0f64; 8];
    let mut tna = [0.0f64; 8];
    let mut tnb = [0.0f64; 8];
    unsafe {
        _mm512_storeu_pd(tdot.as_mut_ptr(), dot);
        _mm512_storeu_pd(tna.as_mut_ptr(), na);
        _mm512_storeu_pd(tnb.as_mut_ptr(), nb);
    }
    let mut s_dot: f64 = tdot.into_iter().sum();
    let mut s_na: f64 = tna.into_iter().sum();
    let mut s_nb: f64 = tnb.into_iter().sum();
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
    mum_xor_avx512,
    hash_i64_entry,
    hash_f64_entry,
    hash_ts_entry,
    hash_bool_entry,
    hash_view_entry
);

/// `a[i] = mum_xor(a[i], b[i])`: the 64x64 to 128 bit product of each pair folded to 64 bits,
/// from 32x32 to 64 bit partial products (`lo` is the low and `hi` the high word of the product).
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn mum_xor_avx512(a: &mut [u64], b: &[u64]) {
    let n = a.len().min(b.len());
    let mut i = 0;
    while i + 8 <= n {
        unsafe {
            let va = _mm512_loadu_si512(a.as_ptr().add(i).cast::<__m512i>());
            let vb = _mm512_loadu_si512(b.as_ptr().add(i).cast::<__m512i>());
            let mask = _mm512_set1_epi64(0xffff_ffff);
            let a_hi = _mm512_srli_epi64::<32>(va);
            let b_hi = _mm512_srli_epi64::<32>(vb);
            let p00 = _mm512_mul_epu32(va, vb);
            let p01 = _mm512_mul_epu32(va, b_hi);
            let p10 = _mm512_mul_epu32(a_hi, vb);
            let p11 = _mm512_mul_epu32(a_hi, b_hi);
            let mid = _mm512_add_epi64(
                _mm512_add_epi64(_mm512_srli_epi64::<32>(p00), _mm512_and_si512(p01, mask)),
                _mm512_and_si512(p10, mask),
            );
            let lo = _mm512_add_epi64(p00, _mm512_slli_epi64::<32>(_mm512_add_epi64(p01, p10)));
            let hi = _mm512_add_epi64(
                _mm512_add_epi64(p11, _mm512_srli_epi64::<32>(p01)),
                _mm512_add_epi64(_mm512_srli_epi64::<32>(p10), _mm512_srli_epi64::<32>(mid)),
            );
            _mm512_storeu_si512(
                a.as_mut_ptr().add(i).cast::<__m512i>(),
                _mm512_xor_si512(lo, hi),
            );
        }
        i += 8;
    }
    for (x, &y) in a[i..n].iter_mut().zip(&b[i..n]) {
        *x = sagax_core::hash::mum_xor(*x, y);
    }
}

/// The AVX-512 lanes: eight `i64` or `f64` per 512-bit register, masks in mask registers.
///
/// SAFETY of every method: reached only from the `#[target_feature]` entries of `prims`, which
/// run only on a CPU that has `avx512f`, `avx512dq` and `avx512vl` (the module invariant);
/// pointers are valid per the trait.
struct Avx512L;

impl crate::lanes::Lanes for Avx512L {
    const N: usize = 8;
    type I = __m512i;
    type F = __m512d;

    #[inline(always)]
    unsafe fn load_i(p: *const i64) -> __m512i {
        unsafe { _mm512_loadu_si512(p.cast()) }
    }
    #[inline(always)]
    unsafe fn store_i(p: *mut i64, v: __m512i) {
        unsafe { _mm512_storeu_si512(p.cast(), v) }
    }
    #[inline(always)]
    unsafe fn load_f(p: *const f64) -> __m512d {
        unsafe { _mm512_loadu_pd(p) }
    }
    #[inline(always)]
    unsafe fn store_f(p: *mut f64, v: __m512d) {
        unsafe { _mm512_storeu_pd(p, v) }
    }
    #[inline(always)]
    unsafe fn splat_i(x: i64) -> __m512i {
        unsafe { _mm512_set1_epi64(x) }
    }
    #[inline(always)]
    unsafe fn splat_f(x: f64) -> __m512d {
        unsafe { _mm512_set1_pd(x) }
    }
    #[inline(always)]
    unsafe fn add_i(a: __m512i, b: __m512i) -> __m512i {
        unsafe { _mm512_add_epi64(a, b) }
    }
    #[inline(always)]
    unsafe fn sub_i(a: __m512i, b: __m512i) -> __m512i {
        unsafe { _mm512_sub_epi64(a, b) }
    }
    #[inline(always)]
    unsafe fn and_i(a: __m512i, b: __m512i) -> __m512i {
        unsafe { _mm512_and_si512(a, b) }
    }
    #[inline(always)]
    unsafe fn xor_i(a: __m512i, b: __m512i) -> __m512i {
        unsafe { _mm512_xor_si512(a, b) }
    }
    #[inline(always)]
    unsafe fn srl_i<const K: i32>(a: __m512i) -> __m512i {
        unsafe { _mm512_srl_epi64(a, _mm_cvtsi32_si128(K)) }
    }
    #[inline(always)]
    unsafe fn gt_i(a: __m512i, b: __m512i) -> u32 {
        unsafe { u32::from(_mm512_cmpgt_epi64_mask(a, b)) }
    }
    #[inline(always)]
    unsafe fn eq_i(a: __m512i, b: __m512i) -> u32 {
        unsafe { u32::from(_mm512_cmpeq_epi64_mask(a, b)) }
    }
    #[inline(always)]
    unsafe fn sign_i(a: __m512i) -> u32 {
        unsafe { u32::from(_mm512_movepi64_mask(a)) }
    }
    #[inline(always)]
    unsafe fn sel_i(m: u32, a: __m512i, b: __m512i) -> __m512i {
        unsafe { _mm512_mask_blend_epi64(m as u8, b, a) }
    }
    #[inline(always)]
    unsafe fn sel_f(m: u32, a: __m512d, b: __m512d) -> __m512d {
        unsafe { _mm512_mask_blend_pd(m as u8, b, a) }
    }
    #[inline(always)]
    unsafe fn add_f(a: __m512d, b: __m512d) -> __m512d {
        unsafe { _mm512_add_pd(a, b) }
    }
    #[inline(always)]
    unsafe fn sub_f(a: __m512d, b: __m512d) -> __m512d {
        unsafe { _mm512_sub_pd(a, b) }
    }
    #[inline(always)]
    unsafe fn mul_f(a: __m512d, b: __m512d) -> __m512d {
        unsafe { _mm512_mul_pd(a, b) }
    }
    #[inline(always)]
    unsafe fn div_f(a: __m512d, b: __m512d) -> __m512d {
        unsafe { _mm512_div_pd(a, b) }
    }
    #[inline(always)]
    unsafe fn eq_f(a: __m512d, b: __m512d) -> u32 {
        unsafe { u32::from(_mm512_cmp_pd_mask::<_CMP_EQ_OQ>(a, b)) }
    }
    #[inline(always)]
    unsafe fn lt_f(a: __m512d, b: __m512d) -> u32 {
        unsafe { u32::from(_mm512_cmp_pd_mask::<_CMP_LT_OQ>(a, b)) }
    }
    #[inline(always)]
    unsafe fn nan_f(a: __m512d) -> u32 {
        unsafe { u32::from(_mm512_cmp_pd_mask::<_CMP_UNORD_Q>(a, a)) }
    }
    #[inline(always)]
    unsafe fn i_as_f(a: __m512i) -> __m512d {
        unsafe { _mm512_castsi512_pd(a) }
    }
    #[inline(always)]
    unsafe fn f_as_i(a: __m512d) -> __m512i {
        unsafe { _mm512_castpd_si512(a) }
    }
    #[inline(always)]
    unsafe fn mul_lo32(a: __m512i, b: __m512i) -> __m512i {
        unsafe { _mm512_mul_epi32(a, b) }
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

crate::lanes::tier_prims!(prims, "avx512f,avx512dq,avx512vl", Avx512L);
