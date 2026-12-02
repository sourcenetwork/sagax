//! x86_64 SIMD implementations (SSE2, AVX2, AVX-512).

use core::arch::x86_64::*;

use sagax_core::SimdTier;

use crate::{CmpKind, SimdTable, scalar};

/// Construct the SSE2 primitive table.
pub fn sse2_table() -> SimdTable {
    let mut t = scalar::scalar_table();
    t.tier = SimdTier::Sse2;
    t.add_i64 = add_i64_sse2_entry;
    t.sub_i64 = sub_i64_sse2_entry;
    t.add_f64 = add_f64_sse2_entry;
    t.sub_f64 = sub_f64_sse2_entry;
    t.mul_f64 = mul_f64_sse2_entry;
    t.dot_f32 = dot_f32_sse2_entry;
    t
}

/// Construct the AVX2 primitive table.
pub fn avx2_table() -> SimdTable {
    let mut t = scalar::scalar_table();
    t.tier = SimdTier::Avx2;
    t.add_i64 = add_i64_avx2_entry;
    t.sub_i64 = sub_i64_avx2_entry;
    t.add_f64 = add_f64_avx2_entry;
    t.sub_f64 = sub_f64_avx2_entry;
    t.mul_f64 = mul_f64_avx2_entry;
    t.filter_i64_param = filter_i64_param_avx2_entry;
    t.filter_i64_param_bitmap = filter_i64_param_bitmap_avx2_entry;
    t.bitmap_and = bitmap_and_avx2_entry;
    t.bitmap_or = bitmap_or_avx2_entry;
    t.sum_i64 = sum_i64_avx2_entry;
    t.dot_f32 = dot_f32_avx2_entry;
    t.euclidean_f32 = euclidean_f32_avx2_entry;
    t.cosine_f32 = cosine_f32_avx2_entry;
    t
}

/// Construct the AVX-512 primitive table.
pub fn avx512_table() -> SimdTable {
    let mut t = avx2_table();
    t.tier = SimdTier::Avx512;
    t.add_i64 = add_i64_avx512_entry;
    t.sub_i64 = sub_i64_avx512_entry;
    t.add_f64 = add_f64_avx512_entry;
    t.sub_f64 = sub_f64_avx512_entry;
    t.mul_f64 = mul_f64_avx512_entry;
    t.filter_i64_param_bitmap = filter_i64_param_bitmap_avx512_entry;
    t.sum_i64 = sum_i64_avx512_entry;
    t.dot_f32 = dot_f32_avx512_entry;
    t
}

fn add_i64_sse2_entry(a: &[i64], b: &[i64], out: &mut [i64]) {
    unsafe { add_i64_sse2(a, b, out) }
}
fn sub_i64_sse2_entry(a: &[i64], b: &[i64], out: &mut [i64]) {
    unsafe { sub_i64_sse2(a, b, out) }
}
fn add_f64_sse2_entry(a: &[f64], b: &[f64], out: &mut [f64]) {
    unsafe { add_f64_sse2(a, b, out) }
}
fn sub_f64_sse2_entry(a: &[f64], b: &[f64], out: &mut [f64]) {
    unsafe { sub_f64_sse2(a, b, out) }
}
fn mul_f64_sse2_entry(a: &[f64], b: &[f64], out: &mut [f64]) {
    unsafe { mul_f64_sse2(a, b, out) }
}
fn dot_f32_sse2_entry(a: &[f32], b: &[f32]) -> f64 {
    unsafe { dot_f32_sse2(a, b) }
}

#[target_feature(enable = "sse2")]
unsafe fn add_i64_sse2(a: &[i64], b: &[i64], out: &mut [i64]) {
    let n = a.len().min(b.len()).min(out.len());
    let mut i = 0;
    while i + 2 <= n {
        unsafe {
            let va = _mm_loadu_si128(a.as_ptr().add(i).cast::<__m128i>());
            let vb = _mm_loadu_si128(b.as_ptr().add(i).cast::<__m128i>());
            let vc = _mm_add_epi64(va, vb);
            _mm_storeu_si128(out.as_mut_ptr().add(i).cast::<__m128i>(), vc);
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
            let vc = _mm_sub_epi64(va, vb);
            _mm_storeu_si128(out.as_mut_ptr().add(i).cast::<__m128i>(), vc);
        }
        i += 2;
    }
    scalar::sub_i64(&a[i..n], &b[i..n], &mut out[i..n]);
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
unsafe fn dot_f32_sse2(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let mut i = 0;
    let mut acc = _mm_setzero_pd();
    while i + 4 <= n {
        unsafe {
            let va = _mm_loadu_ps(a.as_ptr().add(i));
            let vb = _mm_loadu_ps(b.as_ptr().add(i));
            let prod = _mm_mul_ps(va, vb);
            let lo = _mm_cvtps_pd(prod);
            let hi = _mm_cvtps_pd(_mm_movehl_ps(prod, prod));
            acc = _mm_add_pd(acc, _mm_add_pd(lo, hi));
        }
        i += 4;
    }
    let mut tmp = [0.0f64; 2];
    unsafe { _mm_storeu_pd(tmp.as_mut_ptr(), acc) };
    tmp[0] + tmp[1] + scalar::dot_f32(&a[i..n], &b[i..n])
}

fn add_i64_avx2_entry(a: &[i64], b: &[i64], out: &mut [i64]) {
    unsafe { add_i64_avx2(a, b, out) }
}
fn sub_i64_avx2_entry(a: &[i64], b: &[i64], out: &mut [i64]) {
    unsafe { sub_i64_avx2(a, b, out) }
}
fn add_f64_avx2_entry(a: &[f64], b: &[f64], out: &mut [f64]) {
    unsafe { add_f64_avx2(a, b, out) }
}
fn sub_f64_avx2_entry(a: &[f64], b: &[f64], out: &mut [f64]) {
    unsafe { sub_f64_avx2(a, b, out) }
}
fn mul_f64_avx2_entry(a: &[f64], b: &[f64], out: &mut [f64]) {
    unsafe { mul_f64_avx2(a, b, out) }
}
fn filter_i64_param_avx2_entry(vals: &[i64], op: CmpKind, param: i64, out_idx: &mut Vec<u16>) {
    unsafe { filter_i64_param_avx2(vals, op, param, out_idx) }
}
fn filter_i64_param_bitmap_avx2_entry(
    vals: &[i64],
    op: CmpKind,
    param: i64,
    out_words: &mut [u64],
) {
    unsafe { filter_i64_param_bitmap_avx2(vals, op, param, out_words) }
}
fn bitmap_and_avx2_entry(dst: &mut [u64], src: &[u64]) {
    unsafe { bitmap_and_avx2(dst, src) }
}
fn bitmap_or_avx2_entry(dst: &mut [u64], src: &[u64]) {
    unsafe { bitmap_or_avx2(dst, src) }
}
fn sum_i64_avx2_entry(vals: &[i64]) -> i64 {
    unsafe { sum_i64_avx2(vals) }
}
fn dot_f32_avx2_entry(a: &[f32], b: &[f32]) -> f64 {
    unsafe { dot_f32_avx2(a, b) }
}
fn euclidean_f32_avx2_entry(a: &[f32], b: &[f32]) -> f64 {
    unsafe { euclidean_f32_avx2(a, b) }
}
fn cosine_f32_avx2_entry(a: &[f32], b: &[f32]) -> f64 {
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
unsafe fn cmp_mask4_avx2(v: __m256i, p: __m256i, op: CmpKind) -> u32 {
    let all_ones = _mm256_set1_epi64x(-1);
    let cmp = match op {
        CmpKind::Eq => _mm256_cmpeq_epi64(v, p),
        CmpKind::Ne => _mm256_xor_si256(_mm256_cmpeq_epi64(v, p), all_ones),
        CmpKind::Gt => _mm256_cmpgt_epi64(v, p),
        CmpKind::Le => _mm256_xor_si256(_mm256_cmpgt_epi64(v, p), all_ones),
        CmpKind::Lt => _mm256_cmpgt_epi64(p, v),
        CmpKind::Ge => _mm256_xor_si256(_mm256_cmpgt_epi64(p, v), all_ones),
    };
    _mm256_movemask_pd(_mm256_castsi256_pd(cmp)) as u32
}

#[target_feature(enable = "avx2")]
unsafe fn filter_i64_param_avx2(vals: &[i64], op: CmpKind, param: i64, out_idx: &mut Vec<u16>) {
    out_idx.clear();
    let n = vals.len();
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
    for (tail_off, &v) in vals[i..n].iter().enumerate() {
        let hit = match op {
            CmpKind::Eq => v == param,
            CmpKind::Ne => v != param,
            CmpKind::Lt => v < param,
            CmpKind::Le => v <= param,
            CmpKind::Gt => v > param,
            CmpKind::Ge => v >= param,
        };
        if hit {
            out_idx.push((i + tail_off) as u16);
        }
    }
}

#[target_feature(enable = "avx2")]
unsafe fn filter_i64_param_bitmap_avx2(
    vals: &[i64],
    op: CmpKind,
    param: i64,
    out_words: &mut [u64],
) {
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
    for (tail_off, &v) in vals[i..n].iter().enumerate() {
        let idx = i + tail_off;
        let w = idx / 64;
        if w >= out_words.len() {
            break;
        }
        let hit = match op {
            CmpKind::Eq => v == param,
            CmpKind::Ne => v != param,
            CmpKind::Lt => v < param,
            CmpKind::Le => v <= param,
            CmpKind::Gt => v > param,
            CmpKind::Ge => v >= param,
        };
        if hit {
            out_words[w] |= 1u64 << (idx % 64);
        }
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
            let a_hi = _mm256_cvtps_pd(_mm256_extractf128_ps(va, 1));
            let b_hi = _mm256_cvtps_pd(_mm256_extractf128_ps(vb, 1));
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
                _mm256_cvtps_pd(_mm256_extractf128_ps(va, 1)),
                _mm256_cvtps_pd(_mm256_extractf128_ps(vb, 1)),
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
    while i + 4 <= n {
        unsafe {
            let va = _mm256_cvtps_pd(_mm_loadu_ps(a.as_ptr().add(i)));
            let vb = _mm256_cvtps_pd(_mm_loadu_ps(b.as_ptr().add(i)));
            dot = _mm256_add_pd(dot, _mm256_mul_pd(va, vb));
            na = _mm256_add_pd(na, _mm256_mul_pd(va, va));
            nb = _mm256_add_pd(nb, _mm256_mul_pd(vb, vb));
        }
        i += 4;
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

fn add_i64_avx512_entry(a: &[i64], b: &[i64], out: &mut [i64]) {
    unsafe { add_i64_avx512(a, b, out) }
}
fn sub_i64_avx512_entry(a: &[i64], b: &[i64], out: &mut [i64]) {
    unsafe { sub_i64_avx512(a, b, out) }
}
fn add_f64_avx512_entry(a: &[f64], b: &[f64], out: &mut [f64]) {
    unsafe { add_f64_avx512(a, b, out) }
}
fn sub_f64_avx512_entry(a: &[f64], b: &[f64], out: &mut [f64]) {
    unsafe { sub_f64_avx512(a, b, out) }
}
fn mul_f64_avx512_entry(a: &[f64], b: &[f64], out: &mut [f64]) {
    unsafe { mul_f64_avx512(a, b, out) }
}
fn filter_i64_param_bitmap_avx512_entry(
    vals: &[i64],
    op: CmpKind,
    param: i64,
    out_words: &mut [u64],
) {
    unsafe { filter_i64_param_bitmap_avx512(vals, op, param, out_words) }
}
fn sum_i64_avx512_entry(vals: &[i64]) -> i64 {
    unsafe { sum_i64_avx512(vals) }
}
fn dot_f32_avx512_entry(a: &[f32], b: &[f32]) -> f64 {
    unsafe { dot_f32_avx512(a, b) }
}

#[target_feature(enable = "avx512f")]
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

#[target_feature(enable = "avx512f")]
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

#[target_feature(enable = "avx512f")]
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

#[target_feature(enable = "avx512f")]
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

#[target_feature(enable = "avx512f")]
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

#[target_feature(enable = "avx512f")]
unsafe fn filter_i64_param_bitmap_avx512(
    vals: &[i64],
    op: CmpKind,
    param: i64,
    out_words: &mut [u64],
) {
    for w in out_words.iter_mut() {
        *w = 0;
    }
    let n = vals.len();
    let vp = _mm512_set1_epi64(param);
    let mut i = 0usize;
    while i + 8 <= n && (i / 64) < out_words.len() {
        let mask: u8 = unsafe {
            let v = _mm512_loadu_si512(vals.as_ptr().add(i).cast::<__m512i>());
            match op {
                CmpKind::Eq => _mm512_cmpeq_epi64_mask(v, vp),
                CmpKind::Ne => _mm512_cmpneq_epi64_mask(v, vp),
                CmpKind::Lt => _mm512_cmplt_epi64_mask(v, vp),
                CmpKind::Le => _mm512_cmple_epi64_mask(v, vp),
                CmpKind::Gt => _mm512_cmpgt_epi64_mask(v, vp),
                CmpKind::Ge => _mm512_cmpge_epi64_mask(v, vp),
            }
        };
        out_words[i / 64] |= u64::from(mask) << (i % 64);
        i += 8;
    }
    for (tail_off, &v) in vals[i..n].iter().enumerate() {
        let idx = i + tail_off;
        let w = idx / 64;
        if w >= out_words.len() {
            break;
        }
        let hit = match op {
            CmpKind::Eq => v == param,
            CmpKind::Ne => v != param,
            CmpKind::Lt => v < param,
            CmpKind::Le => v <= param,
            CmpKind::Gt => v > param,
            CmpKind::Ge => v >= param,
        };
        if hit {
            out_words[w] |= 1u64 << (idx % 64);
        }
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn sum_i64_avx512(vals: &[i64]) -> i64 {
    let n = vals.len();
    let mut i = 0;
    let mut acc = _mm512_setzero_si512();
    while i + 8 <= n {
        unsafe {
            let v = _mm512_loadu_si512(vals.as_ptr().add(i).cast::<__m512i>());
            acc = _mm512_add_epi64(acc, v);
        }
        i += 8;
    }
    let mut tmp = [0i64; 8];
    unsafe { _mm512_storeu_si512(tmp.as_mut_ptr().cast::<__m512i>(), acc) };
    tmp.into_iter()
        .fold(0i64, i64::wrapping_add)
        .wrapping_add(scalar::sum_i64(&vals[i..n]))
}

#[target_feature(enable = "avx512f")]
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
