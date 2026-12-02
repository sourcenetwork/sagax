//! aarch64 NEON SIMD implementations.

use core::arch::aarch64::*;

use sagax_core::SimdTier;

use crate::{SimdTable, scalar};

/// Construct the aarch64 NEON primitive table.
pub fn neon_table() -> SimdTable {
    let mut t = scalar::scalar_table();
    t.tier = SimdTier::Neon;
    t.add_i64 = add_i64_neon;
    t.sub_i64 = sub_i64_neon;
    t.add_f64 = add_f64_neon;
    t.sub_f64 = sub_f64_neon;
    t.mul_f64 = mul_f64_neon;
    t.dot_f32 = dot_f32_neon;
    t
}

fn add_i64_neon(a: &[i64], b: &[i64], out: &mut [i64]) {
    let n = a.len().min(b.len()).min(out.len());
    let mut i = 0;
    while i + 2 <= n {
        unsafe {
            let va = vld1q_s64(a.as_ptr().add(i));
            let vb = vld1q_s64(b.as_ptr().add(i));
            vst1q_s64(out.as_mut_ptr().add(i), vaddq_s64(va, vb));
        }
        i += 2;
    }
    scalar::add_i64(&a[i..n], &b[i..n], &mut out[i..n]);
}

fn sub_i64_neon(a: &[i64], b: &[i64], out: &mut [i64]) {
    let n = a.len().min(b.len()).min(out.len());
    let mut i = 0;
    while i + 2 <= n {
        unsafe {
            let va = vld1q_s64(a.as_ptr().add(i));
            let vb = vld1q_s64(b.as_ptr().add(i));
            vst1q_s64(out.as_mut_ptr().add(i), vsubq_s64(va, vb));
        }
        i += 2;
    }
    scalar::sub_i64(&a[i..n], &b[i..n], &mut out[i..n]);
}

fn add_f64_neon(a: &[f64], b: &[f64], out: &mut [f64]) {
    let n = a.len().min(b.len()).min(out.len());
    let mut i = 0;
    while i + 2 <= n {
        unsafe {
            let va = vld1q_f64(a.as_ptr().add(i));
            let vb = vld1q_f64(b.as_ptr().add(i));
            vst1q_f64(out.as_mut_ptr().add(i), vaddq_f64(va, vb));
        }
        i += 2;
    }
    scalar::add_f64(&a[i..n], &b[i..n], &mut out[i..n]);
}

fn sub_f64_neon(a: &[f64], b: &[f64], out: &mut [f64]) {
    let n = a.len().min(b.len()).min(out.len());
    let mut i = 0;
    while i + 2 <= n {
        unsafe {
            let va = vld1q_f64(a.as_ptr().add(i));
            let vb = vld1q_f64(b.as_ptr().add(i));
            vst1q_f64(out.as_mut_ptr().add(i), vsubq_f64(va, vb));
        }
        i += 2;
    }
    scalar::sub_f64(&a[i..n], &b[i..n], &mut out[i..n]);
}

fn mul_f64_neon(a: &[f64], b: &[f64], out: &mut [f64]) {
    let n = a.len().min(b.len()).min(out.len());
    let mut i = 0;
    while i + 2 <= n {
        unsafe {
            let va = vld1q_f64(a.as_ptr().add(i));
            let vb = vld1q_f64(b.as_ptr().add(i));
            vst1q_f64(out.as_mut_ptr().add(i), vmulq_f64(va, vb));
        }
        i += 2;
    }
    scalar::mul_f64(&a[i..n], &b[i..n], &mut out[i..n]);
}

fn dot_f32_neon(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let mut i = 0;
    let mut acc = unsafe { vdupq_n_f64(0.0) };
    while i + 4 <= n {
        unsafe {
            let va = vld1q_f32(a.as_ptr().add(i));
            let vb = vld1q_f32(b.as_ptr().add(i));
            let lo = vmulq_f64(
                vcvt_f64_f32(vget_low_f32(va)),
                vcvt_f64_f32(vget_low_f32(vb)),
            );
            let hi = vmulq_f64(
                vcvt_f64_f32(vget_high_f32(va)),
                vcvt_f64_f32(vget_high_f32(vb)),
            );
            acc = vaddq_f64(acc, vaddq_f64(lo, hi));
        }
        i += 4;
    }
    let mut tmp = [0.0f64; 2];
    unsafe { vst1q_f64(tmp.as_mut_ptr(), acc) };
    tmp[0] + tmp[1] + scalar::dot_f32(&a[i..n], &b[i..n])
}
