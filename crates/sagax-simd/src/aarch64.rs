//! aarch64 NEON 128-bit SIMD implementations across all primitives.

use core::arch::aarch64::*;

use sagax_core::SimdTier;

use crate::{CmpKind, SimdTable, scalar};

/// Construct the aarch64 NEON primitive table.
pub fn neon_table() -> SimdTable {
    SimdTable {
        tier: SimdTier::Neon,
        add_i64: add_i64_neon,
        sub_i64: sub_i64_neon,
        mul_i64: scalar::mul_i64,
        checked_add_i64: scalar::checked_add_i64,
        checked_sub_i64: scalar::checked_sub_i64,
        checked_mul_i64: scalar::checked_mul_i64,
        add_f64: add_f64_neon,
        sub_f64: sub_f64_neon,
        mul_f64: mul_f64_neon,
        filter_i64_param: filter_i64_param_neon,
        filter_f64_param: filter_f64_param_neon,
        filter_i64_param_bitmap: filter_i64_param_bitmap_neon,
        filter_f64_param_bitmap: filter_f64_param_bitmap_neon,
        filter_i64_col: filter_i64_col_neon,
        filter_f64_col: filter_f64_col_neon,
        filter_i64_selected: scalar::filter_i64_selected,
        filter_f64_selected: scalar::filter_f64_selected,
        bitmap_and: bitmap_and_neon,
        bitmap_or: bitmap_or_neon,
        sum_i64: sum_i64_neon,
        min_i64: min_i64_neon,
        max_i64: max_i64_neon,
        sum_f64: sum_f64_neon,
        min_f64: scalar::min_f64,
        max_f64: scalar::max_f64,
        dot_f32: dot_f32_neon,
        euclidean_f32: euclidean_f32_neon,
        cosine_f32: cosine_f32_neon,
        hash_i64: hash_i64_entry,
        hash_f64: hash_f64_entry,
        hash_ts: hash_ts_entry,
        hash_bool: hash_bool_entry,
        hash_view: hash_view_entry,
    }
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

#[inline]
unsafe fn cmp2_i64_mask_neon(va: int64x2_t, vb: int64x2_t, op: CmpKind) -> u64 {
    let cmp = unsafe {
        match op {
            CmpKind::Eq => vceqq_s64(va, vb),
            CmpKind::Ne => {
                vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64(vceqq_s64(va, vb))))
            }
            CmpKind::Lt => vcltq_s64(va, vb),
            CmpKind::Le => vcleq_s64(va, vb),
            CmpKind::Gt => vcgtq_s64(va, vb),
            CmpKind::Ge => vcgeq_s64(va, vb),
        }
    };
    let l0 = u64::from(unsafe { vgetq_lane_u64(cmp, 0) } != 0);
    let l1 = u64::from(unsafe { vgetq_lane_u64(cmp, 1) } != 0);
    l0 | (l1 << 1)
}

fn filter_i64_param_neon(vals: &[i64], op: CmpKind, param: i64, out_idx: &mut Vec<u16>) {
    dispatch_cmp!(op, filter_i64_param_neon_k(vals, param, out_idx))
}

fn filter_i64_param_neon_k<const OP: u8>(vals: &[i64], param: i64, out_idx: &mut Vec<u16>) {
    let op = const { CmpKind::from_u8(OP) };
    out_idx.clear();
    let n = vals.len().min(u16::MAX as usize);
    let vp = unsafe { vdupq_n_s64(param) };
    let mut i = 0usize;
    while i + 2 <= n {
        let mask = unsafe { cmp2_i64_mask_neon(vld1q_s64(vals.as_ptr().add(i)), vp, op) };
        if (mask & 1) != 0 {
            out_idx.push(i as u16);
        }
        if (mask & 2) != 0 {
            out_idx.push((i + 1) as u16);
        }
        i += 2;
    }
    if i < n {
        scalar::append_i64_param(&vals[..n], i, op, param, out_idx);
    }
}

fn filter_i64_param_bitmap_neon(vals: &[i64], op: CmpKind, param: i64, out_words: &mut [u64]) {
    dispatch_cmp!(op, filter_i64_param_bitmap_neon_k(vals, param, out_words))
}

fn filter_i64_param_bitmap_neon_k<const OP: u8>(vals: &[i64], param: i64, out_words: &mut [u64]) {
    let op = const { CmpKind::from_u8(OP) };
    for w in out_words.iter_mut() {
        *w = 0;
    }
    let n = vals.len();
    let vp = unsafe { vdupq_n_s64(param) };
    let mut i = 0usize;
    while i + 2 <= n && (i / 64) < out_words.len() {
        let mask = unsafe { cmp2_i64_mask_neon(vld1q_s64(vals.as_ptr().add(i)), vp, op) };
        out_words[i / 64] |= mask << (i % 64);
        i += 2;
    }
    if i < vals.len() {
        scalar::or_i64_param_bits(vals, i, op, param, out_words);
    }
}

fn filter_i64_col_neon(a: &[i64], op: CmpKind, b: &[i64], out_idx: &mut Vec<u16>) {
    dispatch_cmp!(op, filter_i64_col_neon_k(a, b, out_idx))
}

fn filter_i64_col_neon_k<const OP: u8>(a: &[i64], b: &[i64], out_idx: &mut Vec<u16>) {
    let op = const { CmpKind::from_u8(OP) };
    out_idx.clear();
    let n = a.len().min(b.len()).min(u16::MAX as usize);
    let mut i = 0usize;
    while i + 2 <= n {
        let mask = unsafe {
            cmp2_i64_mask_neon(
                vld1q_s64(a.as_ptr().add(i)),
                vld1q_s64(b.as_ptr().add(i)),
                op,
            )
        };
        if (mask & 1) != 0 {
            out_idx.push(i as u16);
        }
        if (mask & 2) != 0 {
            out_idx.push((i + 1) as u16);
        }
        i += 2;
    }
    if i < n {
        scalar::append_i64_col(&a[..n], &b[..n], i, op, out_idx);
    }
}

fn filter_f64_param_neon(vals: &[f64], op: CmpKind, param: f64, out_idx: &mut Vec<u16>) {
    dispatch_cmp!(op, filter_f64_param_neon_k(vals, param, out_idx))
}

fn filter_f64_param_neon_k<const OP: u8>(vals: &[f64], param: f64, out_idx: &mut Vec<u16>) {
    let op = const { CmpKind::from_u8(OP) };
    if param.is_nan() {
        scalar::filter_f64_param(vals, op, param, out_idx);
        return;
    }
    out_idx.clear();
    let n = vals.len().min(u16::MAX as usize);
    let vp = unsafe { vdupq_n_f64(param) };
    let mut i = 0usize;
    while i + 2 <= n {
        let cmp = unsafe {
            let va = vld1q_f64(vals.as_ptr().add(i));
            match op {
                CmpKind::Eq => vceqq_f64(va, vp),
                CmpKind::Ne => {
                    vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64(vceqq_f64(va, vp))))
                }
                CmpKind::Lt => vcltq_f64(va, vp),
                CmpKind::Le => vcleq_f64(va, vp),
                CmpKind::Gt => vcgtq_f64(va, vp),
                CmpKind::Ge => vcgeq_f64(va, vp),
            }
        };
        let mut mask = unsafe {
            u32::from(vgetq_lane_u64(cmp, 0) != 0) | (u32::from(vgetq_lane_u64(cmp, 1) != 0) << 1)
        };
        let nan = u32::from(vals[i].is_nan()) | (u32::from(vals[i + 1].is_nan()) << 1);
        if nan != 0 {
            mask = scalar::fix_f64_lanes(mask, nan, |l| vals[i + l], |_| param, op);
        }
        for lane in 0..2 {
            if (mask & (1 << lane)) != 0 {
                out_idx.push((i + lane) as u16);
            }
        }
        i += 2;
    }
    if i < n {
        scalar::append_f64_param(&vals[..n], i, op, param, out_idx);
    }
}

fn filter_f64_param_bitmap_neon(vals: &[f64], op: CmpKind, param: f64, out_words: &mut [u64]) {
    scalar::filter_f64_param_bitmap(vals, op, param, out_words);
}

fn filter_f64_col_neon(a: &[f64], op: CmpKind, b: &[f64], out_idx: &mut Vec<u16>) {
    scalar::filter_f64_col(a, op, b, out_idx);
}

fn bitmap_and_neon(dst: &mut [u64], src: &[u64]) {
    let n = dst.len().min(src.len());
    let mut i = 0;
    while i + 2 <= n {
        unsafe {
            let a = vld1q_u64(dst.as_ptr().add(i));
            let b = vld1q_u64(src.as_ptr().add(i));
            vst1q_u64(dst.as_mut_ptr().add(i), vandq_u64(a, b));
        }
        i += 2;
    }
    scalar::bitmap_and(&mut dst[i..n], &src[i..n]);
}

fn bitmap_or_neon(dst: &mut [u64], src: &[u64]) {
    let n = dst.len().min(src.len());
    let mut i = 0;
    while i + 2 <= n {
        unsafe {
            let a = vld1q_u64(dst.as_ptr().add(i));
            let b = vld1q_u64(src.as_ptr().add(i));
            vst1q_u64(dst.as_mut_ptr().add(i), vorrq_u64(a, b));
        }
        i += 2;
    }
    scalar::bitmap_or(&mut dst[i..n], &src[i..n]);
}

fn sum_i64_neon(vals: &[i64]) -> i64 {
    let mut acc = unsafe { vdupq_n_s64(0) };
    let mut i = 0;
    while i + 2 <= vals.len() {
        unsafe {
            acc = vaddq_s64(acc, vld1q_s64(vals.as_ptr().add(i)));
        }
        i += 2;
    }
    let s = unsafe { vaddvq_s64(acc) };
    s.wrapping_add(scalar::sum_i64(&vals[i..]))
}

fn min_i64_neon(vals: &[i64]) -> Option<i64> {
    if vals.len() < 2 {
        return scalar::min_i64(vals);
    }
    let mut acc = unsafe { vld1q_s64(vals.as_ptr()) };
    let mut i = 2;
    while i + 2 <= vals.len() {
        unsafe {
            let v = vld1q_s64(vals.as_ptr().add(i));
            let lt = vcltq_s64(v, acc);
            acc = vbslq_s64(lt, v, acc);
        }
        i += 2;
    }
    let mut best = unsafe { vgetq_lane_s64(acc, 0).min(vgetq_lane_s64(acc, 1)) };
    for &v in &vals[i..] {
        best = best.min(v);
    }
    Some(best)
}

fn max_i64_neon(vals: &[i64]) -> Option<i64> {
    if vals.len() < 2 {
        return scalar::max_i64(vals);
    }
    let mut acc = unsafe { vld1q_s64(vals.as_ptr()) };
    let mut i = 2;
    while i + 2 <= vals.len() {
        unsafe {
            let v = vld1q_s64(vals.as_ptr().add(i));
            let gt = vcgtq_s64(v, acc);
            acc = vbslq_s64(gt, v, acc);
        }
        i += 2;
    }
    let mut best = unsafe { vgetq_lane_s64(acc, 0).max(vgetq_lane_s64(acc, 1)) };
    for &v in &vals[i..] {
        best = best.max(v);
    }
    Some(best)
}

fn sum_f64_neon(vals: &[f64]) -> f64 {
    let mut acc = unsafe { vdupq_n_f64(0.0) };
    let mut i = 0;
    while i + 2 <= vals.len() {
        unsafe {
            acc = vaddq_f64(acc, vld1q_f64(vals.as_ptr().add(i)));
        }
        i += 2;
    }
    let s = unsafe { vaddvq_f64(acc) };
    s + scalar::sum_f64(&vals[i..])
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
    unsafe { vaddvq_f64(acc) + scalar::dot_f32(&a[i..n], &b[i..n]) }
}

fn euclidean_f32_neon(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let mut i = 0;
    let mut acc = unsafe { vdupq_n_f64(0.0) };
    while i + 4 <= n {
        unsafe {
            let va = vld1q_f32(a.as_ptr().add(i));
            let vb = vld1q_f32(b.as_ptr().add(i));
            let d_lo = vsubq_f64(
                vcvt_f64_f32(vget_low_f32(va)),
                vcvt_f64_f32(vget_low_f32(vb)),
            );
            let d_hi = vsubq_f64(
                vcvt_f64_f32(vget_high_f32(va)),
                vcvt_f64_f32(vget_high_f32(vb)),
            );
            acc = vaddq_f64(acc, vaddq_f64(vmulq_f64(d_lo, d_lo), vmulq_f64(d_hi, d_hi)));
        }
        i += 4;
    }
    let mut sq = unsafe { vaddvq_f64(acc) };
    for (&x, &y) in a[i..n].iter().zip(b[i..n].iter()) {
        let d = f64::from(x) - f64::from(y);
        sq += d * d;
    }
    sq.sqrt()
}

fn cosine_f32_neon(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let mut i = 0;
    let mut dot = unsafe { vdupq_n_f64(0.0) };
    let mut na = unsafe { vdupq_n_f64(0.0) };
    let mut nb = unsafe { vdupq_n_f64(0.0) };
    while i + 2 <= n {
        unsafe {
            let va = vcvt_f64_f32(vld1_f32(a.as_ptr().add(i)));
            let vb = vcvt_f64_f32(vld1_f32(b.as_ptr().add(i)));
            dot = vaddq_f64(dot, vmulq_f64(va, vb));
            na = vaddq_f64(na, vmulq_f64(va, va));
            nb = vaddq_f64(nb, vmulq_f64(vb, vb));
        }
        i += 2;
    }
    let mut s_dot = unsafe { vaddvq_f64(dot) };
    let mut s_na = unsafe { vaddvq_f64(na) };
    let mut s_nb = unsafe { vaddvq_f64(nb) };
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

crate::hash::hash_entries!(mum_xor_neon, hash_i64_entry, hash_f64_entry, hash_ts_entry, hash_bool_entry, hash_view_entry);

/// `a[i] = mum_xor(a[i], b[i])`: the 64x64 to 128 bit product of each pair folded to 64 bits,
/// from 32x32 to 64 bit partial products.
///
/// # Safety
/// Always safe on aarch64 (NEON is baseline); `unsafe` only to match the shared kernel type.
unsafe fn mum_xor_neon(a: &mut [u64], b: &[u64]) {
    let n = a.len().min(b.len());
    let mut i = 0;
    while i + 2 <= n {
        unsafe {
            let va = vld1q_u64(a.as_ptr().add(i));
            let vb = vld1q_u64(b.as_ptr().add(i));
            let mask = vdupq_n_u64(0xffff_ffff);
            let (a_lo, a_hi) = (vmovn_u64(va), vshrn_n_u64::<32>(va));
            let (b_lo, b_hi) = (vmovn_u64(vb), vshrn_n_u64::<32>(vb));
            let p00 = vmull_u32(a_lo, b_lo);
            let p01 = vmull_u32(a_lo, b_hi);
            let p10 = vmull_u32(a_hi, b_lo);
            let p11 = vmull_u32(a_hi, b_hi);
            let mid = vaddq_u64(
                vaddq_u64(vshrq_n_u64::<32>(p00), vandq_u64(p01, mask)),
                vandq_u64(p10, mask),
            );
            let lo = vaddq_u64(p00, vshlq_n_u64::<32>(vaddq_u64(p01, p10)));
            let hi = vaddq_u64(
                vaddq_u64(p11, vshrq_n_u64::<32>(p01)),
                vaddq_u64(vshrq_n_u64::<32>(p10), vshrq_n_u64::<32>(mid)),
            );
            vst1q_u64(a.as_mut_ptr().add(i), veorq_u64(lo, hi));
        }
        i += 2;
    }
    for (x, &y) in a[i..n].iter_mut().zip(&b[i..n]) {
        *x = sagax_core::hash::mum_xor(*x, y);
    }
}
