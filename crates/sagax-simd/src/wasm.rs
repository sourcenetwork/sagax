//! WebAssembly `simd128` implementations across all primitives.

use core::arch::wasm32::*;

use sagax_core::{Result, SagaxError, SimdTier};

use crate::{CmpKind, SimdTable, scalar};

/// Construct the wasm32 `simd128` primitive table.
pub fn simd128_table() -> SimdTable {
    SimdTable {
        tier: SimdTier::Simd128,
        add_i64: add_i64_wasm,
        sub_i64: sub_i64_wasm,
        mul_i64: mul_i64_wasm,
        checked_add_i64: checked_add_i64_wasm,
        checked_sub_i64: checked_sub_i64_wasm,
        checked_mul_i64: scalar::checked_mul_i64,
        add_f64: add_f64_wasm,
        sub_f64: sub_f64_wasm,
        mul_f64: mul_f64_wasm,
        filter_i64_param: filter_i64_param_wasm,
        filter_f64_param: filter_f64_param_wasm,
        filter_i64_param_bitmap: filter_i64_param_bitmap_wasm,
        filter_f64_param_bitmap: filter_f64_param_bitmap_wasm,
        filter_i64_col: filter_i64_col_wasm,
        filter_f64_col: filter_f64_col_wasm,
        filter_i64_selected: scalar::filter_i64_selected,
        filter_f64_selected: scalar::filter_f64_selected,
        bitmap_and: bitmap_and_wasm,
        bitmap_or: bitmap_or_wasm,
        sum_i64: sum_i64_wasm,
        min_i64: min_i64_wasm,
        max_i64: max_i64_wasm,
        sum_f64: sum_f64_wasm,
        min_f64: scalar::min_f64,
        max_f64: scalar::max_f64,
        dot_f32: dot_f32_wasm,
        euclidean_f32: euclidean_f32_wasm,
        cosine_f32: cosine_f32_wasm,
        hash_i64: hash_i64_entry,
        hash_f64: hash_f64_entry,
        hash_ts: hash_ts_entry,
        hash_bool: hash_bool_entry,
        hash_view: hash_view_entry,
    }
}

fn add_i64_wasm(a: &[i64], b: &[i64], out: &mut [i64]) {
    let n = a.len().min(b.len()).min(out.len());
    let mut i = 0;
    while i + 2 <= n {
        unsafe {
            let va = v128_load(a.as_ptr().add(i).cast::<v128>());
            let vb = v128_load(b.as_ptr().add(i).cast::<v128>());
            v128_store(out.as_mut_ptr().add(i).cast::<v128>(), i64x2_add(va, vb));
        }
        i += 2;
    }
    scalar::add_i64(&a[i..n], &b[i..n], &mut out[i..n]);
}

fn sub_i64_wasm(a: &[i64], b: &[i64], out: &mut [i64]) {
    let n = a.len().min(b.len()).min(out.len());
    let mut i = 0;
    while i + 2 <= n {
        unsafe {
            let va = v128_load(a.as_ptr().add(i).cast::<v128>());
            let vb = v128_load(b.as_ptr().add(i).cast::<v128>());
            v128_store(out.as_mut_ptr().add(i).cast::<v128>(), i64x2_sub(va, vb));
        }
        i += 2;
    }
    scalar::sub_i64(&a[i..n], &b[i..n], &mut out[i..n]);
}

fn mul_i64_wasm(a: &[i64], b: &[i64], out: &mut [i64]) {
    let n = a.len().min(b.len()).min(out.len());
    let mut i = 0;
    while i + 2 <= n {
        unsafe {
            let va = v128_load(a.as_ptr().add(i).cast::<v128>());
            let vb = v128_load(b.as_ptr().add(i).cast::<v128>());
            v128_store(out.as_mut_ptr().add(i).cast::<v128>(), i64x2_mul(va, vb));
        }
        i += 2;
    }
    scalar::mul_i64(&a[i..n], &b[i..n], &mut out[i..n]);
}

fn checked_add_i64_wasm(a: &[i64], b: &[i64], out: &mut [i64]) -> Result<()> {
    let n = a.len().min(b.len()).min(out.len());
    let mut i = 0;
    while i + 2 <= n {
        let ovf = unsafe {
            let va = v128_load(a.as_ptr().add(i).cast::<v128>());
            let vb = v128_load(b.as_ptr().add(i).cast::<v128>());
            let sum = i64x2_add(va, vb);
            v128_store(out.as_mut_ptr().add(i).cast::<v128>(), sum);
            let s = v128_and(v128_xor(va, sum), v128_xor(vb, sum));
            i64x2_bitmask(s)
        };
        if ovf != 0 {
            return Err(SagaxError::Execution("integer add overflow".to_owned()));
        }
        i += 2;
    }
    scalar::checked_add_i64(&a[i..n], &b[i..n], &mut out[i..n])
}

fn checked_sub_i64_wasm(a: &[i64], b: &[i64], out: &mut [i64]) -> Result<()> {
    let n = a.len().min(b.len()).min(out.len());
    let mut i = 0;
    while i + 2 <= n {
        let ovf = unsafe {
            let va = v128_load(a.as_ptr().add(i).cast::<v128>());
            let vb = v128_load(b.as_ptr().add(i).cast::<v128>());
            let diff = i64x2_sub(va, vb);
            v128_store(out.as_mut_ptr().add(i).cast::<v128>(), diff);
            let s = v128_and(v128_xor(va, vb), v128_xor(va, diff));
            i64x2_bitmask(s)
        };
        if ovf != 0 {
            return Err(SagaxError::Execution("integer sub overflow".to_owned()));
        }
        i += 2;
    }
    scalar::checked_sub_i64(&a[i..n], &b[i..n], &mut out[i..n])
}

fn add_f64_wasm(a: &[f64], b: &[f64], out: &mut [f64]) {
    let n = a.len().min(b.len()).min(out.len());
    let mut i = 0;
    while i + 2 <= n {
        unsafe {
            let va = v128_load(a.as_ptr().add(i).cast::<v128>());
            let vb = v128_load(b.as_ptr().add(i).cast::<v128>());
            v128_store(out.as_mut_ptr().add(i).cast::<v128>(), f64x2_add(va, vb));
        }
        i += 2;
    }
    scalar::add_f64(&a[i..n], &b[i..n], &mut out[i..n]);
}

fn sub_f64_wasm(a: &[f64], b: &[f64], out: &mut [f64]) {
    let n = a.len().min(b.len()).min(out.len());
    let mut i = 0;
    while i + 2 <= n {
        unsafe {
            let va = v128_load(a.as_ptr().add(i).cast::<v128>());
            let vb = v128_load(b.as_ptr().add(i).cast::<v128>());
            v128_store(out.as_mut_ptr().add(i).cast::<v128>(), f64x2_sub(va, vb));
        }
        i += 2;
    }
    scalar::sub_f64(&a[i..n], &b[i..n], &mut out[i..n]);
}

fn mul_f64_wasm(a: &[f64], b: &[f64], out: &mut [f64]) {
    let n = a.len().min(b.len()).min(out.len());
    let mut i = 0;
    while i + 2 <= n {
        unsafe {
            let va = v128_load(a.as_ptr().add(i).cast::<v128>());
            let vb = v128_load(b.as_ptr().add(i).cast::<v128>());
            v128_store(out.as_mut_ptr().add(i).cast::<v128>(), f64x2_mul(va, vb));
        }
        i += 2;
    }
    scalar::mul_f64(&a[i..n], &b[i..n], &mut out[i..n]);
}

#[inline]
fn cmp2_i64_mask_wasm(va: v128, vb: v128, op: CmpKind) -> u8 {
    let cmp = match op {
        CmpKind::Eq => i64x2_eq(va, vb),
        CmpKind::Ne => i64x2_ne(va, vb),
        CmpKind::Lt => i64x2_lt(va, vb),
        CmpKind::Le => i64x2_le(va, vb),
        CmpKind::Gt => i64x2_gt(va, vb),
        CmpKind::Ge => i64x2_ge(va, vb),
    };
    i64x2_bitmask(cmp)
}

fn filter_i64_param_wasm(vals: &[i64], op: CmpKind, param: i64, out_idx: &mut Vec<u16>) {
    dispatch_cmp!(op, filter_i64_param_wasm_k(vals, param, out_idx))
}

fn filter_i64_param_wasm_k<const OP: u8>(vals: &[i64], param: i64, out_idx: &mut Vec<u16>) {
    let op = const { CmpKind::from_u8(OP) };
    out_idx.clear();
    let n = vals.len().min(u16::MAX as usize);
    let vp = i64x2_splat(param);
    let mut i = 0;
    while i + 2 <= n {
        let mask = cmp2_i64_mask_wasm(
            unsafe { v128_load(vals.as_ptr().add(i).cast::<v128>()) },
            vp,
            op,
        );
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

fn filter_i64_param_bitmap_wasm(vals: &[i64], op: CmpKind, param: i64, out_words: &mut [u64]) {
    dispatch_cmp!(op, filter_i64_param_bitmap_wasm_k(vals, param, out_words))
}

fn filter_i64_param_bitmap_wasm_k<const OP: u8>(vals: &[i64], param: i64, out_words: &mut [u64]) {
    let op = const { CmpKind::from_u8(OP) };
    for w in out_words.iter_mut() {
        *w = 0;
    }
    let n = vals.len();
    let vp = i64x2_splat(param);
    let mut i = 0;
    while i + 2 <= n && (i / 64) < out_words.len() {
        let mask = cmp2_i64_mask_wasm(
            unsafe { v128_load(vals.as_ptr().add(i).cast::<v128>()) },
            vp,
            op,
        );
        out_words[i / 64] |= u64::from(mask) << (i % 64);
        i += 2;
    }
    if i < vals.len() {
        scalar::or_i64_param_bits(vals, i, op, param, out_words);
    }
}

fn filter_i64_col_wasm(a: &[i64], op: CmpKind, b: &[i64], out_idx: &mut Vec<u16>) {
    dispatch_cmp!(op, filter_i64_col_wasm_k(a, b, out_idx))
}

fn filter_i64_col_wasm_k<const OP: u8>(a: &[i64], b: &[i64], out_idx: &mut Vec<u16>) {
    let op = const { CmpKind::from_u8(OP) };
    out_idx.clear();
    let n = a.len().min(b.len()).min(u16::MAX as usize);
    let mut i = 0;
    while i + 2 <= n {
        let mask = cmp2_i64_mask_wasm(
            unsafe { v128_load(a.as_ptr().add(i).cast::<v128>()) },
            unsafe { v128_load(b.as_ptr().add(i).cast::<v128>()) },
            op,
        );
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

fn filter_f64_param_wasm(vals: &[f64], op: CmpKind, param: f64, out_idx: &mut Vec<u16>) {
    dispatch_cmp!(op, filter_f64_param_wasm_k(vals, param, out_idx))
}

fn filter_f64_param_wasm_k<const OP: u8>(vals: &[f64], param: f64, out_idx: &mut Vec<u16>) {
    let op = const { CmpKind::from_u8(OP) };
    if param.is_nan() {
        scalar::filter_f64_param(vals, op, param, out_idx);
        return;
    }
    out_idx.clear();
    let n = vals.len().min(u16::MAX as usize);
    let vp = f64x2_splat(param);
    let mut i = 0;
    while i + 2 <= n {
        let va = unsafe { v128_load(vals.as_ptr().add(i).cast::<v128>()) };
        let nan_mask = i64x2_bitmask(f64x2_ne(va, va));
        let mut mask = i64x2_bitmask(match op {
            CmpKind::Eq => f64x2_eq(va, vp),
            CmpKind::Ne => f64x2_ne(va, vp),
            CmpKind::Lt => f64x2_lt(va, vp),
            CmpKind::Le => f64x2_le(va, vp),
            CmpKind::Gt => f64x2_gt(va, vp),
            CmpKind::Ge => f64x2_ge(va, vp),
        });
        if nan_mask != 0 {
            mask = scalar::fix_f64_lanes(
                u32::from(mask),
                u32::from(nan_mask),
                |l| vals[i + l],
                |_| param,
                op,
            ) as u8;
        }
        if (mask & 1) != 0 {
            out_idx.push(i as u16);
        }
        if (mask & 2) != 0 {
            out_idx.push((i + 1) as u16);
        }
        i += 2;
    }
    if i < n {
        scalar::append_f64_param(&vals[..n], i, op, param, out_idx);
    }
}

fn filter_f64_param_bitmap_wasm(vals: &[f64], op: CmpKind, param: f64, out_words: &mut [u64]) {
    scalar::filter_f64_param_bitmap(vals, op, param, out_words);
}

fn filter_f64_col_wasm(a: &[f64], op: CmpKind, b: &[f64], out_idx: &mut Vec<u16>) {
    scalar::filter_f64_col(a, op, b, out_idx);
}

fn bitmap_and_wasm(dst: &mut [u64], src: &[u64]) {
    let n = dst.len().min(src.len());
    let mut i = 0;
    while i + 2 <= n {
        unsafe {
            let a = v128_load(dst.as_ptr().add(i).cast::<v128>());
            let b = v128_load(src.as_ptr().add(i).cast::<v128>());
            v128_store(dst.as_mut_ptr().add(i).cast::<v128>(), v128_and(a, b));
        }
        i += 2;
    }
    scalar::bitmap_and(&mut dst[i..n], &src[i..n]);
}

fn bitmap_or_wasm(dst: &mut [u64], src: &[u64]) {
    let n = dst.len().min(src.len());
    let mut i = 0;
    while i + 2 <= n {
        unsafe {
            let a = v128_load(dst.as_ptr().add(i).cast::<v128>());
            let b = v128_load(src.as_ptr().add(i).cast::<v128>());
            v128_store(dst.as_mut_ptr().add(i).cast::<v128>(), v128_or(a, b));
        }
        i += 2;
    }
    scalar::bitmap_or(&mut dst[i..n], &src[i..n]);
}

fn sum_i64_wasm(vals: &[i64]) -> i64 {
    let mut acc = i64x2_splat(0);
    let mut i = 0;
    while i + 2 <= vals.len() {
        let v = unsafe { v128_load(vals.as_ptr().add(i).cast::<v128>()) };
        acc = i64x2_add(acc, v);
        i += 2;
    }
    i64x2_extract_lane::<0>(acc)
        .wrapping_add(i64x2_extract_lane::<1>(acc))
        .wrapping_add(scalar::sum_i64(&vals[i..]))
}

fn min_i64_wasm(vals: &[i64]) -> Option<i64> {
    if vals.len() < 2 {
        return scalar::min_i64(vals);
    }
    let mut acc = unsafe { v128_load(vals.as_ptr().cast::<v128>()) };
    let mut i = 2;
    while i + 2 <= vals.len() {
        let v = unsafe { v128_load(vals.as_ptr().add(i).cast::<v128>()) };
        acc = v128_bitselect(v, acc, i64x2_lt(v, acc));
        i += 2;
    }
    let mut best = i64x2_extract_lane::<0>(acc).min(i64x2_extract_lane::<1>(acc));
    for &v in &vals[i..] {
        best = best.min(v);
    }
    Some(best)
}

fn max_i64_wasm(vals: &[i64]) -> Option<i64> {
    if vals.len() < 2 {
        return scalar::max_i64(vals);
    }
    let mut acc = unsafe { v128_load(vals.as_ptr().cast::<v128>()) };
    let mut i = 2;
    while i + 2 <= vals.len() {
        let v = unsafe { v128_load(vals.as_ptr().add(i).cast::<v128>()) };
        acc = v128_bitselect(v, acc, i64x2_gt(v, acc));
        i += 2;
    }
    let mut best = i64x2_extract_lane::<0>(acc).max(i64x2_extract_lane::<1>(acc));
    for &v in &vals[i..] {
        best = best.max(v);
    }
    Some(best)
}

fn sum_f64_wasm(vals: &[f64]) -> f64 {
    let mut acc = f64x2_splat(0.0);
    let mut i = 0;
    while i + 2 <= vals.len() {
        let v = unsafe { v128_load(vals.as_ptr().add(i).cast::<v128>()) };
        acc = f64x2_add(acc, v);
        i += 2;
    }
    f64x2_extract_lane::<0>(acc) + f64x2_extract_lane::<1>(acc) + scalar::sum_f64(&vals[i..])
}

fn dot_f32_wasm(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let mut i = 0;
    let mut acc = f64x2_splat(0.0);
    while i + 4 <= n {
        let va = unsafe { v128_load(a.as_ptr().add(i).cast::<v128>()) };
        let vb = unsafe { v128_load(b.as_ptr().add(i).cast::<v128>()) };
        let a_lo = f64x2_promote_low_f32x4(va);
        let b_lo = f64x2_promote_low_f32x4(vb);
        let a_hi = f64x2_promote_low_f32x4(u32x4_shuffle::<2, 3, 2, 3>(va, va));
        let b_hi = f64x2_promote_low_f32x4(u32x4_shuffle::<2, 3, 2, 3>(vb, vb));
        acc = f64x2_add(acc, f64x2_add(f64x2_mul(a_lo, b_lo), f64x2_mul(a_hi, b_hi)));
        i += 4;
    }
    f64x2_extract_lane::<0>(acc)
        + f64x2_extract_lane::<1>(acc)
        + scalar::dot_f32(&a[i..n], &b[i..n])
}

fn euclidean_f32_wasm(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let mut i = 0;
    let mut acc = f64x2_splat(0.0);
    while i + 4 <= n {
        let va = unsafe { v128_load(a.as_ptr().add(i).cast::<v128>()) };
        let vb = unsafe { v128_load(b.as_ptr().add(i).cast::<v128>()) };
        let d_lo = f64x2_sub(f64x2_promote_low_f32x4(va), f64x2_promote_low_f32x4(vb));
        let d_hi = f64x2_sub(
            f64x2_promote_low_f32x4(u32x4_shuffle::<2, 3, 2, 3>(va, va)),
            f64x2_promote_low_f32x4(u32x4_shuffle::<2, 3, 2, 3>(vb, vb)),
        );
        acc = f64x2_add(acc, f64x2_add(f64x2_mul(d_lo, d_lo), f64x2_mul(d_hi, d_hi)));
        i += 4;
    }
    let mut sq = f64x2_extract_lane::<0>(acc) + f64x2_extract_lane::<1>(acc);
    for (&x, &y) in a[i..n].iter().zip(b[i..n].iter()) {
        let d = f64::from(x) - f64::from(y);
        sq += d * d;
    }
    sq.sqrt()
}

fn cosine_f32_wasm(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let mut i = 0;
    let mut dot = f64x2_splat(0.0);
    let mut na = f64x2_splat(0.0);
    let mut nb = f64x2_splat(0.0);
    while i + 4 <= n {
        let va = unsafe { v128_load(a.as_ptr().add(i).cast::<v128>()) };
        let vb = unsafe { v128_load(b.as_ptr().add(i).cast::<v128>()) };
        let a_lo = f64x2_promote_low_f32x4(va);
        let b_lo = f64x2_promote_low_f32x4(vb);
        let a_hi = f64x2_promote_low_f32x4(u32x4_shuffle::<2, 3, 2, 3>(va, va));
        let b_hi = f64x2_promote_low_f32x4(u32x4_shuffle::<2, 3, 2, 3>(vb, vb));
        dot = f64x2_add(dot, f64x2_add(f64x2_mul(a_lo, b_lo), f64x2_mul(a_hi, b_hi)));
        na = f64x2_add(na, f64x2_add(f64x2_mul(a_lo, a_lo), f64x2_mul(a_hi, a_hi)));
        nb = f64x2_add(nb, f64x2_add(f64x2_mul(b_lo, b_lo), f64x2_mul(b_hi, b_hi)));
        i += 4;
    }
    let mut s_dot = f64x2_extract_lane::<0>(dot) + f64x2_extract_lane::<1>(dot);
    let mut s_na = f64x2_extract_lane::<0>(na) + f64x2_extract_lane::<1>(na);
    let mut s_nb = f64x2_extract_lane::<0>(nb) + f64x2_extract_lane::<1>(nb);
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

crate::hash::hash_entries!(mum_xor_wasm, hash_i64_entry, hash_f64_entry, hash_ts_entry, hash_bool_entry, hash_view_entry);

/// `a[i] = mum_xor(a[i], b[i])`: the 64x64 to 128 bit product of each pair folded to 64 bits,
/// from 32x32 to 64 bit partial products.
///
/// # Safety
/// Always safe where `simd128` is compiled in; `unsafe` only to match the shared kernel type.
unsafe fn mum_xor_wasm(a: &mut [u64], b: &[u64]) {
    let n = a.len().min(b.len());
    let mut i = 0;
    while i + 2 <= n {
        unsafe {
            let va = v128_load(a.as_ptr().add(i).cast::<v128>());
            let vb = v128_load(b.as_ptr().add(i).cast::<v128>());
            let mask = u64x2_splat(0xffff_ffff);
            let a_lo = i32x4_shuffle::<0, 2, 0, 2>(va, va);
            let a_hi = i32x4_shuffle::<1, 3, 1, 3>(va, va);
            let b_lo = i32x4_shuffle::<0, 2, 0, 2>(vb, vb);
            let b_hi = i32x4_shuffle::<1, 3, 1, 3>(vb, vb);
            let p00 = u64x2_extmul_low_u32x4(a_lo, b_lo);
            let p01 = u64x2_extmul_low_u32x4(a_lo, b_hi);
            let p10 = u64x2_extmul_low_u32x4(a_hi, b_lo);
            let p11 = u64x2_extmul_low_u32x4(a_hi, b_hi);
            let mid = i64x2_add(
                i64x2_add(u64x2_shr(p00, 32), v128_and(p01, mask)),
                v128_and(p10, mask),
            );
            let lo = i64x2_add(p00, u64x2_shl(i64x2_add(p01, p10), 32));
            let hi = i64x2_add(
                i64x2_add(p11, u64x2_shr(p01, 32)),
                i64x2_add(u64x2_shr(p10, 32), u64x2_shr(mid, 32)),
            );
            v128_store(a.as_mut_ptr().add(i).cast::<v128>(), v128_xor(lo, hi));
        }
        i += 2;
    }
    for (x, &y) in a[i..n].iter_mut().zip(&b[i..n]) {
        *x = sagax_core::hash::mum_xor(*x, y);
    }
}
