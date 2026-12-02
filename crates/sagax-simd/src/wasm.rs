//! WebAssembly `simd128` SIMD implementations.

use core::arch::wasm32::*;

use sagax_core::SimdTier;

use crate::{SimdTable, scalar};

/// Construct the wasm32 `simd128` primitive table.
pub fn simd128_table() -> SimdTable {
    let mut t = scalar::scalar_table();
    t.tier = SimdTier::Simd128;
    t.add_i64 = add_i64_wasm;
    t.sub_i64 = sub_i64_wasm;
    t.add_f64 = add_f64_wasm;
    t.sub_f64 = sub_f64_wasm;
    t.mul_f64 = mul_f64_wasm;
    t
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
