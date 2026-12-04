//! `extern "C"` context helper table passed to generated native kernels.
//!
//! Keeping all external calls inside this table eliminates absolute addresses
//! and relocations from generated machine code, while panic backstops ensure
//! no Rust panic ever unwinds across the JIT FFI boundary.

use core::panic::AssertUnwindSafe;
use std::panic::catch_unwind;

use core::ffi::c_void;

use sagax_core::Digest32;
use sagax_data::StringView;
use sagax_data::layout::native_convert_slot;
use sagax_data::native::NativeCtx;

/// Fixed ABI table of panic-safe `extern "C"` helper functions reachable from native code.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct HelperTable {
    /// Checked `a / b`: writes result to `out`, returns `0` on ok or `-1` on divide-by-zero/overflow.
    pub checked_div_i64: extern "C" fn(a: i64, b: i64, out: *mut i64) -> i32,
    /// Checked `a % b`: writes result to `out`, returns `0` on ok or `-1` on zero/overflow.
    pub checked_rem_i64: extern "C" fn(a: i64, b: i64, out: *mut i64) -> i32,
    /// Compare two [`StringView`]s for equality (`1` if equal, `0` otherwise).
    pub string_view_eq: extern "C" fn(a: *const StringView, b: *const StringView) -> i32,
    /// Lexicographic comparison of two [`StringView`]s (`-1`, `0`, `1`).
    pub string_view_cmp: extern "C" fn(a: *const StringView, b: *const StringView) -> i32,
    /// Canonical total comparison of two `f64` values (`-1`, `0`, `1`), normalizing `-0.0` and `NaN`.
    pub cmp_canon_f64: extern "C" fn(a: f64, b: f64) -> i32,
    /// Mix a 64-bit key value into a running rapidhash-style 64-bit hash.
    pub hash_mix_u64: extern "C" fn(acc: u64, val: u64) -> u64,
    /// Hash a [`StringView`]'s bytes into `u64`.
    pub hash_string_view: extern "C" fn(acc: u64, view: *const StringView) -> u64,
    /// Decode an unsigned LEB128 varint from `buf[pos..len]`, storing value and advancing `*pos`.
    /// Returns `0` on ok, `1` to fall back to host decoder.
    pub read_uvarint:
        extern "C" fn(buf: *const u8, len: usize, pos: *mut usize, out_val: *mut u64) -> i32,
    /// [`Self::read_uvarint`] with the interpreter's miss: `0` ok, `1` the buffer ended, `2` the
    /// varint is longer than 10 bytes. The one-byte case is read in generated code.
    pub read_uvarint_ex:
        extern "C" fn(buf: *const u8, len: usize, pos: *mut usize, out_val: *mut u64) -> i32,
    /// `1` when `buf[..len]` is valid UTF-8, `0` otherwise.
    pub utf8_valid: extern "C" fn(buf: *const u8, len: usize) -> i32,
    /// `1` when the `len` bytes at `a` and `b` are equal, `0` otherwise.
    pub bytes_eq: extern "C" fn(a: *const u8, b: *const u8, len: usize) -> i32,
}

impl Default for HelperTable {
    fn default() -> Self {
        Self::new()
    }
}

impl HelperTable {
    /// Construct the process helper table.
    pub const fn new() -> Self {
        Self {
            checked_div_i64: helper_checked_div_i64,
            checked_rem_i64: helper_checked_rem_i64,
            string_view_eq: helper_string_view_eq,
            string_view_cmp: helper_string_view_cmp,
            cmp_canon_f64: helper_cmp_canon_f64,
            hash_mix_u64: helper_hash_mix_u64,
            hash_string_view: helper_hash_string_view,
            read_uvarint: helper_read_uvarint,
            read_uvarint_ex: helper_read_uvarint_ex,
            utf8_valid: helper_utf8_valid,
            bytes_eq: helper_bytes_eq,
        }
    }

    /// The context table a native stage runs with, pointing at this helper table: the table must
    /// outlive every call made with the context.
    pub fn native_ctx(&self) -> NativeCtx {
        NativeCtx {
            helpers: (self as *const Self).cast::<c_void>(),
            convert_slot: native_convert_slot,
            primitives: core::ptr::null(),
        }
    }
}

/// Stable digest identifying [`HelperTable`]'s layout and helper contract.
pub fn helper_table_digest() -> Digest32 {
    Digest32::of(b"sagax-helper-table-v3:div:rem:sveq:svcmp:cmpf64:hash64:hashsv:uvarint:uvarintex:utf8:byteseq")
}

extern "C" fn helper_checked_div_i64(a: i64, b: i64, out: *mut i64) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if out.is_null() || b == 0 {
            return -1;
        }
        match a.checked_div(b) {
            Some(v) => {
                unsafe { out.write(v) };
                0
            }
            None => -1,
        }
    }));
    res.unwrap_or(-2)
}

extern "C" fn helper_checked_rem_i64(a: i64, b: i64, out: *mut i64) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if out.is_null() || b == 0 {
            return -1;
        }
        match a.checked_rem(b) {
            Some(v) => {
                unsafe { out.write(v) };
                0
            }
            None => -1,
        }
    }));
    res.unwrap_or(-2)
}

extern "C" fn helper_string_view_eq(a: *const StringView, b: *const StringView) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if a.is_null() || b.is_null() {
            return 0;
        }
        unsafe { i32::from((*a).eq_bytes(&*b)) }
    }));
    res.unwrap_or(0)
}

extern "C" fn helper_string_view_cmp(a: *const StringView, b: *const StringView) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if a.is_null() || b.is_null() {
            return 0;
        }
        match unsafe { (*a).cmp_bytes(&*b) } {
            core::cmp::Ordering::Less => -1,
            core::cmp::Ordering::Equal => 0,
            core::cmp::Ordering::Greater => 1,
        }
    }));
    res.unwrap_or(0)
}

extern "C" fn helper_cmp_canon_f64(a: f64, b: f64) -> i32 {
    match sagax_core::types::canon_f64_cmp(a, b) {
        core::cmp::Ordering::Less => -1,
        core::cmp::Ordering::Equal => 0,
        core::cmp::Ordering::Greater => 1,
    }
}

extern "C" fn helper_hash_mix_u64(acc: u64, val: u64) -> u64 {
    let x = acc ^ val.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

extern "C" fn helper_hash_string_view(acc: u64, view: *const StringView) -> u64 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if view.is_null() {
            return acc;
        }
        let bytes = unsafe { (*view).as_bytes() };
        let mut h = acc ^ (bytes.len() as u64);
        let (chunks, tail_slice) = bytes.as_chunks::<8>();
        for chunk in chunks {
            let v = u64::from_le_bytes(*chunk);
            h = helper_hash_mix_u64(h, v);
        }
        if !tail_slice.is_empty() {
            let mut tail = [0u8; 8];
            tail[..tail_slice.len()].copy_from_slice(tail_slice);
            h = helper_hash_mix_u64(h, u64::from_le_bytes(tail));
        }
        h
    }));
    res.unwrap_or(acc)
}

extern "C" fn helper_read_uvarint(
    buf: *const u8,
    len: usize,
    pos: *mut usize,
    out_val: *mut u64,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if buf.is_null() || pos.is_null() || out_val.is_null() {
            return 1;
        }
        let slice = unsafe { core::slice::from_raw_parts(buf, len) };
        let mut cur = unsafe { *pos };
        let mut acc = 0u64;
        let mut shift = 0u32;
        for _ in 0..10 {
            let Some(&b) = slice.get(cur) else {
                return 1;
            };
            cur += 1;
            acc |= u64::from(b & 0x7F) << shift;
            if (b & 0x80) == 0 {
                unsafe {
                    *pos = cur;
                    *out_val = acc;
                }
                return 0;
            }
            shift += 7;
        }
        1
    }));
    res.unwrap_or(1)
}

extern "C" fn helper_read_uvarint_ex(
    buf: *const u8,
    len: usize,
    pos: *mut usize,
    out_val: *mut u64,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if buf.is_null() || pos.is_null() || out_val.is_null() {
            return 1;
        }
        // SAFETY: the caller passes a buffer of `len` bytes and a live position and value slot.
        let slice = unsafe { core::slice::from_raw_parts(buf, len) };
        let mut cur = unsafe { *pos };
        let mut acc = 0u64;
        let mut shift = 0u32;
        for _ in 0..10 {
            let Some(&b) = slice.get(cur) else {
                return 1;
            };
            cur += 1;
            acc |= u64::from(b & 0x7F) << shift;
            if (b & 0x80) == 0 {
                unsafe {
                    *pos = cur;
                    *out_val = acc;
                }
                return 0;
            }
            shift += 7;
        }
        2
    }));
    res.unwrap_or(1)
}

extern "C" fn helper_utf8_valid(buf: *const u8, len: usize) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if len == 0 {
            return 1;
        }
        if buf.is_null() {
            return 0;
        }
        // SAFETY: the caller passes a buffer of `len` bytes.
        i32::from(core::str::from_utf8(unsafe { core::slice::from_raw_parts(buf, len) }).is_ok())
    }));
    res.unwrap_or(0)
}

extern "C" fn helper_bytes_eq(a: *const u8, b: *const u8, len: usize) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if len == 0 {
            return 1;
        }
        if a.is_null() || b.is_null() {
            return 0;
        }
        // SAFETY: the caller passes two buffers of `len` bytes.
        i32::from(unsafe {
            core::slice::from_raw_parts(a, len) == core::slice::from_raw_parts(b, len)
        })
    }));
    res.unwrap_or(0)
}
