//! Hash primitives: one per key column type, on every tier, in vector form.
//!
//! A primitive sets `h[i] = hash_word(h[i], canon(v[i]))` for each selected row `i` (a NULL row
//! mixes `NULL_WORD` in place of the value); `hash_view` does the same over the bytes of a string
//! or bytes view. The function is rapidhash v3 in its fast configuration, written once in
//! `sagax_core::hash`. Every tier computes it bit for bit: the scalar tier (this module) calls it
//! per row; the SIMD tiers (`hash_drive`) run its final 64x64 multiply on whole vectors.
//!
//! Row contract: `h` and `vals` have the same length, `sel` (when given) lists distinct row indices
//! below it, and a row outside either slice is skipped.

use sagax_core::hash::{NULL_WORD, hash_bytes, hash_word};
use sagax_core::types::f64_key_word;

/// Validity bits, least significant bit first, row `i` at bit `bit_offset + i`. An absent
/// `ValidBits` means every row is valid.
#[derive(Clone, Copy, Debug)]
pub struct ValidBits<'a> {
    /// The bit buffer.
    pub bytes: &'a [u8],
    /// Bit position of row 0.
    pub bit_offset: usize,
}

impl ValidBits<'_> {
    /// Whether row `i` is valid; a bit past the buffer reads as null.
    #[inline(always)]
    pub fn get(&self, i: usize) -> bool {
        let bit = self.bit_offset + i;
        self.bytes
            .get(bit >> 3)
            .is_some_and(|b| (b >> (bit & 7)) & 1 != 0)
    }
}

/// The 16-byte string or bytes view of `sagax-data` seen from the primitives: `len: u32`, then
/// the value inline in bytes 4 to 16 when `len <= 12`, else a 4-byte prefix and a pointer to the
/// bytes at offset 8.
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug)]
pub struct RawView(pub [u8; 16]);

impl RawView {
    /// The bytes the view stands for.
    ///
    /// # Safety
    /// When `len > 12` the pointer at offset 8 must be valid for `len` bytes.
    #[inline(always)]
    pub unsafe fn bytes(&self) -> &[u8] {
        let [l0, l1, l2, l3, ..] = self.0;
        let len = u32::from_ne_bytes([l0, l1, l2, l3]) as usize;
        if len <= 12 {
            self.0.get(4..4 + len).unwrap_or(&[])
        } else {
            let mut p = [0u8; core::mem::size_of::<usize>()];
            p.copy_from_slice(
                self.0
                    .get(8..8 + core::mem::size_of::<usize>())
                    .unwrap_or(&[0; core::mem::size_of::<usize>()]),
            );
            let ptr = usize::from_ne_bytes(p) as *const u8;
            // SAFETY: the caller guarantees the pointer is valid for `len` bytes.
            unsafe { core::slice::from_raw_parts(ptr, len) }
        }
    }
}

/// Hash primitive over a fixed-width column: `(values, validity, selection, running hashes)`.
pub type HashFixed<T> = fn(&[T], Option<ValidBits<'_>>, Option<&[u16]>, &mut [u64]);

/// Hash primitive over a view column. Unsafe: every long view's pointer must be valid.
pub type HashView = unsafe fn(&[RawView], Option<ValidBits<'_>>, Option<&[u16]>, &mut [u64]);

#[inline(always)]
fn each_row<T: Copy>(
    vals: &[T],
    valid: Option<ValidBits<'_>>,
    sel: Option<&[u16]>,
    h: &mut [u64],
    mut f: impl FnMut(u64, T) -> u64,
) {
    let mut step = |row: usize, v: T| {
        if let Some(slot) = h.get_mut(row) {
            *slot = if valid.is_some_and(|vb| !vb.get(row)) {
                hash_word(*slot, NULL_WORD)
            } else {
                f(*slot, v)
            };
        }
    };
    match sel {
        None => vals.iter().enumerate().for_each(|(row, &v)| step(row, v)),
        Some(sel) => sel.iter().for_each(|&i| {
            let row = usize::from(i);
            if let Some(&v) = vals.get(row) {
                step(row, v);
            }
        }),
    }
}

/// Scalar `hash_i64`.
pub fn hash_i64(vals: &[i64], valid: Option<ValidBits<'_>>, sel: Option<&[u16]>, h: &mut [u64]) {
    each_row(vals, valid, sel, h, |hh, v| hash_word(hh, v as u64));
}

/// Scalar `hash_ts`: a timestamp hashes as its `i64`.
pub fn hash_ts(vals: &[i64], valid: Option<ValidBits<'_>>, sel: Option<&[u16]>, h: &mut [u64]) {
    hash_i64(vals, valid, sel, h);
}

/// Scalar `hash_f64`: an exact `i64` hashes as that integer, `-0.0` as 0, every NaN as one NaN.
pub fn hash_f64(vals: &[f64], valid: Option<ValidBits<'_>>, sel: Option<&[u16]>, h: &mut [u64]) {
    each_row(vals, valid, sel, h, |hh, v| hash_word(hh, f64_key_word(v)));
}

/// Scalar `hash_bool`: a Bool column holds 0 or 1 per row.
pub fn hash_bool(vals: &[u8], valid: Option<ValidBits<'_>>, sel: Option<&[u16]>, h: &mut [u64]) {
    each_row(vals, valid, sel, h, |hh, v| {
        hash_word(hh, u64::from(v != 0))
    });
}

/// Scalar `hash_view`.
///
/// # Safety
/// Every selected valid view with `len > 12` must hold a pointer valid for `len` bytes.
pub unsafe fn hash_view(
    vals: &[RawView],
    valid: Option<ValidBits<'_>>,
    sel: Option<&[u16]>,
    h: &mut [u64],
) {
    // SAFETY: the caller's contract is `RawView::bytes`'s.
    each_row(vals, valid, sel, h, |hh, v| {
        hash_bytes(hh, unsafe { v.bytes() })
    });
}
