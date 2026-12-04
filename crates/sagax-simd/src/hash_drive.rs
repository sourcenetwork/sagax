//! The SIMD tiers' side of the hash primitives: each row's two multiply factors are prepared
//! scalar, a block of 64 of them goes through the tier's vector multiply ([`MumXor`]), the only
//! costly step of the hash, and the results are stored. Blocks live on the stack; nothing
//! allocates. The row contract is that of `hash`.

use sagax_core::hash::{NULL_WORD, hash_bytes, short_ab, word_ab};

use crate::hash::{RawView, ValidBits};

/// A tier's vector multiply: `a[i] = mum_xor(a[i], b[i])` for every `i` below the shorter length.
/// Unsafe because a SIMD tier's kernel needs its CPU features, which its table guarantees.
pub(crate) type MumXor = unsafe fn(&mut [u64], &[u64]);

const BLOCK: usize = 64;

/// A row's way to its new hash: two factors for the vector multiply, or the finished hash.
pub(crate) enum Prep {
    Ab(u64, u64),
    Done(u64),
}

struct Block {
    rows: [usize; BLOCK],
    a: [u64; BLOCK],
    b: [u64; BLOCK],
    n: usize,
}

impl Block {
    #[inline(always)]
    fn flush(&mut self, h: &mut [u64], mum: MumXor) {
        let n = self.n;
        self.n = 0;
        let (Some(a), Some(b), Some(rows)) = (
            self.a.get_mut(..n),
            self.b.get(..n),
            self.rows.get(..n),
        ) else {
            return;
        };
        // SAFETY: a SIMD kernel is passed only by the tier table built after feature detection.
        unsafe { mum(a, b) };
        for (&row, &x) in rows.iter().zip(a.iter()) {
            if let Some(slot) = h.get_mut(row) {
                *slot = x;
            }
        }
    }

    #[inline(always)]
    fn push(&mut self, row: usize, a: u64, b: u64, h: &mut [u64], mum: MumXor) {
        if self.n == BLOCK {
            self.flush(h, mum);
        }
        let n = self.n;
        if let (Some(r), Some(x), Some(y)) = (
            self.rows.get_mut(n),
            self.a.get_mut(n),
            self.b.get_mut(n),
        ) {
            (*r, *x, *y) = (row, a, b);
            self.n += 1;
        }
    }
}

/// The SIMD tiers' driver: prepare each selected row's factors with `prep`, multiply a block of
/// them with `mum`, and store.
#[inline(always)]
pub(crate) fn drive<T: Copy>(
    vals: &[T],
    valid: Option<ValidBits<'_>>,
    sel: Option<&[u16]>,
    h: &mut [u64],
    prep: impl Fn(u64, T) -> Prep,
    mum: MumXor,
) {
    let mut blk = Block {
        rows: [0; BLOCK],
        a: [0; BLOCK],
        b: [0; BLOCK],
        n: 0,
    };
    let mut row_step = |row: usize, v: T, h: &mut [u64]| {
        let Some(&cur) = h.get(row) else { return };
        let p = if valid.is_some_and(|vb| !vb.get(row)) {
            let (a, b) = word_ab(cur, NULL_WORD);
            Prep::Ab(a, b)
        } else {
            prep(cur, v)
        };
        match p {
            Prep::Ab(a, b) => blk.push(row, a, b, h, mum),
            Prep::Done(x) => {
                if let Some(slot) = h.get_mut(row) {
                    *slot = x;
                }
            }
        }
    };
    match sel {
        None => {
            for (row, &v) in vals.iter().enumerate() {
                row_step(row, v, h);
            }
        }
        Some(sel) => {
            for &i in sel {
                let row = usize::from(i);
                if let Some(&v) = vals.get(row) {
                    row_step(row, v, h);
                }
            }
        }
    }
    blk.flush(h, mum);
}

/// The prep of a view: a value of at most 16 bytes goes through the vector multiply, a longer one
/// is hashed whole.
///
/// # Safety
/// As [`RawView::bytes`].
#[inline(always)]
pub(crate) unsafe fn view_prep(cur: u64, v: RawView) -> Prep {
    // SAFETY: the caller's contract is `RawView::bytes`'s.
    let bytes = unsafe { v.bytes() };
    if bytes.len() <= 16 {
        let (a, b) = short_ab(cur, bytes);
        Prep::Ab(a, b)
    } else {
        Prep::Done(hash_bytes(cur, bytes))
    }
}

/// Define the five entry points of one SIMD tier over its multiply kernel `$mum`.
macro_rules! hash_entries {
    ($mum:path, $i64:ident, $f64:ident, $ts:ident, $bool:ident, $view:ident) => {
        fn $i64(
            vals: &[i64],
            valid: Option<$crate::hash::ValidBits<'_>>,
            sel: Option<&[u16]>,
            h: &mut [u64],
        ) {
            $crate::hash_drive::drive(
                vals,
                valid,
                sel,
                h,
                |hh, v| {
                    let (a, b) = ::sagax_core::hash::word_ab(hh, v as u64);
                    $crate::hash_drive::Prep::Ab(a, b)
                },
                $mum,
            );
        }
        fn $ts(
            vals: &[i64],
            valid: Option<$crate::hash::ValidBits<'_>>,
            sel: Option<&[u16]>,
            h: &mut [u64],
        ) {
            $i64(vals, valid, sel, h);
        }
        fn $f64(
            vals: &[f64],
            valid: Option<$crate::hash::ValidBits<'_>>,
            sel: Option<&[u16]>,
            h: &mut [u64],
        ) {
            $crate::hash_drive::drive(
                vals,
                valid,
                sel,
                h,
                |hh, v| {
                    let (a, b) =
                        ::sagax_core::hash::word_ab(hh, ::sagax_core::types::f64_key_word(v));
                    $crate::hash_drive::Prep::Ab(a, b)
                },
                $mum,
            );
        }
        fn $bool(
            vals: &[u8],
            valid: Option<$crate::hash::ValidBits<'_>>,
            sel: Option<&[u16]>,
            h: &mut [u64],
        ) {
            $crate::hash_drive::drive(
                vals,
                valid,
                sel,
                h,
                |hh, v| {
                    let (a, b) = ::sagax_core::hash::word_ab(hh, u64::from(v != 0));
                    $crate::hash_drive::Prep::Ab(a, b)
                },
                $mum,
            );
        }
        unsafe fn $view(
            vals: &[$crate::hash::RawView],
            valid: Option<$crate::hash::ValidBits<'_>>,
            sel: Option<&[u16]>,
            h: &mut [u64],
        ) {
            $crate::hash_drive::drive(
                vals,
                valid,
                sel,
                h,
                // SAFETY: the entry's contract is `RawView::bytes`'s.
                |hh, v| unsafe { $crate::hash_drive::view_prep(hh, v) },
                $mum,
            );
        }
    };
}
pub(crate) use hash_entries;
