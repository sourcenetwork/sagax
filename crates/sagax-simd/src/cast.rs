//! The Int64 to Float64 cast over a selected window: `v as f64`, the cast the reference evaluator
//! performs (`cast_value`), with the engine's selection, validity and pooled output contract. A
//! row that is not selected or not valid reads `0.0` and has its validity bit clear, so a reader
//! of the output never sees a stale value.

use sagax_core::vector::{BitsRef, Sel, word_at};

/// Rows of `sel` below `rows` in word `w`, for the forms that are not an index list.
#[inline]
fn sel_word(sel: &Sel<'_>, w: usize) -> u64 {
    match sel {
        Sel::All(k) => {
            let lo = w * 64;
            let rem = (*k as usize).saturating_sub(lo).min(64);
            if rem >= 64 {
                u64::MAX
            } else {
                (1u64 << rem) - 1
            }
        }
        Sel::Bits(words, _) => words.get(w).copied().unwrap_or(0),
        Sel::Idx(_) => 0,
    }
}

/// Cast the selected, valid rows of `a` into `out` and set their bits in `out_valid`; every other
/// row of `out` is `0.0` with its validity bit clear. `false` when an index of the selection is
/// not below `a.len()`: the outputs are then unspecified.
///
/// The caller has checked that `valid` covers `a.len()` rows, that `out` holds as many rows and
/// that `out_valid` holds `a.len().div_ceil(64)` words.
pub(crate) fn cast_i64_f64(
    a: &[i64],
    valid: BitsRef,
    sel: Sel<'_>,
    out: &mut [f64],
    out_valid: &mut [u64],
) -> bool {
    let rows = a.len();
    let words = rows.div_ceil(64);
    out[..rows].fill(0.0);
    out_valid[..words].fill(0);
    if let Sel::Idx(ix) = sel {
        for &i in ix {
            let r = i as usize;
            if r >= rows {
                return false;
            }
            // SAFETY: `r < rows` and the window covers `rows` rows by the caller's contract.
            if unsafe { valid.get(r) } {
                out[r] = a[r] as f64;
                out_valid[r / 64] |= 1 << (r % 64);
            }
        }
        return true;
    }
    for (w, ov) in out_valid.iter_mut().enumerate().take(words) {
        // SAFETY: the window covers `rows` rows by the caller's contract.
        let m = sel_word(&sel, w) & unsafe { word_at(valid, w) };
        *ov = m;
        let base = w * 64;
        let end = (base + 64).min(rows);
        for (k, (o, v)) in out[base..end].iter_mut().zip(&a[base..end]).enumerate() {
            *o = if (m >> k) & 1 == 1 { *v as f64 } else { 0.0 };
        }
    }
    true
}
