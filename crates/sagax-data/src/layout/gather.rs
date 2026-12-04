//! Fixed-width slot conversion in two passes: gather the eight bytes of every eligible row into a
//! pooled `u64` slice, then run one plain loop over it for the byte swap or float cast. A row whose
//! value is not eligible (wrong length, another counter kind, a destination outside the chunk) is
//! listed as a residual and goes through the generic per-row decoder, so its miss text is unchanged.

use super::program::{DecodeProgram, RowState, SlotTable};
use super::staged::{Rows, raw_of};
use crate::bitmap::ValidityBitmap;
use crate::input::RowEntry;

/// Pooled buffers of the gather pass; they grow to the largest chunk once and are reused.
#[derive(Clone, Debug, Default)]
pub(super) struct Gather {
    raw: Vec<u64>,
    dst: Vec<usize>,
    /// Selection positions the gather left to the generic decoder.
    pub(super) residual: Vec<usize>,
}

/// The eight little-endian bytes of `payload`, when it holds exactly eight.
#[inline]
pub(super) fn load8(payload: &[u8]) -> Option<u64> {
    <[u8; 8]>::try_from(payload).ok().map(u64::from_le_bytes)
}

impl Gather {
    /// Capacities of the two pooled lists.
    #[cfg(test)]
    pub(super) fn capacities(&self) -> (usize, usize) {
        (self.raw.capacity(), self.dst.capacity())
    }

    /// Convert the eligible pending rows of `slot` into `vals`, listing the rest in `residual`.
    /// `want` loads a row's value (kind and payload) and `map` turns the loaded word into a cell.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(super) fn run<T: Copy>(
        &mut self,
        program: &DecodeProgram,
        slot: usize,
        entries: &[RowEntry<'_>],
        rows: Rows<'_>,
        table: &SlotTable,
        vals: &mut [T],
        validity: &mut ValidityBitmap,
        want: impl Fn(u8, &[u8]) -> Option<u64>,
        map: impl Fn(u64) -> T,
    ) {
        self.raw.clear();
        self.dst.clear();
        self.residual.clear();
        // Every valid row gathers at most once, so one reserve covers the writes below; a warm
        // call (pooled capacity kept) reserves nothing.
        self.raw.reserve(rows.valid);
        self.dst.reserve(rows.valid);
        let raw_ptr = self.raw.as_mut_ptr();
        let dst_ptr = self.dst.as_mut_ptr();
        let mut n = 0usize;
        for pos in 0..rows.valid {
            let r = rows.phys(pos);
            if table.state(r) != RowState::Pending {
                continue;
            }
            let Some((s, e, kind)) = table.range(slot, r) else {
                continue;
            };
            let d = rows.dst(pos, r);
            let loaded = (d < vals.len())
                .then(|| entries.get(r))
                .flatten()
                .and_then(|entry| raw_of(program, entry).get(s..e))
                .and_then(|payload| want(kind, payload));
            match loaded {
                Some(x) => {
                    // SAFETY: `n <= pos < rows.valid <= capacity` of both lists after the reserve
                    // above, and this function is the only writer of them during the loop.
                    unsafe {
                        raw_ptr.add(n).write(x);
                        dst_ptr.add(n).write(d);
                    }
                    n += 1;
                }
                None => self.residual.push(pos),
            }
        }
        // SAFETY: the first `n` slots of both lists were initialised above, and `n` never exceeds
        // the capacity reserved for `rows.valid` rows.
        unsafe {
            self.raw.set_len(n);
            self.dst.set_len(n);
        }
        for (&x, &d) in self.raw.iter().zip(&self.dst) {
            if let Some(cell) = vals.get_mut(d) {
                *cell = map(x);
                validity.set(d, true);
            }
        }
    }
}
