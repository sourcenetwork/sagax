//! Selected row iteration and destination indexing for staged layout decoding.

use sagax_core::{Result, SagaxError};

use super::DecodeTarget;

/// The rows of a page one stage works on, and where each lands in the destination.
#[derive(Clone, Copy)]
pub(super) struct Rows<'a> {
    target: DecodeTarget<'a>,
    page: usize,
    /// Leading selection positions that are valid; a position at or past it fails [`Self::check`].
    pub(super) valid: usize,
}

impl<'a> Rows<'a> {
    /// The rows of `target` over a page of `page` rows, with the selection validated once.
    pub(super) fn new(target: DecodeTarget<'a>, page: usize) -> Self {
        let mut rows = Self {
            target,
            page,
            valid: 0,
        };
        rows.valid = match target {
            DecodeTarget::All => page,
            DecodeTarget::Dense(sel) => {
                if sel.is_flat() {
                    sel.len().min(page)
                } else if let Some(words) = sel.bitmap_words() {
                    Self::count_valid_bitmap(words, sel.len(), page)
                } else {
                    (0..rows.len())
                        .take_while(|&pos| rows.check(pos).is_ok())
                        .count()
                }
            }
            DecodeTarget::AtSelectedRows {
                selection: sel,
                row_count,
            } => {
                let bound = row_count.min(page);
                if sel.is_flat() {
                    sel.len().min(bound)
                } else if let Some(words) = sel.bitmap_words() {
                    Self::count_valid_bitmap(words, sel.len(), bound)
                } else {
                    (0..rows.len())
                        .take_while(|&pos| rows.check(pos).is_ok())
                        .count()
                }
            }
        };
        rows
    }

    fn count_valid_bitmap(words: &[u64], len: usize, bound: usize) -> usize {
        if len == 0 {
            return 0;
        }
        if let Some((last_wi, &last_w)) = words.iter().enumerate().rev().find(|&(_, &w)| w != 0) {
            let max_bit = last_wi * 64 + (63 - last_w.leading_zeros() as usize);
            if max_bit < bound {
                return len;
            }
        }
        let mut count = 0usize;
        for (wi, &word) in words.iter().enumerate() {
            let base = wi * 64;
            if base >= bound {
                break;
            }
            let rem = bound - base;
            if rem >= 64 {
                count += word.count_ones() as usize;
            } else {
                let mask = (1u64 << rem) - 1;
                count += (word & mask).count_ones() as usize;
                break;
            }
        }
        count.min(len)
    }

    /// Iterate `(pos, phys_row)` over `0..self.valid` without O(n) bitmap scanning.
    #[inline]
    pub(super) fn for_each_valid(&self, mut f: impl FnMut(usize, usize)) {
        match self.target {
            DecodeTarget::All => {
                for pos in 0..self.valid {
                    f(pos, pos);
                }
            }
            DecodeTarget::Dense(sel) | DecodeTarget::AtSelectedRows { selection: sel, .. } => {
                if sel.is_flat() {
                    for pos in 0..self.valid {
                        f(pos, pos);
                    }
                } else if let Some(words) = sel.bitmap_words() {
                    let mut pos = 0usize;
                    'outer: for (wi, &word) in words.iter().enumerate() {
                        let mut w = word;
                        while w != 0 {
                            if pos >= self.valid {
                                break 'outer;
                            }
                            let r = wi * 64 + w.trailing_zeros() as usize;
                            f(pos, r);
                            pos += 1;
                            w &= w - 1;
                        }
                    }
                } else if let Some(indices) = sel.indices() {
                    for (pos, &r) in indices[..self.valid].iter().enumerate() {
                        f(pos, usize::from(r));
                    }
                }
            }
        }
    }

    /// Which rows a native stage works on and where its selected rows are: `(0, null)` for every
    /// row (a flat selection included, whose row at each position is the position), else 1 and the
    /// selected physical rows, of which the first [`Self::valid`] are valid.
    pub(super) fn native_target(&self, scratch_indices: &mut Vec<u16>) -> (u32, *const u16) {
        match self.target {
            DecodeTarget::All => (0, core::ptr::null()),
            DecodeTarget::Dense(sel) | DecodeTarget::AtSelectedRows { selection: sel, .. } => {
                if sel.is_flat() {
                    (0, core::ptr::null())
                } else if let Some(i) = sel.indices() {
                    (1, i.as_ptr())
                } else {
                    sel.materialize_into(scratch_indices);
                    (1, scratch_indices.as_ptr())
                }
            }
        }
    }

    pub(super) fn len(&self) -> usize {
        match self.target {
            DecodeTarget::All => self.page,
            DecodeTarget::Dense(sel) => sel.len(),
            DecodeTarget::AtSelectedRows { selection, .. } => selection.len(),
        }
    }

    /// Row count of the destination columns.
    pub(super) fn width(&self) -> usize {
        match self.target {
            DecodeTarget::All => self.page,
            DecodeTarget::Dense(sel) => sel.len(),
            DecodeTarget::AtSelectedRows { row_count, .. } => row_count,
        }
    }

    /// Physical row of selection position `pos`, or the error of a selection that is not valid.
    pub(super) fn check(&self, pos: usize) -> Result<usize> {
        let (r, checked) = match self.target {
            DecodeTarget::All => (pos, true),
            DecodeTarget::Dense(sel) => (usize::from(sel.get(pos)), true),
            DecodeTarget::AtSelectedRows {
                selection,
                row_count,
            } => {
                let r = usize::from(selection.get(pos));
                let behind = pos > 0 && r <= usize::from(selection.get(pos - 1));
                if behind || r >= row_count {
                    return Err(SagaxError::Layout(format!(
                        "selection row {r} is not ascending within {row_count} rows"
                    )));
                }
                (r, true)
            }
        };
        if checked && r >= self.page {
            return Err(SagaxError::Layout(format!(
                "selection row {r} out of page len {}",
                self.page
            )));
        }
        Ok(r)
    }

    /// Destination row of selection position `pos` whose physical row is `r`.
    pub(super) fn dst(&self, pos: usize, r: usize) -> usize {
        match self.target {
            DecodeTarget::AtSelectedRows { .. } => r,
            _ => pos,
        }
    }
}
