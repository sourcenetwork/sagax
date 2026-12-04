//! Order-preserving normalized byte-string sort key encoder.
//!
//! Plain lexicographic comparison (`a.cmp(b)`) over encoded byte strings is a strict
//! total order matching the dialect's ordering for every type, direction (`Asc`/`Desc`),
//! and null placement (`NullsFirst`/`NullsLast`).

use sagax_core::plugs::sort_key::{KeyWriter, default_encode_sort_key};
use sagax_core::{NullOrder, ScalarValue, SortDir};

/// Encoder appending normalized, lexicographically comparable sort key bytes.
pub struct SortKeyEncoder;

impl SortKeyEncoder {
    /// Append the full normalized key bytes for `val` using `dir` and `nulls` into `out`.
    pub fn encode_one(val: &ScalarValue, dir: SortDir, nulls: NullOrder, out: &mut Vec<u8>) {
        let start = out.len();
        let mut cap = 64usize;
        loop {
            out.resize(start + cap, 0);
            let mut w = KeyWriter::new(&mut out[start..]);
            default_encode_sort_key(val.as_param(), dir, nulls, &mut w);
            let (n, cut) = (w.len(), w.cut());
            if !cut {
                out.truncate(start + n);
                return;
            }
            // vertexia: the unbounded key retries with a doubled buffer, at most twice the
            // value's work; the bounded key writer replaces this path with the sort store.
            cap = cap.saturating_mul(2);
        }
    }
}
