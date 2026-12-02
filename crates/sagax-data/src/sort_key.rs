//! Order-preserving normalized byte-string sort key encoder.
//!
//! Plain lexicographic comparison (`a.cmp(b)`) over encoded byte strings is a strict
//! total order matching the dialect's ordering for every type, direction (`Asc`/`Desc`),
//! and null placement (`NullsFirst`/`NullsLast`).

use sagax_core::plugs::dialect::default_encode_sort_key;
use sagax_core::{NullOrder, ScalarValue, SortDir};

/// Encoder appending normalized, lexicographically comparable sort key bytes.
pub struct SortKeyEncoder;

impl SortKeyEncoder {
    /// Append normalized key bytes for `val` using `dir` and `nulls` into `out`.
    pub fn encode_one(val: &ScalarValue, dir: SortDir, nulls: NullOrder, out: &mut Vec<u8>) {
        default_encode_sort_key(val, dir, nulls, None, out);
    }

    /// Append a bounded-length normalized sort key prefix (`max_prefix` bytes for strings/bytes)
    /// for fast prefix sorting settled on full values on equal prefixes.
    pub fn encode_one_prefix(
        val: &ScalarValue,
        dir: SortDir,
        nulls: NullOrder,
        max_prefix: usize,
        out: &mut Vec<u8>,
    ) {
        default_encode_sort_key(val, dir, nulls, Some(max_prefix), out);
    }
}
