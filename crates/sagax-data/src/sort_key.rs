//! Order-preserving normalized byte-string sort key encoder.
//!
//! Plain lexicographic comparison (`a.cmp(b)`) over encoded byte strings is a strict
//! total order matching the dialect's ordering for every type, direction (`Asc`/`Desc`),
//! and null placement (`NullsFirst`/`NullsLast`).

use sagax_core::plugs::sort_key::{KeyWriter, default_encode_sort_key, encode_sort_key_unbounded};
use sagax_core::{NullOrder, ScalarValue, SortDir};

/// Encoder appending normalized, lexicographically comparable sort key bytes.
pub struct SortKeyEncoder;

impl SortKeyEncoder {
    /// Append the full normalized key bytes for `val` using `dir` and `nulls` into `out`.
    pub fn encode_one(val: &ScalarValue, dir: SortDir, nulls: NullOrder, out: &mut Vec<u8>) {
        if matches!(
            val,
            ScalarValue::Null
                | ScalarValue::Bool(_)
                | ScalarValue::Int64(_)
                | ScalarValue::Float64(_)
                | ScalarValue::Timestamp(_)
        ) {
            encode_sort_key_unbounded(val.as_param(), dir, nulls, out);
            return;
        }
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
            // vertexia: a variable-width key retries with a doubled buffer, so it encodes
            // under 3x the key's bytes and zero-fills up to 2x; a size hint from the value
            // would make the first attempt exact.
            cap = cap.saturating_mul(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sagax_core::JsonValue;

    /// The key from a writer over a slice far larger than any value here.
    fn reference_key(v: &ScalarValue, dir: SortDir, nulls: NullOrder) -> Vec<u8> {
        let mut buf = vec![0u8; 1 << 16];
        let mut w = KeyWriter::new(&mut buf);
        default_encode_sort_key(v.as_param(), dir, nulls, &mut w);
        assert!(!w.cut());
        w.written().to_vec()
    }

    fn long_values(n: usize) -> Vec<ScalarValue> {
        vec![
            ScalarValue::String("s".repeat(n)),
            ScalarValue::Bytes(vec![0, 1, 2, 3].into_iter().cycle().take(n).collect()),
            ScalarValue::List(vec![ScalarValue::Int64(5); n / 10]),
            ScalarValue::Json(JsonValue::Array(vec![JsonValue::Int(7); n / 10])),
            ScalarValue::FixedVector(vec![0.5; n / 5]),
        ]
    }

    #[test]
    fn keys_longer_than_the_first_buffer_are_encoded_in_full() {
        for n in [60, 70, 130, 260, 300, 700] {
            for dir in [SortDir::Asc, SortDir::Desc] {
                for v in long_values(n) {
                    let want = reference_key(&v, dir, NullOrder::NullsFirst);
                    let mut got = vec![0xAB];
                    SortKeyEncoder::encode_one(&v, dir, NullOrder::NullsFirst, &mut got);
                    assert_eq!(got[0], 0xAB);
                    assert_eq!(got[1..], want[..], "n={n} {dir:?} {v:?}");
                    if n >= 260 {
                        assert!(want.len() > 64, "{v:?} must exceed the first buffer");
                    }
                }
            }
        }
    }

    #[test]
    fn strings_differing_only_after_byte_64_order_by_their_keys() {
        let base = "k".repeat(100);
        let (lo, hi) = (format!("{base}a"), format!("{base}b"));
        for (dir, want) in [
            (SortDir::Asc, core::cmp::Ordering::Less),
            (SortDir::Desc, core::cmp::Ordering::Greater),
        ] {
            let key = |s: &str| {
                let mut k = Vec::new();
                SortKeyEncoder::encode_one(
                    &ScalarValue::String(s.to_owned()),
                    dir,
                    NullOrder::NullsLast,
                    &mut k,
                );
                k
            };
            assert_eq!(key(&lo).cmp(&key(&hi)), want, "{dir:?}");
        }
    }

    #[test]
    fn fixed_width_values_match_the_bounded_writer() {
        let vals = [
            ScalarValue::Null,
            ScalarValue::Bool(true),
            ScalarValue::Int64(i64::MIN),
            ScalarValue::Float64(-0.5),
            ScalarValue::Float64(1e30),
            ScalarValue::Float64(f64::NAN),
            ScalarValue::Timestamp(42),
        ];
        for v in &vals {
            for dir in [SortDir::Asc, SortDir::Desc] {
                for nulls in [NullOrder::NullsFirst, NullOrder::NullsLast] {
                    let mut got = Vec::new();
                    SortKeyEncoder::encode_one(v, dir, nulls, &mut got);
                    assert_eq!(got, reference_key(v, dir, nulls), "{v:?} {dir:?} {nulls:?}");
                }
            }
        }
    }
}
