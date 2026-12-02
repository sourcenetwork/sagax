//! Order-preserving normalized byte-string sort key encoder.
//!
//! Plain lexicographic comparison (`a.cmp(b)`) over encoded byte strings is a strict
//! total order matching the dialect's ordering for every type, direction (`Asc`/`Desc`),
//! and null placement (`NullsFirst`/`NullsLast`).

use sagax_core::{NullOrder, ScalarValue, SortDir};

/// Encoder appending normalized, lexicographically comparable sort key bytes.
pub struct SortKeyEncoder;

impl SortKeyEncoder {
    /// Append normalized key bytes for `val` using `dir` and `nulls` into `out`.
    pub fn encode_one(val: &ScalarValue, dir: SortDir, nulls: NullOrder, out: &mut Vec<u8>) {
        if val.is_null() {
            let tag = match nulls {
                NullOrder::NullsFirst => 0x00u8,
                NullOrder::NullsLast => 0xFFu8,
            };
            out.push(tag);
            return;
        }
        // Non-null marker byte strictly between NullsFirst (0x00) and NullsLast (0xFF).
        out.push(0x80u8);
        let payload_start = out.len();
        encode_non_null(val, out);
        if dir == SortDir::Desc {
            for b in &mut out[payload_start..] {
                *b = !*b;
            }
        }
    }
}

fn encode_non_null(val: &ScalarValue, out: &mut Vec<u8>) {
    match val {
        ScalarValue::Null => {}
        ScalarValue::Bool(b) => out.push(u8::from(*b)),
        ScalarValue::Int64(i) | ScalarValue::Timestamp(i) => {
            let flipped = (*i as u64) ^ (1u64 << 63);
            out.extend_from_slice(&flipped.to_be_bytes());
        }
        ScalarValue::Float64(f) => {
            let bits = encode_f64_sortable(*f);
            out.extend_from_slice(&bits.to_be_bytes());
        }
        ScalarValue::String(s) => encode_escaped_bytes(s.as_bytes(), out),
        ScalarValue::Bytes(b) => encode_escaped_bytes(b, out),
        ScalarValue::Json(j) => {
            // Canonical JSON byte encoding preserves JsonValue::total_cmp order via tag + payload.
            encode_json_sortable(j, out);
        }
        ScalarValue::List(items) => {
            for item in items {
                out.push(0x01);
                SortKeyEncoder::encode_one(item, SortDir::Asc, NullOrder::NullsFirst, out);
            }
            out.push(0x00);
        }
        ScalarValue::FixedVector(vec) => {
            for &f in vec {
                let bits = encode_f64_sortable(f64::from(f));
                out.extend_from_slice(&bits.to_be_bytes());
            }
        }
    }
}

fn encode_f64_sortable(f: f64) -> u64 {
    if f.is_nan() {
        return u64::MAX;
    }
    let mut bits = if f == 0.0 {
        0.0f64.to_bits()
    } else {
        f.to_bits()
    };
    if (bits >> 63) == 1 {
        bits = !bits;
    } else {
        bits ^= 1u64 << 63;
    }
    bits
}

/// Escape `0x00` bytes as `0x00 0x01` and terminate with `0x00 0x00` so plain byte comparison
/// preserves exact prefix ordering even under bitwise inversion for `SortDir::Desc`.
fn encode_escaped_bytes(bytes: &[u8], out: &mut Vec<u8>) {
    for &b in bytes {
        if b == 0x00 {
            out.push(0x00);
            out.push(0x01);
        } else {
            out.push(b);
        }
    }
    out.push(0x00);
    out.push(0x00);
}

fn encode_json_sortable(j: &sagax_core::JsonValue, out: &mut Vec<u8>) {
    use sagax_core::JsonValue;
    match j {
        JsonValue::Null => out.push(0),
        JsonValue::Bool(b) => {
            out.push(1);
            out.push(u8::from(*b));
        }
        JsonValue::Int(i) => {
            out.push(2);
            out.extend_from_slice(&encode_f64_sortable(*i as f64).to_be_bytes());
        }
        JsonValue::Float(f) => {
            out.push(2);
            out.extend_from_slice(&encode_f64_sortable(*f).to_be_bytes());
        }
        JsonValue::String(s) => {
            out.push(3);
            encode_escaped_bytes(s.as_bytes(), out);
        }
        JsonValue::Array(items) => {
            out.push(4);
            for item in items {
                out.push(0x01);
                encode_json_sortable(item, out);
            }
            out.push(0x00);
        }
        JsonValue::Object(entries) => {
            out.push(5);
            for (k, v) in entries {
                out.push(0x01);
                encode_escaped_bytes(k.as_bytes(), out);
                encode_json_sortable(v, out);
            }
            out.push(0x00);
        }
    }
}
