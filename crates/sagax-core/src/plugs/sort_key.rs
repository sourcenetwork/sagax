//! Bounded, order-preserving sort keys and the per-column order they must agree with.
//!
//! [`KeyWriter`] writes into a caller-owned slice and limits every key column to a
//! marker plus at most a chosen width of encoded bytes; a body longer than the width is
//! dropped and the writer records the cut. The default encoder is prefix-free, so two
//! keys that differ inside the written bytes order exactly as [`sort_cmp_column`] does,
//! and a cut key never decides a tie: the caller settles it with [`sort_cmp_column`] on
//! the full values.

use core::cmp::Ordering;

use super::dialect::Dialect;
use crate::types::{DataType, JsonValue, NullOrder, ParamValue, ScalarValue, SortDir};

/// Writer into a fixed slice that bounds the encoded bytes of one key column.
///
/// `begin_segment(width)` opens a column: its marker plus at most `width` body bytes are
/// kept. A byte past that bound (or past the slice) is dropped and sets [`KeyWriter::cut`].
/// The writer never panics and never grows.
pub struct KeyWriter<'a> {
    buf: &'a mut [u8],
    len: usize,
    seg_end: usize,
    cut: bool,
}

impl<'a> KeyWriter<'a> {
    /// Writer over `buf`, empty, with the first segment unbounded up to the slice.
    pub fn new(buf: &'a mut [u8]) -> Self {
        let seg_end = buf.len();
        Self {
            buf,
            len: 0,
            seg_end,
            cut: false,
        }
    }

    /// Open a column segment: the marker plus `width` body bytes may be written.
    pub fn begin_segment(&mut self, width: usize) {
        self.seg_end = self
            .len
            .saturating_add(1)
            .saturating_add(width)
            .min(self.buf.len());
    }

    /// Append one byte, or drop it and record the cut when the segment is full.
    #[inline]
    pub fn push(&mut self, b: u8) {
        if self.len < self.seg_end {
            self.buf[self.len] = b;
            self.len += 1;
        } else {
            self.cut = true;
        }
    }

    /// Append as many bytes of `bytes` as the segment holds; a dropped byte records the cut.
    #[inline]
    pub fn extend(&mut self, bytes: &[u8]) {
        let take = bytes.len().min(self.room());
        self.buf[self.len..self.len + take].copy_from_slice(&bytes[..take]);
        self.len += take;
        if take < bytes.len() {
            self.cut = true;
        }
    }

    /// Whether the segment holds no more bytes. An encoder stops as soon as this is true.
    #[inline]
    pub fn is_full(&self) -> bool {
        self.len >= self.seg_end
    }

    /// Bytes the segment still accepts.
    #[inline]
    pub fn room(&self) -> usize {
        self.seg_end.saturating_sub(self.len)
    }

    /// Record that the encoder stopped with bytes left to write.
    #[inline]
    pub fn mark_cut(&mut self) {
        self.cut = true;
    }

    /// Whether any byte was dropped since the writer was created.
    #[inline]
    pub fn cut(&self) -> bool {
        self.cut
    }

    /// Bytes written so far.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether nothing was written yet.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The bytes written so far.
    #[inline]
    pub fn written(&self) -> &[u8] {
        &self.buf[..self.len]
    }

    /// The bytes written from offset `from` on, for in-place complement.
    #[inline]
    pub fn written_mut(&mut self, from: usize) -> &mut [u8] {
        &mut self.buf[from.min(self.len)..self.len]
    }
}

/// Per-column order of a sort: NULL placement by `nulls` (independent of `dir`), then the
/// dialect's `compare`, reversed for `Desc`. The reference evaluator and the engine's tie
/// settling both call this, so the two share one order.
#[inline]
pub fn sort_cmp_column(
    d: &dyn Dialect,
    dir: SortDir,
    nulls: NullOrder,
    a: ParamValue<'_>,
    b: ParamValue<'_>,
) -> Ordering {
    column_order(a.is_null(), b.is_null(), dir, nulls, || d.compare(a, b))
}

/// [`sort_cmp_column`] over borrowed [`ScalarValue`]s, through [`Dialect::compare_scalar`].
/// Callers that hold scalars use it so the pair is never converted to [`ParamValue`]s.
#[inline]
pub fn sort_cmp_column_scalar(
    d: &dyn Dialect,
    dir: SortDir,
    nulls: NullOrder,
    a: &ScalarValue,
    b: &ScalarValue,
) -> Ordering {
    column_order(a.is_null(), b.is_null(), dir, nulls, || {
        d.compare_scalar(a, b)
    })
}

/// The one NULL placement and direction rule behind both per-column compares.
#[inline(always)]
fn column_order(
    a_null: bool,
    b_null: bool,
    dir: SortDir,
    nulls: NullOrder,
    cmp: impl FnOnce() -> Ordering,
) -> Ordering {
    match (a_null, b_null) {
        (true, true) => Ordering::Equal,
        (true, false) => match nulls {
            NullOrder::NullsFirst => Ordering::Less,
            NullOrder::NullsLast => Ordering::Greater,
        },
        (false, true) => match nulls {
            NullOrder::NullsFirst => Ordering::Greater,
            NullOrder::NullsLast => Ordering::Less,
        },
        (false, false) => {
            let c = cmp();
            match dir {
                SortDir::Asc => c,
                SortDir::Desc => c.reverse(),
            }
        }
    }
}

/// Destination of an encoded key: a bounded [`KeyWriter`] or an unbounded `Vec<u8>`.
///
/// One generic encoder body serves both, so the two byte layouts cannot drift apart.
pub trait KeySink {
    /// Append one byte, or drop it and record the cut.
    fn push(&mut self, b: u8);
    /// Append as many of `bytes` as fit; a dropped byte records the cut.
    fn extend(&mut self, bytes: &[u8]);
    /// Whether no more bytes are accepted.
    fn is_full(&self) -> bool;
    /// Bytes still accepted.
    fn room(&self) -> usize;
    /// Record that the encoder stopped with bytes left to write.
    fn mark_cut(&mut self);
    /// Bytes held so far, including any written before this key.
    fn written_len(&self) -> usize;
    /// The bytes from offset `from` on, for in-place complement.
    fn written_mut(&mut self, from: usize) -> &mut [u8];
}

impl KeySink for KeyWriter<'_> {
    #[inline]
    fn push(&mut self, b: u8) {
        KeyWriter::push(self, b);
    }
    #[inline]
    fn extend(&mut self, bytes: &[u8]) {
        KeyWriter::extend(self, bytes);
    }
    #[inline]
    fn is_full(&self) -> bool {
        KeyWriter::is_full(self)
    }
    #[inline]
    fn room(&self) -> usize {
        KeyWriter::room(self)
    }
    #[inline]
    fn mark_cut(&mut self) {
        KeyWriter::mark_cut(self);
    }
    #[inline]
    fn written_len(&self) -> usize {
        KeyWriter::len(self)
    }
    #[inline]
    fn written_mut(&mut self, from: usize) -> &mut [u8] {
        KeyWriter::written_mut(self, from)
    }
}

impl KeySink for Vec<u8> {
    #[inline]
    fn push(&mut self, b: u8) {
        Vec::push(self, b);
    }
    #[inline]
    fn extend(&mut self, bytes: &[u8]) {
        self.extend_from_slice(bytes);
    }
    #[inline]
    fn is_full(&self) -> bool {
        false
    }
    #[inline]
    fn room(&self) -> usize {
        usize::MAX
    }
    #[inline]
    fn mark_cut(&mut self) {}
    #[inline]
    fn written_len(&self) -> usize {
        Vec::len(self)
    }
    #[inline]
    fn written_mut(&mut self, from: usize) -> &mut [u8] {
        let from = from.min(Vec::len(self));
        &mut self[from..]
    }
}

/// Default canonical byte-order sort-key encoder matching [`ParamValue::total_cmp`].
///
/// Writes the marker (0x00 or 0xFF for NULL, 0x80 otherwise, never complemented) and then
/// the body, complemented for `Desc`, stopping as soon as `out` is full.
pub fn default_encode_sort_key(
    val: ParamValue<'_>,
    dir: SortDir,
    nulls: NullOrder,
    out: &mut KeyWriter<'_>,
) {
    encode_key(val, dir, nulls, out);
}

/// The same key as [`default_encode_sort_key`], appended in full to a growable buffer.
#[inline]
pub fn encode_sort_key_unbounded(
    val: ParamValue<'_>,
    dir: SortDir,
    nulls: NullOrder,
    out: &mut Vec<u8>,
) {
    encode_key(val, dir, nulls, out);
}

#[inline]
fn encode_key<S: KeySink>(val: ParamValue<'_>, dir: SortDir, nulls: NullOrder, out: &mut S) {
    if val.is_null() {
        out.push(match nulls {
            NullOrder::NullsFirst => 0x00,
            NullOrder::NullsLast => 0xFF,
        });
        return;
    }
    out.push(0x80);
    let body_start = out.written_len();
    encode_non_null(val, out);
    if dir == SortDir::Desc {
        for b in out.written_mut(body_start) {
            *b = !*b;
        }
    }
}

fn encode_non_null<S: KeySink>(val: ParamValue<'_>, out: &mut S) {
    match val {
        ParamValue::Null => {}
        ParamValue::Bool(b) => {
            out.push(1);
            out.push(u8::from(b));
        }
        ParamValue::Int64(v) => {
            out.push(2);
            out.extend(&encode_i64(v));
            out.push(0x80);
        }
        ParamValue::Float64(v) => {
            out.push(2);
            encode_num_f64_tail(v, out);
        }
        ParamValue::Timestamp(v) => {
            out.push(4);
            out.extend(&encode_i64(v));
        }
        ParamValue::String(s) => {
            out.push(5);
            encode_escaped_bytes(s.as_bytes(), out);
        }
        ParamValue::Bytes(b) => {
            out.push(6);
            encode_escaped_bytes(b, out);
        }
        ParamValue::Json(j) => {
            out.push(7);
            encode_json_key(j, out);
        }
        ParamValue::List(items) => {
            out.push(8);
            for item in items {
                if out.is_full() {
                    out.mark_cut();
                    return;
                }
                if item.is_null() {
                    out.push(0x01);
                } else {
                    out.push(0x02);
                    encode_non_null(item.as_param(), out);
                }
            }
            out.push(0x00);
        }
        ParamValue::FixedVector(v) => {
            // Elements first, then the end byte, so a shorter vector that is a prefix of a
            // longer one orders first, as `ParamValue::total_cmp` does.
            out.push(9);
            for &f in v {
                if out.is_full() {
                    out.mark_cut();
                    return;
                }
                out.push(0x02);
                out.extend(&encode_canon_f32(f));
            }
            out.push(0x00);
        }
    }
}

fn encode_i64(v: i64) -> [u8; 8] {
    i64_order_word(v).to_be_bytes()
}

fn encode_canon_f64(v: f64) -> [u8; 8] {
    f64_order_word(v).to_be_bytes()
}

/// The `u64` whose numeric order is the order of `v`. In the encoded key of an `Int64` or
/// `Timestamp` its big-endian bytes follow the type tag (before the descending complement, and
/// before `Int64`'s trailing `0x80` tail).
#[inline(always)]
pub fn i64_order_word(v: i64) -> u64 {
    (v as u64) ^ (1u64 << 63)
}

/// The `u64` that orders `Float64` values exactly as their encoded keys do: NaN above `+inf`
/// and `-0.0` equal to `0.0`. The key itself uses the numeric form shared with `Int64`, so these
/// bytes are not stored in it; the word is only a rank.
#[inline(always)]
pub fn f64_order_word(v: f64) -> u64 {
    let bits = crate::types::canon_f64_bits(v);
    if (bits >> 63) != 0 {
        !bits
    } else {
        bits ^ (1u64 << 63)
    }
}

/// The fixed-width type a [`KeyRanker`] ranks. Words of different kinds are not comparable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RankKind {
    /// Words from [`i64_order_word`] over `Int64` values.
    Int64,
    /// Words from [`f64_order_word`] over `Float64` values.
    Float64,
    /// Words from [`i64_order_word`] over `Timestamp` values.
    Timestamp,
}

impl RankKind {
    /// The data type whose values this kind ranks.
    pub fn data_type(self) -> DataType {
        match self {
            Self::Int64 => DataType::Int64,
            Self::Float64 => DataType::Float64,
            Self::Timestamp => DataType::Timestamp,
        }
    }
}

/// Turns the order word of one fixed-width sort key into a `u128` rank, for one direction and
/// null placement.
///
/// For two keys of one [`RankKind`], `rank(a) < rank(b)` exactly when the encoded key of `a`
/// sorts before the encoded key of `b`, and `rank(a) == rank(b)` exactly when the encoded keys
/// are equal bytes. Bits 64 and up hold the class (0 for a NULL under `NullsFirst`, 1 for a
/// value, 2 for a NULL under `NullsLast`); bits 0..64 hold the word, complemented for `Desc`.
/// NULL placement does not depend on the direction, as in the encoder.
#[derive(Clone, Copy, Debug)]
pub struct KeyRanker {
    null: u128,
    flip: u64,
}

impl KeyRanker {
    /// A ranker for one direction and null placement.
    pub fn new(dir: SortDir, nulls: NullOrder) -> Self {
        Self {
            null: match nulls {
                NullOrder::NullsFirst => 0,
                NullOrder::NullsLast => 2u128 << 64,
            },
            flip: if dir == SortDir::Desc { u64::MAX } else { 0 },
        }
    }

    /// The rank of a NULL key.
    #[inline(always)]
    pub fn null(&self) -> u128 {
        self.null
    }

    /// The rank of a key whose order word is `word`.
    #[inline(always)]
    pub fn of_word(&self, word: u64) -> u128 {
        (1u128 << 64) | u128::from(word ^ self.flip)
    }
}

fn encode_canon_f32(v: f32) -> [u8; 4] {
    let norm = if v == 0.0 {
        0.0f32
    } else if v.is_nan() {
        f32::NAN
    } else {
        v
    };
    let bits = norm.to_bits();
    let ordered = if (bits >> 31) != 0 {
        !bits
    } else {
        bits ^ (1u32 << 31)
    };
    ordered.to_be_bytes()
}

/// Escape 0x00 as 0x00 0x01 and end with 0x00 0x00. Only the first `room` input bytes can
/// reach the key, so a huge value costs the segment width, not its length.
fn encode_escaped_bytes<S: KeySink>(bytes: &[u8], out: &mut S) {
    let mut rest = bytes;
    while !rest.is_empty() && !out.is_full() {
        let window = &rest[..rest.len().min(out.room())];
        match window.iter().position(|&b| b == 0) {
            Some(i) => {
                out.extend(&window[..i]);
                out.push(0x00);
                out.push(0x01);
                rest = &rest[i + 1..];
            }
            None => {
                out.extend(window);
                rest = &rest[window.len()..];
            }
        }
    }
    out.push(0x00);
    out.push(0x00);
}

fn encode_num_f64_tail<S: KeySink>(f: f64, out: &mut S) {
    if f.is_nan() {
        out.extend(&[0xFF; 9]);
    } else if f >= 9_223_372_036_854_775_808.0 {
        out.extend(&[0xFF; 8]);
        out.push(0xFE);
        out.extend(&encode_canon_f64(f));
    } else if f < -9_223_372_036_854_775_808.0 {
        out.extend(&[0x00; 8]);
        out.push(0x01);
        out.extend(&encode_canon_f64(f));
    } else {
        out.extend(&encode_i64(f.trunc() as i64));
        let frac = f.fract();
        if frac > 0.0 {
            out.push(0x81);
            out.extend(&encode_canon_f64(frac));
        } else if frac < 0.0 {
            out.push(0x7F);
            out.extend(&encode_canon_f64(frac));
        } else {
            out.push(0x80);
        }
    }
}

fn encode_json_key<S: KeySink>(j: &JsonValue, out: &mut S) {
    match j {
        JsonValue::Null => out.push(0),
        JsonValue::Bool(b) => {
            out.push(1);
            out.push(u8::from(*b));
        }
        JsonValue::Int(i) => {
            out.push(2);
            out.extend(&encode_i64(*i));
            out.push(0x80);
        }
        JsonValue::Float(f) => {
            out.push(2);
            encode_num_f64_tail(*f, out);
        }
        JsonValue::String(s) => {
            out.push(3);
            encode_escaped_bytes(s.as_bytes(), out);
        }
        JsonValue::Array(items) => {
            out.push(4);
            for item in items {
                if out.is_full() {
                    out.mark_cut();
                    return;
                }
                out.push(1);
                encode_json_key(item, out);
            }
            out.push(0);
        }
        JsonValue::Object(entries) => {
            out.push(5);
            for (k, v) in entries {
                if out.is_full() {
                    out.mark_cut();
                    return;
                }
                out.push(1);
                encode_escaped_bytes(k.as_bytes(), out);
                encode_json_key(v, out);
            }
            out.push(0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plugs::StandardDialect;
    use crate::types::ScalarValue as S;

    const FULL: usize = 1 << 16;

    fn encode(v: &S, dir: SortDir, nulls: NullOrder, width: usize) -> (Vec<u8>, bool) {
        let mut buf = vec![0u8; 1 + width];
        let mut w = KeyWriter::new(&mut buf);
        w.begin_segment(width);
        default_encode_sort_key(v.as_param(), dir, nulls, &mut w);
        (w.written().to_vec(), w.cut())
    }

    fn samples() -> Vec<S> {
        let long = "x".repeat(50);
        let mut v = vec![
            S::Null,
            S::Bool(false),
            S::Bool(true),
            S::Timestamp(i64::MIN),
            S::Timestamp(0),
            S::Timestamp(i64::MAX),
        ];
        v.extend([i64::MIN, -1, 0, 1, i64::MAX].map(S::Int64));
        v.extend(
            [
                f64::NEG_INFINITY,
                -1e30,
                -0.5,
                -0.0,
                0.0,
                0.25,
                1.0,
                1e30,
                9_223_372_036_854_775_808.0,
                -9_223_372_036_854_777_856.0,
                f64::INFINITY,
                f64::NAN,
            ]
            .map(S::Float64),
        );
        let strs = [
            "",
            "a",
            "a\0",
            "a\0b",
            "\0",
            "\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0",
            "b",
        ];
        v.extend(strs.iter().map(|s| S::String((*s).to_owned())));
        v.extend(strs.iter().map(|s| S::Bytes(s.as_bytes().to_vec())));
        for tail in ["", "y", "z", "\0", "yy"] {
            v.push(S::String(format!("{long}{tail}")));
            v.push(S::Bytes(format!("{long}{tail}").into_bytes()));
        }
        v.push(S::String("x".repeat(500)));
        v.push(S::Bytes(vec![0u8; 100]));
        v.push(S::Bytes(vec![0u8; 101]));
        v.push(S::Bytes(vec![0xFF; 40]));
        let j = |x: JsonValue| S::Json(x);
        v.extend([
            j(JsonValue::Null),
            j(JsonValue::Bool(true)),
            j(JsonValue::Int(3)),
            j(JsonValue::Float(3.5)),
            j(JsonValue::String("s".repeat(40))),
            j(JsonValue::String("s".repeat(39) + "t")),
            j(JsonValue::Array(vec![])),
            j(JsonValue::Array(vec![JsonValue::Int(1); 20])),
            j(JsonValue::Array(vec![JsonValue::Int(1); 21])),
            j(JsonValue::Object(vec![
                ("k".into(), JsonValue::Int(1)),
                ("kk".into(), JsonValue::Null),
            ])),
        ]);
        v.extend([
            S::List(vec![]),
            S::List(vec![S::Null]),
            S::List(vec![S::Null, S::Int64(1)]),
            S::List(vec![S::Int64(1)]),
            S::List(vec![S::Int64(1), S::Int64(2)]),
            S::List(vec![S::String(long.clone()); 3]),
            S::List(vec![S::String(long.clone()), S::Null]),
        ]);
        v.extend([
            S::FixedVector(vec![]),
            S::FixedVector(vec![0.0, 1.0]),
            S::FixedVector(vec![-0.0, 1.0]),
            S::FixedVector(vec![0.0, 2.0]),
            S::FixedVector(vec![2.0]),
            S::FixedVector(vec![0.0, 0.0, 0.0]),
            S::FixedVector(vec![0.5; 30]),
            S::FixedVector([vec![0.5; 29], vec![0.75]].concat()),
        ]);
        v
    }

    #[test]
    fn scalar_column_order_equals_the_param_column_order() {
        let d = StandardDialect::new();
        let vals = samples();
        for dir in [SortDir::Asc, SortDir::Desc] {
            for nulls in [NullOrder::NullsFirst, NullOrder::NullsLast] {
                for a in &vals {
                    for b in &vals {
                        assert_eq!(
                            sort_cmp_column_scalar(&d, dir, nulls, a, b),
                            sort_cmp_column(&d, dir, nulls, a.as_param(), b.as_param()),
                            "{a:?} {b:?} {dir:?} {nulls:?}"
                        );
                        assert_eq!(
                            d.compare_scalar(a, b),
                            d.compare(a.as_param(), b.as_param())
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn bounded_key_order_matches_column_order_for_every_width() {
        let d = StandardDialect::new();
        let vals = samples();
        for width in 1..=40 {
            for dir in [SortDir::Asc, SortDir::Desc] {
                for nulls in [NullOrder::NullsFirst, NullOrder::NullsLast] {
                    let keys: Vec<_> = vals.iter().map(|v| encode(v, dir, nulls, width)).collect();
                    for (i, a) in vals.iter().enumerate() {
                        for (j, b) in vals.iter().enumerate() {
                            let want = sort_cmp_column(&d, dir, nulls, a.as_param(), b.as_param());
                            let (ka, ca) = &keys[i];
                            let (kb, cb) = &keys[j];
                            let bytes = ka.cmp(kb);
                            let ctx = format!("{a:?} vs {b:?} W={width} {dir:?} {nulls:?}");
                            if bytes != Ordering::Equal {
                                assert_eq!(bytes, want, "key bytes disagree: {ctx}");
                            } else if !ca && !cb {
                                assert_eq!(want, Ordering::Equal, "equal complete keys: {ctx}");
                            } else {
                                assert_eq!(ca, cb, "cut flag differs on equal bytes: {ctx}");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn cut_key_is_the_prefix_of_the_full_key() {
        for width in 1..=40 {
            for dir in [SortDir::Asc, SortDir::Desc] {
                for v in samples() {
                    let (full, full_cut) = encode(&v, dir, NullOrder::NullsFirst, FULL);
                    assert!(!full_cut, "{v:?} exceeds the test width");
                    let (cut, was_cut) = encode(&v, dir, NullOrder::NullsFirst, width);
                    let keep = full.len().min(1 + width);
                    assert_eq!(cut, full[..keep], "{v:?} W={width} {dir:?}");
                    assert_eq!(was_cut, full.len() > 1 + width, "{v:?} W={width}");
                }
            }
        }
    }

    #[test]
    fn values_differing_only_after_the_width_tie_with_the_cut_set() {
        let a = S::String("x".repeat(40) + "a");
        let b = S::String("x".repeat(40) + "b");
        let (ka, ca) = encode(&a, SortDir::Asc, NullOrder::NullsFirst, 8);
        let (kb, cb) = encode(&b, SortDir::Asc, NullOrder::NullsFirst, 8);
        assert_eq!(ka, kb);
        assert!(ca && cb);
        let d = StandardDialect::new();
        let ord = sort_cmp_column(
            &d,
            SortDir::Asc,
            NullOrder::NullsFirst,
            a.as_param(),
            b.as_param(),
        );
        assert_eq!(ord, Ordering::Less);
    }

    #[test]
    fn empty_value_and_null_markers() {
        let (k, cut) = encode(
            &S::String(String::new()),
            SortDir::Asc,
            NullOrder::NullsFirst,
            1,
        );
        assert_eq!(k, [0x80, 5]);
        assert!(cut, "the terminator does not fit a width of 1");
        let (k, cut) = encode(&S::Null, SortDir::Desc, NullOrder::NullsLast, 1);
        assert_eq!((k, cut), (vec![0xFF], false));
        let (k, cut) = encode(&S::Null, SortDir::Asc, NullOrder::NullsFirst, 1);
        assert_eq!((k, cut), (vec![0x00], false));
    }

    #[test]
    fn huge_value_costs_the_width_not_the_length() {
        let big = S::Bytes(vec![7u8; 8 << 20]);
        let (k, cut) = encode(&big, SortDir::Asc, NullOrder::NullsFirst, 32);
        assert_eq!(k.len(), 33);
        assert!(cut);
    }

    #[test]
    fn writer_drops_bytes_past_its_slice_without_panicking() {
        let mut buf = [0u8; 2];
        let mut w = KeyWriter::new(&mut buf);
        w.begin_segment(100);
        w.extend(&[1, 2, 3]);
        w.push(4);
        assert_eq!(w.written(), [1, 2]);
        assert!(w.cut() && w.is_full());
    }

    #[test]
    fn multi_column_key_is_the_concatenation_of_its_segments() {
        let long = "x".repeat(30);
        let cols: Vec<(S, SortDir, NullOrder)> = vec![
            (S::Int64(7), SortDir::Asc, NullOrder::NullsFirst),
            (S::String("ab".into()), SortDir::Desc, NullOrder::NullsLast),
            (S::Null, SortDir::Asc, NullOrder::NullsLast),
            (
                S::String(long.clone()),
                SortDir::Desc,
                NullOrder::NullsFirst,
            ),
            (S::Int64(9), SortDir::Asc, NullOrder::NullsFirst),
        ];
        for width in [1usize, 2, 4, 9, 16, 40] {
            let mut buf = vec![0u8; 4096];
            let mut w = KeyWriter::new(&mut buf);
            let mut want = Vec::new();
            let mut first_cut = false;
            for (v, dir, nulls) in &cols {
                w.begin_segment(width);
                default_encode_sort_key(v.as_param(), *dir, *nulls, &mut w);
                let (seg, seg_cut) = encode(v, *dir, *nulls, width);
                want.extend_from_slice(&seg);
                assert_eq!(w.cut(), seg_cut, "W={width} {v:?}");
                if seg_cut {
                    first_cut = true;
                    break;
                }
            }
            assert_eq!(w.written(), want, "W={width}");
            assert_eq!(w.cut(), first_cut, "W={width}");
        }
    }

    /// Value classes in strictly ascending order; members of one class compare equal.
    /// Written by hand, not derived from `total_cmp`, so it pins the order independently.
    fn ladder() -> Vec<Vec<S>> {
        let (i, f) = (S::Int64, S::Float64);
        let j = S::Json;
        let two53 = 9_007_199_254_740_992i64;
        let mut l: Vec<Vec<S>> = vec![
            vec![S::Null],
            vec![S::Bool(false)],
            vec![S::Bool(true)],
            vec![f(f64::NEG_INFINITY)],
            vec![f(-9_223_372_036_854_777_856.0)],
            vec![i(i64::MIN), f(-9_223_372_036_854_775_808.0)],
            vec![i(-2), f(-2.0)],
            vec![f(-1.5)],
            vec![i(-1), f(-1.0)],
            vec![f(-0.5)],
            vec![i(0), f(0.0), f(-0.0)],
            vec![f(0.5)],
            vec![i(1), f(1.0)],
            vec![f(1.5)],
            vec![i(two53), f(two53 as f64)],
            vec![i(two53 + 1)],
            vec![f((two53 + 2) as f64), i(two53 + 2)],
            vec![i(i64::MAX)],
            vec![f(9_223_372_036_854_775_808.0)],
            vec![f(1e30)],
            vec![f(f64::INFINITY)],
            vec![f(f64::NAN), f(-f64::NAN)],
            vec![S::Timestamp(i64::MIN)],
            vec![S::Timestamp(0)],
            vec![S::Timestamp(i64::MAX)],
        ];
        for s in ["", "a", "a\0", "a\0b", "b"] {
            l.push(vec![S::String(s.to_owned())]);
        }
        for b in [&[][..], &[0], &[0, 1], &[1]] {
            l.push(vec![S::Bytes(b.to_vec())]);
        }
        l.extend([
            vec![j(JsonValue::Null)],
            vec![j(JsonValue::Bool(false))],
            vec![j(JsonValue::Int(1)), j(JsonValue::Float(1.0))],
            vec![j(JsonValue::Float(1.5))],
            vec![j(JsonValue::Int(2))],
            vec![j(JsonValue::String("a".into()))],
            vec![j(JsonValue::Array(vec![]))],
            vec![j(JsonValue::Array(vec![JsonValue::Int(1)]))],
            vec![j(JsonValue::Array(vec![
                JsonValue::Float(1.0),
                JsonValue::Null,
            ]))],
            vec![j(JsonValue::Object(vec![]))],
            vec![j(JsonValue::Object(vec![("a".into(), JsonValue::Null)]))],
            vec![j(JsonValue::Object(vec![("b".into(), JsonValue::Null)]))],
            vec![S::List(vec![])],
            vec![S::List(vec![S::Null])],
            vec![S::List(vec![S::Null, i(1)])],
            vec![S::List(vec![i(1)]), S::List(vec![f(1.0)])],
            vec![S::List(vec![f(1.0), S::Null])],
            vec![S::List(vec![i(1), i(2)])],
            vec![S::List(vec![f(1.5)])],
            vec![S::FixedVector(vec![])],
            vec![S::FixedVector(vec![0.0]), S::FixedVector(vec![-0.0])],
            vec![S::FixedVector(vec![0.0, 1.0])],
            vec![S::FixedVector(vec![1.0])],
            vec![
                S::FixedVector(vec![f32::NAN]),
                S::FixedVector(vec![-f32::NAN]),
            ],
        ]);
        l
    }

    #[test]
    fn total_cmp_follows_the_hand_written_ladder() {
        let l = ladder();
        for (ca, ga) in l.iter().enumerate() {
            for (cb, gb) in l.iter().enumerate() {
                for a in ga {
                    for b in gb {
                        let want = ca.cmp(&cb);
                        assert_eq!(a.as_param().total_cmp(&b.as_param()), want, "{a:?} {b:?}");
                        assert_eq!(a.total_cmp(b), want, "{a:?} {b:?}");
                    }
                }
            }
        }
    }

    fn rank_edge_words<T: Copy>(vals: &[T], key: impl Fn(Option<T>) -> S, word: impl Fn(T) -> u64) {
        for dir in [SortDir::Asc, SortDir::Desc] {
            for nulls in [NullOrder::NullsFirst, NullOrder::NullsLast] {
                let r = KeyRanker::new(dir, nulls);
                let items: Vec<Option<T>> = core::iter::once(None)
                    .chain(vals.iter().copied().map(Some))
                    .collect();
                let enc = |o: Option<T>| {
                    let mut k = Vec::new();
                    encode_sort_key_unbounded(key(o).as_param(), dir, nulls, &mut k);
                    k
                };
                let rank = |o: Option<T>| o.map_or(r.null(), |v| r.of_word(word(v)));
                for &a in &items {
                    for &b in &items {
                        assert_eq!(
                            rank(a).cmp(&rank(b)),
                            enc(a).cmp(&enc(b)),
                            "{dir:?} {nulls:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn rank_matches_key_bytes_for_int64_and_timestamp() {
        let vals = [i64::MIN, i64::MIN + 1, -1, 0, 1, i64::MAX - 1, i64::MAX];
        rank_edge_words(&vals, |o| o.map_or(S::Null, S::Int64), i64_order_word);
        rank_edge_words(&vals, |o| o.map_or(S::Null, S::Timestamp), i64_order_word);
    }

    #[test]
    fn rank_matches_key_bytes_for_float64() {
        let two63 = 9_223_372_036_854_775_808.0f64;
        let vals = [
            f64::NAN,
            -f64::NAN,
            f64::from_bits(0x7ff0_0000_0000_0001),
            f64::from_bits(0xfff8_0000_dead_beef),
            f64::NEG_INFINITY,
            -f64::MAX,
            -two63,
            -two63 - 2048.0,
            -9_007_199_254_740_994.0,
            -1.5,
            -1.0,
            -0.5,
            -f64::MIN_POSITIVE,
            -f64::from_bits(1),
            -0.0,
            0.0,
            f64::from_bits(1),
            f64::MIN_POSITIVE,
            0.5,
            1.0,
            1.5,
            9_007_199_254_740_994.0,
            two63 - 1024.0,
            two63,
            two63 + 2048.0,
            f64::MAX,
            f64::INFINITY,
        ];
        rank_edge_words(&vals, |o| o.map_or(S::Null, S::Float64), f64_order_word);
    }
}
