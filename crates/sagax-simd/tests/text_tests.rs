//! The text primitives against their byte-level definitions: view compare, LIKE, IN, and the
//! Int64 to Float64 cast, under every selection form, validity offset and output form, on every
//! tier this machine has.

mod common;

use common::*;
use sagax_core::types::canon_f64_bits;
use sagax_core::vector::{BitsRef, CmpOut, Sel, SelOut, StringView};
use sagax_simd::CmpKind;
use sagax_simd::text::InTable;

/// Byte strings that cross the inline limit (12), the prefix width (4) and share prefixes.
fn text_pool() -> Vec<Vec<u8>> {
    let base: [&[u8]; 14] = [
        b"",
        b"a",
        b"ab",
        b"abc",
        b"abcd",
        b"abcde",
        b"abcdefghijkl",
        b"abcdefghijklm",
        b"abcdefghijklmnopqrst",
        b"abcdefghijklmnopqrsu",
        b"b",
        b"\xff\xfe",
        b"abc\x00",
        b"abcd\x00",
    ];
    let mut v: Vec<Vec<u8>> = base.iter().map(|b| b.to_vec()).collect();
    v.push(vec![b'z'; 40]);
    v.push([&[b'q'; 12][..], b"x"].concat());
    v
}

/// `n` random strings of the pool, their backing store (kept alive by the caller) and views.
struct Texts {
    _store: Vec<Vec<u8>>,
    views: Vec<StringView>,
    bytes: Vec<Vec<u8>>,
}

fn texts(rng: &mut Rng, n: usize) -> Texts {
    let pool = text_pool();
    let bytes: Vec<Vec<u8>> = (0..n)
        .map(|_| pool[rng.below(pool.len() as u64) as usize].clone())
        .collect();
    let store = bytes.clone();
    // SAFETY: `store` is moved into the result and its heap buffers do not move with it.
    let views = store
        .iter()
        .map(|b| unsafe { StringView::from_borrowed(b) })
        .collect();
    Texts {
        _store: store,
        views,
        bytes,
    }
}

fn byte_test(a: StringView, b: StringView, op: CmpKind) -> bool {
    // SAFETY: the tests keep every backing buffer alive.
    let (x, y) = unsafe { (a.as_bytes(), b.as_bytes()) };
    match op {
        CmpKind::Eq => x == y,
        CmpKind::Ne => x != y,
        CmpKind::Lt => x < y,
        CmpKind::Le => x <= y,
        CmpKind::Gt => x > y,
        CmpKind::Ge => x >= y,
    }
}

#[test]
fn cmp_view_equals_the_bytewise_order() {
    let lens = [0usize, 1, 63, 64, 65, 200];
    for t in tables() {
        let mut rng = Rng(0x5eed_0001);
        for &n in &lens {
            let (a, b) = (texts(&mut rng, n), texts(&mut rng, n));
            let scalar_text = texts(&mut rng, 1);
            let sc = scalar_text.views[0];
            for off in [0u32, 3, 5] {
                let (pa, pb) = (
                    Valid::random(&mut rng, n, off, 15),
                    Valid::random(&mut rng, n, off, 15),
                );
                for sel in selections(&mut rng, n) {
                    exercise_cmp(
                        &|op, x, y, s, o| t.cmp_view(op, x, y, s, o),
                        &byte_test,
                        &a.views,
                        &b.views,
                        (sc, sc),
                        &pa,
                        &pb,
                        &sel,
                        &format!("{:?} view", t.tier),
                    );
                }
            }
            // The byte vectors agree with the views the primitive read.
            assert!(
                a.views
                    .iter()
                    .zip(&a.bytes)
                    .all(|(v, b)| v.len() as usize == b.len())
            );
        }
    }
}

// ---------------------------------------------------------------------------------------------
// LIKE

use sagax_core::vector::NumIn;
use sagax_simd::text::{LikeShape, like_bytes};

/// The reference `like_match` (`sagax-plan`, `reference/expr.rs`), copied: the oracle of the
/// wildcard shapes. A change to the reference must change this copy; the `sagax-vm` and `pbt`
/// tests hold the real function against the same matcher.
fn like_oracle(text: &str, pattern: &str, ci: bool) -> bool {
    let lower = |s: &str| -> Vec<char> {
        if ci {
            s.chars().flat_map(|c| c.to_lowercase()).collect()
        } else {
            s.chars().collect()
        }
    };
    let (s, p) = (lower(text), lower(pattern));
    let (mut si, mut pi) = (0usize, 0usize);
    let (mut star_pi, mut match_si) = (None, 0usize);
    while si < s.len() {
        if pi < p.len() && p[pi] == '%' {
            star_pi = Some(pi);
            match_si = si;
            pi += 1;
        } else if pi < p.len() && (p[pi] == '_' || p[pi] == s[si]) {
            si += 1;
            pi += 1;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            match_si += 1;
            si = match_si;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '%' {
        pi += 1;
    }
    pi == p.len()
}

const PATTERNS: &[&str] = &[
    "",
    "%",
    "%%",
    "abc",
    "abc%",
    "%abc",
    "%abc%",
    "a_c",
    "a%c",
    "_",
    "__",
    "a%b%c",
    "%a%b%",
    "ÄB%",
    "%é_",
    "日_語",
    "%語",
    "i̇%",
    "İ",
    "_bc",
    "abc_%",
    "%_%",
    "a\\_c",
    "ab%cd%ef",
    "ABC",
    "%ABC%",
    "abcdefghijklmnopq%",
    "%nopqrstuvwxyz",
    "%klmnop%",
];
const HAYSTACKS: &[&str] = &[
    "",
    "abc",
    "xabcx",
    "ABC",
    "abcd",
    "a%c",
    "a_c",
    "äbc",
    "ÄBC",
    "日本語",
    "é",
    "éa",
    "éaa",
    "İ",
    "i̇",
    "abXcdYef",
    "aXbYc",
    "%",
    "%x",
    "abc%d",
    "_",
    "a_",
    "abcdefghijklmnopqrstuvwxyz",
    "abcdefghijklmnopq",
    "xxabcdefghijklmnopqrstuvwxyz",
    "ÄB",
    "äb",
    "ab%cd%ef",
];

/// The shape of `pattern` the way the interpreter compiles it, and the piece the shape matches.
fn shape_of(pattern: &str, ci: bool) -> (LikeShape, &str) {
    let len = pattern.len();
    if !ci && !pattern.contains('_') {
        let pct = pattern.bytes().filter(|&b| b == b'%').count();
        match pct {
            0 => return (LikeShape::Exact, pattern),
            1 if pattern.ends_with('%') => return (LikeShape::Prefix, &pattern[..len - 1]),
            1 if pattern.starts_with('%') => return (LikeShape::Suffix, &pattern[1..]),
            2 if len >= 2 && pattern.starts_with('%') && pattern.ends_with('%') => {
                return (LikeShape::Contains, &pattern[1..len - 1]);
            }
            _ => {}
        }
    }
    (
        if ci {
            LikeShape::WildcardCi
        } else {
            LikeShape::Wildcard
        },
        pattern,
    )
}

#[test]
fn like_bytes_equals_the_reference_on_every_pattern_and_value() {
    for pattern in PATTERNS {
        for ci in [false, true] {
            let (shape, piece) = shape_of(pattern, ci);
            // A pattern of only `%` matches everything; the interpreter compiles it to an empty prefix.
            let (shape, piece) = if !pattern.is_empty() && pattern.bytes().all(|b| b == b'%') {
                (LikeShape::Prefix, "")
            } else {
                (shape, piece)
            };
            for hay in HAYSTACKS {
                assert_eq!(
                    like_bytes(shape, hay.as_bytes(), piece.as_bytes()),
                    like_oracle(hay, pattern, ci),
                    "{hay:?} {} {pattern:?}",
                    if ci { "ILIKE" } else { "LIKE" }
                );
            }
        }
    }
}

#[test]
fn like_entry_applies_selection_validity_and_output_forms() {
    for t in tables() {
        let mut rng = Rng(0x5eed_0017);
        for n in [0usize, 1, 63, 64, 65, 130] {
            let hays: Vec<&str> = (0..n)
                .map(|_| HAYSTACKS[rng.below(HAYSTACKS.len() as u64) as usize])
                .collect();
            // SAFETY: `hays` borrows static strings.
            let views: Vec<StringView> = hays
                .iter()
                .map(|h| unsafe { StringView::from_borrowed(h.as_bytes()) })
                .collect();
            for off in [0u32, 3] {
                let valid = Valid::random(&mut rng, n, off, 15);
                for sel in selections(&mut rng, n) {
                    for pattern in ["abc%", "%bc%", "a_c", "ÄB%", "%é_"] {
                        for ci in [false, true] {
                            let (shape, piece) = shape_of(pattern, ci);
                            let want: Vec<usize> = sel
                                .rows
                                .iter()
                                .map(|&r| r as usize)
                                .filter(|&r| valid.flags[r] && like_oracle(hays[r], pattern, ci))
                                .collect();
                            for form in sel.forms() {
                                let mut idx = vec![u16::MAX; n];
                                let k = t
                                    .like(
                                        shape,
                                        NumIn::Col(&views, valid.bits()),
                                        piece.as_bytes(),
                                        form,
                                        CmpOut::Filter(SelOut::Idx(&mut idx)),
                                    )
                                    .unwrap();
                                let got: Vec<usize> =
                                    idx[..k].iter().map(|&r| r as usize).collect();
                                assert_eq!(got, want, "{:?} {pattern:?} ci {ci} n {n}", t.tier);
                                let mut bits = vec![u64::MAX; n.div_ceil(64)];
                                let k = t
                                    .like(
                                        shape,
                                        NumIn::Col(&views, valid.bits()),
                                        piece.as_bytes(),
                                        form,
                                        CmpOut::Filter(SelOut::Bits(&mut bits)),
                                    )
                                    .unwrap();
                                assert_eq!(
                                    bits,
                                    word_bits(want.iter().copied(), n),
                                    "bits {pattern:?}"
                                );
                                assert_eq!(k, want.len());
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Probe `n` rows against an item list under every selection form, validity offset and output
/// form: `hit(r)` is the oracle's membership of row `r`.
#[allow(clippy::too_many_arguments)]
fn exercise_in(
    call: &dyn Fn(bool, BitsRef, Sel<'_>, CmpOut<'_>) -> sagax_core::Result<usize>,
    hit: &dyn Fn(usize) -> bool,
    rng: &mut Rng,
    n: usize,
    has_null: bool,
    tag: &str,
) {
    for off in [0u32, 5] {
        let valid = Valid::random(rng, n, off, 15);
        for sel in selections(rng, n) {
            let active: Vec<usize> = sel
                .rows
                .iter()
                .map(|&r| r as usize)
                .filter(|&r| valid.flags[r])
                .collect();
            let found: Vec<usize> = active.iter().copied().filter(|&r| hit(r)).collect();
            for form in sel.forms() {
                let ctx = format!(
                    "{tag} n {n} off {off} sel {} null {has_null}",
                    sel.rows.len()
                );
                let mut idx = vec![u16::MAX; n];
                let k = call(
                    has_null,
                    valid.bits(),
                    form,
                    CmpOut::Filter(SelOut::Idx(&mut idx)),
                )
                .unwrap();
                let got: Vec<usize> = idx[..k].iter().map(|&r| r as usize).collect();
                assert_eq!(got, found, "idx out, {ctx}");
                let mut bits = vec![u64::MAX; n.div_ceil(64)];
                let k = call(
                    has_null,
                    valid.bits(),
                    form,
                    CmpOut::Filter(SelOut::Bits(&mut bits)),
                )
                .unwrap();
                assert_eq!(bits, word_bits(found.iter().copied(), n), "bits out, {ctx}");
                assert_eq!(k, found.len(), "bits count, {ctx}");
                // Bool: true on a hit, false on a miss, unknown on a miss when the list holds a NULL.
                let mut vals = vec![u64::MAX; n.div_ceil(64)];
                let mut ok = vec![u64::MAX; n.div_ceil(64)];
                let k = call(
                    has_null,
                    valid.bits(),
                    form,
                    CmpOut::Bool {
                        vals: &mut vals,
                        valid: &mut ok,
                    },
                )
                .unwrap();
                assert_eq!(k, found.len(), "bool count, {ctx}");
                assert_eq!(
                    vals,
                    word_bits(found.iter().copied(), n),
                    "bool vals, {ctx}"
                );
                let known = active.iter().copied().filter(|&r| hit(r) || !has_null);
                assert_eq!(ok, word_bits(known, n), "bool validity, {ctx}");
            }
        }
    }
}

const LIST_SIZES: [usize; 5] = [0, 1, 5, 40, 300];
const ROW_COUNTS: [usize; 4] = [0, 65, 130, 200];

#[test]
fn in_i64_equals_membership() {
    let pool = [i64::MIN, -1, 0, 1, 2, 3, i64::MAX, 1 << 53, (1 << 53) + 1];
    for t in tables() {
        let mut rng = Rng(0x5eed_0019);
        for &k in &LIST_SIZES {
            let items: Vec<i64> = (0..k)
                .map(|_| pool[rng.below(pool.len() as u64) as usize])
                .collect();
            let mut tbl = InTable::default();
            tbl.reset(k);
            items.iter().for_each(|&i| tbl.insert_word(i as u64));
            for &n in &ROW_COUNTS {
                let vals: Vec<i64> = (0..n)
                    .map(|_| pool[rng.below(pool.len() as u64) as usize])
                    .collect();
                for has_null in [false, true] {
                    exercise_in(
                        &|hn, valid, sel, out| t.in_i64(&tbl, hn, &vals, valid, sel, out),
                        &|r| items.contains(&vals[r]),
                        &mut rng,
                        n,
                        has_null,
                        &format!("i64 {:?} items {k}", t.tier),
                    );
                }
            }
        }
    }
}

/// Float membership as SQL equality: signed zeros equal, every NaN equal.
fn f64_same(a: f64, b: f64) -> bool {
    a == b || (a.is_nan() && b.is_nan())
}

#[test]
fn in_f64_equals_membership_with_zero_and_nan_payloads() {
    let pool = [
        0.0,
        -0.0,
        f64::NAN,
        f64::from_bits(0x7ff8_0000_0000_0001),
        f64::from_bits(0xfff8_0000_0000_0002),
        f64::INFINITY,
        f64::NEG_INFINITY,
        1.5,
        2.0,
        9_007_199_254_740_993.0,
    ];
    for t in tables() {
        let mut rng = Rng(0x5eed_0020);
        for &k in &LIST_SIZES {
            let items: Vec<f64> = (0..k)
                .map(|_| pool[rng.below(pool.len() as u64) as usize])
                .collect();
            let mut tbl = InTable::default();
            tbl.reset(k);
            items
                .iter()
                .for_each(|&f| tbl.insert_word(canon_f64_bits(f)));
            for &n in &ROW_COUNTS {
                let vals: Vec<f64> = (0..n)
                    .map(|_| pool[rng.below(pool.len() as u64) as usize])
                    .collect();
                for has_null in [false, true] {
                    exercise_in(
                        &|hn, valid, sel, out| t.in_f64(&tbl, hn, &vals, valid, sel, out),
                        &|r| items.iter().any(|&i| f64_same(i, vals[r])),
                        &mut rng,
                        n,
                        has_null,
                        &format!("f64 {:?} items {k}", t.tier),
                    );
                }
            }
        }
    }
}

#[test]
fn in_view_equals_membership_on_strings_and_bytes() {
    for t in tables() {
        let mut rng = Rng(0x5eed_0021);
        for &k in &LIST_SIZES {
            let list = texts(&mut rng, k);
            let mut tbl = InTable::default();
            tbl.reset(k);
            // SAFETY: `list` keeps the item bytes alive for the whole loop body.
            list.views
                .iter()
                .for_each(|&v| unsafe { tbl.insert_view(v) });
            for &n in &ROW_COUNTS {
                let col = texts(&mut rng, n);
                for has_null in [false, true] {
                    exercise_in(
                        &|hn, valid, sel, out| t.in_view(&tbl, hn, &col.views, valid, sel, out),
                        &|r| list.bytes.contains(&col.bytes[r]),
                        &mut rng,
                        n,
                        has_null,
                        &format!("view {:?} items {k}", t.tier),
                    );
                }
            }
        }
    }
}

#[test]
fn in_rejects_a_validity_window_of_another_length() {
    let t = &tables()[0];
    let tbl = InTable::default();
    let vals = [1i64, 2, 3];
    let mut idx = [0u16; 3];
    let valid = BitsRef::all_ones(2);
    assert!(
        t.in_i64(
            &tbl,
            false,
            &vals,
            valid,
            Sel::All(3),
            CmpOut::Filter(SelOut::Idx(&mut idx))
        )
        .is_err()
    );
}

#[test]
fn cast_i64_f64_equals_the_reference_cast_under_every_form() {
    // The reference cast is `i as f64` (`cast_value`, sagax-plan reference/expr.rs).
    let pool = [
        i64::MIN,
        i64::MAX,
        1 << 53,
        (1 << 53) + 1,
        (1 << 53) - 1,
        -(1 << 53) - 1,
        0,
        -1,
        1,
        12345,
    ];
    for t in tables() {
        let mut rng = Rng(0x5eed_0020);
        for n in [0usize, 1, 63, 64, 65, 130, 1025] {
            let vals: Vec<i64> = (0..n)
                .map(|_| pool[rng.below(pool.len() as u64) as usize])
                .collect();
            for off in [0u32, 3] {
                let valid = Valid::random(&mut rng, n, off, 15);
                for sel in selections(&mut rng, n) {
                    let on = |r: usize| sel.rows.contains(&(r as u16)) && valid.flags[r];
                    for form in sel.forms() {
                        let mut out = vec![f64::from_bits(u64::MAX); n];
                        let mut ok = vec![u64::MAX; n.div_ceil(64)];
                        let k = t
                            .cast_i64_f64(&vals, valid.bits(), form, &mut out, &mut ok)
                            .unwrap();
                        let want: Vec<f64> = (0..n)
                            .map(|r| if on(r) { vals[r] as f64 } else { 0.0 })
                            .collect();
                        assert_eq!(
                            out.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
                            want.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
                            "{:?} n {n} off {off}",
                            t.tier
                        );
                        assert_eq!(ok, word_bits((0..n).filter(|&r| on(r)), n));
                        assert_eq!(k, (0..n).filter(|&r| on(r)).count());
                    }
                }
            }
        }
    }
}

#[test]
fn cast_i64_f64_rejects_a_selection_index_past_the_rows() {
    let t = &tables()[0];
    let (mut out, mut ok) = ([0.0f64; 4], [0u64; 1]);
    let ix = [9u16];
    assert!(
        t.cast_i64_f64(
            &[1, 2, 3, 4],
            BitsRef::all_ones(4),
            Sel::Idx(&ix),
            &mut out,
            &mut ok
        )
        .is_err()
    );
}

#[test]
fn rewrite_int_col_equals_the_exact_compare_and_runs_through_cmp_i64() {
    use core::cmp::Ordering;
    use sagax_core::types::cmp_i64_f64;
    use sagax_simd::mixed::{IntCmp, flip, rewrite_int_col};
    let ints = [
        i64::MIN,
        i64::MIN + 1,
        -(1 << 53) - 1,
        -2,
        -1,
        0,
        1,
        2,
        (1 << 53) - 1,
        1 << 53,
        (1 << 53) + 1,
        i64::MAX - 1,
        i64::MAX,
    ];
    let floats = [
        0.0,
        -0.0,
        0.5,
        -0.5,
        1.5,
        2.0,
        9_007_199_254_740_992.0,
        9_223_372_036_854_775_808.0,
        -9_223_372_036_854_775_808.0,
        -9_223_372_036_854_777_856.0,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::MIN_POSITIVE,
        f64::MAX,
    ];
    let holds = |op: CmpKind, o: Ordering| match op {
        CmpKind::Eq => o == Ordering::Equal,
        CmpKind::Ne => o != Ordering::Equal,
        CmpKind::Lt => o == Ordering::Less,
        CmpKind::Le => o != Ordering::Greater,
        CmpKind::Gt => o == Ordering::Greater,
        CmpKind::Ge => o != Ordering::Less,
    };
    assert_eq!(flip(CmpKind::Lt), CmpKind::Gt);
    for op in OPS {
        for x in floats {
            for param_left in [false, true] {
                let rw = rewrite_int_col(op, x, param_left);
                for c in ints {
                    // `c op x`, or `x op c` which is `c flip(op) x`; NaN is above every integer.
                    let want = if param_left {
                        holds(op, cmp_i64_f64(c, x).reverse())
                    } else {
                        holds(op, cmp_i64_f64(c, x))
                    };
                    let got = match rw {
                        IntCmp::Const(b) => b,
                        IntCmp::Cmp(k, bound) => holds(k, c.cmp(&bound)),
                    };
                    assert_eq!(got, want, "{op:?} c {c} x {x:?} left {param_left}");
                }
            }
        }
    }
}
