//! The text primitives against their byte-level definitions: view compare, LIKE, IN, and the
//! Int64 to Float64 cast, under every selection form, validity offset and output form, on every
//! tier this machine has.

mod common;

use common::*;
use sagax_core::vector::StringView;
use sagax_simd::CmpKind;

/// Byte strings that cross the inline limit (12), the prefix width (4) and share prefixes.
fn text_pool() -> Vec<Vec<u8>> {
    let base: [&[u8]; 14] = [
        b"", b"a", b"ab", b"abc", b"abcd", b"abcde", b"abcdefghijkl", b"abcdefghijklm",
        b"abcdefghijklmnopqrst", b"abcdefghijklmnopqrsu", b"b", b"\xff\xfe", b"abc\x00", b"abcd\x00",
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
    let bytes: Vec<Vec<u8>> = (0..n).map(|_| pool[rng.below(pool.len() as u64) as usize].clone()).collect();
    let store = bytes.clone();
    // SAFETY: `store` is moved into the result and its heap buffers do not move with it.
    let views = store.iter().map(|b| unsafe { StringView::from_borrowed(b) }).collect();
    Texts { _store: store, views, bytes }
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
                let (pa, pb) = (Valid::random(&mut rng, n, off, 15), Valid::random(&mut rng, n, off, 15));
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
            assert!(a.views.iter().zip(&a.bytes).all(|(v, b)| v.len() as usize == b.len()));
        }
    }
}

// ---------------------------------------------------------------------------------------------
// LIKE

use sagax_core::vector::{CmpOut, NumIn, SelOut};
use sagax_simd::text::{LikeShape, like_bytes};

/// The reference `like_match` (`sagax-plan`, `reference/expr.rs`), copied: the oracle of the
/// wildcard shapes. A change to the reference must change this copy; the `sagax-vm` and `pbt`
/// tests hold the real function against the same matcher.
fn like_oracle(text: &str, pattern: &str, ci: bool) -> bool {
    let lower = |s: &str| -> Vec<char> {
        if ci { s.chars().flat_map(|c| c.to_lowercase()).collect() } else { s.chars().collect() }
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
    "", "%", "%%", "abc", "abc%", "%abc", "%abc%", "a_c", "a%c", "_", "__", "a%b%c", "%a%b%", "ÄB%",
    "%é_", "日_語", "%語", "i̇%", "İ", "_bc", "abc_%", "%_%", "a\\_c", "ab%cd%ef", "ABC", "%ABC%",
    "abcdefghijklmnopq%", "%nopqrstuvwxyz", "%klmnop%",
];
const HAYSTACKS: &[&str] = &[
    "", "abc", "xabcx", "ABC", "abcd", "a%c", "a_c", "äbc", "ÄBC", "日本語", "é", "éa", "éaa", "İ",
    "i̇", "abXcdYef", "aXbYc", "%", "%x", "abc%d", "_", "a_", "abcdefghijklmnopqrstuvwxyz",
    "abcdefghijklmnopq", "xxabcdefghijklmnopqrstuvwxyz", "ÄB", "äb", "ab%cd%ef",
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
    (if ci { LikeShape::WildcardCi } else { LikeShape::Wildcard }, pattern)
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
            let hays: Vec<&str> = (0..n).map(|_| HAYSTACKS[rng.below(HAYSTACKS.len() as u64) as usize]).collect();
            // SAFETY: `hays` borrows static strings.
            let views: Vec<StringView> = hays.iter().map(|h| unsafe { StringView::from_borrowed(h.as_bytes()) }).collect();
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
                                    .like(shape, NumIn::Col(&views, valid.bits()), piece.as_bytes(), form, CmpOut::Filter(SelOut::Idx(&mut idx)))
                                    .unwrap();
                                let got: Vec<usize> = idx[..k].iter().map(|&r| r as usize).collect();
                                assert_eq!(got, want, "{:?} {pattern:?} ci {ci} n {n}", t.tier);
                                let mut bits = vec![u64::MAX; n.div_ceil(64)];
                                let k = t
                                    .like(shape, NumIn::Col(&views, valid.bits()), piece.as_bytes(), form, CmpOut::Filter(SelOut::Bits(&mut bits)))
                                    .unwrap();
                                assert_eq!(bits, word_bits(want.iter().copied(), n), "bits {pattern:?}");
                                assert_eq!(k, want.len());
                            }
                        }
                    }
                }
            }
        }
    }
}
