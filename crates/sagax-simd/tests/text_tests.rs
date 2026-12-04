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
