//! The text primitives: compare of 16-byte string views, the LIKE shapes, and the IN probe.
//!
//! Every entry here is a scalar body in the C layout of [`crate::prim`]: byte work on views is
//! branchy and gains little from lanes, so one body serves every tier. The compare reuses the
//! selection, validity and output handling of the numeric driver, so a view compare accepts the
//! same selection and output forms as `cmp_i64`.
//!
//! Invariant: a view handed to an entry points at bytes that stay alive and unmoved for the call.

use sagax_core::vector::StringView;

use crate::CmpKind;
use crate::prim::{CmpArgs, CmpElem, ScalarK, by_op, cmp_run};

impl CmpElem for StringView {
    const ZERO: Self = StringView::EMPTY;

    #[inline(always)]
    fn test(a: Self, b: Self, op: CmpKind) -> bool {
        // SAFETY: the module invariant: every view's bytes are alive for the call.
        unsafe {
            match op {
                CmpKind::Eq => a.eq_bytes(&b),
                CmpKind::Ne => !a.eq_bytes(&b),
                CmpKind::Lt => a.cmp_bytes(&b).is_lt(),
                CmpKind::Le => a.cmp_bytes(&b).is_le(),
                CmpKind::Gt => a.cmp_bytes(&b).is_gt(),
                CmpKind::Ge => a.cmp_bytes(&b).is_ge(),
            }
        }
    }
}

unsafe fn cmp_view_op<const OP: u8>(a: &CmpArgs<StringView>) -> u32 {
    // SAFETY: the caller of the entry guarantees the arguments.
    unsafe { cmp_run::<StringView, ScalarK, OP>(a) }
}

/// Compare two String or Bytes view operands bytewise. See [`CmpArgs`].
///
/// # Safety
/// `args` must satisfy the contracts of [`CmpArgs`], and every view it reaches must point at live
/// bytes.
pub unsafe extern "C" fn cmp_view(args: *const CmpArgs<StringView>) -> u32 {
    // SAFETY: the caller guarantees `args` and what it points at.
    unsafe {
        let a = &*args;
        by_op!(a.op, cmp_view_op, a)
    }
}

// ---------------------------------------------------------------------------------------------
// LIKE

/// The shape of a compiled LIKE pattern: how the pattern piece is matched against a value. The
/// numbers are the operator bytes of the compare driver (`CmpKind` 0..5), so one driver and one
/// dispatch serve the compare and the pattern entries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum LikeShape {
    /// The value equals the piece.
    Exact = 0,
    /// The value starts with the piece.
    Prefix = 1,
    /// The value ends with the piece.
    Suffix = 2,
    /// The value contains the piece.
    Contains = 3,
    /// `%` and `_` wildcards, case-sensitive.
    Wildcard = 4,
    /// `%` and `_` wildcards over lowercased characters.
    WildcardCi = 5,
}

/// A value being matched, read through the compare driver as an element.
#[repr(transparent)]
#[derive(Clone, Copy, Default)]
pub struct LikeText(pub StringView);

impl CmpElem for LikeText {
    const ZERO: Self = LikeText(StringView::EMPTY);

    #[inline(always)]
    fn test(a: Self, b: Self, op: CmpKind) -> bool {
        // SAFETY: the module invariant: every view's bytes are alive for the call.
        let (h, p) = unsafe { (a.0.as_bytes(), b.0.as_bytes()) };
        let shape = match op as u8 {
            0 => LikeShape::Exact,
            1 => LikeShape::Prefix,
            2 => LikeShape::Suffix,
            3 => LikeShape::Contains,
            4 => LikeShape::Wildcard,
            _ => LikeShape::WildcardCi,
        };
        like_bytes(shape, h, p)
    }
}

fn contains(h: &[u8], n: &[u8]) -> bool {
    let Some(&first) = n.first() else {
        return true;
    };
    let mut i = 0;
    while let Some(at) = h[i..].iter().position(|&b| b == first) {
        let s = i + at;
        match h.get(s..s + n.len()) {
            Some(w) if w == n => return true,
            Some(_) => i = s + 1,
            None => return false,
        }
    }
    false
}

/// A position in a byte string read as characters: the byte offset of a character and, for the
/// case-insensitive reading, the index inside that character's lowercase expansion (a character
/// can lowercase to up to three).
#[derive(Clone, Copy)]
struct Cur {
    off: usize,
    sub: u8,
}

const START: Cur = Cur { off: 0, sub: 0 };

/// The character at `c` and the position after it; `None` at the end. A byte that does not start
/// a valid UTF-8 sequence reads as U+FFFD of length 1. With `ci`, characters are lowercased as
/// `str::to_lowercase` does, one expansion character at a time, without allocating.
#[inline(always)]
fn next(b: &[u8], c: Cur, ci: bool) -> Option<(char, Cur)> {
    let lead = *b.get(c.off)?;
    if lead < 0x80 {
        let ch = if ci { lead.to_ascii_lowercase() } else { lead };
        return Some((ch as char, Cur { off: c.off + 1, sub: 0 }));
    }
    let width = match lead {
        0xC2..=0xDF => 2,
        0xE0..=0xEF => 3,
        0xF0..=0xF4 => 4,
        _ => 0,
    };
    let decoded = b
        .get(c.off..c.off + width)
        .and_then(|w| core::str::from_utf8(w).ok())
        .and_then(|s| s.chars().next());
    let (ch, len) = decoded.map_or(('\u{FFFD}', 1), |ch| (ch, width));
    if !ci {
        return Some((ch, Cur { off: c.off + len, sub: 0 }));
    }
    let mut lower = ch.to_lowercase();
    let n = lower.len();
    let out = lower.nth(c.sub as usize)?;
    let after = if (c.sub as usize) + 1 < n {
        Cur { off: c.off, sub: c.sub + 1 }
    } else {
        Cur { off: c.off + len, sub: 0 }
    };
    Some((out, after))
}

/// `%` and `_` matching over the characters of `s` and `p`, the reference's `like_match` read
/// through cursors: `%` is tested first, a failed step backs up one character of `s` after the
/// last `%`.
fn wildcard(s: &[u8], p: &[u8], ci: bool) -> bool {
    let (mut si, mut pi) = (START, START);
    let mut star: Option<Cur> = None;
    let mut match_si = START;
    while let Some((sc, s_next)) = next(s, si, ci) {
        match next(p, pi, ci) {
            Some(('%', p_next)) => {
                star = Some(p_next);
                match_si = si;
                pi = p_next;
            }
            Some((pc, p_next)) if pc == '_' || pc == sc => {
                si = s_next;
                pi = p_next;
            }
            _ => match star {
                Some(sp) => {
                    pi = sp;
                    match_si = next(s, match_si, ci).map_or(match_si, |(_, n)| n);
                    si = match_si;
                }
                None => return false,
            },
        }
    }
    while let Some((pc, p_next)) = next(p, pi, ci) {
        if pc != '%' {
            return false;
        }
        pi = p_next;
    }
    true
}

/// Whether `hay` matches `piece` under `shape`: the one matcher of the vector entry and of every
/// per-value caller.
pub fn like_bytes(shape: LikeShape, hay: &[u8], piece: &[u8]) -> bool {
    match shape {
        LikeShape::Exact => hay == piece,
        LikeShape::Prefix => hay.starts_with(piece),
        LikeShape::Suffix => hay.ends_with(piece),
        LikeShape::Contains => contains(hay, piece),
        LikeShape::Wildcard => wildcard(hay, piece, false),
        LikeShape::WildcardCi => wildcard(hay, piece, true),
    }
}

unsafe fn like_op<const OP: u8>(a: &CmpArgs<LikeText>) -> u32 {
    // SAFETY: the caller of the entry guarantees the arguments.
    unsafe { cmp_run::<LikeText, ScalarK, OP>(a) }
}

/// Match String views against one pattern piece under the shape in `op` (a [`LikeShape`]
/// discriminant). `b` is the piece as a scalar view. See [`CmpArgs`].
///
/// # Safety
/// As [`cmp_view`].
pub unsafe extern "C" fn like_view(args: *const CmpArgs<LikeText>) -> u32 {
    // SAFETY: the caller guarantees `args` and what it points at.
    unsafe {
        let a = &*args;
        by_op!(a.op, like_op, a)
    }
}
