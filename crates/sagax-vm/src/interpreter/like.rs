//! `LIKE` / `ILIKE` pattern compilation.
//!
//! A compiled pattern holds a shape and, for the plain shapes, a byte range into the borrowed
//! pattern string. The matching itself is the text primitive of `sagax-simd`
//! ([`sagax_simd::text`]): the per-row path here and the vector path of the interpreter call the
//! same matcher, so they cannot disagree and no character buffer is allocated.

use core::ops::Range;

use sagax_simd::text::{LikeShape, like_bytes};

/// Pre-parsed pattern matcher for SQL `LIKE` / `ILIKE` predicates.
///
/// Every range indexes the pattern string it was compiled from, so a matcher is valid only
/// with that pattern.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PreparedLike {
    /// Exact equality (no wildcards).
    Exact(Range<usize>),
    /// Trailing `%` only (`prefix%`).
    Prefix(Range<usize>),
    /// Leading `%` only (`%suffix`).
    Suffix(Range<usize>),
    /// Surrounding `%` only (`%needle%`).
    Contains(Range<usize>),
    /// General wildcard pattern over the whole pattern string.
    Wildcard {
        /// Case-insensitive matching flag.
        case_insensitive: bool,
    },
}

impl PreparedLike {
    /// Compile `pattern`.
    pub fn compile(pattern: &str, case_insensitive: bool) -> Self {
        let len = pattern.len();
        if !case_insensitive && !pattern.contains('_') {
            let pct_count = pattern.bytes().filter(|&b| b == b'%').count();
            if pct_count == 0 {
                return Self::Exact(0..len);
            }
            if pct_count == 1 {
                if pattern.ends_with('%') {
                    return Self::Prefix(0..len - 1);
                }
                if pattern.starts_with('%') {
                    return Self::Suffix(1..len);
                }
            }
            if pct_count == 2 && len >= 2 && pattern.starts_with('%') && pattern.ends_with('%') {
                return Self::Contains(1..len - 1);
            }
        }
        if len > 0 && pattern.bytes().all(|b| b == b'%') {
            return Self::Prefix(0..0);
        }
        Self::Wildcard { case_insensitive }
    }

    /// The shape and the part of `pattern` (the string this matcher was compiled from) the
    /// matcher compares with: the range of a plain shape, the whole pattern of a wildcard.
    pub fn shape<'p>(&self, pattern: &'p str) -> (LikeShape, &'p [u8]) {
        let piece = |r: &Range<usize>| pattern.as_bytes().get(r.clone()).unwrap_or(&[]);
        match self {
            Self::Exact(r) => (LikeShape::Exact, piece(r)),
            Self::Prefix(r) => (LikeShape::Prefix, piece(r)),
            Self::Suffix(r) => (LikeShape::Suffix, piece(r)),
            Self::Contains(r) => (LikeShape::Contains, piece(r)),
            Self::Wildcard {
                case_insensitive: false,
            } => (LikeShape::Wildcard, pattern.as_bytes()),
            Self::Wildcard {
                case_insensitive: true,
            } => (LikeShape::WildcardCi, pattern.as_bytes()),
        }
    }

    /// Test whether `haystack` matches `pattern`, the string this matcher was compiled from.
    #[inline]
    pub fn matches(&self, pattern: &str, haystack: &str) -> bool {
        let (shape, piece) = self.shape(pattern);
        like_bytes(shape, haystack.as_bytes(), piece)
    }
}
