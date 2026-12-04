//! `LIKE` / `ILIKE` pattern matching without per-row allocation.
//!
//! A compiled pattern holds byte ranges into the borrowed pattern string; only the
//! case-insensitive wildcard form keeps lowercased characters, in a pool the caller owns.

use core::ops::Range;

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
    /// General wildcard pattern.
    Wildcard {
        /// Case-insensitive matching flag.
        case_insensitive: bool,
        /// Lowercased pattern characters in the caller's pool (case-insensitive only).
        chars: Range<usize>,
    },
}

impl PreparedLike {
    /// Compile `pattern`; a case-insensitive wildcard appends its lowercased characters to
    /// `pat_chars`.
    pub fn compile(pattern: &str, case_insensitive: bool, pat_chars: &mut Vec<char>) -> Self {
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
        let start = pat_chars.len();
        if case_insensitive {
            pat_chars.extend(pattern.chars().flat_map(|c| c.to_lowercase()));
        }
        Self::Wildcard {
            case_insensitive,
            chars: start..pat_chars.len(),
        }
    }

    /// Test whether `haystack` matches `pattern`, the string this matcher was compiled from.
    ///
    /// `pat_chars` is the pool passed to [`Self::compile`]; `hay_chars` is scratch for the
    /// case-insensitive form and keeps its capacity across calls.
    #[inline]
    pub fn matches(
        &self,
        pattern: &str,
        pat_chars: &[char],
        hay_chars: &mut Vec<char>,
        haystack: &str,
    ) -> bool {
        let piece = |r: &Range<usize>| pattern.get(r.clone()).unwrap_or("");
        match self {
            Self::Exact(r) => haystack == piece(r),
            Self::Prefix(r) => haystack.starts_with(piece(r)),
            Self::Suffix(r) => haystack.ends_with(piece(r)),
            Self::Contains(r) => haystack.contains(piece(r)),
            Self::Wildcard {
                case_insensitive: false,
                ..
            } => match_str(haystack, pattern),
            Self::Wildcard {
                case_insensitive: true,
                chars,
            } => {
                hay_chars.clear();
                hay_chars.extend(haystack.chars().flat_map(|c| c.to_lowercase()));
                match_chars(hay_chars, pat_chars.get(chars.clone()).unwrap_or(&[]))
            }
        }
    }
}

/// Wildcard match over lowercased character slices (`_` one character, `%` any run).
fn match_chars(s: &[char], p: &[char]) -> bool {
    let (mut si, mut pi) = (0usize, 0usize);
    let (mut star_pi, mut match_si) = (None, 0usize);
    while si < s.len() {
        if pi < p.len() && (p[pi] == '_' || p[pi] == s[si]) {
            si += 1;
            pi += 1;
        } else if pi < p.len() && p[pi] == '%' {
            star_pi = Some(pi);
            match_si = si;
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

/// The character at byte offset `i` and its encoded length.
#[inline]
fn char_at(s: &str, i: usize) -> Option<(char, usize)> {
    s.get(i..)?.chars().next().map(|c| (c, c.len_utf8()))
}

/// Same matching as [`match_chars`] decoding both strings in place, so it allocates nothing.
fn match_str(s: &str, p: &str) -> bool {
    let (mut si, mut pi) = (0usize, 0usize);
    let (mut star_pi, mut match_si) = (None, 0usize);
    while si < s.len() {
        let Some((sc, sl)) = char_at(s, si) else {
            return false;
        };
        match char_at(p, pi) {
            Some((pc, pl)) if pc == '_' || pc == sc => {
                si += sl;
                pi += pl;
            }
            Some(('%', pl)) => {
                star_pi = Some(pi + pl);
                match_si = si;
                pi += pl;
            }
            _ => match star_pi {
                Some(sp) => {
                    pi = sp;
                    match_si += sl_at(s, match_si);
                    si = match_si;
                }
                None => return false,
            },
        }
    }
    while p.as_bytes().get(pi) == Some(&b'%') {
        pi += 1;
    }
    pi == p.len()
}

#[inline]
fn sl_at(s: &str, i: usize) -> usize {
    char_at(s, i).map_or(1, |(_, l)| l)
}
