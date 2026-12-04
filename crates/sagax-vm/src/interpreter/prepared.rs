//! Pre-built lookup tables and reusable per-stage scratch buffers for the interpreter.

use rapidhash::RapidHashSet;
use sagax_core::types::{canon_f64_cmp, cmp_i64_f64};
use sagax_core::{Dialect, Result, SagaxError, ScalarValue, StandardDialect};
use sagax_data::ChunkArena;
use sagax_plan::reference::like_match;
use std::sync::OnceLock;

use super::pool::ExprPool;

/// Reusable scratch buffers avoiding per-chunk heap allocations during filter/expression passes.
#[derive(Debug, Default)]
pub struct FilterScratch {
    /// Surviving row index buffer.
    pub indices: Vec<u16>,
    /// Packed 64-bit LSB-first filter mask words.
    pub bitmap_words: Vec<u64>,
    /// Byte mask written by native JIT `MultiFilter` kernels.
    pub native_mask: Vec<u8>,
    /// Pooled registers of every Filter and Project expression of the program.
    pub pool: ExprPool,
    /// Arena for strings a predicate computes; reset per predicate.
    pub arena: ChunkArena,
    /// Reusable vector buffer for `Dialect::eval_vector` outputs.
    pub eval_vec_out: Vec<ScalarValue>,
}

impl FilterScratch {
    /// Clear vector lengths while preserving heap capacities.
    pub fn clear(&mut self) {
        self.indices.clear();
        self.bitmap_words.clear();
        self.native_mask.clear();
        self.eval_vec_out.clear();
    }
}

/// Pre-parsed pattern matcher for SQL `LIKE` / `ILIKE` predicates.
#[derive(Clone, Debug)]
pub enum PreparedLike {
    /// Exact equality (no wildcards).
    Exact(String),
    /// Trailing `%` only (`prefix%`).
    Prefix(String),
    /// Leading `%` only (`%suffix`).
    Suffix(String),
    /// Surrounding `%` only (`%needle%`).
    Contains(String),
    /// General wildcard pattern.
    Wildcard {
        /// Pattern characters (lowercased if `case_insensitive`).
        pat: Vec<char>,
        /// Case-insensitive matching flag.
        case_insensitive: bool,
    },
}

impl PreparedLike {
    /// Compile a pattern string into a specialized matcher.
    pub fn compile(pattern: &str, case_insensitive: bool) -> Self {
        if !case_insensitive && !pattern.contains('_') {
            let pct_count = pattern.bytes().filter(|&b| b == b'%').count();
            if pct_count == 0 {
                return Self::Exact(pattern.to_owned());
            }
            if pct_count == 1 {
                if let Some(prefix) = pattern.strip_suffix('%') {
                    return Self::Prefix(prefix.to_owned());
                }
                if let Some(suffix) = pattern.strip_prefix('%') {
                    return Self::Suffix(suffix.to_owned());
                }
            }
            if pct_count == 2
                && pattern.starts_with('%')
                && pattern.ends_with('%')
                && pattern.len() >= 2
            {
                return Self::Contains(pattern[1..pattern.len() - 1].to_owned());
            }
        }
        if pattern.bytes().all(|b| b == b'%') && !pattern.is_empty() {
            return Self::Prefix(String::new());
        }
        let pat: Vec<char> = if case_insensitive {
            pattern.chars().flat_map(|c| c.to_lowercase()).collect()
        } else {
            pattern.chars().collect()
        };
        Self::Wildcard {
            pat,
            case_insensitive,
        }
    }

    /// Test whether `haystack` matches the compiled pattern.
    #[inline]
    pub fn matches(&self, haystack: &str) -> bool {
        match self {
            Self::Exact(s) => haystack == s,
            Self::Prefix(p) => haystack.starts_with(p.as_str()),
            Self::Suffix(s) => haystack.ends_with(s.as_str()),
            Self::Contains(c) => haystack.contains(c.as_str()),
            Self::Wildcard {
                pat,
                case_insensitive,
            } => {
                if *case_insensitive {
                    let s: Vec<char> = haystack.chars().flat_map(|c| c.to_lowercase()).collect();
                    match_chars(&s, pat)
                } else {
                    let s: Vec<char> = haystack.chars().collect();
                    match_chars(&s, pat)
                }
            }
        }
    }
}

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

/// Pre-built hash set for O(1) `InList` membership testing under SQL 3-valued null rules.
#[derive(Clone, Debug)]
pub struct PreparedInList {
    is_null_param: bool,
    has_null: bool,
    use_fast_hash: bool,
    bool_mask: u8,
    ints: RapidHashSet<i64>,
    timestamps: RapidHashSet<i64>,
    floats: RapidHashSet<u64>,
    strings: RapidHashSet<String>,
    bytes: RapidHashSet<Vec<u8>>,
    other: Vec<ScalarValue>,
    raw_items: Vec<ScalarValue>,
}

fn canon_f64_bits(f: f64) -> u64 {
    if f.is_nan() {
        f64::NAN.to_bits()
    } else if f == 0.0 {
        0.0f64.to_bits()
    } else {
        f.to_bits()
    }
}

fn standard_dialect_digest() -> sagax_core::Digest32 {
    static DIGEST: OnceLock<sagax_core::Digest32> = OnceLock::new();
    *DIGEST.get_or_init(|| StandardDialect::new().digest())
}

impl PreparedInList {
    /// Build a lookup table from `list_val` (`ScalarValue::List` or `ScalarValue::Null`).
    pub fn build(list_val: &ScalarValue, dialect: &dyn Dialect) -> Result<Self> {
        let mut tbl = Self {
            is_null_param: false,
            has_null: false,
            use_fast_hash: dialect.digest() == standard_dialect_digest(),
            bool_mask: 0,
            ints: RapidHashSet::default(),
            timestamps: RapidHashSet::default(),
            floats: RapidHashSet::default(),
            strings: RapidHashSet::default(),
            bytes: RapidHashSet::default(),
            other: Vec::new(),
            raw_items: Vec::new(),
        };
        match list_val {
            ScalarValue::Null => {
                tbl.is_null_param = true;
                Ok(tbl)
            }
            ScalarValue::List(items) => {
                for item in items {
                    if item.is_null() {
                        tbl.has_null = true;
                        continue;
                    }
                    if !tbl.use_fast_hash {
                        tbl.raw_items.push(item.clone());
                        continue;
                    }
                    match item {
                        ScalarValue::Bool(b) => tbl.bool_mask |= 1 << u8::from(*b),
                        ScalarValue::Int64(i) => {
                            tbl.ints.insert(*i);
                        }
                        ScalarValue::Timestamp(t) => {
                            tbl.timestamps.insert(*t);
                        }
                        ScalarValue::Float64(f) => {
                            tbl.floats.insert(canon_f64_bits(*f));
                        }
                        ScalarValue::String(s) => {
                            tbl.strings.insert(s.clone());
                        }
                        ScalarValue::Bytes(b) => {
                            tbl.bytes.insert(b.clone());
                        }
                        other => tbl.other.push(other.clone()),
                    }
                }
                Ok(tbl)
            }
            other => Err(SagaxError::Execution(format!(
                "InList param not list: {other:?}"
            ))),
        }
    }

    /// Evaluate membership of `probe`, returning `None` for SQL `NULL` (3-valued).
    pub fn contains(&self, probe: &ScalarValue, dialect: &dyn Dialect) -> Option<bool> {
        if self.is_null_param || probe.is_null() {
            return None;
        }
        if !self.use_fast_hash {
            for item in &self.raw_items {
                if dialect.equals(probe, item, true) == Some(true) {
                    return Some(true);
                }
            }
            return if self.has_null { None } else { Some(false) };
        }
        let hit = match probe {
            ScalarValue::Bool(b) => (self.bool_mask & (1 << u8::from(*b))) != 0,
            ScalarValue::Int64(i) => {
                if self.ints.contains(i) {
                    true
                } else if !self.floats.is_empty() {
                    let exact = *i as f64;
                    if cmp_i64_f64(*i, exact) == core::cmp::Ordering::Equal {
                        self.floats.contains(&canon_f64_bits(exact))
                    } else {
                        self.floats.iter().any(|&bits| {
                            cmp_i64_f64(*i, f64::from_bits(bits)) == core::cmp::Ordering::Equal
                        })
                    }
                } else {
                    false
                }
            }
            ScalarValue::Timestamp(t) => self.timestamps.contains(t),
            ScalarValue::Float64(f) => {
                if self.floats.contains(&canon_f64_bits(*f)) {
                    true
                } else if !self.ints.is_empty() && f.is_finite() {
                    let approx = *f as i64;
                    if (approx as f64) == *f && self.ints.contains(&approx) {
                        true
                    } else {
                        self.ints.iter().any(|&i| {
                            cmp_i64_f64(i, *f) == core::cmp::Ordering::Equal
                                || canon_f64_cmp(i as f64, *f) == core::cmp::Ordering::Equal
                                    && cmp_i64_f64(i, *f) == core::cmp::Ordering::Equal
                        })
                    }
                } else {
                    false
                }
            }
            ScalarValue::String(s) => self.strings.contains(s.as_str()),
            ScalarValue::Bytes(b) => self.bytes.contains(b.as_slice()),
            other => self
                .other
                .iter()
                .any(|item| dialect.equals(other, item, true) == Some(true)),
        };
        if hit {
            Some(true)
        } else if self.has_null {
            None
        } else {
            Some(false)
        }
    }
}

/// Per-run parameter-derived lookup cache for `InList` and `Like` expressions.
#[derive(Debug, Default)]
pub struct PreparedParamTables {
    in_lists: Vec<(u16, PreparedInList)>,
    likes: Vec<(u16, bool, Option<PreparedLike>)>,
}

impl PreparedParamTables {
    /// Clear cached parameter tables while preserving vector capacity.
    pub fn clear(&mut self) {
        self.in_lists.clear();
        self.likes.clear();
    }

    /// Evaluate `probe IN params[param_slot]`, building and caching the hash table once per slot.
    pub fn in_list_contains(
        &mut self,
        param_slot: u16,
        list_val: &ScalarValue,
        probe: &ScalarValue,
        dialect: &dyn Dialect,
    ) -> Result<Option<bool>> {
        if let Some(pos) = self.in_lists.iter().position(|(s, _)| *s == param_slot) {
            return Ok(self.in_lists[pos].1.contains(probe, dialect));
        }
        let tbl = PreparedInList::build(list_val, dialect)?;
        let res = tbl.contains(probe, dialect);
        self.in_lists.push((param_slot, tbl));
        Ok(res)
    }

    /// Evaluate `haystack LIKE params[param_slot]`, pre-parsing the pattern once per `(slot, ci)`.
    pub fn like_matches(
        &mut self,
        param_slot: u16,
        pat_val: &ScalarValue,
        case_insensitive: bool,
        haystack: &str,
    ) -> Option<bool> {
        if let Some(pos) = self
            .likes
            .iter()
            .position(|(s, ci, _)| *s == param_slot && *ci == case_insensitive)
        {
            return self.likes[pos].2.as_ref().map(|m| m.matches(haystack));
        }
        let compiled = match pat_val {
            ScalarValue::Null => None,
            ScalarValue::String(p) => Some(PreparedLike::compile(p, case_insensitive)),
            _ => return Some(like_match(haystack, "", case_insensitive)),
        };
        let res = compiled.as_ref().map(|m| m.matches(haystack));
        self.likes.push((param_slot, case_insensitive, compiled));
        res
    }
}
