//! Pre-built lookup tables and reusable per-stage scratch buffers for the interpreter.

use rapidhash::RapidHashSet;
use rapidhash::v3::rapidhash_v3;
use sagax_core::types::{canon_f64_cmp, cmp_i64_f64};
use sagax_core::{Dialect, Result, SagaxError, ScalarValue, StandardDialect};
use sagax_data::ChunkArena;
use sagax_data::vector::{ColumnData, ColumnVector};
use std::sync::OnceLock;

use super::like::PreparedLike;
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

/// Open-addressing table of indices into a borrowed list, keyed by the bytes of each item.
///
/// The table stores no item data: a slot holds the index of a `String` or `Bytes` item, and a
/// lookup compares the probe with that item in the list the caller passes back in.
#[derive(Clone, Debug, Default)]
struct IndexTable {
    slots: Vec<u32>,
}

const EMPTY_SLOT: u32 = u32::MAX;

fn item_bytes(items: &[ScalarValue], idx: u32) -> Option<&[u8]> {
    match items.get(idx as usize)? {
        ScalarValue::String(s) => Some(s.as_bytes()),
        ScalarValue::Bytes(b) => Some(b.as_slice()),
        _ => None,
    }
}

impl IndexTable {
    /// Empty the table and size it for `count` items, keeping its allocation when it fits.
    fn reset(&mut self, count: usize) {
        self.slots.clear();
        if count > 0 {
            self.slots
                .resize((count * 2).next_power_of_two().max(4), EMPTY_SLOT);
        }
    }

    fn insert(&mut self, items: &[ScalarValue], idx: u32, key: &[u8]) {
        let mask = self.slots.len() - 1;
        let mut i = rapidhash_v3(key) as usize & mask;
        loop {
            match self.slots[i] {
                EMPTY_SLOT => {
                    self.slots[i] = idx;
                    return;
                }
                other if item_bytes(items, other) == Some(key) => return,
                _ => i = (i + 1) & mask,
            }
        }
    }

    fn find(&self, items: &[ScalarValue], key: &[u8]) -> bool {
        if self.slots.is_empty() {
            return false;
        }
        let mask = self.slots.len() - 1;
        let mut i = rapidhash_v3(key) as usize & mask;
        loop {
            match self.slots[i] {
                EMPTY_SLOT => return false,
                idx if item_bytes(items, idx) == Some(key) => return true,
                _ => i = (i + 1) & mask,
            }
        }
    }
}

/// The items of an `InList` parameter (empty for a `NULL` parameter).
pub(super) fn list_items(list_val: &ScalarValue) -> &[ScalarValue] {
    match list_val {
        ScalarValue::List(items) => items,
        _ => &[],
    }
}

/// Pre-built lookup table for O(1) `InList` membership under SQL 3-valued null rules.
///
/// String and byte items are held as indices into the borrowed list, never copied, so every
/// probe passes the same `items` slice the table was built from.
#[derive(Clone, Debug, Default)]
pub struct PreparedInList {
    is_null_param: bool,
    has_null: bool,
    use_fast_hash: bool,
    bool_mask: u8,
    ints: RapidHashSet<i64>,
    timestamps: RapidHashSet<i64>,
    floats: RapidHashSet<u64>,
    strings: IndexTable,
    bytes: IndexTable,
    other: Vec<u32>,
    raw: Vec<u32>,
}

impl PreparedInList {
    /// Rebuild in place from `list_val`, keeping the allocations of the previous build.
    pub fn rebuild(&mut self, list_val: &ScalarValue, dialect: &dyn Dialect) -> Result<()> {
        self.is_null_param = false;
        self.has_null = false;
        self.use_fast_hash = dialect.digest() == standard_dialect_digest();
        self.bool_mask = 0;
        self.ints.clear();
        self.timestamps.clear();
        self.floats.clear();
        self.other.clear();
        self.raw.clear();
        self.strings.reset(0);
        self.bytes.reset(0);
        let items = match list_val {
            ScalarValue::Null => {
                self.is_null_param = true;
                return Ok(());
            }
            ScalarValue::List(items) => items,
            other => {
                return Err(SagaxError::Execution(format!(
                    "InList param not list: {other:?}"
                )));
            }
        };
        if items.len() >= EMPTY_SLOT as usize {
            return Err(SagaxError::Execution(
                "InList parameter has too many items".to_owned(),
            ));
        }
        if self.use_fast_hash {
            let n_str = items
                .iter()
                .filter(|i| matches!(i, ScalarValue::String(_)))
                .count();
            let n_bytes = items
                .iter()
                .filter(|i| matches!(i, ScalarValue::Bytes(_)))
                .count();
            self.strings.reset(n_str);
            self.bytes.reset(n_bytes);
        }
        for (idx, item) in items.iter().enumerate() {
            let idx = idx as u32;
            if item.is_null() {
                self.has_null = true;
                continue;
            }
            if !self.use_fast_hash {
                self.raw.push(idx);
                continue;
            }
            match item {
                ScalarValue::Bool(b) => self.bool_mask |= 1 << u8::from(*b),
                ScalarValue::Int64(i) => {
                    self.ints.insert(*i);
                }
                ScalarValue::Timestamp(t) => {
                    self.timestamps.insert(*t);
                }
                ScalarValue::Float64(f) => {
                    self.floats.insert(canon_f64_bits(*f));
                }
                ScalarValue::String(s) => self.strings.insert(items, idx, s.as_bytes()),
                ScalarValue::Bytes(b) => self.bytes.insert(items, idx, b),
                _ => self.other.push(idx),
            }
        }
        Ok(())
    }

    #[inline]
    fn finish(&self, hit: bool) -> Option<bool> {
        if hit {
            Some(true)
        } else if self.has_null {
            None
        } else {
            Some(false)
        }
    }

    /// Evaluate membership of `probe` in `items`, the list this table was built from,
    /// returning `None` for SQL `NULL` (3-valued).
    pub fn contains(
        &self,
        items: &[ScalarValue],
        probe: &ScalarValue,
        dialect: &dyn Dialect,
    ) -> Option<bool> {
        if self.is_null_param || probe.is_null() {
            return None;
        }
        if !self.use_fast_hash {
            let hit = self
                .raw
                .iter()
                .filter_map(|&i| items.get(i as usize))
                .any(|item| dialect.equals(probe, item, true) == Some(true));
            return self.finish(hit);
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
            ScalarValue::String(s) => self.strings.find(items, s.as_bytes()),
            ScalarValue::Bytes(b) => self.bytes.find(items, b),
            other => self
                .other
                .iter()
                .filter_map(|&i| items.get(i as usize))
                .any(|item| dialect.equals(other, item, true) == Some(true)),
        };
        self.finish(hit)
    }

    /// Evaluate membership of row `row` of `col` in `items` without building an owned
    /// scalar for string and bytes columns.
    ///
    /// # Safety
    /// Any non-inline view of `col` must still have live backing memory.
    pub unsafe fn contains_row(
        &self,
        items: &[ScalarValue],
        col: &ColumnVector,
        row: usize,
        dialect: &dyn Dialect,
    ) -> Option<bool> {
        if self.is_null_param || !col.validity.is_valid(row) {
            return None;
        }
        if self.use_fast_hash {
            match &col.data {
                ColumnData::String(v) => {
                    if let Some(view) = v.get(row) {
                        // SAFETY: the caller keeps the view's backing memory alive.
                        let bytes = unsafe { view.as_bytes() };
                        // A valid string borrows; invalid bytes take the lossy form the owned
                        // scalar path used.
                        let text = String::from_utf8_lossy(bytes);
                        return self.finish(self.strings.find(items, text.as_bytes()));
                    }
                }
                ColumnData::Bytes(v) => {
                    if let Some(view) = v.get(row) {
                        // SAFETY: the caller keeps the view's backing memory alive.
                        let bytes = unsafe { view.as_bytes() };
                        return self.finish(self.bytes.find(items, bytes));
                    }
                }
                _ => {}
            }
        }
        // vertexia: a non-standard dialect, or a column that is not a string, builds an owned
        // probe per row; add typed probes if such a dialect ever sits on a hot path.
        // SAFETY: forwarded from the caller.
        let probe = unsafe { col.get_scalar(row) };
        self.contains(items, &probe, dialect)
    }
}

#[derive(Debug, Default)]
struct InEntry {
    slot: u16,
    /// Address and length of the list the table indexes.
    ident: (usize, usize),
    table: PreparedInList,
}

#[derive(Debug)]
struct LikeEntry {
    slot: u16,
    case_insensitive: bool,
    /// Address and length of the pattern the ranges index.
    ident: (usize, usize),
    like: PreparedLike,
}

/// Per-run parameter-derived lookup cache for `InList` and `Like` expressions.
///
/// A table indexes the parameter storage it was built from. It is rebuilt when the slot's
/// storage address or length differs, and the owner clears the cache whenever the parameter
/// storage is rebuilt, so a table never reads a list or pattern that is gone or rewritten.
#[derive(Debug, Default)]
pub struct PreparedParamTables {
    in_lists: Vec<InEntry>,
    /// Entries of `in_lists` in use; the rest keep their allocations for the next run.
    in_live: usize,
    likes: Vec<LikeEntry>,
    pat_chars: Vec<char>,
    hay_chars: Vec<char>,
    builds: u64,
}

impl PreparedParamTables {
    /// Forget every table (keeping allocations) and reset the build counter.
    pub fn clear(&mut self) {
        self.in_live = 0;
        self.likes.clear();
        self.pat_chars.clear();
        self.builds = 0;
    }

    /// Number of `InList` and `Like` tables built since the last [`Self::clear`].
    pub fn builds(&self) -> u64 {
        self.builds
    }

    /// The table for `probe IN params[param_slot]`, built once per slot.
    ///
    /// Probe it with [`list_items`] of the same `list_val`.
    pub(super) fn in_list(
        &mut self,
        param_slot: u16,
        list_val: &ScalarValue,
        dialect: &dyn Dialect,
    ) -> Result<&PreparedInList> {
        let items = list_items(list_val);
        let ident = (items.as_ptr() as usize, items.len());
        let found = self.in_lists[..self.in_live]
            .iter()
            .position(|e| e.slot == param_slot);
        let idx = match found {
            Some(p) if self.in_lists[p].ident == ident => p,
            other => {
                let p = other.unwrap_or_else(|| {
                    if self.in_live == self.in_lists.len() {
                        self.in_lists.push(InEntry::default());
                    }
                    self.in_live += 1;
                    self.in_live - 1
                });
                let entry = &mut self.in_lists[p];
                entry.slot = param_slot;
                // A failed build must never look valid to the next lookup.
                entry.ident = (0, usize::MAX);
                entry.table.rebuild(list_val, dialect)?;
                entry.ident = ident;
                self.builds += 1;
                p
            }
        };
        Ok(&self.in_lists[idx].table)
    }

    /// Evaluate `probe IN params[param_slot]`, building the table once per slot.
    pub fn in_list_contains(
        &mut self,
        param_slot: u16,
        list_val: &ScalarValue,
        probe: &ScalarValue,
        dialect: &dyn Dialect,
    ) -> Result<Option<bool>> {
        let tbl = self.in_list(param_slot, list_val, dialect)?;
        Ok(tbl.contains(list_items(list_val), probe, dialect))
    }

    /// Evaluate `haystack LIKE pattern`, compiling the pattern once per `(slot, ci)`.
    pub fn like_matches(
        &mut self,
        param_slot: u16,
        pattern: &str,
        case_insensitive: bool,
        haystack: &str,
    ) -> bool {
        let ident = (pattern.as_ptr() as usize, pattern.len());
        let found = self
            .likes
            .iter()
            .position(|e| e.slot == param_slot && e.case_insensitive == case_insensitive);
        let idx = match found {
            Some(p) if self.likes[p].ident == ident => p,
            other => {
                let like = PreparedLike::compile(pattern, case_insensitive, &mut self.pat_chars);
                self.builds += 1;
                match other {
                    Some(p) => {
                        self.likes[p].ident = ident;
                        self.likes[p].like = like;
                        p
                    }
                    None => {
                        self.likes.push(LikeEntry {
                            slot: param_slot,
                            case_insensitive,
                            ident,
                            like,
                        });
                        self.likes.len() - 1
                    }
                }
            }
        };
        self.likes[idx]
            .like
            .matches(pattern, &self.pat_chars, &mut self.hay_chars, haystack)
    }
}
