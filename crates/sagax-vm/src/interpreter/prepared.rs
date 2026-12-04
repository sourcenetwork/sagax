//! Pre-built lookup tables and reusable per-stage scratch buffers for the interpreter.

use rapidhash::RapidHashSet;
use rapidhash::v3::{RapidSecrets, rapidhash_v3_seeded};
use sagax_core::types::cmp_i64_f64;
use sagax_core::{DataType, Dialect, ParamValue, Result, SagaxError, ScalarValue};
use sagax_data::ChunkArena;
use sagax_data::vector::{ColumnData, ColumnVector};
use std::hash::{BuildHasher, RandomState};
use std::sync::OnceLock;

use sagax_simd::text::LikeShape;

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

/// Hash of a string or bytes key, seeded once per process so that a client who controls the
/// list values cannot craft keys that all land in one region of a table.
fn table_hash(key: &[u8]) -> u64 {
    static SECRETS: OnceLock<RapidSecrets> = OnceLock::new();
    rapidhash_v3_seeded(
        key,
        SECRETS.get_or_init(|| RapidSecrets::seed(RandomState::new().hash_one(0u64))),
    )
}

/// Open-addressing table of indices into a borrowed list, keyed by the bytes of each item.
///
/// The table stores no item data: a slot holds the index of a `String` or `Bytes` item, and a
/// lookup compares the probe with that item in the list the caller passes back in.
#[derive(Clone, Debug, Default)]
pub(super) struct IndexTable {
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
    /// Longest run of occupied slots, the cost of a missing probe in the worst place.
    #[cfg(test)]
    pub(super) fn longest_run(&self) -> usize {
        let n = self.slots.len();
        let mut best = 0;
        let mut run = 0;
        for i in 0..2 * n {
            if self.slots[i % n] == EMPTY_SLOT {
                run = 0;
            } else {
                run += 1;
                best = best.max(run.min(n));
            }
        }
        best
    }

    /// Empty the table and size it for `count` items, keeping its allocation when it fits.
    pub(super) fn reset(&mut self, count: usize) {
        self.slots.clear();
        if count > 0 {
            self.slots
                .resize((count * 2).next_power_of_two().max(4), EMPTY_SLOT);
        }
    }

    pub(super) fn insert(&mut self, items: &[ScalarValue], idx: u32, key: &[u8]) {
        let mask = self.slots.len() - 1;
        let mut i = table_hash(key) as usize & mask;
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

    pub(super) fn find(&self, items: &[ScalarValue], key: &[u8]) -> bool {
        if self.slots.is_empty() {
            return false;
        }
        let mask = self.slots.len() - 1;
        let mut i = table_hash(key) as usize & mask;
        loop {
            match self.slots[i] {
                EMPTY_SLOT => return false,
                idx if item_bytes(items, idx) == Some(key) => return true,
                _ => i = (i + 1) & mask,
            }
        }
    }
}

/// Empty `set` for `count` new items. It keeps its allocation unless it is far larger than the
/// list needs, so a long list that ran once does not tax every later short one.
fn reset_set<T>(set: &mut RapidHashSet<T>, count: usize) {
    if set.capacity() > count * 4 + 64 {
        *set = RapidHashSet::default();
    } else {
        set.clear();
    }
}

/// The items of an `InList` parameter (empty for a `NULL` parameter).
pub(super) fn list_items<'a>(list_val: &ParamValue<'a>) -> &'a [ScalarValue] {
    match *list_val {
        ParamValue::List(items) => items,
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
    pub fn rebuild(&mut self, list_val: &ParamValue<'_>, dialect: &dyn Dialect) -> Result<()> {
        self.is_null_param = false;
        self.has_null = false;
        // The hashed probe is the engine's equality: it runs only where the dialect declares the
        // engine's order for every type a list holds.
        self.use_fast_hash = [
            DataType::Bool,
            DataType::Int64,
            DataType::Float64,
            DataType::Timestamp,
            DataType::String,
            DataType::Bytes,
        ]
        .iter()
        .all(|t| dialect.engine_order(t));
        self.bool_mask = 0;
        self.other.clear();
        self.raw.clear();
        let items = match *list_val {
            ParamValue::Null => {
                self.is_null_param = true;
                return Ok(());
            }
            ParamValue::List(items) => items,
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
        let [mut n_int, mut n_ts, mut n_float, mut n_str, mut n_bytes] = [0usize; 5];
        if self.use_fast_hash {
            for item in items {
                match item {
                    ScalarValue::Int64(_) => n_int += 1,
                    ScalarValue::Timestamp(_) => n_ts += 1,
                    ScalarValue::Float64(_) => n_float += 1,
                    ScalarValue::String(_) => n_str += 1,
                    ScalarValue::Bytes(_) => n_bytes += 1,
                    _ => {}
                }
            }
        }
        reset_set(&mut self.ints, n_int);
        reset_set(&mut self.timestamps, n_ts);
        reset_set(&mut self.floats, n_float);
        self.strings.reset(n_str);
        self.bytes.reset(n_bytes);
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

    /// Largest capacity among the numeric sets.
    #[cfg(test)]
    pub(super) fn set_capacity(&self) -> usize {
        self.ints
            .capacity()
            .max(self.timestamps.capacity())
            .max(self.floats.capacity())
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
                        items.iter().any(|item| {
                            matches!(item, ScalarValue::Float64(f)
                                if cmp_i64_f64(*i, *f) == core::cmp::Ordering::Equal)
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
                        items.iter().any(|item| {
                            matches!(item, ScalarValue::Int64(i)
                                if cmp_i64_f64(*i, *f) == core::cmp::Ordering::Equal)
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
    /// scalar for string and bytes columns. `probe` is a pooled scalar the raw path refills in
    /// place, so a warm call allocates nothing.
    ///
    /// # Safety
    /// Any non-inline view of `col` must still have live backing memory.
    pub unsafe fn contains_row(
        &self,
        items: &[ScalarValue],
        col: &ColumnVector,
        row: usize,
        probe: &mut ScalarValue,
        dialect: &dyn Dialect,
    ) -> Option<bool> {
        if self.is_null_param || !col.validity.is_valid(row) {
            return None;
        }
        match &col.data {
            ColumnData::String(v) => {
                if let Some(view) = v.get(row) {
                    // SAFETY: the caller keeps the view's backing memory alive.
                    let bytes = unsafe { view.as_bytes() };
                    // Invalid UTF-8 is compared in its lossy form, the same text `get_scalar` produces.
                    let text = String::from_utf8_lossy(bytes);
                    if self.use_fast_hash {
                        return self.finish(self.strings.find(items, text.as_bytes()));
                    }
                    let mut buf = match std::mem::replace(probe, ScalarValue::Null) {
                        ScalarValue::String(s) => s,
                        _ => String::new(),
                    };
                    buf.clear();
                    buf.push_str(&text);
                    *probe = ScalarValue::String(buf);
                    return self.contains(items, probe, dialect);
                }
            }
            ColumnData::Bytes(v) => {
                if let Some(view) = v.get(row) {
                    // SAFETY: the caller keeps the view's backing memory alive.
                    let bytes = unsafe { view.as_bytes() };
                    if self.use_fast_hash {
                        return self.finish(self.bytes.find(items, bytes));
                    }
                    let mut buf = match std::mem::replace(probe, ScalarValue::Null) {
                        ScalarValue::Bytes(b) => b,
                        _ => Vec::new(),
                    };
                    buf.clear();
                    buf.extend_from_slice(bytes);
                    *probe = ScalarValue::Bytes(buf);
                    return self.contains(items, probe, dialect);
                }
            }
            _ => {}
        }
        // SAFETY: forwarded from the caller.
        let scalar = unsafe { col.get_scalar(row) };
        self.contains(items, &scalar, dialect)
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
#[derive(Debug)]
pub struct PreparedParamTables {
    in_lists: Vec<InEntry>,
    /// Entries of `in_lists` in use; the rest keep their allocations for the next run.
    in_live: usize,
    likes: Vec<LikeEntry>,
    builds: u64,
    /// Pooled probe the raw `IN` path refills per row.
    probe: ScalarValue,
}

impl Default for PreparedParamTables {
    fn default() -> Self {
        Self {
            in_lists: Vec::new(),
            in_live: 0,
            likes: Vec::new(),
            builds: 0,
            probe: ScalarValue::Null,
        }
    }
}

impl PreparedParamTables {
    /// Forget every table (keeping allocations) and reset the build counter.
    pub fn clear(&mut self) {
        self.in_live = 0;
        self.likes.clear();
        self.builds = 0;
    }

    /// Number of `InList` and `Like` tables built since the last [`Self::clear`].
    pub fn builds(&self) -> u64 {
        self.builds
    }

    /// The table for `probe IN params[param_slot]`, built once per slot.
    ///
    /// Probe it with [`list_items`] of the same `list_val`; the scalar is the pooled probe for
    /// [`PreparedInList::contains_row`].
    pub(super) fn in_list(
        &mut self,
        param_slot: u16,
        list_val: &ParamValue<'_>,
        dialect: &dyn Dialect,
    ) -> Result<(&PreparedInList, &mut ScalarValue)> {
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
        Ok((&self.in_lists[idx].table, &mut self.probe))
    }

    /// Evaluate `probe IN params[param_slot]`, building the table once per slot.
    pub fn in_list_contains(
        &mut self,
        param_slot: u16,
        list_val: &ParamValue<'_>,
        probe: &ScalarValue,
        dialect: &dyn Dialect,
    ) -> Result<Option<bool>> {
        let (tbl, _) = self.in_list(param_slot, list_val, dialect)?;
        Ok(tbl.contains(list_items(list_val), probe, dialect))
    }

    /// The compiled matcher of `pattern`, built once per `(slot, ci)` and per pattern storage.
    fn like_entry(
        &mut self,
        param_slot: u16,
        pattern: &str,
        case_insensitive: bool,
    ) -> &PreparedLike {
        let ident = (pattern.as_ptr() as usize, pattern.len());
        let found = self
            .likes
            .iter()
            .position(|e| e.slot == param_slot && e.case_insensitive == case_insensitive);
        let idx = match found {
            Some(p) if self.likes[p].ident == ident => p,
            other => {
                let like = PreparedLike::compile(pattern, case_insensitive);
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
        &self.likes[idx].like
    }

    /// Evaluate `haystack LIKE pattern`, compiling the pattern once per `(slot, ci)`.
    pub fn like_matches(
        &mut self,
        param_slot: u16,
        pattern: &str,
        case_insensitive: bool,
        haystack: &str,
    ) -> bool {
        self.like_entry(param_slot, pattern, case_insensitive)
            .matches(pattern, haystack)
    }

    /// The shape and pattern piece of `pattern` for the vector matcher, compiled once per
    /// `(slot, ci)`.
    pub(super) fn like_shape<'p>(
        &mut self,
        param_slot: u16,
        pattern: &'p str,
        case_insensitive: bool,
    ) -> (LikeShape, &'p [u8]) {
        self.like_entry(param_slot, pattern, case_insensitive)
            .shape(pattern)
    }
}
