//! Pre-built lookup tables and reusable per-stage scratch buffers for the interpreter.

use sagax_core::types::{canon_f64_bits, cmp_i64_f64};
use sagax_core::{DataType, Dialect, ParamValue, Result, SagaxError, ScalarValue};
use sagax_data::vector::{ColumnData, ColumnVector};
use sagax_data::{ChunkArena, StringView};
use sagax_simd::text::{IN_EMPTY, InTable, LikeShape};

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

/// The items of an `InList` parameter (empty for a `NULL` parameter).
pub(super) fn list_items<'a>(list_val: &ParamValue<'a>) -> &'a [ScalarValue] {
    match *list_val {
        ParamValue::List(items) => items,
        _ => &[],
    }
}

/// Bits of [`PreparedInList::fast`]: the types whose dialect order is the engine's, so a hashed
/// table answers for them.
const T_BOOL: u8 = 1;
const T_INT: u8 = 2;
const T_FLOAT: u8 = 4;
const T_TS: u8 = 8;
const T_STR: u8 = 16;
const T_BYTES: u8 = 32;

/// The type bit a probe or an item has a table for; `None` for NULL and the nested types.
fn type_bit(v: &ScalarValue) -> Option<u8> {
    Some(match v {
        ScalarValue::Bool(_) => T_BOOL,
        ScalarValue::Int64(_) => T_INT,
        ScalarValue::Float64(_) => T_FLOAT,
        ScalarValue::Timestamp(_) => T_TS,
        ScalarValue::String(_) => T_STR,
        ScalarValue::Bytes(_) => T_BYTES,
        _ => return None,
    })
}

/// Pre-built lookup table for O(1) `InList` membership under SQL 3-valued null rules.
///
/// Fixed-width items are held as key words and String and Bytes items as views into the borrowed
/// list, in [`InTable`]s the vector probe and the per-value probe both read, so every probe passes
/// the same `items` slice the table was built from. An item of a type whose dialect order is not
/// the engine's, and an item of a nested type, is kept as an index in `raw` and compared with the
/// dialect's `equals`.
#[derive(Clone, Debug, Default)]
pub struct PreparedInList {
    is_null_param: bool,
    has_null: bool,
    /// Type bits the dialect orders as the engine does.
    fast: u8,
    bool_mask: u8,
    ints: InTable,
    timestamps: InTable,
    floats: InTable,
    strings: InTable,
    bytes: InTable,
    raw: Vec<u32>,
}

impl PreparedInList {
    /// Rebuild in place from `list_val`, keeping the allocations of the previous build.
    pub fn rebuild(&mut self, list_val: &ParamValue<'_>, dialect: &dyn Dialect) -> Result<()> {
        self.is_null_param = false;
        self.has_null = false;
        // A hashed table is the engine's equality: a type uses one only where the dialect
        // declares the engine's order for it.
        self.fast = [
            (DataType::Bool, T_BOOL),
            (DataType::Int64, T_INT),
            (DataType::Float64, T_FLOAT),
            (DataType::Timestamp, T_TS),
            (DataType::String, T_STR),
            (DataType::Bytes, T_BYTES),
        ]
        .iter()
        .filter(|(ty, _)| dialect.engine_order(ty))
        .fold(0, |m, (_, bit)| m | bit);
        self.bool_mask = 0;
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
        if items.len() >= IN_EMPTY as usize {
            return Err(SagaxError::Execution(
                "InList parameter has too many items".to_owned(),
            ));
        }
        let mut n = [0usize; 6];
        for item in items {
            if let Some(bit) = type_bit(item).filter(|b| self.fast & b != 0) {
                n[bit.trailing_zeros() as usize] += 1;
            }
        }
        self.ints.reset(n[1]);
        self.floats.reset(n[2]);
        self.timestamps.reset(n[3]);
        self.strings.reset(n[4]);
        self.bytes.reset(n[5]);
        for (idx, item) in items.iter().enumerate() {
            if item.is_null() {
                self.has_null = true;
                continue;
            }
            if type_bit(item).is_none_or(|b| self.fast & b == 0) {
                self.raw.push(idx as u32);
                continue;
            }
            match item {
                ScalarValue::Bool(b) => self.bool_mask |= 1 << u8::from(*b),
                ScalarValue::Int64(i) => self.ints.insert_word(*i as u64),
                ScalarValue::Timestamp(t) => self.timestamps.insert_word(*t as u64),
                ScalarValue::Float64(f) => self.floats.insert_word(canon_f64_bits(*f)),
                // SAFETY: the views borrow the list, whose storage the owner keeps unchanged for
                // as long as this table is probed (it rebuilds when the list's address or length
                // changes and the cache clears with the parameters).
                ScalarValue::String(s) => unsafe {
                    self.strings
                        .insert_view(StringView::from_borrowed(s.as_bytes()));
                },
                ScalarValue::Bytes(b) => unsafe {
                    self.bytes.insert_view(StringView::from_borrowed(b));
                },
                _ => {}
            }
        }
        Ok(())
    }

    /// Largest slot capacity among the tables.
    #[cfg(test)]
    pub(super) fn set_capacity(&self) -> usize {
        [
            &self.ints,
            &self.timestamps,
            &self.floats,
            &self.strings,
            &self.bytes,
        ]
        .iter()
        .map(|t| t.slot_capacity())
        .max()
        .unwrap_or(0)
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

    /// Whether the list holds a NULL item (a valid row that is not found is then NULL).
    pub(super) fn has_null(&self) -> bool {
        self.has_null
    }

    /// The table a vector probe of a column of `data` reads, `None` when the probe cannot answer
    /// for the whole list on its own: a NULL list, an item compared through the dialect, an Int64
    /// column against Float64 items (or the reverse, the question-7 mixed list), a Bool or nested
    /// column. Such a column runs the per-value probe.
    pub(super) fn probe_table(&self, data: &ColumnData) -> Option<&InTable> {
        if self.is_null_param || !self.raw.is_empty() {
            return None;
        }
        match data {
            ColumnData::Int64(_) if self.fast & T_INT != 0 && self.floats.is_empty() => {
                Some(&self.ints)
            }
            ColumnData::Timestamp(_) if self.fast & T_TS != 0 => Some(&self.timestamps),
            ColumnData::Float64(_) if self.fast & T_FLOAT != 0 && self.ints.is_empty() => {
                Some(&self.floats)
            }
            ColumnData::String(_) if self.fast & T_STR != 0 => Some(&self.strings),
            ColumnData::Bytes(_) if self.fast & T_BYTES != 0 => Some(&self.bytes),
            _ => None,
        }
    }

    fn raw_hit(&self, items: &[ScalarValue], probe: &ScalarValue, dialect: &dyn Dialect) -> bool {
        self.raw
            .iter()
            .filter_map(|&i| items.get(i as usize))
            .any(|item| dialect.equals(probe, item, true) == Some(true))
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
        let hit = match type_bit(probe) {
            // A type with no table (nested values) compares with the items kept for the dialect.
            None => self.raw_hit(items, probe, dialect),
            // A type the dialect orders differently compares with every item.
            Some(bit) if self.fast & bit == 0 => items
                .iter()
                .filter(|item| !item.is_null())
                .any(|item| dialect.equals(probe, item, true) == Some(true)),
            Some(_) => self.table_hit(items, probe) || self.raw_hit(items, probe, dialect),
        };
        self.finish(hit)
    }

    /// Whether the tables of the types the dialect orders as the engine does hold `probe`
    /// (Int64 and Float64 compare across, exactly, when both have tables).
    fn table_hit(&self, items: &[ScalarValue], probe: &ScalarValue) -> bool {
        let both = self.fast & (T_INT | T_FLOAT) == T_INT | T_FLOAT;
        match probe {
            ScalarValue::Bool(b) => (self.bool_mask & (1 << u8::from(*b))) != 0,
            ScalarValue::Int64(i) => {
                if self.ints.contains_word(*i as u64) {
                    true
                } else if both && !self.floats.is_empty() {
                    let exact = *i as f64;
                    if cmp_i64_f64(*i, exact) == core::cmp::Ordering::Equal {
                        self.floats.contains_word(canon_f64_bits(exact))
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
            ScalarValue::Timestamp(t) => self.timestamps.contains_word(*t as u64),
            ScalarValue::Float64(f) => {
                if self.floats.contains_word(canon_f64_bits(*f)) {
                    true
                } else if both && !self.ints.is_empty() && f.is_finite() {
                    let approx = *f as i64;
                    if (approx as f64) == *f && self.ints.contains_word(approx as u64) {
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
            // SAFETY: the view borrows `s`, alive for the call; the stored views borrow the list
            // by the contract of `rebuild`.
            ScalarValue::String(s) => unsafe {
                self.strings
                    .contains_view(&StringView::from_borrowed(s.as_bytes()))
            },
            ScalarValue::Bytes(b) => unsafe {
                self.bytes.contains_view(&StringView::from_borrowed(b))
            },
            _ => false,
        }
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
                    if self.fast & T_STR != 0 && self.raw.is_empty() {
                        // SAFETY: the caller keeps the view's backing memory alive.
                        return self.finish(unsafe { self.strings.contains_view(view) });
                    }
                    // SAFETY: the caller keeps the view's backing memory alive.
                    let bytes = unsafe { view.as_bytes() };
                    // Invalid UTF-8 is compared in its lossy form, the same text `get_scalar` produces.
                    let text = String::from_utf8_lossy(bytes);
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
                    if self.fast & T_BYTES != 0 && self.raw.is_empty() {
                        // SAFETY: the caller keeps the view's backing memory alive.
                        return self.finish(unsafe { self.bytes.contains_view(view) });
                    }
                    // SAFETY: the caller keeps the view's backing memory alive.
                    let bytes = unsafe { view.as_bytes() };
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
