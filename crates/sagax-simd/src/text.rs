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
        return Some((
            ch as char,
            Cur {
                off: c.off + 1,
                sub: 0,
            },
        ));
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
        return Some((
            ch,
            Cur {
                off: c.off + len,
                sub: 0,
            },
        ));
    }
    let mut lower = ch.to_lowercase();
    let n = lower.len();
    let out = lower.nth(c.sub as usize)?;
    let after = if (c.sub as usize) + 1 < n {
        Cur {
            off: c.off,
            sub: c.sub + 1,
        }
    } else {
        Cur {
            off: c.off + len,
            sub: 0,
        }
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

// ---------------------------------------------------------------------------------------------
// IN

use core::hash::BuildHasher;
use std::collections::hash_map::RandomState;
use std::sync::OnceLock;

use rapidhash::v3::{RapidSecrets, rapidhash_v3_seeded};
use sagax_core::types::canon_f64_bits;

use crate::prim::{
    OUT_BOOL, OutArg, PRIM_BAD, SEL_IDX, SelArg, bit_of, emit_row, emit_word, sel_word, zero_words,
};
use sagax_core::vector::{BitsRef, word_at};

/// The hash of every IN table: rapidhash v3, seeded once per process so that a client who controls
/// the list values cannot craft keys that all land in one region of a table. Build and probe call
/// these two functions only.
fn secrets() -> &'static RapidSecrets {
    static SECRETS: OnceLock<RapidSecrets> = OnceLock::new();
    SECRETS.get_or_init(|| RapidSecrets::seed(RandomState::new().hash_one(0u64)))
}

/// Hash of the bytes of a String or Bytes key.
#[inline]
pub fn hash_bytes(key: &[u8]) -> u64 {
    rapidhash_v3_seeded(key, secrets())
}

/// Hash of a fixed-width key word: an `i64` as its bits, a Float64 as [`canon_f64_bits`] so that
/// values the canonical order calls equal hash equal.
#[inline]
pub fn hash_word(key: u64) -> u64 {
    rapidhash_v3_seeded(&key.to_le_bytes(), secrets())
}

/// A slot of an IN table. `idx` is [`IN_EMPTY`] or the position of the item in the table's compact
/// array; `head` is the key word of a fixed-width item or the first 8 bytes of the view of a
/// String or Bytes item (its length and 4-byte prefix), compared before any item byte.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct InSlot {
    /// Key word, or view head.
    pub head: u64,
    /// Position in the compact array, or [`IN_EMPTY`].
    pub idx: u32,
    /// Keeps the slot at 16 bytes.
    pub pad: u32,
}

/// The `idx` of a slot that holds no item.
pub const IN_EMPTY: u32 = u32::MAX;

const EMPTY_SLOT: InSlot = InSlot {
    head: 0,
    idx: IN_EMPTY,
    pad: 0,
};

/// The first 8 bytes of a view: its length and 4-byte prefix (or first inline bytes).
#[inline(always)]
fn view_head(v: StringView) -> u64 {
    // SAFETY: a view is 16 initialised bytes (`from_borrowed` zero-fills inline padding).
    unsafe { core::mem::transmute::<StringView, [u64; 2]>(v)[0] }
}

/// A set of fixed-width keys or of String or Bytes views: an open-addressing table of slots over
/// a compact array of the distinct items in insertion order.
///
/// A view table stores views that point into the list it was built from; the owner rebuilds or
/// drops the table whenever that list's storage changes. The table keeps its allocation across
/// [`InTable::reset`] unless a far larger list is gone.
#[derive(Clone, Debug, Default)]
pub struct InTable {
    slots: Vec<InSlot>,
    keys: Vec<u64>,
    views: Vec<StringView>,
}

impl InTable {
    /// Empty the table and size it for `count` items.
    pub fn reset(&mut self, count: usize) {
        // A far larger list is gone: release it. The slack keeps lists of a few thousand items
        // alternating with small ones from reallocating.
        if self.slots.capacity() > count * 64 + 4096 {
            *self = Self::default();
        }
        self.slots.clear();
        self.keys.clear();
        self.views.clear();
        if count > 0 {
            self.slots
                .resize((count * 2).next_power_of_two().max(4), EMPTY_SLOT);
        }
    }

    /// Distinct items held.
    pub fn len(&self) -> usize {
        self.keys.len().max(self.views.len())
    }

    /// Whether the table holds no item.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Slots the allocation holds.
    pub fn slot_capacity(&self) -> usize {
        self.slots.capacity()
    }

    /// Longest run of occupied slots, the cost of a missing probe in the worst place.
    pub fn longest_run(&self) -> usize {
        let n = self.slots.len();
        let (mut best, mut run) = (0, 0);
        for i in 0..2 * n {
            if self.slots[i % n].idx == IN_EMPTY {
                run = 0;
            } else {
                run += 1;
                best = best.max(run.min(n));
            }
        }
        best
    }

    /// Add a fixed-width key. The table must have been sized by [`InTable::reset`] for the
    /// number of items it receives.
    pub fn insert_word(&mut self, key: u64) {
        let mask = self.slots.len() - 1;
        let mut i = hash_word(key) as usize & mask;
        loop {
            let s = self.slots[i];
            if s.idx == IN_EMPTY {
                self.slots[i] = InSlot {
                    head: key,
                    idx: self.keys.len() as u32,
                    pad: 0,
                };
                self.keys.push(key);
                return;
            }
            if s.head == key {
                return;
            }
            i = (i + 1) & mask;
        }
    }

    /// Whether a fixed-width key is in the table.
    pub fn contains_word(&self, key: u64) -> bool {
        // SAFETY: the table's own slots and keys.
        unsafe {
            find_word(
                self.slots.as_ptr(),
                self.slots.len(),
                self.keys.as_ptr(),
                self.keys.len(),
                key,
                0,
            )
        }
    }

    /// Add a String or Bytes item. The table must have been sized by [`InTable::reset`] for the
    /// number of items it receives.
    ///
    /// # Safety
    /// The view's bytes must stay alive and unmoved for as long as the table is probed.
    pub unsafe fn insert_view(&mut self, v: StringView) {
        let head = view_head(v);
        // SAFETY: the caller keeps the view's bytes alive.
        let bytes = unsafe { v.as_bytes() };
        let mask = self.slots.len() - 1;
        let mut i = hash_bytes(bytes) as usize & mask;
        loop {
            let s = self.slots[i];
            if s.idx == IN_EMPTY {
                self.slots[i] = InSlot {
                    head,
                    idx: self.views.len() as u32,
                    pad: 0,
                };
                self.views.push(v);
                return;
            }
            // SAFETY: stored views point at live bytes by the same contract.
            if s.head == head && unsafe { self.views[s.idx as usize].eq_bytes(&v) } {
                return;
            }
            i = (i + 1) & mask;
        }
    }

    /// Whether a String or Bytes value is in the table.
    ///
    /// # Safety
    /// As [`InTable::insert_view`], for the stored views and `v`.
    pub unsafe fn contains_view(&self, v: &StringView) -> bool {
        // SAFETY: forwarded from the caller.
        unsafe {
            find_view(
                self.slots.as_ptr(),
                self.slots.len(),
                self.views.as_ptr(),
                self.views.len(),
                *v,
                0,
            )
        }
    }
}

/// Membership of a key word: a linear scan of at most `short` keys, else the slot probe.
///
/// # Safety
/// `slots` holds `n_slots` (zero or a power of two) slots and `keys` holds `n_keys` words, the
/// slot `idx` values index `keys`.
#[inline(always)]
unsafe fn find_word(
    slots: *const InSlot,
    n_slots: usize,
    keys: *const u64,
    n_keys: usize,
    key: u64,
    short: usize,
) -> bool {
    if n_keys == 0 {
        return false;
    }
    // SAFETY: per the contract above.
    unsafe {
        if n_keys <= short {
            return core::slice::from_raw_parts(keys, n_keys).contains(&key);
        }
        let mask = n_slots - 1;
        let mut i = hash_word(key) as usize & mask;
        loop {
            let s = *slots.add(i);
            if s.idx == IN_EMPTY {
                return false;
            }
            if s.head == key {
                return true;
            }
            i = (i + 1) & mask;
        }
    }
}

/// Membership of a view: a linear scan of at most `short` views, else the slot probe comparing
/// heads before bytes.
///
/// # Safety
/// As [`find_word`] with `views` for `keys`, and every view's bytes alive.
#[inline(always)]
unsafe fn find_view(
    slots: *const InSlot,
    n_slots: usize,
    views: *const StringView,
    n_views: usize,
    v: StringView,
    short: usize,
) -> bool {
    if n_views == 0 {
        return false;
    }
    // SAFETY: per the contract above.
    unsafe {
        if n_views <= short {
            return core::slice::from_raw_parts(views, n_views)
                .iter()
                .any(|w| w.eq_bytes(&v));
        }
        let head = view_head(v);
        let mask = n_slots - 1;
        let mut i = hash_bytes(v.as_bytes()) as usize & mask;
        loop {
            let s = *slots.add(i);
            if s.idx == IN_EMPTY {
                return false;
            }
            if s.head == head && (*views.add(s.idx as usize)).eq_bytes(&v) {
                return true;
            }
            i = (i + 1) & mask;
        }
    }
}

/// The kind of column an IN probe reads.
pub const IN_I64: u32 = 0;
/// Float64 column: the value is canonicalised before the probe.
pub const IN_F64: u32 = 1;
/// String or Bytes column of views.
pub const IN_VIEW: u32 = 2;

/// Arguments of the IN probe entry, in C layout.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct InArgs {
    /// One of [`IN_I64`], [`IN_F64`], [`IN_VIEW`].
    pub kind: u32,
    /// Rows of the chunk.
    pub rows: u32,
    /// The column's first value: `i64`, `f64` or [`StringView`] by `kind`.
    pub col: *const u8,
    /// Validity of the column over `rows` rows.
    pub valid: BitsRef,
    /// The table's slots.
    pub slots: *const InSlot,
    /// Slot count (zero or a power of two).
    pub n_slots: u32,
    /// The table's compact fixed-width keys (`kind` I64 or F64).
    pub keys: *const u64,
    /// The table's compact views (`kind` VIEW).
    pub views: *const StringView,
    /// Distinct items in the table.
    pub n_items: u32,
    /// A list of at most this many items is scanned linearly (`crate::gate::short_list`).
    pub short: u32,
    /// Nonzero when the list holds a NULL: a valid row that is not found is then NULL.
    pub has_null: u32,
    /// Selected rows.
    pub sel: SelArg,
    /// Output. A Bool output's validity word is the rows that are known: selected, valid, and
    /// found or without a NULL item.
    pub out: OutArg,
}

/// Which key a probe reads and how it finds it.
trait InProbe {
    /// One value read from the column.
    type V: Copy;
    /// # Safety
    /// `col` holds a value at `r`.
    unsafe fn read(col: *const u8, r: usize) -> Self::V;
    /// # Safety
    /// As [`find_word`] and [`find_view`] for the table `a` names.
    unsafe fn hit(a: &InArgs, v: Self::V) -> bool;
}

struct I64Probe;
struct F64Probe;
struct ViewProbe;

impl InProbe for I64Probe {
    type V = u64;
    #[inline(always)]
    unsafe fn read(col: *const u8, r: usize) -> u64 {
        // SAFETY: per the trait's contract.
        unsafe { *col.cast::<i64>().add(r) as u64 }
    }
    #[inline(always)]
    unsafe fn hit(a: &InArgs, v: u64) -> bool {
        // SAFETY: per the trait's contract.
        unsafe {
            find_word(
                a.slots,
                a.n_slots as usize,
                a.keys,
                a.n_items as usize,
                v,
                a.short as usize,
            )
        }
    }
}

impl InProbe for F64Probe {
    type V = u64;
    #[inline(always)]
    unsafe fn read(col: *const u8, r: usize) -> u64 {
        // SAFETY: per the trait's contract.
        canon_f64_bits(unsafe { *col.cast::<f64>().add(r) })
    }
    #[inline(always)]
    unsafe fn hit(a: &InArgs, v: u64) -> bool {
        // SAFETY: per the trait's contract.
        unsafe {
            find_word(
                a.slots,
                a.n_slots as usize,
                a.keys,
                a.n_items as usize,
                v,
                a.short as usize,
            )
        }
    }
}

impl InProbe for ViewProbe {
    type V = StringView;
    #[inline(always)]
    unsafe fn read(col: *const u8, r: usize) -> StringView {
        // SAFETY: per the trait's contract.
        unsafe { *col.cast::<StringView>().add(r) }
    }
    #[inline(always)]
    unsafe fn hit(a: &InArgs, v: StringView) -> bool {
        // SAFETY: per the trait's contract.
        unsafe {
            find_view(
                a.slots,
                a.n_slots as usize,
                a.views,
                a.n_items as usize,
                v,
                a.short as usize,
            )
        }
    }
}

/// The probe over the selected rows, the shape of [`cmp_run`] with one column operand.
///
/// # Safety
/// Every pointer in `a` satisfies the contracts of [`InArgs`]; the column holds `rows` values,
/// `valid` covers `rows` rows, the output holds `rows` slots.
unsafe fn in_run<P: InProbe>(a: &InArgs) -> u32 {
    let rows = a.rows as usize;
    let words = rows.div_ceil(64);
    let bool_out = a.out.kind == OUT_BOOL;
    let has_null = a.has_null != 0;
    let mut count = 0usize;
    // SAFETY: per the contract above.
    unsafe {
        if a.sel.kind == SEL_IDX {
            zero_words(&a.out, words);
            let idx = core::slice::from_raw_parts(a.sel.ptr.cast::<u16>(), a.sel.len as usize);
            for &i in idx {
                let r = i as usize;
                if r >= rows {
                    return PRIM_BAD;
                }
                if !bit_of(a.valid, r) {
                    continue;
                }
                let hit = P::hit(a, P::read(a.col, r));
                // A Bool row that is not found and may match a NULL item stays unknown.
                if !(bool_out && !hit && has_null) {
                    emit_row(&a.out, r, hit, count);
                }
                count += usize::from(hit);
            }
            return count as u32;
        }
        for w in 0..words {
            let mask = sel_word(&a.sel, w) & word_at(a.valid, w);
            let mut pass = 0u64;
            let mut m = mask;
            while m != 0 {
                let k = m.trailing_zeros() as usize;
                m &= m - 1;
                if P::hit(a, P::read(a.col, w * 64 + k)) {
                    pass |= 1u64 << k;
                }
            }
            emit_word(&a.out, w, pass, if has_null { pass } else { mask }, count);
            count += pass.count_ones() as usize;
        }
    }
    count as u32
}

/// Probe a column against an IN table: the rows that are selected, valid and found pass. See
/// [`InArgs`].
///
/// # Safety
/// `args` must satisfy the contracts of [`InArgs`], and every view it reaches must point at live
/// bytes.
pub unsafe extern "C" fn in_probe(args: *const InArgs) -> u32 {
    // SAFETY: the caller guarantees `args` and what it points at.
    unsafe {
        let a = &*args;
        match a.kind {
            IN_I64 => in_run::<I64Probe>(a),
            IN_F64 => in_run::<F64Probe>(a),
            IN_VIEW => in_run::<ViewProbe>(a),
            _ => PRIM_BAD,
        }
    }
}

impl InTable {
    /// The probe arguments for this table over a column of `kind`.
    pub(crate) fn args(&self, kind: u32, has_null: bool, short: usize, base: InArgsBase) -> InArgs {
        InArgs {
            kind,
            rows: base.rows,
            col: base.col,
            valid: base.valid,
            slots: self.slots.as_ptr(),
            n_slots: self.slots.len() as u32,
            keys: self.keys.as_ptr(),
            views: self.views.as_ptr(),
            n_items: self.len() as u32,
            short: short as u32,
            has_null: u32::from(has_null),
            sel: base.sel,
            out: base.out,
        }
    }
}

/// The column, selection and output half of [`InArgs`].
pub(crate) struct InArgsBase {
    pub(crate) rows: u32,
    pub(crate) col: *const u8,
    pub(crate) valid: BitsRef,
    pub(crate) sel: SelArg,
    pub(crate) out: OutArg,
}

#[cfg(test)]
mod in_tests {
    use super::*;

    /// The short-list scan and the slot probe answer alike on every key, in and out of the list.
    #[test]
    fn short_scan_and_slot_probe_agree() {
        for k in [0usize, 1, 4, 17] {
            let items: Vec<u64> = (0..k as u64).map(|i| i * 7).collect();
            let mut t = InTable::default();
            t.reset(k);
            items.iter().for_each(|&i| t.insert_word(i));
            for key in 0..200u64 {
                // SAFETY: the table's own pointers, `n_items` its own count.
                let (scan, hashed) = unsafe {
                    (
                        find_word(
                            t.slots.as_ptr(),
                            t.slots.len(),
                            t.keys.as_ptr(),
                            t.len(),
                            key,
                            usize::MAX,
                        ),
                        find_word(
                            t.slots.as_ptr(),
                            t.slots.len(),
                            t.keys.as_ptr(),
                            t.len(),
                            key,
                            0,
                        ),
                    )
                };
                assert_eq!(scan, items.contains(&key));
                assert_eq!(hashed, scan);
            }
        }
    }

    #[test]
    fn short_scan_and_slot_probe_agree_on_views() {
        let pool: Vec<Vec<u8>> = (0..30)
            .map(|i| format!("item-with-a-long-tail-{i}").into_bytes())
            .collect();
        let mut t = InTable::default();
        t.reset(10);
        // SAFETY: `pool` outlives the table's use.
        pool[..10]
            .iter()
            .for_each(|b| unsafe { t.insert_view(StringView::from_borrowed(b)) });
        for (i, b) in pool.iter().enumerate() {
            // SAFETY: as above.
            let (scan, hashed) = unsafe {
                let v = StringView::from_borrowed(b);
                (
                    find_view(
                        t.slots.as_ptr(),
                        t.slots.len(),
                        t.views.as_ptr(),
                        t.len(),
                        v,
                        usize::MAX,
                    ),
                    find_view(
                        t.slots.as_ptr(),
                        t.slots.len(),
                        t.views.as_ptr(),
                        t.len(),
                        v,
                        0,
                    ),
                )
            };
            assert_eq!(scan, i < 10);
            assert_eq!(hashed, scan);
        }
    }
}
