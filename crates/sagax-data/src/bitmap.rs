//! Arrow-compatible LSB-first validity bitmaps and chunk selection vectors.

use sagax_core::vector::{BitsRef, word_at};

/// Host validity bytes a bitmap reads in place: bit `bit_offset + i` of `bytes` is row `i`.
#[derive(Clone, Copy, Debug)]
struct LentBits {
    bytes: *const u8,
    nbytes: usize,
    /// 0..8: the first row's bit inside `bytes[0]`.
    bit_offset: u8,
}

/// Packed validity bitmap with bit `i` set (`1`) when row `i` is non-null.
///
/// A bitmap is owned (`words`) or lent (reads host bytes in place, see [`Self::lend`]). A lent
/// bitmap with nulls keeps `words` empty. `push` copies a lent bitmap first, off the per-row
/// path; `set` carries no lent test, so a writer calls [`Self::own`] once before its row loop.
/// A bitmap that is lent and all valid stays lent until a null is written.
#[derive(Debug, Default)]
pub struct ValidityBitmap {
    words: Vec<u64>,
    lent: Option<LentBits>,
    len: usize,
    all_valid: bool,
}

// SAFETY: a lent bitmap holds an immutable pointer into host memory that the driver keeps
// borrowed for every call that reads it (the same argument as `StringView`); moving it across
// threads only happens together with that borrow.
unsafe impl Send for ValidityBitmap {}
unsafe impl Sync for ValidityBitmap {}

impl Clone for ValidityBitmap {
    /// Deep copy into an owned bitmap.
    fn clone(&self) -> Self {
        let mut out = Self::new_all_valid(0);
        out.copy_from(self);
        out
    }
}

impl PartialEq for ValidityBitmap {
    fn eq(&self, other: &Self) -> bool {
        self.len == other.len
            && (0..self.len.div_ceil(64)).all(|w| {
                self.word(w) & tail_mask(self.len, w) == other.word(w) & tail_mask(other.len, w)
            })
    }
}

impl Eq for ValidityBitmap {}

/// Mask of the rows of word `w` that lie inside `len` rows.
#[inline]
fn tail_mask(len: usize, w: usize) -> u64 {
    let rem = len - w * 64;
    if rem >= 64 {
        u64::MAX
    } else {
        (1u64 << rem) - 1
    }
}

/// Row-bit word `w` of lent bytes, through the one 64-row reader. The window is the whole byte
/// run, so bits past `len` (up to the end of the bytes) read as stored and bytes past the end
/// read as zero.
#[inline]
fn word_of(l: &LentBits, w: usize) -> u64 {
    let span = (l.nbytes * 8).saturating_sub(usize::from(l.bit_offset));
    let bits = BitsRef {
        ptr: l.bytes,
        bit_offset: u32::from(l.bit_offset),
        len: u32::try_from(span).unwrap_or(u32::MAX),
    };
    // SAFETY: the window `bit_offset + span` bits is exactly the `nbytes` lent bytes (clamped
    // only downward), which `lend` keeps readable while the bitmap is read.
    unsafe { word_at(bits, w) }
}

impl ValidityBitmap {
    /// Construct an all-valid bitmap of `len` rows without allocating words until a null appears.
    pub fn new_all_valid(len: usize) -> Self {
        Self {
            words: Vec::new(),
            lent: None,
            len,
            all_valid: true,
        }
    }

    /// Construct an all-null (all zero) bitmap of `len` rows.
    pub fn new_all_null(len: usize) -> Self {
        let word_count = len.div_ceil(64);
        Self {
            words: vec![0u64; word_count],
            lent: None,
            len,
            all_valid: len == 0,
        }
    }

    /// Construct a bitmap from an Arrow-compatible LSB-first byte slice.
    pub fn from_lsb_bytes(bytes: &[u8], len: usize) -> Self {
        if bytes.is_empty() && len > 0 {
            return Self::new_all_valid(len);
        }
        let word_count = len.div_ceil(64);
        let mut words = vec![0u64; word_count];
        let needed_bytes = len.div_ceil(8);
        for (i, &b) in bytes.iter().take(needed_bytes).enumerate() {
            let w = i / 8;
            let shift = (i % 8) * 8;
            words[w] |= u64::from(b) << shift;
        }
        let mut bm = Self {
            words,
            lent: None,
            len,
            all_valid: false,
        };
        bm.recompute_all_valid();
        bm
    }

    /// Resize the bitmap, initializing new rows as valid (`true`) or null (`false`).
    pub fn resize(&mut self, new_len: usize, default_valid: bool) {
        if self.all_valid && default_valid {
            self.len = new_len;
            return;
        }
        if self.lent.is_some() {
            self.own_n(self.len);
        }
        if self.all_valid && !default_valid {
            self.materialize_words();
            self.all_valid = false;
        }
        let old_len = self.len;
        let word_count = new_len.div_ceil(64);
        self.words
            .resize(word_count, if default_valid { u64::MAX } else { 0 });
        self.len = new_len;
        if default_valid && new_len > old_len {
            for idx in old_len..new_len {
                self.set(idx, true);
            }
        }
        // Clear stale bits above `new_len` when shrinking so future pushes never inherit old 1 bits.
        let rem = new_len % 64;
        if rem > 0 && word_count > 0 {
            let mask = (1u64 << rem) - 1;
            self.words[word_count - 1] &= mask;
        }
        self.recompute_all_valid();
    }

    /// Reset to `len` null rows in one step, keeping word capacity; no rescan.
    pub fn reset_all_null(&mut self, len: usize) {
        self.lent = None;
        self.words.clear();
        self.words.resize(len.div_ceil(64), 0);
        self.len = len;
        self.all_valid = len == 0;
    }

    /// Copy `other` into `self`, reusing this bitmap's word buffer.
    pub fn copy_from(&mut self, other: &Self) {
        self.lent = None;
        self.len = other.len;
        self.all_valid = other.all_valid;
        if other.lent.is_some() && !other.all_valid {
            self.words.clear();
            self.words
                .extend((0..other.len.div_ceil(64)).map(|w| other.word(w)));
            self.mask_last_word();
        } else {
            self.words.clone_from(&other.words);
        }
    }

    /// Replace the bitmap with the first `len` bits of `words` (missing words are zero), reusing
    /// this bitmap's word buffer. Bits at or above `len` are cleared.
    pub fn set_from_words(&mut self, words: &[u64], len: usize) {
        let wc = len.div_ceil(64);
        self.lent = None;
        self.len = len;
        self.words.clear();
        self.words.extend(words.iter().take(wc).copied());
        self.words.resize(wc, 0);
        self.mask_last_word();
        self.all_valid = false;
        self.recompute_all_valid();
    }

    /// Clear to zero rows while retaining buffer capacity.
    pub fn clear(&mut self) {
        self.lent = None;
        self.words.clear();
        self.len = 0;
        self.all_valid = true;
    }

    /// Number of logical rows tracked.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if `len() == 0`.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Fast O(1) check whether every row in `0..len` is valid.
    #[inline]
    pub fn is_all_valid(&self) -> bool {
        self.all_valid
    }

    /// Return `true` if row `idx` is non-null.
    #[inline]
    pub fn is_valid(&self, idx: usize) -> bool {
        if idx >= self.len {
            return false;
        }
        if self.all_valid {
            return true;
        }
        let b = idx % 64;
        match self.words.get(idx / 64) {
            Some(w) => (w >> b) & 1 == 1,
            None => self.is_valid_lent(idx),
        }
    }

    /// `is_valid` of a lent bitmap with nulls (the owned path never reaches it).
    #[cold]
    fn is_valid_lent(&self, idx: usize) -> bool {
        let Some(l) = self.lent else { return false };
        let bit = usize::from(l.bit_offset) + idx;
        if bit / 8 >= l.nbytes {
            return false;
        }
        // SAFETY: `bit / 8 < nbytes`, and `lend` requires `nbytes` readable bytes at `bytes`.
        let byte = unsafe { *l.bytes.add(bit / 8) };
        (byte >> (bit % 8)) & 1 == 1
    }

    /// Set row `idx` validity bit. A lent bitmap must be made owned first ([`Self::own`]):
    /// the per-value path carries no lent test.
    #[inline]
    pub fn set(&mut self, idx: usize, valid: bool) {
        if idx >= self.len {
            return;
        }
        if self.all_valid {
            if valid {
                return;
            }
            self.materialize_words();
            self.all_valid = false;
        }
        let b = idx % 64;
        let w = idx / 64;
        // A lent bitmap with nulls has no words: writers own it once per call ([`Self::own`]).
        debug_assert!(self.lent.is_none(), "per-value write into a lent bitmap");
        let Some(word) = self.words.get_mut(w) else {
            return;
        };
        if valid {
            *word |= 1u64 << b;
        } else {
            *word &= !(1u64 << b);
        }
    }

    /// Append one validity bit at the end.
    #[inline]
    pub fn push(&mut self, valid: bool) {
        let idx = self.len;
        self.len += 1;
        if self.all_valid && valid {
            return;
        }
        if self.all_valid {
            self.materialize_words_for(idx);
            self.all_valid = false;
        }
        let w = idx / 64;
        if w >= self.words.len() {
            if self.lent.is_some() {
                self.own_n(idx);
            }
            self.words.resize(w + 1, 0);
        }
        let bit = 1u64 << (idx % 64);
        if valid {
            self.words[w] |= bit;
        } else {
            self.words[w] &= !bit;
        }
    }

    /// Recompute the `all_valid` fast-path flag.
    pub fn recompute_all_valid(&mut self) {
        if self.len == 0 {
            self.all_valid = true;
            return;
        }
        if self.lent.is_some() {
            // The host bytes are fixed while lent, so a set flag stays true; a grown tail
            // (push or resize with valid rows) lies past the window and must not be scanned.
            if !self.all_valid {
                self.rescan_lent();
            }
            return;
        }
        if self.words.is_empty() {
            self.all_valid = true;
            return;
        }
        let full_words = self.len / 64;
        let rem_bits = self.len % 64;
        let full_ok = self.words[..full_words].iter().all(|&w| w == u64::MAX);
        let tail_ok = if rem_bits == 0 {
            true
        } else {
            let mask = (1u64 << rem_bits) - 1;
            (self.words[full_words] & mask) == mask
        };
        self.all_valid = full_ok && tail_ok;
    }

    /// Word-level bitwise AND into `self`, producing `self &= other`.
    pub fn bit_and(&mut self, other: &Self) {
        let n = self.len.min(other.len);
        self.len = n;
        if other.all_valid {
            return;
        }
        if self.lent.is_some() {
            self.own_n(self.len);
        }
        if self.all_valid {
            self.materialize_words();
            self.all_valid = false;
        }
        let wc = n.div_ceil(64);
        self.words.truncate(wc);
        if other.lent.is_some() {
            for (w, a) in self.words.iter_mut().enumerate() {
                *a &= other.word(w);
            }
            self.mask_last_word();
        } else {
            for (a, &b) in self.words.iter_mut().zip(other.words.iter()) {
                *a &= b;
            }
        }
        self.recompute_all_valid();
    }

    /// Count how many rows in `0..len` are valid.
    pub fn count_valid(&self) -> usize {
        if self.all_valid {
            return self.len;
        }
        (0..self.len.div_ceil(64))
            .map(|w| (self.word(w) & tail_mask(self.len, w)).count_ones() as usize)
            .sum()
    }

    /// Expose packed 64-bit words (materializing if currently implicit all-valid).
    pub fn words_mut(&mut self) -> &mut [u64] {
        if self.lent.is_some() {
            self.own_n(self.len);
        }
        if self.all_valid {
            self.materialize_words();
            self.all_valid = false;
        }
        &mut self.words
    }

    /// Borrow packed 64-bit words if materialized (`None` when implicit all-valid). A lent bitmap
    /// with nulls has no words: it returns an empty slice, so check [`Self::is_lent`] and read
    /// through [`Self::word`] or [`Self::abi`].
    pub fn words(&self) -> Option<&[u64]> {
        if self.all_valid {
            None
        } else {
            Some(&self.words)
        }
    }

    /// `true` while this bitmap reads host bytes in place.
    #[inline]
    pub fn is_lent(&self) -> bool {
        self.lent.is_some()
    }

    /// Point this bitmap at `len` rows of host validity bytes starting at bit `first_bit`:
    /// `bit_offset = first_bit % 8`, the byte pointer advances by `first_bit / 8`. Reads of
    /// bytes past `bytes` give null rows (a window the bytes do not cover is copied into owned words). Keeps the owned word capacity for later reuse and
    /// scans at most `len / 64` words for `all_valid`.
    ///
    /// # Safety
    /// `bytes` must stay readable and unchanged for as long as this bitmap is read, and the
    /// bitmap must be cleared (or owned again) before that borrow ends.
    /// No per-value writer (`Buf::vec_mut`, `ValidityBitmap::set` and the `ColumnVector`
    /// writers built on them) may run until the bitmap is cleared or made owned.
    ///
    /// An empty validity buffer means no nulls, so it lends as an owned all-valid bitmap.
    pub unsafe fn lend(&mut self, bytes: &[u8], first_bit: usize, len: usize) {
        if bytes.is_empty() {
            self.lent = None;
            self.words.clear();
            self.len = len;
            self.all_valid = true;
            return;
        }
        let skip = (first_bit / 8).min(bytes.len());
        let rest = &bytes[skip..];
        self.words.clear();
        self.len = len;
        self.lent = Some(LentBits {
            bytes: rest.as_ptr(),
            nbytes: rest.len(),
            bit_offset: (first_bit % 8) as u8,
        });
        self.rescan_lent();
        // Native code reads `bit_offset + len` bits with no bound: a buffer short of that window
        // is copied (its missing rows read null), so `abi` always covers the window.
        if !window_covered(rest.len(), first_bit % 8, len) {
            self.own_n(len);
        }
    }

    /// Recompute `all_valid` of a lent bitmap from its host bytes, without owning it.
    fn rescan_lent(&mut self) {
        // `word` answers all ones while `all_valid` is set, so clear it before the scan.
        self.all_valid = false;
        let len = self.len;
        self.all_valid =
            (0..len.div_ceil(64)).all(|w| self.word(w) & tail_mask(len, w) == tail_mask(len, w));
    }

    /// Make a lent bitmap owned (a no-op when owned). Per-value writers call it once per call
    /// or chunk, before their row loop.
    pub fn own(&mut self) {
        if self.lent.is_some() {
            self.own_n(self.len);
        }
    }

    /// Row-bit word `w` (rows `64 * w .. 64 * w + 64`): two unaligned little-endian loads shifted
    /// by the bit offset, bytes past the end read as zero. Bits at or beyond `len` are not
    /// masked. Little-endian targets only (x86_64, aarch64, wasm32).
    #[inline]
    pub fn word(&self, w: usize) -> u64 {
        if self.all_valid {
            return u64::MAX;
        }
        match self.lent {
            Some(l) => word_of(&l, w),
            None => self.words.get(w).copied().unwrap_or(0),
        }
    }

    /// `(byte pointer, bit offset)` for native code: bit `offset + i` of the bytes is row `i`.
    /// Null when every row is valid. An owned bitmap reports its words as bytes with offset 0.
    /// The bytes always cover `offset + len` bits, so native code may read that window unchecked.
    /// On x86_64 native code folds the byte pointer into a bit address (`pointer * 8`), so the
    /// pointer must be untagged: the top 3 bits clear, no linear address masking.
    pub fn abi(&self) -> (*const u8, u32) {
        if self.all_valid {
            return (core::ptr::null(), 0);
        }
        match self.lent {
            Some(l) => (l.bytes, u32::from(l.bit_offset)),
            None => (self.words.as_ptr().cast(), 0),
        }
    }

    /// Clear the bits at or above `len` in the last word.
    fn mask_last_word(&mut self) {
        self.mask_last_word_to(self.len);
    }

    /// Clear the bits at or above `n` in the last word.
    fn mask_last_word_to(&mut self, n: usize) {
        let rem = n % 64;
        if rem > 0
            && let Some(last) = self.words.last_mut()
        {
            *last &= (1u64 << rem) - 1;
        }
    }

    /// Turn a lent bitmap into an owned one holding its first `n` rows. Cold: a lent bitmap
    /// is written only when a caller broke the read-only contract.
    #[cold]
    fn own_n(&mut self, n: usize) {
        let Some(l) = self.lent.take() else {
            return;
        };
        self.words.clear();
        if self.all_valid {
            return;
        }
        let n = n.min(self.len);
        self.words
            .extend((0..n.div_ceil(64)).map(|w| word_of(&l, w)));
        self.mask_last_word_to(n);
    }

    fn materialize_words(&mut self) {
        self.materialize_words_for(self.len);
    }

    fn materialize_words_for(&mut self, valid_count: usize) {
        self.lent = None;
        let wc = self.len.div_ceil(64);
        self.words.clear();
        self.words.resize(wc, 0);
        let full_words = valid_count / 64;
        for w in &mut self.words[..full_words] {
            *w = u64::MAX;
        }
        let rem = valid_count % 64;
        if rem > 0 && full_words < self.words.len() {
            self.words[full_words] = (1u64 << rem) - 1;
        }
    }
}

/// Representation preference for chunk filtering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelectionMode {
    /// Index vector of surviving row positions (optimal at low selectivity).
    Indices,
    /// Dense bitmask (optimal at high selectivity on wide SIMD).
    Bitmap,
}

/// Surviving row selection over a [`crate::DataChunk`], supporting both flat/index lists and dense bitmaps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelectionVector {
    mode: SelectionMode,
    indices: Vec<u16>,
    bitmap: Vec<u64>,
    domain_len: usize,
    len: usize,
    is_flat: bool,
}

impl Default for SelectionVector {
    fn default() -> Self {
        Self::new_flat(0)
    }
}

impl SelectionVector {
    /// Create a flat selection covering `0..len` without allocating indices.
    pub fn new_flat(len: usize) -> Self {
        Self {
            mode: SelectionMode::Indices,
            indices: Vec::new(),
            bitmap: Vec::new(),
            domain_len: len,
            len,
            is_flat: true,
        }
    }

    /// Active representation mode (`Indices` or `Bitmap`).
    #[inline]
    pub fn mode(&self) -> SelectionMode {
        self.mode
    }

    /// Returns `true` when currently stored as a dense bitmask.
    #[inline]
    pub fn is_bitmap(&self) -> bool {
        self.mode == SelectionMode::Bitmap && !self.is_flat
    }

    /// Reset to flat selection over `0..len`.
    pub fn reset_flat(&mut self, len: usize) {
        self.mode = SelectionMode::Indices;
        self.indices.clear();
        self.bitmap.clear();
        self.domain_len = len;
        self.len = len;
        self.is_flat = true;
    }

    /// Replace surviving indices explicitly in `Indices` mode.
    pub fn set_indices(&mut self, new_indices: &[u16]) {
        self.mode = SelectionMode::Indices;
        self.indices.clear();
        self.indices.extend_from_slice(new_indices);
        self.bitmap.clear();
        self.len = self.indices.len();
        self.is_flat = false;
    }

    /// Replace surviving rows using a dense 64-bit LSB-first bitmap over `0..domain_len`. The
    /// selection keeps the words and their popcount only (the bits form): no index list is built,
    /// so [`Self::indices`] is `None` until [`Self::ensure_indices`] runs.
    pub fn set_from_bitmap(&mut self, words: &[u64], domain_len: usize) {
        self.mode = SelectionMode::Bitmap;
        self.domain_len = domain_len;
        self.bitmap.clear();
        let wc = domain_len.div_ceil(64);
        self.bitmap.resize(wc, 0);
        for (dst, &src) in self.bitmap.iter_mut().zip(words.iter()) {
            *dst = src;
        }
        let rem = domain_len % 64;
        if rem > 0 && wc > 0 {
            self.bitmap[wc - 1] &= (1u64 << rem) - 1;
        }
        self.indices.clear();
        self.len = self.bitmap.iter().map(|w| w.count_ones() as usize).sum();
        self.is_flat = false;
    }

    /// Turn the bits form into the index form in place (a no-op for the flat and index forms).
    /// The index list reuses its capacity, so a warm call allocates nothing. Call it before a
    /// consumer that reads rows by position: the sink, packing and any host-visible chunk.
    pub fn ensure_indices(&mut self) {
        if self.is_flat || self.mode != SelectionMode::Bitmap {
            return;
        }
        self.indices.clear();
        self.indices.reserve(self.len);
        for (wi, &word) in self.bitmap.iter().enumerate() {
            let mut w = word;
            while w != 0 {
                self.indices
                    .push((wi * 64 + w.trailing_zeros() as usize) as u16);
                w &= w - 1;
            }
        }
        self.bitmap.clear();
        self.mode = SelectionMode::Indices;
    }

    /// Materialize bitmap words over `domain_len` rows.
    pub fn to_bitmap(&self, domain_len: usize, out: &mut Vec<u64>) {
        let wc = domain_len.div_ceil(64);
        out.clear();
        out.resize(wc, 0);
        if self.is_flat {
            let n = self.len.min(domain_len);
            let full = n / 64;
            for w in &mut out[..full] {
                *w = u64::MAX;
            }
            let rem = n % 64;
            if rem > 0 && full < wc {
                out[full] = (1u64 << rem) - 1;
            }
        } else if self.mode == SelectionMode::Bitmap {
            for (d, &s) in out.iter_mut().zip(self.bitmap.iter()) {
                *d = s;
            }
            let rem = domain_len % 64;
            if rem > 0 && wc > 0 {
                out[wc - 1] &= (1u64 << rem) - 1;
            }
        } else {
            for &idx in &self.indices {
                let r = idx as usize;
                if r < domain_len {
                    out[r / 64] |= 1u64 << (r % 64);
                }
            }
        }
    }

    /// Borrow underlying bitmap words when in explicit `Bitmap` mode.
    #[inline]
    pub fn bitmap_words(&self) -> Option<&[u64]> {
        if self.mode == SelectionMode::Bitmap && !self.is_flat {
            Some(&self.bitmap)
        } else {
            None
        }
    }

    /// Number of active rows selected.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if zero rows are selected.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns `true` when all rows `0..len` are selected sequentially without indirection.
    #[inline]
    pub fn is_flat(&self) -> bool {
        self.is_flat
    }

    /// Physical row index for logical selected row `pos`.
    #[inline]
    pub fn get(&self, pos: usize) -> u16 {
        if self.is_flat {
            pos as u16
        } else if self.mode == SelectionMode::Bitmap {
            self.nth_set_row(pos)
        } else {
            self.indices[pos]
        }
    }

    /// Row of the `pos`-th set bit of the bits form (`u16::MAX` past the end). It scans words, so
    /// a loop over positions should call [`Self::ensure_indices`] first.
    // vertexia: O(words) per call; every position-order consumer in the driver converts to
    // indices first, so only a direct caller of `get` on a bits form pays this scan.
    fn nth_set_row(&self, pos: usize) -> u16 {
        let mut left = pos;
        for (wi, &word) in self.bitmap.iter().enumerate() {
            let c = word.count_ones() as usize;
            if left < c {
                let mut w = word;
                for _ in 0..left {
                    w &= w - 1;
                }
                return (wi * 64 + w.trailing_zeros() as usize) as u16;
            }
            left -= c;
        }
        u16::MAX
    }

    /// Borrow the index slice of the index form; `None` for the flat and bits forms (use
    /// [`Self::materialize_into`] or [`Self::ensure_indices`] for those).
    #[inline]
    pub fn indices(&self) -> Option<&[u16]> {
        if self.is_flat || self.mode == SelectionMode::Bitmap {
            None
        } else {
            Some(&self.indices)
        }
    }

    /// Materialize physical row indices into `out` regardless of flat/indexed/bitmap representation.
    pub fn materialize_into(&self, out: &mut Vec<u16>) {
        out.clear();
        if self.is_flat {
            out.reserve(self.len);
            for i in 0..self.len {
                out.push(i as u16);
            }
        } else if self.mode == SelectionMode::Bitmap {
            out.reserve(self.len);
            for (wi, &word) in self.bitmap.iter().enumerate() {
                let mut w = word;
                while w != 0 {
                    out.push((wi * 64 + w.trailing_zeros() as usize) as u16);
                    w &= w - 1;
                }
            }
        } else {
            out.extend_from_slice(&self.indices);
        }
    }

    /// Whether every bit in `0..len` of `words` is `1`.
    #[inline]
    pub fn bitmap_all_ones(words: &[u64], len: usize) -> bool {
        let full = len / 64;
        if words.len() < full {
            return false;
        }
        for &w in &words[..full] {
            if w != u64::MAX {
                return false;
            }
        }
        let rem = len % 64;
        if rem > 0 {
            let mask = (1u64 << rem) - 1;
            return (words.get(full).copied().unwrap_or(0) & mask) == mask;
        }
        true
    }

    /// Intersect this selection with an LSB-first bitmask over `0..domain_len`.
    /// Rows with bit `0` (or at or beyond `domain_len`) are dropped.
    pub fn and_bitmap(&mut self, words: &[u64], domain_len: usize) {
        if self.is_flat {
            let bound = self.domain_len.min(domain_len);
            let n = self.len.min(bound);
            if Self::bitmap_all_ones(words, n) {
                self.domain_len = bound;
                self.len = n;
                return;
            }
            self.set_from_bitmap(words, n);
            return;
        }
        if self.mode == SelectionMode::Bitmap {
            let bound = self.domain_len.min(domain_len);
            let wc = bound.div_ceil(64);
            self.bitmap.truncate(wc);
            let mut len = 0usize;
            for (wi, dst) in self.bitmap.iter_mut().enumerate() {
                let mut w = *dst & words.get(wi).copied().unwrap_or(0);
                if wi + 1 == wc {
                    let rem = bound % 64;
                    if rem > 0 {
                        w &= (1u64 << rem) - 1;
                    }
                }
                *dst = w;
                len += w.count_ones() as usize;
            }
            self.domain_len = bound;
            self.len = len;
        } else {
            // Explicit index selections may come from `SelectionVector::default()` +
            // `set_indices` where `self.domain_len` was never set; bound against the
            // mask's `domain_len` directly.
            let bound = domain_len;
            let mut write = 0usize;
            for read in 0..self.indices.len() {
                let row = self.indices[read];
                let r = row as usize;
                let keep =
                    r < bound && ((words.get(r / 64).copied().unwrap_or(0) >> (r % 64)) & 1) != 0;
                if keep {
                    self.indices[write] = row;
                    write += 1;
                }
            }
            self.indices.truncate(write);
            self.domain_len = bound;
            self.len = write;
        }
    }

    /// Intersect this selection with an LSB-first bitmask indexed by **active row position**
    /// `0..self.len()`: bit `k` decides whether the `k`-th currently selected row survives.
    pub fn filter_active_bitmap(&mut self, active_mask: &[u64]) {
        if self.is_empty() {
            return;
        }
        if self.is_flat {
            if Self::bitmap_all_ones(active_mask, self.len) {
                return;
            }
            let n = self.len;
            self.set_from_bitmap(active_mask, n);
            return;
        }
        if self.mode == SelectionMode::Bitmap {
            if Self::bitmap_all_ones(active_mask, self.len) {
                return;
            }
            let mut mask_wi = 0usize;
            let mut mask_bit = 0u32;
            let mut mask_w = active_mask.first().copied().unwrap_or(0);
            let mut len = 0usize;
            for word in &mut self.bitmap {
                let mut rest = *word;
                if rest == 0 {
                    continue;
                }
                let mut keep = 0u64;
                while rest != 0 {
                    let b = rest.trailing_zeros();
                    if ((mask_w >> mask_bit) & 1) != 0 {
                        keep |= 1u64 << b;
                    }
                    mask_bit += 1;
                    if mask_bit == 64 {
                        mask_bit = 0;
                        mask_wi += 1;
                        mask_w = active_mask.get(mask_wi).copied().unwrap_or(0);
                    }
                    rest &= rest - 1;
                }
                *word = keep;
                len += keep.count_ones() as usize;
            }
            self.len = len;
        } else {
            let n = self.indices.len();
            if Self::bitmap_all_ones(active_mask, n) {
                return;
            }
            let mut write = 0usize;
            let mut base = 0usize;
            let mut wi = 0usize;
            while base < n {
                let end = (base + 64).min(n);
                let chunk_len = end - base;
                let mut w = active_mask.get(wi).copied().unwrap_or(0);
                if chunk_len < 64 {
                    w &= (1u64 << chunk_len) - 1;
                }
                if w == u64::MAX {
                    if write != base {
                        self.indices.copy_within(base..end, write);
                    }
                    write += chunk_len;
                } else {
                    while w != 0 {
                        let bit = w.trailing_zeros() as usize;
                        self.indices[write] = self.indices[base + bit];
                        write += 1;
                        w &= w - 1;
                    }
                }
                base = end;
                wi += 1;
            }
            self.indices.truncate(write);
            self.len = write;
        }
    }

    /// Retain only selected positions for which `pred(row_idx)` returns `true`.
    pub fn filter_in_place<F>(&mut self, mut pred: F)
    where
        F: FnMut(usize) -> bool,
    {
        if self.is_flat {
            self.mode = SelectionMode::Indices;
            self.bitmap.clear();
            self.indices.clear();
            for i in 0..self.len {
                if pred(i) {
                    self.indices.push(i as u16);
                }
            }
            self.len = self.indices.len();
            self.is_flat = false;
        } else if self.mode == SelectionMode::Bitmap {
            // Clear the failing bits in place; the form stays bits.
            let mut len = 0usize;
            for (wi, word) in self.bitmap.iter_mut().enumerate() {
                let mut rest = *word;
                let mut keep = *word;
                while rest != 0 {
                    let b = rest.trailing_zeros() as usize;
                    if !pred(wi * 64 + b) {
                        keep &= !(1u64 << b);
                    }
                    rest &= rest - 1;
                }
                *word = keep;
                len += keep.count_ones() as usize;
            }
            self.len = len;
        } else {
            let mut write = 0usize;
            for read in 0..self.indices.len() {
                let row = self.indices[read];
                if pred(row as usize) {
                    self.indices[write] = row;
                    write += 1;
                }
            }
            self.indices.truncate(write);
            self.len = write;
        }
    }
}

/// `true` when `nbytes` host bytes hold the `bit_offset + len` bits a lent window reads.
fn window_covered(nbytes: usize, bit_offset: usize, len: usize) -> bool {
    nbytes >= len / 8 + (len % 8 + bit_offset).div_ceil(8)
}

#[cfg(test)]
#[path = "bitmap/lent_tests.rs"]
mod lent_tests;
