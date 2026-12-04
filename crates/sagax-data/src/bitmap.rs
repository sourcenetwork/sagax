//! Arrow-compatible LSB-first validity bitmaps and chunk selection vectors.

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

/// Row-bit word `w` of lent bytes: two unaligned little-endian loads shifted by the bit offset,
/// bytes past the end read as zero.
#[inline]
fn word_of(l: &LentBits, w: usize) -> u64 {
    let Some(b0) = w.checked_mul(8).filter(|&b| b < l.nbytes) else {
        return 0;
    };
    let avail = l.nbytes - b0;
    let (lo, hi) = if avail >= 9 {
        // SAFETY: `b0 + 9 <= nbytes`, so the 8-byte load and the next byte are in bounds.
        unsafe {
            (
                u64::from_le(l.bytes.add(b0).cast::<u64>().read_unaligned()),
                u64::from(*l.bytes.add(b0 + 8)),
            )
        }
    } else {
        let mut buf = [0u8; 9];
        // SAFETY: `b0 < nbytes` and `avail = nbytes - b0 < 9`, so `avail` bytes from `bytes + b0`
        // are in bounds and the pointer offset stays inside the bytes.
        unsafe { core::ptr::copy_nonoverlapping(l.bytes.add(b0), buf.as_mut_ptr(), avail) };
        let mut lo = [0u8; 8];
        lo.copy_from_slice(&buf[..8]);
        (u64::from_le_bytes(lo), u64::from(buf[8]))
    };
    let s = u32::from(l.bit_offset);
    if s == 0 {
        lo
    } else {
        (lo >> s) | (hi << (64 - s))
    }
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
            self.rescan_lent();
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
    /// bytes past `bytes` give null rows. Keeps the owned word capacity for later reuse and
    /// scans at most `len / 64` words for `all_valid`.
    ///
    /// # Safety
    /// `bytes` must stay readable and unchanged for as long as this bitmap is read, and the
    /// bitmap must be cleared (or owned again) before that borrow ends.
    ///
    /// An empty validity buffer means all valid for a copied bitmap but reads as all null here:
    /// never lend one, use [`Self::new_all_valid`] instead.
    pub unsafe fn lend(&mut self, bytes: &[u8], first_bit: usize, len: usize) {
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

    /// Replace surviving rows using a dense 64-bit LSB-first bitmap over `0..domain_len`.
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
        let mut count = 0usize;
        for (wi, &word) in self.bitmap.iter().enumerate() {
            let mut w = word;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                let row = wi * 64 + tz;
                if row < domain_len {
                    self.indices.push(row as u16);
                    count += 1;
                }
                w &= w - 1;
            }
        }
        self.len = count;
        self.is_flat = false;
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
        } else if self.mode == SelectionMode::Bitmap && self.domain_len >= domain_len {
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
        } else {
            self.indices[pos]
        }
    }

    /// Borrow underlying index slice if non-flat.
    #[inline]
    pub fn indices(&self) -> Option<&[u16]> {
        if self.is_flat {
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
        } else {
            out.extend_from_slice(&self.indices);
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
            if self.mode == SelectionMode::Bitmap {
                let wc = self.domain_len.div_ceil(64);
                self.bitmap.fill(0);
                self.bitmap.resize(wc, 0);
                for &r in &self.indices {
                    let row = r as usize;
                    if row < self.domain_len {
                        self.bitmap[row / 64] |= 1u64 << (row % 64);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod lent_tests {
    use super::*;

    const LENS: [usize; 9] = [0, 1, 63, 64, 65, 127, 128, 129, 1000];

    fn bytes_of(n: usize, seed: u64) -> Vec<u8> {
        let mut x = seed | 1;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x >> 24) as u8
            })
            .collect()
    }

    /// The copied form: rows `first..first + len` of `bytes` as a fresh LSB-first byte vector.
    fn copied(bytes: &[u8], first: usize, len: usize) -> Vec<u8> {
        let mut out = vec![0u8; len.div_ceil(8)];
        for i in 0..len {
            let bit = first + i;
            if bytes
                .get(bit / 8)
                .is_some_and(|b| (b >> (bit % 8)) & 1 == 1)
            {
                out[i / 8] |= 1 << (i % 8);
            }
        }
        out
    }

    fn check(bytes: &[u8], first: usize, len: usize) {
        let mut lent = ValidityBitmap::default();
        // SAFETY: `bytes` outlives `lent`.
        unsafe { lent.lend(bytes, first, len) };
        let want = ValidityBitmap::from_lsb_bytes(&copied(bytes, first, len), len);
        assert_eq!(lent.len(), len);
        for i in 0..len {
            assert_eq!(
                lent.is_valid(i),
                want.is_valid(i),
                "row {i} first {first} len {len}"
            );
        }
        assert!(!lent.is_valid(len));
        for w in 0..len.div_ceil(64) {
            let m = tail_mask(len, w);
            assert_eq!(
                lent.word(w) & m,
                want.word(w) & m,
                "word {w} first {first} len {len}"
            );
        }
        assert_eq!(
            lent.count_valid(),
            want.count_valid(),
            "first {first} len {len}"
        );
        assert_eq!(
            lent.is_all_valid(),
            want.is_all_valid(),
            "first {first} len {len}"
        );
        assert_eq!(lent, want);
        assert_eq!(lent.clone(), want);
        assert!(!lent.clone().is_lent());
    }

    #[test]
    fn lend_equals_the_copied_range_at_every_offset_and_length() {
        for off in 0..8 {
            for &len in &LENS {
                let exact = (off + len).div_ceil(8);
                let data = bytes_of(exact + 16, 0x9e37 + (off * 31 + len) as u64);
                // Padded tail: bytes past the window exist. Unpadded: the slice ends with it.
                check(&data, off, len);
                check(&data[..exact], off, len);
                // Host-side offset: the window starts whole bytes into the slice.
                check(&data, off + 24, len.min(data.len() * 8 - off - 24));
            }
        }
    }

    #[test]
    fn lend_of_all_ones_is_all_valid_and_a_zero_bit_is_not() {
        for off in 0..8 {
            for &len in &LENS {
                let ones = vec![0xffu8; (off + len).div_ceil(8) + 1];
                let mut b = ValidityBitmap::default();
                // SAFETY: `ones` outlives `b`.
                unsafe { b.lend(&ones, off, len) };
                assert!(b.is_all_valid(), "off {off} len {len}");
                assert!(b.abi().0.is_null());
                if len > 0 {
                    let mut holed = ones.clone();
                    let bit = off + len - 1;
                    holed[bit / 8] &= !(1 << (bit % 8));
                    // SAFETY: `holed` outlives `b`.
                    unsafe { b.lend(&holed, off, len) };
                    assert!(!b.is_all_valid(), "off {off} len {len}");
                    assert!(!b.is_valid(len - 1));
                    assert!(!b.abi().0.is_null());
                    assert_eq!(b.abi().1, off as u32);
                }
            }
        }
    }

    #[test]
    fn word_reads_no_byte_past_the_end() {
        for nbytes in [1usize, 7, 8, 9, 16, 17, 25] {
            for off in 0..8 {
                let boxed: Box<[u8]> = bytes_of(nbytes, 7 + nbytes as u64).into_boxed_slice();
                let len = (nbytes * 8).saturating_sub(off);
                let mut b = ValidityBitmap::default();
                // SAFETY: `boxed` outlives `b`.
                unsafe { b.lend(&boxed, off, len) };
                for w in 0..len.div_ceil(64) + 2 {
                    let got = b.word(w);
                    let mut want = 0u64;
                    for j in 0..64 {
                        let bit = off + 64 * w + j;
                        let set = boxed
                            .get(bit / 8)
                            .is_some_and(|x| (x >> (bit % 8)) & 1 == 1);
                        want |= u64::from(set) << j;
                    }
                    assert_eq!(got, want, "nbytes {nbytes} off {off} word {w}");
                }
            }
        }
    }

    #[test]
    fn writing_a_lent_bitmap_copies_it_first() {
        let data = bytes_of(40, 3);
        for off in [0usize, 3, 7] {
            let len = 200;
            let want = ValidityBitmap::from_lsb_bytes(&copied(&data, off, len), len);
            let mut b = ValidityBitmap::default();
            // SAFETY: `data` outlives `b`.
            unsafe { b.lend(&data, off, len) };
            b.own();
            b.set(5, !want.is_valid(5));
            assert!(!b.is_lent());
            let mut w = want.clone();
            w.set(5, !want.is_valid(5));
            assert_eq!(b, w);

            // SAFETY: as above.
            unsafe { b.lend(&data, off, len) };
            b.push(true);
            b.push(false);
            let mut w = want.clone();
            w.push(true);
            w.push(false);
            assert!(!b.is_lent());
            assert_eq!(b, w);

            // SAFETY: as above.
            unsafe { b.lend(&data, off, len) };
            b.clear();
            assert!(!b.is_lent() && b.is_empty());
        }
    }

    fn lent_of(bytes: &[u8], first: usize, len: usize) -> ValidityBitmap {
        let mut b = ValidityBitmap::default();
        // SAFETY: every caller keeps `bytes` alive past the bitmap's last read.
        unsafe { b.lend(bytes, first, len) };
        b
    }

    #[test]
    fn a_window_past_the_bytes_reads_null_row_by_row() {
        let bytes = [0xffu8, 0x0f];
        let b = lent_of(&bytes, 0, 200);
        for i in 0..200 {
            assert_eq!(b.is_valid(i), i < 12, "row {i}");
        }
        assert_eq!(b.count_valid(), 12);
        for w in 1..6 {
            assert_eq!(b.word(w), 0, "word {w}");
        }
        assert_eq!(b.word(usize::MAX / 4), 0);
        let mut want = ValidityBitmap::new_all_null(200);
        (0..12).for_each(|i| want.set(i, true));
        assert_eq!(b, want);
    }

    #[test]
    fn word_ignores_bytes_after_the_lent_slice() {
        for n in [1usize, 7, 8, 9, 15, 16, 17] {
            for off in 0..8 {
                let mut data = vec![0u8; n];
                data[0] = 1;
                data.extend([0xffu8; 24]);
                let b = lent_of(&data[..n], off, (n * 8).saturating_sub(off).max(1));
                for w in 0..4 {
                    let mut want = 0u64;
                    for j in 0..64 {
                        let bit = off + 64 * w + j;
                        want |=
                            u64::from(bit < n * 8 && (data[bit / 8] >> (bit % 8)) & 1 == 1) << j;
                    }
                    assert_eq!(b.word(w), want, "n {n} off {off} word {w}");
                }
            }
        }
    }

    #[test]
    fn an_empty_validity_buffer_lent_reads_null() {
        let b = lent_of(&[], 0, 5);
        assert!((0..5).all(|i| !b.is_valid(i)));
        assert_eq!(b.count_valid(), 0);
        let z = lent_of(&[], 0, 0);
        assert!(z.is_empty() && z.is_all_valid());
    }

    #[test]
    fn equality_tells_rows_apart() {
        let data = [0b1111_0110u8, 0xff];
        let b = lent_of(&data, 0, 16);
        let mut other = b.clone();
        assert_eq!(b, other);
        other.set(0, true);
        assert_ne!(b, other);
        assert_ne!(b, ValidityBitmap::new_all_valid(16));
        assert_ne!(b, ValidityBitmap::new_all_valid(15));
        assert_ne!(lent_of(&data, 1, 8), lent_of(&data, 0, 8));
    }

    #[test]
    fn owned_words_keep_bits_past_len_zero() {
        let mut data = vec![0xffu8; 16];
        data[0] = 0xfe;
        let lent = lent_of(&data, 0, 70);
        let tail = |b: &ValidityBitmap| *b.words().unwrap().last().unwrap();
        assert_eq!(tail(&lent.clone()), (1u64 << 6) - 1);
        let mut c = ValidityBitmap::new_all_null(70);
        c.copy_from(&lent);
        assert_eq!(tail(&c), (1u64 << 6) - 1);
        let mut o = lent_of(&data, 0, 70);
        o.own();
        assert!(!o.is_lent());
        assert_eq!(tail(&o), (1u64 << 6) - 1);
    }

    #[test]
    fn bit_and_with_a_lent_operand_clears_its_nulls() {
        let host = [0b1111_1110u8];
        let lent = lent_of(&host, 0, 8);
        let mut a = ValidityBitmap::new_all_valid(8);
        a.bit_and(&lent);
        assert!(!a.is_valid(0));
        assert!((1..8).all(|i| a.is_valid(i)));
        assert_eq!(a.count_valid(), 7);

        let mut wide = vec![0xffu8; 20];
        wide[9] = 0;
        let lent = lent_of(&wide, 3, 130);
        let mut a = ValidityBitmap::new_all_valid(130);
        a.bit_and(&lent);
        assert_eq!(a, lent.clone());
    }

    #[test]
    fn growing_a_lent_all_valid_bitmap_stays_consistent() {
        let host = [0xffu8, 0x00];
        let mut b = lent_of(&host, 0, 8);
        assert!(b.is_all_valid());
        b.push(true);
        assert!(b.is_valid(8));
        assert_eq!(b.count_valid(), 9);
        assert_eq!(b.word(0) & 0x1ff, 0x1ff);
        assert_eq!(b, ValidityBitmap::new_all_valid(9));

        let mut b = lent_of(&host, 0, 8);
        b.resize(12, true);
        assert_eq!(b.word(0) & 0xfff, 0xfff);
        assert_eq!(b, ValidityBitmap::new_all_valid(12));
    }

    #[test]
    fn resize_and_words_mut_on_a_lent_bitmap_copy_it() {
        let data = bytes_of(40, 11);
        let want = ValidityBitmap::from_lsb_bytes(&copied(&data, 2, 150), 150);
        let mut b = lent_of(&data, 2, 150);
        b.resize(100, true);
        assert!(!b.is_lent());
        assert!((0..100).all(|i| b.is_valid(i) == want.is_valid(i)));
        let mut b = lent_of(&data, 2, 150);
        let words = b.words_mut().to_vec();
        assert!(!b.is_lent());
        assert_eq!(&words[..2], &want.words().unwrap()[..2]);
    }

    #[test]
    fn recompute_all_valid_rescans_a_lent_bitmap_in_place() {
        let mut data = vec![0xffu8; 20];
        let mut b = lent_of(&data, 1, 130);
        b.recompute_all_valid();
        assert!(b.is_lent() && b.is_all_valid());
        data[8] = 0xf7;
        let mut b = lent_of(&data, 1, 130);
        b.recompute_all_valid();
        assert!(b.is_lent() && !b.is_all_valid());
        assert!(!b.is_valid(66));
        let mut e = ValidityBitmap::default();
        // SAFETY: `data` outlives `e`.
        unsafe { e.lend(&[], 0, 0) };
        e.recompute_all_valid();
        assert!(e.is_all_valid());
    }

    #[test]
    fn owning_a_lent_bitmap_keeps_its_word_capacity() {
        let mut b = ValidityBitmap::new_all_null(64 * 100);
        let cap = b.words.capacity();
        let mut data = vec![0xffu8; 40];
        data[3] = 0;
        // SAFETY: `data` outlives `b`.
        unsafe { b.lend(&data, 0, 300) };
        assert!(b.words.capacity() >= cap);
        b.own();
        assert!(b.words.capacity() >= cap);
        assert_eq!(b.words.len(), 5);
    }

    #[test]
    fn abi_of_an_owned_bitmap_is_null_when_all_valid() {
        let mut b = ValidityBitmap::new_all_valid(10);
        assert!(b.abi().0.is_null());
        b.set(3, false);
        let (p, off) = b.abi();
        assert!(!p.is_null());
        assert_eq!(off, 0);
    }
}
