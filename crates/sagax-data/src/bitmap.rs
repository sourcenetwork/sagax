//! Arrow-compatible LSB-first validity bitmaps and chunk selection vectors.

/// Packed validity bitmap with bit `i` set (`1`) when row `i` is non-null.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ValidityBitmap {
    words: Vec<u64>,
    len: usize,
    all_valid: bool,
}

impl ValidityBitmap {
    /// Construct an all-valid bitmap of `len` rows without allocating words until a null appears.
    pub fn new_all_valid(len: usize) -> Self {
        Self {
            words: Vec::new(),
            len,
            all_valid: true,
        }
    }

    /// Construct an all-null (all zero) bitmap of `len` rows.
    pub fn new_all_null(len: usize) -> Self {
        let word_count = len.div_ceil(64);
        Self {
            words: vec![0u64; word_count],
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
        if self.all_valid && !default_valid {
            self.materialize_words();
        }
        let word_count = new_len.div_ceil(64);
        self.words
            .resize(word_count, if default_valid { u64::MAX } else { 0 });
        if default_valid && new_len > self.len {
            let old = self.len;
            for idx in old..new_len {
                self.set(idx, true);
            }
        }
        self.len = new_len;
        self.recompute_all_valid();
    }

    /// Clear to zero rows while retaining buffer capacity.
    pub fn clear(&mut self) {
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
        let w = idx / 64;
        let b = idx % 64;
        (self.words[w] >> b) & 1 == 1
    }

    /// Set row `idx` validity bit.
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
        let w = idx / 64;
        let b = idx % 64;
        if valid {
            self.words[w] |= 1u64 << b;
        } else {
            self.words[w] &= !(1u64 << b);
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
            self.words.resize(w + 1, 0);
        }
        if valid {
            self.words[w] |= 1u64 << (idx % 64);
        }
    }

    /// Recompute the `all_valid` fast-path flag.
    pub fn recompute_all_valid(&mut self) {
        if self.len == 0 {
            self.all_valid = true;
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
        if self.all_valid {
            self.materialize_words();
            self.all_valid = false;
        }
        let wc = n.div_ceil(64);
        self.words.truncate(wc);
        for (a, &b) in self.words.iter_mut().zip(other.words.iter()) {
            *a &= b;
        }
        self.recompute_all_valid();
    }

    /// Count how many rows in `0..len` are valid.
    pub fn count_valid(&self) -> usize {
        if self.all_valid {
            return self.len;
        }
        let full_words = self.len / 64;
        let rem_bits = self.len % 64;
        let mut count: usize = self.words[..full_words]
            .iter()
            .map(|w| w.count_ones() as usize)
            .sum();
        if rem_bits > 0 {
            let mask = (1u64 << rem_bits) - 1;
            count += (self.words[full_words] & mask).count_ones() as usize;
        }
        count
    }

    /// Expose packed 64-bit words (materializing if currently implicit all-valid).
    pub fn words_mut(&mut self) -> &mut [u64] {
        if self.all_valid {
            self.materialize_words();
            self.all_valid = false;
        }
        &mut self.words
    }

    /// Borrow packed 64-bit words if materialized (`None` when implicit all-valid).
    pub fn words(&self) -> Option<&[u64]> {
        if self.all_valid {
            None
        } else {
            Some(&self.words)
        }
    }

    fn materialize_words(&mut self) {
        self.materialize_words_for(self.len);
    }

    fn materialize_words_for(&mut self, valid_count: usize) {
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

/// Surviving row selection over a [`crate::DataChunk`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelectionVector {
    indices: Vec<u16>,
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
            indices: Vec::new(),
            len,
            is_flat: true,
        }
    }

    /// Reset to flat selection over `0..len`.
    pub fn reset_flat(&mut self, len: usize) {
        self.indices.clear();
        self.len = len;
        self.is_flat = true;
    }

    /// Replace surviving indices explicitly.
    pub fn set_indices(&mut self, new_indices: &[u16]) {
        self.indices.clear();
        self.indices.extend_from_slice(new_indices);
        self.len = self.indices.len();
        self.is_flat = false;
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

    /// Materialize physical row indices into `out` regardless of flat/indexed representation.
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
        }
    }
}
