//! Shared types of the vector primitives: 16-byte string views, selections, bit references and
//! the only 64-row bit reader.
//!
//! Invariants: a [`StringView`] zero-fills its inline padding in every constructor; a [`BitsRef`]
//! names a window of `bit_offset + len` readable bits and [`word_at`] never reads outside it.
//!
//! [`StringView`] is a 16-byte German-style string or byte view with a 4-byte inline prefix.
//!
//! Layout (`#[repr(C)]`, exactly 16 bytes, alignment 8):
//! - `len: u32`: byte length of the value.
//! - `payload`: union of:
//!   - `inline_bytes: [u8; 12]` when `len <= 12`.
//!   - `outline: { prefix: [u8; 4], ptr: *const u8 }` when `len > 12`.

use core::cmp::Ordering;
use core::fmt;
use core::slice;

use crate::error::{Result, SagaxError};
use crate::types::{JsonValue, ParamValue, ScalarValue};

#[repr(C)]
#[derive(Clone, Copy)]
struct InlineView {
    len: u32,
    bytes: [u8; 12],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct OutlineView {
    len: u32,
    prefix: [u8; 4],
    ptr: *const u8,
}

/// 16-byte variable-length string or binary view.
#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub union StringView {
    inline: InlineView,
    outline: OutlineView,
}

const _: () = assert!(core::mem::size_of::<StringView>() == 16);
const _: () = assert!(core::mem::align_of::<StringView>() == 8);

/// Per length 0..=12, the little-endian masks of the low and high 8 bytes of a short value.
const INLINE_MASKS: [(u64, u64); 13] = {
    let mut t = [(0u64, 0u64); 13];
    let mut n = 0;
    while n <= 12 {
        t[n] = (
            if n >= 8 {
                u64::MAX
            } else {
                (1u64 << (8 * n)) - 1
            },
            if n > 8 {
                (1u64 << (8 * (n - 8))) - 1
            } else {
                0
            },
        );
        n += 1;
    }
    t
};

impl StringView {
    /// Empty string/bytes view.
    pub const EMPTY: Self = Self {
        inline: InlineView {
            len: 0,
            bytes: [0; 12],
        },
    };

    /// Byte length of the referenced or inline slice.
    #[inline]
    pub const fn len(&self) -> u32 {
        // SAFETY: `len` is at offset 0 in both `#[repr(C)]` variants.
        unsafe { self.inline.len }
    }

    /// Returns `true` when `len() == 0`.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Construct a view referencing `bytes`.
    ///
    /// # Safety
    /// If `bytes.len() > 12`, `bytes` must remain alive and immutable at the same memory
    /// address for as long as this [`StringView`] is dereferenced. A view of a lent page is
    /// dereferenced only while the host keeps the page (contract P): every holder that outlives
    /// it copies the bytes first.
    #[inline]
    pub unsafe fn from_borrowed(bytes: &[u8]) -> Self {
        debug_assert!(bytes.len() <= u32::MAX as usize);
        let len = u32::try_from(bytes.len()).unwrap_or(u32::MAX);
        if bytes.len() <= 12 {
            let mut inline_bytes = [0u8; 12];
            inline_bytes[..bytes.len()].copy_from_slice(bytes);
            Self {
                inline: InlineView {
                    len,
                    bytes: inline_bytes,
                },
            }
        } else {
            let mut prefix = [0u8; 4];
            prefix.copy_from_slice(&bytes[..4]);
            Self {
                outline: OutlineView {
                    len,
                    prefix,
                    ptr: bytes.as_ptr(),
                },
            }
        }
    }

    /// Construct the view of `data[start..end]` for any offsets: `end` is clamped to `data.len()`
    /// and `start` to `end`, so a wrong offset gives a wrong view and never a read outside
    /// `data`. Equal to [`Self::from_borrowed`] of the clamped slice. A short value with 16 bytes
    /// readable from its start is built from one unaligned load masked to its length (the zero
    /// padding stays), with no call; near the end of `data` a byte loop with a constant bound runs.
    ///
    /// # Safety
    /// As [`Self::from_borrowed`], for `data`.
    #[inline]
    pub unsafe fn from_span(data: &[u8], start: usize, end: usize) -> Self {
        let end = end.min(data.len());
        let start = start.min(end);
        let n = end - start;
        if n <= 12 {
            let mut bytes = [0u8; 12];
            if data.len() - start >= 16 {
                // SAFETY: 16 bytes are readable from `start` (checked above); the load is
                // unaligned.
                let w = unsafe {
                    core::ptr::read_unaligned(data.as_ptr().add(start).cast::<[u8; 16]>())
                };
                let masked = u128::from_le_bytes(w) & ((1u128 << (8 * n)) - 1);
                bytes.copy_from_slice(&masked.to_le_bytes()[..12]);
            } else {
                // Near the end of `data`: a loop with a constant bound, no call.
                for (i, b) in bytes.iter_mut().enumerate() {
                    // SAFETY: `i < n` gives `start + i < end <= data.len()`.
                    *b = if i < n {
                        unsafe { *data.get_unchecked(start + i) }
                    } else {
                        0
                    };
                }
            }
            return Self {
                inline: InlineView {
                    len: n as u32,
                    bytes,
                },
            };
        }
        // SAFETY: `start <= end <= data.len()`; the lifetime rule is this function's contract.
        unsafe { Self::from_borrowed(data.get_unchecked(start..end)) }
    }

    /// The view of `data[start..end]` for offsets already known to satisfy
    /// `start <= end <= data.len()`: the same 16 bytes as [`Self::from_span`], without its clamps.
    /// A short value with 16 bytes readable from its start is two unaligned `u64` loads masked
    /// from a constant table; near the end of `data` a byte loop runs; a long value is its
    /// length, 4-byte prefix and pointer.
    ///
    /// # Safety
    /// `start <= end <= data.len()`, and as [`Self::from_borrowed`] for `data`.
    #[inline]
    pub unsafe fn from_span_unclamped(data: &[u8], start: usize, end: usize) -> Self {
        debug_assert!(start <= end && end <= data.len());
        let n = end - start;
        if n <= 12 {
            let mut bytes = [0u8; 12];
            if data.len() - start >= 16 {
                let p = data.as_ptr();
                // SAFETY: 16 bytes are readable from `start` (checked above); loads are unaligned.
                let (lo, hi) = unsafe {
                    (
                        core::ptr::read_unaligned(p.add(start).cast::<u64>()),
                        core::ptr::read_unaligned(p.add(start + 8).cast::<u64>()),
                    )
                };
                let (mlo, mhi) = INLINE_MASKS[n];
                bytes[..8].copy_from_slice(&(u64::from_le(lo) & mlo).to_le_bytes());
                bytes[8..].copy_from_slice(&(u64::from_le(hi) & mhi).to_le_bytes()[..4]);
            } else {
                for (i, b) in bytes.iter_mut().enumerate() {
                    // SAFETY: `i < n` gives `start + i < end <= data.len()`.
                    *b = if i < n {
                        unsafe { *data.get_unchecked(start + i) }
                    } else {
                        0
                    };
                }
            }
            return Self {
                inline: InlineView {
                    len: n as u32,
                    bytes,
                },
            };
        }
        // SAFETY: `start <= end <= data.len()`; the lifetime rule is this function's contract.
        unsafe { Self::from_borrowed(data.get_unchecked(start..end)) }
    }

    /// Returns `true` if all bytes live inline inside this 16-byte struct.
    #[inline]
    pub const fn is_inline(&self) -> bool {
        self.len() <= 12
    }

    /// Return the first 4 bytes (zero-padded when `len < 4`).
    #[inline]
    pub const fn prefix_bytes(&self) -> [u8; 4] {
        // SAFETY: Both union variants store the first 4 bytes at offset 4 (`inline.bytes[0..4]`
        // and `outline.prefix` are initialized on construction).
        unsafe {
            [
                self.inline.bytes[0],
                self.inline.bytes[1],
                self.inline.bytes[2],
                self.inline.bytes[3],
            ]
        }
    }

    /// Return the 4-byte prefix as a big-endian `u32` for fast lexicographic pre-comparison.
    #[inline]
    pub const fn prefix_u32_be(&self) -> u32 {
        u32::from_be_bytes(self.prefix_bytes())
    }

    /// Borrow the underlying byte slice.
    ///
    /// # Safety
    /// If `!self.is_inline()`, the backing page or chunk arena from which this view was
    /// constructed must still be alive.
    #[inline]
    pub unsafe fn as_bytes(&self) -> &[u8] {
        let len = self.len() as usize;
        if len <= 12 {
            // SAFETY: `len <= 12` selects `inline`, borrowing from `self.inline.bytes` with full 12B provenance.
            unsafe { &self.inline.bytes[..len] }
        } else {
            // SAFETY: `len > 12` selects `outline`; caller guarantees `ptr` lives for `len` valid bytes.
            unsafe { slice::from_raw_parts(self.outline.ptr, len) }
        }
    }

    /// Fast equality check comparing length and 4-byte prefix before dereferencing any pointer.
    ///
    /// # Safety
    /// Same lifetime contract as [`StringView::as_bytes`].
    #[inline]
    pub unsafe fn eq_bytes(&self, other: &Self) -> bool {
        if self.len() != other.len() {
            return false;
        }
        if self.len() <= 12 {
            // SAFETY: Both are inline `[u8; 12]` variants.
            return unsafe { self.inline.bytes == other.inline.bytes };
        }
        if self.prefix_bytes() != other.prefix_bytes() {
            return false;
        }
        unsafe { self.as_bytes() == other.as_bytes() }
    }

    /// Fast lexicographic comparison checking the 4-byte prefix before touching backing memory.
    ///
    /// # Safety
    /// Same lifetime contract as [`StringView::as_bytes`].
    #[inline]
    pub unsafe fn cmp_bytes(&self, other: &Self) -> Ordering {
        let pa = self.prefix_u32_be();
        let pb = other.prefix_u32_be();
        if pa != pb {
            return pa.cmp(&pb);
        }
        if self.len() <= 4 && other.len() <= 4 {
            return self.len().cmp(&other.len());
        }
        unsafe { self.as_bytes().cmp(other.as_bytes()) }
    }
}

impl Default for StringView {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl fmt::Debug for StringView {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StringView")
            .field("len", &self.len())
            .field("inline", &self.is_inline())
            .finish()
    }
}

// SAFETY: StringView carries either inline bytes or an immutable pointer into a page/arena owned
// by the task/chunk; moving a StringView across threads only happens when its backing arena moves.
unsafe impl Send for StringView {}
unsafe impl Sync for StringView {}

/// A window of bits read in place: bit `bit_offset + i` of the bytes at `ptr` is row `i`, for
/// `i < len`. A null `ptr` stands for `len` ones (every row valid or set).
///
/// A non-null window must be readable for `(bit_offset + len).div_ceil(8)` bytes and unchanged
/// while it is read; [`word_at`] never reads past that. Build one from a slice with
/// [`BitsRef::from_bytes`], or from a bitmap's `abi()` pointer and offset.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BitsRef {
    /// First byte of the bits, or null for all ones.
    pub ptr: *const u8,
    /// Bit of `ptr[0]` that holds row 0 (0 to 7 in practice, any value is read correctly).
    pub bit_offset: u32,
    /// Rows in the window.
    pub len: u32,
}

// SAFETY: a `BitsRef` is a borrowed read-only window; the driver keeps the bytes alive and
// unchanged for every call that reads it (the same argument as `StringView`).
unsafe impl Send for BitsRef {}
unsafe impl Sync for BitsRef {}

impl BitsRef {
    /// The all-ones window of `len` rows.
    pub const fn all_ones(len: u32) -> Self {
        Self {
            ptr: core::ptr::null(),
            bit_offset: 0,
            len,
        }
    }

    /// The window of `len` rows starting at bit `bit_offset` of `bytes`, or `None` when `bytes`
    /// is shorter than `(bit_offset + len).div_ceil(8)`.
    pub fn from_bytes(bytes: &[u8], bit_offset: u32, len: u32) -> Option<Self> {
        let need = (u64::from(bit_offset) + u64::from(len)).div_ceil(8);
        (bytes.len() as u64 >= need).then_some(Self {
            ptr: bytes.as_ptr(),
            bit_offset,
            len,
        })
    }
}

/// Rows `64 * w .. 64 * w + 64` of `bits` as one word, row `64 * w + k` in bit `k`: two
/// unaligned little-endian loads shifted by the bit offset. Rows at or beyond `bits.len` read as
/// zero (also for a null `ptr`, which reads ones below `len`), so the answer never depends on
/// bytes outside the window. Little-endian targets only (x86_64, aarch64, wasm32).
///
/// This is the only 64-row reader: validity, Bool values and selection bits all go through it.
///
/// # Safety
/// A non-null `bits.ptr` must be readable for `(bits.bit_offset + bits.len).div_ceil(8)` bytes.
#[inline]
pub unsafe fn word_at(bits: BitsRef, w: usize) -> u64 {
    let first = w.saturating_mul(64);
    let len = bits.len as usize;
    if first >= len {
        return 0;
    }
    let rem = len - first;
    let mask = if rem >= 64 {
        u64::MAX
    } else {
        (1u64 << rem) - 1
    };
    if bits.ptr.is_null() {
        return mask;
    }
    let skip = (bits.bit_offset / 8) as usize;
    let s = bits.bit_offset % 8;
    let nbytes = (s as usize + len).div_ceil(8);
    // `first < len`, so `b0 < nbytes`.
    let b0 = first / 8;
    let avail = nbytes - b0;
    // SAFETY: the window is readable for `skip + nbytes` bytes, so `ptr + skip` starts `nbytes`
    // readable bytes.
    let base = unsafe { bits.ptr.add(skip + b0) };
    let (lo, hi) = if avail >= 9 {
        // SAFETY: `b0 + 9 <= nbytes`, so the 8-byte load and the next byte are inside the window.
        unsafe {
            (
                u64::from_le(base.cast::<u64>().read_unaligned()),
                u64::from(*base.add(8)),
            )
        }
    } else {
        let mut buf = [0u8; 9];
        // SAFETY: `avail = nbytes - b0 < 9` bytes from `base` are inside the window.
        unsafe { core::ptr::copy_nonoverlapping(base, buf.as_mut_ptr(), avail) };
        let mut lo = [0u8; 8];
        lo.copy_from_slice(&buf[..8]);
        (u64::from_le_bytes(lo), u64::from(buf[8]))
    };
    let word = if s == 0 {
        lo
    } else {
        (lo >> s) | (hi << (64 - s))
    };
    word & mask
}

/// The rows a primitive works on, over a chunk of at most 1,024 rows.
#[derive(Clone, Copy, Debug)]
pub enum Sel<'a> {
    /// Rows `0..n`.
    All(u32),
    /// Ascending row indices.
    Idx(&'a [u16]),
    /// Selection words (row `r` is bit `r % 64` of word `r / 64`) and the chunk's row count.
    Bits(&'a [u64], u32),
}

/// Where a primitive writes the rows it keeps; sized to the chunk, the primitive returns the count.
#[derive(Debug)]
pub enum SelOut<'a> {
    /// Ascending kept row indices.
    Idx(&'a mut [u16]),
    /// Kept rows as words.
    Bits(&'a mut [u64]),
}

/// One side of a binary primitive: a column with its validity, or an argument value. A NULL
/// argument never reaches a primitive.
#[derive(Clone, Copy, Debug)]
pub enum NumIn<'a, T> {
    /// Values and validity of a column.
    Col(&'a [T], BitsRef),
    /// One value for every row.
    Scalar(T),
}

/// Output of a compare primitive.
#[derive(Debug)]
pub enum CmpOut<'a> {
    /// The rows that pass, as a selection.
    Filter(SelOut<'a>),
    /// A Bool value vector: value words and validity words.
    Bool {
        /// Result bits.
        vals: &'a mut [u64],
        /// Validity of the result.
        valid: &'a mut [u64],
    },
}

/// The checked operation an overflow came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OverflowOp {
    /// Addition.
    Add,
    /// Subtraction.
    Sub,
    /// Multiplication.
    Mul,
    /// Division (`MIN / -1`).
    Div,
    /// Remainder (`MIN % -1`).
    Rem,
    /// Negation of `MIN`.
    Neg,
}

/// Why a cast row failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CastFail {
    /// A string that is not an Int64.
    StringToInt64,
    /// A string that is not a Float64.
    StringToFloat64,
    /// Bytes that are not UTF-8.
    BytesToString,
}

/// What went wrong on a row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrimErrorKind {
    /// Integer division by zero.
    DivZero,
    /// Integer remainder by zero.
    RemZero,
    /// A checked operation overflowed.
    Overflow(OverflowOp),
    /// A cast failed.
    Cast(CastFail),
}

/// The first failing row of a chunk (the lowest selected row with valid operands) and why.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrimError {
    /// Row index inside the chunk.
    pub row: u16,
    /// What failed.
    pub kind: PrimErrorKind,
}

impl BitsRef {
    /// Row `r` of the window: true for a null `ptr`.
    ///
    /// # Safety
    /// `r` must be below `len`, and a non-null `ptr` must satisfy [`word_at`]'s contract.
    #[inline]
    pub unsafe fn get(&self, r: usize) -> bool {
        if self.ptr.is_null() {
            return true;
        }
        let p = self.bit_offset as usize + r;
        // SAFETY: `p / 8` is inside the window by the caller's contract.
        unsafe { (*self.ptr.add(p / 8) >> (p % 8)) & 1 == 1 }
    }
}

// ---------------------------------------------------------------------------------------------
// Dialect functions in vector form

/// A source of byte blocks for the values a vector function writes. [`OutVec`] writes into the
/// free tail of its current block and calls the arena only when the block runs out, so an output
/// value costs no virtual call.
pub trait ByteArena {
    /// A fresh block of at least `at_least` writable bytes: its first byte and its length. The
    /// block stays valid and unmoved until the arena is reset with the chunk it serves.
    fn next_block(&mut self, at_least: usize) -> Result<(*mut u8, usize)>;
}

/// One column argument of a vector function, borrowed in place.
#[derive(Clone, Copy, Debug)]
pub enum ColRef<'a> {
    /// A column of NULLs.
    Null,
    /// Bool value bits and validity bits.
    Bool(BitsRef, BitsRef),
    /// Int64 values and validity.
    Int64(&'a [i64], BitsRef),
    /// Float64 values and validity.
    Float64(&'a [f64], BitsRef),
    /// Timestamp values and validity.
    Timestamp(&'a [i64], BitsRef),
    /// String views and validity. The views' bytes must stay alive and unmoved for `'a`.
    Str(&'a [StringView], BitsRef),
    /// Bytes views and validity. The views' bytes must stay alive and unmoved for `'a`.
    Bytes(&'a [StringView], BitsRef),
    /// Fixed-dimension `f32` vectors, flat, and validity.
    FixedVector {
        /// Elements per row.
        dim: u32,
        /// `rows * dim` elements.
        data: &'a [f32],
        /// Validity.
        valid: BitsRef,
    },
    /// JSON values and validity, borrowed in place.
    Json(&'a [JsonValue], BitsRef),
    /// Rows built per selected row by the caller (List and the rest); a row of NULL is `Null`.
    Other(&'a [ScalarValue]),
}

impl ColRef<'_> {
    /// Rows of the column (`0` for a column of NULLs, which has no extent).
    pub fn len(&self) -> usize {
        match self {
            Self::Null => 0,
            Self::Bool(_, v) => v.len as usize,
            Self::Int64(x, _) | Self::Timestamp(x, _) => x.len(),
            Self::Float64(x, _) => x.len(),
            Self::Str(x, _) | Self::Bytes(x, _) => x.len(),
            Self::FixedVector { dim, data, .. } => {
                data.len().checked_div(*dim as usize).unwrap_or(0)
            }
            Self::Json(x, _) => x.len(),
            Self::Other(x) => x.len(),
        }
    }

    /// Whether the column has no rows.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether the column can be read at every row below `rows`: a column of NULLs always can.
    pub fn covers(&self, rows: usize) -> bool {
        matches!(self, Self::Null) || self.len() >= rows
    }

    /// Whether row `row` is non-NULL; false for a row outside the column.
    pub fn is_valid(&self, row: usize) -> bool {
        if row >= self.len() {
            return false;
        }
        match self {
            Self::Null => false,
            Self::Bool(_, v)
            | Self::Int64(_, v)
            | Self::Float64(_, v)
            | Self::Timestamp(_, v)
            | Self::Str(_, v)
            | Self::Bytes(_, v)
            | Self::Json(_, v)
            | Self::FixedVector { valid: v, .. } => {
                // SAFETY: a `BitsRef` names a readable window of `len` bits (its construction
                // contract), and `row < self.len()` is at most the window of this column.
                row < v.len as usize && unsafe { v.get(row) }
            }
            Self::Other(x) => !x[row].is_null(),
        }
    }

    /// Row `row` borrowed as a parameter value (`Null` where invalid), allocating nothing.
    /// A String row that is not UTF-8 is an error.
    pub fn param_at(&self, row: usize) -> Result<ParamValue<'_>> {
        if !self.is_valid(row) {
            return Ok(ParamValue::Null);
        }
        Ok(match self {
            Self::Null => ParamValue::Null,
            Self::Bool(v, _) => {
                // SAFETY: as in `is_valid`; a Bool value window is as long as its column.
                ParamValue::Bool(row < v.len as usize && unsafe { v.get(row) })
            }
            Self::Int64(x, _) => ParamValue::Int64(x[row]),
            Self::Float64(x, _) => ParamValue::Float64(x[row]),
            Self::Timestamp(x, _) => ParamValue::Timestamp(x[row]),
            // SAFETY: a `Str` or `Bytes` column's views point at bytes that live as long as the
            // borrow `'a` of the column (the contract of building one).
            Self::Str(x, _) => ParamValue::String(
                core::str::from_utf8(unsafe { x[row].as_bytes() }).map_err(|_| {
                    SagaxError::Execution(
                        "a String column holds bytes that are not UTF-8".to_owned(),
                    )
                })?,
            ),
            Self::Bytes(x, _) => ParamValue::Bytes(unsafe { x[row].as_bytes() }),
            Self::FixedVector { dim, data, .. } => {
                let d = *dim as usize;
                ParamValue::FixedVector(&data[row * d..(row + 1) * d])
            }
            Self::Json(x, _) => ParamValue::Json(&x[row]),
            Self::Other(x) => x[row].as_param(),
        })
    }

    /// Row `row` as an owned value (NULL where invalid): one allocation for a String, Bytes,
    /// Json, vector or List value, none for the rest.
    pub fn value_at(&self, row: usize) -> Result<ScalarValue> {
        Ok(self.param_at(row)?.to_owned())
    }
}

/// One argument of a vector function: a column or one borrowed value for every row.
#[derive(Clone, Copy, Debug)]
pub enum ArgVec<'a> {
    /// A column.
    Col(ColRef<'a>),
    /// An argument, the same for every row.
    Param(ParamValue<'a>),
}

impl ArgVec<'_> {
    /// Whether the argument can be read at every row below `rows`.
    pub fn covers(&self, rows: usize) -> bool {
        match self {
            Self::Col(c) => c.covers(rows),
            Self::Param(_) => true,
        }
    }

    /// Row `row` borrowed as a parameter value (`Null` where invalid), allocating nothing.
    pub fn param_at(&self, row: usize) -> Result<ParamValue<'_>> {
        match self {
            Self::Col(c) => c.param_at(row),
            Self::Param(p) => Ok(*p),
        }
    }

    /// Row `row` as an owned value; an argument is copied.
    pub fn value_at(&self, row: usize) -> Result<ScalarValue> {
        Ok(self.param_at(row)?.to_owned())
    }
}

/// The typed result slots of an [`OutVec`], one per row of the chunk.
#[derive(Debug)]
pub enum OutSlots<'a> {
    /// Bool value bits.
    Bool(&'a mut [u64]),
    /// Int64 values.
    Int64(&'a mut [i64]),
    /// Float64 values.
    Float64(&'a mut [f64]),
    /// Timestamp values.
    Timestamp(&'a mut [i64]),
    /// String views.
    Str(&'a mut [StringView]),
    /// Bytes views.
    Bytes(&'a mut [StringView]),
}

/// Where a vector function writes: typed slots, validity words and the free tail of the current
/// byte block. A row the function does not set stays invalid.
pub struct OutVec<'a> {
    slots: OutSlots<'a>,
    valid: &'a mut [u64],
    rows: usize,
    tail: *mut u8,
    tail_len: usize,
    arena: &'a mut dyn ByteArena,
}

impl core::fmt::Debug for OutVec<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("OutVec")
            .field("slots", &self.slots)
            .field("rows", &self.rows)
            .field("tail_len", &self.tail_len)
            .finish()
    }
}

impl<'a> OutVec<'a> {
    /// A writer over `slots` (one per row of the chunk) and `valid` (`rows.div_ceil(64)` words,
    /// zeroed here), taking byte blocks from `arena`.
    pub fn new(slots: OutSlots<'a>, valid: &'a mut [u64], arena: &'a mut dyn ByteArena) -> Self {
        let rows = match &slots {
            OutSlots::Bool(w) => w.len() * 64,
            OutSlots::Int64(v) | OutSlots::Timestamp(v) => v.len(),
            OutSlots::Float64(v) => v.len(),
            OutSlots::Str(v) | OutSlots::Bytes(v) => v.len(),
        };
        let rows = rows.min(valid.len() * 64);
        valid.fill(0);
        Self {
            slots,
            valid,
            rows,
            tail: core::ptr::null_mut(),
            tail_len: 0,
            arena,
        }
    }

    /// Narrow the writer to the first `rows` rows. A Bool slot holds whole words, so its extent
    /// rounds up to a multiple of 64 until the chunk's row count is given here.
    #[must_use]
    pub fn with_rows(mut self, rows: usize) -> Self {
        self.rows = self.rows.min(rows);
        self
    }

    /// Rows the writer holds.
    pub fn rows(&self) -> usize {
        self.rows
    }

    fn mark(&mut self, row: usize) -> Result<()> {
        if row >= self.rows {
            return Err(SagaxError::Execution(
                "a dialect function wrote a row outside its chunk".to_owned(),
            ));
        }
        self.valid[row / 64] |= 1u64 << (row % 64);
        Ok(())
    }

    fn wrong(&self, got: &str) -> SagaxError {
        SagaxError::Execution(format!(
            "a dialect function returned {got} where its declared type is {:?}",
            core::mem::discriminant(&self.slots)
        ))
    }

    /// Leave row `row` NULL.
    pub fn set_null(&mut self, row: usize) -> Result<()> {
        if row >= self.rows {
            return Err(self.wrong("a row outside its chunk"));
        }
        self.valid[row / 64] &= !(1u64 << (row % 64));
        Ok(())
    }

    /// Row `row` is `v`; the slots must be Bool.
    pub fn set_bool(&mut self, row: usize, v: bool) -> Result<()> {
        self.mark(row)?;
        match &mut self.slots {
            OutSlots::Bool(w) => {
                let bit = 1u64 << (row % 64);
                if v {
                    w[row / 64] |= bit;
                } else {
                    w[row / 64] &= !bit;
                }
                Ok(())
            }
            _ => Err(self.wrong("Bool")),
        }
    }

    /// Row `row` is `v`; the slots must be Int64 or Timestamp.
    pub fn set_i64(&mut self, row: usize, v: i64) -> Result<()> {
        self.mark(row)?;
        match &mut self.slots {
            OutSlots::Int64(s) | OutSlots::Timestamp(s) => {
                s[row] = v;
                Ok(())
            }
            _ => Err(self.wrong("Int64")),
        }
    }

    /// Row `row` is `v`; the slots must be Float64.
    pub fn set_f64(&mut self, row: usize, v: f64) -> Result<()> {
        self.mark(row)?;
        match &mut self.slots {
            OutSlots::Float64(s) => {
                s[row] = v;
                Ok(())
            }
            _ => Err(self.wrong("Float64")),
        }
    }

    /// Row `row` is a copy of `bytes`; the slots must be String or Bytes. A value of at most 12
    /// bytes is stored inline; a longer one goes into the free tail of the current block.
    pub fn set_bytes(&mut self, row: usize, bytes: &[u8]) -> Result<()> {
        self.mark(row)?;
        let view = if bytes.len() <= 12 {
            // SAFETY: at most 12 bytes are copied inline; the input pointer is not kept.
            unsafe { StringView::from_borrowed(bytes) }
        } else {
            if self.tail_len < bytes.len() {
                let (ptr, len) = self.arena.next_block(bytes.len())?;
                self.tail = ptr;
                self.tail_len = len;
            }
            // SAFETY: `tail` has `tail_len >= bytes.len()` writable bytes that nothing else
            // references; the block outlives the chunk's views by the arena's contract.
            unsafe {
                core::ptr::copy_nonoverlapping(bytes.as_ptr(), self.tail, bytes.len());
                let v =
                    StringView::from_borrowed(core::slice::from_raw_parts(self.tail, bytes.len()));
                self.tail = self.tail.add(bytes.len());
                self.tail_len -= bytes.len();
                v
            }
        };
        match &mut self.slots {
            OutSlots::Str(s) | OutSlots::Bytes(s) => {
                s[row] = view;
                Ok(())
            }
            _ => Err(self.wrong("String")),
        }
    }

    /// Row `row` is `v` (NULL leaves it invalid); the value's type must match the slots.
    pub fn set_scalar(&mut self, row: usize, v: &ScalarValue) -> Result<()> {
        match v {
            ScalarValue::Null => self.set_null(row),
            ScalarValue::Bool(b) => self.set_bool(row, *b),
            ScalarValue::Int64(i) | ScalarValue::Timestamp(i) => self.set_i64(row, *i),
            ScalarValue::Float64(f) => self.set_f64(row, *f),
            ScalarValue::String(s) => self.set_bytes(row, s.as_bytes()),
            ScalarValue::Bytes(b) => self.set_bytes(row, b),
            other => Err(self.wrong(&format!("{other:?}"))),
        }
    }
}

/// Pooled per-run storage of the provided `eval_columns`: the argument rows and result slots of
/// a host that has only a function of one value, and the index list of a bits selection. Its
/// buffers keep their capacity across chunks.
#[derive(Debug, Default)]
pub struct ScalarScratch {
    /// One pooled row buffer per argument.
    pub(crate) arg_rows: Vec<Vec<ScalarValue>>,
    /// The host's results for the chunk.
    pub(crate) results: Vec<ScalarValue>,
    /// Selected rows when the selection is not an index list.
    pub(crate) idx: Vec<u16>,
    /// One argument's values for one row (a function of one value is called with it).
    pub(crate) row_args: Vec<ScalarValue>,
    /// Bytes of one text result under construction (the output copies them into its block).
    pub(crate) text: Vec<u8>,
}

impl ScalarScratch {
    /// The selected rows of `sel` over `rows` rows as an index list, borrowed from `Idx` or
    /// built in the pooled buffer.
    pub fn rows_of<'s>(&'s mut self, sel: Sel<'s>, rows: usize) -> &'s [u16] {
        match sel {
            Sel::Idx(ix) => ix,
            Sel::All(n) => {
                self.idx.clear();
                self.idx.extend(0..(n as usize).min(rows) as u16);
                &self.idx
            }
            Sel::Bits(words, n) => {
                self.idx.clear();
                for (w, &word) in words.iter().enumerate() {
                    let mut m = word;
                    while m != 0 {
                        let r = w * 64 + m.trailing_zeros() as usize;
                        if r < (n as usize).min(rows) {
                            self.idx.push(r as u16);
                        }
                        m &= m - 1;
                    }
                }
                &self.idx
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_span_unclamped_equals_from_span_for_every_valid_span() {
        for dl in (0..=40usize).chain([63, 100, 200]) {
            let data: Vec<u8> = (0..dl).map(|i| (i as u8).wrapping_mul(37) | 1).collect();
            for start in 0..=dl {
                for end in start..=dl {
                    // SAFETY: `data` outlives both views; `start <= end <= data.len()`.
                    let (a, b) = unsafe {
                        (
                            StringView::from_span(&data, start, end),
                            StringView::from_span_unclamped(&data, start, end),
                        )
                    };
                    // SAFETY: a view is 16 plain bytes; inline padding is zero.
                    let (a, b): ([u8; 16], [u8; 16]) = unsafe {
                        (
                            core::mem::transmute::<StringView, [u8; 16]>(a),
                            core::mem::transmute::<StringView, [u8; 16]>(b),
                        )
                    };
                    assert_eq!(a, b, "len {dl} span {start}..{end}");
                }
            }
        }
    }

    fn bit(bytes: &[u8], i: usize) -> bool {
        bytes[i / 8] >> (i % 8) & 1 == 1
    }

    fn loop_word(bytes: &[u8], off: u32, len: u32, w: usize) -> u64 {
        (0..64)
            .filter(|k| {
                let r = w * 64 + k;
                r < len as usize && bit(bytes, off as usize + r)
            })
            .fold(0u64, |a, k| a | 1 << k)
    }

    fn pattern(n: usize) -> Vec<u8> {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x >> 24) as u8
            })
            .collect()
    }

    /// Exact-length buffers at every offset 0..8 and length around the word edges.
    #[test]
    fn word_at_equals_bit_loop_on_exact_buffers() {
        let src = pattern(400);
        for off in 0..8u32 {
            for len in [
                0u32, 1, 7, 8, 63, 64, 65, 127, 128, 129, 1023, 1024, 1025, 3000,
            ] {
                let need = (off + len).div_ceil(8) as usize;
                // A copy of exactly `need` bytes: a read past it would run into the heap guard.
                let exact = src[..need].to_vec().into_boxed_slice();
                let bits = BitsRef::from_bytes(&exact, off, len).expect("covered window");
                for w in 0..(len as usize).div_ceil(64) + 2 {
                    // SAFETY: `from_bytes` checked the window against `exact`.
                    let got = unsafe { word_at(bits, w) };
                    assert_eq!(
                        got,
                        loop_word(&exact, off, len, w),
                        "off {off} len {len} w {w}"
                    );
                }
            }
        }
    }

    #[test]
    fn word_at_offsets_beyond_a_byte_skip_whole_bytes() {
        let src = pattern(64);
        for off in [8u32, 9, 15, 16, 23, 40] {
            let len = 200u32;
            let need = (off + len).div_ceil(8) as usize;
            let exact = src[..need].to_vec().into_boxed_slice();
            let bits = BitsRef::from_bytes(&exact, off, len).expect("covered window");
            for w in 0..4 {
                // SAFETY: `from_bytes` checked the window against `exact`.
                let got = unsafe { word_at(bits, w) };
                assert_eq!(got, loop_word(&exact, off, len, w), "off {off} w {w}");
            }
        }
    }

    #[test]
    fn null_ptr_reads_ones_below_len() {
        let bits = BitsRef::all_ones(70);
        // SAFETY: a null pointer is never dereferenced.
        unsafe {
            assert_eq!(word_at(bits, 0), u64::MAX);
            assert_eq!(word_at(bits, 1), (1 << 6) - 1);
            assert_eq!(word_at(bits, 2), 0);
        }
    }

    #[test]
    fn from_bytes_rejects_a_short_buffer() {
        assert!(BitsRef::from_bytes(&[0u8; 2], 3, 14).is_none());
        assert!(BitsRef::from_bytes(&[0u8; 2], 3, 13).is_some());
    }
}
