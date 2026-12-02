//! 16-byte German-style string and byte views with 4-byte prefix inline optimization.
//!
//! Layout (`#[repr(C)]`, exactly 16 bytes):
//! - `len: u32`: byte length of the value.
//! - `prefix: [u8; 4]`: first up to 4 bytes (zero-padded when `len < 4`).
//! - `tail: [u8; 8]`:
//!   - when `len <= 12`: remaining `len - 4` bytes inline (zero-padded).
//!   - when `len > 12`: `usize` pointer into the backing page or [`ChunkArena`] stored as 8 LE bytes.

use core::cmp::Ordering;
use core::fmt;
use core::slice;

/// 16-byte variable-length string or binary view.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct StringView {
    /// Total byte length.
    pub len: u32,
    /// First up to 4 bytes, enabling prefix filtering and ordering without chasing pointers.
    pub prefix: [u8; 4],
    /// Inline tail bytes (`len <= 12`) or pointer bits (`len > 12`).
    pub tail: [u8; 8],
}

const _: () = assert!(core::mem::size_of::<StringView>() == 16);

impl StringView {
    /// Empty string/bytes view.
    pub const EMPTY: Self = Self {
        len: 0,
        prefix: [0; 4],
        tail: [0; 8],
    };

    /// Construct a view referencing `bytes`.
    ///
    /// # Safety
    /// If `bytes.len() > 12`, `bytes` must remain alive and immutable at the same memory
    /// address for as long as this [`StringView`] is dereferenced.
    #[inline]
    pub unsafe fn from_borrowed(bytes: &[u8]) -> Self {
        let len = bytes.len() as u32;
        let mut prefix = [0u8; 4];
        let p_len = bytes.len().min(4);
        prefix[..p_len].copy_from_slice(&bytes[..p_len]);

        let mut tail = [0u8; 8];
        if bytes.len() <= 12 {
            if bytes.len() > 4 {
                let t_len = bytes.len() - 4;
                tail[..t_len].copy_from_slice(&bytes[4..bytes.len()]);
            }
        } else {
            let ptr_val = bytes.as_ptr() as usize as u64;
            tail = ptr_val.to_le_bytes();
        }
        Self { len, prefix, tail }
    }

    /// Construct a view whose bytes (> 12) are copied into `arena`, or stored inline if `<= 12`.
    #[inline]
    pub fn from_arena(bytes: &[u8], arena: &mut ChunkArena) -> Self {
        if bytes.len() <= 12 {
            // SAFETY: bytes <= 12 are copied inline and do not retain the input pointer.
            unsafe { Self::from_borrowed(bytes) }
        } else {
            let stable_slice = arena.alloc_bytes(bytes);
            // SAFETY: ChunkArena pages never reallocate once allocated and live as long as the chunk.
            unsafe { Self::from_borrowed(stable_slice) }
        }
    }

    /// Returns `true` if all bytes live inline inside this 16-byte struct.
    #[inline]
    pub const fn is_inline(&self) -> bool {
        self.len <= 12
    }

    /// Return the 4-byte prefix as a big-endian `u32` for fast lexicographic pre-comparison.
    #[inline]
    pub const fn prefix_u32_be(&self) -> u32 {
        u32::from_be_bytes(self.prefix)
    }

    /// Borrow the underlying byte slice.
    ///
    /// # Safety
    /// If `!self.is_inline()`, the backing page or [`ChunkArena`] from which this view was
    /// constructed must still be alive.
    #[inline]
    pub unsafe fn as_bytes(&self) -> &[u8] {
        let len = self.len as usize;
        if len <= 4 {
            &self.prefix[..len]
        } else if len <= 12 {
            // SAFETY: `prefix` (4B) and `tail` (8B) are adjacent in `#[repr(C)]` `StringView`.
            let base = (&self.prefix as *const [u8; 4]).cast::<u8>();
            unsafe { slice::from_raw_parts(base, len) }
        } else {
            let ptr_val = u64::from_le_bytes(self.tail) as usize;
            let ptr = ptr_val as *const u8;
            unsafe { slice::from_raw_parts(ptr, len) }
        }
    }

    /// Fast equality check comparing length and 4-byte prefix before dereferencing any pointer.
    ///
    /// # Safety
    /// Same lifetime contract as [`StringView::as_bytes`].
    #[inline]
    pub unsafe fn eq_bytes(&self, other: &Self) -> bool {
        if self.len != other.len || self.prefix != other.prefix {
            return false;
        }
        if self.len <= 4 {
            return true;
        }
        if self.len <= 12 {
            return self.tail == other.tail;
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
        if self.len <= 4 && other.len <= 4 {
            return self.len.cmp(&other.len);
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
            .field("len", &self.len)
            .field("inline", &self.is_inline())
            .finish()
    }
}

// SAFETY: StringView carries either inline bytes or an immutable pointer into a page/arena owned
// by the task/chunk; moving a StringView across threads only happens when its backing arena moves.
unsafe impl Send for StringView {}
unsafe impl Sync for StringView {}

/// Chunk-scoped non-moving byte arena so pointers stored in [`StringView`] never dangle on push.
#[derive(Debug)]
pub struct ChunkArena {
    blocks: Vec<Vec<u8>>,
    block_size: usize,
}

impl Default for ChunkArena {
    fn default() -> Self {
        Self::new(64 * 1024)
    }
}

impl ChunkArena {
    /// Create a new arena with minimum block capacity `block_size`.
    pub fn new(block_size: usize) -> Self {
        Self {
            blocks: Vec::new(),
            block_size: block_size.max(4096),
        }
    }

    /// Clear all existing blocks while keeping the first block's capacity for reuse.
    pub fn reset(&mut self) {
        if let Some(mut first) = self.blocks.drain(..).next() {
            first.clear();
            self.blocks.push(first);
        }
    }

    /// Allocate a stable copy of `bytes` whose address remains valid until [`ChunkArena::reset`].
    pub fn alloc_bytes(&mut self, bytes: &[u8]) -> &[u8] {
        let need = bytes.len();
        let can_fit_current = self
            .blocks
            .last()
            .is_some_and(|b| b.capacity() - b.len() >= need);
        if !can_fit_current {
            let cap = self.block_size.max(need);
            self.blocks.push(Vec::with_capacity(cap));
        }
        let block = self
            .blocks
            .last_mut()
            .unwrap_or_else(|| unreachable!());
        let start = block.len();
        block.extend_from_slice(bytes);
        &block[start..start + need]
    }

    /// Total heap capacity currently owned by this arena in bytes.
    pub fn capacity_bytes(&self) -> usize {
        self.blocks.iter().map(Vec::capacity).sum()
    }
}
