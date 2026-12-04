//! 16-byte German-style string and byte views with 4-byte prefix inline optimization.
//!
//! Layout (`#[repr(C)]`, exactly 16 bytes, alignment 8):
//! - `len: u32`: byte length of the value.
//! - `payload`: union of:
//!   - `inline_bytes: [u8; 12]` when `len <= 12`.
//!   - `outline: { prefix: [u8; 4], ptr: *const u8 }` when `len > 12`.

use core::cmp::Ordering;
use core::fmt;
use core::slice;
use std::sync::Arc;

use sagax_core::{Ledger, MemoryGrant, Result};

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
    /// dereferenced only while the host keeps the page (contract P, [`crate::input::RowPage`]):
    /// every holder that outlives it copies the bytes first.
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

    /// Construct a view whose bytes (> 12) are copied into `arena`, or stored inline if `<= 12`.
    #[inline]
    pub fn from_arena(bytes: &[u8], arena: &mut ChunkArena) -> Self {
        if bytes.len() <= 12 {
            // SAFETY: bytes <= 12 are copied inline and do not retain the input pointer.
            unsafe { Self::from_borrowed(bytes) }
        } else {
            let capped = &bytes[..bytes.len().min(u32::MAX as usize)];
            let stable_slice = arena.alloc_bytes(capped);
            // SAFETY: ChunkArena blocks never reallocate once allocated and live until `reset`/`drop`.
            unsafe { Self::from_borrowed(stable_slice) }
        }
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
    /// If `!self.is_inline()`, the backing page or [`ChunkArena`] from which this view was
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

/// Chunk-scoped non-moving byte arena with optional host [`Ledger`] accounting.
pub struct ChunkArena {
    blocks: Vec<Vec<u8>>,
    block_size: usize,
    ledger: Option<Arc<dyn Ledger>>,
    grants: Vec<MemoryGrant<Arc<dyn Ledger>>>,
}

impl fmt::Debug for ChunkArena {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChunkArena")
            .field("blocks", &self.blocks.len())
            .field("block_size", &self.block_size)
            .field("capacity_bytes", &self.capacity_bytes())
            .finish()
    }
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
            ledger: None,
            grants: Vec::new(),
        }
    }

    /// Create an arena charging every backing block reservation to `ledger`.
    pub fn with_ledger(block_size: usize, ledger: Arc<dyn Ledger>) -> Self {
        Self {
            blocks: Vec::new(),
            block_size: block_size.max(4096),
            ledger: Some(ledger),
            grants: Vec::new(),
        }
    }

    /// Attach or replace the memory accounting [`Ledger`] on this arena.
    pub fn set_ledger(&mut self, ledger: Arc<dyn Ledger>) -> Result<()> {
        let cur_cap = self.capacity_bytes();
        self.grants.clear();
        if cur_cap > 0 {
            self.grants
                .push(MemoryGrant::try_new(Arc::clone(&ledger), cur_cap)?);
        }
        self.ledger = Some(ledger);
        Ok(())
    }

    /// Clear all existing blocks while keeping the first block's capacity for reuse.
    pub fn reset(&mut self) {
        if let Some(mut first) = { self.blocks.drain(..).next() } {
            first.clear();
            let cap = first.capacity();
            self.blocks.push(first);
            if self.grants.len() > 1 {
                self.grants.truncate(1);
                if let Some(g) = self.grants.first_mut()
                    && g.bytes() > cap
                {
                    let excess = g.bytes() - cap;
                    g.shrink(excess);
                }
            }
        } else {
            self.grants.clear();
        }
    }

    /// Try to allocate a stable copy of `bytes` while charging the attached [`Ledger`].
    pub fn try_alloc_bytes(&mut self, bytes: &[u8]) -> Result<&[u8]> {
        let need = bytes.len();
        let can_fit_current = self
            .blocks
            .last()
            .is_some_and(|b| b.capacity() - b.len() >= need);
        if !can_fit_current {
            let cap = self.block_size.max(need);
            if let Some(ledger) = &self.ledger {
                self.grants
                    .push(MemoryGrant::try_new(Arc::clone(ledger), cap)?);
            }
            self.blocks.push(Vec::with_capacity(cap));
        }
        let block = self.blocks.last_mut().unwrap_or_else(|| unreachable!());
        let start = block.len();
        block.extend_from_slice(bytes);
        Ok(&block[start..start + need])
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
            if let Some(ledger) = &self.ledger
                && let Ok(g) = MemoryGrant::try_new(Arc::clone(ledger), cap)
            {
                self.grants.push(g);
            }
            self.blocks.push(Vec::with_capacity(cap));
        }
        let block = self.blocks.last_mut().unwrap_or_else(|| unreachable!());
        let start = block.len();
        block.extend_from_slice(bytes);
        &block[start..start + need]
    }

    /// Total heap capacity currently owned by this arena in bytes.
    pub fn capacity_bytes(&self) -> usize {
        self.blocks.iter().map(Vec::capacity).sum()
    }
}
