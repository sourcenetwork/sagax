//! Chunk-scoped non-moving byte arena backing [`StringView`]s. The view type itself lives in
//! `sagax_core::vector` and is re-exported here under its old path.

use core::fmt;
use core::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use sagax_core::{Ledger, Result, SagaxError};

use crate::kept::{PAGE_MIN, PageBuf, PagePool};

pub use sagax_core::vector::StringView;

/// One block of an arena and how much of it is used.
struct Block {
    buf: PageBuf,
    used: usize,
}

/// Chunk-scoped non-moving byte arena. Its blocks come from a [`PagePool`], so with a ledger on
/// the pool every block is charged before it exists and a refusal is an error.
pub struct ChunkArena {
    blocks: Vec<Block>,
    block_size: usize,
    pool: PagePool,
    /// Idle bytes the pool keeps across `reset`; the owner of a lent pool decides retention.
    retain: usize,
    /// Optional shared flag set whenever this arena takes a block from its pool.
    grow_flag: Option<Arc<AtomicBool>>,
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
        Self::with_pool(block_size, PagePool::default(), 0)
    }

    /// Create an arena charging every backing block reservation to `ledger`.
    pub fn with_ledger(block_size: usize, ledger: Arc<dyn Ledger>) -> Self {
        Self::with_pool(block_size, PagePool::new(Some(ledger)), 0)
    }

    /// An arena over a pool lent by a run; see `RunMemory::lend_arena`.
    pub(crate) fn from_pool(pool: PagePool) -> Self {
        Self::with_pool(64 * 1024, pool, usize::MAX)
    }

    fn with_pool(block_size: usize, pool: PagePool, retain: usize) -> Self {
        Self {
            blocks: Vec::new(),
            block_size: block_size.max(PAGE_MIN),
            pool,
            retain,
            grow_flag: None,
        }
    }

    /// Attach a shared flag set whenever this arena takes a block from its pool.
    pub fn set_grow_flag(&mut self, flag: Arc<AtomicBool>) {
        self.grow_flag = Some(flag);
    }

    /// Return every block to the pool, keeping the capacity of the block list.
    pub(crate) fn release_blocks(&mut self) {
        for b in self.blocks.drain(..) {
            self.pool.give_back(b.buf);
        }
    }

    pub(crate) fn pool(&self) -> &PagePool {
        &self.pool
    }

    pub(crate) fn pool_mut(&mut self) -> &mut PagePool {
        &mut self.pool
    }

    /// Attach or replace the memory accounting [`Ledger`] on this arena.
    pub fn set_ledger(&mut self, ledger: Arc<dyn Ledger>) -> Result<()> {
        self.pool.rebind(&ledger)
    }

    /// Rebind the memory accounting [`Ledger`] on this arena without cloning when already bound.
    pub fn rebind_ledger(&mut self, ledger: &Arc<dyn Ledger>) -> Result<()> {
        self.pool.rebind(ledger)
    }

    /// Set the maximum idle bytes retained in the arena's pool across [`Self::reset`].
    pub fn set_retain(&mut self, retain: usize) {
        self.retain = retain;
    }

    /// Clear all blocks and release pooled buffers above `retain` bytes, returning the total bytes
    /// retained by this arena (kept first block plus idle pool bytes).
    pub fn trim_to(&mut self, retain: usize) -> usize {
        if self.blocks.is_empty() {
            self.pool.release_excess(retain);
            return self.pool.idle_bytes();
        }
        let first_len = self.blocks[0].buf.len_bytes();
        if first_len <= retain {
            for b in self.blocks.drain(1..) {
                self.pool.give_back(b.buf);
            }
            self.blocks[0].used = 0;
            self.pool.release_excess(retain - first_len);
            first_len + self.pool.idle_bytes()
        } else {
            for b in self.blocks.drain(..) {
                self.pool.give_back(b.buf);
            }
            self.pool.release_excess(retain);
            self.pool.idle_bytes()
        }
    }

    /// Clear all existing blocks while keeping the first block's capacity for reuse.
    pub fn reset(&mut self) {
        if self.blocks.is_empty() {
            return;
        }
        for b in self.blocks.drain(1..) {
            self.pool.give_back(b.buf);
        }
        self.blocks[0].used = 0;
        self.pool.release_excess(self.retain);
    }

    /// Allocate a stable copy of `bytes` whose address remains valid until [`ChunkArena::reset`],
    /// or the ledger's refusal.
    pub fn try_alloc_bytes(&mut self, bytes: &[u8]) -> Result<&[u8]> {
        let need = bytes.len();
        let fits = self
            .blocks
            .last()
            .is_some_and(|b| b.buf.len_bytes() - b.used >= need);
        if !fits {
            let buf = self.pool.take_page(self.block_size.max(need))?;
            self.blocks.push(Block { buf, used: 0 });
            if let Some(flag) = &self.grow_flag {
                flag.store(true, Ordering::Relaxed);
            }
        }
        let Some(block) = self.blocks.last_mut() else {
            return Err(SagaxError::Execution(
                "the arena has no block to write into".to_owned(),
            ));
        };
        let ptr = block.buf.write_at(block.used, bytes)?;
        block.used += need;
        // SAFETY: `write_at` initialized `need` bytes at `ptr` inside a page that never moves and
        // is not written again over this range until `reset` or drop; the slice borrows `self`,
        // so neither can happen while it lives.
        Ok(unsafe { std::slice::from_raw_parts(ptr, need) })
    }

    /// A view of `bytes`: stored inline when `<= 12` bytes, else copied into this arena. A value
    /// longer than 4 GiB, or a ledger refusal for the arena's block, is an error.
    #[inline]
    pub fn view(&mut self, bytes: &[u8]) -> Result<StringView> {
        if bytes.len() <= 12 {
            // SAFETY: bytes <= 12 are copied inline and do not retain the input pointer.
            Ok(unsafe { StringView::from_borrowed(bytes) })
        } else if bytes.len() > u32::MAX as usize {
            Err(SagaxError::Execution(
                "a value longer than 4 GiB cannot be kept by this query".to_owned(),
            ))
        } else {
            let stable_slice = self.try_alloc_bytes(bytes)?;
            // SAFETY: arena blocks never move once allocated and live until `reset`/`drop`.
            Ok(unsafe { StringView::from_borrowed(stable_slice) })
        }
    }

    /// Whether any byte was allocated since the last [`ChunkArena::reset`], so a view of this
    /// chunk may point into the arena.
    pub fn holds_bytes(&self) -> bool {
        self.blocks.iter().any(|b| b.used != 0)
    }

    /// Total heap capacity currently owned by this arena in bytes.
    pub fn capacity_bytes(&self) -> usize {
        self.blocks.iter().map(|b| b.buf.len_bytes()).sum()
    }
}

impl sagax_core::vector::ByteArena for ChunkArena {
    /// A block of at least `max(block_size, at_least)` bytes from the pool, charged to the ledger.
    /// It is marked fully used, so no later `view` places a value inside the region a vector
    /// function is filling.
    fn next_block(&mut self, at_least: usize) -> Result<(*mut u8, usize)> {
        let mut buf = self.pool.take_page(self.block_size.max(at_least))?;
        let cap = buf.len_bytes();
        let ptr = buf.region_mut(0, cap)?.as_mut_ptr();
        self.blocks.push(Block { buf, used: cap });
        if let Some(flag) = &self.grow_flag {
            flag.store(true, Ordering::Relaxed);
        }
        Ok((ptr, cap))
    }
}

#[cfg(test)]
mod span_tests {
    use super::StringView;

    fn bytes(v: StringView) -> [u8; 16] {
        // SAFETY: a view is 16 plain bytes; the padding of an inline view is zero.
        unsafe { core::mem::transmute(v) }
    }

    #[test]
    fn from_span_equals_from_borrowed_at_every_length_and_position() {
        let data: Vec<u8> = (1..=60u8).collect();
        for start in 0..=data.len() {
            for len in 0..=40.min(data.len() - start) {
                let slice = &data[start..start + len];
                // SAFETY: `data` outlives both views.
                let (a, b) = unsafe {
                    (
                        StringView::from_borrowed(slice),
                        StringView::from_span(&data, start, start + len),
                    )
                };
                assert_eq!(bytes(a), bytes(b), "start {start} len {len}");
            }
        }
    }

    #[test]
    fn from_span_unclamped_equals_from_span_including_the_end_of_the_data() {
        for dl in 0..=34usize {
            let data: Vec<u8> = (0..dl).map(|i| (i as u8).wrapping_mul(53) | 1).collect();
            for start in 0..=dl {
                for end in start..=dl {
                    // SAFETY: `data` outlives both views; `start <= end <= data.len()`.
                    let (a, b) = unsafe {
                        (
                            StringView::from_borrowed(&data[start..end]),
                            StringView::from_span_unclamped(&data, start, end),
                        )
                    };
                    assert_eq!(bytes(a), bytes(b), "len {dl} span {start}..{end}");
                }
            }
        }
    }

    #[test]
    fn from_span_clamps_offsets_into_the_data() {
        let data = [7u8; 20];
        // SAFETY: `data` outlives the views.
        unsafe {
            assert_eq!(StringView::from_span(&data, 5, 500).len(), 15);
            assert_eq!(StringView::from_span(&data, 500, 900).len(), 0);
            assert_eq!(StringView::from_span(&data, 9, 3).len(), 0);
            assert_eq!(StringView::from_span(&data, usize::MAX, 4).len(), 0);
        }
    }
}
