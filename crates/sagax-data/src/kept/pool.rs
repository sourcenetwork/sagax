//! [`PagePool`] and [`RunMemory`]: size-classed, ledger-charged buffers reused across runs.
//!
//! Invariant P1: a pool's `charged` equals the bytes of every buffer it created and has not
//! freed, whether the buffer is idle in the pool or out with the run. Invariant P2: the ledger is
//! written only on a pool miss, for an exact buffer, when idle buffers beyond the retention are
//! released at the end of a run or after a ledger refusal, when a pool changes ledger, and at
//! drop. No lock is taken and no thread is started.

use std::mem::size_of;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use sagax_core::{Ledger, Result, SagaxError};

use crate::string_view::ChunkArena;

/// Smallest pooled buffer in bytes.
pub const PAGE_MIN: usize = 4 * 1024;
/// Largest pooled buffer in bytes; a larger request is an exact buffer that is never pooled.
pub const PAGE_MAX: usize = 1024 * 1024;

/// An 8-byte aligned buffer that never moves or reallocates once created. Its bytes start
/// zeroed (the allocator hands out zeroed memory, which costs no pass over a large buffer) and a
/// buffer reused from the pool keeps its earlier bytes, so every byte is always initialized.
/// [`PageBuf::write_at`] and [`PageBuf::fill_exact`] write by raw pointer; [`PageBuf::region`] and
/// [`PageBuf::region_mut`] hand out slices, each covering one checked range. A slice stays valid
/// while no `region_mut` or write overlaps its range, which `&mut self` enforces for a live
/// shared borrow and the caller for a view kept past the borrow (a string view over the heap is
/// only ever over bytes that are never written again).
#[derive(Debug)]
pub struct PageBuf {
    /// Holds the allocation only; its length stays 0, so a slice over the page is only ever one of
    /// the checked ranges above.
    words: Vec<u64>,
    bytes: usize,
    pooled: bool,
    /// The pool that created it, so a page of another pool is refused on return.
    owner: u64,
}

impl PageBuf {
    /// Length in bytes (a multiple of 8).
    pub fn len_bytes(&self) -> usize {
        self.bytes
    }

    /// Address of the first byte, for identity checks.
    pub fn as_ptr(&self) -> *const u8 {
        self.words.as_ptr().cast::<u8>()
    }

    /// Fill a buffer from `src` when `src` covers it up to the 7 bytes of rounding: the tail is
    /// zeroed. Any other length is an error.
    pub fn fill_exact(&mut self, src: &[u8]) -> Result<()> {
        if src.len() > self.bytes || self.bytes - src.len() >= 8 {
            return Err(SagaxError::Execution(
                "a value does not fit the memory page it was given".to_owned(),
            ));
        }
        // SAFETY: `src.len() <= bytes <= capacity * 8`; the destination is the allocation reached
        // through the Vec's own pointer, and `src` is a separate live slice.
        unsafe {
            let dst = self.words.as_mut_ptr().cast::<u8>();
            std::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len());
            std::ptr::write_bytes(dst.add(src.len()), 0, self.bytes - src.len());
        }
        Ok(())
    }

    /// Zero the first `len` bytes, the part of a reused page that must start clear; a length past
    /// the end is an error.
    pub fn zero_prefix(&mut self, len: usize) -> Result<()> {
        self.region_mut(0, len).map(|b| b.fill(0))
    }

    fn checked_range(&self, at: usize, len: usize) -> Result<()> {
        at.checked_add(len)
            .filter(|&e| e <= self.bytes)
            .map(|_| ())
            .ok_or_else(|| {
                SagaxError::Execution(
                    "a value does not fit the memory page it was given".to_owned(),
                )
            })
    }

    /// Borrow `len` bytes at `at`; a range past the end is an error. The slice covers only that range, so a later write elsewhere in the page does
    /// not invalidate it.
    pub fn region(&self, at: usize, len: usize) -> Result<&[u8]> {
        self.checked_range(at, len)?;
        // SAFETY: the range lies inside the allocation and every byte is initialized; a
        // `&mut` over this range needs `&mut self`, which cannot coexist with this borrow.
        Ok(unsafe { std::slice::from_raw_parts(self.words.as_ptr().cast::<u8>().add(at), len) })
    }

    /// Borrow `len` bytes at `at` for writing. Views handed out earlier by
    /// [`PageBuf::write_at`] or [`PageBuf::region`] cover other ranges and stay valid as long as
    /// the caller keeps this range off them.
    pub fn region_mut(&mut self, at: usize, len: usize) -> Result<&mut [u8]> {
        self.checked_range(at, len)?;
        // SAFETY: as in `region`; the pointer comes from the Vec's allocation pointer and the
        // slice spans only the checked range.
        Ok(unsafe {
            std::slice::from_raw_parts_mut(self.words.as_mut_ptr().cast::<u8>().add(at), len)
        })
    }

    /// Read `N` bytes at `at` without a bounds check.
    ///
    /// # Safety
    /// `at + N` must not pass [`PageBuf::len_bytes`]; the caller checked the range once for a
    /// whole page or chunk.
    pub(super) unsafe fn read_array<const N: usize>(&self, at: usize) -> [u8; N] {
        // SAFETY: the range lies inside the allocation (the caller's contract), every byte is
        // initialized, and an unaligned read of `N` bytes has no alignment requirement.
        unsafe {
            std::ptr::read_unaligned(self.words.as_ptr().cast::<u8>().add(at).cast::<[u8; N]>())
        }
    }

    /// Copy `src` to byte offset `at` and return the address of the copy, which stays valid until
    /// the buffer is dropped. A write past the end is an error.
    pub fn write_at(&mut self, at: usize, src: &[u8]) -> Result<*const u8> {
        let end = at.checked_add(src.len()).filter(|&e| e <= self.bytes);
        let Some(_) = end else {
            return Err(SagaxError::Execution(
                "a value does not fit the memory page it was given".to_owned(),
            ));
        };
        // SAFETY: `at + src.len() <= bytes <= capacity * 8`, so the destination lies inside the
        // allocation; `src` is a separate live slice, so the ranges cannot overlap. The pointer
        // comes from the Vec's own allocation pointer, never from a reference over the page.
        unsafe {
            let dst = self.words.as_mut_ptr().cast::<u8>().add(at);
            std::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len());
            Ok(dst)
        }
    }
}

/// An empty `Vec` with room for `words` zeroed words, or `None` when the allocation fails.
fn zeroed_words(words: usize) -> Option<Vec<u64>> {
    if words == 0 {
        return Some(Vec::new());
    }
    let layout = std::alloc::Layout::array::<u64>(words).ok()?;
    // SAFETY: the layout has a non-zero size. The pointer is checked for null, then handed to a
    // `Vec` of length 0 and the same capacity and alignment, so the `Vec` frees it with the layout
    // it was allocated with; its length stays 0, so no element is claimed.
    unsafe {
        let ptr = std::alloc::alloc_zeroed(layout).cast::<u64>();
        (!ptr.is_null()).then(|| Vec::from_raw_parts(ptr, 0, words))
    }
}

fn class_of(min_bytes: usize) -> usize {
    min_bytes.max(PAGE_MIN).next_power_of_two()
}

/// The size of the buffer [`PagePool::take_page`] returns for `min_bytes`: a power of two class,
/// or `min_bytes` rounded up to 8 above [`PAGE_MAX`].
pub(crate) fn page_size_for(min_bytes: usize) -> usize {
    if min_bytes > PAGE_MAX {
        min_bytes.saturating_add(7) & !7
    } else {
        class_of(min_bytes)
    }
}

fn out_of_balance() -> SagaxError {
    SagaxError::Execution("memory accounting is out of balance".to_owned())
}

fn alloc_failed(bytes: usize) -> SagaxError {
    SagaxError::Execution(format!(
        "the system could not allocate {bytes} bytes for this query"
    ))
}

fn too_large() -> SagaxError {
    SagaxError::Execution("a requested memory size is too large".to_owned())
}

fn lent_out() -> SagaxError {
    SagaxError::Execution(
        "the run memory is in use and cannot be used until it is returned".to_owned(),
    )
}

/// Free buffers by size class, with the bytes charged for every buffer the pool created.
#[derive(Default)]
pub struct PagePool {
    free: Vec<PageBuf>,
    charged: usize,
    idle: usize,
    ledger: Option<Arc<dyn Ledger>>,
    /// Identity stamped on every buffer this pool creates; 0 until the first one, so a pool that
    /// never allocates (the placeholder left while an arena is lent) touches no shared counter.
    id: u64,
    /// Charged bytes of buffers out with the run while this pool's arena is lent: they stay
    /// charged if the lent arena is dropped instead of reclaimed.
    lent_out: usize,
}

static NEXT_POOL_ID: AtomicU64 = AtomicU64::new(1);

impl std::fmt::Debug for PagePool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PagePool")
            .field("idle", &self.idle)
            .field("charged", &self.charged)
            .finish()
    }
}

impl PagePool {
    /// A pool charging `ledger`, or an unaccounted pool when `None`.
    pub fn new(ledger: Option<Arc<dyn Ledger>>) -> Self {
        Self {
            free: Vec::new(),
            charged: 0,
            idle: 0,
            ledger,
            id: 0,
            lent_out: 0,
        }
    }

    /// Bytes charged for every buffer created and not yet freed.
    pub fn charged(&self) -> usize {
        self.charged
    }

    /// Bytes of buffers idle in the pool.
    pub fn idle_bytes(&self) -> usize {
        self.idle
    }

    fn reserve(&self, bytes: usize) -> Result<()> {
        match &self.ledger {
            Some(l) => l.try_reserve(bytes),
            None => Ok(()),
        }
    }

    /// Reserve `bytes`; when the ledger refuses while buffers sit idle in the pool, free them and
    /// ask once more, since idle buffers are the pool's own and nothing else can use them.
    fn reserve_or_trim(&mut self, bytes: usize) -> Result<()> {
        match self.reserve(bytes) {
            Err(SagaxError::MemoryBudgetExceeded { .. }) if self.idle > 0 => {
                self.release_excess(0);
                self.reserve(bytes)
            }
            r => r,
        }
    }

    fn release(&self, bytes: usize) {
        if bytes > 0
            && let Some(l) = &self.ledger
        {
            l.release(bytes);
        }
    }

    /// Drop `bytes` from the charge and release them; a charge smaller than `bytes` means the
    /// caller returned something this pool never created, which is an error, not a wrap.
    fn uncharge(&mut self, bytes: usize) -> Result<()> {
        self.charged = self.charged.checked_sub(bytes).ok_or_else(out_of_balance)?;
        self.release(bytes);
        Ok(())
    }

    fn allocate(&mut self, bytes: usize, pooled: bool) -> Result<PageBuf> {
        self.reserve_or_trim(bytes)?;
        let Some(words) = zeroed_words(bytes / 8) else {
            self.release(bytes);
            return Err(alloc_failed(bytes));
        };
        if self.id == 0 {
            self.id = NEXT_POOL_ID.fetch_add(1, Ordering::Relaxed);
        }
        self.charged += bytes;
        Ok(PageBuf {
            words,
            bytes,
            pooled,
            owner: self.id,
        })
    }

    /// Whether the ledger would grant `bytes` more now, idle buffers counted as free since a
    /// refusal frees them. A read of the ledger: nothing is reserved or allocated.
    pub fn would_fit(&self, bytes: usize) -> bool {
        match &self.ledger {
            Some(l) => l.limit_bytes().is_none_or(|limit| {
                l.used_bytes()
                    .saturating_sub(self.idle)
                    .saturating_add(bytes)
                    <= limit
            }),
            None => true,
        }
    }

    /// A buffer of at least `min_bytes`, rounded up to a power of two class. An idle buffer of
    /// the class is reused and already charged; a miss charges the ledger first. Above
    /// [`PAGE_MAX`] this is [`PagePool::take_exact`].
    pub fn take_page(&mut self, min_bytes: usize) -> Result<PageBuf> {
        if min_bytes > PAGE_MAX {
            return self.take_exact(min_bytes);
        }
        let class = class_of(min_bytes);
        if let Some(i) = self.free.iter().rposition(|p| p.len_bytes() == class) {
            self.idle -= class;
            return Ok(self.free.swap_remove(i));
        }
        self.allocate(class, true)
    }

    /// A buffer of exactly `bytes` rounded up to 8, charged first and never pooled. A ledger
    /// refusal is returned as the error.
    pub fn take_exact(&mut self, bytes: usize) -> Result<PageBuf> {
        let rounded = bytes.checked_add(7).ok_or_else(too_large)? & !7;
        self.allocate(rounded, false)
    }

    /// Return a buffer: a pooled one goes idle with no ledger write, an exact one is freed and
    /// its charge released. A buffer this pool did not create is an error: an exact one whose
    /// charge is missing, or a pooled one that would put more idle bytes than the pool charged.
    pub fn give_page(&mut self, p: PageBuf) -> Result<()> {
        if p.owner != self.id {
            return Err(SagaxError::Execution(
                "a memory page was returned to a pool that did not create it".to_owned(),
            ));
        }
        if p.pooled {
            if self.idle.saturating_add(p.len_bytes()) > self.charged {
                return Err(out_of_balance());
            }
            self.idle += p.len_bytes();
            self.free.push(p);
            Ok(())
        } else {
            self.uncharge(p.len_bytes())
        }
    }

    /// `give_page` for a buffer this pool created, as an arena's blocks are: the charge covers it,
    /// so no error is possible.
    pub(crate) fn give_back(&mut self, p: PageBuf) {
        if p.pooled {
            self.idle += p.len_bytes();
            self.free.push(p);
        } else {
            let bytes = p.len_bytes();
            debug_assert!(self.charged >= bytes);
            self.charged = self.charged.saturating_sub(bytes);
            self.release(bytes);
        }
    }

    /// Free idle buffers, newest first, until at most `retain` bytes stay idle, with one ledger
    /// release. [`PagePool::give_page`] keeps idle bytes within the charge, so it cannot underflow.
    pub fn release_excess(&mut self, retain: usize) {
        let mut freed = 0;
        while self.idle > retain
            && let Some(p) = self.free.pop()
        {
            let bytes = p.len_bytes();
            self.idle -= bytes;
            freed += bytes;
        }
        debug_assert!(self.charged >= freed);
        self.charged = self.charged.saturating_sub(freed);
        self.release(freed);
    }

    /// Move the pool to `ledger`: idle buffers are freed and released to the old ledger, and
    /// buffers still out are reserved on the new one before the old one is released. On a
    /// refusal the pool keeps its old ledger. Binding the ledger it already has does nothing and
    /// touches no shared state.
    pub fn rebind(&mut self, ledger: &Arc<dyn Ledger>) -> Result<()> {
        if self
            .ledger
            .as_ref()
            .is_some_and(|l| std::ptr::addr_eq(Arc::as_ptr(l), Arc::as_ptr(ledger)))
        {
            return Ok(());
        }
        let out = self
            .charged
            .checked_sub(self.idle)
            .ok_or_else(out_of_balance)?;
        ledger.try_reserve(out)?;
        self.free.clear();
        self.idle = 0;
        self.release(self.charged);
        self.charged = out;
        self.ledger = Some(Arc::clone(ledger));
        Ok(())
    }
}

impl Drop for PagePool {
    fn drop(&mut self) {
        self.release(self.charged.saturating_sub(self.lent_out));
    }
}

/// A vector whose capacity is charged through [`RunMemory::reserve_vec`], remembering how many
/// bytes that was so [`RunMemory::release_vec`] releases exactly them.
#[derive(Debug)]
pub struct ChargedVec<T> {
    v: Vec<T>,
    charged: usize,
}

impl<T> Default for ChargedVec<T> {
    fn default() -> Self {
        Self {
            v: Vec::new(),
            charged: 0,
        }
    }
}

impl<T> ChargedVec<T> {
    /// The elements.
    pub fn as_slice(&self) -> &[T] {
        &self.v
    }

    /// The elements, mutable.
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.v
    }

    /// Number of elements.
    pub fn len(&self) -> usize {
        self.v.len()
    }

    /// Whether there are no elements.
    pub fn is_empty(&self) -> bool {
        self.v.is_empty()
    }

    /// Drop every element, keeping the charged capacity.
    pub fn clear(&mut self) {
        self.v.clear();
    }

    /// Whether one more element fits the charged capacity.
    pub fn has_room(&self) -> bool {
        self.v.len() < self.v.capacity()
    }

    /// Remove and return the last element.
    pub fn pop(&mut self) -> Option<T> {
        self.v.pop()
    }

    /// Shorten to `len` elements, keeping the charged capacity.
    pub fn truncate(&mut self, len: usize) {
        self.v.truncate(len);
    }

    /// Append `xs` if the charged capacity has room for all of it, else change nothing and return
    /// `false` so the caller reserves first.
    pub fn extend_within(&mut self, xs: &[T]) -> bool
    where
        T: Copy,
    {
        if self.v.capacity() - self.v.len() < xs.len() {
            return false;
        }
        self.v.extend_from_slice(xs);
        true
    }

    /// Set the length to `len` within the charged capacity, filling with `x`; `false` and no
    /// change when `len` exceeds it.
    pub fn resize_within(&mut self, len: usize, x: T) -> bool
    where
        T: Clone,
    {
        if len > self.v.capacity() {
            return false;
        }
        self.v.resize(len, x);
        true
    }

    /// Append `x` if the charged capacity has room, else hand it back so the caller reserves
    /// first. It never grows the vector.
    pub fn push(&mut self, x: T) -> std::result::Result<(), T> {
        if self.v.len() < self.v.capacity() {
            self.v.push(x);
            Ok(())
        } else {
            Err(x)
        }
    }
}

/// A run's memory: a [`ChunkArena`] over a [`PagePool`], plus the bytes currently out with the
/// run. Lives in the worker scratch, so idle pages survive from one run to the next.
pub struct RunMemory {
    arena: ChunkArena,
    held: usize,
    lent: bool,
    /// The ledger the pool charges and the pool's identity as of the last lend, kept so the
    /// charge of buffers still out can be carried over if a lent arena is dropped.
    ledger: Option<Arc<dyn Ledger>>,
    pool_id: u64,
}

impl Default for RunMemory {
    fn default() -> Self {
        Self {
            arena: ChunkArena::from_pool(PagePool::default()),
            held: 0,
            lent: false,
            ledger: None,
            pool_id: 0,
        }
    }
}

impl std::fmt::Debug for RunMemory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RunMemory")
            .field("arena", &self.arena)
            .field("held", &self.held)
            .field("lent", &self.lent)
            .finish()
    }
}

impl Drop for RunMemory {
    fn drop(&mut self) {
        self.forget_lost_arena();
    }
}

impl RunMemory {
    /// Start a run under `ledger`. A pool last used with another ledger releases its idle pages
    /// to that one (one write) and moves buffers still out onto the new one. The ledger is cloned
    /// only when it changes.
    pub fn bind(&mut self, ledger: &Arc<dyn Ledger>) -> Result<()> {
        self.forget_lost_arena();
        self.arena.pool_mut().rebind(ledger)?;
        if !self
            .ledger
            .as_ref()
            .is_some_and(|l| std::ptr::addr_eq(Arc::as_ptr(l), Arc::as_ptr(ledger)))
        {
            self.ledger = Some(Arc::clone(ledger));
        }
        Ok(())
    }

    /// An arena dropped while lent released its own blocks and idle pages with its pool; the
    /// buffers still out stay charged, so start over with a pool that carries exactly that
    /// charge and the identity of the lost pool, and returns them as before.
    fn forget_lost_arena(&mut self) {
        if std::mem::take(&mut self.lent) {
            let mut pool = PagePool::new(self.ledger.clone());
            pool.charged = self.held;
            pool.id = self.pool_id;
            self.arena = ChunkArena::from_pool(pool);
        }
    }

    fn pool_mut(&mut self) -> Result<&mut PagePool> {
        if self.lent {
            return Err(lent_out());
        }
        Ok(self.arena.pool_mut())
    }

    /// Bytes currently out with the run.
    pub fn held(&self) -> usize {
        self.held
    }

    /// The pool, for inspection. While the arena is lent this is an empty placeholder.
    pub fn pool(&self) -> &PagePool {
        self.arena.pool()
    }

    /// Whether the ledger would grant `bytes` more now, without reserving anything.
    pub fn would_fit(&self, bytes: usize) -> bool {
        self.pool().would_fit(bytes)
    }

    /// A page of at least `min_bytes`: the pool first (already charged), else the ledger is
    /// charged and one is allocated.
    pub fn take_page(&mut self, min_bytes: usize) -> Result<PageBuf> {
        let p = self.pool_mut()?.take_page(min_bytes)?;
        self.held += p.len_bytes();
        Ok(p)
    }

    /// One large value's buffer of exactly `bytes` rounded up to 8, never pooled. A ledger
    /// refusal is the error.
    pub fn take_exact(&mut self, bytes: usize) -> Result<PageBuf> {
        let p = self.pool_mut()?.take_exact(bytes)?;
        self.held += p.len_bytes();
        Ok(p)
    }

    /// Give a page back: pooled with no ledger write, or released when it was exact.
    pub fn give_page(&mut self, p: PageBuf) -> Result<()> {
        let bytes = p.len_bytes();
        self.pool_mut()?.give_page(p)?;
        self.held = self.held.saturating_sub(bytes);
        Ok(())
    }

    /// Make room for `extra` more elements in `v`, charging the capacity delta before the vector
    /// grows. Pair with [`RunMemory::release_vec`].
    pub fn reserve_vec<T>(&mut self, v: &mut ChargedVec<T>, extra: usize) -> Result<()> {
        let need = v.v.len().checked_add(extra).ok_or_else(too_large)?;
        if need <= v.v.capacity() {
            return Ok(());
        }
        let delta = (need - v.v.capacity())
            .checked_mul(size_of::<T>())
            .ok_or_else(too_large)?;
        let pool = self.pool_mut()?;
        pool.reserve_or_trim(delta)?;
        if v.v.try_reserve_exact(need - v.v.len()).is_err() {
            pool.release(delta);
            return Err(alloc_failed(delta));
        }
        pool.charged += delta;
        v.charged += delta;
        self.held += delta;
        Ok(())
    }

    /// Drop a vector grown with [`RunMemory::reserve_vec`] and release the bytes charged for it.
    pub fn release_vec<T>(&mut self, v: ChargedVec<T>) -> Result<()> {
        let bytes = v.charged;
        drop(v);
        self.pool_mut()?.uncharge(bytes)?;
        self.held = self.held.saturating_sub(bytes);
        Ok(())
    }

    /// End a run: buffers still out are written off (their charge released), and idle pages
    /// beyond `retain` bytes are freed, in one ledger release.
    pub fn end_run(&mut self, retain: usize) {
        self.forget_lost_arena();
        let lost = std::mem::take(&mut self.held);
        let pool = self.arena.pool_mut();
        // A write-off beyond the charge cannot happen while `held` only counts buffers this
        // pool created; the clamp keeps a broken count from wrapping the charge.
        let lost = lost.min(pool.charged.saturating_sub(pool.idle));
        pool.charged -= lost;
        pool.release(lost);
        pool.release_excess(retain);
    }

    /// Lend the run's arena: it takes its blocks from this run's pool and charges the run's
    /// ledger, and no ledger or shared state is touched to lend it. Hand it back with
    /// [`RunMemory::reclaim_arena`]. Page calls fail while it is lent.
    pub fn lend_arena(&mut self) -> Result<ChunkArena> {
        if self.lent {
            return Err(lent_out());
        }
        self.lent = true;
        let pool = self.arena.pool_mut();
        pool.lent_out = self.held;
        self.pool_id = pool.id;
        Ok(std::mem::take(&mut self.arena))
    }

    /// Take back a lent arena with every block it used returned to the pool, keeping the
    /// capacity of its block list. An arena that was not lent from here is an error. An arena
    /// dropped instead of reclaimed releases its own charge, not the buffers still out with the run, which the next bind or end of run settles.
    pub fn reclaim_arena(&mut self, mut arena: ChunkArena) -> Result<()> {
        if !self.lent {
            return Err(SagaxError::Execution(
                "the arena was not lent by this run memory".to_owned(),
            ));
        }
        arena.release_blocks();
        arena.pool_mut().lent_out = 0;
        self.arena = arena;
        self.lent = false;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use sagax_core::{CappedLedger, UnlimitedLedger};

    use super::*;

    /// Counts ledger calls and tracks the live bytes.
    #[derive(Default)]
    struct Counting {
        calls: AtomicUsize,
        used: AtomicUsize,
        limit: Option<usize>,
    }

    impl Ledger for Counting {
        fn try_reserve(&self, bytes: usize) -> Result<()> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let used = self.used.load(Ordering::Relaxed);
            if self.limit.is_some_and(|l| used + bytes > l) {
                return Err(SagaxError::MemoryBudgetExceeded {
                    requested: bytes,
                    available: self.limit.map_or(0, |l| l.saturating_sub(used)),
                });
            }
            self.used.fetch_add(bytes, Ordering::Relaxed);
            Ok(())
        }

        fn release(&self, bytes: usize) {
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.used.fetch_sub(bytes, Ordering::Relaxed);
        }

        fn used_bytes(&self) -> usize {
            self.used.load(Ordering::Relaxed)
        }
    }

    fn counting(limit: Option<usize>) -> Arc<Counting> {
        Arc::new(Counting {
            limit,
            ..Counting::default()
        })
    }

    fn as_ledger(c: &Arc<Counting>) -> Arc<dyn Ledger> {
        Arc::clone(c) as Arc<dyn Ledger>
    }

    fn bound(c: &Arc<Counting>) -> RunMemory {
        let mut mem = RunMemory::default();
        mem.bind(&as_ledger(c)).unwrap();
        mem
    }

    const LONG: &[u8] = b"a value well past the twelve byte inline limit";
    static BIG: [u8; 40_000] = [7; 40_000];

    /// One run's worth of arena work as the driver does it: every chunk lends the arena, stores
    /// `rows` long values plus three that together span several blocks, and hands it back.
    fn run(mem: &mut RunMemory, chunks: usize, rows: usize) {
        for _ in 0..chunks {
            let mut arena = mem.lend_arena().unwrap();
            for _ in 0..rows {
                arena.view(LONG).unwrap();
            }
            for _ in 0..3 {
                arena.view(&BIG).unwrap();
            }
            mem.reclaim_arena(arena).unwrap();
        }
        mem.end_run(usize::MAX);
    }

    #[test]
    fn a_new_buffer_is_readable_and_zero_prefix_clears_only_the_prefix() {
        let mut mem = bound(&counting(None));
        let mut b = mem.take_page(PAGE_MIN).unwrap();
        assert!(b.region(0, PAGE_MIN).unwrap().iter().all(|&x| x == 0));
        b.region_mut(0, 16).unwrap().fill(7);
        b.zero_prefix(8).unwrap();
        assert_eq!(b.region(0, 16).unwrap(), [[0u8; 8], [7u8; 8]].concat());
        assert!(b.zero_prefix(PAGE_MIN + 1).is_err());
        mem.give_page(b).unwrap();
    }

    #[test]
    fn warm_run_ledger_calls_do_not_grow_with_rows_or_chunks() {
        let c = counting(None);
        let mut mem = bound(&c);
        run(&mut mem, 1, 1_000);
        let warm = |mem: &mut RunMemory, chunks, rows| {
            let before = c.calls.load(Ordering::Relaxed);
            run(mem, chunks, rows);
            c.calls.load(Ordering::Relaxed) - before
        };
        assert_eq!(warm(&mut mem, 1, 4), 0);
        assert_eq!(warm(&mut mem, 50, 1_000), 0);
        assert!(c.used_bytes() > 0);
    }

    #[test]
    fn recycled_run_reuses_pages_and_asks_the_ledger_for_nothing() {
        let c = counting(None);
        let mut mem = bound(&c);
        let a = mem.take_page(10_000).unwrap();
        assert_eq!(a.len_bytes(), 16 * 1024);
        let ptr = a.as_ptr();
        mem.give_page(a).unwrap();
        mem.end_run(usize::MAX);
        let (calls, used) = (c.calls.load(Ordering::Relaxed), c.used_bytes());
        let b = mem.take_page(9_000).unwrap();
        assert_eq!(b.as_ptr(), ptr);
        mem.give_page(b).unwrap();
        mem.end_run(usize::MAX);
        assert_eq!(c.calls.load(Ordering::Relaxed), calls);
        assert_eq!(c.used_bytes(), used);
    }

    #[test]
    fn end_run_releases_only_the_excess_above_retention_in_one_call() {
        let c = counting(None);
        let mut mem = bound(&c);
        let pages: Vec<_> = (0..4).map(|_| mem.take_page(PAGE_MIN).unwrap()).collect();
        pages.into_iter().for_each(|p| mem.give_page(p).unwrap());
        let calls = c.calls.load(Ordering::Relaxed);
        mem.end_run(2 * PAGE_MIN);
        assert_eq!(c.calls.load(Ordering::Relaxed), calls + 1);
        assert_eq!(c.used_bytes(), 2 * PAGE_MIN);
        assert_eq!(mem.pool().charged(), 2 * PAGE_MIN);
        drop(mem);
        assert_eq!(c.used_bytes(), 0);
    }

    #[test]
    fn a_run_under_another_ledger_charges_that_ledger() {
        let (old, new) = (counting(None), counting(None));
        let mut mem = bound(&old);
        let p = mem.take_page(PAGE_MIN).unwrap();
        mem.give_page(p).unwrap();
        mem.end_run(usize::MAX);
        assert_eq!(old.used_bytes(), PAGE_MIN);
        mem.bind(&as_ledger(&new)).unwrap();
        assert_eq!(old.used_bytes(), 0);
        let p = mem.take_page(PAGE_MIN).unwrap();
        assert_eq!(new.used_bytes(), PAGE_MIN);
        assert_eq!(old.used_bytes(), 0);
        mem.give_page(p).unwrap();
        drop(mem);
        assert_eq!(new.used_bytes(), 0);
    }

    #[test]
    fn take_exact_returns_the_asked_size_or_the_ledger_refusal() {
        let c = counting(Some(100));
        let mut mem = bound(&c);
        let p = mem.take_exact(61).unwrap();
        assert_eq!(p.len_bytes(), 64);
        assert_eq!(c.used_bytes(), 64);
        assert!(matches!(
            mem.take_exact(64),
            Err(SagaxError::MemoryBudgetExceeded { requested: 64, .. })
        ));
        assert_eq!(c.used_bytes(), 64);
        mem.give_page(p).unwrap();
        assert_eq!(c.used_bytes(), 0);
        assert!(mem.take_exact(usize::MAX).is_err());
        assert_eq!(mem.take_exact(0).unwrap().len_bytes(), 0);
    }

    #[test]
    fn a_page_above_the_maximum_is_exact_and_never_pooled() {
        let c = counting(None);
        let mut mem = bound(&c);
        let p = mem.take_page(PAGE_MAX + 1).unwrap();
        assert_eq!(p.len_bytes(), PAGE_MAX + 8);
        mem.give_page(p).unwrap();
        assert_eq!(c.used_bytes(), 0);
        assert_eq!(mem.pool().idle_bytes(), 0);
    }

    #[test]
    fn a_refused_page_leaves_the_ledger_unchanged() {
        let c = counting(Some(PAGE_MIN));
        let mut mem = bound(&c);
        let p = mem.take_page(PAGE_MIN).unwrap();
        assert!(mem.take_page(PAGE_MIN).is_err());
        assert_eq!(c.used_bytes(), PAGE_MIN);
        mem.give_page(p).unwrap();
    }

    #[test]
    fn reserve_vec_charges_the_capacity_delta_before_growth() {
        let c = counting(Some(80));
        let mut mem = bound(&c);
        let mut v: ChargedVec<u64> = ChargedVec::default();
        mem.reserve_vec(&mut v, 10).unwrap();
        assert_eq!(c.used_bytes(), v.v.capacity() * 8);
        assert!(mem.reserve_vec(&mut v, 100).is_err());
        assert_eq!(c.used_bytes(), v.v.capacity() * 8);
        mem.release_vec(v).unwrap();
        assert_eq!(c.used_bytes(), 0);
    }

    #[test]
    fn end_run_writes_off_buffers_the_run_never_returned() {
        let c = counting(None);
        let mut mem = bound(&c);
        drop(mem.take_page(PAGE_MIN).unwrap());
        mem.end_run(usize::MAX);
        assert_eq!(c.used_bytes(), 0);
        assert_eq!(mem.held(), 0);
    }

    #[test]
    fn a_dropped_lent_arena_releases_its_charge_and_the_next_run_starts_clean() {
        let c = counting(None);
        let mut mem = bound(&c);
        let held = mem.take_exact(2 << 20).unwrap();
        let mut arena = mem.lend_arena().unwrap();
        arena.view(LONG).unwrap();
        assert!(c.used_bytes() > 0);
        drop(arena);
        assert_eq!(
            c.used_bytes(),
            2 << 20,
            "only the live buffer stays charged"
        );
        assert!(mem.take_page(PAGE_MIN).is_err());
        drop(held);
        mem.end_run(usize::MAX);
        assert_eq!(c.used_bytes(), 0);
        mem.bind(&as_ledger(&c)).unwrap();
        let mut arena = mem.lend_arena().unwrap();
        arena.view(LONG).unwrap();
        mem.reclaim_arena(arena).unwrap();
        mem.end_run(usize::MAX);
        assert!(c.used_bytes() > 0);
        drop(mem);
        assert_eq!(c.used_bytes(), 0);
    }

    #[test]
    fn page_calls_while_the_arena_is_lent_fail_and_corrupt_nothing() {
        let c = counting(None);
        let mut mem = bound(&c);
        let big = mem.take_exact(2 << 20).unwrap();
        let used = c.used_bytes();
        let arena = mem.lend_arena().unwrap();
        assert!(mem.lend_arena().is_err());
        assert!(mem.take_page(PAGE_MIN).is_err());
        assert!(mem.give_page(big).is_err());
        assert_eq!(c.used_bytes(), used);
        mem.reclaim_arena(arena).unwrap();
        assert_eq!(c.used_bytes(), used);
        assert!(mem.reclaim_arena(ChunkArena::default()).is_err());
        mem.end_run(usize::MAX);
        assert_eq!(c.used_bytes(), 0);
    }

    #[test]
    fn giving_back_a_buffer_the_pool_never_made_is_an_error() {
        let mut other = PagePool::default();
        let p = other.take_exact(64).unwrap();
        let mut pool = PagePool::default();
        assert!(pool.give_page(p).is_err());
        assert_eq!(pool.charged(), 0);
    }

    #[test]
    fn a_rebind_with_a_buffer_out_moves_its_charge_to_the_new_ledger() {
        let (old, new) = (counting(None), counting(None));
        let mut mem = bound(&old);
        let out = mem.take_page(PAGE_MIN).unwrap();
        let idle = mem.take_page(2 * PAGE_MIN).unwrap();
        mem.give_page(idle).unwrap();
        mem.bind(&as_ledger(&new)).unwrap();
        assert_eq!(new.used_bytes(), PAGE_MIN);
        assert_eq!(old.used_bytes(), 0);
        mem.give_page(out).unwrap();
        mem.end_run(usize::MAX);
        assert_eq!(new.used_bytes(), PAGE_MIN);
        drop(mem);
        assert_eq!(new.used_bytes(), 0);
    }

    #[test]
    fn a_vector_releases_only_what_was_charged_for_it() {
        let c = counting(None);
        let mut mem = bound(&c);
        let mut v: ChargedVec<u64> = ChargedVec::default();
        mem.reserve_vec(&mut v, 4).unwrap();
        for i in 0..4 {
            assert!(v.push(i).is_ok());
        }
        assert_eq!(v.push(9), Err(9));
        assert_eq!(v.as_slice(), &[0, 1, 2, 3]);
        assert_eq!(c.used_bytes(), 32);
        mem.release_vec(v).unwrap();
        assert_eq!(c.used_bytes(), 0);
    }

    #[test]
    fn size_failures_are_not_reported_as_a_budget_number() {
        let c = counting(None);
        let mut mem = bound(&c);
        assert!(matches!(
            mem.take_exact(usize::MAX),
            Err(SagaxError::Execution(_))
        ));
        assert!(matches!(
            mem.take_exact(usize::MAX - 16),
            Err(SagaxError::Execution(_))
        ));
        assert_eq!(c.used_bytes(), 0);
    }

    #[test]
    fn an_earlier_view_stays_readable_after_later_writes_to_its_block() {
        let mut arena = ChunkArena::default();
        let first = arena.view(LONG).unwrap();
        for _ in 0..100 {
            arena.view(&BIG[..100]).unwrap();
        }
        // SAFETY: the arena is alive and not reset.
        assert_eq!(unsafe { first.as_bytes() }, LONG);
    }

    #[test]
    fn giving_back_a_pooled_page_the_pool_never_charged_is_an_error() {
        let p = PagePool::default().take_page(PAGE_MIN).unwrap();
        let mut mem = RunMemory::default();
        assert!(mem.give_page(p).is_err());
        mem.end_run(usize::MAX);
        let c = counting(None);
        mem.bind(&as_ledger(&c)).unwrap();
        assert_eq!(c.used_bytes(), 0);
    }

    #[test]
    fn a_page_that_outlived_a_dropped_lent_arena_cannot_unbalance_the_next_run() {
        let c = counting(None);
        let mut mem = bound(&c);
        let held = mem.take_page(PAGE_MIN).unwrap();
        drop(mem.lend_arena().unwrap());
        mem.end_run(usize::MAX);
        assert!(mem.give_page(held).is_err());
        mem.bind(&as_ledger(&c)).unwrap();
        mem.end_run(usize::MAX);
        assert_eq!(c.used_bytes(), 0);
    }

    #[test]
    fn lending_the_arena_leaves_the_ledger_arc_untouched() {
        let c = counting(None);
        let ledger = as_ledger(&c);
        let mut mem = RunMemory::default();
        mem.bind(&ledger).unwrap();
        let count = Arc::strong_count(&ledger);
        let arena = mem.lend_arena().unwrap();
        assert_eq!(Arc::strong_count(&ledger), count);
        mem.reclaim_arena(arena).unwrap();
        assert_eq!(Arc::strong_count(&ledger), count);
    }

    #[test]
    fn standard_ledgers_balance() {
        let capped: Arc<dyn Ledger> = Arc::new(CappedLedger::new(1 << 20));
        let unlimited: Arc<dyn Ledger> = Arc::new(UnlimitedLedger::new());
        for l in [capped, unlimited] {
            let mut mem = RunMemory::default();
            mem.bind(&l).unwrap();
            let p = mem.take_page(PAGE_MIN).unwrap();
            mem.give_page(p).unwrap();
            drop(mem);
            assert_eq!(l.used_bytes(), 0);
        }
    }
}
