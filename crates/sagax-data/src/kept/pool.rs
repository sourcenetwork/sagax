//! [`PagePool`] and [`RunMemory`]: size-classed, ledger-charged buffers reused across runs.
//!
//! Invariant P1: a pool's `charged` equals the bytes of every buffer it created and has not
//! freed, whether the buffer is idle in the pool or out with the run. Invariant P2: the ledger is
//! written only on a pool miss, for an exact buffer, when idle buffers beyond the retention are
//! released at the end of a run, when a pool changes ledger, and at drop. No lock is taken and no
//! thread is started.

use std::mem::size_of;
use std::sync::Arc;

use sagax_core::{Ledger, Result, SagaxError};

use crate::string_view::ChunkArena;

/// Smallest pooled buffer in bytes.
pub const PAGE_MIN: usize = 4 * 1024;
/// Largest pooled buffer in bytes; a larger request is an exact buffer that is never pooled.
pub const PAGE_MAX: usize = 1024 * 1024;

/// An 8-byte aligned buffer that never moves or reallocates once created.
#[derive(Debug)]
pub struct PageBuf {
    words: Box<[u64]>,
    pooled: bool,
}

impl PageBuf {
    /// Length in bytes (a multiple of 8).
    pub fn len_bytes(&self) -> usize {
        self.words.len() * 8
    }

    /// The buffer as 8-byte words.
    pub fn words(&self) -> &[u64] {
        &self.words
    }

    /// The buffer as mutable 8-byte words.
    pub fn words_mut(&mut self) -> &mut [u64] {
        &mut self.words
    }

    /// The buffer as bytes.
    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: u64 has no padding, every byte is a valid u8, u8 needs alignment 1, and the
        // length is that of the existing slice in bytes.
        unsafe { std::slice::from_raw_parts(self.words.as_ptr().cast::<u8>(), self.len_bytes()) }
    }

    /// The buffer as mutable bytes.
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: as `as_bytes`; the borrow is exclusive because `self` is.
        unsafe {
            std::slice::from_raw_parts_mut(self.words.as_mut_ptr().cast::<u8>(), self.len_bytes())
        }
    }
}

fn class_of(min_bytes: usize) -> usize {
    min_bytes.max(PAGE_MIN).next_power_of_two()
}

fn exhausted(requested: usize) -> SagaxError {
    SagaxError::MemoryBudgetExceeded {
        requested,
        available: 0,
    }
}

/// Free buffers by size class, with the bytes charged for every buffer the pool created.
#[derive(Default)]
pub struct PagePool {
    free: Vec<PageBuf>,
    charged: usize,
    idle: usize,
    ledger: Option<Arc<dyn Ledger>>,
}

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

    fn release(&self, bytes: usize) {
        if bytes > 0
            && let Some(l) = &self.ledger
        {
            l.release(bytes);
        }
    }

    fn allocate(&mut self, bytes: usize, pooled: bool) -> Result<PageBuf> {
        let n = bytes / 8;
        self.reserve(bytes)?;
        let mut words = Vec::new();
        if words.try_reserve_exact(n).is_err() {
            self.release(bytes);
            return Err(exhausted(bytes));
        }
        words.resize(n, 0u64);
        self.charged += bytes;
        Ok(PageBuf {
            words: words.into_boxed_slice(),
            pooled,
        })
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
        let rounded = bytes.checked_add(7).ok_or_else(|| exhausted(bytes))? & !7;
        self.allocate(rounded, false)
    }

    /// Return a buffer: a pooled one goes idle with no ledger write, an exact one is freed and
    /// its charge released.
    pub fn give_page(&mut self, p: PageBuf) {
        if p.pooled {
            self.idle += p.len_bytes();
            self.free.push(p);
        } else {
            let bytes = p.len_bytes();
            self.charged -= bytes;
            self.release(bytes);
        }
    }

    /// Free idle buffers, newest first, until at most `retain` bytes stay idle, with one ledger
    /// release.
    pub fn release_excess(&mut self, retain: usize) {
        let mut freed = 0;
        while self.idle > retain
            && let Some(p) = self.free.pop()
        {
            let bytes = p.len_bytes();
            self.idle -= bytes;
            freed += bytes;
        }
        self.charged -= freed;
        self.release(freed);
    }

    /// Move the pool to `ledger`: idle buffers are freed and released to the old ledger, and
    /// buffers still out are reserved on the new one before the old one is released. On a
    /// refusal the pool keeps its old ledger.
    pub fn rebind(&mut self, ledger: Arc<dyn Ledger>) -> Result<()> {
        if self
            .ledger
            .as_ref()
            .is_some_and(|l| std::ptr::addr_eq(Arc::as_ptr(l), Arc::as_ptr(&ledger)))
        {
            return Ok(());
        }
        let idle = self.idle;
        let out = self.charged - idle;
        ledger.try_reserve(out)?;
        self.free.clear();
        self.idle = 0;
        self.release(self.charged);
        self.charged = out;
        self.ledger = Some(ledger);
        Ok(())
    }

    fn absorb(&mut self, other: PagePool) {
        let mut other = other;
        self.charged += other.charged;
        self.idle += other.idle;
        self.free.append(&mut other.free);
        // The charge now belongs to `self`; `other` must not release it.
        other.charged = 0;
    }
}

impl Drop for PagePool {
    fn drop(&mut self) {
        self.release(self.charged);
    }
}

/// A run's memory: a [`PagePool`] plus the bytes currently out with the run. Lives in the worker
/// scratch, so idle pages survive from one run to the next.
#[derive(Debug, Default)]
pub struct RunMemory {
    pool: PagePool,
    held: usize,
}

impl RunMemory {
    /// Start a run under `ledger`. A pool last used with another ledger releases its idle pages
    /// to that one (one write) and moves buffers still out onto the new one.
    pub fn bind(&mut self, ledger: &Arc<dyn Ledger>) -> Result<()> {
        self.pool.rebind(Arc::clone(ledger))
    }

    /// Bytes currently out with the run.
    pub fn held(&self) -> usize {
        self.held
    }

    /// The pool, for inspection.
    pub fn pool(&self) -> &PagePool {
        &self.pool
    }

    /// A page of at least `min_bytes`: the pool first (already charged), else the ledger is
    /// charged and one is allocated.
    pub fn take_page(&mut self, min_bytes: usize) -> Result<PageBuf> {
        let p = self.pool.take_page(min_bytes)?;
        self.held += p.len_bytes();
        Ok(p)
    }

    /// One large value's buffer of exactly `bytes` rounded up to 8, never pooled. A ledger
    /// refusal is the error.
    pub fn take_exact(&mut self, bytes: usize) -> Result<PageBuf> {
        let p = self.pool.take_exact(bytes)?;
        self.held += p.len_bytes();
        Ok(p)
    }

    /// Give a page back: pooled with no ledger write, or released when it was exact.
    pub fn give_page(&mut self, p: PageBuf) {
        self.held = self.held.saturating_sub(p.len_bytes());
        self.pool.give_page(p);
    }

    /// Make room for `extra` more elements in `v`, charging the capacity delta before the vector
    /// grows. Pair with [`RunMemory::release_vec`].
    pub fn reserve_vec<T>(&mut self, v: &mut Vec<T>, extra: usize) -> Result<()> {
        let need = v.len().checked_add(extra).ok_or_else(|| exhausted(extra))?;
        if need <= v.capacity() {
            return Ok(());
        }
        let delta = (need - v.capacity())
            .checked_mul(size_of::<T>())
            .ok_or_else(|| exhausted(extra))?;
        self.pool.reserve(delta)?;
        if v.try_reserve_exact(need - v.len()).is_err() {
            self.pool.release(delta);
            return Err(exhausted(delta));
        }
        self.pool.charged += delta;
        self.held += delta;
        Ok(())
    }

    /// Drop a vector grown with [`RunMemory::reserve_vec`] and release its charged capacity.
    pub fn release_vec<T>(&mut self, v: Vec<T>) {
        let bytes = v.capacity() * size_of::<T>();
        drop(v);
        self.held = self.held.saturating_sub(bytes);
        self.pool.charged = self.pool.charged.saturating_sub(bytes);
        self.pool.release(bytes);
    }

    /// End a run: buffers still out are written off (their charge released), and idle pages
    /// beyond `retain` bytes are freed, in one ledger release.
    pub fn end_run(&mut self, retain: usize) {
        let lost = std::mem::take(&mut self.held);
        self.pool.charged -= lost.min(self.pool.charged);
        self.pool.release(lost);
        self.pool.release_excess(retain);
    }

    /// An arena that takes its blocks from this run's pool. Hand it back with
    /// [`RunMemory::reclaim_arena`].
    pub fn lend_arena(&mut self) -> ChunkArena {
        let placeholder = PagePool::new(self.pool.ledger.clone());
        ChunkArena::from_pool(std::mem::replace(&mut self.pool, placeholder))
    }

    /// Take back a lent arena's pool with every block it used returned to it. An arena dropped
    /// instead of reclaimed releases its charge; the run only loses the retained pages.
    pub fn reclaim_arena(&mut self, arena: ChunkArena) {
        let placeholder = std::mem::replace(&mut self.pool, arena.into_pool());
        self.pool.absorb(placeholder);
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
                return Err(exhausted(bytes));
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

    /// One run's worth of arena work: `chunks` chunks of `rows` long values each.
    fn run(mem: &mut RunMemory, chunks: usize, rows: usize) {
        let mut arena = mem.lend_arena();
        for _ in 0..chunks {
            for _ in 0..rows {
                crate::StringView::from_arena(LONG, &mut arena).unwrap();
            }
            arena.reset();
        }
        mem.reclaim_arena(arena);
        mem.end_run(usize::MAX);
    }

    #[test]
    fn warm_run_ledger_calls_do_not_grow_with_rows_or_chunks() {
        let c = counting(None);
        let mut mem = bound(&c);
        run(&mut mem, 1, 4);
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
        let ptr = a.words().as_ptr();
        mem.give_page(a);
        mem.end_run(usize::MAX);
        let (calls, used) = (c.calls.load(Ordering::Relaxed), c.used_bytes());
        let b = mem.take_page(9_000).unwrap();
        assert_eq!(b.words().as_ptr(), ptr);
        mem.give_page(b);
        mem.end_run(usize::MAX);
        assert_eq!(c.calls.load(Ordering::Relaxed), calls);
        assert_eq!(c.used_bytes(), used);
    }

    #[test]
    fn end_run_releases_only_the_excess_above_retention_in_one_call() {
        let c = counting(None);
        let mut mem = bound(&c);
        let pages: Vec<_> = (0..4).map(|_| mem.take_page(PAGE_MIN).unwrap()).collect();
        pages.into_iter().for_each(|p| mem.give_page(p));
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
        mem.give_page(p);
        mem.end_run(usize::MAX);
        assert_eq!(old.used_bytes(), PAGE_MIN);
        mem.bind(&as_ledger(&new)).unwrap();
        assert_eq!(old.used_bytes(), 0);
        let p = mem.take_page(PAGE_MIN).unwrap();
        assert_eq!(new.used_bytes(), PAGE_MIN);
        assert_eq!(old.used_bytes(), 0);
        mem.give_page(p);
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
        mem.give_page(p);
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
        mem.give_page(p);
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
        mem.give_page(p);
    }

    #[test]
    fn reserve_vec_charges_the_capacity_delta_before_growth() {
        let c = counting(Some(80));
        let mut mem = bound(&c);
        let mut v: Vec<u64> = Vec::new();
        mem.reserve_vec(&mut v, 10).unwrap();
        assert_eq!(c.used_bytes(), v.capacity() * 8);
        assert!(mem.reserve_vec(&mut v, 100).is_err());
        assert_eq!(c.used_bytes(), v.capacity() * 8);
        mem.release_vec(v);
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
    fn a_dropped_lent_arena_releases_its_charge() {
        let c = counting(None);
        let mut mem = bound(&c);
        let mut arena = mem.lend_arena();
        crate::StringView::from_arena(LONG, &mut arena).unwrap();
        assert!(c.used_bytes() > 0);
        drop(arena);
        assert_eq!(c.used_bytes(), 0);
        let mut arena = mem.lend_arena();
        crate::StringView::from_arena(LONG, &mut arena).unwrap();
        assert!(c.used_bytes() > 0);
        mem.reclaim_arena(arena);
    }

    #[test]
    fn standard_ledgers_balance() {
        let capped: Arc<dyn Ledger> = Arc::new(CappedLedger::new(1 << 20));
        let unlimited: Arc<dyn Ledger> = Arc::new(UnlimitedLedger::new());
        for l in [capped, unlimited] {
            let mut mem = RunMemory::default();
            mem.bind(&l).unwrap();
            let p = mem.take_page(PAGE_MIN).unwrap();
            mem.give_page(p);
            drop(mem);
            assert_eq!(l.used_bytes(), 0);
        }
    }
}
