//! A lock-free, set-once cell for the indexed record a plan handle settles on.
//!
//! Invariant: the cell holds either null or the pointer of one `Arc<T>` (from `Arc::into_raw`)
//! whose strong count the cell owns until it drops, so a reference lent from `&self` stays valid
//! for the cell's whole life. Setting and copying allocate nothing.

use std::marker::PhantomData;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicPtr, Ordering};

/// A set-once slot for an `Arc<T>`. A store never waits: a racing store loses and drops its own
/// value. A read borrows the stored value for as long as the cell is borrowed, with no guard.
pub(crate) struct SetOnce<T> {
    slot: AtomicPtr<T>,
    owns: PhantomData<Arc<T>>,
}

impl<T> SetOnce<T> {
    /// An empty cell.
    pub(crate) const fn new() -> Self {
        Self {
            slot: AtomicPtr::new(ptr::null_mut()),
            owns: PhantomData,
        }
    }

    /// The stored value, once one was set.
    pub(crate) fn get(&self) -> Option<&T> {
        let p = self.slot.load(Ordering::Acquire);
        // SAFETY: a non-null `p` came from `Arc::into_raw` in `set`, was published with release
        // ordering, and its strong count is released only in `drop`, which needs `&mut self`: the
        // value outlives this borrow.
        unsafe { p.as_ref() }
    }

    /// Store `value` unless a value is already stored, and return the stored one: `value` when it
    /// won, else the earlier value (and `value` is dropped).
    pub(crate) fn set(&self, value: Arc<T>) -> &T {
        let new = Arc::into_raw(value).cast_mut();
        match self
            .slot
            .compare_exchange(ptr::null_mut(), new, Ordering::AcqRel, Ordering::Acquire)
        {
            // SAFETY: `new` is now the published pointer; see `get`.
            Ok(_) => unsafe { &*new },
            Err(winner) => {
                // SAFETY: `new` was never published, so this thread still owns its count.
                drop(unsafe { Arc::from_raw(new) });
                // SAFETY: the failed exchange returned the published, non-null pointer; see `get`.
                unsafe { &*winner }
            }
        }
    }
}

/// A copy starts empty: it settles again on its first start.
impl<T> Clone for SetOnce<T> {
    fn clone(&self) -> Self {
        Self::new()
    }
}

impl<T> Drop for SetOnce<T> {
    fn drop(&mut self) {
        let p = *self.slot.get_mut();
        if !p.is_null() {
            // SAFETY: `p` came from `Arc::into_raw` in `set` and `&mut self` proves no borrow of
            // it is alive, so this releases the cell's single count.
            drop(unsafe { Arc::from_raw(p) });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_then_set_is_readable() {
        let cell = SetOnce::new();
        assert!(cell.get().is_none());
        let v = Arc::new(7u32);
        let stored = cell.set(Arc::clone(&v));
        assert!(std::ptr::eq(stored, Arc::as_ptr(&v)));
        assert!(std::ptr::eq(cell.get().unwrap(), Arc::as_ptr(&v)));
        assert_eq!(Arc::strong_count(&v), 2);
    }

    #[test]
    fn a_second_set_loses_and_drops_its_value() {
        let cell = SetOnce::new();
        let first = Arc::new(1u32);
        let second = Arc::new(2u32);
        cell.set(Arc::clone(&first));
        let stored = cell.set(Arc::clone(&second));
        assert!(std::ptr::eq(stored, Arc::as_ptr(&first)));
        assert_eq!(
            Arc::strong_count(&second),
            1,
            "the loser's clone was dropped"
        );
        assert_eq!(Arc::strong_count(&first), 2);
    }

    #[test]
    fn dropping_the_cell_releases_the_value() {
        let cell = SetOnce::new();
        let v = Arc::new(3u32);
        cell.set(Arc::clone(&v));
        drop(cell);
        assert_eq!(Arc::strong_count(&v), 1);
    }

    #[test]
    fn racing_sets_keep_one_winner() {
        let cell = SetOnce::new();
        let vals: Vec<Arc<usize>> = (0..8).map(Arc::new).collect();
        let winner = std::thread::scope(|s| {
            let hs: Vec<_> = vals
                .iter()
                .map(|v| s.spawn(|| cell.set(Arc::clone(v)) as *const usize as usize))
                .collect();
            hs.into_iter()
                .map(|h| h.join().unwrap())
                .collect::<Vec<_>>()
        });
        assert!(winner.iter().all(|w| *w == winner[0]));
        let held = vals.iter().filter(|v| Arc::strong_count(v) > 1).count();
        assert_eq!(held, 1, "exactly one value is kept by the cell");
    }
}
