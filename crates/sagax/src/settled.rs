//! A lock-free, set-once cell for the indexed record a plan handle settles on.
//!
//! Invariant: the cell holds an `Arc<T>` in place, written once while the state is `STORING` and
//! published with release ordering as `READY`. It is read only in `READY`, and dropped only by
//! `Drop`, so a reference lent from `&self` stays valid for the cell's whole life. Setting and
//! copying allocate nothing.

use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

const EMPTY: u8 = 0;
const STORING: u8 = 1;
const READY: u8 = 2;

/// A set-once slot for an `Arc<T>`. A store never waits: one that finds another store in progress
/// gets its value back. A read lends the stored `Arc` for as long as the cell is borrowed, with no
/// guard and no reference count written.
pub(crate) struct SetOnce<T> {
    state: AtomicU8,
    value: UnsafeCell<MaybeUninit<Arc<T>>>,
}

// SAFETY: `value` is written once, by the thread that moved `state` from `EMPTY` to `STORING`,
// and read only after an acquire load or exchange saw `READY`, which that thread published with
// release ordering. Sharing the cell lends `&Arc<T>` to every thread and lets any thread drop an
// `Arc<T>`, which needs exactly `Arc<T>: Send + Sync`, that is `T: Send + Sync`.
unsafe impl<T: Send + Sync> Sync for SetOnce<T> {}

impl<T> SetOnce<T> {
    /// An empty cell.
    pub(crate) const fn new() -> Self {
        Self {
            state: AtomicU8::new(EMPTY),
            value: UnsafeCell::new(MaybeUninit::uninit()),
        }
    }

    /// A cell another thread is in the middle of storing into.
    #[cfg(test)]
    pub(crate) fn storing() -> Self {
        let cell = Self::new();
        cell.state.store(STORING, Ordering::Relaxed);
        cell
    }

    /// The stored `Arc`, once one was set.
    pub(crate) fn get(&self) -> Option<&Arc<T>> {
        // SAFETY: only reached after an acquire load saw `READY`; see `stored`.
        (self.state.load(Ordering::Acquire) == READY).then(|| unsafe { self.stored() })
    }

    /// # Safety
    /// The state must have been observed `READY` with acquire ordering.
    unsafe fn stored(&self) -> &Arc<T> {
        // SAFETY: `READY` means the writer finished `write` before its release store, and nothing
        // writes or drops the value again until `drop`, which needs `&mut self`.
        unsafe { (*self.value.get()).assume_init_ref() }
    }

    /// Store `value` unless a value is stored. `Ok` holds the stored `Arc`: `value` when it won,
    /// else the earlier one (and `value` is dropped). `Err` hands `value` back when another store
    /// is in progress: this never waits.
    pub(crate) fn set(&self, value: Arc<T>) -> Result<&Arc<T>, Arc<T>> {
        match self
            .state
            .compare_exchange(EMPTY, STORING, Ordering::Acquire, Ordering::Acquire)
        {
            Ok(_) => {
                // SAFETY: this thread moved `EMPTY` to `STORING`, so it is the only writer, and
                // no reader touches `value` before `READY`. The unique borrow `write` returns
                // ends here, before any reader can exist.
                unsafe { (*self.value.get()).write(value) };
                self.state.store(READY, Ordering::Release);
                // SAFETY: this thread just published `READY`.
                Ok(unsafe { self.stored() })
            }
            // SAFETY: the failed exchange loaded `READY` with acquire ordering.
            Err(READY) => Ok(unsafe { self.stored() }),
            Err(_) => Err(value),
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
        if *self.state.get_mut() == READY {
            // SAFETY: `READY` means the value is initialized, and `&mut self` proves no borrow of
            // it is alive.
            unsafe { self.value.get_mut().assume_init_drop() };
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
        let stored = cell.set(Arc::clone(&v)).unwrap();
        assert!(Arc::ptr_eq(stored, &v));
        assert!(Arc::ptr_eq(cell.get().unwrap(), &v));
        assert_eq!(Arc::strong_count(&v), 2);
    }

    #[test]
    fn a_second_set_gets_the_first_value_and_drops_its_own() {
        let cell = SetOnce::new();
        let first = Arc::new(1u32);
        let second = Arc::new(2u32);
        cell.set(Arc::clone(&first)).unwrap();
        let stored = cell.set(Arc::clone(&second)).unwrap();
        assert!(Arc::ptr_eq(stored, &first));
        assert_eq!(
            Arc::strong_count(&second),
            1,
            "the loser's clone was dropped"
        );
        assert_eq!(Arc::strong_count(&first), 2);
    }

    #[test]
    fn a_set_during_another_store_gets_its_value_back() {
        let cell = SetOnce::storing();
        assert!(
            cell.get().is_none(),
            "a value not yet published is not read"
        );
        let v = Arc::new(4u32);
        let back = cell.set(Arc::clone(&v)).unwrap_err();
        assert!(Arc::ptr_eq(&back, &v));
        assert_eq!(Arc::strong_count(&v), 2);
    }

    #[test]
    fn dropping_the_cell_releases_the_value() {
        let cell = SetOnce::new();
        let v = Arc::new(3u32);
        cell.set(Arc::clone(&v)).unwrap();
        drop(cell);
        assert_eq!(Arc::strong_count(&v), 1);
    }

    #[test]
    fn a_copy_starts_empty() {
        let cell = SetOnce::new();
        cell.set(Arc::new(1u32)).unwrap();
        assert!(cell.clone().get().is_none());
    }

    #[test]
    fn racing_sets_keep_one_winner() {
        let cell = SetOnce::new();
        let vals: Vec<Arc<usize>> = (0..8).map(Arc::new).collect();
        let outcomes: Vec<(bool, usize)> = std::thread::scope(|s| {
            let hs: Vec<_> = vals
                .iter()
                .map(|v| {
                    s.spawn(|| match cell.set(Arc::clone(v)) {
                        Ok(stored) => (true, Arc::as_ptr(stored) as usize),
                        Err(back) => (false, Arc::as_ptr(&back) as usize),
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let kept: Vec<usize> = vals
            .iter()
            .filter(|v| Arc::strong_count(v) > 1)
            .map(|v| Arc::as_ptr(v) as usize)
            .collect();
        assert_eq!(kept.len(), 1, "exactly one value is kept by the cell");
        for ((got, ptr), v) in outcomes.iter().zip(&vals) {
            if *got {
                assert_eq!(*ptr, kept[0], "a set that returned Ok holds the winner");
            } else {
                assert_eq!(
                    *ptr,
                    Arc::as_ptr(v) as usize,
                    "an Err is the caller's own value"
                );
            }
        }
        assert!(outcomes.iter().any(|(got, _)| *got), "someone won");
    }
}
