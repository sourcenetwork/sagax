//! [`Shared`]: one value a run reads, owned through an `Arc` or borrowed from a holder that
//! outlives the run. Reading it is one load with no branch in both cases, and copying a borrowed
//! one writes nothing shared.

use std::marker::PhantomData;
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::Arc;

/// A shared value read through a resolved pointer. The owned case keeps its `Arc` alive beside
/// the pointer; the borrowed case keeps nothing, so cloning it is a plain copy.
pub struct Shared<'e, T: ?Sized> {
    ptr: NonNull<T>,
    keep: Option<Arc<T>>,
    _borrow: PhantomData<&'e T>,
}

// SAFETY: a `Shared` is a shared reference to a `T` (borrowed, or kept alive by its own `Arc`),
// so it crosses threads exactly when `&T` and `Arc<T>` do.
unsafe impl<T: ?Sized + Send + Sync> Send for Shared<'_, T> {}
// SAFETY: as for `Send`: only `&T` is ever handed out.
unsafe impl<T: ?Sized + Send + Sync> Sync for Shared<'_, T> {}

impl<'e, T: ?Sized> Shared<'e, T> {
    /// A value owned through `arc`.
    pub fn owned(arc: Arc<T>) -> Self {
        Self {
            ptr: NonNull::from(&*arc),
            keep: Some(arc),
            _borrow: PhantomData,
        }
    }

    /// The `Arc` this value owns, if it owns one.
    pub fn kept(&self) -> Option<&Arc<T>> {
        self.keep.as_ref()
    }

    /// A value read from the holder's `Arc`, with no reference count written.
    pub fn borrowed(arc: &'e Arc<T>) -> Self {
        Self {
            ptr: NonNull::from(&**arc),
            keep: None,
            _borrow: PhantomData,
        }
    }
}

impl<T: ?Sized> Deref for Shared<'_, T> {
    type Target = T;

    #[inline(always)]
    fn deref(&self) -> &T {
        // SAFETY: `ptr` points into the `Arc` kept in `keep` (whose pointee never moves) or into
        // the holder's `Arc` that outlives `'e`, so it is valid for as long as `self` is.
        unsafe { self.ptr.as_ref() }
    }
}

impl<T: ?Sized> Clone for Shared<'_, T> {
    fn clone(&self) -> Self {
        Self {
            ptr: self.ptr,
            keep: self.keep.clone(),
            _borrow: PhantomData,
        }
    }
}

impl<T: ?Sized> From<Arc<T>> for Shared<'_, T> {
    fn from(arc: Arc<T>) -> Self {
        Self::owned(arc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn borrowed_copies_write_no_reference_count() {
        let arc: Arc<[u8]> = Arc::from(vec![1u8, 2, 3]);
        let a = Shared::borrowed(&arc);
        let b = a.clone();
        assert_eq!(Arc::strong_count(&arc), 1);
        assert_eq!(&*b, &[1, 2, 3]);
    }

    #[test]
    fn owned_values_keep_their_arc_alive_and_clone_counts() {
        let arc: Arc<[u8]> = Arc::from(vec![4u8, 5]);
        let a = Shared::owned(Arc::clone(&arc));
        let b = a.clone();
        assert_eq!(Arc::strong_count(&arc), 3);
        drop(arc);
        drop(a);
        assert_eq!(&*b, &[4, 5]);
    }
}
