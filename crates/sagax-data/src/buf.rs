//! Fixed-width column storage that is either owned (`Vec<T>`) or lent (a slice of host memory).
//!
//! Invariant: while `is_lent`, reads see the lent slice and `owned` is only spare capacity;
//! otherwise reads see `owned`. Reads go through `Deref`; writes go through [`Buf::owned_mut`],
//! which copies a lent buffer into `owned` first (cold). Per-value writers on a column the
//! caller already made owned use [`Buf::vec_mut`].

use core::fmt;
use core::ops::Deref;

/// Owned or lent fixed-width values.
pub struct Buf<T: Copy> {
    owned: Vec<T>,
    lent: *const T,
    lent_len: usize,
    is_lent: bool,
}

// SAFETY: a lent `Buf` holds an immutable pointer into host memory that the driver keeps
// borrowed for every call that reads it (the same argument as `StringView`); moving it across
// threads only happens together with that borrow.
unsafe impl<T: Copy + Send> Send for Buf<T> {}
unsafe impl<T: Copy + Sync> Sync for Buf<T> {}

impl<T: Copy> Buf<T> {
    /// An empty owned buffer.
    pub const fn new() -> Self {
        Self::from_vec(Vec::new())
    }

    /// An empty owned buffer with room for `cap` values.
    pub fn with_capacity(cap: usize) -> Self {
        Self::from_vec(Vec::with_capacity(cap))
    }

    /// Wrap an owned vector.
    pub const fn from_vec(owned: Vec<T>) -> Self {
        Self {
            owned,
            lent: core::ptr::null(),
            lent_len: 0,
            is_lent: false,
        }
    }

    /// Point this buffer at `s`; the owned capacity is kept for later reuse.
    ///
    /// # Safety
    /// `s` must stay readable and unchanged for as long as this buffer is read, and the buffer
    /// must be cleared (or made owned) before that borrow ends. No per-value writer
    /// (`Buf::vec_mut`, `ValidityBitmap::set` and the `ColumnVector` writers built on them)
    /// may run until the buffer is cleared or made owned.
    pub unsafe fn lend(&mut self, s: &[T]) {
        self.lent = s.as_ptr();
        self.lent_len = s.len();
        self.is_lent = true;
    }

    /// Capacity of the owned vector, kept across [`Buf::lend`] and [`Buf::clear`].
    pub fn capacity(&self) -> usize {
        self.owned.capacity()
    }

    /// `true` while the values live in host memory.
    #[inline]
    pub fn is_lent(&self) -> bool {
        self.is_lent
    }

    /// The owned vector for writing; a lent buffer is copied into it first.
    #[inline(always)]
    pub fn owned_mut(&mut self) -> &mut Vec<T> {
        if self.is_lent {
            self.copy_lent();
        }
        &mut self.owned
    }

    /// The owned vector of a buffer the caller already made owned (by [`Buf::clear`] or
    /// [`Buf::owned_mut`]), for a per-value writer that must carry no test.
    ///
    /// # Safety
    /// The buffer must be owned. On a lent buffer the write lands in a hidden vector that
    /// readers never see and a later [`Buf::owned_mut`] discards. Debug builds assert it.
    #[inline(always)]
    pub unsafe fn vec_mut(&mut self) -> &mut Vec<T> {
        debug_assert!(!self.is_lent, "per-value write into a lent buffer");
        &mut self.owned
    }

    #[cold]
    fn copy_lent(&mut self) {
        // SAFETY: `lent` and `lent_len` came from a slice `lend` was given, still borrowed.
        let s = unsafe { core::slice::from_raw_parts(self.lent, self.lent_len) };
        self.owned.clear();
        self.owned.extend_from_slice(s);
        self.is_lent = false;
        self.lent = core::ptr::null();
        self.lent_len = 0;
    }

    /// Back to owned with length 0, keeping the owned capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.is_lent = false;
        self.lent = core::ptr::null();
        self.lent_len = 0;
        self.owned.clear();
    }
}

impl<T: Copy> Deref for Buf<T> {
    type Target = [T];

    #[inline(always)]
    fn deref(&self) -> &[T] {
        if self.is_lent {
            // SAFETY: `lend`'s caller keeps the slice readable while this buffer is lent.
            unsafe { core::slice::from_raw_parts(self.lent, self.lent_len) }
        } else {
            &self.owned
        }
    }
}

impl<T: Copy> Clone for Buf<T> {
    /// Deep copy into an owned buffer.
    fn clone(&self) -> Self {
        Self::from_vec((**self).to_vec())
    }
}

impl<T: Copy> Default for Buf<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Copy> From<Vec<T>> for Buf<T> {
    fn from(owned: Vec<T>) -> Self {
        Self::from_vec(owned)
    }
}

impl<T: Copy + fmt::Debug> fmt::Debug for Buf<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lend_reads_the_slice_and_keeps_owned_capacity() {
        let host = [1i64, 2, 3];
        let mut b = Buf::<i64>::with_capacity(16);
        b.owned_mut().push(9);
        let cap = b.capacity();
        // SAFETY: `host` outlives every read below.
        unsafe { b.lend(&host) };
        assert!(b.is_lent());
        assert_eq!(&*b, &host[..]);
        assert_eq!(b.as_ptr(), host.as_ptr());
        assert_eq!(b.capacity(), cap);
    }

    #[test]
    fn clone_of_a_lent_buffer_is_an_owned_copy() {
        let host = [1.5f64, 2.5];
        let mut b = Buf::<f64>::new();
        // SAFETY: `host` outlives `b`.
        unsafe { b.lend(&host) };
        let mut c = b.clone();
        assert!(!c.is_lent());
        assert_eq!(&*c, &host[..]);
        assert_ne!(c.as_ptr(), host.as_ptr());
        c.owned_mut()[0] = 7.0;
        assert_eq!(host[0], 1.5);
        assert_eq!(b[0], 1.5);
    }

    #[test]
    fn owned_mut_on_a_lent_buffer_copies_then_is_owned() {
        let host = [1i64, 2, 3];
        let mut b = Buf::<i64>::new();
        // SAFETY: `host` outlives `b`.
        unsafe { b.lend(&host) };
        b.owned_mut().push(4);
        assert!(!b.is_lent());
        assert_eq!(&*b, &[1, 2, 3, 4]);
        assert_ne!(b.as_ptr(), host.as_ptr());
        b.owned_mut()[0] = 10;
        assert_eq!(host, [1, 2, 3]);
        assert_eq!(b[0], 10);
    }

    #[test]
    fn owned_mut_on_an_owned_buffer_does_not_move_it() {
        let mut b = Buf::from_vec(vec![1i64, 2]);
        let p = b.as_ptr();
        b.owned_mut()[1] = 5;
        assert_eq!(b.as_ptr(), p);
        assert_eq!(&*b, &[1, 5]);
    }

    #[test]
    fn clear_returns_to_owned_empty_with_capacity() {
        let host = [1i64, 2, 3];
        let mut b = Buf::<i64>::with_capacity(32);
        let cap = b.capacity();
        // SAFETY: `host` outlives the reads below.
        unsafe { b.lend(&host) };
        b.clear();
        assert!(!b.is_lent());
        assert!(b.is_empty());
        assert_eq!(b.capacity(), cap);
        let mut o = Buf::from_vec(vec![1i64, 2]);
        let cap = o.capacity();
        o.clear();
        assert!(o.is_empty());
        assert_eq!(o.capacity(), cap);
    }
}
