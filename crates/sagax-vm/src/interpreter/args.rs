//! Borrowed query arguments for the interpreter.
//!
//! An argument stays the host's [`ParamValue`] for the whole run and kernels read it in place.
//! The one copy is [`ParamCache`], for the paths that must hand a `&ScalarValue` to a dialect.

use std::borrow::Cow;
use std::cell::{Cell, OnceCell};

use sagax_core::{ParamValue, ScalarValue};

/// Owned copies of the arguments a dialect plug had to see as a [`ScalarValue`], one slot per
/// argument, filled on first use and cleared at the start of the next run.
///
/// Only String, Bytes, Json, List and FixedVector arguments are ever copied here; scalars are
/// rebuilt by value.
// vertexia: one owned copy per argument per run on the dialect paths (a fallback binary
// operator, Cast, CallDialect, a broadcast argument); dialect functions that take vectors would
// read the borrowed argument and remove this cache.
#[derive(Default)]
pub struct ParamCache {
    slots: Vec<Slot>,
    fills: Cell<u64>,
}

/// One argument's owned copy and the previous run's copy, whose buffers the next fill reuses.
struct Slot {
    value: OnceCell<ScalarValue>,
    spare: Cell<ScalarValue>,
}

impl Default for Slot {
    fn default() -> Self {
        Self {
            value: OnceCell::new(),
            spare: Cell::new(ScalarValue::Null),
        }
    }
}

impl std::fmt::Debug for ParamCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ParamCache")
            .field("slots", &self.slots.len())
            .field("fills", &self.fills.get())
            .finish()
    }
}

impl ParamCache {
    /// Empty every slot and size the cache for `n` arguments, keeping the buffers of the last
    /// copies so a warm run that fills a slot allocates nothing for a String, Bytes or scalar List.
    pub fn reset(&mut self, n: usize) {
        self.slots
            .resize_with(n.max(self.slots.len()), Slot::default);
        for slot in &mut self.slots {
            if let Some(v) = slot.value.take() {
                slot.spare.set(v);
            }
        }
        self.slots.truncate(n);
        self.fills.set(0);
    }

    /// Number of owned copies made since the last [`Self::reset`]: at most one per argument.
    pub fn fills(&self) -> u64 {
        self.fills.get()
    }

    /// The arguments `values` read through this cache.
    pub fn args<'a>(&'a self, values: &'a [ParamValue<'a>]) -> Args<'a> {
        Args {
            values,
            cache: self,
        }
    }
}

/// The borrowed arguments of one run plus the cache of their owned copies.
#[derive(Clone, Copy)]
pub struct Args<'a> {
    values: &'a [ParamValue<'a>],
    cache: &'a ParamCache,
}

impl<'a> Args<'a> {
    /// Number of arguments.
    #[inline]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// `true` when there are no arguments.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// The borrowed value of argument `i`.
    #[inline]
    pub fn value(&self, i: usize) -> ParamValue<'a> {
        self.values[i]
    }

    /// The borrowed value of argument `i`, or `None` past the end.
    #[inline]
    pub fn get(&self, i: usize) -> Option<ParamValue<'a>> {
        self.values.get(i).copied()
    }

    /// Argument `i` with its cache slot.
    #[inline]
    pub(super) fn arg(&self, i: usize) -> Arg<'a> {
        Arg {
            value: self.values[i],
            cache: self.cache,
            slot: i,
        }
    }

    /// Argument `i` as a [`ScalarValue`] for a dialect plug.
    #[inline]
    pub(super) fn scalar(&self, i: usize) -> Cow<'a, ScalarValue> {
        self.arg(i).scalar()
    }
}

/// One argument together with its cache slot.
#[derive(Clone, Copy)]
pub(super) struct Arg<'a> {
    pub(super) value: ParamValue<'a>,
    cache: &'a ParamCache,
    slot: usize,
}

impl<'a> Arg<'a> {
    /// The argument as a [`ScalarValue`]: a scalar is rebuilt by value, anything with heap data
    /// is copied once into the cache slot (or per call when the cache has no such slot).
    #[inline]
    pub(super) fn scalar(&self) -> Cow<'a, ScalarValue> {
        match self.value {
            ParamValue::Null => Cow::Owned(ScalarValue::Null),
            ParamValue::Bool(b) => Cow::Owned(ScalarValue::Bool(b)),
            ParamValue::Int64(i) => Cow::Owned(ScalarValue::Int64(i)),
            ParamValue::Float64(f) => Cow::Owned(ScalarValue::Float64(f)),
            ParamValue::Timestamp(t) => Cow::Owned(ScalarValue::Timestamp(t)),
            heap => match self.cache.slots.get(self.slot) {
                Some(slot) => Cow::Borrowed(slot.value.get_or_init(|| {
                    self.cache.fills.set(self.cache.fills.get() + 1);
                    copy_reusing(heap, Some(slot.spare.replace(ScalarValue::Null)))
                })),
                None => Cow::Owned(heap.to_owned()),
            },
        }
    }
}

/// Owned copy of `src` that reuses the buffer of `prev` when it has the same shape.
fn copy_reusing(src: ParamValue<'_>, prev: Option<ScalarValue>) -> ScalarValue {
    match (src, prev) {
        (ParamValue::String(s), Some(ScalarValue::String(mut buf))) => {
            buf.clear();
            buf.push_str(s);
            ScalarValue::String(buf)
        }
        (ParamValue::Bytes(b), Some(ScalarValue::Bytes(mut buf))) => {
            buf.clear();
            buf.extend_from_slice(b);
            ScalarValue::Bytes(buf)
        }
        (ParamValue::List(l), Some(ScalarValue::List(mut buf))) => {
            fill_list(&mut buf, l);
            ScalarValue::List(buf)
        }
        (ParamValue::FixedVector(v), Some(ScalarValue::FixedVector(mut buf))) => {
            buf.clear();
            buf.extend_from_slice(v);
            ScalarValue::FixedVector(buf)
        }
        (src, _) => src.to_owned(),
    }
}

/// Make `dst` equal `src`, keeping the buffers `dst` already has.
fn fill_list(dst: &mut Vec<ScalarValue>, src: &[ScalarValue]) {
    dst.truncate(src.len());
    for (d, s) in dst.iter_mut().zip(src) {
        match (d, s) {
            (ScalarValue::String(d), ScalarValue::String(s)) => {
                d.clear();
                d.push_str(s);
            }
            (ScalarValue::Bytes(d), ScalarValue::Bytes(s)) => {
                d.clear();
                d.extend_from_slice(s);
            }
            (ScalarValue::List(d), ScalarValue::List(s)) => fill_list(d, s),
            (d, s) => d.clone_from(s),
        }
    }
    let have = dst.len();
    dst.extend_from_slice(&src[have..]);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strings(items: &[&str]) -> Vec<ScalarValue> {
        items
            .iter()
            .map(|s| ScalarValue::String((*s).to_owned()))
            .collect()
    }

    #[test]
    fn heap_arguments_are_copied_once_and_scalars_never() {
        let list = strings(&["a", "b"]);
        let values = [
            ParamValue::Int64(7),
            ParamValue::String("text"),
            ParamValue::List(&list),
        ];
        let mut cache = ParamCache::default();
        cache.reset(values.len());
        let args = cache.args(&values);
        for _ in 0..3 {
            assert_eq!(*args.scalar(0), ScalarValue::Int64(7));
            assert_eq!(*args.scalar(1), ScalarValue::String("text".to_owned()));
            assert_eq!(*args.scalar(2), ScalarValue::List(list.clone()));
        }
        assert_eq!(cache.fills(), 2);
        cache.reset(values.len());
        assert_eq!(cache.fills(), 0);
    }

    #[test]
    fn a_refill_reuses_the_buffers_of_the_last_run() {
        let first = strings(&["alpha", "beta", "gamma"]);
        let second = strings(&["x"]);
        let mut cache = ParamCache::default();
        cache.reset(1);
        let values = [ParamValue::List(&first)];
        assert_eq!(
            *cache.args(&values).scalar(0),
            ScalarValue::List(first.clone())
        );
        cache.reset(1);
        let values = [ParamValue::List(&second)];
        assert_eq!(
            *cache.args(&values).scalar(0),
            ScalarValue::List(second.clone())
        );
        let grown = strings(&["p", "q", "r", "s"]);
        cache.reset(1);
        let values = [ParamValue::List(&grown)];
        assert_eq!(
            *cache.args(&values).scalar(0),
            ScalarValue::List(grown.clone())
        );
    }

    #[test]
    fn a_refill_keeps_the_buffers_of_every_heap_type() {
        let long_list = strings(&["a long enough inner string", "beta"]);
        let long_bytes = [7u8; 40];
        let mut cache = ParamCache::default();
        cache.reset(3);
        let values = [
            ParamValue::String("a long enough string"),
            ParamValue::Bytes(&long_bytes),
            ParamValue::List(&long_list),
        ];
        let args = cache.args(&values);
        let _ = (args.scalar(0), args.scalar(1), args.scalar(2));
        let short_list = strings(&["x", "y"]);
        cache.reset(3);
        let values = [
            ParamValue::String("short"),
            ParamValue::Bytes(&[1, 2]),
            ParamValue::List(&short_list),
        ];
        let args = cache.args(&values);
        let _ = (args.scalar(0), args.scalar(1), args.scalar(2));
        let caps = |i: usize| cache.slots[i].value.get();
        match caps(0) {
            Some(ScalarValue::String(s)) => {
                assert_eq!(s.as_str(), "short");
                assert!(s.capacity() >= 20, "string capacity {}", s.capacity());
            }
            other => panic!("unexpected {other:?}"),
        }
        match caps(1) {
            Some(ScalarValue::Bytes(b)) => {
                assert_eq!(b.as_slice(), [1, 2]);
                assert!(b.capacity() >= 40, "bytes capacity {}", b.capacity());
            }
            other => panic!("unexpected {other:?}"),
        }
        match caps(2) {
            Some(ScalarValue::List(l)) => {
                assert_eq!(*l, short_list);
                match &l[0] {
                    ScalarValue::String(s) => {
                        assert!(s.capacity() >= 26, "inner capacity {}", s.capacity())
                    }
                    other => panic!("unexpected {other:?}"),
                }
            }
            other => panic!("unexpected {other:?}"),
        }
    }
}
