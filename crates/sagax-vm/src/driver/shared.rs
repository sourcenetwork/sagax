//! The shared plugs and program a driver reads, owned (one `Arc` each) or borrowed from a holder
//! that outlives the run, so a run started from a held plan writes no reference count.

use std::ops::Deref;
use std::sync::Arc;

use sagax_core::{Dialect, KeyBounds, Ledger, SpillStore};
use sagax_data::{FallbackDecoder, LayoutRegistry};

use crate::bytecode::BytecodeProgram;

/// One shared value a driver reads: it owns an `Arc`, or borrows the `Arc` of a holder.
pub(crate) enum Shared<'e, T: ?Sized> {
    Owned(Arc<T>),
    Borrowed(&'e Arc<T>),
}

impl<T: ?Sized> Shared<'_, T> {
    /// The underlying `Arc`, for a blocking state that must own a handle.
    pub(crate) fn arc(&self) -> &Arc<T> {
        match self {
            Self::Owned(a) => a,
            Self::Borrowed(a) => a,
        }
    }
}

impl<T: ?Sized> Deref for Shared<'_, T> {
    type Target = T;

    fn deref(&self) -> &T {
        self.arc()
    }
}

/// The program and plugs one driver runs against. Build it with [`DriverEnv::owned`] to hand the
/// driver its own handles, or [`DriverEnv::borrowed`] to read the holder's without a clone.
pub struct DriverEnv<'e> {
    pub(super) program: Shared<'e, BytecodeProgram>,
    pub(super) dialect: Shared<'e, dyn Dialect>,
    pub(super) layouts: Shared<'e, LayoutRegistry>,
    pub(super) fallback: Option<Shared<'e, dyn FallbackDecoder>>,
    pub(super) key_bounds: Option<Shared<'e, dyn KeyBounds>>,
    pub(super) ledger: Shared<'e, dyn Ledger>,
    pub(super) spill: Shared<'e, dyn SpillStore>,
}

impl DriverEnv<'static> {
    /// An environment owning one handle to each of its parts.
    pub fn owned(
        program: Arc<BytecodeProgram>,
        dialect: Arc<dyn Dialect>,
        layouts: Arc<LayoutRegistry>,
        fallback: Option<Arc<dyn FallbackDecoder>>,
        key_bounds: Option<Arc<dyn KeyBounds>>,
        ledger: Arc<dyn Ledger>,
        spill: Arc<dyn SpillStore>,
    ) -> Self {
        Self {
            program: Shared::Owned(program),
            dialect: Shared::Owned(dialect),
            layouts: Shared::Owned(layouts),
            fallback: fallback.map(Shared::Owned),
            key_bounds: key_bounds.map(Shared::Owned),
            ledger: Shared::Owned(ledger),
            spill: Shared::Owned(spill),
        }
    }
}

impl<'e> DriverEnv<'e> {
    /// An environment reading the holder's handles: no reference count is written.
    pub fn borrowed(
        program: &'e Arc<BytecodeProgram>,
        dialect: &'e Arc<dyn Dialect>,
        layouts: &'e Arc<LayoutRegistry>,
        fallback: Option<&'e Arc<dyn FallbackDecoder>>,
        key_bounds: Option<&'e Arc<dyn KeyBounds>>,
        ledger: &'e Arc<dyn Ledger>,
        spill: &'e Arc<dyn SpillStore>,
    ) -> Self {
        Self {
            program: Shared::Borrowed(program),
            dialect: Shared::Borrowed(dialect),
            layouts: Shared::Borrowed(layouts),
            fallback: fallback.map(Shared::Borrowed),
            key_bounds: key_bounds.map(Shared::Borrowed),
            ledger: Shared::Borrowed(ledger),
            spill: Shared::Borrowed(spill),
        }
    }
}
