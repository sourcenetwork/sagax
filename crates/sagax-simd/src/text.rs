//! The text primitives: compare of 16-byte string views, the LIKE shapes, and the IN probe.
//!
//! Every entry here is a scalar body in the C layout of [`crate::prim`]: byte work on views is
//! branchy and gains little from lanes, so one body serves every tier. The compare reuses the
//! selection, validity and output handling of the numeric driver, so a view compare accepts the
//! same selection and output forms as `cmp_i64`.
//!
//! Invariant: a view handed to an entry points at bytes that stay alive and unmoved for the call.

use sagax_core::vector::StringView;

use crate::CmpKind;
use crate::prim::{CmpArgs, CmpElem, ScalarK, by_op, cmp_run};

impl CmpElem for StringView {
    const ZERO: Self = StringView::EMPTY;

    #[inline(always)]
    fn test(a: Self, b: Self, op: CmpKind) -> bool {
        // SAFETY: the module invariant: every view's bytes are alive for the call.
        unsafe {
            match op {
                CmpKind::Eq => a.eq_bytes(&b),
                CmpKind::Ne => !a.eq_bytes(&b),
                CmpKind::Lt => a.cmp_bytes(&b).is_lt(),
                CmpKind::Le => a.cmp_bytes(&b).is_le(),
                CmpKind::Gt => a.cmp_bytes(&b).is_gt(),
                CmpKind::Ge => a.cmp_bytes(&b).is_ge(),
            }
        }
    }
}

unsafe fn cmp_view_op<const OP: u8>(a: &CmpArgs<StringView>) -> u32 {
    // SAFETY: the caller of the entry guarantees the arguments.
    unsafe { cmp_run::<StringView, ScalarK, OP>(a) }
}

/// Compare two String or Bytes view operands bytewise. See [`CmpArgs`].
///
/// # Safety
/// `args` must satisfy the contracts of [`CmpArgs`], and every view it reaches must point at live
/// bytes.
pub unsafe extern "C" fn cmp_view(args: *const CmpArgs<StringView>) -> u32 {
    // SAFETY: the caller guarantees `args` and what it points at.
    unsafe {
        let a = &*args;
        by_op!(a.op, cmp_view_op, a)
    }
}
