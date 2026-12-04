//! The safe wrappers over the C-ABI primitive table: they check every length once, build the
//! entry's arguments from slices and turn its status into a result.
//!
//! Invariant: an entry called from here reads and writes only inside the slices it was given.

use sagax_core::vector::{BitsRef, CmpOut, NumIn, PrimError, Sel, SelOut, StringView};
use sagax_core::{Result, SagaxError};

use crate::prim::{
    ArithArgs, ArithKind, ArithOut, CmpArgs, MAX_ROWS, NumArg, OUT_BITS, OUT_BOOL, OUT_IDX, OutArg,
    PRIM_BAD, PRIM_ERR, PRIM_OK, RawErr, SEL_ALL, SEL_BITS, SEL_IDX, SelArg, decode_kind,
    error_message,
};
use crate::text::{IN_F64, IN_I64, IN_VIEW, InArgsBase, InTable};
use crate::{CmpKind, SimdTable};

fn bad_shape() -> SagaxError {
    SagaxError::Execution("a vector operation received inputs of different lengths".to_owned())
}

/// A column operand as the entry reads it. `scalar` is the slot a scalar operand points at.
fn num_arg<T: Copy>(n: &NumIn<'_, T>, rows: usize, scalar: &T) -> Result<NumArg<T>> {
    match n {
        NumIn::Col(vals, valid) => {
            let fits = vals.len() == rows && valid.len as usize == rows;
            fits.then_some(NumArg {
                vals: vals.as_ptr(),
                stride: 1,
                valid: *valid,
            })
            .ok_or_else(bad_shape)
        }
        NumIn::Scalar(_) => Ok(NumArg {
            vals: scalar,
            stride: 0,
            valid: BitsRef::all_ones(rows as u32),
        }),
    }
}

fn operand_len<T>(n: &NumIn<'_, T>) -> Option<usize> {
    match n {
        NumIn::Col(vals, _) => Some(vals.len()),
        NumIn::Scalar(_) => None,
    }
}

/// The chunk's row count: the column length, or for two arguments the selection's.
fn domain_rows(a: Option<usize>, b: Option<usize>, sel: &Sel<'_>) -> Result<usize> {
    let rows = match (a, b) {
        (Some(x), Some(y)) if x == y => x,
        (Some(_), Some(_)) => return Err(bad_shape()),
        (Some(x), None) | (None, Some(x)) => x,
        (None, None) => match sel {
            Sel::All(n) | Sel::Bits(_, n) => *n as usize,
            Sel::Idx(ix) => ix.last().map_or(0, |&l| l as usize + 1),
        },
    };
    if rows > MAX_ROWS {
        return Err(bad_shape());
    }
    Ok(rows)
}

fn sel_arg(sel: &Sel<'_>, rows: usize) -> Result<SelArg> {
    let words = rows.div_ceil(64);
    let arg = |kind, len, ptr| SelArg {
        kind,
        rows: rows as u32,
        len,
        ptr,
    };
    match sel {
        Sel::All(n) if *n as usize <= rows => Ok(arg(SEL_ALL, *n, core::ptr::null())),
        Sel::Idx(ix) if ix.len() <= rows => Ok(arg(SEL_IDX, ix.len() as u32, ix.as_ptr().cast())),
        Sel::Bits(w, n) if *n as usize == rows && w.len() >= words => {
            Ok(arg(SEL_BITS, 0, w.as_ptr().cast()))
        }
        _ => Err(bad_shape()),
    }
}

/// The host-visible error of a failed row: the reference evaluator's message.
pub fn into_error(e: PrimError) -> SagaxError {
    SagaxError::Execution(error_message(e.kind).to_owned())
}

/// The output slots of `out` as the entry writes them, checked against the chunk's `rows`.
fn out_arg(out: CmpOut<'_>, rows: usize) -> Result<OutArg> {
    let words = rows.div_ceil(64);
    Ok(match out {
        CmpOut::Filter(SelOut::Idx(buf)) if buf.len() >= rows => OutArg {
            kind: OUT_IDX,
            cap: buf.len() as u32,
            a: buf.as_mut_ptr().cast(),
            b: core::ptr::null_mut(),
        },
        CmpOut::Filter(SelOut::Bits(buf)) if buf.len() >= words => OutArg {
            kind: OUT_BITS,
            cap: buf.len() as u32,
            a: buf.as_mut_ptr().cast(),
            b: core::ptr::null_mut(),
        },
        CmpOut::Bool { vals, valid } if vals.len() >= words && valid.len() >= words => OutArg {
            kind: OUT_BOOL,
            cap: vals.len().min(valid.len()) as u32,
            a: vals.as_mut_ptr().cast(),
            b: valid.as_mut_ptr(),
        },
        _ => return Err(bad_shape()),
    })
}

/// The shared body of every compare wrapper: checks the shapes once, builds the arguments and
/// calls `entry`. `zero` is the filler of a column operand's scalar slot (never read).
pub(crate) fn run_cmp<T: Copy>(
    entry: unsafe extern "C" fn(*const CmpArgs<T>) -> u32,
    op: u8,
    a: NumIn<'_, T>,
    b: NumIn<'_, T>,
    sel: Sel<'_>,
    out: CmpOut<'_>,
    zero: T,
) -> Result<usize> {
    let rows = domain_rows(operand_len(&a), operand_len(&b), &sel)?;
    let slot = |n: &NumIn<'_, T>| match n {
        NumIn::Scalar(v) => *v,
        NumIn::Col(..) => zero,
    };
    let (sa, sb) = (slot(&a), slot(&b));
    let out_arg = out_arg(out, rows)?;
    let args = CmpArgs {
        op,
        rows: rows as u32,
        a: num_arg(&a, rows, &sa)?,
        b: num_arg(&b, rows, &sb)?,
        sel: sel_arg(&sel, rows)?,
        out: out_arg,
    };
    // SAFETY: every length was checked above against `rows`, the pointers come from live
    // slices that outlive the call, and `Idx` bounds are checked by the body.
    let n = unsafe { entry(&args) };
    if n == PRIM_BAD {
        return Err(bad_shape());
    }
    Ok(n as usize)
}

macro_rules! cmp_wrapper {
    ($name:ident, $t:ty, $entry:ident, $doc:literal) => {
        #[doc = $doc]
        ///
        /// Returns the rows kept (for a Bool output, the rows that are true). A row passes only
        /// where it is selected and both operands are valid. An `Idx` selection must be
        /// ascending and below the chunk.
        pub fn $name(
            &self,
            op: CmpKind,
            a: NumIn<'_, $t>,
            b: NumIn<'_, $t>,
            sel: Sel<'_>,
            out: CmpOut<'_>,
        ) -> Result<usize> {
            run_cmp(self.prims.$entry, op as u8, a, b, sel, out, <$t>::default())
        }
    };
}

macro_rules! arith_wrapper {
    ($name:ident, $t:ty, $entry:ident, $doc:literal) => {
        #[doc = $doc]
        ///
        /// A row takes part only where it is selected and both operands are valid. The lowest
        /// such row that fails comes back as `Ok(Some(error))` (turn it into the reference's
        /// error with [`into_error`]); a row that is not active holds zero, and after a failure
        /// the output is unspecified. `Neg` reads only `a`. An `Idx` selection must be ascending
        /// and below the chunk.
        pub fn $name(
            &self,
            op: ArithKind,
            a: NumIn<'_, $t>,
            b: NumIn<'_, $t>,
            sel: Sel<'_>,
            out: ArithOut<'_, $t>,
        ) -> Result<Option<PrimError>> {
            // `Neg` is unary: the right operand and its validity play no part.
            let b = if op == ArithKind::Neg {
                NumIn::Scalar(<$t>::default())
            } else {
                b
            };
            let rows = domain_rows(operand_len(&a), operand_len(&b), &sel)?;
            let words = rows.div_ceil(64);
            if out.vals.len() < rows || out.valid.len() < words {
                return Err(bad_shape());
            }
            let (sa, sb) = (a.scalar_slot(), b.scalar_slot());
            let mut err = RawErr::default();
            let args = ArithArgs {
                op: op as u8,
                rows: rows as u32,
                a: num_arg(&a, rows, &sa)?,
                b: num_arg(&b, rows, &sb)?,
                sel: sel_arg(&sel, rows)?,
                out: out.vals.as_mut_ptr(),
                out_valid: out.valid.as_mut_ptr(),
                err: &mut err,
            };
            // SAFETY: as for the compare wrappers; the output slices hold `rows` values and
            // `words` words, and `err` outlives the call.
            match unsafe { (self.prims.$entry)(&args) } {
                PRIM_OK => Ok(None),
                PRIM_ERR => match (decode_kind(err.kind), u16::try_from(err.row)) {
                    (Some(kind), Ok(row)) => Ok(Some(PrimError { row, kind })),
                    _ => Err(bad_shape()),
                },
                _ => Err(bad_shape()),
            }
        }
    };
}

/// An operand's scalar value, or the type's default for a column (never read).
trait ScalarSlot<T> {
    fn scalar_slot(&self) -> T;
}

impl<T: Copy + Default> ScalarSlot<T> for NumIn<'_, T> {
    fn scalar_slot(&self) -> T {
        match self {
            NumIn::Scalar(v) => *v,
            NumIn::Col(..) => T::default(),
        }
    }
}

impl SimdTable {
    cmp_wrapper!(
        cmp_i64,
        i64,
        cmp_i64,
        "Compare two Int64 or Timestamp operands under a selection."
    );
    cmp_wrapper!(
        cmp_f64,
        f64,
        cmp_f64,
        "Compare two Float64 operands in the canonical order under a selection."
    );
    arith_wrapper!(
        arith_i64,
        i64,
        arith_i64,
        "Checked Int64 arithmetic under a selection."
    );
    arith_wrapper!(
        arith_f64,
        f64,
        arith_f64,
        "IEEE Float64 arithmetic under a selection."
    );

    /// Compare two String operands, or two Bytes operands, bytewise under a selection. The same
    /// body serves every tier; see [`crate::text`].
    ///
    /// Returns the rows kept. A row passes only where it is selected and both operands are valid.
    /// Every view must point at bytes that stay alive and unmoved for the call.
    pub fn cmp_view(
        &self,
        op: CmpKind,
        a: NumIn<'_, StringView>,
        b: NumIn<'_, StringView>,
        sel: Sel<'_>,
        out: CmpOut<'_>,
    ) -> Result<usize> {
        run_cmp(
            crate::text::cmp_view,
            op as u8,
            a,
            b,
            sel,
            out,
            StringView::EMPTY,
        )
    }

    /// Match String values against one pattern piece under a selection: the rows that are
    /// selected, valid and match. `piece` is the pattern's byte range of the shape (see
    /// [`crate::text::LikeShape`]); the whole pattern for a wildcard shape. The same body serves
    /// every tier. Every view must point at bytes that stay alive and unmoved for the call.
    pub fn like(
        &self,
        shape: crate::text::LikeShape,
        hay: NumIn<'_, StringView>,
        piece: &[u8],
        sel: Sel<'_>,
        out: CmpOut<'_>,
    ) -> Result<usize> {
        use crate::text::{LikeText, like_view};
        // SAFETY: `LikeText` is `repr(transparent)` over `StringView`: same size and layout.
        let hay = match hay {
            NumIn::Col(v, valid) => NumIn::Col(
                unsafe { core::slice::from_raw_parts(v.as_ptr().cast::<LikeText>(), v.len()) },
                valid,
            ),
            NumIn::Scalar(v) => NumIn::Scalar(LikeText(v)),
        };
        // SAFETY: the view borrows `piece`, which outlives the call.
        let pat = NumIn::Scalar(LikeText(unsafe { StringView::from_borrowed(piece) }));
        run_cmp(
            like_view,
            shape as u8,
            hay,
            pat,
            sel,
            out,
            LikeText::default(),
        )
    }

    /// Probe an Int64 or Timestamp column against `table` (built from `i64` bits): the rows that
    /// are selected, valid and found pass. A Bool output is NULL where a valid row is not found
    /// and `has_null` says the list holds a NULL. Lists of at most the gate's short-list length
    /// are scanned linearly.
    pub fn in_i64(
        &self,
        table: &InTable,
        has_null: bool,
        vals: &[i64],
        valid: BitsRef,
        sel: Sel<'_>,
        out: CmpOut<'_>,
    ) -> Result<usize> {
        self.run_in(
            IN_I64,
            table,
            has_null,
            vals.as_ptr().cast(),
            vals.len(),
            valid,
            sel,
            out,
        )
    }

    /// As [`SimdTable::in_i64`] for a Float64 column, probed by its canonical bits (the table
    /// holds `canon_f64_bits` words).
    pub fn in_f64(
        &self,
        table: &InTable,
        has_null: bool,
        vals: &[f64],
        valid: BitsRef,
        sel: Sel<'_>,
        out: CmpOut<'_>,
    ) -> Result<usize> {
        self.run_in(
            IN_F64,
            table,
            has_null,
            vals.as_ptr().cast(),
            vals.len(),
            valid,
            sel,
            out,
        )
    }

    /// As [`SimdTable::in_i64`] for a String or Bytes column against a view table. Every view
    /// must point at bytes that stay alive and unmoved for the call.
    pub fn in_view(
        &self,
        table: &InTable,
        has_null: bool,
        vals: &[StringView],
        valid: BitsRef,
        sel: Sel<'_>,
        out: CmpOut<'_>,
    ) -> Result<usize> {
        self.run_in(
            IN_VIEW,
            table,
            has_null,
            vals.as_ptr().cast(),
            vals.len(),
            valid,
            sel,
            out,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_in(
        &self,
        kind: u32,
        table: &InTable,
        has_null: bool,
        col: *const u8,
        rows: usize,
        valid: BitsRef,
        sel: Sel<'_>,
        out: CmpOut<'_>,
    ) -> Result<usize> {
        if rows > MAX_ROWS || valid.len as usize != rows {
            return Err(bad_shape());
        }
        let base = InArgsBase {
            rows: rows as u32,
            col,
            valid,
            sel: sel_arg(&sel, rows)?,
            out: out_arg(out, rows)?,
        };
        let args = table.args(kind, has_null, crate::gate::short_list(self.tier), base);
        // SAFETY: the column length, validity window, selection and output were checked against
        // `rows`; the table's pointers come from its own vectors, alive for the call.
        let n = unsafe { crate::text::in_probe(&args) };
        if n == PRIM_BAD {
            return Err(bad_shape());
        }
        Ok(n as usize)
    }

    /// Cast an Int64 column to Float64 over the selected rows: `out[r] = vals[r] as f64` where the
    /// row is selected and valid, `out_valid` carrying exactly those rows; every other row of
    /// `out` is `0.0` with its bit clear. Returns the rows written.
    pub fn cast_i64_f64(
        &self,
        vals: &[i64],
        valid: BitsRef,
        sel: Sel<'_>,
        out: &mut [f64],
        out_valid: &mut [u64],
    ) -> Result<usize> {
        let rows = vals.len();
        if rows > MAX_ROWS
            || valid.len as usize != rows
            || out.len() < rows
            || out_valid.len() < rows.div_ceil(64)
        {
            return Err(bad_shape());
        }
        sel_arg(&sel, rows)?;
        if !crate::cast::cast_i64_f64(vals, valid, sel, out, out_valid) {
            return Err(bad_shape());
        }
        Ok(out_valid[..rows.div_ceil(64)]
            .iter()
            .map(|w| w.count_ones() as usize)
            .sum())
    }

    /// The set rows of `words` below `rows` as ascending indices in `out`; returns the count.
    pub fn mask_to_idx(&self, words: &[u64], rows: usize, out: &mut [u16]) -> Result<usize> {
        if rows > MAX_ROWS || words.len() < rows.div_ceil(64) || out.len() < rows {
            return Err(bad_shape());
        }
        // SAFETY: `words` and `out` were checked against `rows`.
        let n = unsafe { (self.prims.mask_to_idx)(words.as_ptr(), rows as u32, out.as_mut_ptr()) };
        Ok(n as usize)
    }

    /// `out[w] = word_at(a, w) & word_at(b, w)` over the windows' rows; returns the set bits.
    pub fn validity_and(&self, a: BitsRef, b: BitsRef, out: &mut [u64]) -> Result<usize> {
        let rows = a.len as usize;
        if b.len as usize != rows || rows > MAX_ROWS || out.len() < rows.div_ceil(64) {
            return Err(bad_shape());
        }
        // SAFETY: the windows carry their own length contracts (`BitsRef`), `out` was checked.
        let n =
            unsafe { (self.prims.validity_and)(a, b, rows.div_ceil(64) as u32, out.as_mut_ptr()) };
        Ok(n as usize)
    }
}
