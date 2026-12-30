//! The host side of a generated `LayoutWalk` stage: the argument block built from the run's slot
//! table and page, and the conversion callback generated code calls once per slot.
//!
//! Invariants: the generated stage writes the slot table only through the pointers of
//! [`WalkArgs`] (ranges, row states, framing reasons), converts only through
//! [`native_convert_slot`], which runs the interpreter's own conversion, and leaves fallback,
//! padding and errors to the caller, so a stage run natively leaves the table, columns and
//! counters exactly as the interpreter's walk and conversions do.

use core::ffi::c_void;

use sagax_core::{Result, SagaxError};

use super::gather::Gather;
use super::program::{DecodeProgram, SlotTable};
use super::rows::Rows;
use super::staged::{Stage, convert_slot};
use crate::ChunkArena;
use crate::input::RowEntry;
use crate::native::{NativeCtx, NativeStageFn, RowEntryAbi, STATUS_OK, WalkArgs};
use crate::vector::ColumnVector;

/// A native `LayoutWalk` entry and the context table it runs with.
#[derive(Clone, Copy)]
pub struct NativeWalk<'a> {
    /// The context table handed to the stage.
    pub ctx: &'a NativeCtx,
    /// The generated entry of the program being decoded.
    pub entry: NativeStageFn,
}

/// What [`native_convert_slot`] converts with: the interpreter's conversion state of one stage.
struct ConvertState<'a> {
    program: &'a DecodeProgram,
    entries: &'a [RowEntry<'a>],
    rows: Rows<'a>,
    table: *mut SlotTable,
    dst: *mut [ColumnVector],
    arena: *mut ChunkArena,
    gather: *mut Gather,
}

/// The conversion callback of [`NativeCtx::convert_slot`]: convert slot `slot` of every pending
/// row into its flat destination column, as the interpreter's stage does. A slot whose column is
/// not flat is left to the caller's row loop.
///
/// # Safety
/// `state` is the `convert` pointer of the [`WalkArgs`] the running stage was given, which
/// `NativeWalk::run` builds and keeps alive for the call.
pub unsafe extern "C" fn native_convert_slot(state: *mut c_void, slot: u32) {
    // SAFETY: per the contract above `state` points to the live `ConvertState` of the running
    // stage; the pointers inside were taken from exclusive borrows that outlive the call and
    // nothing else touches them while the stage runs.
    let st = unsafe { &mut *state.cast::<ConvertState<'_>>() };
    let slot = slot as usize;
    // SAFETY: as above.
    let (table, dst, arena, gather) = unsafe {
        (
            &mut *st.table,
            &mut *st.dst,
            &mut *st.arena,
            &mut *st.gather,
        )
    };
    if let Some(col) = dst.get_mut(slot)
        && col.is_flat()
    {
        convert_slot(
            st.program, slot, st.entries, st.rows, table, col, arena, gather,
        );
    }
}

impl NativeWalk<'_> {
    /// Run `stage` of `program` natively: frame the selected rows (first stage only) and convert
    /// the stage's flat slots. The caller has reset `table` for the page (first stage) or checked
    /// it (second stage), exactly as before an interpreted stage.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run(
        &self,
        program: &DecodeProgram,
        entries: &[RowEntry<'_>],
        rows: Rows<'_>,
        stage: Stage,
        table: &mut SlotTable,
        dst: &mut [ColumnVector],
        arena: &mut ChunkArena,
        gather: &mut Gather,
        sel_indices: &mut Vec<u16>,
    ) -> Result<()> {
        let abi = RowEntryAbi::probe();
        let (raw_ptr_off, raw_len_off) = if program.use_key {
            (abi.key_ptr, abi.key_len)
        } else {
            (abi.value_ptr, abi.value_len)
        };
        let (target, sel) = rows.native_target(sel_indices);
        let mut state = ConvertState {
            program,
            entries,
            rows,
            table: &raw mut *table,
            dst: &raw mut *dst,
            arena: &raw mut *arena,
            gather: &raw mut *gather,
        };
        let args = WalkArgs {
            entries: entries.as_ptr().cast(),
            entry_count: entries.len(),
            stride: abi.stride,
            raw_ptr_off: raw_ptr_off as usize,
            raw_len_off: raw_len_off as usize,
            target,
            stage: u32::from(stage == Stage::Second),
            valid: rows.valid,
            sel,
            rows: table.rows,
            start: table.start.as_mut_ptr(),
            end: table.end.as_mut_ptr(),
            kind: table.kind.as_mut_ptr(),
            row_state: table.row.as_mut_ptr().cast(),
            reason: table.reason.as_mut_ptr(),
            reason_arg: table.reason_arg.as_mut_ptr(),
            convert: (&raw mut state).cast(),
        };
        // SAFETY: every pointer of `args` refers to a buffer sized for `table.rows` rows (and
        // `slots * rows` cells) by `SlotTable::reset`, `sel` holds `rows.valid` entries when
        // `target` is not 0, and `state` outlives the call; the entry was generated for this
        // program, which the caller guarantees by selecting it from the program's record.
        let status = unsafe { (self.entry)(self.ctx, (&raw const args).cast()) };
        if status == STATUS_OK {
            Ok(())
        } else {
            Err(SagaxError::Layout(format!(
                "the native row walk stopped with status {status}"
            )))
        }
    }
}
