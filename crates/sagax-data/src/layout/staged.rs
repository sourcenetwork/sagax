//! One walk per chunk per stage: frame every row once into a slot table, then convert the table
//! column at a time into the destination, with the host fallback patching the rows that missed.
//!
//! Invariants: the framing is matched once per chunk, and so is the conversion of each flat
//! slot, each arm running one row loop (a fixed-width pair runs the gather pass first, then the
//! arm's loop over the rows it leaves); non-flat slots convert per row in row order; the walk
//! checks every frame to the end of the row (a row's validity never depends on which fields are
//! wanted) while matching stops once every wanted field is found; a row reaches the fallback
//! once per selection position, as a whole (once per row for `All` and `AtSelectedRows`, where a
//! row has one position; a `Dense` selection naming a row twice calls it twice, as the reference
//! does); flat columns are sized to the chunk and written at their row, the rest append in row
//! order.

use sagax_core::{Result, SagaxError};

use super::codec::{
    decode_field_payload, decode_field_value_raw, read_byte, read_field_range_from_stream,
    read_uvarint, truncate_vector,
};
use super::dfv1::{KIND_FLOAT64, KIND_INT64, convert_dfv1_value, walk_dfv1};
use super::gather::{Gather, load8};
use super::miss::{DecodeMiss, Miss, check_row_len};
use super::program::{Conv, DecodeProgram, Framing, RowState, SlotKey, SlotTable};
use super::{
    DecodeScratch, DecodeTarget, FallbackDecoder, FallbackRow, FieldEncoding, LayoutDecoder,
    NativeWalk,
};
use crate::input::RowEntry;
use crate::vector::{ColumnData, ColumnVector};

/// Which decode stage of a two-stage [`DecodeProgram`] to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// Frame every selected row and convert the first-stage slots.
    First,
    /// Convert the second-stage slots for the rows the first stage framed, with no re-walk.
    Second,
}

/// The rows of a page one stage works on, and where each lands in the destination.
#[derive(Clone, Copy)]
pub(super) struct Rows<'a> {
    target: DecodeTarget<'a>,
    page: usize,
    /// Leading selection positions that are valid; a position at or past it fails [`Self::check`].
    pub(super) valid: usize,
}

impl<'a> Rows<'a> {
    /// The rows of `target` over a page of `page` rows, with the selection validated once.
    pub(super) fn new(target: DecodeTarget<'a>, page: usize) -> Self {
        let mut rows = Self {
            target,
            page,
            valid: 0,
        };
        rows.valid = match target {
            DecodeTarget::All => page,
            _ => (0..rows.len())
                .take_while(|&pos| rows.check(pos).is_ok())
                .count(),
        };
        rows
    }

    /// Which rows a native stage works on and where its selected rows are: `(0, null)` for every
    /// row (a flat selection included, whose row at each position is the position), else 1 and the
    /// selected physical rows, of which the first [`Self::valid`] are valid.
    pub(super) fn native_target(&self) -> (u32, *const u16) {
        match self.target {
            DecodeTarget::All => (0, core::ptr::null()),
            DecodeTarget::Dense(sel) | DecodeTarget::AtSelectedRows { selection: sel, .. } => sel
                .indices()
                .map_or((0, core::ptr::null()), |i| (1, i.as_ptr())),
        }
    }

    fn len(&self) -> usize {
        match self.target {
            DecodeTarget::All => self.page,
            DecodeTarget::Dense(sel) => sel.len(),
            DecodeTarget::AtSelectedRows { selection, .. } => selection.len(),
        }
    }

    /// Row count of the destination columns.
    fn width(&self) -> usize {
        match self.target {
            DecodeTarget::All => self.page,
            DecodeTarget::Dense(sel) => sel.len(),
            DecodeTarget::AtSelectedRows { row_count, .. } => row_count,
        }
    }

    /// Physical row of selection position `pos`, which must be below `valid`.
    pub(super) fn phys(&self, pos: usize) -> usize {
        match self.target {
            DecodeTarget::All => pos,
            DecodeTarget::Dense(sel) | DecodeTarget::AtSelectedRows { selection: sel, .. } => {
                usize::from(sel.get(pos))
            }
        }
    }

    /// Physical row of selection position `pos`, or the error of a selection that is not valid.
    fn check(&self, pos: usize) -> Result<usize> {
        let (r, checked) = match self.target {
            DecodeTarget::All => (pos, true),
            DecodeTarget::Dense(sel) => (usize::from(sel.get(pos)), true),
            DecodeTarget::AtSelectedRows {
                selection,
                row_count,
            } => {
                let r = usize::from(selection.get(pos));
                let behind = pos > 0 && r <= usize::from(selection.get(pos - 1));
                if behind || r >= row_count {
                    return Err(SagaxError::Layout(format!(
                        "selection row {r} is not ascending within {row_count} rows"
                    )));
                }
                (r, true)
            }
        };
        if checked && r >= self.page {
            return Err(SagaxError::Layout(format!(
                "selection row {r} out of page len {}",
                self.page
            )));
        }
        Ok(r)
    }

    /// Destination row of selection position `pos` whose physical row is `r`.
    pub(super) fn dst(&self, pos: usize, r: usize) -> usize {
        match self.target {
            DecodeTarget::AtSelectedRows { .. } => r,
            _ => pos,
        }
    }
}

pub(super) fn raw_of<'p>(program: &DecodeProgram, entry: &RowEntry<'p>) -> &'p [u8] {
    if program.use_key {
        entry.key
    } else {
        entry.value
    }
}

/// Walk every selected row once, recording each wanted slot of each row. A row that cannot be
/// framed is marked as a miss; a selection that is not valid stops the walk (the stage reports it).
fn walk_chunk(
    program: &DecodeProgram,
    entries: &[RowEntry<'_>],
    rows: Rows<'_>,
    table: &mut SlotTable,
) {
    match &program.framing {
        Framing::Dfv1 => walk_rows(program, entries, rows, table, walk_dfv1),
        Framing::Tagged {
            has_priority,
            has_name,
        } => walk_rows(program, entries, rows, table, |p, raw, r, t| {
            walk_tagged(p, &p.magic, *has_priority, *has_name, raw, r, t)
        }),
        Framing::Fixed { bitmap } => walk_rows(program, entries, rows, table, |p, raw, r, t| {
            walk_stream(
                p,
                Some(*bitmap),
                "trailing bytes in FixedTuple row",
                raw,
                r,
                t,
            )
        }),
        Framing::Key => walk_rows(program, entries, rows, table, |p, raw, r, t| {
            walk_stream(p, None, "trailing bytes in KeyTuple row", raw, r, t)
        }),
    }
}

#[inline]
fn walk_rows(
    program: &DecodeProgram,
    entries: &[RowEntry<'_>],
    rows: Rows<'_>,
    table: &mut SlotTable,
    walk: impl Fn(&DecodeProgram, &[u8], usize, &mut SlotTable) -> Miss<()>,
) {
    let n = table.rows;
    for pos in 0..rows.valid {
        let r = rows.phys(pos);
        let Some(entry) = entries.get(r) else { break };
        for slot in 0..program.slots.len() {
            table.put(slot, r, 1, 0, 0);
        }
        debug_assert!(r < n);
        let raw = raw_of(program, entry);
        match check_row_len(raw.len()).and_then(|()| walk(program, raw, r, table)) {
            Ok(()) => {
                if let Some(s) = table.row.get_mut(r) {
                    *s = RowState::Pending;
                }
            }
            Err(miss) => table.set_miss(r, miss, 0),
        }
    }
}

fn walk_tagged(
    program: &DecodeProgram,
    magic: &[u8],
    has_priority: bool,
    has_name: bool,
    raw: &[u8],
    r: usize,
    table: &mut SlotTable,
) -> Miss<()> {
    let mut pos = 0usize;
    if !magic.is_empty() {
        let end = magic.len();
        if raw.len() < end || &raw[..end] != magic {
            return Err(DecodeMiss::Msg("bad TaggedPartList magic"));
        }
        pos = end;
    }
    let part_count = read_uvarint(raw, &mut pos)? as usize;
    if part_count > 65_536 {
        return Err(DecodeMiss::Msg("unreasonable part count"));
    }
    let words = program.words;
    for _ in 0..part_count {
        let wire_tag = read_uvarint(raw, &mut pos)? as u32;
        let _kind = read_byte(raw, &mut pos)?;
        if has_priority {
            let _priority = read_uvarint(raw, &mut pos)?;
        }
        if has_name {
            let name_len = read_uvarint(raw, &mut pos)? as usize;
            let name_end = pos
                .checked_add(name_len)
                .ok_or(DecodeMiss::Msg("part name overflow"))?;
            if name_end > raw.len() {
                return Err(DecodeMiss::Msg("truncated part name"));
            }
            let _name = core::str::from_utf8(&raw[pos..name_end])
                .map_err(|_| DecodeMiss::Msg("invalid UTF-8 part name"))?;
            pos = name_end;
        }
        let len = read_uvarint(raw, &mut pos)? as usize;
        let end = pos
            .checked_add(len)
            .ok_or(DecodeMiss::Msg("part length overflow"))?;
        if end > raw.len() {
            return Err(DecodeMiss::Msg("truncated part payload in TaggedPartList"));
        }
        let start = pos;
        pos = end;

        // The last occurrence of a tag wins, so every part is looked up (a mask load each).
        let base = (wire_tag as usize & 255) * words;
        for w in 0..words {
            let Some(&cand) = program.cand.get(base + w) else {
                break;
            };
            let mut m = cand;
            while m != 0 {
                let bit = m.trailing_zeros() as usize;
                m &= m - 1;
                let slot = w * 64 + bit;
                if matches!(program.slots.get(slot).map(|s| s.key), Some(SlotKey::Tag(t)) if t == wire_tag)
                {
                    table.put(slot, r, start as u32, end as u32, 0);
                }
            }
        }
    }
    if pos != raw.len() {
        return Err(DecodeMiss::Msg("trailing bytes in TaggedPartList row"));
    }
    Ok(())
}

/// Fixed (`bitmap` bytes of presence flags) and key tuples: walk to the largest wanted position;
/// the tail is checked only when the last declared field is wanted.
fn walk_stream(
    program: &DecodeProgram,
    bitmap: Option<usize>,
    tail_msg: &'static str,
    raw: &[u8],
    r: usize,
    table: &mut SlotTable,
) -> Miss<()> {
    let mut pos = 0usize;
    let mut presence: &[u8] = &[];
    if let Some(bytes) = bitmap {
        presence = raw.get(..bytes).ok_or(DecodeMiss::Msg(
            "FixedTuple truncated before presence bitmap",
        ))?;
        pos = bytes;
    }
    if program.walk_limit == 0 {
        return Ok(());
    }
    let mut cur = 0usize;
    for (idx, &enc) in program.stream.iter().enumerate() {
        let present =
            bitmap.is_none() || (presence.get(idx / 8).copied().unwrap_or(0) >> (idx % 8)) & 1 == 1;
        let range = if present {
            Some(read_field_range_from_stream(enc, raw, &mut pos)?)
        } else {
            None
        };
        while let Some(&(at, slot)) = program.by_pos.get(cur)
            && at as usize == idx
        {
            if let Some((s, e)) = range {
                table.put(slot as usize, r, s as u32, e as u32, 0);
            }
            cur += 1;
        }
    }
    if program.walk_limit == program.n_fields && pos != raw.len() {
        return Err(DecodeMiss::Msg(tail_msg));
    }
    Ok(())
}

/// Value of one recorded range, by the slot's conversion.
#[inline]
fn convert_payload(
    conv: Conv,
    kind: u8,
    payload: &[u8],
    col: &mut ColumnVector,
    at: Option<usize>,
    arena: &mut crate::ChunkArena,
) -> Miss<()> {
    match conv {
        Conv::Dfv1 => convert_dfv1_value(kind, payload, col, at),
        Conv::Tagged(enc) => decode_field_payload(enc, payload, col, at, arena),
        Conv::Stream(enc) => decode_field_value_raw(enc, payload, col, at, arena),
    }
}

/// Convert one slot of every pending row into a flat column, written at each row's destination.
/// The slot's conversion and the column type are matched once per chunk: a fixed-width pair runs
/// the gather pass, every other pair (and every row the gather leaves) the generic row loop.
#[allow(clippy::too_many_arguments)]
pub(super) fn convert_slot(
    program: &DecodeProgram,
    slot: usize,
    entries: &[RowEntry<'_>],
    rows: Rows<'_>,
    table: &mut SlotTable,
    col: &mut ColumnVector,
    arena: &mut crate::ChunkArena,
    gather: &mut Gather,
) {
    let Some(conv) = program.slots.get(slot).map(|s| s.conv) else {
        return;
    };
    let validity = &mut col.validity;
    macro_rules! wide {
        ($vals:expr, $want:expr, $map:expr) => {{
            gather.run(
                program, slot, entries, rows, table, $vals, validity, $want, $map,
            );
            true
        }};
    }
    use FieldEncoding::{FixedF64Be, FixedF64Le, FixedI64Be, FixedI64Le};
    let gathered = match (conv, &mut col.data) {
        (
            Conv::Stream(FixedI64Le) | Conv::Tagged(FixedI64Le),
            ColumnData::Int64(v) | ColumnData::Timestamp(v),
        ) => wide!(v.owned_mut(), |_, p| load8(p), |x| x as i64),
        (
            Conv::Stream(FixedI64Be) | Conv::Tagged(FixedI64Be),
            ColumnData::Int64(v) | ColumnData::Timestamp(v),
        ) => wide!(v.owned_mut(), |_, p| load8(p), |x| x.swap_bytes() as i64),
        (Conv::Stream(FixedF64Le) | Conv::Tagged(FixedF64Le), ColumnData::Float64(v)) => {
            wide!(v.owned_mut(), |_, p| load8(p), f64::from_bits)
        }
        (Conv::Stream(FixedF64Be) | Conv::Tagged(FixedF64Be), ColumnData::Float64(v)) => {
            wide!(v.owned_mut(), |_, p| load8(p), |x| f64::from_bits(
                x.swap_bytes()
            ))
        }
        (Conv::Dfv1, ColumnData::Int64(v)) => wide!(
            v.owned_mut(),
            |k, p| (k == KIND_INT64).then(|| load8(p)).flatten(),
            |x| x.swap_bytes() as i64
        ),
        (Conv::Dfv1, ColumnData::Float64(v)) => wide!(
            v.owned_mut(),
            |k, p| (k == KIND_FLOAT64).then(|| load8(p)).flatten(),
            |x| f64::from_bits(x.swap_bytes())
        ),
        _ => false,
    };
    if gathered {
        let residual = core::mem::take(&mut gather.residual);
        convert_rows(
            program,
            slot,
            conv,
            entries,
            rows,
            residual.iter().copied(),
            table,
            col,
            arena,
        );
        gather.residual = residual;
        return;
    }
    convert_rows(
        program,
        slot,
        conv,
        entries,
        rows,
        0..rows.valid,
        table,
        col,
        arena,
    );
}

/// Match `conv` once and run the row loop of that arm over the selection positions `positions`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn convert_rows(
    program: &DecodeProgram,
    slot: usize,
    conv: Conv,
    entries: &[RowEntry<'_>],
    rows: Rows<'_>,
    positions: impl Iterator<Item = usize>,
    table: &mut SlotTable,
    col: &mut ColumnVector,
    arena: &mut crate::ChunkArena,
) {
    match conv {
        Conv::Dfv1 => convert_loop(
            program,
            slot,
            entries,
            rows,
            positions,
            table,
            col,
            arena,
            |kind, payload, col, at, _| convert_dfv1_value(kind, payload, col, at),
        ),
        Conv::Tagged(enc) => convert_loop(
            program,
            slot,
            entries,
            rows,
            positions,
            table,
            col,
            arena,
            |_, payload, col, at, arena| decode_field_payload(enc, payload, col, at, arena),
        ),
        Conv::Stream(enc) => convert_loop(
            program,
            slot,
            entries,
            rows,
            positions,
            table,
            col,
            arena,
            |_, payload, col, at, arena| decode_field_value_raw(enc, payload, col, at, arena),
        ),
    }
}

/// Convert slot `slot` of the rows at `positions` with `convert`, recording a miss per row.
#[inline]
#[allow(clippy::too_many_arguments)]
fn convert_loop(
    program: &DecodeProgram,
    slot: usize,
    entries: &[RowEntry<'_>],
    rows: Rows<'_>,
    positions: impl Iterator<Item = usize>,
    table: &mut SlotTable,
    col: &mut ColumnVector,
    arena: &mut crate::ChunkArena,
    convert: impl Fn(u8, &[u8], &mut ColumnVector, Option<usize>, &mut crate::ChunkArena) -> Miss<()>,
) {
    for pos in positions {
        let r = rows.phys(pos);
        if table.state(r) != RowState::Pending {
            continue;
        }
        let Some((s, e, kind)) = table.range(slot, r) else {
            continue;
        };
        let Some(entry) = entries.get(r) else {
            continue;
        };
        let res = match raw_of(program, entry).get(s..e) {
            Some(payload) => convert(kind, payload, col, Some(rows.dst(pos, r)), arena),
            None => Err(DecodeMiss::Msg("recorded field is outside its row")),
        };
        if let Err(miss) = res {
            table.set_miss(r, miss.in_column(slot), slot as u32);
        }
    }
}

/// Append nulls until every non-flat column holds `len` rows.
fn pad_owned(dst: &mut [ColumnVector], len: usize) {
    for col in dst.iter_mut().filter(|c| !c.is_flat()) {
        while col.len() < len {
            col.push_null();
        }
    }
}

/// Leave the columns as a failed row-atomic decode does: appended targets keep the rows before
/// the failing destination row; an in-place target clears that row. `None` leaves them as they are.
fn abandon(
    dst: &mut [ColumnVector],
    target: DecodeTarget<'_>,
    failed: Option<usize>,
    err: SagaxError,
) -> SagaxError {
    let Some(d) = failed else { return err };
    for col in dst.iter_mut() {
        match target {
            DecodeTarget::AtSelectedRows { .. } if col.is_flat() => col.clear_at(d),
            _ => truncate_vector(col, d),
        }
    }
    err
}

fn truncate_owned(dst: &mut [ColumnVector], len: usize) {
    for col in dst.iter_mut().filter(|c| !c.is_flat()) {
        truncate_vector(col, len);
    }
}

impl LayoutDecoder {
    /// Decode one stage of `program` for the selected rows of `entries` into `dst`, where column
    /// `i` holds slot `i`.
    ///
    /// [`Stage::First`] frames every selected row once, converts the first-stage slots and sends
    /// each row that missed to `fallback` once per selection position, asking for every slot of
    /// the program. A program
    /// with a second stage needs [`Stage::Second`] to follow with a selection of rows the first
    /// stage framed; it converts the remaining slots from the slot table with no re-walk, and a
    /// row that misses there is fallback-decoded as a whole. A two-stage program needs flat
    /// columns and a target whose destination row is its page row (`All` or `AtSelectedRows`);
    /// a one-stage program accepts any column and any target. `table` holds the framing between
    /// the stages: [`Stage::Second`] fails unless `table` was filled by a first stage of the same
    /// program (layout, first stage length and wanted fields) over a page of the same row count.
    /// The table does not identify the page itself: the caller passes the first stage's page and
    /// entries again, and a different page of the same length is read through the recorded ranges.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_staged<'p>(
        program: &DecodeProgram,
        entries: &[RowEntry<'p>],
        stage: Stage,
        target: DecodeTarget<'_>,
        dst: &mut [ColumnVector],
        arena: &mut crate::ChunkArena,
        fallback: Option<&dyn FallbackDecoder>,
        table: &mut SlotTable,
        scratch: &mut DecodeScratch,
    ) -> Result<()> {
        Self::decode_staged_with(
            program, entries, stage, target, dst, arena, fallback, table, scratch, None,
        )
    }

    /// [`Self::decode_staged`] with the framing and the slot conversions of the stage run by a
    /// generated `LayoutWalk` entry. Everything else (fallback, padding, errors, the state left
    /// in `table` and `dst`) is the interpreter's, so the two tiers continue each other's stages.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_staged_native<'p>(
        program: &DecodeProgram,
        entries: &[RowEntry<'p>],
        stage: Stage,
        target: DecodeTarget<'_>,
        dst: &mut [ColumnVector],
        arena: &mut crate::ChunkArena,
        fallback: Option<&dyn FallbackDecoder>,
        table: &mut SlotTable,
        scratch: &mut DecodeScratch,
        native: &NativeWalk<'_>,
    ) -> Result<()> {
        Self::decode_staged_with(
            program,
            entries,
            stage,
            target,
            dst,
            arena,
            fallback,
            table,
            scratch,
            Some(native),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_staged_with<'p>(
        program: &DecodeProgram,
        entries: &[RowEntry<'p>],
        stage: Stage,
        target: DecodeTarget<'_>,
        dst: &mut [ColumnVector],
        arena: &mut crate::ChunkArena,
        fallback: Option<&dyn FallbackDecoder>,
        table: &mut SlotTable,
        scratch: &mut DecodeScratch,
        native: Option<&NativeWalk<'_>>,
    ) -> Result<()> {
        if dst.len() != program.slots.len() {
            return Err(SagaxError::Layout(format!(
                "destination columns ({}) do not match wanted fields ({})",
                dst.len(),
                program.slots.len()
            )));
        }
        let Some(layout) = program.layout else {
            return Err(SagaxError::Layout(
                "decode program was never built".to_owned(),
            ));
        };
        let two_stage = program.is_two_stage();
        if two_stage {
            if matches!(target, DecodeTarget::Dense(_)) {
                return Err(SagaxError::Layout(
                    "a two-stage decode needs every row at its page position".to_owned(),
                ));
            }
            if dst.iter().any(|c| !c.is_flat()) {
                return Err(SagaxError::Layout(
                    "a two-stage decode needs fixed-width destination columns".to_owned(),
                ));
            }
        }
        let range = match stage {
            Stage::First => 0..program.stage1,
            Stage::Second => program.stage1..program.slots.len(),
        };
        if stage == Stage::Second && range.is_empty() {
            return Ok(());
        }
        let rows = Rows::new(target, entries.len());
        let width = rows.width();
        if stage == Stage::First {
            table.reset(program, entries.len());
            for col in dst.iter_mut() {
                col.clear();
                if col.is_flat() {
                    col.reset_all_null(width);
                }
            }
            if native.is_none() {
                walk_chunk(program, entries, rows, table);
            }
        } else if !table.fits(program, entries.len()) {
            return Err(SagaxError::Layout(
                "the second decode stage needs the page and program of the first".to_owned(),
            ));
        }
        if let Some(native) = native {
            native.run(
                program,
                entries,
                rows,
                stage,
                &mut *table,
                dst,
                arena,
                &mut scratch.gather,
            )?;
        }
        for slot in range.clone().filter(|_| native.is_none()) {
            if let Some(col) = dst.get_mut(slot)
                && col.is_flat()
            {
                convert_slot(
                    program,
                    slot,
                    entries,
                    rows,
                    &mut *table,
                    col,
                    arena,
                    &mut scratch.gather,
                );
            }
        }
        let has_nonflat = dst[range.clone()].iter().any(|c| !c.is_flat());

        for pos in 0..rows.len() {
            let r = if pos < rows.valid {
                rows.phys(pos)
            } else {
                match rows.check(pos) {
                    Ok(r) => r,
                    Err(e) => {
                        let failed =
                            (!matches!(target, DecodeTarget::AtSelectedRows { .. })).then_some(pos);
                        return Err(abandon(dst, target, failed, e));
                    }
                }
            };
            let d = rows.dst(pos, r);
            if has_nonflat {
                pad_owned(&mut dst[range.clone()], d);
            }
            let state = table.state(r);
            match state {
                RowState::Unwalked => {
                    return Err(SagaxError::Layout(
                        "the row was not framed by the first decode stage".to_owned(),
                    ));
                }
                RowState::Filled => continue,
                _ => {}
            }
            let mut miss = (state == RowState::Miss).then(|| table.miss_of(r));
            if has_nonflat {
                let entry = entries.get(r).ok_or_else(|| {
                    SagaxError::Layout(format!(
                        "selection row {r} out of page len {}",
                        entries.len()
                    ))
                })?;
                let raw = raw_of(program, entry);
                for j in range.clone() {
                    if dst[j].is_flat() {
                        continue;
                    }
                    let live = miss.is_none_or(|(_, slot)| (j as u32) < slot);
                    if !live {
                        break;
                    }
                    let Some(slot) = program.slots.get(j) else {
                        break;
                    };
                    let res = match table.range(j, r) {
                        None => {
                            dst[j].push_null_at(Some(d));
                            Ok(())
                        }
                        Some((s, e, kind)) => match raw.get(s..e) {
                            Some(p) => {
                                convert_payload(slot.conv, kind, p, &mut dst[j], Some(d), arena)
                            }
                            None => Err(DecodeMiss::Msg("recorded field is outside its row")),
                        },
                    };
                    if let Err(m) = res {
                        miss = Some((m.in_column(j), j as u32));
                        break;
                    }
                }
                if miss.is_some() {
                    truncate_owned(&mut dst[range.clone()], d);
                }
            }
            let Some((miss, _)) = miss else {
                continue;
            };
            let Some(fb) = fallback else {
                let e = miss.into_error(dst);
                return Err(abandon(dst, target, Some(d), e));
            };
            for col in dst.iter_mut().filter(|c| c.is_flat()) {
                col.clear_at(d);
            }
            let entry = entries.get(r).ok_or_else(|| {
                SagaxError::Layout(format!(
                    "selection row {r} out of page len {}",
                    entries.len()
                ))
            })?;
            scratch.fallback_set.clear();
            scratch.fallback_set.resize(dst.len(), false);
            let mut row = FallbackRow::new(dst, Some(d), arena, &mut scratch.fallback_set);
            fb.decode_fallback_into(layout, entry, &program.union_fids, &mut row)?;
            if scratch.fallback_set.iter().any(|set| !set) {
                return Err(SagaxError::Layout(
                    "fallback decoder did not set every wanted field".to_owned(),
                ));
            }
            scratch.fallback_rows += 1;
            // A dense selection may name a row twice and each position needs its own fallback
            // call, so only a target with one position per row marks the row as filled.
            if !matches!(target, DecodeTarget::Dense(_))
                && let Some(s) = table.row.get_mut(r)
            {
                *s = RowState::Filled;
            }
        }

        pad_owned(&mut dst[range.clone()], width);
        for col in &mut dst[range] {
            if col.len() != width {
                return Err(SagaxError::Layout(
                    "decoded column does not match the chunk row count".to_owned(),
                ));
            }
            if col.is_flat() {
                col.validity.recompute_all_valid();
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sagax_core::{CollectionId, DataType, FieldId, ScalarValue};

    use crate::layout::{
        LayoutEncoder, LayoutEncoding, LayoutField, LayoutId, LayoutSpec, empty_chunk_for_fields,
    };

    #[test]
    fn a_warm_gather_run_over_the_same_row_count_does_not_grow_the_lists() {
        let spec = LayoutSpec {
            id: LayoutId::CollectionValue(CollectionId(1)),
            encoding: LayoutEncoding::FixedTuple,
            fields: vec![LayoutField {
                field_id: FieldId(1),
                wire_tag: 1,
                data_type: DataType::Float64,
                encoding: FieldEncoding::FixedF64Le,
            }],
        };
        let blobs: Vec<Vec<u8>> = (0..100)
            .map(|i| {
                let mut raw = Vec::new();
                LayoutEncoder::encode_row(&spec, &[ScalarValue::Float64(i as f64)], &mut raw)
                    .unwrap();
                raw
            })
            .collect();
        let entries: Vec<RowEntry<'_>> = blobs
            .iter()
            .map(|b| RowEntry {
                key: &[],
                value: b,
                doc_id: None,
                deleted: false,
                version: 0,
            })
            .collect();
        let wanted = [FieldId(1)];
        let mut scratch = DecodeScratch::default();
        let run = |scratch: &mut DecodeScratch| {
            let mut out = empty_chunk_for_fields(&spec, &wanted, entries.len()).unwrap();
            LayoutDecoder::decode_stage_with_scratch(
                &spec,
                &entries,
                &wanted,
                DecodeTarget::All,
                &mut out.columns,
                &mut out.arena,
                None,
                scratch,
            )
            .unwrap();
        };
        run(&mut scratch);
        let cold = scratch.gather.capacities();
        // An exact reserve: per-row growth would double past 100 to 128.
        assert_eq!(cold, (100, 100));
        run(&mut scratch);
        assert_eq!(scratch.gather.capacities(), cold);
    }
}
