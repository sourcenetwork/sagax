//! Row-at-a-time decoder that defines the expected result of every layout decode: tests and
//! benches compare the production decoder with it value for value, order for order and error
//! for error. It is self-contained (own codec readers, own `DFV\x01` scanner, own scratch) and
//! shares only data types with production code. Enabled by the `reference-decoder` feature.

mod codec;
mod dfv1;

use codec::*;
use dfv1::decode_defra_dfv1;

use sagax_core::{FieldId, Result, SagaxError};

use super::{
    DecodeTarget, FallbackDecoder, FieldEncoding, LayoutEncoding, LayoutId, LayoutSpec,
    TaggedPartHeader,
};
use crate::bitmap::SelectionVector;
use crate::input::RowEntry;
use crate::vector::ColumnVector;

/// Reusable scratch buffers of the reference decoder.
#[derive(Debug, Default)]
pub struct ReferenceScratch {
    wanted_indices: Vec<usize>,
    slices: Vec<Option<(FieldEncoding, usize, usize)>>,
    wanted_matched: Vec<Option<(FieldEncoding, usize, usize)>>,
    dfv1_matched: Vec<Option<(u8, usize, usize)>>,
}

/// The reference staged row decoder: one row at a time, each row decoded atomically.
pub struct ReferenceDecoder;

impl ReferenceDecoder {
    /// Decode ONLY `wanted` fields for the rows selected by `selection` (or all rows if `None`)
    /// from `entries`, patching columns into `dst`.
    pub fn decode_stage(
        spec: &LayoutSpec,
        entries: &[RowEntry<'_>],
        wanted: &[FieldId],
        selection: Option<&SelectionVector>,
        dst: &mut [ColumnVector],
        arena: &mut crate::ChunkArena,
        fallback: Option<&dyn FallbackDecoder>,
    ) -> Result<()> {
        let mut scratch = ReferenceScratch::default();
        Self::decode_stage_with_scratch(
            spec,
            entries,
            wanted,
            selection.map_or(DecodeTarget::All, DecodeTarget::Dense),
            dst,
            arena,
            fallback,
            &mut scratch,
        )
    }

    /// Decode ONLY `wanted` fields using caller-supplied reusable `scratch` (zero per-row allocs).
    #[allow(clippy::too_many_arguments)]
    pub fn decode_stage_with_scratch(
        spec: &LayoutSpec,
        entries: &[RowEntry<'_>],
        wanted: &[FieldId],
        target: DecodeTarget<'_>,
        dst: &mut [ColumnVector],
        arena: &mut crate::ChunkArena,
        fallback: Option<&dyn FallbackDecoder>,
        scratch: &mut ReferenceScratch,
    ) -> Result<()> {
        if dst.len() != wanted.len() {
            return Err(SagaxError::Layout(format!(
                "destination columns ({}) do not match wanted fields ({})",
                dst.len(),
                wanted.len()
            )));
        }
        scratch.wanted_indices.clear();
        for fid in wanted {
            let pos = spec
                .fields
                .iter()
                .position(|f| f.field_id == *fid)
                .ok_or_else(|| {
                    SagaxError::Layout(format!(
                        "field {:?} is not declared in layout {:?}",
                        fid, spec.id
                    ))
                })?;
            scratch.wanted_indices.push(pos);
        }

        for vec in dst.iter_mut() {
            vec.clear();
        }

        match target {
            DecodeTarget::All => {
                for entry in entries {
                    Self::decode_single_entry(
                        spec, entry, wanted, None, dst, arena, fallback, scratch,
                    )?;
                }
            }
            DecodeTarget::Dense(sel) => {
                for pos in 0..sel.len() {
                    let entry = Self::selected_entry(entries, sel.get(pos) as usize)?;
                    Self::decode_single_entry(
                        spec, entry, wanted, None, dst, arena, fallback, scratch,
                    )?;
                }
            }
            DecodeTarget::AtSelectedRows {
                selection,
                row_count,
            } => {
                // Flat columns are sized once and written at each row's own index; the rest
                // append, padded with nulls up to the row.
                for col in dst.iter_mut().filter(|c| c.is_flat()) {
                    col.reset_all_null(row_count);
                }
                let mut next = 0usize;
                for pos in 0..selection.len() {
                    let row_idx = selection.get(pos) as usize;
                    if row_idx < next || row_idx >= row_count {
                        return Err(SagaxError::Layout(format!(
                            "selection row {row_idx} is not ascending within {row_count} rows"
                        )));
                    }
                    let entry = Self::selected_entry(entries, row_idx)?;
                    Self::pad_owned(dst, row_idx);
                    Self::decode_single_entry(
                        spec,
                        entry,
                        wanted,
                        Some(row_idx),
                        dst,
                        arena,
                        fallback,
                        scratch,
                    )?;
                    next = row_idx + 1;
                }
                Self::pad_owned(dst, row_count);
                for col in dst.iter_mut() {
                    if col.len() != row_count {
                        return Err(SagaxError::Layout(
                            "decoded column does not match the chunk row count".to_owned(),
                        ));
                    }
                    if col.is_flat() {
                        col.validity.recompute_all_valid();
                    }
                }
            }
        }
        Ok(())
    }

    fn selected_entry<'e, 'p>(
        entries: &'e [RowEntry<'p>],
        row_idx: usize,
    ) -> Result<&'e RowEntry<'p>> {
        entries.get(row_idx).ok_or_else(|| {
            SagaxError::Layout(format!(
                "selection row {row_idx} out of page len {}",
                entries.len()
            ))
        })
    }

    /// Append nulls until every non-flat column holds `len` rows.
    fn pad_owned(dst: &mut [ColumnVector], len: usize) {
        for col in dst.iter_mut().filter(|c| !c.is_flat()) {
            while col.len() < len {
                col.push_null();
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_single_entry(
        spec: &LayoutSpec,
        entry: &RowEntry<'_>,
        wanted: &[FieldId],
        at: Option<usize>,
        dst: &mut [ColumnVector],
        arena: &mut crate::ChunkArena,
        fallback: Option<&dyn FallbackDecoder>,
        scratch: &mut ReferenceScratch,
    ) -> Result<()> {
        let raw = match spec.id {
            LayoutId::CollectionValue(_) => entry.value,
            LayoutId::IndexKey(_) => entry.key,
        };
        match Self::try_decode_row_slices(spec, raw, at, dst, arena, scratch) {
            Ok(()) => Ok(()),
            Err(layout_err) => {
                let Some(fb) = fallback else {
                    return Err(layout_err);
                };
                let vals = fb.decode_fallback(spec.id, entry, wanted)?;
                if vals.len() != dst.len() {
                    return Err(SagaxError::Layout(
                        "fallback decoder returned wrong column count".to_owned(),
                    ));
                }
                for (col, val) in dst.iter_mut().zip(vals.iter()) {
                    col.push_scalar_at(at, val, arena)?;
                }
                Ok(())
            }
        }
    }

    /// Attempt zero-copy decoding of `raw` into `dst`, appending 1 row to each column on success.
    fn try_decode_row_slices(
        spec: &LayoutSpec,
        raw: &[u8],
        at: Option<usize>,
        dst: &mut [ColumnVector],
        arena: &mut crate::ChunkArena,
        scratch: &mut ReferenceScratch,
    ) -> Result<()> {
        let start_len = at.unwrap_or_else(|| dst.first().map_or(0, ColumnVector::len));
        let res = match &spec.encoding {
            LayoutEncoding::TaggedPartList(hdr) => {
                Self::decode_tagged_parts(spec, hdr, raw, at, dst, arena, scratch)
            }
            LayoutEncoding::FixedTuple => {
                Self::decode_fixed_tuple(spec, raw, at, dst, arena, scratch)
            }
            LayoutEncoding::KeyTuple => Self::decode_key_tuple(spec, raw, at, dst, arena, scratch),
            LayoutEncoding::DefraDfv1(names) => {
                decode_defra_dfv1(spec, names, raw, dst, at, arena, scratch)
            }
        };
        if res.is_err() {
            for col in dst.iter_mut() {
                match at {
                    Some(row) if col.is_flat() => col.clear_at(row),
                    _ => truncate_vector(col, start_len),
                }
            }
        }
        res
    }

    fn decode_tagged_parts(
        spec: &LayoutSpec,
        hdr: &TaggedPartHeader,
        raw: &[u8],
        at: Option<usize>,
        dst: &mut [ColumnVector],
        arena: &mut crate::ChunkArena,
        scratch: &mut ReferenceScratch,
    ) -> Result<()> {
        let mut pos = 0usize;
        if !hdr.magic.is_empty() {
            let end = hdr.magic.len();
            if raw.len() < end || &raw[..end] != hdr.magic.as_slice() {
                return Err(SagaxError::Layout("bad TaggedPartList magic".to_owned()));
            }
            pos = end;
        }
        let part_count = read_uvarint(raw, &mut pos)? as usize;
        if part_count > 65_536 {
            return Err(SagaxError::Layout("unreasonable part count".to_owned()));
        }

        scratch.wanted_matched.clear();
        scratch
            .wanted_matched
            .resize(scratch.wanted_indices.len(), None);

        for _ in 0..part_count {
            let wire_tag = read_uvarint(raw, &mut pos)? as u32;
            let _kind = read_byte(raw, &mut pos)?;
            if hdr.has_priority {
                let _priority = read_uvarint(raw, &mut pos)?;
            }
            if hdr.has_name {
                let name_len = read_uvarint(raw, &mut pos)? as usize;
                let name_end = pos
                    .checked_add(name_len)
                    .ok_or_else(|| SagaxError::Layout("part name overflow".to_owned()))?;
                if name_end > raw.len() {
                    return Err(SagaxError::Layout("truncated part name".to_owned()));
                }
                let _name = core::str::from_utf8(&raw[pos..name_end])
                    .map_err(|_| SagaxError::Layout("invalid UTF-8 part name".to_owned()))?;
                pos = name_end;
            }
            let len = read_uvarint(raw, &mut pos)? as usize;
            let end = pos
                .checked_add(len)
                .ok_or_else(|| SagaxError::Layout("part length overflow".to_owned()))?;
            if end > raw.len() {
                return Err(SagaxError::Layout(
                    "truncated part payload in TaggedPartList".to_owned(),
                ));
            }
            let start = pos;
            pos = end;

            for (i, &field_idx) in scratch.wanted_indices.iter().enumerate() {
                let f = &spec.fields[field_idx];
                if f.wire_tag == wire_tag {
                    scratch.wanted_matched[i] = Some((f.encoding, start, end));
                }
            }
        }
        if pos != raw.len() {
            return Err(SagaxError::Layout(
                "trailing bytes in TaggedPartList row".to_owned(),
            ));
        }

        for (i, slot) in scratch.wanted_matched.iter().enumerate() {
            match *slot {
                None => dst[i].push_null_at(at),
                Some((enc, start, end)) => {
                    decode_field_payload(enc, &raw[start..end], &mut dst[i], at, arena)?;
                }
            }
        }
        Ok(())
    }

    fn decode_fixed_tuple(
        spec: &LayoutSpec,
        raw: &[u8],
        at: Option<usize>,
        dst: &mut [ColumnVector],
        arena: &mut crate::ChunkArena,
        scratch: &mut ReferenceScratch,
    ) -> Result<()> {
        let bitmap_bytes = spec.fields.len().div_ceil(8);
        if raw.len() < bitmap_bytes {
            return Err(SagaxError::Layout(
                "FixedTuple truncated before presence bitmap".to_owned(),
            ));
        }
        let presence = &raw[..bitmap_bytes];
        let max_wanted = scratch.wanted_indices.iter().copied().max();
        let scan_limit = match max_wanted {
            Some(m) => m + 1,
            None => return Ok(()),
        };
        let mut pos = bitmap_bytes;
        scratch.slices.clear();
        scratch.slices.resize(scan_limit, None);

        for (idx, field) in spec.fields.iter().take(scan_limit).enumerate() {
            let is_present = (presence[idx / 8] >> (idx % 8)) & 1 == 1;
            if !is_present {
                continue;
            }
            let (s, e) = read_field_range_from_stream(field.encoding, raw, &mut pos)?;
            scratch.slices[idx] = Some((field.encoding, s, e));
        }
        if scan_limit == spec.fields.len() && pos != raw.len() {
            return Err(SagaxError::Layout(
                "trailing bytes in FixedTuple row".to_owned(),
            ));
        }
        for (i, &field_idx) in scratch.wanted_indices.iter().enumerate() {
            match scratch.slices[field_idx] {
                None => dst[i].push_null_at(at),
                Some((enc, s, e)) => {
                    decode_field_value_raw(enc, &raw[s..e], &mut dst[i], at, arena)?;
                }
            }
        }
        Ok(())
    }

    fn decode_key_tuple(
        spec: &LayoutSpec,
        raw: &[u8],
        at: Option<usize>,
        dst: &mut [ColumnVector],
        arena: &mut crate::ChunkArena,
        scratch: &mut ReferenceScratch,
    ) -> Result<()> {
        let max_wanted = scratch.wanted_indices.iter().copied().max();
        let scan_limit = match max_wanted {
            Some(m) => m + 1,
            None => return Ok(()),
        };
        let mut pos = 0usize;
        scratch.slices.clear();
        scratch.slices.resize(scan_limit, None);
        for (idx, field) in spec.fields.iter().take(scan_limit).enumerate() {
            let (s, e) = read_field_range_from_stream(field.encoding, raw, &mut pos)?;
            scratch.slices[idx] = Some((field.encoding, s, e));
        }
        if scan_limit == spec.fields.len() && pos != raw.len() {
            return Err(SagaxError::Layout(
                "trailing bytes in KeyTuple row".to_owned(),
            ));
        }
        for (i, &field_idx) in scratch.wanted_indices.iter().enumerate() {
            let (enc, s, e) = scratch.slices[field_idx]
                .ok_or_else(|| SagaxError::Layout("wanted key field missing".to_owned()))?;
            decode_field_value_raw(enc, &raw[s..e], &mut dst[i], at, arena)?;
        }
        Ok(())
    }
}
