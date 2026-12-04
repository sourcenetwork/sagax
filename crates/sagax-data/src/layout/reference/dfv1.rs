//! Row-at-a-time `DFV\x01` document decoding of the reference decoder: CBOR scalar decoding and
//! the document part scanner. Self-contained; shares only data types with the production decoder.

use sagax_core::{Result, SagaxError};

use super::ReferenceScratch;
use crate::layout::LayoutSpec;
use crate::vector::{ColumnData, ColumnVector, put_at};
use crate::{ChunkArena, StringView};

const MAGIC: &[u8; 4] = b"DFV\x01";
const KIND_LWW: u8 = 0;
const KIND_INT64: u8 = 1;
const KIND_FLOAT32: u8 = 2;
const KIND_FLOAT64: u8 = 3;
const KIND_CUSTOM: u8 = 6;

#[inline]
fn read_u32_be(raw: &[u8], pos: &mut usize) -> Result<u32> {
    let end = pos
        .checked_add(4)
        .ok_or_else(|| SagaxError::Layout("DFV01 u32 offset overflow".to_owned()))?;
    let bytes = raw
        .get(*pos..end)
        .ok_or_else(|| SagaxError::Layout("DFV01 truncated u32".to_owned()))?;
    *pos = end;
    Ok(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

#[inline]
fn read_cbor_uint(head_info: u8, payload: &[u8], pos: &mut usize) -> Result<u64> {
    match head_info {
        0..=23 => Ok(u64::from(head_info)),
        24 => {
            let b = *payload
                .get(*pos)
                .ok_or_else(|| SagaxError::Layout("truncated CBOR u8".to_owned()))?;
            *pos += 1;
            Ok(u64::from(b))
        }
        25 => {
            let end = *pos + 2;
            let b = payload
                .get(*pos..end)
                .ok_or_else(|| SagaxError::Layout("truncated CBOR u16".to_owned()))?;
            *pos = end;
            Ok(u64::from(u16::from_be_bytes([b[0], b[1]])))
        }
        26 => {
            let end = *pos + 4;
            let b = payload
                .get(*pos..end)
                .ok_or_else(|| SagaxError::Layout("truncated CBOR u32".to_owned()))?;
            *pos = end;
            Ok(u64::from(u32::from_be_bytes([b[0], b[1], b[2], b[3]])))
        }
        27 => {
            let end = *pos + 8;
            let b = payload
                .get(*pos..end)
                .ok_or_else(|| SagaxError::Layout("truncated CBOR u64".to_owned()))?;
            *pos = end;
            Ok(u64::from_be_bytes([
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
            ]))
        }
        _ => Err(SagaxError::Layout(
            "unsupported CBOR additional info".to_owned(),
        )),
    }
}

/// Inline zero-allocation decoder for a single CBOR scalar inside a `DFV\x01` LWW part.
///
/// Any complex CBOR structure (arrays, maps, tags, float16) returns `Err(SagaxError::Layout(..))`
/// so [`super::LayoutDecoder`] delegates cleanly to [`super::FallbackDecoder`].
pub(super) fn decode_cbor_scalar_into(
    payload: &[u8],
    col: &mut ColumnVector,
    at: Option<usize>,
    arena: &mut ChunkArena,
) -> Result<()> {
    if payload.is_empty() {
        col.push_null_at(at);
        return Ok(());
    }
    let initial = payload[0];
    let major = initial >> 5;
    let info = initial & 0x1F;
    let mut pos = 1usize;

    match major {
        0 => {
            let v = read_cbor_uint(info, payload, &mut pos)?;
            if pos != payload.len() {
                return Err(SagaxError::Layout("trailing bytes in CBOR uint".to_owned()));
            }
            match &mut col.data {
                ColumnData::Int64(dst) => {
                    let iv = i64::try_from(v)
                        .map_err(|_| SagaxError::Layout("CBOR uint exceeds i64::MAX".to_owned()))?;
                    // SAFETY: the caller meets the `Buf::lend` contract: no per-value write until the buffer is cleared or owned.
                    put_at(unsafe { dst.vec_mut() }, &mut col.validity, at, iv)?;
                }
                ColumnData::Float64(dst) => {
                    // SAFETY: the caller meets the `Buf::lend` contract: no per-value write until the buffer is cleared or owned.
                    put_at(unsafe { dst.vec_mut() }, &mut col.validity, at, v as f64)?;
                }
                _ => {
                    return Err(SagaxError::Layout(format!(
                        "CBOR uint incompatible with column {:?}",
                        col.data_type
                    )));
                }
            }
        }
        1 => {
            let v = read_cbor_uint(info, payload, &mut pos)?;
            if pos != payload.len() {
                return Err(SagaxError::Layout("trailing bytes in CBOR nint".to_owned()));
            }
            let iv = i64::try_from(v)
                .map_err(|_| SagaxError::Layout("CBOR nint underflows i64".to_owned()))
                .and_then(|u| {
                    (-1i64)
                        .checked_sub(u)
                        .ok_or_else(|| SagaxError::Layout("CBOR nint underflows i64".to_owned()))
                })?;
            match &mut col.data {
                ColumnData::Int64(dst) => {
                    // SAFETY: the caller meets the `Buf::lend` contract: no per-value write until the buffer is cleared or owned.
                    put_at(unsafe { dst.vec_mut() }, &mut col.validity, at, iv)?;
                }
                ColumnData::Float64(dst) => {
                    // SAFETY: the caller meets the `Buf::lend` contract: no per-value write until the buffer is cleared or owned.
                    put_at(unsafe { dst.vec_mut() }, &mut col.validity, at, iv as f64)?;
                }
                _ => {
                    return Err(SagaxError::Layout(format!(
                        "CBOR nint incompatible with column {:?}",
                        col.data_type
                    )));
                }
            }
        }
        2 => {
            let len = usize::try_from(read_cbor_uint(info, payload, &mut pos)?)
                .map_err(|_| SagaxError::Layout("CBOR bytes length overflow".to_owned()))?;
            let end = pos
                .checked_add(len)
                .ok_or_else(|| SagaxError::Layout("CBOR bytes offset overflow".to_owned()))?;
            let slice = payload
                .get(pos..end)
                .ok_or_else(|| SagaxError::Layout("truncated CBOR byte string".to_owned()))?;
            if end != payload.len() {
                return Err(SagaxError::Layout("trailing CBOR byte string".to_owned()));
            }
            let ColumnData::Bytes(dst) = &mut col.data else {
                return Err(SagaxError::Layout(format!(
                    "CBOR bytes incompatible with column {:?}",
                    col.data_type
                )));
            };
            put_at(
                dst,
                &mut col.validity,
                at,
                StringView::from_arena(slice, arena)?,
            )?;
        }
        3 => {
            let len = usize::try_from(read_cbor_uint(info, payload, &mut pos)?)
                .map_err(|_| SagaxError::Layout("CBOR text length overflow".to_owned()))?;
            let end = pos
                .checked_add(len)
                .ok_or_else(|| SagaxError::Layout("CBOR text offset overflow".to_owned()))?;
            let slice = payload
                .get(pos..end)
                .ok_or_else(|| SagaxError::Layout("truncated CBOR text string".to_owned()))?;
            if end != payload.len() {
                return Err(SagaxError::Layout("trailing CBOR text string".to_owned()));
            }
            let ColumnData::String(dst) = &mut col.data else {
                return Err(SagaxError::Layout(format!(
                    "CBOR text incompatible with column {:?}",
                    col.data_type
                )));
            };
            let _ = core::str::from_utf8(slice)
                .map_err(|_| SagaxError::Layout("invalid UTF-8 in CBOR text".to_owned()))?;
            put_at(
                dst,
                &mut col.validity,
                at,
                StringView::from_arena(slice, arena)?,
            )?;
        }
        7 => match info {
            20 | 21 => {
                if pos != payload.len() {
                    return Err(SagaxError::Layout("trailing bytes in CBOR bool".to_owned()));
                }
                let ColumnData::Bool(dst) = &mut col.data else {
                    return Err(SagaxError::Layout(format!(
                        "CBOR bool incompatible with column {:?}",
                        col.data_type
                    )));
                };
                put_at(dst, &mut col.validity, at, u8::from(info == 21))?;
            }
            22 | 23 => {
                if pos != payload.len() {
                    return Err(SagaxError::Layout("trailing bytes in CBOR null".to_owned()));
                }
                col.push_null_at(at);
            }
            26 => {
                let end = pos + 4;
                let b = payload
                    .get(pos..end)
                    .ok_or_else(|| SagaxError::Layout("truncated CBOR f32".to_owned()))?;
                if end != payload.len() {
                    return Err(SagaxError::Layout("trailing bytes in CBOR f32".to_owned()));
                }
                let ColumnData::Float64(dst) = &mut col.data else {
                    return Err(SagaxError::Layout(format!(
                        "CBOR f32 incompatible with column {:?}",
                        col.data_type
                    )));
                };
                put_at(
                    // SAFETY: the caller meets the `Buf::lend` contract: no per-value write until the buffer is cleared or owned.
                    unsafe { dst.vec_mut() },
                    &mut col.validity,
                    at,
                    f64::from(f32::from_be_bytes([b[0], b[1], b[2], b[3]])),
                )?;
            }
            27 => {
                let end = pos + 8;
                let b = payload
                    .get(pos..end)
                    .ok_or_else(|| SagaxError::Layout("truncated CBOR f64".to_owned()))?;
                if end != payload.len() {
                    return Err(SagaxError::Layout("trailing bytes in CBOR f64".to_owned()));
                }
                let ColumnData::Float64(dst) = &mut col.data else {
                    return Err(SagaxError::Layout(format!(
                        "CBOR f64 incompatible with column {:?}",
                        col.data_type
                    )));
                };
                put_at(
                    // SAFETY: the caller meets the `Buf::lend` contract: no per-value write until the buffer is cleared or owned.
                    unsafe { dst.vec_mut() },
                    &mut col.validity,
                    at,
                    f64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
                )?;
            }
            _ => {
                return Err(SagaxError::Layout(
                    "unsupported CBOR simple/float item".to_owned(),
                ));
            }
        },
        _ => {
            return Err(SagaxError::Layout(format!(
                "unsupported CBOR major type {major} for fast path"
            )));
        }
    }
    Ok(())
}

/// Decode a single `DFV\x01` document blob, parsing ONLY requested `scratch.wanted_indices`.
pub(super) fn decode_defra_dfv1(
    spec: &LayoutSpec,
    field_names: &[String],
    raw: &[u8],
    dst: &mut [ColumnVector],
    at: Option<usize>,
    arena: &mut ChunkArena,
    scratch: &mut ReferenceScratch,
) -> Result<()> {
    if raw.len() < 8 || &raw[..4] != MAGIC {
        return Err(SagaxError::Layout("not a DFV\\x01 blob".to_owned()));
    }
    let mut pos = 4usize;
    let count = read_u32_be(raw, &mut pos)? as usize;
    if count > (raw.len() - pos) / 21 {
        return Err(SagaxError::Layout(
            "DFV01 part count exceeds bounds".to_owned(),
        ));
    }

    scratch.dfv1_matched.clear();
    scratch
        .dfv1_matched
        .resize(scratch.wanted_indices.len(), None);
    let target_matches = scratch.wanted_indices.len();
    let mut matched_count = 0usize;

    for _ in 0..count {
        // id: u32 BE
        let end_id = pos
            .checked_add(4)
            .ok_or_else(|| SagaxError::Layout("DFV01 id overflow".to_owned()))?;
        if end_id >= raw.len() {
            return Err(SagaxError::Layout("DFV01 truncated id".to_owned()));
        }
        pos = end_id;

        let kind = raw[pos];
        pos += 1;
        if kind == KIND_CUSTOM {
            let clen = usize::from(
                *raw.get(pos)
                    .ok_or_else(|| SagaxError::Layout("DFV01 truncated custom len".to_owned()))?,
            );
            pos = pos
                .checked_add(1 + clen)
                .ok_or_else(|| SagaxError::Layout("DFV01 custom name overflow".to_owned()))?;
            if pos > raw.len() {
                return Err(SagaxError::Layout("DFV01 truncated custom name".to_owned()));
            }
        }

        // priority: u64 BE
        let end_prio = pos
            .checked_add(8)
            .ok_or_else(|| SagaxError::Layout("DFV01 priority overflow".to_owned()))?;
        if end_prio > raw.len() {
            return Err(SagaxError::Layout("DFV01 truncated priority".to_owned()));
        }
        pos = end_prio;

        let name_len = read_u32_be(raw, &mut pos)? as usize;
        let name_end = pos
            .checked_add(name_len)
            .ok_or_else(|| SagaxError::Layout("DFV01 name overflow".to_owned()))?;
        let name = raw
            .get(pos..name_end)
            .ok_or_else(|| SagaxError::Layout("DFV01 truncated name".to_owned()))?;
        pos = name_end;

        let val_len = read_u32_be(raw, &mut pos)? as usize;
        let val_start = pos;
        let val_end = pos
            .checked_add(val_len)
            .ok_or_else(|| SagaxError::Layout("DFV01 value overflow".to_owned()))?;
        if val_end > raw.len() {
            return Err(SagaxError::Layout("DFV01 truncated value".to_owned()));
        }
        pos = val_end;

        if matched_count < target_matches {
            for (w_i, &field_idx) in scratch.wanted_indices.iter().enumerate() {
                if scratch.dfv1_matched[w_i].is_none() {
                    let fname = field_names
                        .get(field_idx)
                        .map(String::as_bytes)
                        .unwrap_or(b"");
                    if name.len() == fname.len() && name == fname {
                        scratch.dfv1_matched[w_i] = Some((kind, val_start, val_end));
                        matched_count += 1;
                    }
                }
            }
        }
    }

    if pos != raw.len() {
        return Err(SagaxError::Layout("trailing bytes in DFV01 row".to_owned()));
    }

    for (i, slot) in scratch.dfv1_matched.iter().enumerate() {
        let Some((kind, s, e)) = *slot else {
            let _ = spec;
            dst[i].push_null_at(at);
            continue;
        };
        let payload = &raw[s..e];
        match kind {
            KIND_LWW => decode_cbor_scalar_into(payload, &mut dst[i], at, arena)?,
            KIND_INT64 => {
                let v = if payload.is_empty() {
                    0i64
                } else if payload.len() == 8 {
                    i64::from_be_bytes([
                        payload[0], payload[1], payload[2], payload[3], payload[4], payload[5],
                        payload[6], payload[7],
                    ])
                } else {
                    return Err(SagaxError::Layout(
                        "invalid DFV01 Int64 counter len".to_owned(),
                    ));
                };
                match &mut dst[i].data {
                    ColumnData::Int64(vec) => {
                        // SAFETY: the caller meets the `Buf::lend` contract: no per-value write until the buffer is cleared or owned.
                        put_at(unsafe { vec.vec_mut() }, &mut dst[i].validity, at, v)?;
                    }
                    ColumnData::Float64(vec) => {
                        // SAFETY: the caller meets the `Buf::lend` contract: no per-value write until the buffer is cleared or owned.
                        put_at(unsafe { vec.vec_mut() }, &mut dst[i].validity, at, v as f64)?;
                    }
                    _ => return Err(SagaxError::Layout("DFV01 Int64 type mismatch".to_owned())),
                }
            }
            KIND_FLOAT32 => {
                let v = if payload.is_empty() {
                    0.0f64
                } else if payload.len() == 4 {
                    f64::from(f32::from_be_bytes([
                        payload[0], payload[1], payload[2], payload[3],
                    ]))
                } else {
                    return Err(SagaxError::Layout(
                        "invalid DFV01 Float32 counter len".to_owned(),
                    ));
                };
                let ColumnData::Float64(vec) = &mut dst[i].data else {
                    return Err(SagaxError::Layout("DFV01 Float32 type mismatch".to_owned()));
                };
                // SAFETY: the caller meets the `Buf::lend` contract: no per-value write until the buffer is cleared or owned.
                put_at(unsafe { vec.vec_mut() }, &mut dst[i].validity, at, v)?;
            }
            KIND_FLOAT64 => {
                let v = if payload.is_empty() {
                    0.0f64
                } else if payload.len() == 8 {
                    f64::from_be_bytes([
                        payload[0], payload[1], payload[2], payload[3], payload[4], payload[5],
                        payload[6], payload[7],
                    ])
                } else {
                    return Err(SagaxError::Layout(
                        "invalid DFV01 Float64 counter len".to_owned(),
                    ));
                };
                let ColumnData::Float64(vec) = &mut dst[i].data else {
                    return Err(SagaxError::Layout("DFV01 Float64 type mismatch".to_owned()));
                };
                // SAFETY: the caller meets the `Buf::lend` contract: no per-value write until the buffer is cleared or owned.
                put_at(unsafe { vec.vec_mut() }, &mut dst[i].validity, at, v)?;
            }
            _ => {
                return Err(SagaxError::Layout(format!(
                    "DFV01 part kind {kind} requires host fallback"
                )));
            }
        }
    }
    Ok(())
}
