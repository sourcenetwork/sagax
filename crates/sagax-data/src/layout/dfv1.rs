//! Native zero-copy decoder (and test encoder) for DefraDB's `DFV\x01` CRDT stored value format.

use sagax_core::{DataType, Result, SagaxError, ScalarValue};

use super::LayoutSpec;
use super::miss::{DecodeMiss, Miss, put_miss};
use super::program::{DecodeProgram, SlotTable, bucket};
use crate::StringView;
use crate::vector::{ColumnData, ColumnVector};

const MAGIC: &[u8; 4] = b"DFV\x01";
const KIND_LWW: u8 = 0;
pub(super) const KIND_INT64: u8 = 1;
const KIND_FLOAT32: u8 = 2;
pub(super) const KIND_FLOAT64: u8 = 3;
const KIND_CUSTOM: u8 = 6;

#[inline]
fn read_u32_be(raw: &[u8], pos: &mut usize) -> Miss<u32> {
    let end = pos
        .checked_add(4)
        .ok_or(DecodeMiss::Msg("DFV01 u32 offset overflow"))?;
    let bytes = raw
        .get(*pos..end)
        .ok_or(DecodeMiss::Msg("DFV01 truncated u32"))?;
    *pos = end;
    Ok(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

#[inline]
fn read_cbor_uint(head_info: u8, payload: &[u8], pos: &mut usize) -> Miss<u64> {
    match head_info {
        0..=23 => Ok(u64::from(head_info)),
        24 => {
            let b = *payload
                .get(*pos)
                .ok_or(DecodeMiss::Msg("truncated CBOR u8"))?;
            *pos += 1;
            Ok(u64::from(b))
        }
        25 => {
            let end = *pos + 2;
            let b = payload
                .get(*pos..end)
                .ok_or(DecodeMiss::Msg("truncated CBOR u16"))?;
            *pos = end;
            Ok(u64::from(u16::from_be_bytes([b[0], b[1]])))
        }
        26 => {
            let end = *pos + 4;
            let b = payload
                .get(*pos..end)
                .ok_or(DecodeMiss::Msg("truncated CBOR u32"))?;
            *pos = end;
            Ok(u64::from(u32::from_be_bytes([b[0], b[1], b[2], b[3]])))
        }
        27 => {
            let end = *pos + 8;
            let b = payload
                .get(*pos..end)
                .ok_or(DecodeMiss::Msg("truncated CBOR u64"))?;
            *pos = end;
            Ok(u64::from_be_bytes([
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
            ]))
        }
        _ => Err(DecodeMiss::Msg("unsupported CBOR additional info")),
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
) -> Miss<()> {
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
                return Err(DecodeMiss::Msg("trailing bytes in CBOR uint"));
            }
            match &mut col.data {
                ColumnData::Int64(dst) => {
                    let iv = i64::try_from(v)
                        .map_err(|_| DecodeMiss::Msg("CBOR uint exceeds i64::MAX"))?;
                    // SAFETY: the caller meets the `Buf::lend` contract: no per-value write until the buffer is cleared or owned.
                    put_miss(unsafe { dst.vec_mut() }, &mut col.validity, at, iv)?;
                }
                ColumnData::Float64(dst) => {
                    // SAFETY: the caller meets the `Buf::lend` contract: no per-value write until the buffer is cleared or owned.
                    put_miss(unsafe { dst.vec_mut() }, &mut col.validity, at, v as f64)?;
                }
                _ => {
                    return Err(DecodeMiss::CborIncompatible {
                        item: "uint",
                        col: 0,
                    });
                }
            }
        }
        1 => {
            let v = read_cbor_uint(info, payload, &mut pos)?;
            if pos != payload.len() {
                return Err(DecodeMiss::Msg("trailing bytes in CBOR nint"));
            }
            let iv = i64::try_from(v)
                .map_err(|_| DecodeMiss::Msg("CBOR nint underflows i64"))
                .and_then(|u| {
                    (-1i64)
                        .checked_sub(u)
                        .ok_or(DecodeMiss::Msg("CBOR nint underflows i64"))
                })?;
            match &mut col.data {
                ColumnData::Int64(dst) => {
                    // SAFETY: the caller meets the `Buf::lend` contract: no per-value write until the buffer is cleared or owned.
                    put_miss(unsafe { dst.vec_mut() }, &mut col.validity, at, iv)?;
                }
                ColumnData::Float64(dst) => {
                    // SAFETY: the caller meets the `Buf::lend` contract: no per-value write until the buffer is cleared or owned.
                    put_miss(unsafe { dst.vec_mut() }, &mut col.validity, at, iv as f64)?;
                }
                _ => {
                    return Err(DecodeMiss::CborIncompatible {
                        item: "nint",
                        col: 0,
                    });
                }
            }
        }
        2 => {
            let len = usize::try_from(read_cbor_uint(info, payload, &mut pos)?)
                .map_err(|_| DecodeMiss::Msg("CBOR bytes length overflow"))?;
            let end = pos
                .checked_add(len)
                .ok_or(DecodeMiss::Msg("CBOR bytes offset overflow"))?;
            let slice = payload
                .get(pos..end)
                .ok_or(DecodeMiss::Msg("truncated CBOR byte string"))?;
            if end != payload.len() {
                return Err(DecodeMiss::Msg("trailing CBOR byte string"));
            }
            let ColumnData::Bytes(dst) = &mut col.data else {
                return Err(DecodeMiss::CborIncompatible {
                    item: "bytes",
                    col: 0,
                });
            };
            put_miss(
                dst,
                &mut col.validity,
                at,
                // SAFETY: contract P (layout/program.rs): the bytes are the page lent to this
                // resume; every holder that outlives it copies.
                unsafe { StringView::from_borrowed(slice) },
            )?;
        }
        3 => {
            let len = usize::try_from(read_cbor_uint(info, payload, &mut pos)?)
                .map_err(|_| DecodeMiss::Msg("CBOR text length overflow"))?;
            let end = pos
                .checked_add(len)
                .ok_or(DecodeMiss::Msg("CBOR text offset overflow"))?;
            let slice = payload
                .get(pos..end)
                .ok_or(DecodeMiss::Msg("truncated CBOR text string"))?;
            if end != payload.len() {
                return Err(DecodeMiss::Msg("trailing CBOR text string"));
            }
            let ColumnData::String(dst) = &mut col.data else {
                return Err(DecodeMiss::CborIncompatible {
                    item: "text",
                    col: 0,
                });
            };
            let _ = core::str::from_utf8(slice)
                .map_err(|_| DecodeMiss::Msg("invalid UTF-8 in CBOR text"))?;
            put_miss(
                dst,
                &mut col.validity,
                at,
                // SAFETY: contract P (layout/program.rs): the bytes are the page lent to this
                // resume; every holder that outlives it copies.
                unsafe { StringView::from_borrowed(slice) },
            )?;
        }
        7 => match info {
            20 | 21 => {
                if pos != payload.len() {
                    return Err(DecodeMiss::Msg("trailing bytes in CBOR bool"));
                }
                let ColumnData::Bool(dst) = &mut col.data else {
                    return Err(DecodeMiss::CborIncompatible {
                        item: "bool",
                        col: 0,
                    });
                };
                put_miss(dst, &mut col.validity, at, u8::from(info == 21))?;
            }
            22 | 23 => {
                if pos != payload.len() {
                    return Err(DecodeMiss::Msg("trailing bytes in CBOR null"));
                }
                col.push_null_at(at);
            }
            26 => {
                let end = pos + 4;
                let b = payload
                    .get(pos..end)
                    .ok_or(DecodeMiss::Msg("truncated CBOR f32"))?;
                if end != payload.len() {
                    return Err(DecodeMiss::Msg("trailing bytes in CBOR f32"));
                }
                let ColumnData::Float64(dst) = &mut col.data else {
                    return Err(DecodeMiss::CborIncompatible {
                        item: "f32",
                        col: 0,
                    });
                };
                put_miss(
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
                    .ok_or(DecodeMiss::Msg("truncated CBOR f64"))?;
                if end != payload.len() {
                    return Err(DecodeMiss::Msg("trailing bytes in CBOR f64"));
                }
                let ColumnData::Float64(dst) = &mut col.data else {
                    return Err(DecodeMiss::CborIncompatible {
                        item: "f64",
                        col: 0,
                    });
                };
                put_miss(
                    // SAFETY: the caller meets the `Buf::lend` contract: no per-value write until the buffer is cleared or owned.
                    unsafe { dst.vec_mut() },
                    &mut col.validity,
                    at,
                    f64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
                )?;
            }
            _ => {
                return Err(DecodeMiss::Msg("unsupported CBOR simple/float item"));
            }
        },
        _ => {
            return Err(DecodeMiss::CborMajor(major));
        }
    }
    Ok(())
}

/// Frame one `DFV\x01` document and record the byte range and kind of every wanted part.
///
/// Every frame is checked to the end of the row (header bounds, count bound, no trailing bytes),
/// but once every wanted name is matched the remaining parts are only skipped by length: no name
/// lookup. The first occurrence of a name wins.
pub(super) fn walk_dfv1(
    program: &DecodeProgram,
    raw: &[u8],
    r: usize,
    table: &mut SlotTable,
) -> Miss<()> {
    if raw.len() < 8 || &raw[..4] != MAGIC {
        return Err(DecodeMiss::Msg("not a DFV\\x01 blob"));
    }
    let mut pos = 4usize;
    let count = read_u32_be(raw, &mut pos)? as usize;
    if count > (raw.len() - pos) / 21 {
        return Err(DecodeMiss::Msg("DFV01 part count exceeds bounds"));
    }
    let words = program.words;
    let slots = program.slots.len();
    for (w, m) in table.unmatched.iter_mut().enumerate() {
        let used = slots.saturating_sub(w * 64).min(64);
        *m = if used == 64 {
            u64::MAX
        } else {
            (1u64 << used) - 1
        };
    }
    let mut left = slots;

    for _ in 0..count {
        // id: u32 BE
        let end_id = pos
            .checked_add(4)
            .ok_or(DecodeMiss::Msg("DFV01 id overflow"))?;
        if end_id >= raw.len() {
            return Err(DecodeMiss::Msg("DFV01 truncated id"));
        }
        pos = end_id;

        let kind = raw[pos];
        pos += 1;
        if kind == KIND_CUSTOM {
            let clen = usize::from(
                *raw.get(pos)
                    .ok_or(DecodeMiss::Msg("DFV01 truncated custom len"))?,
            );
            pos = pos
                .checked_add(1 + clen)
                .ok_or(DecodeMiss::Msg("DFV01 custom name overflow"))?;
            if pos > raw.len() {
                return Err(DecodeMiss::Msg("DFV01 truncated custom name"));
            }
        }

        // priority: u64 BE
        let end_prio = pos
            .checked_add(8)
            .ok_or(DecodeMiss::Msg("DFV01 priority overflow"))?;
        if end_prio > raw.len() {
            return Err(DecodeMiss::Msg("DFV01 truncated priority"));
        }
        pos = end_prio;

        let name_len = read_u32_be(raw, &mut pos)? as usize;
        let name_end = pos
            .checked_add(name_len)
            .ok_or(DecodeMiss::Msg("DFV01 name overflow"))?;
        let name = raw
            .get(pos..name_end)
            .ok_or(DecodeMiss::Msg("DFV01 truncated name"))?;
        pos = name_end;

        let val_len = read_u32_be(raw, &mut pos)? as usize;
        let val_start = pos;
        let val_end = pos
            .checked_add(val_len)
            .ok_or(DecodeMiss::Msg("DFV01 value overflow"))?;
        if val_end > raw.len() {
            return Err(DecodeMiss::Msg("DFV01 truncated value"));
        }
        pos = val_end;

        if left == 0 {
            continue;
        }
        let base = bucket(name) * words;
        for w in 0..words {
            let (Some(&cand), Some(open)) = (program.cand.get(base + w), table.unmatched.get(w))
            else {
                break;
            };
            let mut m = cand & *open;
            while m != 0 {
                let bit = m.trailing_zeros() as usize;
                m &= m - 1;
                let slot = w * 64 + bit;
                if name == program.name(slot) {
                    table.put(slot, r, val_start as u32, val_end as u32, kind);
                    table.unmatched[w] &= !(1u64 << bit);
                    left -= 1;
                }
            }
        }
    }

    if pos != raw.len() {
        return Err(DecodeMiss::Msg("trailing bytes in DFV01 row"));
    }
    Ok(())
}

/// Convert one recorded `DFV\x01` part payload of part `kind` into `col`.
pub(super) fn convert_dfv1_value(
    kind: u8,
    payload: &[u8],
    col: &mut ColumnVector,
    at: Option<usize>,
) -> Miss<()> {
    match kind {
        KIND_LWW => decode_cbor_scalar_into(payload, col, at)?,
        KIND_INT64 => {
            let v = if payload.is_empty() {
                0i64
            } else if let Ok(b) = <[u8; 8]>::try_from(payload) {
                i64::from_be_bytes(b)
            } else {
                return Err(DecodeMiss::Msg("invalid DFV01 Int64 counter len"));
            };
            match &mut col.data {
                // SAFETY: the caller meets the `Buf::lend` contract: no per-value write until the buffer is cleared or owned.
                ColumnData::Int64(vec) => {
                    put_miss(unsafe { vec.vec_mut() }, &mut col.validity, at, v)?
                }
                ColumnData::Float64(vec) => {
                    // SAFETY: the caller meets the `Buf::lend` contract: no per-value write until the buffer is cleared or owned.
                    put_miss(unsafe { vec.vec_mut() }, &mut col.validity, at, v as f64)?
                }
                _ => return Err(DecodeMiss::Msg("DFV01 Int64 type mismatch")),
            }
        }
        KIND_FLOAT32 => {
            let v = if payload.is_empty() {
                0.0f64
            } else if let Ok(b) = <[u8; 4]>::try_from(payload) {
                f64::from(f32::from_be_bytes(b))
            } else {
                return Err(DecodeMiss::Msg("invalid DFV01 Float32 counter len"));
            };
            let ColumnData::Float64(vec) = &mut col.data else {
                return Err(DecodeMiss::Msg("DFV01 Float32 type mismatch"));
            };
            // SAFETY: the caller meets the `Buf::lend` contract: no per-value write until the buffer is cleared or owned.
            put_miss(unsafe { vec.vec_mut() }, &mut col.validity, at, v)?;
        }
        KIND_FLOAT64 => {
            let v = if payload.is_empty() {
                0.0f64
            } else if let Ok(b) = <[u8; 8]>::try_from(payload) {
                f64::from_be_bytes(b)
            } else {
                return Err(DecodeMiss::Msg("invalid DFV01 Float64 counter len"));
            };
            let ColumnData::Float64(vec) = &mut col.data else {
                return Err(DecodeMiss::Msg("DFV01 Float64 type mismatch"));
            };
            // SAFETY: the caller meets the `Buf::lend` contract: no per-value write until the buffer is cleared or owned.
            put_miss(unsafe { vec.vec_mut() }, &mut col.validity, at, v)?;
        }
        _ => return Err(DecodeMiss::DfvKind(kind)),
    }
    Ok(())
}

fn write_cbor_uint(major_shift: u8, v: u64, out: &mut Vec<u8>) {
    if v <= 23 {
        out.push(major_shift | (v as u8));
    } else if v <= u64::from(u8::MAX) {
        out.push(major_shift | 24);
        out.push(v as u8);
    } else if v <= u64::from(u16::MAX) {
        out.push(major_shift | 25);
        out.extend_from_slice(&(v as u16).to_be_bytes());
    } else if v <= u64::from(u32::MAX) {
        out.push(major_shift | 26);
        out.extend_from_slice(&(v as u32).to_be_bytes());
    } else {
        out.push(major_shift | 27);
        out.extend_from_slice(&v.to_be_bytes());
    }
}

/// Encode scalar values into `DFV\x01` format (helper for [`super::LayoutEncoder`] and tests).
pub(super) fn encode_defra_dfv1(
    spec: &LayoutSpec,
    field_names: &[String],
    values: &[ScalarValue],
    out: &mut Vec<u8>,
) -> Result<()> {
    let mut parts: Vec<(u32, &str, Vec<u8>)> = Vec::with_capacity(values.len());
    for (idx, (field, val)) in spec.fields.iter().zip(values.iter()).enumerate() {
        let Some(name) = field_names.get(idx) else {
            return Err(SagaxError::Layout("missing DFV01 field name".to_owned()));
        };
        let mut cbor = Vec::new();
        match val {
            ScalarValue::Null => {}
            ScalarValue::Bool(b) => cbor.push(if *b { 0xF5 } else { 0xF4 }),
            ScalarValue::Int64(i) => {
                if *i >= 0 {
                    write_cbor_uint(0x00, *i as u64, &mut cbor);
                } else {
                    let mag = (-1i64)
                        .checked_sub(*i)
                        .map(|x| x as u64)
                        .unwrap_or(i64::MAX as u64);
                    write_cbor_uint(0x20, mag, &mut cbor);
                }
            }
            ScalarValue::Float64(f) => {
                cbor.push(0xFB);
                cbor.extend_from_slice(&f.to_be_bytes());
            }
            ScalarValue::String(s) => {
                write_cbor_uint(0x60, s.len() as u64, &mut cbor);
                cbor.extend_from_slice(s.as_bytes());
            }
            ScalarValue::Bytes(b) => {
                write_cbor_uint(0x40, b.len() as u64, &mut cbor);
                cbor.extend_from_slice(b);
            }
            _ => {
                return Err(SagaxError::Layout(format!(
                    "unsupported ScalarValue {val:?} for DFV01 encoder"
                )));
            }
        }
        let id = if field.wire_tag == 0 {
            (idx + 1) as u32
        } else {
            field.wire_tag
        };
        if !cbor.is_empty()
            || matches!(
                field.data_type,
                DataType::Int64
                    | DataType::String
                    | DataType::Float64
                    | DataType::Bool
                    | DataType::Bytes
            )
        {
            parts.push((id, name.as_str(), cbor));
        }
    }
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&(parts.len() as u32).to_be_bytes());
    for (id, name, val) in parts {
        out.extend_from_slice(&id.to_be_bytes());
        out.push(KIND_LWW);
        out.extend_from_slice(&1u64.to_be_bytes());
        out.extend_from_slice(&(name.len() as u32).to_be_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&(val.len() as u32).to_be_bytes());
        out.extend_from_slice(&val);
    }
    Ok(())
}
