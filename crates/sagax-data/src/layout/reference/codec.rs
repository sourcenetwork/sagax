//! Row-at-a-time codec helpers of the reference decoder: varint and field readers, field range
//! scanning and the per-encoding value decoders. Self-contained; shares only data types with
//! the production decoder.

use sagax_core::{JsonValue, Result, SagaxError, ScalarValue};

use super::dfv1::decode_cbor_scalar_into;
use crate::layout::FieldEncoding;
use crate::string_view::StringView;
use crate::vector::{ColumnData, ColumnVector, put_at};

const MAX_JSON_DEPTH: usize = 64;
const MAX_LIST_ELEMENTS: usize = 65_536;

pub(super) fn read_byte(raw: &[u8], pos: &mut usize) -> Result<u8> {
    let b = *raw
        .get(*pos)
        .ok_or_else(|| SagaxError::Layout("unexpected EOF".to_owned()))?;
    *pos += 1;
    Ok(b)
}

/// Read one LEB128 varint. The one-byte case is inlined into the per-part decode loops so a
/// row's tags and lengths cost no call; longer varints take the out-of-line loop.
#[inline]
pub(super) fn read_uvarint(raw: &[u8], pos: &mut usize) -> Result<u64> {
    if let Some(&b) = raw.get(*pos)
        && b < 0x80
    {
        *pos += 1;
        return Ok(u64::from(b));
    }
    read_uvarint_multi(raw, pos)
}

#[inline(never)]
fn read_uvarint_multi(raw: &[u8], pos: &mut usize) -> Result<u64> {
    let mut out = 0u64;
    let mut shift = 0u32;
    for _ in 0..10 {
        let b = read_byte(raw, pos)?;
        out |= u64::from(b & 0x7F) << shift;
        if (b & 0x80) == 0 {
            return Ok(out);
        }
        shift += 7;
    }
    Err(SagaxError::Layout("varint exceeds 10 bytes".to_owned()))
}

pub(super) fn zigzag_decode(u: u64) -> i64 {
    ((u >> 1) as i64) ^ (-((u & 1) as i64))
}

pub(super) fn read_field_range_from_stream(
    enc: FieldEncoding,
    raw: &[u8],
    pos: &mut usize,
) -> Result<(usize, usize)> {
    let start = *pos;
    match enc {
        FieldEncoding::BoolByte => {
            let _ = read_byte(raw, pos)?;
            Ok((start, *pos))
        }
        FieldEncoding::FixedI64Le
        | FieldEncoding::FixedI64Be
        | FieldEncoding::FixedF64Le
        | FieldEncoding::FixedF64Be => {
            let end = start
                .checked_add(8)
                .ok_or_else(|| SagaxError::Layout("offset overflow".to_owned()))?;
            if end > raw.len() {
                return Err(SagaxError::Layout("truncated 8-byte field".to_owned()));
            }
            *pos = end;
            Ok((start, end))
        }
        FieldEncoding::VarIntUnsigned | FieldEncoding::VarIntSigned => {
            let _ = read_uvarint(raw, pos)?;
            Ok((start, *pos))
        }
        FieldEncoding::LengthPrefixedString
        | FieldEncoding::LengthPrefixedBytes
        | FieldEncoding::JsonBytes
        | FieldEncoding::OpaqueHostStep(_)
        | FieldEncoding::List => {
            let len = read_uvarint(raw, pos)? as usize;
            let body_start = *pos;
            let end = body_start
                .checked_add(len)
                .ok_or_else(|| SagaxError::Layout("length overflow".to_owned()))?;
            if end > raw.len() {
                return Err(SagaxError::Layout(
                    "truncated length-prefixed field".to_owned(),
                ));
            }
            *pos = end;
            Ok((body_start, end))
        }
        FieldEncoding::FixedFloat32Vec(dim) => {
            let byte_len = (dim as usize)
                .checked_mul(4)
                .ok_or_else(|| SagaxError::Layout("vec length overflow".to_owned()))?;
            let end = start
                .checked_add(byte_len)
                .ok_or_else(|| SagaxError::Layout("vec length overflow".to_owned()))?;
            if end > raw.len() {
                return Err(SagaxError::Layout("truncated FixedVector field".to_owned()));
            }
            *pos = end;
            Ok((start, end))
        }
        FieldEncoding::SelfDescribingScalar => {
            let tag = read_byte(raw, pos)?;
            match tag {
                0 => {}
                1 | 2 => {
                    let _ = read_byte(raw, pos)?;
                }
                3..=6 => {
                    let end = (*pos)
                        .checked_add(8)
                        .ok_or_else(|| SagaxError::Layout("scalar offset overflow".to_owned()))?;
                    if end > raw.len() {
                        return Err(SagaxError::Layout("truncated scalar".to_owned()));
                    }
                    *pos = end;
                }
                7 | 8 => {
                    let len = read_uvarint(raw, pos)? as usize;
                    let end = (*pos).checked_add(len).ok_or_else(|| {
                        SagaxError::Layout("scalar string length overflow".to_owned())
                    })?;
                    if end > raw.len() {
                        return Err(SagaxError::Layout("truncated scalar string".to_owned()));
                    }
                    *pos = end;
                }
                _ => return Err(SagaxError::Layout(format!("unknown scalar tag {tag}"))),
            }
            Ok((start, *pos))
        }
        FieldEncoding::DefraCborScalar => Err(SagaxError::Layout(
            "DefraCborScalar is only valid inside DefraDfv1".to_owned(),
        )),
    }
}

/// Decode a pre-framed part payload (used by `TaggedPartList` where part len already bounded the slice).
pub(super) fn decode_field_payload(
    enc: FieldEncoding,
    payload: &[u8],
    col: &mut ColumnVector,
    at: Option<usize>,
    arena: &mut crate::ChunkArena,
) -> Result<()> {
    match enc {
        FieldEncoding::LengthPrefixedString => decode_string_slice(payload, col, at, arena),
        FieldEncoding::LengthPrefixedBytes | FieldEncoding::OpaqueHostStep(_) => {
            decode_bytes_slice(payload, col, at, arena)
        }
        FieldEncoding::JsonBytes => decode_json_slice(payload, col),
        _ => decode_field_value_raw(enc, payload, col, at, arena),
    }
}

pub(super) fn decode_field_value_raw(
    enc: FieldEncoding,
    payload: &[u8],
    col: &mut ColumnVector,
    at: Option<usize>,
    arena: &mut crate::ChunkArena,
) -> Result<()> {
    match (enc, &mut col.data) {
        (FieldEncoding::BoolByte, ColumnData::Bool(dst)) => {
            if payload.len() != 1 {
                return Err(SagaxError::Layout("invalid BoolByte len".to_owned()));
            }
            put_at(dst, &mut col.validity, at, u8::from(payload[0] != 0))?;
        }
        (FieldEncoding::FixedI64Le, ColumnData::Int64(dst) | ColumnData::Timestamp(dst)) => {
            if payload.len() != 8 {
                return Err(SagaxError::Layout("invalid FixedI64Le len".to_owned()));
            }
            put_at(
                // SAFETY: the caller meets the `Buf::lend` contract: no per-value write until the buffer is cleared or owned.
                unsafe { dst.vec_mut() },
                &mut col.validity,
                at,
                i64::from_le_bytes(
                    payload
                        .try_into()
                        .map_err(|_| SagaxError::Layout("slice conversion failed".to_owned()))?,
                ),
            )?;
        }
        (FieldEncoding::FixedI64Be, ColumnData::Int64(dst) | ColumnData::Timestamp(dst)) => {
            if payload.len() != 8 {
                return Err(SagaxError::Layout("invalid FixedI64Be len".to_owned()));
            }
            put_at(
                // SAFETY: the caller meets the `Buf::lend` contract: no per-value write until the buffer is cleared or owned.
                unsafe { dst.vec_mut() },
                &mut col.validity,
                at,
                i64::from_be_bytes(
                    payload
                        .try_into()
                        .map_err(|_| SagaxError::Layout("slice conversion failed".to_owned()))?,
                ),
            )?;
        }
        (FieldEncoding::FixedF64Le, ColumnData::Float64(dst)) => {
            if payload.len() != 8 {
                return Err(SagaxError::Layout("invalid FixedF64Le len".to_owned()));
            }
            put_at(
                // SAFETY: the caller meets the `Buf::lend` contract: no per-value write until the buffer is cleared or owned.
                unsafe { dst.vec_mut() },
                &mut col.validity,
                at,
                f64::from_le_bytes(
                    payload
                        .try_into()
                        .map_err(|_| SagaxError::Layout("slice conversion failed".to_owned()))?,
                ),
            )?;
        }
        (FieldEncoding::FixedF64Be, ColumnData::Float64(dst)) => {
            if payload.len() != 8 {
                return Err(SagaxError::Layout("invalid FixedF64Be len".to_owned()));
            }
            put_at(
                // SAFETY: the caller meets the `Buf::lend` contract: no per-value write until the buffer is cleared or owned.
                unsafe { dst.vec_mut() },
                &mut col.validity,
                at,
                f64::from_be_bytes(
                    payload
                        .try_into()
                        .map_err(|_| SagaxError::Layout("slice conversion failed".to_owned()))?,
                ),
            )?;
        }
        (FieldEncoding::VarIntUnsigned, ColumnData::Int64(dst) | ColumnData::Timestamp(dst)) => {
            let mut pos = 0usize;
            let v = read_uvarint(payload, &mut pos)?;
            if pos != payload.len() {
                return Err(SagaxError::Layout(
                    "trailing bytes in VarIntUnsigned payload".to_owned(),
                ));
            }
            let i = i64::try_from(v)
                .map_err(|_| SagaxError::Layout("unsigned varint exceeds i64::MAX".to_owned()))?;
            // SAFETY: the caller meets the `Buf::lend` contract: no per-value write until the buffer is cleared or owned.
            put_at(unsafe { dst.vec_mut() }, &mut col.validity, at, i)?;
        }
        (FieldEncoding::VarIntSigned, ColumnData::Int64(dst) | ColumnData::Timestamp(dst)) => {
            let mut pos = 0usize;
            let v = read_uvarint(payload, &mut pos)?;
            if pos != payload.len() {
                return Err(SagaxError::Layout(
                    "trailing bytes in VarIntSigned payload".to_owned(),
                ));
            }
            // SAFETY: the caller meets the `Buf::lend` contract: no per-value write until the buffer is cleared or owned.
            put_at(
                unsafe { dst.vec_mut() },
                &mut col.validity,
                at,
                zigzag_decode(v),
            )?;
        }
        (FieldEncoding::LengthPrefixedString, _) => decode_string_slice(payload, col, at, arena)?,
        (FieldEncoding::LengthPrefixedBytes | FieldEncoding::OpaqueHostStep(_), _) => {
            decode_bytes_slice(payload, col, at, arena)?;
        }
        (FieldEncoding::JsonBytes, _) => decode_json_slice(payload, col)?,
        (FieldEncoding::FixedFloat32Vec(dim), ColumnData::FixedVector { dim: vdim, data })
            if dim == *vdim =>
        {
            let expected = (dim as usize)
                .checked_mul(4)
                .ok_or_else(|| SagaxError::Layout("vector byte len overflow".to_owned()))?;
            if payload.len() != expected {
                return Err(SagaxError::Layout(
                    "invalid FixedVector byte len".to_owned(),
                ));
            }
            let (chunks, _) = payload.as_chunks::<4>();
            for chunk in chunks {
                data.push(f32::from_le_bytes(*chunk));
            }
            col.validity.push(true);
        }
        (FieldEncoding::List, ColumnData::List { offsets, child, .. }) => {
            let mut pos = 0usize;
            let count = read_uvarint(payload, &mut pos)? as usize;
            if count > MAX_LIST_ELEMENTS {
                return Err(SagaxError::Layout(
                    "list element count exceeds limit".to_owned(),
                ));
            }
            for _ in 0..count {
                let (s, e) = read_field_range_from_stream(
                    FieldEncoding::SelfDescribingScalar,
                    payload,
                    &mut pos,
                )?;
                decode_self_describing_scalar(&payload[s..e], child, None, arena)?;
            }
            if pos != payload.len() {
                return Err(SagaxError::Layout(
                    "trailing bytes in List field".to_owned(),
                ));
            }
            offsets.push(child.len() as u32);
            col.validity.push(true);
        }
        (FieldEncoding::SelfDescribingScalar, _) => {
            decode_self_describing_scalar(payload, col, at, arena)?;
        }
        (FieldEncoding::DefraCborScalar, _) => {
            decode_cbor_scalar_into(payload, col, at, arena)?;
        }
        _ => {
            return Err(SagaxError::Layout(format!(
                "encoding {:?} incompatible with column {:?}",
                enc, col.data_type
            )));
        }
    }
    Ok(())
}

fn decode_self_describing_scalar(
    payload: &[u8],
    col: &mut ColumnVector,
    at: Option<usize>,
    arena: &mut crate::ChunkArena,
) -> Result<()> {
    let mut pos = 0usize;
    let tag = read_byte(payload, &mut pos)?;
    match tag {
        0 => col.push_null_at(at),
        1 => {
            let b = read_byte(payload, &mut pos)? != 0;
            col.push_scalar_at(at, &ScalarValue::Bool(b), arena)?;
        }
        2 => {
            let b = read_byte(payload, &mut pos)? as i8;
            col.push_scalar_at(at, &ScalarValue::Int64(i64::from(b)), arena)?;
        }
        3 => {
            let end = pos
                .checked_add(8)
                .ok_or_else(|| SagaxError::Layout("i64 offset overflow".to_owned()))?;
            let b = payload
                .get(pos..end)
                .ok_or_else(|| SagaxError::Layout("truncated i64".to_owned()))?;
            pos = end;
            let v = i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
            col.push_scalar_at(at, &ScalarValue::Int64(v), arena)?;
        }
        4 => {
            let end = pos
                .checked_add(8)
                .ok_or_else(|| SagaxError::Layout("f64 offset overflow".to_owned()))?;
            let b = payload
                .get(pos..end)
                .ok_or_else(|| SagaxError::Layout("truncated f64".to_owned()))?;
            pos = end;
            let v = f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
            col.push_scalar_at(at, &ScalarValue::Float64(v), arena)?;
        }
        5 => {
            let end = pos
                .checked_add(8)
                .ok_or_else(|| SagaxError::Layout("timestamp offset overflow".to_owned()))?;
            let b = payload
                .get(pos..end)
                .ok_or_else(|| SagaxError::Layout("truncated timestamp".to_owned()))?;
            pos = end;
            let v = i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
            col.push_scalar_at(at, &ScalarValue::Timestamp(v), arena)?;
        }
        6 => {
            let end = pos
                .checked_add(8)
                .ok_or_else(|| SagaxError::Layout("i64be offset overflow".to_owned()))?;
            let b = payload
                .get(pos..end)
                .ok_or_else(|| SagaxError::Layout("truncated i64be".to_owned()))?;
            pos = end;
            let v = i64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
            col.push_scalar_at(at, &ScalarValue::Int64(v), arena)?;
        }
        7 => {
            let len = read_uvarint(payload, &mut pos)? as usize;
            let end = pos
                .checked_add(len)
                .ok_or_else(|| SagaxError::Layout("string length overflow".to_owned()))?;
            let s_bytes = payload
                .get(pos..end)
                .ok_or_else(|| SagaxError::Layout("truncated string".to_owned()))?;
            pos = end;
            decode_string_slice(s_bytes, col, at, arena)?;
        }
        8 => {
            let len = read_uvarint(payload, &mut pos)? as usize;
            let end = pos
                .checked_add(len)
                .ok_or_else(|| SagaxError::Layout("bytes length overflow".to_owned()))?;
            let b_bytes = payload
                .get(pos..end)
                .ok_or_else(|| SagaxError::Layout("truncated bytes".to_owned()))?;
            pos = end;
            decode_bytes_slice(b_bytes, col, at, arena)?;
        }
        other => {
            return Err(SagaxError::Layout(format!(
                "unsupported SelfDescribingScalar tag {other}"
            )));
        }
    }
    if pos != payload.len() {
        return Err(SagaxError::Layout(
            "trailing bytes in SelfDescribingScalar payload".to_owned(),
        ));
    }
    Ok(())
}

fn decode_string_slice(
    payload: &[u8],
    col: &mut ColumnVector,
    at: Option<usize>,
    _arena: &mut crate::ChunkArena,
) -> Result<()> {
    if core::str::from_utf8(payload).is_err() {
        return Err(SagaxError::Layout("invalid UTF-8 in row string".to_owned()));
    }
    match &mut col.data {
        ColumnData::String(dst) => {
            // SAFETY: payload borrows from the host RowPage which outlives the chunk step;
            // long views are interned into dst.arena on compaction or pipeline handoff.
            put_at(dst, &mut col.validity, at, unsafe {
                StringView::from_borrowed(payload)
            })?;
            Ok(())
        }
        _ => Err(SagaxError::Layout(
            "expected String column for LengthPrefixedString".to_owned(),
        )),
    }
}

fn decode_bytes_slice(
    payload: &[u8],
    col: &mut ColumnVector,
    at: Option<usize>,
    _arena: &mut crate::ChunkArena,
) -> Result<()> {
    match &mut col.data {
        ColumnData::Bytes(dst) => {
            put_at(dst, &mut col.validity, at, unsafe {
                StringView::from_borrowed(payload)
            })?;
            Ok(())
        }
        _ => Err(SagaxError::Layout(
            "expected Bytes column for LengthPrefixedBytes".to_owned(),
        )),
    }
}

fn decode_json_slice(payload: &[u8], col: &mut ColumnVector) -> Result<()> {
    let mut pos = 0usize;
    let val = decode_json_value(payload, &mut pos, 0)?;
    if pos != payload.len() {
        return Err(SagaxError::Layout(
            "trailing bytes in JsonBytes payload".to_owned(),
        ));
    }
    match &mut col.data {
        ColumnData::Json(dst) => {
            dst.push(val);
            col.validity.push(true);
            Ok(())
        }
        _ => Err(SagaxError::Layout(
            "expected Json column for JsonBytes".to_owned(),
        )),
    }
}

fn decode_json_value(raw: &[u8], pos: &mut usize, depth: usize) -> Result<JsonValue> {
    if depth > MAX_JSON_DEPTH {
        return Err(SagaxError::Layout(
            "json nesting depth exceeds limit".to_owned(),
        ));
    }
    match read_byte(raw, pos)? {
        0 => Ok(JsonValue::Null),
        1 => Ok(JsonValue::Bool(read_byte(raw, pos)? != 0)),
        2 => Ok(JsonValue::Int(zigzag_decode(read_uvarint(raw, pos)?))),
        3 => {
            let end = (*pos)
                .checked_add(8)
                .ok_or_else(|| SagaxError::Layout("json float overflow".to_owned()))?;
            if end > raw.len() {
                return Err(SagaxError::Layout("truncated json float".to_owned()));
            }
            let b = &raw[*pos..end];
            *pos = end;
            Ok(JsonValue::Float(f64::from_le_bytes([
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
            ])))
        }
        4 => {
            let len = read_uvarint(raw, pos)? as usize;
            let end = (*pos)
                .checked_add(len)
                .ok_or_else(|| SagaxError::Layout("json string overflow".to_owned()))?;
            let bytes = raw
                .get(*pos..end)
                .ok_or_else(|| SagaxError::Layout("truncated json string".to_owned()))?;
            *pos = end;
            let s = core::str::from_utf8(bytes)
                .map_err(|_| SagaxError::Layout("invalid UTF-8 in json string".to_owned()))?;
            Ok(JsonValue::String(s.to_owned()))
        }
        5 => {
            let len = read_uvarint(raw, pos)? as usize;
            if len > MAX_LIST_ELEMENTS {
                return Err(SagaxError::Layout(
                    "json array length exceeds limit".to_owned(),
                ));
            }
            let mut items = Vec::with_capacity(len.min(256));
            for _ in 0..len {
                items.push(decode_json_value(raw, pos, depth + 1)?);
            }
            Ok(JsonValue::Array(items))
        }
        6 => {
            let len = read_uvarint(raw, pos)? as usize;
            if len > MAX_LIST_ELEMENTS {
                return Err(SagaxError::Layout(
                    "json object length exceeds limit".to_owned(),
                ));
            }
            let mut entries = Vec::with_capacity(len.min(256));
            for _ in 0..len {
                let klen = read_uvarint(raw, pos)? as usize;
                let end = (*pos)
                    .checked_add(klen)
                    .ok_or_else(|| SagaxError::Layout("json key overflow".to_owned()))?;
                let bytes = raw
                    .get(*pos..end)
                    .ok_or_else(|| SagaxError::Layout("truncated json key".to_owned()))?;
                *pos = end;
                let k = core::str::from_utf8(bytes)
                    .map_err(|_| SagaxError::Layout("invalid UTF-8 json key".to_owned()))?
                    .to_owned();
                let v = decode_json_value(raw, pos, depth + 1)?;
                entries.push((k, v));
            }
            entries.sort_by(|(ka, _), (kb, _)| ka.cmp(kb));
            Ok(JsonValue::Object(entries))
        }
        tag => Err(SagaxError::Layout(format!("unknown json tag {tag}"))),
    }
}

pub(super) fn truncate_vector(col: &mut ColumnVector, target_len: usize) {
    col.validity.resize(target_len, true);
    match &mut col.data {
        ColumnData::Null => {}
        ColumnData::Bool(v) => v.truncate(target_len),
        ColumnData::Int64(v) | ColumnData::Timestamp(v) => v.owned_mut().truncate(target_len),
        ColumnData::Float64(v) => v.owned_mut().truncate(target_len),
        ColumnData::String(v) | ColumnData::Bytes(v) => v.truncate(target_len),
        ColumnData::Json(v) => v.truncate(target_len),
        ColumnData::List { offsets, child, .. } => {
            offsets.truncate(target_len + 1);
            let child_len = offsets.last().copied().unwrap_or(0) as usize;
            truncate_vector(child, child_len);
        }
        ColumnData::FixedVector { dim, data } => data.truncate(target_len * (*dim as usize)),
        ColumnData::Tuple { rows, .. } => rows.truncate(target_len),
    }
}
