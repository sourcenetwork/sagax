//! Declarative row layout descriptions, staged bounds-checked decoding, and fallback handling.
//!
//! Supports:
//! - [`LayoutEncoding::TaggedPartList`]: models `DFV\x01`-style document layouts with header magic,
//!   part count, per-part id/tag/priority, and length-prefixed payload bytes.
//! - [`LayoutEncoding::FixedTuple`]: dense tuple layout with presence bitmap and fixed/varint fields.
//! - [`LayoutEncoding::KeyTuple`]: order-preserving index key byte tuples.

use rapidhash::RapidHashMap;
use sagax_core::{
    CollectionId, DataType, Digest32, FieldId, HostStepId, IndexId, JsonValue, Result, SagaxError,
    ScalarValue,
};

use crate::bitmap::SelectionVector;
use crate::input::RowEntry;
use crate::string_view::StringView;
use crate::vector::{ColumnData, ColumnVector, DataChunk};

/// Identifies what a declared layout decodes (a collection's stored values or an index's keys).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LayoutId {
    /// Stored value bytes for a collection.
    CollectionValue(CollectionId),
    /// Stored key bytes for an index.
    IndexKey(IndexId),
}

/// Wire encoding of a single field within a row layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FieldEncoding {
    /// Unsigned LEB128 varint.
    VarIntUnsigned,
    /// ZigZag-encoded signed LEB128 varint.
    VarIntSigned,
    /// Little-endian 64-bit signed integer.
    FixedI64Le,
    /// Big-endian 64-bit signed integer (order-preserving when sign-bit flipped or unsigned).
    FixedI64Be,
    /// Little-endian 64-bit float.
    FixedF64Le,
    /// Big-endian 64-bit float.
    FixedF64Be,
    /// Single byte boolean (`0` = false, `1` = true).
    BoolByte,
    /// Varint length prefix followed by UTF-8 bytes.
    LengthPrefixedString,
    /// Varint length prefix followed by raw bytes.
    LengthPrefixedBytes,
    /// Self-describing 1-byte type tag + scalar payload.
    SelfDescribingScalar,
    /// Compact binary JSON representation.
    JsonBytes,
    /// Fixed-length `f32` little-endian vector.
    FixedFloat32Vec(u32),
    /// Opaque field requiring host transformation (decrypt / lens) before use.
    OpaqueHostStep(HostStepId),
}

/// Description of one declared field in a [`LayoutSpec`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayoutField {
    /// Logical field identifier.
    pub field_id: FieldId,
    /// Part/field tag number inside tagged layouts (for example CRDT part id).
    pub wire_tag: u32,
    /// Logical scalar type.
    pub data_type: DataType,
    /// Wire encoding rule.
    pub encoding: FieldEncoding,
}

/// Header rule for [`LayoutEncoding::TaggedPartList`] (for example `DFV\x01`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TaggedPartHeader {
    /// Expected magic prefix (for example `b"DFV\x01"`). Empty means no magic prefix.
    pub magic: Vec<u8>,
    /// Whether each part carries an extra u32 priority/version word after its wire tag.
    pub has_priority: bool,
}

/// Overall physical structure of a stored row or index key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LayoutEncoding {
    /// Tagged sparse part list (`magic | part_count: varint | [wire_tag: varint | kind: u8 | (priority: varint) | len: varint | bytes]*`).
    TaggedPartList(TaggedPartHeader),
    /// Sequential fields preceded by an LSB-first presence bitmap (`ceil(fields.len() / 8)` bytes).
    FixedTuple,
    /// Concatenated non-null or tagged index key fields.
    KeyTuple,
}

/// Complete declarative layout specification for one collection value or index key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayoutSpec {
    /// Target identifier.
    pub id: LayoutId,
    /// Physical framing.
    pub encoding: LayoutEncoding,
    /// Declared fields.
    pub fields: Vec<LayoutField>,
}

impl LayoutSpec {
    /// Deterministic digest over this layout specification.
    pub fn digest(&self) -> Digest32 {
        let mut h = blake3::Hasher::new();
        match self.id {
            LayoutId::CollectionValue(c) => {
                h.update(&[0]);
                h.update(&c.0.to_le_bytes());
            }
            LayoutId::IndexKey(i) => {
                h.update(&[1]);
                h.update(&i.0.to_le_bytes());
            }
        }
        match &self.encoding {
            LayoutEncoding::TaggedPartList(hdr) => {
                h.update(&[0]);
                h.update(&(hdr.magic.len() as u32).to_le_bytes());
                h.update(&hdr.magic);
                h.update(&[u8::from(hdr.has_priority)]);
            }
            LayoutEncoding::FixedTuple => {
                h.update(&[1]);
            }
            LayoutEncoding::KeyTuple => {
                h.update(&[2]);
            }
        }
        h.update(&(self.fields.len() as u32).to_le_bytes());
        for f in &self.fields {
            h.update(&f.field_id.0.to_le_bytes());
            h.update(&f.wire_tag.to_le_bytes());
            h.update(&[encoding_tag(f.encoding)]);
        }
        Digest32(*h.finalize().as_bytes())
    }

    /// Look up field metadata by [`FieldId`].
    pub fn field(&self, id: FieldId) -> Option<&LayoutField> {
        self.fields.iter().find(|f| f.field_id == id)
    }
}

fn encoding_tag(enc: FieldEncoding) -> u8 {
    match enc {
        FieldEncoding::VarIntUnsigned => 0,
        FieldEncoding::VarIntSigned => 1,
        FieldEncoding::FixedI64Le => 2,
        FieldEncoding::FixedI64Be => 3,
        FieldEncoding::FixedF64Le => 4,
        FieldEncoding::FixedF64Be => 5,
        FieldEncoding::BoolByte => 6,
        FieldEncoding::LengthPrefixedString => 7,
        FieldEncoding::LengthPrefixedBytes => 8,
        FieldEncoding::SelfDescribingScalar => 9,
        FieldEncoding::JsonBytes => 10,
        FieldEncoding::FixedFloat32Vec(_) => 11,
        FieldEncoding::OpaqueHostStep(_) => 12,
    }
}

/// Host-wide registry of declared layouts producing a single layout digest for plan keys.
#[derive(Clone, Debug, Default)]
pub struct LayoutRegistry {
    specs: RapidHashMap<LayoutId, LayoutSpec>,
    digest: Digest32,
}

impl LayoutRegistry {
    /// Create an empty registry.
    pub fn new() -> Self {
        Self {
            specs: RapidHashMap::default(),
            digest: Digest32::of(b"sagax-empty-layouts"),
        }
    }

    /// Register or replace a layout specification and update the registry digest.
    pub fn register(&mut self, spec: LayoutSpec) {
        self.specs.insert(spec.id, spec);
        self.recompute_digest();
    }

    /// Look up a layout specification.
    pub fn get(&self, id: LayoutId) -> Option<&LayoutSpec> {
        self.specs.get(&id)
    }

    /// Combined digest over all registered layouts.
    pub fn digest(&self) -> Digest32 {
        self.digest
    }

    fn recompute_digest(&mut self) {
        let mut items: Vec<_> = self.specs.iter().collect();
        items.sort_by_key(|(id, _)| match id {
            LayoutId::CollectionValue(c) => (0u8, c.0),
            LayoutId::IndexKey(i) => (1u8, i.0),
        });
        let mut h = blake3::Hasher::new();
        for (_, spec) in items {
            h.update(spec.digest().as_bytes());
        }
        self.digest = Digest32(*h.finalize().as_bytes());
    }
}

/// Host fallback invoked per row when a layout encounters an unknown tag, legacy encoding,
/// or malformed slice that the compiled layout cannot decode.
pub trait FallbackDecoder: Send + Sync {
    /// Decode `wanted` fields from `entry` and return one [`ScalarValue`] per wanted field.
    fn decode_fallback(
        &self,
        layout_id: LayoutId,
        entry: &RowEntry<'_>,
        wanted: &[FieldId],
    ) -> Result<Vec<ScalarValue>>;
}

/// Default strict fallback decoder returning [`SagaxError::Layout`] on malformed bytes.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoFallbackDecoder;

impl FallbackDecoder for NoFallbackDecoder {
    fn decode_fallback(
        &self,
        layout_id: LayoutId,
        _entry: &RowEntry<'_>,
        _wanted: &[FieldId],
    ) -> Result<Vec<ScalarValue>> {
        Err(SagaxError::Layout(format!(
            "row could not be decoded by layout {:?} and no fallback decoder was supplied",
            layout_id
        )))
    }
}

/// Reference and staged row decoder matching the declared [`LayoutSpec`].
pub struct LayoutDecoder;

impl LayoutDecoder {
    /// Decode ONLY `wanted` fields for the rows selected by `selection` (or all rows if `None`)
    /// from `entries`, patching columns into `dst`.
    ///
    /// Staged execution calls this first for predicate fields (`selection = None`), runs the
    /// filter, and then calls it again for output fields (`selection = Some(&chunk.selection)`).
    /// Every read is strictly bounds-checked against `entry.value` / `entry.key`.
    pub fn decode_stage(
        spec: &LayoutSpec,
        entries: &[RowEntry<'_>],
        wanted: &[FieldId],
        selection: Option<&SelectionVector>,
        dst: &mut [ColumnVector],
        arena: &mut crate::ChunkArena,
        fallback: Option<&dyn FallbackDecoder>,
    ) -> Result<()> {
        if dst.len() != wanted.len() {
            return Err(SagaxError::Layout(format!(
                "destination columns ({}) do not match wanted fields ({})",
                dst.len(),
                wanted.len()
            )));
        }
        let wanted_specs: Vec<&LayoutField> = wanted
            .iter()
            .map(|fid| {
                spec.field(*fid).ok_or_else(|| {
                    SagaxError::Layout(format!(
                        "field {:?} is not declared in layout {:?}",
                        fid, spec.id
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?;

        match selection {
            None => {
                for vec in dst.iter_mut() {
                    vec.clear();
                }
                for entry in entries {
                    Self::decode_single_entry(
                        spec,
                        entry,
                        wanted,
                        &wanted_specs,
                        dst,
                        arena,
                        fallback,
                    )?;
                }
            }
            Some(sel) => {
                // Decode only surviving physical rows; append densely into `dst` (or align with sel).
                // For dense surviving output columns, clear and push one value per selected row!
                for vec in dst.iter_mut() {
                    vec.clear();
                }
                for pos in 0..sel.len() {
                    let row_idx = sel.get(pos) as usize;
                    let entry = entries.get(row_idx).ok_or_else(|| {
                        SagaxError::Layout(format!(
                            "selection row {row_idx} out of page len {}",
                            entries.len()
                        ))
                    })?;
                    Self::decode_single_entry(
                        spec,
                        entry,
                        wanted,
                        &wanted_specs,
                        dst,
                        arena,
                        fallback,
                    )?;
                }
            }
        }
        Ok(())
    }

    fn decode_single_entry(
        spec: &LayoutSpec,
        entry: &RowEntry<'_>,
        wanted: &[FieldId],
        wanted_specs: &[&LayoutField],
        dst: &mut [ColumnVector],
        arena: &mut crate::ChunkArena,
        fallback: Option<&dyn FallbackDecoder>,
    ) -> Result<()> {
        let raw = match spec.id {
            LayoutId::CollectionValue(_) => entry.value,
            LayoutId::IndexKey(_) => entry.key,
        };
        match Self::try_decode_row_slices(spec, raw, wanted_specs, dst, arena) {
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
                    col.push_scalar(val, arena)?;
                }
                Ok(())
            }
        }
    }

    /// Attempt zero-copy decoding of `raw` into `dst`, appending 1 row to each column on success.
    /// On error, rolls back any partial pushes in `dst` so fallback stays atomic per row.
    fn try_decode_row_slices(
        spec: &LayoutSpec,
        raw: &[u8],
        wanted_specs: &[&LayoutField],
        dst: &mut [ColumnVector],
        arena: &mut crate::ChunkArena,
    ) -> Result<()> {
        let start_len = dst.first().map_or(0, ColumnVector::len);
        let res = match &spec.encoding {
            LayoutEncoding::TaggedPartList(hdr) => {
                Self::decode_tagged_parts(hdr, raw, wanted_specs, dst, arena)
            }
            LayoutEncoding::FixedTuple => {
                Self::decode_fixed_tuple(spec, raw, wanted_specs, dst, arena)
            }
            LayoutEncoding::KeyTuple => {
                Self::decode_key_tuple(spec, raw, wanted_specs, dst, arena)
            }
        };
        if res.is_err() {
            // Roll back partial column pushes on error so the row length invariant holds.
            for col in dst.iter_mut() {
                truncate_vector(col, start_len);
            }
        }
        res
    }

    fn decode_tagged_parts(
        hdr: &TaggedPartHeader,
        raw: &[u8],
        wanted_specs: &[&LayoutField],
        dst: &mut [ColumnVector],
        arena: &mut crate::ChunkArena,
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

        // Track which wanted columns received a slice in this row.
        let mut matched: Vec<Option<(FieldEncoding, &[u8])>> = vec![None; wanted_specs.len()];
        for _ in 0..part_count {
            let wire_tag = read_uvarint(raw, &mut pos)? as u32;
            let _kind = read_byte(raw, &mut pos)?;
            if hdr.has_priority {
                let _priority = read_uvarint(raw, &mut pos)?;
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
            let payload = &raw[pos..end];
            pos = end;

            for (i, f) in wanted_specs.iter().enumerate() {
                if f.wire_tag == wire_tag {
                    matched[i] = Some((f.encoding, payload));
                }
            }
        }
        if pos != raw.len() {
            return Err(SagaxError::Layout(
                "trailing bytes in TaggedPartList row".to_owned(),
            ));
        }

        for (i, slot) in matched.into_iter().enumerate() {
            match slot {
                None => dst[i].push_null(),
                Some((enc, payload)) => decode_field_payload(enc, payload, &mut dst[i], arena)?,
            }
        }
        Ok(())
    }

    fn decode_fixed_tuple(
        spec: &LayoutSpec,
        raw: &[u8],
        wanted_specs: &[&LayoutField],
        dst: &mut [ColumnVector],
        arena: &mut crate::ChunkArena,
    ) -> Result<()> {
        let bitmap_bytes = spec.fields.len().div_ceil(8);
        if raw.len() < bitmap_bytes {
            return Err(SagaxError::Layout(
                "FixedTuple truncated before presence bitmap".to_owned(),
            ));
        }
        let presence = &raw[..bitmap_bytes];
        let mut pos = bitmap_bytes;
        let mut slices: Vec<Option<(FieldEncoding, &[u8])>> = vec![None; spec.fields.len()];
        for (idx, field) in spec.fields.iter().enumerate() {
            let is_present = (presence[idx / 8] >> (idx % 8)) & 1 == 1;
            if !is_present {
                continue;
            }
            let payload = read_field_slice_from_stream(field.encoding, raw, &mut pos)?;
            slices[idx] = Some((field.encoding, payload));
        }
        for (i, wf) in wanted_specs.iter().enumerate() {
            let field_pos = spec
                .fields
                .iter()
                .position(|f| f.field_id == wf.field_id)
                .ok_or_else(|| SagaxError::Layout("wanted field missing".to_owned()))?;
            match slices[field_pos] {
                None => dst[i].push_null(),
                Some((enc, payload)) => decode_field_value_raw(enc, payload, &mut dst[i], arena)?,
            }
        }
        Ok(())
    }

    fn decode_key_tuple(
        spec: &LayoutSpec,
        raw: &[u8],
        wanted_specs: &[&LayoutField],
        dst: &mut [ColumnVector],
        arena: &mut crate::ChunkArena,
    ) -> Result<()> {
        let mut pos = 0usize;
        let mut slices: Vec<(FieldEncoding, &[u8])> = Vec::with_capacity(spec.fields.len());
        for field in &spec.fields {
            let payload = read_field_slice_from_stream(field.encoding, raw, &mut pos)?;
            slices.push((field.encoding, payload));
        }
        for (i, wf) in wanted_specs.iter().enumerate() {
            let field_pos = spec
                .fields
                .iter()
                .position(|f| f.field_id == wf.field_id)
                .ok_or_else(|| SagaxError::Layout("wanted field missing".to_owned()))?;
            let (enc, payload) = slices[field_pos];
            decode_field_value_raw(enc, payload, &mut dst[i], arena)?;
        }
        Ok(())
    }
}

fn read_byte(raw: &[u8], pos: &mut usize) -> Result<u8> {
    let b = *raw
        .get(*pos)
        .ok_or_else(|| SagaxError::Layout("unexpected EOF".to_owned()))?;
    *pos += 1;
    Ok(b)
}

fn read_uvarint(raw: &[u8], pos: &mut usize) -> Result<u64> {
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

fn zigzag_decode(u: u64) -> i64 {
    ((u >> 1) as i64) ^ (-((u & 1) as i64))
}

fn zigzag_encode(i: i64) -> u64 {
    ((i << 1) ^ (i >> 63)) as u64
}

fn write_uvarint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let byte = (v & 0x7F) as u8;
        v >>= 7;
        if v == 0 {
            out.push(byte);
            break;
        } else {
            out.push(byte | 0x80);
        }
    }
}

fn read_field_slice_from_stream<'a>(
    enc: FieldEncoding,
    raw: &'a [u8],
    pos: &mut usize,
) -> Result<&'a [u8]> {
    let start = *pos;
    match enc {
        FieldEncoding::BoolByte => {
            let _ = read_byte(raw, pos)?;
            Ok(&raw[start..*pos])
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
            Ok(&raw[start..end])
        }
        FieldEncoding::VarIntUnsigned | FieldEncoding::VarIntSigned => {
            let _ = read_uvarint(raw, pos)?;
            Ok(&raw[start..*pos])
        }
        FieldEncoding::LengthPrefixedString | FieldEncoding::LengthPrefixedBytes | FieldEncoding::JsonBytes => {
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
            Ok(&raw[body_start..end])
        }
        FieldEncoding::FixedFloat32Vec(dim) => {
            let byte_len = (dim as usize) * 4;
            let end = start
                .checked_add(byte_len)
                .ok_or_else(|| SagaxError::Layout("vec length overflow".to_owned()))?;
            if end > raw.len() {
                return Err(SagaxError::Layout("truncated FixedVector field".to_owned()));
            }
            *pos = end;
            Ok(&raw[start..end])
        }
        FieldEncoding::SelfDescribingScalar => {
            let tag = read_byte(raw, pos)?;
            match tag {
                0 => {}
                1 | 2 => {
                    let _ = read_byte(raw, pos)?;
                }
                3..=6 => {
                    if *pos + 8 > raw.len() {
                        return Err(SagaxError::Layout("truncated scalar".to_owned()));
                    }
                    *pos += 8;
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
            Ok(&raw[start..*pos])
        }
        FieldEncoding::OpaqueHostStep(_) => Err(SagaxError::Layout(
            "opaque field requires host transformation step".to_owned(),
        )),
    }
}

/// Decode a pre-framed part payload (used by `TaggedPartList` where part len already bounded the slice).
fn decode_field_payload(
    enc: FieldEncoding,
    payload: &[u8],
    col: &mut ColumnVector,
    arena: &mut crate::ChunkArena,
) -> Result<()> {
    match enc {
        FieldEncoding::LengthPrefixedString => decode_string_slice(payload, col, arena),
        FieldEncoding::LengthPrefixedBytes => decode_bytes_slice(payload, col, arena),
        FieldEncoding::JsonBytes => decode_json_slice(payload, col),
        _ => decode_field_value_raw(enc, payload, col, arena),
    }
}

fn decode_field_value_raw(
    enc: FieldEncoding,
    payload: &[u8],
    col: &mut ColumnVector,
    arena: &mut crate::ChunkArena,
) -> Result<()> {
    match (enc, &mut col.data) {
        (FieldEncoding::BoolByte, ColumnData::Bool(dst)) => {
            if payload.len() != 1 {
                return Err(SagaxError::Layout("invalid BoolByte len".to_owned()));
            }
            dst.push(u8::from(payload[0] != 0));
            col.validity.push(true);
        }
        (FieldEncoding::FixedI64Le, ColumnData::Int64(dst) | ColumnData::Timestamp(dst)) => {
            if payload.len() != 8 {
                return Err(SagaxError::Layout("invalid FixedI64Le len".to_owned()));
            }
            dst.push(i64::from_le_bytes(payload.try_into().map_err(|_| {
                SagaxError::Layout("slice conversion failed".to_owned())
            })?));
            col.validity.push(true);
        }
        (FieldEncoding::FixedI64Be, ColumnData::Int64(dst) | ColumnData::Timestamp(dst)) => {
            if payload.len() != 8 {
                return Err(SagaxError::Layout("invalid FixedI64Be len".to_owned()));
            }
            dst.push(i64::from_be_bytes(payload.try_into().map_err(|_| {
                SagaxError::Layout("slice conversion failed".to_owned())
            })?));
            col.validity.push(true);
        }
        (FieldEncoding::FixedF64Le, ColumnData::Float64(dst)) => {
            if payload.len() != 8 {
                return Err(SagaxError::Layout("invalid FixedF64Le len".to_owned()));
            }
            dst.push(f64::from_le_bytes(payload.try_into().map_err(|_| {
                SagaxError::Layout("slice conversion failed".to_owned())
            })?));
            col.validity.push(true);
        }
        (FieldEncoding::FixedF64Be, ColumnData::Float64(dst)) => {
            if payload.len() != 8 {
                return Err(SagaxError::Layout("invalid FixedF64Be len".to_owned()));
            }
            dst.push(f64::from_be_bytes(payload.try_into().map_err(|_| {
                SagaxError::Layout("slice conversion failed".to_owned())
            })?));
            col.validity.push(true);
        }
        (FieldEncoding::VarIntUnsigned, ColumnData::Int64(dst) | ColumnData::Timestamp(dst)) => {
            let mut pos = 0usize;
            let v = read_uvarint(payload, &mut pos)?;
            let i = i64::try_from(v)
                .map_err(|_| SagaxError::Layout("unsigned varint exceeds i64::MAX".to_owned()))?;
            dst.push(i);
            col.validity.push(true);
        }
        (FieldEncoding::VarIntSigned, ColumnData::Int64(dst) | ColumnData::Timestamp(dst)) => {
            let mut pos = 0usize;
            let v = read_uvarint(payload, &mut pos)?;
            dst.push(zigzag_decode(v));
            col.validity.push(true);
        }
        (FieldEncoding::LengthPrefixedString, _) => decode_string_slice(payload, col, arena)?,
        (FieldEncoding::LengthPrefixedBytes, _) => decode_bytes_slice(payload, col, arena)?,
        (FieldEncoding::JsonBytes, _) => decode_json_slice(payload, col)?,
        (FieldEncoding::FixedFloat32Vec(dim), ColumnData::FixedVector { dim: vdim, data })
            if dim == *vdim =>
        {
            if payload.len() != (dim as usize) * 4 {
                return Err(SagaxError::Layout("invalid FixedVector byte len".to_owned()));
            }
            for chunk in payload.chunks_exact(4) {
                data.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            col.validity.push(true);
        }
        (FieldEncoding::SelfDescribingScalar, _) => {
            let mut pos = 0usize;
            let tag = read_byte(payload, &mut pos)?;
            match tag {
                0 => col.push_null(),
                1 => {
                    let b = read_byte(payload, &mut pos)? != 0;
                    col.push_scalar(&ScalarValue::Bool(b), arena)?;
                }
                3 => {
                    let b = payload
                        .get(pos..pos + 8)
                        .ok_or_else(|| SagaxError::Layout("truncated i64".to_owned()))?;
                    let v = i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
                    col.push_scalar(&ScalarValue::Int64(v), arena)?;
                }
                4 => {
                    let b = payload
                        .get(pos..pos + 8)
                        .ok_or_else(|| SagaxError::Layout("truncated f64".to_owned()))?;
                    let v = f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
                    col.push_scalar(&ScalarValue::Float64(v), arena)?;
                }
                7 => {
                    let len = read_uvarint(payload, &mut pos)? as usize;
                    let s_bytes = payload
                        .get(pos..pos + len)
                        .ok_or_else(|| SagaxError::Layout("truncated string".to_owned()))?;
                    decode_string_slice(s_bytes, col, arena)?;
                }
                8 => {
                    let len = read_uvarint(payload, &mut pos)? as usize;
                    let b_bytes = payload
                        .get(pos..pos + len)
                        .ok_or_else(|| SagaxError::Layout("truncated bytes".to_owned()))?;
                    decode_bytes_slice(b_bytes, col, arena)?;
                }
                other => {
                    return Err(SagaxError::Layout(format!(
                        "unsupported SelfDescribingScalar tag {other}"
                    )));
                }
            }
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

fn decode_string_slice(
    payload: &[u8],
    col: &mut ColumnVector,
    arena: &mut crate::ChunkArena,
) -> Result<()> {
    if core::str::from_utf8(payload).is_err() {
        return Err(SagaxError::Layout("invalid UTF-8 in row string".to_owned()));
    }
    match &mut col.data {
        ColumnData::String(dst) => {
            // SAFETY: payload points into the host page which remains live while this page chunk runs;
            // intern into arena only if needed, or borrow directly for zero copy.
            // Wait: `decode_stage` is called on `RowPage` and `StringView::from_borrowed(payload)`
            // avoids copying bytes > 12 while the page is live!
            // However, if a stage later moves across pages (like compaction/spill), `compact_into` copies when needed.
            let _ = arena;
            dst.push(unsafe { StringView::from_borrowed(payload) });
            col.validity.push(true);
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
    _arena: &mut crate::ChunkArena,
) -> Result<()> {
    match &mut col.data {
        ColumnData::Bytes(dst) => {
            dst.push(unsafe { StringView::from_borrowed(payload) });
            col.validity.push(true);
            Ok(())
        }
        _ => Err(SagaxError::Layout(
            "expected Bytes column for LengthPrefixedBytes".to_owned(),
        )),
    }
}

fn decode_json_slice(payload: &[u8], col: &mut ColumnVector) -> Result<()> {
    let mut pos = 0usize;
    let val = decode_json_value(payload, &mut pos)?;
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

fn decode_json_value(raw: &[u8], pos: &mut usize) -> Result<JsonValue> {
    match read_byte(raw, pos)? {
        0 => Ok(JsonValue::Null),
        1 => Ok(JsonValue::Bool(read_byte(raw, pos)? != 0)),
        2 => Ok(JsonValue::Int(zigzag_decode(read_uvarint(raw, pos)?))),
        3 => {
            if *pos + 8 > raw.len() {
                return Err(SagaxError::Layout("truncated json float".to_owned()));
            }
            let b = &raw[*pos..*pos + 8];
            *pos += 8;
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
            let mut items = Vec::with_capacity(len.min(256));
            for _ in 0..len {
                items.push(decode_json_value(raw, pos)?);
            }
            Ok(JsonValue::Array(items))
        }
        6 => {
            let len = read_uvarint(raw, pos)? as usize;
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
                let v = decode_json_value(raw, pos)?;
                entries.push((k, v));
            }
            Ok(JsonValue::Object(entries))
        }
        tag => Err(SagaxError::Layout(format!("unknown json tag {tag}"))),
    }
}

fn encode_json_value(val: &JsonValue, out: &mut Vec<u8>) {
    match val {
        JsonValue::Null => out.push(0),
        JsonValue::Bool(b) => {
            out.push(1);
            out.push(u8::from(*b));
        }
        JsonValue::Int(i) => {
            out.push(2);
            write_uvarint(out, zigzag_encode(*i));
        }
        JsonValue::Float(f) => {
            out.push(3);
            out.extend_from_slice(&f.to_le_bytes());
        }
        JsonValue::String(s) => {
            out.push(4);
            write_uvarint(out, s.len() as u64);
            out.extend_from_slice(s.as_bytes());
        }
        JsonValue::Array(items) => {
            out.push(5);
            write_uvarint(out, items.len() as u64);
            for item in items {
                encode_json_value(item, out);
            }
        }
        JsonValue::Object(entries) => {
            out.push(6);
            write_uvarint(out, entries.len() as u64);
            for (k, v) in entries {
                write_uvarint(out, k.len() as u64);
                out.extend_from_slice(k.as_bytes());
                encode_json_value(v, out);
            }
        }
    }
}

fn truncate_vector(col: &mut ColumnVector, target_len: usize) {
    col.validity.resize(target_len, true);
    match &mut col.data {
        ColumnData::Null => {}
        ColumnData::Bool(v) => v.truncate(target_len),
        ColumnData::Int64(v) | ColumnData::Timestamp(v) => v.truncate(target_len),
        ColumnData::Float64(v) => v.truncate(target_len),
        ColumnData::String(v) | ColumnData::Bytes(v) => v.truncate(target_len),
        ColumnData::Json(v) => v.truncate(target_len),
        ColumnData::List { offsets, child, .. } => {
            offsets.truncate(target_len + 1);
            let child_len = offsets.last().copied().unwrap_or(0) as usize;
            truncate_vector(child, child_len);
        }
        ColumnData::FixedVector { dim, data } => data.truncate(target_len * (*dim as usize)),
    }
}

/// Helper encoder producing rows conforming to any [`LayoutSpec`] (for tests and hosts).
pub struct LayoutEncoder;

impl LayoutEncoder {
    /// Encode `values` (matching `spec.fields` order 1:1) into `out`.
    pub fn encode_row(spec: &LayoutSpec, values: &[ScalarValue], out: &mut Vec<u8>) -> Result<()> {
        if values.len() != spec.fields.len() {
            return Err(SagaxError::Layout(format!(
                "expected {} values for layout {:?}, got {}",
                spec.fields.len(),
                spec.id,
                values.len()
            )));
        }
        out.clear();
        match &spec.encoding {
            LayoutEncoding::TaggedPartList(hdr) => {
                out.extend_from_slice(&hdr.magic);
                let present_count = values.iter().filter(|v| !v.is_null()).count();
                write_uvarint(out, present_count as u64);
                let mut tmp = Vec::new();
                for (field, val) in spec.fields.iter().zip(values.iter()) {
                    if val.is_null() {
                        continue;
                    }
                    tmp.clear();
                    encode_field_payload(field.encoding, val, false, &mut tmp)?;
                    write_uvarint(out, u64::from(field.wire_tag));
                    out.push(encoding_tag(field.encoding));
                    if hdr.has_priority {
                        write_uvarint(out, 1);
                    }
                    write_uvarint(out, tmp.len() as u64);
                    out.extend_from_slice(&tmp);
                }
            }
            LayoutEncoding::FixedTuple => {
                let bm_bytes = spec.fields.len().div_ceil(8);
                let bm_start = out.len();
                out.resize(bm_start + bm_bytes, 0);
                for (idx, (field, val)) in spec.fields.iter().zip(values.iter()).enumerate() {
                    if val.is_null() {
                        continue;
                    }
                    out[bm_start + idx / 8] |= 1 << (idx % 8);
                    encode_field_payload(field.encoding, val, true, out)?;
                }
            }
            LayoutEncoding::KeyTuple => {
                for (field, val) in spec.fields.iter().zip(values.iter()) {
                    encode_field_payload(field.encoding, val, true, out)?;
                }
            }
        }
        Ok(())
    }
}

fn encode_field_payload(
    enc: FieldEncoding,
    val: &ScalarValue,
    include_len_prefix: bool,
    out: &mut Vec<u8>,
) -> Result<()> {
    match (enc, val) {
        (FieldEncoding::BoolByte, ScalarValue::Bool(b)) => out.push(u8::from(*b)),
        (FieldEncoding::FixedI64Le, ScalarValue::Int64(i) | ScalarValue::Timestamp(i)) => {
            out.extend_from_slice(&i.to_le_bytes());
        }
        (FieldEncoding::FixedI64Be, ScalarValue::Int64(i) | ScalarValue::Timestamp(i)) => {
            out.extend_from_slice(&i.to_be_bytes());
        }
        (FieldEncoding::FixedF64Le, ScalarValue::Float64(f)) => {
            out.extend_from_slice(&f.to_le_bytes());
        }
        (FieldEncoding::FixedF64Be, ScalarValue::Float64(f)) => {
            out.extend_from_slice(&f.to_be_bytes());
        }
        (FieldEncoding::VarIntUnsigned, ScalarValue::Int64(i) | ScalarValue::Timestamp(i)) => {
            if *i < 0 {
                return Err(SagaxError::Layout(
                    "negative integer for VarIntUnsigned".to_owned(),
                ));
            }
            write_uvarint(out, *i as u64);
        }
        (FieldEncoding::VarIntSigned, ScalarValue::Int64(i) | ScalarValue::Timestamp(i)) => {
            write_uvarint(out, zigzag_encode(*i));
        }
        (FieldEncoding::LengthPrefixedString, ScalarValue::String(s)) => {
            if include_len_prefix {
                write_uvarint(out, s.len() as u64);
            }
            out.extend_from_slice(s.as_bytes());
        }
        (FieldEncoding::LengthPrefixedBytes, ScalarValue::Bytes(b)) => {
            if include_len_prefix {
                write_uvarint(out, b.len() as u64);
            }
            out.extend_from_slice(b);
        }
        (FieldEncoding::JsonBytes, ScalarValue::Json(j)) => {
            if include_len_prefix {
                let mut tmp = Vec::new();
                encode_json_value(j, &mut tmp);
                write_uvarint(out, tmp.len() as u64);
                out.extend_from_slice(&tmp);
            } else {
                encode_json_value(j, out);
            }
        }
        (FieldEncoding::FixedFloat32Vec(dim), ScalarValue::FixedVector(v))
            if v.len() == dim as usize =>
        {
            for f in v {
                out.extend_from_slice(&f.to_le_bytes());
            }
        }
        (FieldEncoding::SelfDescribingScalar, ScalarValue::Null) => out.push(0),
        (FieldEncoding::SelfDescribingScalar, ScalarValue::Bool(b)) => {
            out.push(1);
            out.push(u8::from(*b));
        }
        (FieldEncoding::SelfDescribingScalar, ScalarValue::Int64(i)) => {
            out.push(3);
            out.extend_from_slice(&i.to_le_bytes());
        }
        (FieldEncoding::SelfDescribingScalar, ScalarValue::Float64(f)) => {
            out.push(4);
            out.extend_from_slice(&f.to_le_bytes());
        }
        (FieldEncoding::SelfDescribingScalar, ScalarValue::String(s)) => {
            out.push(7);
            write_uvarint(out, s.len() as u64);
            out.extend_from_slice(s.as_bytes());
        }
        (FieldEncoding::SelfDescribingScalar, ScalarValue::Bytes(b)) => {
            out.push(8);
            write_uvarint(out, b.len() as u64);
            out.extend_from_slice(b);
        }
        _ => {
            return Err(SagaxError::Layout(format!(
                "cannot encode {val:?} with {enc:?}"
            )));
        }
    }
    Ok(())
}

/// Allocate empty [`ColumnVector`]s for a slice of field ids using a [`LayoutSpec`].
pub fn allocate_vectors_for_fields(
    spec: &LayoutSpec,
    fields: &[FieldId],
    cap: usize,
) -> Result<Vec<ColumnVector>> {
    fields
        .iter()
        .map(|fid| {
            let f = spec.field(*fid).ok_or_else(|| {
                SagaxError::Layout(format!("unknown field {:?} in layout {:?}", fid, spec.id))
            })?;
            Ok(ColumnVector::with_capacity(f.data_type.clone(), cap))
        })
        .collect()
}

/// Build a [`DataChunk`] from a [`LayoutSpec`] and wanted fields.
pub fn empty_chunk_for_fields(
    spec: &LayoutSpec,
    fields: &[FieldId],
    cap: usize,
) -> Result<DataChunk> {
    let columns = allocate_vectors_for_fields(spec, fields, cap)?;
    Ok(DataChunk {
        columns,
        selection: SelectionVector::new_flat(0),
        row_count: 0,
        arena: crate::ChunkArena::default(),
    })
}
