mod codec;
use codec::*;
pub use codec::{LayoutEncoder, allocate_vectors_for_fields, empty_chunk_for_fields};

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

pub(super) fn encoding_tag(enc: FieldEncoding) -> u8 {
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

