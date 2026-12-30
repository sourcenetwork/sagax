//! Declarative row layout descriptions, staged bounds-checked decoding, and fallback handling.
//!
//! Supports:
//! - [`LayoutEncoding::TaggedPartList`]: models `DFV\x01`-style document layouts with header magic,
//!   part count, per-part id/tag/priority/name, and length-prefixed payload bytes.
//! - [`LayoutEncoding::FixedTuple`]: dense tuple layout with presence bitmap and fixed/varint fields.
//! - [`LayoutEncoding::KeyTuple`]: order-preserving index key byte tuples.

mod codec;
mod dfv1;
mod fallback_row;
mod gather;
mod miss;
mod native_walk;
mod program;
#[cfg(feature = "reference-decoder")]
pub mod reference;
mod rows;
mod staged;
pub use codec::{LayoutEncoder, allocate_vectors_for_fields, empty_chunk_for_fields};
use dfv1::{decode_cbor_scalar_into, encode_defra_dfv1};
pub use fallback_row::FallbackRow;
pub use miss::{DecodeMiss, walk_miss};
pub use native_walk::{NativeWalk, native_convert_slot};
pub use program::{DecodeProgram, RowState, SlotTable};
pub use staged::Stage;

use rapidhash::RapidHashMap;
use sagax_core::{
    CollectionId, DataType, Digest32, FieldId, HostStepId, IndexId, Result, SagaxError, ScalarValue,
};

use crate::bitmap::SelectionVector;
use crate::input::RowEntry;
use crate::vector::ColumnVector;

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
    /// Varint element count followed by self-describing scalar elements (length-framed in streams).
    List,
    /// DefraDB `DFV\x01` LWW/counter CBOR scalar field payload.
    DefraCborScalar,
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
    /// Whether each part carries an extra varint priority/version word after its wire tag/kind.
    pub has_priority: bool,
    /// Whether each part carries a varint length-prefixed UTF-8 field name (`DFV\x01` format).
    pub has_name: bool,
}

/// Overall physical structure of a stored row or index key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LayoutEncoding {
    /// Tagged sparse part list (`magic | part_count: varint | [wire_tag: varint | kind: u8 | (priority: varint) | (name: varint+bytes) | len: varint | bytes]*`).
    TaggedPartList(TaggedPartHeader),
    /// Sequential fields preceded by an LSB-first presence bitmap (`ceil(fields.len() / 8)` bytes).
    FixedTuple,
    /// Concatenated non-null or tagged index key fields.
    KeyTuple,
    /// Native DefraDB `DFV\x01` document layout mapping `spec.fields[i]` to `names[i]`.
    DefraDfv1(Vec<String>),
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
    /// Deterministic digest over this layout specification including types, dimensions, and opaque steps.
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
                h.update(&[u8::from(hdr.has_priority), u8::from(hdr.has_name)]);
            }
            LayoutEncoding::FixedTuple => {
                h.update(&[1]);
            }
            LayoutEncoding::KeyTuple => {
                h.update(&[2]);
            }
            LayoutEncoding::DefraDfv1(names) => {
                h.update(&[3]);
                h.update(&(names.len() as u32).to_le_bytes());
                for n in names {
                    h.update(&(n.len() as u32).to_le_bytes());
                    h.update(n.as_bytes());
                }
            }
        }
        h.update(&(self.fields.len() as u32).to_le_bytes());
        for f in &self.fields {
            h.update(&f.field_id.0.to_le_bytes());
            h.update(&f.wire_tag.to_le_bytes());
            hash_data_type(&f.data_type, &mut h);
            h.update(&[encoding_tag(f.encoding)]);
            match f.encoding {
                FieldEncoding::FixedFloat32Vec(dim) => {
                    h.update(&dim.to_le_bytes());
                }
                FieldEncoding::OpaqueHostStep(step) => {
                    h.update(&step.0.to_le_bytes());
                }
                _ => {}
            }
        }
        Digest32(*h.finalize().as_bytes())
    }

    /// Look up field metadata by [`FieldId`].
    pub fn field(&self, id: FieldId) -> Option<&LayoutField> {
        self.fields.iter().find(|f| f.field_id == id)
    }
}

fn hash_data_type(ty: &DataType, h: &mut blake3::Hasher) {
    match ty {
        DataType::Null => {
            h.update(&[0]);
        }
        DataType::Bool => {
            h.update(&[1]);
        }
        DataType::Int64 => {
            h.update(&[2]);
        }
        DataType::Float64 => {
            h.update(&[3]);
        }
        DataType::Timestamp => {
            h.update(&[4]);
        }
        DataType::String => {
            h.update(&[5]);
        }
        DataType::Bytes => {
            h.update(&[6]);
        }
        DataType::Json => {
            h.update(&[7]);
        }
        DataType::List(inner) => {
            h.update(&[8]);
            hash_data_type(inner, h);
        }
        DataType::FixedVector(dim) => {
            h.update(&[9]);
            h.update(&dim.to_le_bytes());
        }
        DataType::Tuple(fields) => {
            h.update(&[10]);
            h.update(&(fields.len() as u32).to_le_bytes());
            for f in fields {
                hash_data_type(f, h);
            }
        }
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
        FieldEncoding::List => 13,
        FieldEncoding::DefraCborScalar => 14,
    }
}

/// Host-wide registry of declared layouts producing a single layout digest for plan keys.
#[derive(Clone, Debug)]
pub struct LayoutRegistry {
    specs: RapidHashMap<LayoutId, LayoutSpec>,
    digest: Digest32,
}

impl Default for LayoutRegistry {
    fn default() -> Self {
        Self::new()
    }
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

    /// Decode `wanted` fields from `entry` straight into `row`, one setter call per wanted index.
    ///
    /// The default calls [`Self::decode_fallback`] and sets each value. A host that can lend
    /// strings or bytes from the page overrides it and uses the `set_*_in_page` setters.
    /// Consistency contract: for any field the layout decodes, the fallback returns the value
    /// the layout decodes.
    fn decode_fallback_into<'p>(
        &self,
        layout_id: LayoutId,
        entry: &RowEntry<'p>,
        wanted: &[FieldId],
        row: &mut FallbackRow<'_, 'p>,
    ) -> Result<()> {
        let vals = self.decode_fallback(layout_id, entry, wanted)?;
        if vals.len() != row.len() {
            return Err(SagaxError::Layout(
                "fallback decoder returned wrong column count".to_owned(),
            ));
        }
        for (i, val) in vals.iter().enumerate() {
            row.set_scalar(i, val)?;
        }
        Ok(())
    }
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

/// Reusable scratch buffers eliminating per-row heap allocations inside [`LayoutDecoder`].
#[derive(Clone, Debug, Default)]
pub struct DecodeScratch {
    program: DecodeProgram,
    table: SlotTable,
    fallback_set: Vec<bool>,
    fallback_rows: u64,
    gather: gather::Gather,
    sel_indices: Vec<u16>,
}

impl DecodeScratch {
    /// Create empty reusable decode scratch memory.
    pub fn new() -> Self {
        Self::default()
    }

    /// Rows the host fallback decoded successfully through this scratch, over its lifetime.
    pub fn fallback_rows(&self) -> u64 {
        self.fallback_rows
    }

    /// The slot table the last first stage filled.
    pub fn table(&self) -> &SlotTable {
        &self.table
    }
}

/// Which rows of a page a decode writes, and where each lands in the destination columns.
#[derive(Clone, Copy, Debug)]
pub enum DecodeTarget<'a> {
    /// Every row, in page order.
    All,
    /// The selected rows only, packed densely in selection order.
    Dense(&'a SelectionVector),
    /// The selected rows only, each at its own physical row of a `row_count`-row chunk; the
    /// rows between are null padding that no selection reads. The selection must be ascending.
    AtSelectedRows {
        selection: &'a SelectionVector,
        row_count: usize,
    },
}

/// Staged row decoder matching the declared [`LayoutSpec`].
pub struct LayoutDecoder;

impl LayoutDecoder {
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
        let mut scratch = DecodeScratch::default();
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

    /// Decode ONLY `wanted` fields using caller-supplied reusable `scratch` (zero per-row allocs):
    /// a one-stage [`DecodeProgram`] built into the scratch, then one walk of the page.
    ///
    /// Each row decodes atomically: a row the layout cannot decode goes to `fallback`, or, with
    /// none, the call fails with that row's reason.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_stage_with_scratch(
        spec: &LayoutSpec,
        entries: &[RowEntry<'_>],
        wanted: &[FieldId],
        target: DecodeTarget<'_>,
        dst: &mut [ColumnVector],
        arena: &mut crate::ChunkArena,
        fallback: Option<&dyn FallbackDecoder>,
        scratch: &mut DecodeScratch,
    ) -> Result<()> {
        if dst.len() != wanted.len() {
            return Err(SagaxError::Layout(format!(
                "destination columns ({}) do not match wanted fields ({})",
                dst.len(),
                wanted.len()
            )));
        }
        let mut program = core::mem::take(&mut scratch.program);
        let mut table = core::mem::take(&mut scratch.table);
        let res = program
            .build_into(spec, wanted, wanted.len())
            .and_then(|()| {
                Self::decode_staged(
                    &program,
                    entries,
                    Stage::First,
                    target,
                    dst,
                    arena,
                    fallback,
                    &mut table,
                    scratch,
                )
            });
        scratch.program = program;
        scratch.table = table;
        res
    }
}
