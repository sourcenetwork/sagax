//! The decode program: the wanted fields of one layout resolved once, and the slot table a
//! walk fills with the byte range of each wanted field of each row.
//!
//! A [`DecodeProgram`] is plain data built from a [`LayoutSpec`] and a wanted field list. Slot `i`
//! fills column `i` of the destination; slots `[..stage1]` belong to the first decode stage and
//! the rest to the second. Invariants: every `Name` key indexes `names`, every `Position` is below
//! `walk_limit`, `cand` holds `256 * words` mask words for a DFV1 or tagged layout (and none for a tuple), and a bucket is a pure function of the
//! name (or tag) so the compare, not the bucket, decides a match.
//!
//! Contract P (views into a lent page): a view built from a `RowEntry` points into bytes the host
//! lent for the current `resume` and for every later `resume` that is passed the same page; no
//! view into a lent page is read after the call that received it returns, unless the next call
//! is passed the same page and the driver verified it. The cross-chunk pack takes views without
//! copying and is handed on before the call returns; every other holder that outlives the call
//! copies first (`RowPage`, `proofs/tla/RowViewLifetime.tla`).

use sagax_core::{FieldId, Result, SagaxError};

use super::miss::{DecodeMiss, miss_from_walk_reason};
use super::{FieldEncoding, LayoutEncoding, LayoutId, LayoutSpec};
use crate::native::{WalkFraming, WalkShape, WalkSlotKey};

/// How a row is cut into fields; matched once per chunk, never per row.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) enum Framing {
    /// `DFV\x01` document: parts carry names, first occurrence of a name wins.
    Dfv1,
    /// Tagged part list: the last occurrence of a tag wins.
    Tagged { has_priority: bool, has_name: bool },
    /// Presence bitmap of `bitmap` bytes, then the present fields in declared order.
    Fixed { bitmap: usize },
    /// Declared fields back to back.
    #[default]
    Key,
}

/// How one slot turns its byte range into a value, resolved once at build time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Conv {
    /// Part kind recorded by the walk selects the value reader.
    Dfv1,
    /// A part payload already bounded by its length (tagged layouts).
    Tagged(FieldEncoding),
    /// A field cut from a stream (fixed and key layouts).
    Stream(FieldEncoding),
}

/// What identifies a slot's field inside a row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SlotKey {
    /// DFV1 part name: `names[off..off + len]`.
    Name { off: u32, len: u32 },
    /// Tagged part wire tag.
    Tag(u32),
    /// Declared position in a fixed or key tuple.
    Position(u32),
}

/// One wanted field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Slot {
    pub(super) conv: Conv,
    pub(super) key: SlotKey,
}

/// The wanted fields of one layout, resolved once and walked per chunk.
#[derive(Clone, Debug, Default)]
pub struct DecodeProgram {
    pub(super) layout: Option<LayoutId>,
    pub(super) framing: Framing,
    /// Tagged magic bytes, kept apart from the framing so a program that alternates layouts
    /// reuses the buffer.
    pub(super) magic: Vec<u8>,
    pub(super) slots: Vec<Slot>,
    pub(super) stage1: usize,
    pub(super) words: usize,
    pub(super) cand: Vec<u64>,
    pub(super) names: Vec<u8>,
    pub(super) walk_limit: usize,
    pub(super) n_fields: usize,
    pub(super) stream: Vec<FieldEncoding>,
    pub(super) by_pos: Vec<(u32, u32)>,
    pub(super) union_fids: Vec<FieldId>,
    pub(super) use_key: bool,
}

/// Bucket of a DFV1 name: a pure function of its length and two bytes, 0 for the empty name.
#[inline]
pub(super) fn bucket(name: &[u8]) -> usize {
    match (name.first(), name.last()) {
        (Some(&f), Some(&l)) => {
            (name.len().wrapping_mul(31) + usize::from(f) + 7 * usize::from(l)) & 255
        }
        _ => 0,
    }
}

impl DecodeProgram {
    /// Resolve `wanted` against `spec`: slots `[..stage1]` decode in the first stage, the rest in
    /// the second. Fails when a field is not declared or `stage1` exceeds the wanted count.
    pub fn build(spec: &LayoutSpec, wanted: &[FieldId], stage1: usize) -> Result<Self> {
        let mut p = Self::default();
        p.build_into(spec, wanted, stage1)?;
        Ok(p)
    }

    /// [`Self::build`] into `self`, reusing its buffers: allocation free once they are warm.
    pub fn build_into(
        &mut self,
        spec: &LayoutSpec,
        wanted: &[FieldId],
        stage1: usize,
    ) -> Result<()> {
        if stage1 > wanted.len() {
            return Err(SagaxError::Layout(format!(
                "first stage ({stage1}) is larger than the wanted fields ({})",
                wanted.len()
            )));
        }
        let words = wanted.len().div_ceil(64).max(1);
        let wants_cand = matches!(
            spec.encoding,
            LayoutEncoding::DefraDfv1(_) | LayoutEncoding::TaggedPartList(_)
        );
        // Same table shape as the last build: zero only the buckets it set (O(slots)), not all of it.
        let mut cand = core::mem::take(&mut self.cand);
        if wants_cand && self.words == words && cand.len() == 256 * words {
            for b in self.slots.iter().filter_map(|s| self.bucket_of(s.key)) {
                if let Some(masks) = cand.get_mut(b * words..(b + 1) * words) {
                    masks.fill(0);
                }
            }
        } else {
            cand.clear();
            if wants_cand {
                cand.resize(256 * words, 0);
            }
        }
        self.cand = cand;
        self.slots.clear();
        self.names.clear();
        self.by_pos.clear();
        self.union_fids.clear();
        self.stream.clear();
        self.layout = Some(spec.id);
        self.use_key = matches!(spec.id, LayoutId::IndexKey(_));
        self.n_fields = spec.fields.len();
        self.stage1 = stage1;
        self.words = words;
        self.walk_limit = 0;
        self.framing = match &spec.encoding {
            LayoutEncoding::DefraDfv1(_) => Framing::Dfv1,
            LayoutEncoding::TaggedPartList(h) => {
                self.magic.clear();
                self.magic.extend_from_slice(&h.magic);
                Framing::Tagged {
                    has_priority: h.has_priority,
                    has_name: h.has_name,
                }
            }
            LayoutEncoding::FixedTuple => Framing::Fixed {
                bitmap: spec.fields.len().div_ceil(8),
            },
            LayoutEncoding::KeyTuple => Framing::Key,
        };
        for (i, fid) in wanted.iter().enumerate() {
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
            let field = &spec.fields[pos];
            self.union_fids.push(*fid);
            let (conv, key) = match &spec.encoding {
                LayoutEncoding::DefraDfv1(names) => {
                    let name = names.get(pos).map(String::as_bytes).unwrap_or(b"");
                    let off = to_u32(self.names.len())?;
                    let len = to_u32(name.len())?;
                    self.names.extend_from_slice(name);
                    self.add_cand(bucket(name), i);
                    (Conv::Dfv1, SlotKey::Name { off, len })
                }
                LayoutEncoding::TaggedPartList(_) => {
                    self.add_cand(field.wire_tag as usize & 255, i);
                    (Conv::Tagged(field.encoding), SlotKey::Tag(field.wire_tag))
                }
                LayoutEncoding::FixedTuple | LayoutEncoding::KeyTuple => {
                    self.walk_limit = self.walk_limit.max(pos + 1);
                    self.by_pos.push((to_u32(pos)?, to_u32(i)?));
                    (
                        Conv::Stream(field.encoding),
                        SlotKey::Position(to_u32(pos)?),
                    )
                }
            };
            self.slots.push(Slot { conv, key });
        }
        self.by_pos.sort_unstable();
        if matches!(self.framing, Framing::Fixed { .. } | Framing::Key) {
            self.stream
                .extend(spec.fields.iter().take(self.walk_limit).map(|f| f.encoding));
        }
        Ok(())
    }

    /// Bucket the slot with `key` sits in, `None` for a key that is not bucketed.
    fn bucket_of(&self, key: SlotKey) -> Option<usize> {
        match key {
            SlotKey::Name { off, len } => self
                .names
                .get(off as usize..off as usize + len as usize)
                .map(bucket),
            SlotKey::Tag(t) => Some(t as usize & 255),
            SlotKey::Position(_) => None,
        }
    }

    fn add_cand(&mut self, bucket: usize, slot: usize) {
        if let Some(w) = self.cand.get_mut(bucket * self.words + slot / 64) {
            *w |= 1u64 << (slot % 64);
        }
    }

    /// The plain data a `LayoutWalk` generator reads, resolved from this program.
    pub fn walk_shape(&self) -> WalkShape {
        WalkShape {
            framing: match &self.framing {
                Framing::Dfv1 => WalkFraming::Dfv1,
                Framing::Tagged {
                    has_priority,
                    has_name,
                } => WalkFraming::Tagged {
                    magic: self.magic.clone(),
                    has_priority: *has_priority,
                    has_name: *has_name,
                },
                Framing::Fixed { bitmap } => WalkFraming::Fixed { bitmap: *bitmap },
                Framing::Key => WalkFraming::Key,
            },
            use_key: self.use_key,
            slots: self
                .slots
                .iter()
                .enumerate()
                .map(|(i, s)| match s.key {
                    SlotKey::Name { .. } => WalkSlotKey::Name(self.name(i).to_vec()),
                    SlotKey::Tag(t) => WalkSlotKey::Tag(t),
                    SlotKey::Position(p) => WalkSlotKey::Position(p),
                })
                .collect(),
            stage1: self.stage1,
            n_fields: self.n_fields,
            walk_limit: self.walk_limit,
            stream: self.stream.clone(),
            by_pos: self.by_pos.clone(),
        }
    }

    /// Number of slots: the union of both stages, one per destination column.
    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    /// Slots decoded in the first stage; the rest belong to the second.
    pub fn first_stage_len(&self) -> usize {
        self.stage1
    }

    /// The wanted fields in slot order: what a fallback is asked for.
    pub fn fields(&self) -> &[FieldId] {
        &self.union_fids
    }

    /// Whether the program has a second stage.
    pub fn is_two_stage(&self) -> bool {
        self.stage1 < self.slots.len()
    }

    /// DFV1 name of slot `i`, empty for another framing.
    pub(super) fn name(&self, i: usize) -> &[u8] {
        match self.slots.get(i).map(|s| s.key) {
            Some(SlotKey::Name { off, len }) => self
                .names
                .get(off as usize..off as usize + len as usize)
                .unwrap_or(&[]),
            _ => &[],
        }
    }
}

fn to_u32(n: usize) -> Result<u32> {
    u32::try_from(n).map_err(|_| SagaxError::Layout("layout is too large to decode".to_owned()))
}

/// Progress of one row through the stages. A miss carries its reason in the slot table
/// ([`SlotTable::miss_of`]), so the state stays one byte, which generated code writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum RowState {
    /// The row was not framed.
    Unwalked = 0,
    /// Framed; slots not yet converted or all converted.
    Pending = 1,
    /// Framing or a conversion missed: the host fallback decodes the row.
    Miss = 2,
    /// The fallback wrote every slot of the row.
    Filled = 3,
}

/// Byte range of every wanted field of every walked row, column major (`slot * rows + row`).
#[derive(Clone, Debug, Default)]
pub struct SlotTable {
    pub(super) rows: usize,
    pub(super) start: Vec<u32>,
    pub(super) end: Vec<u32>,
    pub(super) kind: Vec<u8>,
    pub(super) row: Vec<RowState>,
    pub(super) unmatched: Vec<u64>,
    /// Reason and slot of a row in state `Miss` whose `reason` byte is 0; stale for every other row.
    miss: Vec<(DecodeMiss, u32)>,
    /// One-byte framing miss reason per row, written by generated code (0: the row's miss, if
    /// any, is in `miss`). Indexes `WALK_MISSES`.
    pub(super) reason: Vec<u8>,
    /// Argument of the reason (the tag of an unknown scalar), one byte per row.
    pub(super) reason_arg: Vec<u8>,
    /// The program the table was filled for: layout, first-stage length and wanted fields.
    shape: Option<(LayoutId, usize)>,
    fields: Vec<FieldId>,
}

const NO_MISS: (DecodeMiss, u32) = (DecodeMiss::Msg(""), 0);

impl SlotTable {
    /// Size for `rows` rows of `program`'s slots; every row is unwalked. Allocates only on growth.
    pub(super) fn reset(&mut self, program: &DecodeProgram, rows: usize) {
        self.rows = rows;
        let cells = rows.saturating_mul(program.slots.len());
        self.start.resize(cells, 0);
        self.end.resize(cells, 0);
        self.kind.resize(cells, 0);
        self.row.clear();
        self.row.resize(rows, RowState::Unwalked);
        if self.miss.len() < rows {
            self.miss.resize(rows, NO_MISS);
        }
        self.reason.clear();
        self.reason.resize(rows, 0);
        self.reason_arg.clear();
        self.reason_arg.resize(rows, 0);
        self.unmatched.clear();
        self.unmatched.resize(program.words, 0);
        self.shape = program.layout.map(|l| (l, program.stage1));
        self.fields.clear();
        self.fields.extend_from_slice(&program.union_fids);
    }

    /// Whether the table was filled by a first stage of `program` over a page of `rows` rows.
    pub(super) fn fits(&self, program: &DecodeProgram, rows: usize) -> bool {
        self.rows == rows
            && self.shape == program.layout.map(|l| (l, program.stage1))
            && self.fields == program.union_fids
    }

    /// State of physical row `r`.
    pub fn state(&self, r: usize) -> RowState {
        self.row.get(r).copied().unwrap_or(RowState::Unwalked)
    }

    /// Mark row `r` as a miss of `slot`.
    pub(super) fn set_miss(&mut self, r: usize, miss: DecodeMiss, slot: u32) {
        if let (Some(s), Some(m)) = (self.row.get_mut(r), self.miss.get_mut(r)) {
            *s = RowState::Miss;
            *m = (miss, slot);
            if let Some(code) = self.reason.get_mut(r) {
                *code = 0;
            }
        }
    }

    /// Reason and slot of row `r`, meaningful when its state is [`RowState::Miss`] (slot 0 for a
    /// framing miss).
    pub fn miss_of(&self, r: usize) -> (DecodeMiss, u32) {
        let code = self.reason.get(r).copied().unwrap_or(0);
        if code != 0
            && let Some(miss) =
                miss_from_walk_reason(code, self.reason_arg.get(r).copied().unwrap_or(0))
        {
            return (miss, 0);
        }
        self.miss.get(r).copied().unwrap_or(NO_MISS)
    }

    /// Byte range and part kind recorded for `slot` of row `r`, `None` when the field is absent.
    pub fn range(&self, slot: usize, r: usize) -> Option<(usize, usize, u8)> {
        let i = slot.checked_mul(self.rows)?.checked_add(r)?;
        let (s, e) = (*self.start.get(i)?, *self.end.get(i)?);
        (s <= e).then(|| {
            (
                s as usize,
                e as usize,
                self.kind.get(i).copied().unwrap_or(0),
            )
        })
    }
}

impl SlotTable {
    /// Record the range of `slot` for row `r`.
    #[inline]
    pub(super) fn put(&mut self, slot: usize, r: usize, start: u32, end: u32, kind: u8) {
        let i = slot * self.rows + r;
        if let (Some(s), Some(e), Some(k)) = (
            self.start.get_mut(i),
            self.end.get_mut(i),
            self.kind.get_mut(i),
        ) {
            (*s, *e, *k) = (start, end, kind);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::{FieldEncoding, LayoutField, TaggedPartHeader};
    use sagax_core::{CollectionId, DataType, IndexId};

    fn field(id: u32, tag: u32) -> LayoutField {
        LayoutField {
            field_id: FieldId(id),
            wire_tag: tag,
            data_type: DataType::Int64,
            encoding: FieldEncoding::VarIntSigned,
        }
    }

    fn spec(encoding: LayoutEncoding) -> LayoutSpec {
        LayoutSpec {
            id: LayoutId::CollectionValue(CollectionId(1)),
            encoding,
            fields: vec![field(10, 3), field(11, 4), field(12, 5)],
        }
    }

    fn dfv1() -> LayoutSpec {
        spec(LayoutEncoding::DefraDfv1(vec![
            "a".to_owned(),
            "bb".to_owned(),
            String::new(),
        ]))
    }

    #[test]
    fn a_wanted_field_the_layout_does_not_declare_is_an_error() {
        let err = DecodeProgram::build(&dfv1(), &[FieldId(10), FieldId(99)], 2).unwrap_err();
        assert!(err.to_string().contains("not declared"), "{err}");
    }

    #[test]
    fn a_first_stage_larger_than_the_wanted_list_is_an_error() {
        assert!(DecodeProgram::build(&dfv1(), &[FieldId(10)], 2).is_err());
    }

    #[test]
    fn slots_keep_the_wanted_order_and_every_duplicate() {
        let wanted = [FieldId(12), FieldId(10), FieldId(12), FieldId(11)];
        let p = DecodeProgram::build(&dfv1(), &wanted, 1).unwrap();
        assert_eq!(p.fields(), wanted);
        assert_eq!(p.slot_count(), 4);
        assert_eq!(p.first_stage_len(), 1);
        assert!(p.is_two_stage());
        assert_eq!(p.name(0), b"");
        assert_eq!(p.name(1), b"a");
        assert_eq!(p.name(2), b"");
        assert_eq!(p.name(3), b"bb");
        // Both duplicates of the empty name sit in bucket 0, and only they.
        assert_eq!(p.cand[0], 0b101);
        assert_eq!(p.cand[bucket(b"a") * p.words], 0b10);
    }

    #[test]
    fn a_name_the_layout_does_not_list_is_the_empty_name() {
        let mut s = dfv1();
        s.encoding = LayoutEncoding::DefraDfv1(vec!["a".to_owned()]);
        let p = DecodeProgram::build(&s, &[FieldId(11)], 1).unwrap();
        assert_eq!(p.name(0), b"");
    }

    #[test]
    fn tagged_slots_are_bucketed_by_tag_and_wide_lists_get_more_mask_words() {
        let s = spec(LayoutEncoding::TaggedPartList(TaggedPartHeader {
            magic: b"M".to_vec(),
            has_priority: false,
            has_name: false,
        }));
        let wanted: Vec<FieldId> = (0..130).map(|i| FieldId(10 + i % 3)).collect();
        let p = DecodeProgram::build(&s, &wanted, 130).unwrap();
        assert_eq!(p.words, 3);
        assert_eq!(p.cand.len(), 256 * 3);
        // Tag 3 is wanted by slots 0, 3, 6, ... in all three words.
        let set: u32 = p.cand[3 * 3..3 * 3 + 3]
            .iter()
            .map(|w| w.count_ones())
            .sum();
        assert_eq!(set, 44);
        assert_eq!(p.slots[0].key, SlotKey::Tag(3));
    }

    #[test]
    fn tuple_programs_walk_to_the_largest_wanted_position() {
        let mut s = spec(LayoutEncoding::KeyTuple);
        s.id = LayoutId::IndexKey(IndexId(2));
        let p = DecodeProgram::build(&s, &[FieldId(11), FieldId(10)], 2).unwrap();
        assert_eq!(p.walk_limit, 2);
        assert_eq!(p.by_pos, vec![(0, 1), (1, 0)]);
        assert_eq!(p.stream.len(), 2);
        assert!(p.use_key);
        let none = DecodeProgram::build(&s, &[], 0).unwrap();
        assert_eq!(none.walk_limit, 0);
    }

    #[test]
    fn building_again_replaces_the_previous_program() {
        let mut p = DecodeProgram::build(&dfv1(), &[FieldId(10), FieldId(11)], 2).unwrap();
        p.build_into(&dfv1(), &[FieldId(12)], 1).unwrap();
        assert_eq!(p.fields(), [FieldId(12)]);
        assert_eq!(p.name(0), b"");
        assert_eq!(p.cand.iter().map(|w| w.count_ones()).sum::<u32>(), 1);
    }

    #[test]
    fn tuple_programs_keep_no_candidate_masks_and_switching_layouts_leaves_no_stale_bits() {
        let mut key = spec(LayoutEncoding::KeyTuple);
        key.id = LayoutId::IndexKey(IndexId(2));
        let mut p = DecodeProgram::build(&dfv1(), &[FieldId(10), FieldId(11)], 2).unwrap();
        p.build_into(&key, &[FieldId(11)], 1).unwrap();
        assert!(p.cand.is_empty());
        p.build_into(&dfv1(), &[FieldId(11)], 1).unwrap();
        assert_eq!(p.cand.len(), 256 * p.words);
        assert_eq!(p.cand.iter().map(|w| w.count_ones()).sum::<u32>(), 1);
        assert_eq!(p.cand[bucket(b"bb") * p.words], 1);
        let tagged = spec(LayoutEncoding::TaggedPartList(TaggedPartHeader {
            magic: b"M".to_vec(),
            has_priority: false,
            has_name: false,
        }));
        p.build_into(&tagged, &[FieldId(12), FieldId(10)], 2)
            .unwrap();
        assert_eq!(p.cand.iter().map(|w| w.count_ones()).sum::<u32>(), 2);
        assert_eq!(p.magic, b"M");
    }

    #[test]
    fn bucket_is_zero_for_the_empty_name_and_stays_below_256() {
        assert_eq!(bucket(b""), 0);
        for name in [&b"a"[..], b"name", &[0xff; 300][..]] {
            assert!(bucket(name) < 256);
        }
        assert_eq!(bucket(b"ab"), (2 * 31 + 97 + 7 * 98) & 255);
    }
}
