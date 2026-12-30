//! The decode programs of a run's row sources and the column order they decode into.
//!
//! A row source decodes straight into the columns of its pooled source chunk through a
//! [`DecodeProgram`] built once per run, at its first chunk, from the layout and the wanted
//! fields. Slot `i` of a program fills column `i` of the slice it is given, and the columns of a
//! scan are in schema order, so a staged scan swaps the columns it decodes to the front of the
//! chunk for the call and swaps them back after ([`ColPerm`]): an in-place permutation of the
//! column headers, no allocation once the two index lists are warm, no copy of any value.
//!
//! Invariants: a program belongs to one pipeline and is rebuilt at the start of every run
//! (`built_for` is cleared by `prepare_for_run`), so a program freed and replaced at the same
//! address never reuses a stale one; `cols` is empty when the slot order is the column order, and
//! otherwise names each slot's destination column, predicate columns first, then the columns only
//! the output reads, each once; a staged scan with a destination column that is not fixed width
//! keeps one program per stage (`split`), because a two-stage program writes columns at their
//! page rows.

use sagax_core::{Digest32, FieldId, Result, SagaxError};
use sagax_data::layout::{DecodeProgram, LayoutSpec, NativeWalk, SlotTable, Stage};
use sagax_data::native::{FramingKind, InputForm, WalkShape};
use sagax_data::{
    ColumnVector, DataChunk, DecodeScratch, DecodeTarget, FallbackDecoder, LayoutDecoder,
    LayoutEncoding, LayoutId, LayoutRegistry, RowEntry,
};

use crate::bytecode::PipelineSource;

/// Destination columns of a scan's slots: the predicate columns first, then the columns only the
/// output reads, each once, skipping metadata columns (`fields` is the number of field columns).
pub(super) fn slot_columns<'a>(
    fields: usize,
    pred: &'a [u16],
    out: &'a [u16],
) -> impl Iterator<Item = u16> + 'a {
    pred.iter()
        .chain(out.iter())
        .copied()
        .enumerate()
        .filter(move |&(i, c)| {
            usize::from(c) < fields && !pred.iter().chain(out.iter()).take(i).any(|&p| p == c)
        })
        .map(|(_, c)| c)
}

/// The programs of one pipeline's row source.
#[derive(Debug, Default)]
pub(super) struct PipeProgram {
    /// Digest of the layouts the programs were built from; `None` until built in this run.
    built_for: Option<Digest32>,
    /// Both stages of a scan, or its one stage.
    main: DecodeProgram,
    /// The predicate stage of a split scan.
    pred: DecodeProgram,
    /// The output stage of a split scan.
    out: DecodeProgram,
    /// Destination column of each slot, empty when slot `i` is column `i`.
    cols: Vec<u16>,
    /// Slots of the predicate stage.
    n_pred: usize,
    /// A staged scan whose columns are not all fixed width decodes its stages as two programs.
    split: bool,
    /// The wanted fields, in slot order, while a program is built.
    fids: Vec<FieldId>,
}

impl PipeProgram {
    /// The program of `spec` that fills columns `0..wanted.len()` in order, in one stage.
    pub(super) fn ensure_identity(
        &mut self,
        spec: &LayoutSpec,
        digest: Digest32,
        wanted: &[FieldId],
    ) -> Result<()> {
        if self.built_for == Some(digest) {
            return Ok(());
        }
        self.built_for = None;
        self.main.build_into(spec, wanted, wanted.len())?;
        self.cols.clear();
        self.n_pred = wanted.len();
        self.split = false;
        self.built_for = Some(digest);
        Ok(())
    }

    /// The programs of a scan that reads `pred` columns for every row and `out` columns for the
    /// rows a filter keeps (`out` may be empty for a predicate-only scan). `columns` are the
    /// chunk's columns, typed for the scan's schema.
    pub(super) fn ensure_scan(
        &mut self,
        spec: &LayoutSpec,
        digest: Digest32,
        projection: &[FieldId],
        columns: &[ColumnVector],
        pred: &[u16],
        out: &[u16],
    ) -> Result<()> {
        if self.built_for == Some(digest) {
            return Ok(());
        }
        self.built_for = None;
        self.cols.clear();
        self.cols.extend(slot_columns(projection.len(), pred, out));
        self.n_pred = slot_columns(projection.len(), pred, &[]).count();
        self.fids.clear();
        for &c in &self.cols {
            let fid = projection.get(usize::from(c)).ok_or_else(slot_range)?;
            self.fids.push(*fid);
        }
        let n = self.fids.len();
        let mut flat = true;
        for &c in &self.cols {
            flat &= columns
                .get(usize::from(c))
                .ok_or_else(slot_range)?
                .is_flat();
        }
        self.split = n > self.n_pred && !flat;
        if self.split {
            let (pred_fids, out_fids) = self.fids.split_at(self.n_pred.min(n));
            self.pred.build_into(spec, pred_fids, pred_fids.len())?;
            self.out.build_into(spec, out_fids, out_fids.len())?;
        } else {
            self.main.build_into(spec, &self.fids, self.n_pred)?;
        }
        self.built_for = Some(digest);
        Ok(())
    }

    /// Whether the programs built for a scan read `pred` and `out` of `projection` and were built
    /// from the layouts of `digest`: the check of a cache that outlives a run.
    pub(super) fn matches_scan(
        &self,
        digest: Digest32,
        projection: &[FieldId],
        pred: &[u16],
        out: &[u16],
    ) -> bool {
        let program = if self.split { &self.pred } else { &self.main };
        let want = slot_columns(projection.len(), pred, out);
        self.built_for == Some(digest)
            && self.cols.iter().copied().eq(want)
            && program.fields().iter().copied().eq(self
                .cols
                .iter()
                .filter_map(|&c| projection.get(usize::from(c)).copied()))
    }

    /// Whether the program built for an identity scan reads `wanted` from layouts of `digest`.
    pub(super) fn matches_identity(&self, digest: Digest32, wanted: &[FieldId]) -> bool {
        self.built_for == Some(digest)
            && !self.split
            && self.cols.is_empty()
            && self.main.fields() == wanted
    }

    /// Forget what was built: the next `ensure_*` builds again.
    pub(super) fn invalidate(&mut self) {
        self.built_for = None;
    }

    /// Whether the scan decodes its stages as two programs, which a generated walk cannot carry.
    pub(super) fn is_split(&self) -> bool {
        self.split
    }

    /// Slots of the program of an unsplit scan: what a generated walk is checked against.
    pub(super) fn main_slots(&self) -> usize {
        self.main.slot_count()
    }

    /// Whether the program decodes any field.
    pub(super) fn has_slots(&self) -> bool {
        self.main.slot_count() > 0
    }

    /// Whether the scan has a second stage: columns only the output reads.
    pub(super) fn has_second_stage(&self) -> bool {
        if self.split {
            self.out.slot_count() > 0
        } else {
            self.main.is_two_stage()
        }
    }

    /// Run the predicate stage over every row of `entries`, or only the rows currently in
    /// `chunk.selection` when `selected` is `true` (e.g. a pre-masked page).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn first_stage(
        &self,
        entries: &[RowEntry<'_>],
        chunk: &mut DataChunk,
        selected: bool,
        fallback: Option<&dyn FallbackDecoder>,
        table: &mut SlotTable,
        scratch: &mut DecodeScratch,
        perm: &mut ColPerm,
        native: Option<&NativeWalk<'_>>,
    ) -> Result<()> {
        let program = if self.split { &self.pred } else { &self.main };
        let order = self.cols.get(..program.slot_count()).unwrap_or(&[]);
        // A generated walk is built for the one program of an unsplit scan.
        let native = native.filter(|_| !self.split);
        decode_into(
            program,
            order,
            Stage::First,
            selected,
            entries,
            chunk,
            fallback,
            table,
            scratch,
            perm,
            native,
        )
    }

    /// Run the output stage over the rows the chunk's selection keeps: the rest of the walk of the
    /// first stage, or, for a split scan, a walk of its own over the selected rows.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn second_stage(
        &self,
        entries: &[RowEntry<'_>],
        chunk: &mut DataChunk,
        fallback: Option<&dyn FallbackDecoder>,
        table: &mut SlotTable,
        scratch: &mut DecodeScratch,
        perm: &mut ColPerm,
        native: Option<&NativeWalk<'_>>,
    ) -> Result<()> {
        if self.split {
            let order = self.cols.get(self.n_pred..).unwrap_or(&[]);
            decode_into(
                &self.out,
                order,
                Stage::First,
                true,
                entries,
                chunk,
                fallback,
                table,
                scratch,
                perm,
                None,
            )
        } else {
            decode_into(
                &self.main,
                &self.cols,
                Stage::Second,
                true,
                entries,
                chunk,
                fallback,
                table,
                scratch,
                perm,
                native,
            )
        }
    }
}

/// The walk shape of the decode program a run builds for the row source of `source`, the one
/// function the driver's program choice and the compile's input both go through: built with the
/// same `ensure_scan` or `ensure_identity` the driver calls, over columns typed from the source
/// schema. `None` when the source has no row layout, the layout is not registered, the scan splits
/// its program in two (one generated function cannot carry two programs), or the program fails to
/// build, so that plan has no native walk.
pub fn walk_shape_of(
    source: &PipelineSource,
    leading_filter: bool,
    layouts: &LayoutRegistry,
) -> Option<WalkShape> {
    let mut program = PipeProgram::default();
    let digest = layouts.digest();
    match source {
        PipelineSource::Scan {
            collection,
            projection,
            schema,
            pred_cols,
            out_cols,
            ..
        } => {
            let spec = layouts.get(LayoutId::CollectionValue(*collection))?;
            let out_has_fields = out_cols.iter().any(|&c| usize::from(c) < projection.len());
            if out_has_fields && leading_filter {
                let columns: Vec<ColumnVector> = schema
                    .iter()
                    .map(|t| ColumnVector::with_capacity(t.clone(), 0))
                    .collect();
                program
                    .ensure_scan(spec, digest, projection, &columns, pred_cols, out_cols)
                    .ok()?;
            } else {
                program.ensure_identity(spec, digest, projection).ok()?;
            }
        }
        PipelineSource::IndexScan {
            index, key_fields, ..
        } => {
            let spec = layouts.get(LayoutId::IndexKey(*index))?;
            program.ensure_identity(spec, digest, key_fields).ok()?;
        }
        _ => return None,
    }
    (!program.split).then(|| program.main.walk_shape())
}

/// The input form of a pipeline that starts at `source`: row pages of the layout's framing when
/// the host feeds rows of a declared layout, lent columns otherwise. The gate's selection and the
/// driver's lookup both read it.
pub fn input_form(source: &PipelineSource, layouts: &LayoutRegistry) -> InputForm {
    let id = match source {
        PipelineSource::Scan { collection, .. } | PipelineSource::KeyLookup { collection, .. } => {
            LayoutId::CollectionValue(*collection)
        }
        PipelineSource::IndexScan { index, .. } => LayoutId::IndexKey(*index),
        _ => return InputForm::LentBatch,
    };
    layouts.get(id).map_or(InputForm::LentBatch, |spec| {
        InputForm::RowPage(match spec.encoding {
            LayoutEncoding::DefraDfv1(_) => FramingKind::Dfv1,
            LayoutEncoding::TaggedPartList(_) => FramingKind::Tagged,
            LayoutEncoding::FixedTuple => FramingKind::Fixed,
            LayoutEncoding::KeyTuple => FramingKind::Key,
        })
    })
}

fn slot_range() -> SagaxError {
    SagaxError::Layout("a decoded column is outside the source schema".to_owned())
}

/// Decode `stage` of `program` into the columns of `chunk` named by `order` (the first
/// `slot_count` columns when `order` is empty), for every row or, with `selected`, the rows the
/// chunk's selection keeps at their own row.
#[allow(clippy::too_many_arguments)]
pub(super) fn decode_into(
    program: &DecodeProgram,
    order: &[u16],
    stage: Stage,
    selected: bool,
    entries: &[RowEntry<'_>],
    chunk: &mut DataChunk,
    fallback: Option<&dyn FallbackDecoder>,
    table: &mut SlotTable,
    scratch: &mut DecodeScratch,
    perm: &mut ColPerm,
    native: Option<&NativeWalk<'_>>,
) -> Result<()> {
    let n = program.slot_count();
    if !order.is_empty() {
        perm.gather(&mut chunk.columns, order);
    }
    let target = if selected {
        DecodeTarget::AtSelectedRows {
            selection: &chunk.selection,
            row_count: entries.len(),
        }
    } else {
        DecodeTarget::All
    };
    let res = match (chunk.columns.get_mut(..n), native) {
        (Some(cols), Some(native)) => LayoutDecoder::decode_staged_native(
            program,
            entries,
            stage,
            target,
            cols,
            &mut chunk.arena,
            fallback,
            table,
            scratch,
            native,
        ),
        (Some(cols), None) => LayoutDecoder::decode_staged(
            program,
            entries,
            stage,
            target,
            cols,
            &mut chunk.arena,
            fallback,
            table,
            scratch,
        ),
        (None, _) => Err(slot_range()),
    };
    if !order.is_empty() {
        perm.restore(&mut chunk.columns);
    }
    res
}

/// Swaps chosen columns to the front of a column list and back, in place.
///
/// `who[pos]` is the original index of the column now at `pos` and `loc[orig]` its position, both
/// kept as identity between uses.
#[derive(Debug, Default)]
pub(super) struct ColPerm {
    who: Vec<u16>,
    loc: Vec<u16>,
}

impl ColPerm {
    /// Move the columns `order` names to positions `0..order.len()`, in that order. Every entry of
    /// `order` must be a distinct index below `cols.len()`; one that is not is left where it is.
    pub(super) fn gather(&mut self, cols: &mut [ColumnVector], order: &[u16]) {
        let n = cols.len();
        self.who.clear();
        self.who.extend((0..n).map(|i| i as u16));
        self.loc.clear();
        self.loc.extend((0..n).map(|i| i as u16));
        for (at, &want) in order.iter().enumerate() {
            self.put(cols, at, usize::from(want));
        }
    }

    /// Undo the last [`Self::gather`]: every column back at its own index.
    pub(super) fn restore(&mut self, cols: &mut [ColumnVector]) {
        for at in 0..cols.len() {
            self.put(cols, at, at);
        }
    }

    /// Put the column that was originally `want` at position `at`.
    fn put(&mut self, cols: &mut [ColumnVector], at: usize, want: usize) {
        let (Some(&from), Some(&there)) = (self.loc.get(want), self.who.get(at)) else {
            return;
        };
        let from = usize::from(from);
        if from == at || from >= cols.len() || at >= cols.len() {
            return;
        }
        cols.swap(at, from);
        if let Some(w) = self.who.get_mut(from) {
            *w = there;
        }
        if let Some(l) = self.loc.get_mut(usize::from(there)) {
            *l = from as u16;
        }
        if let Some(w) = self.who.get_mut(at) {
            *w = want as u16;
        }
        if let Some(l) = self.loc.get_mut(want) {
            *l = at as u16;
        }
    }
}

#[cfg(test)]
mod tests {
    use sagax_core::DataType;

    use super::*;

    fn columns() -> Vec<ColumnVector> {
        [
            DataType::Int64,
            DataType::String,
            DataType::Bool,
            DataType::Float64,
        ]
        .into_iter()
        .map(|t| ColumnVector::with_capacity(t, 1))
        .collect()
    }

    fn types(cols: &[ColumnVector]) -> Vec<DataType> {
        cols.iter().map(|c| c.data_type.clone()).collect()
    }

    #[test]
    fn gather_moves_the_named_columns_to_the_front_and_restore_undoes_it() {
        let mut cols = columns();
        let before = types(&cols);
        let mut perm = ColPerm::default();
        perm.gather(&mut cols, &[3, 1]);
        assert_eq!(
            types(&cols)[..2],
            [DataType::Float64, DataType::String],
            "named columns lead, in order"
        );
        perm.restore(&mut cols);
        assert_eq!(types(&cols), before);
        // Again from a warm permutation, with the first position already right.
        perm.gather(&mut cols, &[0, 2, 3]);
        assert_eq!(
            types(&cols)[..3],
            [DataType::Int64, DataType::Bool, DataType::Float64]
        );
        perm.restore(&mut cols);
        assert_eq!(types(&cols), before);
    }

    #[test]
    fn an_entry_outside_the_columns_leaves_them_in_place() {
        let mut cols = columns();
        let before = types(&cols);
        let mut perm = ColPerm::default();
        perm.gather(&mut cols, &[9]);
        assert_eq!(types(&cols), before);
        perm.restore(&mut cols);
        assert_eq!(types(&cols), before);
    }

    #[test]
    fn slot_columns_lists_predicates_then_outputs_once_and_skips_metadata() {
        let got: Vec<u16> = slot_columns(3, &[2, 0, 2], &[1, 0, 4, 5]).collect();
        assert_eq!(got, [2, 0, 1]);
        assert_eq!(slot_columns(3, &[4], &[5]).count(), 0);
        let preds: Vec<u16> = slot_columns(3, &[2, 0, 2], &[]).collect();
        assert_eq!(preds, [2, 0]);
    }
}
