//! Allocation-free result sinks: typed column reads through the selection for chunks, and
//! `ScalarValue` rows for blocking operators, which emit only row-wise.

use sagax::{
    ColumnData, ColumnVector, DEFAULT_CHUNK_CAP, DataChunk, Result, RowSink, SagaxError,
    ScalarValue, SelectionVector, SinkStatus,
};

use crate::checksum::{BatchHasher, Ordered, Outcome, RowHasher};
use crate::config::Query;

/// Staged filters load only surviving rows, so validity is checked on the selected rows.
fn selected_valid(col: &ColumnVector, sel: &SelectionVector) -> bool {
    col.validity.is_all_valid()
        || (0..sel.len()).all(|p| col.validity.is_valid(sel.get(p) as usize))
}

fn unsupported(what: &str) -> SagaxError {
    SagaxError::Execution(format!("bench sink cannot read {what}"))
}

/// Hash every selected row of `chunk` column-major into `h`.
fn fold_chunk(h: &mut BatchHasher, chunk: &DataChunk) -> Result<()> {
    let sel = &chunk.selection;
    let n = sel.len();
    h.begin(n);
    let rows = || (0..n).map(|p| sel.get(p) as usize);
    for col in &chunk.columns {
        if !selected_valid(col, sel) {
            return Err(unsupported("a NULL value in a hashed column"));
        }
        match &col.data {
            ColumnData::Int64(v) => h.i64s(rows().map(|i| v[i])),
            ColumnData::Float64(v) => h.f64s(rows().map(|i| v[i])),
            // SAFETY: views point into the shared Arrow buffers, alive for the whole run.
            ColumnData::String(v) => h.strs(rows().map(|i| unsafe { v[i].as_bytes() })),
            _ => return Err(unsupported("this column type")),
        }
    }
    Ok(())
}

fn row_hash(row: &[ScalarValue]) -> Result<RowHasher> {
    let mut h = RowHasher::default();
    for v in row {
        match v {
            ScalarValue::Int64(i) => h.i64(*i),
            ScalarValue::Float64(f) => h.f64(*f),
            ScalarValue::String(s) => h.bytes(s.as_bytes()),
            _ => return Err(unsupported("this value type")),
        }
    }
    Ok(h)
}

/// Order-insensitive checksum sink (filter, group-by, join, and per-thread partials).
pub struct HashSink {
    hasher: BatchHasher,
    /// Accumulated outcome.
    pub out: Outcome,
}

impl Default for HashSink {
    fn default() -> Self {
        Self {
            hasher: BatchHasher::with_capacity(DEFAULT_CHUNK_CAP),
            out: Outcome::default(),
        }
    }
}

impl HashSink {
    /// Forget the previous run, keeping the scratch.
    pub fn reset(&mut self) {
        self.out = Outcome::default();
    }
}

impl RowSink for HashSink {
    fn emit_chunk(&mut self, chunk: &DataChunk) -> Result<Option<usize>> {
        fold_chunk(&mut self.hasher, chunk)?;
        self.out.add_unordered(&self.hasher);
        Ok(Some(self.hasher.len()))
    }

    fn emit_row(&mut self, row: &[ScalarValue]) -> Result<SinkStatus> {
        self.out.add_row_unordered(row_hash(row)?);
        Ok(SinkStatus::Ok)
    }
}

/// Position-weighted checksum sink that also checks the sort key never increases.
pub struct OrderedSink {
    hasher: BatchHasher,
    ord: Ordered,
}

impl Default for OrderedSink {
    fn default() -> Self {
        Self {
            hasher: BatchHasher::with_capacity(DEFAULT_CHUNK_CAP),
            ord: Ordered::default(),
        }
    }
}

impl OrderedSink {
    /// Forget the previous run, keeping the scratch.
    pub fn reset(&mut self) {
        self.ord = Ordered::default();
    }

    /// The accumulated outcome.
    pub fn outcome(&self) -> Outcome {
        self.ord.outcome()
    }
}

impl RowSink for OrderedSink {
    fn emit_chunk(&mut self, chunk: &DataChunk) -> Result<Option<usize>> {
        fold_chunk(&mut self.hasher, chunk)?;
        let ColumnData::Float64(keys) = &chunk.columns[Query::SORT_KEY_COL].data else {
            return Err(unsupported("a non-Float64 sort key"));
        };
        let sel = &chunk.selection;
        let n = sel.len();
        self.ord
            .add_batch(&self.hasher, (0..n).map(|p| keys[sel.get(p) as usize]));
        Ok(Some(n))
    }

    fn emit_row(&mut self, row: &[ScalarValue]) -> Result<SinkStatus> {
        let Some(ScalarValue::Float64(key)) = row.get(Query::SORT_KEY_COL) else {
            return Err(unsupported("a non-Float64 sort key"));
        };
        self.ord.add_row(row_hash(row)?, *key);
        Ok(SinkStatus::Ok)
    }
}

/// Collects rows into compact typed columns for the host combine step: the first
/// `ints.len()` output columns are `Int64`, the rest `Float64`.
pub struct CollectSink {
    /// `Int64` columns.
    pub ints: Vec<Vec<i64>>,
    /// `Float64` columns.
    pub floats: Vec<Vec<f64>>,
}

impl CollectSink {
    /// `ints` leading `Int64` columns then `floats` `Float64` columns, with room for `cap` rows.
    pub fn new(ints: usize, floats: usize, cap: usize) -> Self {
        Self {
            ints: (0..ints).map(|_| Vec::with_capacity(cap)).collect(),
            floats: (0..floats).map(|_| Vec::with_capacity(cap)).collect(),
        }
    }

    /// Drop the rows, keeping the capacity.
    pub fn clear(&mut self) {
        self.ints.iter_mut().for_each(Vec::clear);
        self.floats.iter_mut().for_each(Vec::clear);
    }

    /// Append `other`'s rows (same layout).
    pub fn extend(&mut self, other: &CollectSink) {
        for (a, b) in self.ints.iter_mut().zip(&other.ints) {
            a.extend_from_slice(b);
        }
        for (a, b) in self.floats.iter_mut().zip(&other.floats) {
            a.extend_from_slice(b);
        }
    }

    /// Number of collected rows.
    pub fn rows(&self) -> usize {
        self.ints
            .first()
            .map_or_else(|| self.floats.first().map_or(0, Vec::len), Vec::len)
    }
}

impl RowSink for CollectSink {
    fn emit_chunk(&mut self, chunk: &DataChunk) -> Result<Option<usize>> {
        let sel = &chunk.selection;
        let n = sel.len();
        let ni = self.ints.len();
        if chunk.columns.len() != ni + self.floats.len() {
            return Err(unsupported(
                "a column count that does not match the collector",
            ));
        }
        for (i, src) in chunk.columns.iter().enumerate() {
            if !selected_valid(src, sel) {
                return Err(unsupported("a NULL value in a collected column"));
            }
            match &src.data {
                ColumnData::Int64(v) if i < ni => {
                    self.ints[i].extend((0..n).map(|p| v[sel.get(p) as usize]));
                }
                ColumnData::Float64(v) if i >= ni => {
                    self.floats[i - ni].extend((0..n).map(|p| v[sel.get(p) as usize]));
                }
                _ => return Err(unsupported("a column that does not match the collector")),
            }
        }
        Ok(Some(n))
    }

    fn emit_row(&mut self, row: &[ScalarValue]) -> Result<SinkStatus> {
        let ni = self.ints.len();
        if row.len() != ni + self.floats.len() {
            return Err(unsupported(
                "a column count that does not match the collector",
            ));
        }
        for (i, v) in row.iter().enumerate() {
            match v {
                ScalarValue::Int64(x) if i < ni => self.ints[i].push(*x),
                ScalarValue::Float64(x) if i >= ni => self.floats[i - ni].push(*x),
                _ => return Err(unsupported("a value that does not match the collector")),
            }
        }
        Ok(SinkStatus::Ok)
    }
}
