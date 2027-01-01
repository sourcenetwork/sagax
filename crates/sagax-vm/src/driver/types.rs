//! Public sinks, step control enums, request descriptors, and resume input handles.

use std::sync::Arc;

use sagax_core::{
    CollectionId, FieldId, HostStepId, IndexId, Result, ScalarValue, ScanRange, SourceId,
};
use sagax_data::RowPage;
use sagax_plan::SinkMode;

/// Backpressure response from the host [`RowSink`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SinkStatus {
    /// Sink accepted the value and has buffer space remaining.
    Ok,
    /// Sink byte buffer reached capacity; pipeline must yield so host can flush.
    Full,
}

/// Host output sink receiving produced rows, keys, document ids, or streamed nested lists.
pub trait RowSink {
    /// Optional vectorized chunk fast path receiving a filtered/projected batch without boxing
    /// [`ScalarValue`]s. Return `Ok(Some(n))` when the first `n` active rows (in selection order)
    /// were taken: if `n` is below the active row count the driver yields and delivers the rest
    /// through [`RowSink::emit_row`] on later resumes, in order. `n` above the active row count is a
    /// protocol error. Return `Ok(None)` to fall back to [`RowSink::emit_row`] for the whole chunk.
    fn emit_chunk(&mut self, _chunk: &sagax_data::DataChunk) -> Result<Option<usize>> {
        Ok(None)
    }

    /// Emit one output row of [`ScalarValue`]s.
    fn emit_row(&mut self, row: &[ScalarValue]) -> Result<SinkStatus>;

    /// Open a streamed nested child list within the current parent row (optional).
    fn open_list(&mut self) -> Result<()> {
        Ok(())
    }

    /// Close the current streamed nested child list (optional).
    fn close_list(&mut self) -> Result<()> {
        Ok(())
    }
}

/// In-memory [`RowSink`] collecting emitted rows for tests and small queries.
#[derive(Debug, Default)]
pub struct MemoryRowSink {
    /// Emitted rows.
    pub rows: Vec<Vec<ScalarValue>>,
    /// Optional row cap simulating sink backpressure (`Full` every `yield_every` rows).
    pub yield_every: Option<usize>,
    since_yield: usize,
}

impl MemoryRowSink {
    /// Create an unbounded [`MemoryRowSink`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a [`MemoryRowSink`] returning [`SinkStatus::Full`] after every `n` rows.
    pub fn with_yield_every(n: usize) -> Self {
        Self {
            rows: Vec::new(),
            yield_every: Some(n.max(1)),
            since_yield: 0,
        }
    }
}

impl RowSink for MemoryRowSink {
    fn emit_row(&mut self, row: &[ScalarValue]) -> Result<SinkStatus> {
        self.rows.push(row.to_vec());
        if let Some(limit) = self.yield_every {
            self.since_yield += 1;
            if self.since_yield >= limit {
                self.since_yield = 0;
                return Ok(SinkStatus::Full);
            }
        }
        Ok(SinkStatus::Ok)
    }
}

/// Sink capturing `(key_bytes, doc_id_bytes)` entries for index upkeep/backfill,
/// supporting optional `max_bytes` backpressure (`SinkStatus::Full`).
#[derive(Debug, Default)]
pub struct KeySink {
    /// Emitted `(key, doc_id)` pairs.
    pub entries: Vec<(Vec<u8>, Vec<u8>)>,
    /// Optional per-batch byte threshold before returning `SinkStatus::Full`.
    pub max_bytes: Option<usize>,
    batch_bytes: usize,
}

impl KeySink {
    /// Create a byte-bounded [`KeySink`].
    pub fn with_max_bytes(max_bytes: usize) -> Self {
        Self {
            entries: Vec::new(),
            max_bytes: Some(max_bytes.max(1)),
            batch_bytes: 0,
        }
    }
}

impl RowSink for KeySink {
    fn emit_row(&mut self, row: &[ScalarValue]) -> Result<SinkStatus> {
        let key = match row.first() {
            Some(ScalarValue::Bytes(b)) => b.clone(),
            Some(ScalarValue::String(s)) => s.as_bytes().to_vec(),
            _ => Vec::new(),
        };
        let doc_id = match row.get(1) {
            Some(ScalarValue::Bytes(b)) => b.clone(),
            Some(ScalarValue::String(s)) => s.as_bytes().to_vec(),
            _ => Vec::new(),
        };
        let added = key.len() + doc_id.len() + 16;
        self.entries.push((key, doc_id));
        if let Some(limit) = self.max_bytes {
            self.batch_bytes += added;
            if self.batch_bytes >= limit {
                self.batch_bytes = 0;
                return Ok(SinkStatus::Full);
            }
        }
        Ok(SinkStatus::Ok)
    }
}

/// Sink capturing target document identifiers for update/delete/truncate/GC,
/// supporting optional `max_bytes` backpressure (`SinkStatus::Full`).
#[derive(Debug, Default)]
pub struct DocIdSink {
    /// Matching document identifiers.
    pub doc_ids: Vec<ScalarValue>,
    /// Optional per-batch byte threshold before returning `SinkStatus::Full`.
    pub max_bytes: Option<usize>,
    batch_bytes: usize,
}

impl DocIdSink {
    /// Create a byte-bounded [`DocIdSink`].
    pub fn with_max_bytes(max_bytes: usize) -> Self {
        Self {
            doc_ids: Vec::new(),
            max_bytes: Some(max_bytes.max(1)),
            batch_bytes: 0,
        }
    }
}

impl RowSink for DocIdSink {
    fn emit_row(&mut self, row: &[ScalarValue]) -> Result<SinkStatus> {
        let id = row.first().cloned().unwrap_or(ScalarValue::Null);
        let added = match &id {
            ScalarValue::Bytes(b) => b.len(),
            ScalarValue::String(s) => s.len(),
            _ => 16,
        };
        self.doc_ids.push(id);
        if let Some(limit) = self.max_bytes {
            self.batch_bytes += added;
            if self.batch_bytes >= limit {
                self.batch_bytes = 0;
                return Ok(SinkStatus::Full);
            }
        }
        Ok(SinkStatus::Ok)
    }
}

/// Request asking the host to deliver one page of rows or column batch.
#[derive(Clone, Debug)]
pub struct PageRequest {
    /// Pipeline index requesting the page.
    pub pipeline_idx: usize,
    /// Target collection (or `None` for `HostSource`).
    pub collection: Option<CollectionId>,
    /// Target index if `IndexScan`.
    pub index: Option<IndexId>,
    /// Host source id if `HostSource`.
    pub source_id: Option<SourceId>,
    /// Fields needed by the pipeline (shared immutable slice for zero-alloc `NeedPage`).
    pub projection: Arc<[FieldId]>,
    /// Index/scan key range bounds.
    pub range: Arc<ScanRange>,
    /// Host pagination cursor / token passed back on next request.
    pub cursor: u64,
}

/// Request asking the host to perform a batched point lookup of `keys`.
#[derive(Clone, Debug)]
pub struct KeysRequest {
    /// Target collection.
    pub collection: CollectionId,
    /// Keys to look up.
    pub keys: Vec<ScalarValue>,
    /// Fields to project from matched rows.
    pub projection: Vec<FieldId>,
}

/// Per-run mode controlling [`sagax_plan::PlanNode::AccessGate`] execution.
///
/// The compiled plan itself is identity-agnostic; the host chooses the mode once per [`crate::PipelineDriver`] run.
/// Defaults to [`Self::Filter`] (fail-closed) so a host that forgets to call `set_access_mode`
/// never bypasses an `AccessGate`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum AccessGateMode {
    /// No-op: every row passes through `AccessGate` without pausing (e.g. bypass or wildcard grant).
    AllowAll,
    /// Deny all rows regardless of whether the plan contains an `AccessGate`: no row leaves the
    /// run and execution completes immediately without scanning.
    DenyAll,
    /// Active (default, fail-closed): each `AccessGate` yields [`Step::NeedAccessMask`] for
    /// candidate rows unless satisfied by a scan-level [`ResumeInput::MaskedPage`] pushdown.
    #[default]
    Filter,
}

/// Request asking the host to evaluate read access for active candidate rows.
///
/// Borrow the candidate row identifiers with [`crate::PipelineDriver::pending_access_ids`]
/// (zero-copy slice of length `row_count`) and resume with [`ResumeInput::AccessMask`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct AccessMaskRequest {
    /// Pipeline index awaiting the access bitmask.
    pub pipeline_idx: usize,
    /// Operator counter index identifying the specific [`crate::bytecode::StageOp::AccessGate`].
    pub op_index: u16,
    /// Column index of the `Int64` identifier exposed in `pending_access_ids()`.
    pub id_col: u16,
    /// Number of active candidate rows in `pending_access_ids()`.
    pub row_count: usize,
}

/// Request asking the host to run a host step (ACP, lens migration, tokenizer) over rows.
#[derive(Clone, Debug)]
pub struct HostStepRequest {
    /// Step identifier declared in `PlanNode::HostStep`.
    pub step_id: HostStepId,
    /// Input rows to process.
    pub rows: Vec<Vec<ScalarValue>>,
}

/// Control returned from [`crate::driver::PipelineDriver::resume`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum Step {
    /// Pipeline needs the next page of rows or column batch. The host releases the page or batch
    /// it held and delivers the next one; until this step it passes the current one again on
    /// every call.
    NeedPage(PageRequest),
    /// Pipeline needs batched key lookups fulfilled.
    NeedKeys(KeysRequest),
    /// Pipeline needs a host step executed over the attached chunk rows.
    Host(HostStepRequest),
    /// Pipeline needs an LSB-first access allow bitmask for the active candidate IDs
    /// exposed by `pending_access_ids()`.
    ///
    /// Contract P still applies: the host keeps any open [`RowPage`] alive until [`Step::NeedPage`] or [`Step::Done`].
    NeedAccessMask(AccessMaskRequest),
    /// Work budget or sink capacity reached; the host flushes its sink and calls `resume` again,
    /// passing the page or batch it holds again (see [`ResumeInput`]).
    Yield,
    /// Query finished; all rows emitted to sink.
    Done,
}

/// Input returned by the host in response to the preceding [`Step`].
///
/// The host keeps the page or batch it delivered and passes it again on every call until the
/// driver returns [`Step::NeedPage`] or [`Step::Done`], except on a call that answers
/// [`Step::NeedKeys`], [`Step::Host`], or [`Step::NeedAccessMask`], which passes the answer. A run
/// that stops inside a page (a full sink, a spent budget, a lookup, an access check) continues in
/// that same page on the next call: passing a different page, or `None`, while the current one has
/// rows left is a protocol error, and a page that is already finished is ignored. This is the
/// "valid until the host releases the page" of the lent-buffer rules, with the release made
/// explicit.
#[non_exhaustive]
pub enum ResumeInput<'a> {
    /// Row-store page bytes decoded via declared [`sagax_data::LayoutRegistry`].
    Page(RowPage<'a>),
    /// Row-store page paired with an LSB-first allow bitmask over `0..page.entries.len()`.
    ///
    /// The bitmask is always binding at scan decode regardless of [`AccessGateMode`] or plan
    /// shape: entries with bit `0` are never decoded or emitted. In [`AccessGateMode::Filter`],
    /// when the pipeline has a single scan-level `_version` [`crate::bytecode::StageOp::AccessGate`]
    /// with no `Limit`, join, unnest, host step, or fallible expression below it, that gate is
    /// skipped because the mask already enforced it; every other `AccessGate` still runs.
    MaskedPage {
        /// Borrowed row page.
        page: RowPage<'a>,
        /// Packed LSB-first `u64` words with bit `i == 1` allowing `page.entries[i]`.
        mask: &'a [u64],
    },
    /// Column-store lent Arrow-compatible batch.
    Batch(sagax_data::ColumnBatch<'a>),
    /// A batch the host checked once with [`sagax_data::ColumnBatch::checked`]: the driver makes
    /// no pass over its buffers. Every other rule is that of [`ResumeInput::Batch`].
    CheckedBatch(sagax_data::CheckedBatch<'a>),
    /// Pre-decoded rows matching the source projection (for `HostSource`, `KeptInput`, or test hosts).
    DecodedRows {
        /// Rows matching source schema.
        rows: Vec<Vec<ScalarValue>>,
        /// `true` if this is the final page of the source.
        eof: bool,
    },
    /// Keyed lookup results paired with the requested keys.
    Keys(Vec<(ScalarValue, Vec<ScalarValue>)>),
    /// Appended columns returned from [`Step::Host`].
    HostColumns(Vec<Vec<ScalarValue>>),
    /// LSB-first allow bitmask answering [`Step::NeedAccessMask`] (bit `k == 1` keeps candidate `k`).
    AccessMask(&'a [u64]),
}

pub(super) fn emit_one_slice(
    sink: &mut dyn RowSink,
    row: &[ScalarValue],
    mode: SinkMode,
    is_nested: bool,
) -> Result<SinkStatus> {
    if is_nested && matches!(mode, SinkMode::Rows) {
        sink.open_list()?;
        let res = sink.emit_row(row);
        sink.close_list()?;
        return res;
    }
    match mode {
        SinkMode::Rows | SinkMode::IndexKeys => sink.emit_row(row),
        SinkMode::DocIds => sink.emit_row(core::slice::from_ref(
            row.first().unwrap_or(&ScalarValue::Null),
        )),
    }
}

impl<'a> ResumeInput<'a> {
    /// The lent batch of a `Batch` or `CheckedBatch` input and whether the host checked it.
    pub fn lent_batch(&self) -> Option<(&sagax_data::ColumnBatch<'a>, bool)> {
        match self {
            Self::Batch(b) => Some((b, false)),
            Self::CheckedBatch(c) => Some((c.batch(), true)),
            _ => None,
        }
    }
}
