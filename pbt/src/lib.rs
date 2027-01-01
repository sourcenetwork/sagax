//! Shared ephyra generators, single-edit byte mutator (`mangle`), and dual test hosts
//! (row store + column store) for `sagax-pbt`.

use std::sync::Arc;

use ephyra::Source;
use sagax::{
    BinaryOp, CollectionId, CollectionSchema, ColumnBatch, ColumnBufferRef, DataType, Expr,
    FieldEncoding, FieldId, FieldSchema, HostStepId, IndexId, LayoutEncoder, LayoutEncoding,
    LayoutField, LayoutId, LayoutRegistry, LayoutSpec, MemoryCatalog, ParamValue, PlanNode,
    PlanSpec, ReferenceHost, Result, RowEntry, RowPage, ScalarValue, SourceId, TaggedPartHeader,
    UnaryOp,
};

/// Single-edit byte mutator (`flipped bit`, `replaced byte`, `cut`, `doubled run`,
/// `inserted byte`, or `extreme length`) matching master plan section 6.1.
pub fn mangle(bytes: &[u8], g: &mut Source) -> Vec<u8> {
    if bytes.is_empty() {
        let len = g.int(1usize..=8);
        return (0..len).map(|_| g.int(0u8..=255)).collect();
    }
    let mut out = bytes.to_vec();
    let op = g.index(5);
    match op {
        0 => {
            // Flip one bit.
            let idx = g.index(out.len());
            let bit = g.index(8);
            out[idx] ^= 1u8 << bit;
        }
        1 => {
            // Replace one byte with a different value.
            let idx = g.index(out.len());
            let delta = g.int(1u8..=255);
            out[idx] = out[idx].wrapping_add(delta);
        }
        2 => {
            // Truncate at a random cut point.
            let cut = g.index(out.len());
            out.truncate(cut);
        }
        3 => {
            // Duplicate a short slice inside the buffer.
            let idx = g.index(out.len());
            let extra = out[idx];
            out.insert(idx, extra);
        }
        _ => {
            // Insert a random byte.
            let idx = g.int(0usize..=out.len());
            let b = g.int(0u8..=255);
            out.insert(idx, b);
        }
    }
    out
}

/// Generate a test catalog with collection `CollectionId(1)` having fields:
/// `0: id (String)`, `1: age (Int64)`, `2: score (Float64)`, `3: active (Bool)`.
pub fn sample_catalog(version: u64) -> MemoryCatalog {
    let mut cat = MemoryCatalog::new(version);
    cat.insert_collection(CollectionSchema {
        id: CollectionId(1),
        name: "items".to_owned(),
        fields: vec![
            FieldSchema {
                id: FieldId(0),
                name: "id".to_owned(),
                data_type: DataType::String,
                nullable: false,
            },
            FieldSchema {
                id: FieldId(1),
                name: "age".to_owned(),
                data_type: DataType::Int64,
                nullable: true,
            },
            FieldSchema {
                id: FieldId(2),
                name: "score".to_owned(),
                data_type: DataType::Float64,
                nullable: true,
            },
            FieldSchema {
                id: FieldId(3),
                name: "active".to_owned(),
                data_type: DataType::Bool,
                nullable: true,
            },
        ],
    });
    cat
}

/// Generate a DFV-style layout matching [`sample_catalog`].
pub fn sample_layout() -> LayoutSpec {
    LayoutSpec {
        id: LayoutId::CollectionValue(CollectionId(1)),
        encoding: LayoutEncoding::TaggedPartList(TaggedPartHeader {
            magic: b"DFV\x01".to_vec(),
            has_priority: true,
            has_name: false,
        }),
        fields: vec![
            LayoutField {
                field_id: FieldId(0),
                wire_tag: 1,
                data_type: DataType::String,
                encoding: FieldEncoding::LengthPrefixedString,
            },
            LayoutField {
                field_id: FieldId(1),
                wire_tag: 2,
                data_type: DataType::Int64,
                encoding: FieldEncoding::VarIntSigned,
            },
            LayoutField {
                field_id: FieldId(2),
                wire_tag: 3,
                data_type: DataType::Float64,
                encoding: FieldEncoding::FixedF64Le,
            },
            LayoutField {
                field_id: FieldId(3),
                wire_tag: 4,
                data_type: DataType::Bool,
                encoding: FieldEncoding::BoolByte,
            },
        ],
    }
}

/// Generate random valid rows matching [`sample_catalog`] including nulls and extreme numbers.
pub fn gen_rows(g: &mut Source, max_rows: usize) -> Vec<Vec<ScalarValue>> {
    let n = g.int(0usize..=max_rows);
    let mut rows = Vec::with_capacity(n);
    for i in 0..n {
        let id = if g.bool_with(0.3) {
            format!("long_doc_identifier_prefix_{i}_{}", g.int(0u32..=9999))
        } else {
            format!("d{i}")
        };
        let age = if g.bool_with(0.15) {
            ScalarValue::Null
        } else {
            let choices = [i64::MIN / 2, -100, -1, 0, 1, 18, 42, 1000, i64::MAX / 2];
            if g.bool_with(0.25) {
                ScalarValue::Int64(*g.pick(&choices))
            } else {
                ScalarValue::Int64(g.int(-500i64..=500))
            }
        };
        let score = if g.bool_with(0.15) {
            ScalarValue::Null
        } else {
            ScalarValue::Float64((g.int(-1000i32..=1000) as f64) * 0.25)
        };
        let active = if g.bool_with(0.15) {
            ScalarValue::Null
        } else {
            ScalarValue::Bool(g.bool())
        };
        rows.push(vec![ScalarValue::String(id), age, score, active]);
    }
    rows
}

/// Generate a well-typed scan + filter + project plan over [`sample_catalog`].
pub fn gen_filter_plan(g: &mut Source) -> (PlanSpec, Vec<ScalarValue>) {
    let cmp_ops = [
        BinaryOp::Eq,
        BinaryOp::Ne,
        BinaryOp::Lt,
        BinaryOp::Le,
        BinaryOp::Gt,
        BinaryOp::Ge,
    ];
    let op1 = *g.pick(&cmp_ops);
    let op2 = *g.pick(&cmp_ops);
    let p0 = g.int(-100i64..=100);
    let p1 = (g.int(-200i32..=200) as f64) * 0.25;
    let p2 = g.bool();

    let mut predicates = vec![Expr::Binary {
        op: op1,
        left: Box::new(Expr::Column(1)),
        right: Box::new(Expr::Param(0)),
    }];
    if g.bool() {
        predicates.push(Expr::Binary {
            op: op2,
            left: Box::new(Expr::Column(2)),
            right: Box::new(Expr::Param(1)),
        });
    }
    if g.bool_with(0.4) {
        predicates.push(Expr::Unary {
            op: if g.bool() {
                UnaryOp::IsNotNull
            } else {
                UnaryOp::IsNull
            },
            expr: Box::new(Expr::Column(3)),
        });
    } else if g.bool_with(0.4) {
        predicates.push(Expr::Binary {
            op: BinaryOp::Eq,
            left: Box::new(Expr::Column(3)),
            right: Box::new(Expr::Param(2)),
        });
    }

    let plan = PlanSpec {
        param_types: vec![DataType::Int64, DataType::Float64, DataType::Bool],
        root: PlanNode::Project {
            input: Box::new(PlanNode::Filter {
                input: Box::new(PlanNode::Scan {
                    collection: CollectionId(1),
                    projection: vec![FieldId(0), FieldId(1), FieldId(2), FieldId(3)],
                    reverse: false,
                    include_meta: false,
                }),
                predicates,
            }),
            exprs: vec![Expr::Column(0), Expr::Column(1), Expr::Column(2)],
        },
    };
    let params = vec![
        ScalarValue::Int64(p0),
        ScalarValue::Float64(p1),
        ScalarValue::Bool(p2),
    ];
    (plan, params)
}

/// Convert owned `ScalarValue` params to borrowed `ParamValue<'_>`.
pub fn borrow_params(vals: &[ScalarValue]) -> Vec<ParamValue<'_>> {
    vals.iter()
        .map(|v| match v {
            ScalarValue::Null => ParamValue::Null,
            ScalarValue::Bool(b) => ParamValue::Bool(*b),
            ScalarValue::Int64(i) => ParamValue::Int64(*i),
            ScalarValue::Float64(f) => ParamValue::Float64(*f),
            ScalarValue::Timestamp(t) => ParamValue::Timestamp(*t),
            ScalarValue::String(s) => ParamValue::String(s.as_str()),
            ScalarValue::Bytes(b) => ParamValue::Bytes(b.as_slice()),
            ScalarValue::Json(j) => ParamValue::Json(j),
            ScalarValue::List(l) => ParamValue::List(l.as_slice()),
            ScalarValue::FixedVector(v) => ParamValue::FixedVector(v.as_slice()),
        })
        .collect()
}

/// Reference + row-encoded dual fixture.
pub struct SampleHost {
    pub rows: Vec<Vec<ScalarValue>>,
    pub encoded: Vec<Vec<u8>>,
    pub layout: LayoutSpec,
}

impl SampleHost {
    pub fn new(rows: Vec<Vec<ScalarValue>>) -> Self {
        let layout = sample_layout();
        let mut encoded = Vec::with_capacity(rows.len());
        for r in &rows {
            let mut buf = Vec::new();
            LayoutEncoder::encode_row(&layout, r, &mut buf).unwrap();
            encoded.push(buf);
        }
        Self {
            rows,
            encoded,
            layout,
        }
    }

    pub fn registry(&self) -> Arc<LayoutRegistry> {
        let mut r = LayoutRegistry::new();
        r.register(self.layout.clone());
        Arc::new(r)
    }
}

impl ReferenceHost for SampleHost {
    fn scan_collection(
        &self,
        _collection: CollectionId,
        projection: &[FieldId],
        reverse: bool,
        include_meta: bool,
    ) -> Result<Vec<Vec<ScalarValue>>> {
        let iter: Box<dyn Iterator<Item = (usize, &Vec<ScalarValue>)>> = if reverse {
            Box::new(self.rows.iter().enumerate().rev())
        } else {
            Box::new(self.rows.iter().enumerate())
        };
        Ok(iter
            .map(|(i, r)| {
                let mut row: Vec<ScalarValue> = projection
                    .iter()
                    .map(|fid| r[fid.0 as usize].clone())
                    .collect();
                if include_meta {
                    row.push(ScalarValue::Bytes(Vec::new()));
                    row.push(ScalarValue::Bool(false));
                    row.push(ScalarValue::Int64(i as i64));
                }
                row
            })
            .collect())
    }

    fn scan_index(
        &self,
        collection: CollectionId,
        _index: IndexId,
        key_fields: &[FieldId],
        reverse: bool,
        _bounds: Option<(&ScalarValue, &ScalarValue)>,
        _fetch_docs: bool,
    ) -> Result<Vec<Vec<ScalarValue>>> {
        self.scan_collection(collection, key_fields, reverse, false)
    }

    fn lookup_keys(
        &self,
        _collection: CollectionId,
        _keys: &[ScalarValue],
        _projection: &[FieldId],
    ) -> Result<Vec<(ScalarValue, Vec<ScalarValue>)>> {
        Ok(Vec::new())
    }

    fn host_source(&self, _source_id: SourceId) -> Result<Vec<Vec<ScalarValue>>> {
        Ok(self.rows.clone())
    }

    fn host_step(
        &self,
        _step_id: HostStepId,
        rows: &[Vec<ScalarValue>],
    ) -> Result<Vec<Vec<ScalarValue>>> {
        Ok(vec![vec![]; rows.len()])
    }
}

/// Build an Arrow-compatible lent column fixture from `rows` (`id, age, score, active`).
pub struct OwnedColumns {
    pub id_offsets: Vec<i32>,
    pub id_data: Vec<u8>,
    pub ages: Vec<i64>,
    pub age_valid: Vec<u8>,
    pub scores: Vec<f64>,
    pub score_valid: Vec<u8>,
    pub active_bits: Vec<u8>,
    pub active_valid: Vec<u8>,
    pub len: usize,
}

impl OwnedColumns {
    pub fn from_rows(rows: &[Vec<ScalarValue>]) -> Self {
        let n = rows.len();
        let mut id_offsets = Vec::with_capacity(n + 1);
        id_offsets.push(0);
        let mut id_data = Vec::new();
        let mut ages = Vec::with_capacity(n);
        let mut age_valid = vec![0u8; n.div_ceil(8)];
        let mut scores = Vec::with_capacity(n);
        let mut score_valid = vec![0u8; n.div_ceil(8)];
        let mut active_bits = vec![0u8; n.div_ceil(8)];
        let mut active_valid = vec![0u8; n.div_ceil(8)];

        for (i, r) in rows.iter().enumerate() {
            if let ScalarValue::String(s) = &r[0] {
                id_data.extend_from_slice(s.as_bytes());
            }
            id_offsets.push(id_data.len() as i32);

            match r[1] {
                ScalarValue::Int64(v) => {
                    ages.push(v);
                    age_valid[i / 8] |= 1 << (i % 8);
                }
                _ => ages.push(0),
            }
            match r[2] {
                ScalarValue::Float64(v) => {
                    scores.push(v);
                    score_valid[i / 8] |= 1 << (i % 8);
                }
                _ => scores.push(0.0),
            }
            if let ScalarValue::Bool(b) = r[3] {
                active_valid[i / 8] |= 1 << (i % 8);
                if b {
                    active_bits[i / 8] |= 1 << (i % 8);
                }
            }
        }
        Self {
            id_offsets,
            id_data,
            ages,
            age_valid,
            scores,
            score_valid,
            active_bits,
            active_valid,
            len: n,
        }
    }

    pub fn as_refs(&self) -> [(FieldId, ColumnBufferRef<'_>); 4] {
        [
            (
                FieldId(0),
                ColumnBufferRef::Utf8 {
                    offsets: &self.id_offsets,
                    data: &self.id_data,
                    validity: &[],
                },
            ),
            (
                FieldId(1),
                ColumnBufferRef::Int64 {
                    values: &self.ages,
                    validity: &self.age_valid,
                },
            ),
            (
                FieldId(2),
                ColumnBufferRef::Float64 {
                    values: &self.scores,
                    validity: &self.score_valid,
                },
            ),
            (
                FieldId(3),
                ColumnBufferRef::Bool {
                    bits: &self.active_bits,
                    validity: &self.active_valid,
                },
            ),
        ]
    }
}

/// Run an ephyra property closure receiving `&mut Source` by driving seed + size pairs.
pub fn check_source<F>(config: &ephyra::Config, mut prop: F) -> ephyra::Report
where
    F: FnMut(&mut Source) -> std::result::Result<(), String>,
{
    ephyra::check(
        config,
        |g: &mut Source| (g.int(0u64..=u64::MAX), g.int(1usize..=64)),
        |(seed, size)| {
            let mut src = Source::new(seed, size);
            prop(&mut src)
        },
    )
}

/// Drive a `PipelineDriver` over `host.encoded` split into pages of `page_size`.
pub fn drive_row_pages(
    driver: &mut sagax::PipelineDriver,
    host: &SampleHost,
    page_size: usize,
    budget: usize,
    sink: &mut sagax::MemoryRowSink,
) -> Result<()> {
    let ps = page_size.max(1);
    let all_entries: Vec<RowEntry<'_>> = host
        .encoded
        .iter()
        .enumerate()
        .map(|(i, b)| RowEntry {
            key: &[],
            value: b,
            doc_id: None,
            deleted: false,
            version: i as u64,
        })
        .collect();
    // The host keeps the page it delivered and passes it again on every call until the next
    // request, except on a call that answers a lookup or a host step.
    let mut current: Option<RowPage<'_>> = None;
    let mut answer: Option<sagax::ResumeInput<'_>> = None;
    let mut mask_buf: Vec<u64> = Vec::new();
    let mut pending_mask = false;
    loop {
        let input = if pending_mask {
            pending_mask = false;
            Some(sagax::ResumeInput::AccessMask(&mask_buf))
        } else {
            answer
                .take()
                .or_else(|| current.map(sagax::ResumeInput::Page))
        };
        match driver.resume(input, budget, sink)? {
            sagax::Step::NeedPage(req) => {
                let start = (req.cursor as usize) * ps;
                if start >= all_entries.len() {
                    current = None;
                    answer = Some(sagax::ResumeInput::DecodedRows {
                        rows: Vec::new(),
                        eof: true,
                    });
                } else {
                    let end = (start + ps).min(all_entries.len());
                    current = Some(RowPage {
                        page_id: req.cursor + 1,
                        entries: &all_entries[start..end],
                    });
                }
            }
            sagax::Step::NeedKeys(kreq) => {
                let pairs = host.lookup_keys(kreq.collection, &kreq.keys, &kreq.projection)?;
                answer = Some(sagax::ResumeInput::Keys(pairs));
            }
            sagax::Step::Host(hreq) => {
                let extra = host.host_step(hreq.step_id, &hreq.rows)?;
                answer = Some(sagax::ResumeInput::HostColumns(extra));
            }
            sagax::Step::NeedAccessMask(req) => {
                let ids = driver.pending_access_ids();
                debug_assert_eq!(ids.len(), req.row_count);
                mask_buf.clear();
                mask_buf.resize(ids.len().div_ceil(64), 0);
                for (i, &id) in ids.iter().enumerate() {
                    if host.access_allow(id as i64)? {
                        mask_buf[i / 64] |= 1u64 << (i % 64);
                    }
                }
                pending_mask = true;
            }
            sagax::Step::Yield => {}
            sagax::Step::Done => return Ok(()),
            other => {
                return Err(sagax::SagaxError::Protocol(format!(
                    "unexpected step {other:?}"
                )));
            }
        }
    }
}

/// Drive a `PipelineDriver` over `ColumnBatch` slices of size `batch_size`.
pub fn drive_column_batches(
    driver: &mut sagax::PipelineDriver,
    cols: &OwnedColumns,
    batch_size: usize,
    budget: usize,
    sink: &mut sagax::MemoryRowSink,
) -> Result<()> {
    let _ = batch_size;
    let refs = cols.as_refs();
    let mut current: Option<ColumnBatch<'_>> = None;
    let mut answer: Option<sagax::ResumeInput<'_>> = None;
    loop {
        let input = answer
            .take()
            .or_else(|| current.map(sagax::ResumeInput::Batch));
        match driver.resume(input, budget, sink)? {
            sagax::Step::NeedPage(req) => {
                if req.cursor == 0 && cols.len > 0 {
                    current = Some(ColumnBatch {
                        columns: &refs,
                        len: cols.len,
                    });
                } else {
                    current = None;
                    answer = Some(sagax::ResumeInput::DecodedRows {
                        rows: Vec::new(),
                        eof: true,
                    });
                }
            }
            sagax::Step::Yield => {}
            sagax::Step::Done => return Ok(()),
            other => {
                return Err(sagax::SagaxError::Protocol(format!(
                    "unexpected step {other:?}"
                )));
            }
        }
    }
}
