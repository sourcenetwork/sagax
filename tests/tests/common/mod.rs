//! Shared fixtures, canonical golden-digest helpers, and 3-way / 2-input parity runners.
#![allow(dead_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use sagax::{
    CacheConfig, CollectionId, CollectionSchema, DataType, Digest32, Engine, FieldEncoding,
    FieldId, FieldSchema, HostStepId, IndexId, IndexSchema, LayoutEncoder, LayoutEncoding,
    LayoutField, LayoutId, LayoutRegistry, LayoutSpec, MemoryCatalog, MemoryRowSink, ParamValue,
    PlanSpec, QueryRun, ReferenceEvaluator, ReferenceHost, ResumeInput, RowEntry, RowPage,
    ScalarValue, SimdTier, SourceId, StandardDialect, Step, TaggedPartHeader,
};
use sagax_data::{ColumnBatch, ColumnBufferRef};

/// Encode a [`PlanSpec`] into canonical plan bytes.
pub fn encode_spec(spec: &PlanSpec) -> Vec<u8> {
    let mut out = Vec::new();
    sagax::encode_plan(spec, &mut out).expect("encode_plan");
    out
}

/// Deterministic canonical hash of query result rows for golden-digest assertions.
pub fn digest_rows(rows: &[Vec<ScalarValue>]) -> Digest32 {
    let mut h = blake3::Hasher::new();
    h.update(&(rows.len() as u64).to_le_bytes());
    for row in rows {
        h.update(&(row.len() as u64).to_le_bytes());
        for cell in row {
            hash_scalar(&mut h, cell);
        }
    }
    Digest32(*h.finalize().as_bytes())
}

fn hash_scalar(h: &mut blake3::Hasher, val: &ScalarValue) {
    match val {
        ScalarValue::Null => {
            h.update(&[0]);
        }
        ScalarValue::Bool(b) => {
            h.update(&[1, u8::from(*b)]);
        }
        ScalarValue::Int64(v) => {
            h.update(&[2]);
            h.update(&v.to_le_bytes());
        }
        ScalarValue::Float64(f) => {
            h.update(&[3]);
            h.update(&sagax_core::types::canon_f64_bits(*f).to_le_bytes());
        }
        ScalarValue::Timestamp(t) => {
            h.update(&[4]);
            h.update(&t.to_le_bytes());
        }
        ScalarValue::String(s) => {
            h.update(&[5]);
            h.update(&(s.len() as u32).to_le_bytes());
            h.update(s.as_bytes());
        }
        ScalarValue::Bytes(b) => {
            h.update(&[6]);
            h.update(&(b.len() as u32).to_le_bytes());
            h.update(b);
        }
        ScalarValue::Json(j) => {
            let txt = format!("{j:?}");
            h.update(&[7]);
            h.update(&(txt.len() as u32).to_le_bytes());
            h.update(txt.as_bytes());
        }
        ScalarValue::List(items) => {
            h.update(&[8]);
            h.update(&(items.len() as u64).to_le_bytes());
            for it in items {
                hash_scalar(h, it);
            }
        }
        ScalarValue::FixedVector(vec) => {
            h.update(&[9]);
            h.update(&(vec.len() as u64).to_le_bytes());
            for f in vec {
                h.update(&f.to_le_bytes());
            }
        }
    }
}

/// Multi-collection in-memory fixture supporting Scans, IndexScans, Lookups, HostSources, HostSteps.
#[derive(Default)]
pub struct FixtureHost {
    pub collections: BTreeMap<CollectionId, Vec<Vec<ScalarValue>>>,
    pub col_schemas: BTreeMap<CollectionId, Vec<FieldId>>,
    pub index_rows: BTreeMap<IndexId, Vec<Vec<ScalarValue>>>,
    pub host_sources: BTreeMap<SourceId, Vec<Vec<ScalarValue>>>,
    pub kept_rows: Vec<Vec<ScalarValue>>,
}

impl ReferenceHost for FixtureHost {
    fn scan_collection(
        &self,
        collection: CollectionId,
        projection: &[FieldId],
        reverse: bool,
        include_meta: bool,
    ) -> sagax::Result<Vec<Vec<ScalarValue>>> {
        let all = self
            .collections
            .get(&collection)
            .cloned()
            .unwrap_or_default();
        let all_ids = self
            .col_schemas
            .get(&collection)
            .cloned()
            .unwrap_or_default();
        let mut out = Vec::with_capacity(all.len());
        let iter: Box<dyn Iterator<Item = (usize, &Vec<ScalarValue>)>> = if reverse {
            Box::new(all.iter().enumerate().rev())
        } else {
            Box::new(all.iter().enumerate())
        };
        for (idx, row) in iter {
            let mut proj_row =
                Vec::with_capacity(projection.len() + if include_meta { 3 } else { 0 });
            for fid in projection {
                if let Some(pos) = all_ids.iter().position(|id| id == fid) {
                    proj_row.push(row[pos].clone());
                } else {
                    proj_row.push(ScalarValue::Null);
                }
            }
            if include_meta {
                proj_row.push(ScalarValue::Bytes(format!("doc_{idx}").into_bytes()));
                proj_row.push(ScalarValue::Bool(false));
                proj_row.push(ScalarValue::Int64(1));
            }
            out.push(proj_row);
        }
        Ok(out)
    }

    fn scan_index(
        &self,
        collection: CollectionId,
        index: IndexId,
        _key_fields: &[FieldId],
        reverse: bool,
        _bounds: Option<(&ScalarValue, &ScalarValue)>,
        _fetch_docs: bool,
    ) -> sagax::Result<Vec<Vec<ScalarValue>>> {
        let mut rows = self.index_rows.get(&index).cloned().unwrap_or_else(|| {
            self.collections
                .get(&collection)
                .cloned()
                .unwrap_or_default()
        });
        if reverse {
            rows.reverse();
        }
        Ok(rows)
    }

    fn lookup_keys(
        &self,
        collection: CollectionId,
        keys: &[ScalarValue],
        projection: &[FieldId],
    ) -> sagax::Result<Vec<(ScalarValue, Vec<ScalarValue>)>> {
        let all = self
            .collections
            .get(&collection)
            .cloned()
            .unwrap_or_default();
        let all_ids = self
            .col_schemas
            .get(&collection)
            .cloned()
            .unwrap_or_default();
        let mut out = Vec::new();
        for k in keys {
            if let Some(row) = all.iter().find(|r| r.first() == Some(k)) {
                let proj_row = projection
                    .iter()
                    .map(|fid| {
                        all_ids
                            .iter()
                            .position(|id| id == fid)
                            .map_or(ScalarValue::Null, |p| row[p].clone())
                    })
                    .collect();
                out.push((k.clone(), proj_row));
            }
        }
        Ok(out)
    }

    fn host_source(&self, source_id: SourceId) -> sagax::Result<Vec<Vec<ScalarValue>>> {
        Ok(self
            .host_sources
            .get(&source_id)
            .cloned()
            .unwrap_or_default())
    }

    fn host_step(
        &self,
        _step_id: HostStepId,
        rows: &[Vec<ScalarValue>],
    ) -> sagax::Result<Vec<Vec<ScalarValue>>> {
        Ok(rows
            .iter()
            .map(|r| {
                let allow = r
                    .first()
                    .is_none_or(|v| !matches!(v, ScalarValue::Int64(x) if *x < 0));
                vec![ScalarValue::Bool(allow)]
            })
            .collect())
    }
}

/// Standard test dataset matching DefraDB collections (`Users` col 1, `Posts` col 2, `FixedRecs` col 3).
pub struct TestFixture {
    pub catalog: Arc<MemoryCatalog>,
    pub layouts: Arc<LayoutRegistry>,
    pub dialect: Arc<StandardDialect>,
    pub users_rows: Vec<Vec<ScalarValue>>,
    pub posts_rows: Vec<Vec<ScalarValue>>,
    pub dfv_user_blobs: Vec<Vec<u8>>,
    pub fixed_blobs: Vec<Vec<u8>>,
}

impl TestFixture {
    pub fn build(n_users: usize) -> Self {
        let mut catalog = MemoryCatalog::new(1);
        catalog.insert_collection(CollectionSchema {
            id: CollectionId(1),
            name: "Users".to_owned(),
            fields: vec![
                FieldSchema {
                    id: FieldId(1),
                    name: "id".to_owned(),
                    data_type: DataType::Int64,
                    nullable: false,
                },
                FieldSchema {
                    id: FieldId(2),
                    name: "age".to_owned(),
                    data_type: DataType::Int64,
                    nullable: true,
                },
                FieldSchema {
                    id: FieldId(3),
                    name: "score".to_owned(),
                    data_type: DataType::Float64,
                    nullable: true,
                },
                FieldSchema {
                    id: FieldId(4),
                    name: "active".to_owned(),
                    data_type: DataType::Bool,
                    nullable: false,
                },
                FieldSchema {
                    id: FieldId(5),
                    name: "region".to_owned(),
                    data_type: DataType::String,
                    nullable: true,
                },
                FieldSchema {
                    id: FieldId(6),
                    name: "tags".to_owned(),
                    data_type: DataType::List(Box::new(DataType::String)),
                    nullable: false,
                },
            ],
        });
        catalog.insert_index(IndexSchema {
            id: IndexId(1),
            collection: CollectionId(1),
            name: "idx_age".to_owned(),
            key_fields: vec![FieldId(2), FieldId(1)],
            unique: false,
        });
        catalog.insert_collection(CollectionSchema {
            id: CollectionId(2),
            name: "Posts".to_owned(),
            fields: vec![
                FieldSchema {
                    id: FieldId(10),
                    name: "pid".to_owned(),
                    data_type: DataType::Int64,
                    nullable: false,
                },
                FieldSchema {
                    id: FieldId(11),
                    name: "author_id".to_owned(),
                    data_type: DataType::Int64,
                    nullable: false,
                },
                FieldSchema {
                    id: FieldId(12),
                    name: "views".to_owned(),
                    data_type: DataType::Int64,
                    nullable: false,
                },
                FieldSchema {
                    id: FieldId(13),
                    name: "title".to_owned(),
                    data_type: DataType::String,
                    nullable: false,
                },
            ],
        });
        catalog.insert_collection(CollectionSchema {
            id: CollectionId(3),
            name: "FixedRecs".to_owned(),
            fields: vec![
                FieldSchema {
                    id: FieldId(20),
                    name: "a".to_owned(),
                    data_type: DataType::Int64,
                    nullable: false,
                },
                FieldSchema {
                    id: FieldId(21),
                    name: "b".to_owned(),
                    data_type: DataType::Int64,
                    nullable: false,
                },
            ],
        });

        let dfv_spec = LayoutSpec {
            id: LayoutId::CollectionValue(CollectionId(1)),
            encoding: LayoutEncoding::TaggedPartList(TaggedPartHeader {
                magic: b"DFV\x01".to_vec(),
                has_priority: false,
                has_name: false,
            }),
            fields: vec![
                LayoutField {
                    field_id: FieldId(1),
                    wire_tag: 1,
                    data_type: DataType::Int64,
                    encoding: FieldEncoding::FixedI64Le,
                },
                LayoutField {
                    field_id: FieldId(2),
                    wire_tag: 2,
                    data_type: DataType::Int64,
                    encoding: FieldEncoding::FixedI64Le,
                },
                LayoutField {
                    field_id: FieldId(3),
                    wire_tag: 3,
                    data_type: DataType::Float64,
                    encoding: FieldEncoding::FixedF64Le,
                },
                LayoutField {
                    field_id: FieldId(4),
                    wire_tag: 4,
                    data_type: DataType::Bool,
                    encoding: FieldEncoding::BoolByte,
                },
                LayoutField {
                    field_id: FieldId(5),
                    wire_tag: 5,
                    data_type: DataType::String,
                    encoding: FieldEncoding::LengthPrefixedString,
                },
                LayoutField {
                    field_id: FieldId(6),
                    wire_tag: 6,
                    data_type: DataType::List(Box::new(DataType::String)),
                    encoding: FieldEncoding::List,
                },
            ],
        };
        let fixed_spec = LayoutSpec {
            id: LayoutId::CollectionValue(CollectionId(3)),
            encoding: LayoutEncoding::FixedTuple,
            fields: vec![
                LayoutField {
                    field_id: FieldId(20),
                    wire_tag: 0,
                    data_type: DataType::Int64,
                    encoding: FieldEncoding::FixedI64Le,
                },
                LayoutField {
                    field_id: FieldId(21),
                    wire_tag: 1,
                    data_type: DataType::Int64,
                    encoding: FieldEncoding::FixedI64Le,
                },
            ],
        };

        let mut layouts = LayoutRegistry::new();
        layouts.register(dfv_spec.clone());
        layouts.register(fixed_spec.clone());

        let mut users_rows = Vec::with_capacity(n_users);
        let mut posts_rows = Vec::new();
        let mut dfv_user_blobs = Vec::with_capacity(n_users);
        let mut fixed_blobs = Vec::with_capacity(n_users);
        let regions = ["US", "EU", "APAC_Long_Name_For_Heap_Arena"];

        for i in 0..n_users {
            let id = (i + 1) as i64;
            let age = if i % 11 == 0 {
                ScalarValue::Null
            } else {
                ScalarValue::Int64(18 + (i % 50) as i64)
            };
            let score = if i % 13 == 0 {
                ScalarValue::Float64(-0.0)
            } else {
                ScalarValue::Float64((i as f64) * 1.25)
            };
            let active = ScalarValue::Bool(i % 2 == 0);
            let region = ScalarValue::String(regions[i % regions.len()].to_owned());
            let tags = ScalarValue::List(vec![
                ScalarValue::String(format!("t{}", i % 3)),
                ScalarValue::String("all".to_owned()),
            ]);
            let urow = vec![ScalarValue::Int64(id), age, score, active, region, tags];
            let mut dfv_buf = Vec::new();
            LayoutEncoder::encode_row(&dfv_spec, &urow, &mut dfv_buf).expect("encode dfv");
            dfv_user_blobs.push(dfv_buf);
            users_rows.push(urow);

            let frow = vec![ScalarValue::Int64(id), ScalarValue::Int64(id * 10)];
            let mut fixed_buf = Vec::new();
            LayoutEncoder::encode_row(&fixed_spec, &frow, &mut fixed_buf).expect("encode fixed");
            fixed_blobs.push(fixed_buf);

            posts_rows.push(vec![
                ScalarValue::Int64((i * 2 + 1) as i64),
                ScalarValue::Int64(id),
                ScalarValue::Int64((i * 7) as i64),
                ScalarValue::String(format!("post about item {i}")),
            ]);
            if i % 3 == 0 {
                posts_rows.push(vec![
                    ScalarValue::Int64((i * 2 + 2) as i64),
                    ScalarValue::Int64(id),
                    ScalarValue::Int64((i * 11) as i64),
                    ScalarValue::String(format!("follow up {i}")),
                ]);
            }
        }

        Self {
            catalog: Arc::new(catalog),
            layouts: Arc::new(layouts),
            dialect: Arc::new(StandardDialect::new()),
            users_rows,
            posts_rows,
            dfv_user_blobs,
            fixed_blobs,
        }
    }

    pub fn host(&self) -> FixtureHost {
        let mut h = FixtureHost::default();
        h.col_schemas.insert(
            CollectionId(1),
            vec![
                FieldId(1),
                FieldId(2),
                FieldId(3),
                FieldId(4),
                FieldId(5),
                FieldId(6),
            ],
        );
        h.collections
            .insert(CollectionId(1), self.users_rows.clone());
        h.col_schemas.insert(
            CollectionId(2),
            vec![FieldId(10), FieldId(11), FieldId(12), FieldId(13)],
        );
        h.collections
            .insert(CollectionId(2), self.posts_rows.clone());
        h.col_schemas
            .insert(CollectionId(3), vec![FieldId(20), FieldId(21)]);
        let fixed_rows = self
            .users_rows
            .iter()
            .enumerate()
            .map(|(i, _)| {
                vec![
                    ScalarValue::Int64((i + 1) as i64),
                    ScalarValue::Int64(((i + 1) * 10) as i64),
                ]
            })
            .collect();
        h.collections.insert(CollectionId(3), fixed_rows);
        h
    }

    pub fn run_engine(
        &self,
        spec: &PlanSpec,
        params: &[ParamValue<'_>],
        force_native: bool,
    ) -> Vec<Vec<ScalarValue>> {
        let mut cache = CacheConfig::memory().max_memory(8 * 1024 * 1024);
        if !force_native {
            cache = cache.load_mode(sagax::LoadMode::InterpreterOnly);
        }
        let eng = Engine::builder()
            .catalog(Arc::clone(&self.catalog) as Arc<dyn sagax::Catalog>)
            .dialect(Arc::clone(&self.dialect) as Arc<dyn sagax::Dialect>)
            .layouts(Arc::clone(&self.layouts))
            .cache(cache.build().unwrap())
            .max_simd(SimdTier::Avx512)
            .compile_policy(sagax::CompilePolicy::FirstRun)
            .force_jit_multi_filter(force_native)
            .build()
            .unwrap();
        let mut ws = eng.workspace();
        let bytes = encode_spec(spec);
        let _ = eng.prepare(&mut ws, &bytes).unwrap();
        while eng.run_job() {}
        if force_native {
            let _ = drive_engine(&eng, &mut ws, &bytes, params, self, 64);
            while eng.run_job() {}
        }
        drive_engine(&eng, &mut ws, &bytes, params, self, 64)
    }
}

enum PendingStep {
    None,
    Decoded(Vec<Vec<ScalarValue>>, bool),
    Keys(Vec<(ScalarValue, Vec<ScalarValue>)>),
    HostCols(Vec<Vec<ScalarValue>>),
    AccessMask(Vec<u64>),
}

/// Drive an `Engine` with `TestFixture` data (using DFV\x01 blobs for Collection(1)).
pub fn drive_engine(
    eng: &Engine,
    ws: &mut sagax::Workspace,
    plan_bytes: &[u8],
    params: &[ParamValue<'_>],
    fx: &TestFixture,
    page_size: usize,
) -> Vec<Vec<ScalarValue>> {
    let prep = eng.prepare(ws, plan_bytes).unwrap();
    let run = prep.start_in_workspace(ws, params).unwrap();
    drive_run(run, ws, fx, page_size)
}

/// Drive a started `QueryRun` to its end with `TestFixture` data and return its rows.
pub fn drive_run(
    mut run: QueryRun<'_>,
    ws: &mut sagax::Workspace,
    fx: &TestFixture,
    page_size: usize,
) -> Vec<Vec<ScalarValue>> {
    let mut sink = MemoryRowSink::default();
    let host = fx.host();
    let mut pending = PendingStep::None;
    let mut scratch_entries: Vec<RowEntry<'_>> = Vec::new();
    // The page the host holds: passed again on every call until the next request.
    let mut current_page: Option<u64> = None;
    loop {
        let step = match std::mem::replace(&mut pending, PendingStep::None) {
            PendingStep::None => run
                .resume(
                    current_page.map(|page_id| {
                        ResumeInput::Page(RowPage {
                            page_id,
                            entries: &scratch_entries,
                        })
                    }),
                    256,
                    &mut sink,
                )
                .unwrap(),
            PendingStep::Decoded(rows, eof) => run
                .resume(Some(ResumeInput::DecodedRows { rows, eof }), 256, &mut sink)
                .unwrap(),
            PendingStep::Keys(pairs) => run
                .resume(Some(ResumeInput::Keys(pairs)), 256, &mut sink)
                .unwrap(),
            PendingStep::HostCols(cols) => run
                .resume(Some(ResumeInput::HostColumns(cols)), 256, &mut sink)
                .unwrap(),
            PendingStep::AccessMask(mask) => run
                .resume(Some(ResumeInput::AccessMask(&mask)), 256, &mut sink)
                .unwrap(),
        };
        match step {
            Step::NeedPage(req) => {
                current_page = None;
                let start = (req.cursor as usize) * page_size;
                match req.collection {
                    Some(CollectionId(1)) if !req.range.reverse && req.index.is_none() => {
                        if start >= fx.dfv_user_blobs.len() {
                            pending = PendingStep::Decoded(Vec::new(), true);
                        } else {
                            let end = (start + page_size).min(fx.dfv_user_blobs.len());
                            scratch_entries.clear();
                            scratch_entries.extend(
                                fx.dfv_user_blobs[start..end]
                                    .iter()
                                    .enumerate()
                                    .map(|(off, b)| RowEntry {
                                        key: b"k",
                                        value: b.as_slice(),
                                        doc_id: Some(b"d"),
                                        deleted: false,
                                        version: (start + off + 1) as u64,
                                    }),
                            );
                            current_page = Some(req.cursor + 1);
                        }
                    }
                    Some(cid) => {
                        let rows = host
                            .scan_collection(cid, &req.projection, req.range.reverse, false)
                            .unwrap();
                        if start >= rows.len() {
                            pending = PendingStep::Decoded(Vec::new(), true);
                        } else {
                            let end = (start + page_size).min(rows.len());
                            pending =
                                PendingStep::Decoded(rows[start..end].to_vec(), end == rows.len());
                        }
                    }
                    None => {
                        let rows = if let Some(sid) = req.source_id {
                            host.host_source(sid).unwrap()
                        } else {
                            host.kept_rows.clone()
                        };
                        if start >= rows.len() {
                            pending = PendingStep::Decoded(Vec::new(), true);
                        } else {
                            let end = (start + page_size).min(rows.len());
                            pending =
                                PendingStep::Decoded(rows[start..end].to_vec(), end == rows.len());
                        }
                    }
                }
            }
            Step::NeedKeys(kreq) => {
                let pairs = host
                    .lookup_keys(kreq.collection, &kreq.keys, &kreq.projection)
                    .unwrap();
                pending = PendingStep::Keys(pairs);
            }
            Step::Host(hreq) => {
                let extra = host.host_step(hreq.step_id, &hreq.rows).unwrap();
                pending = PendingStep::HostCols(extra);
            }
            Step::NeedAccessMask(areq) => {
                let ids = run.pending_access_ids();
                let mut mask = vec![0u64; areq.row_count.div_ceil(64)];
                for (i, &id) in ids.iter().enumerate() {
                    if host.access_allow(id as i64).unwrap() {
                        mask[i / 64] |= 1u64 << (i % 64);
                    }
                }
                pending = PendingStep::AccessMask(mask);
            }
            Step::Yield => {}
            Step::Done => {
                run.recycle_into(ws);
                return sink.rows;
            }
            other => panic!("unexpected step: {other:?}"),
        }
    }
}

/// Assert 3-way parity (`ReferenceEvaluator` == Interpreter == Native) over `spec`.
pub fn assert_three_way_parity(
    fx: &TestFixture,
    spec: &PlanSpec,
    params: &[ParamValue<'_>],
) -> Vec<Vec<ScalarValue>> {
    let ref_host = fx.host();
    let expected = ReferenceEvaluator::new(&*fx.dialect, &ref_host)
        .eval(spec, params, Some(&ref_host.kept_rows))
        .expect("reference eval");
    let interp = fx.run_engine(spec, params, false);
    let native = fx.run_engine(spec, params, true);
    assert_eq!(
        interp, expected,
        "Interpreter diverged from ReferenceEvaluator"
    );
    assert_eq!(
        native, expected,
        "Native JIT diverged from ReferenceEvaluator"
    );
    expected
}

/// Helper running a single `ColumnBatch` against `Engine` cleanly for 2-input parity checks.
pub fn drive_col_batch_simple(
    eng: &Engine,
    ws: &mut sagax::Workspace,
    spec: &PlanSpec,
    cols: &[(FieldId, ColumnBufferRef<'_>)],
    len: usize,
    params: &[ParamValue<'_>],
) -> Vec<Vec<ScalarValue>> {
    let bytes = encode_spec(spec);
    let prep = eng.prepare(ws, &bytes).unwrap();
    let mut run = prep.start_in_workspace(ws, params).unwrap();
    let mut sink = MemoryRowSink::default();
    let mut sent = false;
    let mut current: Option<ColumnBatch<'_>> = None;
    let mut answer: Option<ResumeInput<'_>> = None;
    loop {
        let step = run
            .resume(
                answer.take().or_else(|| current.map(ResumeInput::Batch)),
                256,
                &mut sink,
            )
            .unwrap();
        match step {
            Step::NeedPage(_) => {
                if !sent && len > 0 {
                    sent = true;
                    current = Some(ColumnBatch { columns: cols, len });
                } else {
                    current = None;
                    answer = Some(ResumeInput::DecodedRows {
                        rows: Vec::new(),
                        eof: true,
                    });
                }
            }
            Step::Yield => {}
            Step::Done => {
                run.recycle_into(ws);
                return sink.rows;
            }
            other => panic!("unexpected step: {other:?}"),
        }
    }
}
