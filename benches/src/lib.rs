//! Shared statistical harness, zero-alloc output sink, and real-life document/analytical
//! datasets for `sagax-benches`.

pub mod gate;
pub mod row_shapes;

use core::hint::black_box;
use std::sync::Arc;
use std::time::{Duration, Instant};

use sagax::{
    BinaryOp, CollectionId, CollectionSchema, ColumnBufferRef, DataType, Expr, FieldEncoding,
    FieldId, FieldSchema, LayoutEncoder, LayoutEncoding, LayoutField, LayoutId, LayoutRegistry,
    LayoutSpec, MemoryCatalog, ParamValue, PipelineDriver, PlanBuilder, Result, RowEntry, RowPage,
    RowSink, ScalarValue, SinkStatus, Step, TaggedPartHeader,
};

/// Measured latency quantiles and throughput reported by [`run_bench`].
#[derive(Clone, Debug)]
pub struct BenchResult {
    /// Human-readable benchmark name.
    pub name: &'static str,
    /// Minimum iteration duration in nanoseconds.
    pub min_ns: f64,
    /// Median (p50) iteration duration in nanoseconds.
    pub p50_ns: f64,
    /// 95th percentile iteration duration in nanoseconds.
    pub p95_ns: f64,
    /// 99th percentile iteration duration in nanoseconds.
    pub p99_ns: f64,
    /// Throughput in items per second at p50 (`0.0` if `items_per_iter == 0`).
    pub items_per_sec: f64,
}

/// Run `warmup_iters` warmup passes followed by `samples` measured passes, batching
/// `inner_reps` calls per sample to minimize clock quantization noise.
///
/// Under the [`gate`] one pass of at most `inner_reps` calls is counted instead, no time is taken,
/// and the result holds zeros.
pub fn run_bench<F>(
    name: &'static str,
    items_per_iter: u64,
    warmup_iters: usize,
    samples: usize,
    inner_reps: usize,
    mut f: F,
) -> BenchResult
where
    F: FnMut() -> u64,
{
    let reps = inner_reps.max(1);
    if gate::active() {
        if let Some(case) = gate::claim(name) {
            for _ in 0..warmup_iters {
                black_box(f());
            }
            case.measure(reps as u64, |n| {
                for _ in 0..n {
                    black_box(f());
                }
            });
        }
        return BenchResult {
            name,
            min_ns: 0.0,
            p50_ns: 0.0,
            p95_ns: 0.0,
            p99_ns: 0.0,
            items_per_sec: 0.0,
        };
    }
    for _ in 0..warmup_iters {
        black_box(f());
    }

    let mut timings = Vec::with_capacity(samples.max(1));
    let mut acc = 0u64;
    for _ in 0..samples.max(1) {
        let start = Instant::now();
        for _ in 0..reps {
            acc = acc.wrapping_add(black_box(f()));
        }
        let elapsed = start.elapsed();
        timings.push(elapsed.as_secs_f64() * 1e9 / (reps as f64));
    }
    black_box(acc);

    timings.sort_by(f64::total_cmp);
    let len = timings.len();
    let min_ns = timings[0];
    let p50_ns = timings[len / 2];
    let p95_ns = timings[((len * 95) / 100).min(len - 1)];
    let p99_ns = timings[((len * 99) / 100).min(len - 1)];
    let items_per_sec = if items_per_iter > 0 && p50_ns > 0.0 {
        (items_per_iter as f64) * 1e9 / p50_ns
    } else {
        0.0
    };

    let res = BenchResult {
        name,
        min_ns,
        p50_ns,
        p95_ns,
        p99_ns,
        items_per_sec,
    };
    print_result(&res);
    res
}

fn format_dur(ns: f64) -> String {
    if ns < 1_000.0 {
        format!("{ns:7.1} ns")
    } else if ns < 1_000_000.0 {
        format!("{:7.2} us", ns / 1e3)
    } else if ns < 1_000_000_000.0 {
        format!("{:7.2} ms", ns / 1e6)
    } else {
        format!("{:7.3} s ", ns / 1e9)
    }
}

fn format_rate(rate: f64) -> String {
    if rate <= 0.0 {
        "-".to_owned()
    } else if rate >= 1_000_000.0 {
        format!("{:7.2} M/s", rate / 1e6)
    } else if rate >= 1_000.0 {
        format!("{:7.2} K/s", rate / 1e3)
    } else {
        format!("{rate:7.1} /s ")
    }
}

fn print_result(r: &BenchResult) {
    println!(
        "{:<48} | min {} | p50 {} | p95 {} | p99 {} | {}",
        r.name,
        format_dur(r.min_ns),
        format_dur(r.p50_ns),
        format_dur(r.p95_ns),
        format_dur(r.p99_ns),
        format_rate(r.items_per_sec),
    );
}

/// Zero-allocation [`RowSink`] counting emitted rows and mixing column tags into a checksum.
#[derive(Default)]
pub struct CountingSink {
    /// Total rows emitted to this sink.
    pub count: u64,
    /// Lightweight checksum preventing dead-code elimination.
    pub checksum: u64,
}

impl RowSink for CountingSink {
    fn emit_row(&mut self, row: &[ScalarValue]) -> Result<SinkStatus> {
        self.count += 1;
        for v in row {
            let tag = match v {
                ScalarValue::Null => 0,
                ScalarValue::Bool(b) => u64::from(*b),
                ScalarValue::Int64(i) | ScalarValue::Timestamp(i) => *i as u64,
                ScalarValue::Float64(f) => f.to_bits(),
                ScalarValue::String(s) => s.len() as u64,
                ScalarValue::Bytes(b) => b.len() as u64,
                ScalarValue::List(l) => l.len() as u64,
                ScalarValue::FixedVector(fv) => fv.len() as u64,
                ScalarValue::Json(_) => 7,
            };
            self.checksum = self.checksum.wrapping_add(tag);
        }
        Ok(SinkStatus::Ok)
    }
}

/// Simple SplitMix64 PRNG for deterministic real-life data generation.
pub struct FastRng(u64);

impl FastRng {
    /// Seed deterministic generator.
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// Next `u64` word.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform value in `0..bound`.
    #[inline]
    pub fn bound(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound.max(1)
    }
}

/// Real-life `DFV\x01` user telemetry dataset with both row-store pages and lent Arrow-style
/// column buffers over identical logical records.
pub struct DfvUserDataset {
    /// Catalog describing `users` (`CollectionId(1)`).
    pub catalog: Arc<MemoryCatalog>,
    /// Layout registry describing `DFV\x01` encoding for `CollectionId(1)`.
    pub layouts: Arc<LayoutRegistry>,
    /// Layout specification.
    pub spec: LayoutSpec,
    /// Encoded row payloads (`DFV\x01`).
    pub encoded_rows: Vec<Vec<u8>>,
    /// Pre-built `RowEntry` pages of size 1,024.
    pub page_ranges: Vec<(usize, usize)>,
    /// Contiguous UTF-8 offsets for column 0 (`id`).
    pub id_offsets: Vec<i32>,
    /// Contiguous UTF-8 bytes for column 0 (`id`).
    pub id_data: Vec<u8>,
    /// Contiguous `i64` column 1 (`age` in `18..=99`).
    pub ages: Vec<i64>,
    /// Contiguous `f64` column 2 (`score` in `0.0..1000.0`).
    pub scores: Vec<f64>,
    /// Bit-packed booleans column 3 (`active`).
    pub active_bits: Vec<u8>,
    /// Contiguous `i64` column 4 (`region_id` in `0..100`).
    pub region_ids: Vec<i64>,
    /// Contiguous `i64` column 5 (`tier` in `0..10`).
    pub tiers: Vec<i64>,
    /// Contiguous UTF-8 offsets for column 6 (`country`).
    pub country_offsets: Vec<i32>,
    /// Contiguous UTF-8 bytes for column 6 (`country`).
    pub country_data: Vec<u8>,
    /// Number of rows.
    pub len: usize,
}

impl DfvUserDataset {
    /// Generate `n` deterministic user records resembling production DefraDB documents.
    pub fn generate(n: usize) -> Self {
        let mut catalog = MemoryCatalog::new(1);
        catalog.insert_collection(CollectionSchema {
            id: CollectionId(1),
            name: "users".to_owned(),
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
                    nullable: false,
                },
                FieldSchema {
                    id: FieldId(2),
                    name: "score".to_owned(),
                    data_type: DataType::Float64,
                    nullable: false,
                },
                FieldSchema {
                    id: FieldId(3),
                    name: "active".to_owned(),
                    data_type: DataType::Bool,
                    nullable: false,
                },
                FieldSchema {
                    id: FieldId(4),
                    name: "region_id".to_owned(),
                    data_type: DataType::Int64,
                    nullable: false,
                },
                FieldSchema {
                    id: FieldId(5),
                    name: "tier".to_owned(),
                    data_type: DataType::Int64,
                    nullable: false,
                },
                FieldSchema {
                    id: FieldId(6),
                    name: "country".to_owned(),
                    data_type: DataType::String,
                    nullable: false,
                },
            ],
        });

        let spec = LayoutSpec {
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
                LayoutField {
                    field_id: FieldId(4),
                    wire_tag: 5,
                    data_type: DataType::Int64,
                    encoding: FieldEncoding::VarIntSigned,
                },
                LayoutField {
                    field_id: FieldId(5),
                    wire_tag: 6,
                    data_type: DataType::Int64,
                    encoding: FieldEncoding::VarIntSigned,
                },
                LayoutField {
                    field_id: FieldId(6),
                    wire_tag: 7,
                    data_type: DataType::String,
                    encoding: FieldEncoding::LengthPrefixedString,
                },
            ],
        };
        let mut layouts = LayoutRegistry::new();
        layouts.register(spec.clone());

        let countries = ["US", "DE", "JP", "GB", "CA", "FR", "BR", "SG", "AU", "IN"];
        let mut rng = FastRng::new(0x5A6A_2026_1202);
        let mut encoded_rows = Vec::with_capacity(n);
        let mut id_offsets = Vec::with_capacity(n + 1);
        id_offsets.push(0);
        let mut id_data = Vec::with_capacity(n * 24);
        let mut ages = Vec::with_capacity(n);
        let mut scores = Vec::with_capacity(n);
        let mut active_bits = vec![0u8; n.div_ceil(8)];
        let mut region_ids = Vec::with_capacity(n);
        let mut tiers = Vec::with_capacity(n);
        let mut country_offsets = Vec::with_capacity(n + 1);
        country_offsets.push(0);
        let mut country_data = Vec::with_capacity(n * 2);

        let mut row_scratch = vec![ScalarValue::Null; 7];
        for i in 0..n {
            let doc_id = if i % 4 == 0 {
                format!("bae-usr-doc-{i:08x}-telemetry")
            } else {
                format!("u{i:07}")
            };
            let age = 18 + (rng.bound(82) as i64);
            let score = ((rng.bound(10_000) as f64) * 0.1).round();
            let active = rng.bound(100) < 60;
            let region = rng.bound(100) as i64;
            let tier = rng.bound(10) as i64;
            let country = countries[rng.bound(countries.len())];

            id_data.extend_from_slice(doc_id.as_bytes());
            id_offsets.push(id_data.len() as i32);
            ages.push(age);
            scores.push(score);
            if active {
                active_bits[i / 8] |= 1u8 << (i % 8);
            }
            region_ids.push(region);
            tiers.push(tier);
            country_data.extend_from_slice(country.as_bytes());
            country_offsets.push(country_data.len() as i32);

            row_scratch[0] = ScalarValue::String(doc_id);
            row_scratch[1] = ScalarValue::Int64(age);
            row_scratch[2] = ScalarValue::Float64(score);
            row_scratch[3] = ScalarValue::Bool(active);
            row_scratch[4] = ScalarValue::Int64(region);
            row_scratch[5] = ScalarValue::Int64(tier);
            row_scratch[6] = ScalarValue::String(country.to_owned());

            let mut buf = Vec::with_capacity(96);
            LayoutEncoder::encode_row(&spec, &row_scratch, &mut buf).expect("encode bench row");
            encoded_rows.push(buf);
        }

        let mut page_ranges = Vec::new();
        let mut start = 0;
        while start < n {
            let end = (start + 1024).min(n);
            page_ranges.push((start, end));
            start = end;
        }

        Self {
            catalog: Arc::new(catalog),
            layouts: Arc::new(layouts),
            spec,
            encoded_rows,
            page_ranges,
            id_offsets,
            id_data,
            ages,
            scores,
            active_bits,
            region_ids,
            tiers,
            country_offsets,
            country_data,
            len: n,
        }
    }

    /// Materialize borrowed Arrow-compatible column buffers covering all rows.
    pub fn column_refs(&self) -> Vec<(FieldId, ColumnBufferRef<'_>)> {
        vec![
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
                    validity: &[],
                },
            ),
            (
                FieldId(2),
                ColumnBufferRef::Float64 {
                    values: &self.scores,
                    validity: &[],
                },
            ),
            (
                FieldId(3),
                ColumnBufferRef::Bool {
                    bits: &self.active_bits,
                    validity: &[],
                },
            ),
            (
                FieldId(4),
                ColumnBufferRef::Int64 {
                    values: &self.region_ids,
                    validity: &[],
                },
            ),
            (
                FieldId(5),
                ColumnBufferRef::Int64 {
                    values: &self.tiers,
                    validity: &[],
                },
            ),
            (
                FieldId(6),
                ColumnBufferRef::Utf8 {
                    offsets: &self.country_offsets,
                    data: &self.country_data,
                    validity: &[],
                },
            ),
        ]
    }
}

/// Execute a `QueryRun` over `DFV\x01` row pages without allocation per emitted row.
pub fn drive_dfv_pages(
    run: &mut sagax::QueryRun,
    entries: &[RowEntry<'_>],
    page_size: usize,
) -> (u64, u64) {
    let mut sink = CountingSink::default();
    // The page stays with the host and is passed on every call until the next request.
    let mut current: Option<RowPage<'_>> = None;
    let mut answer: Option<sagax::ResumeInput<'_>> = None;
    loop {
        let input = answer
            .take()
            .or_else(|| current.map(sagax::ResumeInput::Page));
        match run
            .resume(input, 1_000_000, &mut sink)
            .expect("resume row run")
        {
            Step::NeedPage(req) => {
                let start = (req.cursor as usize) * page_size;
                if start >= entries.len() {
                    current = None;
                    answer = Some(sagax::ResumeInput::DecodedRows {
                        rows: Vec::new(),
                        eof: true,
                    });
                } else {
                    let end = (start + page_size).min(entries.len());
                    current = Some(RowPage {
                        page_id: req.cursor + 1,
                        entries: &entries[start..end],
                    });
                }
            }
            Step::Yield => {}
            Step::Done => return (sink.count, sink.checksum),
            other => panic!("unexpected step in bench row driver: {other:?}"),
        }
    }
}

/// Execute a `QueryRun` over a lent zero-copy `ColumnBatch`.
pub fn drive_column_batch(
    run: &mut sagax::QueryRun,
    cols: &[(FieldId, ColumnBufferRef<'_>)],
    len: usize,
) -> (u64, u64) {
    let mut sink = CountingSink::default();
    let mut current: Option<sagax::ColumnBatch<'_>> = None;
    let mut answer: Option<sagax::ResumeInput<'_>> = None;
    loop {
        let input = answer
            .take()
            .or_else(|| current.map(sagax::ResumeInput::Batch));
        match run
            .resume(input, 1_000_000, &mut sink)
            .expect("resume column run")
        {
            Step::NeedPage(req) => {
                if req.cursor == 0 && len > 0 {
                    current = Some(sagax::ColumnBatch { columns: cols, len });
                } else {
                    current = None;
                    answer = Some(sagax::ResumeInput::DecodedRows {
                        rows: Vec::new(),
                        eof: true,
                    });
                }
            }
            Step::Yield => {}
            Step::Done => return (sink.count, sink.checksum),
            other => panic!("unexpected step in bench column driver: {other:?}"),
        }
    }
}

/// Execute a `QueryRun` over lent zero-copy `ColumnBatch` pages: page `req.cursor` of `pages`
/// (columns, row count) is lent when it exists, otherwise the empty end-of-input is sent.
pub fn drive_column_batches(
    run: &mut sagax::QueryRun,
    pages: &[(&[(FieldId, ColumnBufferRef<'_>)], usize)],
) -> (u64, u64) {
    let mut sink = CountingSink::default();
    let mut input: Option<sagax::ResumeInput<'_>> = None;
    loop {
        match run
            .resume(input.take(), 1_000_000, &mut sink)
            .expect("resume column run")
        {
            Step::NeedPage(req) => {
                input = Some(
                    match usize::try_from(req.cursor).ok().and_then(|i| pages.get(i)) {
                        Some(&(columns, len)) if len > 0 => {
                            sagax::ResumeInput::Batch(sagax::ColumnBatch { columns, len })
                        }
                        _ => sagax::ResumeInput::DecodedRows {
                            rows: Vec::new(),
                            eof: true,
                        },
                    },
                );
            }
            Step::Yield => {}
            Step::Done => return (sink.count, sink.checksum),
            other => panic!("unexpected step in bench column driver: {other:?}"),
        }
    }
}

/// Drive a standalone `PipelineDriver` over `DecodedRows` pages of `page_size`.
pub fn drive_decoded_pages(
    driver: &mut PipelineDriver,
    pages_by_source: &[&[Vec<ScalarValue>]],
    page_size: usize,
) -> (u64, u64) {
    let mut sink = CountingSink::default();
    let mut input: Option<sagax::ResumeInput<'_>> = None;
    loop {
        match driver
            .resume(input.take(), 1_000_000, &mut sink)
            .expect("resume decoded driver")
        {
            Step::NeedPage(req) => {
                let col_idx = req.collection.map_or(0, |c| usize::from(c.0 != 1));
                let rows = pages_by_source.get(col_idx).copied().unwrap_or(&[]);
                let start = (req.cursor as usize) * page_size;
                if start >= rows.len() {
                    input = Some(sagax::ResumeInput::DecodedRows {
                        rows: Vec::new(),
                        eof: true,
                    });
                } else {
                    let end = (start + page_size).min(rows.len());
                    input = Some(sagax::ResumeInput::DecodedRows {
                        rows: rows[start..end].to_vec(),
                        eof: end == rows.len(),
                    });
                }
            }
            Step::Yield => {}
            Step::Done => return (sink.count, sink.checksum),
            other => panic!("unexpected step in decoded driver: {other:?}"),
        }
    }
}

/// Build canonical plan bytes encoding a typical user telemetry query into `PlanBuilder`.
pub fn build_user_filter_plan(
    min_age_param: u16,
    min_score_param: u16,
    country_param: u16,
) -> Vec<u8> {
    let mut buf = Vec::new();
    let root = sagax::PlanNode::Project {
        input: Box::new(sagax::PlanNode::Filter {
            input: Box::new(sagax::PlanNode::Scan {
                collection: CollectionId(1),
                projection: vec![FieldId(0), FieldId(1), FieldId(2), FieldId(3), FieldId(6)],
                reverse: false,
                include_meta: false,
            }),
            predicates: vec![
                Expr::Binary {
                    op: BinaryOp::Ge,
                    left: Box::new(Expr::Column(1)),
                    right: Box::new(Expr::Param(min_age_param)),
                },
                Expr::Binary {
                    op: BinaryOp::Ge,
                    left: Box::new(Expr::Column(2)),
                    right: Box::new(Expr::Param(min_score_param)),
                },
                Expr::Binary {
                    op: BinaryOp::Eq,
                    left: Box::new(Expr::Column(4)),
                    right: Box::new(Expr::Param(country_param)),
                },
            ],
        }),
        exprs: vec![Expr::Column(0), Expr::Column(1), Expr::Column(2)],
    };
    let builder = PlanBuilder::new(
        &mut buf,
        &[DataType::Int64, DataType::Float64, DataType::String],
    )
    .expect("plan builder init");
    let _ = builder.finish_node(&root).expect("finish plan");
    buf
}

/// Measure duration helper returning nanoseconds as `f64`.
pub fn duration_ns(d: Duration) -> f64 {
    d.as_secs_f64() * 1e9
}

/// Unused helper keep-alive check.
pub fn _keep_param_value_imported(v: ParamValue<'_>) -> bool {
    matches!(v, ParamValue::Int64(_))
}
