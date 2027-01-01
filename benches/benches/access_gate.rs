//! Gated scan and single-doc benchmarks covering:
//! - ungated vs `AllowAll` vs `MaskedPage` (all ones, half) vs `NeedAccessMask` (all ones, half)
//! - fixed-width rows (`Int64`, `Int64`) and string rows (`Int64`, 40B `String`; `Int64`, 400B `String`)
//! - 1-row ungated run overhead and `eval_single_doc` vs `eval_single_doc_with_access`.

use std::sync::Arc;

use sagax::{
    AccessGateMode, BinaryOp, CacheConfig, CollectionId, CollectionSchema, DataType, Engine,
    ExecutionKnobs, Expr, FieldEncoding, FieldId, FieldSchema, LayoutEncoder, LayoutEncoding,
    LayoutField, LayoutId, LayoutRegistry, LayoutSpec, MemoryCatalog, ParamValue, PlanBuilder,
    PlanNode, PreparedPlan, ResumeInput, RowEntry, RowPage, ScalarValue, SimdTier, StandardDialect,
    Step, Workspace,
};
use sagax_benches::{CountingSink, FastRng, run_bench};

struct GatedDataset {
    catalog: Arc<MemoryCatalog>,
    layouts: Arc<LayoutRegistry>,
    encoded: Vec<Vec<u8>>,
    all_ones_mask: Vec<u64>,
    half_mask: Vec<u64>,
}

fn build_dataset(n: usize, string_len: Option<usize>) -> GatedDataset {
    let mut catalog = MemoryCatalog::new(1);
    let mut fields = vec![FieldSchema {
        id: FieldId(0),
        name: "val".to_owned(),
        data_type: DataType::Int64,
        nullable: false,
    }];
    if string_len.is_some() {
        fields.push(FieldSchema {
            id: FieldId(1),
            name: "payload".to_owned(),
            data_type: DataType::String,
            nullable: false,
        });
    } else {
        fields.push(FieldSchema {
            id: FieldId(1),
            name: "score".to_owned(),
            data_type: DataType::Int64,
            nullable: false,
        });
    }
    catalog.insert_collection(CollectionSchema {
        id: CollectionId(1),
        name: "docs".to_owned(),
        fields,
    });

    let layout_fields = if string_len.is_some() {
        vec![
            LayoutField {
                field_id: FieldId(0),
                wire_tag: 1,
                data_type: DataType::Int64,
                encoding: FieldEncoding::DefraCborScalar,
            },
            LayoutField {
                field_id: FieldId(1),
                wire_tag: 2,
                data_type: DataType::String,
                encoding: FieldEncoding::DefraCborScalar,
            },
        ]
    } else {
        vec![
            LayoutField {
                field_id: FieldId(0),
                wire_tag: 1,
                data_type: DataType::Int64,
                encoding: FieldEncoding::DefraCborScalar,
            },
            LayoutField {
                field_id: FieldId(1),
                wire_tag: 2,
                data_type: DataType::Int64,
                encoding: FieldEncoding::DefraCborScalar,
            },
        ]
    };

    let names = if string_len.is_some() {
        vec!["val".to_owned(), "payload".to_owned()]
    } else {
        vec!["val".to_owned(), "score".to_owned()]
    };
    let spec = LayoutSpec {
        id: LayoutId::CollectionValue(CollectionId(1)),
        encoding: LayoutEncoding::DefraDfv1(names),
        fields: layout_fields,
    };
    let mut rng = FastRng::new(0xA55E_5501);
    let mut encoded = Vec::with_capacity(n);
    for i in 0..n {
        let second = match string_len {
            Some(len) => {
                let s: String = (0..len)
                    .map(|_| (b'a' + (rng.bound(26) as u8)) as char)
                    .collect();
                ScalarValue::String(s)
            }
            None => ScalarValue::Int64((i as i64).wrapping_mul(31)),
        };
        let mut buf = Vec::new();
        LayoutEncoder::encode_row(&spec, &[ScalarValue::Int64(i as i64), second], &mut buf)
            .expect("encode row");
        encoded.push(buf);
    }

    let mut registry = LayoutRegistry::new();
    registry.register(spec);

    let page_words = 1024usize.div_ceil(64);
    let all_ones_mask = vec![u64::MAX; page_words];
    let half_mask = vec![0x5555_5555_5555_5555u64; page_words];

    GatedDataset {
        catalog: Arc::new(catalog),
        layouts: Arc::new(registry),
        encoded,
        all_ones_mask,
        half_mask,
    }
}

fn build_scan_plan(gated: bool) -> Vec<u8> {
    let mut buf = Vec::new();
    let scan = PlanNode::Scan {
        collection: CollectionId(1),
        projection: vec![FieldId(0), FieldId(1)],
        reverse: false,
        include_meta: gated,
    };
    let root = if gated {
        PlanNode::Project {
            input: Box::new(PlanNode::AccessGate {
                input: Box::new(scan),
                id_col: 4, // _version
            }),
            exprs: vec![Expr::Column(0), Expr::Column(1)],
        }
    } else {
        PlanNode::Project {
            input: Box::new(scan),
            exprs: vec![Expr::Column(0), Expr::Column(1)],
        }
    };
    let pb = PlanBuilder::new(&mut buf, &[]).expect("plan builder");
    let _ = pb.finish_node(&root).expect("finish plan");
    buf
}

fn build_single_doc_plan(gated: bool) -> Vec<u8> {
    let mut buf = Vec::new();
    let scan = PlanNode::Scan {
        collection: CollectionId(1),
        projection: vec![FieldId(0), FieldId(1)],
        reverse: false,
        include_meta: gated,
    };
    let filtered = PlanNode::Filter {
        input: Box::new(scan),
        predicates: vec![Expr::Binary {
            op: BinaryOp::Ge,
            left: Box::new(Expr::Column(0)),
            right: Box::new(Expr::Param(0)),
        }],
    };
    let root = if gated {
        PlanNode::Project {
            input: Box::new(PlanNode::AccessGate {
                input: Box::new(filtered),
                id_col: 4,
            }),
            exprs: vec![Expr::Column(0), Expr::Column(1)],
        }
    } else {
        PlanNode::Project {
            input: Box::new(filtered),
            exprs: vec![Expr::Column(0), Expr::Column(1)],
        }
    };
    let pb = PlanBuilder::new(&mut buf, &[DataType::Int64]).expect("single doc plan");
    let _ = pb.finish_node(&root).expect("finish single doc plan");
    buf
}

fn make_engine(ds: &GatedDataset) -> Engine {
    Engine::builder()
        .catalog(Arc::clone(&ds.catalog) as Arc<dyn sagax::Catalog>)
        .dialect(Arc::new(StandardDialect::new()) as Arc<dyn sagax::Dialect>)
        .layouts(Arc::clone(&ds.layouts))
        .cache(
            CacheConfig::memory()
                .max_memory(32 * 1024 * 1024)
                .build()
                .expect("mem cache"),
        )
        .max_simd(SimdTier::Avx512)
        .knobs(ExecutionKnobs {
            chunk_cap: 1024,
            ..ExecutionKnobs::default()
        })
        .workspace_retained_bytes(4 * 1024 * 1024)
        .build()
        .expect("build engine")
}

fn drive_scan(
    prep: &PreparedPlan<'_>,
    ws: &mut Workspace,
    entries: &[RowEntry<'_>],
    mode: AccessGateMode,
    page_mask: Option<&[u64]>,
    req_mask: &[u64],
) -> u64 {
    let mut run = prep.start_in_workspace(ws, &[]).expect("start");
    if mode != AccessGateMode::Filter {
        run.set_access_mode(mode).expect("set_access_mode");
    }
    let mut sink = CountingSink::default();
    let mut cursor = 0usize;
    let mut page_id = 0u64;
    let mut input: Option<ResumeInput<'_>> = None;
    loop {
        match run.resume(input, 64, &mut sink).expect("resume") {
            Step::NeedPage(_) => {
                if cursor >= entries.len() {
                    page_id += 1;
                    input = Some(ResumeInput::Page(RowPage {
                        page_id,
                        entries: &[],
                    }));
                } else {
                    let end = (cursor + 1024).min(entries.len());
                    let slice = &entries[cursor..end];
                    cursor = end;
                    page_id += 1;
                    let page = RowPage {
                        page_id,
                        entries: slice,
                    };
                    input = Some(match page_mask {
                        Some(m) => {
                            let words = slice.len().div_ceil(64);
                            ResumeInput::MaskedPage {
                                page,
                                mask: &m[..words],
                            }
                        }
                        None => ResumeInput::Page(page),
                    });
                }
            }
            Step::NeedAccessMask(req) => {
                let words = req.row_count.div_ceil(64);
                input = Some(ResumeInput::AccessMask(&req_mask[..words]));
            }
            Step::Done => {
                run.recycle_into(ws);
                return sink.count ^ sink.checksum;
            }
            other => panic!("unexpected step: {other:?}"),
        }
    }
}

fn run_shape_suite(label: &str, string_len: Option<usize>) {
    let n = 100_000usize;
    let ds = build_dataset(n, string_len);
    let entries: Vec<RowEntry<'_>> = ds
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

    let engine = make_engine(&ds);
    let mut ws = engine.workspace();
    let ungated_plan = build_scan_plan(false);
    let gated_plan = build_scan_plan(true);
    let ungated = engine
        .prepare(&mut ws, &ungated_plan)
        .expect("prep ungated");
    let gated = engine.prepare(&mut ws, &gated_plan).expect("prep gated");

    let cases = [
        (
            "no_gate.page",
            false,
            AccessGateMode::AllowAll,
            None,
            &ds.all_ones_mask[..],
        ),
        (
            "gate.allow_all.page",
            true,
            AccessGateMode::AllowAll,
            None,
            &ds.all_ones_mask[..],
        ),
        (
            "gate.masked_page.all",
            true,
            AccessGateMode::Filter,
            Some(&ds.all_ones_mask[..]),
            &ds.all_ones_mask[..],
        ),
        (
            "gate.masked_page.half",
            true,
            AccessGateMode::Filter,
            Some(&ds.half_mask[..]),
            &ds.half_mask[..],
        ),
        (
            "gate.request.all",
            true,
            AccessGateMode::Filter,
            None,
            &ds.all_ones_mask[..],
        ),
        (
            "gate.request.half",
            true,
            AccessGateMode::Filter,
            None,
            &ds.half_mask[..],
        ),
    ];

    println!("--- {label} ({n} rows, chunk_cap=1024) ---");
    for (suffix, use_gated, mode, page_mask, req_mask) in cases {
        let prep = if use_gated { &gated } else { &ungated };
        let name: &'static str = Box::leak(format!("{label}.{suffix}").into_boxed_str());
        run_bench(name, n as u64, 2, 10, 1, || {
            drive_scan(prep, &mut ws, &entries, mode, page_mask, req_mask)
        });
    }
}

fn main() {
    println!("=== sagax access_gate benchmarks ===");
    run_shape_suite("fixed_i64_i64", None);
    run_shape_suite("str_40b", Some(40));
    run_shape_suite("str_400b", Some(400));

    // 1-row ungated scan + single-doc fast path comparison.
    let ds = build_dataset(1, Some(40));
    let one_entry = [RowEntry {
        key: &[],
        value: &ds.encoded[0],
        doc_id: None,
        deleted: false,
        version: 42,
    }];
    let engine = make_engine(&ds);
    let mut ws = engine.workspace();
    let ungated_scan = engine
        .prepare(&mut ws, &build_scan_plan(false))
        .expect("prep 1row");
    let sd_ungated = engine
        .prepare(&mut ws, &build_single_doc_plan(false))
        .expect("prep sd ungated");
    let sd_gated = engine
        .prepare(&mut ws, &build_single_doc_plan(true))
        .expect("prep sd gated");
    let params = [ParamValue::Int64(0)];

    println!("--- 1-row & single-doc paths ---");
    run_bench("one_row.ungated_scan", 1, 50, 50, 200, || {
        drive_scan(
            &ungated_scan,
            &mut ws,
            &one_entry,
            AccessGateMode::AllowAll,
            None,
            &ds.all_ones_mask,
        )
    });
    run_bench("single_doc.ungated", 1, 50, 50, 500, || {
        u64::from(
            sd_ungated
                .eval_single_doc(&mut ws, &params, &one_entry[0])
                .expect("sd ungated"),
        )
    });
    run_bench("single_doc.gated.allow_all", 1, 50, 50, 500, || {
        u64::from(
            sd_gated
                .eval_single_doc_with_access(
                    &mut ws,
                    &params,
                    &one_entry[0],
                    AccessGateMode::AllowAll,
                    |_, _| Ok(true),
                )
                .expect("sd allow_all"),
        )
    });
    run_bench("single_doc.gated.filter_allow", 1, 50, 50, 500, || {
        u64::from(
            sd_gated
                .eval_single_doc_with_access(
                    &mut ws,
                    &params,
                    &one_entry[0],
                    AccessGateMode::Filter,
                    |_, _| Ok(true),
                )
                .expect("sd filter allow"),
        )
    });
    run_bench("single_doc.gated.filter_deny", 1, 50, 50, 500, || {
        u64::from(
            sd_gated
                .eval_single_doc_with_access(
                    &mut ws,
                    &params,
                    &one_entry[0],
                    AccessGateMode::Filter,
                    |_, _| Ok(false),
                )
                .expect("sd filter deny"),
        )
    });
    run_bench("single_doc.gated.deny_all", 1, 50, 50, 500, || {
        u64::from(
            sd_gated
                .eval_single_doc_with_access(
                    &mut ws,
                    &params,
                    &one_entry[0],
                    AccessGateMode::DenyAll,
                    |_, _| Ok(true),
                )
                .expect("sd deny_all"),
        )
    });
}
