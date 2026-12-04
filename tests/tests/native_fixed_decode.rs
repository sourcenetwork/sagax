//! Native FixedDecode must return exactly what the interpreter decoder returns for FixedTuple rows:
//! presence bitmap, absent fields, and projections that are not the leading fields in order.

mod common;

use sagax::{
    CollectionId, Engine, FieldId, LayoutEncoder, LayoutId, MemoryRowSink, PlanNode, PlanSpec,
    ResumeInput, RowEntry, RowPage, ScalarValue, Step,
};

/// `mode` 0: every field present, 1: second field sometimes absent, 2: either field sometimes absent.
fn blobs(fx: &common::TestFixture, mode: u8) -> Vec<Vec<u8>> {
    let spec = fx
        .layouts
        .get(LayoutId::CollectionValue(CollectionId(3)))
        .expect("fixed layout")
        .clone();
    (0..40i64)
        .map(|i| {
            let a = if mode == 2 && i % 3 == 0 {
                ScalarValue::Null
            } else {
                ScalarValue::Int64(1000 + i)
            };
            let b = if mode > 0 && i % 4 == 0 {
                ScalarValue::Null
            } else {
                ScalarValue::Int64(-i)
            };
            let mut buf = Vec::new();
            LayoutEncoder::encode_row(&spec, &[a, b], &mut buf).expect("encode");
            buf
        })
        .collect()
}

fn run(
    fx: &common::TestFixture,
    projection: Vec<FieldId>,
    mode: u8,
    native: bool,
) -> Vec<Vec<ScalarValue>> {
    let mut cache = sagax::CacheConfig::memory().max_memory(2 * 1024 * 1024);
    if !native {
        cache = cache.load_mode(sagax::LoadMode::InterpreterOnly);
    }
    let eng = Engine::builder()
        .catalog(std::sync::Arc::clone(&fx.catalog) as std::sync::Arc<dyn sagax::Catalog>)
        .dialect(std::sync::Arc::clone(&fx.dialect) as std::sync::Arc<dyn sagax::Dialect>)
        .layouts(std::sync::Arc::clone(&fx.layouts))
        .cache(cache.build().unwrap())
        .compile_policy(sagax::CompilePolicy::FirstRun)
        .build()
        .unwrap();
    let spec = PlanSpec {
        param_types: vec![],
        root: PlanNode::Scan {
            collection: CollectionId(3),
            projection,
            reverse: false,
            include_meta: false,
        },
    };
    let bytes = common::encode_spec(&spec);
    let mut ws = eng.workspace();
    let _ = eng.prepare(&mut ws, &bytes).unwrap();
    while eng.run_job() {}
    let data = blobs(fx, mode);
    let entries: Vec<RowEntry<'_>> = data
        .iter()
        .enumerate()
        .map(|(i, v)| RowEntry {
            key: b"k",
            value: v,
            doc_id: Some(b"d"),
            deleted: false,
            version: i as u64 + 1,
        })
        .collect();
    // The first execution feeds the compile heuristic; the second one runs the native kernel.
    let mut rows = Vec::new();
    for _ in 0..2 {
        let prep = eng.prepare(&mut ws, &bytes).unwrap();
        let mut run = prep.start_in_workspace(&mut ws, &[]).unwrap();
        let mut sink = MemoryRowSink::default();
        // The page stays with the host and is passed on every call until the next request.
        let mut page = Some(RowPage {
            page_id: 1,
            entries: &entries,
        });
        let mut current: Option<RowPage<'_>> = None;
        let mut answer = None;
        loop {
            let input = answer.take().or_else(|| current.map(ResumeInput::Page));
            match run.resume(input, 256, &mut sink).unwrap() {
                Step::NeedPage(_) => match page.take() {
                    Some(p) => current = Some(p),
                    None => {
                        current = None;
                        answer = Some(ResumeInput::DecodedRows {
                            rows: Vec::new(),
                            eof: true,
                        });
                    }
                },
                Step::Yield => {}
                Step::Done => break,
                other => panic!("unexpected step {other:?}"),
            }
        }
        rows = sink.rows;
        while eng.run_job() {}
    }
    rows
}

#[test]
fn native_fixed_decode_matches_interpreter_for_fixed_tuple() {
    let fx = common::TestFixture::build(4);
    for mode in 0..3 {
        for projection in [
            vec![FieldId(20), FieldId(21)],
            vec![FieldId(20)],
            vec![FieldId(21)],
            vec![FieldId(21), FieldId(20)],
        ] {
            let want = run(&fx, projection.clone(), mode, false);
            assert_eq!(want.len(), 40);
            assert_eq!(
                run(&fx, projection.clone(), mode, true),
                want,
                "mode {mode} {projection:?}"
            );
        }
    }
}
