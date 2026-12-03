// Expected behaviour: master plan 2.5, 6.1 & 7 (3-way differential parity:
// ReferenceEvaluator == Vectorized Interpreter == Cranelift Native MultiFilter over randomized
// multi-predicate Int64/Float64/Bool/String plans and DFV row-page layouts).

use std::sync::Arc;

use ephyra::{Config, Source};
use sagax::{
    BinaryOp, CacheConfig, CollectionId, DataType, Engine, Expr, FieldId, MemoryRowSink,
    ParamValue, PlanNode, PlanSpec, ReferenceEvaluator, ResumeInput, RowEntry, RowPage,
    ScalarValue, StandardDialect, Step, UnaryOp, encode_plan,
};
use sagax_pbt::{SampleHost, borrow_params, check_source, gen_rows, mangle, sample_catalog};

fn drive_engine_sample(
    eng: &Engine,
    plan_bytes: &[u8],
    params: &[ParamValue<'_>],
    host: &SampleHost,
) -> sagax::Result<Vec<Vec<ScalarValue>>> {
    let mut ws = eng.workspace();
    let mut prep = eng.prepare(&mut ws, plan_bytes)?;
    let mut run = prep.start_in_workspace(&mut ws, params)?;
    let mut sink = MemoryRowSink::new();
    let entries: Vec<RowEntry<'_>> = host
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
    let ps = 8usize;
    let mut pending: Option<(usize, usize, u64)> = None;
    let mut eof = false;
    loop {
        let step = if let Some((s, e, pid)) = pending.take() {
            run.resume(
                Some(ResumeInput::Page(RowPage {
                    page_id: pid,
                    entries: &entries[s..e],
                })),
                128,
                &mut sink,
            )?
        } else if eof {
            eof = false;
            run.resume(
                Some(ResumeInput::DecodedRows {
                    rows: Vec::new(),
                    eof: true,
                }),
                128,
                &mut sink,
            )?
        } else {
            run.resume(None, 128, &mut sink)?
        };
        match step {
            Step::NeedPage(req) => {
                let s = (req.cursor as usize) * ps;
                if s >= entries.len() {
                    eof = true;
                } else {
                    pending = Some((s, (s + ps).min(entries.len()), req.cursor + 1));
                }
            }
            Step::Yield => {}
            Step::Done => {
                run.recycle_into(&mut ws);
                return Ok(sink.rows);
            }
            other => {
                return Err(sagax::SagaxError::Protocol(format!(
                    "unexpected step {other:?}"
                )));
            }
        }
    }
}

#[test]
fn prop_three_way_parity_random_multi_predicates() {
    let cat = Arc::new(sample_catalog(1));
    let dialect = Arc::new(StandardDialect::new());
    let cmp_ops = [
        BinaryOp::Eq,
        BinaryOp::Ne,
        BinaryOp::Lt,
        BinaryOp::Le,
        BinaryOp::Gt,
        BinaryOp::Ge,
    ];

    check_source(&Config::default().tests(60), |g: &mut Source| {
        let rows = gen_rows(g, 32);
        let host = SampleHost::new(rows);
        let op_i = *g.pick(&cmp_ops);
        let op_f = *g.pick(&cmp_ops);
        let op_s = if g.bool() { BinaryOp::Eq } else { BinaryOp::Ne };
        let p_i = g.int(-100i64..=100);
        let p_f = (g.int(-200i32..=200) as f64) * 0.25;
        let p_b = g.bool();
        let p_s = (*g.pick(&["alpha", "beta", "gamma_longer_str"])).to_owned();

        let mut preds = vec![
            Expr::Binary {
                op: op_i,
                left: Box::new(Expr::Column(1)),
                right: Box::new(Expr::Param(0)),
            },
            Expr::Binary {
                op: op_f,
                left: Box::new(Expr::Column(2)),
                right: Box::new(Expr::Param(1)),
            },
            Expr::Binary {
                op: op_s,
                left: Box::new(Expr::Column(0)),
                right: Box::new(Expr::Param(3)),
            },
        ];
        if g.bool() {
            preds.push(Expr::Binary {
                op: BinaryOp::Eq,
                left: Box::new(Expr::Column(3)),
                right: Box::new(Expr::Param(2)),
            });
        } else {
            preds.push(Expr::Unary {
                op: UnaryOp::IsNotNull,
                expr: Box::new(Expr::Column(3)),
            });
        }

        let spec = PlanSpec {
            param_types: vec![
                DataType::Int64,
                DataType::Float64,
                DataType::Bool,
                DataType::String,
            ],
            root: PlanNode::Project {
                input: Box::new(PlanNode::Filter {
                    input: Box::new(PlanNode::Scan {
                        collection: CollectionId(1),
                        projection: vec![FieldId(0), FieldId(1), FieldId(2), FieldId(3)],
                        reverse: false,
                        include_meta: false,
                    }),
                    predicates: preds,
                }),
                exprs: vec![Expr::Column(0), Expr::Column(1), Expr::Column(2)],
            },
        };
        let param_vals = vec![
            ScalarValue::Int64(p_i),
            ScalarValue::Float64(p_f),
            ScalarValue::Bool(p_b),
            ScalarValue::String(p_s),
        ];
        let params = borrow_params(&param_vals);

        let expected = ReferenceEvaluator::new(&*dialect, &host)
            .eval(&spec, &params, None)
            .map_err(|e| e.to_string())?;
        let mut plan_bytes = Vec::new();
        encode_plan(&spec, &mut plan_bytes).map_err(|e| e.to_string())?;

        let eng_interp = Engine::builder()
            .catalog(Arc::clone(&cat) as Arc<dyn sagax::Catalog>)
            .dialect(Arc::clone(&dialect) as Arc<dyn sagax::Dialect>)
            .layouts(host.registry())
            .cache(CacheConfig::memory().max_memory(2 * 1024 * 1024).build().unwrap())
            .compile_threshold_ns(u64::MAX)
            .build()
            .map_err(|e| e.to_string())?;
        let got_interp =
            drive_engine_sample(&eng_interp, &plan_bytes, &params, &host).map_err(|e| e.to_string())?;
        if got_interp != expected {
            return Err("interpreter diverged from reference evaluator".to_owned());
        }

        let eng_native = Engine::builder()
            .catalog(Arc::clone(&cat) as Arc<dyn sagax::Catalog>)
            .dialect(Arc::clone(&dialect) as Arc<dyn sagax::Dialect>)
            .layouts(host.registry())
            .cache(CacheConfig::memory().max_memory(2 * 1024 * 1024).build().unwrap())
            .compile_threshold_ns(1)
            .force_jit_multi_filter(true)
            .build()
            .map_err(|e| e.to_string())?;
        let _ = drive_engine_sample(&eng_native, &plan_bytes, &params, &host)
            .map_err(|e| e.to_string())?;
        while eng_native.run_job() {}
        let got_native =
            drive_engine_sample(&eng_native, &plan_bytes, &params, &host).map_err(|e| e.to_string())?;
        if got_native != expected {
            return Err("native jit diverged from reference evaluator".to_owned());
        }

        // Verify mangled canonical plan bytes never panic Engine::prepare.
        let mangled = mangle(&plan_bytes, g);
        let mut ws = eng_interp.workspace();
        let _ = eng_interp.prepare(&mut ws, &mangled);
        Ok(())
    })
    .assert_passed();
}
