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
use sagax::{
    ExecutableMapping, HelperTable, JitCompiler, NativeFilterTerm, NativeTermKind, ValidityBitmap,
};
use sagax_pbt::{SampleHost, borrow_params, check_source, gen_rows, mangle, sample_catalog};

fn drive_engine_sample(
    eng: &Engine,
    plan_bytes: &[u8],
    params: &[ParamValue<'_>],
    host: &SampleHost,
) -> sagax::Result<Vec<Vec<ScalarValue>>> {
    let mut ws = eng.workspace();
    let prep = eng.prepare(&mut ws, plan_bytes)?;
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
    // The page the host holds: passed again on every call until the next request.
    let mut current: Option<(usize, usize, u64)> = None;
    let mut eof = false;
    loop {
        let step = if eof {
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
            run.resume(
                current.map(|(s, e, pid)| {
                    ResumeInput::Page(RowPage {
                        page_id: pid,
                        entries: &entries[s..e],
                    })
                }),
                128,
                &mut sink,
            )?
        };
        match step {
            Step::NeedPage(req) => {
                let s = (req.cursor as usize) * ps;
                if s >= entries.len() {
                    current = None;
                    eof = true;
                } else {
                    current = Some((s, (s + ps).min(entries.len()), req.cursor + 1));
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
            .cache(CacheConfig::memory().max_memory(2 * 1024 * 1024).load_mode(sagax::LoadMode::InterpreterOnly).build().unwrap())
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
            .compile_policy(sagax::CompilePolicy::FirstRun)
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

        // The generated layout walk tier: it must answer as the interpreter does, from a cold
        // run through the tier flip to a warm native run.
        let eng_walk = Engine::builder()
            .catalog(Arc::clone(&cat) as Arc<dyn sagax::Catalog>)
            .dialect(Arc::clone(&dialect) as Arc<dyn sagax::Dialect>)
            .layouts(host.registry())
            .cache(CacheConfig::memory().max_memory(2 * 1024 * 1024).build().unwrap())
            .compile_policy(sagax::CompilePolicy::FirstRun)
            .measure_native(&[sagax::KernelClass::LayoutWalk])
            .build()
            .map_err(|e| e.to_string())?;
        let cold = drive_engine_sample(&eng_walk, &plan_bytes, &params, &host)
            .map_err(|e| e.to_string())?;
        while eng_walk.run_job() {}
        let warm = drive_engine_sample(&eng_walk, &plan_bytes, &params, &host)
            .map_err(|e| e.to_string())?;
        if cold != expected || warm != expected {
            return Err("layout walk tier diverged from reference evaluator".to_owned());
        }

        // Verify mangled canonical plan bytes never panic Engine::prepare.
        let mangled = mangle(&plan_bytes, g);
        let mut ws = eng_interp.workspace();
        let _ = eng_interp.prepare(&mut ws, &mangled);
        Ok(())
    })
    .assert_passed();
}

/// Pack `valid` into host validity bytes starting at bit `offset`, the bits around the window
/// set from `g`, and exactly as many bytes as the window needs (an unpadded tail).
fn pack_validity(g: &mut Source, valid: &[bool], offset: usize) -> Vec<u8> {
    let mut bytes = vec![0u8; (offset + valid.len()).div_ceil(8)];
    for bit in 0..bytes.len() * 8 {
        let v = if (offset..offset + valid.len()).contains(&bit) {
            valid[bit - offset]
        } else {
            g.bool()
        };
        if v {
            bytes[bit / 8] |= 1 << (bit % 8);
        }
    }
    bytes
}

type MultiFilterFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const *const u8,
    *const [usize; 2],
    usize,
    *const u64,
    *mut u8,
) -> i32;

#[test]
fn prop_three_way_parity_lent_validity_bit_offsets() {
    let Ok(compiler) = JitCompiler::new() else {
        return;
    };
    let cat = Arc::new(sample_catalog(1));
    let dialect = Arc::new(StandardDialect::new());
    let helpers = HelperTable::new();
    let cmp_ops = [
        BinaryOp::Eq,
        BinaryOp::Ne,
        BinaryOp::Lt,
        BinaryOp::Le,
        BinaryOp::Gt,
        BinaryOp::Ge,
    ];

    check_source(&Config::default().tests(60), |g: &mut Source| {
        let rows = gen_rows(g, 80);
        let host = SampleHost::new(rows);
        let op_i = *g.pick(&cmp_ops);
        let op_f = *g.pick(&cmp_ops);
        let p_i = g.int(-100i64..=100);
        let p_f = (g.int(-200i32..=200) as f64) * 0.25;
        let n = host.rows.len();

        let ages: Vec<i64> = host
            .rows
            .iter()
            .map(|r| {
                if let ScalarValue::Int64(v) = r[1] {
                    v
                } else {
                    0
                }
            })
            .collect();
        let scores: Vec<f64> = host
            .rows
            .iter()
            .map(|r| {
                if let ScalarValue::Float64(v) = r[2] {
                    v
                } else {
                    0.0
                }
            })
            .collect();
        let age_valid: Vec<bool> = host
            .rows
            .iter()
            .map(|r| r[1] != ScalarValue::Null)
            .collect();
        let score_valid: Vec<bool> = host
            .rows
            .iter()
            .map(|r| r[2] != ScalarValue::Null)
            .collect();
        // Offsets 0 to 7: the window starts mid-byte, after bits that belong to other rows.
        let (age_off, score_off) = (g.int(0usize..=7), g.int(0usize..=7));
        let age_bytes = pack_validity(g, &age_valid, age_off);
        let score_bytes = pack_validity(g, &score_valid, score_off);

        // Lend the window: first_bit = offset, so the bitmap keeps bit_offset = offset % 8.
        let mut age_bits = ValidityBitmap::new_all_valid(0);
        let mut score_bits = ValidityBitmap::new_all_valid(0);
        // SAFETY: both byte buffers outlive every read of the bitmaps, which end with this closure.
        unsafe {
            age_bits.lend(&age_bytes, age_off, n);
            score_bits.lend(&score_bytes, score_off, n);
        }
        // The interpreter reads validity through `is_valid`: it must agree with the rows.
        for i in 0..n {
            if age_bits.is_valid(i) != age_valid[i] || score_bits.is_valid(i) != score_valid[i] {
                return Err("lent bitmap disagrees with the rows".to_owned());
            }
        }

        let terms = [
            NativeFilterTerm {
                col_idx: 1,
                op: op_f,
                param_idx: 0,
                kind: NativeTermKind::Float64,
            },
            NativeFilterTerm {
                col_idx: 0,
                op: op_i,
                param_idx: 1,
                kind: NativeTermKind::Int64,
            },
        ];
        let kernel = compiler
            .compile_multi_filter(&terms)
            .map_err(|e| e.to_string())?;
        let map = ExecutableMapping::from_copied_bytes(&kernel.code).map_err(|e| e.to_string())?;
        // SAFETY: the kernel was compiled with the signature of `MultiFilterFn`.
        let f: MultiFilterFn = unsafe { core::mem::transmute(map.as_ptr()) };
        let cols = [ages.as_ptr().cast::<u8>(), scores.as_ptr().cast::<u8>()];
        let (age_ptr, age_bit) = age_bits.abi();
        let (score_ptr, score_bit) = score_bits.abi();
        let valids = [
            [age_ptr as usize, age_bit as usize],
            [score_ptr as usize, score_bit as usize],
        ];
        let params = [p_f.to_bits(), p_i as u64];
        let mut mask = vec![0u8; n];
        // SAFETY: every pointer is live for the call; each column and bitmap covers `n` rows.
        let rc = unsafe {
            f(
                (&helpers as *const HelperTable).cast(),
                cols.as_ptr(),
                valids.as_ptr(),
                n,
                params.as_ptr(),
                mask.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!("native kernel returned {rc}"));
        }
        let got: Vec<Vec<ScalarValue>> = host
            .rows
            .iter()
            .zip(&mask)
            .filter(|(_, m)| **m != 0)
            .map(|(r, _)| r[..3].to_vec())
            .collect();

        let spec = PlanSpec {
            param_types: vec![DataType::Float64, DataType::Int64],
            root: PlanNode::Project {
                input: Box::new(PlanNode::Filter {
                    input: Box::new(PlanNode::Scan {
                        collection: CollectionId(1),
                        projection: vec![FieldId(0), FieldId(1), FieldId(2), FieldId(3)],
                        reverse: false,
                        include_meta: false,
                    }),
                    predicates: vec![
                        Expr::Binary {
                            op: op_f,
                            left: Box::new(Expr::Column(2)),
                            right: Box::new(Expr::Param(0)),
                        },
                        Expr::Binary {
                            op: op_i,
                            left: Box::new(Expr::Column(1)),
                            right: Box::new(Expr::Param(1)),
                        },
                    ],
                }),
                exprs: vec![Expr::Column(0), Expr::Column(1), Expr::Column(2)],
            },
        };
        let param_vals = vec![ScalarValue::Float64(p_f), ScalarValue::Int64(p_i)];
        let params = borrow_params(&param_vals);
        let expected = ReferenceEvaluator::new(&*dialect, &host)
            .eval(&spec, &params, None)
            .map_err(|e| e.to_string())?;
        if got != expected {
            return Err("native kernel over lent validity diverged from the reference".to_owned());
        }

        let mut plan_bytes = Vec::new();
        encode_plan(&spec, &mut plan_bytes).map_err(|e| e.to_string())?;
        let eng = Engine::builder()
            .catalog(Arc::clone(&cat) as Arc<dyn sagax::Catalog>)
            .dialect(Arc::clone(&dialect) as Arc<dyn sagax::Dialect>)
            .layouts(host.registry())
            .cache(
                CacheConfig::memory()
                    .max_memory(2 * 1024 * 1024)
                    .load_mode(sagax::LoadMode::InterpreterOnly)
                    .build()
                    .unwrap(),
            )
            .build()
            .map_err(|e| e.to_string())?;
        let interp =
            drive_engine_sample(&eng, &plan_bytes, &params, &host).map_err(|e| e.to_string())?;
        if interp != expected {
            return Err("interpreter diverged from the reference".to_owned());
        }
        Ok(())
    })
    .assert_passed();
}
