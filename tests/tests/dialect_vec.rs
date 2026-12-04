//! A dialect whose string order is not the engine's: the engine asks it, once per chunk, through
//! `compare_vec` and `equals_vec`, and answers what the reference evaluator answers with the same
//! dialect. `check_engine_order` accepts a truthful claim and rejects a false one.

mod common;

use core::cmp::Ordering;
use std::sync::Arc;

use sagax::{
    BinaryOp, CacheConfig, CollectionId, CollectionSchema, DataType, Digest32, Engine, Expr,
    FieldId, FieldSchema, FuncId, FuncMeta, MemoryCatalog, MemoryRowSink, ParamValue, PlanNode,
    PlanSpec, ReferenceEvaluator, ResumeInput, ScalarValue, StandardDialect, Step,
};
use sagax_core::vector::{ArgVec, BitsRef, ColRef, ScalarScratch, Sel, StringView};
use sagax_core::{Dialect, Result, check_engine_order};

/// `StandardDialect` with String order reversed. `claims_engine_order` is what it tells the engine.
struct Reversed {
    inner: StandardDialect,
    claims_engine_order: bool,
}

impl Dialect for Reversed {
    fn digest(&self) -> Digest32 {
        Digest32([9; 32])
    }
    fn function_meta(&self, id: FuncId) -> Option<&FuncMeta> {
        self.inner.function_meta(id)
    }
    fn eval_scalar(&self, id: FuncId, args: &[ScalarValue]) -> Result<ScalarValue> {
        self.inner.eval_scalar(id, args)
    }
    fn compare(&self, a: ParamValue<'_>, b: ParamValue<'_>) -> Ordering {
        match (a, b) {
            (ParamValue::String(x), ParamValue::String(y)) => y.cmp(x),
            _ => a.total_cmp(&b),
        }
    }
    fn compare_scalar(&self, a: &ScalarValue, b: &ScalarValue) -> Ordering {
        self.compare(a.as_param(), b.as_param())
    }
    fn engine_order(&self, ty: &DataType) -> bool {
        self.claims_engine_order || *ty != DataType::String
    }
}

fn reversed(claims: bool) -> Reversed {
    Reversed {
        inner: StandardDialect::new(),
        claims_engine_order: claims,
    }
}

const WORDS: [&str; 10] = [
    "",
    "a",
    "ab",
    "b",
    "m",
    "mm",
    "zebra",
    "abcdefghijklmn",
    "abcdefghijklmo",
    "z",
];
const N: usize = 700;

fn rows() -> Vec<Vec<ScalarValue>> {
    (0..N)
        .map(|i| {
            let v = if i % 11 == 0 {
                ScalarValue::Null
            } else {
                ScalarValue::String(WORDS[i % WORDS.len()].to_owned())
            };
            vec![ScalarValue::Int64(i as i64), v]
        })
        .collect()
}

fn catalog() -> Arc<MemoryCatalog> {
    let mut catalog = MemoryCatalog::new(1);
    catalog.insert_collection(CollectionSchema {
        id: CollectionId(1),
        name: "T".to_owned(),
        fields: vec![
            FieldSchema {
                id: FieldId(1),
                name: "id".to_owned(),
                data_type: DataType::Int64,
                nullable: false,
            },
            FieldSchema {
                id: FieldId(2),
                name: "s".to_owned(),
                data_type: DataType::String,
                nullable: true,
            },
        ],
    });
    Arc::new(catalog)
}

fn spec(op: BinaryOp) -> PlanSpec {
    PlanSpec {
        param_types: vec![DataType::String],
        root: PlanNode::Filter {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(1),
                projection: vec![FieldId(1), FieldId(2)],
                reverse: false,
                include_meta: false,
            }),
            predicates: vec![Expr::Binary {
                op,
                left: Box::new(Expr::Column(1)),
                right: Box::new(Expr::Param(0)),
            }],
        },
    }
}

fn reference(spec: &PlanSpec, d: &dyn Dialect, p: &str) -> Vec<Vec<ScalarValue>> {
    let mut host = common::FixtureHost::default();
    host.col_schemas
        .insert(CollectionId(1), vec![FieldId(1), FieldId(2)]);
    host.collections.insert(CollectionId(1), rows());
    ReferenceEvaluator::new(d, &host)
        .eval(spec, &[ParamValue::String(p)], None)
        .unwrap()
}

fn engine_run(spec: &PlanSpec, d: Arc<dyn Dialect>, p: &str) -> Vec<Vec<ScalarValue>> {
    let eng = Engine::builder()
        .catalog(catalog() as Arc<dyn sagax::Catalog>)
        .dialect(d)
        .cache(
            CacheConfig::memory()
                .max_memory(4 * 1024 * 1024)
                .load_mode(sagax::LoadMode::InterpreterOnly)
                .build()
                .unwrap(),
        )
        .build()
        .unwrap();
    let mut ws = eng.workspace();
    let prep = eng.prepare(&mut ws, &common::encode_spec(spec)).unwrap();
    let params = [ParamValue::String(p)];
    let mut run = prep.start_in_workspace(&mut ws, &params).unwrap();
    let mut sink = MemoryRowSink::default();
    let mut sent = false;
    let mut input = None;
    loop {
        match run.resume(input.take(), 4096, &mut sink).unwrap() {
            Step::NeedPage(_) => {
                input = Some(ResumeInput::DecodedRows {
                    rows: if sent { Vec::new() } else { rows() },
                    eof: sent,
                });
                sent = true;
            }
            Step::Yield => {}
            Step::Done => return sink.rows,
            other => panic!("unexpected step {other:?}"),
        }
    }
}

#[test]
fn a_reversed_string_order_equals_the_reference_through_the_vector_compare() {
    for claims in [false] {
        for op in [
            BinaryOp::Lt,
            BinaryOp::Le,
            BinaryOp::Gt,
            BinaryOp::Ge,
            BinaryOp::Eq,
            BinaryOp::Ne,
        ] {
            for p in ["m", "", "abcdefghijklmn", "zz"] {
                let spec = spec(op);
                let d = reversed(claims);
                let want = reference(&spec, &d, p);
                let got = engine_run(&spec, Arc::new(reversed(claims)), p);
                assert_eq!(got, want, "{op:?} {p:?}");
            }
        }
    }
}

/// The default `compare_vec` and `equals_vec` equal `compare` and `equals` row by row, under every
/// selection form.
#[test]
fn the_default_vector_compare_equals_the_per_row_dialect() {
    let d = reversed(false);
    let text: Vec<String> = (0..N).map(|i| WORDS[i % WORDS.len()].to_owned()).collect();
    // SAFETY: `text` outlives every view.
    let views: Vec<StringView> = text
        .iter()
        .map(|s| unsafe { StringView::from_borrowed(s.as_bytes()) })
        .collect();
    let mut bytes = vec![0u8; (3 + N).div_ceil(8)];
    let flags: Vec<bool> = (0..N).map(|i| i % 7 != 0).collect();
    for (i, f) in flags.iter().enumerate() {
        let p = 3 + i;
        if *f {
            bytes[p / 8] |= 1 << (p % 8);
        }
    }
    let valid = BitsRef::from_bytes(&bytes, 3, N as u32).unwrap();
    let col = ArgVec::Col(ColRef::Str(&views, valid));
    let other: Vec<StringView> = views.iter().rev().copied().collect();
    let col2 = ArgVec::Col(ColRef::Str(&other, BitsRef::all_ones(N as u32)));
    let idx: Vec<u16> = (0..N as u16).filter(|r| r % 3 != 1).collect();
    let mut words = vec![0u64; N.div_ceil(64)];
    for &r in &idx {
        words[r as usize / 64] |= 1 << (r % 64);
    }
    let mut scratch = ScalarScratch::default();
    for (a, b) in [
        (col, col2),
        (col, ArgVec::Param(ParamValue::String("m"))),
        (ArgVec::Param(ParamValue::String("ab")), col),
    ] {
        for sel in [
            Sel::Idx(&idx),
            Sel::Bits(&words, N as u32),
            Sel::All(N as u32),
        ] {
            let selected = |r: usize| match sel {
                Sel::All(n) => r < n as usize,
                Sel::Idx(ix) => ix.contains(&(r as u16)),
                Sel::Bits(w, _) => w[r / 64] >> (r % 64) & 1 == 1,
            };
            let mut ord = vec![Some(Ordering::Equal); N];
            d.compare_vec(&a, &b, sel, &mut scratch, &mut ord).unwrap();
            let mut eq = vec![Some(true); N];
            for coerce in [false, true] {
                d.equals_vec(&a, &b, coerce, sel, &mut scratch, &mut eq)
                    .unwrap();
                for r in 0..N {
                    let (x, y) = (a.value_at(r).unwrap(), b.value_at(r).unwrap());
                    let live = selected(r) && !x.is_null() && !y.is_null();
                    assert_eq!(
                        ord[r],
                        live.then(|| d.compare_scalar(&x, &y)),
                        "compare row {r}"
                    );
                    assert_eq!(
                        eq[r],
                        if selected(r) {
                            d.equals(&x, &y, coerce)
                        } else {
                            None
                        },
                        "equals row {r}"
                    );
                }
            }
        }
    }
}

#[test]
fn check_engine_order_accepts_a_true_claim_and_rejects_a_false_one() {
    check_engine_order(&StandardDialect::new()).unwrap();
    // It tells the engine its string order differs, so it claims nothing for String: accepted.
    check_engine_order(&reversed(false)).unwrap();
    // It claims the engine's string order but reverses it: rejected, naming the type.
    let err = check_engine_order(&reversed(true)).unwrap_err().to_string();
    assert!(err.contains("String"), "{err}");
}
