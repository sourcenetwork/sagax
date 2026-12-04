//! A bounded top-k over one fixed-width key (rank gate) must match the reference evaluator in
//! rows and order, over lent batches, for every key type, direction, null placement, limit and
//! offset, with a key that is a column or an expression, and under a dialect that declines the
//! engine order (which takes the byte-compare path).

mod common;

use core::cmp::Ordering;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering as AtomicOrdering};

use sagax::{
    BinaryOp, CacheConfig, CollectionId, CollectionSchema, DataType, Dialect, Digest32, Engine,
    Expr, FieldId, FieldSchema, FuncId, FuncMeta, KeyWriter, MemoryCatalog, MemoryRowSink,
    NullOrder, ParamValue, PlanNode, PlanSpec, ReferenceEvaluator, ResumeInput, ScalarValue,
    SortDir, SortKeySpec, StandardDialect, Step,
};
use sagax_data::{ColumnBatch, ColumnBufferRef};

const BATCHES: usize = 6;
const PER: usize = 1000;
const N: usize = BATCHES * PER;

/// The standard dialect, but claiming no engine order for any type; it records which key types
/// the engine asked about (bit 0 Int64, bit 1 Float64, bit 2 Timestamp).
struct NoEngineOrder(StandardDialect, Arc<AtomicU32>);

impl Dialect for NoEngineOrder {
    fn digest(&self) -> Digest32 {
        self.0.digest()
    }
    fn function_meta(&self, id: FuncId) -> Option<&FuncMeta> {
        self.0.function_meta(id)
    }
    fn eval_scalar(&self, id: FuncId, args: &[ScalarValue]) -> sagax::Result<ScalarValue> {
        self.0.eval_scalar(id, args)
    }
    fn compare(&self, a: ParamValue<'_>, b: ParamValue<'_>) -> Ordering {
        self.0.compare(a, b)
    }
    fn compare_scalar(&self, a: &ScalarValue, b: &ScalarValue) -> Ordering {
        self.0.compare_scalar(a, b)
    }
    fn equals(&self, a: &ScalarValue, b: &ScalarValue, coerce: bool) -> Option<bool> {
        self.0.equals(a, b, coerce)
    }
    fn encode_sort_key(
        &self,
        val: ParamValue<'_>,
        dir: SortDir,
        nulls: NullOrder,
        out: &mut KeyWriter<'_>,
    ) {
        self.0.encode_sort_key(val, dir, nulls, out)
    }
    fn engine_order(&self, ty: &DataType) -> bool {
        let bit = match ty {
            DataType::Int64 => 1,
            DataType::Float64 => 2,
            DataType::Timestamp => 4,
            _ => 0,
        };
        self.1.fetch_or(bit, AtomicOrdering::Relaxed);
        false
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Int64,
    Float64,
    Timestamp,
}

impl Kind {
    fn ask_bit(self) -> u32 {
        match self {
            Self::Int64 => 1,
            Self::Float64 => 2,
            Self::Timestamp => 4,
        }
    }

    fn data_type(self) -> DataType {
        match self {
            Self::Int64 => DataType::Int64,
            Self::Float64 => DataType::Float64,
            Self::Timestamp => DataType::Timestamp,
        }
    }
}

enum Keys {
    Int(Vec<i64>),
    Float(Vec<f64>),
}

struct Data {
    keys: Keys,
    /// Row `i` is NULL when set.
    null: Vec<bool>,
}

fn lcg(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *state >> 33
}

/// Keys drift upward with noise, so most later rows are rejected under Asc and most are
/// admitted under Desc; duplicates and edge values are sprinkled in.
fn make_data(kind: Kind, nullable: bool, expr: bool) -> Data {
    let mut s = 0x5eed_u64 ^ kind as u64;
    let null = (0..N).map(|i| nullable && i % 13 == 5).collect();
    let keys = match kind {
        Kind::Float64 => {
            let specials = [
                f64::NAN,
                -f64::NAN,
                -0.0,
                0.0,
                f64::INFINITY,
                f64::NEG_INFINITY,
                0.25,
                0.5,
                1.0,
                1.0,
            ];
            Keys::Float(
                (0..N)
                    .map(|i| {
                        if i % 11 == 3 {
                            specials[(lcg(&mut s) % specials.len() as u64) as usize]
                        } else {
                            (i as f64) * 0.5 + (lcg(&mut s) % 64) as f64 / 64.0
                        }
                    })
                    .collect(),
            )
        }
        _ => Keys::Int(
            (0..N)
                .map(|i| match i % 11 {
                    3 if !expr && kind == Kind::Int64 => [i64::MIN, i64::MAX, 0][i % 3],
                    3 => 7,
                    _ => (i as i64) / 4 + (lcg(&mut s) % 50) as i64 - 25,
                })
                .collect(),
        ),
    };
    Data { keys, null }
}

fn rows(data: &Data, kind: Kind) -> Vec<Vec<ScalarValue>> {
    (0..N)
        .map(|i| {
            let key = if data.null[i] {
                ScalarValue::Null
            } else {
                match (&data.keys, kind) {
                    (Keys::Float(v), _) => ScalarValue::Float64(v[i]),
                    (Keys::Int(v), Kind::Timestamp) => ScalarValue::Timestamp(v[i]),
                    (Keys::Int(v), _) => ScalarValue::Int64(v[i]),
                }
            };
            vec![key, ScalarValue::Int64(i as i64)]
        })
        .collect()
}

fn catalog(kind: Kind, nullable: bool) -> Arc<MemoryCatalog> {
    let mut catalog = MemoryCatalog::new(1);
    let field = |id: u32, data_type: DataType, nullable: bool| FieldSchema {
        id: FieldId(id),
        name: format!("c{id}"),
        data_type,
        nullable,
    };
    catalog.insert_collection(CollectionSchema {
        id: CollectionId(1),
        name: "T".to_owned(),
        fields: vec![
            field(1, kind.data_type(), nullable),
            field(2, DataType::Int64, false),
        ],
    });
    Arc::new(catalog)
}

fn engine(kind: Kind, nullable: bool, dialect: Arc<dyn Dialect>) -> Engine {
    Engine::builder()
        .catalog(catalog(kind, nullable) as Arc<dyn sagax::Catalog>)
        .dialect(dialect)
        .cache(
            CacheConfig::memory()
                .max_memory(4 * 1024 * 1024)
                .load_mode(sagax::LoadMode::InterpreterOnly)
                .build()
                .unwrap(),
        )
        .build()
        .unwrap()
}

fn plan(kind: Kind, dir: SortDir, nulls: NullOrder, (expr, filter): (bool, bool)) -> PlanSpec {
    let key = if expr {
        Expr::Binary {
            op: BinaryOp::Add,
            left: Box::new(Expr::Column(0)),
            right: Box::new(Expr::Param(2)),
        }
    } else {
        Expr::Column(0)
    };
    let mut param_types = vec![DataType::Int64, DataType::Int64];
    if expr {
        param_types.push(kind.data_type());
    }
    let scan = PlanNode::Scan {
        collection: CollectionId(1),
        projection: vec![FieldId(1), FieldId(2)],
        reverse: false,
        include_meta: false,
    };
    // Keeps two thirds of every batch, so the chunk reaches the sink with an indexed selection.
    let input = if filter {
        let base = param_types.len() as u16;
        param_types.extend([DataType::Int64, DataType::Int64]);
        PlanNode::Filter {
            input: Box::new(scan),
            predicates: vec![Expr::Binary {
                op: BinaryOp::Ne,
                left: Box::new(Expr::Binary {
                    op: BinaryOp::Rem,
                    left: Box::new(Expr::Column(1)),
                    right: Box::new(Expr::Param(base)),
                }),
                right: Box::new(Expr::Param(base + 1)),
            }],
        }
    } else {
        scan
    };
    PlanSpec {
        param_types,
        root: PlanNode::TopK {
            input: Box::new(input),
            keys: vec![SortKeySpec {
                expr: key,
                dir,
                nulls,
            }],
            limit_param: 0,
            offset_param: 1,
        },
    }
}

fn expected(spec: &PlanSpec, data: &Data, kind: Kind, params: &[ParamValue<'_>]) -> Vec<String> {
    let mut host = common::FixtureHost::default();
    host.col_schemas
        .insert(CollectionId(1), vec![FieldId(1), FieldId(2)]);
    host.collections.insert(CollectionId(1), rows(data, kind));
    let got = ReferenceEvaluator::new(&StandardDialect::new(), &host)
        .eval(spec, params, None)
        .unwrap();
    got.iter().map(|r| format!("{r:?}")).collect()
}

/// Bit-packed LSB-first validity of rows `lo..hi`, empty when nothing is NULL.
fn validity(null: &[bool], nullable: bool, lo: usize, hi: usize) -> Vec<u8> {
    if !nullable {
        return Vec::new();
    }
    let mut bits = vec![0u8; (hi - lo).div_ceil(8)];
    for (j, i) in (lo..hi).enumerate() {
        if !null[i] {
            bits[j / 8] |= 1 << (j % 8);
        }
    }
    bits
}

fn run(
    spec: &PlanSpec,
    params: &[ParamValue<'_>],
    data: &Data,
    (kind, nullable): (Kind, bool),
    dialect: Arc<dyn Dialect>,
    budget: usize,
    sink: &mut MemoryRowSink,
) {
    let ids: Vec<i64> = (0..N as i64).collect();
    let valid: Vec<Vec<u8>> = (0..BATCHES)
        .map(|b| validity(&data.null, nullable, b * PER, (b + 1) * PER))
        .collect();
    let batch_cols = |b: usize| {
        let (lo, hi) = (b * PER, (b + 1) * PER);
        let key = match (&data.keys, kind) {
            (Keys::Float(v), _) => ColumnBufferRef::Float64 {
                values: &v[lo..hi],
                validity: &valid[b],
            },
            (Keys::Int(v), Kind::Timestamp) => ColumnBufferRef::Timestamp {
                values: &v[lo..hi],
                validity: &valid[b],
            },
            (Keys::Int(v), _) => ColumnBufferRef::Int64 {
                values: &v[lo..hi],
                validity: &valid[b],
            },
        };
        [
            (FieldId(1), key),
            (
                FieldId(2),
                ColumnBufferRef::Int64 {
                    values: &ids[lo..hi],
                    validity: &[],
                },
            ),
        ]
    };
    let all_cols: Vec<_> = (0..BATCHES).map(batch_cols).collect();
    let eng = engine(kind, nullable, dialect);
    let mut ws = eng.workspace();
    let bytes = common::encode_spec(spec);
    let prep = eng.prepare(&mut ws, &bytes).unwrap();
    let mut run = prep.start_in_workspace(&mut ws, params).unwrap();
    let mut sent = 0;
    let mut input = None;
    for _ in 0..1_000_000 {
        match run.resume(input.take(), budget, sink).unwrap() {
            Step::NeedPage(_) if sent < BATCHES => {
                let cols = &all_cols[sent];
                sent += 1;
                input = Some(ResumeInput::Batch(ColumnBatch {
                    columns: cols,
                    len: PER,
                }));
            }
            Step::NeedPage(_) => {
                input = Some(ResumeInput::DecodedRows {
                    rows: Vec::new(),
                    eof: true,
                });
            }
            Step::Yield => {}
            Step::Done => return,
            other => panic!("unexpected step {other:?}"),
        }
    }
    panic!("did not finish");
}

fn check_case(
    kind: Kind,
    dir: SortDir,
    nulls: NullOrder,
    nullable: bool,
    (expr, filter): (bool, bool),
) {
    let data = make_data(kind, nullable, expr);
    let spec = plan(kind, dir, nulls, (expr, filter));
    let konst = match kind {
        Kind::Float64 => ParamValue::Float64(1.0),
        _ => ParamValue::Int64(1),
    };
    let asked = Arc::new(AtomicU32::new(0));
    let dialects: [Arc<dyn Dialect>; 2] = [
        Arc::new(StandardDialect::new()),
        Arc::new(NoEngineOrder(StandardDialect::new(), asked.clone())),
    ];
    for (limit, offset) in [(0i64, 0i64), (1, 0), (50, 3), (10_000, 0)] {
        let mut params = vec![ParamValue::Int64(limit), ParamValue::Int64(offset)];
        if expr {
            params.push(konst);
        }
        if filter {
            params.extend([ParamValue::Int64(3), ParamValue::Int64(0)]);
        }
        let want = expected(&spec, &data, kind, &params);
        for dialect in &dialects {
            for budget in [7usize, 4096] {
                let mut sink = MemoryRowSink::default();
                run(
                    &spec,
                    &params,
                    &data,
                    (kind, nullable),
                    dialect.clone(),
                    budget,
                    &mut sink,
                );
                let got: Vec<String> = sink.rows.iter().map(|r| format!("{r:?}")).collect();
                assert_eq!(
                    got, want,
                    "{kind:?} {dir:?} {nulls:?} nullable={nullable} expr={expr} filter={filter} limit={limit} offset={offset} budget={budget}"
                );
            }
            for every in [1usize, 37] {
                let mut sink = MemoryRowSink::with_yield_every(every);
                run(
                    &spec,
                    &params,
                    &data,
                    (kind, nullable),
                    dialect.clone(),
                    4096,
                    &mut sink,
                );
                let got: Vec<String> = sink.rows.iter().map(|r| format!("{r:?}")).collect();
                assert_eq!(
                    got, want,
                    "{kind:?} {dir:?} {nulls:?} nullable={nullable} expr={expr} filter={filter} limit={limit} offset={offset} sink full every {every}"
                );
            }
        }
    }
    asked_about(kind, &asked);
}

/// With the dialect declining, the engine must have asked about the key's type.
fn asked_about(kind: Kind, asked: &AtomicU32) {
    assert!(
        asked.load(AtomicOrdering::Relaxed) & kind.ask_bit() != 0,
        "{kind:?}: the engine never asked the dialect about the key type"
    );
}

fn check_kind(kind: Kind) {
    for dir in [SortDir::Asc, SortDir::Desc] {
        for nulls in [NullOrder::NullsFirst, NullOrder::NullsLast] {
            for nullable in [false, true] {
                for filter in [false, true] {
                    check_case(kind, dir, nulls, nullable, (false, filter));
                    if kind != Kind::Timestamp {
                        check_case(kind, dir, nulls, nullable, (true, filter));
                    }
                }
            }
        }
    }
}

#[test]
fn int64_key_matches_reference() {
    check_kind(Kind::Int64);
}

#[test]
fn float64_key_matches_reference() {
    check_kind(Kind::Float64);
}

#[test]
fn timestamp_key_matches_reference() {
    check_kind(Kind::Timestamp);
}
