//! Regression: a `Project` that forwards an input column as a plain `Column(c)` and reads `c`
//! again in the same projection (a duplicate, arithmetic, a compare, `IsNull`) must still see
//! `c`. The forwarded column used to be moved out of the input chunk while the expressions were
//! still being walked, so a later reader saw an empty column: NULL or a wrong boolean on the
//! scalar row loop, a missed "division by zero", or a slice panic on the SIMD paths. Both
//! `ColumnBatch` and decoded-row input are checked against the reference evaluator.
mod common;

use std::sync::Arc;

use sagax::{
    BinaryOp, CacheConfig, CollectionId, CollectionSchema, DataType, Engine, Expr, FieldId,
    FieldSchema, LayoutRegistry, MemoryCatalog, MemoryRowSink, ParamValue, PlanNode, PlanSpec,
    ReferenceEvaluator, ResumeInput, ScalarValue, StandardDialect, Step, UnaryOp,
};
use sagax_data::{ColumnBatch, ColumnBufferRef};

/// The `partials` collection of the N-thread group-by final step: `dept`, `cnt`, `sum`.
const PARTIALS: CollectionId = CollectionId(7);
const FIELDS: [FieldId; 3] = [FieldId(0), FieldId(1), FieldId(2)];

/// The `labels` collection: a String `s` and an Int64 `n`.
const LABELS: CollectionId = CollectionId(8);

type Rows = Vec<Vec<ScalarValue>>;

fn engine() -> Engine {
    let mut catalog = MemoryCatalog::new(1);
    let field = |id: u32, name: &str, data_type| FieldSchema {
        id: FieldId(id),
        name: name.to_owned(),
        data_type,
        nullable: false,
    };
    catalog.insert_collection(CollectionSchema {
        id: PARTIALS,
        name: "partials".to_owned(),
        fields: vec![
            field(0, "dept", DataType::Int64),
            field(1, "cnt", DataType::Int64),
            field(2, "sum", DataType::Float64),
        ],
    });
    catalog.insert_collection(CollectionSchema {
        id: LABELS,
        name: "labels".to_owned(),
        fields: vec![
            field(0, "s", DataType::String),
            field(1, "n", DataType::Int64),
        ],
    });
    Engine::builder()
        .catalog(Arc::new(catalog) as Arc<dyn sagax::Catalog>)
        .dialect(Arc::new(StandardDialect::new()) as Arc<dyn sagax::Dialect>)
        .layouts(Arc::new(LayoutRegistry::new()))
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

fn col(c: u16) -> Expr {
    Expr::Column(c)
}

fn bin(op: BinaryOp, l: u16, r: u16) -> Expr {
    Expr::Binary {
        op,
        left: Box::new(col(l)),
        right: Box::new(col(r)),
    }
}

/// `Project(Scan partials; exprs)`.
fn spec(exprs: Vec<Expr>) -> PlanSpec {
    spec_over(PARTIALS, &FIELDS, vec![], exprs)
}

fn spec_over(
    collection: CollectionId,
    fields: &[FieldId],
    param_types: Vec<DataType>,
    exprs: Vec<Expr>,
) -> PlanSpec {
    PlanSpec {
        param_types,
        root: PlanNode::Project {
            input: Box::new(PlanNode::Scan {
                collection,
                projection: fields.to_vec(),
                reverse: false,
                include_meta: false,
            }),
            exprs,
        },
    }
}

/// The group-by final shape: forward every input column, then one computed column.
fn forward_all_then(expr: Expr) -> PlanSpec {
    spec(vec![col(0), col(1), col(2), expr])
}

fn rows(data: &[(i64, i64, f64)]) -> Rows {
    data.iter()
        .map(|&(d, c, s)| {
            vec![
                ScalarValue::Int64(d),
                ScalarValue::Int64(c),
                ScalarValue::Float64(s),
            ]
        })
        .collect()
}

/// Partials with no zero count; `sum` covers a negative value and a zero.
fn partials() -> Rows {
    rows(&[(1, 4, 10.0), (2, 5, 7.5), (3, 8, -2.0), (4, 3, 0.0)])
}

fn reference(spec: &PlanSpec, rows: &[Vec<ScalarValue>]) -> sagax::Result<Rows> {
    reference_in(spec, PARTIALS, &FIELDS, rows, &[])
}

fn reference_in(
    spec: &PlanSpec,
    collection: CollectionId,
    fields: &[FieldId],
    rows: &[Vec<ScalarValue>],
    params: &[ParamValue<'_>],
) -> sagax::Result<Rows> {
    let mut host = common::FixtureHost::default();
    host.col_schemas.insert(collection, fields.to_vec());
    host.collections.insert(collection, rows.to_vec());
    ReferenceEvaluator::new(&StandardDialect::new(), &host).eval(spec, params, None)
}

fn column<T>(rows: &[Vec<ScalarValue>], i: usize, f: impl Fn(&ScalarValue) -> T) -> Vec<T> {
    rows.iter().map(|r| f(&r[i])).collect()
}

/// Run `spec` with `rows` lent as one columnar `ResumeInput::Batch`.
fn run_batch(spec: &PlanSpec, rows: &[Vec<ScalarValue>]) -> sagax::Result<Rows> {
    let int = |v: &ScalarValue| match v {
        ScalarValue::Int64(x) => *x,
        other => panic!("fixture: expected Int64, got {other:?}"),
    };
    let (dept, cnt) = (column(rows, 0, int), column(rows, 1, int));
    let sum = column(rows, 2, |v| match v {
        ScalarValue::Float64(x) => *x,
        other => panic!("fixture: expected Float64, got {other:?}"),
    });
    let cols = [
        (
            FIELDS[0],
            ColumnBufferRef::Int64 {
                values: &dept,
                validity: &[],
            },
        ),
        (
            FIELDS[1],
            ColumnBufferRef::Int64 {
                values: &cnt,
                validity: &[],
            },
        ),
        (
            FIELDS[2],
            ColumnBufferRef::Float64 {
                values: &sum,
                validity: &[],
            },
        ),
    ];
    run_batch_cols(spec, &cols, rows.len(), &[])
}

/// Run `spec` with prebuilt lent columns as one columnar `ResumeInput::Batch`.
fn run_batch_cols(
    spec: &PlanSpec,
    cols: &[(FieldId, ColumnBufferRef<'_>)],
    len: usize,
    params: &[ParamValue<'_>],
) -> sagax::Result<Rows> {
    let eng = engine();
    let mut ws = eng.workspace();
    let bytes = common::encode_spec(spec);
    let prep = eng.prepare(&mut ws, &bytes)?;
    let mut run = prep.start_in_workspace(&mut ws, params)?;
    let mut sink = MemoryRowSink::default();
    let mut sent = false;
    // The batch stays with the host and is passed on every call until the next request.
    let mut current: Option<ColumnBatch<'_>> = None;
    let mut answer = None;
    loop {
        let input = answer.take().or_else(|| current.map(ResumeInput::Batch));
        match run.resume(input, 256, &mut sink)? {
            Step::NeedPage(_) => {
                if sent {
                    current = None;
                    answer = Some(ResumeInput::DecodedRows {
                        rows: Vec::new(),
                        eof: true,
                    });
                } else {
                    sent = true;
                    current = Some(ColumnBatch { columns: cols, len });
                }
            }
            Step::Yield => {}
            Step::Done => return Ok(sink.rows),
            other => panic!("unexpected step: {other:?}"),
        }
    }
}

/// Run `spec` with `rows` handed over as `ResumeInput::DecodedRows`.
fn run_rows(spec: &PlanSpec, rows: &[Vec<ScalarValue>]) -> sagax::Result<Rows> {
    run_rows_with(spec, rows, &[])
}

fn run_rows_with(
    spec: &PlanSpec,
    rows: &[Vec<ScalarValue>],
    params: &[ParamValue<'_>],
) -> sagax::Result<Rows> {
    let eng = engine();
    let mut ws = eng.workspace();
    let bytes = common::encode_spec(spec);
    let prep = eng.prepare(&mut ws, &bytes)?;
    let mut run = prep.start_in_workspace(&mut ws, params)?;
    let mut sink = MemoryRowSink::default();
    let mut input = None;
    loop {
        match run.resume(input.take(), 256, &mut sink)? {
            Step::NeedPage(req) => {
                let page = if req.cursor == 0 {
                    rows.to_vec()
                } else {
                    Vec::new()
                };
                input = Some(ResumeInput::DecodedRows {
                    rows: page,
                    eof: true,
                });
            }
            Step::Yield => {}
            Step::Done => return Ok(sink.rows),
            other => panic!("unexpected step: {other:?}"),
        }
    }
}

/// Bit-exact row equality, so a NaN result compares equal to itself.
fn same(a: &Rows, b: &Rows) -> bool {
    let cell = |x: &ScalarValue, y: &ScalarValue| match (x, y) {
        (ScalarValue::Float64(p), ScalarValue::Float64(q)) => p.to_bits() == q.to_bits(),
        _ => x == y,
    };
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(r, s)| r.len() == s.len() && r.iter().zip(s).all(|(x, y)| cell(x, y)))
}

/// Both input paths must return exactly what the reference evaluator returns.
fn assert_matches_reference(spec: &PlanSpec, rows: &[Vec<ScalarValue>]) {
    let expected = reference(spec, rows).expect("reference eval");
    check_paths(&expected, run_batch(spec, rows), run_rows(spec, rows));
}

fn check_paths(expected: &Rows, batch: sagax::Result<Rows>, decoded: sagax::Result<Rows>) {
    let ok = |got: &sagax::Result<Rows>| got.as_ref().is_ok_and(|g| same(g, expected));
    assert!(
        ok(&batch) && ok(&decoded),
        "engine diverged from reference\n  expected:    {expected:?}\n  ColumnBatch: {batch:?}\n  DecodedRows: {decoded:?}"
    );
}

#[test]
fn forwarded_cols_then_div_float64_by_int64() {
    assert_matches_reference(&forward_all_then(bin(BinaryOp::Div, 2, 1)), &partials());
}

#[test]
fn forwarded_cols_then_div_float64_by_float64() {
    assert_matches_reference(&forward_all_then(bin(BinaryOp::Div, 2, 2)), &partials());
}

#[test]
fn forwarded_cols_then_add_float64_int64() {
    assert_matches_reference(&forward_all_then(bin(BinaryOp::Add, 2, 1)), &partials());
}

#[test]
fn forwarded_cols_then_div_int64_by_int64() {
    assert_matches_reference(&forward_all_then(bin(BinaryOp::Div, 0, 1)), &partials());
}

/// `BinaryOp::Div` is checked for `Int64` (sagax-plan ir.rs), so a zero divisor fails the run
/// with "division by zero", never a NULL cell. Both input paths must return that error.
#[test]
fn forwarded_cols_then_div_int64_by_zero_is_an_error() {
    let spec = forward_all_then(bin(BinaryOp::Div, 0, 1));
    let data = rows(&[(1, 4, 10.0), (2, 0, 7.5), (3, 8, -2.0)]);
    let expected = reference(&spec, &data).expect_err("reference must reject a zero divisor");
    assert!(
        expected.to_string().contains("division by zero"),
        "{expected}"
    );
    for (path, got) in [
        ("ColumnBatch", run_batch(&spec, &data)),
        ("DecodedRows", run_rows(&spec, &data)),
    ] {
        match got {
            Err(e) => assert!(e.to_string().contains("division by zero"), "{path}: {e}"),
            Ok(rows) => panic!("{path}: expected a division by zero error, got {rows:?}"),
        }
    }
}

/// Control: the same expressions without a forwarded column already match.
#[test]
fn computed_only_projection_matches() {
    let spec = spec(vec![
        bin(BinaryOp::Div, 2, 1),
        bin(BinaryOp::Div, 2, 2),
        bin(BinaryOp::Add, 2, 1),
        bin(BinaryOp::Div, 0, 1),
    ]);
    assert_matches_reference(&spec, &partials());
}

/// Sibling: the same column forwarded twice.
#[test]
fn same_column_forwarded_twice() {
    assert_matches_reference(&spec(vec![col(0), col(0)]), &partials());
}

/// Sibling: a unary over a forwarded column returns a wrong non-NULL value (`true`).
#[test]
fn forwarded_col_then_is_null_of_it() {
    let is_null = Expr::Unary {
        op: UnaryOp::IsNull,
        expr: Box::new(col(0)),
    };
    assert_matches_reference(&spec(vec![col(0), is_null]), &partials());
}

/// Sibling: the Float64 SIMD arithmetic path slices the emptied column and panics.
#[test]
fn forwarded_cols_then_mul_float64_float64() {
    assert_matches_reference(&forward_all_then(bin(BinaryOp::Mul, 2, 2)), &partials());
}

/// Sibling: the fused column-vs-column compare SIMD path slices the emptied column and panics.
#[test]
fn forwarded_col_then_lt_int64_int64() {
    assert_matches_reference(&spec(vec![col(0), bin(BinaryOp::Lt, 0, 1)]), &partials());
}

/// `[Col0, Add(Col0, Col1)]` on Int64.
#[test]
fn forwarded_col_then_add_int64_int64() {
    assert_matches_reference(&spec(vec![col(0), bin(BinaryOp::Add, 0, 1)]), &partials());
}

/// `[Col0, Gt(Col0, Param0)]`: a compare against a parameter reads the forwarded column.
#[test]
fn forwarded_col_then_gt_param() {
    let spec = spec_over(
        PARTIALS,
        &FIELDS,
        vec![DataType::Int64],
        vec![
            col(0),
            Expr::Binary {
                op: BinaryOp::Gt,
                left: Box::new(col(0)),
                right: Box::new(Expr::Param(0)),
            },
        ],
    );
    let data = partials();
    let params = [ParamValue::Int64(2)];
    let expected = reference_in(&spec, PARTIALS, &FIELDS, &data, &params).expect("reference eval");
    let dept = column(&data, 0, |v| match v {
        ScalarValue::Int64(x) => *x,
        other => panic!("fixture: expected Int64, got {other:?}"),
    });
    let cnt = column(&data, 1, |v| match v {
        ScalarValue::Int64(x) => *x,
        other => panic!("fixture: expected Int64, got {other:?}"),
    });
    let sum = column(&data, 2, |v| match v {
        ScalarValue::Float64(x) => *x,
        other => panic!("fixture: expected Float64, got {other:?}"),
    });
    let cols = [
        (
            FIELDS[0],
            ColumnBufferRef::Int64 {
                values: &dept,
                validity: &[],
            },
        ),
        (
            FIELDS[1],
            ColumnBufferRef::Int64 {
                values: &cnt,
                validity: &[],
            },
        ),
        (
            FIELDS[2],
            ColumnBufferRef::Float64 {
                values: &sum,
                validity: &[],
            },
        ),
    ];
    check_paths(
        &expected,
        run_batch_cols(&spec, &cols, data.len(), &params),
        run_rows_with(&spec, &data, &params),
    );
}

/// A String column forwarded, then compared with `Eq(Col, 'x')`, beside a numeric column.
#[test]
fn forwarded_string_col_then_eq_literal() {
    let label_fields = [FieldId(0), FieldId(1)];
    let spec = spec_over(
        LABELS,
        &label_fields,
        vec![DataType::String],
        vec![
            col(0),
            Expr::Binary {
                op: BinaryOp::Eq,
                left: Box::new(col(0)),
                right: Box::new(Expr::Param(0)),
            },
            col(1),
        ],
    );
    let names = ["x", "yy", "x", "zzz"];
    let data: Rows = names
        .iter()
        .zip(1i64..)
        .map(|(s, n)| vec![ScalarValue::String((*s).to_owned()), ScalarValue::Int64(n)])
        .collect();
    let params = [ParamValue::String("x")];
    let expected =
        reference_in(&spec, LABELS, &label_fields, &data, &params).expect("reference eval");
    let mut offsets = vec![0i32];
    let mut bytes = Vec::new();
    for s in names {
        bytes.extend_from_slice(s.as_bytes());
        offsets.push(bytes.len() as i32);
    }
    let ns: Vec<i64> = (1..=names.len() as i64).collect();
    let cols = [
        (
            label_fields[0],
            ColumnBufferRef::Utf8 {
                offsets: &offsets,
                data: &bytes,
                validity: &[],
            },
        ),
        (
            label_fields[1],
            ColumnBufferRef::Int64 {
                values: &ns,
                validity: &[],
            },
        ),
    ];
    check_paths(
        &expected,
        run_batch_cols(&spec, &cols, data.len(), &params),
        run_rows_with(&spec, &data, &params),
    );
}
