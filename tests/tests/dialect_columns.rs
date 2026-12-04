//! A dialect function in vector form, `Dialect::eval_columns`, answers what the scalar function
//! answers row by row for the selected rows: through the provided default (a host with only
//! `eval_scalar`, a host with `eval_vector`), through a host override, and through the standard
//! dialect's in-place functions over String, Int64, Timestamp and Json columns.

use core::sync::atomic::{AtomicUsize, Ordering};

use sagax_core::types::{CostClass, JsonValue};
use sagax_core::vector::{
    ArgVec, BitsRef, ByteArena, ColRef, OutSlots, OutVec, ScalarScratch, Sel, StringView,
};
use sagax_core::{
    DataType, Dialect, Digest32, FuncId, FuncMeta, ParamValue, Result, ScalarValue,
    StandardDialect, std_func,
};

/// Byte blocks that live as long as the test.
#[derive(Default)]
struct Blocks(Vec<Box<[u8]>>);

impl ByteArena for Blocks {
    fn next_block(&mut self, at_least: usize) -> Result<(*mut u8, usize)> {
        let mut b = vec![0u8; at_least.max(256)].into_boxed_slice();
        let (ptr, len) = (b.as_mut_ptr(), b.len());
        self.0.push(b);
        Ok((ptr, len))
    }
}

const DOUBLE_PLUS_ONE: FuncId = FuncId(100);

fn meta() -> FuncMeta {
    FuncMeta {
        id: DOUBLE_PLUS_ONE,
        name: "double_plus_one".to_owned(),
        arg_types: vec![DataType::Int64],
        return_type: DataType::Int64,
        cost: CostClass::Cheap,
        fallible: false,
        strict_null: true,
    }
}

fn double_plus_one(args: &[ScalarValue]) -> Result<ScalarValue> {
    match args[0] {
        ScalarValue::Int64(x) => Ok(ScalarValue::Int64(x.wrapping_mul(2).wrapping_add(1))),
        ScalarValue::Null => Ok(ScalarValue::Null),
        ref other => Err(sagax_core::SagaxError::Execution(format!(
            "bad arg {other:?}"
        ))),
    }
}

/// A host with only the single-value function.
struct ScalarOnly(FuncMeta);
impl Dialect for ScalarOnly {
    fn digest(&self) -> Digest32 {
        Digest32([1; 32])
    }
    fn function_meta(&self, _: FuncId) -> Option<&FuncMeta> {
        Some(&self.0)
    }
    fn eval_scalar(&self, _: FuncId, args: &[ScalarValue]) -> Result<ScalarValue> {
        double_plus_one(args)
    }
}

/// A host that overrides `eval_vector` and counts its calls.
struct VectorHost(FuncMeta, AtomicUsize);
impl Dialect for VectorHost {
    fn digest(&self) -> Digest32 {
        Digest32([2; 32])
    }
    fn function_meta(&self, _: FuncId) -> Option<&FuncMeta> {
        Some(&self.0)
    }
    fn eval_scalar(&self, _: FuncId, args: &[ScalarValue]) -> Result<ScalarValue> {
        double_plus_one(args)
    }
    fn eval_vector(
        &self,
        _: FuncId,
        cols: &[&[ScalarValue]],
        row_count: usize,
        selection: Option<&[u16]>,
        out: &mut Vec<ScalarValue>,
    ) -> Result<()> {
        self.1.fetch_add(1, Ordering::Relaxed);
        out.clear();
        out.resize(row_count, ScalarValue::Null);
        for &r in selection.unwrap_or(&[]) {
            let r = r as usize;
            out[r] = if cols[0][r].is_null() {
                ScalarValue::Null
            } else {
                double_plus_one(&[cols[0][r].clone()])?
            };
        }
        Ok(())
    }
}

/// A host that overrides `eval_columns` and writes in place.
struct ColumnsHost(FuncMeta);
impl Dialect for ColumnsHost {
    fn digest(&self) -> Digest32 {
        Digest32([3; 32])
    }
    fn function_meta(&self, _: FuncId) -> Option<&FuncMeta> {
        Some(&self.0)
    }
    fn eval_scalar(&self, _: FuncId, args: &[ScalarValue]) -> Result<ScalarValue> {
        double_plus_one(args)
    }
    fn eval_columns(
        &self,
        _: FuncId,
        args: &[ArgVec<'_>],
        sel: Sel<'_>,
        out: &mut OutVec<'_>,
        scratch: &mut ScalarScratch,
    ) -> Result<()> {
        for &r in scratch.rows_of(sel, out.rows()) {
            match args[0].param_at(r as usize)? {
                ParamValue::Int64(x) => {
                    out.set_i64(r as usize, x.wrapping_mul(2).wrapping_add(1))?
                }
                _ => out.set_null(r as usize)?,
            }
        }
        Ok(())
    }
}

/// Valid bits at bit offset 0, one byte buffer.
fn valid_bytes(flags: &[bool]) -> Vec<u8> {
    let mut b = vec![0u8; flags.len().div_ceil(8)];
    for (i, &f) in flags.iter().enumerate() {
        if f {
            b[i / 8] |= 1 << (i % 8);
        }
    }
    b
}

/// The selections the engine hands over, in every form, as `(rows, words)`.
fn selections(n: usize) -> Vec<Vec<u16>> {
    vec![
        (0..n as u16).collect(),
        Vec::new(),
        (0..n as u16).filter(|r| r % 3 == 0).collect(),
        (0..n as u16).filter(|r| r % 7 != 0 && *r > 64).collect(),
    ]
}

fn words_of(rows: &[u16], n: usize) -> Vec<u64> {
    let mut w = vec![0u64; n.div_ceil(64)];
    rows.iter()
        .for_each(|&r| w[r as usize / 64] |= 1 << (r % 64));
    w
}

/// Run `eval_columns` into typed slots of `ty` and read the rows back as values.
fn run(
    d: &dyn Dialect,
    id: FuncId,
    args: &[ArgVec<'_>],
    sel: Sel<'_>,
    ty: &DataType,
    n: usize,
) -> Result<Vec<ScalarValue>> {
    let words = n.div_ceil(64);
    let mut valid = vec![0u64; words];
    let mut arena = Blocks::default();
    let mut scratch = ScalarScratch::default();
    let (mut i, mut f, mut b, mut s) = (
        vec![0i64; n],
        vec![0f64; n],
        vec![0u64; words],
        vec![StringView::default(); n],
    );
    {
        let slots = match ty {
            DataType::Int64 => OutSlots::Int64(&mut i),
            DataType::Timestamp => OutSlots::Timestamp(&mut i),
            DataType::Float64 => OutSlots::Float64(&mut f),
            DataType::Bool => OutSlots::Bool(&mut b),
            _ => OutSlots::Str(&mut s),
        };
        let mut out = OutVec::new(slots, &mut valid, &mut arena).with_rows(n);
        d.eval_columns(id, args, sel, &mut out, &mut scratch)?;
    }
    Ok((0..n)
        .map(|r| {
            if valid[r / 64] >> (r % 64) & 1 == 0 {
                return ScalarValue::Null;
            }
            match ty {
                DataType::Int64 => ScalarValue::Int64(i[r]),
                DataType::Timestamp => ScalarValue::Timestamp(i[r]),
                DataType::Float64 => ScalarValue::Float64(f[r]),
                DataType::Bool => ScalarValue::Bool(b[r / 64] >> (r % 64) & 1 == 1),
                // SAFETY: the views point into `arena` blocks or inline.
                _ => ScalarValue::String(
                    String::from_utf8(unsafe { s[r].as_bytes() }.to_vec()).unwrap(),
                ),
            }
        })
        .collect())
}

/// The scalar function over the selected rows, NULL elsewhere.
fn expected(
    d: &dyn Dialect,
    id: FuncId,
    args: &[ArgVec<'_>],
    rows: &[u16],
    n: usize,
) -> Result<Vec<ScalarValue>> {
    let mut want = vec![ScalarValue::Null; n];
    for &r in rows {
        let vals = args
            .iter()
            .map(|a| a.value_at(r as usize))
            .collect::<Result<Vec<_>>>()?;
        want[r as usize] = d.eval_scalar(id, &vals)?;
    }
    Ok(want)
}

fn check(d: &dyn Dialect, id: FuncId, args: &[ArgVec<'_>], ty: &DataType, n: usize, tag: &str) {
    for rows in selections(n) {
        let words = words_of(&rows, n);
        let want = expected(d, id, args, &rows, n);
        for sel in [Sel::Idx(&rows), Sel::Bits(&words, n as u32)] {
            let got = run(d, id, args, sel, ty, n);
            match (&want, &got) {
                (Ok(w), Ok(g)) => assert_eq!(w, g, "{tag} sel {}", rows.len()),
                (Err(_), Err(_)) => {}
                (w, g) => panic!("{tag}: expected {w:?}, got {g:?}"),
            }
        }
    }
}

const N: usize = 200;

fn ints() -> (Vec<i64>, Vec<u8>) {
    let v: Vec<i64> = (0..N as i64).map(|i| i * 37 - 1000).collect();
    let flags: Vec<bool> = (0..N).map(|i| i % 5 != 2).collect();
    (v, valid_bytes(&flags))
}

#[test]
fn a_host_with_only_eval_scalar_is_served_by_the_default() {
    let (v, bytes) = ints();
    let valid = BitsRef::from_bytes(&bytes, 0, N as u32).unwrap();
    check(
        &ScalarOnly(meta()),
        DOUBLE_PLUS_ONE,
        &[ArgVec::Col(ColRef::Int64(&v, valid))],
        &DataType::Int64,
        N,
        "scalar host",
    );
}

#[test]
fn a_host_with_eval_vector_gets_one_call_per_chunk() {
    let (v, bytes) = ints();
    let valid = BitsRef::from_bytes(&bytes, 0, N as u32).unwrap();
    let host = VectorHost(meta(), AtomicUsize::new(0));
    let args = [ArgVec::Col(ColRef::Int64(&v, valid))];
    let rows: Vec<u16> = (0..N as u16).filter(|r| r % 3 == 0).collect();
    let got = run(
        &host,
        DOUBLE_PLUS_ONE,
        &args,
        Sel::Idx(&rows),
        &DataType::Int64,
        N,
    )
    .unwrap();
    assert_eq!(host.1.load(Ordering::Relaxed), 1);
    assert_eq!(
        got,
        expected(&host, DOUBLE_PLUS_ONE, &args, &rows, N).unwrap()
    );
    check(
        &host,
        DOUBLE_PLUS_ONE,
        &args,
        &DataType::Int64,
        N,
        "vector host",
    );
}

#[test]
fn a_host_override_writes_in_place() {
    let (v, bytes) = ints();
    let valid = BitsRef::from_bytes(&bytes, 0, N as u32).unwrap();
    check(
        &ColumnsHost(meta()),
        DOUBLE_PLUS_ONE,
        &[ArgVec::Col(ColRef::Int64(&v, valid))],
        &DataType::Int64,
        N,
        "columns host",
    );
}

#[test]
fn a_column_that_does_not_cover_the_chunk_is_refused() {
    let v = [1i64, 2];
    let valid = BitsRef::all_ones(2);
    let r = run(
        &ScalarOnly(meta()),
        DOUBLE_PLUS_ONE,
        &[ArgVec::Col(ColRef::Int64(&v, valid))],
        Sel::All(5),
        &DataType::Int64,
        5,
    );
    assert!(r.is_err());
}

fn texts() -> (Vec<String>, Vec<u8>) {
    let words = [
        "",
        "abc",
        "ABC",
        "straße",
        "İstanbul",
        "a-long-text-past-the-inline-limit",
        "mIxEd CaSe 12",
        "日本語",
    ];
    let v: Vec<String> = (0..N)
        .map(|i| format!("{}{}", words[i % words.len()], i % 3))
        .collect();
    let flags: Vec<bool> = (0..N).map(|i| i % 6 != 4).collect();
    (v, valid_bytes(&flags))
}

#[test]
fn the_standard_dialect_text_functions_equal_the_scalar_functions() {
    let d = StandardDialect::new();
    let (t, bytes) = texts();
    let valid = BitsRef::from_bytes(&bytes, 0, N as u32).unwrap();
    // SAFETY: `t` outlives every view and is not modified.
    let views: Vec<StringView> = t
        .iter()
        .map(|s| unsafe { StringView::from_borrowed(s.as_bytes()) })
        .collect();
    let col = ArgVec::Col(ColRef::Str(&views, valid));
    check(
        &d,
        std_func::STR_LEN,
        &[col],
        &DataType::Int64,
        N,
        "str_len",
    );
    check(
        &d,
        std_func::STR_LOWER,
        &[col],
        &DataType::String,
        N,
        "str_lower",
    );
    check(
        &d,
        std_func::STR_UPPER,
        &[col],
        &DataType::String,
        N,
        "str_upper",
    );
    check(
        &d,
        std_func::STR_CONCAT,
        &[col, col],
        &DataType::String,
        N,
        "str_concat col col",
    );
    check(
        &d,
        std_func::STR_CONCAT,
        &[
            col,
            ArgVec::Param(ParamValue::String("-suffix-past-twelve-bytes")),
        ],
        &DataType::String,
        N,
        "str_concat col arg",
    );
    check(
        &d,
        std_func::STR_CONCAT,
        &[col, ArgVec::Param(ParamValue::Null)],
        &DataType::String,
        N,
        "str_concat null",
    );
}

#[test]
fn the_standard_dialect_numeric_functions_equal_the_scalar_functions() {
    let d = StandardDialect::new();
    let (v, bytes) = ints();
    let valid = BitsRef::from_bytes(&bytes, 0, N as u32).unwrap();
    let col = ArgVec::Col(ColRef::Int64(&v, valid));
    check(
        &d,
        std_func::ABS_I64,
        &[col],
        &DataType::Int64,
        N,
        "abs_i64",
    );
    let floats: Vec<f64> = v.iter().map(|&x| x as f64 * -0.5).collect();
    check(
        &d,
        std_func::ABS_F64,
        &[ArgVec::Col(ColRef::Float64(&floats, valid))],
        &DataType::Float64,
        N,
        "abs_f64",
    );
    check(
        &d,
        std_func::COALESCE_I64,
        &[col, ArgVec::Param(ParamValue::Int64(7))],
        &DataType::Int64,
        N,
        "coalesce arg",
    );
    check(
        &d,
        std_func::COALESCE_I64,
        &[col, col],
        &DataType::Int64,
        N,
        "coalesce col",
    );
    check(
        &d,
        std_func::CHECKED_DIV_I64,
        &[col, ArgVec::Param(ParamValue::Int64(3))],
        &DataType::Int64,
        N,
        "checked_div",
    );
    // A zero divisor and an overflow fail in the same rows with an error.
    check(
        &d,
        std_func::CHECKED_DIV_I64,
        &[col, ArgVec::Param(ParamValue::Int64(0))],
        &DataType::Int64,
        N,
        "div by zero",
    );
    let min = [i64::MIN; N];
    check(
        &d,
        std_func::ABS_I64,
        &[ArgVec::Col(ColRef::Int64(
            &min,
            BitsRef::all_ones(N as u32),
        ))],
        &DataType::Int64,
        N,
        "abs overflow",
    );
    let ts = ArgVec::Col(ColRef::Timestamp(&v, valid));
    check(
        &d,
        std_func::TIME_BUCKET,
        &[ts, ArgVec::Param(ParamValue::Int64(60))],
        &DataType::Timestamp,
        N,
        "time_bucket",
    );
    check(
        &d,
        std_func::TIME_BUCKET,
        &[ts, ArgVec::Param(ParamValue::Int64(0))],
        &DataType::Timestamp,
        N,
        "time_bucket zero",
    );
}

#[test]
fn strict_equality_of_json_columns_equals_the_scalar_function() {
    let d = StandardDialect::new();
    let docs: Vec<JsonValue> = (0..N)
        .map(|i| JsonValue::object(vec![("k".to_owned(), JsonValue::Int((i % 4) as i64))]))
        .collect();
    let flags: Vec<bool> = (0..N).map(|i| i % 9 != 1).collect();
    let bytes = valid_bytes(&flags);
    let valid = BitsRef::from_bytes(&bytes, 0, N as u32).unwrap();
    let a = ArgVec::Col(ColRef::Json(&docs, valid));
    let one = JsonValue::object(vec![("k".to_owned(), JsonValue::Int(1))]);
    check(
        &d,
        std_func::STRICT_EQ_JSON,
        &[a, a],
        &DataType::Bool,
        N,
        "json col col",
    );
    check(
        &d,
        std_func::STRICT_EQ_JSON,
        &[a, ArgVec::Param(ParamValue::Json(&one))],
        &DataType::Bool,
        N,
        "json col arg",
    );
}
