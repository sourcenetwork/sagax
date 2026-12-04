//! Host semantics plug (`Dialect`), standard dialect implementation, and scalar-to-vector adapter.

use core::cmp::Ordering;
use core::fmt;
use std::sync::Arc;

use rapidhash::RapidHashMap;

use super::sort_key::{KeyWriter, default_encode_sort_key};
use crate::error::{Result, SagaxError};
use crate::types::{
    CostClass, DataType, Digest32, FuncId, NullOrder, ParamValue, ScalarValue, SortDir,
    canon_f64_cmp, cmp_i64_f64,
};
use crate::vector::{ArgVec, OutVec, ScalarScratch, Sel};

/// Metadata describing a host dialect scalar/vector function.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FuncMeta {
    /// Function identifier.
    pub id: FuncId,
    /// Human-readable function name.
    pub name: String,
    /// Expected argument types.
    pub arg_types: Vec<DataType>,
    /// Return value type.
    pub return_type: DataType,
    /// Cost hint for adaptive predicate reordering.
    pub cost: CostClass,
    /// True if evaluating this function on a row can fail with an execution error (prevents reordering across it).
    pub fallible: bool,
    /// True if null on any argument automatically propagates null without calling the function.
    pub strict_null: bool,
}

/// Type alias for custom registered scalar dialect functions.
pub type CustomScalarFn = Arc<dyn Fn(&[ScalarValue]) -> Result<ScalarValue> + Send + Sync>;

/// Host semantics plug defining scalar/vector functions, null/coercion rules, ordering, and sort-key encoding.
pub trait Dialect: Send + Sync {
    /// Digest uniquely identifying this dialect's version and semantics.
    fn digest(&self) -> Digest32;

    /// Lookup signature and properties of function `id`.
    fn function_meta(&self, id: FuncId) -> Option<&FuncMeta>;

    /// Evaluate a dialect function on one row of arguments.
    fn eval_scalar(&self, id: FuncId, args: &[ScalarValue]) -> Result<ScalarValue>;

    /// Evaluate a dialect function over a columnar chunk and optional selection indices.
    ///
    /// `cols` contains one slice per function argument with length `row_count`.
    /// When `selection` is `Some(indices)`, only the selected row indices need evaluation.
    fn eval_vector(
        &self,
        id: FuncId,
        cols: &[&[ScalarValue]],
        row_count: usize,
        selection: Option<&[u16]>,
        out: &mut Vec<ScalarValue>,
    ) -> Result<()> {
        out.clear();
        out.resize(row_count, ScalarValue::Null);
        let arity = cols.len();
        let mut arg_buf = vec![ScalarValue::Null; arity];
        match selection {
            Some(indices) => {
                for &row_u16 in indices {
                    let row = row_u16 as usize;
                    if row >= row_count {
                        continue;
                    }
                    for (a, col) in cols.iter().enumerate() {
                        arg_buf[a] = col.get(row).cloned().unwrap_or(ScalarValue::Null);
                    }
                    out[row] = self.eval_scalar(id, &arg_buf)?;
                }
            }
            None => {
                for (row, out_slot) in out.iter_mut().enumerate().take(row_count) {
                    for (a, col) in cols.iter().enumerate() {
                        arg_buf[a] = col.get(row).cloned().unwrap_or(ScalarValue::Null);
                    }
                    *out_slot = self.eval_scalar(id, &arg_buf)?;
                }
            }
        }
        Ok(())
    }

    /// Compare two values according to dialect ordering rules.
    ///
    /// Must be a total preorder. A dialect that overrides this or [`Dialect::encode_sort_key`]
    /// must keep both consistent: the encoding is prefix-free, its byte order equals
    /// [`sort_cmp_column`](super::sort_key::sort_cmp_column) under any direction and null
    /// placement, and the encoder stops as soon as the writer is full.
    fn compare(&self, a: ParamValue<'_>, b: ParamValue<'_>) -> Ordering {
        a.total_cmp(&b)
    }

    /// [`Dialect::compare`] over borrowed [`ScalarValue`]s.
    ///
    /// Must agree with `compare` on every pair; the default converts both sides. An
    /// implementation overrides it to compare same-variant values without the conversion.
    fn compare_scalar(&self, a: &ScalarValue, b: &ScalarValue) -> Ordering {
        self.compare(a.as_param(), b.as_param())
    }

    /// Whether this dialect's [`Dialect::compare`] and [`Dialect::equals`] on values of `ty` are
    /// the engine's own order.
    ///
    /// A dialect that overrides compare or equals for one of these types returns `false` for it,
    /// and the engine then never replaces its compare by a primitive for that type.
    fn engine_order(&self, ty: &DataType) -> bool {
        matches!(
            ty,
            DataType::Bool
                | DataType::Int64
                | DataType::Float64
                | DataType::Timestamp
                | DataType::String
                | DataType::Bytes
        )
    }

    /// Compare two values for equality according to strict or coercing dialect rules.
    fn equals(&self, a: &ScalarValue, b: &ScalarValue, coerce: bool) -> Option<bool> {
        engine_equals(a, b, coerce)
    }

    /// [`Dialect::compare`] over two vector arguments, once per chunk: `out[r]` is the order of
    /// row `r` of `a` against row `r` of `b`, or `None` where the row is not selected or either
    /// side is NULL. `out` has one slot per row of the chunk and every column argument must
    /// cover that many rows.
    ///
    /// The default calls `compare` on borrowed values per selected row and allocates nothing
    /// (`scratch` is the pooled buffer of a bits selection); a host overrides it to compare in
    /// place.
    fn compare_vec(
        &self,
        a: &ArgVec<'_>,
        b: &ArgVec<'_>,
        sel: Sel<'_>,
        scratch: &mut ScalarScratch,
        out: &mut [Option<Ordering>],
    ) -> Result<()> {
        let rows = out.len();
        if !a.covers(rows) || !b.covers(rows) {
            return Err(vector_shape_error());
        }
        out.fill(None);
        for &r in scratch.rows_of(sel, rows) {
            let r = r as usize;
            if r >= rows {
                continue;
            }
            let (x, y) = (a.param_at(r)?, b.param_at(r)?);
            if !x.is_null() && !y.is_null() {
                out[r] = Some(self.compare(x, y));
            }
        }
        Ok(())
    }

    /// [`Dialect::equals`] over two vector arguments, once per chunk: `out[r]` is the answer for
    /// row `r`, `None` where the row is not selected or `equals` answers NULL. Shapes as in
    /// [`Dialect::compare_vec`].
    ///
    /// `equals` takes owned values, so the default builds one per selected String or Bytes row;
    /// a host that cares overrides this method to compare in place.
    fn equals_vec(
        &self,
        a: &ArgVec<'_>,
        b: &ArgVec<'_>,
        coerce: bool,
        sel: Sel<'_>,
        scratch: &mut ScalarScratch,
        out: &mut [Option<bool>],
    ) -> Result<()> {
        let rows = out.len();
        if !a.covers(rows) || !b.covers(rows) {
            return Err(vector_shape_error());
        }
        out.fill(None);
        for &r in scratch.rows_of(sel, rows) {
            let r = r as usize;
            if r >= rows {
                continue;
            }
            out[r] = self.equals(&a.value_at(r)?, &b.value_at(r)?, coerce);
        }
        Ok(())
    }

    /// Evaluate dialect function `id` over vector arguments, once per chunk: row `r` of `out` is
    /// the result for the selected row `r`, and stays NULL for a row that is not selected. Every
    /// column argument must cover the chunk's rows (`out.rows()`).
    ///
    /// The default gathers the selected rows into pooled buffers, makes one
    /// [`Dialect::eval_vector`] call and writes its results to `out`, so a host that has only
    /// `eval_scalar` or `eval_vector` serves it unchanged (it copies each selected value). A host
    /// overrides it to read the columns in place and write without building a value per row.
    fn eval_columns(
        &self,
        id: FuncId,
        args: &[ArgVec<'_>],
        sel: Sel<'_>,
        out: &mut OutVec<'_>,
        scratch: &mut ScalarScratch,
    ) -> Result<()> {
        eval_columns_via_vector(self, id, args, sel, out, scratch)
    }

    /// Encode a single value into order-preserving key bytes under `(dir, nulls)`.
    ///
    /// Writes the marker, then the body complemented for `Desc`, into `out`, and stops as
    /// soon as `out.is_full()`.
    fn encode_sort_key(
        &self,
        val: ParamValue<'_>,
        dir: SortDir,
        nulls: NullOrder,
        out: &mut KeyWriter<'_>,
    ) {
        default_encode_sort_key(val, dir, nulls, out);
    }

    /// Translate an engine execution error into host dialect semantics.
    fn map_error(&self, err: SagaxError) -> SagaxError {
        err
    }
}

fn vector_shape_error() -> SagaxError {
    SagaxError::Execution("a vector operation received inputs of different lengths".to_owned())
}

/// The engine's equality of two non-vector values: NULL on either side is `None`; with `coerce`
/// an Int64 and a Float64 compare exactly, without it they are never equal. This is the default
/// [`Dialect::equals`], and the order [`check_engine_order`] holds a dialect to.
pub fn engine_equals(a: &ScalarValue, b: &ScalarValue, coerce: bool) -> Option<bool> {
    if a.is_null() || b.is_null() {
        return None;
    }
    if !coerce {
        return match (a, b) {
            (ScalarValue::Int64(_), ScalarValue::Float64(_))
            | (ScalarValue::Float64(_), ScalarValue::Int64(_)) => Some(false),
            _ => Some(a.total_cmp(b) == Ordering::Equal),
        };
    }
    match (a, b) {
        (ScalarValue::Int64(x), ScalarValue::Float64(y)) => {
            Some(cmp_i64_f64(*x, *y) == Ordering::Equal)
        }
        (ScalarValue::Float64(x), ScalarValue::Int64(y)) => {
            Some(cmp_i64_f64(*y, *x) == Ordering::Equal)
        }
        _ => Some(a.total_cmp(b) == Ordering::Equal),
    }
}

/// Values of `ty` that expose every place a compare can differ: signs of zero, NaN, infinities,
/// the extremes, empty and prefix strings, and bytes at both ends of the range.
fn engine_order_edges(ty: &DataType) -> Vec<ScalarValue> {
    match ty {
        DataType::Bool => vec![ScalarValue::Bool(false), ScalarValue::Bool(true)],
        DataType::Int64 => [i64::MIN, -1, 0, 1, i64::MAX]
            .map(ScalarValue::Int64)
            .to_vec(),
        DataType::Timestamp => [i64::MIN, -1, 0, 1, i64::MAX]
            .map(ScalarValue::Timestamp)
            .to_vec(),
        DataType::Float64 => [
            0.0,
            -0.0,
            f64::NAN,
            -f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            1.5,
            f64::MAX,
            f64::MIN_POSITIVE,
        ]
        .map(ScalarValue::Float64)
        .to_vec(),
        DataType::String => [
            "",
            "a",
            "ab",
            "B",
            "\u{e9}",
            "abcdefghijklmn",
            "abcdefghijklmo",
        ]
        .map(|s| ScalarValue::String(s.to_owned()))
        .to_vec(),
        _ => {
            let bytes: [&[u8]; 5] = [&[], &[0], &[0, 1], &[255], &[1; 14]];
            bytes.map(|b| ScalarValue::Bytes(b.to_vec())).to_vec()
        }
    }
}

/// Check a dialect's [`Dialect::engine_order`] claim on an edge-value set: for every type it
/// claims, its `compare`, `compare_scalar` and `equals` (strict and coercing) must equal the
/// engine's on every pair. A host runs this in its own tests; a failure names the pair.
pub fn check_engine_order(dialect: &dyn Dialect) -> Result<()> {
    let types = [
        DataType::Bool,
        DataType::Int64,
        DataType::Float64,
        DataType::Timestamp,
        DataType::String,
        DataType::Bytes,
    ];
    for ty in types.iter().filter(|t| dialect.engine_order(t)) {
        let edges = engine_order_edges(ty);
        for x in &edges {
            for y in &edges {
                let wrong = |what: &str| {
                    SagaxError::Execution(format!(
                        "the dialect declares the engine's order for {ty:?} but its {what} of {x:?} and {y:?} differs"
                    ))
                };
                if dialect.compare(x.as_param(), y.as_param())
                    != x.as_param().total_cmp(&y.as_param())
                {
                    return Err(wrong("compare"));
                }
                if dialect.compare_scalar(x, y) != x.total_cmp(y) {
                    return Err(wrong("compare_scalar"));
                }
                for coerce in [false, true] {
                    if dialect.equals(x, y, coerce) != engine_equals(x, y, coerce) {
                        return Err(wrong("equality"));
                    }
                }
            }
        }
    }
    Ok(())
}

/// The provided [`Dialect::eval_columns`]: gather the selected rows of `args` into the pooled
/// buffers of `scratch`, call `eval_vector` once, write the selected results to `out`.
pub fn eval_columns_via_vector<D: Dialect + ?Sized>(
    dialect: &D,
    id: FuncId,
    args: &[ArgVec<'_>],
    sel: Sel<'_>,
    out: &mut OutVec<'_>,
    scratch: &mut ScalarScratch,
) -> Result<()> {
    let rows = out.rows();
    if args.iter().any(|a| !a.covers(rows)) {
        return Err(vector_shape_error());
    }
    // Taken out so the index list (borrowed from `scratch` by `rows_of`) and the buffers can be
    // used together; the capacity goes back below.
    let mut arg_rows = core::mem::take(&mut scratch.arg_rows);
    let mut results = core::mem::take(&mut scratch.results);
    arg_rows.resize_with(args.len(), Vec::new);
    let done = (|| {
        let idx = scratch.rows_of(sel, rows);
        for (col, arg) in arg_rows.iter_mut().zip(args) {
            col.clear();
            col.resize(rows, ScalarValue::Null);
            for &r in idx {
                let r = r as usize;
                if r < rows {
                    col[r] = arg.value_at(r)?;
                }
            }
        }
        let cols: Vec<&[ScalarValue]> = arg_rows.iter().map(Vec::as_slice).collect();
        dialect.eval_vector(id, &cols, rows, Some(idx), &mut results)?;
        for &r in idx {
            let r = r as usize;
            if r < rows {
                out.set_scalar(r, results.get(r).unwrap_or(&ScalarValue::Null))?;
            }
        }
        Ok(())
    })();
    scratch.arg_rows = arg_rows;
    scratch.results = results;
    done
}

/// Adapter turning any single-row scalar function into a chunk-level vector evaluator.
pub struct VectorAdapter<F> {
    func: F,
}

impl<F> VectorAdapter<F>
where
    F: Fn(&[ScalarValue]) -> Result<ScalarValue> + Send + Sync,
{
    /// Wrap a single-value function `func` so it can evaluate whole chunks with selection.
    pub fn new(func: F) -> Self {
        Self { func }
    }

    /// Evaluate over columnar slices `cols` for `row_count` rows and optional `selection`.
    pub fn eval_chunk(
        &self,
        cols: &[&[ScalarValue]],
        row_count: usize,
        selection: Option<&[u16]>,
        out: &mut Vec<ScalarValue>,
    ) -> Result<()> {
        out.clear();
        out.resize(row_count, ScalarValue::Null);
        let mut args = vec![ScalarValue::Null; cols.len()];
        match selection {
            Some(indices) => {
                for &r_u16 in indices {
                    let r = r_u16 as usize;
                    if r >= row_count {
                        continue;
                    }
                    for (idx, col) in cols.iter().enumerate() {
                        args[idx] = col.get(r).cloned().unwrap_or(ScalarValue::Null);
                    }
                    out[r] = (self.func)(&args)?;
                }
            }
            None => {
                for (r, slot) in out.iter_mut().enumerate().take(row_count) {
                    for (idx, col) in cols.iter().enumerate() {
                        args[idx] = col.get(r).cloned().unwrap_or(ScalarValue::Null);
                    }
                    *slot = (self.func)(&args)?;
                }
            }
        }
        Ok(())
    }

    /// Evaluate over vector arguments for the selected rows of `sel`, writing row `r` of `out`
    /// (NULL for a row not selected). Each selected row's arguments are copied into one pooled
    /// buffer, so a function of numbers allocates nothing and one of text copies its text.
    pub fn eval_columns(
        &self,
        args: &[ArgVec<'_>],
        sel: Sel<'_>,
        out: &mut OutVec<'_>,
        scratch: &mut ScalarScratch,
    ) -> Result<()> {
        let rows = out.rows();
        if args.iter().any(|a| !a.covers(rows)) {
            return Err(vector_shape_error());
        }
        let mut row_args = core::mem::take(&mut scratch.row_args);
        row_args.resize(args.len(), ScalarValue::Null);
        let done = (|| {
            for &r in scratch.rows_of(sel, rows) {
                let r = r as usize;
                if r >= rows {
                    continue;
                }
                for (slot, arg) in row_args.iter_mut().zip(args) {
                    *slot = arg.value_at(r)?;
                }
                out.set_scalar(r, &(self.func)(&row_args)?)?;
            }
            Ok(())
        })();
        scratch.row_args = row_args;
        done
    }
}

/// Standard built-in [`FuncId`] constants provided by [`StandardDialect`].
pub mod std_func {
    use crate::types::FuncId;

    /// `str_len(String) -> Int64`
    pub const STR_LEN: FuncId = FuncId(1);
    /// `str_lower(String) -> String`
    pub const STR_LOWER: FuncId = FuncId(2);
    /// `str_upper(String) -> String`
    pub const STR_UPPER: FuncId = FuncId(3);
    /// `str_concat(String, String) -> String`
    pub const STR_CONCAT: FuncId = FuncId(4);
    /// `abs_i64(Int64) -> Int64` (fallible on `i64::MIN`)
    pub const ABS_I64: FuncId = FuncId(5);
    /// `abs_f64(Float64) -> Float64`
    pub const ABS_F64: FuncId = FuncId(6);
    /// `strict_eq_json(Json, Json) -> Bool`
    pub const STRICT_EQ_JSON: FuncId = FuncId(7);
    /// `coalesce_i64(Int64, Int64) -> Int64`
    pub const COALESCE_I64: FuncId = FuncId(8);
    /// `checked_div_i64(Int64, Int64) -> Int64` (errors on division by zero or overflow)
    pub const CHECKED_DIV_I64: FuncId = FuncId(9);
    /// `time_bucket(Timestamp, Int64 /*width_ns*/) -> Timestamp`
    pub const TIME_BUCKET: FuncId = FuncId(10);
    /// `dot_f32(FixedVector(0), FixedVector(0)) -> Float64`
    pub const DOT_F32: FuncId = FuncId(11);
    /// `euclidean_f32(FixedVector(0), FixedVector(0)) -> Float64`
    pub const EUCLIDEAN_F32: FuncId = FuncId(12);
    /// `cosine_f32(FixedVector(0), FixedVector(0)) -> Float64`
    pub const COSINE_F32: FuncId = FuncId(13);
    /// `strict_eq(Any, Any) -> Bool`
    pub const STRICT_EQ: FuncId = FuncId(14);
    /// `coerced_eq(Any, Any) -> Bool`
    pub const COERCED_EQ: FuncId = FuncId(15);
}

/// Standard self-contained [`Dialect`] implementation used in tests and as a baseline host dialect.
#[derive(Clone)]
pub struct StandardDialect {
    digest: Digest32,
    funcs: RapidHashMap<FuncId, FuncMeta>,
    custom_fns: RapidHashMap<FuncId, CustomScalarFn>,
}

impl fmt::Debug for StandardDialect {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StandardDialect")
            .field("digest", &self.digest)
            .field("funcs", &self.funcs)
            .field("custom_fn_count", &self.custom_fns.len())
            .finish()
    }
}

impl Default for StandardDialect {
    fn default() -> Self {
        Self::new()
    }
}

impl StandardDialect {
    /// Construct a `StandardDialect` with all standard functions registered.
    pub fn new() -> Self {
        let mut funcs = RapidHashMap::default();
        for meta in standard_func_defs() {
            funcs.insert(meta.id, meta);
        }
        let mut d = Self {
            digest: Digest32::ZERO,
            funcs,
            custom_fns: RapidHashMap::default(),
        };
        d.recompute_digest();
        d
    }

    /// Register or override a function's metadata and recompute dialect digest.
    pub fn register(&mut self, meta: FuncMeta) {
        self.funcs.insert(meta.id, meta);
        self.recompute_digest();
    }

    /// Register a custom dialect function with metadata and its scalar implementation.
    pub fn register_fn(&mut self, meta: FuncMeta, evaluator: CustomScalarFn) {
        let id = meta.id;
        self.funcs.insert(id, meta);
        self.custom_fns.insert(id, evaluator);
        self.recompute_digest();
    }

    fn recompute_digest(&mut self) {
        let mut items: Vec<&FuncMeta> = self.funcs.values().collect();
        items.sort_by_key(|m| m.id.0);
        let mut buf = Vec::with_capacity(64 + items.len() * 32);
        buf.extend_from_slice(b"sagax-standard-dialect-v2");
        for m in items {
            buf.extend_from_slice(&m.id.0.to_le_bytes());
            buf.extend_from_slice(&(m.name.len() as u32).to_le_bytes());
            buf.extend_from_slice(m.name.as_bytes());
            buf.push(m.cost as u8);
            buf.push(u8::from(m.fallible));
            buf.push(u8::from(m.strict_null));
            buf.push(m.arg_types.len() as u8);
        }
        self.digest = Digest32::of(&buf);
    }
}

impl Dialect for StandardDialect {
    fn digest(&self) -> Digest32 {
        self.digest
    }

    fn function_meta(&self, id: FuncId) -> Option<&FuncMeta> {
        self.funcs.get(&id)
    }

    fn compare_scalar(&self, a: &ScalarValue, b: &ScalarValue) -> Ordering {
        match (a, b) {
            (ScalarValue::Int64(x), ScalarValue::Int64(y)) => x.cmp(y),
            (ScalarValue::Float64(x), ScalarValue::Float64(y)) => canon_f64_cmp(*x, *y),
            (ScalarValue::Timestamp(x), ScalarValue::Timestamp(y)) => x.cmp(y),
            (ScalarValue::String(x), ScalarValue::String(y)) => x.cmp(y),
            (ScalarValue::Bytes(x), ScalarValue::Bytes(y)) => x.cmp(y),
            (ScalarValue::Bool(x), ScalarValue::Bool(y)) => x.cmp(y),
            (ScalarValue::Null, ScalarValue::Null) => Ordering::Equal,
            _ => a.total_cmp(b),
        }
    }

    fn eval_scalar(&self, id: FuncId, args: &[ScalarValue]) -> Result<ScalarValue> {
        let meta = self
            .funcs
            .get(&id)
            .ok_or_else(|| SagaxError::Execution(format!("unknown dialect function {:?}", id)))?;
        if args.len() != meta.arg_types.len() {
            return Err(SagaxError::Execution(format!(
                "function {} expected {} arguments, got {}",
                meta.name,
                meta.arg_types.len(),
                args.len()
            )));
        }
        if meta.strict_null && args.iter().any(ScalarValue::is_null) {
            return Ok(ScalarValue::Null);
        }
        if let Some(custom) = self.custom_fns.get(&id) {
            return custom(args);
        }
        eval_builtin_func(self, id, &meta.name, args)
    }

    fn eval_columns(
        &self,
        id: FuncId,
        args: &[ArgVec<'_>],
        sel: Sel<'_>,
        out: &mut OutVec<'_>,
        scratch: &mut ScalarScratch,
    ) -> Result<()> {
        let in_place = matches!(
            id,
            std_func::STR_LEN
                | std_func::STR_LOWER
                | std_func::STR_UPPER
                | std_func::STR_CONCAT
                | std_func::ABS_I64
                | std_func::ABS_F64
                | std_func::COALESCE_I64
                | std_func::CHECKED_DIV_I64
                | std_func::TIME_BUCKET
                | std_func::STRICT_EQ_JSON
        );
        let arity_ok = self
            .funcs
            .get(&id)
            .is_some_and(|m| m.arg_types.len() == args.len());
        if !in_place || !arity_ok || self.custom_fns.contains_key(&id) {
            return eval_columns_via_vector(self, id, args, sel, out, scratch);
        }
        let rows = out.rows();
        if args.iter().any(|a| !a.covers(rows)) {
            return Err(vector_shape_error());
        }
        let strict = self.funcs.get(&id).is_some_and(|m| m.strict_null);
        let mut text = core::mem::take(&mut scratch.text);
        let done = (|| {
            for &r in scratch.rows_of(sel, rows) {
                let r = r as usize;
                if r >= rows {
                    continue;
                }
                if strict
                    && args
                        .iter()
                        .any(|a| matches!(a.param_at(r), Ok(ParamValue::Null)))
                {
                    out.set_null(r)?;
                    continue;
                }
                if !self.row_in_place(id, args, r, out, &mut text)? {
                    // An argument of another type, or text that is not UTF-8: the scalar function
                    // answers (and reports its own error) for the row.
                    let vals = args
                        .iter()
                        .map(|a| a.value_at(r))
                        .collect::<Result<Vec<_>>>()?;
                    out.set_scalar(r, &self.eval_scalar(id, &vals)?)?;
                }
            }
            Ok(())
        })();
        scratch.text = text;
        done
    }
}

impl StandardDialect {
    /// One row of a built-in function over borrowed arguments; `false` when the arguments are not
    /// the declared types (the caller then takes the scalar path).
    fn row_in_place(
        &self,
        id: FuncId,
        args: &[ArgVec<'_>],
        r: usize,
        out: &mut OutVec<'_>,
        text: &mut Vec<u8>,
    ) -> Result<bool> {
        let Ok(a) = args[0].param_at(r) else {
            return Ok(false);
        };
        let b = match args.get(1) {
            Some(arg) => match arg.param_at(r) {
                Ok(p) => p,
                Err(_) => return Ok(false),
            },
            None => ParamValue::Null,
        };
        match (id, a, b) {
            (std_func::STR_LEN, ParamValue::String(s), _) => out.set_i64(r, s.len() as i64)?,
            (std_func::STR_LOWER, ParamValue::String(s), _) => {
                text.clear();
                if s.is_ascii() {
                    text.extend(s.bytes().map(|c| c.to_ascii_lowercase()));
                } else {
                    text.extend_from_slice(s.to_lowercase().as_bytes());
                }
                out.set_bytes(r, text)?;
            }
            (std_func::STR_UPPER, ParamValue::String(s), _) => {
                text.clear();
                if s.is_ascii() {
                    text.extend(s.bytes().map(|c| c.to_ascii_uppercase()));
                } else {
                    text.extend_from_slice(s.to_uppercase().as_bytes());
                }
                out.set_bytes(r, text)?;
            }
            (std_func::STR_CONCAT, ParamValue::String(x), ParamValue::String(y)) => {
                text.clear();
                text.extend_from_slice(x.as_bytes());
                text.extend_from_slice(y.as_bytes());
                out.set_bytes(r, text)?;
            }
            (std_func::ABS_I64, ParamValue::Int64(v), _) => out.set_i64(
                r,
                v.checked_abs()
                    .ok_or_else(|| SagaxError::Execution("abs_i64 overflow".to_owned()))?,
            )?,
            (std_func::ABS_F64, ParamValue::Float64(v), _) => out.set_f64(r, v.abs())?,
            (std_func::COALESCE_I64, ParamValue::Int64(v), _) => out.set_i64(r, v)?,
            (std_func::COALESCE_I64, ParamValue::Null, ParamValue::Int64(v)) => {
                out.set_i64(r, v)?
            }
            (std_func::COALESCE_I64, ParamValue::Null, ParamValue::Null) => out.set_null(r)?,
            (std_func::CHECKED_DIV_I64, ParamValue::Int64(x), ParamValue::Int64(y)) => {
                if y == 0 {
                    return Err(SagaxError::Execution("division by zero".to_owned()));
                }
                out.set_i64(
                    r,
                    x.checked_div(y).ok_or_else(|| {
                        SagaxError::Execution("signed integer division overflow".to_owned())
                    })?,
                )?;
            }
            (std_func::TIME_BUCKET, ParamValue::Timestamp(ns), ParamValue::Int64(w)) => {
                if w <= 0 {
                    return Err(SagaxError::Execution(
                        "time_bucket width must be positive".to_owned(),
                    ));
                }
                out.set_i64(r, ns.div_euclid(w).saturating_mul(w))?;
            }
            (std_func::STRICT_EQ_JSON, ParamValue::Json(x), ParamValue::Json(y)) => {
                out.set_bool(r, x == y)?;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }
}

fn eval_builtin_func(
    dialect: &StandardDialect,
    id: FuncId,
    name: &str,
    args: &[ScalarValue],
) -> Result<ScalarValue> {
    match id {
        std_func::STR_LEN => match &args[0] {
            ScalarValue::String(s) => Ok(ScalarValue::Int64(s.len() as i64)),
            other => Err(SagaxError::Execution(format!(
                "str_len invalid arg {other:?}"
            ))),
        },
        std_func::STR_LOWER => match &args[0] {
            ScalarValue::String(s) => Ok(ScalarValue::String(s.to_lowercase())),
            other => Err(SagaxError::Execution(format!(
                "str_lower invalid arg {other:?}"
            ))),
        },
        std_func::STR_UPPER => match &args[0] {
            ScalarValue::String(s) => Ok(ScalarValue::String(s.to_uppercase())),
            other => Err(SagaxError::Execution(format!(
                "str_upper invalid arg {other:?}"
            ))),
        },
        std_func::STR_CONCAT => match (&args[0], &args[1]) {
            (ScalarValue::String(a), ScalarValue::String(b)) => {
                let mut out = String::with_capacity(a.len() + b.len());
                out.push_str(a);
                out.push_str(b);
                Ok(ScalarValue::String(out))
            }
            other => Err(SagaxError::Execution(format!(
                "str_concat invalid args {other:?}"
            ))),
        },
        std_func::ABS_I64 => match args[0] {
            ScalarValue::Int64(v) => v
                .checked_abs()
                .map(ScalarValue::Int64)
                .ok_or_else(|| SagaxError::Execution("abs_i64 overflow".to_owned())),
            ref other => Err(SagaxError::Execution(format!(
                "abs_i64 invalid arg {other:?}"
            ))),
        },
        std_func::ABS_F64 => match args[0] {
            ScalarValue::Float64(v) => Ok(ScalarValue::Float64(v.abs())),
            ref other => Err(SagaxError::Execution(format!(
                "abs_f64 invalid arg {other:?}"
            ))),
        },
        std_func::STRICT_EQ_JSON => match (&args[0], &args[1]) {
            (ScalarValue::Json(a), ScalarValue::Json(b)) => Ok(ScalarValue::Bool(a == b)),
            other => Err(SagaxError::Execution(format!(
                "strict_eq_json invalid args {other:?}"
            ))),
        },
        std_func::COALESCE_I64 => {
            if !args[0].is_null() {
                Ok(args[0].clone())
            } else {
                Ok(args[1].clone())
            }
        }
        std_func::CHECKED_DIV_I64 => match (&args[0], &args[1]) {
            (ScalarValue::Int64(a), ScalarValue::Int64(b)) => {
                if *b == 0 {
                    return Err(SagaxError::Execution("division by zero".to_owned()));
                }
                a.checked_div(*b).map(ScalarValue::Int64).ok_or_else(|| {
                    SagaxError::Execution("signed integer division overflow".to_owned())
                })
            }
            other => Err(SagaxError::Execution(format!(
                "checked_div_i64 invalid args {other:?}"
            ))),
        },
        std_func::TIME_BUCKET => match (&args[0], &args[1]) {
            (ScalarValue::Timestamp(ns), ScalarValue::Int64(width_ns)) => {
                if *width_ns <= 0 {
                    return Err(SagaxError::Execution(
                        "time_bucket width must be positive".to_owned(),
                    ));
                }
                Ok(ScalarValue::Timestamp(
                    ns.div_euclid(*width_ns).saturating_mul(*width_ns),
                ))
            }
            other => Err(SagaxError::Execution(format!(
                "time_bucket invalid args {other:?}"
            ))),
        },
        std_func::DOT_F32 | std_func::EUCLIDEAN_F32 | std_func::COSINE_F32 => {
            match (&args[0], &args[1]) {
                (ScalarValue::FixedVector(a), ScalarValue::FixedVector(b)) => {
                    if a.len() != b.len() {
                        return Err(SagaxError::Execution(
                            "vector dimensions do not match".to_owned(),
                        ));
                    }
                    let mut dot = 0.0f64;
                    let mut sq_diff = 0.0f64;
                    let mut na = 0.0f64;
                    let mut nb = 0.0f64;
                    for (&x, &y) in a.iter().zip(b.iter()) {
                        let fx = f64::from(x);
                        let fy = f64::from(y);
                        dot += fx * fy;
                        let d = fx - fy;
                        sq_diff += d * d;
                        na += fx * fx;
                        nb += fy * fy;
                    }
                    let res = match id {
                        std_func::DOT_F32 => dot,
                        std_func::EUCLIDEAN_F32 => sq_diff.sqrt(),
                        _ => {
                            let denom = na.sqrt() * nb.sqrt();
                            if denom == 0.0 {
                                1.0
                            } else {
                                1.0 - (dot / denom)
                            }
                        }
                    };
                    Ok(ScalarValue::Float64(res))
                }
                other => Err(SagaxError::Execution(format!(
                    "{name} invalid args {other:?}"
                ))),
            }
        }
        std_func::STRICT_EQ => Ok(ScalarValue::Bool(
            dialect.equals(&args[0], &args[1], false) == Some(true),
        )),
        std_func::COERCED_EQ => Ok(ScalarValue::Bool(
            dialect.equals(&args[0], &args[1], true) == Some(true),
        )),
        _ => Err(SagaxError::Execution(format!(
            "function {name} is registered without an evaluator"
        ))),
    }
}

fn standard_func_defs() -> Vec<FuncMeta> {
    vec![
        FuncMeta {
            id: std_func::STR_LEN,
            name: "str_len".to_owned(),
            arg_types: vec![DataType::String],
            return_type: DataType::Int64,
            cost: CostClass::Cheap,
            fallible: false,
            strict_null: true,
        },
        FuncMeta {
            id: std_func::STR_LOWER,
            name: "str_lower".to_owned(),
            arg_types: vec![DataType::String],
            return_type: DataType::String,
            cost: CostClass::Medium,
            fallible: false,
            strict_null: true,
        },
        FuncMeta {
            id: std_func::STR_UPPER,
            name: "str_upper".to_owned(),
            arg_types: vec![DataType::String],
            return_type: DataType::String,
            cost: CostClass::Medium,
            fallible: false,
            strict_null: true,
        },
        FuncMeta {
            id: std_func::STR_CONCAT,
            name: "str_concat".to_owned(),
            arg_types: vec![DataType::String, DataType::String],
            return_type: DataType::String,
            cost: CostClass::Medium,
            fallible: false,
            strict_null: true,
        },
        FuncMeta {
            id: std_func::ABS_I64,
            name: "abs_i64".to_owned(),
            arg_types: vec![DataType::Int64],
            return_type: DataType::Int64,
            cost: CostClass::Cheap,
            fallible: true,
            strict_null: true,
        },
        FuncMeta {
            id: std_func::ABS_F64,
            name: "abs_f64".to_owned(),
            arg_types: vec![DataType::Float64],
            return_type: DataType::Float64,
            cost: CostClass::Cheap,
            fallible: false,
            strict_null: true,
        },
        FuncMeta {
            id: std_func::STRICT_EQ_JSON,
            name: "strict_eq_json".to_owned(),
            arg_types: vec![DataType::Json, DataType::Json],
            return_type: DataType::Bool,
            cost: CostClass::Medium,
            fallible: false,
            strict_null: true,
        },
        FuncMeta {
            id: std_func::COALESCE_I64,
            name: "coalesce_i64".to_owned(),
            arg_types: vec![DataType::Int64, DataType::Int64],
            return_type: DataType::Int64,
            cost: CostClass::Cheap,
            fallible: false,
            strict_null: false,
        },
        FuncMeta {
            id: std_func::CHECKED_DIV_I64,
            name: "checked_div_i64".to_owned(),
            arg_types: vec![DataType::Int64, DataType::Int64],
            return_type: DataType::Int64,
            cost: CostClass::Cheap,
            fallible: true,
            strict_null: true,
        },
        FuncMeta {
            id: std_func::TIME_BUCKET,
            name: "time_bucket".to_owned(),
            arg_types: vec![DataType::Timestamp, DataType::Int64],
            return_type: DataType::Timestamp,
            cost: CostClass::Cheap,
            fallible: true,
            strict_null: true,
        },
        FuncMeta {
            id: std_func::DOT_F32,
            name: "dot_f32".to_owned(),
            arg_types: vec![DataType::FixedVector(0), DataType::FixedVector(0)],
            return_type: DataType::Float64,
            cost: CostClass::Expensive,
            fallible: true,
            strict_null: true,
        },
        FuncMeta {
            id: std_func::EUCLIDEAN_F32,
            name: "euclidean_f32".to_owned(),
            arg_types: vec![DataType::FixedVector(0), DataType::FixedVector(0)],
            return_type: DataType::Float64,
            cost: CostClass::Expensive,
            fallible: true,
            strict_null: true,
        },
        FuncMeta {
            id: std_func::COSINE_F32,
            name: "cosine_f32".to_owned(),
            arg_types: vec![DataType::FixedVector(0), DataType::FixedVector(0)],
            return_type: DataType::Float64,
            cost: CostClass::Expensive,
            fallible: true,
            strict_null: true,
        },
        FuncMeta {
            id: std_func::STRICT_EQ,
            name: "strict_eq".to_owned(),
            arg_types: vec![DataType::Null, DataType::Null],
            return_type: DataType::Bool,
            cost: CostClass::Cheap,
            fallible: false,
            strict_null: true,
        },
        FuncMeta {
            id: std_func::COERCED_EQ,
            name: "coerced_eq".to_owned(),
            arg_types: vec![DataType::Null, DataType::Null],
            return_type: DataType::Bool,
            cost: CostClass::Cheap,
            fallible: false,
            strict_null: true,
        },
    ]
}

#[cfg(test)]
mod engine_order_tests {
    use super::*;

    #[test]
    fn default_engine_order_covers_the_primitive_types_only() {
        let d = StandardDialect::new();
        for ty in [
            DataType::Bool,
            DataType::Int64,
            DataType::Float64,
            DataType::Timestamp,
            DataType::String,
            DataType::Bytes,
        ] {
            assert!(d.engine_order(&ty), "{ty:?}");
        }
        for ty in [
            DataType::Null,
            DataType::Json,
            DataType::List(Box::new(DataType::Int64)),
            DataType::FixedVector(3),
            DataType::Tuple(vec![DataType::Int64]),
        ] {
            assert!(!d.engine_order(&ty), "{ty:?}");
        }
    }
}
