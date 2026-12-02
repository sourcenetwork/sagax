//! Host semantics plug (`Dialect`), standard dialect implementation, and scalar-to-vector adapter.

use core::cmp::Ordering;
use core::fmt;
use std::sync::Arc;

use rapidhash::RapidHashMap;

use crate::error::{Result, SagaxError};
use crate::types::{
    CostClass, DataType, Digest32, FuncId, NullOrder, ScalarValue, SortDir, cmp_i64_f64,
};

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

    /// Compare two scalar values according to dialect ordering rules.
    fn compare(&self, a: &ScalarValue, b: &ScalarValue) -> Ordering {
        a.total_cmp(b)
    }

    /// Compare two values for equality according to strict or coercing dialect rules.
    fn equals(&self, a: &ScalarValue, b: &ScalarValue, coerce: bool) -> Option<bool> {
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

    /// Encode a single scalar value into order-preserving key bytes under `(dir, nulls)`.
    fn encode_sort_key(
        &self,
        val: &ScalarValue,
        dir: SortDir,
        nulls: NullOrder,
        max_prefix_len: Option<usize>,
        out: &mut Vec<u8>,
    ) {
        default_encode_sort_key(val, dir, nulls, max_prefix_len, out);
    }

    /// Translate an engine execution error into host dialect semantics.
    fn map_error(&self, err: SagaxError) -> SagaxError {
        err
    }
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

/// Default canonical byte-order sort-key encoder matching [`ScalarValue::total_cmp`].
pub fn default_encode_sort_key(
    val: &ScalarValue,
    dir: SortDir,
    nulls: NullOrder,
    max_prefix_len: Option<usize>,
    out: &mut Vec<u8>,
) {
    let start = out.len();
    if val.is_null() {
        let marker = match nulls {
            NullOrder::NullsFirst => 0x00u8,
            NullOrder::NullsLast => 0xFFu8,
        };
        out.push(marker);
        return;
    }
    out.push(0x80u8);
    let body_start = out.len();
    encode_non_null_scalar(val, max_prefix_len, out);
    if dir == SortDir::Desc {
        for b in &mut out[body_start..] {
            *b = !*b;
        }
    }
    let _ = start;
}

fn encode_non_null_scalar(val: &ScalarValue, max_prefix_len: Option<usize>, out: &mut Vec<u8>) {
    match val {
        ScalarValue::Null => {}
        ScalarValue::Bool(b) => {
            out.push(1);
            out.push(u8::from(*b));
        }
        ScalarValue::Int64(v) => {
            out.push(2);
            let ordered = (*v as u64) ^ (1u64 << 63);
            out.extend_from_slice(&ordered.to_be_bytes());
            out.push(0x80);
        }
        ScalarValue::Float64(v) => {
            out.push(2);
            encode_num_f64_tail(*v, out);
        }
        ScalarValue::Timestamp(v) => {
            out.push(4);
            let ordered = (*v as u64) ^ (1u64 << 63);
            out.extend_from_slice(&ordered.to_be_bytes());
        }
        ScalarValue::String(s) => {
            out.push(5);
            encode_escaped_bytes(s.as_bytes(), max_prefix_len, out);
        }
        ScalarValue::Bytes(b) => {
            out.push(6);
            encode_escaped_bytes(b, max_prefix_len, out);
        }
        ScalarValue::Json(j) => {
            out.push(7);
            encode_json_key(j, out);
        }
        ScalarValue::List(items) => {
            out.push(8);
            for item in items {
                if item.is_null() {
                    out.push(0x01);
                } else {
                    out.push(0x02);
                    encode_non_null_scalar(item, max_prefix_len, out);
                }
            }
            out.push(0x00);
        }
        ScalarValue::FixedVector(v) => {
            out.push(9);
            out.extend_from_slice(&(v.len() as u32).to_be_bytes());
            for &f in v {
                out.extend_from_slice(&encode_canon_f32(f));
            }
        }
    }
}

fn encode_canon_f64(v: f64) -> [u8; 8] {
    let bits = crate::types::canon_f64_bits(v);
    let ordered = if (bits >> 63) != 0 {
        !bits
    } else {
        bits ^ (1u64 << 63)
    };
    ordered.to_be_bytes()
}

fn encode_canon_f32(v: f32) -> [u8; 4] {
    let norm = if v == 0.0 {
        0.0f32
    } else if v.is_nan() {
        f32::NAN
    } else {
        v
    };
    let bits = norm.to_bits();
    let ordered = if (bits >> 31) != 0 {
        !bits
    } else {
        bits ^ (1u32 << 31)
    };
    ordered.to_be_bytes()
}

fn encode_escaped_bytes(bytes: &[u8], max_prefix_len: Option<usize>, out: &mut Vec<u8>) {
    let slice = match max_prefix_len {
        Some(cap) if cap < bytes.len() => &bytes[..cap],
        _ => bytes,
    };
    for &b in slice {
        if b == 0 {
            out.push(0x00);
            out.push(0x01);
        } else {
            out.push(b);
        }
    }
    out.push(0x00);
    out.push(0x00);
}

fn encode_num_f64_tail(f: f64, out: &mut Vec<u8>) {
    if f.is_nan() {
        out.extend_from_slice(&[0xFF; 9]);
    } else if f >= 9_223_372_036_854_775_808.0 {
        out.extend_from_slice(&[0xFF; 8]);
        out.push(0xFE);
        out.extend_from_slice(&encode_canon_f64(f));
    } else if f < -9_223_372_036_854_775_808.0 {
        out.extend_from_slice(&[0x00; 8]);
        out.push(0x01);
        out.extend_from_slice(&encode_canon_f64(f));
    } else {
        let t = f.trunc() as i64;
        let ordered = (t as u64) ^ (1u64 << 63);
        out.extend_from_slice(&ordered.to_be_bytes());
        let frac = f.fract();
        if frac > 0.0 {
            out.push(0x81);
            out.extend_from_slice(&encode_canon_f64(frac));
        } else if frac < 0.0 {
            out.push(0x7F);
            out.extend_from_slice(&encode_canon_f64(frac));
        } else {
            out.push(0x80);
        }
    }
}

fn encode_json_key(j: &crate::types::JsonValue, out: &mut Vec<u8>) {
    use crate::types::JsonValue;
    match j {
        JsonValue::Null => out.push(0),
        JsonValue::Bool(b) => {
            out.push(1);
            out.push(u8::from(*b));
        }
        JsonValue::Int(i) => {
            out.push(2);
            let ordered = (*i as u64) ^ (1u64 << 63);
            out.extend_from_slice(&ordered.to_be_bytes());
            out.push(0x80);
        }
        JsonValue::Float(f) => {
            out.push(2);
            encode_num_f64_tail(*f, out);
        }
        JsonValue::String(s) => {
            out.push(3);
            encode_escaped_bytes(s.as_bytes(), None, out);
        }
        JsonValue::Array(items) => {
            out.push(4);
            for item in items {
                out.push(1);
                encode_json_key(item, out);
            }
            out.push(0);
        }
        JsonValue::Object(entries) => {
            out.push(5);
            for (k, v) in entries {
                out.push(1);
                encode_escaped_bytes(k.as_bytes(), None, out);
                encode_json_key(v, out);
            }
            out.push(0);
        }
    }
}
