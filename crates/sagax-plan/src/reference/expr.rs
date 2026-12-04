//! Expression evaluation helpers for [`ReferenceEvaluator`].

use core::cmp::Ordering;

use sagax_core::{
    AggregateKind, Dialect, JsonValue, NullOrder, Result, SagaxError, ScalarValue, SortDir,
    sort_cmp_column_scalar,
};

use super::ReferenceEvaluator;
use crate::ir::{BinaryOp, DistanceMetric, Expr, ListPredKind, TimeUnit, UnaryOp};

impl<'a> ReferenceEvaluator<'a> {
    pub(super) fn eval_expr(
        &self,
        expr: &Expr,
        row: &[ScalarValue],
        params: &[ScalarValue],
    ) -> Result<ScalarValue> {
        match expr {
            Expr::Column(c) => row.get(*c as usize).cloned().ok_or_else(|| {
                SagaxError::Execution(format!("column {c} missing in row len {}", row.len()))
            }),
            Expr::Param(p) => params
                .get(*p as usize)
                .cloned()
                .ok_or_else(|| SagaxError::Execution(format!("param {p} out of range"))),
            Expr::Null(_) => Ok(ScalarValue::Null),
            Expr::Binary { op, left, right } => match op {
                BinaryOp::And => {
                    let lv = self.eval_expr(left, row, params)?;
                    if matches!(lv, ScalarValue::Bool(false)) {
                        return Ok(ScalarValue::Bool(false));
                    }
                    let rv = self.eval_expr(right, row, params)?;
                    match (lv, rv) {
                        (ScalarValue::Bool(true), ScalarValue::Bool(true)) => {
                            Ok(ScalarValue::Bool(true))
                        }
                        (_, ScalarValue::Bool(false)) => Ok(ScalarValue::Bool(false)),
                        _ => Ok(ScalarValue::Null),
                    }
                }
                BinaryOp::Or => {
                    let lv = self.eval_expr(left, row, params)?;
                    if matches!(lv, ScalarValue::Bool(true)) {
                        return Ok(ScalarValue::Bool(true));
                    }
                    let rv = self.eval_expr(right, row, params)?;
                    match (lv, rv) {
                        (ScalarValue::Bool(false), ScalarValue::Bool(false)) => {
                            Ok(ScalarValue::Bool(false))
                        }
                        (_, ScalarValue::Bool(true)) => Ok(ScalarValue::Bool(true)),
                        _ => Ok(ScalarValue::Null),
                    }
                }
                _ => {
                    let lv = self.eval_expr(left, row, params)?;
                    let rv = self.eval_expr(right, row, params)?;
                    if lv.is_null() || rv.is_null() {
                        return Ok(ScalarValue::Null);
                    }
                    eval_binary_non_null(self.dialect, *op, &lv, &rv)
                }
            },
            Expr::Unary { op, expr } => {
                let v = self.eval_expr(expr, row, params)?;
                match op {
                    UnaryOp::IsNull => Ok(ScalarValue::Bool(v.is_null())),
                    UnaryOp::IsNotNull => Ok(ScalarValue::Bool(!v.is_null())),
                    UnaryOp::Not => match v {
                        ScalarValue::Null => Ok(ScalarValue::Null),
                        ScalarValue::Bool(b) => Ok(ScalarValue::Bool(!b)),
                        other => Err(SagaxError::Execution(format!("NOT on {other:?}"))),
                    },
                    UnaryOp::Neg => match v {
                        ScalarValue::Null => Ok(ScalarValue::Null),
                        ScalarValue::Int64(i) => i
                            .checked_neg()
                            .map(ScalarValue::Int64)
                            .ok_or_else(|| SagaxError::Execution("negate overflow".to_owned())),
                        ScalarValue::Float64(f) => Ok(ScalarValue::Float64(-f)),
                        other => Err(SagaxError::Execution(format!("NEG on {other:?}"))),
                    },
                }
            }
            Expr::Call { func, args } => {
                let mut evaluated = Vec::with_capacity(args.len());
                for a in args {
                    evaluated.push(self.eval_expr(a, row, params)?);
                }
                self.dialect.eval_scalar(*func, &evaluated)
            }
            Expr::InList { expr, list_param } => {
                let v = self.eval_expr(expr, row, params)?;
                if v.is_null() {
                    return Ok(ScalarValue::Null);
                }
                let list = match &params[*list_param as usize] {
                    ScalarValue::List(items) => items,
                    ScalarValue::Null => return Ok(ScalarValue::Null),
                    other => {
                        return Err(SagaxError::Execution(format!(
                            "InList param is not a list: {other:?}"
                        )));
                    }
                };
                let mut saw_null = false;
                for item in list {
                    if item.is_null() {
                        saw_null = true;
                    } else if self.dialect.equals(&v, item, true) == Some(true) {
                        return Ok(ScalarValue::Bool(true));
                    }
                }
                if saw_null {
                    Ok(ScalarValue::Null)
                } else {
                    Ok(ScalarValue::Bool(false))
                }
            }
            Expr::Like {
                expr,
                pattern_param,
                case_insensitive,
            } => {
                let v = self.eval_expr(expr, row, params)?;
                let p = &params[*pattern_param as usize];
                match (v, p) {
                    (ScalarValue::Null, _) | (_, ScalarValue::Null) => Ok(ScalarValue::Null),
                    (ScalarValue::String(s), ScalarValue::String(pat)) => {
                        Ok(ScalarValue::Bool(like_match(&s, pat, *case_insensitive)))
                    }
                    (other, _) => Err(SagaxError::Execution(format!("Like on {other:?}"))),
                }
            }
            Expr::Case {
                when_then,
                else_expr,
            } => {
                for (w, t) in when_then {
                    if matches!(self.eval_expr(w, row, params)?, ScalarValue::Bool(true)) {
                        return self.eval_expr(t, row, params);
                    }
                }
                self.eval_expr(else_expr, row, params)
            }
            Expr::Cast { expr, target } => {
                let v = self.eval_expr(expr, row, params)?;
                cast_value(&v, target)
            }
            Expr::JsonPath { expr, path } => match self.eval_expr(expr, row, params)? {
                ScalarValue::Null => Ok(ScalarValue::Null),
                ScalarValue::Json(j) => Ok(j
                    .get_path(path)
                    .cloned()
                    .map_or(ScalarValue::Null, ScalarValue::Json)),
                other => Err(SagaxError::Execution(format!("JsonPath on {other:?}"))),
            },
            Expr::JsonHasKey { expr, key_param } => {
                let v = self.eval_expr(expr, row, params)?;
                match (v, &params[*key_param as usize]) {
                    (ScalarValue::Null, _) | (_, ScalarValue::Null) => Ok(ScalarValue::Null),
                    (ScalarValue::Json(j), ScalarValue::String(k)) => {
                        Ok(ScalarValue::Bool(j.has_key(k)))
                    }
                    (other, _) => Err(SagaxError::Execution(format!("JsonHasKey on {other:?}"))),
                }
            }
            Expr::JsonContains { expr, needle_param } => {
                let v = self.eval_expr(expr, row, params)?;
                match (v, &params[*needle_param as usize]) {
                    (ScalarValue::Null, _) | (_, ScalarValue::Null) => Ok(ScalarValue::Null),
                    (ScalarValue::Json(j), ScalarValue::Json(n)) => {
                        Ok(ScalarValue::Bool(j.contains(n)))
                    }
                    (other, _) => Err(SagaxError::Execution(format!("JsonContains on {other:?}"))),
                }
            }
            Expr::ListPred {
                kind,
                list_expr,
                item_pred,
            } => match self.eval_expr(list_expr, row, params)? {
                ScalarValue::Null => Ok(ScalarValue::Null),
                ScalarValue::List(items) => {
                    let mut any_true = false;
                    let mut any_false = false;
                    let mut saw_null = false;
                    for item in items {
                        let single_row = [item];
                        let res = self.eval_expr(item_pred, &single_row, params)?;
                        match res {
                            ScalarValue::Bool(true) => any_true = true,
                            ScalarValue::Bool(false) => any_false = true,
                            ScalarValue::Null => saw_null = true,
                            other => {
                                return Err(SagaxError::Execution(format!(
                                    "ListPred arm returned {other:?}"
                                )));
                            }
                        }
                    }
                    let out = match kind {
                        ListPredKind::Any => {
                            if any_true {
                                ScalarValue::Bool(true)
                            } else if saw_null {
                                ScalarValue::Null
                            } else {
                                ScalarValue::Bool(false)
                            }
                        }
                        ListPredKind::All => {
                            if any_false {
                                ScalarValue::Bool(false)
                            } else if saw_null {
                                ScalarValue::Null
                            } else {
                                ScalarValue::Bool(true)
                            }
                        }
                        ListPredKind::None => {
                            if any_true {
                                ScalarValue::Bool(false)
                            } else if saw_null {
                                ScalarValue::Null
                            } else {
                                ScalarValue::Bool(true)
                            }
                        }
                    };
                    Ok(out)
                }
                other => Err(SagaxError::Execution(format!("ListPred on {other:?}"))),
            },
            Expr::Distance {
                metric,
                left,
                right,
            } => {
                let lv = self.eval_expr(left, row, params)?;
                let rv = self.eval_expr(right, row, params)?;
                match (lv, rv) {
                    (ScalarValue::Null, _) | (_, ScalarValue::Null) => Ok(ScalarValue::Null),
                    (ScalarValue::FixedVector(a), ScalarValue::FixedVector(b)) => {
                        if a.len() != b.len() {
                            return Err(SagaxError::Execution(
                                "vector dimensions do not match".to_owned(),
                            ));
                        }
                        Ok(ScalarValue::Float64(eval_distance(*metric, &a, &b)))
                    }
                    (l, r) => Err(SagaxError::Execution(format!(
                        "Distance invalid args {l:?}, {r:?}"
                    ))),
                }
            }
            Expr::TupleCmp {
                op,
                left,
                right,
                orders,
            } => {
                for (i, (l, r)) in left.iter().zip(right.iter()).enumerate() {
                    let lv = self.eval_expr(l, row, params)?;
                    let rv = self.eval_expr(r, row, params)?;
                    let (dir, nulls) = orders
                        .get(i)
                        .copied()
                        .unwrap_or((SortDir::Asc, NullOrder::NullsFirst));
                    let ord = sort_cmp_column_scalar(self.dialect, dir, nulls, &lv, &rv);
                    if ord != Ordering::Equal {
                        let res = match op {
                            BinaryOp::Eq => false,
                            BinaryOp::Ne => true,
                            BinaryOp::Lt => ord == Ordering::Less,
                            BinaryOp::Le => ord == Ordering::Less,
                            BinaryOp::Gt => ord == Ordering::Greater,
                            BinaryOp::Ge => ord == Ordering::Greater,
                            _ => {
                                return Err(SagaxError::Execution(
                                    "invalid TupleCmp operator".to_owned(),
                                ));
                            }
                        };
                        return Ok(ScalarValue::Bool(res));
                    }
                }
                let res = matches!(op, BinaryOp::Eq | BinaryOp::Le | BinaryOp::Ge);
                Ok(ScalarValue::Bool(res))
            }
            Expr::TimeBucket {
                expr,
                unit,
                width_param,
            } => {
                let v = self.eval_expr(expr, row, params)?;
                let w = expect_i64(&params[*width_param as usize])?;
                if w <= 0 {
                    return Err(SagaxError::Execution(
                        "TimeBucket width must be positive".to_owned(),
                    ));
                }
                match v {
                    ScalarValue::Null => Ok(ScalarValue::Null),
                    ScalarValue::Timestamp(ns) => {
                        let unit_ns: i64 = match unit {
                            TimeUnit::Microsecond => 1_000,
                            TimeUnit::Millisecond => 1_000_000,
                            TimeUnit::Second => 1_000_000_000,
                            TimeUnit::Minute => 60_000_000_000,
                            TimeUnit::Hour => 3_600_000_000_000,
                            TimeUnit::Day => 86_400_000_000_000,
                            TimeUnit::Week => 604_800_000_000_000,
                        };
                        let step = unit_ns.checked_mul(w).ok_or_else(|| {
                            SagaxError::Execution("TimeBucket width overflow".to_owned())
                        })?;
                        let bucketed = ns.div_euclid(step).checked_mul(step).ok_or_else(|| {
                            SagaxError::Execution("TimeBucket timestamp overflow".to_owned())
                        })?;
                        Ok(ScalarValue::Timestamp(bucketed))
                    }
                    other => Err(SagaxError::Execution(format!("TimeBucket on {other:?}"))),
                }
            }
            Expr::JsonContainedIn {
                expr,
                container_param,
            } => {
                let v = self.eval_expr(expr, row, params)?;
                match (v, &params[*container_param as usize]) {
                    (ScalarValue::Null, _) | (_, ScalarValue::Null) => Ok(ScalarValue::Null),
                    (ScalarValue::Json(j), ScalarValue::Json(container)) => {
                        Ok(ScalarValue::Bool(container.contains(&j)))
                    }
                    (other, _) => Err(SagaxError::Execution(format!(
                        "JsonContainedIn on {other:?}"
                    ))),
                }
            }
            Expr::ListAgg {
                expr,
                kind,
                inner_col,
            } => match self.eval_expr(expr, row, params)? {
                ScalarValue::Null => Ok(ScalarValue::Null),
                ScalarValue::List(items) => {
                    let mut vals = Vec::new();
                    for item in items {
                        let v = match inner_col {
                            Some(col) => match item {
                                ScalarValue::List(fields) => fields
                                    .get(*col as usize)
                                    .cloned()
                                    .unwrap_or(ScalarValue::Null),
                                ScalarValue::Null => ScalarValue::Null,
                                other => {
                                    return Err(SagaxError::Execution(format!(
                                        "ListAgg inner_col expected tuple row, got {other:?}"
                                    )));
                                }
                            },
                            None => item,
                        };
                        if !v.is_null() {
                            vals.push(v);
                        }
                    }
                    eval_agg_values(*kind, self.dialect, vals)
                }
                other => Err(SagaxError::Execution(format!("ListAgg on {other:?}"))),
            },
        }
    }
}

/// Evaluate binary operator on two non-null scalar values using `dialect`.
pub fn eval_binary_non_null(
    dialect: &dyn Dialect,
    op: BinaryOp,
    lv: &ScalarValue,
    rv: &ScalarValue,
) -> Result<ScalarValue> {
    match op {
        BinaryOp::Eq => Ok(ScalarValue::Bool(
            dialect.equals(lv, rv, true) == Some(true),
        )),
        BinaryOp::Ne => Ok(ScalarValue::Bool(
            dialect.equals(lv, rv, true) == Some(false),
        )),
        BinaryOp::StrictEq => Ok(ScalarValue::Bool(
            dialect.equals(lv, rv, false) == Some(true),
        )),
        BinaryOp::StrictNe => Ok(ScalarValue::Bool(
            dialect.equals(lv, rv, false) == Some(false),
        )),
        BinaryOp::Lt => Ok(ScalarValue::Bool(
            dialect.compare_scalar(lv, rv) == Ordering::Less,
        )),
        BinaryOp::Le => Ok(ScalarValue::Bool(
            dialect.compare_scalar(lv, rv) != Ordering::Greater,
        )),
        BinaryOp::Gt => Ok(ScalarValue::Bool(
            dialect.compare_scalar(lv, rv) == Ordering::Greater,
        )),
        BinaryOp::Ge => Ok(ScalarValue::Bool(
            dialect.compare_scalar(lv, rv) != Ordering::Less,
        )),
        BinaryOp::Add => match (lv, rv) {
            (ScalarValue::Int64(a), ScalarValue::Int64(b)) => a
                .checked_add(*b)
                .map(ScalarValue::Int64)
                .ok_or_else(|| SagaxError::Execution("integer add overflow".to_owned())),
            (a, b) => Ok(ScalarValue::Float64(as_f64(a)? + as_f64(b)?)),
        },
        BinaryOp::Sub => match (lv, rv) {
            (ScalarValue::Int64(a), ScalarValue::Int64(b)) => a
                .checked_sub(*b)
                .map(ScalarValue::Int64)
                .ok_or_else(|| SagaxError::Execution("integer sub overflow".to_owned())),
            (a, b) => Ok(ScalarValue::Float64(as_f64(a)? - as_f64(b)?)),
        },
        BinaryOp::Mul => match (lv, rv) {
            (ScalarValue::Int64(a), ScalarValue::Int64(b)) => a
                .checked_mul(*b)
                .map(ScalarValue::Int64)
                .ok_or_else(|| SagaxError::Execution("integer mul overflow".to_owned())),
            (a, b) => Ok(ScalarValue::Float64(as_f64(a)? * as_f64(b)?)),
        },
        BinaryOp::Div => match (lv, rv) {
            (ScalarValue::Int64(a), ScalarValue::Int64(b)) => {
                if *b == 0 {
                    return Err(SagaxError::Execution("division by zero".to_owned()));
                }
                a.checked_div(*b)
                    .map(ScalarValue::Int64)
                    .ok_or_else(|| SagaxError::Execution("integer div overflow".to_owned()))
            }
            (a, b) => Ok(ScalarValue::Float64(as_f64(a)? / as_f64(b)?)),
        },
        BinaryOp::Rem => match (lv, rv) {
            (ScalarValue::Int64(a), ScalarValue::Int64(b)) => {
                if *b == 0 {
                    return Err(SagaxError::Execution("remainder by zero".to_owned()));
                }
                a.checked_rem(*b)
                    .map(ScalarValue::Int64)
                    .ok_or_else(|| SagaxError::Execution("integer rem overflow".to_owned()))
            }
            (a, b) => Ok(ScalarValue::Float64(as_f64(a)? % as_f64(b)?)),
        },
        BinaryOp::And | BinaryOp::Or => Err(SagaxError::Execution(
            "logical operators handled separately".to_owned(),
        )),
    }
}

/// Evaluate SQL LIKE matching with `%` and `_` wildcards.
pub fn like_match(text: &str, pattern: &str, case_insensitive: bool) -> bool {
    let s: Vec<char> = if case_insensitive {
        text.chars().flat_map(|c| c.to_lowercase()).collect()
    } else {
        text.chars().collect()
    };
    let p: Vec<char> = if case_insensitive {
        pattern.chars().flat_map(|c| c.to_lowercase()).collect()
    } else {
        pattern.chars().collect()
    };
    let (mut si, mut pi) = (0usize, 0usize);
    let (mut star_pi, mut match_si) = (None, 0usize);
    while si < s.len() {
        // `%` is tested first: it is a wildcard even where the text holds a `%` at this place.
        if pi < p.len() && p[pi] == '%' {
            star_pi = Some(pi);
            match_si = si;
            pi += 1;
        } else if pi < p.len() && (p[pi] == '_' || p[pi] == s[si]) {
            si += 1;
            pi += 1;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            match_si += 1;
            si = match_si;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '%' {
        pi += 1;
    }
    pi == p.len()
}

/// Evaluate vector distance metric over two equal-length `f32` slices.
pub fn eval_distance(metric: DistanceMetric, a: &[f32], b: &[f32]) -> f64 {
    match metric {
        DistanceMetric::Dot => a
            .iter()
            .zip(b.iter())
            .map(|(&x, &y)| f64::from(x) * f64::from(y))
            .sum(),
        DistanceMetric::Euclidean => {
            let sum_sq: f64 = a
                .iter()
                .zip(b.iter())
                .map(|(&x, &y)| {
                    let d = f64::from(x) - f64::from(y);
                    d * d
                })
                .sum();
            sum_sq.sqrt()
        }
        DistanceMetric::Cosine => {
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for (&x, &y) in a.iter().zip(b.iter()) {
                let fx = f64::from(x);
                let fy = f64::from(y);
                dot += fx * fy;
                na += fx * fx;
                nb += fy * fy;
            }
            let denom = na.sqrt() * nb.sqrt();
            if denom == 0.0 {
                1.0
            } else {
                1.0 - (dot / denom)
            }
        }
    }
}

/// Cast a scalar value to `target`.
pub fn cast_value(val: &ScalarValue, target: &sagax_core::DataType) -> Result<ScalarValue> {
    use sagax_core::DataType;
    if val.is_null() {
        return Ok(ScalarValue::Null);
    }
    match (val, target) {
        (v, dt) if v.matches_type(dt) => Ok(v.clone()),
        (ScalarValue::Int64(i), DataType::Float64) => Ok(ScalarValue::Float64(*i as f64)),
        (ScalarValue::Float64(f), DataType::Int64) => Ok(ScalarValue::Int64(*f as i64)),
        (ScalarValue::Int64(i), DataType::Timestamp) => Ok(ScalarValue::Timestamp(*i)),
        (ScalarValue::Timestamp(t), DataType::Int64) => Ok(ScalarValue::Int64(*t)),
        (ScalarValue::Int64(i), DataType::String) => Ok(ScalarValue::String(i.to_string())),
        (ScalarValue::Float64(f), DataType::String) => Ok(ScalarValue::String(f.to_string())),
        (ScalarValue::Bool(b), DataType::String) => Ok(ScalarValue::String(b.to_string())),
        (ScalarValue::String(s), DataType::Int64) => s
            .parse::<i64>()
            .map(ScalarValue::Int64)
            .map_err(|_| SagaxError::Execution(format!("cannot cast '{s}' to Int64"))),
        (ScalarValue::String(s), DataType::Float64) => s
            .parse::<f64>()
            .map(ScalarValue::Float64)
            .map_err(|_| SagaxError::Execution(format!("cannot cast '{s}' to Float64"))),
        (ScalarValue::String(s), DataType::Bytes) => Ok(ScalarValue::Bytes(s.as_bytes().to_vec())),
        (ScalarValue::Bytes(b), DataType::String) => String::from_utf8(b.clone())
            .map(ScalarValue::String)
            .map_err(|_| SagaxError::Execution("invalid UTF-8 in cast to String".to_owned())),
        (other, dt) => Err(SagaxError::Execution(format!(
            "unsupported cast from {other:?} to {dt:?}"
        ))),
    }
}

pub(super) fn expect_i64(val: &ScalarValue) -> Result<i64> {
    match val {
        ScalarValue::Int64(i) => Ok(*i),
        other => Err(SagaxError::Execution(format!(
            "expected Int64, got {other:?}"
        ))),
    }
}

pub(super) fn as_f64(val: &ScalarValue) -> Result<f64> {
    match val {
        ScalarValue::Float64(f) => Ok(*f),
        ScalarValue::Int64(i) => Ok(*i as f64),
        other => Err(SagaxError::Execution(format!(
            "expected numeric value, got {other:?}"
        ))),
    }
}

/// Evaluate an aggregate over already non-null values using `dialect` ordering.
pub fn eval_agg_values(
    kind: AggregateKind,
    dialect: &dyn Dialect,
    vals: Vec<ScalarValue>,
) -> Result<ScalarValue> {
    match kind {
        AggregateKind::Count => Ok(ScalarValue::Int64(vals.len() as i64)),
        AggregateKind::CountDistinct => {
            let set: rapidhash::RapidHashSet<KeyWrap> = vals.into_iter().map(KeyWrap).collect();
            Ok(ScalarValue::Int64(set.len() as i64))
        }
        AggregateKind::Sum => {
            if vals.is_empty() {
                Ok(ScalarValue::Null)
            } else if vals.iter().any(|v| matches!(v, ScalarValue::Float64(_))) {
                let mut s = 0.0f64;
                for v in vals {
                    s += as_f64(&v)?;
                }
                Ok(ScalarValue::Float64(s))
            } else {
                // The total is exact (an i128) and is range checked once, so the answer does not
                // depend on the row order.
                let mut s = 0i128;
                for v in vals {
                    s += i128::from(expect_i64(&v)?);
                }
                i64::try_from(s)
                    .map(ScalarValue::Int64)
                    .map_err(|_| SagaxError::Execution("sum overflow".to_owned()))
            }
        }
        AggregateKind::Avg => {
            if vals.is_empty() {
                Ok(ScalarValue::Null)
            } else {
                let count = vals.len() as f64;
                let mut s = 0.0f64;
                for v in vals {
                    s += as_f64(&v)?;
                }
                Ok(ScalarValue::Float64(s / count))
            }
        }
        AggregateKind::Min => {
            let mut best: Option<ScalarValue> = None;
            for v in vals {
                if best
                    .as_ref()
                    .is_none_or(|b| dialect.compare_scalar(&v, b) == Ordering::Less)
                {
                    best = Some(v);
                }
            }
            Ok(best.unwrap_or(ScalarValue::Null))
        }
        AggregateKind::Max => {
            let mut best: Option<ScalarValue> = None;
            for v in vals {
                if best
                    .as_ref()
                    .is_none_or(|b| dialect.compare_scalar(&v, b) == Ordering::Greater)
                {
                    best = Some(v);
                }
            }
            Ok(best.unwrap_or(ScalarValue::Null))
        }
    }
}

pub(super) fn collect_json_leaves(j: &JsonValue, out: &mut Vec<JsonValue>) {
    match j {
        JsonValue::Array(items) => {
            for item in items {
                collect_json_leaves(item, out);
            }
        }
        JsonValue::Object(entries) => {
            for (_, v) in entries {
                collect_json_leaves(v, out);
            }
        }
        leaf => out.push(leaf.clone()),
    }
}

#[derive(Clone, Debug)]
pub(super) struct KeyWrap(pub(super) ScalarValue);

impl PartialEq for KeyWrap {
    fn eq(&self, other: &Self) -> bool {
        self.0.total_cmp(&other.0) == Ordering::Equal
    }
}

impl Eq for KeyWrap {}

impl core::hash::Hash for KeyWrap {
    fn hash<H>(&self, state: &mut H)
    where
        H: core::hash::Hasher,
    {
        self.0.hash_into(state);
    }
}

#[cfg(test)]
mod sum_tests {
    use super::*;
    use sagax_core::StandardDialect;

    fn permutations(items: &mut Vec<i64>, k: usize, out: &mut Vec<Vec<i64>>) {
        if k == items.len() {
            out.push(items.clone());
            return;
        }
        for i in k..items.len() {
            items.swap(k, i);
            permutations(items, k + 1, out);
            items.swap(k, i);
        }
    }

    fn sum(vals: &[i64]) -> Result<ScalarValue> {
        let vals = vals.iter().map(|v| ScalarValue::Int64(*v)).collect();
        eval_agg_values(AggregateKind::Sum, &StandardDialect::new(), vals)
    }

    #[test]
    fn int_sum_that_leaves_i64_and_comes_back_gives_the_total() {
        let mut all = Vec::new();
        permutations(&mut vec![i64::MAX, 5, i64::MIN, -3, 1], 0, &mut all);
        for p in all {
            assert_eq!(sum(&p).unwrap(), ScalarValue::Int64(2), "{p:?}");
        }
    }

    #[test]
    fn int_sum_outside_i64_fails_in_every_order() {
        let mut all = Vec::new();
        permutations(&mut vec![i64::MAX, 1, -2, 5, 0], 0, &mut all);
        for p in all {
            assert!(sum(&p).is_err(), "{p:?}");
        }
    }
}
