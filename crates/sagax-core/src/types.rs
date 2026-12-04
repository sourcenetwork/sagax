//! Fundamental data types, scalar values, identifiers, and execution tiers.

use core::cmp::Ordering;
use core::fmt;

/// Strongly typed collection identifier assigned by the host catalog.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CollectionId(pub u32);

/// Strongly typed field identifier within a collection or layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FieldId(pub u32);

/// Strongly typed index identifier assigned by the host catalog.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct IndexId(pub u32);

/// Strongly typed scalar or vector dialect function identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FuncId(pub u32);

/// Strongly typed host step identifier for per-page callbacks (access check, lens, tokenizer).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HostStepId(pub u32);

/// Strongly typed host source identifier (time travel, postings scan, external ranked results).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SourceId(pub u32);

/// 32-byte BLAKE3 digest used for layout/dialect digests, record integrity, and code verification.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Digest32(pub [u8; 32]);

impl Digest32 {
    /// Zero-initialized sentinel digest.
    pub const ZERO: Self = Self([0u8; 32]);

    /// Compute an unkeyed BLAKE3 digest over `data`.
    pub fn of(data: &[u8]) -> Self {
        Self(*blake3::hash(data).as_bytes())
    }

    /// Compute a keyed BLAKE3 MAC over `data`.
    pub fn keyed(key: &[u8; 32], data: &[u8]) -> Self {
        Self(*blake3::keyed_hash(key, data).as_bytes())
    }

    /// Return raw bytes of the digest.
    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

impl fmt::Debug for Digest32 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Digest32(")?;
        for b in &self.0[..6] {
            write!(f, "{b:02x}")?;
        }
        write!(f, "..)")
    }
}

/// Logical column and expression value types supported across `sagax`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum DataType {
    /// Untyped SQL/JSON null placeholder.
    Null,
    /// Boolean value.
    Bool,
    /// Signed 64-bit integer.
    Int64,
    /// IEEE-754 64-bit floating-point number.
    Float64,
    /// Nanoseconds since Unix epoch (UTC).
    Timestamp,
    /// UTF-8 string.
    String,
    /// Arbitrary byte slice.
    Bytes,
    /// Dynamic JSON value.
    Json,
    /// Homogeneous list of element values.
    List(Box<DataType>),
    /// Fixed-dimension `f32` embedding vector.
    FixedVector(u32),
    /// Fixed heterogeneous tuple row (used for nested child/group member lists).
    Tuple(Vec<DataType>),
}

impl DataType {
    /// Returns `true` for fixed-width scalar numeric/boolean/temporal types.
    pub fn is_fixed_width(&self) -> bool {
        matches!(
            self,
            Self::Null | Self::Bool | Self::Int64 | Self::Float64 | Self::Timestamp
        )
    }

    /// Returns `true` if `self` is numeric (`Int64` or `Float64`).
    pub fn is_numeric(&self) -> bool {
        matches!(self, Self::Int64 | Self::Float64)
    }
}

/// Self-contained JSON value representation with zero external JSON dependency.
#[derive(Clone, Debug, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// Exact signed 64-bit integer.
    Int(i64),
    /// Finite IEEE-754 double.
    Float(f64),
    /// UTF-8 JSON string.
    String(String),
    /// JSON array.
    Array(Vec<JsonValue>),
    /// JSON object stored as sorted `(key, value)` pairs for deterministic equality and ordering.
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    /// Construct a normalized JSON object with keys sorted canonically.
    pub fn object(mut entries: Vec<(String, JsonValue)>) -> Self {
        for (_, v) in &mut entries {
            v.normalize();
        }
        entries.sort_by(|(ka, _), (kb, _)| ka.cmp(kb));
        Self::Object(entries)
    }

    /// Normalize all nested objects in place so object keys are sorted canonically.
    pub fn normalize(&mut self) {
        match self {
            Self::Array(items) => {
                for item in items {
                    item.normalize();
                }
            }
            Self::Object(entries) => {
                for (_, v) in entries.iter_mut() {
                    v.normalize();
                }
                entries.sort_by(|(ka, _), (kb, _)| ka.cmp(kb));
            }
            _ => {}
        }
    }

    /// Return a canonically normalized clone of this JSON value.
    pub fn normalized(mut self) -> Self {
        self.normalize();
        self
    }

    /// Look up a nested path of object keys or array indices.
    pub fn get_path(&self, path: &[String]) -> Option<&JsonValue> {
        let mut cur = self;
        for seg in path {
            match cur {
                Self::Object(entries) => {
                    cur = entries.iter().find(|(k, _)| k == seg).map(|(_, v)| v)?;
                }
                Self::Array(items) => {
                    let idx: usize = seg.parse().ok()?;
                    cur = items.get(idx)?;
                }
                _ => return None,
            }
        }
        Some(cur)
    }

    /// Returns `true` when `self` contains `needle` under structural JSON containment rules.
    pub fn contains(&self, needle: &JsonValue) -> bool {
        if self == needle {
            return true;
        }
        match (self, needle) {
            (Self::Object(hay_entries), Self::Object(needle_entries)) => {
                needle_entries.iter().all(|(nk, nv)| {
                    hay_entries
                        .iter()
                        .find(|(hk, _)| hk == nk)
                        .is_some_and(|(_, hv)| hv.contains(nv))
                })
            }
            (Self::Array(hay_items), Self::Array(needle_items)) => needle_items
                .iter()
                .all(|ni| hay_items.iter().any(|hi| hi.contains(ni))),
            (Self::Array(hay_items), single) => hay_items.iter().any(|hi| hi.contains(single)),
            _ => false,
        }
    }

    /// Returns `true` if `self` is a JSON object containing `key`.
    pub fn has_key(&self, key: &str) -> bool {
        match self {
            Self::Object(entries) => entries.iter().any(|(k, _)| k == key),
            _ => false,
        }
    }

    /// Total canonical ordering across all `JsonValue` variants.
    pub fn total_cmp(&self, other: &Self) -> Ordering {
        fn rank(v: &JsonValue) -> u8 {
            match v {
                JsonValue::Null => 0,
                JsonValue::Bool(_) => 1,
                JsonValue::Int(_) | JsonValue::Float(_) => 2,
                JsonValue::String(_) => 3,
                JsonValue::Array(_) => 4,
                JsonValue::Object(_) => 5,
            }
        }
        let ra = rank(self);
        let rb = rank(other);
        if ra != rb {
            return ra.cmp(&rb);
        }
        match (self, other) {
            (Self::Null, Self::Null) => Ordering::Equal,
            (Self::Bool(a), Self::Bool(b)) => a.cmp(b),
            (Self::Int(a), Self::Int(b)) => a.cmp(b),
            (Self::Float(a), Self::Float(b)) => canon_f64_cmp(*a, *b),
            (Self::Int(a), Self::Float(b)) => cmp_i64_f64(*a, *b),
            (Self::Float(a), Self::Int(b)) => cmp_i64_f64(*b, *a).reverse(),
            (Self::String(a), Self::String(b)) => a.cmp(b),
            (Self::Array(a), Self::Array(b)) => {
                for (x, y) in a.iter().zip(b.iter()) {
                    let ord = x.total_cmp(y);
                    if ord != Ordering::Equal {
                        return ord;
                    }
                }
                a.len().cmp(&b.len())
            }
            (Self::Object(a), Self::Object(b)) => {
                for ((ka, va), (kb, vb)) in a.iter().zip(b.iter()) {
                    let kord = ka.cmp(kb);
                    if kord != Ordering::Equal {
                        return kord;
                    }
                    let vord = va.total_cmp(vb);
                    if vord != Ordering::Equal {
                        return vord;
                    }
                }
                a.len().cmp(&b.len())
            }
            _ => Ordering::Equal,
        }
    }
}

/// Typed runtime scalar value used by parameters, reference execution, and sinks.
#[derive(Clone, Debug, PartialEq)]
pub enum ScalarValue {
    /// Null value (optionally typed in schemas/lists).
    Null,
    /// Boolean value.
    Bool(bool),
    /// Signed 64-bit integer.
    Int64(i64),
    /// IEEE-754 64-bit floating-point number.
    Float64(f64),
    /// UTC timestamp in nanoseconds since Unix epoch.
    Timestamp(i64),
    /// UTF-8 string.
    String(String),
    /// Raw byte buffer.
    Bytes(Vec<u8>),
    /// Dynamic JSON value.
    Json(JsonValue),
    /// List of scalar values.
    List(Vec<ScalarValue>),
    /// Fixed-length `f32` embedding vector.
    FixedVector(Vec<f32>),
}

impl ScalarValue {
    /// Return the runtime [`DataType`] of this value, or `DataType::Null` when null.
    pub fn data_type(&self) -> DataType {
        match self {
            Self::Null => DataType::Null,
            Self::Bool(_) => DataType::Bool,
            Self::Int64(_) => DataType::Int64,
            Self::Float64(_) => DataType::Float64,
            Self::Timestamp(_) => DataType::Timestamp,
            Self::String(_) => DataType::String,
            Self::Bytes(_) => DataType::Bytes,
            Self::Json(_) => DataType::Json,
            Self::List(items) => {
                let elem = items
                    .iter()
                    .find(|v| !v.is_null())
                    .map_or(DataType::Null, Self::data_type);
                DataType::List(Box::new(elem))
            }
            Self::FixedVector(v) => DataType::FixedVector(v.len() as u32),
        }
    }

    /// Returns `true` if `self` is [`ScalarValue::Null`].
    pub fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    /// Returns `true` if `self` matches `expected` (allowing `Null` for nullable slots).
    pub fn matches_type(&self, expected: &DataType) -> bool {
        match (self, expected) {
            (Self::Null, _) => true,
            (_, DataType::Null) => self.is_null(),
            (Self::Bool(_), DataType::Bool)
            | (Self::Int64(_), DataType::Int64)
            | (Self::Float64(_), DataType::Float64)
            | (Self::Timestamp(_), DataType::Timestamp)
            | (Self::String(_), DataType::String)
            | (Self::Bytes(_), DataType::Bytes)
            | (Self::Json(_), DataType::Json) => true,
            (Self::List(items), DataType::List(elem_ty)) => {
                items.iter().all(|item| item.matches_type(elem_ty))
            }
            (Self::List(items), DataType::Tuple(field_tys)) => {
                items.len() == field_tys.len()
                    && items
                        .iter()
                        .zip(field_tys.iter())
                        .all(|(item, ty)| item.matches_type(ty))
            }
            (Self::FixedVector(v), DataType::FixedVector(dim)) => v.len() == *dim as usize,
            _ => false,
        }
    }

    /// Deterministic total ordering across all [`ScalarValue`] variants (Null sorts first).
    #[inline]
    pub fn total_cmp(&self, other: &Self) -> Ordering {
        self.as_param().total_cmp(&other.as_param())
    }

    /// Borrow this value as a [`ParamValue`] without copying.
    #[inline]
    pub fn as_param(&self) -> ParamValue<'_> {
        match self {
            Self::Null => ParamValue::Null,
            Self::Bool(b) => ParamValue::Bool(*b),
            Self::Int64(i) => ParamValue::Int64(*i),
            Self::Float64(f) => ParamValue::Float64(*f),
            Self::Timestamp(t) => ParamValue::Timestamp(*t),
            Self::String(s) => ParamValue::String(s),
            Self::Bytes(b) => ParamValue::Bytes(b),
            Self::Json(j) => ParamValue::Json(j),
            Self::List(l) => ParamValue::List(l),
            Self::FixedVector(v) => ParamValue::FixedVector(v),
        }
    }

    /// Mix this key cell into the running key hash `h` (the scalar form of the vector hash
    /// primitives, and their test oracle).
    ///
    /// Contract: `total_cmp` equal implies equal result, with no type tag mixed: Int64 3 and
    /// Float64 3.0 agree, `-0.0` and `0.0` agree, all NaNs agree. Values of other types with equal
    /// words (Bool false and Int64 0, a String and Bytes of the same bytes) only collide, and the
    /// key compare rejects them. A NULL mixes [`NULL_WORD`](crate::hash::NULL_WORD).
    pub fn key_hash(&self, h: u64) -> u64 {
        use crate::hash::{NULL_WORD, hash_bytes, hash_word};
        match self {
            Self::Null => hash_word(h, NULL_WORD),
            Self::Bool(b) => hash_word(h, u64::from(*b)),
            Self::Int64(v) | Self::Timestamp(v) => hash_word(h, *v as u64),
            Self::Float64(v) => hash_word(h, f64_key_word(*v)),
            Self::String(s) => hash_bytes(h, s.as_bytes()),
            Self::Bytes(b) => hash_bytes(h, b),
            Self::Json(_) | Self::List(_) | Self::FixedVector(_) => {
                // The cell's own byte stream is the existing equality-respecting one.
                use core::hash::Hasher;
                let mut st = rapidhash::fast::RapidHasher::default_const();
                self.hash_into(&mut st);
                hash_word(h, st.finish())
            }
        }
    }

    /// Hash a scalar value deterministically into `hasher`.
    pub fn hash_into<H>(&self, state: &mut H)
    where
        H: core::hash::Hasher,
    {
        use core::hash::Hash;
        match self {
            Self::Null => 0u8.hash(state),
            Self::Bool(b) => {
                1u8.hash(state);
                b.hash(state);
            }
            Self::Int64(v) => {
                2u8.hash(state);
                v.hash(state);
            }
            Self::Float64(v) => {
                if let Some(i) = exact_f64_as_i64(*v) {
                    2u8.hash(state);
                    i.hash(state);
                } else {
                    3u8.hash(state);
                    canon_f64_bits(*v).hash(state);
                }
            }
            Self::Timestamp(v) => {
                4u8.hash(state);
                v.hash(state);
            }
            Self::String(s) => {
                5u8.hash(state);
                s.hash(state);
            }
            Self::Bytes(b) => {
                6u8.hash(state);
                b.hash(state);
            }
            Self::Json(j) => {
                7u8.hash(state);
                hash_json(j, state);
            }
            Self::List(items) => {
                8u8.hash(state);
                items.len().hash(state);
                for item in items {
                    item.hash_into(state);
                }
            }
            Self::FixedVector(v) => {
                9u8.hash(state);
                v.len().hash(state);
                for f in v {
                    let bits = if *f == 0.0 {
                        0.0f32.to_bits()
                    } else if f.is_nan() {
                        f32::NAN.to_bits()
                    } else {
                        f.to_bits()
                    };
                    bits.hash(state);
                }
            }
        }
    }
}

fn hash_json<H>(val: &JsonValue, state: &mut H)
where
    H: core::hash::Hasher,
{
    use core::hash::Hash;
    match val {
        JsonValue::Null => 0u8.hash(state),
        JsonValue::Bool(b) => {
            1u8.hash(state);
            b.hash(state);
        }
        JsonValue::Int(i) => {
            2u8.hash(state);
            i.hash(state);
        }
        JsonValue::Float(f) => {
            if let Some(i) = exact_f64_as_i64(*f) {
                2u8.hash(state);
                i.hash(state);
            } else {
                3u8.hash(state);
                canon_f64_bits(*f).hash(state);
            }
        }
        JsonValue::String(s) => {
            4u8.hash(state);
            s.hash(state);
        }
        JsonValue::Array(items) => {
            5u8.hash(state);
            items.len().hash(state);
            for item in items {
                hash_json(item, state);
            }
        }
        JsonValue::Object(entries) => {
            6u8.hash(state);
            entries.len().hash(state);
            for (k, v) in entries {
                k.hash(state);
                hash_json(v, state);
            }
        }
    }
}

/// Borrowed parameter value passed into `PreparedPlan::start` without copying.
#[derive(Clone, Copy, Debug)]
pub enum ParamValue<'a> {
    /// Null parameter value.
    Null,
    /// Boolean parameter.
    Bool(bool),
    /// Signed 64-bit integer parameter.
    Int64(i64),
    /// IEEE-754 64-bit float parameter.
    Float64(f64),
    /// UTC timestamp parameter in nanoseconds.
    Timestamp(i64),
    /// Borrowed UTF-8 string parameter.
    String(&'a str),
    /// Borrowed byte slice parameter.
    Bytes(&'a [u8]),
    /// Borrowed JSON parameter.
    Json(&'a JsonValue),
    /// Borrowed list of scalar values (`IN (...)` lists).
    List(&'a [ScalarValue]),
    /// Borrowed fixed-length `f32` embedding vector.
    FixedVector(&'a [f32]),
}

impl ParamValue<'_> {
    /// Convert a borrowed parameter into an owned [`ScalarValue`] when needed (such as preparing once in `start`).
    pub fn to_owned(&self) -> ScalarValue {
        match *self {
            Self::Null => ScalarValue::Null,
            Self::Bool(b) => ScalarValue::Bool(b),
            Self::Int64(i) => ScalarValue::Int64(i),
            Self::Float64(f) => ScalarValue::Float64(f),
            Self::Timestamp(t) => ScalarValue::Timestamp(t),
            Self::String(s) => ScalarValue::String(s.to_owned()),
            Self::Bytes(b) => ScalarValue::Bytes(b.to_vec()),
            Self::Json(j) => ScalarValue::Json(j.clone()),
            Self::List(l) => ScalarValue::List(l.to_vec()),
            Self::FixedVector(v) => ScalarValue::FixedVector(v.to_vec()),
        }
    }

    /// Deterministic total ordering, identical to [`ScalarValue::total_cmp`] on the same values.
    ///
    /// Same-variant pairs, the common case, are decided first; mixed variants and the
    /// nested containers go through out-of-line helpers so the inlined body stays small.
    #[inline]
    pub fn total_cmp(&self, other: &ParamValue<'_>) -> Ordering {
        match (self, other) {
            (ParamValue::Int64(a), ParamValue::Int64(b)) => a.cmp(b),
            (ParamValue::Float64(a), ParamValue::Float64(b)) => canon_f64_cmp(*a, *b),
            (ParamValue::Timestamp(a), ParamValue::Timestamp(b)) => a.cmp(b),
            (ParamValue::String(a), ParamValue::String(b)) => a.cmp(b),
            (ParamValue::Bytes(a), ParamValue::Bytes(b)) => a.cmp(b),
            (ParamValue::Bool(a), ParamValue::Bool(b)) => a.cmp(b),
            (ParamValue::Null, ParamValue::Null) => Ordering::Equal,
            _ => param_total_cmp_slow(self, other),
        }
    }

    /// Returns `true` if `self` is [`ParamValue::Null`].
    pub fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    /// Returns `true` if `self` matches `expected`.
    pub fn matches_type(&self, expected: &DataType) -> bool {
        match (self, expected) {
            (Self::Null, _) => true,
            (_, DataType::Null) => matches!(self, Self::Null),
            (Self::Bool(_), DataType::Bool)
            | (Self::Int64(_), DataType::Int64)
            | (Self::Float64(_), DataType::Float64)
            | (Self::Timestamp(_), DataType::Timestamp)
            | (Self::String(_), DataType::String)
            | (Self::Bytes(_), DataType::Bytes)
            | (Self::Json(_), DataType::Json) => true,
            (Self::List(items), DataType::List(elem_ty)) => {
                items.iter().all(|item| item.matches_type(elem_ty))
            }
            (Self::List(items), DataType::Tuple(field_tys)) => {
                items.len() == field_tys.len()
                    && items
                        .iter()
                        .zip(field_tys.iter())
                        .all(|(item, ty)| item.matches_type(ty))
            }
            (Self::FixedVector(v), DataType::FixedVector(dim)) => v.len() == *dim as usize,
            _ => false,
        }
    }
}

/// Mixed-variant and nested-container arm of [`ParamValue::total_cmp`].
#[inline(never)]
fn param_total_cmp_slow(a: &ParamValue<'_>, b: &ParamValue<'_>) -> Ordering {
    fn rank(v: &ParamValue<'_>) -> u8 {
        match v {
            ParamValue::Null => 0,
            ParamValue::Bool(_) => 1,
            ParamValue::Int64(_) => 2,
            ParamValue::Float64(_) => 3,
            ParamValue::Timestamp(_) => 4,
            ParamValue::String(_) => 5,
            ParamValue::Bytes(_) => 6,
            ParamValue::Json(_) => 7,
            ParamValue::List(_) => 8,
            ParamValue::FixedVector(_) => 9,
        }
    }
    match (a, b) {
        (ParamValue::Int64(x), ParamValue::Float64(y)) => cmp_i64_f64(*x, *y),
        (ParamValue::Float64(x), ParamValue::Int64(y)) => cmp_i64_f64(*y, *x).reverse(),
        (ParamValue::Json(x), ParamValue::Json(y)) => x.total_cmp(y),
        (ParamValue::List(x), ParamValue::List(y)) => {
            for (p, q) in x.iter().zip(y.iter()) {
                let ord = p.total_cmp(q);
                if ord != Ordering::Equal {
                    return ord;
                }
            }
            x.len().cmp(&y.len())
        }
        (ParamValue::FixedVector(x), ParamValue::FixedVector(y)) => {
            for (p, q) in x.iter().zip(y.iter()) {
                let ord = canon_f32_cmp(*p, *q);
                if ord != Ordering::Equal {
                    return ord;
                }
            }
            x.len().cmp(&y.len())
        }
        _ => rank(a).cmp(&rank(b)),
    }
}

/// Sort direction for `Sort` and `TopK` keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SortDir {
    /// Ascending order.
    Asc = 0,
    /// Descending order.
    Desc = 1,
}

/// Null placement rule for `Sort` and `TopK` keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum NullOrder {
    /// Nulls sort before all non-null values.
    NullsFirst = 0,
    /// Nulls sort after all non-null values.
    NullsLast = 1,
}

/// Built-in aggregate accumulator kinds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum AggregateKind {
    /// Count of non-null rows (or all rows when input is constant/null-free).
    Count = 0,
    /// Count of distinct non-null values.
    CountDistinct = 1,
    /// Sum of numeric values.
    Sum = 2,
    /// Arithmetic mean of numeric values.
    Avg = 3,
    /// Minimum non-null value.
    Min = 4,
    /// Maximum non-null value.
    Max = 5,
}

/// Cost class declared by a dialect function for adaptive filter predicate ordering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum CostClass {
    /// Fixed-width integer/boolean/float arithmetic or comparison.
    Cheap = 0,
    /// String prefix/byte comparison or JSON lookup.
    Medium = 1,
    /// Regex/LIKE, vector distance, or complex scalar UDF.
    Expensive = 2,
}

/// SIMD capability tier available on a target CPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum SimdTier {
    /// Portable scalar fallback present on every target.
    Scalar = 0,
    /// x86_64 baseline 128-bit SSE2.
    Sse2 = 1,
    /// x86_64 256-bit AVX2.
    Avx2 = 2,
    /// x86_64 512-bit AVX-512.
    Avx512 = 3,
    /// aarch64 128-bit NEON.
    Neon = 4,
    /// wasm32 128-bit `simd128`.
    Simd128 = 5,
}

impl SimdTier {
    /// Cap a detected hardware tier cleanly without conflating orthogonal CPU architectures.
    pub fn cap_for_arch(detected: Self, max_tier: Self) -> Self {
        if max_tier == Self::Scalar {
            return Self::Scalar;
        }
        match detected {
            Self::Scalar => Self::Scalar,
            Self::Sse2 | Self::Avx2 | Self::Avx512 => match max_tier {
                Self::Scalar | Self::Sse2 | Self::Avx2 | Self::Avx512 => detected.min(max_tier),
                Self::Neon | Self::Simd128 => detected,
            },
            Self::Neon => Self::Neon,
            Self::Simd128 => Self::Simd128,
        }
    }
}

/// Normalize `-0.0` to `+0.0` and all NaNs to a single canonical quiet NaN bit pattern.
#[inline]
pub fn canon_f64_bits(v: f64) -> u64 {
    if v == 0.0 {
        0.0f64.to_bits()
    } else if v.is_nan() {
        f64::NAN.to_bits()
    } else {
        v.to_bits()
    }
}

/// Canonical total comparison for `f64` consistent with [`canon_f64_bits`].
#[inline]
pub fn canon_f64_cmp(a: f64, b: f64) -> Ordering {
    f64::from_bits(canon_f64_bits(a)).total_cmp(&f64::from_bits(canon_f64_bits(b)))
}

/// Canonical total comparison for `f32` normalizing `-0.0` and NaNs.
#[inline]
fn canon_f32_cmp(a: f32, b: f32) -> Ordering {
    let ca = if a == 0.0 {
        0.0f32
    } else if a.is_nan() {
        f32::NAN
    } else {
        a
    };
    let cb = if b == 0.0 {
        0.0f32
    } else if b.is_nan() {
        f32::NAN
    } else {
        b
    };
    ca.total_cmp(&cb)
}

/// If `v` equals an exact `i64` mathematically, return `Some(i64)`.
#[inline]
pub fn exact_f64_as_i64(v: f64) -> Option<i64> {
    if !v.is_finite() || v.fract() != 0.0 {
        return None;
    }
    if !(-9_223_372_036_854_775_808.0f64..9_223_372_036_854_775_808.0f64).contains(&v) {
        return None;
    }
    Some(v as i64)
}

/// The 64-bit word a Float64 key cell mixes into the hash: an exact `i64` as that integer (so 3.0
/// and Int64 3 hash alike), `-0.0` as 0 and every NaN as one NaN.
#[inline]
pub fn f64_key_word(v: f64) -> u64 {
    match exact_f64_as_i64(v) {
        Some(i) => i as u64,
        None => canon_f64_bits(v),
    }
}

/// Exact transitive comparison between `i64` and `f64` (consistent with [`canon_f64_cmp`] and `hash_into`).
#[inline]
pub fn cmp_i64_f64(a: i64, b: f64) -> Ordering {
    if b.is_nan() {
        return Ordering::Less;
    }
    if b.is_infinite() {
        return if b.is_sign_positive() {
            Ordering::Less
        } else {
            Ordering::Greater
        };
    }
    if b < -9_223_372_036_854_775_808.0f64 {
        return Ordering::Greater;
    }
    if b >= 9_223_372_036_854_775_808.0f64 {
        return Ordering::Less;
    }
    let trunc = b.trunc() as i64;
    match a.cmp(&trunc) {
        Ordering::Equal => {
            let frac = b.fract();
            if frac > 0.0 {
                Ordering::Less
            } else if frac < 0.0 {
                Ordering::Greater
            } else {
                Ordering::Equal
            }
        }
        other => other,
    }
}
