//! Blocking relational operators with strict `Ledger` memory accounting and `SpillStore` spills:
//! - [`ExternalSort`] on normalized byte sort keys with k-way run merging.
//! - [`BoundedTopK`] heap bounded by `limit + offset`.
//! - [`ExternalHashGroupBy`] with open addressing, page+offset row references, and arrival order.
//! - [`HashJoinTable`] built-once store with 1-byte fingerprint slot tags.
//! - [`NestJoinState`], [`DistinctState`], [`SetOpState`], and [`RankFusionState`].

use core::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::Arc;

use rapidhash::{RapidHashMap, RapidHashSet};
use sagax_core::{
    AggregateKind, DataType, Dialect, JsonValue, Ledger, NullOrder, Result, SagaxError,
    ScalarValue, SortDir, SpillHandle, SpillStore,
};
use sagax_data::SortKeyEncoder;
use sagax_plan::{JoinKind, SetOpKind};

/// Estimate heap bytes occupied by one scalar row for ledger accounting.
pub fn row_approx_bytes(row: &[ScalarValue]) -> usize {
    let mut total = 24 + row.len() * core::mem::size_of::<ScalarValue>();
    for v in row {
        total += scalar_extra_bytes(v);
    }
    total
}

fn scalar_extra_bytes(v: &ScalarValue) -> usize {
    match v {
        ScalarValue::String(s) => s.len(),
        ScalarValue::Bytes(b) => b.len(),
        ScalarValue::FixedVector(vec) => vec.len() * 4,
        ScalarValue::List(items) => {
            items.len() * core::mem::size_of::<ScalarValue>()
                + items.iter().map(scalar_extra_bytes).sum::<usize>()
        }
        ScalarValue::Json(j) => json_extra_bytes(j),
        _ => 0,
    }
}

fn json_extra_bytes(j: &JsonValue) -> usize {
    match j {
        JsonValue::String(s) => s.len(),
        JsonValue::Array(items) => items.iter().map(json_extra_bytes).sum::<usize>() + 24,
        JsonValue::Object(entries) => entries
            .iter()
            .map(|(k, v)| k.len() + json_extra_bytes(v) + 24)
            .sum(),
        _ => 8,
    }
}

/// Encode a composite sort key from evaluated key values.
pub fn encode_composite_sort_key(
    key_vals: &[ScalarValue],
    specs: &[(SortDir, NullOrder)],
    out: &mut Vec<u8>,
) {
    out.clear();
    for (v, &(dir, nulls)) in key_vals.iter().zip(specs.iter()) {
        SortKeyEncoder::encode_one(v, dir, nulls, out);
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct KeyedRow {
    sort_key: Vec<u8>,
    row: Vec<ScalarValue>,
}

/// Binary serialization for spilled sorted runs.
fn write_scalar(out: &mut Vec<u8>, v: &ScalarValue) {
    match v {
        ScalarValue::Null => out.push(0),
        ScalarValue::Bool(b) => {
            out.push(1);
            out.push(u8::from(*b));
        }
        ScalarValue::Int64(i) => {
            out.push(2);
            out.extend_from_slice(&i.to_le_bytes());
        }
        ScalarValue::Float64(f) => {
            out.push(3);
            out.extend_from_slice(&f.to_le_bytes());
        }
        ScalarValue::Timestamp(t) => {
            out.push(4);
            out.extend_from_slice(&t.to_le_bytes());
        }
        ScalarValue::String(s) => {
            out.push(5);
            out.extend_from_slice(&(s.len() as u32).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        }
        ScalarValue::Bytes(b) => {
            out.push(6);
            out.extend_from_slice(&(b.len() as u32).to_le_bytes());
            out.extend_from_slice(b);
        }
        ScalarValue::Json(j) => {
            out.push(7);
            write_json(out, j);
        }
        ScalarValue::List(items) => {
            out.push(8);
            out.extend_from_slice(&(items.len() as u32).to_le_bytes());
            for item in items {
                write_scalar(out, item);
            }
        }
        ScalarValue::FixedVector(vec) => {
            out.push(9);
            out.extend_from_slice(&(vec.len() as u32).to_le_bytes());
            for f in vec {
                out.extend_from_slice(&f.to_le_bytes());
            }
        }
    }
}

fn write_json(out: &mut Vec<u8>, j: &JsonValue) {
    match j {
        JsonValue::Null => out.push(0),
        JsonValue::Bool(b) => {
            out.push(1);
            out.push(u8::from(*b));
        }
        JsonValue::Int(i) => {
            out.push(2);
            out.extend_from_slice(&i.to_le_bytes());
        }
        JsonValue::Float(f) => {
            out.push(3);
            out.extend_from_slice(&f.to_le_bytes());
        }
        JsonValue::String(s) => {
            out.push(4);
            out.extend_from_slice(&(s.len() as u32).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        }
        JsonValue::Array(items) => {
            out.push(5);
            out.extend_from_slice(&(items.len() as u32).to_le_bytes());
            for item in items {
                write_json(out, item);
            }
        }
        JsonValue::Object(entries) => {
            out.push(6);
            out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
            for (k, v) in entries {
                out.extend_from_slice(&(k.len() as u32).to_le_bytes());
                out.extend_from_slice(k.as_bytes());
                write_json(out, v);
            }
        }
    }
}

fn read_u32(bytes: &[u8], pos: &mut usize) -> Result<u32> {
    let s = bytes
        .get(*pos..*pos + 4)
        .ok_or_else(|| SagaxError::Spill("unexpected EOF reading u32".to_owned()))?;
    *pos += 4;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_scalar(bytes: &[u8], pos: &mut usize) -> Result<ScalarValue> {
    let tag = *bytes
        .get(*pos)
        .ok_or_else(|| SagaxError::Spill("unexpected EOF reading scalar".to_owned()))?;
    *pos += 1;
    match tag {
        0 => Ok(ScalarValue::Null),
        1 => {
            let b = *bytes
                .get(*pos)
                .ok_or_else(|| SagaxError::Spill("EOF bool".to_owned()))?;
            *pos += 1;
            Ok(ScalarValue::Bool(b != 0))
        }
        2 => {
            let s = bytes
                .get(*pos..*pos + 8)
                .ok_or_else(|| SagaxError::Spill("EOF i64".to_owned()))?;
            *pos += 8;
            Ok(ScalarValue::Int64(i64::from_le_bytes(
                s.try_into().map_err(|_| SagaxError::Spill("bad i64".to_owned()))?,
            )))
        }
        3 => {
            let s = bytes
                .get(*pos..*pos + 8)
                .ok_or_else(|| SagaxError::Spill("EOF f64".to_owned()))?;
            *pos += 8;
            Ok(ScalarValue::Float64(f64::from_le_bytes(
                s.try_into().map_err(|_| SagaxError::Spill("bad f64".to_owned()))?,
            )))
        }
        4 => {
            let s = bytes
                .get(*pos..*pos + 8)
                .ok_or_else(|| SagaxError::Spill("EOF ts".to_owned()))?;
            *pos += 8;
            Ok(ScalarValue::Timestamp(i64::from_le_bytes(
                s.try_into().map_err(|_| SagaxError::Spill("bad ts".to_owned()))?,
            )))
        }
        5 => {
            let len = read_u32(bytes, pos)? as usize;
            let raw = bytes
                .get(*pos..*pos + len)
                .ok_or_else(|| SagaxError::Spill("EOF string".to_owned()))?;
            *pos += len;
            let s = core::str::from_utf8(raw)
                .map_err(|_| SagaxError::Spill("bad utf8".to_owned()))?
                .to_owned();
            Ok(ScalarValue::String(s))
        }
        6 => {
            let len = read_u32(bytes, pos)? as usize;
            let raw = bytes
                .get(*pos..*pos + len)
                .ok_or_else(|| SagaxError::Spill("EOF bytes".to_owned()))?;
            *pos += len;
            Ok(ScalarValue::Bytes(raw.to_vec()))
        }
        7 => Ok(ScalarValue::Json(read_json(bytes, pos)?)),
        8 => {
            let len = read_u32(bytes, pos)? as usize;
            let mut items = Vec::with_capacity(len.min(256));
            for _ in 0..len {
                items.push(read_scalar(bytes, pos)?);
            }
            Ok(ScalarValue::List(items))
        }
        9 => {
            let len = read_u32(bytes, pos)? as usize;
            let mut vec = Vec::with_capacity(len.min(4096));
            for _ in 0..len {
                let s = bytes
                    .get(*pos..*pos + 4)
                    .ok_or_else(|| SagaxError::Spill("EOF f32".to_owned()))?;
                *pos += 4;
                vec.push(f32::from_le_bytes([s[0], s[1], s[2], s[3]]));
            }
            Ok(ScalarValue::FixedVector(vec))
        }
        _ => Err(SagaxError::Spill(format!("bad scalar tag {tag}"))),
    }
}

fn read_json(bytes: &[u8], pos: &mut usize) -> Result<JsonValue> {
    let tag = *bytes
        .get(*pos)
        .ok_or_else(|| SagaxError::Spill("EOF json".to_owned()))?;
    *pos += 1;
    match tag {
        0 => Ok(JsonValue::Null),
        1 => {
            let b = *bytes
                .get(*pos)
                .ok_or_else(|| SagaxError::Spill("EOF json bool".to_owned()))?;
            *pos += 1;
            Ok(JsonValue::Bool(b != 0))
        }
        2 => {
            let s = bytes
                .get(*pos..*pos + 8)
                .ok_or_else(|| SagaxError::Spill("EOF json i64".to_owned()))?;
            *pos += 8;
            Ok(JsonValue::Int(i64::from_le_bytes(
                s.try_into().map_err(|_| SagaxError::Spill("bad i64".to_owned()))?,
            )))
        }
        3 => {
            let s = bytes
                .get(*pos..*pos + 8)
                .ok_or_else(|| SagaxError::Spill("EOF json f64".to_owned()))?;
            *pos += 8;
            Ok(JsonValue::Float(f64::from_le_bytes(
                s.try_into().map_err(|_| SagaxError::Spill("bad f64".to_owned()))?,
            )))
        }
        4 => {
            let len = read_u32(bytes, pos)? as usize;
            let raw = bytes
                .get(*pos..*pos + len)
                .ok_or_else(|| SagaxError::Spill("EOF json str".to_owned()))?;
            *pos += len;
            Ok(JsonValue::String(
                core::str::from_utf8(raw)
                    .map_err(|_| SagaxError::Spill("bad json utf8".to_owned()))?
                    .to_owned(),
            ))
        }
        5 => {
            let len = read_u32(bytes, pos)? as usize;
            let mut items = Vec::with_capacity(len.min(256));
            for _ in 0..len {
                items.push(read_json(bytes, pos)?);
            }
            Ok(JsonValue::Array(items))
        }
        6 => {
            let len = read_u32(bytes, pos)? as usize;
            let mut entries = Vec::with_capacity(len.min(256));
            for _ in 0..len {
                let klen = read_u32(bytes, pos)? as usize;
                let kraw = bytes
                    .get(*pos..*pos + klen)
                    .ok_or_else(|| SagaxError::Spill("EOF json key".to_owned()))?;
                *pos += klen;
                let k = core::str::from_utf8(kraw)
                    .map_err(|_| SagaxError::Spill("bad json key utf8".to_owned()))?
                    .to_owned();
                let v = read_json(bytes, pos)?;
                entries.push((k, v));
            }
            Ok(JsonValue::Object(entries))
        }
        _ => Err(SagaxError::Spill(format!("bad json tag {tag}"))),
    }
}

fn serialize_keyed_row(kr: &KeyedRow, out: &mut Vec<u8>) {
    out.extend_from_slice(&(kr.sort_key.len() as u32).to_le_bytes());
    out.extend_from_slice(&kr.sort_key);
    out.extend_from_slice(&(kr.row.len() as u32).to_le_bytes());
    for v in &kr.row {
        write_scalar(out, v);
    }
}

fn deserialize_keyed_row(bytes: &[u8], pos: &mut usize) -> Result<KeyedRow> {
    let klen = read_u32(bytes, pos)? as usize;
    let key_slice = bytes
        .get(*pos..*pos + klen)
        .ok_or_else(|| SagaxError::Spill("EOF sort key".to_owned()))?;
    *pos += klen;
    let rlen = read_u32(bytes, pos)? as usize;
    let mut row = Vec::with_capacity(rlen.min(256));
    for _ in 0..rlen {
        row.push(read_scalar(bytes, pos)?);
    }
    Ok(KeyedRow {
        sort_key: key_slice.to_vec(),
        row,
    })
}

/// Blocking external merge sort over normalized byte keys, bounded by [`Ledger`].
pub struct ExternalSort {
    ledger: Arc<dyn Ledger>,
    spill: Arc<dyn SpillStore>,
    soft_budget_bytes: usize,
    held_bytes: usize,
    rows: Vec<KeyedRow>,
    spilled_runs: Vec<SpillHandle>,
    seq: usize,
}

impl ExternalSort {
    /// Create a new external sorter charging every buffered row to `ledger`.
    pub fn new(
        ledger: Arc<dyn Ledger>,
        spill: Arc<dyn SpillStore>,
        soft_budget_bytes: usize,
    ) -> Self {
        Self {
            ledger,
            spill,
            soft_budget_bytes: soft_budget_bytes.max(1024),
            held_bytes: 0,
            rows: Vec::new(),
            spilled_runs: Vec::new(),
            seq: 0,
        }
    }

    /// Push a row with its encoded sort key, spilling a sorted run if memory budget is reached.
    pub fn push(&mut self, mut sort_key: Vec<u8>, row: Vec<ScalarValue>) -> Result<()> {
        // Append tie-breaker sequence number to preserve input stability across merges?
        // Wait: standard SQL sort needn't preserve input stability, or we can leave key exact.
        let need = row_approx_bytes(&row) + sort_key.len() + 16;
        let would_exceed = self.held_bytes + need > self.soft_budget_bytes;
        if would_exceed && !self.rows.is_empty() {
            self.spill_current_run()?;
        }
        if self.ledger.try_reserve(need).is_err() {
            if !self.rows.is_empty() {
                self.spill_current_run()?;
            }
            self.ledger.try_reserve(need)?;
        }
        self.held_bytes += need;
        sort_key.reserve(0);
        self.rows.push(KeyedRow { sort_key, row });
        self.seq += 1;
        Ok(())
    }

    fn spill_current_run(&mut self) -> Result<()> {
        self.rows.sort_unstable_by(|a, b| a.sort_key.cmp(&b.sort_key));
        let mut buf = Vec::new();
        for kr in &self.rows {
            serialize_keyed_row(kr, &mut buf);
        }
        let handle = self.spill.create_spill()?;
        self.spill.write_spill(handle, &buf)?;
        self.spilled_runs.push(handle);
        self.rows.clear();
        if self.held_bytes > 0 {
            self.ledger.release(self.held_bytes);
            self.held_bytes = 0;
        }
        Ok(())
    }

    /// Sort all rows (merging spilled runs if any) and return the ordered output rows.
    pub fn finish(mut self) -> Result<Vec<Vec<ScalarValue>>> {
        self.rows.sort_unstable_by(|a, b| a.sort_key.cmp(&b.sort_key));
        if self.spilled_runs.is_empty() {
            let out = core::mem::take(&mut self.rows)
                .into_iter()
                .map(|kr| kr.row)
                .collect();
            return Ok(out);
        }

        // Load and k-way merge spilled runs together with remaining in-memory rows.
        let mut streams: Vec<std::vec::IntoIter<KeyedRow>> =
            Vec::with_capacity(self.spilled_runs.len() + 1);
        if !self.rows.is_empty() {
            streams.push(core::mem::take(&mut self.rows).into_iter());
        }
        for handle in self.spilled_runs.drain(..) {
            let mut all_bytes = Vec::new();
            let mut offset = 0u64;
            loop {
                let chunk = self.spill.read_spill(handle, offset, 256 * 1024)?;
                if chunk.is_empty() {
                    break;
                }
                offset += chunk.len() as u64;
                all_bytes.extend_from_slice(&chunk);
            }
            self.spill.drop_spill(handle);
            let mut run_rows = Vec::new();
            let mut pos = 0usize;
            while pos < all_bytes.len() {
                run_rows.push(deserialize_keyed_row(&all_bytes, &mut pos)?);
            }
            streams.push(run_rows.into_iter());
        }

        struct MergeEntry {
            kr: KeyedRow,
            stream_idx: usize,
        }
        impl PartialEq for MergeEntry {
            fn eq(&self, other: &Self) -> bool {
                self.kr.sort_key == other.kr.sort_key
            }
        }
        impl Eq for MergeEntry {}
        impl PartialOrd for MergeEntry {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }
        impl Ord for MergeEntry {
            fn cmp(&self, other: &Self) -> Ordering {
                // Reverse for min-heap behavior in BinaryHeap.
                other.kr.sort_key.cmp(&self.kr.sort_key)
            }
        }

        let mut heap = BinaryHeap::with_capacity(streams.len());
        for (idx, st) in streams.iter_mut().enumerate() {
            if let Some(first) = st.next() {
                heap.push(MergeEntry {
                    kr: first,
                    stream_idx: idx,
                });
            }
        }
        let mut out = Vec::new();
        while let Some(top) = heap.pop() {
            out.push(top.kr.row);
            if let Some(next) = streams[top.stream_idx].next() {
                heap.push(MergeEntry {
                    kr: next,
                    stream_idx: top.stream_idx,
                });
            }
        }
        Ok(out)
    }
}

impl Drop for ExternalSort {
    fn drop(&mut self) {
        for h in self.spilled_runs.drain(..) {
            self.spill.drop_spill(h);
        }
        if self.held_bytes > 0 {
            self.ledger.release(self.held_bytes);
            self.held_bytes = 0;
        }
    }
}

/// Bounded top-k sort holding at most `limit + offset` rows in a max-heap.
pub struct BoundedTopK {
    cap: usize,
    offset: usize,
    heap: BinaryHeap<TopKEntry>,
    seq: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct TopKEntry {
    sort_key: Vec<u8>,
    seq: u64,
    row: Vec<ScalarValue>,
}

impl PartialOrd for TopKEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for TopKEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.sort_key
            .cmp(&other.sort_key)
            .then_with(|| self.seq.cmp(&other.seq))
    }
}

impl BoundedTopK {
    /// Create a bounded top-k heap keeping `limit` rows after `offset`.
    pub fn new(limit: usize, offset: usize) -> Self {
        let cap = limit.saturating_add(offset);
        Self {
            cap,
            offset,
            heap: BinaryHeap::with_capacity(cap.min(4096) + 1),
            seq: 0,
        }
    }

    /// Offer one row with its normalized sort key.
    pub fn push(&mut self, sort_key: Vec<u8>, row: Vec<ScalarValue>) {
        if self.cap == 0 {
            return;
        }
        let seq = self.seq;
        self.seq += 1;
        if self.heap.len() < self.cap {
            self.heap.push(TopKEntry { sort_key, seq, row });
        } else if let Some(worst) = self.heap.peek() {
            if sort_key < worst.sort_key {
                self.heap.pop();
                self.heap.push(TopKEntry { sort_key, seq, row });
            }
        }
    }

    /// Drain sorted rows skipping `offset`.
    pub fn finish(self) -> Vec<Vec<ScalarValue>> {
        let mut items = self.heap.into_sorted_vec();
        if self.offset >= items.len() {
            return Vec::new();
        }
        items.drain(0..self.offset);
        items.into_iter().map(|e| e.row).collect()
    }
}

/// Hash wrapper for group/join keys obeying `ScalarValue::total_cmp`.
#[derive(Clone, Debug)]
pub struct HashableKey(pub Vec<ScalarValue>);

impl PartialEq for HashableKey {
    fn eq(&self, other: &Self) -> bool {
        self.0.len() == other.0.len()
            && self
                .0
                .iter()
                .zip(other.0.iter())
                .all(|(a, b)| a.total_cmp(b) == Ordering::Equal)
    }
}

impl Eq for HashableKey {}

impl core::hash::Hash for HashableKey {
    fn hash<H>(&self, state: &mut H)
    where
        H: core::hash::Hasher,
    {
        for v in &self.0 {
            v.hash_into(state);
        }
    }
}

/// Page + offset address inside paged group storage (no raw pointers, spillable as-is).
#[derive(Clone, Copy, Debug)]
struct RowAddr {
    page_idx: u32,
    row_idx: u32,
}

#[derive(Clone, Debug)]
enum Accumulator {
    Count(i64),
    CountDistinct(RapidHashSet<HashableKey>),
    Sum {
        int_sum: i64,
        float_sum: f64,
        has_float: bool,
        count: usize,
    },
    Avg {
        sum: f64,
        count: usize,
    },
    Min(Option<ScalarValue>),
    Max(Option<ScalarValue>),
}

impl Accumulator {
    fn new(kind: AggregateKind) -> Self {
        match kind {
            AggregateKind::Count => Self::Count(0),
            AggregateKind::CountDistinct => Self::CountDistinct(RapidHashSet::default()),
            AggregateKind::Sum => Self::Sum {
                int_sum: 0,
                float_sum: 0.0,
                has_float: false,
                count: 0,
            },
            AggregateKind::Avg => Self::Avg { sum: 0.0, count: 0 },
            AggregateKind::Min => Self::Min(None),
            AggregateKind::Max => Self::Max(None),
        }
    }

    fn update(&mut self, val: &ScalarValue, dialect: &dyn Dialect) -> Result<()> {
        if val.is_null() {
            return Ok(());
        }
        match self {
            Self::Count(c) => *c += 1,
            Self::CountDistinct(set) => {
                set.insert(HashableKey(vec![val.clone()]));
            }
            Self::Sum {
                int_sum,
                float_sum,
                has_float,
                count,
            } => {
                *count += 1;
                match val {
                    ScalarValue::Int64(i) if !*has_float => {
                        *int_sum = int_sum
                            .checked_add(*i)
                            .ok_or_else(|| SagaxError::Execution("sum overflow".to_owned()))?;
                    }
                    ScalarValue::Int64(i) => *float_sum += *i as f64,
                    ScalarValue::Float64(f) => {
                        if !*has_float {
                            *float_sum = *int_sum as f64;
                            *has_float = true;
                        }
                        *float_sum += *f;
                    }
                    other => {
                        return Err(SagaxError::Execution(format!(
                            "Sum invalid value {other:?}"
                        )));
                    }
                }
            }
            Self::Avg { sum, count } => {
                *count += 1;
                match val {
                    ScalarValue::Int64(i) => *sum += *i as f64,
                    ScalarValue::Float64(f) => *sum += *f,
                    other => {
                        return Err(SagaxError::Execution(format!(
                            "Avg invalid value {other:?}"
                        )));
                    }
                }
            }
            Self::Min(best) => {
                if best
                    .as_ref()
                    .is_none_or(|b| dialect.compare(val, b) == Ordering::Less)
                {
                    *best = Some(val.clone());
                }
            }
            Self::Max(best) => {
                if best
                    .as_ref()
                    .is_none_or(|b| dialect.compare(val, b) == Ordering::Greater)
                {
                    *best = Some(val.clone());
                }
            }
        }
        Ok(())
    }

    fn finalize(self) -> ScalarValue {
        match self {
            Self::Count(c) => ScalarValue::Int64(c),
            Self::CountDistinct(set) => ScalarValue::Int64(set.len() as i64),
            Self::Sum {
                int_sum,
                float_sum,
                has_float,
                count,
            } => {
                if count == 0 {
                    ScalarValue::Null
                } else if has_float {
                    ScalarValue::Float64(float_sum)
                } else {
                    ScalarValue::Int64(int_sum)
                }
            }
            Self::Avg { sum, count } => {
                if count == 0 {
                    ScalarValue::Null
                } else {
                    ScalarValue::Float64(sum / (count as f64))
                }
            }
            Self::Min(b) | Self::Max(b) => b.unwrap_or(ScalarValue::Null),
        }
    }
}

#[derive(Clone, Debug)]
struct GroupSlot {
    hash: u64,
    key: HashableKey,
    accs: Vec<Accumulator>,
    member_addrs: Vec<RowAddr>,
}

/// External open-addressed hash aggregation storing paged group keys and member rows.
pub struct ExternalHashGroupBy {
    agg_kinds: Vec<AggregateKind>,
    keep_members: bool,
    is_ungrouped: bool,
    ledger: Arc<dyn Ledger>,
    spill: Arc<dyn SpillStore>,
    held_bytes: usize,
    soft_budget: usize,
    slots: Vec<Option<usize>>,
    groups: Vec<GroupSlot>,
    pages: Vec<Vec<Vec<ScalarValue>>>,
    spilled_rows: Vec<SpillHandle>,
    agg_meta: Vec<(AggregateKind, bool)>,
}

impl ExternalHashGroupBy {
    /// Construct a new grouped/ungrouped aggregator.
    pub fn new(
        agg_kinds: Vec<AggregateKind>,
        keep_members: bool,
        is_ungrouped: bool,
        ledger: Arc<dyn Ledger>,
        spill: Arc<dyn SpillStore>,
        soft_budget: usize,
    ) -> Self {
        Self {
            agg_meta: agg_kinds.iter().map(|&k| (k, false)).collect(),
            agg_kinds,
            keep_members,
            is_ungrouped,
            ledger,
            spill,
            held_bytes: 0,
            soft_budget: soft_budget.max(4096),
            slots: vec![None; 64],
            groups: Vec::new(),
            pages: vec![Vec::new()],
            spilled_rows: Vec::new(),
        }
    }

    fn hash_key(key: &HashableKey) -> u64 {
        use core::hash::Hash;
        let mut h = rapidhash::fast::RapidHasher::default_const();
        key.hash(&mut h);
        core::hash::Hasher::finish(&h)
    }

    fn rehash(&mut self, new_cap: usize) {
        let mut new_slots = vec![None; new_cap];
        let mask = new_cap - 1;
        for (gid, grp) in self.groups.iter().enumerate() {
            let mut idx = (grp.hash as usize) & mask;
            while new_slots[idx].is_some() {
                idx = (idx + 1) & mask;
            }
            new_slots[idx] = Some(gid);
        }
        self.slots = new_slots;
    }

    /// Feed one row into the group table.
    pub fn push(
        &mut self,
        key: Vec<ScalarValue>,
        agg_inputs: &[Option<ScalarValue>],
        full_row: Option<Vec<ScalarValue>>,
        dialect: &dyn Dialect,
    ) -> Result<()> {
        let hk = HashableKey(key);
        let hash = Self::hash_key(&hk);
        if (self.groups.len() + 1) * 4 >= self.slots.len() * 3 {
            self.rehash(self.slots.len() * 2);
        }
        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        let gid = loop {
            match self.slots[idx] {
                None => {
                    let charge = 64 + hk.0.iter().map(scalar_extra_bytes).sum::<usize>();
                    if self.held_bytes + charge > self.soft_budget && !self.keep_members {
                        // Spill raw group member record if we cannot grow in-memory groups.
                        if self.ledger.try_reserve(charge).is_err() {
                            return self.spill_input_row(hk, agg_inputs);
                        }
                    } else {
                        self.ledger.try_reserve(charge)?;
                    }
                    self.held_bytes += charge;
                    let new_id = self.groups.len();
                    let accs = self.agg_kinds.iter().copied().map(Accumulator::new).collect();
                    self.groups.push(GroupSlot {
                        hash,
                        key: hk,
                        accs,
                        member_addrs: Vec::new(),
                    });
                    self.slots[idx] = Some(new_id);
                    break new_id;
                }
                Some(existing) => {
                    if self.groups[existing].hash == hash && self.groups[existing].key == hk {
                        break existing;
                    }
                    idx = (idx + 1) & mask;
                }
            }
        };

        for (acc, val_opt) in self.groups[gid].accs.iter_mut().zip(agg_inputs.iter()) {
            if let Some(v) = val_opt {
                acc.update(v, dialect)?;
            }
        }
        if self.keep_members {
            if let Some(row) = full_row {
                let row_bytes = row_approx_bytes(&row);
                self.ledger.try_reserve(row_bytes)?;
                self.held_bytes += row_bytes;
                if self.pages.last().is_none_or(|p| p.len() >= 256) {
                    self.pages.push(Vec::with_capacity(256));
                }
                let page_idx = (self.pages.len() - 1) as u32;
                let row_idx = self.pages[page_idx as usize].len() as u32;
                self.pages[page_idx as usize].push(row);
                self.groups[gid]
                    .member_addrs
                    .push(RowAddr { page_idx, row_idx });
            }
        }
        Ok(())
    }

    fn spill_input_row(
        &mut self,
        hk: HashableKey,
        agg_inputs: &[Option<ScalarValue>],
    ) -> Result<()> {
        let handle = match self.spilled_rows.last() {
            Some(&h) => h,
            None => {
                let h = self.spill.create_spill()?;
                self.spilled_rows.push(h);
                h
            }
        };
        let mut buf = Vec::new();
        buf.extend_from_slice(&(hk.0.len() as u32).to_le_bytes());
        for v in &hk.0 {
            write_scalar(&mut buf, v);
        }
        buf.extend_from_slice(&(agg_inputs.len() as u32).to_le_bytes());
        for a in agg_inputs {
            match a {
                Some(v) => {
                    buf.push(1);
                    write_scalar(&mut buf, v);
                }
                None => buf.push(0),
            }
        }
        self.spill.write_spill(handle, &buf)
    }

    /// Finalize groups in arrival order.
    pub fn finish(mut self, dialect: &dyn Dialect) -> Result<Vec<Vec<ScalarValue>>> {
        // Replay any spilled rows into the group table.
        for handle in self.spilled_rows.drain(..) {
            let mut all = Vec::new();
            let mut offset = 0u64;
            loop {
                let chunk = self.spill.read_spill(handle, offset, 256 * 1024)?;
                if chunk.is_empty() {
                    break;
                }
                offset += chunk.len() as u64;
                all.extend_from_slice(&chunk);
            }
            self.spill.drop_spill(handle);
            let mut pos = 0usize;
            while pos < all.len() {
                let klen = read_u32(&all, &mut pos)? as usize;
                let mut key = Vec::with_capacity(klen);
                for _ in 0..klen {
                    key.push(read_scalar(&all, &mut pos)?);
                }
                let alen = read_u32(&all, &mut pos)? as usize;
                let mut inputs = Vec::with_capacity(alen);
                for _ in 0..alen {
                    let present = *all
                        .get(pos)
                        .ok_or_else(|| SagaxError::Spill("EOF agg opt".to_owned()))?;
                    pos += 1;
                    if present != 0 {
                        inputs.push(Some(read_scalar(&all, &mut pos)?));
                    } else {
                        inputs.push(None);
                    }
                }
                let hk = HashableKey(key);
                let hash = Self::hash_key(&hk);
                if (self.groups.len() + 1) * 4 >= self.slots.len() * 3 {
                    self.rehash(self.slots.len() * 2);
                }
                let mask = self.slots.len() - 1;
                let mut idx = (hash as usize) & mask;
                let gid = loop {
                    match self.slots[idx] {
                        None => {
                            let new_id = self.groups.len();
                            let accs = self.agg_kinds.iter().copied().map(Accumulator::new).collect();
                            self.groups.push(GroupSlot {
                                hash,
                                key: hk,
                                accs,
                                member_addrs: Vec::new(),
                            });
                            self.slots[idx] = Some(new_id);
                            break new_id;
                        }
                        Some(ex) if self.groups[ex].hash == hash && self.groups[ex].key == hk => {
                            break ex;
                        }
                        _ => idx = (idx + 1) & mask,
                    }
                };
                for (acc, val_opt) in self.groups[gid].accs.iter_mut().zip(inputs.iter()) {
                    if let Some(v) = val_opt {
                        acc.update(v, dialect)?;
                    }
                }
            }
        }

        if self.groups.is_empty() && self.is_ungrouped {
            let mut row = Vec::with_capacity(self.agg_meta.len() + usize::from(self.keep_members));
            for &(kind, _) in &self.agg_meta {
                row.push(Accumulator::new(kind).finalize());
            }
            if self.keep_members {
                row.push(ScalarValue::List(Vec::new()));
            }
            return Ok(vec![row]);
        }

        let mut out = Vec::with_capacity(self.groups.len());
        let pages = core::mem::take(&mut self.pages);
        for grp in core::mem::take(&mut self.groups) {
            let mut row = grp.key.0;
            for acc in grp.accs {
                row.push(acc.finalize());
            }
            if self.keep_members {
                let members: Vec<ScalarValue> = grp
                    .member_addrs
                    .into_iter()
                    .map(|addr| {
                        ScalarValue::List(
                            pages[addr.page_idx as usize][addr.row_idx as usize].clone(),
                        )
                    })
                    .collect();
                row.push(ScalarValue::List(members));
            }
            out.push(row);
        }
        Ok(out)
    }
}

impl Drop for ExternalHashGroupBy {
    fn drop(&mut self) {
        for h in self.spilled_rows.drain(..) {
            self.spill.drop_spill(h);
        }
        if self.held_bytes > 0 {
            self.ledger.release(self.held_bytes);
            self.held_bytes = 0;
        }
    }
}

/// Built-once hash join table storing contiguous rows with a 1-byte fingerprint tag per slot.
pub struct HashJoinTable {
    rows: Vec<Vec<ScalarValue>>,
    keys: Vec<HashableKey>,
    hashes: Vec<u64>,
    buckets: Vec<Vec<(u8, u32)>>,
    mask: usize,
    ledger: Arc<dyn Ledger>,
    held_bytes: usize,
    right_width: usize,
}

impl HashJoinTable {
    /// Create an empty hash join build buffer.
    pub fn new(ledger: Arc<dyn Ledger>, right_width: usize) -> Self {
        Self {
            rows: Vec::new(),
            keys: Vec::new(),
            hashes: Vec::new(),
            buckets: Vec::new(),
            mask: 0,
            ledger,
            held_bytes: 0,
            right_width,
        }
    }

    /// Insert one build-side row with its evaluated key columns (null keys are skipped per SQL semantics).
    pub fn push_build_row(&mut self, key: Vec<ScalarValue>, row: Vec<ScalarValue>) -> Result<()> {
        if key.iter().any(ScalarValue::is_null) {
            return Ok(());
        }
        let charge = row_approx_bytes(&row) + 32;
        self.ledger.try_reserve(charge)?;
        self.held_bytes += charge;
        let hk = HashableKey(key);
        let h = hash_key_slice(&hk);
        self.keys.push(hk);
        self.hashes.push(h);
        self.rows.push(row);
        Ok(())
    }

    /// Freeze the build side into a flat bucket directory with 1-byte filter tags.
    pub fn seal(&mut self) {
        let cap = (self.rows.len() * 2).max(16).next_power_of_two();
        self.mask = cap - 1;
        self.buckets = vec![Vec::new(); cap];
        for (row_idx, &h) in self.hashes.iter().enumerate() {
            let tag = (h >> 56) as u8;
            let b = (h as usize) & self.mask;
            self.buckets[b].push((tag, row_idx as u32));
        }
    }

    /// Probe matching build-side rows for `probe_key`, checking the 1-byte tag before touching rows.
    pub fn probe(&self, probe_key: &[ScalarValue]) -> Vec<&[ScalarValue]> {
        if self.buckets.is_empty() || probe_key.iter().any(ScalarValue::is_null) {
            return Vec::new();
        }
        let hk = HashableKey(probe_key.to_vec());
        let h = hash_key_slice(&hk);
        let tag = (h >> 56) as u8;
        let b = (h as usize) & self.mask;
        let mut hits = Vec::new();
        for &(slot_tag, row_idx) in &self.buckets[b] {
            if slot_tag != tag {
                continue;
            }
            let r = row_idx as usize;
            if self.hashes[r] == h && self.keys[r] == hk {
                hits.push(self.rows[r].as_slice());
            }
        }
        hits
    }

    /// Right-side schema width for left-outer null padding.
    pub fn right_width(&self) -> usize {
        self.right_width
    }
}

impl Drop for HashJoinTable {
    fn drop(&mut self) {
        if self.held_bytes > 0 {
            self.ledger.release(self.held_bytes);
            self.held_bytes = 0;
        }
    }
}

fn hash_key_slice(hk: &HashableKey) -> u64 {
    use core::hash::Hash;
    let mut h = rapidhash::fast::RapidHasher::default_const();
    hk.hash(&mut h);
    core::hash::Hasher::finish(&h)
}

/// Nested join child collector grouped by parent join key.
pub struct NestJoinState {
    /// Collected child rows per key.
    pub children: RapidHashMap<HashableKey, Vec<Vec<ScalarValue>>>,
    /// Optional child sort keys `(dir, nulls)` + pre-encoded key bytes.
    pub sorted_entries: RapidHashMap<HashableKey, Vec<(Vec<u8>, Vec<ScalarValue>)>>,
    /// Optional per-parent limit.
    pub child_limit: Option<usize>,
}

impl Default for NestJoinState {
    fn default() -> Self {
        Self::new()
    }
}

impl NestJoinState {
    /// Create empty nest join state.
    pub fn new() -> Self {
        Self {
            children: RapidHashMap::default(),
            sorted_entries: RapidHashMap::default(),
            child_limit: None,
        }
    }

    /// Add one child row keyed by `key` with optional normalized sort key.
    pub fn push_child(&mut self, key: ScalarValue, sort_key: Vec<u8>, row: Vec<ScalarValue>) {
        if key.is_null() {
            return;
        }
        let hk = HashableKey(vec![key]);
        self.sorted_entries
            .entry(hk)
            .or_default()
            .push((sort_key, row));
    }

    /// Sort and truncate each parent's child group.
    pub fn seal(&mut self, has_sort: bool, limit: Option<usize>) {
        self.child_limit = limit;
        let entries = core::mem::take(&mut self.sorted_entries);
        for (hk, mut list) in entries {
            if has_sort {
                list.sort_by(|a, b| a.0.cmp(&b.0));
            }
            if let Some(lim) = limit {
                list.truncate(lim);
            }
            let rows = list.into_iter().map(|(_, r)| r).collect();
            self.children.insert(hk, rows);
        }
    }
}

/// Blocking duplicate eliminator preserving arrival order.
pub struct DistinctState {
    seen: RapidHashSet<HashableKey>,
    rows: Vec<Vec<ScalarValue>>,
    key_cols: Vec<u16>,
}

impl DistinctState {
    /// Create a distinct state deduplicating by `key_cols` (empty = whole row).
    pub fn new(key_cols: Vec<u16>) -> Self {
        Self {
            seen: RapidHashSet::default(),
            rows: Vec::new(),
            key_cols,
        }
    }

    /// Offer a row.
    pub fn push(&mut self, row: Vec<ScalarValue>) {
        let key = if self.key_cols.is_empty() {
            HashableKey(row.clone())
        } else {
            HashableKey(self.key_cols.iter().map(|&c| row[c as usize].clone()).collect())
        };
        if self.seen.insert(key) {
            self.rows.push(row);
        }
    }

    /// Consume unique rows.
    pub fn finish(self) -> Vec<Vec<ScalarValue>> {
        self.rows
    }
}

/// Set operation accumulator (`Union`, `UnionAll`, `Intersect`, `Except`).
#[derive(Default)]
pub struct SetOpState {
    left: Vec<Vec<ScalarValue>>,
    right: Vec<Vec<ScalarValue>>,
}

impl SetOpState {
    /// Create empty set op state.
    pub fn new() -> Self {
        Self::default()
    }

    /// Append a row to the left or right input branch.
    pub fn push(&mut self, is_left: bool, row: Vec<ScalarValue>) {
        if is_left {
            self.left.push(row);
        } else {
            self.right.push(row);
        }
    }

    /// Finalize the set operation into output rows.
    pub fn finish(self, kind: SetOpKind) -> Vec<Vec<ScalarValue>> {
        match kind {
            SetOpKind::UnionAll => {
                let mut out = self.left;
                out.extend(self.right);
                out
            }
            SetOpKind::Union => {
                let mut seen = RapidHashSet::default();
                let mut out = Vec::new();
                for row in self.left.into_iter().chain(self.right) {
                    if seen.insert(HashableKey(row.clone())) {
                        out.push(row);
                    }
                }
                out
            }
            SetOpKind::Intersect => {
                let rset: RapidHashSet<HashableKey> =
                    self.right.into_iter().map(HashableKey).collect();
                let mut seen = RapidHashSet::default();
                let mut out = Vec::new();
                for row in self.left {
                    let hk = HashableKey(row.clone());
                    if rset.contains(&hk) && seen.insert(hk) {
                        out.push(row);
                    }
                }
                out
            }
            SetOpKind::Except => {
                let rset: RapidHashSet<HashableKey> =
                    self.right.into_iter().map(HashableKey).collect();
                let mut seen = RapidHashSet::default();
                let mut out = Vec::new();
                for row in self.left {
                    let hk = HashableKey(row.clone());
                    if !rset.contains(&hk) && seen.insert(hk) {
                        out.push(row);
                    }
                }
                out
            }
        }
    }
}

/// Reciprocal Rank Fusion accumulator across two ranked input pipelines.
#[derive(Default)]
pub struct RankFusionState {
    left: Vec<Vec<ScalarValue>>,
    right: Vec<Vec<ScalarValue>>,
}

impl RankFusionState {
    /// Create empty rank fusion state.
    pub fn new() -> Self {
        Self::default()
    }

    /// Append a row to the left or right ranked stream.
    pub fn push(&mut self, is_left: bool, row: Vec<ScalarValue>) {
        if is_left {
            self.left.push(row);
        } else {
            self.right.push(row);
        }
    }

    /// Fuse ranks using `score = sum(1 / (k + rank + 1))` and return rows sorted descending.
    pub fn finish(self, id_col: u16, score_col: u16, k: i64) -> Vec<Vec<ScalarValue>> {
        let kf = k.max(1) as f64;
        let mut scores: RapidHashMap<HashableKey, (f64, Vec<ScalarValue>)> =
            RapidHashMap::default();
        for (rank, row) in self.left.into_iter().enumerate() {
            let id = HashableKey(vec![row[id_col as usize].clone()]);
            let rrf = 1.0 / (kf + (rank as f64) + 1.0);
            scores
                .entry(id)
                .and_modify(|(s, _)| *s += rrf)
                .or_insert((rrf, row));
        }
        for (rank, row) in self.right.into_iter().enumerate() {
            let id = HashableKey(vec![row[id_col as usize].clone()]);
            let rrf = 1.0 / (kf + (rank as f64) + 1.0);
            scores
                .entry(id)
                .and_modify(|(s, _)| *s += rrf)
                .or_insert((rrf, row));
        }
        let mut merged: Vec<(f64, Vec<ScalarValue>)> = scores
            .into_values()
            .map(|(s, mut row)| {
                row[score_col as usize] = ScalarValue::Float64(s);
                (s, row)
            })
            .collect();
        merged.sort_by(|a, b| b.0.total_cmp(&a.0));
        merged.into_iter().map(|(_, r)| r).collect()
    }
}

/// Apply join predicate helper for `JoinKind`.
pub fn is_outer_join(kind: JoinKind) -> bool {
    matches!(kind, JoinKind::Left)
}
