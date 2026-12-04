//! Accumulators for external hash aggregation with partial-state spill serialization.

use core::cmp::Ordering;

use rapidhash::RapidHashSet;
use sagax_core::{AggregateKind, Dialect, Result, SagaxError, ScalarValue};

use super::{HashableKey, read_scalar, read_u32, scalar_extra_bytes, write_scalar};

#[derive(Clone, Debug)]
pub(super) enum Accumulator {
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
    pub(super) fn new(kind: AggregateKind) -> Self {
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

    /// Update accumulator with one input value, returning additional bytes to charge to `Ledger`.
    pub(super) fn update(&mut self, val: &ScalarValue, dialect: &dyn Dialect) -> Result<usize> {
        if val.is_null() {
            return Ok(0);
        }
        let mut added_bytes = 0usize;
        match self {
            Self::Count(c) => *c += 1,
            Self::CountDistinct(set) => {
                let hk = HashableKey(vec![val.clone()]);
                if set.insert(hk) {
                    added_bytes = scalar_extra_bytes(val) + 32;
                }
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
                    .is_none_or(|b| dialect.compare(val.as_param(), b.as_param()) == Ordering::Less)
                {
                    *best = Some(val.clone());
                }
            }
            Self::Max(best) => {
                if best.as_ref().is_none_or(|b| {
                    dialect.compare(val.as_param(), b.as_param()) == Ordering::Greater
                }) {
                    *best = Some(val.clone());
                }
            }
        }
        Ok(added_bytes)
    }

    pub(super) fn merge_from(&mut self, other: Self, dialect: &dyn Dialect) -> Result<usize> {
        let mut added = 0usize;
        match (self, other) {
            (Self::Count(a), Self::Count(b)) => *a += b,
            (Self::CountDistinct(a), Self::CountDistinct(b)) => {
                for hk in b {
                    let item_bytes = hk.0.first().map_or(0, scalar_extra_bytes) + 32;
                    if a.insert(hk) {
                        added += item_bytes;
                    }
                }
            }
            (
                Self::Sum {
                    int_sum,
                    float_sum,
                    has_float,
                    count,
                },
                Self::Sum {
                    int_sum: bi,
                    float_sum: bf,
                    has_float: bhf,
                    count: bc,
                },
            ) => {
                if bc == 0 {
                    return Ok(0);
                }
                *count += bc;
                if *has_float || bhf {
                    if !*has_float {
                        *float_sum = *int_sum as f64;
                        *has_float = true;
                    }
                    *float_sum += if bhf { bf } else { bi as f64 };
                } else {
                    *int_sum = int_sum
                        .checked_add(bi)
                        .ok_or_else(|| SagaxError::Execution("sum overflow".to_owned()))?;
                }
            }
            (Self::Avg { sum, count }, Self::Avg { sum: bs, count: bc }) => {
                *sum += bs;
                *count += bc;
            }
            (Self::Min(best), Self::Min(Some(cand))) => {
                if best.as_ref().is_none_or(|b| {
                    dialect.compare(cand.as_param(), b.as_param()) == Ordering::Less
                }) {
                    *best = Some(cand);
                }
            }
            (Self::Max(best), Self::Max(Some(cand)))
                if best.as_ref().is_none_or(|b| {
                    dialect.compare(cand.as_param(), b.as_param()) == Ordering::Greater
                }) =>
            {
                *best = Some(cand);
            }
            _ => {}
        }
        Ok(added)
    }

    pub(super) fn finalize(self) -> ScalarValue {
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

    pub(super) fn serialize(&self, out: &mut Vec<u8>) {
        match self {
            Self::Count(c) => {
                out.push(0);
                out.extend_from_slice(&c.to_le_bytes());
            }
            Self::CountDistinct(set) => {
                out.push(1);
                out.extend_from_slice(&(set.len() as u32).to_le_bytes());
                for hk in set {
                    let v = hk.0.first().unwrap_or(&ScalarValue::Null);
                    write_scalar(out, v);
                }
            }
            Self::Sum {
                int_sum,
                float_sum,
                has_float,
                count,
            } => {
                out.push(2);
                out.push(u8::from(*has_float));
                out.extend_from_slice(&int_sum.to_le_bytes());
                out.extend_from_slice(&float_sum.to_le_bytes());
                out.extend_from_slice(&(*count as u64).to_le_bytes());
            }
            Self::Avg { sum, count } => {
                out.push(3);
                out.extend_from_slice(&sum.to_le_bytes());
                out.extend_from_slice(&(*count as u64).to_le_bytes());
            }
            Self::Min(opt) => {
                out.push(4);
                match opt {
                    Some(v) => {
                        out.push(1);
                        write_scalar(out, v);
                    }
                    None => out.push(0),
                }
            }
            Self::Max(opt) => {
                out.push(5);
                match opt {
                    Some(v) => {
                        out.push(1);
                        write_scalar(out, v);
                    }
                    None => out.push(0),
                }
            }
        }
    }

    pub(super) fn deserialize(bytes: &[u8], pos: &mut usize) -> Result<Self> {
        let tag = *bytes
            .get(*pos)
            .ok_or_else(|| SagaxError::Spill("EOF acc tag".to_owned()))?;
        *pos += 1;
        match tag {
            0 => {
                let s = bytes
                    .get(*pos..*pos + 8)
                    .ok_or_else(|| SagaxError::Spill("EOF acc count".to_owned()))?;
                *pos += 8;
                Ok(Self::Count(i64::from_le_bytes(s.try_into().unwrap())))
            }
            1 => {
                let len = read_u32(bytes, pos)? as usize;
                let mut set = RapidHashSet::default();
                for _ in 0..len {
                    set.insert(HashableKey(vec![read_scalar(bytes, pos)?]));
                }
                Ok(Self::CountDistinct(set))
            }
            2 => {
                let hf = *bytes
                    .get(*pos)
                    .ok_or_else(|| SagaxError::Spill("EOF sum hf".to_owned()))?
                    != 0;
                *pos += 1;
                let is = i64::from_le_bytes(
                    bytes
                        .get(*pos..*pos + 8)
                        .ok_or_else(|| SagaxError::Spill("EOF sum i".to_owned()))?
                        .try_into()
                        .unwrap(),
                );
                *pos += 8;
                let fs = f64::from_le_bytes(
                    bytes
                        .get(*pos..*pos + 8)
                        .ok_or_else(|| SagaxError::Spill("EOF sum f".to_owned()))?
                        .try_into()
                        .unwrap(),
                );
                *pos += 8;
                let cnt = u64::from_le_bytes(
                    bytes
                        .get(*pos..*pos + 8)
                        .ok_or_else(|| SagaxError::Spill("EOF sum c".to_owned()))?
                        .try_into()
                        .unwrap(),
                ) as usize;
                *pos += 8;
                Ok(Self::Sum {
                    int_sum: is,
                    float_sum: fs,
                    has_float: hf,
                    count: cnt,
                })
            }
            3 => {
                let sum = f64::from_le_bytes(
                    bytes
                        .get(*pos..*pos + 8)
                        .ok_or_else(|| SagaxError::Spill("EOF avg s".to_owned()))?
                        .try_into()
                        .unwrap(),
                );
                *pos += 8;
                let cnt = u64::from_le_bytes(
                    bytes
                        .get(*pos..*pos + 8)
                        .ok_or_else(|| SagaxError::Spill("EOF avg c".to_owned()))?
                        .try_into()
                        .unwrap(),
                ) as usize;
                *pos += 8;
                Ok(Self::Avg { sum, count: cnt })
            }
            4 => {
                let p = *bytes
                    .get(*pos)
                    .ok_or_else(|| SagaxError::Spill("EOF min".to_owned()))?;
                *pos += 1;
                let v = if p != 0 {
                    Some(read_scalar(bytes, pos)?)
                } else {
                    None
                };
                Ok(Self::Min(v))
            }
            5 => {
                let p = *bytes
                    .get(*pos)
                    .ok_or_else(|| SagaxError::Spill("EOF max".to_owned()))?;
                *pos += 1;
                let v = if p != 0 {
                    Some(read_scalar(bytes, pos)?)
                } else {
                    None
                };
                Ok(Self::Max(v))
            }
            _ => Err(SagaxError::Spill(format!("bad acc tag {tag}"))),
        }
    }
}
