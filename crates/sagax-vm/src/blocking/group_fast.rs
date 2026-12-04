//! Fast borrowed-key and vectorized ungrouped paths for [`ExternalHashGroupBy`].

use sagax_core::{Dialect, Result, ScalarValue};
use sagax_data::{ColumnData, ColumnVector, DataChunk};
use sagax_simd::SimdTable;
use sagax_simd::agg::{SumF64, SumInt};

use super::HashableKey;
use super::acc::Accumulator;
use super::group::{ExternalHashGroupBy, GroupSlot};
use crate::hash_key::valid_bits;

/// A flat selection is the first `rows` rows of a column, which may hold more.
fn head<'a, T>(vals: &'a [T], sel: Option<&[u16]>, rows: usize) -> &'a [T] {
    match sel {
        None => vals.get(..rows).unwrap_or(vals),
        Some(_) => vals,
    }
}

impl<'l> ExternalHashGroupBy<'l> {
    /// Vectorized zero-allocation fast path for ungrouped aggregates (`keep_members == false`).
    pub fn push_ungrouped_chunk(
        &mut self,
        chunk: &DataChunk,
        acols: &[(Option<&ColumnVector>, Option<&ColumnVector>)],
        dialect: &dyn Dialect,
        simd: &SimdTable,
    ) -> Result<()> {
        if self.partition_mode || self.keep_members {
            let mut inputs = Vec::with_capacity(acols.len());
            for pos in 0..chunk.selection.len() {
                let phys = chunk.selection.get(pos) as usize;
                inputs.clear();
                for &(ec, fc) in acols {
                    let pass = fc.is_none_or(|f| {
                        matches!(unsafe { f.get_scalar(phys) }, ScalarValue::Bool(true))
                    });
                    if !pass {
                        inputs.push(None);
                    } else if let Some(col) = ec {
                        inputs.push(Some(unsafe { col.get_scalar(phys) }));
                    } else {
                        inputs.push(Some(ScalarValue::Int64(1)));
                    }
                }
                self.push(Vec::new(), &inputs, None, dialect)?;
            }
            return Ok(());
        }

        if self.groups.is_empty() {
            let accs = self
                .agg_kinds
                .iter()
                .copied()
                .map(Accumulator::new)
                .collect();
            self.groups.push(GroupSlot {
                hash: 0,
                key: HashableKey(Vec::new()),
                accs,
                member_addrs: Vec::new(),
            });
            self.slots[0] = Some(0);
        }

        let sel_len = chunk.selection.len();
        let mut acc_added = 0usize;
        for (acc, &(ec, fc)) in self.groups[0].accs.iter_mut().zip(acols.iter()) {
            if fc.is_none() && Self::try_update_ungrouped_vectorized(acc, ec, chunk, simd)? {
                continue;
            }
            for pos in 0..sel_len {
                let phys = chunk.selection.get(pos) as usize;
                let pass = fc.is_none_or(|f| {
                    matches!(unsafe { f.get_scalar(phys) }, ScalarValue::Bool(true))
                });
                if pass {
                    let val = match ec {
                        Some(col) => unsafe { col.get_scalar(phys) },
                        None => ScalarValue::Int64(1),
                    };
                    acc_added += acc.update(&val, dialect)?;
                }
            }
        }

        if acc_added > 0 && !self.reserve(acc_added)? {
            self.spill_all_groups()?;
        }
        Ok(())
    }

    /// Update `acc` from the whole chunk with one reduction primitive, for any selection shape
    /// and any validity; `false` when the accumulator or the column needs the per-row path.
    fn try_update_ungrouped_vectorized(
        acc: &mut Accumulator,
        ec: Option<&ColumnVector>,
        chunk: &DataChunk,
        simd: &SimdTable,
    ) -> Result<bool> {
        let agg = &simd.agg;
        let sel = chunk.selection.indices();
        let rows = chunk.selection.len();
        let Some(col) = ec else {
            return match acc {
                Accumulator::Count(c) => {
                    (agg.count_reduce)(rows, None, sel, c);
                    Ok(true)
                }
                _ => Ok(false),
            };
        };
        if col.len() < chunk.row_count
            || (!col.validity.is_all_valid() && col.validity.len() < col.len())
        {
            return Ok(false);
        }
        let valid = valid_bits(&col.validity, col.len());
        match (acc, &col.data) {
            (Accumulator::Count(c), _) => {
                (agg.count_reduce)(rows, valid, sel, c);
            }
            (
                Accumulator::Sum {
                    int_sum,
                    has_float: false,
                    count,
                    ..
                },
                ColumnData::Int64(vals),
            ) => {
                let mut st = SumInt::default();
                (agg.sum_int_reduce)(head(vals, sel, rows), valid, sel, &mut st);
                *int_sum += st.total();
                *count += st.count as usize;
            }
            (
                Accumulator::Sum {
                    float_sum,
                    has_float: true,
                    count,
                    ..
                },
                ColumnData::Int64(vals),
            ) => {
                let mut st = SumF64 {
                    sum: *float_sum,
                    count: 0,
                };
                (agg.avg_int_reduce)(head(vals, sel, rows), valid, sel, &mut st);
                *float_sum = st.sum;
                *count += st.count as usize;
            }
            (
                Accumulator::Sum {
                    int_sum,
                    float_sum,
                    has_float,
                    count,
                },
                ColumnData::Float64(vals),
            ) => {
                let mut st = SumF64 {
                    sum: if *has_float {
                        *float_sum
                    } else {
                        *int_sum as f64
                    },
                    count: 0,
                };
                (agg.sum_f64_reduce)(head(vals, sel, rows), valid, sel, &mut st);
                if st.count > 0 {
                    *float_sum = st.sum;
                    *has_float = true;
                    *count += st.count as usize;
                }
            }
            (Accumulator::Avg { sum, count }, ColumnData::Int64(vals)) => {
                let mut st = SumF64 {
                    sum: *sum,
                    count: 0,
                };
                (agg.avg_int_reduce)(head(vals, sel, rows), valid, sel, &mut st);
                *sum = st.sum;
                *count += st.count as usize;
            }
            (Accumulator::Avg { sum, count }, ColumnData::Float64(vals)) => {
                let mut st = SumF64 {
                    sum: *sum,
                    count: 0,
                };
                (agg.sum_f64_reduce)(head(vals, sel, rows), valid, sel, &mut st);
                *sum = st.sum;
                *count += st.count as usize;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// Borrowed single-UTF8-key group insertion avoiding `String`/`Vec` allocations on hits.
    pub fn push_str_key_fast(
        &mut self,
        key: Option<&str>,
        agg_inputs: &[Option<ScalarValue>],
        dialect: &dyn Dialect,
    ) -> Result<()> {
        use core::hash::Hash;
        let mut h = rapidhash::fast::RapidHasher::default_const();
        match key {
            None => 0u8.hash(&mut h),
            Some(s) => {
                5u8.hash(&mut h);
                s.hash(&mut h);
            }
        }
        let hash = core::hash::Hasher::finish(&h);
        self.push_borrowed_key(
            hash,
            agg_inputs,
            dialect,
            |slot_key| {
                slot_key.0.len() == 1
                    && match (key, &slot_key.0[0]) {
                        (None, ScalarValue::Null) => true,
                        (Some(k), ScalarValue::String(s)) => s.as_str() == k,
                        _ => false,
                    }
            },
            || {
                HashableKey(vec![
                    key.map(|s| ScalarValue::String(s.to_owned()))
                        .unwrap_or(ScalarValue::Null),
                ])
            },
            64 + key.map_or(0, str::len),
        )
    }

    /// Borrowed single-`i64`/`Timestamp`-key group insertion avoiding `Vec<ScalarValue>` allocs.
    pub fn push_i64_key_fast(
        &mut self,
        key: Option<i64>,
        is_timestamp: bool,
        agg_inputs: &[Option<ScalarValue>],
        dialect: &dyn Dialect,
    ) -> Result<()> {
        use core::hash::Hash;
        let hash = match key {
            Some(v) => {
                let mut h = rapidhash::fast::RapidHasher::default_const();
                (if is_timestamp { 4u8 } else { 2u8 }).hash(&mut h);
                v.hash(&mut h);
                core::hash::Hasher::finish(&h)
            }
            None => {
                let mut h = rapidhash::fast::RapidHasher::default_const();
                0u8.hash(&mut h);
                core::hash::Hasher::finish(&h)
            }
        };
        self.push_borrowed_key(
            hash,
            agg_inputs,
            dialect,
            |slot_key| {
                slot_key.0.len() == 1
                    && match (key, is_timestamp, &slot_key.0[0]) {
                        (None, _, ScalarValue::Null) => true,
                        (Some(k), false, ScalarValue::Int64(v)) => *v == k,
                        (Some(k), true, ScalarValue::Timestamp(v)) => *v == k,
                        _ => false,
                    }
            },
            || {
                HashableKey(vec![match (key, is_timestamp) {
                    (None, _) => ScalarValue::Null,
                    (Some(k), false) => ScalarValue::Int64(k),
                    (Some(k), true) => ScalarValue::Timestamp(k),
                }])
            },
            64,
        )
    }

    fn push_borrowed_key<FMatch, FMake>(
        &mut self,
        hash: u64,
        agg_inputs: &[Option<ScalarValue>],
        dialect: &dyn Dialect,
        matches_slot: FMatch,
        make_key: FMake,
        new_charge: usize,
    ) -> Result<()>
    where
        FMatch: Fn(&HashableKey) -> bool,
        FMake: FnOnce() -> HashableKey,
    {
        if self.partition_mode || self.keep_members {
            return self.push(make_key().0, agg_inputs, None, dialect);
        }
        if (self.groups.len() + 1) * 4 >= self.slots.len() * 3
            && !self.try_rehash(self.slots.len() * 2)?
        {
            let hk = make_key();
            self.spill_all_groups()?;
            return self.spill_raw_record(hash, &hk, agg_inputs, None);
        }

        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        let gid = loop {
            match self.slots[idx] {
                None => {
                    let hk = make_key();
                    if !self.reserve(new_charge)? {
                        if !self.groups.is_empty() {
                            self.spill_all_groups()?;
                            return self.spill_raw_record(hash, &hk, agg_inputs, None);
                        }
                        self.ledger.try_reserve(new_charge)?;
                        self.held_bytes += new_charge;
                        if self.held_bytes > self.peak_held_bytes {
                            self.peak_held_bytes = self.held_bytes;
                        }
                    }
                    let new_id = self.groups.len();
                    let accs = self
                        .agg_kinds
                        .iter()
                        .copied()
                        .map(Accumulator::new)
                        .collect();
                    self.groups.push(GroupSlot {
                        hash,
                        key: hk,
                        accs,
                        member_addrs: Vec::new(),
                    });
                    self.slots[idx] = Some(new_id);
                    break new_id;
                }
                Some(existing)
                    if self.groups[existing].hash == hash
                        && matches_slot(&self.groups[existing].key) =>
                {
                    break existing;
                }
                _ => idx = (idx + 1) & mask,
            }
        };

        let mut acc_added = 0usize;
        for (acc, val_opt) in self.groups[gid].accs.iter_mut().zip(agg_inputs.iter()) {
            if let Some(v) = val_opt {
                acc_added += acc.update(v, dialect)?;
            }
        }
        if acc_added > 0 && !self.reserve(acc_added)? {
            self.spill_all_groups()?;
        }
        Ok(())
    }
}
