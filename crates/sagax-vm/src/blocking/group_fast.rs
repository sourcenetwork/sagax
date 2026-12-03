//! Fast borrowed-key and vectorized ungrouped paths for [`ExternalHashGroupBy`].

use sagax_core::{Dialect, Result, SagaxError, ScalarValue};
use sagax_data::{ColumnData, ColumnVector, DataChunk};

use super::HashableKey;
use super::acc::Accumulator;
use super::group::{ExternalHashGroupBy, GroupSlot};

impl ExternalHashGroupBy {
    /// Vectorized zero-allocation fast path for ungrouped aggregates (`keep_members == false`).
    pub fn push_ungrouped_chunk(
        &mut self,
        chunk: &DataChunk,
        acols: &[(Option<ColumnVector>, Option<ColumnVector>)],
        dialect: &dyn Dialect,
    ) -> Result<()> {
        if self.partition_mode || self.keep_members {
            let mut inputs = Vec::with_capacity(acols.len());
            for pos in 0..chunk.selection.len() {
                let phys = chunk.selection.get(pos) as usize;
                inputs.clear();
                for (ec, fc) in acols {
                    let pass = fc.as_ref().is_none_or(|f| {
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
        for (acc, (ec, fc)) in self.groups[0].accs.iter_mut().zip(acols.iter()) {
            if fc.is_none() && Self::try_update_ungrouped_vectorized(acc, ec.as_ref(), chunk)? {
                continue;
            }
            for pos in 0..sel_len {
                let phys = chunk.selection.get(pos) as usize;
                let pass = fc.as_ref().is_none_or(|f| {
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

    fn try_update_ungrouped_vectorized(
        acc: &mut Accumulator,
        ec: Option<&ColumnVector>,
        chunk: &DataChunk,
    ) -> Result<bool> {
        let sel_len = chunk.selection.len();
        match (acc, ec) {
            (Accumulator::Count(c), None) => {
                *c += sel_len as i64;
                Ok(true)
            }
            (Accumulator::Count(c), Some(col)) if col.validity.is_all_valid() => {
                *c += sel_len as i64;
                Ok(true)
            }
            (
                Accumulator::Sum {
                    int_sum,
                    has_float: false,
                    count,
                    ..
                },
                Some(col),
            ) if chunk.selection.is_flat()
                && col.validity.is_all_valid()
                && matches!(&col.data, ColumnData::Int64(_)) =>
            {
                if let ColumnData::Int64(vals) = &col.data {
                    let mut local = i128::from(*int_sum);
                    for &v in &vals[..chunk.row_count] {
                        local += i128::from(v);
                    }
                    *int_sum = i64::try_from(local)
                        .map_err(|_| SagaxError::Execution("sum overflow".to_owned()))?;
                    *count += chunk.row_count;
                }
                Ok(true)
            }
            (
                Accumulator::Sum {
                    int_sum,
                    float_sum,
                    has_float,
                    count,
                },
                Some(col),
            ) if chunk.selection.is_flat()
                && col.validity.is_all_valid()
                && matches!(&col.data, ColumnData::Float64(_)) =>
            {
                if let ColumnData::Float64(vals) = &col.data {
                    if !*has_float {
                        *float_sum = *int_sum as f64;
                        *has_float = true;
                    }
                    for &v in &vals[..chunk.row_count] {
                        *float_sum += v;
                    }
                    *count += chunk.row_count;
                }
                Ok(true)
            }
            (Accumulator::Avg { sum, count }, Some(col))
                if chunk.selection.is_flat() && col.validity.is_all_valid() =>
            {
                match &col.data {
                    ColumnData::Int64(vals) => {
                        let mut local = 0.0f64;
                        for &v in &vals[..chunk.row_count] {
                            local += v as f64;
                        }
                        *sum += local;
                        *count += chunk.row_count;
                        Ok(true)
                    }
                    ColumnData::Float64(vals) => {
                        let mut local = 0.0f64;
                        for &v in &vals[..chunk.row_count] {
                            local += v;
                        }
                        *sum += local;
                        *count += chunk.row_count;
                        Ok(true)
                    }
                    _ => Ok(false),
                }
            }
            _ => Ok(false),
        }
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
        pre_hash: Option<u64>,
        agg_inputs: &[Option<ScalarValue>],
        dialect: &dyn Dialect,
    ) -> Result<()> {
        use core::hash::Hash;
        let hash = match (key, pre_hash) {
            (Some(_), Some(h)) if !is_timestamp => h,
            (Some(v), _) => {
                let mut h = rapidhash::fast::RapidHasher::default_const();
                (if is_timestamp { 4u8 } else { 2u8 }).hash(&mut h);
                v.hash(&mut h);
                core::hash::Hasher::finish(&h)
            }
            (None, _) => {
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
