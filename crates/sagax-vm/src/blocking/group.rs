//! Open-addressed external hash aggregation with paged row members and spill support.

use core::cmp::Ordering;
use std::sync::Arc;

use rapidhash::RapidHashSet;
use sagax_core::{
    AggregateKind, Dialect, Ledger, Result, SagaxError, ScalarValue, SpillHandle, SpillStore,
};

use super::{
    HashableKey, read_scalar, read_u32, row_approx_bytes, scalar_extra_bytes, write_scalar,
};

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
        if self.keep_members
            && let Some(row) = full_row
        {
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
        let spilled = core::mem::take(&mut self.spilled_rows);
        for handle in spilled {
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
