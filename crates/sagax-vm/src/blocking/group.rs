//! Open-addressed external hash aggregation with full `Ledger` accounting,
//! 16-partition hash spill, incremental finalize cursor, and native key hashing.

use std::sync::Arc;

use sagax_core::{
    AggregateKind, Dialect, Ledger, Result, SagaxError, ScalarValue, SpillHandle, SpillStore,
};

use super::acc::Accumulator;
use super::{
    HashableKey, read_scalar, read_u32, row_approx_bytes, scalar_extra_bytes, write_scalar,
};
use crate::state::NativeHooks;

const NUM_PARTITIONS: usize = 16;
const SPILL_READ_CHUNK: usize = 256 * 1024;

#[derive(Clone, Copy, Debug)]
pub(super) struct RowAddr {
    page_idx: u32,
    row_idx: u32,
}

#[derive(Clone, Debug)]
pub(super) struct GroupSlot {
    pub(super) hash: u64,
    pub(super) key: HashableKey,
    pub(super) accs: Vec<Accumulator>,
    pub(super) member_addrs: Vec<RowAddr>,
}

/// External open-addressed hash aggregation storing paged group keys and member rows.
pub struct ExternalHashGroupBy {
    pub(super) agg_kinds: Vec<AggregateKind>,
    pub(super) keep_members: bool,
    is_ungrouped: bool,
    pub(super) ledger: Arc<dyn Ledger>,
    spill: Arc<dyn SpillStore>,
    pub(super) held_bytes: usize,
    pub(super) peak_held_bytes: usize,
    spill_bytes: u64,
    soft_budget: usize,
    pub(super) slots: Vec<Option<usize>>,
    pub(super) groups: Vec<GroupSlot>,
    pages: Vec<Vec<Vec<ScalarValue>>>,
    pub(super) partition_mode: bool,
    partition_spills: Vec<Option<SpillHandle>>,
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
        let initial_slot_bytes = 64 * core::mem::size_of::<Option<usize>>();
        let held = if ledger.try_reserve(initial_slot_bytes).is_ok() {
            initial_slot_bytes
        } else {
            0
        };
        Self {
            agg_kinds,
            keep_members,
            is_ungrouped,
            ledger,
            spill,
            held_bytes: held,
            peak_held_bytes: held,
            spill_bytes: 0,
            soft_budget: soft_budget.max(4096),
            slots: vec![None; 64],
            groups: Vec::new(),
            pages: vec![Vec::new()],
            partition_mode: false,
            partition_spills: vec![None; NUM_PARTITIONS],
        }
    }

    /// Optional batch hash helper calling [`NativeHooks::key_hash`] for single `i64` keys.
    pub fn hash_i64_batch(vals: &[i64], native: &NativeHooks, out: &mut Vec<u64>) -> bool {
        let Some(kf) = native.key_hash else {
            return false;
        };
        if vals.is_empty() {
            out.clear();
            return true;
        }
        let col_ptrs = [vals.as_ptr().cast::<u8>()];
        let valid_ptrs = [core::ptr::null::<u64>()];
        out.resize(vals.len(), 0);
        let rc = unsafe {
            kf(
                native.helpers_ptr,
                col_ptrs.as_ptr(),
                valid_ptrs.as_ptr(),
                vals.len(),
                out.as_mut_ptr(),
            )
        };
        rc == 0
    }

    fn hash_key(key: &HashableKey) -> u64 {
        use core::hash::Hash;
        let mut h = rapidhash::fast::RapidHasher::default_const();
        key.hash(&mut h);
        core::hash::Hasher::finish(&h)
    }

    pub(super) fn reserve(&mut self, bytes: usize) -> Result<bool> {
        if bytes == 0 {
            return Ok(true);
        }
        if self.held_bytes + bytes > self.soft_budget || self.ledger.try_reserve(bytes).is_err() {
            return Ok(false);
        }
        self.held_bytes += bytes;
        if self.held_bytes > self.peak_held_bytes {
            self.peak_held_bytes = self.held_bytes;
        }
        Ok(true)
    }

    fn release_all_table_bytes(&mut self) {
        if self.held_bytes > 0 {
            self.ledger.release(self.held_bytes);
            self.held_bytes = 0;
        }
    }

    pub(super) fn try_rehash(&mut self, new_cap: usize) -> Result<bool> {
        let old_bytes = self.slots.len() * core::mem::size_of::<Option<usize>>();
        let new_bytes = new_cap * core::mem::size_of::<Option<usize>>();
        let extra = new_bytes.saturating_sub(old_bytes);
        if !self.reserve(extra)? {
            return Ok(false);
        }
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
        Ok(true)
    }

    /// Feed one row into the group table, computing key hash automatically.
    pub fn push(
        &mut self,
        key: Vec<ScalarValue>,
        agg_inputs: &[Option<ScalarValue>],
        full_row: Option<Vec<ScalarValue>>,
        dialect: &dyn Dialect,
    ) -> Result<()> {
        let hk = HashableKey(key);
        let hash = Self::hash_key(&hk);
        self.push_with_hash(hk, hash, agg_inputs, full_row, dialect)
    }

    /// Feed one row with precomputed hash (e.g. from [`Self::hash_i64_batch`]).
    pub fn push_with_hash(
        &mut self,
        hk: HashableKey,
        hash: u64,
        agg_inputs: &[Option<ScalarValue>],
        full_row: Option<Vec<ScalarValue>>,
        dialect: &dyn Dialect,
    ) -> Result<()> {
        if self.partition_mode {
            return self.spill_raw_record(hash, &hk, agg_inputs, full_row.as_deref());
        }

        if (self.groups.len() + 1) * 4 >= self.slots.len() * 3
            && !self.try_rehash(self.slots.len() * 2)?
        {
            self.spill_all_groups()?;
            return self.spill_raw_record(hash, &hk, agg_inputs, full_row.as_deref());
        }

        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        let gid = loop {
            match self.slots[idx] {
                None => {
                    let charge = 64 + hk.0.iter().map(scalar_extra_bytes).sum::<usize>();
                    if !self.reserve(charge)? {
                        if !self.groups.is_empty() {
                            self.spill_all_groups()?;
                            return self.spill_raw_record(
                                hash,
                                &hk,
                                agg_inputs,
                                full_row.as_deref(),
                            );
                        }
                        self.ledger.try_reserve(charge)?;
                        self.held_bytes += charge;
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
                    if self.groups[existing].hash == hash && self.groups[existing].key == hk =>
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
            let member_key = self.groups[gid].key.clone();
            self.spill_all_groups()?;
            if self.keep_members
                && let Some(row) = full_row
            {
                self.spill_member_only(hash, &member_key, &row)?;
            }
            return Ok(());
        }

        if self.keep_members
            && let Some(row) = full_row
        {
            let row_bytes = row_approx_bytes(&row) + core::mem::size_of::<RowAddr>();
            if !self.reserve(row_bytes)? {
                let member_key = self.groups[gid].key.clone();
                self.spill_all_groups()?;
                return self.spill_member_only(hash, &member_key, &row);
            }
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

    fn ensure_partition_handle(&mut self, part: usize) -> Result<SpillHandle> {
        if let Some(h) = self.partition_spills[part] {
            return Ok(h);
        }
        let h = self.spill.create_spill()?;
        self.partition_spills[part] = Some(h);
        Ok(h)
    }

    pub(super) fn spill_raw_record(
        &mut self,
        hash: u64,
        hk: &HashableKey,
        agg_inputs: &[Option<ScalarValue>],
        full_row: Option<&[ScalarValue]>,
    ) -> Result<()> {
        let part = ((hash >> 4) as usize) & (NUM_PARTITIONS - 1);
        let h = self.ensure_partition_handle(part)?;
        let mut buf = Vec::new();
        buf.push(0); // record_kind = raw
        buf.extend_from_slice(&hash.to_le_bytes());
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
        match full_row {
            Some(row) => {
                buf.push(1);
                buf.extend_from_slice(&(row.len() as u32).to_le_bytes());
                for v in row {
                    write_scalar(&mut buf, v);
                }
            }
            None => buf.push(0),
        }
        self.spill.write_spill(h, &buf)?;
        self.spill_bytes = self.spill_bytes.saturating_add(buf.len() as u64);
        Ok(())
    }

    fn spill_member_only(
        &mut self,
        hash: u64,
        hk: &HashableKey,
        row: &[ScalarValue],
    ) -> Result<()> {
        let part = ((hash >> 4) as usize) & (NUM_PARTITIONS - 1);
        let h = self.ensure_partition_handle(part)?;
        let mut buf = Vec::new();
        buf.push(2); // member row attached to key
        buf.extend_from_slice(&hash.to_le_bytes());
        buf.extend_from_slice(&(hk.0.len() as u32).to_le_bytes());
        for v in &hk.0 {
            write_scalar(&mut buf, v);
        }
        buf.extend_from_slice(&(row.len() as u32).to_le_bytes());
        for v in row {
            write_scalar(&mut buf, v);
        }
        self.spill.write_spill(h, &buf)?;
        self.spill_bytes = self.spill_bytes.saturating_add(buf.len() as u64);
        Ok(())
    }

    pub(super) fn spill_all_groups(&mut self) -> Result<()> {
        self.partition_mode = true;
        let groups = core::mem::take(&mut self.groups);
        let pages = core::mem::take(&mut self.pages);
        self.pages.push(Vec::new());
        self.slots.fill(None);
        let mut part_bufs: Vec<Vec<u8>> = vec![Vec::new(); NUM_PARTITIONS];
        for grp in groups {
            let part = ((grp.hash >> 4) as usize) & (NUM_PARTITIONS - 1);
            let buf = &mut part_bufs[part];
            buf.push(1); // record_kind = partial group state
            buf.extend_from_slice(&grp.hash.to_le_bytes());
            buf.extend_from_slice(&(grp.key.0.len() as u32).to_le_bytes());
            for v in &grp.key.0 {
                write_scalar(buf, v);
            }
            buf.extend_from_slice(&(grp.accs.len() as u32).to_le_bytes());
            for acc in &grp.accs {
                acc.serialize(buf);
            }
            buf.extend_from_slice(&(grp.member_addrs.len() as u32).to_le_bytes());
            for addr in &grp.member_addrs {
                let row = &pages[addr.page_idx as usize][addr.row_idx as usize];
                buf.extend_from_slice(&(row.len() as u32).to_le_bytes());
                for v in row {
                    write_scalar(buf, v);
                }
            }
        }
        for (p, buf) in part_bufs.into_iter().enumerate() {
            if !buf.is_empty() {
                let h = self.ensure_partition_handle(p)?;
                self.spill.write_spill(h, &buf)?;
                self.spill_bytes = self.spill_bytes.saturating_add(buf.len() as u64);
            }
        }
        self.release_all_table_bytes();
        Ok(())
    }

    /// Spill bytes produced during hash aggregation.
    pub fn spill_bytes(&self) -> u64 {
        self.spill_bytes
    }

    /// Peak reserved bytes charged to [`Ledger`].
    pub fn peak_held_bytes(&self) -> usize {
        self.peak_held_bytes
    }

    /// Convert aggregator into an incremental finalize cursor yielding `budget_rows` groups at a time.
    pub fn into_cursor(mut self) -> GroupFinalizeCursor {
        if self.partition_mode {
            let _ = self.spill_all_groups();
        }
        GroupFinalizeCursor {
            agg_kinds: core::mem::take(&mut self.agg_kinds),
            keep_members: self.keep_members,
            is_ungrouped: self.is_ungrouped,
            ledger: Arc::clone(&self.ledger),
            spill: Arc::clone(&self.spill),
            held_bytes: core::mem::take(&mut self.held_bytes),
            spill_bytes: self.spill_bytes,
            peak_held_bytes: self.peak_held_bytes,
            in_mem_groups: core::mem::take(&mut self.groups).into_iter(),
            pages: core::mem::take(&mut self.pages),
            partition_mode: self.partition_mode,
            partition_spills: core::mem::take(&mut self.partition_spills),
            next_partition: 0,
            cur_partition_groups: Vec::new().into_iter(),
            cur_partition_pages: Vec::new(),
            emitted_any: false,
        }
    }

    /// Finalize all groups at once (preserving arrival order when unspilled).
    pub fn finish(self, dialect: &dyn Dialect) -> Result<Vec<Vec<ScalarValue>>> {
        let mut cur = self.into_cursor();
        let mut all = Vec::new();
        while !cur.next_batch(usize::MAX, dialect, &mut all)? {}
        Ok(all)
    }
}

impl Drop for ExternalHashGroupBy {
    fn drop(&mut self) {
        for h in self.partition_spills.iter_mut().filter_map(Option::take) {
            self.spill.drop_spill(h);
        }
        self.release_all_table_bytes();
    }
}

/// Incremental finalize cursor emitting finalized group rows partition by partition.
pub struct GroupFinalizeCursor {
    agg_kinds: Vec<AggregateKind>,
    keep_members: bool,
    is_ungrouped: bool,
    ledger: Arc<dyn Ledger>,
    spill: Arc<dyn SpillStore>,
    held_bytes: usize,
    spill_bytes: u64,
    peak_held_bytes: usize,
    in_mem_groups: std::vec::IntoIter<GroupSlot>,
    pages: Vec<Vec<Vec<ScalarValue>>>,
    partition_mode: bool,
    partition_spills: Vec<Option<SpillHandle>>,
    next_partition: usize,
    cur_partition_groups: std::vec::IntoIter<GroupSlot>,
    cur_partition_pages: Vec<Vec<Vec<ScalarValue>>>,
    emitted_any: bool,
}

impl GroupFinalizeCursor {
    /// Total spill bytes produced during aggregation.
    pub fn spill_bytes(&self) -> u64 {
        self.spill_bytes
    }

    /// Peak reserved bytes charged to [`Ledger`].
    pub fn peak_held_bytes(&self) -> usize {
        self.peak_held_bytes
    }

    /// Emit up to `budget_rows` finalized group rows into `out`, returning `true` when finished.
    pub fn next_batch(
        &mut self,
        budget_rows: usize,
        dialect: &dyn Dialect,
        out: &mut Vec<Vec<ScalarValue>>,
    ) -> Result<bool> {
        let mut emitted = 0usize;
        while emitted < budget_rows {
            if !self.partition_mode {
                if let Some(grp) = self.in_mem_groups.next() {
                    out.push(finalize_group(grp, &self.pages, self.keep_members));
                    emitted += 1;
                    self.emitted_any = true;
                    continue;
                }
                if !self.emitted_any && self.is_ungrouped {
                    out.push(ungrouped_empty_row(&self.agg_kinds, self.keep_members));
                    self.emitted_any = true;
                }
                self.release_held();
                return Ok(true);
            }

            if let Some(grp) = self.cur_partition_groups.next() {
                out.push(finalize_group(
                    grp,
                    &self.cur_partition_pages,
                    self.keep_members,
                ));
                emitted += 1;
                self.emitted_any = true;
                continue;
            }

            if !self.load_next_partition(dialect)? {
                if !self.emitted_any && self.is_ungrouped {
                    out.push(ungrouped_empty_row(&self.agg_kinds, self.keep_members));
                    self.emitted_any = true;
                }
                self.release_held();
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn load_next_partition(&mut self, dialect: &dyn Dialect) -> Result<bool> {
        while self.next_partition < self.partition_spills.len() {
            let p = self.next_partition;
            self.next_partition += 1;
            let Some(handle) = self.partition_spills[p].take() else {
                continue;
            };
            let mut all = Vec::new();
            let mut off = 0u64;
            loop {
                let c = self.spill.read_spill(handle, off, SPILL_READ_CHUNK)?;
                if c.is_empty() {
                    break;
                }
                off += c.len() as u64;
                all.extend_from_slice(&c);
            }
            self.spill.drop_spill(handle);

            let mut groups: Vec<GroupSlot> = Vec::new();
            let mut pages: Vec<Vec<Vec<ScalarValue>>> = vec![Vec::new()];
            let mut slots: Vec<Option<usize>> = vec![None; 64];
            let mut pos = 0usize;
            while pos < all.len() {
                let kind = *all
                    .get(pos)
                    .ok_or_else(|| SagaxError::Spill("EOF part kind".to_owned()))?;
                pos += 1;
                let h_bytes = all
                    .get(pos..pos + 8)
                    .ok_or_else(|| SagaxError::Spill("EOF part hash".to_owned()))?;
                pos += 8;
                let hash = u64::from_le_bytes(h_bytes.try_into().unwrap());
                if kind == 2 {
                    let klen = read_u32(&all, &mut pos)? as usize;
                    let mut mkey = Vec::with_capacity(klen);
                    for _ in 0..klen {
                        mkey.push(read_scalar(&all, &mut pos)?);
                    }
                    let mhk = HashableKey(mkey);
                    let rlen = read_u32(&all, &mut pos)? as usize;
                    let mut row = Vec::with_capacity(rlen);
                    for _ in 0..rlen {
                        row.push(read_scalar(&all, &mut pos)?);
                    }
                    if self.keep_members {
                        let mask = slots.len() - 1;
                        let mut i = (hash as usize) & mask;
                        while let Some(ex) = slots[i] {
                            if groups[ex].hash == hash && groups[ex].key == mhk {
                                push_member(&mut pages, &mut groups[ex].member_addrs, row);
                                break;
                            }
                            i = (i + 1) & mask;
                        }
                    }
                    continue;
                }
                let klen = read_u32(&all, &mut pos)? as usize;
                let mut key = Vec::with_capacity(klen);
                for _ in 0..klen {
                    key.push(read_scalar(&all, &mut pos)?);
                }
                let hk = HashableKey(key);

                if (groups.len() + 1) * 4 >= slots.len() * 3 {
                    let new_cap = slots.len() * 2;
                    let mut ns = vec![None; new_cap];
                    let mask = new_cap - 1;
                    for (gid, g) in groups.iter().enumerate() {
                        let mut i = (g.hash as usize) & mask;
                        while ns[i].is_some() {
                            i = (i + 1) & mask;
                        }
                        ns[i] = Some(gid);
                    }
                    slots = ns;
                }
                let mask = slots.len() - 1;
                let mut idx = (hash as usize) & mask;
                let gid = loop {
                    match slots[idx] {
                        None => {
                            let id = groups.len();
                            let accs = self
                                .agg_kinds
                                .iter()
                                .copied()
                                .map(Accumulator::new)
                                .collect();
                            groups.push(GroupSlot {
                                hash,
                                key: hk.clone(),
                                accs,
                                member_addrs: Vec::new(),
                            });
                            slots[idx] = Some(id);
                            break id;
                        }
                        Some(ex) if groups[ex].hash == hash && groups[ex].key == hk => break ex,
                        _ => idx = (idx + 1) & mask,
                    }
                };

                if kind == 0 {
                    let alen = read_u32(&all, &mut pos)? as usize;
                    for i in 0..alen {
                        let p = *all
                            .get(pos)
                            .ok_or_else(|| SagaxError::Spill("EOF opt".to_owned()))?;
                        pos += 1;
                        if p != 0 {
                            let v = read_scalar(&all, &mut pos)?;
                            if let Some(acc) = groups[gid].accs.get_mut(i) {
                                acc.update(&v, dialect)?;
                            }
                        }
                    }
                    let has_row = *all
                        .get(pos)
                        .ok_or_else(|| SagaxError::Spill("EOF has_row".to_owned()))?;
                    pos += 1;
                    if has_row != 0 {
                        let rlen = read_u32(&all, &mut pos)? as usize;
                        let mut row = Vec::with_capacity(rlen);
                        for _ in 0..rlen {
                            row.push(read_scalar(&all, &mut pos)?);
                        }
                        if self.keep_members {
                            push_member(&mut pages, &mut groups[gid].member_addrs, row);
                        }
                    }
                } else if kind == 1 {
                    let alen = read_u32(&all, &mut pos)? as usize;
                    for i in 0..alen {
                        let other_acc = Accumulator::deserialize(&all, &mut pos)?;
                        if let Some(acc) = groups[gid].accs.get_mut(i) {
                            acc.merge_from(other_acc, dialect)?;
                        }
                    }
                    let mlen = read_u32(&all, &mut pos)? as usize;
                    for _ in 0..mlen {
                        let rlen = read_u32(&all, &mut pos)? as usize;
                        let mut row = Vec::with_capacity(rlen);
                        for _ in 0..rlen {
                            row.push(read_scalar(&all, &mut pos)?);
                        }
                        if self.keep_members {
                            push_member(&mut pages, &mut groups[gid].member_addrs, row);
                        }
                    }
                }
            }
            self.cur_partition_groups = groups.into_iter();
            self.cur_partition_pages = pages;
            return Ok(true);
        }
        Ok(false)
    }

    fn release_held(&mut self) {
        if self.held_bytes > 0 {
            self.ledger.release(self.held_bytes);
            self.held_bytes = 0;
        }
    }
}

impl Drop for GroupFinalizeCursor {
    fn drop(&mut self) {
        for h in self.partition_spills.iter_mut().filter_map(Option::take) {
            self.spill.drop_spill(h);
        }
        self.release_held();
    }
}

fn push_member(
    pages: &mut Vec<Vec<Vec<ScalarValue>>>,
    addrs: &mut Vec<RowAddr>,
    row: Vec<ScalarValue>,
) {
    if pages.last().is_none_or(|p| p.len() >= 256) {
        pages.push(Vec::with_capacity(256));
    }
    let page_idx = (pages.len() - 1) as u32;
    let row_idx = pages[page_idx as usize].len() as u32;
    pages[page_idx as usize].push(row);
    addrs.push(RowAddr { page_idx, row_idx });
}

fn finalize_group(
    grp: GroupSlot,
    pages: &[Vec<Vec<ScalarValue>>],
    keep_members: bool,
) -> Vec<ScalarValue> {
    let mut row = grp.key.0;
    for acc in grp.accs {
        row.push(acc.finalize());
    }
    if keep_members {
        let members: Vec<ScalarValue> = grp
            .member_addrs
            .into_iter()
            .map(|addr| {
                ScalarValue::List(pages[addr.page_idx as usize][addr.row_idx as usize].clone())
            })
            .collect();
        row.push(ScalarValue::List(members));
    }
    row
}

fn ungrouped_empty_row(kinds: &[AggregateKind], keep_members: bool) -> Vec<ScalarValue> {
    let mut row = Vec::with_capacity(kinds.len() + usize::from(keep_members));
    for &kind in kinds {
        row.push(Accumulator::new(kind).finalize());
    }
    if keep_members {
        row.push(ScalarValue::List(Vec::new()));
    }
    row
}
