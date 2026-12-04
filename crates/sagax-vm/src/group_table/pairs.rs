//! The pairs of a CountDistinct: a table keyed on (group id, value) with no aggregate, one per
//! CountDistinct aggregate, folded after the groups of a chunk are known.
//!
//! The group id is the group's directory address, held in a synthetic Int64 column pushed onto the
//! chunk for the call; the value is the aggregate's input column. A pair's hash is the group's
//! stored hash with the value mixed in by the value's hash primitive ([`mix_column`], the function
//! the key hash is built from), so the group's key is not hashed, compared or copied again, and a
//! pair compares its group id first and then its value. A pair the table did not hold adds one to
//! its group's count.

use sagax_core::Result;
use sagax_data::kept::RowAddr;
use sagax_data::{ColumnData, DataChunk};

use super::{Given, GroupCx, GroupTable, addr_of, at, bad, over, put, rows_of, set};
use crate::hash_key::mix_column;

/// Add one to the i64 count in an 8-byte region slot.
fn bump(slot: &mut [u8]) -> Result<()> {
    let w: [u8; 8] = slot
        .get(..8)
        .and_then(|b| b.try_into().ok())
        .ok_or_else(over)?;
    let n = i64::from_le_bytes(w).wrapping_add(1);
    slot.get_mut(..8)
        .ok_or_else(over)?
        .copy_from_slice(&n.to_le_bytes());
    Ok(())
}

impl GroupTable {
    /// Fold the rows of `chunk` into the pair table of each CountDistinct aggregate and add one to
    /// the count of every group that gained a pair. The groups of the rows are in `sc.pos` (or the
    /// one group of an ungrouped table). A NULL value is not a value and adds no pair.
    ///
    /// # Safety
    /// As [`GroupTable::update`].
    pub(super) unsafe fn update_pairs(
        &mut self,
        chunk: &mut DataChunk,
        filters: &[Option<&[u16]>],
        (n, limit): (usize, usize),
        cx: &mut GroupCx<'_>,
    ) -> Result<()> {
        let Self {
            aggs,
            pairs,
            sc,
            gid_col,
            pair_sel,
            store,
            key_cols,
            ..
        } = self;
        let ungrouped = key_cols.is_empty();
        for (k, (plan, pair)) in aggs.iter().zip(pairs.iter_mut()).enumerate() {
            let Some(pair) = pair else { continue };
            let c = plan
                .spec
                .col
                .ok_or_else(|| bad("a CountDistinct with no input column"))?;
            let filter = filters.get(k).copied().flatten();
            sc.psel.clear();
            {
                let col = chunk
                    .columns
                    .get(c)
                    .ok_or_else(|| bad("an aggregate input that the chunk does not have"))?;
                if matches!(col.data, ColumnData::Null) {
                    continue;
                }
                let list = filter.or(chunk.selection.indices());
                for row in rows_of(list, n) {
                    if col.validity.is_valid(row) {
                        put(&mut sc.psel, row as u16)?;
                    }
                }
            }
            if sc.psel.is_empty() {
                continue;
            }
            let mut g = gid_col
                .take()
                .ok_or_else(|| bad("a pair update with no group column"))?;
            let ColumnData::Int64(ids) = &mut g.data else {
                return Err(bad("a group column that is not Int64"));
            };
            let ids = ids.owned_mut();
            for &row in sc.psel.as_slice() {
                let r = usize::from(row);
                let hash = at(&sc.hashes, r)?;
                set(&mut sc.phash, r, hash)?;
                let gid = if ungrouped { 1 } else { at(&sc.pos, r)? };
                *ids.get_mut(r).ok_or_else(over)? = gid as i64;
            }
            let value = chunk
                .columns
                .get(c)
                .ok_or_else(|| bad("an aggregate input that the chunk does not have"))?;
            let hashes = sc.phash.as_mut_slice().get_mut(..limit).ok_or_else(over)?;
            mix_column(cx.simd, value, Some(sc.psel.as_slice()), hashes);
            pair_sel.set_indices(sc.psel.as_slice());
            std::mem::swap(&mut chunk.selection, pair_sel);
            let gi = chunk.columns.len();
            chunk.columns.push(g);
            if let Some(first) = pair.key_cols.first_mut() {
                *first = gi;
            }
            // SAFETY: the caller's contract; the group column holds plain words.
            let res = unsafe {
                pair.update_with(
                    chunk,
                    &[],
                    cx,
                    Some(Given {
                        hashes: sc.phash.as_slice(),
                        arrival: sc.arrival.as_slice(),
                    }),
                )
            };
            *gid_col = chunk.columns.pop();
            std::mem::swap(&mut chunk.selection, pair_sel);
            res?;
            for &row in pair.sc.news.as_slice() {
                let addr = if ungrouped {
                    RowAddr::new(0, 0)
                } else {
                    addr_of(at(&sc.pos, usize::from(row))? - 1)
                };
                bump(store.region_slot_mut(addr, plan.region)?)?;
            }
        }
        Ok(())
    }
}
