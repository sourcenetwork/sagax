//! The group directory: open addressing with the hash stored beside each slot, so a probe step
//! compares a hash and touches a group page only when the hashes are equal.
//!
//! Growth never makes one call pay for the whole table. At load 5/8 a directory of twice the size
//! is charged at once through `reserve_vec` (the ledger writes once) and then cleared 16 slots per
//! group inserted while inserts still go to the old directory; the old one cannot pass load 3/4
//! before the clearing ends. After that the old slots move two per admitted row and per insert,
//! lookups check the new directory and then the old until the move ends, and inserts go to the
//! new one. Moves and clears are counted ([`Directory::touched`]), so a test can bound the work of
//! each call. An old slot is never changed by a move, so its probe chains stay whole.

use sagax_core::{Result, SagaxError};
use sagax_data::kept::{ChargedVec, RunMemory};

/// Slots of the first directory.
const INITIAL: usize = 64;
/// Slots of the new directory cleared per group inserted while it is being cleared.
const CLEAR_PER_INSERT: usize = 16;
/// Slots of the old directory moved per admitted row and per insert while it is being moved.
pub(super) const MOVE_PER_STEP: usize = 2;

/// The address of an empty slot.
const EMPTY: u64 = 0;

/// One slot: the key hash and a nonzero address (0 marks an empty slot).
#[derive(Clone, Copy, Default, Debug)]
pub(super) struct Slot {
    pub(super) hash: u64,
    pub(super) addr: u64,
}

fn out_of_balance() -> SagaxError {
    SagaxError::Execution("memory accounting is out of balance".to_owned())
}

/// Look `hash` up in `slots` (a power of two long), calling `eq` on the address of each slot with
/// an equal hash until it answers true.
fn probe(
    slots: &[Slot],
    hash: u64,
    eq: &mut impl FnMut(u64) -> Result<bool>,
) -> Result<Option<u64>> {
    if slots.is_empty() {
        return Ok(None);
    }
    let mask = slots.len() - 1;
    let mut i = hash as usize & mask;
    // A directory is never fuller than 3/4, so an empty slot ends the walk; the bound only keeps
    // a broken table from looping.
    for _ in 0..slots.len() {
        let s = slots.get(i).ok_or_else(out_of_balance)?;
        if s.addr == EMPTY {
            return Ok(None);
        }
        if s.hash == hash && eq(s.addr)? {
            return Ok(Some(s.addr));
        }
        i = (i + 1) & mask;
    }
    Ok(None)
}

/// Put `(hash, addr)` in the first empty slot of its probe chain.
fn place(slots: &mut [Slot], hash: u64, addr: u64) -> Result<()> {
    if slots.is_empty() {
        return Err(out_of_balance());
    }
    let mask = slots.len() - 1;
    let mut i = hash as usize & mask;
    for _ in 0..slots.len() {
        let s = slots.get_mut(i).ok_or_else(out_of_balance)?;
        if s.addr == EMPTY {
            *s = Slot { hash, addr };
            return Ok(());
        }
        i = (i + 1) & mask;
    }
    Err(out_of_balance())
}

/// Replace the address `from` of the slot with `hash` by `to`; whether a slot was found.
fn replace(slots: &mut [Slot], hash: u64, from: u64, to: u64) -> bool {
    if slots.is_empty() {
        return false;
    }
    let mask = slots.len() - 1;
    let mut i = hash as usize & mask;
    for _ in 0..slots.len() {
        let Some(s) = slots.get_mut(i) else {
            return false;
        };
        if s.addr == EMPTY {
            return false;
        }
        if s.hash == hash && s.addr == from {
            s.addr = to;
            return true;
        }
        i = (i + 1) & mask;
    }
    false
}

/// The directory. See the module documentation.
pub(super) struct Directory {
    cur: ChargedVec<Slot>,
    next: ChargedVec<Slot>,
    /// Slots of the directory being built, or 0 when no growth is running.
    next_cap: usize,
    /// While moving: the next slot of `cur` to move.
    pos: usize,
    live: usize,
    touched: u64,
}

impl Directory {
    /// An empty directory of the first size, charged through `mem`.
    pub(super) fn new(mem: &mut RunMemory) -> Result<Self> {
        let mut cur = ChargedVec::default();
        mem.reserve_vec(&mut cur, INITIAL)?;
        if !cur.resize_within(INITIAL, Slot::default()) {
            return Err(out_of_balance());
        }
        Ok(Self {
            cur,
            next: ChargedVec::default(),
            next_cap: 0,
            pos: 0,
            live: 0,
            touched: 0,
        })
    }

    /// A directory with no slot, charged nothing: what a table keeps after its directory was
    /// given back. It finds nothing and takes no insert.
    pub(super) fn dropped() -> Self {
        Self {
            cur: ChargedVec::default(),
            next: ChargedVec::default(),
            next_cap: 0,
            pos: 0,
            live: 0,
            touched: 0,
        }
    }

    /// Bytes of slots held (the directory being built included).
    pub(super) fn bytes(&self) -> usize {
        (self.cur.len() + self.next_cap) * core::mem::size_of::<Slot>()
    }

    /// The bytes a growth would charge at once if `inserts` more slots were taken: the next
    /// directory's, or 0 when none would start.
    pub(super) fn growth_bytes(&self, inserts: usize) -> usize {
        let cap = self.cur.len();
        if self.next_cap == 0 && (self.live + inserts) * 8 >= cap * 5 {
            cap.saturating_mul(2) * core::mem::size_of::<Slot>()
        } else {
            0
        }
    }

    /// Whether any slot of `hash` exists, whatever its address: a row whose hash is here may
    /// belong to one of the groups this directory holds.
    pub(super) fn has_hash(&self, hash: u64) -> Result<bool> {
        Ok(self.find(hash, &mut |_| Ok(true))?.is_some())
    }

    /// Slots of the directory that takes inserts' lookups first (the larger one while growing).
    /// Slots in use.
    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.live
    }

    #[cfg(test)]
    pub(super) fn capacity(&self) -> usize {
        if self.next_cap == 0 {
            self.cur.len()
        } else {
            self.next_cap
        }
    }

    /// Slots cleared or moved so far, over the life of the directory.
    #[cfg(test)]
    pub(super) fn touched(&self) -> u64 {
        self.touched
    }

    /// Whether a growth is running.
    #[cfg(test)]
    pub(super) fn growing(&self) -> bool {
        self.next_cap != 0
    }

    fn moving(&self) -> bool {
        self.next_cap != 0 && self.next.len() == self.next_cap
    }

    fn clearing(&self) -> bool {
        self.next_cap != 0 && self.next.len() < self.next_cap
    }

    /// The address of the slot whose hash is `hash` and for which `eq(addr)` is true.
    pub(super) fn find(
        &self,
        hash: u64,
        eq: &mut impl FnMut(u64) -> Result<bool>,
    ) -> Result<Option<u64>> {
        if self.moving()
            && let Some(a) = probe(self.next.as_slice(), hash, eq)?
        {
            return Ok(Some(a));
        }
        probe(self.cur.as_slice(), hash, eq)
    }

    /// Add `(hash, addr)`, which is not in the directory, then do this insert's share of any
    /// growth. `addr` must be nonzero.
    pub(super) fn insert(&mut self, hash: u64, addr: u64, mem: &mut RunMemory) -> Result<()> {
        let target = if self.moving() {
            self.next.as_mut_slice()
        } else {
            self.cur.as_mut_slice()
        };
        place(target, hash, addr)?;
        self.live += 1;
        self.grow(mem)
    }

    /// Do the moving share of `rows` admitted rows.
    pub(super) fn advance(&mut self, rows: usize, mem: &mut RunMemory) -> Result<()> {
        if self.moving() {
            self.move_slots(rows.saturating_mul(MOVE_PER_STEP), mem)?;
        }
        Ok(())
    }

    /// Run any growth to its end now, giving the old directory back. For a directory built in one
    /// go (a rebuild after a spill), where the work is already linear in the groups.
    pub(super) fn finish(&mut self, mem: &mut RunMemory) -> Result<()> {
        while self.clearing() {
            if self.next.push(Slot::default()).is_err() {
                break;
            }
            self.touched += 1;
        }
        if self.moving() {
            self.move_slots(self.cur.len(), mem)?;
        }
        Ok(())
    }

    /// Change the address `from` of the slot with `hash` to `to`, in both directories while one
    /// grows, so no copy keeps the old address.
    pub(super) fn patch(&mut self, hash: u64, from: u64, to: u64) -> Result<()> {
        let a = replace(self.cur.as_mut_slice(), hash, from, to);
        let b = self.moving() && replace(self.next.as_mut_slice(), hash, from, to);
        if a || b {
            Ok(())
        } else {
            Err(out_of_balance())
        }
    }

    fn grow(&mut self, mem: &mut RunMemory) -> Result<()> {
        if self.next_cap == 0 {
            if self.live * 8 < self.cur.len() * 5 {
                return Ok(());
            }
            let cap = self.cur.len().checked_mul(2).ok_or_else(out_of_balance)?;
            mem.reserve_vec(&mut self.next, cap)?;
            self.next_cap = cap;
        }
        if self.clearing() {
            for _ in 0..CLEAR_PER_INSERT {
                if self.next.push(Slot::default()).is_err() {
                    break;
                }
                self.touched += 1;
                if !self.clearing() {
                    break;
                }
            }
            return Ok(());
        }
        self.move_slots(MOVE_PER_STEP, mem)
    }

    fn move_slots(&mut self, count: usize, mem: &mut RunMemory) -> Result<()> {
        for _ in 0..count {
            let Some(s) = self.cur.as_slice().get(self.pos).copied() else {
                break;
            };
            self.pos += 1;
            self.touched += 1;
            if s.addr != EMPTY {
                place(self.next.as_mut_slice(), s.hash, s.addr)?;
            }
        }
        if self.pos >= self.cur.len() {
            let old = std::mem::replace(&mut self.cur, std::mem::take(&mut self.next));
            mem.release_vec(old)?;
            self.next_cap = 0;
            self.pos = 0;
        }
        Ok(())
    }

    /// Give the directory's memory back to the ledger.
    pub(super) fn release(self, mem: &mut RunMemory) -> Result<()> {
        mem.release_vec(self.cur)?;
        mem.release_vec(self.next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sagax_core::{CappedLedger, Ledger, UnlimitedLedger};
    use std::sync::Arc;

    fn mem_with(l: Arc<dyn Ledger>) -> RunMemory {
        let mut mem = RunMemory::default();
        mem.bind(&l).unwrap();
        mem
    }

    /// A well spread hash of `i` (the directory takes hashes as given).
    fn h(i: u64) -> u64 {
        sagax_core::hash_word(sagax_core::HASH_START, i)
    }

    /// Insert `n` distinct keys in calls of `rows` rows each and return the most slots one call
    /// cleared or moved, and the most that one call may do by the module's rule.
    fn grow_to(n: u64, rows: u64) -> (Directory, RunMemory, u64, u64) {
        let ledger: Arc<dyn Ledger> = Arc::new(UnlimitedLedger::new());
        let mut mem = mem_with(ledger);
        let mut d = Directory::new(&mut mem).unwrap();
        let (mut worst, mut allowed) = (0u64, 0u64);
        let mut i = 0;
        while i < n {
            let k = rows.min(n - i);
            let before = d.touched();
            d.advance(k as usize, &mut mem).unwrap();
            for j in i..i + k {
                let key = j;
                let hit = d.find(h(key), &mut |a| Ok(a == key + 1)).unwrap();
                assert!(hit.is_none(), "key {key} found before its insert");
                d.insert(h(key), key + 1, &mut mem).unwrap();
            }
            let did = d.touched() - before;
            let cap =
                (CLEAR_PER_INSERT as u64 + MOVE_PER_STEP as u64) * k + MOVE_PER_STEP as u64 * k;
            worst = worst.max(did);
            allowed = allowed.max(cap);
            assert!(did <= cap, "a call of {k} rows touched {did} slots");
            i += k;
        }
        (d, mem, worst, allowed)
    }

    fn assert_all_found(d: &Directory, n: u64) {
        for key in (0..n).step_by(((n / 997).max(1)) as usize) {
            let hit = d.find(h(key), &mut |a| Ok(a == key + 1)).unwrap();
            assert_eq!(hit, Some(key + 1), "key {key} lost");
        }
        assert!(
            d.find(h(n + 5), &mut |a| Ok(a == n + 6)).unwrap().is_none(),
            "a key that was never inserted was found"
        );
    }

    #[test]
    fn every_key_stays_findable_across_growth_in_small_and_chunk_sized_calls() {
        for rows in [1, 7, 1024] {
            let (d, mut mem, _, _) = grow_to(40_000, rows);
            assert_eq!(d.len(), 40_000);
            assert_all_found(&d, 40_000);
            d.release(&mut mem).unwrap();
        }
    }

    #[test]
    fn growth_from_one_to_three_million_groups_does_bounded_work_per_call() {
        let (d, mut mem, worst, allowed) = grow_to(3_000_000, 1024);
        assert!(worst <= allowed);
        // The most one call did is far below the table: it did not rebuild the directory.
        assert!(worst < (d.capacity() / 8) as u64);
        assert_all_found(&d, 3_000_000);
        d.release(&mut mem).unwrap();
    }

    #[test]
    #[ignore = "10M groups and about 400 MiB of directory; run with --ignored"]
    fn growth_from_one_to_ten_million_groups_does_bounded_work_per_call() {
        let (d, mut mem, worst, allowed) = grow_to(10_000_000, 1024);
        assert!(worst <= allowed);
        assert_all_found(&d, 10_000_000);
        d.release(&mut mem).unwrap();
    }

    #[test]
    fn a_growth_is_charged_once_and_the_ledger_balances_when_it_is_released() {
        let ledger = Arc::new(UnlimitedLedger::new());
        let mut mem = mem_with(Arc::clone(&ledger) as Arc<dyn Ledger>);
        let mut d = Directory::new(&mut mem).unwrap();
        for k in 0..200u64 {
            d.insert(h(k), k + 1, &mut mem).unwrap();
        }
        assert!(d.capacity() >= 256);
        d.release(&mut mem).unwrap();
        mem.end_run(0);
        assert_eq!(ledger.used_bytes(), 0);
    }

    #[test]
    fn a_refused_grant_for_the_next_directory_is_an_error() {
        let ledger: Arc<dyn Ledger> = Arc::new(CappedLedger::new(INITIAL * 16 + 64));
        let mut mem = mem_with(ledger);
        let mut d = Directory::new(&mut mem).unwrap();
        let mut failed = false;
        for k in 0..64u64 {
            if d.insert(h(k), k + 1, &mut mem).is_err() {
                failed = true;
                break;
            }
        }
        assert!(
            failed,
            "growth past the grant must fail, not succeed unaccounted"
        );
    }

    #[test]
    fn a_patched_address_replaces_every_copy_while_a_move_runs() {
        let ledger: Arc<dyn Ledger> = Arc::new(UnlimitedLedger::new());
        let mut mem = mem_with(ledger);
        let mut d = Directory::new(&mut mem).unwrap();
        let mut k = 0u64;
        while !d.growing() {
            d.insert(h(k), k + 1, &mut mem).unwrap();
            k += 1;
        }
        let pending = 1u64 << 63;
        d.insert(h(1_000_000), pending, &mut mem).unwrap();
        // Run the growth through its clearing and part of the way into its move, then patch.
        for j in 0..20u64 {
            d.insert(h(2_000_000 + j), 5 + j, &mut mem).unwrap();
        }
        d.patch(h(1_000_000), pending, 77).unwrap();
        assert_eq!(
            d.find(h(1_000_000), &mut |a| Ok(a == 77)).unwrap(),
            Some(77)
        );
        assert!(
            d.find(h(1_000_000), &mut |a| Ok(a == pending))
                .unwrap()
                .is_none(),
            "a stale copy kept the pending address"
        );
        assert!(d.patch(h(1_000_000), pending, 78).is_err());
        d.release(&mut mem).unwrap();
    }
}
