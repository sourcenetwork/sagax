//! Background job execution, compilation, disk recovery, and segment persistence for [`QueryCache`].

use core::sync::atomic::{Ordering, fence};
use std::sync::Arc;
use std::time::Instant;

use sagax_core::{Dialect, Ledger, Result, cycles};
use sagax_data::LayoutRegistry;
use sagax_jit::{ExecutableMapping, JitCompiler, LoadMode, StageShape};
use sagax_plan::PlanKey;

use super::{CacheJob, QueryCache, StoreAcquire};
use crate::dissemination::PlanEventKind;
use crate::gate::{StageInput, stage_inputs};
use crate::record::{
    LoadedKernel, PlanCode, PlanRecord, RecordPins, SegmentMapping, entries_match_plan,
};
use crate::store::{RecoveredRecord, SegmentStore};

/// Releases the seeding claims of a record's plan when a compile job ends.
struct SeedingRelease<'a> {
    cache: &'a QueryCache,
    record: Arc<PlanRecord>,
}

impl Drop for SeedingRelease<'_> {
    fn drop(&mut self) {
        if let Some(plan) = self.record.native_plan() {
            self.cache.release_seeding(plan);
        }
    }
}

/// Bytes reserved from the ledger for one compile job, released when it drops.
struct WorkingReservation<'a> {
    ledger: &'a dyn Ledger,
    bytes: usize,
}

impl<'a> WorkingReservation<'a> {
    /// Reserve `bytes` (nothing for 0); an error when the ledger refuses.
    fn take(ledger: &'a dyn Ledger, bytes: usize) -> Result<Self> {
        if bytes > 0 {
            ledger.try_reserve(bytes)?;
        }
        Ok(Self { ledger, bytes })
    }
}

impl Drop for WorkingReservation<'_> {
    fn drop(&mut self) {
        if self.bytes > 0 {
            self.ledger.release(self.bytes);
        }
    }
}

impl QueryCache {
    /// Execute one bounded background unit of work (recovery, unmap release, index add, compile,
    /// or disk write). Returns `true` if work was performed, and then advances the epoch.
    pub fn run_job(
        &self,
        compiler: Option<&JitCompiler>,
        expected_catalog_ver: u64,
        dialect: &Arc<dyn Dialect>,
        layouts: &Arc<LayoutRegistry>,
    ) -> bool {
        if self.refusing() {
            return self.drain_closed_releases();
        }
        // Time is read here, in jobs, never on a worker's path.
        let (t0, c0) = (self.started.elapsed(), cycles());
        let ran = self.run_one_job(compiler, expected_catalog_ver, dialect, layouts);
        if ran {
            self.jobs_run.fetch_add(1, Ordering::Relaxed);
            self.epoch.fetch_add(1, Ordering::Relaxed);
            let ns = u64::try_from(self.started.elapsed().saturating_sub(t0).as_nanos())
                .unwrap_or(u64::MAX);
            self.job_ns.fetch_add(ns, Ordering::Relaxed);
            self.job_cycles
                .fetch_add(cycles().saturating_sub(c0), Ordering::Relaxed);
            // A job that retired a kernel leaves its mapping in this thread's kovan batch:
            // flush it here (a no-op when the batch is empty) and drain what it released, so an
            // idle job thread never holds retired executable code.
            kovan::flush_pending();
            self.drain_releases();
        }
        ran
    }

    fn run_one_job(
        &self,
        compiler: Option<&JitCompiler>,
        expected_catalog_ver: u64,
        dialect: &Arc<dyn Dialect>,
        layouts: &Arc<LayoutRegistry>,
    ) -> bool {
        // 1. Drain any pending deferred unmap releases (no worker ever unmaps!).
        if self.drain_releases() {
            return true;
        }

        // 2. Recover one startup `.sgax` record if any remain (newest-first).
        if let Some(recov) = self.next_recovered() {
            self.handle_recovered_record(recov, compiler, expected_catalog_ver, dialect, layouts);
            return true;
        }

        // 3. One queued job and one compile request, the queue tried first alternating by turn so
        // neither starves the other.
        let compile_first = self.jobs_run.load(Ordering::Relaxed) & 1 == 1;
        if compile_first && self.run_compile_request(compiler) {
            return true;
        }
        if let Some(job) = self.dequeue_job() {
            match job {
                CacheJob::AddRecord(rec) => {
                    self.insert_with_memory_bound(Arc::clone(&rec));
                    if rec.in_index.load(Ordering::Acquire) {
                        self.emit_dissemination(&rec, PlanEventKind::Lowered, 0);
                    }
                }
                CacheJob::EvictStalePins => self.evict_stale_pins(dialect, layouts),
                CacheJob::VerifyDiskCode(record) => {
                    self.handle_verify_disk(Arc::clone(&record), compiler);
                }
                CacheJob::RecompileStaleTag(record) => {
                    self.handle_compile_job(record, compiler);
                }
                CacheJob::PersistAndLoad { record, kernel } => {
                    self.handle_persist_and_load(vec![(record, kernel)]);
                }
            }
            return true;
        }
        !compile_first && self.run_compile_request(compiler)
    }

    /// Compile the hottest waiting request. Returns whether one was picked.
    pub(super) fn run_compile_request(&self, compiler: Option<&JitCompiler>) -> bool {
        let Some(record) = self.pick_hottest() else {
            return false;
        };
        self.handle_compile_job(record, compiler);
        true
    }

    /// Take the waiting request with the largest estimate. The scan reads the queue's length,
    /// pops that many requests one at a time, keeps the one with the largest estimate read now
    /// and pushes every other back at once: it holds one request and allocates nothing. A
    /// push-back that finds the queue full releases that record's claim and counts a drop.
    pub(super) fn pick_hottest(&self) -> Option<Arc<PlanRecord>> {
        let mut best: Option<(u64, Arc<PlanRecord>)> = None;
        let scan = self
            .compiles_len
            .load(Ordering::Relaxed)
            .min(self.compile_requests.capacity());
        for _ in 0..scan {
            let Some(record) = self.dequeue_compile() else {
                break;
            };
            // Cycles order as nanoseconds do (one clock), so no conversion is needed; a plan with no
            // sampled call orders last.
            let estimate = record.estimated_cycles().unwrap_or(0);
            match best.take() {
                Some((held, other)) if held >= estimate => {
                    self.push_compile_request(record);
                    best = Some((held, other));
                }
                Some((_, other)) => {
                    self.push_compile_request(other);
                    best = Some((estimate, record));
                }
                None => best = Some((estimate, record)),
            }
        }
        best.map(|(_, record)| record)
    }

    /// Take the record under `key` out of the index and release what it was charged.
    pub(super) fn remove_indexed(&self, key: &PlanKey) -> bool {
        let Some(removed) = self.index.remove(key.as_bytes()) else {
            return false;
        };
        removed.in_index.store(false, Ordering::Release);
        removed.native_slot.store_none();
        self.memory_used
            .fetch_sub(removed.memory_bytes() as u64, Ordering::AcqRel);
        self.ledger.release(removed.memory_bytes());
        true
    }

    /// Drop the unheld records pinned to snapshots other than `dialect` and `layouts`. A record a
    /// plan handle holds stays: its handle keeps running on the snapshot it pinned.
    // vertexia: one pass over the index per update, bounded by the memory cap; a record held
    // by a handle during the pass stays until trimmed. Upgrade path: evict it when its handle drops.
    fn evict_stale_pins(&self, dialect: &Arc<dyn Dialect>, layouts: &Arc<LayoutRegistry>) {
        let (dialect, layouts) = (dialect.digest(), layouts.digest());
        let stale: Vec<PlanKey> = self
            .index
            .iter()
            .filter(|(_, rec)| {
                // The index's reference and the iterator's own copy are the two an unheld record has.
                Arc::strong_count(rec) == 2
                    && (rec.pins().dialect.digest() != dialect
                        || rec.pins().layouts.digest() != layouts)
            })
            .map(|(key, _)| key.clone())
            .collect();
        for key in &stale {
            self.remove_indexed(key);
        }
    }

    fn insert_with_memory_bound(&self, rec: Arc<PlanRecord>) {
        if self.refusing() {
            return;
        }
        self.select_native_plan(&rec);
        let already_in_index = rec.in_index.load(Ordering::Acquire);
        let need = if already_in_index {
            0
        } else {
            rec.memory_bytes() as u64
        };
        if need > self.config.max_memory {
            return;
        }
        while self.memory_used.load(Ordering::Acquire) + need > self.config.max_memory {
            let mut coldest: Option<(PlanKey, u64)> = None;
            for entry in self.index.iter() {
                if already_in_index && entry.0.as_bytes() == rec.key.as_bytes() {
                    continue;
                }
                let tick = entry.1.counts.last_used_tick.load(Ordering::Relaxed);
                if coldest.as_ref().is_none_or(|(_, ct)| tick < *ct) {
                    coldest = Some((entry.0.clone(), tick));
                }
            }
            let Some((old_key, _)) = coldest else {
                break;
            };
            if !self.index.contains_key(old_key.as_bytes()) {
                continue;
            }
            if !self.remove_indexed(&old_key) {
                break;
            }
        }

        if already_in_index || self.index.contains_key(rec.key.as_bytes()) || self.refusing() {
            return;
        }
        if self.ledger.try_reserve(rec.memory_bytes()).is_err() {
            return;
        }
        if self
            .index
            .insert_if_absent(rec.key.clone(), Arc::clone(&rec))
            .is_none()
        {
            rec.in_index.store(true, Ordering::Release);
            self.memory_used.fetch_add(need, Ordering::AcqRel);
            fence(Ordering::SeqCst);
            if self.closed.load(Ordering::Acquire) {
                self.remove_indexed(&rec.key);
            }
        } else {
            self.ledger.release(rec.memory_bytes());
        }
    }

    /// The next record recovery has to hand over, reading one segment when the last is used up.
    /// None when nothing remains or another job holds the store, which a later job retries.
    fn next_recovered(&self) -> Option<RecoveredRecord> {
        let mut guard = match self.try_acquire_store() {
            StoreAcquire::Acquired(g) => g,
            StoreAcquire::Busy | StoreAcquire::Closed => return None,
        };
        guard
            .get_mut()
            .as_mut()
            .and_then(SegmentStore::next_recovered)
    }

    fn handle_recovered_record(
        &self,
        recov: RecoveredRecord,
        compiler: Option<&JitCompiler>,
        expected_cat: u64,
        dialect: &Arc<dyn Dialect>,
        layouts: &Arc<LayoutRegistry>,
    ) {
        if self.refusing() {
            return;
        }
        let r = recov.record;
        if r.plan_key.catalog_version() != Some(expected_cat)
            || r.plan_key.layout_digest() != Some(layouts.digest())
            || r.plan_key.dialect_digest() != Some(dialect.digest())
            || r.plan_key.bytecode_version() != Some(sagax_core::BYTECODE_VERSION)
        {
            return;
        }
        let Ok(program) = sagax_vm::BytecodeProgram::decode(&r.bytecode_bytes) else {
            return;
        };
        if sagax_vm::BytecodeVerifier::verify(&program).is_err() {
            return;
        }
        let seg_id = r.segment_id;
        let code_dropped = r.code_dropped;
        let rec = Arc::new(PlanRecord::new(
            r.plan_key,
            r.plan_bytes.into_boxed_slice(),
            Arc::new(program),
            r.bytecode_bytes.len(),
            RecordPins {
                dialect: Arc::clone(dialect),
                layouts: Arc::clone(layouts),
            },
        ));
        if let StoreAcquire::Acquired(mut guard) = self.try_acquire_store()
            && let Some(st) = guard.get_mut().as_mut()
        {
            st.register_recovered_record(seg_id, Arc::clone(&rec));
        }

        self.insert_with_memory_bound(Arc::clone(&rec));

        if code_dropped {
            // Written by an older format or naming a class this build does not know: the record
            // keeps its bytecode and earns its code again, newest first.
            self.drop_unusable_code(&rec, compiler);
        } else if let Some(loc) = recov.disk_loc {
            let tag_matches = compiler.is_some_and(|c| loc.code_tag.matches(c.tag()));
            let plan_matches = rec
                .native_plan()
                .is_some_and(|p| entries_match_plan(&loc.entries, p));
            if tag_matches && !plan_matches {
                self.drop_unusable_code(&rec, compiler);
            } else if tag_matches {
                rec.disk_loc.store_some(loc);
                rec.disk_unchecked.store(true, Ordering::Release);
                if self.config.warm_on_open && rec.try_claim_verify() {
                    self.push_job(CacheJob::VerifyDiskCode(rec));
                }
            } else if compiler.is_some() && self.load_mode != LoadMode::InterpreterOnly {
                self.stale_tag_recompiles.fetch_add(1, Ordering::Relaxed);
                // The record had earned its code: a dropped request leaves it earned, so its next
                // run end asks again.
                rec.earned.store(true, Ordering::Release);
                if rec.try_claim_compile() {
                    self.push_job(CacheJob::RecompileStaleTag(rec));
                }
            }
        }
    }

    /// A record whose stored code cannot run here: it had earned its compile, so it asks for one
    /// without the estimate test until its code is published. Counts the record, and queues the
    /// compile unless this build does not compile.
    fn drop_unusable_code(&self, rec: &Arc<PlanRecord>, compiler: Option<&JitCompiler>) {
        if compiler.is_none() || self.load_mode == LoadMode::InterpreterOnly {
            return;
        }
        self.unusable_code_recompiles
            .fetch_add(1, Ordering::Relaxed);
        rec.earned.store(true, Ordering::Release);
        if rec.try_claim_compile() {
            self.push_job(CacheJob::RecompileStaleTag(Arc::clone(rec)));
        }
    }

    /// Push `job`, or when closed/full release the claim the job carried (counting drops when full),
    /// so the plan or check it stood for is asked again by a later run instead of never.
    /// Every push into the job queue goes through here. Returns whether the job was queued.
    pub(super) fn push_job(&self, job: CacheJob) -> bool {
        if self.refusing() {
            Self::release_dropped_job_claim(job);
            return false;
        }
        let Err(dropped) = self.enqueue_job(job) else {
            return true;
        };
        self.dropped_jobs.fetch_add(1, Ordering::Relaxed);
        Self::release_dropped_job_claim(dropped);
        false
    }

    fn release_dropped_job_claim(dropped: CacheJob) {
        match dropped {
            CacheJob::VerifyDiskCode(record) => {
                record.verify_requested.store(false, Ordering::Release);
            }
            CacheJob::RecompileStaleTag(record) | CacheJob::PersistAndLoad { record, .. } => {
                record.release_compile_claim();
            }
            CacheJob::AddRecord(_) | CacheJob::EvictStalePins => {}
        }
    }

    pub(super) fn handle_verify_disk(
        &self,
        record: Arc<PlanRecord>,
        compiler: Option<&JitCompiler>,
    ) {
        let Some(loc_guard) = record.disk_loc.load() else {
            return;
        };
        let loc = (*loc_guard).clone();
        drop(loc_guard);

        if let Some(comp) = compiler
            && !loc.code_tag.matches(comp.tag())
        {
            record.clear_disk_loc();
            self.stale_tag_recompiles.fetch_add(1, Ordering::Relaxed);
            record.earned.store(true, Ordering::Release);
            if record.try_claim_compile() {
                self.push_job(CacheJob::RecompileStaleTag(record));
            }
            return;
        }
        // Code compiled under another gate, tier cap or layout never loads: the stored table must
        // be the plan the gate selects now.
        self.select_native_plan(&record);
        if !record
            .native_plan()
            .is_some_and(|p| entries_match_plan(&loc.entries, p))
        {
            record.clear_disk_loc();
            self.drop_unusable_code(&record, compiler);
            return;
        }
        let mut guard = match self.try_acquire_store() {
            StoreAcquire::Acquired(g) => g,
            StoreAcquire::Busy => {
                self.push_job(CacheJob::VerifyDiskCode(record));
                return;
            }
            StoreAcquire::Closed => {
                record.verify_requested.store(false, Ordering::Release);
                return;
            }
        };
        if self.refusing() {
            record.verify_requested.store(false, Ordering::Release);
            return;
        }
        let res = guard
            .get_mut()
            .as_mut()
            .map(|st| st.load_from_disk(&loc, &self.ledger))
            .map(|loaded| loaded.and_then(|kernel| record.publish_kernel(kernel)));
        let verified = match res {
            Some(Ok(())) => {
                self.disk_verifications.fetch_add(1, Ordering::Relaxed);
                fence(Ordering::SeqCst);
                if self.closed.load(Ordering::Acquire) {
                    record.native_slot.store_none();
                    kovan::flush_pending();
                    self.drain_releases();
                    false
                } else {
                    true
                }
            }
            Some(Err(_)) => {
                // Disk code corrupted or missing: clear stale disk_loc cleanly.
                record.clear_disk_loc();
                false
            }
            None => false,
        };
        drop(guard);
        if verified {
            self.emit_dissemination(&record, PlanEventKind::LoadedFromDisk, 0);
        }
    }

    fn handle_compile_job(&self, record: Arc<PlanRecord>, compiler: Option<&JitCompiler>) {
        let record = self.index.get(record.key.as_bytes()).unwrap_or(record);
        // Whichever way the job ends, the classes it was seeding are free to be seeded again.
        let _seeding = SeedingRelease {
            cache: self,
            record: Arc::clone(&record),
        };
        if self.refusing() {
            record.release_compile_claim();
            return;
        }
        if record.native_slot.load().is_some() {
            return;
        }
        if let Some(loc_guard) = record.disk_loc.load() {
            let loc = (*loc_guard).clone();
            drop(loc_guard);
            if compiler.is_some_and(|c| loc.code_tag.matches(c.tag())) {
                self.handle_verify_disk(Arc::clone(&record), compiler);
                if record.native_slot.load().is_some() {
                    return;
                }
            } else {
                record.clear_disk_loc();
                self.stale_tag_recompiles.fetch_add(1, Ordering::Relaxed);
            }
        }

        let Some(comp) = compiler else {
            return;
        };
        let Some(plan) = record.native_plan().filter(|p| !p.entries.is_empty()) else {
            return;
        };
        if !record.try_start_compile() {
            return;
        }
        let Ok(inputs) = stage_inputs(&record.program, &record.pins().layouts, plan) else {
            self.compile_rejections.fetch_add(1, Ordering::Relaxed);
            return;
        };
        // The compiler's working memory is charged before it exists and released when this job
        // ends, whichever way it ends. A refusal is not a verdict on the plan: the claim goes
        // back, so a later run asks again.
        let working: usize = plan
            .entries
            .iter()
            .map(|s| self.compile_working[s.class.index()])
            .sum();
        let Ok(_working) = WorkingReservation::take(&*self.ledger, working) else {
            self.compile_working_refusals
                .fetch_add(1, Ordering::Relaxed);
            record.release_compile_claim();
            return;
        };

        let shapes: Vec<StageShape<'_>> = inputs.iter().map(StageInput::shape).collect();
        let t0 = Instant::now();
        let compiled = comp
            .compile_plan(plan, &shapes)
            .ok()
            .and_then(|c| PlanCode::from_compiled(plan, c));
        let elapsed_ns = t0.elapsed().as_nanos() as u64;
        let Some(kernel) = compiled else {
            self.compile_rejections.fetch_add(1, Ordering::Relaxed);
            return;
        };
        self.compiles.fetch_add(1, Ordering::Relaxed);
        // vertexia: the plan's compile time is split equally over its entries, so a class's
        // average is off when its stages differ in size. Upgrade path: time each function inside
        // the compiler and report it per entry.
        let share = elapsed_ns / kernel.entries.len().max(1) as u64;
        for e in kernel.entries.iter() {
            self.compile_ns_sum[e.class.index()].fetch_add(share, Ordering::Relaxed);
            self.compile_ns_cnt[e.class.index()].fetch_add(1, Ordering::Relaxed);
        }

        if self.config.dir.is_some() {
            let mut batch = vec![(record, kernel)];
            // Batch any already-queued PersistAndLoad jobs into one segment fsync.
            while batch.len() < 16 {
                let Some(next) = self.dequeue_job() else {
                    break;
                };
                if let CacheJob::PersistAndLoad {
                    record: r,
                    kernel: k,
                } = next
                {
                    batch.push((r, k));
                } else {
                    self.push_job(next);
                    break;
                }
            }
            self.handle_persist_and_load(batch);
        } else {
            if self.load_mode != LoadMode::Copied || self.refusing() {
                record.release_compile_claim();
                return;
            }
            let page = sagax_jit::loader::os_page_size() as usize;
            let aligned = ((kernel.code.len() + page - 1) & !(page - 1)).max(page);
            if self.ledger.try_reserve(aligned).is_err() {
                record.release_compile_claim();
                return;
            }
            if let Ok(map) = ExecutableMapping::from_copied_bytes_with_lock(
                &kernel.code,
                self.config.lock_memory,
            ) {
                let mapping = Arc::new(SegmentMapping::new_with_copied(
                    map,
                    0,
                    aligned,
                    Arc::clone(&self.ledger),
                    Arc::clone(&self.release_queue),
                ));
                let loaded =
                    LoadedKernel::new(mapping, kernel.code.len(), kernel.tag, kernel.entries);
                // Wait-free Dekker fence-pair with `close()`: publish first, issue a SeqCst
                // fence, then recheck `closed` (`Acquire`). If `close()` won the race, detach and
                // immediately flush/drain our mapping without touching `store_state` or spinning.
                if record.publish_kernel(loaded).is_err() {
                    self.note_native_refusal();
                    return;
                }
                fence(Ordering::SeqCst);
                if self.closed.load(Ordering::Acquire) {
                    record.native_slot.store_none();
                    kovan::flush_pending();
                    self.drain_releases();
                    return;
                }
                self.emit_dissemination(&record, PlanEventKind::Compiled, elapsed_ns);
            } else {
                self.ledger.release(aligned);
                record.release_compile_claim();
            }
        }
    }

    pub(super) fn handle_persist_and_load(&self, mut batch: Vec<(Arc<PlanRecord>, PlanCode)>) {
        if batch.is_empty() {
            return;
        }
        if self.refusing() {
            for (record, _) in batch.drain(..) {
                record.release_compile_claim();
            }
            return;
        }
        let mut guard = match self.try_acquire_store() {
            StoreAcquire::Acquired(g) => g,
            StoreAcquire::Busy => {
                for (record, kernel) in batch.drain(..) {
                    self.push_job(CacheJob::PersistAndLoad { record, kernel });
                }
                return;
            }
            StoreAcquire::Closed => {
                for (record, _) in batch.drain(..) {
                    record.release_compile_claim();
                }
                return;
            }
        };
        if self.refusing() {
            for (record, _) in batch.drain(..) {
                record.release_compile_claim();
            }
            return;
        }
        let (res, evicted_now, carried_now) = match guard.get_mut().as_mut() {
            Some(st) => {
                let live_fn = |k: &[u8]| self.index.contains_key(k);
                let r = st.write_batch(&batch, &self.ledger, &live_fn);
                (Some(r), st.evicted_segments(), st.carried_over_records())
            }
            None => (None, 0, 0),
        };
        self.evicted_segments_snap
            .store(evicted_now, Ordering::Relaxed);
        self.carried_over_snap.store(carried_now, Ordering::Relaxed);
        let published = match res {
            Some(Ok(loaded_list)) => {
                let mut records = Vec::with_capacity(loaded_list.len());
                for (r, lk) in loaded_list {
                    if r.publish_kernel(lk).is_err() {
                        self.note_native_refusal();
                        continue;
                    }
                    fence(Ordering::SeqCst);
                    if self.closed.load(Ordering::Acquire) {
                        r.native_slot.store_none();
                    } else {
                        records.push(r);
                    }
                }
                if self.closed.load(Ordering::Acquire) {
                    kovan::flush_pending();
                    self.drain_releases();
                }
                records
            }
            Some(Err(_)) | None => {
                self.write_failures.fetch_add(1, Ordering::Relaxed);
                Vec::new()
            }
        };
        drop(guard);
        for r in published {
            self.emit_dissemination(&r, PlanEventKind::Compiled, 0);
        }
    }
}
