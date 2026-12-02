//! `.sgax` segment storage engine: pre-allocated segment creation, batch writes,
//! crash-safe backward recovery, and bounded eviction.

use core::sync::atomic::{AtomicU64, Ordering};
use std::fs::File;
use std::path::PathBuf;
use std::sync::Arc;

use kovan_queue::array_queue::ArrayQueue;
use sagax_core::{Ledger, Result, SGAX_FORMAT_VERSION, SagaxError};
use sagax_jit::loader::os_page_size;
use sagax_jit::{CompiledKernel, ExecutableMapping, LoadMode};

use crate::config::CacheConfig;
use crate::record::{DiskCodeLoc, LoadedKernel, MappingRelease, PlanRecord, SegmentMapping};
use crate::sgax_file::{
    DirLock, FileOps, RECORD_TRAILER_BYTES, SegmentHeader, SegmentRecord, compute_digest,
    parse_segment_filename, segment_filename,
};

/// Active writable `.sgax` segment tracking forward code cursor and backward record cursor.
#[derive(Debug)]
struct ActiveSegment {
    id: u64,
    path: PathBuf,
    code_cursor: u64,
    record_cursor: u64,
    mappings: Vec<Arc<SegmentMapping>>,
    records_written: Vec<Arc<PlanRecord>>,
}

/// Sealed read-only `.sgax` segment awaiting eviction when disk cap is reached.
#[derive(Debug)]
struct SealedSegment {
    id: u64,
    path: PathBuf,
    size: u64,
    mappings: Vec<Arc<SegmentMapping>>,
    records: Vec<Arc<PlanRecord>>,
}

/// Recovered record read from disk during startup scan.
#[derive(Debug)]
pub struct RecoveredRecord {
    /// Segment record payload.
    pub record: SegmentRecord,
    /// Optional disk native code location (not yet verified/mapped unless `warm_on_open`).
    pub disk_loc: Option<DiskCodeLoc>,
}

/// Disk segment manager owned exclusively by background jobs.
pub struct SegmentStore {
    dir: PathBuf,
    _lock: DirLock,
    config: CacheConfig,
    file_ops: Arc<dyn FileOps>,
    load_mode: LoadMode,
    release_queue: Arc<ArrayQueue<MappingRelease>>,
    allocated_bytes: Arc<AtomicU64>,
    active: Option<ActiveSegment>,
    sealed: Vec<SealedSegment>,
    next_seg_id: u64,
    stray_files: u64,
    page_size: u64,
}

impl SegmentStore {
    /// Open and lock `config.dir`, probe existing `.sgax` segments, and return recovered records
    /// ordered newest-first.
    pub fn open(
        config: CacheConfig,
        file_ops: Arc<dyn FileOps>,
        load_mode: LoadMode,
        release_queue: Arc<ArrayQueue<MappingRelease>>,
        allocated_bytes: Arc<AtomicU64>,
    ) -> Result<(Self, Vec<RecoveredRecord>)> {
        let dir = config
            .dir
            .clone()
            .ok_or_else(|| SagaxError::InvalidCacheConfig("missing directory".to_owned()))?;
        let lock = DirLock::acquire(&dir)?;
        let page_size = u64::from(os_page_size()).max(4096);

        let mut seg_files: Vec<(u64, PathBuf)> = Vec::new();
        let mut stray_files = 0u64;

        for entry in std::fs::read_dir(&dir).map_err(|e| SagaxError::CacheIo(e.to_string()))? {
            let entry = entry.map_err(|e| SagaxError::CacheIo(e.to_string()))?;
            let path = entry.path();
            let Some(fname) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if fname == ".sgax.lock" || fname == ".sgax_probe.tmp" {
                continue;
            }
            if let Some(seg_id) = parse_segment_filename(fname) {
                seg_files.push((seg_id, path));
            } else {
                stray_files += 1;
            }
        }

        // Scan newest segments first so newest records enter the index first.
        seg_files.sort_by(|a, b| b.0.cmp(&a.0));
        let max_id = seg_files.first().map_or(0, |(id, _)| *id);

        let mut recovered = Vec::new();
        let mut sealed = Vec::new();
        let mut total_disk = 0u64;

        for (seg_id, path) in seg_files {
            let Ok(len) = file_ops.file_len(&path) else {
                continue;
            };
            if len < page_size {
                let _ = file_ops.remove_file(&path);
                continue;
            }
            let Ok(hdr_bytes) = file_ops.read_at(&path, 0, 64) else {
                let _ = file_ops.remove_file(&path);
                continue;
            };
            let Ok(hdr) = SegmentHeader::decode(&hdr_bytes, config.integrity_key.as_ref()) else {
                let _ = file_ops.remove_file(&path);
                continue;
            };
            if hdr.segment_id != seg_id || hdr.segment_size != len {
                let _ = file_ops.remove_file(&path);
                continue;
            }
            total_disk += len;

            // Walk records backward from `len` until first corrupt/zeroed/invalid record.
            let mut cursor = len;
            while cursor > page_size + RECORD_TRAILER_BYTES as u64 {
                let trailer_off = cursor - RECORD_TRAILER_BYTES as u64;
                let Ok(trailer) = file_ops.read_at(&path, trailer_off, RECORD_TRAILER_BYTES) else {
                    break;
                };
                let body_len =
                    u32::from_le_bytes([trailer[0], trailer[1], trailer[2], trailer[3]]) as u64;
                if body_len == 0 || body_len > cursor - page_size {
                    break;
                }
                let rec_start = trailer_off - body_len;
                let total_rec_len = (body_len + RECORD_TRAILER_BYTES as u64) as usize;
                let Ok(rec_slice) = file_ops.read_at(&path, rec_start, total_rec_len) else {
                    break;
                };
                match SegmentRecord::decode_at(
                    &rec_slice,
                    seg_id,
                    rec_start,
                    config.integrity_key.as_ref(),
                    config.plan_encryption_key.as_ref(),
                ) {
                    Ok(rec) => {
                        let disk_loc = rec.native.as_ref().map(|n| DiskCodeLoc {
                            segment_id: seg_id,
                            code_offset: n.code_offset,
                            code_len: n.code_len as usize,
                            code_digest: n.code_digest,
                            code_tag: n.tag.clone(),
                            kernel_class: n.class,
                            verified: false,
                        });
                        recovered.push(RecoveredRecord {
                            record: rec,
                            disk_loc,
                        });
                        cursor = rec_start;
                    }
                    Err(_) => break,
                }
            }

            sealed.push(SealedSegment {
                id: seg_id,
                path,
                size: len,
                mappings: Vec::new(),
                records: Vec::new(),
            });
        }

        // Order `sealed` oldest-first for FIFO eviction.
        sealed.reverse();
        allocated_bytes.store(total_disk, Ordering::Release);

        Ok((
            Self {
                dir,
                _lock: lock,
                config,
                file_ops,
                load_mode,
                release_queue,
                allocated_bytes,
                active: None,
                sealed,
                next_seg_id: max_id + 1,
                stray_files,
                page_size,
            },
            recovered,
        ))
    }

    /// Number of unrecognized non-`.sgax` files found in the cache directory at startup.
    pub fn stray_files(&self) -> u64 {
        self.stray_files
    }

    /// Load and verify a kernel from `loc` on disk, mapping or copying it into executable memory.
    pub fn load_from_disk(
        &mut self,
        loc: &DiskCodeLoc,
        ledger: &dyn Ledger,
    ) -> Result<LoadedKernel> {
        let path = self.dir.join(segment_filename(loc.segment_id));
        self.file_ops.sync_file(&path)?;
        let code_bytes = self
            .file_ops
            .read_at(&path, loc.code_offset, loc.code_len)?;
        let actual_digest = compute_digest(self.config.integrity_key.as_ref(), &code_bytes);
        if actual_digest != loc.code_digest {
            return Err(SagaxError::CacheCorrupt(
                "persisted native code digest mismatch".to_owned(),
            ));
        }

        let (mapping, entry_offset) = match self.load_mode {
            LoadMode::FromFile => {
                let ro = File::open(&path).map_err(|e| SagaxError::CacheIo(e.to_string()))?;
                let map = ExecutableMapping::from_readonly_file(
                    &ro,
                    loc.code_offset,
                    loc.code_len,
                )?;
                let (ptr, mlen) = map.into_raw();
                (
                    Arc::new(SegmentMapping::new(
                        ptr,
                        mlen,
                        loc.segment_id,
                        Arc::clone(&self.release_queue),
                    )),
                    0,
                )
            }
            LoadMode::Copied => {
                ledger.try_reserve(align_up_u64(loc.code_len as u64, self.page_size) as usize)?;
                let map = ExecutableMapping::from_copied_bytes(&code_bytes)?;
                let (ptr, mlen) = map.into_raw();
                (
                    Arc::new(SegmentMapping::new(
                        ptr,
                        mlen,
                        0,
                        Arc::clone(&self.release_queue),
                    )),
                    0,
                )
            }
            LoadMode::InterpreterOnly => {
                return Err(SagaxError::Unsupported(
                    "executable loading disabled".to_owned(),
                ));
            }
        };

        if let Some(seg) = self.sealed.iter_mut().find(|s| s.id == loc.segment_id) {
            seg.mappings.push(Arc::clone(&mapping));
        } else if let Some(act) = &mut self.active {
            if act.id == loc.segment_id {
                act.mappings.push(Arc::clone(&mapping));
            }
        }

        Ok(LoadedKernel {
            mapping,
            entry_offset,
            code_len: loc.code_len,
            tag: loc.code_tag.clone(),
            class: loc.kernel_class,
        })
    }

    /// Persist a batch of newly compiled kernels + their records into the active `.sgax` segment,
    /// syncing, mapping executable pages, and returning loaded kernels.
    pub fn write_batch(
        &mut self,
        batch: &[(Arc<PlanRecord>, CompiledKernel)],
        ledger: &dyn Ledger,
    ) -> Result<Vec<(Arc<PlanRecord>, LoadedKernel)>> {
        if batch.is_empty() {
            return Ok(Vec::new());
        }
        let mut results = Vec::with_capacity(batch.len());
        for (rec, kernel) in batch {
            let loaded = self.write_single(rec, kernel, ledger)?;
            results.push((Arc::clone(rec), loaded));
        }
        Ok(results)
    }

    fn write_single(
        &mut self,
        rec: &Arc<PlanRecord>,
        kernel: &CompiledKernel,
        ledger: &dyn Ledger,
    ) -> Result<LoadedKernel> {
        let mut bc_bytes = Vec::new();
        rec.program.encode(&mut bc_bytes)?;
        let code_aligned = align_up_u64(kernel.code.len() as u64, self.page_size);
        let code_digest = compute_digest(self.config.integrity_key.as_ref(), &kernel.code);

        // Estimate record size conservatively before fixing exact `record_offset`.
        let dummy_rec = SegmentRecord {
            segment_id: 0,
            record_offset: 0,
            plan_key: rec.key.clone(),
            plan_bytes: rec.plan_bytes.to_vec(),
            bytecode_bytes: bc_bytes.clone(),
            native: Some(crate::sgax_file::SegmentNativeRef {
                tag: kernel.tag.clone(),
                class: kernel.class,
                code_offset: 0,
                code_len: kernel.code.len() as u32,
                code_digest,
            }),
        };
        let estimated_rec_len = dummy_rec
            .encode(
                self.config.integrity_key.as_ref(),
                self.config.plan_encryption_key.as_ref(),
            )?
            .len() as u64;

        self.ensure_space(code_aligned + estimated_rec_len)?;
        let act = self
            .active
            .as_mut()
            .ok_or_else(|| SagaxError::CacheIo("no active segment".to_owned()))?;

        let code_offset = act.code_cursor;
        let rec_offset = act.record_cursor - estimated_rec_len;
        let seg_id = act.id;
        let path = act.path.clone();

        // Pad code to full pages so adjacent pages are never partially overwritten.
        let mut padded_code = vec![0u8; code_aligned as usize];
        padded_code[..kernel.code.len()].copy_from_slice(&kernel.code);

        let real_rec = SegmentRecord {
            segment_id: seg_id,
            record_offset: rec_offset,
            plan_key: rec.key.clone(),
            plan_bytes: rec.plan_bytes.to_vec(),
            bytecode_bytes: bc_bytes,
            native: Some(crate::sgax_file::SegmentNativeRef {
                tag: kernel.tag.clone(),
                class: kernel.class,
                code_offset,
                code_len: kernel.code.len() as u32,
                code_digest,
            }),
        };
        let rec_bytes = real_rec.encode(
            self.config.integrity_key.as_ref(),
            self.config.plan_encryption_key.as_ref(),
        )?;

        self.file_ops.write_at(&path, code_offset, &padded_code)?;
        self.file_ops.write_at(&path, rec_offset, &rec_bytes)?;
        self.file_ops.sync_file(&path)?;

        act.code_cursor += code_aligned;
        act.record_cursor = rec_offset;
        act.records_written.push(Arc::clone(rec));

        let loc = DiskCodeLoc {
            segment_id: seg_id,
            code_offset,
            code_len: kernel.code.len(),
            code_digest,
            code_tag: kernel.tag.clone(),
            kernel_class: kernel.class,
            verified: true,
        };
        rec.disk_loc.store_some(loc);

        let mapping = match self.load_mode {
            LoadMode::FromFile => {
                let ro = File::open(&path).map_err(|e| SagaxError::CacheIo(e.to_string()))?;
                let map =
                    ExecutableMapping::from_readonly_file(&ro, code_offset, kernel.code.len())?;
                let (ptr, mlen) = map.into_raw();
                Arc::new(SegmentMapping::new(
                    ptr,
                    mlen,
                    seg_id,
                    Arc::clone(&self.release_queue),
                ))
            }
            LoadMode::Copied => {
                ledger.try_reserve(code_aligned as usize)?;
                let map = ExecutableMapping::from_copied_bytes(&kernel.code)?;
                let (ptr, mlen) = map.into_raw();
                Arc::new(SegmentMapping::new(
                    ptr,
                    mlen,
                    0,
                    Arc::clone(&self.release_queue),
                ))
            }
            LoadMode::InterpreterOnly => {
                return Err(SagaxError::Unsupported(
                    "native tier disabled".to_owned(),
                ));
            }
        };

        act.mappings.push(Arc::clone(&mapping));

        Ok(LoadedKernel {
            mapping,
            entry_offset: 0,
            code_len: kernel.code.len(),
            tag: kernel.tag.clone(),
            class: kernel.class,
        })
    }

    fn ensure_space(&mut self, needed: u64) -> Result<()> {
        let fits = self
            .active
            .as_ref()
            .is_some_and(|a| a.code_cursor + needed <= a.record_cursor);
        if fits {
            return Ok(());
        }
        if let Some(old_act) = self.active.take() {
            self.sealed.push(SealedSegment {
                id: old_act.id,
                path: old_act.path,
                size: self.config.segment_size as u64,
                mappings: old_act.mappings,
                records: old_act.records_written,
            });
        }

        let seg_size = self.config.segment_size as u64;
        while self.allocated_bytes.load(Ordering::Acquire) + seg_size > self.config.max_bytes {
            self.evict_oldest_segment()?;
        }

        let seg_id = self.next_seg_id;
        self.next_seg_id += 1;
        let path = self.dir.join(segment_filename(seg_id));
        self.file_ops.create_preallocated(&path, seg_size)?;
        let hdr = SegmentHeader {
            format_version: SGAX_FORMAT_VERSION,
            endianness: 0,
            segment_id: seg_id,
            page_size: self.page_size as u32,
            segment_size: seg_size,
        };
        let hdr_bytes = hdr.encode(self.config.integrity_key.as_ref());
        self.file_ops.write_at(&path, 0, &hdr_bytes)?;
        self.file_ops.sync_file(&path)?;
        self.allocated_bytes.fetch_add(seg_size, Ordering::AcqRel);

        self.active = Some(ActiveSegment {
            id: seg_id,
            path,
            code_cursor: self.page_size,
            record_cursor: seg_size,
            mappings: Vec::new(),
            records_written: Vec::new(),
        });
        Ok(())
    }

    /// Evict the oldest sealed segment: clear dropped records' native slots, mark unlinked disk
    /// bytes on live mappings, unlink the file, and reclaim bytes once mappings drain.
    fn evict_oldest_segment(&mut self) -> Result<()> {
        if self.sealed.is_empty() {
            return Err(SagaxError::CacheIo(
                "disk cap reached with no sealed segment to evict".to_owned(),
            ));
        }
        let oldest = self.sealed.remove(0);
        for rec in &oldest.records {
            // Clear native_slot if it still points into this retiring segment.
            let should_clear = rec
                .native_slot
                .load()
                .is_some_and(|k| oldest.mappings.iter().any(|m| Arc::ptr_eq(m, &k.mapping)));
            if should_clear {
                rec.native_slot.store_none();
                rec.disk_loc.store_none();
                rec.release_compile_claim();
            }
        }
        let _ = self.file_ops.remove_file(&oldest.path);
        if let Some(last_map) = oldest.mappings.last() {
            // Attach the segment's byte size to one mapping so when the last mapping drops and
            // is unmapped by a job, `allocated_bytes` drops atomically.
            last_map.mark_unlinked_disk_bytes(oldest.size);
        } else {
            self.allocated_bytes
                .fetch_sub(oldest.size, Ordering::AcqRel);
        }
        Ok(())
    }
}

fn align_up_u64(n: u64, align: u64) -> u64 {
    let a = align.max(1);
    (n + a - 1) & !(a - 1)
}
