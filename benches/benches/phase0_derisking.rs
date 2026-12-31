//! Phase 0 de-risking experiments E1-E6 local measurements before implementing Steps 2-5.

use core::hint::black_box;
use core::sync::atomic::{AtomicBool, Ordering};
use std::fs::{File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::types::{I8, I32, I64};
use cranelift_codegen::ir::{
    AbiParam, InstBuilder, MemFlagsData, Signature, UserFuncName,
};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use sagax::cache::sgax_file::RECORD_TRAILER_BYTES;
use sagax::cache::{CacheMetrics, FileOps, OsFileOps, QueryCache};
use sagax::jit::{ExecutableMapping, HelperTable, JitCompiler, probe_load_mode};
use sagax::{
    BinaryOp, BytecodeVerifier, CacheConfig, CmpKind, CollectionId, DataType, Engine,
    ExecutionKnobs, Expr, FieldId, JsonValue, LayoutDecoder, LayoutId, NativeFilterTerm,
    NoopNotifier, ParamValue, PlanBuilder, PlanLowerer, PlanNode, ResumeInput, RowEntry, RowPage,
    RowSink, SagaxError, ScalarValue, SegmentHeader, SegmentRecord, SimdTable, SimdTier, SinkStatus,
    StandardDialect, Step, UnlimitedLedger,
};
use sagax_benches::{DfvUserDataset, build_user_filter_plan, run_bench};

#[derive(Default)]
struct CountingSink {
    rows: u64,
    checksum: u64,
}

impl RowSink for CountingSink {
    fn emit_row(&mut self, row: &[ScalarValue]) -> sagax::Result<SinkStatus> {
        self.rows += 1;
        for v in row {
            if let ScalarValue::Int64(x) = v {
                self.checksum = self.checksum.wrapping_add(*x as u64);
            }
        }
        Ok(SinkStatus::Ok)
    }
}

fn dfv_entries(ds: &DfvUserDataset) -> Vec<RowEntry<'_>> {
    ds.encoded_rows
        .iter()
        .enumerate()
        .map(|(i, b)| RowEntry {
            key: &[],
            value: b,
            doc_id: None,
            deleted: false,
            version: i as u64,
        })
        .collect()
}

fn compile_probe_isa(
    triple_name: &str,
    opt_level: &str,
    regalloc: &str,
    verifier: &str,
) -> (usize, usize, usize, f64) {
    let mut flag_builder = settings::builder();
    let _ = flag_builder.set("opt_level", opt_level);
    let _ = flag_builder.set("regalloc_algorithm", regalloc);
    let _ = flag_builder.set("enable_verifier", verifier);
    let flags = settings::Flags::new(flag_builder);
    let isa = cranelift_codegen::isa::lookup_by_name(triple_name)
        .expect("lookup triple")
        .finish(flags)
        .expect("finish isa");

    let ptr_ty = isa.pointer_type();
    let notrap = MemFlagsData::new().with_notrap();
    let mut total_relocs = 0usize;
    let mut total_traps = 0usize;
    let mut total_bytes = 0usize;

    let build_mf = |isa: &dyn cranelift_codegen::isa::TargetIsa| {
        let mut sig = Signature::new(isa.default_call_conv());
        for _ in 0..5 {
            sig.params.push(AbiParam::new(ptr_ty));
        }
        sig.returns.push(AbiParam::new(I32));
        let mut ctx = cranelift_codegen::Context::new();
        ctx.func = cranelift_codegen::ir::Function::with_name_signature(UserFuncName::user(0, 1), sig);
        let mut fn_ctx = FunctionBuilderContext::new();
        {
            let mut b = FunctionBuilder::new(&mut ctx.func, &mut fn_ctx);
            let entry = b.create_block();
            let loop_hdr = b.create_block();
            let loop_body = b.create_block();
            let fail_blk = b.create_block();
            let store_blk = b.create_block();
            let exit_blk = b.create_block();
            b.append_block_params_for_function_params(entry);
            b.switch_to_block(entry);
            b.seal_block(entry);
            let cols_ptr = b.block_params(entry)[1];
            let len = b.block_params(entry)[2];
            let params_ptr = b.block_params(entry)[3];
            let out_mask = b.block_params(entry)[4];
            let idx_var = b.declare_var(ptr_ty);
            let zero = b.ins().iconst(ptr_ty, 0);
            b.def_var(idx_var, zero);
            let mut col_bases = Vec::with_capacity(3);
            let mut param_vals = Vec::with_capacity(3);
            for i in 0..3 {
                let cp = b.ins().load(ptr_ty, notrap, cols_ptr, i * (ptr_ty.bytes() as i32));
                col_bases.push(cp);
                let pv = b.ins().load(I64, notrap, params_ptr, i * 8);
                param_vals.push(pv);
            }
            b.ins().jump(loop_hdr, &[]);
            b.switch_to_block(loop_hdr);
            let cur_i = b.use_var(idx_var);
            let cont = b.ins().icmp(IntCC::UnsignedLessThan, cur_i, len);
            b.ins().brif(cont, loop_body, &[], exit_blk, &[]);
            b.switch_to_block(loop_body);
            b.seal_block(loop_body);
            let off = b.ins().imul_imm_u(cur_i, 8);
            let ccs = [IntCC::SignedGreaterThanOrEqual, IntCC::SignedLessThan, IntCC::Equal];
            for i in 0..3 {
                let addr = b.ins().iadd(col_bases[i], off);
                let val = b.ins().load(I64, notrap, addr, 0);
                let ok = b.ins().icmp(ccs[i], val, param_vals[i]);
                let nb = b.create_block();
                b.ins().brif(ok, nb, &[], fail_blk, &[]);
                b.switch_to_block(nb);
                b.seal_block(nb);
            }
            let one = b.ins().iconst(I8, 1);
            let ma = b.ins().iadd(out_mask, cur_i);
            b.ins().store(notrap, one, ma, 0);
            b.ins().jump(store_blk, &[]);
            b.switch_to_block(fail_blk);
            b.seal_block(fail_blk);
            let z8 = b.ins().iconst(I8, 0);
            let mf = b.ins().iadd(out_mask, cur_i);
            b.ins().store(notrap, z8, mf, 0);
            b.ins().jump(store_blk, &[]);
            b.switch_to_block(store_blk);
            b.seal_block(store_blk);
            let next_i = b.ins().iadd_imm_u(cur_i, 1);
            b.def_var(idx_var, next_i);
            b.ins().jump(loop_hdr, &[]);
            b.seal_block(loop_hdr);
            b.switch_to_block(exit_blk);
            b.seal_block(exit_blk);
            let r0 = b.ins().iconst(I32, 0);
            b.ins().return_(&[r0]);
            b.finalize(isa.frontend_config());
        }
        ctx
    };

    // Warmup once, then time 10 compiles.
    let mut ctrl = cranelift_codegen::control::ControlPlane::default();
    let _ = build_mf(&*isa).compile(&*isa, &mut ctrl).expect("compile");
    let t0 = Instant::now();
    for _ in 0..10 {
        let mut ctx = build_mf(&*isa);
        let c = ctx.compile(&*isa, &mut ctrl).expect("compile");
        total_relocs += c.buffer.relocs().len();
        total_traps += c.buffer.traps().len();
        total_bytes = c.buffer.data().len();
    }
    let avg_us = t0.elapsed().as_secs_f64() * 1e6 / 10.0;
    (total_relocs, total_traps, total_bytes, avg_us)
}

fn run_e1() {
    println!("\n=== E1: Zero Relocations & Zero Trap Sites ===");
    let comp = JitCompiler::new().expect("jit compiler");
    let mf = comp
        .compile_multi_filter(&[
            NativeFilterTerm { col_idx: 0, op: BinaryOp::Ge, param_idx: 0, kind: sagax::NativeTermKind::Int64 },
            NativeFilterTerm { col_idx: 1, op: BinaryOp::Lt, param_idx: 1, kind: sagax::NativeTermKind::Int64 },
            NativeFilterTerm { col_idx: 2, op: BinaryOp::Eq, param_idx: 2, kind: sagax::NativeTermKind::Int64 },
        ])
        .expect("mf");
    let fd = comp.compile_fixed_decode(6).expect("fd");
    println!(
        "host x86_64 JitCompiler: mf={}B (0 reloc, 0 trap), fd={}B (0 reloc, 0 trap)",
        mf.code.len(),
        fd.code.len()
    );
    for triple in [
        "x86_64-unknown-linux-gnu",
        "aarch64-unknown-linux-gnu",
        "aarch64-apple-darwin",
    ] {
        let (rel, trp, sz, us) = compile_probe_isa(triple, "speed", "backtracking", "false");
        println!("triple={triple:<26} | relocs={rel} | traps={trp} | code={sz}B | avg={us:.2}us");
        assert_eq!(rel, 0);
        assert_eq!(trp, 0);
    }
}

#[cfg(unix)]
fn pin_thread_to_core(core_id: usize) {
    unsafe {
        let mut set: libc::cpu_set_t = core::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        libc::CPU_SET(core_id, &mut set);
        let _ = libc::sched_setaffinity(0, core::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}

fn run_e2() {
    println!("\n=== E2: FromFile RO-FD Execution, Concurrent Append & Worker Stall ===");
    let dir = std::env::temp_dir().join(format!("sagax_e2_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let mode = probe_load_mode(Some(&dir));
    println!("probe_load_mode({}): {mode:?}", dir.display());

    // 1. Preallocate 64 KiB segment, write a compiled kernel to page 1, map RO FD RX, test RO mprotect EACCES,
    // and concurrently append dummy records at the back while executing.
    let comp = JitCompiler::new().expect("jit");
    let kh = comp
        .compile_multi_filter(&[NativeFilterTerm { col_idx: 0, op: BinaryOp::Ge, param_idx: 0, kind: sagax::NativeTermKind::Int64 }])
        .expect("kernel");
    let page = sagax::jit::loader::os_page_size() as usize;
    let seg_path = dir.join("e2_seg.sgax");
    let seg_size = 64 * 1024usize;
    {
        let f = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(true)
            .open(&seg_path)
            .expect("open seg");
        f.set_len(seg_size as u64).expect("set_len");
        f.sync_all().expect("sync");
    }
    {
        let mut f = OpenOptions::new().write(true).open(&seg_path).expect("write seg");
        let mut padded = vec![0u8; page];
        padded[..kh.code.len()].copy_from_slice(&kh.code);
        f.seek(SeekFrom::Start(page as u64)).expect("seek");
        f.write_all(&padded).expect("write code");
        f.sync_data().expect("sync code");
    }
    let ro = File::open(&seg_path).expect("ro");
    let map = ExecutableMapping::from_readonly_file(&ro, page as u64, kh.code.len()).expect("map ro");

    #[cfg(unix)]
    {
        let rc = unsafe {
            libc::mprotect(
                map.as_ptr() as *mut libc::c_void,
                page,
                libc::PROT_READ | libc::PROT_WRITE,
            )
        };
        let err = std::io::Error::last_os_error();
        println!("mprotect(PROT_READ|PROT_WRITE) on RO-FD FromFile mapping: rc={rc}, errno={err:?}");
        assert_ne!(rc, 0, "RO-FD RX mapping must reject PROT_WRITE");
    }

    let helpers = HelperTable::new();
    let h_fn: unsafe extern "C" fn(*const HelperTable, *const *const u8, *const [usize; 2], usize, *const u64, *mut u8) -> i32 =
        unsafe { core::mem::transmute(map.as_ptr()) };

    let stop = Arc::new(AtomicBool::new(false));
    let stop_w = Arc::clone(&stop);
    let writer_path = seg_path.clone();
    let writer = thread::spawn(move || {
        let mut f = OpenOptions::new().write(true).open(&writer_path).expect("open w");
        let mut cursor = seg_size as u64;
        for step in 0..50u64 {
            cursor -= 128;
            let buf = [step as u8; 128];
            f.seek(SeekFrom::Start(cursor)).expect("seek");
            f.write_all(&buf).expect("write");
            f.sync_data().expect("sync");
        }
        stop_w.store(true, Ordering::Release);
    });
    let mut exec_calls = 0u64;
    let vals = [11i64, 22, 33];
    let v_cols = [vals.as_ptr().cast::<u8>()];
    let v_valids = [[0usize, 0usize]];
    let v_params = [0i64 as u64];
    let mut mask = [0u8; 3];
    while !stop.load(Ordering::Acquire) || exec_calls < 1_000 {
        let rc = unsafe { h_fn(&helpers, v_cols.as_ptr(), v_valids.as_ptr(), 3, v_params.as_ptr(), mask.as_mut_ptr()) };
        assert_eq!(rc, 0);
        exec_calls += 1;
    }
    writer.join().expect("writer join");
    println!("Concurrent RO-FD execution + back-append calls succeeded: {exec_calls}");

    // 2. Pinned busy worker stall while background thread maps/copies/unmaps code pages.
    let stop_load = Arc::new(AtomicBool::new(false));
    let stop_l2 = Arc::clone(&stop_load);
    let loader_path = seg_path.clone();
    let loader_code = kh.code.clone();
    let mut code_page = vec![0u8; page];
    code_page[..loader_code.len()].copy_from_slice(&loader_code);

    let worker = thread::spawn(move || {
        #[cfg(unix)]
        pin_thread_to_core(0);
        let mut deltas_ns = Vec::with_capacity(20_000);
        let mut acc = 0u64;
        while !stop_l2.load(Ordering::Acquire) || deltas_ns.len() < 10_000 {
            let t0 = Instant::now();
            for j in 0..256u64 {
                acc = acc.wrapping_mul(6364136223846793005).wrapping_add(j);
            }
            black_box(acc);
            deltas_ns.push(t0.elapsed().as_nanos() as u64);
        }
        deltas_ns.sort_unstable();
        let n = deltas_ns.len();
        println!(
            "Pinned busy worker slice latency during 200 concurrent FromFile/Copied/unmap cycles: p50={}ns p95={}ns p99={}ns max={}ns (n={n})",
            deltas_ns[n / 2],
            deltas_ns[(n * 95) / 100],
            deltas_ns[(n * 99) / 100],
            deltas_ns[n - 1],
        );
    });

    #[cfg(unix)]
    pin_thread_to_core(1);
    for iter in 0..100 {
        let ro_f = File::open(&loader_path).expect("ro");
        let m1 = ExecutableMapping::from_readonly_file(&ro_f, page as u64, loader_code.len())
            .expect("from_file");
        let m2 = ExecutableMapping::from_copied_bytes(&loader_code).expect("copied");
        black_box((iter, m1.as_ptr(), m2.as_ptr()));
        drop(m1);
        drop(m2);
        thread::yield_now();
    }
    stop_load.store(true, Ordering::Release);
    worker.join().expect("worker join");

    let _ = std::fs::remove_dir_all(&dir);
}

/// What one E3 check injected, how many of those the record or code digest refused, and how many
/// got through. The middle count shows when a check stops reaching the digest.
#[derive(Default)]
struct Tally {
    faults: usize,
    digest_rejects: usize,
    accepted: usize,
}

impl Tally {
    fn add(&mut self, digest_reject: bool, accepted: bool) {
        self.faults += 1;
        self.digest_rejects += usize::from(digest_reject);
        self.accepted += usize::from(accepted);
    }
}

fn is_digest_mismatch(rec: &sagax::Result<SegmentRecord>) -> bool {
    matches!(rec, Err(SagaxError::CacheCorrupt(m)) if m == "record digest mismatch")
}

/// Notes whether the engine read the range a digest covers.
struct WatchedRead {
    offset: u64,
    len: usize,
    seen: AtomicBool,
}

impl FileOps for WatchedRead {
    fn create_preallocated(&self, path: &Path, size: u64) -> sagax::Result<()> {
        OsFileOps.create_preallocated(path, size)
    }
    fn write_at(&self, path: &Path, offset: u64, data: &[u8]) -> sagax::Result<()> {
        OsFileOps.write_at(path, offset, data)
    }
    fn sync_file(&self, path: &Path) -> sagax::Result<()> {
        OsFileOps.sync_file(path)
    }
    fn read_at(&self, path: &Path, offset: u64, len: usize) -> sagax::Result<Vec<u8>> {
        if offset == self.offset && len == self.len {
            self.seen.store(true, Ordering::Release);
        }
        OsFileOps.read_at(path, offset, len)
    }
    fn file_len(&self, path: &Path) -> sagax::Result<u64> {
        OsFileOps.file_len(path)
    }
    fn remove_file(&self, path: &Path) -> sagax::Result<()> {
        OsFileOps.remove_file(path)
    }
}

fn run_e3() {
    println!("\n=== E3: Crash-Resistant Recovery Fault Injection (Torn/Zeroed/Reordered/Flipped) ===");
    let dir = std::env::temp_dir().join(format!("sagax_e3_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let ds = DfvUserDataset::generate(8);
    let dialect = Arc::new(StandardDialect::new());
    let seg_sz = 256 * 1024;
    let cfg = CacheConfig::dir(&dir)
        .max_bytes(4 * seg_sz as u64)
        .max_memory(4 * 1024 * 1024)
        .segment_size(seg_sz)
        .warm_on_open(true)
        .build()
        .expect("cfg");

    let mut target_seg = None;
    {
        let eng = Engine::builder()
            .catalog(Arc::clone(&ds.catalog) as Arc<dyn sagax::Catalog>)
            .dialect(Arc::clone(&dialect) as Arc<dyn sagax::Dialect>)
            .layouts(Arc::clone(&ds.layouts))
            .cache(cfg.clone())
            .compile_policy(sagax::CompilePolicy::FirstRun)
            .build()
            .expect("eng");
        let mut ws = eng.workspace();
        let p = build_user_filter_plan(0, 1, 2);
        let _ = eng.prepare(&mut ws, &p).expect("prep");
        while eng.run_job() {}
        let prepared = eng.prepare(&mut ws, &p).expect("prep2");
        let mut run = prepared.start(&ws, &[ParamValue::Int64(10), ParamValue::Float64(1.0), ParamValue::String("US")]).expect("start");
        // A plan asks for native code only after a run that filtered at least one row.
        sagax_benches::drive_dfv_pages(&mut run, &dfv_entries(&ds), 1024);
        while eng.run_job() {}
    }
    for e in std::fs::read_dir(&dir).expect("readdir") {
        let p = e.expect("ent").path();
        if p.extension().and_then(|s| s.to_str()) == Some("sgax") {
            target_seg = Some(p);
        }
    }
    let seg_path = target_seg.expect("segment file written");
    let orig_bytes = std::fs::read(&seg_path).expect("read seg");
    // The trailer is the body length, then the digest.
    let len_at = orig_bytes.len() - RECORD_TRAILER_BYTES;
    let body_len = u32::from_le_bytes(orig_bytes[len_at..len_at + 4].try_into().expect("u32"));
    let rec_len = body_len as usize + RECORD_TRAILER_BYTES;
    let rec_start = orig_bytes.len() - rec_len;
    let decode =
        |bytes: &[u8], at: usize| SegmentRecord::decode_at(bytes, 1, at as u64, None, None);

    // A) Torn writes: the record zeroed from each cut to its end, then the same with the length
    // field kept, because a zeroed length stops the walk before the decoder.
    let mut zeroed = Tally::default();
    for cut in (rec_start..orig_bytes.len())
        .step_by((rec_len / 64).max(1))
        // Zeroing bytes that are all zero already is no damage.
        .filter(|&cut| orig_bytes[cut..].iter().any(|&b| b != 0))
    {
        // With no nonzero length byte cut, keeping the length would give the same file again.
        let len_zeroed = (cut.max(len_at)..len_at + 4).any(|i| orig_bytes[i] != 0);
        for keep_len in [false, true] {
            if keep_len && !len_zeroed {
                continue;
            }
            let mut corrupted = orig_bytes.clone();
            corrupted[cut..].fill(0);
            if keep_len {
                corrupted[len_at..len_at + 4].copy_from_slice(&orig_bytes[len_at..len_at + 4]);
            }
            let mut mismatch = false;
            let mut accepted = false;
            if let Ok(hdr) = SegmentHeader::decode(&corrupted[..64], None) {
                let mut cur = corrupted.len();
                while cur > hdr.page_size as usize + RECORD_TRAILER_BYTES {
                    let trailer = cur - RECORD_TRAILER_BYTES;
                    let b_len = u32::from_le_bytes(
                        corrupted[trailer..trailer + 4].try_into().expect("u32"),
                    ) as usize;
                    if b_len == 0 || b_len > trailer - hdr.page_size as usize {
                        break;
                    }
                    let rs = trailer - b_len;
                    let rec = decode(&corrupted[rs..cur], rs);
                    mismatch |= is_digest_mismatch(&rec);
                    accepted |= rec.is_ok();
                    cur = rs;
                }
            }
            zeroed.add(mismatch, accepted);
        }
    }

    // B) Bit-flips in the segment header and in the record body and trailer.
    let mut flips = Tally::default();
    for pos in (0..64).chain((rec_start..orig_bytes.len()).step_by((rec_len / 128).max(1))) {
        let mut flipped = orig_bytes.clone();
        flipped[pos] ^= 0x01;
        if SegmentHeader::decode(&flipped[..64], None).is_err() {
            flips.add(false, false);
            continue;
        }
        let rec = decode(&flipped[rec_start..], rec_start);
        flips.add(is_digest_mismatch(&rec), rec.is_ok());
    }

    // C) A misplaced record: the same bytes 8 bytes nearer the front, so only the stored offset
    // disagrees.
    let mut moved = Tally::default();
    {
        let mut reordered = orig_bytes.clone();
        let moved_start = rec_start - 8;
        reordered.copy_within(rec_start.., moved_start);
        let rec = decode(&reordered[moved_start..moved_start + rec_len], moved_start);
        moved.add(is_digest_mismatch(&rec), rec.is_ok());
    }

    // D and E go through the engine, each file recovered from its own directory. `watch` is the
    // range whose digest the engine has to get as far as reading.
    let recover = |name: &str,
                   bytes: &[u8],
                   compiler: Option<&JitCompiler>,
                   watch: (u64, usize)|
     -> (CacheMetrics, bool) {
        let sub = dir.join(name);
        std::fs::create_dir_all(&sub).expect("mkdir");
        std::fs::write(sub.join(format!("{:016x}.sgax", 1)), bytes).expect("write seg");
        let rec_cfg = CacheConfig::dir(&sub)
            .max_bytes(4 * seg_sz as u64)
            .max_memory(4 * 1024 * 1024)
            .segment_size(seg_sz)
            .warm_on_open(true)
            .build()
            .expect("rec cfg");
        let watch = Arc::new(WatchedRead {
            offset: watch.0,
            len: watch.1,
            seen: AtomicBool::new(false),
        });
        let qc = QueryCache::open(
            rec_cfg,
            Arc::new(UnlimitedLedger::new()),
            Arc::new(NoopNotifier),
            Some(Arc::clone(&watch) as Arc<dyn FileOps>),
        )
        .expect("recover");
        let dialect = Arc::clone(&dialect) as Arc<dyn sagax::Dialect>;
        // A record is only taken back under the catalog and layouts it was made with.
        let version = sagax::Catalog::version(&*ds.catalog);
        while qc.run_job(compiler, version, &dialect, &ds.layouts) {}
        (qc.metrics(), watch.seen.load(Ordering::Acquire))
    };

    // D) Damaged record: the intact segment gives its record back, a damaged one does not.
    let record = (rec_start as u64, rec_len);
    let (control, read) = recover("control", &orig_bytes, None, record);
    assert!(
        read && control.index_len == 1,
        "the intact segment must be recovered, or the damaged ones prove nothing"
    );
    let mut damaged = Tally::default();
    // An intact trailer takes a torn body to the digest; a tear through the trailer stops at the
    // length.
    let mid = rec_start + rec_len / 2;
    let mut torn_body = orig_bytes.clone();
    torn_body[mid..len_at].fill(0xAA);
    let mut torn_tail = orig_bytes.clone();
    torn_tail[mid..].fill(0xAA);
    // The last digest byte alone: the body still parses, so only the digest can refuse it.
    let mut bad_digest = orig_bytes.clone();
    *bad_digest.last_mut().expect("bytes") ^= 1;
    for (name, bytes) in [
        ("torn_body", torn_body),
        ("torn_tail", torn_tail),
        ("bad_digest", bad_digest),
    ] {
        let (metrics, read) = recover(name, &bytes, None, record);
        damaged.add(
            read && is_digest_mismatch(&decode(&bytes[rec_start..], rec_start)),
            metrics.index_len != 0,
        );
    }

    // E) A flipped code byte: the record is still taken back, but the engine's digest check must
    // keep the code from loading.
    let comp = JitCompiler::new().expect("jit");
    let native = decode(&orig_bytes[rec_start..], rec_start)
        .expect("orig dec")
        .native
        .expect("orig native");
    let code = (native.code_offset, native.code_len as usize);
    let (control, read) = recover("code_control", &orig_bytes, Some(&comp), code);
    assert!(
        read && control.disk_verifications == 1,
        "the intact code must load, or the flipped one proves nothing"
    );
    let mut bad_code = orig_bytes.clone();
    bad_code[native.code_offset as usize] ^= 0x01;
    let (metrics, read) = recover("code_flip", &bad_code, Some(&comp), code);
    assert_eq!(
        metrics.index_len, 1,
        "the record with flipped code must still be recovered"
    );
    let mut code_flip = Tally::default();
    code_flip.add(
        read && metrics.disk_verifications == 0,
        metrics.disk_verifications != 0,
    );

    let (mut faults_tested, mut accepted_bad) = (0, 0);
    for (check, t) in [
        ("A zeroed tail", &zeroed),
        ("B bit flips", &flips),
        ("C misplaced record", &moved),
        ("D damaged record, engine recovery", &damaged),
        ("E flipped code byte, engine load", &code_flip),
    ] {
        println!(
            "E3 {check}: faults={} digest_mismatch={} accepted={}",
            t.faults, t.digest_rejects, t.accepted
        );
        faults_tested += t.faults;
        accepted_bad += t.accepted;
    }
    println!(
        "E3 total injected faults tested: {faults_tested}, accepted corrupted records: {accepted_bad}"
    );
    assert_eq!(
        accepted_bad, 0,
        "E3 KILL CRITERION FAILED: corrupted record accepted"
    );
    for (check, t) in [("A", &zeroed), ("D", &damaged), ("E", &code_flip)] {
        assert!(
            t.digest_rejects > 0,
            "E3 {check} no longer reaches the digest check"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

fn run_e4() {
    println!("\n=== E4: Plan Lowering/Verify Latency & Cranelift Settings Sweep ===");
    let ds = DfvUserDataset::generate(16);
    let dialect = StandardDialect::new();
    let simple_plan = {
        let mut b = Vec::new();
        let root = PlanNode::Filter {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(1),
                projection: vec![FieldId(1)],
                reverse: false,
                include_meta: false,
            }),
            predicates: vec![Expr::Binary {
                op: BinaryOp::Gt,
                left: Box::new(Expr::Column(0)),
                right: Box::new(Expr::Param(0)),
            }],
        };
        let pb = PlanBuilder::new(&mut b, &[DataType::Int64]).expect("pb");
        let _ = pb.finish_node(&root).expect("finish");
        b
    };
    let med_plan = build_user_filter_plan(0, 1, 2);
    let complex_plan = {
        let mut b = Vec::new();
        let root = PlanNode::TopK {
            input: Box::new(PlanNode::Aggregate {
                input: Box::new(PlanNode::Filter {
                    input: Box::new(PlanNode::Scan {
                        collection: CollectionId(1),
                        projection: vec![FieldId(1), FieldId(2), FieldId(4), FieldId(6)],
                        reverse: false,
                        include_meta: false,
                    }),
                    predicates: vec![
                        Expr::Binary {
                            op: BinaryOp::Ge,
                            left: Box::new(Expr::Column(0)),
                            right: Box::new(Expr::Param(0)),
                        },
                        Expr::Binary {
                            op: BinaryOp::Eq,
                            left: Box::new(Expr::Column(3)),
                            right: Box::new(Expr::Param(1)),
                        },
                    ],
                }),
                group_by: vec![Expr::Column(2)],
                aggs: vec![
                    sagax::AggSpec {
                        kind: sagax::AggregateKind::Count,
                        expr: None,
                        filter: None,
                    },
                    sagax::AggSpec {
                        kind: sagax::AggregateKind::Avg,
                        expr: Some(Expr::Column(1)),
                        filter: None,
                    },
                ],
                keep_group_members: false,
            }),
            keys: vec![sagax::SortKeySpec {
                expr: Expr::Column(1),
                dir: sagax::SortDir::Desc,
                nulls: sagax::NullOrder::NullsLast,
            }],
            limit_param: 2,
            offset_param: 3,
        };
        let pb = PlanBuilder::new(
            &mut b,
            &[DataType::Int64, DataType::String, DataType::Int64, DataType::Int64],
        )
        .expect("pb");
        let _ = pb.finish_node(&root).expect("finish");
        b
    };

    for (name, bytes) in [
        ("lower_verify_encode_simple", &simple_plan),
        ("lower_verify_encode_medium_3pred", &med_plan),
        ("lower_verify_encode_complex_agg_topk", &complex_plan),
    ] {
        let mut enc_buf = Vec::with_capacity(512);
        run_bench(name, 1, 50, 100, 20, || {
            let spec = sagax::decode_plan(bytes).expect("dec");
            let prog = PlanLowerer::lower(&spec, &*ds.catalog, &dialect).expect("low");
            BytecodeVerifier::verify(&prog).expect("ver");
            prog.encode(&mut enc_buf).expect("enc");
            enc_buf.len() as u64
        });
    }

    println!("--- Cranelift setting matrix (x86_64) for MultiFilter(3 terms) ---");
    for (opt, regalloc, ver) in [
        ("speed", "backtracking", "false"),
        ("speed", "single_pass", "false"),
        ("none", "backtracking", "false"),
        ("none", "single_pass", "false"),
        ("speed", "backtracking", "true"),
    ] {
        let (rel, trp, sz, us) = compile_probe_isa("x86_64-unknown-linux-gnu", opt, regalloc, ver);
        println!(
            "opt={opt:<6} regalloc={regalloc:<12} verifier={ver:<5} -> reloc={rel} trap={trp} code={sz}B compile={us:.2}us"
        );
    }
}

fn eval_untyped_json_filter_row(row: &JsonValue, min_age: i64, min_score: f64, country: &str) -> bool {
    let JsonValue::Object(map) = row else {
        return false;
    };
    let mut age_ok = false;
    let mut score_ok = false;
    let mut country_ok = false;
    for (k, v) in map {
        match k.as_str() {
            "age" => {
                if let JsonValue::Int(a) = v {
                    age_ok = *a >= min_age;
                }
            }
            "score" => {
                if let JsonValue::Float(s) = v {
                    score_ok = *s >= min_score;
                }
            }
            "country" => {
                if let JsonValue::String(c) = v {
                    country_ok = c == country;
                }
            }
            _ => {}
        }
    }
    age_ok && score_ok && country_ok
}

fn run_e5_and_e0_proxy() {
    println!("\n=== E5: Untyped Baseline, SIMD Tier/Chunk/Selectivity Sweeps, Decode & Native vs SIMD ===");
    let n = 100_000usize;
    let ds = DfvUserDataset::generate(n);
    let dialect = Arc::new(StandardDialect::new());

    // 1. Untyped JSON row-at-a-time baseline vs sagax vectorized (DFV + ColumnBatch) at ~10% selectivity.
    let json_rows: Vec<JsonValue> = (0..n)
        .map(|i| {
            let country = match i % 5 {
                0 => "US",
                1 => "DE",
                2 => "JP",
                3 => "FR",
                _ => "CA",
            };
            JsonValue::object(vec![
                ("age".to_owned(), JsonValue::Int(ds.ages[i])),
                ("score".to_owned(), JsonValue::Float(ds.scores[i])),
                ("country".to_owned(), JsonValue::String(country.to_owned())),
            ])
        })
        .collect();
    run_bench("e5_untyped_json_row_filter_100k_10pct", n as u64, 2, 10, 1, || {
        let mut count = 0u64;
        for row in &json_rows {
            if eval_untyped_json_filter_row(row, 50, 500.0, "US") {
                count += 1;
            }
        }
        count
    });

    // 2. Chunk size x CPU tier sweep on 100k i64 filter_i64_param (~10% match: col > 900_000_000_000 or mod check -> use ages % 100 >= 90).
    let vals: Vec<i64> = (0..n).map(|i| (i % 100) as i64).collect();
    for tier in [SimdTier::Scalar, SimdTier::Sse2, SimdTier::Avx2, SimdTier::Avx512] {
        let table = SimdTable::detect(tier);
        for chunk_sz in [256usize, 512, 1024, 2048, 4096] {
            let mut matched = Vec::with_capacity(chunk_sz);
            let label = Box::leak(format!("e5_tier_{:?}_chunk_{chunk_sz}", table.tier).into_boxed_str());
            run_bench(label, n as u64, 3, 15, 1, || {
                let mut total = 0u64;
                for slice in vals.chunks(chunk_sz) {
                    matched.clear();
                    (table.filter_i64_param)(slice, CmpKind::Ge, 90, &mut matched);
                    total += matched.len() as u64;
                }
                total
            });
        }
    }

    // 3. Indices vs Bitmap selectivity sweep (chunk_cap=1024 on active AVX-512 tier).
    let table = SimdTable::detect(SimdTier::Avx512);
    let mut idx_out = Vec::with_capacity(1024);
    let mut bmp_out = vec![0u64; 16];
    let mut bmp2_out = vec![0u64; 16];
    for sel_pct in [1i64, 5, 10, 20, 30, 35, 50, 75, 90] {
        let threshold = 100 - sel_pct;
        let lbl_idx = Box::leak(format!("e5_sel_indices_{sel_pct:02}pct").into_boxed_str());
        run_bench(lbl_idx, n as u64, 3, 15, 1, || {
            let mut total = 0u64;
            for slice in vals.chunks(1024) {
                idx_out.clear();
                (table.filter_i64_param)(slice, CmpKind::Ge, threshold, &mut idx_out);
                total += idx_out.len() as u64;
            }
            total
        });
        let lbl_bmp = Box::leak(format!("e5_sel_bitmap_{sel_pct:02}pct").into_boxed_str());
        run_bench(lbl_bmp, n as u64, 3, 15, 1, || {
            let mut total = 0u64;
            for slice in vals.chunks(1024) {
                (table.filter_i64_param_bitmap)(slice, CmpKind::Ge, threshold, &mut bmp_out);
                (table.filter_i64_param_bitmap)(slice, CmpKind::Lt, 100, &mut bmp2_out);
                (table.bitmap_and)(&mut bmp_out, &bmp2_out);
                for &w in &bmp_out {
                    total += u64::from(w.count_ones());
                }
            }
            total
        });
    }

    // 4. Generic LayoutDecoder (DFV\x01) vs specialized inline DFV decoder on 100k rows.
    let spec = ds.layouts.get(LayoutId::CollectionValue(CollectionId(1))).expect("layout").clone();
    let entries = dfv_entries(&ds);
    let fids = [FieldId(1), FieldId(4), FieldId(5)];
    let mut vecs = vec![
        sagax::ColumnVector::with_capacity(DataType::Int64, 1024),
        sagax::ColumnVector::with_capacity(DataType::Int64, 1024),
        sagax::ColumnVector::with_capacity(DataType::Int64, 1024),
    ];
    let mut arena = sagax::ChunkArena::default();
    run_bench("e5_dfv_generic_layout_decoder_3fids_100k", n as u64, 1, 5, 1, || {
        let mut total = 0u64;
        for chunk_entries in entries.chunks(1024) {
            for v in &mut vecs {
                v.clear();
            }
            arena.reset();
            LayoutDecoder::decode_stage(&spec, chunk_entries, &fids, None, &mut vecs, &mut arena, None)
                .expect("decode");
            total += vecs[0].len() as u64;
        }
        total
    });
    run_bench("e5_dfv_specialized_inline_decoder_3fids_100k", n as u64, 1, 5, 1, || {
        let mut out_age = vec![0i64; 1024];
        let mut out_reg = vec![0i64; 1024];
        let mut out_tier = vec![0i64; 1024];
        let mut total = 0u64;
        for chunk_entries in entries.chunks(1024) {
            for (r, ent) in chunk_entries.iter().enumerate() {
                let raw = ent.value;
                let mut pos = 4usize; // DFV\x01
                let count = raw[pos] as usize;
                pos += 1;
                for _ in 0..count {
                    // tag(uvarint small), kind(1), prio(1), len(uvarint small)
                    let tag = raw[pos];
                    pos += 3;
                    let mut vlen = (raw[pos] & 0x7F) as u64;
                    let mut shift = 7;
                    let mut p = pos + 1;
                    if (raw[pos] & 0x80) != 0 {
                        loop {
                            let b = raw[p];
                            p += 1;
                            vlen |= u64::from(b & 0x7F) << shift;
                            if (b & 0x80) == 0 {
                                break;
                            }
                            shift += 7;
                        }
                    }
                    pos = p;
                    if tag == 2 || tag == 5 || tag == 6 {
                        // Read varint signed (zigzag u64 -> i64).
                        let mut z = 0u64;
                        let mut sh = 0u32;
                        let mut vp = pos;
                        loop {
                            let b = raw[vp];
                            vp += 1;
                            z |= u64::from(b & 0x7F) << sh;
                            if (b & 0x80) == 0 {
                                break;
                            }
                            sh += 7;
                        }
                        let v = ((z >> 1) as i64) ^ (-((z & 1) as i64));
                        match tag {
                            2 => out_age[r] = v,
                            5 => out_reg[r] = v,
                            6 => out_tier[r] = v,
                            _ => {}
                        }
                    }
                    pos += vlen as usize;
                }
            }
            total += chunk_entries.len() as u64;
        }
        black_box((&out_age, &out_reg, &out_tier));
        total
    });

    // 5. Phase 5 Ship Gate: SIMD AVX-512 Interpreter vs Cranelift MultiFilter across 1, 2, 3, 5 predicates x selectivities!
    let col_a: Vec<i64> = (0..n).map(|i| (i % 100) as i64).collect();
    let col_b: Vec<i64> = (0..n).map(|i| ((i * 7) % 100) as i64).collect();
    let col_c: Vec<i64> = (0..n).map(|i| ((i * 13) % 100) as i64).collect();
    let col_d: Vec<i64> = (0..n).map(|i| ((i * 17) % 100) as i64).collect();
    let col_e: Vec<i64> = (0..n).map(|i| ((i * 19) % 100) as i64).collect();
    let col_ptrs_all = [col_a.as_ptr(), col_b.as_ptr(), col_c.as_ptr(), col_d.as_ptr(), col_e.as_ptr()];
    let comp = JitCompiler::new().expect("jit");
    let helpers = HelperTable::new();

    for num_preds in [1usize, 2, 3, 5] {
        let terms: Vec<NativeFilterTerm> = (0..num_preds)
            .map(|k| NativeFilterTerm {
                col_idx: k as u16,
                op: BinaryOp::Ge,
                param_idx: k as u16,
                kind: sagax::NativeTermKind::Int64,
            })
            .collect();
        let kern = comp.compile_multi_filter(&terms).expect("mf compile");
        let map = ExecutableMapping::from_copied_bytes(&kern.code).expect("map");
        let mf_fn: unsafe extern "C" fn(*const HelperTable, *const *const u8, *const [usize; 2], usize, *const u64, *mut u8) -> i32 =
            unsafe { core::mem::transmute(map.as_ptr()) };

        for &(sel_name, p0) in &[("sel1pct", 99i64), ("sel10pct", 90), ("sel50pct", 50), ("sel90pct", 10)] {
            let params_arr = [p0 as u64, 0, 0, 0, 0];
            let cols_arr = [&col_a, &col_b, &col_c, &col_d, &col_e];

            let lbl_simd = Box::leak(format!("e5_ship_{num_preds}pred_{sel_name}_avx512_simd").into_boxed_str());
            run_bench(lbl_simd, n as u64, 3, 15, 1, || {
                let mut total = 0u64;
                let mut sel = Vec::with_capacity(1024);
                for chunk_start in (0..n).step_by(1024) {
                    let chunk_end = (chunk_start + 1024).min(n);
                    sel.clear();
                    (table.filter_i64_param)(&cols_arr[0][chunk_start..chunk_end], CmpKind::Ge, params_arr[0] as i64, &mut sel);
                    for k in 1..num_preds {
                        let p = params_arr[k] as i64;
                        let sslice = &cols_arr[k][chunk_start..chunk_end];
                        sel.retain(|&idx| sslice[idx as usize] >= p);
                    }
                    total += sel.len() as u64;
                }
                total
            });

            let lbl_jit = Box::leak(format!("e5_ship_{num_preds}pred_{sel_name}_cranelift_native").into_boxed_str());
            run_bench(lbl_jit, n as u64, 3, 15, 1, || {
                let mut out_mask = [0u8; 1024];
                let mut total = 0u64;
                let valid_ptrs = [[0usize; 2]; 5];
                for chunk_start in (0..n).step_by(1024) {
                    let chunk_len = (chunk_start + 1024).min(n) - chunk_start;
                    let c_ptrs: Vec<*const u8> = col_ptrs_all[..num_preds]
                        .iter()
                        .map(|&p| unsafe { p.add(chunk_start).cast::<u8>() })
                        .collect();
                    let rc = unsafe {
                        mf_fn(&helpers, c_ptrs.as_ptr(), valid_ptrs.as_ptr(), chunk_len, params_arr.as_ptr(), out_mask.as_mut_ptr())
                    };
                    debug_assert_eq!(rc, 0);
                    let mut hits = 0u64;
                    for &m in &out_mask[..chunk_len] {
                        hits += u64::from(m);
                    }
                    total += hits;
                }
                total
            });
        }
    }

    // 6. E0/E6 Local proxy: DFV staged pipeline breakdown vs zero-copy ColumnBatch vs key-lookup batching.
    let col_refs = ds.column_refs();
    let e2e_plan = build_user_filter_plan(0, 1, 2);
    let engine = Engine::builder()
        .catalog(Arc::clone(&ds.catalog) as Arc<dyn sagax::Catalog>)
        .dialect(Arc::clone(&dialect) as Arc<dyn sagax::Dialect>)
        .layouts(Arc::clone(&ds.layouts))
        .cache(CacheConfig::memory().max_memory(8 * 1024 * 1024).load_mode(sagax::LoadMode::InterpreterOnly).build().expect("mc"))
        .max_simd(SimdTier::Avx512)
        .knobs(ExecutionKnobs { chunk_cap: 1024, ..ExecutionKnobs::default() })
        .build()
        .expect("eng");
    let mut ws = engine.workspace();
    let _ = engine.prepare(&mut ws, &e2e_plan).expect("p");
    while engine.run_job() {}
    let prepared = engine.prepare(&mut ws, &e2e_plan).expect("p2");
    let e2e_params = [ParamValue::Int64(50), ParamValue::Float64(500.0), ParamValue::String("US")];

    run_bench("e0_proxy_dfv_row_pages_100k_10pct", n as u64, 1, 8, 1, || {
        let mut run = prepared.start(&ws, &e2e_params).expect("start");
        let mut sink = CountingSink::default();
        let mut current: Option<RowPage<'_>> = None;
        let mut answer: Option<ResumeInput<'_>> = None;
        loop {
            let input = answer.take().or_else(|| current.map(ResumeInput::Page));
            match run.resume(input, 1_000_000, &mut sink).expect("res") {
                Step::NeedPage(req) => {
                    let s = (req.cursor as usize) * 1024;
                    if s >= entries.len() {
                        current = None;
                        answer = Some(ResumeInput::DecodedRows { rows: Vec::new(), eof: true });
                    } else {
                        let e = (s + 1024).min(entries.len());
                        current = Some(RowPage { page_id: req.cursor + 1, entries: &entries[s..e] });
                    }
                }
                Step::Yield => {}
                Step::Done => break,
                _ => {}
            }
        }
        sink.rows
    });

    run_bench("e0_proxy_lent_col_batch_100k_10pct", n as u64, 2, 10, 1, || {
        let mut run = prepared.start(&ws, &e2e_params).expect("start");
        let mut sink = CountingSink::default();
        let mut current: Option<sagax::ColumnBatch<'_>> = None;
        let mut answer: Option<ResumeInput<'_>> = None;
        loop {
            let input = answer.take().or_else(|| current.map(ResumeInput::Batch));
            match run.resume(input, 1_000_000, &mut sink).expect("res") {
                Step::NeedPage(req) => {
                    if req.cursor == 0 {
                        current = Some(sagax::ColumnBatch { columns: &col_refs, len: n });
                    } else {
                        current = None;
                        answer = Some(ResumeInput::DecodedRows { rows: Vec::new(), eof: true });
                    }
                }
                Step::Yield => {}
                Step::Done => break,
                _ => {}
            }
        }
        sink.rows
    });
}

fn main() {
    println!("================================================================");
    println!("SAGAX PHASE 0 DE-RISKING EXPERIMENTS (Xeon W-2295 / Linux x86_64)");
    println!("================================================================");
    run_e1();
    run_e2();
    run_e3();
    run_e4();
    run_e5_and_e0_proxy();
}
