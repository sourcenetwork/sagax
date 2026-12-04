#![cfg(target_os = "linux")]

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use sagax::{
    BinaryOp, CacheConfig, CollectionId, Engine, Expr, FieldId, LoadMode, ParamValue, PlanNode,
    PlanSpec, ReferenceEvaluator,
};

const IKEY: [u8; 32] = [0x42u8; 32];
const EKEY: [u8; 32] = [0x99u8; 32];
const SEG_SIZE: usize = 32 * 1024;

fn unique_tmp(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "sagax_ld_preload_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).unwrap();
    p
}

fn plan_spec(op: BinaryOp, col_pair: [u32; 2]) -> PlanSpec {
    PlanSpec {
        param_types: vec![sagax::DataType::Int64],
        root: PlanNode::Filter {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(3),
                projection: vec![FieldId(col_pair[0]), FieldId(col_pair[1])],
                reverse: false,
                include_meta: false,
            }),
            predicates: vec![Expr::Binary {
                op,
                left: Box::new(Expr::Column(0)),
                right: Box::new(Expr::Param(0)),
            }],
        },
    }
}

fn plan_bytes(op: BinaryOp, col_pair: [u32; 2]) -> Vec<u8> {
    common::encode_spec(&plan_spec(op, col_pair))
}

fn eval_ref_digest(fx: &common::TestFixture, spec: &PlanSpec, param: i64) -> sagax::Digest32 {
    let host = fx.host();
    let rows = ReferenceEvaluator::new(&*fx.dialect, &host)
        .eval(spec, &[ParamValue::Int64(param)], None)
        .unwrap();
    common::digest_rows(&rows)
}

fn compile_power_cut_so(out_dir: &Path) -> PathBuf {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let src = manifest.join("preload/power_cut.c");
    assert!(src.exists(), "missing C interposer at {}", src.display());
    let so = out_dir.join("libsagax_power_cut.so");
    let status = Command::new("cc")
        .arg("-shared")
        .arg("-fPIC")
        .arg("-O2")
        .arg("-o")
        .arg(&so)
        .arg(&src)
        .arg("-ldl")
        .status()
        .expect("invoke C compiler for LD_PRELOAD power_cut.c");
    assert!(status.success(), "cc failed compiling {}", src.display());
    so
}

fn build_disk_engine(dir: &Path, fx: &common::TestFixture) -> Engine {
    let cfg = CacheConfig::dir(dir)
        .max_bytes(8 * SEG_SIZE as u64)
        .max_memory(4 * 1024 * 1024)
        .segment_size(SEG_SIZE)
        .integrity_key(IKEY)
        .plan_encryption_key(EKEY)
        .warm_on_open(false)
        .build()
        .unwrap();
    Engine::builder()
        .catalog(Arc::clone(&fx.catalog) as Arc<dyn sagax::Catalog>)
        .dialect(Arc::clone(&fx.dialect) as Arc<dyn sagax::Dialect>)
        .layouts(Arc::clone(&fx.layouts))
        .cache(cfg)
        .compile_policy(sagax::CompilePolicy::FirstRun)
        .force_jit_multi_filter(true)
        .build()
        .unwrap()
}

/// Child workload invoked under `LD_PRELOAD` by the power-loss orchestrator tests below.
#[test]
fn ld_preload_child_workload() {
    if std::env::var("SAGAX_CRASH_CHILD").ok().as_deref() != Some("1") {
        return;
    }
    let dir = PathBuf::from(std::env::var("SAGAX_FAULT_DIR").expect("SAGAX_FAULT_DIR"));
    let arm_file = PathBuf::from(std::env::var("SAGAX_ARM_FILE").expect("SAGAX_ARM_FILE"));
    let seg_fill: usize = std::env::var("SAGAX_FILL_PLANS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let b_round: usize = std::env::var("SAGAX_PLAN_B_ROUND")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);

    let fx = common::TestFixture::build(16);
    let eng = build_disk_engine(&dir, &fx);
    let mut ws = eng.workspace();

    // 1. Write durable Plan A before arming the power fault (already safe on disk).
    let plan_a = plan_bytes(BinaryOp::Gt, [20, 21]);
    let _ = common::drive_engine(
        &eng,
        &mut ws,
        &plan_a,
        &[sagax::ParamValue::Int64(5)],
        &fx,
        8,
    );
    while eng.run_job() {}
    let _ = common::drive_engine(
        &eng,
        &mut ws,
        &plan_a,
        &[sagax::ParamValue::Int64(5)],
        &fx,
        8,
    );
    while eng.run_job() {}

    // 2. Arm the C LD_PRELOAD interposer right before the faulted operation.
    std::fs::write(&arm_file, b"armed").unwrap();

    // Optional fill plans when testing segment allocation/rollover (`cut_mid_segment_create`).
    for idx in 0..seg_fill {
        let p = common::encode_spec(&PlanSpec {
            param_types: vec![sagax::DataType::Int64],
            root: PlanNode::Filter {
                input: Box::new(PlanNode::Scan {
                    collection: CollectionId(3),
                    projection: vec![FieldId(20), FieldId(21)],
                    reverse: false,
                    include_meta: false,
                }),
                predicates: (0..=idx)
                    .map(|j| Expr::Binary {
                        op: if j % 2 == 0 {
                            BinaryOp::Gt
                        } else {
                            BinaryOp::Ge
                        },
                        left: Box::new(Expr::Column((j % 2) as u16)),
                        right: Box::new(Expr::Param(0)),
                    })
                    .collect(),
            },
        });
        let _ = common::drive_engine(&eng, &mut ws, &p, &[sagax::ParamValue::Int64(5)], &fx, 8);
        while eng.run_job() {}
    }

    // 3. Plan B triggers write/pwrite/fdatasync and hits `_exit(137)` mid-flight.
    let plan_b = common::encode_spec(&PlanSpec {
        param_types: vec![sagax::DataType::Int64],
        root: PlanNode::Filter {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(3),
                projection: vec![FieldId(20), FieldId(21)],
                reverse: false,
                include_meta: false,
            }),
            predicates: (0..=(b_round + 1))
                .map(|j| Expr::Binary {
                    op: if j == 0 {
                        BinaryOp::Lt
                    } else if j % 2 == 1 {
                        BinaryOp::Le
                    } else {
                        BinaryOp::Ge
                    },
                    left: Box::new(Expr::Column((j % 2) as u16)),
                    right: Box::new(Expr::Param(0)),
                })
                .collect(),
        },
    });
    let _ = common::drive_engine(
        &eng,
        &mut ws,
        &plan_b,
        &[sagax::ParamValue::Int64(9)],
        &fx,
        8,
    );
    while eng.run_job() {}
    let _ = common::drive_engine(
        &eng,
        &mut ws,
        &plan_b,
        &[sagax::ParamValue::Int64(9)],
        &fx,
        8,
    );
    while eng.run_job() {}
}

fn run_power_cut_case(mode: &str, torn_bytes: usize, nth: usize, fill_plans: usize) {
    let work = unique_tmp(mode);
    let cache_dir = work.join("cache");
    std::fs::create_dir_all(&cache_dir).unwrap();
    let stray = cache_dir.join("user_notes.txt");
    std::fs::write(&stray, b"stray-must-survive").unwrap();

    let arm_file = work.join("fault.arm");
    let so = compile_power_cut_so(&work);

    let exe = std::env::current_exe().unwrap();
    let mut cmd = Command::new(exe);
    cmd.arg("--exact")
        .arg("ld_preload_child_workload")
        .arg("--nocapture")
        .env("LD_PRELOAD", &so)
        .env("SAGAX_CRASH_CHILD", "1")
        .env("SAGAX_FAULT_DIR", &cache_dir)
        .env("SAGAX_ARM_FILE", &arm_file)
        .env("SAGAX_FAULT_MODE", mode)
        .env("SAGAX_TORN_BYTES", torn_bytes.to_string())
        .env("SAGAX_FAULT_NTH", nth.to_string())
        .env("SAGAX_FILL_PLANS", fill_plans.to_string());

    let out = cmd.output().expect("spawn crashed child process");
    assert_eq!(
        out.status.code(),
        Some(137),
        "expected hard _exit(137) under mode={mode} torn={torn_bytes} nth={nth}; stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );

    // Reopen fresh Engine after abrupt power cut (no Drop ran, .sgax.lock still present on disk).
    let fx = common::TestFixture::build(16);
    let eng = build_disk_engine(&cache_dir, &fx);
    while eng.run_job() {}

    assert!(
        stray.exists(),
        "stray user file must survive crash recovery"
    );
    assert_eq!(std::fs::read(&stray).unwrap(), b"stray-must-survive");
    assert_eq!(eng.metrics().cache.stray_files, 1);

    let spec_a = plan_spec(BinaryOp::Gt, [20, 21]);
    let plan_a = common::encode_spec(&spec_a);
    let expected_a = eval_ref_digest(&fx, &spec_a, 5);
    let mut ws = eng.workspace();
    let got_a = common::drive_engine(
        &eng,
        &mut ws,
        &plan_a,
        &[sagax::ParamValue::Int64(5)],
        &fx,
        8,
    );
    while eng.run_job() {}
    assert_eq!(common::digest_rows(&got_a), expected_a);

    // Plan B must execute cleanly post-recovery (falling back or cleanly recompiling, never loading corrupt code).
    let spec_b = PlanSpec {
        param_types: vec![sagax::DataType::Int64],
        root: PlanNode::Filter {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(3),
                projection: vec![FieldId(20), FieldId(21)],
                reverse: false,
                include_meta: false,
            }),
            predicates: (0..=1usize)
                .map(|j| Expr::Binary {
                    op: if j == 0 { BinaryOp::Lt } else { BinaryOp::Le },
                    left: Box::new(Expr::Column((j % 2) as u16)),
                    right: Box::new(Expr::Param(0)),
                })
                .collect(),
        },
    };
    let plan_b = common::encode_spec(&spec_b);
    let expected_b = eval_ref_digest(&fx, &spec_b, 9);
    let got_b = common::drive_engine(
        &eng,
        &mut ws,
        &plan_b,
        &[sagax::ParamValue::Int64(9)],
        &fx,
        8,
    );
    while eng.run_job() {}
    let got_b2 = common::drive_engine(
        &eng,
        &mut ws,
        &plan_b,
        &[sagax::ParamValue::Int64(9)],
        &fx,
        8,
    );
    while eng.run_job() {}
    assert_eq!(common::digest_rows(&got_b), expected_b);
    assert_eq!(common::digest_rows(&got_b2), expected_b);

    let m = eng.metrics();
    if !matches!(m.load_mode, LoadMode::InterpreterOnly) && mode != "cut_mid_segment_create" {
        assert!(
            m.cache.disk_verifications > 0 || m.cache.compiles > 0,
            "recovered engine should verify durable Plan A or compile Plan B cleanly (mode={mode})"
        );
    }

    drop(eng);
    let _ = std::fs::remove_dir_all(&work);
}

#[test]
fn ld_preload_torn_writes_at_multiple_offsets_recover_cleanly() {
    for &torn in &[1usize, 17, 256] {
        run_power_cut_case("torn_write", torn, 1, 0);
    }
}

#[test]
fn ld_preload_power_cut_before_and_after_fdatasync_and_corrupt_unsynced() {
    run_power_cut_case("cut_before_fdatasync", 128, 1, 0);
    run_power_cut_case("cut_after_fdatasync", 0, 1, 0);
    run_power_cut_case("corrupt_unsynced_code", 0, 1, 0);
}

#[test]
fn ld_preload_mid_segment_creation_and_multi_round_power_cut_recovery() {
    // Force segment rollover allocation under `posix_fallocate` cut.
    run_power_cut_case("cut_mid_segment_create", 512, 1, 20);

    // Multi-round crash endurance across 4 consecutive hard `_exit(137)` power cuts on same dir.
    let work = unique_tmp("multi_round");
    let cache_dir = work.join("cache");
    std::fs::create_dir_all(&cache_dir).unwrap();
    let stray = cache_dir.join("user_notes.txt");
    std::fs::write(&stray, b"persist-across-4-cuts").unwrap();
    let so = compile_power_cut_so(&work);
    let exe = std::env::current_exe().unwrap();

    for round in 0..4 {
        let arm_file = work.join(format!("arm_{round}"));
        let mode = match round % 3 {
            0 => "torn_write",
            1 => "cut_before_fdatasync",
            _ => "cut_after_fdatasync",
        };
        let out = Command::new(&exe)
            .arg("--exact")
            .arg("ld_preload_child_workload")
            .arg("--nocapture")
            .env("LD_PRELOAD", &so)
            .env("SAGAX_CRASH_CHILD", "1")
            .env("SAGAX_FAULT_DIR", &cache_dir)
            .env("SAGAX_ARM_FILE", &arm_file)
            .env("SAGAX_FAULT_MODE", mode)
            .env("SAGAX_TORN_BYTES", "31")
            .env("SAGAX_FAULT_NTH", "1")
            .env("SAGAX_PLAN_B_ROUND", (round + 1).to_string())
            .output()
            .expect("spawn child round");
        assert_eq!(
            out.status.code(),
            Some(137),
            "round {round} must crash at 137"
        );

        let fx = common::TestFixture::build(16);
        let eng = build_disk_engine(&cache_dir, &fx);
        while eng.run_job() {}
        let spec = plan_spec(BinaryOp::Gt, [20, 21]);
        let p = common::encode_spec(&spec);
        let expected = eval_ref_digest(&fx, &spec, 5);
        let mut ws = eng.workspace();
        let got = common::drive_engine(&eng, &mut ws, &p, &[sagax::ParamValue::Int64(5)], &fx, 8);
        while eng.run_job() {}
        assert_eq!(common::digest_rows(&got), expected);
        assert_eq!(std::fs::read(&stray).unwrap(), b"persist-across-4-cuts");
    }

    let _ = std::fs::remove_dir_all(&work);
}
