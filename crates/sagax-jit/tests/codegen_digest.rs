//! Guards the code generation epoch: the digest of the IR handed to Cranelift for a fixed plan
//! set must match the one recorded here for the target triple. Any change to what sagax hands
//! Cranelift changes the digest and fails the test until `CODEGEN_EPOCH` is raised and the new
//! digest is recorded, so code built by older generators is never run.

use sagax_core::CODEGEN_EPOCH;
use sagax_jit::compiler::{NativeFilterTerm, NativeKeyKind, NativeTermKind, TaggedDecodeSpec};
use sagax_jit::{CompiledKernel, JitCompiler};
use sagax_plan::BinaryOp;

/// The epoch the recorded digests were taken under.
const RECORDED_EPOCH: u32 = 2;

/// The recorded digest per target triple CI runs the tests on (CI's `aarch64` job only
/// type-checks and lints, so that triple is not run and not recorded).
const RECORDED: &[(&str, &str)] = &[(
    "x86_64-unknown-linux-gnu",
    "341cc32b44f46adb545d0e89caee32c4457bddfd3b84b0312eff6ea7f2bf0d32",
)];

const OPS: [BinaryOp; 8] = [
    BinaryOp::Eq,
    BinaryOp::StrictEq,
    BinaryOp::Ne,
    BinaryOp::StrictNe,
    BinaryOp::Lt,
    BinaryOp::Le,
    BinaryOp::Gt,
    BinaryOp::Ge,
];
const TERM_KINDS: [NativeTermKind; 4] = [
    NativeTermKind::Int64,
    NativeTermKind::Float64,
    NativeTermKind::Bool,
    NativeTermKind::StringView,
];
const KEY_KINDS: [NativeKeyKind; 4] = [
    NativeKeyKind::Int64,
    NativeKeyKind::Float64,
    NativeKeyKind::Bool,
    NativeKeyKind::StringView,
];

fn term(i: u16, op: BinaryOp, kind: NativeTermKind) -> NativeFilterTerm {
    NativeFilterTerm {
        col_idx: i,
        op,
        param_idx: i,
        kind,
    }
}

fn digest_of(name: &str, k: &CompiledKernel) -> (String, [u8; 32]) {
    (
        name.to_owned(),
        k.ir_digest.expect("compiler built with an IR digest"),
    )
}

/// One entry per class and form compiled today.
fn plan_digests(c: &JitCompiler) -> Vec<(String, [u8; 32])> {
    let mut out = Vec::new();
    for kind in TERM_KINDS {
        // every operator on one column of the kind, and the kind alone with each operator
        let all: Vec<_> = OPS
            .iter()
            .enumerate()
            .map(|(i, &op)| term(i as u16, op, kind))
            .collect();
        let k = c.compile_multi_filter(&all).expect("filter compiles");
        out.push(digest_of(&format!("filter/{kind:?}/all_ops"), &k));
        for op in OPS {
            let k = c
                .compile_multi_filter(&[term(0, op, kind)])
                .expect("filter compiles");
            out.push(digest_of(&format!("filter/{kind:?}/{op:?}"), &k));
        }
    }
    let mixed: Vec<_> = TERM_KINDS
        .iter()
        .enumerate()
        .map(|(i, &kind)| term(i as u16, BinaryOp::Gt, kind))
        .collect();
    let k = c.compile_multi_filter(&mixed).expect("filter compiles");
    out.push(digest_of("filter/mixed", &k));

    for kind in KEY_KINDS {
        let k = c.compile_key_hash(&[kind]).expect("hash compiles");
        out.push(digest_of(&format!("keyhash/{kind:?}"), &k));
    }
    let k = c.compile_key_hash(&KEY_KINDS).expect("hash compiles");
    out.push(digest_of("keyhash/mixed", &k));

    for n in [1u16, 3, 8] {
        let k = c.compile_fixed_decode(n).expect("decode compiles");
        out.push(digest_of(&format!("fixed_decode/{n}"), &k));
    }
    for (magic, has_priority, has_name) in [
        (&b""[..], false, false),
        (&b"DFV\x01"[..], false, false),
        (&b"DFV\x01"[..], true, false),
        (&b"DFV\x01"[..], false, true),
        (&b"DFV\x01"[..], true, true),
    ] {
        for tags in [vec![1u32], vec![1, 3], vec![2, 3, 5, 200, 70000]] {
            let name = format!(
                "tagged/magic{}/prio{has_priority}/name{has_name}/{}tags",
                magic.len(),
                tags.len()
            );
            let spec = TaggedDecodeSpec {
                magic: magic.to_vec(),
                has_priority,
                has_name,
                expected_tags: tags,
            };
            let k = c
                .compile_tagged_varint_decode(&spec)
                .expect("decode compiles");
            out.push(digest_of(&name, &k));
        }
    }
    out
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

#[test]
fn codegen_ir_digest_matches_the_recorded_one() {
    let Ok(compiler) = JitCompiler::new() else {
        return;
    };
    let compiler = compiler.with_ir_digest();
    let triple = compiler.tag().target_triple.clone();
    let Some((_, recorded)) = RECORDED.iter().find(|(t, _)| *t == triple) else {
        eprintln!("codegen digest not run: no digest is recorded for target {triple}");
        return;
    };
    let plans = plan_digests(&compiler);
    let mut all = blake3::Hasher::new();
    for (name, d) in &plans {
        all.update(name.as_bytes()).update(d);
    }
    let got = hex(all.finalize().as_bytes());
    let detail = || {
        plans
            .iter()
            .map(|(n, d)| format!("  {n} {}", hex(d)))
            .collect::<Vec<_>>()
            .join("\n")
    };
    assert_eq!(
        RECORDED_EPOCH, CODEGEN_EPOCH,
        "CODEGEN_EPOCH is {CODEGEN_EPOCH} but the digests were recorded under {RECORDED_EPOCH}: \
         record the digest for {triple} ({got}) and RECORDED_EPOCH together"
    );
    assert_eq!(
        *recorded,
        got,
        "the IR handed to Cranelift changed for {triple}: raise CODEGEN_EPOCH, then record \
         digest {got} and the new epoch here\nper plan:\n{}",
        detail()
    );
}

#[test]
fn ir_digest_is_off_unless_asked_for() {
    let Ok(compiler) = JitCompiler::new() else {
        return;
    };
    let k = compiler.compile_fixed_decode(2).unwrap();
    assert!(k.ir_digest.is_none());
}
