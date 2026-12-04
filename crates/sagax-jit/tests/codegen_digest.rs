//! Guards the code generation epoch: the digest of the IR handed to Cranelift for a fixed set of
//! kernel inputs (every term kind, operator and term count from 1 to 8, helper-calling kinds
//! mixed with plain ones, and both decoders) must match the one recorded here for the
//! target triple. A change to what sagax hands Cranelift for those inputs changes the digest and
//! fails the test until `CODEGEN_EPOCH` is raised and the new digest is recorded, so code built
//! by older generators is never run.
//!
//! vertexia: the set is kernel inputs, not plans, so a change in how a plan becomes those inputs
//! (column and parameter choice) is not covered; build the set from fixed plans lowered and
//! inferred through the production functions once the lowering is reachable from this crate's
//! tests. Also, replacing the recorded digest without raising `CODEGEN_EPOCH` passes; an
//! append-only (epoch, triple, digest) record checked against the merge base closes that.

use sagax_core::{CODEGEN_EPOCH, Result};
use sagax_data::layout::FieldEncoding;
use sagax_data::native::{
    FilterPart, FilterShape, KernelClass, KeyKind, KeyShape, NativePlan, NativeStage, PartKind,
    PartOp, WalkFraming, WalkShape, WalkSlotKey,
};
use sagax_jit::compiler::{NativeFilterTerm, NativeTermKind, TaggedDecodeSpec};
use sagax_jit::{JitCompiler, StageShape};
use sagax_plan::BinaryOp;

/// The epoch the recorded digests were taken under.
const RECORDED_EPOCH: u32 = 6;

/// The recorded digest per target triple CI runs the tests on (CI's `aarch64` job only
/// type-checks and lints, so that triple is not run and not recorded).
const RECORDED: &[(&str, &str)] = &[(
    "x86_64-unknown-linux-gnu",
    "6d83b7f73f6064e172f9e7671522456da6c3ff97b12131506fb6c65456276b6f",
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

fn term(i: u16, op: BinaryOp, kind: NativeTermKind) -> NativeFilterTerm {
    NativeFilterTerm {
        col_idx: i,
        op,
        param_idx: i,
        kind,
    }
}

fn digest_of<T>(
    c: &JitCompiler,
    name: &str,
    compile: impl FnOnce(&JitCompiler) -> Result<T>,
) -> (String, [u8; 32]) {
    let (_, d) = c.with_ir_digest(compile).expect("kernel compiles");
    (name.to_owned(), d)
}

/// One entry per class and form compiled today.
fn plan_digests(c: &JitCompiler) -> Vec<(String, [u8; 32])> {
    let mut out = Vec::new();
    for kind in TERM_KINDS {
        // each operator alone, then every term count with the operators cycling: the register
        // budget (hoisted parameter words) changes with the count, and with whether a term calls
        // a helper
        for op in OPS {
            let t = [term(0, op, kind)];
            out.push(digest_of(c, &format!("filter/{kind:?}/{op:?}"), |c| {
                c.compile_multi_filter(&t)
            }));
        }
        for n in 1..=8usize {
            let t: Vec<_> = (0..n).map(|i| term(i as u16, OPS[i], kind)).collect();
            out.push(digest_of(c, &format!("filter/{kind:?}/{n}terms"), |c| {
                c.compile_multi_filter(&t)
            }));
        }
    }
    // a helper-calling kind mixed with a plain one, at every count
    for (call, plain) in [
        (NativeTermKind::Float64, NativeTermKind::Int64),
        (NativeTermKind::Float64, NativeTermKind::Bool),
        (NativeTermKind::StringView, NativeTermKind::Int64),
        (NativeTermKind::StringView, NativeTermKind::Bool),
    ] {
        for n in 1..=8usize {
            let t: Vec<_> = (0..n)
                .map(|i| term(i as u16, OPS[i], if i % 2 == 0 { call } else { plain }))
                .collect();
            out.push(digest_of(
                c,
                &format!("filter/{call:?}+{plain:?}/{n}terms"),
                |c| c.compile_multi_filter(&t),
            ));
        }
    }
    let mixed: Vec<_> = TERM_KINDS
        .iter()
        .enumerate()
        .map(|(i, &kind)| term(i as u16, BinaryOp::Gt, kind))
        .collect();
    out.push(digest_of(c, "filter/mixed", |c| {
        c.compile_multi_filter(&mixed)
    }));

    for n in [1u16, 3, 8] {
        out.push(digest_of(c, &format!("fixed_decode/{n}"), |c| {
            c.compile_fixed_decode(n)
        }));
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
            out.push(digest_of(c, &name, |c| {
                c.compile_tagged_varint_decode(&spec)
            }));
        }
    }
    // LayoutWalk: every framing, one and two stages
    for (framing, slots, stream, by_pos, limit) in walk_cases() {
        for stage1 in [1usize, 0] {
            let shape = WalkShape {
                framing: framing.clone(),
                use_key: matches!(framing, WalkFraming::Key),
                n_fields: stream.len(),
                walk_limit: limit,
                stage1: stage1.min(slots.len()),
                slots: slots.clone(),
                stream: stream.clone(),
                by_pos: by_pos.clone(),
            };
            let plan = NativePlan {
                entries: Box::new([NativeStage {
                    op_index: 0,
                    class: KernelClass::LayoutWalk,
                }]),
            };
            out.push(digest_of(
                c,
                &format!("walk/{framing:?}/{}slots/stage1_{stage1}", slots.len()),
                |c| c.compile_plan(&plan, &[StageShape::LayoutWalk(&shape)]),
            ));
        }
    }
    // FilterLoop: every kind with every operator alone, then mixed shapes
    let filter_plan = NativePlan {
        entries: Box::new([NativeStage {
            op_index: 0,
            class: KernelClass::FilterLoop,
        }]),
    };
    let ops = [
        PartOp::Eq,
        PartOp::Ne,
        PartOp::Lt,
        PartOp::Le,
        PartOp::Gt,
        PartOp::Ge,
    ];
    let kinds = [
        PartKind::Int64,
        PartKind::Float64,
        PartKind::Bool,
        PartKind::String,
        PartKind::Bytes,
    ];
    for kind in kinds {
        for op in ops {
            let shape = FilterShape {
                parts: vec![FilterPart {
                    col: 0,
                    param: 0,
                    kind,
                    op,
                }],
            };
            out.push(digest_of(c, &format!("filterloop/{kind:?}/{op:?}"), |c| {
                c.compile_plan(&filter_plan, &[StageShape::FilterLoop(&shape)])
            }));
        }
    }
    let mixed = FilterShape {
        parts: kinds
            .iter()
            .enumerate()
            .map(|(i, &kind)| FilterPart {
                col: i as u16,
                param: i as u16,
                kind,
                op: ops[i],
            })
            .collect(),
    };
    out.push(digest_of(c, "filterloop/mixed", |c| {
        c.compile_plan(&filter_plan, &[StageShape::FilterLoop(&mixed)])
    }));
    // KeyLoop: every kind alone, all of them together, and the sides that differ in kind
    let key_plan = NativePlan {
        entries: Box::new([NativeStage {
            op_index: 0,
            class: KernelClass::KeyLoop,
        }]),
    };
    let key_kinds = [
        KeyKind::Int64,
        KeyKind::Timestamp,
        KeyKind::Float64,
        KeyKind::Bool,
        KeyKind::String,
        KeyKind::Bytes,
    ];
    let mut key_shapes: Vec<(String, KeyShape)> = key_kinds
        .iter()
        .map(|&k| (format!("{k:?}"), KeyShape::same_sides(vec![k])))
        .collect();
    key_shapes.push(("mixed".to_owned(), KeyShape::same_sides(key_kinds.to_vec())));
    key_shapes.push((
        "int_float".to_owned(),
        KeyShape {
            cols: vec![KeyKind::Int64, KeyKind::Float64, KeyKind::String],
            build_cols: vec![KeyKind::Float64, KeyKind::Int64, KeyKind::Bytes],
        },
    ));
    for (name, shape) in &key_shapes {
        out.push(digest_of(c, &format!("keyloop/{name}"), |c| {
            c.compile_plan(&key_plan, &[StageShape::KeyLoop(shape)])
        }));
    }
    out
}

#[allow(clippy::type_complexity)]
fn walk_cases() -> Vec<(
    WalkFraming,
    Vec<WalkSlotKey>,
    Vec<FieldEncoding>,
    Vec<(u32, u32)>,
    usize,
)> {
    let stream = vec![
        FieldEncoding::FixedI64Le,
        FieldEncoding::LengthPrefixedString,
        FieldEncoding::VarIntUnsigned,
        FieldEncoding::SelfDescribingScalar,
    ];
    let pos_slots = vec![WalkSlotKey::Position(0), WalkSlotKey::Position(2)];
    vec![
        (
            WalkFraming::Dfv1,
            vec![
                WalkSlotKey::Name(b"a".to_vec()),
                WalkSlotKey::Name(b"title".to_vec()),
            ],
            vec![],
            vec![],
            0,
        ),
        (
            WalkFraming::Tagged {
                magic: b"DFV\x01".to_vec(),
                has_priority: true,
                has_name: true,
            },
            vec![WalkSlotKey::Tag(1), WalkSlotKey::Tag(200)],
            vec![],
            vec![],
            0,
        ),
        (
            WalkFraming::Fixed { bitmap: 1 },
            pos_slots.clone(),
            stream.clone(),
            vec![(0, 0), (2, 1)],
            3,
        ),
        (WalkFraming::Key, pos_slots, stream, vec![(0, 0), (2, 1)], 3),
    ]
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

#[test]
#[cfg_attr(
    not(all(target_arch = "x86_64", target_os = "linux", target_env = "gnu")),
    ignore = "no codegen digest is recorded for this target"
)]
#[cfg_attr(not(feature = "jit"), ignore = "native compilation is not built in")]
fn codegen_ir_digest_matches_the_recorded_one() {
    let compiler = JitCompiler::new().unwrap_or_else(|e| {
        panic!("the compiler must build on a target with a recorded digest: {e}")
    });
    let triple = compiler.tag().target_triple.clone();
    let Some((_, recorded)) = RECORDED.iter().find(|(t, _)| *t == triple) else {
        panic!("no digest is recorded for target {triple}: record the digest printed by this test");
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
fn ir_digest_is_stable_scoped_to_the_call_and_needs_a_compile() {
    let compiler = JitCompiler::new().unwrap();
    let d = |n| {
        compiler
            .with_ir_digest(|c| c.compile_fixed_decode(n))
            .unwrap()
            .1
    };
    assert_eq!(d(2), d(2));
    assert_ne!(d(2), d(3));
    // a closure that never reaches the code generator yields no digest, not a stale one
    let err = compiler.with_ir_digest(|c| c.compile_fixed_decode(2));
    assert!(err.is_ok());
    let none = compiler
        .with_ir_digest::<()>(|_| Err(sagax_core::SagaxError::JitRejected("no compile".into())));
    assert!(none.is_err());
}
