//! The inline `hash_word` of the key loop equals the rapidhash v3 nano function it replaces, on
//! an edge-value set of words and seeds, and a NULL cell mixes the NULL word. A target without
//! native code reports these as passing without running them.

use rapidhash::v3::{RapidSecrets, rapidhash_v3_nano_inline};
use sagax_core::hash::{HASH_SECRETS, HASH_START, NULL_WORD};
use sagax_data::native::{
    FORM_FLAT, KEY_MODE_HASH, KeyArgs, KeyKind, KeyShape, KernelClass, NativePlan, NativeStage,
    NativeStageFn,
};
use sagax_jit::{ExecutableMapping, HelperTable, JitCompiler, StageShape};

/// The crate function the inline lowering must equal: `h` is the seed field of the secrets.
fn crate_hash(h: u64, w: u64) -> u64 {
    rapidhash_v3_nano_inline::<false, false>(
        &w.to_le_bytes(),
        &RapidSecrets {
            seed: h,
            secrets: HASH_SECRETS,
        },
    )
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// Zero, one, all ones, the NULL word, every single set bit, and random words.
fn edge_words() -> Vec<u64> {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut out = vec![0, 1, u64::MAX, NULL_WORD];
    out.extend((0..64).map(|i| 1u64 << i));
    out.extend((0..200).map(|_| rng.next()));
    out
}

struct Stage {
    _map: ExecutableMapping,
    entry: NativeStageFn,
}

fn compile(comp: &JitCompiler, kinds: &[KeyKind]) -> Stage {
    let shape = KeyShape::same_sides(kinds.to_vec());
    let plan = NativePlan {
        entries: Box::new([NativeStage {
            op_index: 0,
            class: KernelClass::KeyLoop,
        }]),
    };
    let compiled = comp
        .compile_plan(&plan, &[StageShape::KeyLoop(&shape)])
        .expect("the key loop compiles");
    let map = ExecutableMapping::from_copied_bytes(&compiled.code).expect("maps");
    // SAFETY: the entry is the start of the single KeyLoop function of the blob, which has the
    // `NativeStageFn` signature; the mapping is kept next to it.
    let entry = unsafe {
        core::mem::transmute::<*const u8, NativeStageFn>(
            map.as_ptr().add(compiled.entries[0].offset as usize),
        )
    };
    Stage { _map: map, entry }
}

/// Run hash mode over every row of the columns (`FORM_FLAT`).
fn run_hash(stage: &Stage, cols: &[*const u8], valids: &[[usize; 2]], rows: usize) -> Vec<u64> {
    let helpers = HelperTable::new();
    let ctx = helpers.native_ctx();
    let mut hashes = vec![0u64; rows];
    let args = KeyArgs {
        mode: KEY_MODE_HASH,
        in_form: FORM_FLAT,
        null_equal: 0,
        reserved: 0,
        cols: cols.as_ptr(),
        valids: valids.as_ptr(),
        rows,
        in_count: rows,
        in_ptr: core::ptr::null(),
        hashes: hashes.as_mut_ptr(),
        build_cols: core::ptr::null(),
        build_valids: core::ptr::null(),
        build_rows: 0,
        pairs: 0,
        probe_idx: core::ptr::null(),
        build_idx: core::ptr::null(),
        matches: core::ptr::null_mut(),
    };
    // SAFETY: every pointer in `args` refers to a live buffer of `rows` cells, and `ctx` points
    // at `helpers`, which outlives the call.
    let rc = unsafe { (stage.entry)(&ctx, (&raw const args).cast()) };
    assert_eq!(rc, 0);
    hashes
}

#[test]
fn inline_hash_word_equals_the_crate_function_on_the_edge_values() {
    let Ok(comp) = JitCompiler::new() else {
        return;
    };
    let words = edge_words();
    let n = words.len();
    // One column: the seed is the start hash. Two columns: the second seed is the first hash, an
    // arbitrary word, so the seed field takes values far from the start.
    let one = compile(&comp, &[KeyKind::Int64]);
    let got = run_hash(&one, &[words.as_ptr().cast()], &[[0, 0]], n);
    for (i, &w) in words.iter().enumerate() {
        assert_eq!(got[i], crate_hash(HASH_START, w), "word {w:#x}");
    }
    let second: Vec<u64> = words.iter().rev().copied().collect();
    let two = compile(&comp, &[KeyKind::Int64, KeyKind::Timestamp]);
    let got = run_hash(
        &two,
        &[words.as_ptr().cast(), second.as_ptr().cast()],
        &[[0, 0], [0, 0]],
        n,
    );
    for i in 0..n {
        let want = crate_hash(crate_hash(HASH_START, words[i]), second[i]);
        assert_eq!(got[i], want, "words {:#x} {:#x}", words[i], second[i]);
    }
}

#[test]
fn a_null_cell_mixes_the_null_word_at_any_bit_offset() {
    let Ok(comp) = JitCompiler::new() else {
        return;
    };
    let stage = compile(&comp, &[KeyKind::Int64]);
    let vals: Vec<i64> = (0..70).map(|i| i * 3 - 20).collect();
    for offset in 0..8usize {
        let valid: Vec<bool> = (0..vals.len()).map(|i| i % 3 != 1).collect();
        let mut bytes = vec![0u8; (vals.len() + offset).div_ceil(8) + 1];
        for (i, &v) in valid.iter().enumerate() {
            if v {
                bytes[(i + offset) / 8] |= 1 << ((i + offset) % 8);
            }
        }
        let got = run_hash(
            &stage,
            &[vals.as_ptr().cast()],
            &[[bytes.as_ptr() as usize, offset]],
            vals.len(),
        );
        for (i, &v) in vals.iter().enumerate() {
            let w = if valid[i] { v as u64 } else { NULL_WORD };
            assert_eq!(got[i], crate_hash(HASH_START, w), "offset {offset} row {i}");
        }
    }
}

#[test]
fn a_shape_with_no_columns_or_unequal_sides_is_rejected() {
    let Ok(comp) = JitCompiler::new() else {
        return;
    };
    let plan = NativePlan {
        entries: Box::new([NativeStage {
            op_index: 0,
            class: KernelClass::KeyLoop,
        }]),
    };
    for shape in [
        KeyShape::same_sides(vec![]),
        KeyShape {
            cols: vec![KeyKind::Int64],
            build_cols: vec![],
        },
    ] {
        assert!(
            comp.compile_plan(&plan, &[StageShape::KeyLoop(&shape)])
                .is_err()
        );
    }
}
