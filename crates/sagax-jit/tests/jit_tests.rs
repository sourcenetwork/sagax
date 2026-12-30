use std::ffi::c_void;

use sagax_data::{ChunkArena, StringView, ValidityBitmap};
use sagax_jit::compiler::{NativeFilterTerm, NativeTermKind, TaggedDecodeSpec};
use sagax_jit::{CodeTag, ExecutableMapping, HelperTable, JitCompiler, KernelClass};
#[cfg(feature = "jit")]
use sagax_jit::{LoadMode, SegmentReservation, probe_load_mode, probe_load_mode_with_reason};
use sagax_plan::BinaryOp;

#[test]
fn cranelift_emits_zero_relocs_and_zero_traps_and_executes_correctly() {
    let Ok(compiler) = JitCompiler::new() else {
        return;
    };
    let helpers = HelperTable::new();

    // 1. Multi-part filter kernel: i64 > 10 AND f64 <= 2.5 AND bool == true AND str == "ok".
    let terms = [
        NativeFilterTerm {
            col_idx: 0,
            op: BinaryOp::Gt,
            param_idx: 0,
            kind: NativeTermKind::Int64,
        },
        NativeFilterTerm {
            col_idx: 1,
            op: BinaryOp::Le,
            param_idx: 1,
            kind: NativeTermKind::Float64,
        },
        NativeFilterTerm {
            col_idx: 2,
            op: BinaryOp::Eq,
            param_idx: 2,
            kind: NativeTermKind::Bool,
        },
        NativeFilterTerm {
            col_idx: 3,
            op: BinaryOp::Eq,
            param_idx: 3,
            kind: NativeTermKind::StringView,
        },
    ];
    let filter_kernel = compiler.compile_multi_filter(&terms).unwrap();
    assert_eq!(filter_kernel.class, KernelClass::MultiFilter);
    assert!(!filter_kernel.code.is_empty());

    let map_f = ExecutableMapping::from_copied_bytes(&filter_kernel.code).unwrap();
    let f_fn: unsafe extern "C" fn(
        *const c_void,
        *const *const u8,
        *const [usize; 2],
        usize,
        *const u64,
        *mut u8,
    ) -> i32 = unsafe { core::mem::transmute(map_f.as_ptr()) };

    let mut arena = ChunkArena::default();
    let sv_ok = arena.view(b"ok").unwrap();
    let sv_long_ok = arena.view(b"ok_exceeds_inline").unwrap();
    let sv_param = arena.view(b"ok").unwrap();

    let col0 = [5i64, 15, 25, 11, 20];
    let col1 = [1.0f64, 2.5, 3.0, -0.0, 2.0];
    let col2 = [1u8, 1, 1, 1, 1];
    let col3 = [sv_ok, sv_ok, sv_ok, sv_ok, sv_long_ok];
    let mut valid0 = ValidityBitmap::new_all_valid(5);
    valid0.set(3, false); // Row 3 has null in col0 -> must fail predicate!
    let (valid_ptr0, valid_bit0) = valid0.abi();

    let cols = [
        col0.as_ptr().cast::<u8>(),
        col1.as_ptr().cast::<u8>(),
        col2.as_ptr().cast::<u8>(),
        col3.as_ptr().cast::<u8>(),
    ];
    let valids = [
        [valid_ptr0 as usize, valid_bit0 as usize],
        [0, 0],
        [0, 0],
        [0, 0],
    ];
    let params = [
        10i64 as u64,
        2.5f64.to_bits(),
        1u64,
        (&sv_param as *const StringView) as u64,
    ];
    let mut out_mask = [0u8; 5];

    let rc = unsafe {
        f_fn(
            (&helpers as *const HelperTable).cast(),
            cols.as_ptr(),
            valids.as_ptr(),
            5,
            params.as_ptr(),
            out_mask.as_mut_ptr(),
        )
    };
    assert_eq!(rc, 0);
    assert_eq!(out_mask, [0, 1, 0, 0, 0]);

    // 2. Fixed decode kernel with bounds check guard.
    let dec_kernel = compiler.compile_fixed_decode(2).unwrap();
    let map_d = ExecutableMapping::from_copied_bytes(&dec_kernel.code).unwrap();
    let d_fn: unsafe extern "C" fn(*const c_void, *const u8, usize, *mut i64, *mut u8) -> i32 =
        unsafe { core::mem::transmute(map_d.as_ptr()) };
    let mut raw = Vec::new();
    raw.extend_from_slice(&123i64.to_le_bytes());
    raw.extend_from_slice(&(-456i64).to_le_bytes());
    let mut out_vals = [0i64; 2];
    let mut out_valid = [0u8; 2];
    assert_eq!(
        unsafe {
            d_fn(
                (&helpers as *const HelperTable).cast(),
                raw.as_ptr(),
                raw.len(),
                out_vals.as_mut_ptr(),
                out_valid.as_mut_ptr(),
            )
        },
        0
    );
    assert_eq!(out_vals, [123, -456]);
    assert_eq!(out_valid, [1, 1]);

    // Truncated slice triggers guard fallback (return code 1).
    assert_eq!(
        unsafe {
            d_fn(
                (&helpers as *const HelperTable).cast(),
                raw.as_ptr(),
                8,
                out_vals.as_mut_ptr(),
                out_valid.as_mut_ptr(),
            )
        },
        1
    );

    // 3. TaggedPartList (DFV\x01) decode kernel with guard fallback.
    let tag_spec = TaggedDecodeSpec {
        magic: b"DFV\x01".to_vec(),
        has_priority: false,
        has_name: false,
        expected_tags: vec![1, 3],
    };
    let tagged_kernel = compiler.compile_tagged_varint_decode(&tag_spec).unwrap();
    assert_eq!(tagged_kernel.class, KernelClass::LayoutDecode);
    let map_t = ExecutableMapping::from_copied_bytes(&tagged_kernel.code).unwrap();
    let t_fn: unsafe extern "C" fn(*const c_void, *const u8, usize, *mut i64, *mut u8) -> i32 =
        unsafe { core::mem::transmute(map_t.as_ptr()) };
    let dfv_row = encode_dfv_i64_row(&[(1, 42), (2, 999), (3, -7)]);
    let mut t_vals = [0i64; 2];
    let mut t_valid = [0u8; 2];
    assert_eq!(
        unsafe {
            t_fn(
                (&helpers as *const HelperTable).cast(),
                dfv_row.as_ptr(),
                dfv_row.len(),
                t_vals.as_mut_ptr(),
                t_valid.as_mut_ptr(),
            )
        },
        0
    );
    assert_eq!(t_vals, [42, -7]);
    assert_eq!(t_valid, [1, 1]);

    // Corrupt magic falls back cleanly with exit code 1.
    let mut bad_dfv = dfv_row.clone();
    bad_dfv[0] ^= 0xff;
    assert_eq!(
        unsafe {
            t_fn(
                (&helpers as *const HelperTable).cast(),
                bad_dfv.as_ptr(),
                bad_dfv.len(),
                t_vals.as_mut_ptr(),
                t_valid.as_mut_ptr(),
            )
        },
        1
    );
}

#[test]
fn code_tag_roundtrips_and_rejects_any_field_mismatch() {
    let tag = CodeTag::current("opt=speed", "x86_64-unknown-linux-gnu", "avx2");
    let mut bytes = Vec::new();
    tag.encode(&mut bytes);
    let (decoded, used) = CodeTag::decode(&bytes).unwrap();
    assert_eq!(used, bytes.len());
    assert!(decoded.matches(&tag));

    let mut diff_epoch = tag.clone();
    diff_epoch.codegen_epoch += 1;
    assert!(!decoded.matches(&diff_epoch));

    let mut diff_page = tag.clone();
    diff_page.page_size *= 4;
    assert!(!decoded.matches(&diff_page));
}

#[cfg(feature = "jit")]
#[test]
fn load_mode_probe_and_file_backed_execution() {
    let tmp = std::env::temp_dir().join(format!("sagax_jit_probe_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let mode = probe_load_mode(Some(&tmp));
    let (mode2, reason) = probe_load_mode_with_reason(Some(&tmp));
    assert_eq!(mode, mode2);
    assert!(!reason.is_empty());
    assert_ne!(mode, LoadMode::InterpreterOnly);

    let Ok(compiler) = JitCompiler::new() else {
        let _ = std::fs::remove_dir_all(&tmp);
        return;
    };
    let kernel = compiler
        .compile_multi_filter(&[NativeFilterTerm {
            col_idx: 0,
            op: BinaryOp::Gt,
            param_idx: 0,
            kind: NativeTermKind::Int64,
        }])
        .unwrap();
    let page = sagax_jit::loader::os_page_size() as usize;
    let mut padded = vec![0u8; page];
    padded[..kernel.code.len()].copy_from_slice(&kernel.code);
    let file_path = tmp.join("test_code.sgax");
    {
        use std::io::Write;
        let mut f = std::fs::File::create(&file_path).unwrap();
        f.write_all(&padded).unwrap();
        f.sync_data().unwrap();
    }
    let ro = std::fs::File::open(&file_path).unwrap();
    if mode == LoadMode::FromFile {
        let resv = std::sync::Arc::new(SegmentReservation::reserve(page * 2).unwrap());
        let mapping = resv
            .map_readonly_file_at(&ro, 0, 0, kernel.code.len(), false)
            .unwrap();
        // Overlapping MAP_FIXED into an already-mapped range must be rejected rather than
        // overwriting a live executable slice.
        assert!(
            resv.map_readonly_file_at(&ro, 0, 0, kernel.code.len(), false)
                .is_err()
        );
        // Dropping the store's reservation handle while a slice mapping is still live must keep
        // the virtual address range mapped until the mapping itself drops.
        drop(resv);
        let helpers = HelperTable::new();
        let f_fn: unsafe extern "C" fn(
            *const c_void,
            *const *const u8,
            *const [usize; 2],
            usize,
            *const u64,
            *mut u8,
        ) -> i32 = unsafe { core::mem::transmute(mapping.as_ptr()) };
        let vals = [7i64, 12];
        let cols = [vals.as_ptr().cast::<u8>()];
        let valids = [[0usize, 0usize]];
        let params = [10i64 as u64];
        let mut mask = [0u8; 2];
        assert_eq!(
            unsafe {
                f_fn(
                    (&helpers as *const HelperTable).cast(),
                    cols.as_ptr(),
                    valids.as_ptr(),
                    2,
                    params.as_ptr(),
                    mask.as_mut_ptr(),
                )
            },
            0
        );
        assert_eq!(mask, [0, 1]);
    }
    let _ = std::fs::remove_dir_all(&tmp);
}

fn push_uvarint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut b = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        out.push(b);
        if v == 0 {
            break;
        }
    }
}

fn encode_dfv_i64_row(parts: &[(u32, i64)]) -> Vec<u8> {
    let mut out = Vec::from(*b"DFV\x01");
    push_uvarint(&mut out, parts.len() as u64);
    for &(tag, val) in parts {
        push_uvarint(&mut out, u64::from(tag));
        out.push(0); // kind byte
        push_uvarint(&mut out, 8);
        out.extend_from_slice(&val.to_le_bytes());
    }
    out
}

/// Both row loops of a multi-term Int64 filter (no validity, and with validity) agree with a
/// plain evaluation, at term counts either side of the register budget.
#[test]
fn int64_filter_loops_agree_with_plain_evaluation_with_and_without_nulls() {
    let Ok(compiler) = JitCompiler::new() else {
        return;
    };
    let helpers = HelperTable::new();
    const ROWS: usize = 70;
    for nterms in [1usize, 3, 4, 6, 9] {
        let terms: Vec<_> = (0..nterms)
            .map(|i| NativeFilterTerm {
                col_idx: i as u16,
                op: BinaryOp::Lt,
                param_idx: i as u16,
                kind: NativeTermKind::Int64,
            })
            .collect();
        let kernel = compiler.compile_multi_filter(&terms).unwrap();
        let map = ExecutableMapping::from_copied_bytes(&kernel.code).unwrap();
        let f: unsafe extern "C" fn(
            *const c_void,
            *const *const u8,
            *const [usize; 2],
            usize,
            *const u64,
            *mut u8,
        ) -> i32 = unsafe { core::mem::transmute(map.as_ptr()) };
        let cols: Vec<Vec<i64>> = (0..nterms)
            .map(|c| {
                (0..ROWS as i64)
                    .map(|r| (r * 7 + c as i64 * 3) % 50)
                    .collect()
            })
            .collect();
        let col_ptrs: Vec<*const u8> = cols.iter().map(|c| c.as_ptr().cast()).collect();
        let params: Vec<u64> = (0..nterms).map(|i| 40 - i as u64).collect();
        for null_col in std::iter::once(None).chain((0..nterms).map(Some)) {
            let mut valid = ValidityBitmap::new_all_valid(ROWS);
            if null_col.is_some() {
                for r in (0..ROWS).step_by(5) {
                    valid.set(r, false);
                }
            }
            let (vptr, vbit) = valid.abi();
            let valids: Vec<[usize; 2]> = (0..nterms)
                .map(|c| {
                    if Some(c) == null_col {
                        [vptr as usize, vbit as usize]
                    } else {
                        [0, 0]
                    }
                })
                .collect();
            let mut out = [0xffu8; ROWS];
            let rc = unsafe {
                f(
                    (&helpers as *const HelperTable).cast(),
                    col_ptrs.as_ptr(),
                    valids.as_ptr(),
                    ROWS,
                    params.as_ptr(),
                    out.as_mut_ptr(),
                )
            };
            assert_eq!(rc, 0);
            for r in 0..ROWS {
                let pass = (0..nterms).all(|c| {
                    let valid_here = Some(c) != null_col || r % 5 != 0;
                    valid_here && cols[c][r] < params[c] as i64
                });
                assert_eq!(
                    out[r],
                    u8::from(pass),
                    "terms {nterms} null col {null_col:?} row {r}"
                );
            }
        }
    }
}

#[cfg(all(feature = "jit", target_os = "linux"))]
#[test]
fn a_probe_file_left_by_a_crash_does_not_change_the_load_mode() {
    let dir = std::env::temp_dir().join(format!("sagax_probe_left_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let clean = sagax_jit::probe_load_mode(Some(&dir));
    // What a killed process leaves behind for a restarted container with the same pid.
    for seq in 0..64 {
        let name = format!(".sgax_probe.{}.{seq}.tmp", std::process::id());
        std::fs::write(dir.join(name), b"").unwrap();
    }
    let mode = sagax_jit::probe_load_mode(Some(&dir));
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(
        clean,
        sagax_jit::LoadMode::FromFile,
        "this directory cannot map files executable"
    );
    assert_eq!(mode, clean);
}
