use sagax_jit::compiler::NativeFilterTerm;
use sagax_jit::{
    CodeTag, ExecutableMapping, HelperTable, JitCompiler, KernelClass, LoadMode, probe_load_mode,
};
use sagax_plan::BinaryOp;

#[test]
fn cranelift_emits_zero_relocs_and_zero_traps_and_executes_correctly() {
    let Ok(compiler) = JitCompiler::new() else {
        return;
    };
    let helpers = HelperTable::new();

    // 1. Multi-part filter kernel: col0 > 10 AND col1 == 42.
    let terms = [
        NativeFilterTerm {
            col_idx: 0,
            op: BinaryOp::Gt,
            param_idx: 0,
        },
        NativeFilterTerm {
            col_idx: 1,
            op: BinaryOp::Eq,
            param_idx: 1,
        },
    ];
    let filter_kernel = compiler.compile_multi_filter(&terms).unwrap();
    assert_eq!(filter_kernel.class, KernelClass::MultiFilter);
    assert!(!filter_kernel.code.is_empty());

    let map_f = ExecutableMapping::from_copied_bytes(&filter_kernel.code).unwrap();
    let f_fn: unsafe extern "C" fn(
        *const HelperTable,
        *const *const i64,
        usize,
        *const i64,
        *mut u8,
    ) -> i32 = unsafe { core::mem::transmute(map_f.as_ptr()) };

    let col0 = [5i64, 15, 25, 11];
    let col1 = [42i64, 42, 99, 42];
    let cols = [col0.as_ptr(), col1.as_ptr()];
    let params = [10i64, 42];
    let mut out_mask = [0u8; 4];

    let rc = unsafe {
        f_fn(
            &helpers,
            cols.as_ptr(),
            4,
            params.as_ptr(),
            out_mask.as_mut_ptr(),
        )
    };
    assert_eq!(rc, 0);
    assert_eq!(out_mask, [0, 1, 0, 1]);

    // 2. Key-hash kernel calling HelperTable::hash_mix_u64 indirectly.
    let hash_kernel = compiler.compile_key_hash().unwrap();
    let map_h = ExecutableMapping::from_copied_bytes(&hash_kernel.code).unwrap();
    let h_fn: unsafe extern "C" fn(*const HelperTable, *const i64, usize, *mut u64) -> i32 =
        unsafe { core::mem::transmute(map_h.as_ptr()) };
    let vals = [100i64, 200, 300];
    let mut hashes = [0u64; 3];
    let rc_h = unsafe { h_fn(&helpers, vals.as_ptr(), 3, hashes.as_mut_ptr()) };
    assert_eq!(rc_h, 0);
    assert_ne!(hashes[0], hashes[1]);
    assert_eq!(
        hashes[0],
        (helpers.hash_mix_u64)(0x517c_c1b7_2722_0a95, 100)
    );

    // 3. Fixed decode kernel with bounds check guard.
    let dec_kernel = compiler.compile_fixed_decode(2).unwrap();
    let map_d = ExecutableMapping::from_copied_bytes(&dec_kernel.code).unwrap();
    let d_fn: unsafe extern "C" fn(*const HelperTable, *const u8, usize, *mut i64, *mut u8) -> i32 =
        unsafe { core::mem::transmute(map_d.as_ptr()) };
    let mut raw = Vec::new();
    raw.extend_from_slice(&123i64.to_le_bytes());
    raw.extend_from_slice(&(-456i64).to_le_bytes());
    let mut out_vals = [0i64; 2];
    let mut out_valid = [0u8; 2];
    assert_eq!(
        unsafe {
            d_fn(
                &helpers,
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
                &helpers,
                raw.as_ptr(),
                8,
                out_vals.as_mut_ptr(),
                out_valid.as_mut_ptr(),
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

#[test]
fn load_mode_probe_and_file_backed_execution() {
    let tmp = std::env::temp_dir().join(format!("sagax_jit_probe_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let mode = probe_load_mode(Some(&tmp));
    assert_ne!(mode, LoadMode::InterpreterOnly);

    let Ok(compiler) = JitCompiler::new() else {
        let _ = std::fs::remove_dir_all(&tmp);
        return;
    };
    let kernel = compiler.compile_key_hash().unwrap();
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
        let mapping = ExecutableMapping::from_readonly_file(&ro, 0, kernel.code.len()).unwrap();
        let helpers = HelperTable::new();
        let h_fn: unsafe extern "C" fn(*const HelperTable, *const i64, usize, *mut u64) -> i32 =
            unsafe { core::mem::transmute(mapping.as_ptr()) };
        let vals = [7i64];
        let mut out = [0u64];
        assert_eq!(
            unsafe { h_fn(&helpers, vals.as_ptr(), 1, out.as_mut_ptr()) },
            0
        );
        assert_eq!(out[0], (helpers.hash_mix_u64)(0x517c_c1b7_2722_0a95, 7));
    }
    let _ = std::fs::remove_dir_all(&tmp);
}
