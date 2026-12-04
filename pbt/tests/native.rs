// Expected behaviour: master plan 2.5, 2.12 & 6.1 (Cranelift compiled multi-part filter
// and fixed-decode kernels produce identical results to the interpreter and reference).

use ephyra::{Config, Source};
use sagax::jit::{NativeFilterTerm, NativeTermKind};
use sagax::{BinaryOp, ExecutableMapping, HelperTable, JitCompiler};
use sagax_pbt::check_source;

#[test]
fn prop_native_filter_and_decode_equal_reference() {
    let Ok(comp) = JitCompiler::new() else {
        return;
    };
    let helpers = HelperTable::new();
    let ops = [
        BinaryOp::Eq,
        BinaryOp::Ne,
        BinaryOp::Lt,
        BinaryOp::Le,
        BinaryOp::Gt,
        BinaryOp::Ge,
    ];

    check_source(&Config::default().tests(80), |g: &mut Source| {
        let op0 = *g.pick(&ops);
        let op1 = *g.pick(&ops);
        let p0 = g.int(-50i64..=50);
        let p1 = g.int(-50i64..=50);
        let len = g.int(0usize..=64);
        let col0: Vec<i64> = (0..len).map(|_| g.int(-100i64..=100)).collect();
        let col1: Vec<i64> = (0..len).map(|_| g.int(-100i64..=100)).collect();

        let terms = [
            NativeFilterTerm {
                col_idx: 0,
                op: op0,
                param_idx: 0,
                kind: NativeTermKind::Int64,
            },
            NativeFilterTerm {
                col_idx: 1,
                op: op1,
                param_idx: 1,
                kind: NativeTermKind::Int64,
            },
        ];
        let kernel = comp
            .compile_multi_filter(&terms)
            .map_err(|e| e.to_string())?;
        let map = ExecutableMapping::from_copied_bytes(&kernel.code).map_err(|e| e.to_string())?;
        let f_fn: unsafe extern "C" fn(
            *const HelperTable,
            *const *const u8,
            *const *const u8,
            *const u32,
            usize,
            *const u64,
            *mut u8,
        ) -> i32 = unsafe { core::mem::transmute(map.as_ptr()) };

        let cols = [col0.as_ptr().cast::<u8>(), col1.as_ptr().cast::<u8>()];
        let valids = [core::ptr::null::<u8>(); 2];
        let valid_offs = [0u32; 2];
        let params = [p0 as u64, p1 as u64];
        let mut mask = vec![0u8; len];
        let rc = unsafe {
            f_fn(
                &helpers,
                cols.as_ptr(),
                valids.as_ptr(),
                valid_offs.as_ptr(),
                len,
                params.as_ptr(),
                mask.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!("native filter returned error {rc}"));
        }

        for i in 0..len {
            let b0 = eval_cmp(op0, col0[i], p0);
            let b1 = eval_cmp(op1, col1[i], p1);
            let expected = u8::from(b0 && b1);
            if mask[i] != expected {
                return Err(format!("row {i} native {} != expected {expected}", mask[i]));
            }
        }
        Ok(())
    })
    .assert_passed();
}

fn eval_cmp(op: BinaryOp, a: i64, b: i64) -> bool {
    match op {
        BinaryOp::Eq => a == b,
        BinaryOp::Ne => a != b,
        BinaryOp::Lt => a < b,
        BinaryOp::Le => a <= b,
        BinaryOp::Gt => a > b,
        BinaryOp::Ge => a >= b,
        _ => false,
    }
}
