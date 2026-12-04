//! A lent validity window at bit offsets 1 to 7, short or not, filtered through the native
//! `MultiFilter` kernel agrees with the interpreter and with a row-by-row reference.

use sagax::jit::{NativeFilterTerm, NativeTermKind};
use sagax::{BinaryOp, ExecutableMapping, HelperTable, JitCompiler, NativeHooks, SimdTable};
use sagax_core::{CostClass, DataType, ParamValue, SimdTier, StandardDialect};
use sagax_data::vector::ColumnData;
use sagax_data::{ColumnVector, DataChunk, ValidityBitmap};
use sagax_vm::state::ExecutionKnobs;
use sagax_vm::{ExprCode, PipelineState, RegId, RegInst};

type Kernel = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const *const u8,
    *const [usize; 2],
    usize,
    *const u64,
    *mut u8,
) -> i32;

fn pred(col: u16, op: BinaryOp, param: u16) -> ExprCode {
    ExprCode {
        num_regs: 1,
        reg_types: vec![DataType::Bool],
        insts: vec![RegInst::FusedColCmpParam {
            dst: RegId(0),
            col,
            op,
            param,
        }],
        result_reg: RegId(0),
        result_type: DataType::Bool,
        cost: CostClass::Cheap,
        fallible: false,
    }
}

fn bit(bytes: &[u8], i: usize) -> bool {
    bytes.get(i / 8).is_some_and(|b| b >> (i % 8) & 1 == 1)
}

fn run(chunk_cols: &[(Vec<i64>, &[u8], usize)], n: usize, hooks: NativeHooks) -> Vec<u16> {
    let mut chunk = DataChunk::empty();
    for (vals, bytes, first) in chunk_cols {
        let mut validity = ValidityBitmap::new_all_valid(0);
        // SAFETY: `bytes` outlives the chunk, which is dropped before this function returns.
        unsafe { validity.lend(bytes, *first, n) };
        chunk.columns.push(ColumnVector {
            data_type: DataType::Int64,
            data: ColumnData::Int64(vals.clone().into()),
            validity,
        });
    }
    chunk.row_count = n;
    chunk.selection.reset_flat(n);
    // The predicates take columns 2, 0, 1 and params 0, 1, 2: no index equals another.
    let preds = [
        pred(2, BinaryOp::Ge, 0),
        pred(0, BinaryOp::Ne, 1),
        pred(1, BinaryOp::Lt, 2),
    ];
    let params = [
        ParamValue::Int64(2),
        ParamValue::Int64(5),
        ParamValue::Int64(9),
    ];
    let mut state = PipelineState::new(1, ExecutionKnobs::default(), hooks);
    sagax_vm::interpreter::eval_filter_stage(
        0,
        &preds,
        &mut chunk,
        &params,
        &StandardDialect::new(),
        &SimdTable::detect(SimdTier::Scalar),
        &mut state,
    )
    .unwrap();
    (0..n as u16)
        .filter(|&r| match chunk.selection.indices() {
            Some(ix) => ix.contains(&r),
            None => true,
        })
        .collect()
}

#[test]
fn lent_windows_at_every_bit_offset_agree_across_native_interpreter_and_reference() {
    let Ok(comp) = JitCompiler::new() else {
        return;
    };
    let terms = [
        NativeFilterTerm {
            col_idx: 2,
            op: BinaryOp::Ge,
            param_idx: 0,
            kind: NativeTermKind::Int64,
        },
        NativeFilterTerm {
            col_idx: 0,
            op: BinaryOp::Ne,
            param_idx: 1,
            kind: NativeTermKind::Int64,
        },
        NativeFilterTerm {
            col_idx: 1,
            op: BinaryOp::Lt,
            param_idx: 2,
            kind: NativeTermKind::Int64,
        },
    ];
    let kernel = comp.compile_multi_filter(&terms).unwrap();
    let map = ExecutableMapping::from_copied_bytes(&kernel.code).unwrap();
    let helpers = HelperTable::new();
    // SAFETY: the kernel was compiled with the signature of `Kernel`.
    let f: Kernel = unsafe { core::mem::transmute(map.as_ptr()) };
    let hooks = NativeHooks {
        helpers_ptr: (&helpers as *const HelperTable).cast(),
        multi_filter: Some(f),
        multi_filter_op: Some(0),
        ..NativeHooks::default()
    };

    let n = 40usize;
    let vals: Vec<Vec<i64>> = (0..3)
        .map(|c| (0..n as i64).map(|i| (i * 7 + c * 3) % 11).collect())
        .collect();
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for round in 0..200 {
        // Offsets 1 to 7, distinct per column; every third round the buffers stop short of the window.
        let firsts = [1 + round % 7, 1 + (round / 7 + 2) % 7, 1 + (round + 4) % 7];
        let bufs: Vec<Vec<u8>> = firsts
            .iter()
            .map(|&first| {
                let full = (first + n).div_ceil(8);
                let take = if round % 3 == 0 { full / 2 } else { full };
                (0..take).map(|_| (next() >> 24) as u8 | 0x55).collect()
            })
            .collect();
        let cols: Vec<(Vec<i64>, &[u8], usize)> = (0..3)
            .map(|c| (vals[c].clone(), bufs[c].as_slice(), firsts[c]))
            .collect();
        let expected: Vec<u16> = (0..n)
            .filter(|&r| {
                (0..3).all(|c| bit(&bufs[c], firsts[c] + r))
                    && vals[2][r] >= 2
                    && vals[0][r] != 5
                    && vals[1][r] < 9
            })
            .map(|r| r as u16)
            .collect();
        let interp = run(&cols, n, NativeHooks::default());
        let native = run(&cols, n, hooks);
        assert_eq!(interp, expected, "interpreter, round {round}");
        assert_eq!(native, expected, "native, round {round}");
    }
}
