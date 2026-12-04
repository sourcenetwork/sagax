//! Phase 0 E8 WASM32 interpreter benchmark module (`--no-default-features`).

use core::slice;

use sagax::{
    BinaryOp, ChunkArena, CmpKind, ColumnVector, CostClass, DataChunk, DataType, ParamValue,
    SelectionVector, SimdTable, SimdTier, StandardDialect, ValidityBitmap,
};
use sagax_data::vector::ColumnData;
use sagax_vm::bytecode::{ExprCode, RegId, RegInst};
use sagax_vm::interpreter::eval_filter_stage;
use sagax_vm::state::{ExecutionKnobs, NativeHooks, PipelineState};

#[unsafe(no_mangle)]
pub extern "C" fn alloc_bytes(bytes: usize) -> *mut u8 {
    let mut buf = Vec::<u8>::with_capacity(bytes.max(1));
    let ptr = buf.as_mut_ptr();
    core::mem::forget(buf);
    ptr
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn run_sagax_interp_3pred(
    c0_ptr: *const i64,
    c1_ptr: *const i64,
    c2_ptr: *const i64,
    len: usize,
    p0: i64,
    p1: i64,
    p2: i64,
    out_ptr: *mut u8,
) -> i32 {
    let c0 = unsafe { slice::from_raw_parts(c0_ptr, len) };
    let c1 = unsafe { slice::from_raw_parts(c1_ptr, len) };
    let c2 = unsafe { slice::from_raw_parts(c2_ptr, len) };
    let out = unsafe { slice::from_raw_parts_mut(out_ptr, len) };

    let dialect = StandardDialect::new();
    let simd = SimdTable::detect(SimdTier::Simd128);
    let params = [
        ParamValue::Int64(p0),
        ParamValue::Int64(p1),
        ParamValue::Int64(p2),
    ];
    let preds = [
        fused_pred(0, BinaryOp::Ge, 0),
        fused_pred(1, BinaryOp::Lt, 1),
        fused_pred(2, BinaryOp::Eq, 2),
    ];
    let mut state = PipelineState::new(1, ExecutionKnobs::default(), NativeHooks::default());

    let mut hits = 0i32;
    let mut start = 0usize;
    while start < len {
        let end = (start + 1024).min(len);
        let n = end - start;
        let mut chunk = DataChunk {
            columns: vec![
                i64_col(&c0[start..end]),
                i64_col(&c1[start..end]),
                i64_col(&c2[start..end]),
            ],
            row_count: n,
            selection: SelectionVector::new_flat(n),
            arena: ChunkArena::default(),
        };
        if eval_filter_stage(0, &preds, &mut chunk, &params, &dialect, &simd, &mut state).is_err() {
            return -1;
        }
        out[start..end].fill(0);
        for pos in 0..chunk.selection.len() {
            let r = chunk.selection.get(pos) as usize;
            out[start + r] = 1;
            hits += 1;
        }
        start = end;
    }
    hits
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn run_sagax_simd_slice_3pred(
    c0_ptr: *const i64,
    c1_ptr: *const i64,
    c2_ptr: *const i64,
    len: usize,
    p0: i64,
    p1: i64,
    p2: i64,
    out_ptr: *mut u8,
) -> i32 {
    let c0 = unsafe { slice::from_raw_parts(c0_ptr, len) };
    let c1 = unsafe { slice::from_raw_parts(c1_ptr, len) };
    let c2 = unsafe { slice::from_raw_parts(c2_ptr, len) };
    let out = unsafe { slice::from_raw_parts_mut(out_ptr, len) };
    let table = SimdTable::detect(SimdTier::Simd128);
    let mut sel = Vec::with_capacity(1024);
    let mut hits = 0i32;
    for chunk_start in (0..len).step_by(1024) {
        let chunk_end = (chunk_start + 1024).min(len);
        sel.clear();
        (table.filter_i64_param)(&c0[chunk_start..chunk_end], CmpKind::Ge, p0, &mut sel);
        sel.retain(|&idx| {
            c1[chunk_start + idx as usize] < p1 && c2[chunk_start + idx as usize] == p2
        });
        out[chunk_start..chunk_end].fill(0);
        for &idx in &sel {
            out[chunk_start + idx as usize] = 1;
        }
        hits += sel.len() as i32;
    }
    hits
}

#[unsafe(no_mangle)]
pub extern "C" fn run_wasi_self_bench() -> i32 {
    let n = 100_000usize;
    let mut c0 = Vec::with_capacity(n);
    let mut c1 = Vec::with_capacity(n);
    let mut c2 = Vec::with_capacity(n);
    for i in 0..n {
        c0.push(18 + (i % 75) as i64);
        c1.push(((i * 7) % 1000) as i64);
        c2.push((i % 5) as i64);
    }
    let mut out = vec![0u8; n];
    let mut total = 0i32;
    for _ in 0..10 {
        total = unsafe {
            run_sagax_interp_3pred(
                c0.as_ptr(),
                c1.as_ptr(),
                c2.as_ptr(),
                n,
                50,
                500,
                0,
                out.as_mut_ptr(),
            )
        };
    }
    total
}

fn i64_col(vals: &[i64]) -> ColumnVector {
    ColumnVector {
        data_type: DataType::Int64,
        validity: ValidityBitmap::new_all_valid(vals.len()),
        data: ColumnData::Int64(vals.to_vec().into()),
    }
}

fn fused_pred(col: u16, op: BinaryOp, param: u16) -> ExprCode {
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
