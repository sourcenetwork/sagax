//! A lent validity window at bit offsets 1 to 7, short or not, filtered through the native
//! `MultiFilter` kernel agrees with the interpreter and with the reference evaluator, and the native
//! kernel is the one that ran.

mod common;

use std::sync::atomic::{AtomicUsize, Ordering};

use sagax::{CollectionId, Expr, FieldId, PlanNode, PlanSpec, ReferenceEvaluator, ScalarValue};

use sagax::jit::{NativeFilterTerm, NativeTermKind};
use sagax::{BinaryOp, ExecutableMapping, HelperTable, JitCompiler, NativeHooks, SimdTable};
use sagax_core::{CostClass, DataType, ParamValue, SimdTier, StandardDialect};
use sagax_data::native::{InputForm, KernelClass, NativeCtx};
use sagax_data::vector::ColumnData;
use sagax_data::{ColumnVector, DataChunk, ValidityBitmap};
use sagax_vm::state::{ExecutionKnobs, StageEntry, StageFn};
use sagax_vm::{ExprCode, PipelineState, RegId, RegInst};

type Kernel = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const *const u8,
    *const [usize; 2],
    usize,
    *const u64,
    *mut u8,
) -> i32;

static KERNEL: AtomicUsize = AtomicUsize::new(0);
static CALLS: AtomicUsize = AtomicUsize::new(0);

/// Counts each call, then runs the compiled kernel, so a test can tell native code ran.
unsafe extern "C" fn counting_kernel(
    helpers: *const core::ffi::c_void,
    cols: *const *const u8,
    valids: *const [usize; 2],
    len: usize,
    params: *const u64,
    out: *mut u8,
) -> i32 {
    CALLS.fetch_add(1, Ordering::SeqCst);
    // SAFETY: `KERNEL` holds the address of a kernel compiled with the signature of `Kernel`; the
    // arguments are the caller's, passed through unchanged.
    unsafe {
        let f: Kernel = core::mem::transmute(KERNEL.load(Ordering::SeqCst));
        f(helpers, cols, valids, len, params, out)
    }
}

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

/// Reference rows for `c2 >= 2 AND c0 != 5 AND c1 < 9` where a bit clear (or past the bytes) is NULL.
fn reference(cols: &[(Vec<i64>, &[u8], usize)], n: usize) -> Vec<Vec<ScalarValue>> {
    let rows = (0..n)
        .map(|r| {
            cols.iter()
                .map(|(vals, bytes, first)| {
                    if bit(bytes, first + r) {
                        ScalarValue::Int64(vals[r])
                    } else {
                        ScalarValue::Null
                    }
                })
                .collect()
        })
        .collect();
    let mut host = common::FixtureHost::default();
    host.col_schemas
        .insert(CollectionId(1), vec![FieldId(1), FieldId(2), FieldId(3)]);
    host.collections.insert(CollectionId(1), rows);
    let cmp = |op, col, p| Expr::Binary {
        op,
        left: Box::new(Expr::Column(col)),
        right: Box::new(Expr::Param(p)),
    };
    let spec = PlanSpec {
        param_types: vec![DataType::Int64; 3],
        root: PlanNode::Filter {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(1),
                projection: vec![FieldId(1), FieldId(2), FieldId(3)],
                reverse: false,
                include_meta: false,
            }),
            predicates: vec![
                cmp(BinaryOp::Ge, 2, 0),
                cmp(BinaryOp::Ne, 0, 1),
                cmp(BinaryOp::Lt, 1, 2),
            ],
        },
    };
    let params = [
        ParamValue::Int64(2),
        ParamValue::Int64(5),
        ParamValue::Int64(9),
    ];
    ReferenceEvaluator::new(&StandardDialect::new(), &host)
        .eval(&spec, &params, None)
        .unwrap()
}

fn expected_row(cols: &[(Vec<i64>, &[u8], usize)], r: usize) -> Vec<ScalarValue> {
    cols.iter()
        .map(|(vals, bytes, first)| {
            if bit(bytes, first + r) {
                ScalarValue::Int64(vals[r])
            } else {
                ScalarValue::Null
            }
        })
        .collect()
}

unsafe extern "C" fn no_convert(_: *mut core::ffi::c_void, _: u32) {}

/// Run the filter; `native` is the helper table the loaded kernel is called with, or none.
fn run(
    chunk_cols: &[(Vec<i64>, &[u8], usize)],
    n: usize,
    native: Option<&HelperTable>,
) -> Vec<u16> {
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
    let mut state = PipelineState::new(1, ExecutionKnobs::default(), NativeHooks::none());
    if let Some(helpers) = native {
        let ledger: std::sync::Arc<dyn sagax_core::Ledger> =
            std::sync::Arc::new(sagax_core::UnlimitedLedger::default());
        let ctx = NativeCtx {
            helpers: (helpers as *const HelperTable).cast(),
            convert_slot: no_convert,
            primitives: core::ptr::null(),
        };
        let f: Kernel = counting_kernel;
        let entry = StageEntry {
            op_index: 0,
            class: KernelClass::MultiFilter,
            form: InputForm::LentBatch,
            func: StageFn::MultiFilter(f),
        };
        state
            .native
            .load(&ledger, ctx, [entry].into_iter())
            .unwrap();
    }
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
    let mut kept = Vec::new();
    chunk.selection.materialize_into(&mut kept);
    (0..n as u16).filter(|r| kept.contains(r)).collect()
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
    KERNEL.store(map.as_ptr() as usize, Ordering::SeqCst);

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
        let expected = reference(&cols, n);
        let rows_of = |picked: Vec<u16>| -> Vec<Vec<ScalarValue>> {
            picked
                .into_iter()
                .map(|r| expected_row(&cols, r as usize))
                .collect()
        };
        let before = CALLS.load(Ordering::SeqCst);
        let interp = run(&cols, n, None);
        assert_eq!(
            CALLS.load(Ordering::SeqCst),
            before,
            "interpreter leg, round {round}"
        );
        let native = run(&cols, n, Some(&helpers));
        assert_eq!(
            CALLS.load(Ordering::SeqCst),
            before + 1,
            "native code did not run, round {round}"
        );
        assert_eq!(rows_of(interp), expected, "interpreter, round {round}");
        assert_eq!(rows_of(native), expected, "native, round {round}");
    }
}
