//! Pooled storage and operand views for the register interpreter.
//!
//! A register that only loads a column or an argument owns no storage: it records where the
//! value lives and readers borrow it ([`Operand`]). Only computed registers use a pooled
//! [`ColumnVector`], kept per expression for the whole run (cleared and resized, never rebuilt).

use std::borrow::Cow;

use sagax_core::{DataType, ScalarValue};

use super::args::{Arg, Args};
use super::prims::PrimBufs;
use sagax_data::vector::ColumnData;
use sagax_data::{ColumnVector, DataChunk, SelectionVector, ValidityBitmap};

use crate::bytecode::{BytecodeProgram, ExprCode, PipelineSink, RegId, RegInst, StageOp};

/// Where a register's value lives during one evaluation.
#[derive(Clone, Copy, Debug)]
pub(super) enum RegKind {
    /// Computed (or broadcast on demand): the pooled column of the same index.
    Reg,
    /// A column of the evaluated chunk, borrowed.
    Col(u16),
    /// An argument, borrowed.
    Param(u16),
}

/// A borrowed operand of a binary operation.
#[derive(Clone, Copy)]
pub(super) enum Operand<'a> {
    /// A column of the evaluated chunk.
    Col(&'a ColumnVector),
    /// A computed register.
    Reg(&'a ColumnVector),
    /// An argument and its declared type: every row reads the same value.
    Param(Arg<'a>, &'a DataType),
}

impl<'a> Operand<'a> {
    /// Declared type of the operand.
    #[inline]
    pub(super) fn data_type(&self) -> &'a DataType {
        match self {
            Self::Col(c) | Self::Reg(c) => &c.data_type,
            Self::Param(_, ty) => ty,
        }
    }

    /// Value at `row`; an argument is borrowed, a column row is read out.
    #[inline]
    pub(super) fn at(&self, row: usize) -> Cow<'a, ScalarValue> {
        match self {
            // SAFETY: the evaluated chunk's views stay live for the whole evaluation.
            Self::Col(c) | Self::Reg(c) => Cow::Owned(unsafe { c.get_scalar(row) }),
            Self::Param(p, _) => p.scalar(),
        }
    }
}

/// Read access to the registers of one evaluation.
#[derive(Clone, Copy)]
pub(super) struct RegFile<'a> {
    pub(super) pool: &'a [ColumnVector],
    pub(super) kinds: &'a [RegKind],
    pub(super) cols: &'a [ColumnVector],
    pub(super) params: Args<'a>,
    pub(super) types: &'a [DataType],
}

impl<'a> RegFile<'a> {
    /// Column holding register `r` (an argument register must have been broadcast first).
    #[inline]
    pub(super) fn col(&self, r: RegId) -> &'a ColumnVector {
        match self.kinds[r.0 as usize] {
            RegKind::Col(c) => &self.cols[c as usize],
            _ => &self.pool[r.0 as usize],
        }
    }

    /// Borrowed operand for register `r`.
    #[inline]
    pub(super) fn operand(&self, r: RegId) -> Operand<'a> {
        match self.kinds[r.0 as usize] {
            RegKind::Col(c) => Operand::Col(&self.cols[c as usize]),
            RegKind::Reg => Operand::Reg(&self.pool[r.0 as usize]),
            RegKind::Param(p) => {
                Operand::Param(self.params.arg(p as usize), &self.types[r.0 as usize])
            }
        }
    }
}

/// An empty column that owns no storage, left in a pool slot (or a chunk) while its register is written.
pub fn placeholder() -> ColumnVector {
    ColumnVector {
        data_type: DataType::Null,
        data: ColumnData::Null,
        validity: ValidityBitmap::default(),
    }
}

/// Clear `col` for a result of type `ty`, rebuilding it only when its type differs.
#[inline]
pub(super) fn begin(col: &mut ColumnVector, ty: &DataType) {
    if col.data_type == *ty {
        col.clear();
    } else {
        *col = ColumnVector::with_capacity(ty.clone(), 0);
    }
}

/// Visit the sub-expressions an instruction evaluates itself, in the order of their slots in
/// [`ExprScratch::children`]: a `Case` visits its conditions, then its values, then its fallback.
pub(super) fn for_each_nested(inst: &RegInst, mut f: impl FnMut(&ExprCode)) {
    match inst {
        RegInst::Case {
            arms, else_expr, ..
        } => {
            arms.iter().for_each(|(w, _)| f(w));
            arms.iter().for_each(|(_, t)| f(t));
            f(else_expr);
        }
        RegInst::LogicLazy { right, .. } => f(right),
        RegInst::ListPred { item_expr, .. } => f(item_expr),
        _ => {}
    }
}

/// Number of [`ExprScratch::children`] slots an instruction uses.
pub(super) fn nested_count(inst: &RegInst) -> usize {
    let mut n = 0;
    for_each_nested(inst, |_| n += 1);
    n
}

/// Row lists and the selection that the nested-expression instructions reuse across chunks.
#[derive(Debug, Default)]
pub(super) struct NestBufs {
    pub(super) undecided: Vec<u16>,
    pub(super) still: Vec<u16>,
    pub(super) arm_rows: Vec<u16>,
    /// Arm index taken by each row (`u32::MAX` when none).
    pub(super) taken: Vec<u32>,
    pub(super) sel: SelectionVector,
}

/// Pooled storage for evaluating one expression: its computed registers, the Bool register a
/// filter reads, and the buffers the kernels use. Every buffer keeps its capacity across chunks.
/// Each sub-expression the expression evaluates itself has its own scratch in `children`.
#[derive(Debug)]
pub struct ExprScratch {
    pub(super) regs: Vec<ColumnVector>,
    pub(super) kinds: Vec<RegKind>,
    pub(super) active: Vec<u64>,
    pub(super) prim: PrimBufs,
    /// The pooled result column; a driver may lend it as an evaluation output and take it back.
    pub result: ColumnVector,
    pub(super) children: Vec<ExprScratch>,
    /// The items of one list value as a one-column chunk, when this scratch serves a list
    /// predicate's item expression (it keeps that predicate's element type).
    pub(super) items: DataChunk,
    pub(super) bufs: NestBufs,
}

impl Default for ExprScratch {
    fn default() -> Self {
        Self {
            regs: Vec::new(),
            kinds: Vec::new(),
            active: Vec::new(),
            prim: PrimBufs::default(),
            result: placeholder(),
            children: Vec::new(),
            items: DataChunk::empty(),
            bufs: NestBufs::default(),
        }
    }
}

impl ExprScratch {
    /// Shape the registers for `expr`: one pooled column per register, rebuilt only when its type
    /// differs from the declared one, and sized for `rows` rows when built. Every register starts as computed.
    pub(super) fn fit(&mut self, expr: &ExprCode, rows: usize) {
        self.regs.truncate(expr.reg_types.len());
        for (i, ty) in expr.reg_types.iter().enumerate() {
            match self.regs.get_mut(i) {
                Some(c) if c.data_type == *ty => {}
                Some(c) => *c = ColumnVector::with_capacity(ty.clone(), rows),
                None => self
                    .regs
                    .push(ColumnVector::with_capacity(ty.clone(), rows)),
            }
        }
        self.kinds.clear();
        self.kinds.resize(expr.reg_types.len(), RegKind::Reg);
    }

    /// [`fit`](Self::fit) `expr` and, recursively, every sub-expression it evaluates itself,
    /// counting the sub-expressions once so no chunk has to.
    fn fit_tree(&mut self, expr: &ExprCode) {
        self.fit(expr, 0);
        let nested: usize = expr.insts.iter().map(nested_count).sum();
        self.children.resize_with(nested, ExprScratch::default);
        let mut kids = self.children.iter_mut();
        for inst in &expr.insts {
            for_each_nested(inst, |sub| {
                if let Some(kid) = kids.next() {
                    kid.fit_tree(sub);
                }
            });
        }
    }
}

/// Pooled [`ExprScratch`] for every expression of a program, indexed by operator and position.
#[derive(Debug, Default)]
pub struct ExprPool {
    ops: Vec<Vec<ExprScratch>>,
    /// Per pipeline, the scratch of an aggregate sink's expressions: the group keys, then each
    /// aggregate's input and filter (two slots per aggregate).
    sinks: Vec<Vec<ExprScratch>>,
}

impl ExprPool {
    /// Storage for the `n` expressions of operator `op_index`, grown on first use.
    pub fn exprs(&mut self, op_index: u16, n: usize) -> &mut [ExprScratch] {
        let op = op_index as usize;
        if self.ops.len() <= op {
            self.ops.resize_with(op + 1, Vec::new);
        }
        let slots = &mut self.ops[op];
        if slots.len() != n {
            slots.resize_with(n, ExprScratch::default);
        }
        slots
    }

    /// Storage for the `n` expressions of the aggregate sink of pipeline `pipe`, grown on first use.
    pub fn sink_exprs(&mut self, pipe: usize, n: usize) -> &mut [ExprScratch] {
        if self.sinks.len() <= pipe {
            self.sinks.resize_with(pipe + 1, Vec::new);
        }
        let slots = &mut self.sinks[pipe];
        if slots.len() != n {
            slots.resize_with(n, ExprScratch::default);
        }
        slots
    }

    /// Size the storage of every Filter, Project and aggregate sink expression of `program` once.
    pub fn size_for(&mut self, program: &BytecodeProgram) {
        for (pipe, p) in program.pipelines.iter().enumerate() {
            let PipelineSink::Aggregate { group_by, aggs, .. } = &p.sink else {
                continue;
            };
            let g = group_by.len();
            let slots = self.sink_exprs(pipe, g + 2 * aggs.len());
            let agg_exprs = aggs
                .iter()
                .enumerate()
                .flat_map(|(j, a)| [(g + 2 * j, &a.expr), (g + 2 * j + 1, &a.filter)]);
            let keys = group_by.iter().enumerate().map(|(i, e)| (i, Some(e)));
            for (i, e) in keys.chain(agg_exprs.map(|(i, e)| (i, e.as_ref()))) {
                if let (Some(slot), Some(e)) = (slots.get_mut(i), e) {
                    slot.fit_tree(e);
                }
            }
        }
        for stage in program.pipelines.iter().flat_map(|p| &p.stages) {
            let (op_index, exprs) = match stage {
                StageOp::Filter {
                    op_index,
                    predicates,
                } => (*op_index, predicates),
                StageOp::Project { op_index, exprs } => (*op_index, exprs),
                _ => continue,
            };
            for (slot, expr) in self.exprs(op_index, exprs.len()).iter_mut().zip(exprs) {
                slot.fit_tree(expr);
            }
        }
    }
}
