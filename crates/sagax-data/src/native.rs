//! Types shared by the native tier: the kernel classes, the selected stages of a plan, the
//! context table generated code is handed, and the argument blocks of each class.
//!
//! A native stage is `unsafe extern "C" fn(ctx: *const NativeCtx, args: *const StageArgs) -> u32`
//! that runs one interpreter stage's body over one chunk, reading and writing exactly the state
//! the interpreter stage reads and writes. Invariants: every type generated code reads or writes
//! is `#[repr(C)]` and holds no absolute address of its own (generated code carries no
//! relocation), an argument block holds only pointers into the run's state and counters, and the
//! return is a status (0 ok, an error written into the block otherwise). These types live here
//! because sagax-jit, sagax-vm and sagax-cache all reach sagax-data without a cycle.

use core::ffi::c_void;

use crate::input::RowEntry;
use crate::layout::FieldEncoding;

/// Kernel class targeted by the native tier.
///
/// The discriminant is the class byte stored with a cached kernel; a retired class keeps its
/// byte ([`KernelClass::RETIRED_BYTES`]) and the byte is never reused, so one byte names one code
/// format forever.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum KernelClass {
    /// Compiled fixed/varint row decode kernel for a declared collection layout.
    LayoutDecode = 0,
    /// Compiled short-circuiting multi-part filter loop over `i64` / `f64` / `bool` / `StringView` columns.
    MultiFilter = 1,
    /// Generated row walk of one decode program: framing, slot keys, candidate masks, and the
    /// per-stage conversion calls.
    LayoutWalk = 3,
    /// Generated filter loop over a stage with at least one string or bytes part: one pass over
    /// the rows, each leaving at its first failing part.
    FilterLoop = 4,
    /// Generated key loop over the key columns of one key shape: the hash array of
    /// `hash_key_columns` in one pass over the rows, and the key equality of a probe.
    KeyLoop = 5,
}

impl KernelClass {
    /// Size of a table indexed by [`Self::index`]: one past the largest class byte (retired
    /// bytes leave a slot that no class uses).
    pub const COUNT: usize = 6;

    /// Class bytes that were used and are retired for good: the multi-column key hash kernel.
    /// A stored entry of one is read and its code is ignored.
    pub const RETIRED_BYTES: [u8; 1] = [2];

    /// Every class, in discriminant order.
    pub const ALL: [KernelClass; 5] = [
        Self::LayoutDecode,
        Self::MultiFilter,
        Self::LayoutWalk,
        Self::FilterLoop,
        Self::KeyLoop,
    ];

    /// Position of the class in a table of [`Self::COUNT`] entries.
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// The class stored as `byte`, `None` for a byte no class of this build uses.
    pub const fn from_byte(byte: u8) -> Option<Self> {
        match byte {
            0 => Some(Self::LayoutDecode),
            1 => Some(Self::MultiFilter),
            3 => Some(Self::LayoutWalk),
            4 => Some(Self::FilterLoop),
            5 => Some(Self::KeyLoop),
            _ => None,
        }
    }
}

/// How a row page is framed, the part of a layout's framing a gate entry can name: the same four
/// shapes as [`WalkFraming`], without the parameters generated code bakes in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FramingKind {
    /// `DFV\x01` document.
    Dfv1,
    /// Tagged part list.
    Tagged,
    /// Presence bitmap, then the present fields in declared order.
    Fixed,
    /// Declared fields back to back.
    Key,
}

/// What a pipeline's input looks like when it reaches a stage: the key of a gate entry beside the
/// class, because the same class is faster or slower on rows the host lent as columns than on
/// rows that still have to be cut into fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InputForm {
    /// Columns the host lent (a batch, host rows, a kept input), or a source with no layout.
    LentBatch,
    /// Row pages of the given framing.
    RowPage(FramingKind),
}

/// One stage of a plan that has a native entry: the pipeline operator, its class, the input form
/// the entry was selected for and the chunk size below which the interpreter runs instead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeStage {
    /// Pipeline operator the entry runs in place of the interpreter stage. A decode has no
    /// operator of its own: its entry carries the operator of the first stage of its pipeline.
    pub op_index: u16,
    /// Class of the entry.
    pub class: KernelClass,
    /// Input form the entry is on for.
    pub form: InputForm,
    /// Rows a chunk needs for the entry to run: a smaller chunk runs the interpreter.
    pub min_rows: u32,
    /// Columns the code was generated to write (0 for a class that does not decode): the run
    /// calls a decode only when its own scan has this many.
    pub width: u16,
}

impl NativeStage {
    /// A stage on lent batches with no row floor: what a caller that selects by hand (a test, a
    /// bench) and the classes that ship without a recorded measurement use.
    pub const fn new(op_index: u16, class: KernelClass) -> Self {
        Self {
            op_index,
            class,
            form: InputForm::LentBatch,
            min_rows: 1,
            width: 0,
        }
    }
}

/// The stages of a plan that get native code, in operator order. An empty plan never asks for a
/// compile.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NativePlan {
    /// The selected stages.
    pub entries: Box<[NativeStage]>,
}

impl NativePlan {
    /// Bytes the plan occupies on the heap, which a record counts in its memory.
    pub fn heap_bytes(&self) -> usize {
        core::mem::size_of_val(&*self.entries)
    }
}

/// The context table every native stage receives as its first argument (M:341-342): the helper
/// table of scalar element functions, the conversion callback of the walk class, and the
/// engine's selected primitive table. Generated code reads it only through fixed offsets.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct NativeCtx {
    /// The helper table of scalar element functions (`sagax_jit::HelperTable`).
    pub helpers: *const c_void,
    /// Convert one slot of the chunk being walked: `(convert_state, slot)`. The state is the
    /// opaque pointer of [`WalkArgs::convert`]; the callback converts every pending row of the
    /// slot and records a miss per row that fails.
    pub convert_slot: unsafe extern "C" fn(state: *mut c_void, slot: u32),
    /// The engine's selected primitive table, an opaque pointer owned by the engine; null until
    /// the engine installs one. No generated stage reads it today.
    pub primitives: *const c_void,
}

// SAFETY: the pointers refer to process-global tables that are immutable once built, and the
// callback is a plain function.
unsafe impl Send for NativeCtx {}
unsafe impl Sync for NativeCtx {}

/// Signature of a native stage entry point; `args` is the class's argument block.
pub type NativeStageFn = unsafe extern "C" fn(ctx: *const NativeCtx, args: *const c_void) -> u32;

/// Status of a native stage that completed.
pub const STATUS_OK: u32 = 0;

/// Where the bytes of a row entry sit, read once per chunk because `RowEntry` has no fixed C
/// layout: generated code reads `entries + row * stride + ptr_off` and `... + len_off`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowEntryAbi {
    /// Size of one entry in bytes.
    pub stride: usize,
    /// Offset of the data pointer of the key slice.
    pub key_ptr: u32,
    /// Offset of the length of the key slice.
    pub key_len: u32,
    /// Offset of the data pointer of the value slice.
    pub value_ptr: u32,
    /// Offset of the length of the value slice.
    pub value_len: u32,
}

impl RowEntryAbi {
    /// Probe the layout of [`RowEntry`] in this build.
    pub fn probe() -> Self {
        // A slice reference is two words; which one is the pointer is read off a probe slice.
        let probe: &[u8] = &[0u8; 3];
        // SAFETY: `&[u8]` is two machine words; the transmute only reads them.
        let words: [usize; 2] = unsafe { core::mem::transmute::<&[u8], [usize; 2]>(probe) };
        let (p, l) = if words[0] == probe.as_ptr() as usize {
            (0usize, core::mem::size_of::<usize>())
        } else {
            (core::mem::size_of::<usize>(), 0usize)
        };
        let key = core::mem::offset_of!(RowEntry<'static>, key);
        let value = core::mem::offset_of!(RowEntry<'static>, value);
        Self {
            stride: core::mem::size_of::<RowEntry<'static>>(),
            key_ptr: (key + p) as u32,
            key_len: (key + l) as u32,
            value_ptr: (value + p) as u32,
            value_len: (value + l) as u32,
        }
    }
}

/// How a row is cut into fields, with the parameters generated code bakes in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WalkFraming {
    /// `DFV\x01` document: parts carry names, first occurrence of a name wins.
    Dfv1,
    /// Tagged part list: the last occurrence of a tag wins.
    Tagged {
        /// Magic bytes every row starts with, empty for none.
        magic: Vec<u8>,
        /// Whether each part carries a priority varint.
        has_priority: bool,
        /// Whether each part carries a UTF-8 name.
        has_name: bool,
    },
    /// Presence bitmap of `bitmap` bytes, then the present fields in declared order.
    Fixed {
        /// Bytes of the presence bitmap.
        bitmap: usize,
    },
    /// Declared fields back to back.
    Key,
}

/// What identifies a slot's field inside a row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WalkSlotKey {
    /// DFV1 part name.
    Name(Vec<u8>),
    /// Tagged part wire tag.
    Tag(u32),
    /// Declared position in a fixed or key tuple.
    Position(u32),
}

/// The part of a decode program a `LayoutWalk` generator reads: plain data, built once per
/// program by `DecodeProgram::walk_shape`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WalkShape {
    /// Framing of the layout.
    pub framing: WalkFraming,
    /// Whether rows are framed from the storage key instead of the value.
    pub use_key: bool,
    /// The key of each slot, in slot order.
    pub slots: Vec<WalkSlotKey>,
    /// Slots `[..stage1]` belong to the first decode stage, the rest to the second.
    pub stage1: usize,
    /// Declared fields of the layout.
    pub n_fields: usize,
    /// One past the largest wanted position of a fixed or key tuple, 0 for another framing.
    pub walk_limit: usize,
    /// Encoding of each declared field up to `walk_limit` (fixed and key tuples).
    pub stream: Vec<FieldEncoding>,
    /// `(declared position, slot)` pairs of a fixed or key tuple, sorted.
    pub by_pos: Vec<(u32, u32)>,
}

/// Argument block of a `LayoutWalk` stage. Every pointer refers to the run's slot table and
/// page for the duration of the call; the stage writes only through the output pointers.
#[repr(C)]
pub struct WalkArgs {
    /// First row entry of the page.
    pub entries: *const u8,
    /// Rows in the page.
    pub entry_count: usize,
    /// Layout of an entry (see [`RowEntryAbi`]), for the slice the program frames.
    pub stride: usize,
    /// Offset of the data pointer of the framed slice inside an entry.
    pub raw_ptr_off: usize,
    /// Offset of the length of the framed slice inside an entry.
    pub raw_len_off: usize,
    /// Which rows the stage works on: 0 every row, 1 or 2 the rows of `sel` (dense or at their
    /// own page row). Only 0 differs from the others, which index `sel`.
    pub target: u32,
    /// Which stage runs: 0 frames every row and converts the first-stage slots, 1 converts the
    /// second-stage slots.
    pub stage: u32,
    /// Leading selection positions that are valid.
    pub valid: usize,
    /// Selected physical rows (`u16`), read when `target` is not 0.
    pub sel: *const u16,
    /// Rows of the slot table: the column stride of `start`, `end` and `kind`.
    pub rows: usize,
    /// Slot table output: first byte of each slot of each row (`slot * rows + row`).
    pub start: *mut u32,
    /// Slot table output: one past the last byte.
    pub end: *mut u32,
    /// Slot table output: part kind.
    pub kind: *mut u8,
    /// Row state output, one `RowState` byte per row.
    pub row_state: *mut u8,
    /// Miss reason output, one byte per row (see `layout::WALK_MISSES`).
    pub reason: *mut u8,
    /// Miss argument output, one byte per row.
    pub reason_arg: *mut u8,
    /// Opaque pointer handed to [`NativeCtx::convert_slot`].
    pub convert: *mut c_void,
}

/// What kind of column a filter part reads and compares.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PartKind {
    /// `i64` or timestamp column against an `i64` word.
    Int64 = 0,
    /// `f64` column against the bits of an `f64`, by the canonical total order.
    Float64 = 1,
    /// One-byte boolean column.
    Bool = 2,
    /// String column of 16-byte views against a view.
    String = 3,
    /// Bytes column of 16-byte views against a view.
    Bytes = 4,
}

/// The comparison of a filter part.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PartOp {
    /// Equal.
    Eq = 0,
    /// Not equal.
    Ne = 1,
    /// Less than.
    Lt = 2,
    /// Less than or equal.
    Le = 3,
    /// Greater than.
    Gt = 4,
    /// Greater than or equal.
    Ge = 5,
}

/// One part of a filter stage: `column op parameter`. A null cell fails the part.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FilterPart {
    /// Column index in [`FilterArgs::cols`] and [`FilterArgs::valids`].
    pub col: u16,
    /// Parameter index in [`FilterArgs::params`].
    pub param: u16,
    /// Column and parameter representation.
    pub kind: PartKind,
    /// Comparison.
    pub op: PartOp,
}

/// The parts of a filter stage a `FilterLoop` generator reads, in plan order (the position of a
/// part here is its id; the order parts run in is a run-time argument).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FilterShape {
    /// The parts, none of which can fail: a part is a comparison, so a row either passes or
    /// leaves at it and no part reports an error.
    pub parts: Vec<FilterPart>,
}

/// Selection is every row of the domain (`0..rows`).
pub const FORM_FLAT: u32 = 0;
/// Selection is a list of `u16` rows.
pub const FORM_INDICES: u32 = 1;
/// Selection is a dense LSB-first bitmap of `u64` words over `0..rows`.
pub const FORM_BITMAP: u32 = 2;

/// Argument block of a `FilterLoop` stage. Pointers refer to the run's chunk and scratch for the
/// duration of the call.
#[repr(C)]
pub struct FilterArgs {
    /// Data pointer per column: `i64`/`f64` words, bytes, or 16-byte views.
    pub cols: *const *const u8,
    /// Validity per column: `[bytes pointer, bit offset of row 0]`, a null pointer for all valid.
    pub valids: *const [usize; 2],
    /// Parameter words: the value, or the address of a view for a string or bytes part.
    pub params: *const u64,
    /// Part ids in the order the run wants them evaluated.
    pub order: *const u32,
    /// Parts in `order`.
    pub order_len: usize,
    /// Rows of the chunk (the selection domain).
    pub rows: usize,
    /// Form of the selection read: one of the `FORM_*` constants.
    pub in_form: u32,
    /// Form of the selection written: [`FORM_INDICES`] or [`FORM_BITMAP`].
    pub out_form: u32,
    /// Rows of the selection read (positions of an index list, rows of a flat selection).
    pub in_count: usize,
    /// The selection read: `*const u16` or `*const u64`, unread for a flat one.
    pub in_ptr: *const u8,
    /// The selection written: `*mut u16` with room for `rows` entries, or `*mut u64` with
    /// `rows.div_ceil(64)` words (the stage clears them first).
    pub out_ptr: *mut u8,
    /// Receives the number of rows kept.
    pub out_count: *mut usize,
    /// Scratch of `order_len + 1` words the stage clears and uses as its leave histogram.
    pub hist: *mut u64,
    /// Per part id: rows dropped at the part, added to.
    pub drops: *mut u64,
    /// Per part id: rows that reached the part, added to.
    pub evals: *mut u64,
}

/// The type of a key column as a `KeyLoop` generator reads it. Only fixed-width columns and
/// string or bytes views are eligible; a Null, Json, List, Tuple or FixedVector key column keeps
/// the interpreter's scalar hash and its stage has no entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum KeyKind {
    /// `i64` column.
    Int64 = 0,
    /// Timestamp column of `i64` words: it hashes as its `i64` and equals only a timestamp.
    Timestamp = 1,
    /// `f64` column: hashed and compared as `hash_f64` and `total_cmp` do.
    Float64 = 2,
    /// One-byte boolean column.
    Bool = 3,
    /// String column of 16-byte views.
    String = 4,
    /// Bytes column of 16-byte views.
    Bytes = 5,
}

/// The key columns a `KeyLoop` generator reads: one kind per column, in key order. The hash of a
/// row mixes the columns in this order; the equality of a pair compares `cols[i]` of the probe
/// row with `build_cols[i]` of the build row.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct KeyShape {
    /// Kind of each key column of the side whose rows are hashed (the probe or the build side).
    pub cols: Vec<KeyKind>,
    /// Kind of each key column of the build side, for the equality; the same length as `cols`.
    /// Two kinds are equal when the same or when one is Int64 and the other Float64; any other
    /// pair never matches, as `total_cmp` orders them by type.
    pub build_cols: Vec<KeyKind>,
}

impl KeyShape {
    /// A shape whose two sides have the same column kinds.
    pub fn same_sides(cols: Vec<KeyKind>) -> Self {
        Self {
            build_cols: cols.clone(),
            cols,
        }
    }
}

/// [`KeyArgs::mode`]: write the hash of every selected row.
pub const KEY_MODE_HASH: u32 = 0;
/// [`KeyArgs::mode`]: compare the key of each (probe row, build row) pair.
pub const KEY_MODE_EQ: u32 = 1;

/// Argument block of a `KeyLoop` stage. Pointers refer to the run's chunks and scratch for the
/// duration of the call. The fields of the mode that is not run are not read.
#[repr(C)]
pub struct KeyArgs {
    /// [`KEY_MODE_HASH`] or [`KEY_MODE_EQ`].
    pub mode: u32,
    /// Hash mode: form of the selection read, one of the `FORM_*` constants.
    pub in_form: u32,
    /// Equality mode: nonzero when a NULL key cell equals another NULL (a group by), zero when a
    /// NULL never matches (a join).
    pub null_equal: u32,
    /// Keeps the next field aligned; zero.
    pub reserved: u32,
    /// Data pointer per key column of the probe side: words, bytes, or 16-byte views.
    pub cols: *const *const u8,
    /// Validity per key column of the probe side: `[bytes pointer, bit offset of row 0]`, a null
    /// pointer for all valid.
    pub valids: *const [usize; 2],
    /// Rows of the probe-side columns (the domain of the selection and of the hash array).
    pub rows: usize,
    /// Hash mode: rows of the selection read (positions of an index list, rows of a flat one).
    pub in_count: usize,
    /// Hash mode: the selection read, `*const u16` or `*const u64`, unread for a flat one.
    pub in_ptr: *const u8,
    /// Hash mode: the hash array of `rows` words; each selected row is set to its hash, the others
    /// are not written.
    pub hashes: *mut u64,
    /// Equality mode: data pointer per key column of the build side.
    pub build_cols: *const *const u8,
    /// Equality mode: validity per key column of the build side.
    pub build_valids: *const [usize; 2],
    /// Equality mode: rows of the build-side columns.
    pub build_rows: usize,
    /// Equality mode: number of (probe row, build row) pairs.
    pub pairs: usize,
    /// Equality mode: the probe row of each pair.
    pub probe_idx: *const u32,
    /// Equality mode: the build row of each pair.
    pub build_idx: *const u32,
    /// Equality mode: one byte per pair, 1 when the keys match and 0 otherwise.
    pub matches: *mut u8,
}
