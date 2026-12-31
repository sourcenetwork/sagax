//! Counting mode for `just bench-gate` (see `ci/bench_gate.py`).
//!
//! Outside the gate nothing here changes what a suite runs or prints. Under it, `SAGAX_BENCH_GATE`
//! names a plan file and each case is counted over a fixed number of iterations: Callgrind client
//! requests bracket the measured loop, so setup, warmup and other cases are left out, and a counting
//! allocator reads the allocations of the same loop.

use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicU64, Ordering};
use std::alloc::System;
use std::collections::HashMap;
use std::ffi::CString;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::sync::{LazyLock, Mutex};

/// Forwards to the system allocator and counts every request. A `realloc` is one allocation of
/// the new size, and `alloc_zeroed` and `realloc` go to their own system calls so that counting
/// does not change the work the program does.
pub struct CountingAlloc;

static ALLOCS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);

fn count(bytes: usize) {
    ALLOCS.fetch_add(1, Ordering::Relaxed);
    BYTES.fetch_add(bytes as u64, Ordering::Relaxed);
}

// SAFETY: every call is passed to `System` unchanged.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(layout.size());
        // SAFETY: the caller upholds `alloc`'s contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count(layout.size());
        // SAFETY: the caller upholds `alloc_zeroed`'s contract.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count(new_size);
        // SAFETY: the caller upholds `realloc`'s contract.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: the caller upholds `dealloc`'s contract.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[cfg(feature = "gate")]
#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

/// Allocations and allocated bytes so far. Stays at zero unless [`CountingAlloc`] is the global
/// allocator.
pub fn allocations() -> (u64, u64) {
    (
        ALLOCS.load(Ordering::Relaxed),
        BYTES.load(Ordering::Relaxed),
    )
}

/// Fixes the random seeds under the gate. Hashed structures, such as the IN-list tables, seed from
/// `RandomState`, and a different seed means different probe lengths: the same binary then differs
/// by over 20% from one run to the next. std calls a `getrandom` the program defines in place of the
/// system call, for this purpose (`library/std/src/sys/random/linux.rs`).
///
/// # Safety
/// `buf` must be valid for writes of `len` bytes, as for the C function.
#[cfg(all(feature = "gate", target_os = "linux"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn getrandom(buf: *mut u8, len: usize, flags: u32) -> isize {
    // `getenv` and nothing else from std: loading the plan builds a `HashMap`, which calls this.
    // SAFETY: the name ends in NUL.
    if unsafe { libc::getenv(c"SAGAX_BENCH_GATE".as_ptr()) }.is_null() {
        // SAFETY: the caller's arguments, passed on to the system call.
        return unsafe { libc::syscall(libc::SYS_getrandom, buf, len, flags) as isize };
    }
    // SAFETY: the caller gives `len` writable bytes.
    unsafe { core::ptr::write_bytes(buf, 0x5a, len) };
    len as isize
}

/// Valgrind client requests, written out so that building the benches needs no Valgrind headers.
mod callgrind {
    use std::ffi::CStr;

    const RUNNING_ON_VALGRIND: u64 = 0x1001;
    const BASE: u64 = ((b'C' as u64) << 24) | ((b'T' as u64) << 16);
    const ZERO_STATS: u64 = BASE + 1;
    const DUMP_STATS_AT: u64 = BASE + 3;
    const START_INSTRUMENTATION: u64 = BASE + 4;
    const STOP_INSTRUMENTATION: u64 = BASE + 5;

    /// The instruction sequence of `valgrind.h`; a processor runs it as a no-op.
    #[cfg(target_arch = "x86_64")]
    fn request(code: u64, argument: u64) -> u64 {
        let args: [u64; 6] = [code, argument, 0, 0, 0, 0];
        let result: u64;
        // SAFETY: the rotations of `rdi` add up to 128 bits and `rbx` is exchanged with itself, so
        // no register changes; Valgrind reads `args` and writes `rdx`.
        unsafe {
            core::arch::asm!(
                "rol rdi, 3",
                "rol rdi, 13",
                "rol rdi, 61",
                "rol rdi, 51",
                "xchg rbx, rbx",
                in("rax") args.as_ptr(),
                inout("rdx") 0u64 => result,
                options(nostack),
            );
        }
        result
    }

    #[cfg(not(target_arch = "x86_64"))]
    fn request(_code: u64, _argument: u64) -> u64 {
        0
    }

    pub fn running() -> bool {
        request(RUNNING_ON_VALGRIND, 0) != 0
    }

    /// Starts counting from zero.
    pub fn start() {
        request(START_INSTRUMENTATION, 0);
        request(ZERO_STATS, 0);
    }

    /// Writes what was counted since [`start`] under `label` and stops counting.
    pub fn stop(label: &CStr) {
        request(DUMP_STATS_AT, label.as_ptr() as u64);
        request(STOP_INSTRUMENTATION, 0);
    }
}

struct Plan {
    /// Report case names only, without Callgrind.
    list_only: bool,
    report: Mutex<File>,
    max_iterations: u64,
    /// Iteration counts set for the cases a pattern matches; the last match wins.
    iterations: Vec<(u64, String)>,
    excluded: Vec<String>,
    /// This process counts the cases whose position is `shard.0` modulo `shard.1`.
    shard: (u64, u64),
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    cases: u64,
    names: HashMap<String, u64>,
}

static PLAN: LazyLock<Option<Plan>> =
    LazyLock::new(|| std::env::var_os("SAGAX_BENCH_GATE").map(|path| load(path.as_ref())));

fn plan() -> Option<&'static Plan> {
    PLAN.as_ref()
}

/// Whether this process runs under the gate.
pub fn active() -> bool {
    plan().is_some()
}

fn load(path: &std::path::Path) -> Plan {
    let text = std::fs::read_to_string(path).expect("read the gate plan");
    let mut list_only = None;
    let mut report = None;
    let mut max_iterations = None;
    let mut iterations = Vec::new();
    let mut excluded = Vec::new();
    let mut shard = (0, 1);
    let number = |s: &str| s.parse::<u64>().expect("a number in the gate plan");
    for line in text.lines() {
        let (key, value) = line.split_once(' ').expect("`key value` in the gate plan");
        match key {
            "mode" => list_only = Some(value == "list"),
            "report" => {
                report = Some(
                    OpenOptions::new()
                        .create(true)
                        .truncate(true)
                        .write(true)
                        .open(value)
                        .expect("open the gate report"),
                );
            }
            "max_iterations" => max_iterations = Some(number(value)),
            "iterations" => {
                let (n, pattern) = value.split_once(' ').expect("`iterations n pattern`");
                iterations.push((number(n), pattern.to_owned()));
            }
            "exclude" => excluded.push(value.to_owned()),
            "shard" => {
                let (i, n) = value.split_once(' ').expect("`shard index count`");
                shard = (number(i), number(n));
            }
            other => panic!("unknown key {other} in the gate plan"),
        }
    }
    let list_only = list_only.expect("a mode in the gate plan");
    assert!(
        list_only || cfg!(feature = "gate"),
        "build the benches with `--features gate`, or no allocation is counted"
    );
    assert!(
        list_only || callgrind::running(),
        "the gate counts under Callgrind on x86_64"
    );
    Plan {
        list_only,
        report: Mutex::new(report.expect("a report path in the gate plan")),
        max_iterations: max_iterations.expect("max_iterations in the gate plan"),
        iterations,
        excluded,
        shard,
        state: Mutex::new(State::default()),
    }
}

/// Whether `name` matches `pattern`, where `*` stands for any run of characters. The same rule as
/// `matches_pattern` in `ci/bench_gate.py`.
fn matches(pattern: &str, name: &str) -> bool {
    let mut parts = pattern.split('*');
    let head = parts.next().unwrap_or_default();
    let Some(mut rest) = name.strip_prefix(head) else {
        return false;
    };
    let Some(tail) = parts.next_back() else {
        return rest.is_empty();
    };
    for part in parts {
        let Some(at) = rest.find(part) else {
            return false;
        };
        rest = &rest[at + part.len()..];
    }
    rest.ends_with(tail)
}

impl Plan {
    fn line(&self, line: core::fmt::Arguments<'_>) {
        let mut report = self.report.lock().expect("gate report");
        writeln!(report, "{line}").expect("write the gate report");
    }

    fn excludes(&self, name: &str) -> bool {
        self.excluded.iter().any(|p| matches(p, name))
    }
}

/// Whether the config excludes `name`, for work that is not a counted case, such as a threaded
/// section or the setup check of an excluded line. Always false outside the gate.
pub fn excluded(name: &str) -> bool {
    let Some(plan) = plan() else { return false };
    let excluded = plan.excludes(name);
    if excluded {
        plan.line(format_args!("excluded\t{name}"));
    }
    excluded
}

/// A case to run.
pub struct Case(Option<(&'static Plan, String)>);

/// The case `name`, or `None` when the gate leaves it out: excluded by the config, or counted by
/// another shard.
pub fn claim(name: &str) -> Option<Case> {
    let Some(plan) = plan() else {
        return Some(Case(None));
    };
    if excluded(name) {
        return None;
    }
    let mut state = plan.state.lock().expect("gate state");
    let position = state.cases;
    state.cases += 1;
    // A repeated name, as two requested CPU tiers that resolve to one, gets a number.
    let seen = state.names.entry(name.to_owned()).or_insert(0);
    *seen += 1;
    let label = match *seen {
        1 => name.to_owned(),
        n => format!("{name}#{n}"),
    };
    (position % plan.shard.1 == plan.shard.0).then_some(Case(Some((plan, label))))
}

impl Case {
    /// Runs `body`, which must do the case's work the number of times it is given, and returns the
    /// allocations and bytes it made. Outside the gate it runs `declared` times; under it, a fixed
    /// count of at most `max_iterations`, and the run is counted.
    pub fn measure(self, declared: u64, body: impl FnOnce(u64)) -> (u64, u64) {
        let Some((plan, name)) = self.0 else {
            let before = allocations();
            body(declared);
            return since(before);
        };
        if plan.list_only {
            plan.line(format_args!("case\t{name}\t0\t0\t0"));
            return (0, 0);
        }
        let iterations = plan
            .iterations
            .iter()
            .rev()
            .find(|(_, pattern)| matches(pattern, &name))
            .map_or(declared.min(plan.max_iterations), |(n, _)| *n)
            .max(1);
        let label = CString::new(name.as_str()).expect("a case name without NUL");
        let before = allocations();
        callgrind::start();
        body(iterations);
        callgrind::stop(&label);
        let (allocs, bytes) = since(before);
        plan.line(format_args!(
            "case\t{name}\t{iterations}\t{allocs}\t{bytes}"
        ));
        (allocs, bytes)
    }
}

fn since((allocs, bytes): (u64, u64)) -> (u64, u64) {
    let (allocs_now, bytes_now) = allocations();
    (allocs_now - allocs, bytes_now - bytes)
}
