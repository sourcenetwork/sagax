# SUMMARY elhage-2025-cpython-tail-call
Source: ../sources/elhage-2025-cpython-tail-call.md

- Claim: The headline 10-15% speedup reported for CPython's tail-call interpreter was mostly a compiler regression in LLVM 19 being worked around; the real gain is a few percent.
- Method: Rebuild of CPython with clang 18 and 19 with and without tail calls; pyperformance on Raptor Lake and Apple M1; disassembly counts of indirect jumps.
- Result: Raptor Lake: clang 19 computed-goto build 1.09x slower than clang 18; tail-call build 1.03x faster than clang 18. M1: tail calls 1.00x. LLVM 19 tail duplication bug left 3 indirect jumps instead of 332. Dispatch replication worth about 2%.
- Evidence tier: 3 (careful community benchmark; confirmed by CPython maintainers)
- Performance: Tail-call dispatch: low single-digit percent over a well-compiled switch or computed goto.
- Correctness: Not affected; the risk is silent compiler changes to dispatch code.
- Relevance: Removes the main argument for waiting on Rust `become`. For a vectorized interpreter dispatch is amortized over a vector, so even this few percent shrinks further. Practical lesson: check the emitted dispatch loop (count indirect jumps) in CI when the compiler changes.
