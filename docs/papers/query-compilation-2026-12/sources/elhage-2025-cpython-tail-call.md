https://blog.nelhage.com/post/cpython-tail-call/

Nelson Elhage. "Performance of the Python 3.14 tail-call interpreter". Blog, 2025. Read 2026-12-01. Cross-checked against Ken Jin's correction posts (https://fidget-spinner.github.io/posts/apology-tail-call.html, not opened; summarized by search result only).

Load-bearing facts (pyperformance, relative to a clang 18 computed-goto build; LTO and PGO; i5-13500 Raptor Lake and Apple M1):
- Raptor Lake: clang19 1.09x slower; clang19 with tail-duplication threshold raised 1.01x faster; clang19 tail-call interpreter 1.03x faster; gcc 1.02x faster.
- M1: clang19 1.12x slower; clang19.taildup 1.02x slower; clang19 tail-call 1.00x.
- The initially announced 10-15% gain came mostly from an LLVM 19 regression: tail duplication limits merged the dispatch jumps (indirect jumps in the binary: 332 with clang 18, 3 with clang 19). Fix: LLVM PR 114990; workaround -tail-dup-pred-size=5000.
- Switch without computed goto on clang 18 was 1.01x faster than with it: compilers can replicate dispatch from a plain switch.
- Author's estimate: dispatch replication is worth about 2% on modern predictors (earlier work 2-4%). Corrected tail-call gain about 1-5%.
- Conclusion: results depend heavily on compiler version and baseline.

Critique: a scalar bytecode interpreter (one dispatch per Python op). For a vectorized interpreter the dispatch is amortized over a vector, so even these small effects shrink further.
