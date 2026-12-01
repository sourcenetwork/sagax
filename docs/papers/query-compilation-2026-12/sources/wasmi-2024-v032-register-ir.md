https://wasmi-labs.github.io/blog/posts/wasmi-v0.32

Robin Freyler (wasmi maintainer). "Wasmi v0.32: New Execution Engine". Blog, 2024. Read 2026-12-01.

Load-bearing facts:
- Switch from a stack-based to a register-based IR: execution "by a factor of up to 5" faster. Coremark scores v0.31 -> v0.32: Epyc 7763 657 -> 1457; Threadripper 3990x 944 -> 1779; Apple M2 Pro 884 -> 1577; i7 14700K 1759 -> 2979. Recursive fibonacci: no significant change.
- Dispatch is a plain loop-switch (match) in Rust; tail-call dispatch was considered and set aside.
- Wasm3 (a C interpreter built on tail-calling threaded code) Coremark on the same machines: 1309, 1999, 2931, 3831; wasmi beats it only on the Epyc.
- Register IR costs more to translate than a stack IR ("Translation can be costly"); lazy translation modes added; validation is 20-40% of startup.

Supplementary, community (tier 3, Bytecode Alliance Zulip, April 2025, Wasmtime 31 / wasmi 0.44, from search summary, thread not opened): one microbenchmark Cranelift about 0.018 s vs wasmi 0.35 s vs Pulley 0.5 s; the wasmi maintainer notes release-profile settings (fat LTO, one codegen unit) change results by up to 50%. Not verified.

Critique: scalar interpreters, one dispatch per wasm instruction; their 10-20x gap to a JIT does not transfer to a vectorized interpreter, whose dispatch is amortized.
