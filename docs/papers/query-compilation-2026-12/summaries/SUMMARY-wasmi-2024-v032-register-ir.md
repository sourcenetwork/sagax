# SUMMARY wasmi-2024-v032-register-ir
Source: ../sources/wasmi-2024-v032-register-ir.md

- Claim: Translating stack bytecode into a register-based IR makes a Rust interpreter much faster, with plain `match` dispatch.
- Method: Maintainer benchmarks of wasmi v0.31 (stack) vs v0.32 (register IR) on Coremark and other workloads across CPUs, against Wasm3 and others.
- Result: Up to 5x faster execution; Coremark on Epyc rose from 657 to 1457. Wasm3 (C, tail-call threaded) still faster on most machines except Epyc. Not verified (Zulip): Cranelift 0.018 s, wasmi 0.35 s, Pulley 0.5 s on one workload.
- Evidence tier: 2
- Performance: Register IR is the large lever; dispatch technique is the smaller one.
- Correctness: Translation cost grows; lazy translation used to bound start-up.
- Relevance: Supports the plan's register bytecode choice for the per-row parts (expression trees, decode). In a vectorized interpreter each instruction already does a vector of work, so the register-vs-stack gain is smaller than wasmi's scalar case, but register form also makes fusion and the Cranelift lowering simpler.
