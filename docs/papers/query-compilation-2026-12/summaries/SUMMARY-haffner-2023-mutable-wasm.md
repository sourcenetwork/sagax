Claim: Compiling queries to WebAssembly and reusing V8's Liftoff/TurboFan tiering gives fast, adaptive compilation with little engineering.
Method: mutable with embedded V8 on TPC-H queries, compared with HyPer and Umbra; single threaded.
Result: TurboFan compiles up to 6.6x faster than HyPer's optimizing LLVM (Q1); Liftoff up to 7.4x faster than HyPer's non-optimizing path (Q12); execution competitive except Q14.
Evidence tier: 1
Performance: Good latency from an off-the-shelf two-tier JIT.
Correctness: Zero-copy depends on remapping host memory into Wasm memory, possible only with an embedded engine; non-contiguous structures cannot be mapped.
Relevance: Medium for the wasm32 build: a per-plan Wasm module could give the browser a compiled tier, but only if it can work on the engine's own memory without copying. Unmeasured.
