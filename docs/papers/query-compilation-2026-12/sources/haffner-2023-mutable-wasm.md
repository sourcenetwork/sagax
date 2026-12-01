https://bigdata.uni-saarland.de/publications/Haffner,%20Dittrich%20-%20A%20Simplified%20Architecture%20for%20Fast,%20Adaptive%20Compilation%20and%20Execution%20of%20SQL%20Queries%20@EDBT2023.pdf

Haffner, Dittrich. "A Simplified Architecture for Fast, Adaptive Compilation and Execution of SQL Queries". EDBT 2023 (arXiv 2104.15098). System: mutable, generating WebAssembly per query and running it in an embedded V8.

Mechanism
- The query plan is compiled to a Wasm module; V8 compiles it with Liftoff (baseline, single pass) first and tiers up hot functions to TurboFan (optimizing) in the background. The database reuses V8's adaptive tiering instead of building its own.
- Wasm has no standard library and no generics, so hash tables, sorting and other algorithms are generated per query, specialized to its types.
- Data access: host data is mapped ("rewired") into the module's 4 GiB linear memory with virtual-memory remapping, in 2 GiB chunks, so no copy. Footnote 3: structures that are not contiguous (such as indexes) cannot be mapped this way.
- Single threaded evaluation.

Results (as read)
- TurboFan compiles up to 6.6x faster than HyPer's optimizing LLVM path (Q1); Liftoff up to 7.4x faster than HyPer's non-optimizing compile (Q12).
- Execution competitive with HyPer and Umbra on the TPC-H queries evaluated, except Q14.

Critique
- The zero-copy path relies on an embedded V8 under the host's control, able to remap host pages into Wasm memory. A browser page cannot do that: a module there sees only its own linear memory (or a shared memory it imports).
- Single threaded, a subset of TPC-H; the comparison is end to end against other systems.

Relevance: shows Wasm-per-query is a viable compile target with a free two-tier JIT where a Wasm engine is present. For sagax's wasm32 build the question is whether generating a Wasm module per plan in the browser and instantiating it against the engine's own memory beats the vectorized interpreter; no source measured that.
