https://arxiv.org/abs/2505.22610

Schwarz, Kamm, Engelke. "TPDE: A Fast Adaptable Compiler Back-End Framework". arXiv 2505.22610 v1 (2025), listed at CGO 2026. Code: https://github.com/tpde2/tpde (Apache-2.0 with LLVM exception).

Design (Sec. 1, 3): single-pass code generation including register allocation, adapting to any SSA IR through an IR adapter; instruction "snippets" written in a high-level form and turned into encoders at build time.

LLVM-IR back end, SPECint 2017 (Sec. 5.2, LLVM 19.1.3; x86-64 machine as Sec. 5.2, AArch64 Apple M1)
- Unoptimized IR (Fig. 5a): 8-24x faster than LLVM -O0; geomean 12.15x (x86-64), 18.96x (AArch64).
- Run time (Fig. 5b): "similar performance to LLVM (+-9%)".
- Copy-and-patch comparison (Sec. 5.2.2): copy-and-patch is geomean 18.6x faster than LLVM -O0 at compile, but its code is "geomean: 2.38x slowdown" and 4.44x larger (Fig. 7 text), "due to the huge amount of moves and spills caused by fixed registers used by the templates and the lack of a liveness analysis".
- Optimized IR (Fig. 8, Sec. 5.2.3): compile 85.8x/80.0x faster than LLVM -O1; code slower than LLVM -O1 by geomean 1.54x (x86-64), 1.77x (AArch64).
- Code size +43% (x86-64), +49% (AArch64) vs LLVM -O0 (Fig. 7).

Cranelift IR back end in Wasmtime (Sec. 6.2, Fig. 9; Sightglass default benchmarks plus PolyBench; Cranelift without IR optimizations)
- Compile: TPDE 4.27x faster than Cranelift (backtracking allocator), 2.68x faster than Cranelift with its fast (single-pass) allocator, 1.74x slower than Winch.
- 37% of TPDE's time goes to translating Wasm to CLIF.
- Run time: TPDE code 1.14x faster than Winch, 1.31x faster than Cranelift with the single-pass allocator, 1.64x slower than Cranelift with the backtracking allocator.
- Limitation: "the back-end currently does not support any vector operations" (Sec. 6.1.3).

Umbra IR back end (Sec. 7.2, Fig. 10; TPC-DS SF1, compile = code generation only, 20 repetitions)
| x86-64 | compile s | run s |
|---|---|---|
| LLVM-Opt | 16.193 | 0.615 |
| LLVM-O0 | 2.504 | 0.65 |
| TPDE-LLVM | 0.29 | 0.651 |
| TPDE (Umbra IR) | 0.087 | 0.652 |
| DirectEmit | 0.11 | 0.644 |
- AArch64: TPDE 0.067 s compile vs DirectEmit 0.069 s; run 1.055 s vs 1.024 s.
- Code size: TPDE Umbra back end 3.6k lines (1.6k target specific, both arches) vs DirectEmit 11k lines (Sec. 7.1.3).
- "we can simply hardcode addresses of symbols into the generated code" (Sec. 7.1.2): the Umbra back end is JIT-only and not position independent.

Targets: ELF x86-64 and AArch64 (Armv8.1) per README; C++.

Relevance flag: TPDE is C++; no Rust binding was found in this search. Its CLIF adapter shows a single-pass back end can sit under Cranelift IR, but without vectors.
