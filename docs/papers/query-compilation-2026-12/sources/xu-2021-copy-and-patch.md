https://sillycross.github.io/assets/copy-and-patch.pdf

Xu, Kjolstad. "Copy-and-Patch Compilation: A Fast Compilation Algorithm for High-Level Languages and Bytecode". PACMPL 5 (OOPSLA), Article 136, 2021, doi 10.1145/3485513. Also arXiv 2011.13127. Code: PochiVM.

Mechanism (Sec. 2, 3)
- A stencil library of pre-compiled binary snippets with holes; at run time code is copied and holes patched (literals, stack offsets, jump targets).
- Stencils are C++ templates compiled by Clang/LLVM at library build time; the library builder extracts holes from object-file relocations (Sec. 3, 5). Uses tail calls and the GHC calling convention in continuation-passing style (Sec. 3).
- Footnote 1 / Sec. 3: WebAssembly compiler uses 1666 stencils (35 kB); the high-level language uses 98,831 stencils (17.5 MB). Variants form a Cartesian product of configurations (operand in register or stack, literal or not).

Results
- Abstract: on TPC-H, code generation "two orders of magnitude faster than LLVM -O0 and three orders of magnitude faster than higher optimization levels"; code runs "an order of magnitude faster than interpretation and 14% faster than LLVM -O0".
- Fig. 24 (8 TPC-H queries): up to 276x faster than -O0, up to 1435x faster than higher levels; code 22% slower than -O1, 25% slower than -O2, 24% slower than -O3.
- Wasm: compiles 4.9-6.5x faster than V8 Liftoff, code 39-63% faster than Liftoff (abstract, Fig. 2).
- Fig. 25: the AST interpreter has "less than half the startup delay of C&P", and C&P runs an order of magnitude faster.

Hidden assumptions (Sec. 7.3, my reading)
- Only 8 TPC-H queries "whose execution plans follow directly from the query text"; hand-coded plans; 600 lines of query compiler; single threaded prototype.
- The "interpreter" baseline is the authors' own tuple-at-a-time AST interpreter (about 1.5x faster than Peloton's, Sec. 7.1), not a vectorized interpreter.
- x86-64 is the evaluated target. Portability is claimed through Clang, but stencils must be built per target with a Clang/LLVM toolchain.

Critique from other sources
- TPDE paper (Schwarz et al. 2025, Sec. 5.2.2): on SPECint, a copy-and-patch LLVM-IR compiler produced code with a geomean 2.38x slowdown vs LLVM -O0 and 4.44x larger code, from fixed template registers and no liveness analysis. The 14%-better-than-O0 result above came from a DSL designed for stencils, not from general IR.
- CPython (PEP 744 and follow-ups): the copy-and-patch JIT was "often slower than the interpreter" in 3.13 and 3.14.
