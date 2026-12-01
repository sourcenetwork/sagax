https://home.cit.tum.de/~engelke/pubs/2403-cgo.pdf

Engelke, Schwarz. "Compile-Time Analysis of Compiler Frameworks for Query Compilation". CGO 2024, pp. 233-244, doi 10.1109/CGO57630.2024.10444856. Artifact: doi 10.5281/zenodo.10357363 (Umbra binaries, closed source).

Setup (Sec. I, "Benchmark System Specification"; Appendix B)
- Compile numbers are the sum over all TPC-DS queries = 6678 functions; mean of 20 runs.
- x86-64: Intel Xeon Gold 6338, 32 cores, 2.0 GHz, Linux 5.19. AArch64: Apple M1, 4 performance cores, Asahi Linux 6.2.
- Cranelift: "a recent development snapshot (commit 30297dd)" plus the authors' custom instructions (Sec. VI-C). LLVM commit 84a6a052. GCC 12.

Table III (TPC-DS SF=10, total compile s / total exec s)
| Back end | x86-64 comp | x86-64 exec | AArch64 comp | AArch64 exec |
|---|---|---|---|---|
| Interpreter | 0.03 | 15.40 | 0.02 | 64.55 |
| DirectEmit | 0.06 | 4.83 | n/a | n/a |
| Cranelift | 1.07 | 4.62 | 0.61 | 16.37 |
| LLVM-cheap | 1.63 | 5.23 | 0.74 | 19.45 |
| LLVM-opt | 11.36 | 4.12 | 5.86 | 12.88 |
| GCC | 48.88 | 4.28 | 41.64 | 13.99 |

Derived from Table III (my arithmetic, not stated by the authors):
- Cranelift compiles 1.52x faster than LLVM-cheap on x86-64 (1.63/1.07), 1.21x on AArch64 (0.74/0.61). The abstract's wording: "compiles just 20-35% faster".
- Cranelift compile is 17.8x DirectEmit on x86-64 (1.07/0.06). Abstract: single-pass "compiles code 16x faster than Cranelift at similar execution performance".
- Cranelift exec is 1.12x LLVM-opt on x86-64 (4.62/4.12), 1.27x on AArch64 (16.37/12.88). Cranelift exec beats LLVM-cheap on both.
- Interpreter exec is 3.3x Cranelift on x86-64 (15.40/4.62), 3.9x on AArch64. Interpreter is Umbra IR translated to register bytecode, not vectorized.

Cranelift specifics (Sec. VI)
- CIR types: integers 8 to 128 bits, f32/f64, "vector types of up to 512 bits", no pointer or aggregate types; "no intrinsics" (Sec. VI intro).
- "Cranelift can only compile one function at a time" (Sec. VI intro).
- Custom instructions added for run time (Table II, x86-64): crc32 gives +9% TPC-H mean, +19% TPC-DS mean; up to +50% (TPC-DS Q21). Arithmetic overflow instructions: up to +41% (TPC-H Q1). Overflow ops were merged upstream (Sec. VI-A).
- Problems (Sec. VI-B): the JIT wrapper "is currently not quite mature", "does not properly emit GOTs/PLTs, which can cause crashes during relocation if code or data pages are allocated too far away"; authors "needed to generate CIR that does not generate any PC-relative relocations, at the cost of less efficient code"; no unwind info from the JIT library, DWARF CFI generated manually; C++/Rust interop cost.
- Compile-time breakdown (Fig. 4, Sec. VI-C): IR generation about 8%; lowering prep 8%, instruction selection 12%; "the largest part of compilation is spent in the register allocator"; LLVM's allocator is "42% faster than Cranelift's"; allocator spends about 37% of its time on live ranges and bundle merging; about 6% in B-tree operations.

DirectEmit (Sec. VII)
- 6678 functions in 64 ms (Fig. 5). x86-64 only; AArch64 port "never merged due to the high maintenance effort". Does not support irreducible loops.

Tiering in Umbra (Sec. III-C)
- Starts each function on DirectEmit; "after a function is executed a few times" a "simple heuristic on the code size" decides whether to compile with LLVM-opt. Morsels make switching trivial.

When each back end wins (Sec. VIII, Fig. 7)
- TPC-H SF10: "DirectEmit is almost always the best choice, Cranelift just once". SF100: LLVM-opt beneficial for several queries.
- Example: Q17 LLVM-opt code is 38% faster than DirectEmit (0.93 s vs 1.29 s).

Caveats (Appendix F): results "strongly depend on the number of CPU cores, the core performance, memory latency, and memory bandwidth". 32 cores share one compile thread: fast execution shrinks the window in which compile time can pay back.
