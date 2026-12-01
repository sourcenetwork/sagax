https://db.in.tum.de/~leis/papers/adaptiveexecution.pdf

Kohn, Leis, Neumann. "Adaptive Execution of Compiled Queries". ICDE 2018, pp. 197-208. System: HyPer, LLVM 3.8, AMD Ryzen 7 1700X 8 cores (Sec. V).

Motivation (Sec. I, II)
- A catalog query runs in under 1 ms but LLVM (optimized) takes 54 ms to compile it: "98% of the time will be wasted on compilation".
- Largest TPC-H query compiles in 146 ms, largest TPC-DS in 911 ms (Sec. II-B).
- LLVM's built-in IR interpreter is "over 800 times slower than the corresponding machine code" (Sec. IV).

Mechanism (Sec. III)
- Every pipeline starts in a bytecode interpreter on all threads. A handle per worker function holds bytecode or a machine-code pointer; switching "only needs to set a function pointer"; no work is lost because all modes run the same instructions over the same state (Fig. 5).
- Decision (Fig. 7, "extrapolatePipelineDurations"): from the measured interpreted tuple rate r0, the remaining tuples n and active workers w, compare t0 = n/r0/w against t1 = c1 + max(n - (w-1)*r0*c1, 0)/r1/w (unoptimized) and t2 likewise (optimized); r1, r2 from empirical speedups; c1, c2 from a near-linear model of compile time in LLVM instruction count (Fig. 6, 300 to 19,000 instructions).
- First evaluation delayed by 1 ms, then re-evaluated after every morsel by a single thread.
- Compilation runs on one worker thread while others continue interpreting.

Results
- Table I (ms, TPC-H): bytecode generation always under 2 ms (max 1.2 ms); unoptimized compile max 23 ms; optimized max 149 ms; codegen (LLVM IR) max 1.5 ms.
- Table II (TPC-H SF1 geomean ms, 1 thread): bytecode 232, unoptimized 60, optimized 46; 8 threads: 45 / 15 / 12. Text: interpreter "3.6 times slower than unoptimized machine code and 5.0 times slower than optimized", "2.1 times faster than PostgreSQL".
- Fig. 13: over SF 0.01 to 30, adaptive matches the best static choice; at SF 0.01 and 0.1 it never compiles.
- Fig. 14 (Q11, SF1, 4 threads): adaptive compiles 2 of 7 pipelines and finishes 10%, 40%, 80% faster than unoptimized, bytecode and optimized.
- Fig. 15 (very large generated queries, up to 160,000 instructions): optimized compile exceeds 4 s already at 10,000 instructions; unoptimized needs 4.4 s for the largest; the interpreter runs the largest query in 0.9 s total.

Stated limits (Sec. V-E, VI)
- The linear compile-time model was fit on TPC-H/TPC-DS and does not hold for machine-generated queries.
- On plan caching: "plan caching, like explicit prepared statements, cannot hide the compilation time of the first incoming query", and recurring queries "are often not exactly the same, but, e.g., differ by the selection" constants.

Critique (mine): the decision needs a known remaining tuple count n per pipeline (a scan of a known relation). A streaming or paged source with unknown size does not give n.
