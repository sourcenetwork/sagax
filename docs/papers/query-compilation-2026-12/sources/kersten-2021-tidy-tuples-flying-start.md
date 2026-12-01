https://db.cit.tum.de/people/sites/kersten/Tidy%20Tuples%20and%20Flying%20Start%20Fast%20Compilation%20and%20Fast%20Execution%20of%20Relational%20Queries%20in%20Umbra.pdf

Kersten, Leis, Neumann. "Tidy Tuples and Flying Start: Fast Compilation and Fast Execution of Relational Queries in Umbra". VLDB Journal 30(5):883-905, 2021, doi 10.1007/s00778-020-00643-4. Read from the author manuscript; not checked against the final version.

Components: Tidy Tuples (single-pass code generator), Umbra IR (compact SSA IR, instructions in arrays), Flying Start (direct x86 emission, at most two passes, Sec. 4).

Table 2 (TPC-H SF 0.01, 1 thread, ms, geomean G)
- Umbra Flying Start: plan 0.25, codegen 0.20, x86 0.21, exec 0.50, total 1.24.
- HyPer bytecode interpreter: plan 0.26, codegen 0.60, bytecode 0.47, exec 3.33, total 5.06.
- DuckDB total 6.40; MonetDB 1.46; PostgreSQL 10.82.
- Text (Sec. 5.3): Umbra takes 0.66 ms to prepare on average vs 0.47 ms DuckDB and 0.53 ms MonetDB; HyPer 1.33 ms. "Flying Start is faster at x86 generation than HyPer at bytecode generation."

Table 3 (TPC-H SF1, 20 threads, geomean): Flying Start vs LLVM O3: "108x faster" compilation, "1.2x slower" execution.

Fig. 13: for a 2000-way self join (108,000 Umbra IR instructions, mostly in one function), LLVM takes on the order of 100+ s, LLVM FastISel seconds, Flying Start under 0.03 s (axes read from the figure; exact values not stated in text).

Fig. 15 ablation (Flying Start optimizations): stack reuse, register allocation, address calculation, branch fusion together cut cycles per tuple by up to 44% on the shown query (bar labels -42%, -43%, -44%).
Fig. 16: adding linear-scan allocation: -1% cycles on Q1 at +14% compile time on Q18 (as labelled).

Adaptive policy (Sec. 4.1): Umbra keeps adaptive execution (Kohn et al. 2018) but with two back ends only: Flying Start first, LLVM for long-running work. Flying Start replaces both of HyPer's low-latency options (bytecode and unoptimized LLVM).

Critique: x86-64 only at publication; Gruber et al. 2023 later ported the idea to AArch64 as a separate back end (FireARM). The engineering cost is a second hand-written code generator per architecture.
