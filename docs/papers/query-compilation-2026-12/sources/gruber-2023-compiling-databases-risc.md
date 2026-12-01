https://db.cit.tum.de/~gruber/p791-gruber.pdf

Gruber, Bandle, Engelke, Neumann, Giceva. "Bringing Compiling Databases to RISC Architectures". PVLDB 16(6):1222-1234, 2023, doi 10.14778/3583140.3583142.

Subject: porting Umbra to AArch64; FireARM is a direct-emit back end for ARM, the counterpart of Flying Start.

Back ends compared (Sec. 5.1): Interpreted (Umbra IR to bytecode, "similar to systems like SQLite"), FireARM / Flying Start, LLVM (latency-optimized, FastISel), LLVM opt (SelectionDAG), C (GCC 11.1). LLVM 14. Code generation single threaded; execution uses all threads.

Latency (Sec. 5.2, Fig. 6)
- FireARM and Flying Start "have latencies in the same order of magnitude as the VM back-end while generating native machine code instead of bytecode".
- Latency-optimized LLVM is "around 2.7x larger" than FireARM/Flying Start on all systems.
- Throughput-optimized LLVM adds about 2.8x (ARM) and 2.6x (x86-64) on top of that.
- C back end: 20 to 500 ms, "more than 100x" FireARM/Flying Start.
- Weak single-core ARM parts (ThunderX2, Graviton 2, Raspberry Pi) raise compile latency; Apple M1 and Graviton 3 are comparable to x86-64.

Throughput (Sec. 5.3)
- Direct-emit back ends reach about the fast-LLVM throughput; "The throughput of the VM back-end is around 2.6x lower and therefore rarely worth using."
- Table 3 (SF5, average over TPC-H): Ryzen 4750U DuckDB 0.65 s vs LLVM 0.11 s vs Flying Start 0.10 s; Apple M1 DuckDB 0.36 s vs FireARM 0.09 s. Text: FireARM up to 8x faster than DuckDB on ARM; Flying Start up to 12x on x86-64.

Lines of code per back end (table at end of Sec. 5): Interpreted 2639, C 1700, LLVM 2335 (FireARM and Flying Start counts not captured in my read).

AArch64 challenges (Sec. 4.2): immediate offsets that do not fit the encoding; small (8/16-bit) arithmetic with overflow must be promoted to 32-bit, less efficient than on x86-64.

Critique: the DuckDB comparison is system against system (storage, planner, operators differ), not interpreter design against compiled code. Kersten et al. 2018 measured the paradigms inside one test system and found much smaller gaps.
