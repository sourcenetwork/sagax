https://www.vldb.org/2026/Workshops/VLDB-Workshops-2026/ADMS/ADMS26_2.pdf

Ladner, Doellerer (CedarDB), Engelke, Jungmair. "Maintainable, Low-Latency and High-Quality Query Compilation with MLIR and TPDE". ADMS workshop at VLDB 2026. Workshop paper (shorter review than a full paper).

Facts read
- Abstract: "MLIR-based engines incur compilation latencies of 50-150 ms for typical analytical SQL queries, which dominate end-to-end latency on smaller datasets."
- The TPDE back end for MLIR "generates machine code up to 66x faster, even outperforming Hyper's compilation backend"; MLIR overhead reduced "by more than 2x" (abstract).
- Sec. 5 (Table 1 text): "MLIR-TPDE can generate code 16x to 19x faster than LLVM O0, while achieving execution speeds that typically fall between LLVM O0 and LLVM Opt."
- Compared systems: Hyper 0.0.22106, DuckDB 1.4.3, Umbra. Targets x86-64 and ARM.

Relevance: the 2026 state of the TUM/CedarDB line is a single-pass back end (TPDE) under a maintainable IR, plus LLVM for long-running queries. No Cranelift in the comparison. CedarDB authorship confirms the tier idea is in production use there, but no CedarDB-specific number was found.

Not verified: per-query compile latencies in Table 3 (not extracted).
