https://yimingqiao.github.io/files/data-chunk-compaction-sigmod25.pdf

Qiao, Zhang (Tsinghua). "Data Chunk Compaction in Vectorized Execution". SIGMOD 2025 (DOI 10.1145/3709676; the PDF header says SIGMOD'24, ACM record says 2025). Read from the PDF, 2026-12-01. DuckDB page: https://duckdb.org/science/data-chunk-compaction (not opened).

Load-bearing facts:
- Sec 1 / Fig 1: in DuckDB on the Join Order Benchmark, 39% of data chunks leaving a hash join have a chunk-reducing factor of 2048, i.e. contain one row (default chunk size 2048). Filters and hash joins are the chunk-reducing operators.
- Sec 1: with the paper's compaction (a learned, run-time adjusted threshold, plus "logical compaction" that avoids moving data in hash join probes), end-to-end speedups of 11.8% (JOB), 6.1% (TPC-DS) and 4.6% (TPC-H); up to 63% for queries whose joins reduce chunks heavily.
- Sec 5: learning compaction 1.76x faster than binary compaction in a microbenchmark; up to 3x for the most efficient method vs binary compaction.
- The DuckDB page (search summary, not opened) states logical compaction was merged into DuckDB.

Critique: DuckDB only; gains are concentrated in join-heavy queries with duplicates. Confirms Photon's observation (sparse batches after joins) on a second engine with numbers.
