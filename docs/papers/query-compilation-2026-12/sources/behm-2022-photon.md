https://people.eecs.berkeley.edu/~matei/papers/2022/sigmod_photon.pdf

Behm et al. (Databricks). "Photon: A Fast Query Engine for Lakehouse Systems". SIGMOD 2022. Read from the PDF, 2026-12-01.

Load-bearing facts:
- Sec 3.3: Databricks prototyped both models natively (code generation using Weld vs interpreted vectorization) and chose vectorization. Reasons given: easier to build and debug ("two months to prototype aggregation with a code-generating engine, and a couple weeks with the vectorized engine"); per-operator metrics; adaptivity to batch properties; specialization still possible via fused operators (example: a fused BETWEEN kernel instead of a conjunction).
- Sec 3.3: "even HyPer ..., the benchmark for code-generating engines today, includes an interpreter to circumvent these costs under certain scenarios."
- Sec 3.4: columnar in memory, but hash tables buffer rows, because columnar hash tables need random access per column during key comparison.
- Sec 4 (implementation): filters modify a position list (selection vector of active rows); kernels take vectors plus the position list; batch-level specialization for no-NULL columns and ASCII-only strings (Sec 1, 4.6).
- Sec 6 / Fig 9: adaptive join compaction (compacting sparse batches after a join probe) gives 1.5x on TPC-DS Q24; without compaction Photon regresses against the JVM code-generating engine, "a consequence of the vectorized execution model, since sparse column batches additionally cause high interpretation overhead in downstream operators". With it, 1.55x over DBR.
- Sec 6: TPC-H SF3000: maximum 23x and average 4x speedup over the previous engine (DBR); join speedup mostly from "masking cache miss latency by parallelizing loads to the hash table".
- Abstract: average 3x, maximum over 10x on customer workloads.

Critique / hidden assumptions:
- The baseline is a JVM whole-stage code generator. Speedups confound native vs JVM, columnar vs row, and vectorized vs compiled; they do not isolate vectorization against native compilation.
- The vectorized-vs-codegen prototype comparison is anecdotal (engineering time), with no published performance numbers for it.
- Sec 7 says hybrid approaches are future work.
