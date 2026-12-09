# Summary: Leis et al. Join Sampling (2015/2017) & Rieger/Neumann T3 (SIGMOD 2025)

- **Main takeaway:** Cardinality errors dominate optimizer mistakes; correlating samples beats independence assumptions (Leis et al.), and decomposing cost into `setup/xfer + est_rows * calibrated_ns_per_tuple(op_shape, tier)` (T3, SIGMOD 2025) yields fast, accurate pipeline & GPU offload predictions.
- **Fit to SAGAX:** Feeds directly into `RunStats`, `OpCounters`, adaptive predicate cost-weighting (`(1 - sel_i) / winsorized_cycles_per_row_i`), and `GpuCostModel`.
