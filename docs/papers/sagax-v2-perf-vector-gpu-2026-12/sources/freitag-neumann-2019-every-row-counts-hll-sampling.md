# Freitag & Neumann (CIDR 2019): Every Row Counts - Combining Sketches and Sampling for Accurate Group-By Result Estimates

- **Authors:** Michael Freitag, Thomas Neumann (Technical University of Munich, TUM / Umbra).
- **Venue:** CIDR 2019 (*Conference on Innovative Data Systems Research*).
- **Evidence tier:** Tier 1 (peer-reviewed CIDR paper).

## Core Mechanism

1. **Why Pure Sketches OR Pure Samples Fail Independently:**
   - **Pure per-column sketches (HyperLogLog):** Measure single-column number of distinct values (NDV, $D_A$, $D_B$) accurately across the full dataset, but combining marginals via independence ($D_A \cdot D_B$) catastrophically overestimates `GROUP BY A, B` whenever attributes are correlated (e.g., `Country` and `City`, or ClickBench `OS`, `ResolutionWidth`, `URLPrefix`).
   - **Pure random sampling:** Preserves multi-attribute correlation natively, but estimating total distinct groups $D$ from a small sample of size $n \ll N$ suffers severe small-sample/unseen-tail error for skewed heavy-tailed distributions (zipfian IDs, URLs).

2. **Hybrid HLL + Reservoir Sample Estimation:**
   - Maintain an **updateable Counting HyperLogLog sketch** per column (using 64-bit hashes already computed on hot paths) for accurate marginal NDVs ($D_A, D_B, \dots$).
   - Maintain a lightweight uniform random sample of size $n$ (via online reservoir sampling) capturing joint tuples and sample frequency profiles $f'_k$ (number of distinct groups appearing $k$ times in the sample).
   - For a group occurring $k$ times globally in $N$ rows, sample capture probability is:
     $$P(\text{captured}) = 1 - \frac{\binom{N-k}{n}}{\binom{N}{n}} \approx 1 - \left(1 - \frac{n}{N}\right)^k$$
   - Anchor single-column marginals to the full-column HLL sketch while applying the joint-vs-marginal correlation ratio observed in the uniform reservoir sample:
     - Guarantees near-exact distinct counts on 1-column `GROUP BY` / `COUNT(DISTINCT)` (driving `GroupTable` sizing and direct `SpillTable` selection).
     - Accurately captures correlated multi-column `GROUP BY` cardinalities with negligible runtime cost (`4-16 KiB` per HLL sketch + one shared reservoir per collection).
