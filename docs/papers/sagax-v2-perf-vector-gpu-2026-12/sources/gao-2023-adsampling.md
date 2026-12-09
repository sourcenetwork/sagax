https://arxiv.org/abs/2212.01246

Gao, Long. "High-Dimensional Approximate Nearest Neighbor Search: with Reliable and Efficient Distance Comparison Operations" (ADSampling). ACM SIGMOD 2023.

Load-bearing facts:
- In high-dimensional ANN and TopK scans, Distance Comparison Operations (DCOs: testing `dist(x, q) < threshold`) dominate CPU runtime at O(d) per candidate.
- ADSampling applies an orthogonal/random projection (or partial prefix scan) and tests progressive partial sums against a confidence-bounded threshold, reducing average DCO work from O(d) to O(log d) with high probability and virtually zero recall loss.
- For exact Euclidean `L2^2` TopK against a live threshold `T = k_th_best_L2_sq` (`TopKGate`), partial sums are monotonically non-decreasing: once `sum_{i=0..m} (x_i - q_i)^2 > T`, the vector is **deterministically** guaranteed not to enter TopK with **zero** approximation error (exact early-abort).

Critique / relevance to SAGAX:
- Exact early-abort on `L2^2` (testing partial chunks of 64 dimensions against `TopKGate` threshold) requires zero random rotation and zero recall loss, while approximate ADSampling gives even larger speedups on cosine/dot candidates when host-index or approximate mode allows it.
