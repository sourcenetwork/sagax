# Birler, Radke, Winter, Neumann, Kemper (2019-2023): Scalable & Communication-Optimal Parallel Online Reservoir Sampling

- **Papers:**
  - Altan Birler, *Scalable Reservoir Sampling on Many-Core CPUs*, ACM SIGMOD SRC 2019.
  - Altan Birler, Bernhard Radke, Thomas Neumann, *Concurrent Online Sampling for All, for Free*, ACM DaMoN 2020.
  - Christian Winter, Moritz Sichert, Altan Birler, Thomas Neumann, Alfons Kemper, *Communication-Optimal Parallel Reservoir Sampling*, BTW 2023.
- **Affiliation:** Chair for Database Systems, Technical University of Munich (TUM) / Umbra.
- **Evidence tier:** Tier 1 (peer-reviewed ACM SIGMOD/DaMoN & BTW papers).

## Core Mechanism

1. **"For Free" Piggybacking on Scans and Execution:**
   - Instead of issuing separate random-I/O table scans or refreshing materialized samples periodically (leaving windows of stale statistics), workers harvest samples inline as a zero-I/O side effect of sequential scans, data ingestion, and query operators.
   - Using **Vitter's Algorithm L** (geometric skip distances), a worker computes how many items to skip in constant time (`O(1)` per retained sample update, only `O(k (1 + log(N/k)))` RNG draws over `N` streamed rows), imposing `< 0.01%` CPU overhead and touching only cache-resident thread-local state.

2. **Communication-Free Thread-Local Phase & Skew-Safe Communication-Optimal Merge:**
   - Each worker thread maintains a private thread-local reservoir (`LocalReservoir`) over the arbitrary chunks/morsels it visits with **zero shared locks, zero atomic increments, and zero cross-thread coordination on the hot path**.
   - Naive merge schemes that assume equal partition sizes fail when worker chunks have unequal lengths (e.g., selective filters, dynamic morsel stealing, OLTP/HTAP mixed traffic).
   - Winter et al. (BTW 2023) merge thread-local samples of total seen count $N_i$ into a unified global sample of size $k$ using weighted/hypergeometric selection over $(N_i, \text{sample}_i)$ so every surviving element in $\sum_i N_i$ has exact global inclusion probability $k / N$, while communicating only the $O(k)$ final reservoir entries rather than streaming raw tuples.

3. **Decentralized Cluster Synopsis Routing (Rendezvous / HRW Hashing):**
   - For multi-node deployments, Highest Random Weight (Rendezvous) hashing maps each collection's statistics synopsis key (`blake3(collection_id)`) deterministically to responsible cluster nodes without a centralized catalog bottleneck or full-table re-shuffling during membership changes.
