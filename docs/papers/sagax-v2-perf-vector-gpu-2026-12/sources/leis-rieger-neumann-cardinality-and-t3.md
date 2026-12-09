# Leis et al. (2015, 2017) & Rieger / Neumann (SIGMOD 2025): Join Cardinality Estimation & Tuple-Centric T3 Performance Prediction

- **Papers:**
  - Viktor Leis, Andrey Gubichev, Atanas Mirchev, Peter Boncz, Alfons Kemper, Thomas Neumann, *How Good Are Query Optimizers, Really?*, PVLDB 2015 (VLDB Test of Time Award 2025).
  - Viktor Leis, Bernhard Radke, Andrey Gubichev, Alfons Kemper, Thomas Neumann, *Cardinality Estimation Done Right: Index-Based Join Sampling*, CIDR 2017.
  - Maximilian Rieger, Thomas Neumann, *T3: Accurate and Fast Performance Prediction for Relational Database Systems With Compiled Decision Trees*, Proc. ACM Manag. Data (SIGMOD) 2025.
- **Evidence tier:** Tier 1 (peer-reviewed PVLDB / CIDR / SIGMOD papers).

## Core Findings

1. **Cardinality Errors Dominate Cost-Model Errors (VLDB 2015 & CIDR 2017):**
   - Independence assumptions across multi-predicate filters and multi-way joins cause exponential estimation blowup (q-error $10^3$-$10^6$), leading engines to pick catastrophic join orders or under-sized hash tables.
   - Index-based join sampling evaluates predicates directly against correlated samples (base reservoirs + index probes) to capture true joint selectivity without assuming independence.

2. **Tuple-Centric Latency Prediction (`T3`, SIGMOD 2025):**
   - Rather than guessing monolithic query times, decompose pipeline cost into a **tuple-centric cost** (`ns / tuple` calibrated per operator shape & hardware execution tier) multiplied by the estimated **input cardinality** (`est_rows`), plus fixed startup/transfer terms:
     $$T_{\text{pipeline}} = T_{\text{setup/xfer}} + \text{est\_rows} \times c_{\text{tuple}}(\text{op\_shape}, \text{tier})$$
   - Separates cardinality estimation from hardware calibration cleanly: SAGAX already tracks `(sampled_calls, sampled_cycles)` and `(rows_in, rows_out)` per operator; feeding calibrated winsorized `ns/row` and online reservoir/HLL cardinality into Tier 0/1/2 routing makes GPU offload and StageTable selection both fast and immune to blind static thresholds.
