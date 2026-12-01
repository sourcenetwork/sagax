# SUMMARY raducanu-2013-micro-adaptivity
Source: ../sources/raducanu-2013-micro-adaptivity.md

- Claim: Keeping several implementations ("flavors") per primitive and choosing by observed cost at run time beats hand-tuned heuristics and is more robust across machines.
- Method: Flavors from algorithm variants and compilers in Vectorwise; vw-greedy bandit; TPC-H SF100 on one core.
- Result: Selection: 22% with adaptive branching/no-branching vs 12% for the best fixed choice; compiler flavors +11% on primitives covering 51% of CPU; overall power score +9% (Sec 4). Crossover for full computation 30% vs 80% selectivity on two machines (Sec 2).
- Evidence tier: 1
- Performance: Modest end to end; value is robustness.
- Correctness: Flavors must be semantically identical; the plan's executor-agreement tests cover that.
- Relevance: The plan already uses running averages for compile policy; the same mechanism can pick flavors (branching vs branchless filter, full vs selective, prefetch on/off, SIMD width) per kernel per page. Its own crossover numbers prove a constant threshold is wrong across machines. On wasm32 the timer resolution may not support per-call costing; the host's work budget or a coarse counter would have to stand in.
