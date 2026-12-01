https://ir.cwi.nl/pub/21351/21351B.pdf

Raducanu, Boncz, Zukowski. "Micro Adaptivity in Vectorwise". SIGMOD 2013. Read from the PDF, 2026-12-01.

Load-bearing facts:
- Abstract: keep several implementations ("flavors") of each primitive and choose among them at run time with a learning algorithm (epsilon-greedy, cast as a multi-armed bandit), guided by observed cost per call.
- Sec 1: in a Vectorwise TPC-H profile, 99.92% of time is in the execute stage and 92.17% inside primitives.
- Sec 2: flavor sources: algorithmic variants (branching vs no-branching selection, full vs selective computation, loop fission for Bloom filter probes, hand unrolling) and different compilers (gcc, icc, clang). Examples: one TPC-H Q7 action has gcc almost 90% slower than icc; full computation of a map multiplication pays off above 30% of tuples selected on machine 1 but only above 80% on machine 2 (Sec 2, around Fig 8).
- Sec 3: vw-greedy: deterministic alternation of exploration and exploitation (explore every EXPLORE_PERIOD calls for EXPLORE_LENGTH calls), using recent rather than lifetime averages.
- Sec 4 (TPC-H SF100, one core): selections: always no-branching is 12% faster than always branching; micro adaptivity mixing both gets 22% ("close to the optimal"). Compiler flavors: 11% on affected primitives (51% of CPU time). Overall: power score geometric mean +9%, beating hand-tuned heuristics tuned for the same machine. Gains do not add up because of overlap and instrumentation cost.
- Sec 4: decompression in scans and important hash-table primitives bypassed the expression evaluator, so they were not adaptive.

Critique: gains are modest end to end; the case it makes is robustness across machines and data, not peak speed. Requires the interpreter to time primitives cheaply (cycle counters), which on wasm32 is not available with the same resolution.
