# SUMMARY boncz-2005-monetdb-x100
Source: ../sources/boncz-2005-monetdb-x100.md

- Claim: Interpreting per vector of about 1000 values instead of per tuple removes interpretation overhead and lets the CPU pipeline primitives.
- Method: TPC-H Q1 analysis of MySQL and MonetDB/MIL, then MonetDB/X100 with per-primitive cycle tracing; vector size sweep on AthlonMP and Itanium2.
- Result: Q1 SF1 one CPU: MySQL 26.6 s, X100 0.50 s, hand-written C 0.22 s (Table 1). Multiplication 2.2 cycles/tuple vs about 49 in MySQL (Sec 5.1). Vector sizes 128 to 8K work well, 1 is as slow as tuple-at-a-time (Fig 10).
- Evidence tier: 1
- Performance: Within 2x of hand-written code in 2005; Kersten 2018 re-measures the residual dispatch at under 1.5%.
- Correctness: Not addressed beyond standard semantics.
- Relevance: The foundation of the plan's interpreter: register bytecode whose instructions are typed primitives over vectors. It also shows the second lever, compound primitives for frequent expression subtrees, which a verifier-checked bytecode can add as superinstructions.
