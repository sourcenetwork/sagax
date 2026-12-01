https://www.cidrdb.org/cidr2005/papers/P19.pdf

Boncz, Zukowski, Nes. "MonetDB/X100: Hyper-Pipelining Query Execution". CIDR 2005. Read from the PDF, 2026-12-01.

Load-bearing facts:
- Table 1 (TPC-H Q1, seconds normalized to SF1 and one CPU): MySQL 4.1 26.6 s, "DBMS X" 28.1 s, MonetDB/MIL 3.7 s (AthlonMP 1533 MHz); hand-coded C UDF 0.22 s (AthlonMP), 0.14 s (Itanium2); MonetDB/X100 0.50 s (AthlonMP), 0.31 s (Itanium2). X100 is "within a factor 2" of hand-coded C.
- Table 2 / Sec 3.1: MySQL tuple-at-a-time: the arithmetic of Q1 is under 10% of time; an addition costs 38 instructions at IPC 0.8, about 49 cycles.
- Sec 5.1 / Table 5: X100 primitives run at low cycles per tuple: aggregation about 6 cycles per tuple, multiplication 2.2 cycles per tuple (Itanium2, SF1); fetch joins under 2 cycles per tuple.
- Sec 5.1.1 / Fig 10: default vector size 1024; vector size 1 suffers interpretation overhead like MySQL; best near 1000, "all values between 128 and 8K actually work well"; degrades once vectors leave cache (total vector width in Q1 just over 40 bytes).
- Sec 4: primitives take an optional selection vector (sel) and loop over it; X100 can compile "compound primitives" for whole expression subtrees to cut load/store traffic, statically steered at the time of the paper.

Critique / hidden assumptions:
- 2005 hardware (AthlonMP, Itanium2); absolute numbers are historic. The principle (amortize dispatch over a vector that fits in cache) is what carries over, and Kersten 2018 re-measured it (dispatch under 1.5%).
- Columnar, fixed-width, decoded data; no variable-length or self-describing values.
