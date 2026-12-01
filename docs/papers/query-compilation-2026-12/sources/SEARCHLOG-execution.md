# SEARCHLOG execution

Search angles for the execution-engine research (interpreter and operators), 2026-12-01. Private project names and local paths were kept out of every query.

Method notes
- WebFetch cannot read PDF bodies (it returns compressed streams). Each PDF was saved by the fetch, converted locally with pdftotext (-layout for two-column papers) into a scratch directory, and read with grep and line ranges. Only short quotes are kept in sources/.

1. Vectorized vs compiled
- "compiled vs vectorized query engines" -> Kersten VLDB 2018 (read), Menon VLDB 2017 relaxed operator fusion (read), Boncz CIDR 2005 X100 (read). Photon SIGMOD 2022 and Velox VLDB 2022 found from industry angle (both read).
- Dead end: no newer head-to-head study with identical algorithms; later work is single-system.

2. Selection vectors, bitmaps, compaction
- "selection vector vs bitmap vectorized" -> Ngom DaMoN 2021 (read).
- "micro adaptivity vectorwise" -> Raducanu SIGMOD 2013. core.ac.uk returned 403; CWI repository copy (ir.cwi.nl) worked (read).
- "data chunk compaction vectorized" -> Qiao and Zhang SIGMOD 2025 (read). DuckDB merge of logical compaction from search summary only. A third-party summary quoting "63%" was checked against the paper (Sec 1) and holds for join-heavy queries only.

3. German strings / StringView
- DataFusion StringView blog (read); CedarDB German strings post (read, no numbers).
- Dead end: no published Umbra or CedarDB measurement of the string format alone.
- Seen but not opened: DataFusion PR 24088 IN-list up to 4.39x; Velox issue 9727 Utf8View import 2.2-7x. Not used as evidence.

4. SIMD across CPU families and Rust status
- Rust 1.89, 1.59, 1.54 announcements (1.54 and 1.89 opened; 1.59 from search confirming stdarch "since 1.59.0" attributes).
- "Rust SVE intrinsics stabilization", "RISC-V vector intrinsics Rust": project goal pages (search summary only); no RVV evidence found.
- "is_x86_feature_detected overhead": one 2018 community post (read).
- AVX-512 frequency: Chips and Cheese Zen 5 article (read); Travis Downs Ice Lake post from search summary only; Sapphire Rapids only forum posts (dropped).

5. Interpreter dispatch
- "CPython tail call interpreter regression clang 19" -> Nelson Elhage post (read), found via a CPython core developer's follow-up posts.
- "Rust become tail calls status" -> status write-up (read); goals.rust-lang.org page was only a redirect notice.
- "register vs stack interpreter Rust" -> wasmi v0.32 blog (read). Zulip numbers comparing Cranelift, wasmi and Pulley seen but not verified.

6. Hash aggregation, joins, sort, spill
- Birler SIGMOD 2024 unchained hash tables (read); Kuiper ICDE 2024 external aggregation (read); Kuiper 2023 sorting (read); Rust PR 124032 sort change (read).
- Xue and Marcus arXiv 2505.04153 global hash tables (read): judged off-target for thread-per-core with local tables; not given a source file.

7. Batched point lookups
- "AMAC coroutines interleaving index lookups" -> Psaropoulos VLDB 2017 (read); Jonathan DaMoN 2018 "killer nanoseconds" (read) as the counter-evidence.
- Three further searches for interleaving inside embedded key-value stores brought nothing new; topic stopped.

8. Late materialization and adaptivity
- Covered by Velox lazy vectors, Raducanu, JSON tiles. No separate source.

9. Decoding
- PostgreSQL JIT deform thread (read; one number not verified). Proteus VLDB 2016 (read). Stream VByte abstract (read); NEON figures: two searches, none found. simdjson On-Demand abstract (read; no numbers in abstract), not given a source file.
- CBOR SIMD decoding: no primary measurement found; stopped after three searches.

10. Document databases
- MongoDB SBE manual and JIRA (jira.mongodb.com redirects to jira.mongodb.org; read there). No published performance numbers for SBE plan caching found.
- JSON tiles VLDB 2021 (read).
