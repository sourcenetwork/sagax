Search log: compilation back ends, tiering, compiled-code caches, parameterized plans (2026-12-01)

Angle -> result

Data-centric and adaptive compilation
- "Adaptive Execution of Compiled Queries" Kohn Leis Neumann -> PDF at db.in.tum.de; read (kohn-2018).
- "Tidy Tuples and Flying Start" -> author manuscript PDF; read (kersten-2021).
- Umbra on ARM / FireARM -> PVLDB 16(6) PDF; read (gruber-2023).
- CedarDB compilation tiers -> no blog post or paper on CedarDB's tiers; only a meetup slide deck (dead end). Found the ADMS 2026 workshop paper with a CedarDB author (ladner-2026), read.
- Compiled vs vectorized -> Kersten et al. PVLDB 2018; a source file for it was already in the folder from a parallel topic, so not duplicated here.

Back-end compile time
- "Compile-Time Analysis of Compiler Frameworks for Query Compilation" CGO 2024 -> author PDF; read (engelke-2024).
- TPDE fast compiler back-end -> arXiv 2505.22610, CGO 2026 listing, GitHub; read (schwarz-2025).
- Cranelift vs LLVM compile time query engine -> returned the CGO paper again; nothing new.

Copy-and-patch and CPython
- "Copy-and-Patch Compilation" Xu Kjolstad -> author PDF; read (xu-2021).
- PEP 744 -> read (bucher-2024).
- CPython JIT slower than interpreter -> python.org March 2026 blog, Ken Jin's 2025 reflections, a devclass article (not used). Folded into bucher-2024.

Cranelift primary sources
- Wasmtime stability tiers -> docs.wasmtime.dev page; read.
- Pulley README -> GitHub; read. No performance numbers anywhere (searched "Pulley interpreter benchmark": dead end).
- Cranelift 256-bit AVX2 vectors -> web dead end (issues only, no answer); answered from the 0.137.2 source in the local registry.
- Cranelift aegraph -> Fallin blog 2026-04-09; read (fallin-2026). RFC 27 and PR 5382 numbers seen only in snippets.
- Cranelift relocations and incremental cache -> answered from source.
- Wasmtime Module::deserialize_file mmap -> docs.rs; read.

Systems that persist or share compiled code
- Redshift compilation cache -> FastCompose PVLDB 19 paper; read (govindaraju-2026). AWS blog on the remote cache: body truncated (dead end).
- SingleStore interpret_first plancache -> docs; read.
- Impala codegen cache -> Apache blog; read.
- PostgreSQL JIT problems -> jit default off commit (2026), JIT decision docs, 2021 pgsql-performance report; read.
- ClickHouse compile_expressions -> settings docs only (min_count_to_compile_expression default 3); compiled_expression_cache_size not confirmed. No paper; not filed.
- QuestDB JIT filter -> docs and 2022 blog: AsmJit, AVX2, filters on fixed-size columns; little end-to-end effect when I/O dominated. Not filed (weak relevance).
- Hekaton native compilation -> not searched (time; its compile-to-C DLL model is covered by the Redshift lesson).

WebAssembly as a target
- mutable Haffner Dittrich -> EDBT 2023 PDF through a redirect to bigdata.uni-saarland.de; read (haffner-2023).

Parameterized plans
- SQL Server parameter sensitive plan optimization -> Microsoft Learn; read.
- PostgreSQL generic vs custom plan -> PREPARE docs; read.
- Oracle adaptive cursor sharing -> blogs only; the Oracle optimizer blog returned 403 (dead end). Mentioned in microsoft-2026-sqlserver-psp as unverified.
- MongoDB SBE auto-parameterization -> two searches, dead end; plan-cache doc only (a file for it was already in the folder from a parallel topic).

Stopping: each topic stopped after three searches returned nothing new or after the primary source was read.
