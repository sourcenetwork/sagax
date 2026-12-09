# Research: Beating DataFusion, Zero-Copy Vector Search, and Zero-Dependency GPU Execution for SAGAX

Date: 2026-12-09. Feeds [docs/plans/sagax-v2-perf-vector-gpu.md](../../plans/sagax-v2-perf-vector-gpu.md).
Builds on and extends the prior architecture survey in [../query-compilation-2026-12/README.md](../query-compilation-2026-12/README.md).

## Scope

Four questions:

1. Why is SAGAX slower than Apache DataFusion on `filter`, `groupby`, `join`, `sort`, `req_point`, and `req_filter` in `benches/datafusion`, and what closes and reverses every gap?
2. How should SAGAX represent and execute vector queries (`FixedVector`, distance kernels, quantization, vector indices, compiled and precompiled vector queries) with zero extra crate dependencies?
3. Would MLIR help or hurt SAGAX's compilation mechanics, compile latency, dependencies, and safety model?
4. How can SAGAX support GPU execution (precompiled host kernels and direct zero-dependency kernel emission) while preserving its library-not-runtime, zero-dependency, and step-boundary fallback guarantees?

Out of scope: writing product code, changing `master`, adding third-party runtime dependencies (`llvm-sys`, `mlir-sys`, `wgpu`, `cudarc`, `ash`, `faiss`).

## What is here

| Path | What |
|---|---|
| [JUDGEMENT.md](JUDGEMENT.md) | Ranked verdict table, one-sentence thesis, honesty fence, and open questions for planning |
| [sources/SEARCHLOG.md](sources/SEARCHLOG.md) | Search angles, queries, saturation criteria, and what was left out |
| [sources/sagax-master-code-audit.md](sources/sagax-master-code-audit.md) | Direct `file:line` code and benchmark audit of `master` (`18b3278`) |
| `sources/` | 24 primary source files + `SEARCHLOG.md` (code audit, papers, specs, TUM sampling/HLL/T3, GPU, ClickBench, AWS `gp2`) |
| `summaries/` | One structured summary (`SUMMARY-<key>.md`) per source (24 summaries) |

## Evidence tiers

1. A paper, a source file in this repository, a Khronos/vendor specification, or official engine source/docs.
2. A maintainer design issue/PR or technical blog by the engine authors.
3. A community report.
4. An opinion.

The verdict in [JUDGEMENT.md](JUDGEMENT.md) relies only on Tier 1 and Tier 2 sources.

## Reading order

Start with [JUDGEMENT.md](JUDGEMENT.md), then inspect [sources/sagax-master-code-audit.md](sources/sagax-master-code-audit.md) or individual summaries as needed.
