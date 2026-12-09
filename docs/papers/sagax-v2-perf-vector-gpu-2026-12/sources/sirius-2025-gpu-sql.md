https://sirius-db.com/
https://duckdb.org/2025/ (Sirius DuckDB extension docs & UW-Madison/NVIDIA paper)

Sirius: GPU-Native SQL Execution Engine (UW-Madison & NVIDIA, 2025).

Load-bearing facts:
- Sirius integrates with CPU engines (DuckDB, Apache Doris) at the physical/Substrait plan boundary, keeping the host's parser, catalog, storage, and CPU fallback while running eligible relational pipelines on the GPU.
- Achieves 3.25x to 7x speedups on TPC-H (up to SF100 / 10 TB) and up to 7.4x-8.3x cost-efficiency gains on TPC-H and ClickBench when data stays GPU-resident or streams efficiently.
- Key limitations documented by Sirius: relies on heavy external C++/CUDA `libcudf` libraries, restricts OS/arch to Linux x86_64/arm64, and loses speed if unsupported expressions force frequent CPU<->GPU round-trips over PCIe.

Critique / relevance to SAGAX:
- Validates SAGAX's exact architectural boundary: the host owns GPU memory and runtime, SAGAX passes a clean plan/bytecode boundary + step-boundary CPU fallback when unsupported or below `min_rows`, and **avoids** Sirius's heavy `libcudf`/C++ dependency by using a `GpuExecutor` plug trait + precompiled host kernels / direct zero-dep shader emission.
