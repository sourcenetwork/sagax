# SUMMARY-gpu-hw-f64-and-pcie-economics

Claim: GPU double-precision support (`f64` missing in MSL/WGSL, 1:64 on consumer/inference NVIDIA vs 1:2 on H100) and PCIe x16 transfer bandwidth (32-64 GB/s unidirectional vs 864-3,350 GB/s VRAM) dictate strictly which queries compensate on Tier 2 GPU offload.

Method: Cross-check of W3C WGSL spec, Apple MSL specification, and NVIDIA Hopper/Ada Lovelace architecture specs.

Result: WGSL and Apple MSL lack native `f64` (MSL also lacks `long long` / `i64`); RTX 4090 / L40S run `f64` at 1/64 FP32 rate; PCIe Gen4/Gen5 host copies cannot pay back for 1-pass CPU-RAM filters, whereas device-resident batches, unified memory, and compute-dense vector/sort/join super-batches compensate strongly.

Evidence tier: 1 (official vendor specifications and hardware datasheets).

Performance: Prevents catastrophic PCIe or 1:64 `f64` regressions by routing only cost-compensated super-batches to Tier 2.

Correctness: Prevents emitting invalid `f64`/`i64` ops on MSL/WGSL targets.

Relevance: Defines `GpuHardwareProfile` and the `GpuCostModel` offload equation for SAGAX Tier 2.
