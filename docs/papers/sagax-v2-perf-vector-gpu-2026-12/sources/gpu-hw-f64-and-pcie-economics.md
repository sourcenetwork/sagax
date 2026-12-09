https://www.w3.org/TR/WGSL/
https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf
https://resources.nvidia.com/en-us-tensor-core (NVIDIA H100 / L40S / Ada Lovelace datasheets)

GPU hardware `f64` support, memory bandwidth, and PCIe transfer economics.

Load-bearing facts:
- W3C WGSL standardizes `f32` (and optional `f16`); there is no `f64` in core WGSL (discussion open under W3C GPUWeb Issue #2805).
- Apple Metal Shading Language (MSL) Specification explicitly states: "Metal does not support the `double`, `long long`, `unsigned long long`, and `long double` data types." Apple Silicon GPUs have no native `f64` or 64-bit integer compute types in MSL.
- Double-precision throughput ratio (`FP64 : FP32`) varies sharply by GPU class:
  - NVIDIA H100 (Hopper): ~67 TFLOPS FP32 / ~34 TFLOPS FP64 (SXM) or ~51 / ~26 TFLOPS (PCIe), ratio `1 : 2`; HBM3 ~3,350 GB/s; PCIe Gen5 x16 (64 GB/s unidirectional, 128 GB/s bidirectional).
  - NVIDIA L40S / RTX 4090 (Ada Lovelace): 91.6 / ~82.6 TFLOPS FP32 vs ~1.43 / ~1.29 TFLOPS FP64, ratio `1 : 64`; GDDR6/GDDR6X 864 / ~1,008 GB/s; PCIe Gen4 x16 (32 GB/s unidirectional, 64 GB/s bidirectional).
- PCIe vs CPU host memory bandwidth:
  - Unidirectional PCIe Gen4 x16 (32 GB/s) and PCIe Gen5 x16 (64 GB/s) are often slower than or comparable to multi-channel server DDR5 host RAM bandwidth, meaning a single-pass host-RAM filter over PCIe pays H2D copy latency without compensating.
  - Conversely, when data is already device-resident (`DeviceBatch`, `T_h2d = 0`), unified memory (Apple Silicon / Grace Hopper), or compute-intensive/multi-pass (large batched `Q x V^T` vector scans, radix sort, hash join/agg with small output `B_out`), GPU bandwidth (864 to 3,350 GB/s) and FP32/FP16/INT8 compute compensate easily once batch sizes exceed launch overhead (~5-20 us).

Critique / relevance to SAGAX:
- Proves SAGAX Tier 2 (GPU) MUST carry a `GpuHardwareProfile` capability struct (`supports_f64`, `f64_rate_ratio`, `supports_f16`, `supports_dp4a_i8`, `supports_i64_atomics`, `unified_memory`, `pcie_gbps`, `hbm_gbps`, `launch_us`) and a measured `GpuCostModel` gate so discrete PCIe never regresses single-pass host-RAM filters, and Metal/WGSL/RTX GPUs route `Float64`-heavy operators to Tier 0/1 while excelling at `f32`/`f16`/`i8`/binary vector and `i32`/`i64` workloads.
