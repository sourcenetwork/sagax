Claim: Starting every pipeline in a bytecode interpreter and compiling only when extrapolated remaining work pays for the compile matches the best static mode at every data size.
Method: HyPer with a register-bytecode VM, unoptimized LLVM and optimized LLVM; per-pipeline decision after 1 ms and after each morsel; TPC-H and TPC-DS at SF 0.01 to 30 and generated large queries; Ryzen 1700X, 8 cores.
Result: Table II (TPC-H SF1 geomean, 1 thread): bytecode 232 ms, unoptimized 60 ms, optimized 46 ms (3.6x and 5.0x). Table I: bytecode generation under 2 ms, optimized compile up to 149 ms. Fig. 13: adaptive equals or beats the best static choice at every scale factor. Fig. 14: Q11 10/40/80% faster than unoptimized/bytecode/optimized.
Evidence tier: 1
Performance: Removes the compile-latency floor for small queries; never worse than the best single mode in their runs.
Correctness: Switching is safe because all modes run the same instructions on the same state. The compile-time model is linear in instruction count and fails on machine-generated queries (Sec. V-E).
Relevance: Highest for policy. sagax's running-average compile rule is this design; Kohn adds two things worth copying: extrapolate the remaining work per pipeline, and count the work other threads do while one compiles. Its need for a known remaining tuple count does not hold for streamed sources.
