Claim: A direct-emit back end for AArch64 (FireARM) gives native-code throughput at bytecode-level compile latency; a bytecode VM is rarely worth using.
Method: Umbra on several ARM and x86-64 machines with five back ends (bytecode VM, FireARM/Flying Start, LLVM fast, LLVM opt, C via GCC); TPC-H.
Result: Sec. 5.3: VM throughput "around 2.6x lower". Sec. 5.2: LLVM fast latency about 2.7x direct emit; LLVM opt a further 2.6-2.8x; C back end 20-500 ms. Table 3 (SF5 avg): Apple M1 DuckDB 0.36 s vs FireARM 0.09 s.
Evidence tier: 1
Performance: Direct emit on ARM about equals fast LLVM in throughput.
Correctness: AArch64 needs extra care for immediates and narrow overflow arithmetic. DuckDB comparison is system vs system.
Relevance: Medium. The VM here is row-at-a-time bytecode, so the 2.6x gap is an upper bound for sagax's vectorized interpreter. Confirms AArch64 needs its own tuned code path.
