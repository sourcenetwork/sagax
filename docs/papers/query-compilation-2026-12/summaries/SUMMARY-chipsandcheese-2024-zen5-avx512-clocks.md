# SUMMARY chipsandcheese-2024-zen5-avx512-clocks
Source: ../sources/chipsandcheese-2024-zen5-avx512-clocks.md

- Claim: Zen 5 has no fixed AVX-512 clock offsets; it throttles gradually and only under heavy loads, unlike Skylake-X.
- Method: Clock and performance counter measurements on a Ryzen 9 9900X and an i9-10900X with targeted instruction mixes.
- Result: Zen 5: register-only 512-bit FMA no visible change (about 5.7 GHz); FMA with memory operands dips to about 4.7 GHz for about 12 ms; transitions about 22 ms. Skylake-X: 4.65 GHz scalar to 4.0 GHz under AVX-512, transition about 55 us at about one quarter dispatch rate.
- Evidence tier: 1 (measured)
- Performance: AVX-512 bursts are cheap on Zen 4/5; on Skylake-X servers short bursts can cost more than they save.
- Correctness: None.
- Relevance: Kernel selection must consider microarchitecture, not only feature flags: prefer 256-bit kernels on Skylake-SP/X, 512-bit on Zen 4/5 and Ice Lake or newer. A micro-adaptive flavor choice would find this automatically.
