https://old.chipsandcheese.com/?p=35152

Chips and Cheese. "Zen 5's AVX-512 Frequency Behavior". 2024. Read 2026-12-01. Supplementary: Travis Downs, "Ice Lake AVX-512 Downclocking" (https://travisdowns.github.io/blog/2020/08/19/icl-avx512-freq.html, not opened; figures below from a search summary).

Load-bearing facts (measured with performance counters):
- Zen 5 (Ryzen 9 9900X): "no fixed clock speed offsets when running AVX-512 code". Register-only 512-bit FMA: no visible change (about 5.7 GHz). FMA with L1D memory operands: dips to about 4.7 GHz for about a dozen milliseconds, then recovers toward 5.5 GHz; transition about 22 ms on the fast CCD; slowdown mostly IPC throttling, gradual.
- Skylake-X (i9-10900X) for comparison: fixed license offsets; scalar 4.65 GHz, AVX-512 settles at 4.0 GHz; transition about 55 us measured here (Downs reported about 20 us), during which dispatch runs at 1/4 rate (Downs).
- Not verified (search summary of Downs 2020): client Ice Lake i5-1035G4 shows only about 100 MHz license downclock with one active core running 512-bit instructions and none otherwise; no light/heavy distinction.

Relevance: on Zen 4/5 and Ice Lake or newer, short AVX-512 bursts inside a page kernel do not carry the Skylake-X penalty; on Skylake-SP/X servers they still can. Dispatch must be per microarchitecture, not just per ISA flag.
