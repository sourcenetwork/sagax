https://docs.wasmtime.dev/stability-tiers.html

- Tier 1 targets: x86_64-apple-darwin, x86_64-pc-windows-msvc, x86_64-unknown-linux-gnu (Target tiers table).
- Tier 2: aarch64-unknown-linux-gnu, aarch64-apple-darwin, s390x-unknown-linux-gnu (continuous fuzzing), x86_64-pc-windows-gnu (Target tiers table).
- Tier 3: aarch64-apple-ios, aarch64-linux-android, aarch64-pc-windows-msvc, aarch64-unknown-linux-musl, armv7-unknown-linux-gnueabihf, i686-pc-windows-msvc, i686-unknown-linux-gnu, powerpc64le-unknown-linux-gnu, riscv64gc-unknown-linux-gnu, wasm32-wasip1, x86_64-linux-android, x86_64-unknown-freebsd, x86_64-unknown-illumos, x86_64-unknown-linux-musl, x86_64-unknown-none (Target tiers table).
- Unsupported: AArch64 FreeBSD, NetBSD/OpenBSD; Cranelift targets i686, ARM 32-bit, MIPS, SPARC, PowerPC, RISC-V 32-bit (Unsupported list).
- Pulley is a Tier 2 execution backend; it stands in for baseline support on all platforms (Pulley notes).
- riscv64 SIMD requires the V extension (has_v); without it the SIMD proposals must be disabled (footnote).
- Inconsistency read on the page: armv7 and i686 are Tier 3 Wasmtime targets while ARM 32-bit and i686 are unsupported Cranelift targets; the reconciliation is that those Wasmtime targets run through Pulley (inferred from the platform-support page, not stated here).
