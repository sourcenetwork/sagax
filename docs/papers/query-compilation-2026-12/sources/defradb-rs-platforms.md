Source: code read of defradb.rs at commit 8fb0b5e71, 2026-12-01 (CI workflows, build scripts, Cargo profiles).

# Which platforms the first host builds for

Evidence tier 1: the host's own build and CI files.

## Targets

| Target | Built | Tested in CI | Released | Evidence |
|---|---|---|---|---|
| `x86_64-unknown-linux-gnu` | yes | yes, the main CI | binary and FFI library | `.github/workflows/ci.yml`, `release.yml:19,160` |
| `aarch64-unknown-linux-gnu` | yes | not in the pull request CI | binary and FFI library | `release.yml:22,166`; `flake.nix:26` |
| `aarch64-apple-darwin` | yes | yes, `ci-macos.yml` | binary and FFI library | `release.yml:28,178`; `flake.nix:27` |
| `x86_64-apple-darwin` | yes | no | binary and FFI library | `release.yml:25,172` (dropped from the Nix flake, `flake.nix:21`) |
| `wasm32-unknown-unknown` (browser) | yes | yes, headless Firefox (`just test-wasm`) | yes | `rust-toolchain.toml`, `release.yml:113`, `ci.yml:620` |
| `aarch64-apple-ios` | yes, static library | build only | `.xcframework` by `tools/apple/build-ffi.sh` | `tools/apple/README.md` |
| `aarch64-apple-ios-sim`, `x86_64-apple-ios` | yes, static library | build only | same | `tools/apple/README.md` |
| Windows (`windows-2025`) | the `crypto` crate only | its library tests | no | `.github/workflows/windows-crypto.yml` |
| FreeBSD, DragonFly | named in one `cfg` only | no | no | `crates/entry-points/cli/src/commands/start/fd_limit.rs:78` |
| Android, musl, riscv64, s390x, 32-bit | absent | no | no | no mention in any build file |

## Facts that bear on a query compiler

- iOS deployment target is 15.0. The default iOS feature set leaves the Wasmtime lens runtime out
  (`tools/apple/README.md`). So no build of the host for iOS contains a code generator today.
- With the `wasmtime-runtime` feature off, lens registration and execution return
  `Error::RuntimeUnavailable` (`crates/foundation/lens/src/engine/unsupported.rs`). The browser and
  iOS builds therefore run no lens.
- Wasmtime 50.0.1 is the only user of Cranelift in the host, with features `async`, `runtime`,
  `cranelift`, `std`; `parallel-compilation` is left out so it starts no thread
  (`crates/foundation/lens/Cargo.toml:52`).
- The release profile is `opt-level = 3`, `lto = true`, `codegen-units = 1`, `strip = true`,
  `overflow-checks = true` (`Cargo.toml`, `[profile.release]`).
- The release profile builds every Cranelift crate, `regalloc2`, `pulley-interpreter` and the
  Wasmtime crates with `opt-level = "z"` (for size). A code generator built for size compiles more
  slowly than one built for speed. How much is not measured.
- The browser artifact is built with `CARGO_PROFILE_RELEASE_OPT_LEVEL=z` for the whole workspace and
  then `wasm-opt -Oz` with SIMD, bulk memory, mutable globals and non-trapping float to int enabled
  (`justfile:552`, `crates/surfaces/wasm/Cargo.toml:94`). An interpreter in that build is compiled
  for size unless its crate is given its own optimization level. The cost is not measured.
- The browser build always has `simd128`: `-C target-feature=+simd128` in `.cargo/config.toml`.
  There is no thread support flag (`atomics`) in that build.

## The SIMD tier pattern the host already has

`crates/foundation/defra-core/src/vector/kernel/tier.rs` (vector distance kernels):

- Tiers: `Scalar`, and on x86_64 `Sse2`, `Avx2`, `Avx512`, on aarch64 `Neon`, on wasm32 `Simd128`.
- On x86_64 every tier is compiled in and run-time detection picks one, so one binary uses AVX-512 on
  a server and SSE2 on an old laptop.
- NEON and `simd128` are settled at compile time.
- A tier is public so tests and benchmarks can drive each one; a tier the machine lacks answers
  `None`, it is never silently swapped.

## Not verified

- Whether the released `aarch64-unknown-linux-gnu` binary is exercised by any test run.
- The cost of the size-optimized Cranelift build and of the size-optimized browser build.
- Whether a per-package optimization level survives `CARGO_PROFILE_RELEASE_OPT_LEVEL=z` and
  `wasm-opt -Oz` with its speed intact.
