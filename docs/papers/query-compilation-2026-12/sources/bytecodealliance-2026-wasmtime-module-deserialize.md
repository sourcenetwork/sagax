https://docs.rs/wasmtime/latest/wasmtime/struct.Module.html

Wasmtime API docs, Module::deserialize and Module::deserialize_file (fetched 2026-12-01). Prior art for running Cranelift-compiled code straight from a file.

- deserialize_file: the module "can be used directly from an mmap'd view of the file provided".
- Safety: "Arbitrary data loaded from a file may trick Wasmtime into arbitrary code execution"; "the file referenced must remain unchanged and a valid precompiled module for the entire lifetime of the" Module. Both functions are `unsafe`.
- deserialize: "only successfully accepts inputs from the same version of wasmtime"; other versions "will deterministically and safely produce an Err".
- The page as fetched does not describe a Config/flags compatibility check; Engine::precompile_compatibility_hash was not covered (not verified).

Relevance: Wasmtime ships the same design sagax's D1 proposes (Cranelift code persisted and mapped back), with the same two rules: the file must not change while mapped, and a file from outside the trust boundary is code execution. It treats a version mismatch as a clean error, as sagax's native tag does.
