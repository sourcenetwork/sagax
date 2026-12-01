https://peps.python.org/pep-0744/

PEP 744, "JIT Compilation" (CPython copy-and-patch JIT). Facts from the PEP text as fetched 2026-12-01.

- Build time: LLVM compiles each micro-op into a machine-code template at CPython build time; Clang is required because it is "the only C compiler with support for guaranteed tail calls" (Rejected Ideas). Adds "between 3 and 60 seconds" to the build. Supports "one major version of one toolchain at this time".
- Run time: "The JIT has no runtime dependency on LLVM."
- Role: compiles optimized micro-op traces (tier 2), "somewhere between the 'baseline' and 'optimizing' compiler tiers"; the micro-op interpreter "isn't going anywhere". It complements, never replaces, the interpreter.
- Speed (Open Issues): "the JIT is about as fast as the existing specializing interpreter" on most platforms. Target for leaving experimental: a meaningful improvement, "on the order of 5%", on at least one popular platform.
- Memory: "about 10-20% more memory than the base interpreter"; upper end on aarch64-apple-darwin (larger pages).
- Platforms tested in CI: x86_64 and aarch64 on Linux, macOS, Windows; i686 Windows. Some platforms may never get it.
- Limits: debuggers and C profilers cannot walk JIT frames; executable data is an attack surface.

Adversarial check (other sources, read via fetch summaries)
- https://fidget-spinner.github.io/posts/jit-reflections.html (Ken Jin, CPython core developer, July 2025): "CPython 3.13's JIT is slow", ranging "from slower to the interpreter to roughly equivalent"; with Clang 20 "the interpreter outperforms the JIT"; 3.14 x64 examples: richards about 20% faster, nbody about 10% slower. The widely quoted "2-9%" compared against the tier-2 micro-op interpreter, not the normal interpreter.
- https://blog.python.org/2026/03/jit-on-track/ (March 2026): the 3.13/3.14 JIT "was often slower than the interpreter"; 3.15 alpha after a tracing frontend rewrite and reference-count elimination: about 11-12% faster than the tail-calling interpreter on macOS AArch64, 5-6% on x86_64 Linux; per-benchmark range from about 20% slower to over 100% faster. Preliminary numbers from doesjitgobrrr.com.

Lesson: copy-and-patch makes code generation nearly free, but the speed comes from the optimizer above it (trace shaping, refcount removal), not from the stencils. A JIT whose templates are the interpreter's own handlers gains little over a good interpreter.
