Claim: A copy-and-patch JIT can be added to CPython with no runtime LLVM dependency and small maintenance cost.
Method: PEP text plus follow-up reports by CPython developers (blog.python.org March 2026; Ken Jin 2025).
Result: PEP 744: "about as fast as the existing specializing interpreter", 10-20% more memory. Ken Jin: with Clang 20 the interpreter outperforms the 3.13 JIT. March 2026 blog: 3.15 alpha 11-12% faster on macOS AArch64 and 5-6% on x86_64 Linux, after a new tracing frontend and refcount elimination.
Evidence tier: 2
Performance: Years of near-zero gain over a well-tuned interpreter; gains came from optimization above the stencils.
Correctness: JIT frames invisible to debuggers and C profilers.
Relevance: Medium as a warning: a template JIT over the same operations as a good interpreter gives little. sagax's native tier must fuse or specialize beyond what its vectorized interpreter does, or it will repeat this.
