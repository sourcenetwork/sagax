https://www.cfallin.org/blog/2026/04/09/aegraph

Chris Fallin (Cranelift maintainer), blog post on Cranelift's acyclic e-graph (aegraph) mid-end, April 2026. Read through a fetch summary.

- Moving from the classical pipeline to the aegraph mid-end: "we spend about 7-8% more compile time"; at first switch-over (2023) "more or less at parity".
- Code quality: the aegraph pipeline is about 2% better than the classical pipeline.
- Full union-node aegraph vs eager pick: about 0.005% more compile time, about 0.1% faster code ("more-or-less in the noise").
- Alias analysis (separate earlier work): 5% on meshoptimizer.
- Benchmarks: Sightglass; spidermonkey.wasm ("~4 million value nodes").
- No LLVM comparison in the post.

Related (search result, not opened): RFC discussion (bytecodealliance/rfcs PR 27) reported an early egraph round trip adding about 23% compile time on SpiderMonkey.wasm; aegraph PR 5382 (Dec 2022) reported 5.5% less compile time and 7.7% faster on a fib microbenchmark. Not verified.

Relevance: the egraph mid-end is the main thing `opt_level=speed` adds over `none`, and it buys a few percent on Wasm workloads. For a query kernel whose IR sagax generates already simplified, `opt_level=none` plus the backtracking allocator may capture most of the code quality. This must be measured on sagax kernels; no query-workload number exists.
