# sagax diagrams

Each diagram is a `.mermaid` source with a rendered `.png` and `.svg` beside it. `./render.sh` renders
them all again after an edit; it needs `mmdc` (mermaid-cli) on the path. The plan they belong to is
[../sagax.md](../sagax.md).

Colours mean the same thing in every diagram:

| Colour | Meaning |
|---|---|
| Green | Runs on a database worker and touches memory only |
| Yellow | A job the host runs where work may block |
| Blue | The one query cache |
| Pink | Native code |
| Grey | The host, or a file on disk |
| Purple | A check or a gate |

## 1. Shape: what the host plugs in

The seven things a host provides, what sagax does with them, and where the rows go.

Source: [01-shape.mermaid](01-shape.mermaid)

![The shape of sagax](01-shape.png)

## 2. One query, from arrival to rows

What runs on the worker that received the query, and what is handed to jobs.

Source: [02-query-flow.mermaid](02-query-flow.mermaid)

![A query from arrival to rows](02-query-flow.png)

## 3. Thread-per-core embedding

Every worker looks plans up in the one query cache. Jobs add to it and do all file work.

Source: [03-thread-per-core.mermaid](03-thread-per-core.mermaid)

![Thread-per-core embedding](03-thread-per-core.png)

## 4. The one query cache

One index in memory and one directory of `.sgax` files on disk.

Source: [04-query-cache.mermaid](04-query-cache.mermaid)

![The one query cache](04-query-cache.png)

## 5. The cache work that runs in jobs

Reading the cache back at start, adding a plan, writing a batch of code, evicting a segment.

Source: [05-cache-jobs.mermaid](05-cache-jobs.mermaid)

![The cache work that runs in jobs](05-cache-jobs.png)

## 6. The life of one record

From a new plan to native code, with what happens when a step fails.

Source: [06-record-lifecycle.mermaid](06-record-lifecycle.mermaid)

![The life of one record](06-record-lifecycle.png)

## 7. The resume loop

One call into sagax, one step back, and the host does the waiting.

Source: [07-resume-loop.mermaid](07-resume-loop.mermaid)

![The resume loop](07-resume-loop.png)

## 8. Verification

What is tested, and what must hold.

Source: [08-verification.mermaid](08-verification.mermaid)

![Verification](08-verification.png)

## 9. Phases and gates

What each phase ships and the gate it must pass.

Source: [09-phases.mermaid](09-phases.mermaid)

![Phases and gates](09-phases.png)

## 10. What a .sgax file is

The cache directory is a row of `.sgax` files. One file holds many compiled queries.

Source: [10-sgax-file.mermaid](10-sgax-file.mermaid)

![What a .sgax file is](10-sgax-file.png)

## 11. Platforms

Every target defradb.rs builds: which tier runs there, how code is loaded, which SIMD primitives.

Source: [11-platforms.mermaid](11-platforms.mermaid)

![Platforms](11-platforms.png)

## 12. Coverage of defradb.rs

The 52 query-like computations found in defradb.rs, and how each runs on sagax.

Source: [12-coverage.mermaid](12-coverage.mermaid)

![Coverage of defradb.rs](12-coverage.png)
