# Research: query compilation for speed, on every platform, for every use

Date: 2026-12-01. It feeds [the sagax plan](../../plans/sagax.md), sections 2.12 to 2.14.

## Scope

Three questions:

1. Which execution design gives the most speed with provable correctness, when compiled queries are
   kept on disk?
2. What may a program do with generated machine code on each platform the first host builds for?
3. Which query-like computations does the first host run, and can sagax run all of them?

Out of scope: query optimization (join order, statistics), storage formats, and anything that would
need product code. No experiment was run; every number is from a source.

## What is here

| Path | What |
|---|---|
| [JUDGEMENT.md](JUDGEMENT.md) | The verdict: each technique, its evidence, and build on, partial or reject. What is not proven, and which experiment settles it |
| `sources/` | 101 sources, one file each: the address, what was read, the facts that carry weight, and a critique |
| `sources/platform-matrix.md` | One row per platform, one source per cell |
| `sources/defradb-rs-inventory.md` | A code read of the first host: 52 computations with file and line |
| `sources/defradb-rs-platforms.md` | A code read of the first host: its targets and build settings |
| `sources/SEARCHLOG-*.md` | Three search logs: every angle searched, what it returned, where it stopped |
| `summaries/` | One summary per source: claim, method, result, evidence tier, cost, correctness, relevance |

## How it was gathered

Four passes ran side by side, each with its own search log:

- Code generation back ends, tiers and code caches (`SEARCHLOG-backends.md`).
- Execution techniques: vectors, selection, strings, hashing, sorting, decoding
  (`SEARCHLOG-execution.md`).
- Platform rules for generated code (`SEARCHLOG-platforms.md`).
- The code read of the first host (the two `defradb-rs-*` files).

Each topic was searched by technique, by author, by system, and by its critique or failure. A topic
stopped when three searches in a row returned nothing new, or when the primary source had been
read. The logs name what was not searched.

## Evidence tiers

1. A paper, a source file, a specification, or the vendor's own documentation.
2. A maintainer's post or a design proposal.
3. A community report.
4. An opinion.

A summary states its tier. The judgement uses tier 3 and 4 only to cast doubt, never to support a
choice.

## Reading order

Start with [JUDGEMENT.md](JUDGEMENT.md). Open a source only to check a claim.
