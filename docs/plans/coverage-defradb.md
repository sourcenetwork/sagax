# Coverage: every query computation in defradb.rs

Annex to [sagax.md](sagax.md), section 2.14. Updated 2026-12-01.

Source: a read of defradb.rs at commit `8fb0b5e71`, saved with file and line evidence in
[the inventory](../papers/query-compilation-2026-12/sources/defradb-rs-inventory.md). It found 52
places where a query-like computation runs per document, per row or per event. This annex says how
each one runs on sagax, and what that needs from sagax. Of the 52, 46 run on sagax and 6 stay in
the host. Nothing here is built or measured yet.

## How sagax can run a computation

Every row below uses one of five ways. There is no sixth: a use case that fits none is a gap, and
gaps are listed at the end.

| Way | Meaning |
|---|---|
| Plan | The host builds a typed plan; sagax runs it as pipelines over pages (plan 2.4) |
| Kept plan | A plan prepared once and kept by the host. It is run again on rows the host hands in, with no parsing and no planning |
| Host step | A step inside a pipeline that the host performs for a whole page at once (plan 2.4) |
| Host source | The host produces the rows or columns (an index, a search engine); sagax takes them as input |
| Host | It stays in the host: it is a write, a remote call or an opaque callback, not a per-row query computation |

## 1. Reads through GraphQL (28)

| # | Use case | Today, from the inventory | On sagax | Way | Phase |
|---|---|---|---|---|---|
| 1 | Scan with a scalar filter | Whole document decoded; 3 point reads per document before the filter; converted to JSON; operator names parsed again for every row; a deep copy at almost every node | Scan with the declared layout. Only the predicate fields are decoded, the filter runs on vectors, output fields are decoded for surviving rows only | Plan | 3 |
| 2 | Index scan: exact, prefix, range, in-list, or | Executor exists three times; every field of every index key decoded; the whole filter checked again; one point read per hit | Index scan over key pages with the index key layout, decoding only the fields needed. Only the conditions the index did not settle are checked again. Documents fetched by `NeedKeys` in batches. In-list and or become a union of ranges with duplicates removed by document id | Plan | 3 |
| 3 | Complex and alias filters | A second filter node after the joins | A filter above the join; an alias is a column reference | Plan | 3 |
| 4 | Filter on a relation | Child cache, or a child scan per parent | Semi join (to-many: any child matches); anti join for `_none` | Plan | 3 by lookup, 6 by hash |
| 5 | Order | Buffers every row, looks the field up on every comparison | Sort on normalized keys with spill; top-k when there is a limit; sort inside equal-prefix groups when an index already orders the prefix | Plan | 3 top-k, 6 sort |
| 6 | Limit and offset | A deep copy per row | Limit operator, pushed into the scan when nothing between can drop a row | Plan | 3 |
| 7 | Cursor: first, after, last, before | Forward skip; backward sliding window | The token becomes a scan bound and a tuple comparison on the order keys and the document id; backward is a reverse scan | Plan | 3 |
| 8 | groupBy, up to 3 levels, with `_group` | Buffers every row; a text key per document | Hash group by on typed keys with spill. `_group` is the member rows as a nested list (plan 2.4); inner levels group inside a group | Plan | 6 |
| 9 | Aggregates: count, sum, average, min, max, with filter, limit, order | Sums in `f64` | Typed accumulators; a filter on an aggregate is a filtered aggregate | Plan | 3 ungrouped, 6 grouped |
| 10 | Top-level aggregate | Every document loaded and decoded; one access check awaited per document | Scan, access check as one host step per page, ungrouped aggregate. Nothing is held | Plan | 3 |
| 11 | Aggregates over a relation or an inline array | A pass over the rendered JSON per result row | Aggregate over the nested child list, or over an array column | Plan | 6 |
| 12 | One-to-one join | Whole child collection cached, or 2 awaits per parent | Keyed lookup join: one `NeedKeys` per parent page. Hash join when the child side is small | Plan | 3, 6 |
| 13 | One-to-many join | Whole child collection into a map, or the child plan run again per parent | Nest join: one request for the children of every parent in the page; children filtered and ordered as vectors; a list per parent, with order and limit per parent | Plan | 3, 6 |
| 14 | Orphans on the secondary side | One await per parent and a set of ids already yielded | Outer or anti join | Plan | 6 |
| 15 | Selection, aliases, system fields, rendering | A new JSON map per row; a value copied at least four times | Projection into the host's sink. sagax hands views; the sink writes each value once (plan 2.3) | Plan | 3 |
| 16 | Lookup by docID or docIDs | Point reads | Keyed lookup as the source | Plan | 3 |
| 17 | showDeleted and `_deleted` | A flag read per document | A column of the scan. The host must deliver it in the page (prerequisite P2 below) | Plan | 3 |
| 18 | `_commits` | Every matching commit into one list; a filter that passes on error | A scan of commits with their own layout, or as column batches the host decodes. Filter, group, order and limit as in any plan | Plan | 3, 6 |
| 19 | Time travel by `cid` | Documents rebuilt per cid; a filter evaluator of its own | The host rebuilds the documents and hands the rows in; sagax filters and renders | Host source | 3 |
| 20 | `_version` field | Commits fetched per result document | Nest join from a document to its commits | Plan | 3 |
| 21 | Explain: simple, debug, execute | A second copy of the routing | The typed plan is what explain prints; execute counts come from per-operator counters in the run | Plan | 1, 3; Go-shaped counters in 8 |
| 22 | Vector similarity | A JSON array turned into `Vec<f64>` per row; a routed search drops the index's distances and computes them again | A vector column type; distance functions as SIMD kernels (plan 2.12). Routed: the index is a host source of document ids and distances, joined by key, and the distance is used as it is | Plan, Host source | 3 |
| 23 | BM25 | Every posting of every term collected before planning | The postings scan lends columns (document id, term frequency, field length); sagax computes the score and keeps the top k | Host source, Plan | 6 |
| 24 | Hybrid search | Two GraphQL queries and a fusion step | Two ranked inputs in one plan, fused by document id | Plan | 6 |
| 25 | Chunk similarity | Per chunk, a value turned into JSON and then into `Vec<f64>` | Chunk scan or search source, max per parent, join to the parent | Plan | 6 |
| 26 | Live view | The view's select rebuilt from JSON for every plan; the user's filter not pushed into the source | The host inlines the view's plan as a sub-plan when it lowers, so the filter reaches the source | Plan | 8 |
| 27 | Read of a materialized view | The whole cache decoded into one list | An ordinary scan of the view's rows | Plan | 3 |
| 28 | Lens on read | A new WASM store per document per hop; the migrated document written back during the read | One host step per page, for the rows whose version differs | Host step | 3 |

## 2. Writes and maintenance (10)

| # | Use case | Today, from the inventory | On sagax | Way | Phase |
|---|---|---|---|---|---|
| 29 | Index upkeep on a write | Values extracted from the old and the new document per index | A kept plan per index over the old and the new row: unnest arrays and JSON leaves, the product for a composite index, the host's key encoder, into a key sink | Kept plan | 3 |
| 30 | Draining a deferred index | The same, per owed document | The same kept plan over pages of owed documents | Kept plan | 3 |
| 31 | Index backfill | Per document: lens, extract, save; 256 per page | Scan, lens as a host step, the extraction of row 29, key sink. The host writes each page | Plan | 3 |
| 32 | Full-text postings | Tokenizer per document | The tokenizer is the host's, called once per page; its tokens are unnested into the key sink | Host step | 3 |
| 33 | Vector insert | Insert into the vector engine | Not a query computation | Host | |
| 34 | Embeddings | A remote call | Resolved by the host before the transaction, as its house rules require | Host | |
| 35 | Finding the targets of update, delete, upsert by filter | The whole collection loaded into one list; no index used | The same plan a read would get (index scan, filter), into an id sink, streamed | Plan | 3 |
| 36 | Truncate with a filter | Planner, pages of 1000 | The same, into an id sink | Plan | 3 |
| 37 | Update operators: set, increment, insert, delete, replace | Applied per target | They build CRDT changes; that is the write path | Host | |
| 38 | Defaults and validation on create | Checked per document | The write path. A check as a kept plan is possible later and is not planned | Host | |

Checking a target again inside the write transaction (update does this today, one fetch per id) is a
kept plan over the rows that transaction read.

## 3. Events and background work (8)

| # | Use case | Today, from the inventory | On sagax | Way | Phase |
|---|---|---|---|---|---|
| 39 | Subscription | For every update event and every subscriber: parse, plan and run the whole query | One kept plan per subscription, run on the event's row. No parsing, no planning | Kept plan | 3 |
| 40 | Event stream gate | One query per event | A kept plan, with the access check as a host step | Kept plan | 3 |
| 41 | Replication push filter | A parsed filter cached by its text; an evaluator with no coercion | One kept plan per replicator filter, run on the document | Kept plan | 3 |
| 42 | Replication receive callback | An opaque callback of the embedding application | Not a query computation | Host | |
| 43 | View refresh | The full result held in memory | A plan into a write sink, page by page | Plan | 6 |
| 44 | Downsample job | Every source document on every tick; 2 read transactions per document | Scan of commits, a time bucket function, group by, write sink. Reading only what is new is a host change | Plan | 6 |
| 45 | Downsample GC | Every source document | Scan and filter into an id sink | Plan | 3 |
| 46 | Backup export | The whole database as one string | A plan into a streaming sink bounded in bytes | Plan | 3 |

## 4. Other (6)

| # | Use case | Today, from the inventory | On sagax | Way | Phase |
|---|---|---|---|---|---|
| 47 | Backup import | The file parsed whole, written in batches | The write path | Host | |
| 48 | Access check on a read (ACP) | One awaited call per row, 16 in flight | One host step per page: all document ids in, a bitmap out. It keeps its place: after the scan filter and the joins, before similarity, grouping, aggregates, order and limit | Host step | 3 |
| 49 | Access check on a mutation | One call per target, in sequence | One host step per page of targets | Host step | 3 |
| 50 | Searchable-encryption filter | Strict equality on the stored value | A filter with the dialect's strict equality function. A remote encrypted query is a host source of ids | Plan, Host source | 3 |
| 51 | Postgres wire: translation | SQL turned into GraphQL text and parsed three times | The host lowers SQL to a sagax plan directly. A prepared statement keeps its handle | Plan | 8 |
| 52 | Postgres wire: join, HAVING, DISTINCT, set operations | Evaluators of their own, with wrong results over joins | Hash join with its ON predicate, a filter above group by, distinct, union, intersect, except, count of distinct values | Plan | 6 |

## What this adds to sagax

The plan before this annex named scan, index scan, filter, project, limit, top-k, ungrouped
aggregate, keyed lookup join, sort, group by and hash join. Full coverage needs these as well. Each
is now in the plan (2.4, 2.12, 2.14) and has a phase.

| Addition | Needed by rows | Phase |
|---|---|---|
| Nested results: a list of child rows inside a parent row, streamed | 8, 11, 13, 20 | 3 |
| Rows handed in by the host as a source, and kept plans | 19, 29, 30, 39, 40, 41 | 3 |
| Semi join and anti join | 4, 14 | 3, 6 |
| Unnest (array elements, JSON leaves, tokens) and a key sink | 29, 30, 31, 32 | 3 |
| A JSON value type: path access, contains, contained in, has key | 1, 2, 29 | 1, 3 |
| List predicates: any, all, none | 1, 2 | 3 |
| A vector type and distance functions | 22, 25 | 1, 3 |
| Score columns from a host source, and rank fusion | 22, 23, 24 | 3, 6 |
| Reverse scan and tuple comparison for cursors | 7 | 3 |
| Sort inside equal-prefix groups | 5 | 6 |
| Top-k per parent | 13 | 6 |
| Distinct, set operations, count of distinct values | 52 | 6 |
| A time bucket function | 44 | 6 |
| Per-operator counters | 21 | 3 |

## One evaluator in place of seven

The inventory found seven filter evaluators and four sort comparators that do not agree:

- `Filter::matches` coerces types and parses datetimes on every comparison.
- `matches_json_object` compares with no coercion; replication reuses it.
- `matches_document_filter` rebuilds its field mapping on every call.
- The commit filter treats an operator it does not know as a match, and an error as a match.
- The searchable-encryption filter uses strict equality.
- Root order, child order, `_group` order and commit order each compare differently.
- The Postgres surface has its own join, HAVING, DISTINCT and set-operation code.

On sagax there is one evaluator. Each meaning is a named function in the dialect (equality with
coercion and strict equality are two functions), and the host says which one a use gets when it
lowers. What each use should mean is a behaviour question for defradb.rs: it is decided there, in
`reqs/`, against Go, as part of Phase 8. sagax does not decide it and does not hide it.

## What sagax cannot make faster: host prerequisites

These costs are in the host's read path. sagax does not touch them, and they bound what any query
engine can gain. E0 measures each one's share before Phase 1.

| # | Cost today | Evidence | What the host must provide |
|---|---|---|---|
| P1 | A request is parsed up to 3 times, a mutation up to 4; no parse or plan cache | Inventory, part 2 | One parse; D13 decides whether a kept result is found by request bytes |
| P2 | 3 awaited point reads per document in a scan (id map, deleted flag, version) before any filter | `db/src/collection/stream.rs:97` | A page that carries the id, the deleted flag and the version with each row |
| P3 | A scan decodes every field and copies every name and value | `crdt/src/stored.rs:202` | The raw stored bytes in the page; sagax decodes what the plan reads |
| P4 | `get_by_ids` awaits once per id, about 3 reads each | `db/src/read/doc.rs:193` | A batched point read (D7) |
| P5 | The response is one JSON value built in memory; nothing streams | Inventory, part 2 | A sink that writes to the wire as rows arrive |
| P6 | Every planned query clones every collection version of the schema | `query/src/runner/query/nested.rs:61` | A shared catalog snapshot |
| P7 | The downsample job reads every source document every 250 ms | `db/src/downsample/task.rs:16` | Reading only new commits |
| P8 | An access check is one awaited call per row | `query/src/plan/permission_filter.rs:412` | A check that takes a page of ids |

## Gaps

- Many kept plans against one row (thousands of subscriptions and one event): each plan runs in
  turn. Matching all of them at once, by indexing the predicates, is not planned. Deferred, with
  the measurement that would justify it: subscriptions per event in a real deployment.
- Rows 33, 34, 37, 38, 42 and 47 stay in the host by design. They are writes, remote calls or
  callbacks.
- Not confirmed in the inventory, so not confirmed here: `latestCommits` as a query root, whether a
  top-level `_count` parses, defaults applied at read time, whether lens migration runs before the
  filter, and whether `SELECT *` works on the Postgres surface.
