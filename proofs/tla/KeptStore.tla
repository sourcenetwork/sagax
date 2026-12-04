---------------------------- MODULE KeptStore ----------------------------
\* The kept row store (docs/plans/perf/2-kept-rows-and-output.md, section A): rows are appended
\* to pages, a closed page spills when the store is at budget, a sort merge reads pages back,
\* emits rows in key order, and releases each page once its rows are out. One ledger unit is one
\* page; a large value rides with its page and is written to spill at most once.
\*
\* Bug selects one seeded defect (the red configs): ChargeAfterAlloc, DoubleRelease, ReadTwice,
\* RewriteLarge. Bug = none is the real protocol.
EXTENDS Naturals, Integers, Sequences, FiniteSets

CONSTANTS
    Keys,         \* sort key of each row, in arrival order (duplicates allowed)
    Large,        \* rows whose value is stored out of line
    RowsPerPage,  \* rows a page holds
    GrantPages,   \* pages the run's ledger grants
    Budget,       \* pages the store may hold in memory
    Bug

VARIABLES
    mem,          \* pages in memory
    spilled,      \* pages whose only copy is in spill
    released,     \* pages given back
    largeSpilled, \* large rows with a copy in spill
    largeWrites,  \* spill writes made for each large row
    pageOf,       \* page of each appended row, 0 before it is appended
    charged,      \* pages the ledger has charged
    held,         \* pages the store actually holds
    runs,         \* pages read back from spill and still in memory
    out,          \* rows emitted, in order
    work,         \* rows emitted since the last resume
    phase         \* "Build", "Merge", "Yielded", "Done"

vars == <<mem, spilled, released, largeSpilled, largeWrites, pageOf, charged, held, runs, out,
          work, phase>>

\* The model's sort keys (a cfg cannot hold a sequence): row 1 sorts last but one, rows 2 and 3 tie.
KeysDef == <<2, 1, 1, 3>>

N == Len(Keys)
Rows == 1..N
PageOfRow(r) == (r - 1) \div RowsPerPage + 1
NPages == PageOfRow(N)
Pages == 1..NPages
YieldEvery == 2

ASSUME /\ N > 0 /\ Large \subseteq Rows /\ RowsPerPage > 0 /\ Budget > 0 /\ GrantPages > 0
       /\ Bug \in {"none", "ChargeAfterAlloc", "DoubleRelease", "ReadTwice", "RewriteLarge"}

Allocated == mem \cup spilled \cup released
NextPage == Cardinality(Allocated) + 1
Appended == {r \in Rows : pageOf[r] # 0}
NextAppend == Cardinality(Appended) + 1
Emitted == {out[i] : i \in DOMAIN out}
Pending == Rows \ Emitted
Before(r, s) == Keys[r] < Keys[s] \/ (Keys[r] = Keys[s] /\ r <= s)
NextRow == CHOOSE r \in Pending : \A s \in Pending : Before(r, s)
LargesOn(p) == {r \in Large : pageOf[r] = p}
Closed(p) == \A r \in Rows : PageOfRow(r) = p => pageOf[r] # 0
Done(p) == \A r \in Rows : PageOfRow(r) = p => r \in Emitted

ChargedCoversHeld == charged >= held

HeldWithinGrant == held <= GrantPages

PageOneState ==
    /\ mem \cap spilled = {}
    /\ mem \cap released = {}
    /\ spilled \cap released = {}

\* A page read back from spill and resident has no spill copy left.
ReadBackExactlyOnce == runs \cap spilled = {}

RowConservation ==
    /\ \A r \in Rows : pageOf[r] # 0 => pageOf[r] \in Allocated
    /\ \A i, j \in DOMAIN out : i # j => out[i] # out[j]
    /\ phase = "Done" =>
        /\ Len(out) = N
        /\ \A i, j \in DOMAIN out : i < j => Before(out[i], out[j])

LargeWrittenOnce == \A r \in Large : largeWrites[r] <= 1

ZeroLeakAtDone ==
    phase = "Done" => (charged = 0 /\ held = 0 /\ mem = {} /\ spilled = {} /\ largeSpilled = {})

Init ==
    /\ mem = {} /\ spilled = {} /\ released = {}
    /\ largeSpilled = {}
    /\ largeWrites = [r \in Large |-> 0]
    /\ pageOf = [r \in Rows |-> 0]
    /\ charged = 0 /\ held = 0
    /\ runs = {} /\ out = <<>> /\ work = 0
    /\ phase = "Build"

\* The ledger charges the page before it exists; the seeded bug allocates first.
AllocPage ==
    /\ phase = "Build"
    /\ NextAppend <= N
    /\ PageOfRow(NextAppend) = NextPage
    /\ Cardinality(mem) < Budget
    /\ charged < GrantPages
    /\ mem' = mem \cup {NextPage}
    /\ held' = held + 1
    /\ charged' = IF Bug = "ChargeAfterAlloc" THEN charged ELSE charged + 1
    /\ UNCHANGED <<spilled, released, largeSpilled, largeWrites, pageOf, runs, out, work, phase>>

AppendRow ==
    /\ phase = "Build"
    /\ NextAppend <= N
    /\ PageOfRow(NextAppend) \in mem
    /\ pageOf' = [pageOf EXCEPT ![NextAppend] = PageOfRow(NextAppend)]
    /\ phase' = IF NextAppend = N THEN "Merge" ELSE "Build"
    /\ UNCHANGED <<mem, spilled, released, largeSpilled, largeWrites, charged, held, runs, out,
                   work>>

\* Evict page p: write it, and write each large value of it that has no spill copy yet.
SpillOf(p) ==
    LET written == IF Bug = "RewriteLarge" THEN LargesOn(p) ELSE LargesOn(p) \ largeSpilled
    IN /\ mem' = mem \ {p}
       /\ spilled' = spilled \cup {p}
       /\ charged' = charged - 1
       /\ held' = held - 1
       /\ largeSpilled' = largeSpilled \cup LargesOn(p)
       /\ largeWrites' = [r \in Large |-> IF r \in written THEN largeWrites[r] + 1
                                                          ELSE largeWrites[r]]
       /\ runs' = runs \ {p}
       /\ UNCHANGED <<released, pageOf, out, work, phase>>

\* A closed page spills when the store is at budget.
SpillPage(p) ==
    /\ phase = "Build"
    /\ p \in mem
    /\ Closed(p)
    /\ Cardinality(mem) >= Budget
    /\ SpillOf(p)

\* The merge reads a spilled page back into memory, charged first; the spill copy is dropped.
ReadBack(p) ==
    /\ phase = "Merge"
    /\ p \in spilled
    /\ Cardinality(mem) < Budget
    /\ charged < GrantPages
    /\ mem' = mem \cup {p}
    /\ spilled' = IF Bug = "ReadTwice" THEN spilled ELSE spilled \ {p}
    /\ charged' = charged + 1
    /\ held' = held + 1
    /\ runs' = runs \cup {p}
    /\ UNCHANGED <<released, largeSpilled, largeWrites, pageOf, out, work, phase>>

\* At budget with the next page in spill, evict a resident page that still has rows to emit.
CascadeMerge(p) ==
    /\ phase = "Merge"
    /\ Len(out) < N
    /\ PageOfRow(NextRow) \in spilled
    /\ p \in mem
    /\ p # PageOfRow(NextRow)
    /\ ~Done(p)
    /\ Cardinality(mem) >= Budget
    /\ SpillOf(p)

EmitRow ==
    /\ phase = "Merge"
    /\ Len(out) < N
    /\ work < YieldEvery
    /\ PageOfRow(NextRow) \in mem
    /\ out' = Append(out, NextRow)
    /\ work' = work + 1
    /\ UNCHANGED <<mem, spilled, released, largeSpilled, largeWrites, pageOf, charged, held, runs,
                   phase>>

Yield ==
    /\ phase = "Merge"
    /\ work >= YieldEvery
    /\ phase' = "Yielded"
    /\ UNCHANGED <<mem, spilled, released, largeSpilled, largeWrites, pageOf, charged, held, runs,
                   out, work>>

HostResume ==
    /\ phase = "Yielded"
    /\ phase' = "Merge"
    /\ work' = 0
    /\ UNCHANGED <<mem, spilled, released, largeSpilled, largeWrites, pageOf, charged, held, runs,
                   out>>

\* A page whose rows are all out is given back and its charge returned, only after a resume,
\* when no chunk gathered from it is held. The seeded bug returns the charge of a released page
\* again.
Release(p) ==
    /\ phase = "Merge"
    /\ \/ /\ p \in mem
          /\ Done(p)
          /\ mem' = mem \ {p}
          /\ released' = released \cup {p}
          /\ charged' = charged - 1
          /\ held' = held - 1
          /\ largeSpilled' = largeSpilled \ LargesOn(p)
       \/ /\ Bug = "DoubleRelease"
          /\ p \in released
          /\ charged' = charged - 1
          /\ UNCHANGED <<mem, released, held, largeSpilled>>
    /\ runs' = runs \ {p}
    /\ UNCHANGED <<spilled, largeWrites, pageOf, out, work, phase>>

Finish ==
    /\ phase = "Merge"
    /\ Len(out) = N
    /\ released = Pages
    /\ phase' = "Done"
    /\ UNCHANGED <<mem, spilled, released, largeSpilled, largeWrites, pageOf, charged, held, runs,
                   out, work>>

Stutter == phase = "Done" /\ UNCHANGED vars

Next ==
    \/ AllocPage
    \/ AppendRow
    \/ \E p \in Pages : SpillPage(p) \/ ReadBack(p) \/ CascadeMerge(p) \/ Release(p)
    \/ EmitRow
    \/ Yield
    \/ HostResume
    \/ Finish
    \/ Stutter

ReadBackNeeded == \E p \in Pages : p = PageOfRow(NextRow) /\ ReadBack(p)

\* Strong fairness on the read back of the page the merge needs: a prefetch and an eviction of
\* another page cannot repeat forever while it is enabled again and again.
Spec ==
    /\ Init
    /\ [][Next]_vars
    /\ WF_vars(AllocPage)
    /\ WF_vars(AppendRow)
    /\ WF_vars(\E p \in Pages : SpillPage(p))
    /\ WF_vars(\E p \in Pages : CascadeMerge(p))
    /\ SF_vars(Len(out) < N /\ ReadBackNeeded)
    /\ WF_vars(EmitRow)
    /\ WF_vars(Yield)
    /\ WF_vars(HostResume)
    /\ WF_vars(\E p \in Pages : Release(p))
    /\ WF_vars(Finish)

FinishCompletes == <>(phase = "Done")

=============================================================================
