---------------------------- MODULE KeptStore ----------------------------
\* The kept row store (docs/plans/perf/2-kept-rows-and-output.md, section A): rows are appended
\* to pages (Ingest), a closed page spills when the store is at budget and the run is flushed
\* (Spill), a sort merge reads pages back, emits rows in key order from the pages it holds in
\* memory, and releases each page once its rows are out (Merge), then ends (Done). One ledger
\* unit is one page; a large value rides with its page and is written to spill at most once.
\* The merge reads back only the page it needs next, so weak fairness is enough for progress.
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
    avail,        \* copies of each row held by pages in memory, for the merge to emit
    out,          \* rows emitted, in order
    work,         \* rows emitted since the last resume
    parked,       \* the run yielded to the host and has not been resumed
    phase         \* "Ingest", "Spill", "Merge", "Done"

vars == <<mem, spilled, released, largeSpilled, largeWrites, pageOf, charged, held, runs, avail,
          out, work, parked, phase>>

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
InMemory == {r \in Rows : avail[r] > 0}
\* The smallest row among the pages in memory: what the merge emits.
MinRow == CHOOSE r \in InMemory : \A s \in InMemory : Before(r, s)
RECURSIVE Sorted(_)
Sorted(S) == IF S = {} THEN <<>>
             ELSE LET m == CHOOSE r \in S : \A s \in S : Before(r, s)
                  IN <<m>> \o Sorted(S \ {m})
\* The arrival-stable sort of the rows by key.
Expected == Sorted(Rows)
LargesOn(p) == {r \in Large : pageOf[r] = p}
Closed(p) == \A r \in Rows : PageOfRow(r) = p => pageOf[r] # 0
Done(p) == \A r \in Rows : PageOfRow(r) = p => r \in Emitted

ChargedCoversHeld == charged >= held

HeldWithinGrant == held <= GrantPages

PageOneState ==
    /\ mem \cap spilled = {}
    /\ mem \cap released = {}
    /\ spilled \cap released = {}

\* The rows out repeat no row and are a prefix of the sort by key.
ReadBackExactlyOnce ==
    /\ \A i, j \in DOMAIN out : i # j => out[i] # out[j]
    /\ Len(out) <= N /\ out = SubSeq(Expected, 1, Len(out))

RowConservation ==
    /\ \A r \in Rows : pageOf[r] # 0 => pageOf[r] \in Allocated
    /\ \A r \in Rows : avail[r] <= 1
    /\ phase = "Done" => out = Expected

LargeWrittenOnce == \A r \in Large : largeWrites[r] <= 1

ZeroLeakAtDone ==
    phase = "Done" => (charged = 0 /\ held = 0 /\ mem = {} /\ spilled = {} /\ largeSpilled = {}
                         /\ out = Expected)

Init ==
    /\ mem = {} /\ spilled = {} /\ released = {}
    /\ largeSpilled = {}
    /\ largeWrites = [r \in Large |-> 0]
    /\ pageOf = [r \in Rows |-> 0]
    /\ charged = 0 /\ held = 0
    /\ runs = {} /\ avail = [r \in Rows |-> 0] /\ out = <<>> /\ work = 0 /\ parked = FALSE
    /\ phase = "Ingest"

\* The ledger charges the page before it exists; the seeded bug allocates first.
AllocPage ==
    /\ phase = "Ingest"
    /\ NextAppend <= N
    /\ PageOfRow(NextAppend) = NextPage
    /\ Cardinality(mem) < Budget
    /\ charged < GrantPages
    /\ mem' = mem \cup {NextPage}
    /\ held' = held + 1
    /\ charged' = IF Bug = "ChargeAfterAlloc" THEN charged ELSE charged + 1
    /\ UNCHANGED <<spilled, released, largeSpilled, largeWrites, pageOf, runs, avail, out, work,
                   parked, phase>>

\* The seeded bug holds the page first; the ledger is charged here, later.
ChargeLate ==
    /\ Bug = "ChargeAfterAlloc"
    /\ charged < held
    /\ charged' = charged + 1
    /\ UNCHANGED <<mem, spilled, released, largeSpilled, largeWrites, pageOf, held, runs, avail,
                   out, work, parked, phase>>

AppendRow ==
    /\ phase = "Ingest"
    /\ NextAppend <= N
    /\ PageOfRow(NextAppend) \in mem
    /\ pageOf' = [pageOf EXCEPT ![NextAppend] = PageOfRow(NextAppend)]
    /\ avail' = [avail EXCEPT ![NextAppend] = 1]
    /\ phase' = IF NextAppend = N THEN "Spill" ELSE "Ingest"
    /\ UNCHANGED <<mem, spilled, released, largeSpilled, largeWrites, charged, held, runs, out,
                   work, parked>>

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
       /\ avail' = [r \in Rows |-> IF PageOfRow(r) = p THEN 0 ELSE avail[r]]
       /\ UNCHANGED <<released, pageOf, out, work, parked, phase>>

\* A closed page spills when the store is at budget while rows arrive, and any closed page spills
\* when the run is flushed at the end of the input.
SpillPage(p) ==
    /\ \/ phase = "Ingest" /\ Cardinality(mem) >= Budget
       \/ phase = "Spill"
    /\ p \in mem
    /\ Closed(p)
    /\ SpillOf(p)

\* The flush is over: the merge starts.
StartMerge ==
    /\ phase = "Spill"
    /\ phase' = "Merge"
    /\ UNCHANGED <<mem, spilled, released, largeSpilled, largeWrites, pageOf, charged, held, runs,
                   avail, out, work, parked>>

\* The merge reads back the spilled page holding its next row, charged first; the spill copy is
\* dropped and the rows not yet out become available.
ReadBack(p) ==
    /\ phase = "Merge"
    /\ ~parked
    /\ Pending # {}
    /\ p = PageOfRow(NextRow)
    /\ p \in spilled
    /\ Cardinality(mem) < Budget
    /\ charged < GrantPages
    /\ mem' = mem \cup {p}
    /\ spilled' = IF Bug = "ReadTwice" THEN spilled ELSE spilled \ {p}
    /\ charged' = charged + 1
    /\ held' = held + 1
    /\ runs' = runs \cup {p}
    /\ avail' = [r \in Rows |-> IF PageOfRow(r) = p /\ r \notin Emitted THEN avail[r] + 1
                                                                       ELSE avail[r]]
    /\ UNCHANGED <<released, largeSpilled, largeWrites, pageOf, out, work, parked, phase>>

\* At budget with the next page in spill, evict a resident page that still has rows to emit.
CascadeMerge(p) ==
    /\ phase = "Merge"
    /\ ~parked
    /\ Pending # {}
    /\ PageOfRow(NextRow) \in spilled
    /\ p \in mem
    /\ p # PageOfRow(NextRow)
    /\ ~Done(p)
    /\ Cardinality(mem) >= Budget
    /\ SpillOf(p)

\* The merge emits the smallest row of the pages it holds in memory, once the page of the next row
\* in key order is among them.
EmitRow ==
    /\ phase = "Merge"
    /\ ~parked
    /\ Pending # {}
    /\ work < YieldEvery
    /\ PageOfRow(NextRow) \in mem
    /\ InMemory # {}
    /\ out' = Append(out, MinRow)
    /\ avail' = [avail EXCEPT ![MinRow] = @ - 1]
    /\ work' = work + 1
    /\ UNCHANGED <<mem, spilled, released, largeSpilled, largeWrites, pageOf, charged, held, runs,
                   parked, phase>>

Yield ==
    /\ phase = "Merge"
    /\ ~parked
    /\ work >= YieldEvery
    /\ parked' = TRUE
    /\ UNCHANGED <<mem, spilled, released, largeSpilled, largeWrites, pageOf, charged, held, runs,
                   avail, out, work, phase>>

HostResume ==
    /\ phase = "Merge"
    /\ parked
    /\ parked' = FALSE
    /\ work' = 0
    /\ UNCHANGED <<mem, spilled, released, largeSpilled, largeWrites, pageOf, charged, held, runs,
                   avail, out, phase>>

\* A page whose rows are all out is given back and its charge returned, only after a resume,
\* when no chunk gathered from it is held. The seeded bug returns the charge of a released page
\* again.
Release(p) ==
    /\ phase = "Merge"
    /\ ~parked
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
    /\ UNCHANGED <<spilled, largeWrites, pageOf, avail, out, work, parked, phase>>

Finish ==
    /\ phase = "Merge"
    /\ ~parked
    /\ Len(out) = N
    /\ released = Pages
    /\ phase' = "Done"
    /\ UNCHANGED <<mem, spilled, released, largeSpilled, largeWrites, pageOf, charged, held, runs,
                   avail, out, work, parked>>

Stutter == phase = "Done" /\ UNCHANGED vars

Next ==
    \/ AllocPage
    \/ ChargeLate
    \/ AppendRow
    \/ StartMerge
    \/ \E p \in Pages : SpillPage(p) \/ ReadBack(p) \/ CascadeMerge(p) \/ Release(p)
    \/ EmitRow
    \/ Yield
    \/ HostResume
    \/ Finish
    \/ Stutter

\* Weak fairness on every action: the merge reads back only the page it needs, so no other
\* action can disable that read again and again.
Spec ==
    /\ Init
    /\ [][Next]_vars
    /\ WF_vars(AllocPage)
    /\ WF_vars(ChargeLate)
    /\ WF_vars(AppendRow)
    /\ WF_vars(\E p \in Pages : SpillPage(p))
    /\ WF_vars(StartMerge)
    /\ WF_vars(\E p \in Pages : ReadBack(p))
    /\ WF_vars(\E p \in Pages : CascadeMerge(p))
    /\ WF_vars(EmitRow)
    /\ WF_vars(Yield)
    /\ WF_vars(HostResume)
    /\ WF_vars(\E p \in Pages : Release(p))
    /\ WF_vars(Finish)

FinishCompletes == <>(phase = "Done")

=============================================================================
