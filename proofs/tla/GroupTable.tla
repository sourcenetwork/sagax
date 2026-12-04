---------------------------- MODULE GroupTable ----------------------------
\* The spilling group table with one worker: the rows of a chunk stream are folded into groups,
\* the first table (G0) is spilled and its directory kept as a filter, a partition may spill, and
\* the rows that arrive after a spill wait in row streams until the settle applies them in
\* arrival order. The model keeps, per key, the log of the rows applied to its group.
\*
\* Bug injects one fault: "AbsorbOutOfOrder" (the settle takes G0's stream from the tail),
\* "AbsorbTwice" (a row stays in its stream after it was applied), "PartitionOrder" (the settle
\* takes a partition's stream from the tail), "SkipG0Filter" (a row whose key is in G0 goes to a
\* partition, so the key has two groups), and "ReleaseOnHandover" (a page given back before the
\* output read it, which this model has no page for and which KeptStore.tla covers).
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS Keys, Bug

N == Len(Keys)
KeySet == {Keys[i] : i \in 1..N}

VARIABLES
    nextIn,    \* next input row 1..N+1
    phase,     \* "Ingest", "Settle", "Done"
    spilled,   \* G0 was spilled; its directory is the filter
    pspilled,  \* the partition was spilled; its rows go to its stream
    g0,        \* keys with a group in G0
    part,      \* keys with a group in the partition table
    s0,        \* G0's row stream
    s1,        \* the partition's row stream
    log        \* per key, the rows applied to its group, in the order applied

vars == <<nextIn, phase, spilled, pspilled, g0, part, s0, s1, log>>

KeysDef == <<1, 1, 1, 2, 2, 2>>

RowsOf(k) == SelectSeq([i \in 1..N |-> i], LAMBDA r : Keys[r] = k)

TypeOK ==
    /\ nextIn \in 1..(N + 1)
    /\ phase \in {"Ingest", "Settle", "Done"}
    /\ spilled \in BOOLEAN
    /\ pspilled \in BOOLEAN
    /\ g0 \subseteq KeySet
    /\ part \subseteq KeySet

\* Every key's group is applied its rows in arrival order.
PerKeyArrivalOrder ==
    \A k \in KeySet : \A i, j \in 1..Len(log[k]) : i < j => log[k][i] < log[k][j]

\* No row is applied twice.
NoDoubleApply ==
    \A k \in KeySet : \A i, j \in 1..Len(log[k]) : i # j => log[k][i] # log[k][j]

\* A key has one group: never in both G0 and the partition.
OneGroupPerKey == g0 \cap part = {}

\* At the end every key's group holds exactly its rows, in arrival order.
CompleteAtDone ==
    phase = "Done" => \A k \in KeySet : log[k] = RowsOf(k)

Init ==
    /\ nextIn = 1
    /\ phase = "Ingest"
    /\ spilled = FALSE
    /\ pspilled = FALSE
    /\ g0 = {}
    /\ part = {}
    /\ s0 = <<>>
    /\ s1 = <<>>
    /\ log = [k \in KeySet |-> <<>>]

Apply(k, r) == log' = [log EXCEPT ![k] = Append(@, r)]

Ingest ==
    /\ phase = "Ingest"
    /\ nextIn <= N
    /\ LET k == Keys[nextIn] IN
       /\ nextIn' = nextIn + 1
       /\ IF ~spilled
          THEN /\ g0' = g0 \cup {k}
               /\ Apply(k, nextIn)
               /\ UNCHANGED <<part, s0, s1>>
          ELSE IF k \in g0 /\ Bug # "SkipG0Filter"
          THEN /\ s0' = Append(s0, nextIn)
               /\ UNCHANGED <<g0, part, s1, log>>
          ELSE IF pspilled
          THEN /\ s1' = Append(s1, nextIn)
               /\ UNCHANGED <<g0, part, s0, log>>
          ELSE /\ part' = part \cup {k}
               /\ Apply(k, nextIn)
               /\ UNCHANGED <<g0, s0, s1>>
    /\ UNCHANGED <<phase, spilled, pspilled>>

Spill ==
    /\ phase = "Ingest"
    /\ ~spilled
    /\ spilled' = TRUE
    /\ UNCHANGED <<nextIn, phase, pspilled, g0, part, s0, s1, log>>

SpillPartition ==
    /\ phase = "Ingest"
    /\ spilled
    /\ ~pspilled
    /\ pspilled' = TRUE
    /\ UNCHANGED <<nextIn, phase, spilled, g0, part, s0, s1, log>>

StartSettle ==
    /\ phase = "Ingest"
    /\ nextIn > N
    /\ phase' = "Settle"
    /\ UNCHANGED <<nextIn, spilled, pspilled, g0, part, s0, s1, log>>

\* Index of the row the settle takes from a stream of length n: the head, or the tail when the
\* fault says so.
Pick(n, tail) == IF tail THEN n ELSE 1

Without(s, i) == SubSeq(s, 1, i - 1) \o SubSeq(s, i + 1, Len(s))

Settle0 ==
    /\ phase = "Settle"
    /\ s0 # <<>>
    /\ LET i == Pick(Len(s0), Bug = "AbsorbOutOfOrder")
           r == s0[i]
       IN /\ Apply(Keys[r], r)
          /\ s0' = IF Bug = "AbsorbTwice" THEN s0 ELSE Without(s0, i)
    /\ UNCHANGED <<nextIn, phase, spilled, pspilled, g0, part, s1>>

Settle1 ==
    /\ phase = "Settle"
    /\ s1 # <<>>
    /\ LET i == Pick(Len(s1), Bug = "PartitionOrder")
           r == s1[i]
       IN /\ Apply(Keys[r], r)
          /\ part' = part \cup {Keys[r]}
          /\ s1' = IF Bug = "AbsorbTwice" THEN s1 ELSE Without(s1, i)
    /\ UNCHANGED <<nextIn, phase, spilled, pspilled, g0, s0>>

Finish ==
    /\ phase = "Settle"
    /\ s0 = <<>>
    /\ s1 = <<>>
    /\ phase' = "Done"
    /\ UNCHANGED <<nextIn, spilled, pspilled, g0, part, s0, s1, log>>

Stutter ==
    /\ phase = "Done"
    /\ UNCHANGED vars

Next ==
    \/ Ingest
    \/ Spill
    \/ SpillPartition
    \/ StartSettle
    \/ Settle0
    \/ Settle1
    \/ Finish
    \/ Stutter

Spec == Init /\ [][Next]_vars

=============================================================================
