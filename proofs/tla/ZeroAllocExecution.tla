------------------------- MODULE ZeroAllocExecution -------------------------
EXTENDS Naturals

CONSTANTS Workers, InjectBug

VARIABLES
    wsOwner,         \* [Workers -> {"none", "worker", "run"}] scratch ownership
    runActive,       \* [Workers -> BOOLEAN]
    crossAwaitHeld,  \* TRUE if workspace/run was ever held across an async host boundary
    rowsDecoded,     \* number of DFV01 parts decoded cleanly
    rowsEmitted      \* number of rows emitted via emit_chunk / emit_row

vars == <<wsOwner, runActive, crossAwaitHeld, rowsDecoded, rowsEmitted>>

TypeOK ==
    /\ wsOwner \in [Workers -> {"none", "worker", "run"}]
    /\ runActive \in [Workers -> BOOLEAN]
    /\ crossAwaitHeld \in BOOLEAN
    /\ rowsDecoded \in 0..4
    /\ rowsEmitted \in 0..4

ScratchSingleOwner ==
    \A w \in Workers : runActive[w] => (wsOwner[w] = "run")

NeverHeldAcrossAwait == ~crossAwaitHeld

EmittedWithinDecoded == rowsEmitted <= rowsDecoded

Init ==
    /\ wsOwner = [w \in Workers |-> "worker"]
    /\ runActive = [w \in Workers |-> FALSE]
    /\ crossAwaitHeld = FALSE
    /\ rowsDecoded = 0
    /\ rowsEmitted = 0

BeginSyncRun(w) ==
    /\ wsOwner[w] = "worker"
    /\ ~runActive[w]
    /\ wsOwner' = [wsOwner EXCEPT ![w] = "run"]
    /\ runActive' = [runActive EXCEPT ![w] = TRUE]
    /\ UNCHANGED <<crossAwaitHeld, rowsDecoded, rowsEmitted>>

DecodeDfv1(w) ==
    /\ runActive[w]
    /\ rowsDecoded < 4
    /\ rowsDecoded' = rowsDecoded + 1
    /\ UNCHANGED <<wsOwner, runActive, crossAwaitHeld, rowsEmitted>>

EmitChunk(w) ==
    /\ runActive[w]
    /\ rowsEmitted < rowsDecoded
    /\ rowsEmitted' = rowsEmitted + 1
    /\ UNCHANGED <<wsOwner, runActive, crossAwaitHeld, rowsDecoded>>

RecycleWorkspace(w) ==
    /\ runActive[w]
    /\ runActive' = [runActive EXCEPT ![w] = FALSE]
    /\ wsOwner' = [wsOwner EXCEPT ![w] = "worker"]
    /\ UNCHANGED <<crossAwaitHeld, rowsDecoded, rowsEmitted>>

AsyncYieldBoundary(w) ==
    IF runActive[w] /\ InjectBug
    THEN /\ crossAwaitHeld' = TRUE
         /\ UNCHANGED <<wsOwner, runActive, rowsDecoded, rowsEmitted>>
    ELSE /\ ~runActive[w]
         /\ UNCHANGED vars

Next ==
    \/ \E w \in Workers : BeginSyncRun(w)
    \/ \E w \in Workers : DecodeDfv1(w)
    \/ \E w \in Workers : EmitChunk(w)
    \/ \E w \in Workers : RecycleWorkspace(w)
    \/ \E w \in Workers : AsyncYieldBoundary(w)

Spec == Init /\ [][Next]_vars

=============================================================================
