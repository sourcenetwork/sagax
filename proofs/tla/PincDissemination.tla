------------------------- MODULE PincDissemination -------------------------
EXTENDS Naturals, Sequences

CONSTANTS Peers, KeyGen, InjectBug

VARIABLES
    lowered,        \* set of PlanKeys lowered locally
    compiled,       \* set of PlanKeys natively compiled locally
    callbackQueue,  \* events emitted from run_job only
    workerFiredCb,  \* TRUE if any callback was ever emitted outside run_job
    peerImported,   \* [Peers -> SUBSET Keys] plans imported by peers
    peerUsedNative  \* TRUE if any peer installed untrusted remote native code

vars == <<lowered, compiled, callbackQueue, workerFiredCb, peerImported, peerUsedNative>>

Keys == {1, 2}

TypeOK ==
    /\ lowered \subseteq Keys
    /\ compiled \subseteq Keys
    /\ callbackQueue \in Seq(Keys \X {"Lowered", "Compiled"})
    /\ workerFiredCb \in BOOLEAN
    /\ peerImported \in [Peers -> SUBSET Keys]
    /\ peerUsedNative \in BOOLEAN

CallbackOnlyInRunJob == ~workerFiredCb
RemoteNeverInstallsForeignNative == ~peerUsedNative

Init ==
    /\ lowered = {}
    /\ compiled = {}
    /\ callbackQueue = <<>>
    /\ workerFiredCb = FALSE
    /\ peerImported = [p \in Peers |-> {}]
    /\ peerUsedNative = FALSE

WorkerPrepare(k) ==
    /\ k \notin lowered
    /\ lowered' = lowered \cup {k}
    /\ IF InjectBug
       THEN workerFiredCb' = TRUE
       ELSE workerFiredCb' = workerFiredCb
    /\ UNCHANGED <<compiled, callbackQueue, peerImported, peerUsedNative>>

RunJobLowerEvent(k) ==
    /\ k \in lowered
    /\ Len(callbackQueue) < 4
    /\ callbackQueue' = Append(callbackQueue, <<k, "Lowered">>)
    /\ UNCHANGED <<lowered, compiled, workerFiredCb, peerImported, peerUsedNative>>

RunJobCompileEvent(k) ==
    /\ k \in lowered
    /\ k \notin compiled
    /\ Len(callbackQueue) < 4
    /\ compiled' = compiled \cup {k}
    /\ callbackQueue' = Append(callbackQueue, <<k, "Compiled">>)
    /\ UNCHANGED <<lowered, workerFiredCb, peerImported, peerUsedNative>>

PeerReceive(p) ==
    /\ Len(callbackQueue) > 0
    /\ LET ev == Head(callbackQueue)
           k == ev[1]
       IN /\ callbackQueue' = Tail(callbackQueue)
          /\ peerImported' = [peerImported EXCEPT ![p] = @ \cup {k}]
          /\ IF InjectBug
             THEN peerUsedNative' = TRUE
             ELSE peerUsedNative' = peerUsedNative
    /\ UNCHANGED <<lowered, compiled, workerFiredCb>>

Next ==
    \/ \E k \in Keys : WorkerPrepare(k)
    \/ \E k \in Keys : RunJobLowerEvent(k)
    \/ \E k \in Keys : RunJobCompileEvent(k)
    \/ \E p \in Peers : PeerReceive(p)

Spec == Init /\ [][Next]_vars

=============================================================================
