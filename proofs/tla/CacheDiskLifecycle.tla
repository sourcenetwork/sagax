------------------------- MODULE CacheDiskLifecycle -------------------------
EXTENDS Naturals, FiniteSets

CONSTANTS SegIds, RecIds,
          InjectBug, UpgradeBug, CloseBug, DropBug, FenceBug,
          WaitSelfBug, HandoffLostBug, LockEarlyBug, EarlyIsClosedBug,
          ClosedChargedBug

InstIds == {1, 2}
StoreStates == {"OpenIdle", "OpenBusy", "Closing", "Taking", "Dropping", "Poisoned", "Closed"}

VARIABLES
    segState,      \* [SegIds -> {"Unused", "Active", "Sealed", "Evicted"}]
    codeWritten,   \* [RecIds -> SegIds \cup {0}]
    recWritten,    \* [RecIds -> BOOLEAN]
    synced,        \* [RecIds -> BOOLEAN]
    unlinked,      \* [SegIds -> BOOLEAN]
    recovered,     \* SUBSET RecIds resurrected after a simulated crash
    segVersion,    \* [SegIds -> 1..2] .sgax format a segment was opened under
    buildVersion,  \* 1..2 format the running build writes (2 after Upgrade)
    codeKept,      \* [RecIds -> BOOLEAN] stored native code is still trusted
    activeInst,    \* 0 (directory unlocked/closed) or 1..2 (open engine holding DirLock)
    storeState,    \* [InstIds -> StoreStates] store ownership state machine
    closedFlag,    \* [InstIds -> BOOLEAN] early refusal flag
    closePending,  \* [InstIds -> BOOLEAN] a close call has not returned yet
    closeCased,    \* [InstIds -> BOOLEAN] the close call has made its ownership CAS
    closeHandedOff,\* [InstIds -> BOOLEAN] the CAS handed the close to the holding StoreGuard
    closeFromJob,  \* [InstIds -> BOOLEAN] the close call runs on the job thread holding the store
    isClosedOut,   \* [InstIds -> BOOLEAN] what is_closed() reports
    lockHeld,      \* [InstIds -> BOOLEAN] the .sgax directory lock is held
    indexed,       \* [InstIds -> SUBSET RecIds] records in the shared index
    charged,       \* [InstIds -> 0..Cardinality(RecIds)] record memory ledger bytes charged
    storeHolds,    \* [InstIds -> [SegIds -> BOOLEAN]] SegmentStore holds reservation ref
    readers,       \* [InstIds -> [SegIds -> 0..1]] live external readers executing from inst i
    queuedRelease, \* [InstIds -> [SegIds -> BOOLEAN]] MappingRelease queued in inst i's ReleaseQueue
    unmapped,      \* [InstIds -> [SegIds -> BOOLEAN]] inst i's reservation was munmapped
    dropped,       \* [InstIds -> BOOLEAN] inst i has been dropped
    staleUnmap     \* SUBSET SegIds: stale raw unmaps left queued across close under DropBug

upg == <<segVersion, buildVersion, codeKept>>
mapVars == <<storeHolds, readers, queuedRelease, unmapped, staleUnmap>>
closeVars == <<storeState, closedFlag, closePending, closeCased, closeHandedOff, closeFromJob, isClosedOut, lockHeld, indexed, charged>>

vars == <<segState, codeWritten, recWritten, synced, unlinked, recovered,
          segVersion, buildVersion, codeKept, activeInst,
          storeState, closedFlag, closePending, closeCased, closeHandedOff, closeFromJob,
          isClosedOut, lockHeld, indexed, charged, storeHolds, readers, queuedRelease,
          unmapped, dropped, staleUnmap>>

TypeOK ==
    /\ segState \in [SegIds -> {"Unused", "Active", "Sealed", "Evicted"}]
    /\ codeWritten \in [RecIds -> (SegIds \cup {0})]
    /\ recWritten \in [RecIds -> BOOLEAN]
    /\ synced \in [RecIds -> BOOLEAN]
    /\ unlinked \in [SegIds -> BOOLEAN]
    /\ recovered \subseteq RecIds
    /\ segVersion \in [SegIds -> 1..2]
    /\ buildVersion \in 1..2
    /\ codeKept \in [RecIds -> BOOLEAN]
    /\ activeInst \in (InstIds \cup {0})
    /\ storeState \in [InstIds -> StoreStates]
    /\ closedFlag \in [InstIds -> BOOLEAN]
    /\ closePending \in [InstIds -> BOOLEAN]
    /\ closeCased \in [InstIds -> BOOLEAN]
    /\ closeHandedOff \in [InstIds -> BOOLEAN]
    /\ closeFromJob \in [InstIds -> BOOLEAN]
    /\ isClosedOut \in [InstIds -> BOOLEAN]
    /\ lockHeld \in [InstIds -> BOOLEAN]
    /\ indexed \in [InstIds -> SUBSET RecIds]
    /\ charged \in [InstIds -> 0..Cardinality(RecIds)]
    /\ storeHolds \in [InstIds -> [SegIds -> BOOLEAN]]
    /\ readers \in [InstIds -> [SegIds -> 0..1]]
    /\ queuedRelease \in [InstIds -> [SegIds -> BOOLEAN]]
    /\ unmapped \in [InstIds -> [SegIds -> BOOLEAN]]
    /\ dropped \in [InstIds -> BOOLEAN]
    /\ staleUnmap \subseteq SegIds

\* No instance's reservation is ever unmapped while any reader executes from it, and no segment is
\* marked Evicted while any reader still holds a mapping.
UnmapSafety ==
    /\ \A i \in InstIds, s \in SegIds : unmapped[i][s] => readers[i][s] = 0
    /\ \A s \in SegIds : segState[s] = "Evicted" => \A i \in InstIds : readers[i][s] = 0

\* A segment's reservation stays mapped while the owning store or any reader still references it.
LiveMappingNotClobbered ==
    \A i \in InstIds, s \in SegIds :
        (storeHolds[i][s] \/ readers[i][s] > 0) => ~unmapped[i][s]

CrashPrefixSoundness ==
    \A r \in recovered : synced[r] = TRUE

\* An upgrade does not delete an older-format segment: its records keep their bytecode and lose only code.
UpgradeKeepsBytecode ==
    [][(buildVersion = 1 /\ buildVersion' = 2)
        => \A s \in SegIds : segVersion[s] = 1 => unlinked'[s] = unlinked[s]]_vars

\* Native code written under an older format is never trusted: the record asks for a fresh compile.
OldCodeNeverKept ==
    \A r \in RecIds :
        codeKept[r] => (codeWritten[r] # 0 /\ segVersion[codeWritten[r]] = buildVersion)

\* The directory lock is not reported released while a job still holds the store.
LockReleasedNoJobHoldsStore ==
    \A i \in InstIds :
        (~lockHeld[i] /\ storeState[i] # "Closed") => storeState[i] \notin {"OpenBusy", "Closing"}

\* A final closed cache is empty and has returned everything it charged.
ClosedHasEmptyIndexNoCharges ==
    \A i \in InstIds :
        storeState[i] = "Closed" => indexed[i] = {} /\ charged[i] = 0

\* Taking, dropping or closed ownership always has the directory lock released.
FinalStatesReleasedLock ==
    \A i \in InstIds :
        storeState[i] \in {"Dropping", "Closed"} => ~lockHeld[i]

\* is_closed() becomes true only in the final state, after the lock is released.
IsClosedOnlyFinal ==
    \A i \in InstIds : isClosedOut[i] => (storeState[i] = "Closed" /\ ~lockHeld[i])

\* A close call, wherever called from, returns; a handed-off close finishes eventually.
EveryCloseCallReturns ==
    \A i \in InstIds : (closePending[i] ~> ~closePending[i])

HandedOffCloseFinishes ==
    \A i \in InstIds :
        (closedFlag[i] /\ storeState[i] = "Closing") ~> (storeState[i] = "Closed")

Init ==
    /\ segState = [s \in SegIds |-> "Unused"]
    /\ codeWritten = [r \in RecIds |-> 0]
    /\ recWritten = [r \in RecIds |-> FALSE]
    /\ synced = [r \in RecIds |-> FALSE]
    /\ unlinked = [s \in SegIds |-> FALSE]
    /\ recovered = {}
    /\ segVersion = [s \in SegIds |-> 1]
    /\ buildVersion = 1
    /\ codeKept = [r \in RecIds |-> FALSE]
    /\ activeInst = 1
    /\ storeState = [i \in InstIds |-> IF i = 1 THEN "OpenIdle" ELSE "Closed"]
    /\ closedFlag = [i \in InstIds |-> FALSE]
    /\ closePending = [i \in InstIds |-> FALSE]
    /\ closeCased = [i \in InstIds |-> FALSE]
    /\ closeHandedOff = [i \in InstIds |-> FALSE]
    /\ closeFromJob = [i \in InstIds |-> FALSE]
    /\ isClosedOut = [i \in InstIds |-> FALSE]
    /\ lockHeld = [i \in InstIds |-> i = 1]
    /\ indexed = [i \in InstIds |-> {}]
    /\ charged = [i \in InstIds |-> 0]
    /\ storeHolds = [i \in InstIds |-> [s \in SegIds |-> FALSE]]
    /\ readers = [i \in InstIds |-> [s \in SegIds |-> 0]]
    /\ queuedRelease = [i \in InstIds |-> [s \in SegIds |-> FALSE]]
    /\ unmapped = [i \in InstIds |-> [s \in SegIds |-> FALSE]]
    /\ dropped = [i \in InstIds |-> FALSE]
    /\ staleUnmap = {}

\* A background job acquires exclusive store ownership via CAS OpenIdle -> OpenBusy.
AcquireStore(i) ==
    /\ activeInst = i
    /\ storeState[i] = "OpenIdle"
    /\ storeState' = [storeState EXCEPT ![i] = "OpenBusy"]
    /\ UNCHANGED <<segState, codeWritten, recWritten, synced, unlinked, recovered,
                   segVersion, buildVersion, codeKept, activeInst, closedFlag,
                   closePending, closeCased, closeHandedOff, closeFromJob, isClosedOut, lockHeld, indexed, charged,
                   storeHolds, readers, queuedRelease, unmapped, dropped, staleUnmap>>

\* A normal job releases the store while no close has been requested.
GuardDrop(i) ==
    /\ storeState[i] = "OpenBusy"
    /\ ~(closePending[i] /\ closeFromJob[i])
    /\ storeState' = [storeState EXCEPT ![i] = "OpenIdle"]
    /\ UNCHANGED <<segState, codeWritten, recWritten, synced, unlinked, recovered,
                   segVersion, buildVersion, codeKept, activeInst, closedFlag,
                   closePending, closeCased, closeHandedOff, closeFromJob, isClosedOut, lockHeld, indexed, charged,
                   storeHolds, readers, queuedRelease, unmapped, dropped, staleUnmap>>

\* A job unwound on panic: the store is poisoned, never reused, and close later drops it.
GuardPanic(i) ==
    /\ storeState[i] = "OpenBusy"
    /\ ~(closePending[i] /\ closeFromJob[i])
    /\ storeState' = [storeState EXCEPT ![i] = "Poisoned"]
    /\ UNCHANGED <<segState, codeWritten, recWritten, synced, unlinked, recovered,
                   segVersion, buildVersion, codeKept, activeInst, closedFlag,
                   closePending, closeCased, closeHandedOff, closeFromJob, isClosedOut, lockHeld, indexed, charged,
                   storeHolds, readers, queuedRelease, unmapped, dropped, staleUnmap>>

OpenSegment(s) ==
    /\ activeInst # 0
    /\ storeState[activeInst] = "OpenBusy"
    /\ segState[s] = "Unused"
    /\ \A other \in SegIds : segState[other] # "Active"
    /\ segState' = [segState EXCEPT ![s] = "Active"]
    /\ segVersion' = [segVersion EXCEPT ![s] = buildVersion]
    /\ storeHolds' = [storeHolds EXCEPT ![activeInst][s] = TRUE]
    /\ unmapped' = [unmapped EXCEPT ![activeInst][s] = FALSE]
    /\ UNCHANGED <<buildVersion, codeKept, codeWritten, recWritten, synced, unlinked, recovered,
                   activeInst, closeVars, readers, queuedRelease, dropped, staleUnmap>>

WriteCode(r, s) ==
    /\ activeInst # 0
    /\ storeState[activeInst] = "OpenBusy"
    /\ segState[s] = "Active"
    /\ codeWritten[r] = 0
    /\ codeWritten' = [codeWritten EXCEPT ![r] = s]
    /\ codeKept' = [codeKept EXCEPT ![r] = TRUE]
    /\ UNCHANGED <<segVersion, buildVersion, segState, recWritten, synced, unlinked, recovered,
                   activeInst, closeVars, mapVars, dropped>>

WriteRecord(r) ==
    /\ activeInst # 0
    /\ storeState[activeInst] = "OpenBusy"
    /\ codeWritten[r] # 0
    /\ segState[codeWritten[r]] = "Active"
    /\ ~recWritten[r]
    /\ recWritten' = [recWritten EXCEPT ![r] = TRUE]
    /\ UNCHANGED <<upg, segState, codeWritten, synced, unlinked, recovered,
                   activeInst, closeVars, mapVars, dropped>>

SyncRecord(r) ==
    /\ activeInst # 0
    /\ storeState[activeInst] = "OpenBusy"
    /\ recWritten[r]
    /\ ~synced[r]
    /\ synced' = [synced EXCEPT ![r] = TRUE]
    /\ UNCHANGED <<upg, segState, codeWritten, recWritten, unlinked, recovered,
                   activeInst, closeVars, mapVars, dropped>>

SealSegment(s) ==
    /\ activeInst # 0
    /\ storeState[activeInst] = "OpenBusy"
    /\ segState[s] = "Active"
    /\ segState' = [segState EXCEPT ![s] = "Sealed"]
    /\ UNCHANGED <<upg, codeWritten, recWritten, synced, unlinked, recovered,
                   activeInst, closeVars, mapVars, dropped>>

AcquireMapping(i, s) ==
    /\ activeInst = i
    /\ storeState[i] # "Closed"
    /\ segState[s] \in {"Active", "Sealed"}
    /\ ~unlinked[s]
    /\ storeHolds[i][s]
    /\ ~unmapped[i][s]
    /\ readers[i][s] < 1
    /\ readers' = [readers EXCEPT ![i][s] = @ + 1]
    /\ UNCHANGED <<upg, segState, codeWritten, recWritten, synced, unlinked, recovered,
                   activeInst, closeVars, storeHolds, queuedRelease, unmapped, dropped, staleUnmap>>

\* A live reader finishes (even after Close) and moves its owned ExecutableMapping onto the
\* lossless deferred ReleaseQueue without calling munmap on the worker thread.
ReleaseMapping(i, s) ==
    /\ readers[i][s] > 0
    /\ readers' = [readers EXCEPT ![i][s] = @ - 1]
    /\ queuedRelease' = [queuedRelease EXCEPT ![i][s] = TRUE]
    /\ UNCHANGED <<upg, segState, codeWritten, recWritten, synced, unlinked, recovered,
                   activeInst, closeVars, storeHolds, unmapped, dropped, staleUnmap>>

\* A background job (or finish_close / drop) drains a queued MappingRelease. Its Arc<SegmentReservation>
\* unmaps the reservation if and only if neither the store nor any live reader still references it.
DrainRelease(i, s) ==
    /\ queuedRelease[i][s]
    /\ queuedRelease' = [queuedRelease EXCEPT ![i][s] = FALSE]
    /\ unmapped' = IF ~storeHolds[i][s] /\ readers[i][s] = 0
                   THEN [unmapped EXCEPT ![i][s] = TRUE]
                   ELSE unmapped
    /\ UNCHANGED <<upg, segState, codeWritten, recWritten, synced, unlinked, recovered,
                   activeInst, closeVars, storeHolds, readers, dropped, staleUnmap>>

UnlinkSegment(s) ==
    /\ activeInst # 0
    /\ storeState[activeInst] = "OpenBusy"
    /\ segState[s] = "Sealed"
    /\ ~unlinked[s]
    /\ unlinked' = [unlinked EXCEPT ![s] = TRUE]
    /\ storeHolds' = [storeHolds EXCEPT ![activeInst][s] = FALSE]
    /\ UNCHANGED <<upg, segState, codeWritten, recWritten, synced, recovered,
                   activeInst, closeVars, readers, queuedRelease, unmapped, dropped, staleUnmap>>

\* Evicted once unlinked and no instance still has live readers or queued releases (unless InjectBug).
ReclaimSegment(s) ==
    /\ activeInst # 0
    /\ storeState[activeInst] = "OpenBusy"
    /\ segState[s] = "Sealed"
    /\ unlinked[s]
    /\ (InjectBug \/ (\A i \in InstIds : readers[i][s] = 0 /\ ~queuedRelease[i][s]))
    /\ segState' = [segState EXCEPT ![s] = "Evicted"]
    /\ unmapped' = [i \in InstIds |-> [unmapped[i] EXCEPT ![s] = TRUE]]
    /\ UNCHANGED <<upg, codeWritten, recWritten, synced, unlinked, recovered,
                   activeInst, closeVars, storeHolds, readers, queuedRelease, dropped, staleUnmap>>

\* Index insertion and the Dekker fence pair with close: insert publishes the record and charges
\* memory, issues a SeqCst fence, then rechecks the early refusal flag and removes itself if close
\* won. Under FenceBug the recheck is skipped and the record stays charged in a closed cache.
InsertRecord(i, r) ==
    /\ (activeInst = i \/ (FenceBug /\ storeState[i] = "Closed"))
    /\ ( (~closedFlag[i] /\ storeState[i] \in {"OpenIdle", "OpenBusy"})
         \/ (FenceBug /\ storeState[i] = "Closed") )
    /\ r \notin indexed[i]
    /\ indexed' = [indexed EXCEPT ![i] = indexed[i] \cup {r}]
    /\ charged' = [charged EXCEPT ![i] = charged[i] + 1]
    /\ UNCHANGED <<upg, segState, codeWritten, recWritten, synced, unlinked, recovered,
                   activeInst, storeState, closedFlag, closePending, closeCased, closeHandedOff,
                   closeFromJob, isClosedOut, lockHeld, mapVars, dropped>>

\* Close step 1: publish refusal, then fence, then begin the close call.
CloseRequest(i, fromJob) ==
    /\ ~closedFlag[i]
    /\ ~closePending[i]
    /\ storeState[i] \in {"OpenIdle", "OpenBusy", "Poisoned"}
    /\ (fromJob => storeState[i] = "OpenBusy")
    /\ closedFlag' = [closedFlag EXCEPT ![i] = TRUE]
    /\ closePending' = [closePending EXCEPT ![i] = TRUE]
    /\ closeCased' = [closeCased EXCEPT ![i] = FALSE]
    /\ closeHandedOff' = [closeHandedOff EXCEPT ![i] = FALSE]
    /\ closeFromJob' = [closeFromJob EXCEPT ![i] = fromJob]
    /\ isClosedOut' = IF EarlyIsClosedBug
                     THEN [isClosedOut EXCEPT ![i] = TRUE]
                     ELSE isClosedOut
    /\ UNCHANGED <<upg, segState, codeWritten, recWritten, synced, unlinked, recovered,
                   activeInst, storeState, lockHeld, indexed, charged, mapVars, dropped>>

\* Close step 2: one CAS on store ownership. Idle or poisoned is taken by this thread; a busy
\* store is handed off to the in-flight StoreGuard::drop on the job thread.
CloseCas(i) ==
    /\ closePending[i]
    /\ ~closeCased[i]
    /\ storeState[i] \in {"OpenIdle", "OpenBusy", "Poisoned"}
    /\ storeState' = [storeState EXCEPT ![i] =
                        IF storeState[i] = "OpenBusy" THEN "Closing" ELSE "Taking"]
    /\ closeCased' = [closeCased EXCEPT ![i] = TRUE]
    /\ closeHandedOff' = [closeHandedOff EXCEPT ![i] = (storeState[i] = "OpenBusy")]
    /\ UNCHANGED <<upg, segState, codeWritten, recWritten, synced, unlinked, recovered,
                   activeInst, closedFlag, closePending, closeFromJob, isClosedOut,
                   lockHeld, indexed, charged, mapVars, dropped>>

\* Close step 3: return to the caller. A handed-off close returns at once; a self-close on the
\* job thread must not wait for its own guard under WaitSelfBug.
CloseReturn(i) ==
    /\ closePending[i]
    /\ closeCased[i]
    /\ IF closeHandedOff[i]
       THEN (storeState[i] = "Closing" /\ ~(WaitSelfBug /\ closeFromJob[i]))
            \/ storeState[i] = "Closed"
       ELSE storeState[i] = "Closed"
    /\ closePending' = [closePending EXCEPT ![i] = FALSE]
    /\ closeCased' = [closeCased EXCEPT ![i] = FALSE]
    /\ isClosedOut' = IF storeState[i] = "Closed"
                     THEN [isClosedOut EXCEPT ![i] = TRUE]
                     ELSE isClosedOut
    /\ UNCHANGED <<upg, segState, codeWritten, recWritten, synced, unlinked, recovered,
                   activeInst, storeState, closedFlag, closeHandedOff, closeFromJob,
                   lockHeld, indexed, charged, mapVars, dropped>>

\* StoreGuard::drop while closing: the job's guard takes ownership itself and finishes the close
\* on its own thread, even on unwind. Under HandoffLostBug it drops back to OpenIdle and the close
\* is lost.
GuardDropClosing(i) ==
    /\ storeState[i] = "Closing"
    /\ ~(closePending[i] /\ closeFromJob[i])
    /\ storeState' = [storeState EXCEPT ![i] =
                        IF HandoffLostBug THEN "OpenIdle" ELSE "Taking"]
    /\ UNCHANGED <<upg, segState, codeWritten, recWritten, synced, unlinked, recovered,
                   activeInst, closedFlag, closePending, closeCased, closeHandedOff, closeFromJob, isClosedOut,
                   lockHeld, indexed, charged, mapVars, dropped>>

\* Finish step 1: drop SegmentStore and its DirLock, releasing its reservation references.
\* Under CloseBug it unmaps reservations held by the store even with live readers.
\* Under DropBug draining before flushing leaves raw unmaps in staleUnmap until DropClosed.
\* Under LockEarlyBug the lock is released while a job still holds the store.
ReleaseLockEarly(i) ==
    /\ LockEarlyBug
    /\ storeState[i] \in {"OpenBusy", "Closing"}
    /\ lockHeld[i]
    /\ lockHeld' = [lockHeld EXCEPT ![i] = FALSE]
    /\ UNCHANGED <<upg, segState, codeWritten, recWritten, synced, unlinked, recovered,
                   activeInst, storeState, closedFlag, closePending, closeCased, closeHandedOff,
                   closeFromJob, isClosedOut, indexed, charged, mapVars, dropped>>

FinishDropStore(i) ==
    /\ storeState[i] = "Taking"
    /\ storeState' = [storeState EXCEPT ![i] = "Dropping"]
    /\ lockHeld' = [lockHeld EXCEPT ![i] = FALSE]
    /\ activeInst' = IF activeInst = i THEN 0 ELSE activeInst
    /\ segState' = [s \in SegIds |-> IF activeInst = i /\ segState[s] = "Active"
                                     THEN "Sealed" ELSE segState[s]]
    /\ storeHolds' = [storeHolds EXCEPT ![i] = [s \in SegIds |-> FALSE]]
    /\ queuedRelease' = [queuedRelease EXCEPT ![i] = [s \in SegIds |-> FALSE]]
    /\ unmapped' = IF CloseBug
                   THEN [unmapped EXCEPT ![i] = [s \in SegIds |->
                          unmapped[i][s] \/ storeHolds[i][s]]]
                   ELSE [unmapped EXCEPT ![i] = [s \in SegIds |->
                          unmapped[i][s] \/ (storeHolds[i][s] /\ readers[i][s] = 0)]]
    /\ staleUnmap' = IF DropBug
                     THEN staleUnmap \cup {s \in SegIds : storeHolds[i][s]}
                     ELSE staleUnmap
    /\ UNCHANGED <<upg, codeWritten, recWritten, synced, unlinked, recovered,
                   closedFlag, closePending, closeCased, closeHandedOff, closeFromJob, isClosedOut,
                   indexed, charged, readers, dropped>>

\* Finish step 2: clear the index and return charged bytes, then publish the final state.
\* Under ClosedChargedBug the final state is published without clearing the index or charges.
FinishClear(i) ==
    /\ storeState[i] = "Dropping"
    /\ storeState' = [storeState EXCEPT ![i] = "Closed"]
    /\ indexed' = IF ClosedChargedBug THEN indexed
                  ELSE [indexed EXCEPT ![i] = {}]
    /\ charged' = IF ClosedChargedBug THEN charged
                  ELSE [charged EXCEPT ![i] = 0]
    /\ isClosedOut' = [isClosedOut EXCEPT ![i] = TRUE]
    /\ UNCHANGED <<upg, segState, codeWritten, recWritten, synced, unlinked, recovered,
                   activeInst, closedFlag, closePending, closeCased, closeHandedOff, closeFromJob,
                   lockHeld, mapVars, dropped>>

\* Engine 2 reopens the unlocked directory while closed Engine 1 may still be alive and undropped,
\* acquiring its own fresh reservations for every sealed non-unlinked segment.
Reopen ==
    /\ activeInst = 0
    /\ ~dropped[2]
    /\ ~lockHeld[1] /\ ~lockHeld[2]
    /\ storeState[2] = "Closed"
    /\ activeInst' = 2
    /\ lockHeld' = [lockHeld EXCEPT ![2] = TRUE]
    /\ storeState' = [storeState EXCEPT ![2] = "OpenIdle"]
    /\ closedFlag' = [closedFlag EXCEPT ![2] = FALSE]
    /\ closePending' = [closePending EXCEPT ![2] = FALSE]
    /\ closeCased' = [closeCased EXCEPT ![2] = FALSE]
    /\ closeHandedOff' = [closeHandedOff EXCEPT ![2] = FALSE]
    /\ closeFromJob' = [closeFromJob EXCEPT ![2] = FALSE]
    /\ isClosedOut' = [isClosedOut EXCEPT ![2] = FALSE]
    /\ indexed' = [indexed EXCEPT ![2] = {}]
    /\ charged' = [charged EXCEPT ![2] = 0]
    /\ storeHolds' = [storeHolds EXCEPT ![2] = [s \in SegIds |-> segState[s] = "Sealed" /\ ~unlinked[s]]]
    /\ unmapped' = [unmapped EXCEPT ![2] = [s \in SegIds |-> FALSE]]
    /\ UNCHANGED <<upg, segState, codeWritten, recWritten, synced, unlinked, recovered,
                   readers, queuedRelease, dropped, staleUnmap>>

\* Dropping a closed engine drains its own remaining releases cleanly (reachable in green config).
\* Under DropBug, stale raw unmaps from Engine 1 also clobber the active reopened Engine 2's code.
DropClosed(i) ==
    /\ i # activeInst
    /\ ~dropped[i]
    /\ storeState[i] = "Closed"
    /\ ~lockHeld[i]
    /\ dropped' = [dropped EXCEPT ![i] = TRUE]
    /\ queuedRelease' = [queuedRelease EXCEPT ![i] = [s \in SegIds |-> FALSE]]
    /\ unmapped' = [j \in InstIds |->
                       [s \in SegIds |->
                           IF j = i /\ readers[i][s] = 0 /\ queuedRelease[i][s]
                           THEN TRUE
                           ELSE IF DropBug /\ j = activeInst /\ s \in staleUnmap
                           THEN TRUE
                           ELSE unmapped[j][s]]]
    /\ staleUnmap' = IF i = 1 THEN {} ELSE staleUnmap
    /\ UNCHANGED <<upg, segState, codeWritten, recWritten, synced, unlinked, recovered,
                   activeInst, closeVars, storeHolds, readers>>

\* Crash recovery walks backward and accepts only synced intact records (unless InjectBug).
Recover ==
    /\ activeInst # 0
    /\ IF InjectBug
       THEN recovered' = {r \in RecIds : recWritten[r]}
       ELSE recovered' = {r \in RecIds : synced[r] /\ codeWritten[r] # 0 /\ ~unlinked[codeWritten[r]]}
    /\ UNCHANGED <<upg, segState, codeWritten, recWritten, synced, unlinked, activeInst,
                   closeVars, mapVars, dropped>>

\* Restart under a newer build: older-format segments are read, their records keep bytecode and lose
\* code (UpgradeBug deletes them instead). A restart seals the active segment.
Upgrade ==
    /\ activeInst # 0
    /\ buildVersion = 1
    /\ buildVersion' = 2
    /\ codeKept' = [r \in RecIds |-> codeKept[r] /\ codeWritten[r] # 0 /\ segVersion[codeWritten[r]] = 2]
    /\ unlinked' = IF UpgradeBug
                   THEN [s \in SegIds |-> unlinked[s] \/ segVersion[s] = 1]
                   ELSE unlinked
    /\ segState' = [s \in SegIds |-> IF segState[s] = "Active" THEN "Sealed" ELSE segState[s]]
    /\ UNCHANGED <<codeWritten, recWritten, synced, recovered, segVersion, activeInst,
                   closeVars, mapVars, dropped>>

\* Terminal stuttering once both engines have closed, drained all readers, and dropped.
Done ==
    /\ activeInst = 0
    /\ dropped[1] /\ dropped[2]
    /\ \A i \in InstIds : storeState[i] = "Closed" /\ ~closePending[i]
    /\ \A i \in InstIds, s \in SegIds : readers[i][s] = 0 /\ ~queuedRelease[i][s]
    /\ UNCHANGED vars

Next ==
    \/ \E s \in SegIds : OpenSegment(s) \/ SealSegment(s) \/ UnlinkSegment(s) \/ ReclaimSegment(s)
    \/ \E i \in InstIds : AcquireStore(i) \/ GuardDrop(i) \/ GuardPanic(i)
                          \/ CloseRequest(i, FALSE) \/ CloseRequest(i, TRUE)
                          \/ CloseCas(i) \/ CloseReturn(i) \/ GuardDropClosing(i)
                          \/ ReleaseLockEarly(i) \/ FinishDropStore(i) \/ FinishClear(i)
                          \/ DropClosed(i) \/ Reopen
    \/ \E i \in InstIds, s \in SegIds : AcquireMapping(i, s) \/ ReleaseMapping(i, s) \/ DrainRelease(i, s)
    \/ \E r \in RecIds, s \in SegIds : WriteCode(r, s)
    \/ \E r \in RecIds : WriteRecord(r) \/ SyncRecord(r)
    \/ \E i \in InstIds, r \in RecIds : InsertRecord(i, r)
    \/ Recover
    \/ Upgrade
    \/ Done

FairClose(i) ==
    /\ WF_vars(CloseCas(i))
    /\ WF_vars(CloseReturn(i))
    /\ WF_vars(GuardDropClosing(i))
    /\ WF_vars(FinishDropStore(i))
    /\ WF_vars(FinishClear(i))

Spec == Init /\ [][Next]_vars
        /\ \A i \in InstIds : FairClose(i)

=============================================================================
