------------------------- MODULE CacheDiskLifecycle -------------------------
EXTENDS Naturals, FiniteSets

CONSTANTS SegIds, RecIds, InjectBug, UpgradeBug, CloseBug, DropBug

InstIds == {1, 2}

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
    storeHolds,    \* [InstIds -> [SegIds -> BOOLEAN]] SegmentStore holds reservation ref
    readers,       \* [InstIds -> [SegIds -> 0..1]] live external readers executing from inst i
    queuedRelease, \* [InstIds -> [SegIds -> BOOLEAN]] MappingRelease queued in inst i's ReleaseQueue
    unmapped,      \* [InstIds -> [SegIds -> BOOLEAN]] inst i's reservation was munmapped
    dropped,       \* [InstIds -> BOOLEAN] inst i has been dropped
    staleUnmap     \* SUBSET SegIds: stale raw unmaps left queued across Close under DropBug

upg == <<segVersion, buildVersion, codeKept>>
instVars == <<activeInst, storeHolds, readers, queuedRelease, unmapped, dropped, staleUnmap>>

vars == <<segState, codeWritten, recWritten, synced, unlinked, recovered,
          segVersion, buildVersion, codeKept,
          activeInst, storeHolds, readers, queuedRelease, unmapped, dropped, staleUnmap>>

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
    /\ storeHolds = [i \in InstIds |-> [s \in SegIds |-> FALSE]]
    /\ readers = [i \in InstIds |-> [s \in SegIds |-> 0]]
    /\ queuedRelease = [i \in InstIds |-> [s \in SegIds |-> FALSE]]
    /\ unmapped = [i \in InstIds |-> [s \in SegIds |-> FALSE]]
    /\ dropped = [i \in InstIds |-> FALSE]
    /\ staleUnmap = {}

OpenSegment(s) ==
    /\ activeInst # 0
    /\ segState[s] = "Unused"
    /\ \A other \in SegIds : segState[other] # "Active"
    /\ segState' = [segState EXCEPT ![s] = "Active"]
    /\ segVersion' = [segVersion EXCEPT ![s] = buildVersion]
    /\ storeHolds' = [storeHolds EXCEPT ![activeInst][s] = TRUE]
    /\ unmapped' = [unmapped EXCEPT ![activeInst][s] = FALSE]
    /\ UNCHANGED <<buildVersion, codeKept, codeWritten, recWritten, synced, unlinked, recovered,
                   activeInst, readers, queuedRelease, dropped, staleUnmap>>

WriteCode(r, s) ==
    /\ activeInst # 0
    /\ segState[s] = "Active"
    /\ codeWritten[r] = 0
    /\ codeWritten' = [codeWritten EXCEPT ![r] = s]
    /\ codeKept' = [codeKept EXCEPT ![r] = TRUE]
    /\ UNCHANGED <<segVersion, buildVersion, segState, recWritten, synced, unlinked, recovered, instVars>>

WriteRecord(r) ==
    /\ activeInst # 0
    /\ codeWritten[r] # 0
    /\ segState[codeWritten[r]] = "Active"
    /\ ~recWritten[r]
    /\ recWritten' = [recWritten EXCEPT ![r] = TRUE]
    /\ UNCHANGED <<upg, segState, codeWritten, synced, unlinked, recovered, instVars>>

SyncRecord(r) ==
    /\ activeInst # 0
    /\ recWritten[r]
    /\ ~synced[r]
    /\ synced' = [synced EXCEPT ![r] = TRUE]
    /\ UNCHANGED <<upg, segState, codeWritten, recWritten, unlinked, recovered, instVars>>

SealSegment(s) ==
    /\ activeInst # 0
    /\ segState[s] = "Active"
    /\ segState' = [segState EXCEPT ![s] = "Sealed"]
    /\ UNCHANGED <<upg, codeWritten, recWritten, synced, unlinked, recovered, instVars>>

AcquireMapping(s) ==
    /\ activeInst # 0
    /\ segState[s] \in {"Active", "Sealed"}
    /\ ~unlinked[s]
    /\ storeHolds[activeInst][s]
    /\ ~unmapped[activeInst][s]
    /\ readers[activeInst][s] < 1
    /\ readers' = [readers EXCEPT ![activeInst][s] = @ + 1]
    /\ UNCHANGED <<upg, segState, codeWritten, recWritten, synced, unlinked, recovered,
                   activeInst, storeHolds, queuedRelease, unmapped, dropped, staleUnmap>>

\* A live reader finishes (even after Close) and moves its owned ExecutableMapping onto the
\* lossless deferred ReleaseQueue without calling munmap on the worker thread.
ReleaseMapping(i, s) ==
    /\ readers[i][s] > 0
    /\ readers' = [readers EXCEPT ![i][s] = @ - 1]
    /\ queuedRelease' = [queuedRelease EXCEPT ![i][s] = TRUE]
    /\ UNCHANGED <<upg, segState, codeWritten, recWritten, synced, unlinked, recovered,
                   activeInst, storeHolds, unmapped, dropped, staleUnmap>>

\* A background job (or close / drop) drains a queued MappingRelease. Its Arc<SegmentReservation>
\* unmaps the reservation if and only if neither the store nor any live reader still references it.
DrainRelease(i, s) ==
    /\ queuedRelease[i][s]
    /\ queuedRelease' = [queuedRelease EXCEPT ![i][s] = FALSE]
    /\ unmapped' = IF ~storeHolds[i][s] /\ readers[i][s] = 0
                   THEN [unmapped EXCEPT ![i][s] = TRUE]
                   ELSE unmapped
    /\ UNCHANGED <<upg, segState, codeWritten, recWritten, synced, unlinked, recovered,
                   activeInst, storeHolds, readers, dropped, staleUnmap>>

UnlinkSegment(s) ==
    /\ activeInst # 0
    /\ segState[s] = "Sealed"
    /\ ~unlinked[s]
    /\ unlinked' = [unlinked EXCEPT ![s] = TRUE]
    /\ storeHolds' = [storeHolds EXCEPT ![activeInst][s] = FALSE]
    /\ UNCHANGED <<upg, segState, codeWritten, recWritten, synced, recovered,
                   activeInst, readers, queuedRelease, unmapped, dropped, staleUnmap>>

\* Evicted once unlinked and no instance still has live readers or queued releases (unless InjectBug).
ReclaimSegment(s) ==
    /\ activeInst # 0
    /\ segState[s] = "Sealed"
    /\ unlinked[s]
    /\ (InjectBug \/ (\A i \in InstIds : readers[i][s] = 0 /\ ~queuedRelease[i][s]))
    /\ segState' = [segState EXCEPT ![s] = "Evicted"]
    /\ unmapped' = [i \in InstIds |-> [unmapped[i] EXCEPT ![s] = TRUE]]
    /\ UNCHANGED <<upg, codeWritten, recWritten, synced, unlinked, recovered,
                   activeInst, storeHolds, readers, queuedRelease, dropped, staleUnmap>>

\* Close releases DirLock immediately (activeInst' = 0), drops SegmentStore's own reservation refs,
\* flushes retired kernels, and drains queued releases.
\* - Under CloseBug: SegmentStore::drop unmaps every reservation held by the store even with readers.
\* - Under DropBug: draining before flushing leaves raw unmaps in staleUnmap until DropClosed.
Close ==
    /\ activeInst # 0
    /\ LET i == activeInst
       IN /\ activeInst' = 0
          /\ segState' = [s \in SegIds |-> IF segState[s] = "Active" THEN "Sealed" ELSE segState[s]]
          /\ storeHolds' = [storeHolds EXCEPT ![i] = [s \in SegIds |-> FALSE]]
          /\ queuedRelease' = [queuedRelease EXCEPT ![i] = [s \in SegIds |-> FALSE]]
          /\ unmapped' = IF CloseBug
                         THEN [unmapped EXCEPT ![i] = [s \in SegIds |-> unmapped[i][s] \/ storeHolds[i][s]]]
                         ELSE [unmapped EXCEPT ![i] = [s \in SegIds |-> unmapped[i][s] \/ (storeHolds[i][s] /\ readers[i][s] = 0)]]
          /\ staleUnmap' = IF DropBug
                           THEN staleUnmap \cup {s \in SegIds : storeHolds[i][s]}
                           ELSE {}
    /\ UNCHANGED <<upg, codeWritten, recWritten, synced, unlinked, recovered, readers, dropped>>

\* Engine 2 reopens the unlocked directory while closed Engine 1 may still be alive and undropped,
\* acquiring its own fresh reservations for every sealed non-unlinked segment.
Reopen ==
    /\ activeInst = 0
    /\ ~dropped[2]
    /\ activeInst' = 2
    /\ storeHolds' = [storeHolds EXCEPT ![2] = [s \in SegIds |-> segState[s] = "Sealed" /\ ~unlinked[s]]]
    /\ unmapped' = [unmapped EXCEPT ![2] = [s \in SegIds |-> FALSE]]
    /\ UNCHANGED <<upg, segState, codeWritten, recWritten, synced, unlinked, recovered,
                   readers, queuedRelease, dropped, staleUnmap>>

\* Dropping a closed engine drains its own remaining releases cleanly (reachable in green config!).
\* Under DropBug, stale raw unmaps from Engine 1 also clobber the active reopened Engine 2's code.
DropClosed(i) ==
    /\ i # activeInst
    /\ ~dropped[i]
    /\ \A s \in SegIds : ~storeHolds[i][s]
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
                   activeInst, storeHolds, readers>>

\* Crash recovery walks backward and accepts only synced intact records (unless InjectBug).
Recover ==
    /\ activeInst # 0
    /\ IF InjectBug
       THEN recovered' = {r \in RecIds : recWritten[r]}
       ELSE recovered' = {r \in RecIds : synced[r] /\ codeWritten[r] # 0 /\ ~unlinked[codeWritten[r]]}
    /\ UNCHANGED <<upg, segState, codeWritten, recWritten, synced, unlinked, instVars>>

\* Restart under a newer build: older-format segments are read, their records keep bytecode and lose code
\* (UpgradeBug deletes them instead). A restart seals the active segment, so no write continues in an older format.
Upgrade ==
    /\ activeInst # 0
    /\ buildVersion = 1
    /\ buildVersion' = 2
    /\ codeKept' = [r \in RecIds |-> codeKept[r] /\ codeWritten[r] # 0 /\ segVersion[codeWritten[r]] = 2]
    /\ unlinked' = IF UpgradeBug
                   THEN [s \in SegIds |-> unlinked[s] \/ segVersion[s] = 1]
                   ELSE unlinked
    /\ segState' = [s \in SegIds |-> IF segState[s] = "Active" THEN "Sealed" ELSE segState[s]]
    /\ UNCHANGED <<codeWritten, recWritten, synced, recovered, segVersion, instVars>>

\* Terminal stuttering once both engines have closed, drained all readers, and dropped.
Done ==
    /\ activeInst = 0
    /\ dropped[1] /\ dropped[2]
    /\ \A i \in InstIds, s \in SegIds : readers[i][s] = 0 /\ ~queuedRelease[i][s]
    /\ UNCHANGED vars

Next ==
    \/ \E s \in SegIds : OpenSegment(s) \/ SealSegment(s) \/ AcquireMapping(s) \/ UnlinkSegment(s) \/ ReclaimSegment(s)
    \/ \E i \in InstIds, s \in SegIds : ReleaseMapping(i, s) \/ DrainRelease(i, s)
    \/ \E i \in InstIds : DropClosed(i)
    \/ \E r \in RecIds, s \in SegIds : WriteCode(r, s)
    \/ \E r \in RecIds : WriteRecord(r) \/ SyncRecord(r)
    \/ Close
    \/ Reopen
    \/ Recover
    \/ Upgrade
    \/ Done

Spec == Init /\ [][Next]_vars

=============================================================================
