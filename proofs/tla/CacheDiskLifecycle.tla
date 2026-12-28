------------------------- MODULE CacheDiskLifecycle -------------------------
EXTENDS Naturals, FiniteSets

CONSTANTS SegIds, RecIds, InjectBug, UpgradeBug, CloseBug, DropBug

VARIABLES
    segState,      \* [SegIds -> {"Unused", "Active", "Sealed", "Evicted"}]
    codeWritten,   \* [RecIds -> SegIds \cup {0}]
    recWritten,    \* [RecIds -> BOOLEAN]
    synced,        \* [RecIds -> BOOLEAN]
    unlinked,      \* [SegIds -> BOOLEAN]
    readers,       \* [SegIds -> 0..2] live reader mapping refcount
    recovered,     \* SUBSET RecIds resurrected after a simulated crash
    segVersion,    \* [SegIds -> 1..2] .sgax format a segment was opened under
    buildVersion,  \* 1..2 format the running build writes (2 after Upgrade)
    codeKept,      \* [RecIds -> BOOLEAN] stored native code is still trusted
    closed,        \* BOOLEAN: directory lock released and cache closed
    mapped,        \* [SegIds -> BOOLEAN] reservation/mapping currently mapped in VM
    staleUnmap     \* SUBSET SegIds: stale raw unmaps left queued across Close under DropBug

upg == <<segVersion, buildVersion, codeKept>>
closeVars == <<closed, mapped, staleUnmap>>

vars == <<segState, codeWritten, recWritten, synced, unlinked, readers, recovered,
          segVersion, buildVersion, codeKept, closed, mapped, staleUnmap>>

TypeOK ==
    /\ segState \in [SegIds -> {"Unused", "Active", "Sealed", "Evicted"}]
    /\ codeWritten \in [RecIds -> (SegIds \cup {0})]
    /\ recWritten \in [RecIds -> BOOLEAN]
    /\ synced \in [RecIds -> BOOLEAN]
    /\ unlinked \in [SegIds -> BOOLEAN]
    /\ readers \in [SegIds -> 0..2]
    /\ recovered \subseteq RecIds
    /\ segVersion \in [SegIds -> 1..2]
    /\ buildVersion \in 1..2
    /\ codeKept \in [RecIds -> BOOLEAN]
    /\ closed \in BOOLEAN
    /\ mapped \in [SegIds -> BOOLEAN]
    /\ staleUnmap \subseteq SegIds

UnmapSafety ==
    /\ \A s \in SegIds : segState[s] = "Evicted" => readers[s] = 0
    /\ \A s \in SegIds : ~mapped[s] => readers[s] = 0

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
    /\ readers = [s \in SegIds |-> 0]
    /\ recovered = {}
    /\ segVersion = [s \in SegIds |-> 1]
    /\ buildVersion = 1
    /\ codeKept = [r \in RecIds |-> FALSE]
    /\ closed = FALSE
    /\ mapped = [s \in SegIds |-> FALSE]
    /\ staleUnmap = {}

OpenSegment(s) ==
    /\ ~closed
    /\ segState[s] = "Unused"
    /\ \A other \in SegIds : segState[other] # "Active"
    /\ segState' = [segState EXCEPT ![s] = "Active"]
    /\ segVersion' = [segVersion EXCEPT ![s] = buildVersion]
    /\ mapped' = [mapped EXCEPT ![s] = TRUE]
    /\ UNCHANGED <<buildVersion, codeKept, codeWritten, recWritten, synced, unlinked, readers, recovered, closed, staleUnmap>>

WriteCode(r, s) ==
    /\ ~closed
    /\ segState[s] = "Active"
    /\ codeWritten[r] = 0
    /\ codeWritten' = [codeWritten EXCEPT ![r] = s]
    /\ codeKept' = [codeKept EXCEPT ![r] = TRUE]
    /\ UNCHANGED <<segVersion, buildVersion, segState, recWritten, synced, unlinked, readers, recovered, closeVars>>

WriteRecord(r) ==
    /\ ~closed
    /\ codeWritten[r] # 0
    /\ segState[codeWritten[r]] = "Active"
    /\ ~recWritten[r]
    /\ recWritten' = [recWritten EXCEPT ![r] = TRUE]
    /\ UNCHANGED <<upg, segState, codeWritten, synced, unlinked, readers, recovered, closeVars>>

SyncRecord(r) ==
    /\ ~closed
    /\ recWritten[r]
    /\ ~synced[r]
    /\ synced' = [synced EXCEPT ![r] = TRUE]
    /\ UNCHANGED <<upg, segState, codeWritten, recWritten, unlinked, readers, recovered, closeVars>>

SealSegment(s) ==
    /\ ~closed
    /\ segState[s] = "Active"
    /\ segState' = [segState EXCEPT ![s] = "Sealed"]
    /\ UNCHANGED <<upg, codeWritten, recWritten, synced, unlinked, readers, recovered, closeVars>>

AcquireMapping(s) ==
    /\ ~closed
    /\ segState[s] \in {"Active", "Sealed"}
    /\ ~unlinked[s]
    /\ mapped[s]
    /\ readers[s] < 2
    /\ readers' = [readers EXCEPT ![s] = @ + 1]
    /\ UNCHANGED <<upg, segState, codeWritten, recWritten, synced, unlinked, recovered, closeVars>>

\* A live reader may finish and drop its mapping even after Close; when the last reader on a
\* closed cache drops, its Arc<SegmentReservation> unmaps the segment cleanly.
ReleaseMapping(s) ==
    /\ readers[s] > 0
    /\ readers' = [readers EXCEPT ![s] = @ - 1]
    /\ mapped' = IF closed /\ readers[s] = 1
                 THEN [mapped EXCEPT ![s] = FALSE]
                 ELSE mapped
    /\ UNCHANGED <<upg, segState, codeWritten, recWritten, synced, unlinked, recovered, closed, staleUnmap>>

UnlinkSegment(s) ==
    /\ ~closed
    /\ segState[s] = "Sealed"
    /\ ~unlinked[s]
    /\ unlinked' = [unlinked EXCEPT ![s] = TRUE]
    /\ UNCHANGED <<upg, segState, codeWritten, recWritten, synced, readers, recovered, closeVars>>

\* Background release job only marks Evicted/unmapped after unlinked AND readers = 0 (unless InjectBug).
ReclaimSegment(s) ==
    /\ ~closed
    /\ segState[s] = "Sealed"
    /\ unlinked[s]
    /\ (InjectBug \/ readers[s] = 0)
    /\ segState' = [segState EXCEPT ![s] = "Evicted"]
    /\ mapped' = [mapped EXCEPT ![s] = FALSE]
    /\ UNCHANGED <<upg, codeWritten, recWritten, synced, unlinked, readers, recovered, closed, staleUnmap>>

\* Close releases the directory lock immediately and drops SegmentStore's own reservation refs.
\* Under CloseBug, SegmentStore::drop unmaps every reservation immediately even with live readers.
\* Under DropBug, draining releases before flushing leaves stale raw unmaps queued until Drop.
Close ==
    /\ ~closed
    /\ closed' = TRUE
    /\ segState' = [s \in SegIds |-> IF segState[s] = "Active" THEN "Sealed" ELSE segState[s]]
    /\ mapped' = IF CloseBug
                 THEN [s \in SegIds |-> FALSE]
                 ELSE [s \in SegIds |-> mapped[s] /\ readers[s] > 0]
    /\ staleUnmap' = IF DropBug
                     THEN staleUnmap \cup {s \in SegIds : mapped[s]}
                     ELSE {}
    /\ UNCHANGED <<upg, codeWritten, recWritten, synced, unlinked, readers, recovered>>

\* A newer engine reopens the unlocked directory while an earlier closed engine handle may still exist.
Reopen ==
    /\ closed
    /\ closed' = FALSE
    /\ mapped' = [s \in SegIds |-> mapped[s] \/ (segState[s] = "Sealed" /\ ~unlinked[s])]
    /\ UNCHANGED <<upg, segState, codeWritten, recWritten, synced, unlinked, readers, recovered, staleUnmap>>

\* Dropping an earlier closed engine drains any stale raw unmap queue (only non-empty under DropBug).
DropClosed ==
    /\ ~closed
    /\ staleUnmap # {}
    /\ mapped' = [s \in SegIds |-> IF s \in staleUnmap THEN FALSE ELSE mapped[s]]
    /\ staleUnmap' = {}
    /\ UNCHANGED <<upg, segState, codeWritten, recWritten, synced, unlinked, readers, recovered, closed>>

\* Crash recovery walks backward and accepts only synced intact records (unless InjectBug).
Recover ==
    /\ ~closed
    /\ IF InjectBug
       THEN recovered' = {r \in RecIds : recWritten[r]}
       ELSE recovered' = {r \in RecIds : synced[r] /\ codeWritten[r] # 0 /\ ~unlinked[codeWritten[r]]}
    /\ UNCHANGED <<upg, segState, codeWritten, recWritten, synced, unlinked, readers, closeVars>>

\* Restart under a newer build: older-format segments are read, their records keep bytecode and lose code
\* (UpgradeBug deletes them instead). A restart seals the active segment, so no write continues in an older format.
Upgrade ==
    /\ ~closed
    /\ buildVersion = 1
    /\ buildVersion' = 2
    /\ codeKept' = [r \in RecIds |-> codeKept[r] /\ codeWritten[r] # 0 /\ segVersion[codeWritten[r]] = 2]
    /\ unlinked' = IF UpgradeBug
                   THEN [s \in SegIds |-> unlinked[s] \/ segVersion[s] = 1]
                   ELSE unlinked
    /\ segState' = [s \in SegIds |-> IF segState[s] = "Active" THEN "Sealed" ELSE segState[s]]
    /\ UNCHANGED <<codeWritten, recWritten, synced, readers, recovered, segVersion, closeVars>>

Next ==
    \/ \E s \in SegIds : OpenSegment(s) \/ SealSegment(s) \/ AcquireMapping(s) \/ ReleaseMapping(s) \/ UnlinkSegment(s) \/ ReclaimSegment(s)
    \/ \E r \in RecIds, s \in SegIds : WriteCode(r, s)
    \/ \E r \in RecIds : WriteRecord(r) \/ SyncRecord(r)
    \/ Close
    \/ Reopen
    \/ DropClosed
    \/ Recover
    \/ Upgrade

Spec == Init /\ [][Next]_vars

=============================================================================
