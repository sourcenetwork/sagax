------------------------- MODULE CacheDiskLifecycle -------------------------
EXTENDS Naturals, FiniteSets

CONSTANTS SegIds, RecIds, InjectBug

VARIABLES
    segState,      \* [SegIds -> {"Unused", "Active", "Sealed", "Evicted"}]
    codeWritten,   \* [RecIds -> SegIds \cup {0}]
    recWritten,    \* [RecIds -> BOOLEAN]
    synced,        \* [RecIds -> BOOLEAN]
    unlinked,      \* [SegIds -> BOOLEAN]
    readers,       \* [SegIds -> 0..2] live reader mapping refcount
    recovered      \* SUBSET RecIds resurrected after a simulated crash

vars == <<segState, codeWritten, recWritten, synced, unlinked, readers, recovered>>

TypeOK ==
    /\ segState \in [SegIds -> {"Unused", "Active", "Sealed", "Evicted"}]
    /\ codeWritten \in [RecIds -> (SegIds \cup {0})]
    /\ recWritten \in [RecIds -> BOOLEAN]
    /\ synced \in [RecIds -> BOOLEAN]
    /\ unlinked \in [SegIds -> BOOLEAN]
    /\ readers \in [SegIds -> 0..2]
    /\ recovered \subseteq RecIds

UnmapSafety ==
    \A s \in SegIds : segState[s] = "Evicted" => readers[s] = 0

CrashPrefixSoundness ==
    \A r \in recovered : synced[r] = TRUE

Init ==
    /\ segState = [s \in SegIds |-> "Unused"]
    /\ codeWritten = [r \in RecIds |-> 0]
    /\ recWritten = [r \in RecIds |-> FALSE]
    /\ synced = [r \in RecIds |-> FALSE]
    /\ unlinked = [s \in SegIds |-> FALSE]
    /\ readers = [s \in SegIds |-> 0]
    /\ recovered = {}

OpenSegment(s) ==
    /\ segState[s] = "Unused"
    /\ \A other \in SegIds : segState[other] # "Active"
    /\ segState' = [segState EXCEPT ![s] = "Active"]
    /\ UNCHANGED <<codeWritten, recWritten, synced, unlinked, readers, recovered>>

WriteCode(r, s) ==
    /\ segState[s] = "Active"
    /\ codeWritten[r] = 0
    /\ codeWritten' = [codeWritten EXCEPT ![r] = s]
    /\ UNCHANGED <<segState, recWritten, synced, unlinked, readers, recovered>>

WriteRecord(r) ==
    /\ codeWritten[r] # 0
    /\ segState[codeWritten[r]] = "Active"
    /\ ~recWritten[r]
    /\ recWritten' = [recWritten EXCEPT ![r] = TRUE]
    /\ UNCHANGED <<segState, codeWritten, synced, unlinked, readers, recovered>>

SyncRecord(r) ==
    /\ recWritten[r]
    /\ ~synced[r]
    /\ synced' = [synced EXCEPT ![r] = TRUE]
    /\ UNCHANGED <<segState, codeWritten, recWritten, unlinked, readers, recovered>>

SealSegment(s) ==
    /\ segState[s] = "Active"
    /\ segState' = [segState EXCEPT ![s] = "Sealed"]
    /\ UNCHANGED <<codeWritten, recWritten, synced, unlinked, readers, recovered>>

AcquireMapping(s) ==
    /\ segState[s] \in {"Active", "Sealed"}
    /\ ~unlinked[s]
    /\ readers[s] < 2
    /\ readers' = [readers EXCEPT ![s] = @ + 1]
    /\ UNCHANGED <<segState, codeWritten, recWritten, synced, unlinked, recovered>>

ReleaseMapping(s) ==
    /\ readers[s] > 0
    /\ readers' = [readers EXCEPT ![s] = @ - 1]
    /\ UNCHANGED <<segState, codeWritten, recWritten, synced, unlinked, recovered>>

UnlinkSegment(s) ==
    /\ segState[s] = "Sealed"
    /\ ~unlinked[s]
    /\ unlinked' = [unlinked EXCEPT ![s] = TRUE]
    /\ UNCHANGED <<segState, codeWritten, recWritten, synced, readers, recovered>>

\* Background release job only marks Evicted/unmapped after unlinked AND readers = 0 (unless InjectBug).
ReclaimSegment(s) ==
    /\ segState[s] = "Sealed"
    /\ unlinked[s]
    /\ (InjectBug \/ readers[s] = 0)
    /\ segState' = [segState EXCEPT ![s] = "Evicted"]
    /\ UNCHANGED <<codeWritten, recWritten, synced, unlinked, readers, recovered>>

\* Crash recovery walks backward and accepts only synced intact records (unless InjectBug).
Recover ==
    /\ IF InjectBug
       THEN recovered' = {r \in RecIds : recWritten[r]}
       ELSE recovered' = {r \in RecIds : synced[r] /\ codeWritten[r] # 0 /\ ~unlinked[codeWritten[r]]}
    /\ UNCHANGED <<segState, codeWritten, recWritten, synced, unlinked, readers>>

Next ==
    \/ \E s \in SegIds : OpenSegment(s) \/ SealSegment(s) \/ AcquireMapping(s) \/ ReleaseMapping(s) \/ UnlinkSegment(s) \/ ReclaimSegment(s)
    \/ \E r \in RecIds, s \in SegIds : WriteCode(r, s)
    \/ \E r \in RecIds : WriteRecord(r) \/ SyncRecord(r)
    \/ Recover

Spec == Init /\ [][Next]_vars

=============================================================================
