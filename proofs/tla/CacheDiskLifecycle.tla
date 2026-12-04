------------------------- MODULE CacheDiskLifecycle -------------------------
EXTENDS Naturals, FiniteSets

CONSTANTS SegIds, RecIds, InjectBug, UpgradeBug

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
    codeKept       \* [RecIds -> BOOLEAN] stored native code is still trusted

upg == <<segVersion, buildVersion, codeKept>>

vars == <<segState, codeWritten, recWritten, synced, unlinked, readers, recovered, segVersion, buildVersion, codeKept>>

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

UnmapSafety ==
    \A s \in SegIds : segState[s] = "Evicted" => readers[s] = 0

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

OpenSegment(s) ==
    /\ segState[s] = "Unused"
    /\ \A other \in SegIds : segState[other] # "Active"
    /\ segState' = [segState EXCEPT ![s] = "Active"]
    /\ segVersion' = [segVersion EXCEPT ![s] = buildVersion]
    /\ UNCHANGED <<buildVersion, codeKept, codeWritten, recWritten, synced, unlinked, readers, recovered>>

WriteCode(r, s) ==
    /\ segState[s] = "Active"
    /\ codeWritten[r] = 0
    /\ codeWritten' = [codeWritten EXCEPT ![r] = s]
    /\ codeKept' = [codeKept EXCEPT ![r] = TRUE]
    /\ UNCHANGED <<segVersion, buildVersion, segState, recWritten, synced, unlinked, readers, recovered>>

WriteRecord(r) ==
    /\ codeWritten[r] # 0
    /\ segState[codeWritten[r]] = "Active"
    /\ ~recWritten[r]
    /\ recWritten' = [recWritten EXCEPT ![r] = TRUE]
    /\ UNCHANGED <<upg, segState, codeWritten, synced, unlinked, readers, recovered>>

SyncRecord(r) ==
    /\ recWritten[r]
    /\ ~synced[r]
    /\ synced' = [synced EXCEPT ![r] = TRUE]
    /\ UNCHANGED <<upg, segState, codeWritten, recWritten, unlinked, readers, recovered>>

SealSegment(s) ==
    /\ segState[s] = "Active"
    /\ segState' = [segState EXCEPT ![s] = "Sealed"]
    /\ UNCHANGED <<upg, codeWritten, recWritten, synced, unlinked, readers, recovered>>

AcquireMapping(s) ==
    /\ segState[s] \in {"Active", "Sealed"}
    /\ ~unlinked[s]
    /\ readers[s] < 2
    /\ readers' = [readers EXCEPT ![s] = @ + 1]
    /\ UNCHANGED <<upg, segState, codeWritten, recWritten, synced, unlinked, recovered>>

ReleaseMapping(s) ==
    /\ readers[s] > 0
    /\ readers' = [readers EXCEPT ![s] = @ - 1]
    /\ UNCHANGED <<upg, segState, codeWritten, recWritten, synced, unlinked, recovered>>

UnlinkSegment(s) ==
    /\ segState[s] = "Sealed"
    /\ ~unlinked[s]
    /\ unlinked' = [unlinked EXCEPT ![s] = TRUE]
    /\ UNCHANGED <<upg, segState, codeWritten, recWritten, synced, readers, recovered>>

\* Background release job only marks Evicted/unmapped after unlinked AND readers = 0 (unless InjectBug).
ReclaimSegment(s) ==
    /\ segState[s] = "Sealed"
    /\ unlinked[s]
    /\ (InjectBug \/ readers[s] = 0)
    /\ segState' = [segState EXCEPT ![s] = "Evicted"]
    /\ UNCHANGED <<upg, codeWritten, recWritten, synced, unlinked, readers, recovered>>

\* Crash recovery walks backward and accepts only synced intact records (unless InjectBug).
Recover ==
    /\ IF InjectBug
       THEN recovered' = {r \in RecIds : recWritten[r]}
       ELSE recovered' = {r \in RecIds : synced[r] /\ codeWritten[r] # 0 /\ ~unlinked[codeWritten[r]]}
    /\ UNCHANGED <<upg, segState, codeWritten, recWritten, synced, unlinked, readers>>

\* Restart under a newer build: older-format segments are read, their records keep bytecode and lose code
\* (UpgradeBug deletes them instead). A restart seals the active segment, so no write continues in an older format.
Upgrade ==
    /\ buildVersion = 1
    /\ buildVersion' = 2
    /\ codeKept' = [r \in RecIds |-> codeKept[r] /\ codeWritten[r] # 0 /\ segVersion[codeWritten[r]] = 2]
    /\ unlinked' = IF UpgradeBug
                   THEN [s \in SegIds |-> unlinked[s] \/ segVersion[s] = 1]
                   ELSE unlinked
    /\ segState' = [s \in SegIds |-> IF segState[s] = "Active" THEN "Sealed" ELSE segState[s]]
    /\ UNCHANGED <<codeWritten, recWritten, synced, readers, recovered, segVersion>>

Next ==
    \/ \E s \in SegIds : OpenSegment(s) \/ SealSegment(s) \/ AcquireMapping(s) \/ ReleaseMapping(s) \/ UnlinkSegment(s) \/ ReclaimSegment(s)
    \/ \E r \in RecIds, s \in SegIds : WriteCode(r, s)
    \/ \E r \in RecIds : WriteRecord(r) \/ SyncRecord(r)
    \/ Recover
    \/ Upgrade

Spec == Init /\ [][Next]_vars

=============================================================================
