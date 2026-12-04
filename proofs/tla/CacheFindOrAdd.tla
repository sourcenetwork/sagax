--------------------------- MODULE CacheFindOrAdd ---------------------------
EXTENDS Naturals, Sequences

\* Bug is "none" for the real protocol. Each red config injects one bug:
\*   "double"    a request ignores the claim and the compile gate (a plan compiles twice);
\*   "keepclaim" a request the full queue drops keeps its claim (the plan never asks again);
\*   "forget"    a request the full queue drops clears the record's earned mark;
\*   "scankeep"  a push-back the full queue drops keeps its claim;
\*   "gate"      a request ignores the selection carrier (a plan with nothing selected compiles);
\*   "early"     a request ignores the estimate test (a plan that has not earned code compiles);
\*   "noloadcheck" a load from disk publishes stored code without comparing its entry table with the
\*               selection (code stored under another gate runs).
\* NoPlan is the set of keys whose selected native plan is empty: they never ask for a compile.
CONSTANTS Workers, Keys, Bug, Cap, Earned, MaxWork, NoPlan, Jobs

VARIABLES
    indexCount,      \* [Keys -> 0..2] live index entries per PlanKey (register_or_get)
    addQueue,        \* sequence of PlanKeys submitted for background lowered event
    queue,           \* sequence of Keys: compile requests waiting in the bounded job queue
    compileClaimed,  \* [Keys -> BOOLEAN] try_claim_compile flag on canonical record
    compileStarted,  \* [Keys -> BOOLEAN] try_start_compile gate before JIT invoke
    activeCompiles,  \* [Keys -> 0..2] compiles currently running
    totalCompiles,   \* [Keys -> 0..2] total JIT compiler invocations per key
    lostCompiles,    \* [Keys -> 0..1] compiles whose persist push the full queue dropped
    compiledKeys,    \* subset of Keys whose native slot is published
    rejected,        \* subset of Keys whose compile the relocation and trap check rejected
    earned,          \* subset of Keys that recovery dropped code from and that still have none
    drops,           \* [Keys -> 0..2] request drops counted per key, saturating at 2
    work,            \* [Keys -> 0..MaxWork] run counts a worker added to the record
    seenKey,         \* [Workers -> {0} \cup Keys] last prepared canonical key per worker
    held,            \* [Jobs -> {0} \cup Keys] the request a compile job's scan keeps (hottest so far)
    taken,           \* [Jobs -> {0} \cup Keys] the request a scan has popped and not yet placed
    diskCode,        \* [Keys -> 0..2] entry table stored with the record (0 none, else the selection it was built for)
    loaded,          \* [Keys -> 0..2] stored code published to the native slot (0 none)
    passed           \* subset of Keys: a run end found the plan's estimate at or past its expected compile time

disk == <<diskCode, loaded, passed>>

\* The selection select_native gives each plan under the running gate.
Selected == 1

vars == <<indexCount, addQueue, queue, compileClaimed, compileStarted, activeCompiles,
          totalCompiles, lostCompiles, compiledKeys, rejected, earned, drops, work, seenKey, held,
          taken, disk>>

QueuedKeys == {queue[i] : i \in 1..Len(queue)}

\* Requests a compile job's scan has popped and not yet handed to the compile or pushed back.
HeldKeys == ({held[j] : j \in Jobs} \cup {taken[j] : j \in Jobs}) \ {0}

TypeOK ==
    /\ indexCount \in [Keys -> 0..2]
    /\ addQueue \in Seq(Keys)
    /\ queue \in Seq(Keys)
    /\ Len(queue) <= Cap
    /\ compileClaimed \in [Keys -> BOOLEAN]
    /\ compileStarted \in [Keys -> BOOLEAN]
    /\ activeCompiles \in [Keys -> 0..2]
    /\ totalCompiles \in [Keys -> 0..2]
    /\ lostCompiles \in [Keys -> 0..1]
    /\ compiledKeys \subseteq Keys
    /\ rejected \subseteq Keys
    /\ earned \subseteq Keys
    /\ drops \in [Keys -> 0..2]
    /\ work \in [Keys -> 0..MaxWork]
    /\ seenKey \in [Workers -> ({0} \cup Keys)]
    /\ held \in [Jobs -> ({0} \cup Keys)]
    /\ taken \in [Jobs -> ({0} \cup Keys)]
    /\ diskCode \in [Keys -> 0..2]
    /\ loaded \in [Keys -> 0..2]
    /\ passed \subseteq Keys

NoDuplicateEntries ==
    \A k \in Keys : indexCount[k] <= 1

SingleCompileInFlight ==
    \A k \in Keys : activeCompiles[k] <= 1

\* A compile whose result a dropped push lost does not count: the plan asks and compiles again.
SingleCompileAcrossWorkers ==
    \A k \in Keys : totalCompiles[k] <= lostCompiles[k] + 1

ReaderSeesValidRecord ==
    \A w \in Workers : seenKey[w] # 0 => indexCount[seenKey[w]] = 1

\* A plan whose selection is empty is never queued, claimed or compiled.
EmptyPlanNeverCompiles ==
    \A k \in NoPlan :
        /\ k \notin QueuedKeys
        /\ ~compileClaimed[k]
        /\ totalCompiles[k] = 0
        /\ activeCompiles[k] = 0

\* A claim is set exactly while the key is queued, held by a scan, compiling, published or rejected: a request the
\* queue drops releases it, and a rejected compile keeps it.
ClaimMatchesRequest ==
    \A k \in Keys :
        compileClaimed[k] <=>
            (k \in QueuedKeys \/ k \in HeldKeys \/ activeCompiles[k] > 0 \/ k \in compiledKeys \/ k \in rejected)

\* A plan compiles only when it earned the compile: recovery dropped its code, or a run end found the
\* interpreter time spent on it at or past the expected compile time of its plan.
CompiledOnlyWhenEarned ==
    [][\A k \in Keys : totalCompiles'[k] > totalCompiles[k] => (k \in earned \/ k \in passed)]_vars

\* Stored code is never run under a selection it was not built for.
LoadedCodeMatchesSelection ==
    \A k \in Keys : loaded[k] # 0 => loaded[k] = Selected

\* Recovery and verification compare the stored table with the selection: equal publishes the code, different
\* drops it and the record takes the earned path (it asks for a compile again).
LoadFromDisk(k) ==
    /\ indexCount[k] >= 1
    /\ diskCode[k] # 0
    /\ loaded[k] = 0
    /\ IF diskCode[k] = Selected \/ Bug = "noloadcheck"
       THEN /\ loaded' = [loaded EXCEPT ![k] = diskCode[k]]
            /\ UNCHANGED earned
       ELSE /\ earned' = earned \cup {k}
            /\ UNCHANGED loaded
    /\ UNCHANGED <<diskCode, passed, held, taken, indexCount, addQueue, queue, compileClaimed, compileStarted,
                   activeCompiles, totalCompiles, lostCompiles, compiledKeys, rejected, drops, work, seenKey>>

\* A worker's run-end write to the record only adds to its run counts.
WorkMonotone == [][\A k \in Keys : work'[k] >= work[k]]_vars

Init ==
    /\ indexCount = [k \in Keys |-> IF k \in Earned THEN 1 ELSE 0]
    /\ addQueue = <<>>
    /\ queue = <<>>
    /\ compileClaimed = [k \in Keys |-> FALSE]
    /\ compileStarted = [k \in Keys |-> FALSE]
    /\ activeCompiles = [k \in Keys |-> 0]
    /\ totalCompiles = [k \in Keys |-> 0]
    /\ lostCompiles = [k \in Keys |-> 0]
    /\ compiledKeys = {}
    /\ rejected = {}
    /\ earned = Earned
    /\ drops = [k \in Keys |-> 0]
    /\ work = [k \in Keys |-> 0]
    /\ seenKey = [w \in Workers |-> 0]
    /\ held = [j \in Jobs |-> 0]
    /\ taken = [j \in Jobs |-> 0]
    /\ diskCode \in [Keys -> 0..2]
    /\ loaded = [k \in Keys |-> 0]
    /\ passed = {}

\* Worker prepares key: lookup hit, or prepare_miss calling synchronous register_or_get.
WorkerLookupOrPrepare(w, k) ==
    IF indexCount[k] >= 1
    THEN
        /\ seenKey' = [seenKey EXCEPT ![w] = k]
        /\ UNCHANGED <<disk, held, taken, indexCount, addQueue, queue, compileClaimed, compileStarted, activeCompiles,
                       totalCompiles, lostCompiles, compiledKeys, rejected, earned, drops, work>>
    ELSE
        /\ Len(addQueue) < 3
        /\ IF Bug = "double"
           THEN indexCount' = [indexCount EXCEPT ![k] = @ + 1]
           ELSE indexCount' = [indexCount EXCEPT ![k] = 1]
        /\ addQueue' = Append(addQueue, k)
        /\ seenKey' = [seenKey EXCEPT ![w] = k]
        /\ UNCHANGED <<disk, held, taken, queue, compileClaimed, compileStarted, activeCompiles, totalCompiles,
                       lostCompiles, compiledKeys, rejected, earned, drops, work>>

\* Background job pops AddRecord and maintains memory bound idempotently.
RunAdd ==
    /\ Len(addQueue) > 0
    /\ addQueue' = Tail(addQueue)
    /\ UNCHANGED <<disk, held, taken, indexCount, queue, compileClaimed, compileStarted, activeCompiles, totalCompiles,
                   lostCompiles, compiledKeys, rejected, earned, drops, work, seenKey>>

\* A worker's run end adds the run's counts to the record: with the claim and the push, the only
\* write a worker makes to shared memory.
RecordRun(w, k) ==
    /\ seenKey[w] = k
    /\ indexCount[k] >= 1
    /\ work[k] < MaxWork
    /\ work' = [work EXCEPT ![k] = @ + 1]
    \* The run's sampled time may take the estimate to the expected compile time of the plan; the same
    \* run end then asks for the compile (queued, or dropped when the queue is full), as a run end does.
    /\ \E b \in BOOLEAN :
         IF ~b \/ Bug = "double" \/ k \in compiledKeys \/ (k \in NoPlan /\ Bug # "gate")
               \/ compileClaimed[k] \/ compileStarted[k]
         THEN /\ passed' = IF b THEN passed \cup {k} ELSE passed
              /\ UNCHANGED <<queue, compileClaimed, drops, earned>>
         ELSE /\ passed' = passed \cup {k}
              /\ IF Len(queue) < Cap
                 THEN /\ queue' = Append(queue, k)
                      /\ compileClaimed' = [compileClaimed EXCEPT ![k] = TRUE]
                      /\ UNCHANGED <<drops, earned>>
                 ELSE /\ drops' = [drops EXCEPT ![k] = IF @ < 2 THEN @ + 1 ELSE 2]
                      /\ queue' = queue
                      /\ compileClaimed' = IF Bug = "keepclaim"
                                            THEN [compileClaimed EXCEPT ![k] = TRUE]
                                            ELSE compileClaimed
                      /\ earned' = IF Bug = "forget" THEN earned \ {k} ELSE earned
    /\ UNCHANGED <<diskCode, loaded, held, taken, indexCount, addQueue, compileStarted,
                   activeCompiles, totalCompiles, lostCompiles, compiledKeys, rejected, seenKey>>

\* The request is queued and the claim stays with it.
EnqueueRequest(k) ==
    /\ queue' = Append(queue, k)
    /\ compileClaimed' = [compileClaimed EXCEPT ![k] = TRUE]
    /\ UNCHANGED <<disk, held, taken, drops, earned>>

\* The queue is full: the drop is counted and the claim released so a later run asks again, and an
\* earned record stays earned.
DropRequest(k) ==
    /\ drops' = [drops EXCEPT ![k] = IF @ < 2 THEN @ + 1 ELSE 2]
    /\ queue' = queue
    /\ compileClaimed' = IF Bug = "keepclaim"
                         THEN [compileClaimed EXCEPT ![k] = TRUE]
                         ELSE compileClaimed
    /\ earned' = IF Bug = "forget" THEN earned \ {k} ELSE earned

\* Worker hot-path tries to claim the single in-flight compile slot on canonical record. An earned
\* record asks at any worker's run end, without the estimate test.
RequestCompile(w, k) ==
    /\ \/ seenKey[w] = k
       \/ k \in earned
    /\ (k \in earned \/ k \in passed \/ Bug = "early")
    /\ indexCount[k] >= 1
    /\ k \notin compiledKeys
    /\ (k \notin NoPlan \/ Bug = "gate")
    /\ IF Bug = "double"
       THEN
           /\ totalCompiles[k] < 2
           /\ EnqueueRequest(k)
       ELSE
           /\ ~compileClaimed[k]
           /\ ~compileStarted[k]
           /\ IF Len(queue) < Cap THEN EnqueueRequest(k) ELSE DropRequest(k)
    /\ UNCHANGED <<disk, held, taken, indexCount, addQueue, compileStarted, activeCompiles, totalCompiles,
                   lostCompiles, compiledKeys, rejected, work, seenKey>>

\* A compile job's scan pops the request at the head and keeps it.
ScanHold(j) ==
    /\ held[j] = 0
    /\ taken[j] = 0
    /\ Len(queue) > 0
    /\ held' = [held EXCEPT ![j] = Head(queue)]
    /\ queue' = Tail(queue)
    /\ UNCHANGED <<disk, indexCount, addQueue, compileClaimed, compileStarted, activeCompiles,
                   totalCompiles, lostCompiles, compiledKeys, rejected, earned, drops, work,
                   seenKey, taken>>

\* The scan pops the next request while it keeps one. Workers may queue more before it is placed.
ScanTake(j) ==
    /\ held[j] # 0
    /\ taken[j] = 0
    /\ Len(queue) > 0
    /\ taken' = [taken EXCEPT ![j] = Head(queue)]
    /\ queue' = Tail(queue)
    /\ UNCHANGED <<disk, indexCount, addQueue, compileClaimed, compileStarted, activeCompiles,
                   totalCompiles, lostCompiles, compiledKeys, rejected, earned, drops, work,
                   seenKey, held>>

\* The scan keeps the hotter of the two (the larger key stands for the larger estimate) and pushes
\* the other back: a full queue drops the push, counts it and releases that request's claim.
ScanPushBack(j) ==
    /\ taken[j] # 0
    /\ LET loser == IF taken[j] > held[j] THEN held[j] ELSE taken[j]
           winner == IF taken[j] > held[j] THEN taken[j] ELSE held[j]
       IN /\ held' = [held EXCEPT ![j] = winner]
          /\ taken' = [taken EXCEPT ![j] = 0]
          /\ IF Len(queue) < Cap
             THEN /\ queue' = Append(queue, loser)
                  /\ UNCHANGED <<disk, compileClaimed, drops>>
             ELSE /\ queue' = queue
                  /\ drops' = [drops EXCEPT ![loser] = IF @ < 2 THEN @ + 1 ELSE 2]
                  /\ compileClaimed' = IF Bug = "scankeep"
                                       THEN compileClaimed
                                       ELSE [compileClaimed EXCEPT ![loser] = FALSE]
    /\ UNCHANGED <<disk, indexCount, addQueue, compileStarted, activeCompiles, totalCompiles,
                   lostCompiles, compiledKeys, rejected, earned, work, seenKey>>

\* Background job takes the compile gate for the request its scan kept.
StartCompile(k) ==
    /\ \E j \in Jobs :
          /\ held[j] = k
          /\ taken[j] = 0
          /\ held' = [held EXCEPT ![j] = 0]
    /\ totalCompiles[k] + activeCompiles[k] < 2
    /\ activeCompiles' = [activeCompiles EXCEPT ![k] = @ + 1]
    /\ IF Bug = "double"
       THEN UNCHANGED compileStarted
       ELSE /\ ~compileStarted[k]
            /\ compileStarted' = [compileStarted EXCEPT ![k] = TRUE]
    /\ UNCHANGED <<disk, indexCount, addQueue, queue, compileClaimed, totalCompiles, lostCompiles,
                   compiledKeys, rejected, earned, drops, work, seenKey, taken>>

\* Background job runs JIT compile (exactly once due to compileStarted) and publishes native_slot.
FinishCompile(k) ==
    /\ activeCompiles[k] > 0
    /\ totalCompiles[k] < 2
    /\ activeCompiles' = [activeCompiles EXCEPT ![k] = @ - 1]
    /\ totalCompiles' = [totalCompiles EXCEPT ![k] = @ + 1]
    /\ compiledKeys' = compiledKeys \cup {k}
    /\ earned' = earned \ {k}
    /\ UNCHANGED <<disk, held, taken, indexCount, addQueue, queue, compileClaimed, compileStarted, lostCompiles,
                   rejected, drops, work, seenKey>>

\* The relocation and trap check rejects the kernel: the plan stays interpreted and keeps its
\* claim. A key whose code recovery dropped is one this build can compile, so it is not rejected.
RejectCompile(k) ==
    /\ activeCompiles[k] > 0
    /\ totalCompiles[k] < 2
    /\ k \notin Earned
    /\ activeCompiles' = [activeCompiles EXCEPT ![k] = @ - 1]
    /\ totalCompiles' = [totalCompiles EXCEPT ![k] = @ + 1]
    /\ rejected' = rejected \cup {k}
    /\ UNCHANGED <<disk, held, taken, indexCount, addQueue, queue, compileClaimed, compileStarted, lostCompiles,
                   compiledKeys, earned, drops, work, seenKey>>

\* The full queue drops the persist push of a finished compile: the code is lost, the claim and
\* the compile gate are cleared, and the plan asks again.
DropPersist(k) ==
    /\ activeCompiles[k] > 0
    /\ totalCompiles[k] < 2
    /\ lostCompiles[k] < 1
    /\ Len(queue) = Cap
    /\ activeCompiles' = [activeCompiles EXCEPT ![k] = @ - 1]
    /\ totalCompiles' = [totalCompiles EXCEPT ![k] = @ + 1]
    /\ lostCompiles' = [lostCompiles EXCEPT ![k] = @ + 1]
    /\ compileClaimed' = [compileClaimed EXCEPT ![k] = FALSE]
    /\ compileStarted' = [compileStarted EXCEPT ![k] = FALSE]
    /\ UNCHANGED <<disk, held, taken, indexCount, addQueue, queue, compiledKeys, rejected, earned, drops, work, seenKey>>

Next ==
    \/ \E w \in Workers, k \in Keys : WorkerLookupOrPrepare(w, k)
    \/ RunAdd
    \/ \E w \in Workers, k \in Keys : RecordRun(w, k)
    \/ \E w \in Workers, k \in Keys : RequestCompile(w, k)
    \/ \E j \in Jobs : ScanHold(j)
    \/ \E j \in Jobs : ScanTake(j)
    \/ \E j \in Jobs : ScanPushBack(j)
    \/ \E k \in Keys : StartCompile(k)
    \/ \E k \in Keys : FinishCompile(k)
    \/ \E k \in Keys : RejectCompile(k)
    \/ \E k \in Keys : DropPersist(k)
    \/ \E k \in Keys : LoadFromDisk(k)

Spec == Init /\ [][Next]_vars

\* The job actions and the request run when enabled; a host that never runs jobs is Spec without
\* the job fairness (the DefraDB situation).
FairSpec ==
    /\ Spec
    /\ WF_vars(RunAdd)
    /\ \A j \in Jobs : WF_vars(ScanHold(j)) /\ WF_vars(ScanPushBack(j))
    \* Strong: a scan that keeps being interrupted by another request still ends in a compile.
    /\ \A k \in Keys : SF_vars(StartCompile(k)) /\ WF_vars(FinishCompile(k))
    /\ \A w \in Workers, k \in Keys : WF_vars(RequestCompile(w, k))

\* A record whose code recovery dropped gets code again, however often its request is dropped.
EarnedRecordGetsCode ==
    \A k \in Earned : (k \in Earned) ~> (k \in compiledKeys)

\* A plan whose estimate passed the expected compile time and that has a selection ends with code,
\* or with its compile rejected: only while the jobs run (FairSpec). A request the full queue dropped is
\* asked again by a later run end, which this model does not oblige a worker to make.
EarnedPlanGetsCode ==
    \A k \in Keys \ NoPlan : (k \in passed) ~> (k \in compiledKeys \/ k \in rejected \/ drops[k] > 0)

=============================================================================
