--------------------------- MODULE CacheFindOrAdd ---------------------------
EXTENDS Naturals, Sequences

CONSTANTS Workers, Keys, InjectBug

VARIABLES
    indexCount,      \* [Keys -> 0..2] live index entries per PlanKey (register_or_get)
    addQueue,        \* sequence of PlanKeys submitted for background lowered event
    compileClaimed,  \* [Keys -> BOOLEAN] try_claim_compile flag on canonical record
    compileStarted,  \* [Keys -> BOOLEAN] try_start_compile gate before JIT invoke
    activeCompiles,  \* [Keys -> 0..2] compiles currently queued/running
    totalCompiles,   \* [Keys -> 0..2] total JIT compiler invocations per key
    compiledKeys,    \* subset of Keys whose native slot is published
    seenKey          \* [Workers -> {0} \cup Keys] last prepared canonical key per worker

vars == <<indexCount, addQueue, compileClaimed, compileStarted, activeCompiles, totalCompiles, compiledKeys, seenKey>>

TypeOK ==
    /\ indexCount \in [Keys -> 0..2]
    /\ addQueue \in Seq(Keys)
    /\ compileClaimed \in [Keys -> BOOLEAN]
    /\ compileStarted \in [Keys -> BOOLEAN]
    /\ activeCompiles \in [Keys -> 0..2]
    /\ totalCompiles \in [Keys -> 0..2]
    /\ compiledKeys \subseteq Keys
    /\ seenKey \in [Workers -> ({0} \cup Keys)]

NoDuplicateEntries ==
    \A k \in Keys : indexCount[k] <= 1

SingleCompileInFlight ==
    \A k \in Keys : activeCompiles[k] <= 1

SingleCompileAcrossWorkers ==
    \A k \in Keys : totalCompiles[k] <= 1

ReaderSeesValidRecord ==
    \A w \in Workers : seenKey[w] # 0 => indexCount[seenKey[w]] = 1

Init ==
    /\ indexCount = [k \in Keys |-> 0]
    /\ addQueue = <<>>
    /\ compileClaimed = [k \in Keys |-> FALSE]
    /\ compileStarted = [k \in Keys |-> FALSE]
    /\ activeCompiles = [k \in Keys |-> 0]
    /\ totalCompiles = [k \in Keys |-> 0]
    /\ compiledKeys = {}
    /\ seenKey = [w \in Workers |-> 0]

\* Worker prepares key: lookup hit, or prepare_miss calling synchronous register_or_get.
WorkerLookupOrPrepare(w, k) ==
    IF indexCount[k] >= 1
    THEN
        /\ seenKey' = [seenKey EXCEPT ![w] = k]
        /\ UNCHANGED <<indexCount, addQueue, compileClaimed, compileStarted, activeCompiles, totalCompiles, compiledKeys>>
    ELSE
        /\ Len(addQueue) < 3
        /\ IF InjectBug
           THEN indexCount' = [indexCount EXCEPT ![k] = @ + 1]
           ELSE indexCount' = [indexCount EXCEPT ![k] = 1]
        /\ addQueue' = Append(addQueue, k)
        /\ seenKey' = [seenKey EXCEPT ![w] = k]
        /\ UNCHANGED <<compileClaimed, compileStarted, activeCompiles, totalCompiles, compiledKeys>>

\* Background job pops AddRecord and maintains memory bound idempotently.
RunAdd ==
    /\ Len(addQueue) > 0
    /\ LET k == Head(addQueue) IN
       /\ addQueue' = Tail(addQueue)
       /\ UNCHANGED <<indexCount, compileClaimed, compileStarted, activeCompiles, totalCompiles, compiledKeys, seenKey>>

\* Worker hot-path tries to claim the single in-flight compile slot on canonical record.
RequestCompile(w, k) ==
    /\ seenKey[w] = k
    /\ indexCount[k] >= 1
    /\ k \notin compiledKeys
    /\ IF InjectBug
       THEN
           /\ totalCompiles[k] < 2
           /\ activeCompiles' = [activeCompiles EXCEPT ![k] = @ + 1]
           /\ compileClaimed' = [compileClaimed EXCEPT ![k] = TRUE]
           /\ UNCHANGED compileStarted
       ELSE
           /\ ~compileClaimed[k]
           /\ ~compileStarted[k]
           /\ compileClaimed' = [compileClaimed EXCEPT ![k] = TRUE]
           /\ compileStarted' = [compileStarted EXCEPT ![k] = TRUE]
           /\ activeCompiles' = [activeCompiles EXCEPT ![k] = @ + 1]
    /\ UNCHANGED <<indexCount, addQueue, totalCompiles, compiledKeys, seenKey>>

\* Background job runs JIT compile (exactly once due to compileStarted) and publishes native_slot.
FinishCompile(k) ==
    /\ activeCompiles[k] > 0
    /\ totalCompiles[k] < 2
    /\ activeCompiles' = [activeCompiles EXCEPT ![k] = @ - 1]
    /\ totalCompiles' = [totalCompiles EXCEPT ![k] = @ + 1]
    /\ compiledKeys' = compiledKeys \cup {k}
    /\ UNCHANGED <<indexCount, addQueue, compileClaimed, compileStarted, seenKey>>

Next ==
    \/ \E w \in Workers, k \in Keys : WorkerLookupOrPrepare(w, k)
    \/ RunAdd
    \/ \E w \in Workers, k \in Keys : RequestCompile(w, k)
    \/ \E k \in Keys : FinishCompile(k)

Spec == Init /\ [][Next]_vars

=============================================================================
