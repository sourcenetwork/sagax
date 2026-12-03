--------------------------- MODULE CacheFindOrAdd ---------------------------
EXTENDS Naturals, Sequences

CONSTANTS Workers, Keys, InjectBug

VARIABLES
    indexCount,      \* [Keys -> 0..2] live index entries per PlanKey
    addQueue,        \* sequence of PlanKeys submitted by workers
    compileClaimed,  \* [Keys -> BOOLEAN] CAS claim flag per record
    activeCompiles,  \* [Keys -> 0..2] compiles currently queued/running
    compiledKeys,    \* subset of Keys whose native slot is published
    seenKey          \* [Workers -> {0} \cup Keys] last looked up valid key

vars == <<indexCount, addQueue, compileClaimed, activeCompiles, compiledKeys, seenKey>>

TypeOK ==
    /\ indexCount \in [Keys -> 0..2]
    /\ addQueue \in Seq(Keys)
    /\ compileClaimed \in [Keys -> BOOLEAN]
    /\ activeCompiles \in [Keys -> 0..2]
    /\ compiledKeys \subseteq Keys
    /\ seenKey \in [Workers -> ({0} \cup Keys)]

NoDuplicateEntries ==
    \A k \in Keys : indexCount[k] <= 1

SingleCompileInFlight ==
    \A k \in Keys : activeCompiles[k] <= 1

ReaderSeesValidRecord ==
    \A w \in Workers : seenKey[w] # 0 => indexCount[seenKey[w]] = 1

Init ==
    /\ indexCount = [k \in Keys |-> 0]
    /\ addQueue = <<>>
    /\ compileClaimed = [k \in Keys |-> FALSE]
    /\ activeCompiles = [k \in Keys |-> 0]
    /\ compiledKeys = {}
    /\ seenKey = [w \in Workers |-> 0]

\* Worker lookup (wait-free read-only) and miss -> submit AddRecord job.
WorkerLookupOrSubmit(w, k) ==
    IF indexCount[k] >= 1
    THEN
        /\ seenKey' = [seenKey EXCEPT ![w] = k]
        /\ UNCHANGED <<indexCount, addQueue, compileClaimed, activeCompiles, compiledKeys>>
    ELSE
        /\ Len(addQueue) < 3
        /\ addQueue' = Append(addQueue, k)
        /\ UNCHANGED <<indexCount, compileClaimed, activeCompiles, compiledKeys, seenKey>>

\* Background job pops AddRecord and performs insert_if_absent.
RunAdd ==
    /\ Len(addQueue) > 0
    /\ LET k == Head(addQueue) IN
       /\ addQueue' = Tail(addQueue)
       /\ IF InjectBug
          THEN indexCount' = [indexCount EXCEPT ![k] = @ + 1]
          ELSE indexCount' = [indexCount EXCEPT ![k] = IF @ = 0 THEN 1 ELSE 1]
    /\ UNCHANGED <<compileClaimed, activeCompiles, compiledKeys, seenKey>>

\* Worker hot-path tries to claim the single in-flight compile slot.
RequestCompile(k) ==
    /\ indexCount[k] = 1
    /\ k \notin compiledKeys
    /\ IF InjectBug
       THEN
           /\ activeCompiles' = [activeCompiles EXCEPT ![k] = @ + 1]
           /\ compileClaimed' = [compileClaimed EXCEPT ![k] = TRUE]
       ELSE
           /\ ~compileClaimed[k]
           /\ compileClaimed' = [compileClaimed EXCEPT ![k] = TRUE]
           /\ activeCompiles' = [activeCompiles EXCEPT ![k] = @ + 1]
    /\ UNCHANGED <<indexCount, addQueue, compiledKeys, seenKey>>

\* Background job finishes native compile and publishes native_slot.
FinishCompile(k) ==
    /\ activeCompiles[k] > 0
    /\ activeCompiles' = [activeCompiles EXCEPT ![k] = @ - 1]
    /\ compiledKeys' = compiledKeys \cup {k}
    /\ UNCHANGED <<indexCount, addQueue, compileClaimed, seenKey>>

Next ==
    \/ \E w \in Workers, k \in Keys : WorkerLookupOrSubmit(w, k)
    \/ RunAdd
    \/ \E k \in Keys : RequestCompile(k)
    \/ \E k \in Keys : FinishCompile(k)

Spec == Init /\ [][Next]_vars

=============================================================================
