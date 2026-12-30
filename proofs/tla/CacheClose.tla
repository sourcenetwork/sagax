----------------------------- MODULE CacheClose -----------------------------
\* The story, in plain words.
\*
\* The cache keeps compiled queries. One background job at a time may hold its disk store, and the
\* store holds the lock of the directory. Anyone may close the cache at any moment: another thread,
\* or the job itself, from a host callback it runs while it holds the store.
\*
\* What must never happen: a close that waits for the job (the job may be the caller, and would wait
\* for itself forever), a cache that says it is closed while the directory is still locked, a store
\* dropped while a job uses it, or an item left in a closed cache with its memory still charged.
\*
\* How it works: a close makes one swap on the store's state. If no job holds the store, the closer
\* finishes the close itself. If a job does, the closer returns at once, and the job finishes the
\* close when it lets the store go, also when it is unwinding from a panic.
\*
\* Code: crates/sagax-cache/src/cache.rs (`close`, `finish_close`, `clear_index`, `StoreGuard::drop`,
\* `register_or_get`) and cache_jobs.rs (`insert_with_memory_bound`, and the native code published by
\* `handle_verify_disk_job`, `handle_compile_job` and `handle_persist_and_load`).
\* Segments, mappings and crashes are in CacheDiskLifecycle.tla.
EXTENDS Naturals

CONSTANTS
    Items,          \* Things put in the cache: a plan's record, or its native code.
    Outside,        \* Threads that call close and are not the job.
    WaitForJob,     \* Planted bug: a close that finds a job waits for it.
    LoseHandoff,    \* Planted bug: the job ignores that a close was handed to it.
    ClosedEarly,    \* Planted bug: is_closed() answers from the early "refuse new work" flag.
    NoRecheck,      \* Planted bug: an insertion does not look at the flag again afterwards.
    TakeFromJob,    \* Planted bug: a close takes the store although a job holds it.
    IgnorePoisoned  \* Planted bug: a close leaves a store whose job panicked to nobody.

VARIABLES
    store,    \* The state every close and job swaps: see TypeOK for its values.
    locked,   \* Whether the directory lock is held.
    refuse,   \* The early flag: new work is refused from the start of the first close.
    call,     \* Where each close call is: not made, flag set, finishing the close, or returned.
    job,      \* The job: idle, holding the store, calling close while holding it, or finishing.
    put,      \* Where each insertion is: not started, allowed in, in the cache, or over.
    inside    \* The items in the cache. An item is charged to the memory ledger while it is here.

vars == <<store, locked, refuse, call, job, put, inside>>

\* Every close call: the outside threads, and the job calling from its own callback.
Callers == Outside \cup {"job"}

TypeOK ==
    /\ store \in {"Idle", "Busy", "Closing", "Poisoned", "Taking", "Clearing", "Closed"}
    /\ locked \in BOOLEAN
    /\ refuse \in BOOLEAN
    /\ call \in [Callers -> {"none", "flagged", "finishing", "returned"}]
    /\ job \in {"idle", "holding", "calling", "finishing"}
    /\ put \in [Items -> {"none", "allowed", "in", "over"}]
    /\ inside \subseteq Items

\* At the start the cache is open and empty, and its directory is locked.
Init ==
    /\ store = "Idle"
    /\ locked = TRUE
    /\ refuse = FALSE
    /\ call = [c \in Callers |-> "none"]
    /\ job = "idle"
    /\ put = [i \in Items |-> "none"]
    /\ inside = {}

\* What is_closed() answers.
IsClosed == IF ClosedEarly THEN refuse ELSE store = "Closed"

------------------------------------------------------------------------------
\* The job.

\* A job takes the idle store.
JobTakes ==
    /\ job = "idle" /\ store = "Idle"
    /\ job' = "holding" /\ store' = "Busy"
    /\ UNCHANGED <<locked, refuse, call, put, inside>>

\* The job lets the store go. With no close pending the store is idle again, or poisoned if the job
\* panicked. With one pending, the job itself now finishes that close.
JobLetsGo(panicked) ==
    /\ job = "holding"
    /\ IF store = "Closing" /\ ~LoseHandoff
       THEN store' = "Taking" /\ job' = "finishing"
       ELSE /\ store' = IF store \in {"Busy", "Closing"}
                        THEN (IF panicked THEN "Poisoned" ELSE "Idle")
                        ELSE store
            /\ job' = "idle"
    /\ UNCHANGED <<locked, refuse, call, put, inside>>

------------------------------------------------------------------------------
\* A close call.

\* Step 1: refuse new work. The job calls only while it holds the store, and is busy calling until
\* the call returns.
CloseStarts(c) ==
    /\ call[c] = "none"
    /\ IF c = "job" THEN job = "holding" /\ job' = "calling" ELSE UNCHANGED job
    /\ call' = [call EXCEPT ![c] = "flagged"]
    /\ refuse' = TRUE
    /\ UNCHANGED <<store, locked, put, inside>>

\* The call is over; a job that made it goes back to its work.
Returns(c) ==
    /\ call' = [call EXCEPT ![c] = "returned"]
    /\ IF c = "job" THEN job' = "holding" ELSE UNCHANGED job

\* Step 2: one swap decides who finishes.
CloseSwaps(c) ==
    /\ call[c] = "flagged"
    /\ \/ \* Nobody holds the store: this caller finishes.
          /\ store = "Idle" \/ (store = "Poisoned" /\ ~IgnorePoisoned) \/ (store = "Busy" /\ TakeFromJob)
          /\ store' = "Taking"
          /\ call' = [call EXCEPT ![c] = "finishing"]
          /\ UNCHANGED job
       \/ \* A job holds it: leave the close to the job and return.
          /\ store = "Busy" /\ ~TakeFromJob
          /\ store' = "Closing"
          /\ IF WaitForJob THEN UNCHANGED <<call, job>> ELSE Returns(c)
       \/ \* Somebody else is closing, or has closed: return.
          /\ store \in {"Closing", "Taking", "Clearing", "Closed"} \/ (store = "Poisoned" /\ IgnorePoisoned)
          /\ WaitForJob => store = "Closed"
          /\ Returns(c)
          /\ UNCHANGED store
    /\ UNCHANGED <<locked, refuse, put, inside>>

------------------------------------------------------------------------------
\* Finishing the close, on whichever thread won it.

\* First the store is dropped, which releases the directory lock.
DropStore ==
    /\ store = "Taking"
    /\ store' = "Clearing" /\ locked' = FALSE
    /\ UNCHANGED <<refuse, call, job, put, inside>>

\* Then the items are removed one at a time, each giving its memory back.
RemoveOne ==
    /\ store = "Clearing"
    /\ \E i \in inside : inside' = inside \ {i}
    /\ UNCHANGED <<store, locked, refuse, call, job, put>>

\* When a pass finds nothing, the cache is closed. It never waits for an insertion on its way.
Finish ==
    /\ store = "Clearing" /\ inside = {}
    /\ store' = "Closed"
    /\ IF job = "finishing"
       THEN job' = "idle" /\ UNCHANGED call
       ELSE /\ call' = [c \in Callers |-> IF call[c] = "finishing" THEN "returned" ELSE call[c]]
            /\ UNCHANGED job
    /\ UNCHANGED <<locked, refuse, put, inside>>

------------------------------------------------------------------------------
\* An insertion races with the close. Both sides write first and read second, with a full fence in
\* between: the insertion puts its item in, then looks at the flag; the close sets the flag, then
\* looks for items. So at least one of the two sees the other.

\* The insertion looks at the flag once before it starts.
PutAllowed(i) ==
    /\ put[i] = "none"
    /\ put' = [put EXCEPT ![i] = IF refuse THEN "over" ELSE "allowed"]
    /\ UNCHANGED <<store, locked, refuse, call, job, inside>>

\* The item goes in, however long ago that look was.
PutIn(i) ==
    /\ put[i] = "allowed"
    /\ put' = [put EXCEPT ![i] = "in"]
    /\ inside' = inside \cup {i}
    /\ UNCHANGED <<store, locked, refuse, call, job>>

\* The second look: if a close has begun, the insertion takes its own item out again.
PutRechecks(i) ==
    /\ put[i] = "in"
    /\ put' = [put EXCEPT ![i] = "over"]
    /\ inside' = IF refuse /\ ~NoRecheck THEN inside \ {i} ELSE inside
    /\ UNCHANGED <<store, locked, refuse, call, job>>

------------------------------------------------------------------------------
\* Everything that can happen. The last line lets a finished run rest, so TLC does not call it stuck.
Next ==
    \/ JobTakes \/ JobLetsGo(TRUE) \/ JobLetsGo(FALSE)
    \/ \E c \in Callers : CloseStarts(c) \/ CloseSwaps(c)
    \/ DropStore \/ RemoveOne \/ Finish
    \/ \E i \in Items : PutAllowed(i) \/ PutIn(i) \/ PutRechecks(i)
    \/ UNCHANGED vars

\* A thread that can take its next step takes it in the end. Nothing makes a job start, or anyone
\* call close.
Fair ==
    /\ WF_vars(JobLetsGo(TRUE) \/ JobLetsGo(FALSE))
    /\ \A c \in Callers : WF_vars(CloseSwaps(c))
    /\ WF_vars(DropStore) /\ WF_vars(RemoveOne) /\ WF_vars(Finish)
    /\ \A i \in Items : WF_vars(PutIn(i)) /\ WF_vars(PutRechecks(i))

Spec == Init /\ [][Next]_vars /\ Fair

------------------------------------------------------------------------------
\* The store is never dropped while a job uses it.
JobKeepsItsStore == job \in {"holding", "calling"} => store \in {"Busy", "Closing"}

\* When is_closed() says yes, the directory can be opened again.
ClosedMeansUnlocked == IsClosed => ~locked

\* In a closed cache, an item can only belong to an insertion about to take it out again.
ClosedMeansEmpty == store = "Closed" => \A i \in inside : put[i] = "in"

\* Every close call returns, also one the job makes while it holds the store.
CloseReturns == \A c \in Callers : (call[c] = "flagged") ~> (call[c] = "returned")

\* Once anyone has called close, the cache ends closed, unlocked and empty.
CloseFinishes == refuse ~> [](store = "Closed" /\ ~locked /\ inside = {})
=============================================================================
