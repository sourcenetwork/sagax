--------------------------- MODULE PipelineDriver ---------------------------
(***************************************************************************)
(* The resumable driver working through row pages with a cursor inside the *)
(* current page. The host keeps the page it delivered and passes it again  *)
(* on every call until the driver asks for the next one, except on a call  *)
(* that answers a keyed lookup or a host step. A sink that is full or an   *)
(* exhausted budget stops the driver inside a chunk: the chunk stays held  *)
(* with the position of its next row, and the next call emits from there.  *)
(*                                                                         *)
(* Rows are numbered 1..Rows and a page is PageSize consecutive rows. A    *)
(* chunk is at most Cap rows of one page. Budget is the rows a call may    *)
(* emit. The model stays small on purpose: the invariants are about the    *)
(* order and count of emitted rows, not about row contents.                *)
(***************************************************************************)
EXTENDS Naturals, Sequences

CONSTANTS Rows, PageSize, Cap, Budget, Bug

ASSUME Bug \in {"None", "EmitAfterDone", "DropRest", "RepeatRest", "KeepLent"}

NPages == (Rows + PageSize - 1) \div PageSize
Min(a, b) == IF a < b THEN a ELSE b
PageStart(p) == (p - 1) * PageSize + 1
\* One past the last row of page p.
PageEnd(p) == Min(p * PageSize, Rows) + 1

VARIABLES
    page,       \* page the driver's cursor is on, 0 before the first
    hostPage,   \* page the host holds, 0 before the first
    nextRow,    \* first row of the page not admitted yet
    held,       \* <<>> or <<start, end, emitPos>>: the chunk in its slot, rows emitPos..end-1 unemitted
    stage,      \* what the driver last returned, or "Run" while a call is in progress
    inCall,     \* TRUE between a host call and the driver's return
    lent,       \* the driver keeps a borrow into the host's page between calls
    answer,     \* the current call answers a lookup or host step and carries no page
    emitted,    \* row ids in emission order
    budgetLeft, \* rows the current call may still emit
    done,       \* the driver returned Done
    cancelled   \* the host dropped the run, or the driver refused a call

vars == <<page, hostPage, nextRow, held, stage, inCall, lent, answer,
          emitted, budgetLeft, done, cancelled>>

RowsLeft == held # <<>> \/ nextRow < PageEnd(page)

TypeOK ==
    /\ page \in 0..NPages
    /\ hostPage \in 0..NPages
    /\ nextRow \in 1..(Rows + 1)
    /\ held = <<>> \/ (Len(held) = 3 /\ held[1] \in 1..Rows /\ held[2] \in 2..(Rows + 1)
                       /\ held[3] \in 1..Rows)
    /\ stage \in {"Run", "NeedPage", "NeedKeys", "Host", "Yield"}
    /\ inCall \in BOOLEAN
    /\ lent \in BOOLEAN
    /\ answer \in BOOLEAN
    /\ emitted \in Seq(Nat)
    /\ budgetLeft \in 0..Budget
    /\ done \in BOOLEAN
    /\ cancelled \in BOOLEAN
    /\ ~(done /\ cancelled)

\* Every row is emitted once, in order: the output is always a prefix of 1..Rows.
ExactlyOnceInOrder ==
    /\ Len(emitted) <= Rows
    /\ \A i \in 1..Len(emitted) : emitted[i] = i

DoneImpliesComplete == done => Len(emitted) = Rows

\* A borrow into the host's page outlives a call only for a chunk that is still held.
LentOnlyWhileHeld == lent => held # <<>>

\* The page is read only inside a call, and a borrow kept between calls is of the host's page.
DerefOnlyInCall ==
    /\ inCall => stage = "Run"
    /\ lent => (page # 0 /\ hostPage = page)

Init ==
    /\ page = 0
    /\ hostPage = 0
    /\ nextRow = 1
    /\ held = <<>>
    /\ stage = "NeedPage"
    /\ inCall = FALSE
    /\ lent = FALSE
    /\ answer = FALSE
    /\ emitted = <<>>
    /\ budgetLeft = 0
    /\ done = FALSE
    /\ cancelled = FALSE

Live == ~done /\ ~cancelled

(* Host actions. *)

\* The host answers NeedPage with the next page: a new cursor, the old one is gone.
Deliver ==
    /\ Live /\ ~inCall /\ stage = "NeedPage"
    /\ hostPage < NPages
    /\ hostPage' = hostPage + 1
    /\ page' = hostPage + 1
    /\ nextRow' = PageStart(hostPage + 1)
    /\ held' = <<>>
    /\ stage' = "Run" /\ inCall' = TRUE /\ answer' = FALSE
    /\ budgetLeft' = Budget
    /\ UNCHANGED <<lent, emitted, done, cancelled>>

\* After a Yield the host passes the page it still holds again.
Repass ==
    /\ Live /\ ~inCall /\ stage = "Yield"
    /\ page # 0 /\ hostPage = page
    /\ stage' = "Run" /\ inCall' = TRUE /\ answer' = FALSE
    /\ budgetLeft' = Budget
    /\ UNCHANGED <<page, hostPage, nextRow, held, lent, emitted, done, cancelled>>

\* The host answers a keyed lookup or a host step: no page goes with this call.
Answer ==
    /\ Live /\ ~inCall /\ stage \in {"NeedKeys", "Host"}
    /\ stage' = "Run" /\ inCall' = TRUE /\ answer' = TRUE
    /\ budgetLeft' = Budget
    /\ UNCHANGED <<page, hostPage, nextRow, held, lent, emitted, done, cancelled>>

\* The host drops the run between calls.
Cancel ==
    /\ Live /\ ~inCall
    /\ cancelled' = TRUE
    /\ UNCHANGED <<page, hostPage, nextRow, held, stage, inCall, lent, answer, emitted,
                   budgetLeft, done>>

\* The host passes a different page while the current one is unfinished: the driver refuses
\* the call with a protocol error and the run ends without emitting anything.
PassOther ==
    /\ Live /\ ~inCall /\ stage = "Yield" /\ page # 0 /\ RowsLeft
    /\ cancelled' = TRUE
    /\ UNCHANGED <<page, hostPage, nextRow, held, stage, inCall, lent, answer, emitted,
                   budgetLeft, done>>

(* Driver actions, all inside a call. *)

\* Admit the next chunk of the page into its slot. A call that carries no page cannot.
Admit ==
    /\ Live /\ inCall /\ stage = "Run" /\ ~answer
    /\ held = <<>> /\ budgetLeft > 0
    /\ nextRow < PageEnd(page)
    /\ LET n == Min(Cap, PageEnd(page) - nextRow)
       IN /\ held' = <<nextRow, nextRow + n, nextRow>>
          /\ nextRow' = nextRow + n
    /\ UNCHANGED <<page, hostPage, stage, inCall, lent, answer, emitted, budgetLeft, done,
                   cancelled>>

\* Emit the held chunk's next row.
EmitRow ==
    /\ Live /\ inCall /\ stage = "Run"
    /\ held # <<>> /\ budgetLeft > 0
    /\ emitted' = Append(emitted, held[3])
    /\ held' = IF held[3] + 1 = held[2] THEN <<>> ELSE <<held[1], held[2], held[3] + 1>>
    /\ budgetLeft' = budgetLeft - 1
    /\ lent' = IF Bug = "KeepLent" THEN lent ELSE (lent /\ held[3] + 1 < held[2])
    /\ UNCHANGED <<page, hostPage, nextRow, stage, inCall, answer, done, cancelled>>

\* The sink takes the row and answers Full: the call must stop after it.
SinkFull ==
    /\ Live /\ inCall /\ stage = "Run"
    /\ held # <<>> /\ budgetLeft > 0
    /\ emitted' = Append(emitted, held[3])
    /\ held' = IF held[3] + 1 = held[2] THEN <<>> ELSE <<held[1], held[2], held[3] + 1>>
    /\ budgetLeft' = 0
    /\ lent' = IF Bug = "KeepLent" THEN lent ELSE (lent /\ held[3] + 1 < held[2])
    /\ UNCHANGED <<page, hostPage, nextRow, stage, inCall, answer, done, cancelled>>

\* The chunk's remaining rows move to a stage that needs an answer. The cursor keeps its place.
StageStep ==
    /\ Live /\ inCall /\ stage = "Run" /\ ~answer
    /\ held # <<>>
    /\ \E s \in {"NeedKeys", "Host"} : stage' = s
    /\ inCall' = FALSE
    /\ lent' = FALSE
    /\ UNCHANGED <<page, hostPage, nextRow, held, answer, emitted, budgetLeft, done, cancelled>>

\* Leave the call with Yield or NeedPage. A chunk still held keeps its slot and its position.
Return ==
    /\ Live /\ inCall /\ stage = "Run"
    /\ \/ /\ (budgetLeft = 0 \/ (answer /\ held = <<>>))
          /\ stage' = "Yield"
       \/ /\ ~RowsLeft /\ page < NPages
          /\ stage' = "NeedPage"
    /\ held' = IF Bug = "DropRest" THEN <<>>
               ELSE IF Bug = "RepeatRest" /\ held # <<>> THEN <<held[1], held[2], held[1]>>
               ELSE held
    /\ lent' = IF Bug = "KeepLent" THEN lent \/ held' # <<>> ELSE held' # <<>>
    /\ inCall' = FALSE
    /\ UNCHANGED <<page, hostPage, nextRow, answer, emitted, budgetLeft, done, cancelled>>

\* The last page is fully admitted and emitted: the driver is done.
Finish ==
    /\ Live /\ inCall /\ stage = "Run"
    /\ page = NPages /\ held = <<>> /\ nextRow = PageEnd(page)
    /\ done' = TRUE
    /\ inCall' = FALSE
    /\ UNCHANGED <<page, hostPage, nextRow, held, stage, lent, answer, emitted, budgetLeft,
                   cancelled>>

\* Terminal self-loop once the run is over.
Terminal ==
    /\ done \/ cancelled
    /\ UNCHANGED vars

\* Injected bug: a row is emitted after Done.
BugEmitAfterDone ==
    /\ Bug = "EmitAfterDone"
    /\ done
    /\ emitted' = Append(emitted, 1)
    /\ UNCHANGED <<page, hostPage, nextRow, held, stage, inCall, lent, answer, budgetLeft,
                   done, cancelled>>

Next ==
    \/ Deliver \/ Repass \/ Answer \/ Cancel \/ PassOther
    \/ Admit \/ EmitRow \/ SinkFull \/ StageStep \/ Return \/ Finish
    \/ Terminal
    \/ BugEmitAfterDone

\* A host that keeps feeding the driver and does not cancel: the run ends.
FairSpec ==
    /\ Init
    /\ [][Next]_vars
    /\ WF_vars(Deliver) /\ WF_vars(Repass) /\ WF_vars(Answer)
    /\ WF_vars(Admit) /\ WF_vars(EmitRow) /\ WF_vars(Return) /\ WF_vars(Finish)

FedRunTerminates == <>(done \/ cancelled)

=============================================================================
