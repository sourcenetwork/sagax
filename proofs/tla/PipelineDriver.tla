--------------------------- MODULE PipelineDriver ---------------------------
(***************************************************************************)
(* The resumable driver working through row pages with a cursor inside the *)
(* current page. The host keeps the page it delivered and passes it again  *)
(* on every call until the driver asks for the next one, except on a call  *)
(* that answers a keyed lookup or a host step. An exhausted budget stops  *)
(* the driver at a chunk boundary, before it admits the next chunk. Only a *)
(* full sink stops it inside a chunk: the chunk stays held with the        *)
(* position of its next row, and the next call emits from there.           *)
(*                                                                         *)
(* Rows are numbered 1..Rows and a page is PageSize consecutive rows. A    *)
(* chunk is at most Cap rows of one page. Budget is the rows a call may    *)
(* admit: a chunk is charged when admitted and admitted only while budget  *)
(* is left, so emitting its rows costs nothing more. The model stays      *)
(* small on purpose: the invariants are about the order and count of       *)
(* emitted rows, not about row contents.                                   *)
(*                                                                         *)
(* An input is a row page or a column batch, chosen per delivery. Both are *)
(* lent: a chunk's columns point into host memory. A batch is checked once *)
(* when its first call opens it (its offsets and UTF-8, as the check of    *)
(* the column buffers), and no chunk is bound from an unchecked batch. A   *)
(* call that finds a chunk held from an earlier call binds its columns     *)
(* again from the batch the host passed again before it reads them; the    *)
(* pointers of an earlier call are not read.                               *)
(*                                                                         *)
(* The pack gathers whole chunks of consecutive rows before a blocking     *)
(* operator without copying a value byte. A long view in it points into    *)
(* the page the host holds (packPage), so the pack is handed on, its rows  *)
(* going to the operator in order, before the call returns, whatever the  *)
(* step (a yield, a host step, a need or done), since the host may release *)
(* or replace its input once the call returns; a pack of fixed values and  *)
(* inline views carries across calls and pages. The operator takes at most *)
(* PackCap rows at once, so a pack that the next chunk would take past     *)
(* that is handed on before the chunk goes in.                             *)
(*                                                                         *)
(* After the last input page is admitted, finish_joins may emit additional *)
(* rows (spilled passes or unmatched build rows of Right/Full outer joins) *)
(* numbered (Rows + 1)..(Rows + JoinEndRows). The pre-join pack is handed  *)
(* on before join-end rows begin, and any pack filled by join-end rows     *)
(* must also be handed on before the pipeline finishes and resets its pack.*)
(***************************************************************************)
EXTENDS Naturals, Sequences

\* Cap: rows a chunk is admitted with. PackCap: rows a blocking operator takes at once. The code uses
\* one number for both and packs only the few rows of a chunk that passed its filters; here every row
\* passes, so PackCap is the larger one, or no pack would ever hold two chunks.
CONSTANTS Rows, JoinEndRows, PageSize, Cap, PackCap, Budget, Bug

ASSUME JoinEndRows \in Nat
ASSUME PackCap >= Cap

ASSUME Bug \in {"None", "EmitAfterDone", "DropRest", "RepeatRest", "KeepLent", "SkipCheck", "NoRebind",
                 "PackAcrossInput", "NativeRestart", "PackOverflow", "DropJoinEndPack"}

TotalRows == Rows + JoinEndRows
NPages == (Rows + PageSize - 1) \div PageSize
Min(a, b) == IF a < b THEN a ELSE b
PageStart(p) == (p - 1) * PageSize + 1
\* One past the last row of page p.
PageEnd(p) == Min(p * PageSize, Rows) + 1

VARIABLES
    page,       \* page the driver's cursor is on, 0 before the first
    hostPage,   \* page the host holds, 0 before the first
    nextRow,    \* first row of the page not admitted yet
    joinNext,   \* first join-end row in (Rows + 1)..(TotalRows + 1) not emitted yet
    packed,     \* <<>> or <<start, end>>: consecutive rows in the pack, not yet handed on
    packPage,   \* page a long view in the pack points into, 0 when it holds none
    held,       \* <<>> or <<start, end, emitPos>>: the chunk in its slot, rows emitPos..end-1 unemitted
    stage,      \* what the driver last returned, or "Run" while a call is in progress
    inCall,     \* TRUE between a host call and the driver's return
    lent,       \* page the pooled columns of the held chunk refer to, 0 none
    answer,     \* <<>> or <<start, end, next>>: owned rows of a chunk waiting for its NeedKeys or Host answer
    ansCall,    \* the current call answers a lookup or host step and carries no page
    deref,      \* page the last step read through a borrow, 0 when it read none
    emitted,    \* row ids in emission order
    budgetLeft, \* rows the current call may still admit
    full,       \* the sink answered Full in the current call
    done,       \* the driver returned Done
    cancelled,  \* the host dropped the run, or the driver refused a call
    kind,       \* "Page" or "Batch": what the host delivered last
    checked,    \* the delivered batch passed its once-per-batch check
    bound,      \* the held chunk's columns were bound from the input of the current call
    tier        \* "Interp" or "Native": the code the stage calls of this step run

vars == <<page, hostPage, nextRow, joinNext, packed, packPage, held, stage, inCall, lent, answer,
          ansCall, deref, emitted, budgetLeft, full, done, cancelled, kind, checked, bound, tier>>

\* The pack and the tier: what the host-facing actions leave alone together.
pk == <<packed, packPage, tier>>
PackCnt == IF packed = <<>> THEN 0 ELSE packed[2] - packed[1]
TotalAdmitted == (nextRow - 1) + (joinNext - (Rows + 1))

\* Rows a chunk triple still holds.
Cnt(t) == IF t = <<>> THEN 0 ELSE t[2] - t[3]
Chunk(t) == t = <<>> \/ (Len(t) = 3 /\ t[1] \in 1..TotalRows /\ t[2] \in 2..(TotalRows + 1)
                         /\ t[3] \in 1..TotalRows)

RowsLeft == held # <<>> \/ nextRow < PageEnd(page)

TypeOK ==
    /\ page \in 0..NPages
    /\ hostPage \in 0..NPages
    /\ nextRow \in 1..(Rows + 1)
    /\ joinNext \in (Rows + 1)..(TotalRows + 1)
    /\ Chunk(held)
    /\ Chunk(answer)
    /\ (packed = <<>> \/ (Len(packed) = 2 /\ packed[1] \in 1..TotalRows /\ packed[2] \in 2..(TotalRows + 1)
                         /\ packed[1] < packed[2]))
    /\ packPage \in 0..NPages
    /\ stage \in {"Run", "NeedPage", "NeedKeys", "Host", "Yield"}
    /\ inCall \in BOOLEAN
    /\ lent \in 0..NPages
    /\ ansCall \in BOOLEAN
    /\ deref \in 0..NPages
    /\ emitted \in Seq(Nat)
    /\ budgetLeft \in 0..Budget
    /\ full \in BOOLEAN
    /\ done \in BOOLEAN
    /\ cancelled \in BOOLEAN
    /\ ~(done /\ cancelled)
    /\ kind \in {"Page", "Batch"}
    /\ checked \in BOOLEAN
    /\ bound \in BOOLEAN
    /\ tier \in {"Interp", "Native"}

\* Every row is emitted once, in order: the output is always a prefix of 1..TotalRows.
ExactlyOnceInOrder ==
    /\ Len(emitted) <= TotalRows
    /\ \A i \in 1..Len(emitted) : emitted[i] = i
    \* Every admitted row (input or join-end) is emitted, held, in answer or packed, exactly once.
    /\ Len(emitted) + Cnt(held) + Cnt(answer) + PackCnt = TotalAdmitted

DoneImpliesComplete == done => Len(emitted) = TotalRows

\* Nothing remains buffered in the pack once the pipeline is done.
DoneImpliesPackEmpty == done => packed = <<>>

\* No chunk refers to a page the host released: a borrow is held only for a chunk that is still held.
LentOnlyWhileHeld ==
    /\ lent # 0 => (lent = hostPage /\ held # <<>>)

\* No chunk is bound from a batch whose buffers were not checked.
BatchCheckedBeforeBind == (kind = "Batch" /\ lent # 0) => checked

\* A batch's columns are read only after they were bound in the same call.
BatchReadOnlyBound == (kind = "Batch" /\ deref # 0) => bound

\* No view in the pack points into a page the host released: while the pack holds a long view,
\* the page it points into is the page the host holds.
NoViewPastInput == packPage # 0 => packPage = hostPage

\* The pack holds a view into the input only inside a call: every return hands it on first.
PackViewsOnlyInCall == packPage # 0 => inCall

\* The operator never gets more rows at once than it takes.
PackFits == PackCnt <= PackCap

\* The page is read only inside a call, and only the page that call carries.
DerefOnlyInCall == deref # 0 => (inCall /\ stage = "Run" /\ deref = hostPage)

Init ==
    /\ page = 0
    /\ hostPage = 0
    /\ nextRow = 1
    /\ joinNext = Rows + 1
    /\ packed = <<>>
    /\ packPage = 0
    /\ held = <<>>
    /\ stage = "NeedPage"
    /\ inCall = FALSE
    /\ lent = 0
    /\ answer = <<>>
    /\ ansCall = FALSE
    /\ deref = 0
    /\ emitted = <<>>
    /\ budgetLeft = 0
    /\ full = FALSE
    /\ done = FALSE
    /\ cancelled = FALSE
    /\ kind = "Page" /\ checked = FALSE /\ bound = FALSE
    /\ tier = "Interp"

Live == ~done /\ ~cancelled

(* Host actions. *)

\* The host answers NeedPage with the next page: a new cursor, the old one is gone.
Deliver ==
    /\ Live /\ ~inCall /\ stage = "NeedPage"
    /\ hostPage < NPages
    /\ hostPage' = hostPage + 1
    /\ page' = hostPage + 1
    /\ nextRow' = PageStart(hostPage + 1)
    /\ held' = IF Bug = "KeepLent" THEN held ELSE <<>>
    /\ lent' = IF Bug = "KeepLent" THEN lent ELSE 0
    /\ stage' = "Run" /\ inCall' = TRUE /\ ansCall' = FALSE /\ deref' = 0
    /\ budgetLeft' = Budget /\ full' = FALSE
    /\ kind' \in {"Page", "Batch"} /\ checked' = FALSE /\ bound' = FALSE
    /\ UNCHANGED <<joinNext, answer, emitted, done, cancelled, pk>>

\* After a Yield the host passes the page it still holds again.
Repass ==
    /\ Live /\ ~inCall /\ stage = "Yield"
    /\ page # 0 /\ hostPage = page
    /\ stage' = "Run" /\ inCall' = TRUE /\ ansCall' = FALSE /\ deref' = 0
    /\ budgetLeft' = Budget /\ full' = FALSE
    /\ bound' = FALSE
    /\ UNCHANGED <<page, hostPage, nextRow, joinNext, held, lent, answer, emitted, done, cancelled,
                   kind, checked, pk>>

\* The host answers a keyed lookup or a host step: no page goes with this call, and the waiting
\* owned rows come out of the stage.
Answer ==
    /\ Live /\ ~inCall /\ stage \in {"NeedKeys", "Host"}
    /\ stage' = "Run" /\ inCall' = TRUE /\ ansCall' = TRUE /\ deref' = 0
    /\ held' = answer /\ answer' = <<>>
    /\ budgetLeft' = Budget /\ full' = FALSE
    /\ bound' = FALSE
    /\ UNCHANGED <<page, hostPage, nextRow, joinNext, lent, emitted, done, cancelled, kind, checked, pk>>

\* The host drops the run between calls.
Cancel ==
    /\ Live /\ ~inCall
    /\ cancelled' = TRUE
    /\ UNCHANGED <<page, hostPage, nextRow, joinNext, held, stage, inCall, lent, answer, ansCall, deref,
                   emitted, budgetLeft, full, done, kind, checked, bound, pk>>

\* The host passes a different page while the current one is unfinished: the driver refuses
\* the call with a protocol error and the run ends without emitting anything.
PassOther ==
    /\ Live /\ ~inCall /\ stage = "Yield" /\ page # 0 /\ RowsLeft
    /\ cancelled' = TRUE
    /\ UNCHANGED <<page, hostPage, nextRow, joinNext, held, stage, inCall, lent, answer, ansCall, deref,
                   emitted, budgetLeft, full, done, kind, checked, bound, pk>>

(* Driver actions, all inside a call. *)

\* The first call over a batch checks its buffers once, before any chunk is bound.
Check ==
    /\ Live /\ inCall /\ stage = "Run" /\ ~ansCall
    /\ kind = "Batch" /\ ~checked /\ page # 0
    /\ checked' = TRUE
    /\ UNCHANGED <<page, hostPage, nextRow, joinNext, held, stage, inCall, lent, answer, ansCall, deref,
                   emitted, budgetLeft, full, done, cancelled, kind, bound, pk>>

\* A call that finds a chunk held from an earlier call binds its columns again from the batch the
\* host passed again (verified to be the same one).
Rebind ==
    /\ Live /\ inCall /\ stage = "Run" /\ ~ansCall
    /\ kind = "Batch" /\ checked /\ held # <<>> /\ lent # 0 /\ ~bound
    /\ bound' = TRUE /\ deref' = page
    /\ UNCHANGED <<page, hostPage, nextRow, joinNext, held, stage, inCall, lent, answer, ansCall,
                   emitted, budgetLeft, full, done, cancelled, kind, checked, pk>>

\* Admit the next chunk of the page into its slot. A call that carries no page cannot.
Admit ==
    /\ Live /\ inCall /\ stage = "Run" /\ ~ansCall
    /\ kind = "Page" \/ checked \/ Bug = "SkipCheck"
    /\ held = <<>> /\ budgetLeft > 0 /\ ~full
    /\ nextRow < PageEnd(page)
    /\ LET n == Min(Cap, PageEnd(page) - nextRow)
       IN /\ held' = <<nextRow, nextRow + n, nextRow>>
          /\ nextRow' = nextRow + n
          /\ budgetLeft' = budgetLeft - Min(n, budgetLeft)
    /\ lent' = page /\ deref' = page /\ bound' = TRUE
    /\ UNCHANGED <<page, hostPage, joinNext, stage, inCall, answer, ansCall, emitted, full, done,
                   cancelled, kind, checked, pk>>

\* After every input page is admitted, finish_joins emits unmatched build rows or spilled-pass
\* batches (`(Rows + 1)..TotalRows`). The pre-join pack is handed on before the first batch;
\* batches emitted here flow through the same downstream stages and sparse pack.
JoinEndAdmit ==
    /\ Live /\ inCall /\ stage = "Run"
    /\ page = NPages /\ nextRow = PageEnd(page)
    /\ held = <<>> /\ answer = <<>> /\ budgetLeft > 0 /\ ~full
    /\ joinNext <= TotalRows
    /\ (joinNext > Rows + 1 \/ packed = <<>>)
    /\ LET n == Min(Cap, TotalRows + 1 - joinNext)
       IN /\ held' = <<joinNext, joinNext + n, joinNext>>
          /\ joinNext' = joinNext + n
          /\ budgetLeft' = budgetLeft - Min(n, budgetLeft)
    /\ lent' = 0 /\ deref' = 0
    /\ UNCHANGED <<page, hostPage, nextRow, stage, inCall, answer, ansCall, emitted, full, done,
                   cancelled, kind, checked, bound, pk>>

\* Emit the held chunk's next row.
EmitRow ==
    /\ Live /\ inCall /\ stage = "Run"
    /\ held # <<>> /\ ~full /\ packed = <<>>
    /\ lent = 0 \/ kind = "Page" \/ bound \/ Bug = "NoRebind"
    /\ emitted' = Append(emitted, held[3])
    /\ held' = IF held[3] + 1 = held[2] THEN <<>> ELSE <<held[1], held[2], held[3] + 1>>
    /\ lent' = IF held[3] + 1 = held[2] THEN 0 ELSE lent
    /\ deref' = lent
    /\ UNCHANGED <<page, hostPage, nextRow, joinNext, stage, inCall, answer, ansCall, budgetLeft, full,
                   done, cancelled, kind, checked, bound, pk>>

\* The sink takes the row and answers Full: the call must stop after it.
SinkFull ==
    /\ Live /\ inCall /\ stage = "Run"
    /\ held # <<>> /\ ~full /\ packed = <<>>
    /\ lent = 0 \/ kind = "Page" \/ bound \/ Bug = "NoRebind"
    /\ emitted' = Append(emitted, held[3])
    /\ held' = IF held[3] + 1 = held[2] THEN <<>> ELSE <<held[1], held[2], held[3] + 1>>
    /\ full' = TRUE
    /\ lent' = IF held[3] + 1 = held[2] THEN 0 ELSE lent
    /\ deref' = lent
    /\ UNCHANGED <<page, hostPage, nextRow, joinNext, stage, inCall, answer, ansCall, budgetLeft, done,
                   cancelled, kind, checked, bound, pk>>

\* The driver moves the whole held chunk into the pack. A chunk with a long view pins the page
\* its views point into; a pack never holds rows of two pages that way.
Pack ==
    /\ Live /\ inCall /\ stage = "Run"
    /\ held # <<>> /\ ~full /\ held[3] = held[1]
    /\ lent = 0 \/ kind = "Page" \/ bound \/ Bug = "NoRebind"
    /\ (packed = <<>> \/ (packed # <<>> /\ packed[2] = held[1]))
    /\ PackCnt + (held[2] - held[1]) <= PackCap \/ Bug = "PackOverflow"
    /\ \E long \in BOOLEAN :
         /\ packPage' = IF long /\ held[1] <= Rows THEN page ELSE packPage
         /\ (~(long /\ held[1] <= Rows) \/ packPage = 0 \/ packPage = page)
    /\ packed' = IF packed = <<>> THEN <<held[1], held[2]>> ELSE <<packed[1], held[2]>>
    /\ held' = <<>> /\ lent' = 0 /\ deref' = lent
    /\ UNCHANGED <<page, hostPage, nextRow, joinNext, stage, inCall, answer, ansCall, emitted,
                   budgetLeft, full, done, cancelled, kind, checked, bound, tier>>

\* The pack goes to its operator in row order and empties, whole and without yielding.
HandOn ==
    /\ Live /\ inCall /\ stage = "Run" /\ packed # <<>>
    /\ emitted' = emitted \o [i \in 1..(packed[2] - packed[1]) |-> packed[1] + i - 1]
    /\ packed' = <<>> /\ packPage' = 0
    /\ UNCHANGED <<page, hostPage, nextRow, joinNext, held, stage, inCall, lent, answer, ansCall,
                   deref, budgetLeft, full, done, cancelled, kind, checked, bound, tier>>

\* The chunk's remaining rows move to a stage that needs an answer. The cursor keeps its place.
StageStep ==
    /\ Live /\ inCall /\ stage = "Run" /\ ~ansCall
    /\ held # <<>> /\ answer = <<>>
    /\ (packPage = 0 \/ Bug = "PackAcrossInput")
    /\ \E s \in {"NeedKeys", "Host"} : stage' = s
    /\ inCall' = FALSE
    /\ answer' = held /\ held' = <<>>
    /\ lent' = 0 /\ deref' = 0 /\ bound' = FALSE
    /\ UNCHANGED <<page, hostPage, nextRow, joinNext, ansCall, emitted, budgetLeft, full, done,
                   cancelled, kind, checked, pk>>

\* Leave the call with Yield or NeedPage. A chunk still held keeps its slot and its position.
Return ==
    /\ Live /\ inCall /\ stage = "Run"
    /\ (packPage = 0 \/ Bug = "PackAcrossInput")
    /\ \/ /\ (full \/ (budgetLeft = 0 /\ held = <<>>) \/ (ansCall /\ held = <<>>))
          /\ stage' = "Yield"
       \/ /\ (~RowsLeft \/ Bug = "KeepLent") /\ page < NPages
          /\ stage' = "NeedPage"
    /\ held' = IF Bug = "DropRest" THEN <<>>
               ELSE IF Bug = "RepeatRest" /\ held # <<>> THEN <<held[1], held[2], held[1]>>
               ELSE held
    /\ lent' = IF held' = <<>> THEN 0 ELSE lent
    /\ inCall' = FALSE /\ deref' = 0 /\ bound' = FALSE
    /\ UNCHANGED <<page, hostPage, nextRow, joinNext, answer, ansCall, emitted, budgetLeft, full, done,
                   cancelled, kind, checked, pk>>

\* The last page and every join-end batch are fully admitted and emitted: the driver is done.
\* With Bug = "DropJoinEndPack", a pack filled by join-end rows is dropped on pipeline advance
\* instead of handed on first (omitting the post-finish_joins flush).
Finish ==
    /\ Live /\ inCall /\ stage = "Run"
    /\ page = NPages /\ held = <<>> /\ answer = <<>> /\ nextRow = PageEnd(page)
    /\ joinNext = TotalRows + 1
    /\ (packed = <<>> \/ (Bug = "DropJoinEndPack" /\ JoinEndRows > 0 /\ packed[1] > Rows))
    /\ (packPage = 0 \/ Bug = "PackAcrossInput")
    /\ done' = TRUE
    /\ packed' = IF Bug = "DropJoinEndPack" THEN <<>> ELSE packed
    /\ packPage' = IF Bug = "DropJoinEndPack" THEN 0 ELSE packPage
    /\ inCall' = FALSE /\ deref' = 0 /\ bound' = FALSE
    /\ UNCHANGED <<page, hostPage, nextRow, joinNext, held, stage, lent, answer, ansCall, emitted,
                   budgetLeft, full, cancelled, kind, checked, tier>>

\* The run reads the kernel slot at the start of every call and loads the code it finds or goes
\* back to the interpreter: a switch happens only between calls, at any step boundary, a chunk held
\* from an earlier call included. It changes nothing but the code the next stage calls run.
SwitchTier ==
    /\ Live /\ ~inCall
    /\ tier' = IF tier = "Interp" THEN "Native" ELSE "Interp"
    /\ UNCHANGED <<page, hostPage, nextRow, joinNext, packed, packPage, held, stage, inCall, lent,
                   answer, ansCall, deref, emitted, budgetLeft, full, done, cancelled, kind, checked,
                   bound>>

\* Injected bug: the native tier does not continue from the held chunk's position but starts the
\* chunk again from its first row, so rows come out twice.
BugNativeRestart ==
    /\ Bug = "NativeRestart"
    /\ Live /\ inCall /\ stage = "Run" /\ tier = "Native"
    /\ held # <<>> /\ held[3] > held[1]
    /\ held' = <<held[1], held[2], held[1]>>
    /\ UNCHANGED <<page, hostPage, nextRow, joinNext, stage, inCall, lent, answer, ansCall, deref,
                   emitted, budgetLeft, full, done, cancelled, kind, checked, bound, pk>>

\* Terminal self-loop once the run is over.
Terminal ==
    /\ done \/ cancelled
    /\ UNCHANGED vars

\* Injected bug: a row is emitted after Done.
BugEmitAfterDone ==
    /\ Bug = "EmitAfterDone"
    /\ done
    /\ emitted' = Append(emitted, 1)
    /\ UNCHANGED <<page, hostPage, nextRow, joinNext, held, stage, inCall, lent, answer, ansCall, deref,
                   budgetLeft, full, done, cancelled, kind, checked, bound, pk>>

Next ==
    \/ Deliver \/ Repass \/ Answer \/ Cancel \/ PassOther
    \/ Check \/ Rebind \/ Admit \/ JoinEndAdmit \/ EmitRow \/ SinkFull \/ StageStep \/ Return
    \/ Finish \/ Pack \/ HandOn
    \/ SwitchTier \/ BugNativeRestart
    \/ Terminal
    \/ BugEmitAfterDone

\* A host that keeps feeding the driver and does not cancel: the run ends.
FairSpec ==
    /\ Init
    /\ [][Next]_vars
    /\ WF_vars(Deliver) /\ WF_vars(Repass) /\ WF_vars(Answer)
    /\ WF_vars(Check) /\ WF_vars(Rebind) /\ WF_vars(Admit) /\ WF_vars(JoinEndAdmit)
    /\ WF_vars(EmitRow) /\ WF_vars(Return) /\ WF_vars(Finish)
    /\ WF_vars(HandOn)

FedRunTerminates == <>(done \/ cancelled)

=============================================================================
