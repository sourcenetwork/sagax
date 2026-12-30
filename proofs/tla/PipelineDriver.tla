--------------------------- MODULE PipelineDriver ---------------------------
(***************************************************************************)
(* The resumable driver working through row pages with a cursor inside the *)
(* current page. The host keeps the page it delivered and passes it again  *)
(* on every call until the driver asks for the next one, except on a call  *)
(* that answers a keyed lookup, host step, or access mask request. An      *)
(* exhausted budget stops the driver at a chunk boundary, before it admits *)
(* the next chunk. Only a full sink stops it inside a chunk: the chunk     *)
(* stays held with the position of its next row, and the next call emits   *)
(* from there.                                                             *)
(*                                                                         *)
(* Modeled vs abstracted:                                                  *)
(* - Modeled: page/masked-page/batch cursor & admission, binding per-page  *)
(*   bitmasks (`pageMask`) and arbitrary per-chunk `NeedAccessMask`        *)
(*   denials (`gateDenied`), Contract P ownership across `NeedAccessMask`, *)
(*   lent-batch check & rebind, tier switches between calls, sparse pack   *)
(*   cap & host-view hand-on, multi-batch join-end admission               *)
(*   (finish_joins), join/reader lifetime across the final chunk and       *)
(*   EndPhase::Done table release. A call that returns an error ends the   *)
(*   run: the chunk in its slot, the rows waiting for an answer and the    *)
(*   pack are dropped with it, and every later call returns the same error *)
(*   and emits nothing (Fail).                                             *)
(* - Abstracted: row contents and non-access filter selectivity (so        *)
(*   PackCap >= Cap models multiple sparse chunks accumulating in one      *)
(*   pack), multi-pipeline composition, and spill I/O layout (modeled in   *)
(*   HashJoin.tla / SpillProtocol.tla).                                    *)
(*                                                                         *)
(* Rows are numbered 1..Rows (input pages of PageSize consecutive rows)    *)
(* followed by (Rows + 1)..(Rows + JoinEndRows) emitted by finish_joins    *)
(* (spilled passes or unmatched Right/Full build rows). A chunk is at most *)
(* Cap rows. Budget is the rows a call may admit: a chunk is charged when  *)
(* admitted and admitted only while budget is left, so emitting its rows   *)
(* costs nothing more.                                                     *)
(*                                                                         *)
(* The pack gathers whole chunks of consecutive rows before a blocking     *)
(* operator without copying a value byte. A long view in it points into    *)
(* the host input (packPage) or into a live join table / spilled reader    *)
(* page (packJoinView). The pack is handed on before the call returns      *)
(* whenever it holds any borrowed view, before the next join-end batch     *)
(* closes a spilled reader's previous page, before a chunk that would take *)
(* the pack past PackCap, and before ReleaseJoin frees the join table.     *)
(***************************************************************************)
EXTENDS Naturals, Sequences, FiniteSets

\* Cap: rows a chunk is admitted with. PackCap: rows a blocking operator takes at once. The code uses
\* one number for both and packs only the few rows of a chunk that passed its filters; here every row
\* passes, so PackCap is the larger one, or no pack would ever hold two chunks. A configuration whose
\* pack is to hold two chunks has PackCap >= 2 * Cap, or chunks that do not fill Cap (PageSize does
\* not divide by Cap).
CONSTANTS Rows, JoinEndRows, PageSize, Cap, PackCap, Budget, Bug

ASSUME JoinEndRows \in Nat
ASSUME PackCap >= Cap

ASSUME Bug \in {"None", "EmitAfterDone", "DropRest", "RepeatRest", "KeepLent", "SkipCheck", "NoRebind",
                 "PackAcrossInput", "NativeRestart", "PackOverflow", "DropJoinEndPack",
                 "EarlyJoinRelease", "RetryAfterError", "AccessMaskKeepLent",
                 "DropPageMask", "IgnoreGateMask"}

TotalRows == Rows + JoinEndRows
NPages == (Rows + PageSize - 1) \div PageSize
Min(a, b) == IF a < b THEN a ELSE b
PageStart(p) == (p - 1) * PageSize + 1
\* One past the last row of page p.
PageEnd(p) == Min(p * PageSize, Rows) + 1
PageRows(p) == PageStart(p)..(PageEnd(p) - 1)

VARIABLES
    page,         \* page the driver's cursor is on, 0 before the first
    hostPage,     \* page the host holds, 0 before the first
    nextRow,      \* first row of the page not admitted yet
    joinNext,     \* first join-end row in (Rows + 1)..(TotalRows + 1) not emitted yet
    joinLive,     \* TRUE while the join table / spilled reader pages are still live
    heldJoinView, \* TRUE while `held` carries views into the join table / reader pages
    packed,       \* <<>> or <<start, end>>: consecutive rows in the pack, not yet handed on
    packPage,     \* page a long view in the pack points into, 0 when it holds none
    packJoinView, \* TRUE while `packed` carries a long view into the join table / reader pages
    held,         \* <<>> or <<start, end, emitPos>>: the chunk in its slot, rows emitPos..end-1 unemitted
    stage,        \* what the driver last returned, or "Run" while a call is in progress
    inCall,       \* TRUE between a host call and the driver's return
    lent,         \* page the pooled columns of the held chunk refer to, 0 none
    answer,       \* <<>> or <<start, end, next>>: owned rows waiting for NeedKeys, Host, or NeedAccessMask
    ansCall,      \* the current call answers a lookup, host step, or access mask and carries no page
    deref,        \* page the last step read through a borrow, 0 when it read none
    emitted,      \* row ids in emission order
    budgetLeft,   \* rows the current call may still admit
    full,         \* the sink answered Full in the current call
    done,         \* the driver returned Done
    cancelled,    \* the host dropped the run, or the driver refused a call
    failed,       \* a call returned an error: the run is over and every later call returns it again
    failPack,     \* rows the pack held when the run failed, 0 until then (a witness, nothing reads it)
    kind,         \* "Page", "MaskedPage", or "Batch": what the host delivered last
    checked,      \* the delivered batch passed its once-per-batch check
    bound,        \* the held chunk's columns were bound from the input of the current call
    tier,         \* "Interp" or "Native": the code the stage calls of this step run
    pageMask,     \* subset of 1..Rows allowed by the host's delivered page masks
    gateDenied    \* subset of 1..TotalRows denied by a NeedAccessMask answer

vars == <<page, hostPage, nextRow, joinNext, joinLive, heldJoinView, packed, packPage, packJoinView,
          held, stage, inCall, lent, answer, ansCall, deref, emitted, budgetLeft, full, done,
          cancelled, failed, failPack, kind, checked, bound, tier, pageMask, gateDenied>>

\* The error state, untouched by every action but the failing one.
fl == <<failed, failPack>>

\* Join-end and pack/tier state untouched by host-facing and input-check actions.
jpk == <<joinNext, joinLive, heldJoinView, packed, packPage, packJoinView, tier>>

\* Access mask state untouched by actions that do not deliver a masked page or answer an access mask.
am == <<pageMask, gateDenied>>

PackCnt == IF packed = <<>> THEN 0 ELSE packed[2] - packed[1]
TotalAdmitted == (nextRow - 1) + (joinNext - (Rows + 1))

\* Rows a chunk triple still holds.
Cnt(t) == IF t = <<>> THEN 0 ELSE t[2] - t[3]
Chunk(t) == t = <<>> \/ (Len(t) = 3 /\ t[1] \in 1..TotalRows /\ t[2] \in 2..(TotalRows + 1)
                         /\ t[3] \in 1..TotalRows)

RowsLeft == held # <<>> \/ nextRow < PageEnd(page)

\* Every row denied either by a 0 bit in a page mask or by an AccessGate answer.
Denied == {r \in 1..TotalRows : (r <= Rows /\ r \notin pageMask) \/ r \in gateDenied}

\* The denial set the driver actually enforces (reduced under injected fail-open bugs).
ActiveDenied ==
    IF Bug = "DropPageMask" THEN gateDenied
    ELSE IF Bug = "IgnoreGateMask" THEN {r \in 1..Rows : r \notin pageMask}
    ELSE Denied

TypeOK ==
    /\ page \in 0..NPages
    /\ hostPage \in 0..NPages
    /\ nextRow \in 1..(Rows + 1)
    /\ joinNext \in (Rows + 1)..(TotalRows + 1)
    /\ joinLive \in BOOLEAN
    /\ heldJoinView \in BOOLEAN
    /\ Chunk(held)
    /\ Chunk(answer)
    /\ (packed = <<>> \/ (Len(packed) = 2 /\ packed[1] \in 1..TotalRows /\ packed[2] \in 2..(TotalRows + 1)
                         /\ packed[1] < packed[2]))
    /\ packPage \in 0..NPages
    /\ packJoinView \in BOOLEAN
    /\ stage \in {"Run", "NeedPage", "NeedKeys", "Host", "NeedAccessMask", "Yield"}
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
    /\ failed \in BOOLEAN
    /\ ~(done /\ failed)
    /\ failPack \in 0..PackCap
    /\ kind \in {"Page", "MaskedPage", "Batch"}
    /\ checked \in BOOLEAN
    /\ bound \in BOOLEAN
    /\ tier \in {"Interp", "Native"}
    /\ pageMask \subseteq 1..Rows
    /\ gateDenied \subseteq 1..TotalRows

\* Times a row id is in the output.
Occ(r) == Cardinality({i \in 1..Len(emitted) : emitted[i] = r})
Count(x) == IF x THEN 1 ELSE 0
InChunk(t, r) == t # <<>> /\ r >= t[3] /\ r < t[2]
InPack(r) == packed # <<>> /\ r >= packed[1] /\ r < packed[2]
\* Admitted: handed out by the input cursor or by finish_joins.
Admitted(r) == r < nextRow \/ (r > Rows /\ r < joinNext)
\* An admitted row that was denied (by page mask or gate) and has left all buffers without being emitted.
SettledDenied(r) ==
    r \in Denied /\ Admitted(r) /\ ~InChunk(held, r) /\ ~InChunk(answer, r) /\ ~InPack(r)

\* No emitted row has a 0 bit in a page mask or a denial from a gate.
NoDeniedRowEmitted ==
    \A i \in 1..Len(emitted) : emitted[i] \notin Denied

\* Every allowed row is emitted once, in strict order, and every admitted row is accounted for.
ExactlyOnceInOrder ==
    /\ Len(emitted) <= TotalRows
    /\ \A i \in 1..Len(emitted) : emitted[i] \in 1..TotalRows
    /\ \A i \in 1..(Len(emitted) - 1) : emitted[i] < emitted[i + 1]
    /\ failed \/ Len(emitted) + Cardinality({r \in 1..TotalRows : SettledDenied(r)})
                 + Cnt(held) + Cnt(answer) + PackCnt = TotalAdmitted

\* Row by row, not by count: no row reaches the output twice, in any run, and while a run has not
\* failed every row it admitted is in exactly one place: the output, the held chunk, the rows waiting
\* for an answer, the pack, or settled as denied.
EachAcceptedRowOnce ==
    /\ \A r \in 1..TotalRows : Occ(r) <= 1
    /\ \A r \in 1..TotalRows :
         ~Admitted(r) => (Occ(r) = 0 /\ ~InChunk(held, r) /\ ~InChunk(answer, r) /\ ~InPack(r))
    /\ ~failed =>
         \A r \in 1..TotalRows :
           Admitted(r) => (Occ(r) + Count(InChunk(held, r)) + Count(InChunk(answer, r))
                           + Count(InPack(r)) + Count(SettledDenied(r)) = 1)

\* The run that failed is not done, and its error is final: it stays failed and emits nothing.
FailedIsFinal == [][failed => (failed' /\ emitted' = emitted /\ ~done')]_vars

DoneImpliesComplete ==
    done => \A r \in 1..TotalRows : (r \notin Denied) <=> (Occ(r) = 1)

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

\* No held chunk or packed batch holds a view into a join table / reader page after it is released.
NoViewPastJoinRelease == (heldJoinView \/ packJoinView) => joinLive

\* The pack holds a borrowed view only inside a call: every return hands it on first.
PackViewsOnlyInCall == (packPage # 0 \/ packJoinView) => inCall

\* The operator never gets more rows at once than it takes.
PackFits == PackCnt <= PackCap

\* Witnesses, never invariants of a passing run: a configuration whose pack can hold two chunks
\* violates the first, and one whose run can fail with two chunks in the pack the second. A red
\* configuration of each shows the green ones reach those states, so PackFits and the error step
\* are not checked over a pack that never grew past one chunk.
PackHoldsOneChunk == PackCnt <= Cap
FailureHeldOneChunk == failPack <= Cap

\* The page is read only inside a call, and only the page that call carries.
DerefOnlyInCall == deref # 0 => (inCall /\ stage = "Run" /\ deref = hostPage)

Init ==
    /\ page = 0
    /\ hostPage = 0
    /\ nextRow = 1
    /\ joinNext = Rows + 1
    /\ joinLive = (JoinEndRows > 0)
    /\ heldJoinView = FALSE
    /\ packed = <<>>
    /\ packPage = 0
    /\ packJoinView = FALSE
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
    /\ failed = FALSE /\ failPack = 0
    /\ kind = "Page" /\ checked = FALSE /\ bound = FALSE
    /\ tier = "Interp"
    /\ pageMask = 1..Rows
    /\ gateDenied = {}

Live == ~done /\ ~cancelled /\ ~failed

(* Host actions. *)

\* The host answers NeedPage with the next page: a new cursor, the old one is gone.
\* A MaskedPage carries a binding bitmask over that page's rows recorded in `pageMask`.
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
    /\ \/ /\ kind' \in {"Page", "Batch"}
          /\ pageMask' = pageMask
       \/ /\ kind' = "MaskedPage"
          /\ \E keep \in SUBSET PageRows(hostPage + 1) :
               pageMask' = (pageMask \ PageRows(hostPage + 1)) \cup keep
    /\ checked' = FALSE /\ bound' = FALSE
    /\ UNCHANGED <<answer, emitted, done, cancelled, fl, jpk, gateDenied>>

\* After a Yield the host passes the page it still holds again.
Repass ==
    /\ Live /\ ~inCall /\ stage = "Yield"
    /\ page # 0 /\ hostPage = page
    /\ stage' = "Run" /\ inCall' = TRUE /\ ansCall' = FALSE /\ deref' = 0
    /\ budgetLeft' = Budget /\ full' = FALSE
    /\ bound' = FALSE
    /\ UNCHANGED <<page, hostPage, nextRow, held, lent, answer, emitted, done, cancelled, fl, kind,
                   checked, jpk, am>>

\* The host answers a keyed lookup, host step, or access mask request: no page goes with this call,
\* and the waiting owned rows come out of the stage. For NeedAccessMask, any arbitrary subset of
\* the chunk's rows may be denied by the bitmask (not only a prefix).
Answer ==
    /\ Live /\ ~inCall /\ stage \in {"NeedKeys", "Host", "NeedAccessMask"}
    /\ stage' = "Run" /\ inCall' = TRUE /\ ansCall' = TRUE /\ deref' = 0
    /\ held' = answer /\ answer' = <<>>
    /\ budgetLeft' = Budget /\ full' = FALSE
    /\ bound' = FALSE
    /\ IF stage = "NeedAccessMask"
       THEN \E deny \in SUBSET {r \in answer[3]..(answer[2] - 1) : r \notin Denied} :
              gateDenied' = gateDenied \cup deny
       ELSE gateDenied' = gateDenied
    /\ UNCHANGED <<page, hostPage, nextRow, lent, emitted, done, cancelled, fl, kind, checked, jpk,
                   pageMask>>

\* The host drops the run between calls.
Cancel ==
    /\ Live /\ ~inCall
    /\ cancelled' = TRUE
    /\ UNCHANGED <<page, hostPage, nextRow, held, stage, inCall, lent, answer, ansCall, deref,
                   emitted, budgetLeft, full, done, kind, checked, bound, fl, jpk, am>>

\* The host passes a different page while the current one is unfinished: the driver refuses
\* the call with a protocol error and the run ends without emitting anything.
PassOther ==
    /\ Live /\ ~inCall /\ stage = "Yield" /\ page # 0 /\ RowsLeft
    /\ cancelled' = TRUE
    /\ UNCHANGED <<page, hostPage, nextRow, held, stage, inCall, lent, answer, ansCall, deref,
                   emitted, budgetLeft, full, done, kind, checked, bound, fl, jpk, am>>

(* Driver actions, all inside a call. *)

\* The first call over a batch checks its buffers once, before any chunk is bound.
Check ==
    /\ Live /\ inCall /\ stage = "Run" /\ ~ansCall
    /\ kind = "Batch" /\ ~checked /\ page # 0
    /\ checked' = TRUE
    /\ UNCHANGED <<page, hostPage, nextRow, held, stage, inCall, lent, answer, ansCall, deref,
                   emitted, budgetLeft, full, done, cancelled, fl, kind, bound, jpk, am>>

\* A call that finds a chunk held from an earlier call binds its columns again from the batch the
\* host passed again (verified to be the same one).
Rebind ==
    /\ Live /\ inCall /\ stage = "Run" /\ ~ansCall
    /\ kind = "Batch" /\ checked /\ held # <<>> /\ lent # 0 /\ ~bound
    /\ bound' = TRUE /\ deref' = page
    /\ UNCHANGED <<page, hostPage, nextRow, held, stage, inCall, lent, answer, ansCall,
                   emitted, budgetLeft, full, done, cancelled, fl, kind, checked, jpk, am>>

\* Admit the next chunk of the page into its slot. A call that carries no page cannot.
Admit ==
    /\ Live /\ inCall /\ stage = "Run" /\ ~ansCall
    /\ kind \in {"Page", "MaskedPage"} \/ checked \/ Bug = "SkipCheck"
    /\ held = <<>> /\ budgetLeft > 0 /\ ~full
    /\ nextRow < PageEnd(page)
    /\ LET n == Min(Cap, PageEnd(page) - nextRow)
       IN /\ held' = <<nextRow, nextRow + n, nextRow>>
          /\ nextRow' = nextRow + n
          /\ budgetLeft' = budgetLeft - Min(n, budgetLeft)
    /\ lent' = page /\ deref' = page /\ bound' = TRUE
    /\ UNCHANGED <<page, hostPage, stage, inCall, answer, ansCall, emitted, full, done,
                   cancelled, fl, kind, checked, jpk, am>>

\* After every input page is admitted, finish_joins emits unmatched build rows or spilled-pass
\* batches (`(Rows + 1)..TotalRows`). The pre-join pack is handed on before the first batch, and
\* any long view in the pack is handed on before each call (so a spilled reader can safely close
\* its previous page). With Bug = "EarlyJoinRelease", the final non-empty batch releases the
\* reader pages in the same step instead of keeping them live until the following call.
JoinEndAdmit ==
    /\ Live /\ inCall /\ stage = "Run"
    /\ page = NPages /\ nextRow = PageEnd(page)
    /\ held = <<>> /\ answer = <<>> /\ budgetLeft > 0 /\ ~full
    /\ joinLive /\ joinNext <= TotalRows
    /\ (joinNext > Rows + 1 \/ packed = <<>>)
    /\ ~packJoinView
    /\ LET n == Min(Cap, TotalRows + 1 - joinNext)
       IN /\ held' = <<joinNext, joinNext + n, joinNext>>
          /\ joinNext' = joinNext + n
          /\ budgetLeft' = budgetLeft - Min(n, budgetLeft)
          /\ joinLive' = IF Bug = "EarlyJoinRelease" /\ joinNext + n = TotalRows + 1
                         THEN FALSE ELSE joinLive
    /\ heldJoinView' = TRUE
    /\ lent' = 0 /\ deref' = 0
    /\ UNCHANGED <<page, hostPage, nextRow, packed, packPage, packJoinView, stage, inCall, answer,
                   ansCall, emitted, full, done, cancelled, fl, kind, checked, bound, tier, am>>

\* Emit (or skip, if denied) the held chunk's next row.
EmitRow ==
    /\ Live /\ inCall /\ stage = "Run"
    /\ held # <<>> /\ ~full /\ packed = <<>>
    /\ lent = 0 \/ kind \in {"Page", "MaskedPage"} \/ bound \/ Bug = "NoRebind"
    /\ emitted' = IF held[3] \in ActiveDenied THEN emitted ELSE Append(emitted, held[3])
    /\ held' = IF held[3] + 1 = held[2] THEN <<>> ELSE <<held[1], held[2], held[3] + 1>>
    /\ lent' = IF held[3] + 1 = held[2] THEN 0 ELSE lent
    /\ heldJoinView' = IF held[3] + 1 = held[2] THEN FALSE ELSE heldJoinView
    /\ deref' = lent
    /\ UNCHANGED <<page, hostPage, nextRow, joinNext, joinLive, packed, packPage, packJoinView,
                   stage, inCall, answer, ansCall, budgetLeft, full, done, cancelled, fl, kind,
                   checked, bound, tier, am>>

\* The sink takes an allowed row and answers Full: the call must stop after it.
SinkFull ==
    /\ Live /\ inCall /\ stage = "Run"
    /\ held # <<>> /\ ~full /\ packed = <<>>
    /\ lent = 0 \/ kind \in {"Page", "MaskedPage"} \/ bound \/ Bug = "NoRebind"
    /\ held[3] \notin ActiveDenied
    /\ emitted' = Append(emitted, held[3])
    /\ held' = IF held[3] + 1 = held[2] THEN <<>> ELSE <<held[1], held[2], held[3] + 1>>
    /\ full' = TRUE
    /\ lent' = IF held[3] + 1 = held[2] THEN 0 ELSE lent
    /\ heldJoinView' = IF held[3] + 1 = held[2] THEN FALSE ELSE heldJoinView
    /\ deref' = lent
    /\ UNCHANGED <<page, hostPage, nextRow, joinNext, joinLive, packed, packPage, packJoinView,
                   stage, inCall, answer, ansCall, budgetLeft, done, cancelled, fl, kind, checked,
                   bound, tier, am>>

\* The driver moves the whole held chunk into the pack. A chunk with a long view pins the host
\* page (for input chunks) or marks `packJoinView` (for join-end chunks).
Pack ==
    /\ Live /\ inCall /\ stage = "Run"
    /\ held # <<>> /\ ~full /\ held[3] = held[1]
    /\ lent = 0 \/ kind \in {"Page", "MaskedPage"} \/ bound \/ Bug = "NoRebind"
    /\ (packed = <<>> \/ (packed # <<>> /\ packed[2] = held[1]))
    /\ PackCnt + (held[2] - held[1]) <= PackCap \/ Bug = "PackOverflow"
    /\ IF heldJoinView
       THEN \E long \in BOOLEAN :
              /\ packJoinView' = (packJoinView \/ long)
              /\ packPage' = packPage
       ELSE \E long \in BOOLEAN :
              /\ packPage' = IF long THEN page ELSE packPage
              /\ (~long \/ packPage = 0 \/ packPage = page)
              /\ packJoinView' = packJoinView
    /\ packed' = IF packed = <<>> THEN <<held[1], held[2]>> ELSE <<packed[1], held[2]>>
    /\ held' = <<>> /\ lent' = 0 /\ heldJoinView' = FALSE /\ deref' = lent
    /\ UNCHANGED <<page, hostPage, nextRow, joinNext, joinLive, stage, inCall, answer, ansCall,
                   emitted, budgetLeft, full, done, cancelled, fl, kind, checked, bound, tier, am>>

\* The pack goes to its operator in row order (skipping denied rows) and empties without yielding.
HandOn ==
    /\ Live /\ inCall /\ stage = "Run" /\ packed # <<>>
    /\ emitted' = emitted \o SelectSeq(
         [i \in 1..(packed[2] - packed[1]) |-> packed[1] + i - 1],
         LAMBDA r : r \notin ActiveDenied)
    /\ packed' = <<>> /\ packPage' = 0 /\ packJoinView' = FALSE
    /\ UNCHANGED <<page, hostPage, nextRow, joinNext, joinLive, heldJoinView, held, stage, inCall,
                   lent, answer, ansCall, deref, budgetLeft, full, done, cancelled, fl, kind, checked,
                   bound, tier, am>>

\* The chunk's remaining rows move to a stage that needs an answer. Under Contract P, lent pointers
\* are compacted/released before pausing; Bug = "AccessMaskKeepLent" retains `lent` across
\* NeedAccessMask, violating LentOnlyWhileHeld.
StageStep ==
    /\ Live /\ inCall /\ stage = "Run" /\ ~ansCall
    /\ held # <<>> /\ answer = <<>>
    /\ ((packPage = 0 /\ ~packJoinView) \/ Bug = "PackAcrossInput")
    /\ \E s \in {"NeedKeys", "Host", "NeedAccessMask"} :
         /\ stage' = s
         /\ lent' = IF Bug = "AccessMaskKeepLent" /\ s = "NeedAccessMask" THEN lent ELSE 0
    /\ inCall' = FALSE
    /\ answer' = held /\ held' = <<>>
    /\ heldJoinView' = FALSE /\ deref' = 0 /\ bound' = FALSE
    /\ UNCHANGED <<page, hostPage, nextRow, joinNext, joinLive, packed, packPage, packJoinView,
                   ansCall, emitted, budgetLeft, full, done, cancelled, fl, kind, checked, tier, am>>

\* Leave the call with Yield or NeedPage. A chunk still held keeps its slot and its position.
Return ==
    /\ Live /\ inCall /\ stage = "Run"
    /\ ((packPage = 0 /\ ~packJoinView) \/ Bug = "PackAcrossInput")
    /\ \/ /\ (full \/ (budgetLeft = 0 /\ held = <<>>) \/ (ansCall /\ held = <<>>))
          /\ stage' = "Yield"
       \/ /\ (~RowsLeft \/ Bug = "KeepLent") /\ page < NPages
          /\ stage' = "NeedPage"
    /\ held' = IF Bug = "DropRest" THEN <<>>
               ELSE IF Bug = "RepeatRest" /\ held # <<>> THEN <<held[1], held[2], held[1]>>
               ELSE held
    /\ lent' = IF held' = <<>> THEN 0 ELSE lent
    /\ heldJoinView' = IF held' = <<>> THEN FALSE ELSE heldJoinView
    /\ inCall' = FALSE /\ deref' = 0 /\ bound' = FALSE
    /\ UNCHANGED <<page, hostPage, nextRow, joinNext, joinLive, packed, packPage, packJoinView,
                   answer, ansCall, emitted, budgetLeft, full, done, cancelled, fl, kind, checked,
                   tier, am>>

\* EndPhase::Done releases the join table / reader pages once every join-end batch has been
\* consumed. Normally the pack is flushed first; with Bug = "DropJoinEndPack", the flush is
\* omitted and the table is released while join-end rows remain buffered in `packed`.
ReleaseJoin ==
    /\ Live /\ inCall /\ stage = "Run"
    /\ joinLive
    /\ page = NPages /\ nextRow = PageEnd(page) /\ held = <<>> /\ answer = <<>>
    /\ joinNext = TotalRows + 1
    /\ (packed = <<>> \/ Bug = "DropJoinEndPack")
    /\ joinLive' = FALSE
    /\ UNCHANGED <<page, hostPage, nextRow, joinNext, heldJoinView, packed, packPage, packJoinView,
                   held, stage, inCall, lent, answer, ansCall, deref, emitted, budgetLeft, full,
                   done, cancelled, fl, kind, checked, bound, tier, am>>

\* The last page and every join-end batch are fully admitted and emitted: the driver is done.
\* With Bug = "DropJoinEndPack", `packed` was never flushed after finish_joins, so `done` becomes
\* TRUE with unflushed rows still in `packed` (violating DoneImpliesPackEmpty and DoneImpliesComplete).
Finish ==
    /\ Live /\ inCall /\ stage = "Run"
    /\ page = NPages /\ held = <<>> /\ answer = <<>> /\ nextRow = PageEnd(page)
    /\ joinNext = TotalRows + 1 /\ ~joinLive
    /\ (packed = <<>> \/ Bug = "DropJoinEndPack")
    /\ ((packPage = 0 /\ ~packJoinView) \/ Bug = "PackAcrossInput")
    /\ done' = TRUE
    /\ inCall' = FALSE /\ deref' = 0 /\ bound' = FALSE
    /\ UNCHANGED <<page, hostPage, nextRow, joinNext, joinLive, heldJoinView, packed, packPage,
                   packJoinView, held, stage, lent, answer, ansCall, emitted, budgetLeft, full,
                   cancelled, fl, kind, checked, tier, am>>

\* A call returns an error: a stage fails on a row, or a lookup answer is refused. The run is over.
\* The driver drops the chunk in its slot, the rows waiting for an answer and the pack in the same
\* step (the pack holds no view into an input that is still live), and every later call returns
\* the same error: nothing more is admitted or emitted. `failPack` records the pack's rows.
Fail ==
    /\ Live /\ inCall /\ stage = "Run"
    /\ failed' = TRUE /\ failPack' = PackCnt
    /\ inCall' = FALSE
    /\ held' = <<>> /\ answer' = <<>> /\ lent' = 0 /\ heldJoinView' = FALSE
    /\ packed' = <<>> /\ packPage' = 0 /\ packJoinView' = FALSE
    /\ deref' = 0 /\ bound' = FALSE
    /\ UNCHANGED <<page, hostPage, nextRow, joinNext, joinLive, stage, ansCall, emitted, budgetLeft,
                   full, done, cancelled, kind, checked, tier, am>>

\* Injected bug: a call after the error is accepted and the run goes on from where it was, with
\* the pack dropped by the error, so rows are lost and the run still finishes Done.
BugRetryAfterError ==
    /\ Bug = "RetryAfterError"
    /\ failed /\ ~inCall /\ page # 0
    /\ failed' = FALSE /\ stage' = "Yield"
    /\ UNCHANGED <<page, hostPage, nextRow, held, inCall, lent, answer, ansCall, deref, emitted,
                   budgetLeft, full, done, cancelled, kind, checked, bound, failPack, jpk, am>>

\* The run reads the kernel slot at the start of every call and loads the code it finds or goes
\* back to the interpreter: a switch happens only between calls, at any step boundary, a chunk held
\* from an earlier call included. It changes nothing but the code the next stage calls run.
SwitchTier ==
    /\ Live /\ ~inCall
    /\ tier' = IF tier = "Interp" THEN "Native" ELSE "Interp"
    /\ UNCHANGED <<page, hostPage, nextRow, joinNext, joinLive, heldJoinView, packed, packPage,
                   packJoinView, held, stage, inCall, lent, answer, ansCall, deref, emitted,
                   budgetLeft, full, done, cancelled, fl, kind, checked, bound, am>>

\* Injected bug: the native tier does not continue from the held chunk's position but starts the
\* chunk again from its first row, so rows come out twice.
BugNativeRestart ==
    /\ Bug = "NativeRestart"
    /\ Live /\ inCall /\ stage = "Run" /\ tier = "Native"
    /\ held # <<>> /\ held[3] > held[1]
    /\ held' = <<held[1], held[2], held[1]>>
    /\ UNCHANGED <<page, hostPage, nextRow, stage, inCall, lent, answer, ansCall, deref,
                   emitted, budgetLeft, full, done, cancelled, fl, kind, checked, bound, jpk, am>>

\* Terminal self-loop once the run is over.
Terminal ==
    /\ done \/ cancelled \/ failed
    /\ UNCHANGED vars

\* Injected bug: a row is emitted after Done.
BugEmitAfterDone ==
    /\ Bug = "EmitAfterDone"
    /\ done
    /\ emitted' = Append(emitted, 1)
    /\ UNCHANGED <<page, hostPage, nextRow, held, stage, inCall, lent, answer, ansCall, deref,
                   budgetLeft, full, done, cancelled, fl, kind, checked, bound, jpk, am>>

Next ==
    \/ Deliver \/ Repass \/ Answer \/ Cancel \/ PassOther
    \/ Check \/ Rebind \/ Admit \/ JoinEndAdmit \/ EmitRow \/ SinkFull \/ StageStep \/ Return
    \/ ReleaseJoin \/ Finish \/ Pack \/ HandOn
    \/ Fail \/ SwitchTier \/ BugNativeRestart \/ BugRetryAfterError
    \/ Terminal
    \/ BugEmitAfterDone

\* A host that keeps feeding the driver and does not cancel: the run ends.
FairSpec ==
    /\ Init
    /\ [][Next]_vars
    /\ WF_vars(Deliver) /\ WF_vars(Repass) /\ WF_vars(Answer)
    /\ WF_vars(Check) /\ WF_vars(Rebind) /\ WF_vars(Admit) /\ WF_vars(JoinEndAdmit)
    /\ WF_vars(EmitRow) /\ WF_vars(Return) /\ WF_vars(ReleaseJoin) /\ WF_vars(Finish)
    /\ WF_vars(HandOn)

FedRunTerminates == <>(done \/ cancelled \/ failed)

=============================================================================
