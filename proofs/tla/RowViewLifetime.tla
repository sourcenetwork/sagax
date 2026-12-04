--------------------------- MODULE RowViewLifetime ---------------------------
(***************************************************************************)
(* The lifetime of the views a row decode builds into a lent page. A view *)
(* built from a row entry points into bytes the host lent: the host keeps *)
(* the page and passes it again on every call while the driver stays in   *)
(* it (a yield, a budget stop or a sink stop), and takes it back, free to *)
(* rewrite it, once the driver has asked for the next page. Contract P:    *)
(* no view of a returned page is read, so every holder that outlives the   *)
(* page copies what it keeps.                                              *)
(*                                                                         *)
(* Pages are numbered by epoch. The chunk the decode fills (scratch) holds *)
(* views of the page it was decoded from and is read only while it is      *)
(* live: a chunk is live from its decode until it is packed, deferred or   *)
(* kept, and the driver asks for the next page only with no live chunk.    *)
(* The other holders are the cross-chunk pack, the pending rows left by a  *)
(* step and the kept-row store of a blocking sink. Each takes the chunk by *)
(* copying it; a Bug makes one of them keep the views instead. Reads of    *)
(* the holders happen inside a call and must meet no returned epoch.       *)
(*                                                                         *)
(* The walk and the fallback need no model: they run inside one call with  *)
(* no interleaving. The hazard here is an interleaving across calls that   *)
(* no single-call test reaches.                                            *)
(***************************************************************************)
EXTENDS Naturals

CONSTANTS MaxEpoch, Bug

ASSUME MaxEpoch \in Nat /\ MaxEpoch > 0
ASSUME Bug \in {"None", "PackNoCopy", "PendNoCopy", "KeepNoCopy"}

VARIABLES
    epoch,       \* epoch of the page the host lent last, 0 before the first
    released,    \* epochs the host took back: their bytes may be rewritten
    ask,         \* "Next" when the driver asked for the next page, "Same" while it stays in the page
    inCall,      \* between a host call and the driver's return
    scratch,     \* epoch of the views in the scratch chunk, 0 before the first decode
    scratchLive, \* the scratch chunk holds rows not yet packed, deferred or kept
    packV,       \* epochs of views held by the cross-chunk pack
    pendV,       \* epochs of views held by pending rows
    keptV,       \* epochs of views held by the kept-row store
    staleRead    \* a read met a view of a returned epoch

vars == <<epoch, released, ask, inCall, scratch, scratchLive, packV, pendV, keptV, staleRead>>

Epochs == 1..MaxEpoch

TypeOK ==
    /\ epoch \in 0..MaxEpoch
    /\ released \subseteq Epochs
    /\ ask \in {"Next", "Same"}
    /\ inCall \in BOOLEAN
    /\ scratch \in 0..MaxEpoch
    /\ scratchLive \in BOOLEAN
    /\ packV \subseteq Epochs
    /\ pendV \subseteq Epochs
    /\ keptV \subseteq Epochs
    /\ staleRead \in BOOLEAN

\* No holder read holds a view of a returned epoch.
NoStaleView == ~staleRead

Init ==
    /\ epoch = 0
    /\ released = {}
    /\ ask = "Next"
    /\ inCall = FALSE
    /\ scratch = 0
    /\ scratchLive = FALSE
    /\ packV = {}
    /\ pendV = {}
    /\ keptV = {}
    /\ staleRead = FALSE

\* The host takes the page back once the driver asked for the next one.
Return ==
    /\ ~inCall
    /\ ask = "Next"
    /\ epoch > 0
    /\ epoch \notin released
    /\ released' = released \cup {epoch}
    /\ UNCHANGED <<epoch, ask, inCall, scratch, scratchLive, packV, pendV, keptV, staleRead>>

\* The host lends the next page, in a fresh epoch, after the previous one came back.
Lend ==
    /\ ~inCall
    /\ ask = "Next"
    /\ (epoch = 0 \/ epoch \in released)
    /\ epoch < MaxEpoch
    /\ epoch' = epoch + 1
    /\ ask' = "Same"
    /\ UNCHANGED <<released, inCall, scratch, scratchLive, packV, pendV, keptV, staleRead>>

\* A call on the page the host holds lent.
Resume ==
    /\ ~inCall
    /\ epoch > 0
    /\ epoch \notin released
    /\ inCall' = TRUE
    /\ UNCHANGED <<epoch, released, ask, scratch, scratchLive, packV, pendV, keptV, staleRead>>

\* A chunk is decoded: its views point into the page of this call.
Decode ==
    /\ inCall
    /\ ~scratchLive
    /\ scratch' = epoch
    /\ scratchLive' = TRUE
    /\ UNCHANGED <<epoch, released, ask, inCall, packV, pendV, keptV, staleRead>>

\* The live chunk moves into the cross-chunk pack, which copies what it keeps.
Pack ==
    /\ inCall
    /\ scratchLive
    /\ scratchLive' = FALSE
    /\ packV' = IF Bug = "PackNoCopy" THEN packV \cup {scratch} ELSE packV
    /\ UNCHANGED <<epoch, released, ask, inCall, scratch, pendV, keptV, staleRead>>

\* The live chunk becomes pending rows for a later call, which own what they hold.
Defer ==
    /\ inCall
    /\ scratchLive
    /\ scratchLive' = FALSE
    /\ pendV' = IF Bug = "PendNoCopy" THEN pendV \cup {scratch} ELSE pendV
    /\ UNCHANGED <<epoch, released, ask, inCall, scratch, packV, keptV, staleRead>>

\* The live chunk is kept by a blocking sink, which owns what it holds.
Keep ==
    /\ inCall
    /\ scratchLive
    /\ scratchLive' = FALSE
    /\ keptV' = IF Bug = "KeepNoCopy" THEN keptV \cup {scratch} ELSE keptV
    /\ UNCHANGED <<epoch, released, ask, inCall, scratch, packV, pendV, staleRead>>

\* The call reads its holders: the live chunk, the pack, the pending rows and the kept rows.
Read ==
    /\ inCall
    /\ staleRead' = (staleRead
                     \/ (scratchLive /\ scratch \in released)
                     \/ (packV \cap released) # {}
                     \/ (pendV \cap released) # {}
                     \/ (keptV \cap released) # {})
    /\ UNCHANGED <<epoch, released, ask, inCall, scratch, scratchLive, packV, pendV, keptV>>

\* The pack and the pending rows are emitted and emptied.
Drain ==
    /\ inCall
    /\ packV' = {}
    /\ pendV' = {}
    /\ UNCHANGED <<epoch, released, ask, inCall, scratch, scratchLive, keptV, staleRead>>

\* A yield or a stop inside the page: the same page is passed again.
StepSame ==
    /\ inCall
    /\ ask' = "Same"
    /\ inCall' = FALSE
    /\ UNCHANGED <<epoch, released, scratch, scratchLive, packV, pendV, keptV, staleRead>>

\* The page is exhausted and no chunk is live: the driver asks for the next page.
StepNext ==
    /\ inCall
    /\ ~scratchLive
    /\ ask' = "Next"
    /\ inCall' = FALSE
    /\ UNCHANGED <<epoch, released, scratch, scratchLive, packV, pendV, keptV, staleRead>>

\* The last page came back: nothing more happens.
Terminated ==
    /\ ~inCall
    /\ epoch = MaxEpoch
    /\ epoch \in released
    /\ UNCHANGED vars

Next ==
    \/ Return
    \/ Lend
    \/ Resume
    \/ Decode
    \/ Pack
    \/ Defer
    \/ Keep
    \/ Read
    \/ Drain
    \/ StepSame
    \/ StepNext
    \/ Terminated

Spec == Init /\ [][Next]_vars

=============================================================================
