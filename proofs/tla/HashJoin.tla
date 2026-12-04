------------------------------ MODULE HashJoin ------------------------------
(***************************************************************************)
(* The join table of the build and probe engine, with and without spill   *)
(* (spec 4, steps 10 and 11). One table builds from BuildKeys (0 is a NULL *)
(* key), seals its directory, probes ProbeKeys one candidate pair at a     *)
(* time under a work                                                       *)
(* budget, drains the build rows no pair passed (Right and Full), and      *)
(* releases. Init picks one of the six kinds and whether the ON filter     *)
(* fails on the first of a key's candidates, so one config covers every    *)
(* kind. The output is checked against the reference: probe rows in order, *)
(* each row's candidates in build order, then the unmatched build rows.    *)
(* A pair is <<probe row, build row>>, 0 standing for the null side.       *)
(* Bug seeds one defect:                                                   *)
(*   TwoHashes        the probe looks the directory up by another function *)
(*   ProbeBeforeSeal  the probe starts while the directory is being built  *)
(*   DropNullRight    a NULL-key build row of a Right or Full is not kept  *)
(*   SemiStopsEarly   Semi leaves a key's rows after one failed ON check   *)
(*   PartitionOrder   the final emit goes partition by partition, not by   *)
(*                    probe arrival                                        *)
(*   Regather         the final emit gathers each kept pair from its build *)
(*                    page again instead of reading its run                *)
(* The held output chunk pins one charged page; the no-spill store never   *)
(* releases a page while the table lives, so the page fence is modelled by *)
(* ChargedCoversHeld only.                                                 *)
(*                                                                         *)
(* Spill. Once R0Rows build rows are kept, the first spill writes them as  *)
(* they are (r0) and every later kept row goes to the partition of its key *)
(* (parts, key mod Parts; a NULL key to partition 0). The probe rows are   *)
(* kept by partition (probeParts; index Parts is the stream of NULL keys,  *)
(* kept only by Left, Full and Anti). The build side is cut into segments  *)
(* of SegRows rows, R0 first, then each partition (Plan). A pass joins one *)
(* segment with the probe partitions that can match it (all for R0, its    *)
(* own for a partition) and appends a run of passing pairs to that probe   *)
(* partition's runs (kept), ORing matched build rows into bits and probe   *)
(* rows with a pair into hits. Runs are merged two at a time in rank order *)
(* (Merge2) until one is left per partition; the final emit then takes     *)
(* each probe row in arrival order, its pairs from the run and then the    *)
(* decision its hits give. cursor is the position of the passes. charged   *)
(* counts the pages each phase holds.                                      *)
(***************************************************************************)
EXTENDS Naturals, Sequences

CONSTANTS BuildKeys, ProbeKeys, Kinds, OnFails, GrantPages, RowsPerPage, Budget, Bug,
          R0Rows, Parts, SegRows

ASSUME Bug \in {"none", "TwoHashes", "ProbeBeforeSeal", "DropNullRight", "SemiStopsEarly",
                "PartitionOrder", "Regather"}
ASSUME R0Rows >= 1 /\ Parts >= 1 /\ SegRows >= 1

NB == Len(BuildKeys)
NP == Len(ProbeKeys)
HashDom == 0..5
ASSUME \A i \in 1..NB : BuildKeys[i] \in 0..4
ASSUME \A i \in 1..NP : ProbeKeys[i] \in 0..4
Pages(n) == (n + RowsPerPage - 1) \div RowsPerPage
ASSUME Pages(NB) <= GrantPages

(* The values the config binds the constants to. *)
BuildKeysDef == <<1, 1, 0, 2>>
BuildKeysSpillDef == <<1, 2, 1, 3, 0>>
ProbeKeysDef == <<1, 0, 3, 2>>
KindsDef == {"Inner", "Left", "Semi", "Anti", "Right", "Full"}
OnFailsDef == {TRUE, FALSE}

VARIABLES kind, fails, phase, bn, store, dir, sealed, pi, ci, ma, bits, out, dn,
          work, held, sunk, charged, copies,
          spilled, r0, parts, probeParts, kept, hits, cursor
vars == <<kind, fails, phase, bn, store, dir, sealed, pi, ci, ma, bits, out, dn,
          work, held, sunk, charged, copies,
          spilled, r0, parts, probeParts, kept, hits, cursor>>
spillVars == <<spilled, r0, parts, probeParts, kept, hits, cursor>>

Range(s) == {s[x] : x \in 1..Len(s)}

(* The ON filter: when it fails, it fails on the odd build rows. *)
OnOk(b) == ~fails \/ b % 2 = 0
Match(i, b) == ProbeKeys[i] # 0 /\ BuildKeys[b] = ProbeKeys[i] /\ OnOk(b)

(* The reference. *)
RECURSIVE RefCands(_, _)
RefCands(i, b) ==
    IF b > NB THEN <<>>
    ELSE (IF Match(i, b) THEN <<b>> ELSE <<>>) \o RefCands(i, b + 1)

RowOf(i) ==
    LET c == RefCands(i, 1)
        pairs == [j \in 1..Len(c) |-> <<i, c[j]>>]
    IN IF kind \in {"Inner", "Right"} THEN pairs
       ELSE IF kind \in {"Left", "Full"} THEN (IF c = <<>> THEN <<<<i, 0>>>> ELSE pairs)
       ELSE IF kind = "Semi" THEN (IF c # <<>> THEN <<<<i, 0>>>> ELSE <<>>)
       ELSE (IF c = <<>> THEN <<<<i, 0>>>> ELSE <<>>)

RECURSIVE RefRows(_)
RefRows(i) == IF i > NP THEN <<>> ELSE RowOf(i) \o RefRows(i + 1)

RECURSIVE RefUnmatched(_)
RefUnmatched(b) ==
    IF b > NB THEN <<>>
    ELSE (IF \E i \in 1..NP : Match(i, b) THEN <<>> ELSE <<<<0, b>>>>) \o RefUnmatched(b + 1)

Ref == RefRows(1) \o (IF kind \in {"Right", "Full"} THEN RefUnmatched(1) ELSE <<>>)

(* The implementation. The probe finds a key's rows by the directory, then checks key equality. *)
ProbeHash(k) == IF Bug = "TwoHashes" THEN k + 1 ELSE k

RECURSIVE Filt(_, _, _)
Filt(i, s, j) ==
    IF j > Len(s) THEN <<>>
    ELSE (IF ProbeKeys[i] # 0 /\ BuildKeys[s[j]] = ProbeKeys[i] THEN <<s[j]>> ELSE <<>>)
         \o Filt(i, s, j + 1)

Cand(i) == Filt(i, dir[ProbeHash(ProbeKeys[i])], 1)
KeepsNull == kind \in {"Right", "Full"} /\ Bug # "DropNullRight"
Probing == phase = "Probe" \/ (Bug = "ProbeBeforeSeal" /\ phase = "Seal")

(* Spill: the kept build rows, the partitions, the plan of segments, the passes and the merges. *)
IsKept(b) == BuildKeys[b] # 0 \/ KeepsNull
PartOf(k) == k % Parts
KeptSet == Range(store) \cup Range(r0) \cup UNION {Range(parts[p]) : p \in 0..(Parts - 1)}

RECURSIVE Split(_)
Split(s) ==
    IF s = <<>> THEN <<>>
    ELSE LET n == IF Len(s) < SegRows THEN Len(s) ELSE SegRows
         IN <<SubSeq(s, 1, n)>> \o Split(SubSeq(s, n + 1, Len(s)))

Tag(src, ss) == [j \in 1..Len(ss) |-> [src |-> src, rows |-> ss[j]]]

RECURSIVE PartPlan(_)
PartPlan(p) == IF p > Parts THEN <<>> ELSE Tag(p, Split(parts[p - 1])) \o PartPlan(p + 1)

(* R0 first, then each partition, as the segments of the passes. *)
Plan == Tag(0, Split(r0)) \o PartPlan(1)

(* The probe partitions a segment of a source is joined with. *)
Targets(src) == IF src = 0 THEN [j \in 1..Parts |-> j - 1] ELSE <<src - 1>>

PMatch(i, b) == ProbeKeys[i] # 0 /\ ProbeHash(ProbeKeys[i]) = BuildKeys[b] /\ OnOk(b)

RECURSIVE RowPairs(_, _)
RowPairs(i, rows) ==
    IF rows = <<>> THEN <<>>
    ELSE (IF PMatch(i, rows[1]) THEN <<<<i, rows[1]>>>> ELSE <<>>) \o RowPairs(i, Tail(rows))

(* The passing pairs of the probe rows ps with the segment rows, probe rows in order. *)
RECURSIVE PairsOf(_, _)
PairsOf(ps, rows) == IF ps = <<>> THEN <<>> ELSE RowPairs(ps[1], rows) \o PairsOf(Tail(ps), rows)

(* Two runs into one ordered by probe arrival; on a tie the run of the lower rank first. *)
RECURSIVE Merge2(_, _)
Merge2(a, b) ==
    IF a = <<>> THEN b
    ELSE IF b = <<>> THEN a
    ELSE IF a[1][1] <= b[1][1] THEN <<a[1]>> \o Merge2(Tail(a), b)
    ELSE <<b[1]>> \o Merge2(a, Tail(b))

RECURSIVE RunRecs(_, _)
RunRecs(run, i) ==
    IF run = <<>> THEN <<>>
    ELSE (IF run[1][1] = i THEN <<run[1]>> ELSE <<>>) \o RunRecs(Tail(run), i)

RunKinds == {"Inner", "Left", "Right", "Full"}
Decides == {"Left", "Full", "Semi", "Anti"}

(* The row a probe row gets from the matched bits: padded, or kept or dropped by the kind. *)
Decision(i) ==
    IF kind \in {"Left", "Full", "Anti"} /\ i \notin hits THEN <<<<i, 0>>>>
    ELSE IF kind = "Semi" /\ i \in hits THEN <<<<i, 0>>>>
    ELSE <<>>

RECURSIVE ByPart(_)
ByPart(p) == IF p > Parts THEN <<>> ELSE probeParts[p] \o ByPart(p + 1)

(* The order the final emit takes probe rows in: arrival, unless the bug goes by partition. *)
EmitOrder == IF Bug = "PartitionOrder" THEN ByPart(0) ELSE [j \in 1..NP |-> j]

PartIdx(i) == IF ProbeKeys[i] = 0 THEN Parts ELSE PartOf(ProbeKeys[i])

Init ==
    /\ kind \in Kinds
    /\ fails \in OnFails
    /\ phase = "Build"
    /\ bn = 1
    /\ store = <<>>
    /\ dir = [h \in HashDom |-> <<>>]
    /\ sealed = 0
    /\ pi = 1
    /\ ci = 1
    /\ ma = FALSE
    /\ bits = {}
    /\ out = <<>>
    /\ dn = 1
    /\ work = 0
    /\ held = FALSE
    /\ sunk = 0
    /\ charged = 0
    /\ copies = 0
    /\ spilled = FALSE
    /\ r0 = <<>>
    /\ parts = [p \in 0..(Parts - 1) |-> <<>>]
    /\ probeParts = [p \in 0..Parts |-> <<>>]
    /\ kept = [p \in 0..(Parts - 1) |-> <<>>]
    /\ hits = {}
    /\ cursor = [k |-> 1, j |-> 1]

(* A kept row goes to the store until R0Rows are kept; the next one spills R0 as it is, and from
   then on every kept row goes to its partition. *)
AppendBuild ==
    /\ phase = "Build"
    /\ bn <= NB
    /\ bn' = bn + 1
    /\ IF ~IsKept(bn)
       THEN UNCHANGED <<store, charged, spilled, r0, parts>>
       ELSE IF ~spilled /\ Len(store) < R0Rows
            THEN /\ store' = Append(store, bn)
                 /\ charged' = Pages(Len(store) + 1)
                 /\ UNCHANGED <<spilled, r0, parts>>
            ELSE /\ spilled' = TRUE
                 /\ r0' = IF spilled THEN r0 ELSE store
                 /\ store' = <<>>
                 /\ parts' = [parts EXCEPT ![PartOf(BuildKeys[bn])] = Append(@, bn)]
                 /\ charged' = Parts
    /\ UNCHANGED <<kind, fails, phase, dir, sealed, pi, ci, ma, bits, out, dn, work, held, sunk,
                   copies, probeParts, kept, hits, cursor>>

EndBuild ==
    /\ phase = "Build"
    /\ bn > NB
    /\ IF spilled
       THEN phase' = "Keep" /\ charged' = Parts + 1
       ELSE phase' = "Seal" /\ charged' = charged
    /\ UNCHANGED <<kind, fails, bn, store, dir, sealed, pi, ci, ma, bits, out, dn, work, held,
                   sunk, copies, spillVars>>

(* One stored row into the directory; a NULL key stays in the store only. *)
SealStep ==
    /\ phase = "Seal"
    /\ sealed < Len(store)
    /\ work < Budget
    /\ work' = work + 1
    /\ LET r == store[sealed + 1] k == BuildKeys[r]
       IN dir' = IF k = 0 THEN dir ELSE [dir EXCEPT ![k] = Append(@, r)]
    /\ sealed' = sealed + 1
    /\ UNCHANGED <<kind, fails, phase, bn, store, pi, ci, ma, bits, out, dn, held, sunk, charged,
                   copies, spillVars>>

EndSeal ==
    /\ phase = "Seal"
    /\ sealed = Len(store)
    /\ phase' = "Probe"
    /\ UNCHANGED <<kind, fails, bn, store, dir, sealed, pi, ci, ma, bits, out, dn, work, held,
                   sunk, charged, copies, spillVars>>

(* One candidate pair of the current probe row, spending one unit. *)
ProbeCand ==
    /\ Probing
    /\ ~held
    /\ work < Budget
    /\ pi <= NP
    /\ ci <= Len(Cand(pi))
    /\ work' = work + 1
    /\ LET b == Cand(pi)[ci] IN
       IF OnOk(b)
       THEN IF kind \in {"Inner", "Left", "Right", "Full"}
            THEN /\ out' = Append(out, <<pi, b>>)
                 /\ ma' = TRUE
                 /\ ci' = ci + 1
                 /\ pi' = pi
                 /\ bits' = IF kind \in {"Right", "Full"} THEN bits \cup {b} ELSE bits
            ELSE /\ out' = IF kind = "Semi" THEN Append(out, <<pi, 0>>) ELSE out
                 /\ pi' = pi + 1
                 /\ ci' = 1
                 /\ ma' = FALSE
                 /\ bits' = bits
       ELSE IF Bug = "SemiStopsEarly" /\ kind = "Semi"
            THEN /\ pi' = pi + 1
                 /\ ci' = 1
                 /\ ma' = FALSE
                 /\ UNCHANGED <<out, bits>>
            ELSE /\ ci' = ci + 1
                 /\ UNCHANGED <<pi, ma, out, bits>>
    /\ UNCHANGED <<kind, fails, phase, bn, store, dir, sealed, dn, held, sunk, charged, copies,
                   spillVars>>

(* A probe row with no candidates left: pad it, or decide it, then go to the next. *)
ProbeRowEnd ==
    /\ Probing
    /\ ~held
    /\ work < Budget
    /\ pi <= NP
    /\ ci > Len(Cand(pi))
    /\ work' = work + 1
    /\ out' = IF kind \in {"Left", "Full", "Anti"} /\ ~ma THEN Append(out, <<pi, 0>>) ELSE out
    /\ pi' = pi + 1
    /\ ci' = 1
    /\ ma' = FALSE
    /\ UNCHANGED <<kind, fails, phase, bn, store, dir, sealed, bits, dn, held, sunk, charged,
                   copies, spillVars>>

ProbeEnd ==
    /\ Probing
    /\ ~held
    /\ pi > NP
    /\ IF kind \in {"Right", "Full"}
       THEN phase' = "Drain" /\ charged' = charged
       ELSE phase' = "Done" /\ charged' = 0
    /\ UNCHANGED <<kind, fails, bn, store, dir, sealed, pi, ci, ma, bits, out, dn, work, held, sunk,
                   copies, spillVars>>

(* A spilled join keeps each probe row by partition; a NULL key goes to the null stream, or is
   dropped by a kind that emits nothing for it. *)
KeepStep ==
    /\ phase = "Keep"
    /\ ~held
    /\ work < Budget
    /\ pi <= NP
    /\ work' = work + 1
    /\ probeParts' =
         IF ProbeKeys[pi] = 0 /\ kind \notin {"Left", "Full", "Anti"} THEN probeParts
         ELSE [probeParts EXCEPT ![PartIdx(pi)] = Append(@, pi)]
    /\ pi' = pi + 1
    /\ UNCHANGED <<kind, fails, phase, bn, store, dir, sealed, ci, ma, bits, out, dn, held, sunk,
                   charged, copies, spilled, r0, parts, kept, hits, cursor>>

KeepEnd ==
    /\ phase = "Keep"
    /\ pi > NP
    /\ phase' = "Pass"
    /\ cursor' = [k |-> 1, j |-> 1]
    /\ charged' = Pages(SegRows) + 2
    /\ UNCHANGED <<kind, fails, bn, store, dir, sealed, pi, ci, ma, bits, out, dn, work, held, sunk,
                   copies, spilled, r0, parts, probeParts, kept, hits>>

(* One pass: a segment with one probe partition. It appends a run of the passing pairs and sets
   the matched bits of the build rows and the hits of the probe rows that had a pair. *)
PassStep ==
    /\ phase = "Pass"
    /\ ~held
    /\ work < Budget
    /\ cursor.k <= Len(Plan)
    /\ work' = work + 1
    /\ LET seg == Plan[cursor.k]
           pp == Targets(seg.src)[cursor.j]
           pairs == PairsOf(probeParts[pp], seg.rows)
       IN /\ kept' = IF kind \in RunKinds THEN [kept EXCEPT ![pp] = Append(@, pairs)] ELSE kept
          /\ bits' = IF kind \in {"Right", "Full"}
                     THEN bits \cup {pairs[x][2] : x \in 1..Len(pairs)} ELSE bits
          /\ hits' = IF kind \in Decides THEN hits \cup {pairs[x][1] : x \in 1..Len(pairs)} ELSE hits
          /\ cursor' = IF cursor.j < Len(Targets(seg.src))
                       THEN [cursor EXCEPT !.j = @ + 1]
                       ELSE [k |-> cursor.k + 1, j |-> 1]
    /\ UNCHANGED <<kind, fails, phase, bn, store, dir, sealed, pi, ci, ma, out, dn, held, sunk,
                   charged, copies, spilled, r0, parts, probeParts>>

PassEnd ==
    /\ phase = "Pass"
    /\ cursor.k > Len(Plan)
    /\ phase' = "Compact"
    /\ charged' = 3
    /\ UNCHANGED <<kind, fails, bn, store, dir, sealed, pi, ci, ma, bits, out, dn, work, held, sunk,
                   copies, spillVars>>

(* The first two runs of a partition into one, in rank order. *)
CompactStep ==
    /\ phase = "Compact"
    /\ ~held
    /\ work < Budget
    /\ \E pp \in 0..(Parts - 1) :
         /\ Len(kept[pp]) > 1
         /\ kept' = [kept EXCEPT ![pp] = <<Merge2(@[1], @[2])>> \o SubSeq(@, 3, Len(@))]
    /\ work' = work + 1
    /\ UNCHANGED <<kind, fails, phase, bn, store, dir, sealed, pi, ci, ma, bits, out, dn, held, sunk,
                   charged, copies, spilled, r0, parts, probeParts, hits, cursor>>

CompactEnd ==
    /\ phase = "Compact"
    /\ \A pp \in 0..(Parts - 1) : Len(kept[pp]) <= 1
    /\ phase' = "Emit"
    /\ pi' = 1
    /\ charged' = 2 * Parts + 1
    /\ UNCHANGED <<kind, fails, bn, store, dir, sealed, ci, ma, bits, out, dn, work, held, sunk,
                   copies, spillVars>>

(* One probe row of the final emit: its pairs from its partition's run, then its decision. *)
EmitStep ==
    /\ phase = "Emit"
    /\ ~held
    /\ work < Budget
    /\ pi <= Len(EmitOrder)
    /\ work' = work + 1
    /\ LET i == EmitOrder[pi]
           pp == PartIdx(i)
           recs == IF kind \in RunKinds /\ pp < Parts /\ Len(kept[pp]) = 1
                   THEN RunRecs(kept[pp][1], i) ELSE <<>>
       IN /\ out' = out \o recs \o Decision(i)
          /\ copies' = IF Bug = "Regather" THEN copies + Len(recs) ELSE copies
    /\ pi' = pi + 1
    /\ UNCHANGED <<kind, fails, phase, bn, store, dir, sealed, ci, ma, bits, dn, held, sunk,
                   charged, spillVars>>

EmitEnd ==
    /\ phase = "Emit"
    /\ ~held
    /\ pi > Len(EmitOrder)
    /\ IF kind \in {"Right", "Full"}
       THEN phase' = "Drain" /\ charged' = charged
       ELSE phase' = "Done" /\ charged' = 0
    /\ UNCHANGED <<kind, fails, bn, store, dir, sealed, pi, ci, ma, bits, out, dn, work, held, sunk,
                   copies, spillVars>>

(* The build rows no pair passed, in arrival order, whichever store they were kept in. *)
DrainStep ==
    /\ phase = "Drain"
    /\ ~held
    /\ work < Budget
    /\ dn <= NB
    /\ work' = work + 1
    /\ out' = IF dn \in KeptSet /\ dn \notin bits THEN Append(out, <<0, dn>>) ELSE out
    /\ dn' = dn + 1
    /\ UNCHANGED <<kind, fails, phase, bn, store, dir, sealed, pi, ci, ma, bits, held, sunk, charged,
                   copies, spillVars>>

DrainEnd ==
    /\ phase = "Drain"
    /\ ~held
    /\ dn > NB
    /\ phase' = "Done"
    /\ charged' = 0
    /\ UNCHANGED <<kind, fails, bn, store, dir, sealed, pi, ci, ma, bits, out, dn, work, held, sunk,
                   copies, spillVars>>

(* The sink is full inside an output chunk: the chunk stays held, pinning a charged page. *)
SinkFull ==
    /\ phase \in {"Probe", "Drain", "Emit"}
    /\ ~held
    /\ charged > 0
    /\ Len(out) > sunk
    /\ held' = TRUE
    /\ sunk' = Len(out)
    /\ UNCHANGED <<kind, fails, phase, bn, store, dir, sealed, pi, ci, ma, bits, out, dn, work,
                   charged, copies, spillVars>>

(* The host takes the chunk and calls again; the held chunk goes on from where it stopped, no copy. *)
HostResume ==
    /\ held
    /\ held' = FALSE
    /\ work' = 0
    /\ UNCHANGED <<kind, fails, phase, bn, store, dir, sealed, pi, ci, ma, bits, out, dn, sunk,
                   charged, copies, spillVars>>

(* The budget is spent: the call returns and the host calls again with a fresh one. *)
Yield ==
    /\ phase \in {"Seal", "Probe", "Drain", "Keep", "Pass", "Compact", "Emit"}
    /\ ~held
    /\ work >= Budget
    /\ work' = 0
    /\ UNCHANGED <<kind, fails, phase, bn, store, dir, sealed, pi, ci, ma, bits, out, dn, held, sunk,
                   charged, copies, spillVars>>

Finished == phase = "Done" /\ UNCHANGED vars

Next ==
    \/ AppendBuild \/ EndBuild \/ SealStep \/ EndSeal
    \/ ProbeCand \/ ProbeRowEnd \/ ProbeEnd
    \/ KeepStep \/ KeepEnd \/ PassStep \/ PassEnd \/ CompactStep \/ CompactEnd
    \/ EmitStep \/ EmitEnd
    \/ DrainStep \/ DrainEnd
    \/ SinkFull \/ HostResume \/ Yield
    \/ Finished

Spec == Init /\ [][Next]_vars /\ WF_vars(Next)

(* Every prefix of the output is a prefix of the reference. *)
OutPrefixOfReference ==
    /\ Len(out) <= Len(Ref)
    /\ out = SubSeq(Ref, 1, Len(out))

(* The finished output is the reference. *)
DoneEqualsReference == phase = "Done" => out = Ref

(* No probe step before the directory is complete. *)
ProbeAfterSeal == ~spilled => ((pi > 1 \/ ci > 1) => sealed = Len(store))

ChargedCoversHeld == held => charged >= 1
HeldWithinGrant == charged <= GrantPages

(* A kept pair is gathered once, into its run; the final emit reads the run and never gathers the
   pair from its build page again. *)
CopiedOnce == copies <= 1

(* A finished table holds nothing. *)
ZeroLeakAtDone == phase = "Done" => (charged = 0 /\ ~held)

Completes == <>(phase = "Done")
=============================================================================
