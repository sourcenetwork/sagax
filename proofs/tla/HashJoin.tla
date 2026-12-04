------------------------------ MODULE HashJoin ------------------------------
(***************************************************************************)
(* The join table of the build and probe engine, without spill (spec 4,    *)
(* step 10). One table builds from BuildKeys (0 is a NULL key), seals its  *)
(* directory, probes ProbeKeys one candidate pair at a time under a work  *)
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
(* The held output chunk pins one charged page; the no-spill store never   *)
(* releases a page while the table lives, so the page fence is modelled by *)
(* ChargedCoversHeld only. Spill (spec 4, step 11) adds Regather and moves *)
(* CopiedOnce from constant to checked.                                    *)
(***************************************************************************)
EXTENDS Naturals, Sequences

CONSTANTS BuildKeys, ProbeKeys, Kinds, OnFails, GrantPages, RowsPerPage, Budget, Bug

ASSUME Bug \in {"none", "TwoHashes", "ProbeBeforeSeal", "DropNullRight", "SemiStopsEarly"}

NB == Len(BuildKeys)
NP == Len(ProbeKeys)
HashDom == 0..5
ASSUME \A i \in 1..NB : BuildKeys[i] \in 0..4
ASSUME \A i \in 1..NP : ProbeKeys[i] \in 0..4
Pages(n) == (n + RowsPerPage - 1) \div RowsPerPage
ASSUME Pages(NB) <= GrantPages

(* The values the config binds the constants to. *)
BuildKeysDef == <<1, 1, 0, 2>>
ProbeKeysDef == <<1, 0, 3, 2>>
KindsDef == {"Inner", "Left", "Semi", "Anti", "Right", "Full"}
OnFailsDef == {TRUE, FALSE}

VARIABLES kind, fails, phase, bn, store, dir, sealed, pi, ci, ma, bits, out, dn,
          work, held, sunk, charged, copies
vars == <<kind, fails, phase, bn, store, dir, sealed, pi, ci, ma, bits, out, dn,
          work, held, sunk, charged, copies>>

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

AppendBuild ==
    /\ phase = "Build"
    /\ bn <= NB
    /\ IF BuildKeys[bn] # 0 \/ KeepsNull
       THEN /\ store' = Append(store, bn)
            /\ charged' = Pages(Len(store) + 1)
       ELSE UNCHANGED <<store, charged>>
    /\ bn' = bn + 1
    /\ UNCHANGED <<kind, fails, phase, dir, sealed, pi, ci, ma, bits, out, dn, work, held, sunk, copies>>

EndBuild ==
    /\ phase = "Build"
    /\ bn > NB
    /\ phase' = "Seal"
    /\ UNCHANGED <<kind, fails, bn, store, dir, sealed, pi, ci, ma, bits, out, dn, work, held, sunk, charged, copies>>

(* One stored row into the directory; a NULL key stays in the store only. *)
SealStep ==
    /\ phase = "Seal"
    /\ sealed < Len(store)
    /\ work < Budget
    /\ work' = work + 1
    /\ LET r == store[sealed + 1] k == BuildKeys[r]
       IN dir' = IF k = 0 THEN dir ELSE [dir EXCEPT ![k] = Append(@, r)]
    /\ sealed' = sealed + 1
    /\ UNCHANGED <<kind, fails, phase, bn, store, pi, ci, ma, bits, out, dn, held, sunk, charged, copies>>

EndSeal ==
    /\ phase = "Seal"
    /\ sealed = Len(store)
    /\ phase' = "Probe"
    /\ UNCHANGED <<kind, fails, bn, store, dir, sealed, pi, ci, ma, bits, out, dn, work, held, sunk, charged, copies>>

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
    /\ UNCHANGED <<kind, fails, phase, bn, store, dir, sealed, dn, held, sunk, charged, copies>>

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
    /\ UNCHANGED <<kind, fails, phase, bn, store, dir, sealed, bits, dn, held, sunk, charged, copies>>

ProbeEnd ==
    /\ Probing
    /\ ~held
    /\ pi > NP
    /\ IF kind \in {"Right", "Full"}
       THEN phase' = "Drain" /\ charged' = charged
       ELSE phase' = "Done" /\ charged' = 0
    /\ UNCHANGED <<kind, fails, bn, store, dir, sealed, pi, ci, ma, bits, out, dn, work, held, sunk, copies>>

DrainStep ==
    /\ phase = "Drain"
    /\ ~held
    /\ work < Budget
    /\ dn <= Len(store)
    /\ work' = work + 1
    /\ out' = IF store[dn] \in bits THEN out ELSE Append(out, <<0, store[dn]>>)
    /\ dn' = dn + 1
    /\ UNCHANGED <<kind, fails, phase, bn, store, dir, sealed, pi, ci, ma, bits, held, sunk, charged, copies>>

DrainEnd ==
    /\ phase = "Drain"
    /\ ~held
    /\ dn > Len(store)
    /\ phase' = "Done"
    /\ charged' = 0
    /\ UNCHANGED <<kind, fails, bn, store, dir, sealed, pi, ci, ma, bits, out, dn, work, held, sunk, copies>>

(* The sink is full inside an output chunk: the chunk stays held, pinning a charged page. *)
SinkFull ==
    /\ phase \in {"Probe", "Drain"}
    /\ ~held
    /\ charged > 0
    /\ Len(out) > sunk
    /\ held' = TRUE
    /\ sunk' = Len(out)
    /\ UNCHANGED <<kind, fails, phase, bn, store, dir, sealed, pi, ci, ma, bits, out, dn, work, charged, copies>>

(* The host takes the chunk and calls again; the held chunk goes on from where it stopped, no copy. *)
HostResume ==
    /\ held
    /\ held' = FALSE
    /\ work' = 0
    /\ UNCHANGED <<kind, fails, phase, bn, store, dir, sealed, pi, ci, ma, bits, out, dn, sunk, charged, copies>>

(* The budget is spent: the call returns and the host calls again with a fresh one. *)
Yield ==
    /\ phase \in {"Seal", "Probe", "Drain"}
    /\ ~held
    /\ work >= Budget
    /\ work' = 0
    /\ UNCHANGED <<kind, fails, phase, bn, store, dir, sealed, pi, ci, ma, bits, out, dn, held, sunk, charged, copies>>

Finished == phase = "Done" /\ UNCHANGED vars

Next ==
    \/ AppendBuild \/ EndBuild \/ SealStep \/ EndSeal
    \/ ProbeCand \/ ProbeRowEnd \/ ProbeEnd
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
ProbeAfterSeal == (pi > 1 \/ ci > 1) => sealed = Len(store)

ChargedCoversHeld == held => charged >= 1
HeldWithinGrant == charged <= GrantPages

(* No spill, so a held chunk is never copied; step 11 makes this the one gather at the spill. *)
CopiedOnce == copies <= 1

(* A finished table holds nothing. *)
ZeroLeakAtDone == phase = "Done" => (charged = 0 /\ ~held)

Completes == <>(phase = "Done")
=============================================================================
