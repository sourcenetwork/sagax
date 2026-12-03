/-
Single-compile CAS exclusivity and power-loss crash recovery invariants.
Every theorem is proved in full from Lean core, with nothing assumed.
-/

namespace SagaxProofs.SingleCompileAndCrash

/-- Canonical record state for one plan key across worker threads. -/
structure CompileGate where
  claimed : Bool
  started : Bool
  compiles : Nat
  deriving DecidableEq, Repr

/-- Result of attempting to claim & start a compile on a canonical `PlanRecord`. -/
def tryCompileStep (g : CompileGate) : CompileGate :=
  if g.claimed || g.started then g
  else { claimed := true, started := true, compiles := g.compiles + 1 }

/-- Theorem 1: Starting from an uncompiled gate (`compiles = 0`, `claimed = false`,
`started = false`), any finite sequence of `tryCompileStep` attempts from arbitrary
worker threads triggers at most ONE compilation. -/
theorem single_compile_bound (n : Nat) :
    let init : CompileGate := { claimed := false, started := false, compiles := 0 }
    let after := Nat.repeat tryCompileStep n init
    after.compiles ≤ 1 := by
  induction n with
  | zero => decide
  | succ k ih =>
    cases k with
    | zero => decide
    | succ m =>
      simp only [Nat.repeat] at ih ⊢
      have step_fix : ∀ g : CompileGate, g.claimed = true → tryCompileStep g = g := by
        intro g hc
        simp [tryCompileStep, hc]
      have claimed_after_one :
          ∀ r : Nat, (Nat.repeat tryCompileStep (r + 1)
            { claimed := false, started := false, compiles := 0 }).claimed = true := by
        intro r
        induction r with
        | zero => decide
        | succ t iht =>
          change (tryCompileStep (Nat.repeat tryCompileStep (t + 1)
            { claimed := false, started := false, compiles := 0 })).claimed = true
          rw [step_fix _ iht]
          exact iht
      change (tryCompileStep (Nat.repeat tryCompileStep (m + 1)
        { claimed := false, started := false, compiles := 0 })).compiles ≤ 1
      rw [step_fix _ (claimed_after_one m)]
      exact ih

/-- Abstract segment record recovery model: valid committed records have digest + trailer intact;
torn/corrupt power-loss suffixes never satisfy `isValid`. -/
structure DiskEntry where
  payloadOk : Bool
  digestOk : Bool
  trailerOk : Bool
  deriving DecidableEq, Repr

def isValidEntry (e : DiskEntry) : Bool :=
  e.payloadOk && e.digestOk && e.trailerOk

def recoverCommitted (seg : List DiskEntry) : List DiskEntry :=
  seg.filter isValidEntry

/-- Theorem 2: Backward crash recovery ONLY admits entries whose payload, digest,
and trailer are all intact (a torn write or unsynced corruption is never recovered). -/
theorem recovery_never_loads_torn_or_corrupt (seg : List DiskEntry) (e : DiskEntry)
    (he : e ∈ recoverCommitted seg) :
    e.payloadOk = true ∧ e.digestOk = true ∧ e.trailerOk = true := by
  simp only [recoverCommitted, List.mem_filter, isValidEntry, Bool.and_eq_true] at he
  exact ⟨he.2.1.1, he.2.1.2, he.2.2⟩

/-- Theorem 3: Prepending a torn tail after a durable prefix never invalidates
previously durable entries during recovery. -/
theorem durable_prefix_preserved_across_torn_append (durable torn : List DiskEntry)
    (h_dur : ∀ e ∈ durable, isValidEntry e = true) :
    recoverCommitted durable =
      (recoverCommitted (durable ++ torn)).take durable.length := by
  have h1 : durable.filter isValidEntry = durable := by
    rw [List.filter_eq_self]
    exact h_dur
  simp only [recoverCommitted, List.filter_append, h1]
  rw [List.take_left]

/-- Theorem 4 (Filter Fusion): Consecutive conjunctive filters on boolean rows
are equivalent to one fused filter checking both predicate lists in conjunction. -/
def allPreds (ps : List (Nat → Bool)) (row : Nat) : Bool :=
  ps.all (fun p => p row)

theorem filter_fusion (p1 p2 : List (Nat → Bool)) (row : Nat) :
    (allPreds p1 row && allPreds p2 row) = allPreds (p1 ++ p2) row := by
  simp only [allPreds, List.all_append]

/-- Theorem 5 (Project Fusion & Identity Elision): Identity projection preserves columns cleanly. -/
theorem identity_project_elision (cols : List Nat) :
    (List.finRange cols.length).map (fun idx => cols[idx.1]'(idx.2)) = cols := by
  induction cols with
  | nil => rfl
  | cons a t ih =>
    simp [List.finRange_succ, Function.comp_def]
    exact ih

end SagaxProofs.SingleCompileAndCrash
