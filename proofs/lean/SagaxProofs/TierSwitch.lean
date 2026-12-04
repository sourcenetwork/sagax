/-!
# Tier switch (native tier, step 15)

A run switches between the interpreter and generated code at the start of a call: the stage calls
of that call run in the tier it chose, and the state it hands on (chunks, cursors, counters, the
rows emitted so far) is the same type in both. `runSteps` takes one tier per step; `tierSwitch_eq`
says that if each stage's native function equals its interpreter function on every state, any
choice of tiers per step ends in the state the all-interpreter run ends in, outputs included.

The theorem is short. Its value is the obligation it names: a native stage equals its interpreter
stage on every state it can be called with, which `pbt/tests/parity_three_way.rs` and the shadow
run check against the real machine code. That the generated code is the function modelled here is
assumed, not proved.
-/

namespace SagaxProofs.TierSwitch

/-- The tier a step runs in. -/
inductive Tier where
  | interp
  | native
  deriving DecidableEq

/-- A stage over a state `S`: the function each tier runs. -/
structure Stage (S : Type) where
  interp : S → S
  native : S → S

/-- Run a stage in a tier. -/
def Stage.run {S : Type} (st : Stage S) : Tier → S → S
  | .interp => st.interp
  | .native => st.native

/-- The state after the steps, each stage in the tier the step chose. -/
def runSteps {S : Type} : List (Stage S × Tier) → S → S
  | [], s => s
  | (st, t) :: rest, s => runSteps rest (st.run t s)

/-- The same steps with every stage in the interpreter. -/
def runInterp {S : Type} (steps : List (Stage S × Tier)) (s : S) : S :=
  runSteps (steps.map fun p => (p.1, Tier.interp)) s

/-- A switch at any step boundary changes nothing the run produces. -/
theorem tierSwitch_eq {S : Type} (steps : List (Stage S × Tier))
    (h : ∀ p ∈ steps, ∀ s, p.1.native s = p.1.interp s) (s : S) :
    runSteps steps s = runInterp steps s := by
  induction steps generalizing s with
  | nil => rfl
  | cons p rest ih =>
    obtain ⟨st, t⟩ := p
    have hp : ∀ s, st.native s = st.interp s := fun s => h (st, t) (List.mem_cons_self ..) s
    have hrest : ∀ q ∈ rest, ∀ s, q.1.native s = q.1.interp s :=
      fun q hq s => h q (List.mem_cons_of_mem _ hq) s
    have hrun : st.run t s = st.interp s := by
      cases t <;> simp [Stage.run, hp]
    calc runSteps ((st, t) :: rest) s = runSteps rest (st.run t s) := rfl
      _ = runSteps rest (st.interp s) := by rw [hrun]
      _ = runInterp rest (st.interp s) := ih hrest _
      _ = runInterp ((st, t) :: rest) s := rfl

end SagaxProofs.TierSwitch
