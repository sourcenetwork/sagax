/-!
# Filter loop (native tier, step 7)

The `FilterLoop` stage (`crates/sagax-jit/src/compiler/filter_loop.rs`) takes each selected row
through the parts in the run's order and leaves it at the first part it fails. The interpreter
evaluates one part at a time over the survivors of the part before. Both keep the same rows in the
same order. The per-part counters are not modelled here: they are tested against the interpreter's
(`pbt/tests/native.rs`).

Every part of this class is a comparison: it never reports an error, so the error rule of the
part-at-a-time interpreter (the least (part position, row) pair) has nothing to order here. A part
that can fail is not eligible for the class.
-/

namespace SagaxProofs.FilterLoop

/-- A part: whether a row passes it. A null cell is a row that does not pass. -/
abbrev Part := Nat → Bool

/-- Part at a time: each part over the survivors of the one before it. -/
def partwise : List Part → List Nat → List Nat
  | [], rows => rows
  | p :: ps, rows => partwise ps (rows.filter p)

/-- A row passes a list of parts when it passes each in turn; the first failure ends the test. -/
def passes : List Part → Nat → Bool
  | [], _ => true
  | p :: ps, r => p r && passes ps r

/-- Row at a time: every row goes through the parts until one fails. -/
def rowLoop (ps : List Part) (rows : List Nat) : List Nat :=
  rows.filter (passes ps)

/-- The generated loop keeps the rows the part-at-a-time interpreter keeps, in the same order. -/
theorem rowLoop_eq_partwise (ps : List Part) (rows : List Nat) :
    rowLoop ps rows = partwise ps rows := by
  induction ps generalizing rows with
  | nil => simp [rowLoop, partwise, passes]
  | cons p ps ih =>
    show List.filter (fun a => p a && passes ps a) rows = partwise ps (rows.filter p)
    rw [← ih, rowLoop, List.filter_filter]
    first
      | done
      | (apply List.filter_congr
         intro x _
         simp [Bool.and_comm])

end SagaxProofs.FilterLoop
