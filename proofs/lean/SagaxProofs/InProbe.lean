/-!
# IN probe (step 19)

Model of the result rule of `in_run` in `crates/sagax-simd/src/text.rs` and of the SQL rule the
reference evaluator holds (`sagax-plan/src/reference`): `v IN list` is true when a non-NULL item
equals `v`, otherwise NULL when the list holds a NULL item, otherwise false. The primitive finds
`hit` through its table (slot probe or short-list scan) and applies the rule to `hit` and to
whether the list has a NULL, which is what `probeOut` states.

- `probe_out_is_sql`: the primitive's result from `hit` and `has_null` is the SQL result of the
  list, when `hit` is membership among the non-NULL items.
- `probe_valid_iff`: a Bool row is valid exactly when it is found or the list holds no NULL,
  which is the validity word `in_run` writes.
- `scan_eq_member`: the short-list scan is list membership, the same `hit` as the slot probe.

That the slot probe finds exactly the inserted keys (linear probing over a table with an empty
slot) is held by `short_scan_and_slot_probe_agree` in `text.rs` and by `in_*_equals_membership`
in `crates/sagax-simd/tests/text_tests.rs`.
-/

namespace SagaxProofs.InProbe

/-- The result of a valid, selected row given whether it was found and whether the list has a NULL. -/
def probeOut (hit hasNull : Bool) : Option Bool :=
  if hit then some true else if hasNull then none else some false

/-- SQL `v IN items` over items that may be NULL (`none`), values as naturals. -/
def inSql (items : List (Option Nat)) (v : Nat) : Option Bool :=
  if v ∈ items.filterMap id then some true
  else if none ∈ items then none else some false

theorem probe_out_is_sql (items : List (Option Nat)) (v : Nat) :
    probeOut (decide (v ∈ items.filterMap id)) (decide (none ∈ items)) = inSql items v := by
  unfold probeOut inSql
  by_cases h : v ∈ items.filterMap id <;> by_cases n : none ∈ items <;> simp [h, n]

theorem probe_valid_iff (hit hasNull : Bool) :
    (probeOut hit hasNull).isSome = (hit || !hasNull) := by
  cases hit <;> cases hasNull <;> rfl

theorem scan_eq_member (keys : List Nat) (k : Nat) :
    keys.contains k = decide (k ∈ keys) := by
  simp

end SagaxProofs.InProbe
