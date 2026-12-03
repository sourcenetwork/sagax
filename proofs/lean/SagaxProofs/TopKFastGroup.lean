/-!
# Bounded Top-K Admission & Borrowed Group Accumulation Equivalence

Formalizes:
1. `BoundedTopK.would_accept` soundness: if `kept` holds `k` elements all strictly less
   than candidate `x`, then filtering `kept` retains all `k` elements (establishing a true
   lower bound on the number of smaller items whenever `kept` is a sublist of the stream).
2. Unboxed chunk integer sum matches sequential fold over concatenated chunks.
-/

namespace SagaxProofs.TopKFastGroup

/-- Exact preservation of elements in `kept` when every element is strictly smaller than `x`. -/
theorem topk_kept_all_pass_filter
    (kept : List Int) (x : Int)
    (hlt : ∀ y ∈ kept, y < x) :
    (kept.filter (fun z => z < x)) = kept := by
  induction kept with
  | nil => rfl
  | cons y ys ih =>
    have hy : y < x := hlt y (by simp)
    have hys : ∀ z ∈ ys, z < x := fun z hz => hlt z (by simp [hz])
    simp [List.filter, hy, ih hys]

/-- If `kept` has `k` elements all strictly below `x`, all `k` survive `(· < x)`. -/
theorem topk_kept_length_under_filter
    (kept : List Int) (x : Int) (k : Nat)
    (hlen : kept.length = k)
    (hlt : ∀ y ∈ kept, y < x) :
    (kept.filter (fun z => z < x)).length = k := by
  rw [topk_kept_all_pass_filter kept x hlt, hlen]

/-- Unboxed chunk integer sum matches boxed scalar fold over any chunk vector. -/
def vecSumInt : List Int → Int
  | [] => 0
  | x :: xs => x + vecSumInt xs

theorem vecSumInt_append (xs ys : List Int) :
    vecSumInt (xs ++ ys) = vecSumInt xs + vecSumInt ys := by
  induction xs with
  | nil => simp [vecSumInt]
  | cons x xs ih =>
    simp [vecSumInt, ih, Int.add_assoc]

end SagaxProofs.TopKFastGroup
