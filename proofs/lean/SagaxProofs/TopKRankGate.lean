import SagaxProofs.SortKeyOrder

/-!
# Top-k rank gate

`KeyRanker` (`crates/sagax-core/src/plugs/sort_key.rs`) gives a single-column key a `Nat` rank:
the null class in the high part, the order word complemented for a descending column.
`BoundedTopK::gate` (`crates/sagax-vm/src/blocking/sort.rs`) admits a candidate only when its
rank is strictly below the rank of the worst kept row. This file states that gate against the
key order of `SortKeyOrder.lean`:

1. `rankOf_cmp_eq_colCmp`: the rank compare is the reference column compare.
2. `rank_cmp_eq_keyCmp`: for a single column it is the compare of the encoded keys.
3. `gate_admits_iff_key_less`: the gate admits exactly when the key compare is `.lt`.
4. `gate_keeps_topk`: a rejected candidate is not strictly before the maximum kept row.

With M = 2^64, `rankOf` is `KeyRanker`. That `i64_order_word` and `f64_order_word` meet `hw`,
together with the encoder's `EncOK`, is tested in `pbt/tests/sort_keys.rs`, not proved.
-/

namespace SagaxProofs.TopKRankGate

open SagaxProofs.SortKeyOrder

variable {V : Type}

/-- The rank of a column value: class in the high part, order word complemented for `Desc`.
`M` bounds every order word. -/
def rankOf (word : V → Nat) (M : Nat) (s : Spec) : Option V → Nat
  | none => if s.nullsFirst then 0 else 2 * M
  | some v => M + (if s.desc then M - 1 - word v else word v)

theorem cmpNat_add_left (M a b : Nat) : cmpNat (M + a) (M + b) = cmpNat a b := by
  by_cases h1 : a < b
  · have : M + a < M + b := by omega
    simp [cmpNat, h1, this]
  · by_cases h2 : b < a
    · have : M + b < M + a := by omega
      simp [cmpNat, h1, h2, this, Nat.lt_asymm this]
    · have e1 : ¬ M + a < M + b := by omega
      have e2 : ¬ M + b < M + a := by omega
      simp [cmpNat, h1, h2, e1, e2]

theorem cmpNat_lt_iff (a b : Nat) : cmpNat a b = .lt ↔ a < b := by
  by_cases h1 : a < b
  · simp [cmpNat, h1]
  · by_cases h2 : b < a <;> simp [cmpNat, h1, h2]

theorem cmpNat_compl (M x y : Nat) (hx : x < M) (hy : y < M) :
    cmpNat (M - 1 - x) (M - 1 - y) = swapOrd (cmpNat x y) := by
  by_cases h1 : x < y
  · have : M - 1 - y < M - 1 - x := by omega
    simp [cmpNat, swapOrd, h1, this, Nat.lt_asymm this]
  · by_cases h2 : y < x
    · have : M - 1 - x < M - 1 - y := by omega
      simp [cmpNat, swapOrd, h1, h2, this]
    · have e1 : ¬ M - 1 - x < M - 1 - y := by omega
      have e2 : ¬ M - 1 - y < M - 1 - x := by omega
      simp [cmpNat, swapOrd, h1, h2, e1, e2]

theorem rankOf_cmp_eq_colCmp (cmpV : V → V → Ordering) (word : V → Nat) (M : Nat)
    (hM : ∀ x, word x < M) (hw : ∀ x y, cmpNat (word x) (word y) = cmpV x y)
    (s : Spec) (a b : Option V) :
    cmpNat (rankOf word M s a) (rankOf word M s b) = colCmp cmpV s a b := by
  cases a with
  | none =>
    cases b with
    | none => simp [rankOf, colCmp, cmpNat_self]
    | some y =>
      have := hM y
      cases hn : s.nullsFirst <;> cases hd : s.desc <;>
        simp [rankOf, colCmp, cmpNat, hn, hd] <;>
        first | omega | (intro h; omega) | (split <;> first | omega | (split <;> omega) | (simp <;> omega))
  | some x =>
    cases b with
    | none =>
      have := hM x
      cases hn : s.nullsFirst <;> cases hd : s.desc <;>
        simp [rankOf, colCmp, cmpNat, hn, hd] <;>
        first | omega | (intro h; omega) | (split <;> first | omega | (split <;> omega) | (simp <;> omega))
    | some y =>
      cases hd : s.desc
      · simp [rankOf, colCmp, hd, cmpNat_add_left, hw]
      · simp [rankOf, colCmp, hd, cmpNat_add_left, cmpNat_compl M _ _ (hM x) (hM y), hw]

theorem thenOrd_eq_of_nil (o : Ordering) : thenOrd o .eq = o := by
  cases o <;> rfl

theorem rank_cmp_eq_keyCmp {cmpV : V → V → Ordering} {enc : V → List UInt8}
    (h : EncOK cmpV enc) (W : Nat) (hW : 1 ≤ W) (word : V → Nat) (M : Nat)
    (hM : ∀ x, word x < M) (hw : ∀ x y, cmpNat (word x) (word y) = cmpV x y)
    (s : Spec) (a b : Option V) :
    cmpNat (rankOf word M s a) (rankOf word M s b) =
      keyCmp cmpV enc W [s] [a] [b] := by
  rw [keyCmp_eq_refCmp h W hW [s] [a] [b] rfl rfl, rankOf_cmp_eq_colCmp cmpV word M hM hw]
  simp [refCmp, thenOrd_eq_of_nil]

/-- The gate: a candidate passes when its rank is strictly below the worst kept rank. -/
def gateAdmits (word : V → Nat) (M : Nat) (s : Spec) (cand worst : Option V) : Prop :=
  rankOf word M s cand < rankOf word M s worst

theorem gate_admits_iff_key_less {cmpV : V → V → Ordering} {enc : V → List UInt8}
    (h : EncOK cmpV enc) (W : Nat) (hW : 1 ≤ W) (word : V → Nat) (M : Nat)
    (hM : ∀ x, word x < M) (hw : ∀ x y, cmpNat (word x) (word y) = cmpV x y)
    (s : Spec) (c w : Option V) :
    gateAdmits word M s c w ↔ keyCmp cmpV enc W [s] [c] [w] = .lt := by
  rw [← rank_cmp_eq_keyCmp h W hW word M hM hw s c w]
  unfold gateAdmits
  exact (cmpNat_lt_iff _ _).symm

/-- Rejection: the key compare is not `.lt`. -/
theorem gate_rejects_iff_key_not_less {cmpV : V → V → Ordering} {enc : V → List UInt8}
    (h : EncOK cmpV enc) (W : Nat) (hW : 1 ≤ W) (word : V → Nat) (M : Nat)
    (hM : ∀ x, word x < M) (hw : ∀ x y, cmpNat (word x) (word y) = cmpV x y)
    (s : Spec) (c w : Option V) :
    ¬ gateAdmits word M s c w ↔ keyCmp cmpV enc W [s] [c] [w] ≠ .lt :=
  not_congr (gate_admits_iff_key_less h W hW word M hM hw s c w)

/-- A tie rejects: equal ranks are not admitted, and the key compare is `.eq`. -/
theorem gate_rejects_tie {cmpV : V → V → Ordering} {enc : V → List UInt8}
    (h : EncOK cmpV enc) (W : Nat) (hW : 1 ≤ W) (word : V → Nat) (M : Nat)
    (hM : ∀ x, word x < M) (hw : ∀ x y, cmpNat (word x) (word y) = cmpV x y)
    (s : Spec) (c w : Option V) (htie : rankOf word M s c = rankOf word M s w) :
    ¬ gateAdmits word M s c w ∧ keyCmp cmpV enc W [s] [c] [w] = .eq := by
  refine ⟨by unfold gateAdmits; omega, ?_⟩
  rw [← rank_cmp_eq_keyCmp h W hW word M hM hw s c w, htie, cmpNat_self]

/-- A rejected candidate is not strictly before the maximum kept row `w`, nor before any kept
row: the ranks carry the order, so no transitivity hypothesis is needed. -/
theorem gate_keeps_topk (cmpV : V → V → Ordering) (word : V → Nat) (M : Nat)
    (hM : ∀ x, word x < M) (hw : ∀ x y, cmpNat (word x) (word y) = cmpV x y)
    (s : Spec) (kept : List (Option V)) (w c : Option V)
    (hmax : ∀ x ∈ kept, colCmp cmpV s x w ≠ .gt)
    (hrej : ¬ gateAdmits word M s c w) :
    colCmp cmpV s c w ≠ .lt ∧ ∀ x ∈ kept, colCmp cmpV s c x ≠ .lt := by
  have hr := fun a b => rankOf_cmp_eq_colCmp cmpV word M hM hw s a b
  unfold gateAdmits at hrej
  refine ⟨fun hl => hrej ((cmpNat_lt_iff _ _).1 (by rw [hr]; exact hl)), fun x hx hl => ?_⟩
  have h1 := (cmpNat_lt_iff _ _).1 (by rw [hr]; exact hl)
  have h2 : ¬ rankOf word M s w < rankOf word M s x := fun h =>
    hmax x hx (by rw [← hr]; simp [cmpNat, h, Nat.lt_asymm h])
  omega

/-! ## Reject pass then recheck

The feed of one block first marks the rows whose rank is below the limit as it stood at the start
of the block (the reject pass), then offers only the marked rows to the gate against the live
limit, which only tightens. `candidates_then_recheck` says that equals offering every row to the
live gate; `value_below_split` is the per-block split of the 128-bit compare into the class part
and the 64-bit word part, with `M` the word bound and the limit `c * M + lw`. -/

/-- A row offered to the live gate passes the stale-limit mark and the live gate exactly when it
passes the live gate, once the live limit is at most the stale one. -/
theorem candidates_then_recheck (rank stale live : Nat) (h : live ≤ stale) :
    (rank < stale ∧ rank < live) ↔ rank < live := by
  omega

/-- A value's rank `M + a` is below a limit with class `c` and word `lw` exactly when the class is
above the value class, or equal to it with the word below. -/
theorem value_below_split (M a c lw : Nat) (ha : a < M) (hl : lw < M) :
    M + a < c * M + lw ↔ (1 < c ∨ (c = 1 ∧ a < lw)) := by
  rcases c with _ | _ | k
  · simp <;> omega
  · simp <;> omega
  · have h : (k + 1 + 1) * M = k * M + M + M := by
      simp [Nat.add_mul]
    rw [h]
    constructor
    · intro _
      exact Or.inl (by omega)
    · intro _
      omega
