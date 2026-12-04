/-!
# Join Table Proofs

Formalizes the directory of `crates/sagax-vm/src/blocking/join_table/` for the Inner join:

1. `tag_check_never_misses`: the one-byte tag is a function of the hash and a hash respects key
   equality, so a tag mismatch rejects a candidate that equality would have rejected. The tag
   check never drops a true match.
2. `null_key_never_matches`: a NULL key equals nothing, so a NULL probe key has no matches and a
   NULL build key never contributes one (`refMatches_none`, `refMatches_skips_null`).
3. `build_then_probe_eq_filter`: build the directory by inserting the rows in build order, one
   slot per distinct key (linear probing over the probe sequence of the key's hash, a slot holds
   the key's rows in build order). When the directory has more slots than rows, probing a key
   returns exactly the build rows whose key equals it, in build order. This is the reference's
   definition of the matches of one probe row.

The model keeps what the proof needs of a probe sequence: it is a function of the key that equal
keys share (`seq_resp`, the hash respects equality) and that reaches every slot within `cap`
steps (`seq_cover`, linear probing over `cap` slots). The code sizes the directory at twice the
distinct rows, so `rows.length < cap` holds with room; the theorem is stated with the row count,
which is stronger than the number of distinct keys it needs. That the Rust hash primitives compute
the model's `seq` and respect equality is checked by pbt `primitives.rs`, not proved here.
-/

namespace SagaxProofs.JoinTable

/-- The tag of a hash: its top byte, never 0 (0 marks an empty slot). -/
def tag (h : Nat) : Nat := max (h / 2 ^ 56 % 256) 1

/-- A tag mismatch proves the keys differ, given that equal keys hash alike. -/
theorem tag_check_never_misses {K : Type} (h : K → Nat) (eq : K → K → Bool)
    (hash_respects_eq : ∀ a b, eq a b = true → h a = h b)
    (a b : K) (hne : tag (h a) ≠ tag (h b)) : eq a b = false := by
  cases hab : eq a b with
  | false => rfl
  | true => exact (hne (by rw [hash_respects_eq a b hab])).elim

/-- Key equality of the join: a NULL (`none`) equals nothing, not even a NULL. -/
def keyEq {K : Type} (eq : K → K → Bool) : Option K → Option K → Bool
  | some a, some b => eq a b
  | some _, none => false
  | none, _ => false

theorem null_key_never_matches {K : Type} (eq : K → K → Bool) (k : Option K) :
    keyEq eq none k = false ∧ keyEq eq k none = false := by
  cases k <;> exact ⟨rfl, rfl⟩

theorem filter_nil_of_all_false {α : Type} (p : α → Bool) :
    ∀ l : List α, (∀ x, x ∈ l → p x = false) → l.filter p = []
  | [], _ => rfl
  | x :: xs, h => by
    have hx : p x = false := h x (by simp)
    have hxs : xs.filter p = [] :=
      filter_nil_of_all_false p xs (fun y hy => h y (by simp [hy]))
    simp [List.filter, hx, hxs]

/-- The matches the reference gives a probe key: the build rows with an equal key, in build order. -/
def refMatches {K R : Type} (eq : K → K → Bool) (rows : List (Option K × R)) (k : Option K) :
    List R :=
  (rows.filter (fun p => keyEq eq k p.1)).map (fun p => p.2)

/-- A NULL probe key has no matches. -/
theorem refMatches_none {K R : Type} (eq : K → K → Bool) (rows : List (Option K × R)) :
    refMatches eq rows none = [] := by
  unfold refMatches
  rw [filter_nil_of_all_false _ rows (fun p _ => (null_key_never_matches eq p.1).1)]
  rfl

/-- A build row with a NULL key is never among the matches of any probe key. -/
theorem refMatches_skips_null {K R : Type} (eq : K → K → Bool) (rows : List (Option K × R))
    (r : R) (k : Option K) :
    refMatches eq ((none, r) :: rows) k = refMatches eq rows k := by
  unfold refMatches
  have h : keyEq eq k none = false := (null_key_never_matches eq k).2
  simp [List.filter, h]

/-! ### The directory -/

section Directory

variable {K R : Type}

/-- A directory of `cap` slots over keys `K`: key equality, and the probe sequence of a key (the
slot it visits at each step), which equal keys share and which reaches every slot in `cap` steps. -/
structure Cfg (K : Type) where
  cap : Nat
  eq : K → K → Bool
  seq : K → Nat → Nat
  eq_refl : ∀ a, eq a a = true
  eq_symm : ∀ a b, eq a b = true → eq b a = true
  eq_trans : ∀ a b c, eq a b = true → eq b c = true → eq a c = true
  seq_resp : ∀ a b, eq a b = true → ∀ i, seq a i = seq b i
  seq_cover : ∀ k s, s < cap → ∃ i, i < cap ∧ seq k i = s

/-- A claimed slot: its key and its rows in build order. -/
structure Slot (K R : Type) where
  key : K
  rows : List R

abbrev Dir (K R : Type) := Nat → Option (Slot K R)

def keyAt (d : Dir K R) (t : Nat) : Option K := (d t).map (fun sl => sl.key)

def emptyDir : Dir K R := fun _ => none

inductive Found where
  | hit (s : Nat)
  | gap (s : Nat)
  | full

/-- Walk the probe sequence of `k` from step `i` for `n` steps: stop at the slot of an equal key,
at an empty slot, or give up when the steps run out. -/
def walk (c : Cfg K) (kd : Nat → Option K) (k : K) : Nat → Nat → Found
  | 0, _ => Found.full
  | n + 1, i =>
    match kd (c.seq k i) with
    | none => Found.gap (c.seq k i)
    | some a => if c.eq k a = true then Found.hit (c.seq k i) else walk c kd k n (i + 1)

/-- The rows of the key's slot, or none. -/
def probe (c : Cfg K) (d : Dir K R) (k : K) : List R :=
  match walk c (keyAt d) k c.cap 0 with
  | Found.hit s => (match d s with
      | some sl => sl.rows
      | none => [])
  | _ => []

/-- Add one build row: to its key's slot, or to the first empty slot of its walk. -/
def insertRow (c : Cfg K) (d : Dir K R) (p : K × R) : Dir K R :=
  match walk c (keyAt d) p.1 c.cap 0 with
  | Found.hit s =>
    (match d s with
      | some sl => fun t => if t = s then some { sl with rows := sl.rows ++ [p.2] } else d t
      | none => d)
  | Found.gap s => fun t => if t = s then some (⟨p.1, [p.2]⟩ : Slot K R) else d t
  | Found.full => d

def build (c : Cfg K) (rows : List (K × R)) : Dir K R := rows.foldl (insertRow c) emptyDir

theorem walk_hit (c : Cfg K) (kd : Nat → Option K) (k : K) :
    ∀ (i n j : Nat),
      (∀ t, t < i → ∃ b, kd (c.seq k (j + t)) = some b ∧ c.eq k b = false) →
      (∃ a, kd (c.seq k (j + i)) = some a ∧ c.eq k a = true) →
      i < n → walk c kd k n j = Found.hit (c.seq k (j + i)) := by
  intro i
  induction i with
  | zero =>
    intro n j _ hhit hn
    obtain ⟨a, ha, he⟩ := hhit
    obtain ⟨n', rfl⟩ : ∃ n', n = n' + 1 := ⟨n - 1, by omega⟩
    have ha' : kd (c.seq k j) = some a := by simpa using ha
    simp [walk, ha', he]
  | succ i ih =>
    intro n j hch hhit hn
    obtain ⟨n', rfl⟩ : ∃ n', n = n' + 1 := ⟨n - 1, by omega⟩
    obtain ⟨b, hb, hbe⟩ := hch 0 (by omega)
    have hb' : kd (c.seq k j) = some b := by simpa using hb
    have h1 : ∀ t, t < i → ∃ b, kd (c.seq k (j + 1 + t)) = some b ∧ c.eq k b = false := by
      intro t ht
      have := hch (t + 1) (by omega)
      rwa [show j + (t + 1) = j + 1 + t by omega] at this
    have h2 : ∃ a, kd (c.seq k (j + 1 + i)) = some a ∧ c.eq k a = true := by
      rw [show j + 1 + i = j + (i + 1) by omega]
      exact hhit
    have ih' := ih n' (j + 1) h1 h2 (by omega)
    rw [show j + (i + 1) = j + 1 + i by omega]
    simp [walk, hb', hbe, ih']

theorem walk_gap (c : Cfg K) (kd : Nat → Option K) (k : K) :
    ∀ (n j s : Nat), walk c kd k n j = Found.gap s →
      ∃ i, i < n ∧ c.seq k (j + i) = s ∧ kd s = none ∧
        ∀ t, t < i → ∃ b, kd (c.seq k (j + t)) = some b ∧ c.eq k b = false := by
  intro n
  induction n with
  | zero => intro j s h; simp [walk] at h
  | succ n ih =>
    intro j s h
    cases hd : kd (c.seq k j) with
    | none =>
      have hs : c.seq k j = s := by simpa [walk, hd] using h
      refine ⟨0, by omega, by simpa using hs, ?_, fun t ht => absurd ht (by omega)⟩
      rw [← hs]
      exact hd
    | some a =>
      cases he : c.eq k a with
      | true => simp [walk, hd, he] at h
      | false =>
        have h' : walk c kd k n (j + 1) = Found.gap s := by simpa [walk, hd, he] using h
        obtain ⟨i, hi, hseq, hnone, hch⟩ := ih (j + 1) s h'
        refine ⟨i + 1, by omega, ?_, hnone, ?_⟩
        · rw [show j + (i + 1) = j + 1 + i by omega]
          exact hseq
        · intro t ht
          cases t with
          | zero => exact ⟨a, by simpa using hd, he⟩
          | succ t' =>
            rw [show j + (t' + 1) = j + 1 + t' by omega]
            exact hch t' (by omega)

theorem walk_full (c : Cfg K) (kd : Nat → Option K) (k : K) :
    ∀ (n j : Nat), walk c kd k n j = Found.full →
      ∀ t, t < n → ∃ b, kd (c.seq k (j + t)) = some b ∧ c.eq k b = false := by
  intro n
  induction n with
  | zero => intro j _ t ht; exact absurd ht (by omega)
  | succ n ih =>
    intro j h t ht
    cases hd : kd (c.seq k j) with
    | none => simp [walk, hd] at h
    | some a =>
      cases he : c.eq k a with
      | true => simp [walk, hd, he] at h
      | false =>
        have h' : walk c kd k n (j + 1) = Found.full := by simpa [walk, hd, he] using h
        cases t with
        | zero => exact ⟨a, by simpa using hd, he⟩
        | succ t' =>
          rw [show j + (t' + 1) = j + 1 + t' by omega]
          exact ih (j + 1) h' t' (by omega)

theorem walk_hit_spec (c : Cfg K) (kd : Nat → Option K) (k : K) :
    ∀ (n j s : Nat), walk c kd k n j = Found.hit s → ∃ a, kd s = some a ∧ c.eq k a = true := by
  intro n
  induction n with
  | zero => intro j s h; simp [walk] at h
  | succ n ih =>
    intro j s h
    cases hd : kd (c.seq k j) with
    | none => simp [walk, hd] at h
    | some a =>
      cases he : c.eq k a with
      | true =>
        have hs : c.seq k j = s := by simpa [walk, hd, he] using h
        exact ⟨a, by rw [← hs]; exact hd, he⟩
      | false => exact ih (j + 1) s (by simpa [walk, hd, he] using h)

/-- Every claimed slot is reached by its key's walk through slots claimed by other keys. -/
def Chain (c : Cfg K) (kd : Nat → Option K) : Prop :=
  ∀ s a, kd s = some a → ∃ i, i < c.cap ∧ c.seq a i = s ∧
    ∀ j, j < i → ∃ b, kd (c.seq a j) = some b ∧ c.eq a b = false

/-- With the chain property, the walk of a key finds the slot of any equal key. -/
theorem class_found (c : Cfg K) (kd : Nat → Option K) (hch : Chain c kd) (k : K) (t : Nat)
    (a : K) (hta : kd t = some a) (hea : c.eq k a = true) :
    walk c kd k c.cap 0 = Found.hit t := by
  obtain ⟨i, hi, hseq, hpre⟩ := hch t a hta
  have hs : ∀ j, c.seq k j = c.seq a j := c.seq_resp k a hea
  have hpre' : ∀ j, j < i → ∃ b, kd (c.seq k (0 + j)) = some b ∧ c.eq k b = false := by
    intro j hj
    obtain ⟨b, hb, hab⟩ := hpre j hj
    refine ⟨b, ?_, ?_⟩
    · rw [Nat.zero_add, hs j]
      exact hb
    · cases h : c.eq k b with
      | false => rfl
      | true =>
        have h1 : c.eq a b = true := c.eq_trans a k b (c.eq_symm k a hea) h
        rw [h1] at hab
        cases hab
  have hhit : ∃ a', kd (c.seq k (0 + i)) = some a' ∧ c.eq k a' = true := by
    refine ⟨a, ?_, hea⟩
    rw [Nat.zero_add, hs i, hseq]
    exact hta
  have := walk_hit c kd k i c.cap 0 hpre' hhit hi
  rw [this, Nat.zero_add, hs i, hseq]

theorem eq_congr (c : Cfg K) {k a : K} (h : c.eq k a = true) (q : K) :
    c.eq a q = c.eq k q := by
  cases h1 : c.eq k q with
  | true => exact c.eq_trans a k q (c.eq_symm k a h) h1
  | false =>
    cases h2 : c.eq a q with
    | false => rfl
    | true =>
      have := c.eq_trans k a q h h2
      rw [h1] at this
      cases this

theorem eq_false_symm (c : Cfg K) {a b : K} (h : c.eq a b = false) : c.eq b a = false := by
  cases h' : c.eq b a with
  | false => rfl
  | true =>
    have := c.eq_symm b a h'
    rw [h] at this
    cases this

/-- If every `s < m` is in `l`, then `l` has at least `m` elements. -/
theorem pigeon : ∀ (m : Nat) (l : List Nat), (∀ s, s < m → s ∈ l) → m ≤ l.length := by
  intro m
  induction m with
  | zero => intro l _; exact Nat.zero_le _
  | succ m ih =>
    intro l h
    have hm : m ∈ l := h m (by omega)
    have h1 : ∀ s, s < m → s ∈ l.erase m := fun s hs =>
      (List.mem_erase_of_ne (by omega : s ≠ m)).2 (h s (by omega))
    have h2 := ih (l.erase m) h1
    have h3 : (l.erase m).length = l.length - 1 := List.length_erase_of_mem hm
    have h4 : 0 < l.length := List.length_pos_of_mem hm
    omega

/-- What holds of the directory after the rows `rs` were inserted in order. -/
structure Inv (c : Cfg K) (d : Dir K R) (rs : List (K × R)) : Prop where
  chain : Chain c (keyAt d)
  uniq : ∀ s t a b, keyAt d s = some a → keyAt d t = some b → c.eq a b = true → s = t
  rows : ∀ s sl, d s = some sl →
    sl.rows = (rs.filter (fun p => c.eq sl.key p.1)).map (fun p => p.2)
  cover : ∀ p, p ∈ rs → ∃ s a, keyAt d s = some a ∧ c.eq p.1 a = true
  occ : ∃ L : List Nat, L.length ≤ rs.length ∧ ∀ s a, keyAt d s = some a → s ∈ L

theorem inv_empty (c : Cfg K) : Inv c (emptyDir : Dir K R) [] := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro s a h
    simp [keyAt, emptyDir] at h
  · intro s t a b h
    simp [keyAt, emptyDir] at h
  · intro s sl h
    simp [emptyDir] at h
  · intro q hq
    simp at hq
  · exact ⟨[], by simp, fun s a h => by simp [keyAt, emptyDir] at h⟩

theorem insertRow_inv (c : Cfg K) (d : Dir K R) (rs : List (K × R)) (p : K × R)
    (hinv : Inv c d rs) (hroom : rs.length < c.cap) :
    Inv c (insertRow c d p) (rs ++ [p]) := by
  cases hw : walk c (keyAt d) p.1 c.cap 0 with
  | full =>
    exfalso
    have hall := walk_full c (keyAt d) p.1 c.cap 0 hw
    obtain ⟨L, hL, hmem⟩ := hinv.occ
    have hcap : c.cap ≤ L.length := by
      apply pigeon
      intro s hs
      obtain ⟨i, hi, hsi⟩ := c.seq_cover p.1 s hs
      obtain ⟨b, hb, _⟩ := hall i hi
      rw [Nat.zero_add, hsi] at hb
      exact hmem s b hb
    omega
  | gap s =>
    obtain ⟨i, hi, hseq, hnone, hpre⟩ := walk_gap c (keyAt d) p.1 c.cap 0 s hw
    have happ : ∀ t, insertRow c d p t
        = if t = s then some (⟨p.1, [p.2]⟩ : Slot K R) else d t := by
      intro t
      simp [insertRow, hw]
    have f1 : ∀ t a, keyAt d t = some a → c.eq p.1 a = false := by
      intro t a hta
      cases h : c.eq p.1 a with
      | false => rfl
      | true =>
        have := class_found c (keyAt d) hinv.chain p.1 t a hta h
        rw [hw] at this
        cases this
    have hkey : ∀ t, keyAt (insertRow c d p) t = if t = s then some p.1 else keyAt d t := by
      intro t
      unfold keyAt
      rw [happ]
      by_cases h : t = s <;> simp [h]
    have hold : ∀ t a, keyAt d t = some a → keyAt (insertRow c d p) t = some a := by
      intro t a hta
      have hts : t ≠ s := by
        intro h
        rw [h, hnone] at hta
        cases hta
      rw [hkey, if_neg hts]
      exact hta
    have hnew : keyAt (insertRow c d p) s = some p.1 := by
      rw [hkey, if_pos rfl]
    refine ⟨?_, ?_, ?_, ?_, ?_⟩
    · intro t a hta
      rw [hkey] at hta
      by_cases hts : t = s
      · rw [if_pos hts] at hta
        have ha : p.1 = a := Option.some.inj hta
        subst ha
        refine ⟨i, hi, by rw [hts]; simpa using hseq, ?_⟩
        intro j hj
        obtain ⟨b, hb, hbe⟩ := hpre j hj
        refine ⟨b, ?_, hbe⟩
        rw [Nat.zero_add] at hb
        exact hold _ _ hb
      · rw [if_neg hts] at hta
        obtain ⟨i', hi', hseq', hpre'⟩ := hinv.chain t a hta
        refine ⟨i', hi', hseq', ?_⟩
        intro j hj
        obtain ⟨b, hb, hbe⟩ := hpre' j hj
        exact ⟨b, hold _ _ hb, hbe⟩
    · intro t1 t2 a b h1 h2 hab
      rw [hkey] at h1 h2
      by_cases e1 : t1 = s <;> by_cases e2 : t2 = s
      · rw [e1, e2]
      · rw [if_pos e1] at h1
        rw [if_neg e2] at h2
        have ha : p.1 = a := Option.some.inj h1
        have hf := f1 t2 b h2
        rw [ha, hab] at hf
        cases hf
      · rw [if_neg e1] at h1
        rw [if_pos e2] at h2
        have hb : p.1 = b := Option.some.inj h2
        have hf := f1 t1 a h1
        have hba : c.eq b a = true := c.eq_symm a b hab
        rw [← hb] at hba
        rw [hba] at hf
        cases hf
      · rw [if_neg e1] at h1
        rw [if_neg e2] at h2
        exact hinv.uniq t1 t2 a b h1 h2 hab
    · intro t sl hsl
      rw [happ] at hsl
      by_cases hts : t = s
      · rw [if_pos hts] at hsl
        have hsl' := Option.some.inj hsl
        subst hsl'
        have hnil : rs.filter (fun q => c.eq p.1 q.1) = [] := by
          apply filter_nil_of_all_false
          intro q hq
          cases h : c.eq p.1 q.1 with
          | false => rfl
          | true =>
            obtain ⟨x, a, hx, hqa⟩ := hinv.cover q hq
            have h3 : c.eq p.1 a = true := c.eq_trans p.1 q.1 a h hqa
            have hf := f1 x a hx
            rw [h3] at hf
            cases hf
        simp [List.filter_append, hnil, c.eq_refl]
      · rw [if_neg hts] at hsl
        have hrows := hinv.rows t sl hsl
        have hka : keyAt d t = some sl.key := by simp [keyAt, hsl]
        have hne : c.eq sl.key p.1 = false := eq_false_symm c (f1 t sl.key hka)
        rw [hrows]
        simp [List.filter_append, hne]
    · intro q hq
      rcases List.mem_append.1 hq with hq | hq
      · obtain ⟨x, a, hx, hqa⟩ := hinv.cover q hq
        exact ⟨x, a, hold x a hx, hqa⟩
      · have hqp : q = p := List.mem_singleton.1 hq
        rw [hqp]
        exact ⟨s, p.1, hnew, c.eq_refl p.1⟩
    · obtain ⟨L, hL, hmem⟩ := hinv.occ
      refine ⟨s :: L, ?_, ?_⟩
      · simp only [List.length_cons, List.length_append, List.length_singleton]
        omega
      · intro t a hta
        rw [hkey] at hta
        by_cases hts : t = s
        · simp [hts]
        · rw [if_neg hts] at hta
          simp [hmem t a hta]
  | hit s =>
    obtain ⟨a0, hka, hea⟩ := walk_hit_spec c (keyAt d) p.1 c.cap 0 s hw
    obtain ⟨sl, hsl⟩ : ∃ sl, d s = some sl := by
      cases h : d s with
      | none => simp [keyAt, h] at hka
      | some sl => exact ⟨sl, rfl⟩
    have hsk : sl.key = a0 := by simpa [keyAt, hsl] using hka
    have hea' : c.eq p.1 sl.key = true := by rw [hsk]; exact hea
    have hsym : c.eq sl.key p.1 = true := c.eq_symm p.1 sl.key hea'
    have happ : ∀ t, insertRow c d p t
        = if t = s then some { sl with rows := sl.rows ++ [p.2] } else d t := by
      intro t
      simp [insertRow, hw, hsl]
    have hkey : ∀ t, keyAt (insertRow c d p) t = keyAt d t := by
      intro t
      unfold keyAt
      rw [happ]
      by_cases h : t = s
      · subst h
        simp [hsl]
      · simp [h]
    have hkd : keyAt (insertRow c d p) = keyAt d := funext hkey
    refine ⟨?_, ?_, ?_, ?_, ?_⟩
    · rw [hkd]
      exact hinv.chain
    · intro t1 t2 a b h1 h2 hab
      rw [hkd] at h1 h2
      exact hinv.uniq t1 t2 a b h1 h2 hab
    · intro t sl' hsl'
      rw [happ] at hsl'
      by_cases hts : t = s
      · rw [if_pos hts] at hsl'
        have e := Option.some.inj hsl'
        subst e
        have hs1 := hinv.rows s sl hsl
        show sl.rows ++ [p.2] = ((rs ++ [p]).filter (fun q => c.eq sl.key q.1)).map (fun q => q.2)
        rw [hs1]
        simp [List.filter_append, hsym]
      · rw [if_neg hts] at hsl'
        have hrows := hinv.rows t sl' hsl'
        have hk' : keyAt d t = some sl'.key := by simp [keyAt, hsl']
        have hks : keyAt d s = some sl.key := by simp [keyAt, hsl]
        have hne : c.eq sl'.key p.1 = false := by
          cases h : c.eq sl'.key p.1 with
          | false => rfl
          | true =>
            have h2 : c.eq sl'.key sl.key = true := c.eq_trans _ _ _ h hea'
            exact absurd (hinv.uniq t s _ _ hk' hks h2) hts
        rw [hrows]
        simp [List.filter_append, hne]
    · intro q hq
      rcases List.mem_append.1 hq with hq | hq
      · obtain ⟨x, a, hx, hqa⟩ := hinv.cover q hq
        exact ⟨x, a, by rw [hkd]; exact hx, hqa⟩
      · have hqp : q = p := List.mem_singleton.1 hq
        rw [hqp]
        exact ⟨s, a0, by rw [hkd]; exact hka, hea⟩
    · obtain ⟨L, hL, hmem⟩ := hinv.occ
      refine ⟨L, ?_, ?_⟩
      · simp only [List.length_append, List.length_singleton]
        omega
      · intro t a hta
        rw [hkd] at hta
        exact hmem t a hta

theorem foldl_inv (c : Cfg K) :
    ∀ (rows rs : List (K × R)) (d : Dir K R), Inv c d rs → rs.length + rows.length < c.cap →
      Inv c (rows.foldl (insertRow c) d) (rs ++ rows) := by
  intro rows
  induction rows with
  | nil =>
    intro rs d h _
    simpa using h
  | cons p ps ih =>
    intro rs d h hroom
    have h1 : Inv c (insertRow c d p) (rs ++ [p]) :=
      insertRow_inv c d rs p h (by simp at hroom; omega)
    have h2 := ih (rs ++ [p]) (insertRow c d p) h1 (by simp at hroom ⊢; omega)
    rw [List.append_assoc] at h2
    exact h2

theorem probe_eq_of_inv (c : Cfg K) (d : Dir K R) (rs : List (K × R)) (hinv : Inv c d rs)
    (k : K) :
    probe c d k = (rs.filter (fun p => c.eq k p.1)).map (fun p => p.2) := by
  by_cases hex : ∃ t a, keyAt d t = some a ∧ c.eq k a = true
  · obtain ⟨t, a, hta, hea⟩ := hex
    have hw := class_found c (keyAt d) hinv.chain k t a hta hea
    obtain ⟨sl, hsl⟩ : ∃ sl, d t = some sl := by
      cases h : d t with
      | none => simp [keyAt, h] at hta
      | some sl => exact ⟨sl, rfl⟩
    have hsk : sl.key = a := by simpa [keyAt, hsl] using hta
    have hprobe : probe c d k = sl.rows := by simp [probe, hw, hsl]
    rw [hprobe, hinv.rows t sl hsl]
    congr 1
    apply List.filter_congr
    intro q _
    show c.eq sl.key q.1 = c.eq k q.1
    rw [hsk]
    exact eq_congr c hea q.1
  · have hnone : ∀ t a, keyAt d t = some a → c.eq k a = false := by
      intro t a hta
      cases h : c.eq k a with
      | false => rfl
      | true => exact (hex ⟨t, a, hta, h⟩).elim
    have hprobe : probe c d k = [] := by
      cases hw : walk c (keyAt d) k c.cap 0 with
      | hit s =>
        obtain ⟨a, ha, he⟩ := walk_hit_spec c (keyAt d) k c.cap 0 s hw
        rw [hnone s a ha] at he
        cases he
      | gap s => simp [probe, hw]
      | full => simp [probe, hw]
    have hfil : rs.filter (fun p => c.eq k p.1) = [] := by
      apply filter_nil_of_all_false
      intro q hq
      cases h : c.eq k q.1 with
      | false => rfl
      | true =>
        obtain ⟨x, a, hx, hqa⟩ := hinv.cover q hq
        have h3 := c.eq_trans k q.1 a h hqa
        rw [hnone x a hx] at h3
        cases h3
    rw [hprobe, hfil]
    rfl

/-- Build the directory from the rows in build order, then probe a key: exactly the build rows
whose key equals it, in build order. -/
theorem build_then_probe_eq_filter (c : Cfg K) (rows : List (K × R))
    (hroom : rows.length < c.cap) (k : K) :
    probe c (build c rows) k = (rows.filter (fun p => c.eq k p.1)).map (fun p => p.2) := by
  have h := foldl_inv c rows [] emptyDir (inv_empty c) (by simpa using hroom)
  simpa [build] using probe_eq_of_inv c _ _ h k

end Directory

end SagaxProofs.JoinTable
