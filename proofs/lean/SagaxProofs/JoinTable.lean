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

4. `join_eq_reference`: the six join kinds (Inner, Left, Right, Full, Semi, Anti) with an ON filter
   that may fail. The table's way of producing the output (candidates from the directory, the
   ON filter over them in batches with the state carried in the cursor, the kind's rule per probe
   row, matched bits for Right and Full, the drain of the rows no pair passed) equals the
   reference definition, an ON error included: `scan_eq_evalOn` (a fold over the candidates is
   the reference's evaluation of the filter on every candidate), `scanBatches_eq_scan` (stopping
   at a full pair buffer or a spent budget and resuming changes nothing), `dirProbe_eq_cands`
   (the directory's rows of a key are the reference's candidates, NULL keys matching nothing),
   `implRow_eq_refRowOf` and `implRows_eq_refRows`. `implRow_short_eq` is the Semi and Anti
   shortcut: leaving a key's rows at the first passing pair gives the same rows when the filter
   cannot fail, which is the only case the code takes it in.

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

/-! ### The six kinds, the ON filter and the drain

The reference joins a probe row with its candidates (the build rows with an equal key, in build
order), evaluates the ON filter on every one of them (an error fails the join), and then by the
kind emits the passing pairs, a padded row when none passed (Left, Full), or the probe row alone
(Semi when one passed, Anti when none did). Right and Full then emit the build rows no pair passed,
in build order, with no left side. -/

section Kinds

variable {K A B : Type}

/-- The six join kinds. -/
inductive Kind where
  | inner | left | right | full | semi | anti

/-- Whether the kind keeps every build row and marks the ones a pair passed (Right and Full). -/
def Kind.marks : Kind → Bool
  | Kind.right => true
  | Kind.full => true
  | _ => false

/-- A build row: its number in build order, its key (`none` for NULL) and its values. -/
structure BRow (K B : Type) where
  idx : Nat
  key : Option K
  val : B

/-- An output row: the left row and the build row's values, either absent (a padded row has no
right side, an unmatched build row no left side, a Semi or Anti row only the left one). -/
abbrev Out (A B : Type) := Option A × Option B

/-- The reference's candidates of a probe key: the build rows with an equal key, in build order.
A NULL key equals nothing, on either side. -/
def cands (eq : K → K → Bool) (rows : List (BRow K B)) (k : Option K) : List (BRow K B) :=
  rows.filter (fun r => keyEq eq k r.key)

/-- The ON filter on the candidates in order, as the reference does: the passing ones, or an error
(`none`) when the filter fails on any candidate. `on` returns `none` for an error, `some true` for
a pass; `some false` (false or NULL) does not pass. -/
def evalOn (on : A → B → Option Bool) (l : A) : List (BRow K B) → Option (List (BRow K B))
  | [] => some []
  | r :: rs =>
    match on l r.val with
    | none => none
    | some true => (evalOn on l rs).map (fun ps => r :: ps)
    | some false => evalOn on l rs

/-- What a probe row emits for its passing candidates `ps`, by the reference's rule for the kind. -/
def refOut (kind : Kind) (l : A) (ps : List (BRow K B)) : List (Out A B) :=
  match kind with
  | Kind.inner => ps.map (fun r => (some l, some r.val))
  | Kind.right => ps.map (fun r => (some l, some r.val))
  | Kind.left => if ps.isEmpty then [(some l, none)] else ps.map (fun r => (some l, some r.val))
  | Kind.full => if ps.isEmpty then [(some l, none)] else ps.map (fun r => (some l, some r.val))
  | Kind.semi => if ps.isEmpty then [] else [(some l, none)]
  | Kind.anti => if ps.isEmpty then [(some l, none)] else []

/-- The reference's result for one probe row with candidates `cs`: its output rows and the build
rows (by number) a pair passed, or an error. -/
def refRowOf (kind : Kind) (on : A → B → Option Bool) (l : A) (cs : List (BRow K B)) :
    Option (List (Out A B) × List Nat) :=
  (evalOn on l cs).map (fun ps => (refOut kind l ps, ps.map (fun r => r.idx)))

/-- The reference join of the probe rows in order: each row's output, then the marks of all rows
(a build row a pair passed). -/
def refRows (eq : K → K → Bool) (rows : List (BRow K B)) (kind : Kind)
    (on : A → B → Option Bool) :
    List (Option K × A) → Option (List (Out A B) × List Nat)
  | [] => some ([], [])
  | (k, l) :: rest =>
    match refRowOf kind on l (cands eq rows k) with
    | none => none
    | some (o1, m1) =>
      match refRows eq rows kind on rest with
      | none => none
      | some (o2, m2) => some (o1 ++ o2, m1 ++ m2)

/-- Right and Full: the build rows with no mark, in build order, with no left side. Reading the
matched bit of each row in page order is this filter. -/
def drain (kind : Kind) (rows : List (BRow K B)) (m : List Nat) : List (Out A B) :=
  if kind.marks then
    (rows.filter (fun r => !(m.contains r.idx))).map (fun r => (none, some r.val))
  else []

/-- The reference join: the probe rows' outputs, then the drain. -/
def refJoin (eq : K → K → Bool) (rows : List (BRow K B)) (kind : Kind)
    (on : A → B → Option Bool) (lefts : List (Option K × A)) : Option (List (Out A B)) :=
  (refRows eq rows kind on lefts).map (fun p => p.1 ++ drain kind rows p.2)

/-! #### What the table computes -/

/-- The state of a probe row between calls (`ProbeCursor.matched_any`), with the rows it has
emitted and the build rows it has marked. -/
structure RowSt (A B : Type) where
  any : Bool
  out : List (Out A B)
  marks : List Nat

def RowSt.init : RowSt A B := ⟨false, [], []⟩

/-- The rows a passing pair adds for the kind: the pair for Inner, Left, Right and Full, nothing
for Semi and Anti (they emit the probe row alone, when the row is decided). -/
def pairOut (kind : Kind) (l : A) (r : BRow K B) : List (Out A B) :=
  match kind with
  | Kind.semi => []
  | Kind.anti => []
  | _ => [(some l, some r.val)]

/-- The pairs of the passing candidates `ps`. -/
def pairs (kind : Kind) (l : A) (ps : List (BRow K B)) : List (Out A B) :=
  match kind with
  | Kind.semi => []
  | Kind.anti => []
  | _ => ps.map (fun r => (some l, some r.val))

theorem pairs_cons (kind : Kind) (l : A) (r : BRow K B) (ps : List (BRow K B)) :
    pairs kind l (r :: ps) = pairOut kind l r ++ pairs kind l ps := by
  cases kind <;> simp [pairs, pairOut]

/-- One candidate: the filter's error fails the row; a pass sets the state's flag, adds the pair
and marks the build row. -/
def step (kind : Kind) (on : A → B → Option Bool) (l : A) (s : RowSt A B) (r : BRow K B) :
    Option (RowSt A B) :=
  match on l r.val with
  | none => none
  | some false => some s
  | some true =>
    some { any := true, out := s.out ++ pairOut kind l r, marks := s.marks ++ [r.idx] }

/-- The candidates of one call in order. With `short`, a row already decided stops taking
candidates (the Semi and Anti shortcut). -/
def scan (short : Bool) (kind : Kind) (on : A → B → Option Bool) (l : A) :
    RowSt A B → List (BRow K B) → Option (RowSt A B)
  | s, [] => some s
  | s, r :: rs =>
    if short && s.any then some s
    else
      match step kind on l s r with
      | none => none
      | some s' => scan short kind on l s' rs

/-- The calls of one probe row: each takes a batch of its candidates, the state carried between
them in the cursor. -/
def scanBatches (short : Bool) (kind : Kind) (on : A → B → Option Bool) (l : A) :
    RowSt A B → List (List (BRow K B)) → Option (RowSt A B)
  | s, [] => some s
  | s, b :: bs =>
    match scan short kind on l s b with
    | none => none
    | some s' => scanBatches short kind on l s' bs

/-- What the kind adds when the row's candidates are done. -/
def finish (kind : Kind) (l : A) (present : Bool) (out : List (Out A B)) : List (Out A B) :=
  match kind with
  | Kind.inner => out
  | Kind.right => out
  | Kind.left => if present then out else out ++ [(some l, none)]
  | Kind.full => if present then out else out ++ [(some l, none)]
  | Kind.semi => if present then out ++ [(some l, none)] else out
  | Kind.anti => if present then out else out ++ [(some l, none)]

/-- The table's result for one probe row whose candidates arrive in the batches `bs`. -/
def implRow (short : Bool) (kind : Kind) (on : A → B → Option Bool) (l : A)
    (bs : List (List (BRow K B))) : Option (List (Out A B) × List Nat) :=
  (scanBatches short kind on l RowSt.init bs).map (fun s => (finish kind l s.any s.out, s.marks))

theorem scan_stopped (short : Bool) (kind : Kind) (on : A → B → Option Bool) (l : A)
    (s : RowSt A B) (h : (short && s.any) = true) :
    ∀ cs : List (BRow K B), scan short kind on l s cs = some s
  | [] => by simp [scan]
  | r :: rs => by simp [scan, h]

/-- Splitting a probe row's candidates between calls changes nothing: the state carried by the
cursor is all that a call needs. -/
theorem scan_append (short : Bool) (kind : Kind) (on : A → B → Option Bool) (l : A) :
    ∀ (xs ys : List (BRow K B)) (s : RowSt A B),
      scan short kind on l s (xs ++ ys) =
        (scan short kind on l s xs).bind (fun s' => scan short kind on l s' ys)
  | [], ys, s => by simp [scan]
  | x :: xs, ys, s => by
    by_cases hc : (short && s.any) = true
    · simp [scan, hc, scan_stopped short kind on l s hc]
    · cases h : step kind on l s x with
      | none => simp [scan, hc, h]
      | some s' => simp [scan, hc, h, scan_append short kind on l xs ys s']

theorem scanBatches_eq_scan (short : Bool) (kind : Kind) (on : A → B → Option Bool) (l : A) :
    ∀ (bs : List (List (BRow K B))) (s : RowSt A B),
      scanBatches short kind on l s bs = scan short kind on l s bs.flatten
  | [], s => by simp [scanBatches, scan]
  | b :: bs, s => by
    simp only [scanBatches, List.flatten_cons]
    rw [scan_append]
    cases h : scan short kind on l s b with
    | none => simp
    | some s' => simp [scanBatches_eq_scan short kind on l bs s']

/-- Taking every candidate through the state is the reference's evaluation of the filter on every
candidate: the same passing rows, the same error. -/
theorem scan_eq_evalOn (kind : Kind) (on : A → B → Option Bool) (l : A) :
    ∀ (cs : List (BRow K B)) (s : RowSt A B),
      scan false kind on l s cs = (evalOn on l cs).map (fun ps =>
        ({ any := s.any || !ps.isEmpty,
           out := s.out ++ pairs kind l ps,
           marks := s.marks ++ ps.map (fun r => r.idx) } : RowSt A B))
  | [], s => by cases s; cases kind <;> simp [scan, evalOn, pairs]
  | r :: rs, s => by
    cases h : on l r.val with
    | none => simp [scan, evalOn, step, h]
    | some b =>
      cases b with
      | false => simp [scan, evalOn, step, h, scan_eq_evalOn kind on l rs s]
      | true =>
        have ih := scan_eq_evalOn kind on l rs
          { any := true, out := s.out ++ pairOut kind l r, marks := s.marks ++ [r.idx] }
        cases he : evalOn on l rs with
        | none => simp [scan, evalOn, step, h, ih, he]
        | some ps => simp [scan, evalOn, step, h, ih, he, pairs_cons, List.append_assoc]

/-- The table's row equals the reference's for any split of the candidates into calls. -/
theorem implRow_eq_refRowOf (kind : Kind) (on : A → B → Option Bool) (l : A)
    (cs : List (BRow K B)) (bs : List (List (BRow K B))) (hbs : bs.flatten = cs) :
    implRow false kind on l bs = refRowOf kind on l cs := by
  unfold implRow refRowOf
  rw [scanBatches_eq_scan, hbs, scan_eq_evalOn]
  cases he : evalOn on l cs with
  | none => simp
  | some ps =>
    cases kind <;> cases ps <;> simp [finish, refOut, pairs, RowSt.init]

/-! #### The Semi and Anti shortcut -/

/-- Whether a candidate passes the filter. -/
def passes (on : A → B → Option Bool) (l : A) (r : BRow K B) : Bool :=
  match on l r.val with
  | some true => true
  | _ => false

theorem evalOn_total (on : A → B → Option Bool) (l : A) (htot : ∀ a b, on a b ≠ none) :
    ∀ cs : List (BRow K B), evalOn on l cs = some (cs.filter (passes on l))
  | [] => rfl
  | r :: rs => by
    cases hb : on l r.val with
    | none => exact absurd hb (htot l r.val)
    | some b =>
      cases b <;> simp [evalOn, hb, passes, List.filter_cons, evalOn_total on l htot rs]

theorem filter_isEmpty {α : Type} (p : α → Bool) :
    ∀ cs : List α, (cs.filter p).isEmpty = !(cs.any p)
  | [] => rfl
  | a :: as => by
    cases h : p a <;> simp [List.filter_cons, h, filter_isEmpty p as]

/-- With a filter that cannot fail, a Semi or Anti row that stops at its first passing candidate
has the flag the full evaluation has, and the rows it had (it adds no pair). -/
theorem scan_short_any (kind : Kind) (hk : kind = Kind.semi ∨ kind = Kind.anti)
    (on : A → B → Option Bool) (l : A) (htot : ∀ a b, on a b ≠ none) :
    ∀ (cs : List (BRow K B)) (s : RowSt A B), ∃ t : RowSt A B,
      scan true kind on l s cs = some t ∧ t.any = (s.any || cs.any (passes on l)) ∧ t.out = s.out
  | [], s => ⟨s, by simp [scan], by simp, rfl⟩
  | r :: rs, s => by
    by_cases hc : s.any = true
    · exact ⟨s, by simp [scan, hc], by simp [hc], rfl⟩
    · have hf : s.any = false := by simpa using hc
      cases hb : on l r.val with
      | none => exact absurd hb (htot l r.val)
      | some b =>
        cases b with
        | false =>
          obtain ⟨t, ht, h1, h2⟩ := scan_short_any kind hk on l htot rs s
          refine ⟨t, ?_, ?_, h2⟩
          · simp [scan, hf, step, hb, ht]
          · simp [h1, hf, passes, hb]
        | true =>
          have hp : pairOut kind l r = [] := by rcases hk with rfl | rfl <;> rfl
          obtain ⟨t, ht, h1, h2⟩ := scan_short_any kind hk on l htot rs
            { any := true, out := s.out ++ pairOut kind l r, marks := s.marks ++ [r.idx] }
          refine ⟨t, ?_, ?_, ?_⟩
          · simp [scan, hf, step, hb, ht]
          · simp [h1, passes, hb]
          · simp [h2, hp]

/-- Stopping at the first passing pair emits what the full evaluation emits, when the filter
cannot fail (the code takes the shortcut in no other case). -/
theorem implRow_short_eq (kind : Kind) (hk : kind = Kind.semi ∨ kind = Kind.anti)
    (on : A → B → Option Bool) (l : A) (htot : ∀ a b, on a b ≠ none)
    (cs : List (BRow K B)) (bs : List (List (BRow K B))) (hbs : bs.flatten = cs) :
    (implRow true kind on l bs).map Prod.fst = (refRowOf kind on l cs).map Prod.fst := by
  obtain ⟨t, ht, h1, h2⟩ := scan_short_any kind hk on l htot cs RowSt.init
  unfold implRow refRowOf
  rw [scanBatches_eq_scan, hbs, ht, evalOn_total on l htot cs]
  rcases hk with rfl | rfl <;>
  · simp only [Option.map, refOut, finish, filter_isEmpty, h1, h2, RowSt.init, Bool.false_or]
    cases cs.any (passes on l) <;> simp

/-! #### The whole join -/

/-- The build rows that are in the directory: those with a key, each with it. -/
def dirRows : List (BRow K B) → List (K × BRow K B)
  | [] => []
  | r :: rs =>
    match r.key with
    | none => dirRows rs
    | some k => (k, r) :: dirRows rs

/-- The directory's rows of a key: nothing for a NULL probe key, else the key's slot of the
directory built over the keyed build rows. -/
def dirProbe (c : Cfg K) (rows : List (BRow K B)) : Option K → List (BRow K B)
  | none => []
  | some k => probe c (build c (dirRows rows)) k

theorem dir_cands_eq (eq : K → K → Bool) (k : K) :
    ∀ rows : List (BRow K B),
      ((dirRows rows).filter (fun p => eq k p.1)).map (fun p => p.2) =
        rows.filter (fun r => keyEq eq (some k) r.key)
  | [] => rfl
  | r :: rs => by
    have ih := dir_cands_eq eq k rs
    cases hk : r.key with
    | none => simp [dirRows, hk, keyEq, List.filter_cons, ih]
    | some k' =>
      cases he : eq k k' <;> simp [dirRows, hk, keyEq, he, List.filter_cons, ih]

/-- The directory's rows of a key are the reference's candidates: the keyed build rows with an
equal key in build order, nothing for a NULL probe key, a NULL build key never among them. -/
theorem dirProbe_eq_cands (c : Cfg K) (rows : List (BRow K B))
    (hroom : (dirRows rows).length < c.cap) (k : Option K) :
    dirProbe c rows k = cands c.eq rows k := by
  cases k with
  | none =>
    unfold dirProbe cands
    exact (filter_nil_of_all_false _ rows (fun r _ => (null_key_never_matches c.eq r.key).1)).symm
  | some k =>
    unfold dirProbe cands
    show probe c (build c (dirRows rows)) k = _
    rw [build_then_probe_eq_filter c (dirRows rows) hroom k]
    exact dir_cands_eq c.eq k rows

/-- The table's join of the probe rows in order, each row's candidates taken from the directory
and split into calls by `split`. -/
def implRows (c : Cfg K) (rows : List (BRow K B)) (kind : Kind) (on : A → B → Option Bool)
    (split : Option K → A → List (List (BRow K B))) :
    List (Option K × A) → Option (List (Out A B) × List Nat)
  | [] => some ([], [])
  | (k, l) :: rest =>
    match implRow false kind on l (split k l) with
    | none => none
    | some (o1, m1) =>
      match implRows c rows kind on split rest with
      | none => none
      | some (o2, m2) => some (o1 ++ o2, m1 ++ m2)

theorem implRows_eq_refRows (c : Cfg K) (rows : List (BRow K B)) (kind : Kind)
    (on : A → B → Option Bool) (split : Option K → A → List (List (BRow K B)))
    (hsplit : ∀ k l, (split k l).flatten = cands c.eq rows k) :
    ∀ lefts : List (Option K × A),
      implRows c rows kind on split lefts = refRows c.eq rows kind on lefts
  | [] => rfl
  | (k, l) :: rest => by
    have hrow := implRow_eq_refRowOf kind on l (cands c.eq rows k) (split k l) (hsplit k l)
    simp only [implRows, refRows, hrow, implRows_eq_refRows c rows kind on split hsplit rest]

/-- The table's join equals the reference's, for each of the six kinds, with an ON filter that may
fail: probing the directory, the filter over the candidates in any split into calls, the kind's
rule per probe row, the marks and the drain. -/
theorem join_eq_reference (c : Cfg K) (rows : List (BRow K B))
    (hroom : (dirRows rows).length < c.cap) (kind : Kind) (on : A → B → Option Bool)
    (split : Option K → A → List (List (BRow K B)))
    (hsplit : ∀ k l, (split k l).flatten = dirProbe c rows k)
    (lefts : List (Option K × A)) :
    (implRows c rows kind on split lefts).map (fun p => p.1 ++ drain kind rows p.2) =
      refJoin c.eq rows kind on lefts := by
  have h : ∀ k l, (split k l).flatten = cands c.eq rows k :=
    fun k l => (hsplit k l).trans (dirProbe_eq_cands c rows hroom k)
  unfold refJoin
  rw [implRows_eq_refRows c rows kind on split h lefts]

end Kinds

/-! ### Spill

A spilled join cuts the build side into segments (R0 first, then each partition) and joins each
with the probe rows that can match it, writing the passing pairs to a run per pass. Two facts
make the output equal the reference. `segments_eq_reference`: the matches of a probe key are the
matches of each segment, concatenated in plan order, because the matches of a split list are the
concatenation of the matches of its parts. `merge_sorted_runs_eq`: merging two runs of records
keyed by probe arrival, the first run's record first on a tie, gives a run ordered by arrival that
holds, for each arrival, the first run's records and then the second's. The runs of a probe
partition are in pass order, so merging them two at a time in order (the code merges `fan` at a
time, the same fold) restores, per probe row, the build order of the reference. -/

/-- The matches of a probe key over the build rows are the matches over each segment of a split of
the rows, in plan order. -/
theorem segments_eq_reference {K R : Type} (eq : K → K → Bool)
    (segs : List (List (Option K × R))) (rows : List (Option K × R))
    (hsplit : segs.flatten = rows) (k : Option K) :
    (segs.map (fun s => refMatches eq s k)).flatten = refMatches eq rows k := by
  subst hsplit
  induction segs with
  | nil => simp [refMatches]
  | cons s rest ih =>
    simp only [List.map_cons, List.flatten_cons, ih]
    unfold refMatches
    simp [List.filter_append, List.map_append]

/-- Merge two runs of records by probe arrival; on a tie the first run's record goes first. -/
def merge2 {α : Type} : List (Nat × α) → List (Nat × α) → List (Nat × α)
  | [], b => b
  | x :: xs, [] => x :: xs
  | x :: xs, y :: ys =>
    if x.1 ≤ y.1 then x :: merge2 xs (y :: ys) else y :: merge2 (x :: xs) ys
termination_by a b => a.length + b.length

/-- A run is ordered by probe arrival. -/
def ArrSorted {α : Type} (l : List (Nat × α)) : Prop := l.Pairwise (fun x y => x.1 ≤ y.1)

theorem mem_merge2 {α : Type} (r : Nat × α) :
    ∀ (a b : List (Nat × α)), r ∈ merge2 a b → r ∈ a ∨ r ∈ b
  | [], b, h => Or.inr (by simpa [merge2] using h)
  | x :: xs, [], h => Or.inl (by simpa [merge2] using h)
  | x :: xs, y :: ys, h => by
    by_cases hle : x.1 ≤ y.1
    · rw [merge2, if_pos hle, List.mem_cons] at h
      rcases h with rfl | h
      · exact Or.inl (by simp)
      · rcases mem_merge2 r xs (y :: ys) h with h | h
        · exact Or.inl (by simp [h])
        · exact Or.inr h
    · rw [merge2, if_neg hle, List.mem_cons] at h
      rcases h with rfl | h
      · exact Or.inr (by simp)
      · rcases mem_merge2 r (x :: xs) ys h with h | h
        · exact Or.inl h
        · exact Or.inr (by simp [h])
termination_by a b _ => a.length + b.length

theorem merge2_sorted {α : Type} :
    ∀ (a b : List (Nat × α)), ArrSorted a → ArrSorted b → ArrSorted (merge2 a b)
  | [], b, _, hb => by simpa [merge2] using hb
  | x :: xs, [], ha, _ => by simpa [merge2] using ha
  | x :: xs, y :: ys, ha, hb => by
    unfold ArrSorted at *
    obtain ⟨hx, hxs⟩ := List.pairwise_cons.mp ha
    obtain ⟨hy, hys⟩ := List.pairwise_cons.mp hb
    by_cases hle : x.1 ≤ y.1
    · rw [merge2, if_pos hle]
      refine List.pairwise_cons.mpr ⟨fun r hr => ?_, merge2_sorted xs (y :: ys) hxs hb⟩
      rcases mem_merge2 r xs (y :: ys) hr with h | h
      · exact hx r h
      · rcases List.mem_cons.mp h with rfl | h
        · exact hle
        · exact Nat.le_trans hle (hy r h)
    · rw [merge2, if_neg hle]
      refine List.pairwise_cons.mpr ⟨fun r hr => ?_, merge2_sorted (x :: xs) ys ha hys⟩
      rcases mem_merge2 r (x :: xs) ys hr with h | h
      · rcases List.mem_cons.mp h with rfl | h
        · exact Nat.le_of_lt (Nat.not_le.mp hle)
        · exact Nat.le_trans (Nat.le_of_lt (Nat.not_le.mp hle)) (hx r h)
      · exact hy r h
termination_by a b _ _ => a.length + b.length

/-- For each arrival, the merged run holds the first run's records with it, then the second's. -/
theorem merge2_filter {α : Type} (i : Nat) :
    ∀ (a b : List (Nat × α)), ArrSorted a →
      (merge2 a b).filter (fun r => r.1 = i) =
        a.filter (fun r => r.1 = i) ++ b.filter (fun r => r.1 = i)
  | [], b, _ => by simp [merge2]
  | x :: xs, [], _ => by simp [merge2]
  | x :: xs, y :: ys, ha => by
    unfold ArrSorted at ha
    obtain ⟨hx, hxs⟩ := List.pairwise_cons.mp ha
    by_cases hle : x.1 ≤ y.1
    · have ih := merge2_filter i xs (y :: ys) hxs
      rw [merge2, if_pos hle, List.filter_cons, ih]
      by_cases hxi : x.1 = i <;> simp [hxi, List.filter_cons]
    · have ih := merge2_filter i (x :: xs) ys ha
      have hlt : y.1 < x.1 := Nat.not_le.mp hle
      have hF : y.1 = i → (x :: xs).filter (fun r => r.1 = i) = [] := by
        intro hyi
        apply List.filter_eq_nil_iff.mpr
        intro r hr
        rcases List.mem_cons.mp hr with rfl | h
        · simp; omega
        · simp; have := hx r h; omega
      rw [merge2, if_neg hle, List.filter_cons, ih]
      by_cases hyi : y.1 = i
      · rw [hF hyi]; simp [hyi, List.filter_cons]
      · simp [hyi, List.filter_cons]
termination_by a b _ => a.length + b.length

/-- Merging two runs ordered by probe arrival gives a run ordered by probe arrival that holds, for
each arrival, the first run's records and then the second's: the build order of the reference. -/
theorem merge_sorted_runs_eq {α : Type} (a b : List (Nat × α)) (ha : ArrSorted a)
    (hb : ArrSorted b) :
    ArrSorted (merge2 a b) ∧
      ∀ i, (merge2 a b).filter (fun r => r.1 = i) =
        a.filter (fun r => r.1 = i) ++ b.filter (fun r => r.1 = i) :=
  ⟨merge2_sorted a b ha hb, fun i => merge2_filter i a b ha⟩

end SagaxProofs.JoinTable
