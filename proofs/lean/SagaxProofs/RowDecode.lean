import SagaxProofs.LayoutRoundtrip
import SagaxProofs.Dfv1Codec
import SagaxProofs.Dfv1Record

/-!
# Row Decode Walk Proofs

Formalizes the one-walk row decode of `crates/sagax-data/src/layout/staged.rs` and `dfv1.rs`
over the record framing of `Dfv1Record.lean`:

1. `decodeFull ws b`: the reference. Frame the whole record (`none` is a miss: the host
   fallback), then give each wanted name its first part.
2. `walkStrict`: match while framing and, once every wanted name is found, only skip. Equal to
   `decodeFull` on every byte list (`walkStrict_eq_decodeFull`).
3. `walkStopRecord`: a walk that also stops framing once every name is found. Equal to
   `decodeFull` on a well-formed record, and when they differ the record frames up to the last
   wanted part and is malformed after it.
4. Matching by bucket: for any bucket function and any part list, a candidate mask plus a
   compare equals matching by name (`matchByBucket_eq_lookupFirst`), and for tagged layouts the
   last occurrence wins (`matchTagByBucket_eq_lookupLast`).
5. The range the walk records for a found part (the value start and end, as `SlotTable` stores
   them) slices the record to that part's value, and the parts found are the reference's
   (`recordedOffset_reframes`, over `walkRecordAt`).

6. Two stages over one walk: the walk records the union of the predicate and output names once;
   the predicate stage reads the first slots and the output stage the rest from the recorded
   ranges, each equal to the reference decode of its own names (`twoStage_eq_union`).

Values are `Dfv1Record.Part`s (name, kind, value bytes); UTF-8 and CBOR of values are not modelled.
-/

namespace SagaxProofs.RowDecode

open SagaxProofs.LayoutRoundtrip
open SagaxProofs.Dfv1Codec
open SagaxProofs.Dfv1Record

/-! ### The reference -/

/-- First part of `ps` named `w`. -/
def lookupFirst (ps : List Part) (w : List UInt8) : Option Part :=
  ps.find? (fun p => p.name == w)

/-- Decode every wanted name from a whole record, or miss on a malformed record. -/
def decodeFull (ws : List (List UInt8)) (b : List UInt8) : Option (List (Option Part)) :=
  (frameRecord b).map (fun ps => ws.map (lookupFirst ps))

/-! ### Matching state -/

/-- One wanted name and the part matched to it so far. -/
abbrev Slots := List (List UInt8 × Option Part)

def initSlots (ws : List (List UInt8)) : Slots := ws.map (fun w => (w, none))

/-- A slot keeps its first match; an open slot takes the part when the names are equal. -/
def stepSlot (p : Part) (s : List UInt8 × Option Part) : List UInt8 × Option Part :=
  match s.2 with
  | some _ => s
  | none => if p.name == s.1 then (s.1, some p) else s

/-- Match one part against every slot. -/
def step (slots : Slots) (p : Part) : Slots := slots.map (stepSlot p)

/-- Every wanted name is matched. -/
def done (slots : Slots) : Bool := slots.all (fun s => s.2.isSome)

/-- Match one part, or only skip it once every name is matched. -/
def stepStop (slots : Slots) (p : Part) : Slots := if done slots then slots else step slots p

theorem stepSlot_of_some (p : Part) (s : List UInt8 × Option Part) (h : s.2.isSome = true) :
    stepSlot p s = s := by
  obtain ⟨n, m⟩ := s
  cases m with
  | none => simp at h
  | some x => simp [stepSlot]

theorem step_of_done (slots : Slots) (p : Part) (h : done slots = true) : step slots p = slots := by
  unfold step
  conv => rhs; rw [← List.map_id slots]
  apply List.map_congr_left
  intro s hs
  unfold done at h
  exact stepSlot_of_some p s ((List.all_eq_true.mp h) s hs)

theorem stepStop_eq_step (slots : Slots) (p : Part) : stepStop slots p = step slots p := by
  unfold stepStop
  by_cases h : done slots = true
  · simp [h, step_of_done slots p h]
  · simp [h]

theorem foldl_step_of_done (ps : List Part) (slots : Slots) (h : done slots = true) :
    ps.foldl step slots = slots := by
  induction ps with
  | nil => rfl
  | cons p ps ih => simp only [List.foldl_cons, step_of_done slots p h, ih]

theorem foldl_stepStop_eq_foldl_step (ps : List Part) (slots : Slots) :
    ps.foldl stepStop slots = ps.foldl step slots := by
  induction ps generalizing slots with
  | nil => rfl
  | cons p ps ih => simp only [List.foldl_cons, stepStop_eq_step, ih]

/-- What a slot holds after the parts `ps`: its match so far, else the first part named for it. -/
theorem foldl_step_snd (ps : List Part) (slots : Slots) :
    (ps.foldl step slots).map Prod.snd =
      slots.map (fun s => match s.2 with
        | some x => some x
        | none => ps.find? (fun p => p.name == s.1)) := by
  induction ps generalizing slots with
  | nil =>
    simp only [List.foldl_nil, List.find?_nil]
    apply List.map_congr_left
    intro s _
    cases s.2 <;> rfl
  | cons p ps ih =>
    simp only [List.foldl_cons, ih, step, List.map_map]
    apply List.map_congr_left
    intro s _
    obtain ⟨n, m⟩ := s
    cases m with
    | some x => simp [stepSlot]
    | none =>
      by_cases hp : (p.name == n) = true
      · simp [stepSlot, hp]
      · simp [stepSlot, hp]

theorem foldl_step_init (ws : List (List UInt8)) (ps : List Part) :
    (ps.foldl step (initSlots ws)).map Prod.snd = ws.map (lookupFirst ps) := by
  rw [foldl_step_snd]
  simp [initSlots, lookupFirst, List.map_map, Function.comp_def]

/-! ### The strict walk -/

/-- Walk `n` parts, folding `f` over each framed part. -/
def walkParts (f : Slots → Part → Slots) :
    Nat → Slots → List UInt8 → Option (Slots × List UInt8)
  | 0, acc, bytes => some (acc, bytes)
  | n + 1, acc, bytes => do
    let (p, rest) ← framePart bytes
    walkParts f n (f acc p) rest

theorem walkParts_eq_frameParts (f : Slots → Part → Slots) (n : Nat) :
    ∀ (acc : Slots) (bytes : List UInt8),
      walkParts f n acc bytes =
        (frameParts n bytes).map (fun r => (r.1.foldl f acc, r.2)) := by
  induction n with
  | zero => intro acc bytes; simp [walkParts, frameParts]
  | succ n ih =>
    intro acc bytes
    simp only [walkParts, frameParts]
    cases h : framePart bytes with
    | none => simp
    | some r =>
      obtain ⟨p, rest⟩ := r
      simp only [bind, Option.bind, ih]
      cases h2 : frameParts n rest with
      | none => simp
      | some r2 => simp

/-- The record walk of the Rust decoder: magic, count, count bound, the parts, and no byte after
the last part. -/
def walkRecord (f : Slots → Part → Slots) (ws : List (List UInt8)) (bytes : List UInt8) :
    Option (List (Option Part)) :=
  match bytes with
  | 0x44 :: 0x46 :: 0x56 :: 0x01 :: afterMagic => do
    let (count, afterCount) ← decodeU32Be afterMagic
    if count.toNat ≤ afterCount.length / 21 then
      let (slots, tail) ← walkParts f count.toNat (initSlots ws) afterCount
      if tail.isEmpty then some (slots.map Prod.snd) else none
    else none
  | _ => none

/-- Match while framing; once every wanted name is found, frame and skip. -/
def walkStrict (ws : List (List UInt8)) (b : List UInt8) : Option (List (Option Part)) :=
  walkRecord stepStop ws b

/-- The strict walk equals the reference decode on every byte list: values, and misses. -/
theorem walkStrict_eq_decodeFull (ws : List (List UInt8)) (b : List UInt8) :
    walkStrict ws b = decodeFull ws b := by
  unfold walkStrict decodeFull walkRecord frameRecord
  split
  · rename_i afterMagic
    cases hc : decodeU32Be afterMagic with
    | none => simp [hc]
    | some r =>
      obtain ⟨count, afterCount⟩ := r
      simp only [hc, bind, Option.bind]
      by_cases hb : count.toNat ≤ afterCount.length / 21
      · simp only [hb, ite_true, walkParts_eq_frameParts]
        cases hf : frameParts count.toNat afterCount with
        | none => simp
        | some r2 =>
          obtain ⟨ps, tail⟩ := r2
          cases tail with
          | nil => simp [foldl_stepStop_eq_foldl_step, foldl_step_init]
          | cons t ts => simp
      · simp [hb]
  · simp

/-! ### The walk that also stops framing -/

/-- Walk `n` parts, but stop framing once every wanted name is matched. -/
def walkStopParts : Nat → Slots → List UInt8 → Option (Slots × List UInt8)
  | 0, acc, bytes => some (acc, bytes)
  | n + 1, acc, bytes =>
    if done acc then some (acc, bytes)
    else do
      let (p, rest) ← framePart bytes
      walkStopParts n (step acc p) rest

/-- A lenient record walk: no frame is read after the last wanted name, and no tail is checked. -/
def walkStopRecord (ws : List (List UInt8)) (bytes : List UInt8) : Option (List (Option Part)) :=
  match bytes with
  | 0x44 :: 0x46 :: 0x56 :: 0x01 :: afterMagic => do
    let (count, afterCount) ← decodeU32Be afterMagic
    if count.toNat ≤ afterCount.length / 21 then
      let (slots, _) ← walkStopParts count.toNat (initSlots ws) afterCount
      some (slots.map Prod.snd)
    else none
  | _ => none

theorem walkStopParts_of_frameParts (n : Nat) :
    ∀ (acc : Slots) (bytes : List UInt8) (ps : List Part) (tail : List UInt8),
      frameParts n bytes = some (ps, tail) →
      ∃ rest, walkStopParts n acc bytes = some (ps.foldl step acc, rest) := by
  induction n with
  | zero =>
    intro acc bytes ps tail h
    simp only [frameParts, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    exact ⟨bytes, by simp [walkStopParts]⟩
  | succ n ih =>
    intro acc bytes ps tail h
    simp only [frameParts] at h
    cases hp : framePart bytes with
    | none => simp [hp] at h
    | some r =>
      obtain ⟨p, rest⟩ := r
      cases hq : frameParts n rest with
      | none => simp [hp, hq, bind, Option.bind] at h
      | some r2 =>
        obtain ⟨ps', tail'⟩ := r2
        simp only [hp, hq, bind, Option.bind, Option.some.injEq, Prod.mk.injEq] at h
        obtain ⟨rfl, rfl⟩ := h
        by_cases hd : done acc = true
        · exact ⟨bytes, by simp [walkStopParts, hd, foldl_step_of_done _ _ hd]⟩
        · obtain ⟨r3, hr3⟩ := ih (step acc p) rest ps' tail' hq
          exact ⟨r3, by simp [walkStopParts, hd, hp, bind, Option.bind, hr3]⟩

/-- On a well-formed record the lenient walk returns what the reference decode returns. -/
theorem walkStop_eq_decodeFull_of_wellFormed (ws : List (List UInt8)) (b : List UInt8)
    (ps : List Part) (h : frameRecord b = some ps) :
    walkStopRecord ws b = some (ws.map (lookupFirst ps)) := by
  unfold frameRecord at h
  split at h
  · rename_i afterMagic
    unfold walkStopRecord
    cases hc : decodeU32Be afterMagic with
    | none => simp [hc] at h
    | some r =>
      obtain ⟨count, afterCount⟩ := r
      simp only [hc, bind, Option.bind] at h ⊢
      by_cases hb : count.toNat ≤ afterCount.length / 21
      · simp only [hb, ite_true] at h ⊢
        cases hf : frameParts count.toNat afterCount with
        | none => simp [hf] at h
        | some r2 =>
          obtain ⟨ps', tail⟩ := r2
          simp only [hf] at h
          cases tail with
          | nil =>
            simp only [List.isEmpty_nil, ite_true, Option.some.injEq] at h
            subst h
            obtain ⟨rest, hr⟩ := walkStopParts_of_frameParts _ (initSlots ws) _ ps' [] hf
            simp [hr, foldl_step_init]
          | cons t ts => simp at h
      · simp [hb] at h
  · simp at h

/-- A walk that stopped framing early read a correctly framed prefix of the parts. -/
theorem walkStopParts_prefix (n : Nat) :
    ∀ (acc : Slots) (bytes : List UInt8) (s : Slots) (t : List UInt8),
      walkStopParts n acc bytes = some (s, t) →
      ∃ k ps, k ≤ n ∧ (k = n ∨ done s = true) ∧
        ∃ tail, frameParts k bytes = some (ps, tail) ∧ s = ps.foldl step acc := by
  induction n with
  | zero =>
    intro acc bytes s t h
    simp only [walkStopParts, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    exact ⟨0, [], Nat.le_refl _, Or.inl rfl, bytes, by simp [frameParts], rfl⟩
  | succ n ih =>
    intro acc bytes s t h
    simp only [walkStopParts] at h
    by_cases hd : done acc = true
    · simp only [hd, ite_true, Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl⟩ := h
      exact ⟨0, [], Nat.zero_le _, Or.inr hd, bytes, by simp [frameParts], rfl⟩
    · simp only [hd, Bool.false_eq_true, ite_false] at h
      cases hp : framePart bytes with
      | none => simp [hp, bind, Option.bind] at h
      | some r =>
        obtain ⟨p, rest⟩ := r
        simp only [hp, bind, Option.bind] at h
        obtain ⟨k, ps, hk, hkd, tail, hf, hs⟩ := ih (step acc p) rest s t h
        refine ⟨k + 1, p :: ps, by omega, ?_, tail, ?_, ?_⟩
        · rcases hkd with h' | h'
          · exact Or.inl (by omega)
          · exact Or.inr h'
        · simp [frameParts, hp, hf, bind, Option.bind]
        · simpa using hs

/-- When the lenient walk and the reference decode differ, the record is malformed (the reference
misses) yet its first `k` parts frame correctly and give the values, and either `k` is every part or
every wanted name is matched after those `k`: the prefix reaches the last wanted name. -/
theorem walkStop_some_decodeFull_none_tail (ws : List (List UInt8)) (b : List UInt8)
    (r : List (Option Part)) (h : walkStopRecord ws b = some r)
    (hn : decodeFull ws b = none) :
    frameRecord b = none ∧
      ∃ afterMagic count afterCount k ps tail,
        b = magic ++ afterMagic ∧ decodeU32Be afterMagic = some (count, afterCount) ∧
        k ≤ count.toNat ∧
        (k = count.toNat ∨ done (ps.foldl step (initSlots ws)) = true) ∧
        frameParts k afterCount = some (ps, tail) ∧
        r = ws.map (lookupFirst ps) := by
  have hf : frameRecord b = none := by simpa [decodeFull] using hn
  refine ⟨hf, ?_⟩
  unfold walkStopRecord at h
  split at h
  · rename_i afterMagic
    cases hc : decodeU32Be afterMagic with
    | none => simp [hc] at h
    | some r0 =>
      obtain ⟨count, afterCount⟩ := r0
      simp only [hc, bind, Option.bind] at h
      by_cases hb : count.toNat ≤ afterCount.length / 21
      · simp only [hb, ite_true] at h
        cases hw : walkStopParts count.toNat (initSlots ws) afterCount with
        | none => simp [hw] at h
        | some r2 =>
          obtain ⟨s, t⟩ := r2
          simp only [hw, Option.some.injEq] at h
          obtain ⟨k, ps, hk, hkd, tail, hfp, hs⟩ := walkStopParts_prefix _ _ _ s t hw
          refine ⟨afterMagic, count, afterCount, k, ps, tail, rfl, hc, hk, ?_, hfp, ?_⟩
          · rcases hkd with h' | h'
            · exact Or.inl h'
            · exact Or.inr (by rw [← hs]; exact h')
          · rw [← h, hs, foldl_step_init]
      · simp [hb] at h
  · simp at h

/-! ### Matching by bucket -/

section Buckets

variable {β : Type} [DecidableEq β]

/-- Wanted indices whose key falls in bucket `b`: the bits of `cand[b]`. -/
def candidates (bk : β → Nat) (ws : List β) (b : Nat) : List Nat :=
  (List.range ws.length).filter (fun i =>
    match ws[i]? with
    | some w => bk w == b
    | none => false)

/-- Wanted indices a part keyed `n` matches: the candidates of its bucket that compare equal. -/
def matchByBucket (bk : β → Nat) (ws : List β) (n : β) : List Nat :=
  (candidates bk ws (bk n)).filter (fun i => ws[i]? == some n)

/-- Wanted indices a part keyed `n` matches by comparing every wanted key. -/
def matchDirect (ws : List β) (n : β) : List Nat :=
  (List.range ws.length).filter (fun i => ws[i]? == some n)

/-- Whatever the bucket function, mask plus compare equals comparing every wanted key. -/
theorem matchByBucket_eq_matchDirect (bk : β → Nat) (ws : List β) (n : β) :
    matchByBucket bk ws n = matchDirect ws n := by
  unfold matchByBucket matchDirect candidates
  rw [List.filter_filter]
  apply List.filter_congr
  intro i _
  cases h : ws[i]? with
  | none => simp
  | some w =>
    by_cases hw : w = n
    · subst hw; simp
    · simp [hw]

theorem mem_matchDirect (ws : List β) (n : β) (i : Nat) (w : β) (hw : ws[i]? = some w) :
    i ∈ matchDirect ws n ↔ w = n := by
  obtain ⟨hi, hwi⟩ := List.getElem?_eq_some_iff.mp hw
  subst hwi
  simp [matchDirect, List.mem_filter, List.mem_range, hi]

theorem find?_congr {α : Type} (f g : α → Bool) (ps : List α) (h : ∀ p ∈ ps, f p = g p) :
    ps.find? f = ps.find? g := by
  induction ps with
  | nil => rfl
  | cons p ps ih =>
    simp only [List.find?_cons, h p (by simp), ih (fun q hq => h q (by simp [hq]))]

/-- First occurrence: for any bucket function and any part list (any order, any duplicates), the
first part whose mask-plus-compare match includes wanted index `i` is the first part named
`ws[i]`. -/
theorem matchByBucket_eq_lookupFirst {α : Type} (key : α → β) (bk : β → Nat) (ws : List β)
    (ps : List α) (i : Nat) (w : β) (hw : ws[i]? = some w) :
    ps.find? (fun p => decide (i ∈ matchByBucket bk ws (key p))) =
      ps.find? (fun p => key p == w) := by
  apply find?_congr
  intro p _
  have hm : i ∈ matchByBucket bk ws (key p) ↔ w = key p := by
    rw [matchByBucket_eq_matchDirect]
    exact mem_matchDirect ws (key p) i w hw
  by_cases hk : key p = w
  · subst hk; simp [hm]
  · have h2 : ¬ w = key p := fun e => hk e.symm
    simp [hm, hk, h2]

/-- Overwrite on every match: the slot ends holding the last matching part. -/
theorem foldl_overwrite {α : Type} (q : α → Bool) (ps : List α) (acc : Option α) :
    ps.foldl (fun a p => if q p then some p else a) acc =
      (match ps.reverse.find? q with | some x => some x | none => acc) := by
  induction ps generalizing acc with
  | nil => simp
  | cons p ps ih =>
    simp only [List.foldl_cons, ih, List.reverse_cons, List.find?_append]
    by_cases hq : q p = true
    · cases ps.reverse.find? q <;> simp [hq]
    · cases ps.reverse.find? q <;> simp [hq]

/-- Last occurrence (tagged layouts): overwriting the slot at every part the mask-plus-compare
matches leaves the last part keyed `ws[i]`, for any bucket function and any part list. -/
theorem matchTagByBucket_eq_lookupLast {α : Type} (key : α → β) (bk : β → Nat) (ws : List β)
    (ps : List α) (i : Nat) (w : β) (hw : ws[i]? = some w) :
    ps.foldl (fun a p => if decide (i ∈ matchByBucket bk ws (key p)) then some p else a) none =
      ps.reverse.find? (fun p => key p == w) := by
  have hq : ∀ p, decide (i ∈ matchByBucket bk ws (key p)) = (key p == w) := by
    intro p
    have hm : i ∈ matchByBucket bk ws (key p) ↔ w = key p := by
      rw [matchByBucket_eq_matchDirect]
      exact mem_matchDirect ws (key p) i w hw
    by_cases hk : key p = w
    · subst hk; simp [hm]
    · have h2 : ¬ w = key p := fun e => hk e.symm
      simp [hm, hk, h2]
  simp only [hq]
  rw [foldl_overwrite]
  cases ps.reverse.find? (fun p => key p == w) <;> rfl

end Buckets

/-! ### Recorded offsets -/

theorem decodeU32Be_suffix (bytes : List UInt8) (v : UInt32) (rest : List UInt8)
    (h : decodeU32Be bytes = some (v, rest)) : ∃ pre, bytes = pre ++ rest := by
  rcases bytes with _ | ⟨b0, _ | ⟨b1, _ | ⟨b2, _ | ⟨b3, r⟩⟩⟩⟩ <;> simp [decodeU32Be] at h
  obtain ⟨_, rfl⟩ := h
  exact ⟨[b0, b1, b2, b3], rfl⟩

theorem decodeU64Be_suffix (bytes : List UInt8) (v : UInt64) (rest : List UInt8)
    (h : decodeU64Be bytes = some (v, rest)) : ∃ pre, bytes = pre ++ rest := by
  rcases bytes with _ | ⟨b0, _ | ⟨b1, _ | ⟨b2, _ | ⟨b3, _ | ⟨b4, _ | ⟨b5, _ | ⟨b6, _ | ⟨b7, r⟩⟩⟩⟩⟩⟩⟩⟩ <;>
    simp [decodeU64Be] at h
  obtain ⟨_, rfl⟩ := h
  exact ⟨[b0, b1, b2, b3, b4, b5, b6, b7], rfl⟩

theorem takeExactBytes_suffix (n : Nat) (xs v rest : List UInt8)
    (h : takeExactBytes n xs = some (v, rest)) : ∃ pre, xs = pre ++ rest := by
  unfold takeExactBytes at h
  split at h
  · simp only [Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨_, rfl⟩ := h
    exact ⟨xs.take n, (List.take_append_drop n xs).symm⟩
  · simp at h

/-- The fields after the optional custom name consume a prefix. -/
theorem tail_suffix (mk : UInt64 → List UInt8 → List UInt8 → Part) (a3 rest : List UInt8) (p : Part)
    (h : (decodeU64Be a3).bind (fun x1 => (decodeU32Be x1.2).bind (fun x2 =>
      (takeExactBytes x2.1.toNat x2.2).bind (fun x3 => (decodeU32Be x3.2).bind (fun x4 =>
      (takeExactBytes x4.1.toNat x4.2).bind (fun x5 =>
        some (mk x1.1 x3.1 x5.1, x5.2)))))) = some (p, rest)) :
    ∃ pre, a3 = pre ++ rest := by
  simp only [Option.bind_eq_some_iff] at h
  obtain ⟨x1, h1, x2, h2, x3, h3, x4, h4, x5, h5, h6⟩ := h
  simp only [Option.some.injEq, Prod.mk.injEq] at h6
  obtain ⟨p1, hp1⟩ := decodeU64Be_suffix _ _ _ h1
  obtain ⟨p2, hp2⟩ := decodeU32Be_suffix _ _ _ h2
  obtain ⟨p3, hp3⟩ := takeExactBytes_suffix _ _ _ _ h3
  obtain ⟨p4, hp4⟩ := decodeU32Be_suffix _ _ _ h4
  obtain ⟨p5, hp5⟩ := takeExactBytes_suffix _ _ _ _ h5
  refine ⟨p1 ++ (p2 ++ (p3 ++ (p4 ++ p5))), ?_⟩
  rw [← h6.2, hp1, hp2, hp3, hp4, hp5]
  simp [List.append_assoc]

/-- A framed part consumes a prefix: what remains is a suffix of the input. -/
theorem framePart_suffix (bytes : List UInt8) (p : Part) (rest : List UInt8)
    (h : framePart bytes = some (p, rest)) : ∃ pre, bytes = pre ++ rest := by
  unfold framePart at h
  simp only [bind, Option.bind_eq_some_iff] at h
  obtain ⟨⟨id, a1⟩, h1, h⟩ := h
  obtain ⟨p1, hp1⟩ := decodeU32Be_suffix _ _ _ h1
  cases a1 with
  | nil => simp at h
  | cons kind a2 =>
    simp only at h
    by_cases hk : kind = kindCustom
    · simp only [hk, ite_true] at h
      cases a2 with
      | nil => simp at h
      | cons c a4 =>
        simp only [Option.bind_eq_some_iff] at h
        obtain ⟨⟨custom, a3⟩, h2, h⟩ := h
        obtain ⟨q, hq⟩ := takeExactBytes_suffix _ _ _ _ h2
        simp only at h
        obtain ⟨t, ht⟩ := tail_suffix (fun prio name val => { id := id, kind := kindCustom, custom := custom, prio := prio, name := name, val := val }) a3 rest p (by simpa [Option.bind_eq_some_iff] using h)
        exact ⟨p1 ++ kind :: c :: q ++ t, by simp [hp1, hq, ht, List.append_assoc]⟩
    · simp only [hk, ite_false] at h
      obtain ⟨t, ht⟩ := tail_suffix (fun prio name val => { id := id, kind := kind, custom := [], prio := prio, name := name, val := val }) a2 rest p h
      exact ⟨p1 ++ kind :: t, by simp [hp1, ht]⟩

/-- Every part the walk frames starts at a suffix of the record: the walk can record a part's
start as the length of the bytes consumed before it. -/
theorem frameParts_suffix (n : Nat) :
    ∀ (bytes : List UInt8) (ps : List Part) (tail : List UInt8),
      frameParts n bytes = some (ps, tail) → ∃ pre, bytes = pre ++ tail := by
  induction n with
  | zero =>
    intro bytes ps tail h
    simp only [frameParts, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨_, rfl⟩ := h
    exact ⟨[], rfl⟩
  | succ n ih =>
    intro bytes ps tail h
    simp only [frameParts] at h
    cases hp : framePart bytes with
    | none => simp [hp] at h
    | some r =>
      obtain ⟨p, rest⟩ := r
      cases hq : frameParts n rest with
      | none => simp [hp, hq, bind, Option.bind] at h
      | some r2 =>
        obtain ⟨ps', tail'⟩ := r2
        simp only [hp, hq, bind, Option.bind, Option.some.injEq, Prod.mk.injEq] at h
        obtain ⟨_, rfl⟩ := h
        obtain ⟨a, ha⟩ := framePart_suffix _ _ _ hp
        obtain ⟨b, hb⟩ := ih _ _ _ hq
        exact ⟨a ++ b, by simp [ha, hb, List.append_assoc]⟩

/-- The bytes of a framed part end with its value, then the remainder. -/
theorem takeExactBytes_eq (n : Nat) (xs v rest : List UInt8)
    (h : takeExactBytes n xs = some (v, rest)) : xs = v ++ rest := by
  unfold takeExactBytes at h
  split at h
  · simp only [Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    exact (List.take_append_drop n xs).symm
  · simp at h

theorem tail_val_suffix (mk : UInt64 → List UInt8 → List UInt8 → Part)
    (hv : ∀ a b c, (mk a b c).val = c) (a3 rest : List UInt8) (p : Part)
    (h : (decodeU64Be a3).bind (fun x1 => (decodeU32Be x1.2).bind (fun x2 =>
      (takeExactBytes x2.1.toNat x2.2).bind (fun x3 => (decodeU32Be x3.2).bind (fun x4 =>
      (takeExactBytes x4.1.toNat x4.2).bind (fun x5 =>
        some (mk x1.1 x3.1 x5.1, x5.2)))))) = some (p, rest)) :
    ∃ pre, a3 = pre ++ p.val ++ rest := by
  simp only [Option.bind_eq_some_iff] at h
  obtain ⟨x1, h1, x2, h2, x3, h3, x4, h4, x5, h5, h6⟩ := h
  simp only [Option.some.injEq, Prod.mk.injEq] at h6
  obtain ⟨p1, hp1⟩ := decodeU64Be_suffix _ _ _ h1
  obtain ⟨p2, hp2⟩ := decodeU32Be_suffix _ _ _ h2
  obtain ⟨p3, hp3⟩ := takeExactBytes_suffix _ _ _ _ h3
  obtain ⟨p4, hp4⟩ := decodeU32Be_suffix _ _ _ h4
  have hp5 := takeExactBytes_eq _ _ _ _ h5
  have hval : p.val = x5.1 := by rw [← h6.1, hv]
  refine ⟨p1 ++ (p2 ++ (p3 ++ p4)), ?_⟩
  rw [hval, ← h6.2, hp1, hp2, hp3, hp4, hp5]
  simp [List.append_assoc]

/-- A framed part ends with its value: the bytes are some prefix, the value, then the remainder. -/
theorem framePart_val_suffix (bytes : List UInt8) (p : Part) (rest : List UInt8)
    (h : framePart bytes = some (p, rest)) : ∃ pre, bytes = pre ++ p.val ++ rest := by
  unfold framePart at h
  simp only [bind, Option.bind_eq_some_iff] at h
  obtain ⟨⟨id, a1⟩, h1, h⟩ := h
  obtain ⟨p1, hp1⟩ := decodeU32Be_suffix _ _ _ h1
  cases a1 with
  | nil => simp at h
  | cons kind a2 =>
    simp only at h
    by_cases hk : kind = kindCustom
    · simp only [hk, ite_true] at h
      cases a2 with
      | nil => simp at h
      | cons c a4 =>
        simp only [Option.bind_eq_some_iff] at h
        obtain ⟨⟨custom, a3⟩, h2, h⟩ := h
        obtain ⟨q, hq⟩ := takeExactBytes_suffix _ _ _ _ h2
        simp only at h
        obtain ⟨t, ht⟩ := tail_val_suffix (fun prio name val => { id := id, kind := kindCustom, custom := custom, prio := prio, name := name, val := val }) (fun _ _ _ => rfl) a3 rest p (by simpa [Option.bind_eq_some_iff] using h)
        exact ⟨p1 ++ kind :: c :: q ++ t, by simp [hp1, hq, ht, List.append_assoc]⟩
    · simp only [hk, ite_false] at h
      obtain ⟨t, ht⟩ := tail_val_suffix (fun prio name val => { id := id, kind := kind, custom := [], prio := prio, name := name, val := val }) (fun _ _ _ => rfl) a2 rest p h
      exact ⟨p1 ++ kind :: t, by simp [hp1, ht, List.append_assoc]⟩

/-! ### The recorded ranges -/

/-- The value range `(start, end)` of part `p`, framed inside the whole record `full` and leaving
`rest`: the offsets `val_start` and `val_end` the Rust walk stores in the slot table. -/
def valueRange (full rest : List UInt8) (p : Part) : Nat × Nat :=
  (full.length - rest.length - p.val.length, full.length - rest.length)

/-- Frame `n` parts of `bytes`, recording each part's value range in the whole record `full`. -/
def walkRanges (full : List UInt8) :
    Nat → List UInt8 → Option (List (Part × Nat × Nat) × List UInt8)
  | 0, bytes => some ([], bytes)
  | n + 1, bytes => do
    let (p, rest) ← framePart bytes
    let (rs, tail) ← walkRanges full n rest
    some ((p, valueRange full rest p) :: rs, tail)

/-- Recording ranges frames the same parts as `frameParts`. -/
theorem walkRanges_parts (full : List UInt8) (n : Nat) :
    ∀ bytes, (walkRanges full n bytes).map (fun r => (r.1.map Prod.fst, r.2)) =
      frameParts n bytes := by
  induction n with
  | zero => intro bytes; simp [walkRanges, frameParts]
  | succ n ih =>
    intro bytes
    simp only [walkRanges, frameParts]
    cases hp : framePart bytes with
    | none => simp
    | some r =>
      obtain ⟨p, rest⟩ := r
      have ih' := ih rest
      cases hq : walkRanges full n rest with
      | none =>
        rw [hq] at ih'
        simp only [Option.map_none] at ih'
        simp only [hp, hq, bind, Option.bind]
        rw [← ih']; rfl
      | some r2 =>
        obtain ⟨rs, tail⟩ := r2
        rw [hq] at ih'
        simp only [Option.map_some] at ih'
        simp only [hp, hq, bind, Option.bind]
        rw [← ih']; rfl

/-- Every recorded range slices the record to the value of its part. -/
theorem walkRanges_slice (full : List UInt8) (n : Nat) :
    ∀ (pre bytes : List UInt8) (rs : List (Part × Nat × Nat)) (tail : List UInt8),
      full = pre ++ bytes → walkRanges full n bytes = some (rs, tail) →
      ∀ x ∈ rs, (full.drop x.2.1).take (x.2.2 - x.2.1) = x.1.val := by
  induction n with
  | zero =>
    intro pre bytes rs tail _ h x hx
    simp only [walkRanges, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, _⟩ := h
    simp at hx
  | succ n ih =>
    intro pre bytes rs tail hfull h x hx
    simp only [walkRanges] at h
    cases hp : framePart bytes with
    | none => simp [hp] at h
    | some r =>
      obtain ⟨p, rest⟩ := r
      cases hq : walkRanges full n rest with
      | none => simp [hp, hq, bind, Option.bind] at h
      | some r2 =>
        obtain ⟨rs', tail'⟩ := r2
        simp only [hp, hq, bind, Option.bind, Option.some.injEq, Prod.mk.injEq] at h
        obtain ⟨rfl, _⟩ := h
        obtain ⟨a, ha⟩ := framePart_val_suffix _ _ _ hp
        simp only [List.mem_cons] at hx
        rcases hx with rfl | hx
        · have hlen : full.length = (pre ++ a).length + p.val.length + rest.length := by
            rw [hfull, ha]; simp only [List.length_append]; omega
          have hs : full.length - rest.length - p.val.length = (pre ++ a).length := by omega
          have hfull' : full = (pre ++ a) ++ (p.val ++ rest) := by
            rw [hfull, ha]; simp [List.append_assoc]
          simp only [valueRange]
          rw [hs, show full.length - rest.length - ((pre ++ a).length) = p.val.length by omega]
          rw [hfull', List.drop_left, List.take_left]
        · refine ih (pre ++ a ++ p.val) rest rs' tail' ?_ hq x hx
          rw [hfull, ha]; simp [List.append_assoc]

/-- A value lookup that keeps the recorded range. -/
def lookupFirstAt (rs : List (Part × Nat × Nat)) (w : List UInt8) : Option (Part × Nat × Nat) :=
  rs.find? (fun x => x.1.name == w)

theorem lookupFirst_map_fst (rs : List (Part × Nat × Nat)) (w : List UInt8) :
    lookupFirst (rs.map Prod.fst) w = (lookupFirstAt rs w).map Prod.fst := by
  simp [lookupFirst, lookupFirstAt, List.find?_map, Function.comp_def]

/-- The record walk that stores, for each wanted name, the first matching part and its value range. -/
def walkRecordAt (ws : List (List UInt8)) (bytes : List UInt8) :
    Option (List (Option (Part × Nat × Nat))) :=
  match bytes with
  | 0x44 :: 0x46 :: 0x56 :: 0x01 :: afterMagic => do
    let (count, afterCount) ← decodeU32Be afterMagic
    if count.toNat ≤ afterCount.length / 21 then
      let (rs, tail) ← walkRanges (0x44 :: 0x46 :: 0x56 :: 0x01 :: afterMagic) count.toNat afterCount
      if tail.isEmpty then some (ws.map (lookupFirstAt rs)) else none
    else none
  | _ => none

/-- The range the walk records for a found part slices the record to that part's value, and the
parts found are the reference decode's: the recorded offset reframes to the part. -/
theorem recordedOffset_reframes (ws : List (List UInt8)) (b : List UInt8)
    (rs : List (Option (Part × Nat × Nat))) (h : walkRecordAt ws b = some rs) :
    decodeFull ws b = some (rs.map (Option.map Prod.fst)) ∧
      ∀ x, some x ∈ rs → (b.drop x.2.1).take (x.2.2 - x.2.1) = x.1.val := by
  unfold walkRecordAt at h
  split at h
  · rename_i afterMagic
    cases hc : decodeU32Be afterMagic with
    | none => simp [hc] at h
    | some r =>
      obtain ⟨count, afterCount⟩ := r
      simp only [hc, bind, Option.bind] at h
      by_cases hb : count.toNat ≤ afterCount.length / 21
      · simp only [hb, ite_true] at h
        cases hw : walkRanges (0x44 :: 0x46 :: 0x56 :: 0x01 :: afterMagic) count.toNat afterCount with
        | none => simp [hw] at h
        | some r2 =>
          obtain ⟨rs0, tail⟩ := r2
          cases tail with
          | cons t ts => simp [hw] at h
          | nil =>
            simp only [hw, List.isEmpty_nil, ite_true, Option.some.injEq] at h
            subst h
            have hparts := walkRanges_parts (0x44 :: 0x46 :: 0x56 :: 0x01 :: afterMagic) count.toNat afterCount
            rw [hw] at hparts
            simp only [Option.map_some] at hparts
            refine ⟨?_, ?_⟩
            · simp only [decodeFull, frameRecord, hc, bind, Option.bind, hb, ite_true, ← hparts]
              simp [List.map_map, Function.comp_def, lookupFirst_map_fst]
            · intro x hx
              obtain ⟨w, _, hw'⟩ := List.mem_map.mp hx
              obtain ⟨q, hq⟩ := decodeU32Be_suffix _ _ _ hc
              exact walkRanges_slice _ _ ([0x44, 0x46, 0x56, 0x01] ++ q) afterCount rs0 []
                (by rw [hq]; simp) hw x (List.mem_of_find?_eq_some hw')
      · simp [hb] at h
  · simp at h

/-! ### Two stages over one walk -/

/-- Decoding the wanted names of both stages is decoding each stage's names from the one framed
record: a record that frames serves every stage, and one that does not is a miss for both. -/
theorem decodeFull_split (wp wo : List (List UInt8)) (b : List UInt8) (L : List (Option Part))
    (h : decodeFull (wp ++ wo) b = some L) :
    decodeFull wp b = some (L.take wp.length) ∧ decodeFull wo b = some (L.drop wp.length) := by
  unfold decodeFull at h ⊢
  cases hf : frameRecord b with
  | none => simp [hf] at h
  | some ps =>
    simp only [hf, Option.map_some, Option.some.injEq] at h ⊢
    subst h
    rw [List.map_append]
    exact ⟨(List.take_left' (by simp)).symm, (List.drop_left' (by simp)).symm⟩

/-- The staged driver: one walk records the union `wp ++ wo`; stage 1 reads the slots of `wp`
and stage 2 the slots of `wo` from the same record, with no second walk. Each stage equals the
reference decode of its own names, the union equals the reference decode of the union, and a
stage-2 value read from its recorded range is the value of the part the reference finds. Fixed
and key layouts are the same statement with positional slots: their walk already stops where the
reference does. -/
theorem twoStage_eq_union (wp wo : List (List UInt8)) (b : List UInt8)
    (rs : List (Option (Part × Nat × Nat))) (h : walkRecordAt (wp ++ wo) b = some rs) :
    decodeFull wp b = some ((rs.map (Option.map Prod.fst)).take wp.length) ∧
    decodeFull wo b = some ((rs.map (Option.map Prod.fst)).drop wp.length) ∧
    decodeFull (wp ++ wo) b = some (rs.map (Option.map Prod.fst)) ∧
    ∀ x, some x ∈ rs.drop wp.length → (b.drop x.2.1).take (x.2.2 - x.2.1) = x.1.val := by
  obtain ⟨hfull, hslice⟩ := recordedOffset_reframes (wp ++ wo) b rs h
  obtain ⟨h1, h2⟩ := decodeFull_split wp wo b _ hfull
  exact ⟨h1, h2, hfull, fun x hx => hslice x (List.mem_of_mem_drop hx)⟩

end SagaxProofs.RowDecode
