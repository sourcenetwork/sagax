import Std.Tactic.BVDecide

/-!
# UTF-8 Validity Splits at Character Boundaries

Formalizes the once-per-batch string check of `ColumnBatch::check_columns`
(`crates/sagax-data/src/input.rs`): the bytes between the first and last offset of a `Utf8`
column are validated as one run, and every interior offset must not fall on a continuation
byte (`0b10xxxxxx`). Together they make each value between two offsets valid on its own, so no
per-value `from_utf8` is needed.

1. `utf8Valid`: a recognizer for UTF-8 over the four encoding forms (one to four bytes, with the
   exact second-byte ranges that exclude overlong forms, surrogates and code points past
   U+10FFFF), the language `core::str::from_utf8` accepts.
2. `utf8_split_valid`: if `utf8Valid (a ++ b)` and `b` is empty or its first byte is not a
   continuation byte, then `utf8Valid a` and `utf8Valid b`.
3. `utf8_segments_valid`: the corollary for segments joined at character boundaries: when
   every later segment is empty or starts on a non-continuation byte, each segment is valid.
-/

namespace SagaxProofs.Utf8Split

/-- A continuation byte, `0b10xxxxxx`. -/
def isCont (b : UInt8) : Bool := 0x80 ≤ b && b ≤ 0xBF

/-- Sequence length announced by a lead byte; `0` for a byte that starts no character. -/
def seqLen (b : UInt8) : Nat :=
  if b < 0x80 then 1
  else if 0xC2 ≤ b && b ≤ 0xDF then 2
  else if 0xE0 ≤ b && b ≤ 0xEF then 3
  else if 0xF0 ≤ b && b ≤ 0xF4 then 4
  else 0

/-- The second byte's range: the narrower ranges after `E0`, `ED`, `F0` and `F4`. -/
def secondOk (lead : UInt8) (b : UInt8) : Bool :=
  if lead = 0xE0 then 0xA0 ≤ b && b ≤ 0xBF
  else if lead = 0xED then 0x80 ≤ b && b ≤ 0x9F
  else if lead = 0xF0 then 0x90 ≤ b && b ≤ 0xBF
  else if lead = 0xF4 then 0x80 ≤ b && b ≤ 0x8F
  else isCont b

/-- The bytes after the lead byte of one character: all continuation bytes, the second within
its range. -/
def tailOk (lead : UInt8) (t : List UInt8) : Bool :=
  t.all isCont && (match t with | [] => true | b :: _ => secondOk lead b)

/-- The recognizer: the empty list, or one character followed by a valid rest. -/
def utf8Valid : List UInt8 → Bool
  | [] => true
  | b :: rest =>
    seqLen b != 0 && decide (seqLen b - 1 ≤ rest.length)
      && tailOk b (rest.take (seqLen b - 1)) && utf8Valid (rest.drop (seqLen b - 1))
termination_by l => l.length
decreasing_by
  simp only [List.length_drop, List.length_cons]
  omega

theorem secondOk_isCont (lead b : UInt8) (h : secondOk lead b = true) : isCont b = true := by
  simp only [secondOk, isCont] at h ⊢
  bv_decide

theorem tailOk_all (lead : UInt8) (t : List UInt8) (h : tailOk lead t = true) :
    ∀ x ∈ t, isCont x = true := by
  unfold tailOk at h
  simp only [Bool.and_eq_true, List.all_eq_true] at h
  exact h.1

/-- A byte that does not continue a character. -/
def boundary (t : List UInt8) : Prop :=
  t = [] ∨ ∃ b rest, t = b :: rest ∧ isCont b = false

/-- One step of `utf8Valid` on a non-empty list, as an equivalence. -/
theorem utf8Valid_cons (x : UInt8) (r : List UInt8) :
    utf8Valid (x :: r) = true ↔
      (seqLen x ≠ 0 ∧ seqLen x - 1 ≤ r.length ∧ tailOk x (r.take (seqLen x - 1)) = true
        ∧ utf8Valid (r.drop (seqLen x - 1)) = true) := by
  rw [utf8Valid]
  simp only [Bool.and_eq_true, bne_iff_ne, ne_eq, decide_eq_true_eq]
  constructor
  · rintro ⟨⟨⟨h1, h2⟩, h3⟩, h4⟩; exact ⟨h1, h2, h3, h4⟩
  · rintro ⟨h1, h2, h3, h4⟩; exact ⟨⟨⟨h1, h2⟩, h3⟩, h4⟩

theorem utf8_split_valid (a b : List UInt8) (hb : boundary b) (h : utf8Valid (a ++ b) = true) :
    utf8Valid a = true ∧ utf8Valid b = true := by
  have key : ∀ n (a : List UInt8), a.length = n → utf8Valid (a ++ b) = true →
      utf8Valid a = true ∧ utf8Valid b = true := by
    intro n
    induction n using Nat.strongRecOn with
    | _ n ih =>
      intro a hn h
      cases a with
      | nil => exact ⟨by simp [utf8Valid], by simpa using h⟩
      | cons x a' =>
        rw [List.cons_append, utf8Valid_cons] at h
        obtain ⟨h0, hlen, htail, hrest⟩ := h
        by_cases hk : seqLen x - 1 ≤ a'.length
        · rw [List.take_append_of_le_length hk] at htail
          rw [List.drop_append_of_le_length hk] at hrest
          have hlt : (a'.drop (seqLen x - 1)).length < n := by
            simp only [List.length_drop, ← hn, List.length_cons]
            have : seqLen x ≠ 0 := h0
            omega
          obtain ⟨ih1, ih2⟩ := ih _ hlt _ rfl hrest
          exact ⟨(utf8Valid_cons x a').2 ⟨h0, hk, htail, ih1⟩, ih2⟩
        · exfalso
          have hbl : 0 < b.length := by
            simp only [List.length_append] at hlen
            omega
          obtain ⟨y, ys, rfl⟩ : ∃ y ys, b = y :: ys := by
            cases b with
            | nil => simp at hbl
            | cons y ys => exact ⟨y, ys, rfl⟩
          have hall := tailOk_all x _ htail
          have hle : a'.length ≤ seqLen x - 1 := by omega
          rw [List.take_append, List.take_of_length_le hle] at hall
          have hm : y ∈ (y :: ys).take (seqLen x - 1 - a'.length) := by
            obtain ⟨m, hm⟩ : ∃ m, seqLen x - 1 - a'.length = m + 1 := ⟨seqLen x - 1 - a'.length - 1, by omega⟩
            rw [hm]
            simp
          have hy := hall y (List.mem_append_right _ hm)
          rcases hb with hb | ⟨c, rest, hc, hcc⟩
          · simp at hb
          · simp only [List.cons.injEq] at hc
            rw [hc.1] at hy
            rw [hy] at hcc
            exact Bool.noConfusion hcc
  exact key _ a rfl h

theorem boundary_flatten (segs : List (List UInt8)) (hb : ∀ t ∈ segs, boundary t) :
    boundary segs.flatten := by
  induction segs with
  | nil => exact Or.inl rfl
  | cons t rest ih =>
    rcases hb t (by simp) with ht | ⟨c, r, hc, hcc⟩
    · subst ht
      simpa using ih (fun u hu => hb u (by simp [hu]))
    · exact Or.inr ⟨c, r ++ rest.flatten, by simp [hc], hcc⟩

/-- Every segment of a run joined at character boundaries is valid on its own: the first needs
no boundary (it starts the run), each later one is empty or starts on a non-continuation byte. -/
theorem utf8_segments_valid (s : List UInt8) (segs : List (List UInt8))
    (hb : ∀ t ∈ segs, boundary t) (h : utf8Valid (s ++ segs.flatten) = true) :
    utf8Valid s = true ∧ ∀ t ∈ segs, utf8Valid t = true := by
  induction segs generalizing s with
  | nil => exact ⟨by simpa using h, by simp⟩
  | cons t rest ih =>
    rw [List.flatten_cons] at h
    obtain ⟨hs, ht⟩ := utf8_split_valid s (t ++ rest.flatten) (boundary_flatten _ hb) h
    obtain ⟨ht1, hrest⟩ := ih t (fun u hu => hb u (by simp [hu])) ht
    refine ⟨hs, ?_⟩
    intro u hu
    rcases List.mem_cons.1 hu with rfl | hu
    · exact ht1
    · exact hrest u hu

end SagaxProofs.Utf8Split
