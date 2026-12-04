/-!
# String view compare (step 16)

Model of `StringView` compare in `crates/sagax-simd/src/text.rs` (`CmpElem for StringView`) and
`crates/sagax-core/src/vector.rs` (`eq_bytes`, `cmp_bytes`). A value is a list of bytes (`Nat`).
A view holds the length and the first four bytes; the compare decides on those when they differ
and reads the rest of the bytes only when they agree.

- `eq_decomposes`: two values are equal exactly when length, 4-byte head and tail are equal, which
  is the order `eq_bytes` checks them in.
- `lex_append_of_ne`: when two heads of the same length differ, the lexicographic order of the
  whole values is the order of the heads, so the head decides without reading the tail.

The zero-padded head of a value shorter than four bytes is held by the test
`cmp_view_equals_the_bytewise_order` (`crates/sagax-simd/tests/text_tests.rs`), which sweeps
values on both sides of the inline limit and the head width.
-/

namespace SagaxProofs.ViewCompare

/-- Lexicographic order of byte lists (a proper prefix is smaller). -/
def lex : List Nat → List Nat → Ordering
  | [], [] => .eq
  | [], _ :: _ => .lt
  | _ :: _, [] => .gt
  | x :: xs, y :: ys => if x < y then .lt else if x = y then lex xs ys else .gt

/-- Equality of two values is equality of length, head and tail. -/
theorem eq_decomposes (xs ys : List Nat) :
    xs = ys ↔ xs.length = ys.length ∧ xs.take 4 = ys.take 4 ∧ xs.drop 4 = ys.drop 4 := by
  constructor
  · rintro rfl
    exact ⟨rfl, rfl, rfl⟩
  · rintro ⟨_, h1, h2⟩
    rw [← List.take_append_drop 4 xs, ← List.take_append_drop 4 ys, h1, h2]

/-- Heads of one length that differ decide the order of the whole values. -/
theorem lex_append_of_ne :
    ∀ (a b c d : List Nat), a.length = b.length → a ≠ b →
      lex (a ++ c) (b ++ d) = lex a b
  | [], [], _, _, _, hne => absurd rfl hne
  | [], _ :: _, _, _, h, _ => by simp at h
  | _ :: _, [], _, _, h, _ => by simp at h
  | x :: xs, y :: ys, c, d, h, hne => by
    by_cases hxy : x = y
    · subst hxy
      have hne' : xs ≠ ys := fun e => hne (by rw [e])
      have h' : xs.length = ys.length := by simpa using h
      simp [lex, lex_append_of_ne xs ys c d h' hne']
    · simp [lex, hxy]

end SagaxProofs.ViewCompare
