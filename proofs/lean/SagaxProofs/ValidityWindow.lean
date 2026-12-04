/-!
# Lent Validity Window Proofs

Formalizes `ValidityBitmap::lend`, `is_valid` and `word` in `crates/sagax-data/src/bitmap.rs`:

1. `bitAt bytes i`: bit `i` of the host bytes, least significant bit first; false past the end.
2. `sliceValidity bytes start len`: the copied form, one bit per row of the window; an empty
   buffer is all valid, as `slice_validity` returns it. A lent window reads an empty buffer as
   all null (`lent_empty_reads_null`), so an empty validity buffer is never lent.
3. `lent_window_eq_slice` (for a non-empty buffer): reading the lent window in place (bit `start + i` of the host bytes)
   is the copied form's bit `i`, for every `start`, `len` and `i < len`. The pointer advance
   by `start / 8` with the bit offset `start % 8` reads the same bit (`lent_advance_eq`).
4. `wordAt bytes off w`: the word read at row word `w`, two little-endian 8-byte loads shifted
   by `off % 8`, bytes past the end read as zero. `wordAt_bits`: bit `j` of it is
   `bitAt bytes (off + 64 * w + j)` for `j < 64`.

Bytes are `List UInt8`; the Rust word reads at most the bytes `bitAt` reads (it loads zeros
past `nbytes`).
-/

namespace SagaxProofs.ValidityWindow

/-- Bit `i` of `bytes`, least significant bit first; false past the end. -/
def bitAt (bytes : List UInt8) (i : Nat) : Bool :=
  (bytes.getD (i / 8) 0).toNat.testBit (i % 8)

/-- The copied window: `len` bits starting at bit `start`, as `slice_validity` builds them. -/
def sliceValidity (bytes : List UInt8) (start len : Nat) : List Bool :=
  if bytes.isEmpty then List.replicate len true
  else (List.range len).map fun i => bitAt bytes (start + i)

/-- The lent window reads bit `start + i` of the host bytes in place. -/
theorem lent_window_eq_slice (bytes : List UInt8) (start len i : Nat) (h : i < len)
    (hb : bytes ≠ []) :
    bitAt bytes (start + i) = (sliceValidity bytes start len).getD i false := by
  have he : bytes.isEmpty = false := by simpa [List.isEmpty_iff] using hb
  simp [sliceValidity, he, List.getD_eq_getElem?_getD, h]

/-- The copied form of an empty buffer is all valid. -/
theorem slice_empty_all_valid (start len i : Nat) (h : i < len) :
    (sliceValidity [] start len).getD i false = true := by
  simp [sliceValidity, List.getD_eq_getElem?_getD, h]

/-- A lent window over no bytes reads every row null, so it differs from the copied form: an
empty validity buffer is never lent. -/
theorem lent_empty_reads_null (start i : Nat) : bitAt [] (start + i) = false := by
  simp [bitAt]

/-- Advancing the byte pointer by `start / 8` and keeping `start % 8` as the bit offset reads
the same bit. -/
theorem lent_advance_eq (bytes : List UInt8) (start i : Nat) :
    bitAt (bytes.drop (start / 8)) (start % 8 + i) = bitAt bytes (start + i) := by
  unfold bitAt
  have h1 : (start % 8 + i) / 8 + start / 8 = (start + i) / 8 := by omega
  have h2 : (start % 8 + i) % 8 = (start + i) % 8 := by omega
  rw [h2, List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD, List.getElem?_drop,
    Nat.add_comm (start / 8), h1]

/-- Little-endian load of `n` bytes at byte `p`, missing bytes zero. -/
def loadLE (bytes : List UInt8) (p : Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => loadLE bytes p n ||| ((bytes.getD (p + n) 0).toNat <<< (8 * n))

theorem loadLE_testBit (bytes : List UInt8) (p : Nat) :
    ∀ n k, (loadLE bytes p n).testBit k = (decide (k < 8 * n) && bitAt bytes (8 * p + k)) := by
  intro n
  induction n with
  | zero => intro k; simp [loadLE]
  | succ n ih =>
    intro k
    simp only [loadLE, Nat.testBit_or, Nat.testBit_shiftLeft, ih]
    by_cases h1 : k < 8 * n
    · simp [h1, show ¬ 8 * n ≤ k by omega, show k < 8 * (n + 1) by omega]
    · have hk : decide (k < 8 * n) = false := by simp [h1]
      have hle : decide (k ≥ 8 * n) = true := decide_eq_true (by omega)
      rw [hk, hle]
      simp only [Bool.false_and, Bool.false_or, Bool.true_and]
      by_cases h2 : k < 8 * (n + 1)
      · have e1 : (8 * p + k) / 8 = p + n := by omega
        have e2 : (8 * p + k) % 8 = k - 8 * n := by omega
        rw [decide_eq_true h2, Bool.true_and]
        unfold bitAt
        rw [e1, e2]
      · have hb : (bytes.getD (p + n) 0).toNat < 2 ^ 8 := (bytes.getD (p + n) 0).toBitVec.isLt
        have hz : (bytes.getD (p + n) 0).toNat.testBit (k - 8 * n) = false :=
          Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hb (Nat.pow_le_pow_right (by omega) (by omega)))
        rw [hz, decide_eq_false h2, Bool.false_and]

/-- The word of row-word `w` for a window starting at bit `off`: two little-endian loads, the
second `8` bytes further, shifted by `off % 8`. -/
def wordAt (bytes : List UInt8) (off w : Nat) : Nat :=
  let p := off / 8 + 8 * w
  let s := off % 8
  (((loadLE bytes p 8) >>> s) ||| ((loadLE bytes (p + 8) 8) <<< (64 - s))) % 2 ^ 64

/-- Bit `j` of the word is row bit `off + 64 * w + j`. -/
theorem wordAt_bits (bytes : List UInt8) (off w j : Nat) (hj : j < 64) :
    (wordAt bytes off w).testBit j = bitAt bytes (off + 64 * w + j) := by
  unfold wordAt
  dsimp only
  rw [Nat.testBit_mod_two_pow, Nat.testBit_or, Nat.testBit_shiftRight, Nat.testBit_shiftLeft,
    loadLE_testBit, loadLE_testBit]
  have hs : off % 8 < 8 := Nat.mod_lt _ (by omega)
  by_cases h1 : off % 8 + j < 64
  · have e : 8 * (off / 8 + 8 * w) + (off % 8 + j) = off + 64 * w + j := by omega
    simp [hj, h1, show ¬ 64 - off % 8 ≤ j by omega, e]
  · have e : 8 * (off / 8 + 8 * w + 8) + (j - (64 - off % 8)) = off + 64 * w + j := by omega
    simp [hj, h1, show 64 - off % 8 ≤ j by omega, show j - (64 - off % 8) < 64 by omega, e]

end SagaxProofs.ValidityWindow
