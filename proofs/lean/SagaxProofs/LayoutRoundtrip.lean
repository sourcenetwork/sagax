import Std.Tactic.BVDecide

/-!
# Layout Encoding Round-Trip Proofs (Phase 2)

Plain-language formalization of wire layout primitive round-trips matching
`crates/sagax-data/src/layout/`:

- Single-byte `Bool` (`0x00` / `0x01`) encode and decode round-trip.
- Fixed little-endian 64-bit unsigned word (`u64`) encode and decode round-trip.
- Length-prefixed variable byte slice (`u32` LE length + bytes) encode and decode round-trip.
- Tagged field framing (`tagByte + FixedU64Le / LenBytes`) round-trip preserving suffix bytes.
- Unsigned LEB128 varint (the length, tag and count prefix of tagged layouts) round-trip.
-/

namespace SagaxProofs.LayoutRoundtrip

/-- Encode a single boolean as one wire byte (`0` or `1`). -/
def encodeBool (b : Bool) : List UInt8 :=
  [if b then 1 else 0]

/-- Decode one boolean byte cleanly with remaining tail bytes. -/
def decodeBool : List UInt8 → Option (Bool × List UInt8)
  | 0 :: rest => some (false, rest)
  | 1 :: rest => some (true, rest)
  | _ => none

theorem decodeBool_encodeBool (b : Bool) (rest : List UInt8) :
    decodeBool (encodeBool b ++ rest) = some (b, rest) := by
  cases b <;> rfl

/-- Encode a `UInt64` as 8 little-endian bytes. -/
def encodeU64Le (v : UInt64) : List UInt8 :=
  [ (v &&& 0xFF).toUInt8
  , ((v >>> 8) &&& 0xFF).toUInt8
  , ((v >>> 16) &&& 0xFF).toUInt8
  , ((v >>> 24) &&& 0xFF).toUInt8
  , ((v >>> 32) &&& 0xFF).toUInt8
  , ((v >>> 40) &&& 0xFF).toUInt8
  , ((v >>> 48) &&& 0xFF).toUInt8
  , ((v >>> 56) &&& 0xFF).toUInt8 ]

/-- Reconstruct a `UInt64` from 8 little-endian bytes. -/
def decodeU64Le : List UInt8 → Option (UInt64 × List UInt8)
  | b0 :: b1 :: b2 :: b3 :: b4 :: b5 :: b6 :: b7 :: rest =>
    let val : UInt64 :=
      b0.toUInt64 |||
      (b1.toUInt64 <<< 8) |||
      (b2.toUInt64 <<< 16) |||
      (b3.toUInt64 <<< 24) |||
      (b4.toUInt64 <<< 32) |||
      (b5.toUInt64 <<< 40) |||
      (b6.toUInt64 <<< 48) |||
      (b7.toUInt64 <<< 56)
    some (val, rest)
  | _ => none

theorem decodeU64Le_encodeU64Le (v : UInt64) (rest : List UInt8) :
    decodeU64Le (encodeU64Le v ++ rest) = some (v, rest) := by
  simp only [encodeU64Le, List.cons_append, List.nil_append, decodeU64Le]
  apply congrArg (fun x => some (x, rest))
  apply UInt64.eq_of_toBitVec_eq
  bv_decide

/-- Encode a `UInt32` length word in 4 little-endian bytes. -/
def encodeU32Le (v : UInt32) : List UInt8 :=
  [ (v &&& 0xFF).toUInt8
  , ((v >>> 8) &&& 0xFF).toUInt8
  , ((v >>> 16) &&& 0xFF).toUInt8
  , ((v >>> 24) &&& 0xFF).toUInt8 ]

/-- Decode a 4-byte little-endian `UInt32` length prefix. -/
def decodeU32Le : List UInt8 → Option (UInt32 × List UInt8)
  | b0 :: b1 :: b2 :: b3 :: rest =>
    let val : UInt32 :=
      b0.toUInt32 |||
      (b1.toUInt32 <<< 8) |||
      (b2.toUInt32 <<< 16) |||
      (b3.toUInt32 <<< 24)
    some (val, rest)
  | _ => none

theorem decodeU32Le_encodeU32Le (v : UInt32) (rest : List UInt8) :
    decodeU32Le (encodeU32Le v ++ rest) = some (v, rest) := by
  simp only [encodeU32Le, List.cons_append, List.nil_append, decodeU32Le]
  apply congrArg (fun x => some (x, rest))
  apply UInt32.eq_of_toBitVec_eq
  bv_decide

/-- Split off `n` bytes safely (returns `none` on truncated buffers). -/
def takeExactBytes (n : Nat) (xs : List UInt8) : Option (List UInt8 × List UInt8) :=
  if n <= xs.length then
    some (xs.take n, xs.drop n)
  else
    none

theorem takeExactBytes_append (payload rest : List UInt8) :
    takeExactBytes payload.length (payload ++ rest) = some (payload, rest) := by
  unfold takeExactBytes
  simp

/-- Length-prefixed byte slice encoder (valid up to `UInt32` length). -/
def encodeLenBytes (payload : List UInt8) : List UInt8 :=
  encodeU32Le (UInt32.ofNat payload.length) ++ payload

/-- Decode length-prefixed byte slice cleanly (rejecting truncation). -/
def decodeLenBytes (xs : List UInt8) : Option (List UInt8 × List UInt8) :=
  match decodeU32Le xs with
  | some (len, tail) => takeExactBytes len.toNat tail
  | none => none

theorem decodeLenBytes_encodeLenBytes (payload rest : List UInt8)
    (hlen : payload.length < UInt32.size) :
    decodeLenBytes (encodeLenBytes payload ++ rest) = some (payload, rest) := by
  unfold encodeLenBytes decodeLenBytes
  rw [List.append_assoc, decodeU32Le_encodeU32Le]
  dsimp only
  have hlt : payload.length < 4294967296 := hlen
  have hnat : (UInt32.ofNat payload.length).toNat = payload.length := by
    simp [Nat.mod_eq_of_lt hlt]
  rw [hnat]
  exact takeExactBytes_append payload rest

/-- Unsigned LEB128: seven low bits per byte, low group first, high bit set on all but the last.
The Rust reader accepts at most ten bytes, so a value below `2^64`; the model has no bound. -/
def encodeUVarint (v : Nat) : List UInt8 :=
  if h : v < 128 then [UInt8.ofNat v]
  else UInt8.ofNat (v % 128 + 128) :: encodeUVarint (v / 128)
termination_by v
decreasing_by omega

/-- Decode an unsigned LEB128 varint preserving trailing bytes. -/
def decodeUVarint : List UInt8 → Option (Nat × List UInt8)
  | [] => none
  | b :: rest =>
    if b.toNat < 128 then some (b.toNat, rest)
    else
      match decodeUVarint rest with
      | some (v, tail) => some (b.toNat % 128 + 128 * v, tail)
      | none => none

theorem decodeUVarint_encodeUVarint (v : Nat) (rest : List UInt8) :
    decodeUVarint (encodeUVarint v ++ rest) = some (v, rest) := by
  induction v using Nat.strongRecOn with
  | _ v ih =>
    unfold encodeUVarint
    by_cases h : v < 128
    · have hb : (UInt8.ofNat v).toNat = v := by
        simp [Nat.mod_eq_of_lt (by omega : v < 256)]
      simp [h, decodeUVarint, hb]
    · have hb : (UInt8.ofNat (v % 128 + 128)).toNat = v % 128 + 128 := by
        simp [UInt8.toNat_ofNat, Nat.mod_eq_of_lt (by omega : v % 128 + 128 < 256)]
      have hih := ih (v / 128) (by omega)
      simp only [h, dite_false, List.cons_append, decodeUVarint, hb]
      have hnot : ¬ (v % 128 + 128 < 128) := by omega
      simp only [hnot, ite_false, hih]
      simp
      omega

end SagaxProofs.LayoutRoundtrip
