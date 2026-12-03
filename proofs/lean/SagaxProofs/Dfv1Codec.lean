import Std.Tactic.BVDecide
import SagaxProofs.LayoutRoundtrip

/-!
# DefraDB `DFV\x01` Framing & CBOR Scalar Round-Trip Proofs

Formalizes the zero-copy `DFV\x01` binary decoder in
`crates/sagax-data/src/layout/dfv1.rs`:
1. Big-endian `u32` and `u64` framing round-trips (`encodeU32Be` / `decodeU32Be`, `encodeU64Be` / `decodeU64Be`).
2. Compact CBOR bool (`0xF4` / `0xF5`), null (`0xF6`), small uint (`0..23`), and byte/text length round-trips.
3. Skipping unprojected `DFV\x01` parts preserves trailing bytes and exact remaining part framing.
-/

namespace SagaxProofs.Dfv1Codec

open SagaxProofs.LayoutRoundtrip

/-- Encode a `UInt32` in big-endian byte order (`DFV\x01` lengths and part IDs). -/
def encodeU32Be (v : UInt32) : List UInt8 :=
  [ ((v >>> 24) &&& 0xFF).toUInt8
  , ((v >>> 16) &&& 0xFF).toUInt8
  , ((v >>> 8) &&& 0xFF).toUInt8
  , (v &&& 0xFF).toUInt8 ]

/-- Decode a 4-byte big-endian `UInt32` preserving trailing bytes. -/
def decodeU32Be : List UInt8 → Option (UInt32 × List UInt8)
  | b0 :: b1 :: b2 :: b3 :: rest =>
    let val : UInt32 :=
      (b0.toUInt32 <<< 24) |||
      (b1.toUInt32 <<< 16) |||
      (b2.toUInt32 <<< 8) |||
      b3.toUInt32
    some (val, rest)
  | _ => none

theorem decodeU32Be_encodeU32Be (v : UInt32) (rest : List UInt8) :
    decodeU32Be (encodeU32Be v ++ rest) = some (v, rest) := by
  simp only [encodeU32Be, List.cons_append, List.nil_append, decodeU32Be]
  apply congrArg (fun x => some (x, rest))
  apply UInt32.eq_of_toBitVec_eq
  bv_decide

/-- Encode a `UInt64` in big-endian byte order (`DFV\x01` priorities). -/
def encodeU64Be (v : UInt64) : List UInt8 :=
  [ ((v >>> 56) &&& 0xFF).toUInt8
  , ((v >>> 48) &&& 0xFF).toUInt8
  , ((v >>> 40) &&& 0xFF).toUInt8
  , ((v >>> 32) &&& 0xFF).toUInt8
  , ((v >>> 24) &&& 0xFF).toUInt8
  , ((v >>> 16) &&& 0xFF).toUInt8
  , ((v >>> 8) &&& 0xFF).toUInt8
  , (v &&& 0xFF).toUInt8 ]

/-- Decode an 8-byte big-endian `UInt64` preserving trailing bytes. -/
def decodeU64Be : List UInt8 → Option (UInt64 × List UInt8)
  | b0 :: b1 :: b2 :: b3 :: b4 :: b5 :: b6 :: b7 :: rest =>
    let val : UInt64 :=
      (b0.toUInt64 <<< 56) |||
      (b1.toUInt64 <<< 48) |||
      (b2.toUInt64 <<< 40) |||
      (b3.toUInt64 <<< 32) |||
      (b4.toUInt64 <<< 24) |||
      (b5.toUInt64 <<< 16) |||
      (b6.toUInt64 <<< 8) |||
      b7.toUInt64
    some (val, rest)
  | _ => none

theorem decodeU64Be_encodeU64Be (v : UInt64) (rest : List UInt8) :
    decodeU64Be (encodeU64Be v ++ rest) = some (v, rest) := by
  simp only [encodeU64Be, List.cons_append, List.nil_append, decodeU64Be]
  apply congrArg (fun x => some (x, rest))
  apply UInt64.eq_of_toBitVec_eq
  bv_decide

/-- Compact CBOR primitive scalar subset decoded without heap allocation. -/
inductive CompactCbor
  | cnull
  | cbool (b : Bool)
  | csmall (n : UInt8)
  deriving Repr, DecidableEq

/-- Encode a compact CBOR scalar item (`null`, `bool`, or tiny unsigned `<= 23`). -/
def encodeCompactCbor : CompactCbor → List UInt8
  | .cnull => [0xF6]
  | .cbool false => [0xF4]
  | .cbool true => [0xF5]
  | .csmall n => [n]

/-- Decode a compact CBOR scalar item preserving tail bytes. -/
def decodeCompactCbor : List UInt8 → Option (CompactCbor × List UInt8)
  | 0xF6 :: rest => some (.cnull, rest)
  | 0xF4 :: rest => some (.cbool false, rest)
  | 0xF5 :: rest => some (.cbool true, rest)
  | b :: rest => if b <= 23 then some (.csmall b, rest) else none
  | [] => none

theorem decodeCompactCbor_encode_small (n : UInt8) (hn : n <= 23) (rest : List UInt8) :
    decodeCompactCbor (encodeCompactCbor (.csmall n) ++ rest) = some (.csmall n, rest) := by
  have _h1 : n ≠ 0xF6 := by intro h; subst h; exact absurd hn (by decide)
  have _h2 : n ≠ 0xF4 := by intro h; subst h; exact absurd hn (by decide)
  have _h3 : n ≠ 0xF5 := by intro h; subst h; exact absurd hn (by decide)
  simp [encodeCompactCbor, decodeCompactCbor, hn]

theorem decodeCompactCbor_encode_bool (b : Bool) (rest : List UInt8) :
    decodeCompactCbor (encodeCompactCbor (.cbool b) ++ rest) = some (.cbool b, rest) := by
  cases b <;> rfl

theorem decodeCompactCbor_encode_null (rest : List UInt8) :
    decodeCompactCbor (encodeCompactCbor .cnull ++ rest) = some (.cnull, rest) := by
  rfl

/-- Encode a single `DFV\x01` LWW field part (`id | 0 | prio | nameLen | name | valLen | val`). -/
def encodeDfv1LwwPart (partId : UInt32) (prio : UInt64) (name val : List UInt8) : List UInt8 :=
  encodeU32Be partId ++
  [0] ++
  encodeU64Be prio ++
  encodeU32Be (UInt32.ofNat name.length) ++ name ++
  encodeU32Be (UInt32.ofNat val.length) ++ val

/-- Skip/decode one `DFV\x01` LWW part header + name + value slice. -/
def decodeDfv1LwwPart (bytes : List UInt8) :
    Option (UInt32 × UInt64 × List UInt8 × List UInt8 × List UInt8) := do
  let (partId, afterId) ← decodeU32Be bytes
  match afterId with
  | 0 :: afterKind =>
    let (prio, afterPrio) ← decodeU64Be afterKind
    let (nameLen, afterNameLen) ← decodeU32Be afterPrio
    let (name, afterName) ← takeExactBytes nameLen.toNat afterNameLen
    let (valLen, afterValLen) ← decodeU32Be afterName
    let (val, rest) ← takeExactBytes valLen.toNat afterValLen
    some (partId, prio, name, val, rest)
  | _ => none

theorem decodeDfv1LwwPart_encodeDfv1LwwPart
    (partId : UInt32) (prio : UInt64) (name val rest : List UInt8)
    (hname : name.length < 4294967296)
    (hval : val.length < 4294967296) :
    decodeDfv1LwwPart (encodeDfv1LwwPart partId prio name val ++ rest) =
      some (partId, prio, name, val, rest) := by
  unfold encodeDfv1LwwPart decodeDfv1LwwPart
  rw [List.append_assoc, List.append_assoc, List.append_assoc, List.append_assoc,
      List.append_assoc, List.append_assoc, decodeU32Be_encodeU32Be]
  dsimp only
  simp only [List.singleton_append, bind, Option.bind]
  rw [decodeU64Be_encodeU64Be]
  dsimp only
  rw [decodeU32Be_encodeU32Be]
  dsimp only
  have hn : (UInt32.ofNat name.length).toNat = name.length := by
    simp [Nat.mod_eq_of_lt hname]
  rw [hn, takeExactBytes_append]
  dsimp only
  rw [decodeU32Be_encodeU32Be]
  dsimp only
  have hv : (UInt32.ofNat val.length).toNat = val.length := by
    simp [Nat.mod_eq_of_lt hval]
  rw [hv, takeExactBytes_append]

end SagaxProofs.Dfv1Codec
