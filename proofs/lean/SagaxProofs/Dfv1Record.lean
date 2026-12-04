import Std.Tactic.BVDecide
import SagaxProofs.LayoutRoundtrip
import SagaxProofs.Dfv1Codec

/-!
# DefraDB `DFV\x01` Record Framing and CBOR Head Round-Trip Proofs

Formalizes the record framing of `crates/sagax-data/src/layout/dfv1.rs` for every part kind:
1. `framePart` / `encodePart`: one part (`id | kind | [custom name] | prio | name | val`), where
   the custom kind (6) carries a one-byte length and a name before the priority.
2. `frameRecord` / `encodeRecord`: magic, big-endian part count, the parts, and no byte after the
   last part. `frameRecord` returns `none` (a miss, the host fallback) when a frame is truncated,
   the count bound fails (each part needs at least 21 bytes), or bytes remain after the last part.
3. CBOR heads 0 to 27 at every width, and the definite-length text item built on them.

Values are byte lists; UTF-8 validation of text is not modelled.
-/

namespace SagaxProofs.Dfv1Record

open SagaxProofs.LayoutRoundtrip
open SagaxProofs.Dfv1Codec

/-- Kind byte of a custom part, which carries a name before its priority. -/
def kindCustom : UInt8 := 6

/-- One framed part: id, kind, custom name (kind 6 only), priority, field name and value bytes. -/
structure Part where
  id : UInt32
  kind : UInt8
  custom : List UInt8
  prio : UInt64
  name : List UInt8
  val : List UInt8
  deriving Repr, DecidableEq

/-- A part the encoder can emit: a custom name only on the custom kind, at most 255 bytes, and
every length below `2^32`. -/
def Part.Ok (p : Part) : Prop :=
  (p.kind = kindCustom → p.custom.length < 256) ∧
  (p.kind ≠ kindCustom → p.custom = []) ∧
  p.name.length < 4294967296 ∧ p.val.length < 4294967296

/-- Encode one part of any kind. -/
def encodePart (p : Part) : List UInt8 :=
  encodeU32Be p.id ++ [p.kind] ++
  (if p.kind = kindCustom then UInt8.ofNat p.custom.length :: p.custom else []) ++
  encodeU64Be p.prio ++
  encodeU32Be (UInt32.ofNat p.name.length) ++ p.name ++
  encodeU32Be (UInt32.ofNat p.val.length) ++ p.val

/-- Frame one part, returning it with the bytes after it. -/
def framePart (bytes : List UInt8) : Option (Part × List UInt8) := do
  let (id, afterId) ← decodeU32Be bytes
  match afterId with
  | [] => none
  | kind :: afterKind =>
    let (custom, afterCustom) ←
      if kind = kindCustom then
        match afterKind with
        | [] => none
        | c :: afterLen => takeExactBytes c.toNat afterLen
      else some ([], afterKind)
    let (prio, afterPrio) ← decodeU64Be afterCustom
    let (nameLen, afterNameLen) ← decodeU32Be afterPrio
    let (name, afterName) ← takeExactBytes nameLen.toNat afterNameLen
    let (valLen, afterValLen) ← decodeU32Be afterName
    let (val, rest) ← takeExactBytes valLen.toNat afterValLen
    some ({ id, kind, custom, prio, name, val }, rest)

theorem framePart_encodePart (p : Part) (rest : List UInt8) (h : p.Ok) :
    framePart (encodePart p ++ rest) = some (p, rest) := by
  obtain ⟨id, kind, custom, prio, name, val⟩ := p
  obtain ⟨hc, hnc, hname, hval⟩ := h
  simp only at hc hnc hname hval
  have hn : (UInt32.ofNat name.length).toNat = name.length := by
    simp [Nat.mod_eq_of_lt hname]
  have hv : (UInt32.ofNat val.length).toNat = val.length := by
    simp [Nat.mod_eq_of_lt hval]
  unfold encodePart framePart
  by_cases hk : kind = kindCustom
  · have hcl : (UInt8.ofNat custom.length).toNat = custom.length := by
      simp [Nat.mod_eq_of_lt (hc hk)]
    simp only [hk, ite_true, List.append_assoc, List.cons_append, List.nil_append,
      decodeU32Be_encodeU32Be, decodeU64Be_encodeU64Be, hn, hv, takeExactBytes_append, hcl,
      bind, Option.bind]
  · have hl := hnc hk
    subst hl
    simp only [hk, ite_false, List.append_assoc, List.cons_append,
      List.nil_append, decodeU32Be_encodeU32Be, decodeU64Be_encodeU64Be, hn, hv,
      takeExactBytes_append, bind, Option.bind]

/-- The four magic bytes `DFV\x01`. -/
def magic : List UInt8 := [0x44, 0x46, 0x56, 0x01]

/-- Frame exactly `n` parts. -/
def frameParts : Nat → List UInt8 → Option (List Part × List UInt8)
  | 0, bytes => some ([], bytes)
  | n + 1, bytes => do
    let (p, rest) ← framePart bytes
    let (ps, tail) ← frameParts n rest
    some (p :: ps, tail)

/-- Frame a whole record: magic, part count, the count bound, the parts, and no trailing byte. -/
def frameRecord (bytes : List UInt8) : Option (List Part) :=
  match bytes with
  | 0x44 :: 0x46 :: 0x56 :: 0x01 :: afterMagic => do
    let (count, afterCount) ← decodeU32Be afterMagic
    if count.toNat ≤ afterCount.length / 21 then
      let (ps, tail) ← frameParts count.toNat afterCount
      if tail.isEmpty then some ps else none
    else none
  | _ => none

/-- Encode a record. -/
def encodeRecord (ps : List Part) : List UInt8 :=
  magic ++ encodeU32Be (UInt32.ofNat ps.length) ++ ps.flatMap encodePart

theorem frameParts_encodeParts (ps : List Part) (rest : List UInt8) (h : ∀ p ∈ ps, p.Ok) :
    frameParts ps.length (ps.flatMap encodePart ++ rest) = some (ps, rest) := by
  induction ps with
  | nil => simp [frameParts]
  | cons p ps ih =>
    have hp := h p (by simp)
    have hps : ∀ q ∈ ps, q.Ok := fun q hq => h q (by simp [hq])
    simp only [List.length_cons, frameParts, List.flatMap_cons, List.append_assoc]
    rw [framePart_encodePart p _ hp]
    simp only [bind, Option.bind]
    rw [ih hps]

theorem encodePart_length_ge (p : Part) : 21 ≤ (encodePart p).length := by
  unfold encodePart
  simp only [List.length_append, List.length_singleton]
  have h1 : (encodeU32Be p.id).length = 4 := rfl
  have h2 : (encodeU64Be p.prio).length = 8 := rfl
  have h3 : ∀ v, (encodeU32Be v).length = 4 := fun _ => rfl
  rw [h1, h2, h3, h3]
  omega

theorem flatMap_encodePart_length_ge (ps : List Part) :
    21 * ps.length ≤ (ps.flatMap encodePart).length := by
  induction ps with
  | nil => simp
  | cons p ps ih =>
    simp only [List.flatMap_cons, List.length_append, List.length_cons]
    have := encodePart_length_ge p
    omega

theorem frameRecord_encodeRecord (ps : List Part) (h : ∀ p ∈ ps, p.Ok)
    (hlen : ps.length < 4294967296) :
    frameRecord (encodeRecord ps) = some ps := by
  have hc : (UInt32.ofNat ps.length).toNat = ps.length := by
    simp [Nat.mod_eq_of_lt hlen]
  have hb : ps.length ≤ (ps.flatMap encodePart).length / 21 := by
    have := flatMap_encodePart_length_ge ps
    omega
  unfold encodeRecord frameRecord magic
  simp only [List.cons_append, List.nil_append]
  rw [decodeU32Be_encodeU32Be]
  simp only [bind, Option.bind, hc, hb, ite_true]
  have := frameParts_encodeParts ps [] h
  rw [List.append_nil] at this
  rw [this]
  simp

/-! ### CBOR heads -/

/-- Encode a `UInt16` in big-endian byte order. -/
def encodeU16Be (v : UInt16) : List UInt8 :=
  [((v >>> 8) &&& 0xFF).toUInt8, (v &&& 0xFF).toUInt8]

/-- Decode a 2-byte big-endian `UInt16` preserving trailing bytes. -/
def decodeU16Be : List UInt8 → Option (UInt16 × List UInt8)
  | b0 :: b1 :: rest => some ((b0.toUInt16 <<< 8) ||| b1.toUInt16, rest)
  | _ => none

theorem decodeU16Be_encodeU16Be (v : UInt16) (rest : List UInt8) :
    decodeU16Be (encodeU16Be v ++ rest) = some (v, rest) := by
  simp only [encodeU16Be, List.cons_append, List.nil_append, decodeU16Be]
  apply congrArg (fun x => some (x, rest))
  apply UInt16.eq_of_toBitVec_eq
  bv_decide

/-- Encode a CBOR head of `major` (0 to 7) with the shortest argument for `v`. -/
def encodeHead (major : UInt8) (v : UInt64) : List UInt8 :=
  if v ≤ 23 then [(major <<< 5) ||| v.toUInt8]
  else if v ≤ 255 then [(major <<< 5) ||| 24, v.toUInt8]
  else if v ≤ 65535 then ((major <<< 5) ||| 25) :: encodeU16Be v.toUInt16
  else if v ≤ 4294967295 then ((major <<< 5) ||| 26) :: encodeU32Be v.toUInt32
  else ((major <<< 5) ||| 27) :: encodeU64Be v

/-- Decode a CBOR head: its major type, its argument (info 0 to 27) and the bytes after it. -/
def decodeHead : List UInt8 → Option (UInt8 × UInt64 × List UInt8)
  | [] => none
  | h :: rest =>
    let major := h >>> 5
    let info := h &&& 0x1F
    if info ≤ 23 then some (major, info.toUInt64, rest)
    else if info = 24 then
      match rest with
      | b :: r => some (major, b.toUInt64, r)
      | [] => none
    else if info = 25 then (decodeU16Be rest).map fun (v, r) => (major, v.toUInt64, r)
    else if info = 26 then (decodeU32Be rest).map fun (v, r) => (major, v.toUInt64, r)
    else if info = 27 then (decodeU64Be rest).map fun (v, r) => (major, v, r)
    else none

theorem head_major (m i : UInt8) (hm : m < 8) (hi : i < 32) : ((m <<< 5) ||| i) >>> 5 = m := by
  bv_decide

theorem head_info (m i : UInt8) (hm : m < 8) (hi : i < 32) : ((m <<< 5) ||| i) &&& 0x1F = i := by
  bv_decide

theorem decodeHead_encodeHead (major : UInt8) (hm : major < 8) (v : UInt64) (rest : List UInt8) :
    decodeHead (encodeHead major v ++ rest) = some (major, v, rest) := by
  unfold encodeHead
  by_cases h1 : v ≤ 23
  · have i1 : v.toUInt8 < 32 := by bv_decide
    have e : v.toUInt8.toUInt64 = v := by bv_decide
    have l : v.toUInt8 ≤ 23 := by bv_decide
    simp only [h1, ite_true, List.cons_append, List.nil_append, decodeHead,
      head_major _ _ hm i1, head_info _ _ hm i1, l, e]
  by_cases h2 : v ≤ 255
  · have e : v.toUInt8.toUInt64 = v := by bv_decide
    simp only [h1, h2, ite_true, ite_false, List.cons_append, List.nil_append, decodeHead,
      head_major _ _ hm (by decide : (24 : UInt8) < 32),
      head_info _ _ hm (by decide : (24 : UInt8) < 32), e]
    simp +decide
  by_cases h3 : v ≤ 65535
  · have e : v.toUInt16.toUInt64 = v := by bv_decide
    simp only [h1, h2, h3, ite_true, ite_false, List.cons_append, decodeHead,
      head_major _ _ hm (by decide : (25 : UInt8) < 32),
      head_info _ _ hm (by decide : (25 : UInt8) < 32), decodeU16Be_encodeU16Be]
    simp +decide [e]
  by_cases h4 : v ≤ 4294967295
  · have e : v.toUInt32.toUInt64 = v := by bv_decide
    simp only [h1, h2, h3, h4, ite_true, ite_false, List.cons_append, decodeHead,
      head_major _ _ hm (by decide : (26 : UInt8) < 32),
      head_info _ _ hm (by decide : (26 : UInt8) < 32), decodeU32Be_encodeU32Be]
    simp +decide [e]
  · simp only [h1, h2, h3, h4, ite_false, List.cons_append, decodeHead,
      head_major _ _ hm (by decide : (27 : UInt8) < 32),
      head_info _ _ hm (by decide : (27 : UInt8) < 32), decodeU64Be_encodeU64Be]
    simp +decide

/-- CBOR unsigned integer item (major 0) at every width. -/
def encodeCborUInt (v : UInt64) : List UInt8 := encodeHead 0 v

/-- Decode a CBOR unsigned integer item. -/
def decodeCborUInt (bytes : List UInt8) : Option (UInt64 × List UInt8) :=
  match decodeHead bytes with
  | some (0, v, rest) => some (v, rest)
  | _ => none

theorem decodeCborUInt_encodeCborUInt (v : UInt64) (rest : List UInt8) :
    decodeCborUInt (encodeCborUInt v ++ rest) = some (v, rest) := by
  unfold decodeCborUInt encodeCborUInt
  rw [decodeHead_encodeHead 0 (by decide)]
  rfl

/-- CBOR definite-length text item (major 3): head with the byte length, then the bytes. -/
def encodeCborText (s : List UInt8) : List UInt8 :=
  encodeHead 3 (UInt64.ofNat s.length) ++ s

/-- Decode a CBOR definite-length text item to its bytes. -/
def decodeCborText (bytes : List UInt8) : Option (List UInt8 × List UInt8) :=
  match decodeHead bytes with
  | some (3, n, rest) => takeExactBytes n.toNat rest
  | _ => none

theorem decodeCborText_encodeCborText (s rest : List UInt8) (hlen : s.length < 18446744073709551616) :
    decodeCborText (encodeCborText s ++ rest) = some (s, rest) := by
  unfold decodeCborText encodeCborText
  rw [List.append_assoc, decodeHead_encodeHead 3 (by decide)]
  have hn : (UInt64.ofNat s.length).toNat = s.length := by
    simp [Nat.mod_eq_of_lt hlen]
  simp only [hn]
  exact takeExactBytes_append s rest

end SagaxProofs.Dfv1Record
