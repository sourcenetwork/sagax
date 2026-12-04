/-!
# Native reference codec (native tier, step 13)

A `.sgax` format 2 record carries its native code as a reference with an entry table
(`crates/sagax-cache/src/sgax_file.rs`, `SegmentNativeRef`): a flag, then the entry count and one
`(op_index, class, form, offset)` per entry. Here the bytes are a list of `Nat` and a field is one
`Nat`. Three facts hold:

1. A table whose classes are all known decodes to exactly the table written (`decode_encode`).
2. A format 1 reference, whatever it holds, decodes to "code dropped" with the rest of the record
   intact (`decodeV1_drops`): the record keeps its bytecode and takes the earned path.
3. A table naming a class id this build does not know decodes to "code dropped" too, with the rest
   intact (`unknownClass_drops`): the record is kept, never the code.
-/

namespace SagaxProofs.NativeRefCodec

/-- One entry of the table: the stage's op index, class id, input form and offset into the blob. -/
structure Entry where
  op : Nat
  cls : Nat
  form : Nat
  off : Nat

/-- The class ids a build knows (`0`, `1`, `3`, `4`, `5`; id `2` is retired). -/
def knownClass (c : Nat) : Bool := c == 0 || c == 1 || c == 3 || c == 4 || c == 5

/-- Every entry of the table names a known class. -/
def allKnown (es : List Entry) : Bool := es.all fun e => knownClass e.cls

/-- What a record's native reference decodes to. -/
inductive Ref where
  /-- The record has no native code. -/
  | absent : Ref
  /-- The record keeps its code, with this table. -/
  | code (es : List Entry) : Ref
  /-- The record keeps its bytecode and drops its code. -/
  | dropped : Ref

/-- Entries laid out as four fields each. -/
def encodeEntries : List Entry → List Nat
  | [] => []
  | e :: es => e.op :: e.cls :: e.form :: e.off :: encodeEntries es

/-- Read `n` entries, returning them and the bytes after. -/
def decodeEntries : Nat → List Nat → Option (List Entry × List Nat)
  | 0, bs => some ([], bs)
  | n + 1, op :: c :: f :: o :: rest =>
    match decodeEntries n rest with
    | some (es, r) => some (⟨op, c, f, o⟩ :: es, r)
    | none => none
  | _ + 1, _ => none

/-- Format 2 encoding of a reference: flag `0`, or flag `1`, the count and the table. -/
def encodeRef : Option (List Entry) → List Nat
  | none => [0]
  | some es => 1 :: es.length :: encodeEntries es

/-- Format 2 decoding: a table with an unknown class drops the code and keeps the rest. -/
def decodeV2 : List Nat → Option (Ref × List Nat)
  | 0 :: rest => some (Ref.absent, rest)
  | 1 :: n :: rest =>
    match decodeEntries n rest with
    | some (es, r) => some (if allKnown es then Ref.code es else Ref.dropped, r)
    | none => none
  | _ => none

/-- Format 1 decoding: the single class and offset are read and the code is dropped. -/
def decodeV1 : List Nat → Option (Ref × List Nat)
  | 0 :: rest => some (Ref.absent, rest)
  | 1 :: _ :: _ :: rest => some (Ref.dropped, rest)
  | _ => none

theorem decodeEntries_encode (es : List Entry) (rest : List Nat) :
    decodeEntries es.length (encodeEntries es ++ rest) = some (es, rest) := by
  induction es with
  | nil => simp [encodeEntries, decodeEntries]
  | cons e es ih =>
    obtain ⟨op, c, f, o⟩ := e
    simp [encodeEntries, decodeEntries, ih]

/-- A table of known classes decodes to exactly what was written, with the rest untouched. -/
theorem decode_encode (es : List Entry) (rest : List Nat) (h : allKnown es = true) :
    decodeV2 (encodeRef (some es) ++ rest) = some (Ref.code es, rest) := by
  simp [encodeRef, decodeV2, decodeEntries_encode, h]

/-- A format 1 reference drops its code and leaves the rest of the record intact. -/
theorem decodeV1_drops (cls off : Nat) (rest : List Nat) :
    decodeV1 (1 :: cls :: off :: rest) = some (Ref.dropped, rest) := rfl

/-- A table naming an unknown class drops the code and leaves the rest of the record intact. -/
theorem unknownClass_drops (es : List Entry) (rest : List Nat) (h : allKnown es = false) :
    decodeV2 (encodeRef (some es) ++ rest) = some (Ref.dropped, rest) := by
  simp [encodeRef, decodeV2, decodeEntries_encode, h]

end SagaxProofs.NativeRefCodec
