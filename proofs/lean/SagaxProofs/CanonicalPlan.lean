import SagaxProofs.LayoutRoundtrip

/-!
# Canonical Plan Encoding & PlanKey Injectivity Proofs (Phase 1)

Plain-language formalization of canonical plan binary encoding and cache lookup key
injectivity matching `crates/sagax-plan/src/{builder/, key.rs}`:

1. Every `Plan` value maps to a unique canonical prefix-free byte sequence.
2. `decodePlan (encodePlan p ++ rest) = some (p, rest)` holds for every well-formed `Plan`.
3. As an immediate corollary, **Canonical Plan Key Injectivity** holds:
   if two `(header, plan)` pairs have identical wire bytes, their headers and `Plan` ASTs
   are identical (`encodePlanKey h1 p1 = encodePlanKey h2 p2 -> h1 = h2 /\ p1 = p2`).
-/

namespace SagaxProofs.CanonicalPlan

open SagaxProofs.LayoutRoundtrip

/-- Scalar column and parameter value types modeled in the canonical plan wire format. -/
inductive DataType where
  | bool
  | i64
  | f64
  | str
  | bytes
  deriving DecidableEq, Repr

/-- Binary expression operators. -/
inductive BinOp where
  | eq
  | lt
  | ge
  | and
  deriving DecidableEq, Repr

/-- Typed expression AST without inline literals (constants are parameter slot indices). -/
inductive Expr where
  | col (idx : UInt32)
  | param (slot : UInt32)
  | bin (op : BinOp) (left right : Expr)
  deriving DecidableEq, Repr

/-- Core relational plan tree node. -/
inductive PlanNode where
  | scan (collectionId : UInt32)
  | filter (input : PlanNode) (pred : Expr)
  | limit (input : PlanNode) (limitSlot offsetSlot : UInt32)
  deriving DecidableEq, Repr

/-- Canonical single-byte encoding of `DataType`. -/
def encodeDataType : DataType → UInt8
  | .bool => 1
  | .i64 => 2
  | .f64 => 3
  | .str => 4
  | .bytes => 5

def decodeDataTypeByte : UInt8 → Option DataType
  | 1 => some .bool
  | 2 => some .i64
  | 3 => some .f64
  | 4 => some .str
  | 5 => some .bytes
  | _ => none

theorem decodeDataType_encode (t : DataType) :
    decodeDataTypeByte (encodeDataType t) = some t := by
  cases t <;> rfl

/-- Canonical single-byte encoding of `BinOp`. -/
def encodeBinOp : BinOp → UInt8
  | .eq => 10
  | .lt => 11
  | .ge => 12
  | .and => 13

def decodeBinOpByte : UInt8 → Option BinOp
  | 10 => some .eq
  | 11 => some .lt
  | 12 => some .ge
  | 13 => some .and
  | _ => none

theorem decodeBinOp_encode (op : BinOp) :
    decodeBinOpByte (encodeBinOp op) = some op := by
  cases op <;> rfl

/-- Canonical prefix-free serialization of `Expr`. -/
def encodeExpr : Expr → List UInt8
  | .col idx => 1 :: encodeU32Le idx
  | .param slot => 2 :: encodeU32Le slot
  | .bin op l r => 3 :: encodeBinOp op :: (encodeExpr l ++ encodeExpr r)

/--
Fuel-bounded total prefix-free decoder for `Expr`.
When `fuel >= encodeExpr e` length (or node height), it decodes `e` and preserves any trailing `rest`.
-/
def decodeExpr : Nat → List UInt8 → Option (Expr × List UInt8)
  | 0, _ => none
  | _ + 1, 1 :: tail =>
    match decodeU32Le tail with
    | some (idx, rest) => some (.col idx, rest)
    | none => none
  | _ + 1, 2 :: tail =>
    match decodeU32Le tail with
    | some (slot, rest) => some (.param slot, rest)
    | none => none
  | n + 1, 3 :: opByte :: tail =>
    match decodeBinOpByte opByte with
    | none => none
    | some op =>
      match decodeExpr n tail with
      | none => none
      | some (l, afterL) =>
        match decodeExpr n afterL with
        | none => none
        | some (r, rest) => some (.bin op l r, rest)
  | _, _ => none

/-- Structural depth measure of `Expr`. -/
def exprDepth : Expr → Nat
  | .col _ => 1
  | .param _ => 1
  | .bin _ l r => 1 + max (exprDepth l) (exprDepth r)

theorem decodeExpr_encodeExpr (e : Expr) (fuel : Nat) (hf : exprDepth e ≤ fuel) (rest : List UInt8) :
    decodeExpr fuel (encodeExpr e ++ rest) = some (e, rest) := by
  induction e generalizing fuel rest with
  | col idx =>
    cases fuel with
    | zero => simp [exprDepth] at hf
    | succ k =>
      simp [encodeExpr, decodeExpr, decodeU32Le_encodeU32Le]
  | param slot =>
    cases fuel with
    | zero => simp [exprDepth] at hf
    | succ k =>
      simp [encodeExpr, decodeExpr, decodeU32Le_encodeU32Le]
  | bin op l r ihl ihr =>
    cases fuel with
    | zero => simp [exprDepth] at hf
    | succ k =>
      simp only [exprDepth] at hf
      have hl : exprDepth l ≤ k := by omega
      have hr : exprDepth r ≤ k := by omega
      simp only [encodeExpr, List.cons_append, decodeExpr, decodeBinOp_encode, List.append_assoc]
      rw [ihl k hl (encodeExpr r ++ rest)]
      simp only []
      rw [ihr k hr rest]

/-- Canonical prefix-free serialization of `PlanNode`. -/
def encodeNode : PlanNode → List UInt8
  | .scan cid => 20 :: encodeU32Le cid
  | .filter inp pred => 21 :: (encodeNode inp ++ encodeExpr pred)
  | .limit inp l o => 22 :: (encodeNode inp ++ encodeU32Le l ++ encodeU32Le o)

def nodeDepth : PlanNode → Nat
  | .scan _ => 1
  | .filter inp _ => 1 + nodeDepth inp
  | .limit inp _ _ => 1 + nodeDepth inp

def decodeNode : Nat → List UInt8 → Option (PlanNode × List UInt8)
  | 0, _ => none
  | _ + 1, 20 :: tail =>
    match decodeU32Le tail with
    | some (cid, rest) => some (.scan cid, rest)
    | none => none
  | n + 1, 21 :: tail =>
    match decodeNode n tail with
    | none => none
    | some (inp, afterInp) =>
      match decodeExpr afterInp.length afterInp with
      | none => none
      | some (pred, rest) => some (.filter inp pred, rest)
  | n + 1, 22 :: tail =>
    match decodeNode n tail with
    | none => none
    | some (inp, afterInp) =>
      match decodeU32Le afterInp with
      | none => none
      | some (l, afterL) =>
        match decodeU32Le afterL with
        | none => none
        | some (o, rest) => some (.limit inp l o, rest)
  | _, _ => none

theorem exprDepth_le_encodeExpr_len (e : Expr) : exprDepth e ≤ (encodeExpr e).length := by
  induction e with
  | col idx => simp [exprDepth, encodeExpr, encodeU32Le]
  | param slot => simp [exprDepth, encodeExpr, encodeU32Le]
  | bin op l r ihl ihr =>
    simp only [exprDepth, encodeExpr, List.length_cons, List.length_append]
    omega

theorem decodeNode_encodeNode (node : PlanNode) (fuel : Nat) (hf : nodeDepth node ≤ fuel)
    (rest : List UInt8) :
    decodeNode fuel (encodeNode node ++ rest) = some (node, rest) := by
  induction node generalizing fuel rest with
  | scan cid =>
    cases fuel with
    | zero => simp [nodeDepth] at hf
    | succ k =>
      simp [encodeNode, decodeNode, decodeU32Le_encodeU32Le]
  | filter inp pred ih =>
    cases fuel with
    | zero => simp [nodeDepth] at hf
    | succ k =>
      simp only [nodeDepth] at hf
      have hinp : nodeDepth inp ≤ k := by omega
      simp only [encodeNode, List.cons_append, decodeNode, List.append_assoc]
      rw [ih k hinp (encodeExpr pred ++ rest)]
      simp only []
      have hlen : exprDepth pred ≤ (encodeExpr pred ++ rest).length := by
        have h1 := exprDepth_le_encodeExpr_len pred
        simp only [List.length_append]
        omega
      rw [decodeExpr_encodeExpr pred (encodeExpr pred ++ rest).length hlen rest]
  | limit inp l o ih =>
    cases fuel with
    | zero => simp [nodeDepth] at hf
    | succ k =>
      simp only [nodeDepth] at hf
      have hinp : nodeDepth inp ≤ k := by omega
      simp only [encodeNode, List.cons_append, decodeNode, List.append_assoc]
      rw [ih k hinp (encodeU32Le l ++ (encodeU32Le o ++ rest))]
      simp only [decodeU32Le_encodeU32Le]

theorem nodeDepth_le_encodeNode_len (node : PlanNode) : nodeDepth node ≤ (encodeNode node).length := by
  induction node with
  | scan cid => simp [nodeDepth, encodeNode, encodeU32Le]
  | filter inp pred ih =>
    simp only [nodeDepth, encodeNode, List.length_cons, List.length_append]
    omega
  | limit inp l o ih =>
    simp only [nodeDepth, encodeNode, List.length_cons, List.length_append]
    omega

/-- Top-level plan byte decoder verifying zero trailing bytes. -/
def decodePlanExact (bytes : List UInt8) : Option PlanNode :=
  match decodeNode bytes.length bytes with
  | some (node, []) => some node
  | _ => none

theorem decodePlanExact_encodeNode (node : PlanNode) :
    decodePlanExact (encodeNode node) = some node := by
  unfold decodePlanExact
  have h := decodeNode_encodeNode node (encodeNode node).length (nodeDepth_le_encodeNode_len node) []
  simp only [List.append_nil] at h
  rw [h]

/--
Canonical Encoding Injectivity Theorem:
Two plans produce identical canonical byte sequences if and only if they are identical plans.
-/
theorem encodeNode_injective {p1 p2 : PlanNode} (h : encodeNode p1 = encodeNode p2) : p1 = p2 := by
  have h1 := decodePlanExact_encodeNode p1
  have h2 := decodePlanExact_encodeNode p2
  rw [h] at h1
  rw [h1] at h2
  injection h2

/-- Complete cache lookup key combining fixed version header with canonical plan bytes. -/
structure PlanKeyParts where
  catalogVersion : UInt32
  bytecodeVersion : UInt32
  plan : PlanNode
  deriving DecidableEq, Repr

def encodePlanKey (k : PlanKeyParts) : List UInt8 :=
  encodeU32Le k.catalogVersion ++ encodeU32Le k.bytecodeVersion ++ encodeNode k.plan

def decodePlanKey (bytes : List UInt8) : Option PlanKeyParts :=
  match decodeU32Le bytes with
  | none => none
  | some (catVer, t1) =>
    match decodeU32Le t1 with
    | none => none
    | some (bcVer, t2) =>
      match decodePlanExact t2 with
      | some node => some ⟨catVer, bcVer, node⟩
      | none => none

theorem decodePlanKey_encodePlanKey (k : PlanKeyParts) :
    decodePlanKey (encodePlanKey k) = some k := by
  cases k with
  | mk catVer bcVer node =>
    unfold encodePlanKey decodePlanKey
    rw [List.append_assoc, decodeU32Le_encodeU32Le]
    simp only [decodeU32Le_encodeU32Le, decodePlanExact_encodeNode]

/-- PlanKey Injectivity Theorem: identical cache keys guarantee identical versions and plans. -/
theorem encodePlanKey_injective {k1 k2 : PlanKeyParts}
    (h : encodePlanKey k1 = encodePlanKey k2) : k1 = k2 := by
  have h1 := decodePlanKey_encodePlanKey k1
  have h2 := decodePlanKey_encodePlanKey k2
  rw [h] at h1
  rw [h1] at h2
  injection h2

end SagaxProofs.CanonicalPlan
