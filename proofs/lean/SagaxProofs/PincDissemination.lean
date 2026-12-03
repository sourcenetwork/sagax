/-!
# PINC Plan Artifact Trust Boundary & Callback Safety (D12)

Formalizes the D12 dissemination trust policy enforced in
`crates/sagax-cache/src/dissemination.rs` and `crates/sagax/src/dissemination.rs`:
1. `RemotePeer` artifacts are NEVER trusted to supply executable native code (`installsNative = false`);
   the receiving peer always verifies digests and recompiles locally from portable `PlanSpec`.
2. `TrustedSelf` artifacts MAY reuse precompiled native code if and only if MAC verification succeeds
   and catalog/layout/dialect digests match.
-/

namespace SagaxProofs.PincDissemination

inductive ArtifactOrigin
  | localOrigin
  | remotePeer
  | trustedSelf
  deriving Repr, DecidableEq

structure ImportDecision where
  installsNative : Bool
  recompilesFromPlan : Bool
  deriving Repr, DecidableEq

/-- D12 import decision function mirroring `Engine::import_plan_artifact`. -/
def decideImport (origin : ArtifactOrigin) (hasNative macValid : Bool) : ImportDecision :=
  match origin with
  | .remotePeer =>
    { installsNative := false, recompilesFromPlan := true }
  | .localOrigin =>
    { installsNative := hasNative, recompilesFromPlan := !hasNative }
  | .trustedSelf =>
    if hasNative && macValid then
      { installsNative := true, recompilesFromPlan := false }
    else
      { installsNative := false, recompilesFromPlan := true }

/-- Safety theorem: remote peer artifacts NEVER install foreign machine code. -/
theorem remote_peer_never_installs_native (hasNative macValid : Bool) :
    (decideImport .remotePeer hasNative macValid).installsNative = false := by
  rfl

/-- Safety theorem: invalid-MAC trusted artifacts NEVER install native code. -/
theorem untrusted_mac_never_installs_native (hasNative : Bool) :
    (decideImport .trustedSelf hasNative false).installsNative = false := by
  simp [decideImport]

/-- Progress theorem: whenever native code is not installed, local recompile is triggered. -/
theorem fallback_to_local_recompile_when_not_native
    (origin : ArtifactOrigin) (hasNative macValid : Bool) :
    (decideImport origin hasNative macValid).installsNative = false →
    (decideImport origin hasNative macValid).recompilesFromPlan = true := by
  cases origin <;> cases hasNative <;> cases macValid <;> simp [decideImport]

end SagaxProofs.PincDissemination
