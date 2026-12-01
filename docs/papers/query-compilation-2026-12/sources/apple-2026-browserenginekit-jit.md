https://developer.apple.com/documentation/browserenginekit/protecting-code-compiled-just-in-time

- A web content extension needs com.apple.developer.kernel.extended-virtual-addressing and com.apple.security.cs.allow-jit (Add JIT entitlements).
- W^X is enforced by hardware; toggles are be_memory_inline_jit_restrict_rwx_to_rx_with_witness / _to_rw_with_witness, which must be inlined (Overview, Inline your memory-protection toggles).
- On arm64e the JIT must emit PAC-protected code (Adopt pointer authentication).
- The web-browser-engine.webcontent entitlement is available on iOS and iPadOS 17.4+ (entitlement page).
