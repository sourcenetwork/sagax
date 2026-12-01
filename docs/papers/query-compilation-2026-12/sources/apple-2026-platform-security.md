https://support.apple.com/guide/security/secebb113be1/web and https://support.apple.com/guide/security/sec15bfe098e/web

- 'A Mac with Apple silicon doesn't permit native arm64 code to execute unless a valid signature is attached.' (Rosetta / code signing page secebb113be1).
- iOS/iPadOS/visionOS: 'Memory pages marked as both writable and executable can be used only by apps under tightly controlled conditions'; 'The kernel checks for the presence of the Apple-only dynamic code-signing entitlement.'; 'Safari uses this functionality for its JavaScript just-in-time (JIT) compiler.' (Runtime process security, sec15bfe098e).
