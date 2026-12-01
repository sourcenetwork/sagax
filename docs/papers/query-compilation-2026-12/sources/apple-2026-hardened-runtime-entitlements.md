https://developer.apple.com/documentation/security/hardened-runtime ; .../bundleresources/entitlements/com.apple.security.cs.allow-jit ; ...allow-unsigned-executable-memory ; ...disable-executable-page-protection

- Hardened Runtime 'does disallow certain less common capabilities, like just-in-time (JIT) compilation'; entitlements are added only to executables, and 'Shared libraries, frameworks, and in-process plug-ins inherit the entitlements of their host executable' (Hardened Runtime overview).
- Notarization requires the Hardened Runtime (Hardened Runtime overview).
- allow-jit: 'whether the app may create writable and executable memory using the MAP_JIT flag'; macOS 10.7+ (allow-jit).
- allow-unsigned-executable-memory: 'writable and executable memory without the restrictions imposed by using the MAP_JIT flag'; 'exposes your app to common vulnerabilities' (allow-unsigned-executable-memory).
- disable-executable-page-protection: 'disable all code signing protections while launching an app, and during its execution'; 'effectively encompasses' allow-unsigned-executable-memory; 'an extreme entitlement' (disable-executable-page-protection).
