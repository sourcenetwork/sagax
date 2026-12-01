https://developer.apple.com/documentation/apple-silicon/porting-just-in-time-compilers-to-apple-silicon

- 'The Hardened Runtime capability prohibits running code in a memory page, unless that code is accompanied by a valid code signature.' (Enable the JIT entitlements).
- With com.apple.security.cs.allow-jit the app may call mmap with MAP_JIT; without it 'calls using that flag return an error' (Enable the JIT entitlements).
- With the Hardened Runtime and allow-jit an app 'can only create one memory region with the MAP_JIT flag set' (Enable the JIT entitlements).
- allow-jit is required only under the Hardened Runtime; without it MAP_JIT needs no entitlement (Enable the JIT entitlements).
- com.apple.security.cs.jit-write-allowlist enables pthread_jit_write_with_callback_np; with it, macOS apps 'can no longer call pthread_jit_write_protect_np()', which 'isn't available on iOS' (Enable the JIT entitlements).
- 'Apple silicon enables memory protection for all apps, regardless of whether they adopt the Hardened Runtime. Intel-based Mac computers enable memory protection only for apps that adopt the Hardened Runtime.' (Enable the JIT entitlements).
- pthread_jit_write_with_callback_np makes the region writable and not executable 'for the current thread only', runs the callback, then makes it executable again (Write instructions).
- 'Always call sys_icache_invalidate(_:_:) before you run the machine instructions on a recently updated memory page' (Invalidate caches).
