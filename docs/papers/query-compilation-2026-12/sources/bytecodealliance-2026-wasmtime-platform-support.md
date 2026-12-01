https://docs.wasmtime.dev/stability-platform-support.html

- Cranelift supports x86_64, aarch64, s390x and riscv64 (Compiler support).
- No 32-bit platform is currently supported by Cranelift; Pulley can target 32-bit platforms via pulley32 (Compiler support).
- Pulley is a portable interpreter whose bytecode runs on any platform of a given pointer width and endianness; slower than native (Compiler support).
- iOS, Android, Illumos are supported but less well tested; NetBSD builds without native signal handling (OS support).
- no_std builds exclude Cranelift and Winch and must use AOT with precompiled modules (no_std section).
- Where native Cranelift is not supported the default is the Pulley interpreter (defaults).
