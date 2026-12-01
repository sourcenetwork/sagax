https://webassembly.github.io/spec/js-api/

- new WebAssembly.Module(bytes) compiles synchronously; note: 'Some implementations enforce a size limitation on bytes. Use of this API is discouraged, but large modules should be compiled asynchronously.' (5.1 Modules).
- Imports of WebAssembly.Memory and WebAssembly.Table objects are read in 'read the imports' (steps for Memory and Table imports).
