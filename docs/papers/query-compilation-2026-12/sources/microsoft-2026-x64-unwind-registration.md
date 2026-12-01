https://learn.microsoft.com/en-us/cpp/build/exception-handling-x64 and https://learn.microsoft.com/en-us/windows/win32/api/winnt/nf-winnt-rtladdfunctiontable

- Every function that allocates stack space, calls other functions, or saves nonvolatile registers needs a function table entry; leaf functions do not (x64 exception handling, Function table).
- Dynamically generated code must be registered with RtlAddFunctionTable or RtlInstallFunctionTableCallback; 'Failure to do so results in unreliable exception handling and debugging.' (x64 exception handling).
- 'Function tables are used on 64-bit Windows to determine how to unwind or walk the stack' and applications must provide them for dynamically generated code (RtlAddFunctionTable remarks).
