https://blogs.windows.com/msedgedev/2017/02/23/mitigating-arbitrary-native-code-execution/

- ACG: 'Code pages are immutable' and 'New, unsigned code pages cannot be created'.
- Edge moved its JIT out of process to keep ACG on in the content process.
