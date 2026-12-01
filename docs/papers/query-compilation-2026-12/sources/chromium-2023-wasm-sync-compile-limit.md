https://chromium.googlesource.com/v8/v8/+/d1a1a8fd and https://groups.google.com/a/chromium.org/g/blink-dev/c/ (Intent to Ship: remove Wasm module size limit, 2023-04-05)

- V8 raised the main-thread synchronous compile limit from 4 KB to 8 MB (commit, 2023-05-12).
- The intent proposed removing the limit in Chrome 114, noting Firefox and Safari do not enforce one (intent thread).
- Whether the limit was then removed outright: not confirmed.
