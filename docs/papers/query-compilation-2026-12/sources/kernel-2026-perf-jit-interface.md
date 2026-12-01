https://github.com/torvalds/linux/blob/master/tools/perf/Documentation/jit-interface.txt and jitdump-specification.txt

- The JIT writes /tmp/perf-%d.map with lines 'START SIZE symbolname', hex without 0x; file owner must match the process (jit-interface.txt).
- jitdump: timestamped records, CLOCK_MONOTONIC recommended; JIT_CODE_LOAD per function with a unique code_index; JIT_CODE_MOVE for moved code; JIT_CODE_DEBUG must precede JIT_CODE_LOAD (jitdump-specification.txt).
