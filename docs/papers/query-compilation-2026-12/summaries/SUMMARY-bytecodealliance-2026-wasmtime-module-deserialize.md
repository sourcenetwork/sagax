Claim: Cranelift-compiled code can be persisted and executed straight from an mmap'd file, accepted only from the same Wasmtime version.
Method: API documentation for Module::deserialize and Module::deserialize_file.
Result: deserialize_file uses "an mmap'd view of the file"; the file must stay unchanged for the module's lifetime; untrusted input means arbitrary code execution; other versions give a clean Err.
Evidence tier: 2
Performance: Not measured in the docs.
Correctness: The two stated hazards (file mutation while mapped; untrusted file) are exactly what a mapped code cache must guard against.
Relevance: Medium-high. Production prior art for sagax's read-execute mapped segments; sagax's plan to verify and then map (or copy) follows the same rules. Copying avoids the file-mutation hazard.
