default: gate

fmt:
    cargo fmt --all -- --check

clippy:
    cargo clippy --workspace --all-targets -- -D warnings

doc:
    RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps

test:
    cargo test --workspace

test-top:
    cargo test -p sagax-tests

wasm:
    cargo check --target wasm32-unknown-unknown -p sagax --no-default-features

tla:
    tlc -workers auto -metadir /tmp/tlc_states proofs/tla/PipelineDriver.tla -config proofs/tla/PipelineDriver.cfg
    tlc -workers auto -metadir /tmp/tlc_states proofs/tla/CacheFindOrAdd.tla -config proofs/tla/CacheFindOrAdd.cfg
    tlc -workers auto -metadir /tmp/tlc_states proofs/tla/CacheDiskLifecycle.tla -config proofs/tla/CacheDiskLifecycle.cfg
    tlc -workers auto -metadir /tmp/tlc_states proofs/tla/SpillProtocol.tla -config proofs/tla/SpillProtocol.cfg

lean:
    cd proofs/lean && lake build

pbt:
    cargo test --manifest-path pbt/Cargo.toml --release --no-fail-fast

bench:
    cargo bench --manifest-path benches/Cargo.toml

gate: fmt clippy doc test wasm
