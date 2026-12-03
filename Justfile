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
    tlc -workers auto -metadir /tmp/tlc_states formal/tla/PipelineDriver.tla -config formal/tla/PipelineDriver.cfg
    tlc -workers auto -metadir /tmp/tlc_states formal/tla/CacheFindOrAdd.tla -config formal/tla/CacheFindOrAdd.cfg
    tlc -workers auto -metadir /tmp/tlc_states formal/tla/CacheDiskLifecycle.tla -config formal/tla/CacheDiskLifecycle.cfg
    tlc -workers auto -metadir /tmp/tlc_states formal/tla/SpillProtocol.tla -config formal/tla/SpillProtocol.cfg

pbt:
    cargo test --manifest-path pbt/Cargo.toml --release --no-fail-fast

bench:
    cargo bench --manifest-path benches/Cargo.toml

gate: fmt clippy doc test wasm
