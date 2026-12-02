default: gate

fmt:
    cargo fmt --all -- --check

clippy:
    cargo clippy --workspace --all-targets -- -D warnings

doc:
    RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps

test:
    cargo test --workspace

pbt:
    cargo test --manifest-path pbt/Cargo.toml --release --no-fail-fast

bench:
    cargo bench --manifest-path benches/Cargo.toml

gate: fmt clippy doc test
