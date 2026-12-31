default: gate

fmt:
    cargo fmt --all -- --check

clippy:
    cargo clippy --workspace --all-targets -- -D warnings

doc:
    RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps

test:
    cargo test --workspace

test-unit:
    cargo test --workspace --exclude sagax-tests

test-top:
    cargo test -p sagax-tests

package:
    cargo package --workspace

wasm:
    cargo check --target wasm32-unknown-unknown -p sagax --no-default-features
    RUSTFLAGS="-C target-feature=+simd128" CARGO_TARGET_DIR=target/wasm-simd cargo clippy -p sagax-simd --all-targets --target wasm32-unknown-unknown -- -D warnings

no-jit:
    #!/usr/bin/env bash
    set -euo pipefail
    cargo clippy -p sagax -p sagax-cache -p sagax-jit --no-default-features --all-targets -- -D warnings
    cargo test -p sagax -p sagax-cache -p sagax-jit --no-default-features
    for target in "" "--target wasm32-unknown-unknown"; do
        if cargo tree -p sagax --no-default-features -e normal $target -i cranelift-codegen >/dev/null 2>&1; then
            echo "error: Cranelift is in the dependency graph of sagax without the jit feature ($target)" >&2
            exit 1
        fi
    done

aarch64:
    # blake3's build script compiles C for NEON and no aarch64 C cross compiler is installed; the variable skips it.
    CARGO_FEATURE_NO_NEON=1 CARGO_TARGET_DIR=target/aarch64 cargo clippy -p sagax --target aarch64-unknown-linux-gnu -- -D warnings
    CARGO_FEATURE_NO_NEON=1 CARGO_TARGET_DIR=target/aarch64 cargo clippy -p sagax-simd --all-targets --target aarch64-unknown-linux-gnu -- -D warnings

tla:
    #!/usr/bin/env bash
    set -uo pipefail
    cd proofs/tla
    # A `tlc` launcher on PATH wins; otherwise fetch the pinned jar, verified by SHA-256.
    if command -v tlc >/dev/null 2>&1; then
        tlc=(tlc)
    else
        ver=1.7.4
        sha=936a262061c914694dfd669a543be24573c45d5aa0ff20a8b96b23d01e050e88
        jar="${XDG_CACHE_HOME:-$HOME/.cache}/sagax/tla2tools-$ver.jar"
        if ! echo "$sha  $jar" | sha256sum -c - >/dev/null 2>&1; then
            mkdir -p "$(dirname "$jar")"
            curl -fsSL --retry 3 -o "$jar" "https://github.com/tlaplus/tlaplus/releases/download/v$ver/tla2tools.jar" || { echo "error: could not download tla2tools $ver" >&2; exit 1; }
            echo "$sha  $jar" | sha256sum -c - >/dev/null || { echo "error: tla2tools $ver checksum mismatch" >&2; exit 1; }
        fi
        tlc=(java -XX:+UseParallelGC -cp "$jar" tlc2.TLC)
    fi
    meta=$(mktemp -d)
    trap 'rm -rf "$meta"' EXIT
    run() { # config model -> TLC exit status
        "${tlc[@]}" -workers auto -metadir "$(mktemp -d -p "$meta")" -config "$1" "$2.tla" >"$meta/out" 2>&1
    }
    fail=0
    for m in CacheClose CacheDiskLifecycle CacheFindOrAdd GroupTable PincDissemination KeptStore PipelineDriver RowViewLifetime SpillProtocol ZeroAllocExecution HashJoin; do
        s=$SECONDS
        # `<model>.cfg` is the main config; `<model>_nospill.cfg` and every `<model>_green*.cfg` are
        # further cases of the same model that must hold.
        bases=("$m.cfg" "${m}_nospill.cfg" "${m}"_green*.cfg)
        [ -e "$m.cfg" ] || [ -e "${m}_nospill.cfg" ] || { echo "FAIL $m: no $m.cfg or ${m}_nospill.cfg found" >&2; fail=1; }
        for b in "${bases[@]}"; do
            [ -e "$b" ] || continue
            s=$SECONDS
            run "$b" "$m"; code=$?
            if [ $code -eq 0 ]; then echo "ok   $b ($((SECONDS-s))s)"
            else echo "FAIL $b: expected exit 0, TLC exited $code" >&2; tail -n 20 "$meta/out" >&2; fail=1; fi
        done
        # Every `<model>_red*.cfg` injects one bug; each must be caught.
        reds=("${m}"_red*.cfg)
        if [ ! -e "${reds[0]}" ]; then echo "FAIL $m: no ${m}_red*.cfg found" >&2; fail=1; fi
        for r in "${reds[@]}"; do
            [ -e "$r" ] || continue
            s=$SECONDS
            run "$r" "$m"; code=$?
            # TLC exits 12 on a safety violation and 13 on a liveness violation; anything else is not a red result.
            if [ $code -eq 12 ] || [ $code -eq 13 ]; then echo "ok   $r (violation, exit $code, $((SECONDS-s))s)"
            else echo "FAIL $r: expected a property violation (exit 12 or 13), TLC exited $code" >&2; tail -n 20 "$meta/out" >&2; fail=1; fi
        done
    done
    exit $fail

lean:
    #!/usr/bin/env bash
    set -euo pipefail
    export PATH="$HOME/.elan/bin:$PATH"
    cd proofs/lean
    lake build
    if grep -rnwE --include='*.lean' --exclude-dir=.lake 'sorry|admit|axiom' .; then
        echo "error: proofs/lean holds sorry, admit or axiom; every proof must be complete" >&2
        exit 1
    fi

# The arena hands out views into pool blocks; Stacked Borrows violations only Miri reports.
# Run it after a change to the kept store, the page pool or the string view arena.
miri:
    cargo +nightly miri test -p sagax-data --lib -- kept:: string_view lent_tests
    cargo +nightly miri test -p sagax-data --test batch_bind

pbt:
    cargo test --manifest-path pbt/Cargo.toml --release --no-fail-fast

bench:
    cargo bench --manifest-path benches/Cargo.toml

bench-datafusion *args:
    cd benches/datafusion && cargo bench {{args}}

# Fails when the working tree runs more instructions or allocates more than its merge base with
# <base> does, case by case. Needs Valgrind on x86_64 Linux. Settings are in ci/bench_gate.json.
bench-gate base *args:
    python3 ci/bench_gate.py {{quote(base)}} {{args}}

# Arrow and DataFusion stay out of every sagax dependency graph; only benches/datafusion may hold them.
no-arrow:
    #!/usr/bin/env bash
    set -euo pipefail
    if grep -HnE '^name = "(arrow|datafusion|parquet)' Cargo.lock pbt/Cargo.lock benches/Cargo.lock; then
        echo "error: Arrow or DataFusion is in a sagax dependency graph; it may only appear under benches/datafusion" >&2
        exit 1
    fi

# The repo's own rules, limits and exceptions in ci/. Clippy covers library targets only, so test code
# is exempt; -F stops an #[allow] from getting round a ban.
rules:
    #!/usr/bin/env bash
    set -euo pipefail
    python3 ci/rules_test.py
    python3 ci/bench_gate_test.py
    python3 ci/rules.py
    # Without its config clippy falls back to its defaults, which ban nothing.
    if [ ! -f ci/clippy/clippy.toml ]; then
        echo "error: ci/clippy/clippy.toml is missing; clippy would run without the bans" >&2
        exit 1
    fi
    # rules.py reads lockfiles, so each must hold what its manifests ask for.
    git ls-files -z -- ':(glob)**/Cargo.lock' | while IFS= read -r -d '' lock; do
        cargo metadata --locked --format-version 1 --manifest-path "${lock%Cargo.lock}Cargo.toml" >/dev/null
    done
    exec 3>&1
    for features in "" --no-default-features --all-features; do
        out=$(CLIPPY_CONF_DIR="$PWD/ci/clippy" cargo clippy --locked --workspace --exclude sagax-tests --lib $features -- -A clippy::all -F clippy::disallowed_types -F clippy::disallowed_methods 2>&1 | tee /dev/fd/3)
        # Clippy only warns about a path it cannot resolve, then skips it.
        if grep -q 'clippy\.toml:[0-9]' <<<"$out"; then
            echo "error: fix ci/clippy/clippy.toml; clippy is not checking the entry it warns about" >&2
            exit 1
        fi
    done

gate: fmt clippy doc test wasm no-jit aarch64 no-arrow rules
