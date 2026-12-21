#!/usr/bin/env bash
#
# Runs every test there is, with one command and nothing to set up: the
# workspace tests in debug and in release (release with every #[ignore]d model,
# GPU and parity test), every binding suite (C#, C++, Python, Go), the CLI smoke
# test, the ARM kernels under QEMU, and the WASM bundles in a browser. Tests
# download the models they need and read their golden values from the repo
# (tests/golden, crates/*/tests/parity); nothing runs PyTorch. See TESTING.md.
#
#   ./test-everything.sh                    # every stage, in order (the nightly run)
#   ./test-everything.sh test-release go    # just those stages
#   ./test-everything.sh --list             # what stages exist
#   ./test-everything.sh -x                 # stop at the first failure
#   ./test-everything.sh --coverage         # also measure line coverage (weekly)
#   ./test-everything.sh --publish          # commit the report to its branch
#
# The run ends with .test-logs/report.md (scripts/test_report.py): each stage,
# the model table (every registry decoder on CPU and GPU, float32 against
# transformers and GGUF against llama.cpp, or the reason it was not tested),
# what this machine cannot run, and the failures. A test that skips for any
# other reason fails the run: a check that did not run is not a pass.
#
# --publish pushes the report to the `test-results` branch, and with --coverage
# the coverage gaps (scripts/coverage_gaps.py) to the `coverage` branch too.
#
# --coverage builds every native stage with LLVM's instrumentation, in
# target/coverage so normal builds are left alone, and writes
# .test-logs/coverage: summary.txt (by file), lcov.info, html/ and gaps.md (the
# functions no test reaches, by area). Expect it to take about twice as long.
# The WASM stages still run but are not measured: LLVM cannot instrument wasm32.
#
# Everything runs with --test-threads=1 on purpose. These tests each want the
# whole machine: a parallel run oversubscribes every core and the GPU at once.

set -uo pipefail
cd "$(dirname "$0")"
ROOT="$PWD"

STOP_ON_FAIL=0
VERBOSE=0
COVERAGE=0
# Seconds the C++ and Go binding suites may take. The library they load is
# instrumented under --coverage and several times slower, so it raises this.
BINDING_TIMEOUT=600
PUBLISH=0
LOGDIR="$PWD/.test-logs"
# Where cargo puts its output; the C# and C++ stages load the native library
# from here, so they test what was just built.
RELEASE_DIR="$(realpath -m "${CARGO_TARGET_DIR:-$PWD/target}")/release"
export RUST_BACKTRACE="${RUST_BACKTRACE:-1}"
# A release link with fat LTO takes up to about 5 GB, and cargo starts one per
# core: 24 of them ran a 64 GB machine out of memory. One job per 6 GB of
# memory keeps the build inside it, on any machine.
if [ -z "${CARGO_BUILD_JOBS:-}" ] && [ -r /proc/meminfo ]; then
    jobs=$(( $(awk '/^MemTotal:/ {print $2}' /proc/meminfo) / (6 * 1024 * 1024) ))
    [ "$jobs" -lt 1 ] && jobs=1
    [ "$jobs" -gt "$(nproc)" ] && jobs=$(nproc)
    export CARGO_BUILD_JOBS=$jobs
fi
# Heavy binding tests skip when CI is set (GitHub Actions sets it); here they run.
unset CI

ALL_STAGES=(fmt clippy wasm-check test-debug test-release csharp cpp python-binding go
            cli-smoke scripts arm wasm-browser wasm-gpu python typescript)

declare -A RESULT ELAPSED
FAILED=0

bold() { printf '\033[1m%s\033[0m\n' "$*"; }
dim()  { printf '\033[2m%s\033[0m\n' "$*"; }

# Lines worth seeing while a stage runs. Everything else is in the log: compiler
# warnings especially, which run to dozens per stage and drown the result.
FILTER='^test result|^ *[0-9]+ (checks|tests)|^ok |^  ok |^  FAIL|FAILED|^error|^Passed!|^Failed!|panicked|all checks passed|^Ran [0-9]+ test|^OK$|tests passed'

run_stage() {
    local name="$1"; shift
    local log="$LOGDIR/$name.log"
    bold "── $name ─────────────────────────────────────────────"
    local start; start=$(date +%s)

    if [ "$VERBOSE" = 1 ]; then
        "$@" 2>&1 | tee "$log"
    else
        "$@" 2>&1 | tee "$log" | grep --line-buffered -E "$FILTER" | sed 's/^/  /'
    fi
    local status=${PIPESTATUS[0]}

    if [ "$status" = 0 ]; then
        RESULT[$name]=pass
    else
        RESULT[$name]=FAIL
        FAILED=$((FAILED + 1))
        # The filter hides the reason a stage failed, so show the tail verbatim.
        echo
        dim "  last 25 lines of $log:"
        tail -25 "$log" | sed 's/^/  | /'
        [ "$STOP_ON_FAIL" = 1 ] && { summary; exit 1; }
    fi
    ELAPSED[$name]=$(( $(date +%s) - start ))
    printf '%s\t%s\t%s\n' "$name" "${RESULT[$name]}" "${ELAPSED[$name]}" >> "$LOGDIR/results.tsv"
    echo
}

# The quantizer's own tests need numpy and safetensors, which are not Kjarni
# dependencies. A throwaway venv keeps them out of the system python.
VENV="$PWD/.test-venv"
ensure_venv() {
    if [ ! -x "$VENV/bin/python" ]; then
        echo "  creating $VENV"
        python3 -m venv "$VENV" >/dev/null || return 1
        "$VENV/bin/pip" install -q -r crates/kjarni-wasm/scripts/requirements.txt || return 1
    fi
}

# ── Stages ───────────────────────────────────────────────────────

stage_fmt()        { cargo fmt --all --check; }

# Both feature configurations. `image-io` gates a whole module, and code behind a
# feature nobody lints is code nobody checks: the CLIP image path compiled clean
# for days while the default build was the only thing being linted.
stage_clippy() {
    cargo clippy --workspace --all-targets -- -D warnings &&
        cargo clippy --workspace --all-targets --features kjarni-models/image-io -- -D warnings
}
# Both wasm configurations, because they select different code. The GPU stack is
# gated by roughly ninety `any(not(wasm32), feature = "wasm-gpu")` predicates, and
# a single wrong one breaks a configuration nobody builds by default. Checking
# only the CPU bundle is how that would ship green.
stage_wasm_check() {
    uncovered
    cargo check -p kjarni-wasm --target wasm32-unknown-unknown --no-default-features &&
        cargo check -p kjarni-wasm --target wasm32-unknown-unknown \
            --no-default-features --features wasm-gpu &&
        cargo clippy -p kjarni-wasm --target wasm32-unknown-unknown \
            --no-default-features --features wasm-gpu -- -D warnings
}

# Both test stages pass --nocapture so a test's "skipping:" and "not tested in"
# lines reach the log, where the report finds them.

# Debug: `debug_assert!` is live here
stage_test_debug() {
    cargo test --workspace --no-fail-fast --features kjarni-models/image-io -- \
        --test-threads=1 --nocapture
}

# Release: the same tests at usable speed, and the only place release-only
# behaviour (overflow wrapping, elided bounds checks) can show itself.
stage_test_release() {
    cargo test --workspace --release --no-fail-fast --features kjarni-models/image-io -- \
        --include-ignored --test-threads=1 --nocapture
}

stage_csharp() {
    cargo build --release --package kjarni-ffi || return 1
    dotnet test crates/kjarni-ffi/bindings/csharp/Kjarni.sln \
        --configuration Release -p:NativeLibraryPath="$RELEASE_DIR" \
        -- xUnit.MaxParallelThreads=1
}

# Sanitizers are what make the ownership assertions in the C++ wrapper mean
# anything, so this builds with them rather than testing the release path.
stage_cpp() {
    cargo build --release --package kjarni-ffi || return 1
    local dir=crates/kjarni-ffi/tests/cpp
    cmake -S "$dir" -B "$dir/build" \
        -DCMAKE_BUILD_TYPE=Debug -DKJARNI_SANITIZE=ON \
        -DKJARNI_LIB_DIR="$RELEASE_DIR" -DKJARNI_TEST_TIMEOUT="$BINDING_TIMEOUT" >/dev/null || return 1
    cmake --build "$dir/build" >/dev/null || return 1
    ASAN_OPTIONS=detect_leaks=1 LD_LIBRARY_PATH="$RELEASE_DIR" \
        ctest --test-dir "$dir/build" --output-on-failure
}

# The GPU bundle in a real browser, on this machine's GPU.
stage_wasm_gpu() {
    uncovered
    command -v wasm-pack >/dev/null || { echo "wasm-pack not installed"; return 1; }
    ( cd crates/kjarni-wasm \
      && RUSTFLAGS='-C target-feature=+simd128' \
         wasm-pack build --release --target web --out-dir pkg-gpu \
           -- --no-default-features --features wasm-gpu ) || return 1
    ( cd crates/kjarni-wasm/tests/browser \
      && npm install --no-audit --no-fund >/dev/null \
      && npx playwright install chromium >/dev/null 2>&1
      node run-gpu.mjs )
}

stage_wasm_browser() {
    uncovered
    command -v wasm-pack >/dev/null || { echo "wasm-pack not installed"; return 1; }
    ( cd crates/kjarni-wasm \
      && RUSTFLAGS='-C target-feature=+simd128' \
         wasm-pack build --release --target web -- --no-default-features ) || return 1
    ( cd crates/kjarni-wasm/tests/browser \
      && npm install --no-audit --no-fund >/dev/null \
      && npx playwright install chromium >/dev/null 2>&1
      node run.mjs )
}

stage_python() {
    ensure_venv || return 1
    # Run from the scripts directory: `discover -s <nested/path>` fails with
    # "Start directory is not importable" unless the tree is a package.
    ( cd crates/kjarni-wasm/scripts && "$VENV/bin/python" -m unittest discover -p "test_*.py" )
}

stage_typescript() {
    ( cd crates/kjarni-wasm/ts \
      && npm install --no-audit --no-fund >/dev/null \
      && npm run build )
}

stage_python_binding() {
    cargo build --release --package kjarni-ffi || return 1
    ( cd crates/kjarni-ffi/bindings/python \
      && KJARNI_LIBRARY="$RELEASE_DIR/libkjarni_ffi.so" \
         python3 -m unittest discover -s tests -p "test_*.py" -v )
}

# The module embeds the library from its lib/ folder, so the tests run on a copy
# with the library just built, leaving the checked-in one alone.
stage_go() {
    command -v go >/dev/null || { echo "go not installed"; return 1; }
    cargo build --release --package kjarni-ffi || return 1
    # A copy inside target/, so the module tests the library just built without
    # touching the committed one, and still finds the repo's fixtures above it.
    local mod="$ROOT/target/go-module" status
    rm -rf "$mod" && mkdir -p "$mod"
    cp -r crates/kjarni-ffi/bindings/go/. "$mod" \
        && cp "$RELEASE_DIR/libkjarni_ffi.so" "$mod/lib/linux_amd64/" \
        && cp crates/kjarni-ffi/include/kjarni.h "$mod/" || return 1
    ( cd "$mod" \
      && go vet -unsafeptr=false ./... \
      && go test -count=1 -timeout "${BINDING_TIMEOUT}s" -v ./... \
      && go test -count=1 -timeout "${BINDING_TIMEOUT}s" -tags integration -v ./... )
    status=$?
    rm -rf "$mod"
    return $status
}

stage_cli_smoke() {
    cargo build --release --package kjarni-cli || return 1
    python3 scripts/smoke_test.py "$RELEASE_DIR/kjarni"
}

# The tests of the repo's own scripts: the API compatibility check, the
# benchmark comparison and the reference generator.
stage_scripts() {
    ( cd scripts && python3 -m unittest test_check_api_compat test_ci_bench test_reference_native test_test_report -v )
}

# The NEON kernels, which x86 never compiles, run under QEMU: the library's
# unit tests built for aarch64 (static musl, linked by zig). Correctness only;
# QEMU's timings mean nothing. QEMU has no GPU, so tests with "gpu" in their
# name are left out rather than run to a skip; the x86 stages cover them.
stage_arm() {
    uncovered
    local qemu
    qemu="$(command -v qemu-aarch64)" || { echo "needs qemu-aarch64 (apt install qemu-user)"; return 1; }
    command -v cargo-zigbuild >/dev/null || { echo "needs cargo-zigbuild and zig (cargo install cargo-zigbuild; pip install ziglang)"; return 1; }
    rustup target list --installed | grep -qx aarch64-unknown-linux-musl \
        || { echo "needs: rustup target add aarch64-unknown-linux-musl"; return 1; }
    CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_RUNNER="$qemu" \
        cargo-zigbuild test --profile ci --target aarch64-unknown-linux-musl \
            --package kjarni-transformers --lib -- --test-threads=1 --nocapture --skip gpu
}

# ── Coverage ─────────────────────────────────────────────────────

# Instruments every cargo build from here on. Profiles go to their own folder,
# one file per process, so the test binaries, the library the C#, C++, Python
# and Go suites load, and the CLI all add to one report.
setup_coverage() {
    command -v cargo-llvm-cov >/dev/null || { echo "--coverage needs cargo-llvm-cov: cargo install cargo-llvm-cov"; exit 2; }
    PLAIN_TARGET_DIR="$(realpath -m "${CARGO_TARGET_DIR:-$PWD/target}")"
    export CARGO_TARGET_DIR="$PLAIN_TARGET_DIR/coverage"
    eval "$(cargo llvm-cov show-env --export-prefix 2>/dev/null)"
    COV_DIR="$LOGDIR/coverage"
    rm -rf "$COV_DIR"
    mkdir -p "$COV_DIR/profiles"
    export LLVM_PROFILE_FILE="$COV_DIR/profiles/kjarni-%p-%m.profraw"
    # Symbols stay, so the report can name functions.
    export CARGO_PROFILE_RELEASE_STRIP=false
    # Fat LTO on instrumented code costs the most memory and time of the whole
    # build and changes nothing coverage measures.
    export CARGO_PROFILE_RELEASE_LTO=off
    export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
    BINDING_TIMEOUT=3600
    # Used and available memory every 5 seconds, to see the peak of the run.
    ( while sleep 5; do echo "$(date +%T) $(free -m | awk '/^Mem:/ {print $3, $7}')"; done ) \
        > "$COV_DIR/memory.log" &
    MEMORY_LOGGER=$!
    trap 'kill $MEMORY_LOGGER 2>/dev/null' EXIT
}

# A stage whose builds cannot be instrumented (wasm32, the aarch64 cross build)
# runs with plain builds, in the normal target folder.
uncovered() {
    [ "$COVERAGE" = 1 ] || return 0
    unset RUSTFLAGS LLVM_PROFILE_FILE CARGO_LLVM_COV CARGO_LLVM_COV_SHOW_ENV \
          CARGO_LLVM_COV_TARGET_DIR CARGO_LLVM_COV_BUILD_DIR
    export CARGO_TARGET_DIR="$PLAIN_TARGET_DIR"
}

coverage_report() {
    local host bin out="$COV_DIR"
    host="$(rustc -vV | sed -n 's/^host: //p')"
    bin="$(rustc --print sysroot)/lib/rustlib/$host/bin"
    bold "── Coverage ─────────────────────────────────────────"
    shopt -s nullglob
    local profiles=("$out"/profiles/*.profraw)
    shopt -u nullglob
    [ ${#profiles[@]} -gt 0 ] || { echo "  no profiles written"; return 1; }
    "$bin/llvm-profdata" merge -sparse "${profiles[@]}" -o "$out/kjarni.profdata" || return 1

    # Exactly the binaries this run built, asked of cargo (nothing is rebuilt).
    local objects
    objects=$( {
        cargo test --workspace --no-run --message-format=json --features kjarni-models/image-io
        cargo test --workspace --release --no-run --message-format=json --features kjarni-models/image-io
        cargo build --release --package kjarni-ffi --package kjarni-cli --message-format=json
    } 2>/dev/null | python3 -c '
import json, sys
seen = set()
for line in sys.stdin:
    try: m = json.loads(line)
    except ValueError: continue
    if m.get("reason") != "compiler-artifact": continue
    for f in ([m["executable"]] if m.get("executable") else []) + [f for f in m.get("filenames", []) if f.endswith(".so")]:
        if f not in seen and "/build/" not in f: seen.add(f); print(f)
')
    local args=(-instr-profile="$out/kjarni.profdata")
    local o first=1
    for o in $objects; do
        "$bin/llvm-objdump" -h "$o" 2>/dev/null | grep -q __llvm_covfun || continue
        if [ $first = 1 ]; then args+=("$o"); first=0; else args+=(-object "$o"); fi
    done
    # Test code and vendored code are not what the percentage is about.
    # Nor are the standard library and code generated into target/ by
    # dependencies' build scripts.
    local ignore='(/tests?/|/tests?\.rs$|_tests?\.rs$|/benches?/|/examples?/|/build\.rs$|/\.cargo/|/rustc/|/\.rustup/|/target/)'
    "$bin/llvm-cov" report "${args[@]}" -ignore-filename-regex="$ignore" > "$out/summary.txt" || return 1
    "$bin/llvm-cov" export "${args[@]}" -ignore-filename-regex="$ignore" -format=lcov > "$out/lcov.info"
    "$bin/llvm-cov" export "${args[@]}" -ignore-filename-regex="$ignore" -skip-expansions > "$out/coverage.json"
    "$bin/llvm-cov" show "${args[@]}" -ignore-filename-regex="$ignore" -format=html \
        -show-line-counts-or-regions -output-dir="$out/html" >/dev/null
    python3 scripts/coverage_gaps.py "$out/coverage.json" "$out/gaps.md" \
        --history "$LOGDIR/coverage-history.csv" --commit "$(cat "$LOGDIR/commit")"
    rm -f "$out/coverage.json"
    [ -n "${MEMORY_LOGGER:-}" ] && awk 'NR==1||$2>m{m=$2;t=$1} END{printf "  peak memory used: %d MiB at %s\n", m, t}' "$out/memory.log"
    dim "  report: $out"
}

# ── Summary ──────────────────────────────────────────────────────

summary() {
    echo
    bold "── Summary ──────────────────────────────────────────"
    for s in "${ALL_STAGES[@]}"; do
        [ -n "${RESULT[$s]:-}" ] || continue
        printf '  %-14s %-5s %4s min\n' "$s" "${RESULT[$s]}" "$(( ${ELAPSED[$s]:-0} / 60 ))"
    done
    echo
    # The report lists the model table, what this machine cannot run, and any
    # test that skipped for another reason, which fails the run.
    local publish=() cov=()
    [ "$PUBLISH" = 1 ] && publish=(--publish test-results)
    [ "$COVERAGE" = 1 ] && cov=(--coverage "$COV_DIR")
    python3 scripts/test_report.py "$LOGDIR" "${cov[@]}" "${publish[@]}" || FAILED=$((FAILED + 1))
    # Each run's report kept under a name of its own, so a later run of a few
    # stages, which rewrites report.md, never replaces a full run's.
    local keep="$LOGDIR/runs/$RUN_STARTED-$(cat "$LOGDIR/commit")"
    mkdir -p "$keep"
    cp "$LOGDIR/report.md" "$LOGDIR/report.json" "$LOGDIR/results.tsv" "$keep/"
    [ "$COVERAGE" = 1 ] && cp -r "$COV_DIR/summary.txt" "$COV_DIR/gaps.md" "$COV_DIR/html" "$keep/" 2>/dev/null
    dim "  kept: $keep"
    if [ "$COVERAGE" = 1 ] && [ "$PUBLISH" = 1 ]; then
        python3 scripts/test_report.py "$LOGDIR" --coverage "$COV_DIR" --publish coverage >/dev/null
    fi
    sed -n '/^## Skipped/,/^## /p; /^## Failed tests/,/^## /p' "$LOGDIR/report.md" | grep '^- ' | sed 's/^/  /'
    dim "  report: $LOGDIR/report.md   logs: $LOGDIR"
    echo
    if [ "$FAILED" = 0 ]; then
        bold "everything passed"
    else
        bold "$FAILED stage(s) failed, or tests skipped"
    fi
}

# ── Dispatch ─────────────────────────────────────────────────────

STAGES=()
for arg in "$@"; do
    case "$arg" in
        -x|--stop) STOP_ON_FAIL=1 ;;
        -v|--verbose) VERBOSE=1 ;;
        --coverage) COVERAGE=1 ;;
        --publish) PUBLISH=1 ;;
        --list) printf '%s\n' "${ALL_STAGES[@]}"; exit 0 ;;
        -h|--help) sed -n '2,34p' "$0" | sed 's/^# \?//'; exit 0 ;;
        *) STAGES+=("$arg") ;;
    esac
done
[ ${#STAGES[@]} -eq 0 ] && STAGES=("${ALL_STAGES[@]}")

mkdir -p "$LOGDIR"
# A stage's log from an earlier run would bring its skips into this summary;
# logs of stages not run this time are kept.
for s in "${STAGES[@]}"; do rm -f "$LOGDIR/$s.log"; done
rm -f "$LOGDIR/results.tsv"
# The commit the run tested, read by the report however long the run takes.
git rev-parse --short HEAD > "$LOGDIR/commit"
RUN_STARTED="$(date +%Y-%m-%d_%H%M)"
if [ "$COVERAGE" = 1 ]; then
    setup_coverage
    RELEASE_DIR="$CARGO_TARGET_DIR/release"
fi

for s in "${STAGES[@]}"; do
    fn="stage_${s//-/_}"
    if ! declare -F "$fn" >/dev/null; then
        echo "unknown stage: $s (see --list)"; exit 2
    fi
    run_stage "$s" "$fn"
done

if [ "$COVERAGE" = 1 ]; then
    coverage_report || { bold "coverage report failed"; FAILED=$((FAILED + 1)); }
    echo
fi
summary
exit $(( FAILED > 0 ))
