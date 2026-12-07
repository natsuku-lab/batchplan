#!/usr/bin/env bash
# Every check CI's lint, demos and python jobs run, on the library, `miru`, `datagen`, the demos
# crate and the Python bindings: rustfmt with the style guide's options (stable, then the ones only
# nightly has), clippy with each feature set, the docs and ruff on the Python, all with warnings
# denied, the Python package's stubs and types, then the comments on bare `bool` arguments, the public surface's typed indices, the
# exhaustive reports, the rules in scripts/shapes/ and the library's budgets. Run it before every
# push.
#
#   scripts/check.sh
set -euo pipefail
cd "$(dirname "$0")/.."
# What a hand holds is `RobotPart::Held`, never a link's name: the name is spelled once, in its
# constant in src/held.rs (the changelog keeps the releases that named it).
if [ "$(git grep -c '"held [b]y hand' -- ':!CHANGELOG.md')" != "src/held.rs:1" ]; then
  echo "the held link's name, spelled outside its constant:"
  git grep -n '"held [b]y hand' -- ':!CHANGELOG.md'; exit 1
fi
if named=$(git grep -niwE 'miru|batchplan[-_]data|datagen' -- src tests examples); then
  echo "src, tests, examples: miru or batchplan-data named:"; echo "$named"; exit 1
fi
# The repository is public: no committed file holds a home directory's path.
if paths=$(git grep -naE '/(Users|home)/[A-Za-z]'); then
  echo "home directories named:"; echo "$paths"; exit 1
fi
# A lint is silenced with `expect`. clippy's `allow_attributes` sees outer attributes only, so an
# inner `allow` and one inside `cfg_attr` are found here; none is exempt.
if allowed=$(git grep -nE '#!\[allow\(|cfg_attr\(.*allow\(|^[[:space:]]*allow\(' -- '*.rs'); then
  echo "allow, where expect is the rule:"; echo "$allowed"; exit 1
fi
# rustfmt leaves the bodies of the bindings' `value_class!` alone, so their lines are checked here.
if long=$(grep -n '.\{101,\}' python/src/*.rs); then
  echo "python/src: lines over 100 columns:"; echo "$long"; exit 1
fi
scripts/links.py
if [[ "${1:-}" == --text ]]; then
  scripts/budgets.py --text
  echo "text checks pass"
  exit 0
fi
# As CI sets them; the checks build in a directory of their own, so the flags leave the usual
# build alone.
export RUSTFLAGS="-D warnings" RUSTDOCFLAGS="-D warnings"
export CARGO_TARGET_DIR="${CHECK_TARGET_DIR:-$PWD/target/check}"
nightly=(--config imports_granularity=Module,group_imports=StdExternalCrate,hex_literal_case=Lower,format_macro_matchers=true)
for crate in . demos python; do
  (cd "$crate" && cargo fmt --check && cargo +nightly fmt --check -- "${nightly[@]}")
done
cargo clippy --all-targets
cargo clippy --all-targets --features usd
cargo clippy --all-targets --no-default-features --features plan
cargo clippy --all-targets --no-default-features
cargo doc --no-deps --features usd
cargo doc --no-deps --no-default-features
# docs/api.md is written from the rustdoc, with the nightly scripts/api.py pins.
scripts/api.py --check
cargo clippy -p batchplan-miru --all-targets
cargo clippy -p batchplan-miru --all-targets --features gpu
cargo doc --no-deps -p batchplan-miru
cargo clippy -p batchplan-data --all-targets
cargo clippy -p batchplan-data --all-targets --features lerobot
cargo clippy -p batchplan-data --all-targets --no-default-features
cargo doc --no-deps -p batchplan-data --features lerobot
(cd demos && CARGO_TARGET_DIR="$CARGO_TARGET_DIR/demos" cargo clippy --release --all-targets)
(cd python && CARGO_TARGET_DIR="$CARGO_TARGET_DIR/python" cargo clippy --all-targets)
(cd python && uv run --only-group dev ruff check . && uv run --only-group dev ruff format --check .)
# The Python package's stubs are what scripts/stubs.py writes from the built module, and stubtest
# holds them to it; basedpyright checks the package, the oracle and tests/test_typing.py, whose
# wrong lines must fail. Both need the extension, which uv builds where the bindings changed.
(cd python && uv run python ../scripts/stubs.py --check && uv run basedpyright)
# CLAUDE.md's rule that a bare `true` or `false` argument carries a comment, which no lint checks.
uv run --project python --only-group dev ast-grep scan --rule scripts/bool_arguments.yml
# Hands, worlds and obstacles in the public surface are their newtypes, not bare integers.
uv run --project python --only-group dev ast-grep scan --rule scripts/index_fields.yml
# Failures, statuses and contacts are exhaustive: callers match them whole.
uv run --project python --only-group dev ast-grep scan --rule scripts/exhaustive.yml
# Code merged into one home is not written again elsewhere: a rule file per part of the tree.
shapes=(scripts/shapes/*.yml)
if [ ! -e "${shapes[0]}" ]; then
  echo "scripts/shapes/ holds no .yml rule file"; exit 1
fi
for r in "${shapes[@]}"; do
  uv run --project python --only-group dev ast-grep scan --rule "$r"
done
# The library never depends on `miru` or `datagen`: no dependency of any kind, and nothing of it
# names them, by package, library or directory.
cargo metadata --format-version 1 --no-deps | python3 -c 'import json, sys; deps = [d["name"] for p in json.load(sys.stdin)["packages"] if p["name"] == "batchplan" for d in p["dependencies"]]; found = [c for c in ("batchplan-miru", "batchplan-data") if c in deps]; sys.exit(f"batchplan depends on {found}" if found else 0)'
scripts/budgets.py
echo "every check passes"
