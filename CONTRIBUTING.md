# Contributing

Thanks for helping. Issues and pull requests are welcome at
[natsuku-lab/batchplan](https://github.com/natsuku-lab/batchplan).

## Building and testing

```bash
cargo build --release --all-targets --features usd
BATCHPLAN_REQUIRE_GPU=1 cargo test --release --features usd           # fails rather than skips the GPU tests without an adapter
cargo test --release --no-default-features --features plan            # the CPU-only planner build
cargo test --release --no-default-features                            # the onboard control build (no planners or GPU)
BATCHPLAN_REQUIRE_GPU=1 cargo test --release -p batchplan-data --features lerobot   # training data and its exports
cargo test --release -p batchplan-data --no-default-features --features lerobot     # the training data on the CPU-only planner build
cargo test --release -p batchplan-miru                                # the perception crate
cargo clippy --release --all-targets --features usd                   # zero warnings; CI denies them
cargo doc --no-deps --features usd                                    # zero warnings
(cd demos && cargo clippy --release --all-targets)                    # the Rerun demos, a crate of their own
(cd python && BATCHPLAN_REQUIRE_GPU=1 uv run pytest)                  # the Python bindings, built and tested through the package
(cd python && uv run python ../scripts/stubs.py)                      # the Python package's stubs, written again after a change to the bindings
scripts/check.sh                                                      # every lint CI runs, on every crate: run it before pushing
```

CI runs the same on Linux, with the GPU kernels on Mesa's llvmpipe, and builds on macOS, Windows
and aarch64 Linux. [Verification](docs/verification.md) says what each test pins down.

## Rules and style

[CLAUDE.md](CLAUDE.md) holds the design rules, invariants, style decisions and working rules, for
people and coding agents alike; [architecture.md](docs/architecture.md) says how the code fits
together. `scripts/check.sh` runs rustfmt with the style guide's options, some of which only
nightly rustfmt has (`rustup toolchain install nightly --profile minimal -c rustfmt`), and
checks `docs/api.md` against the rustdoc with a pinned nightly, `nightly-2026-10-21`
(`rustup toolchain install "$(scripts/api.py --nightly)" --profile minimal`).
It also runs [ast-grep](https://ast-grep.github.io)'s rules in `scripts/bool_arguments.yml`,
`scripts/index_fields.yml` and `scripts/shapes/` (code merged into one home stays there), from the
Python crate's dev group. `scripts/links.py` checks local Markdown links and cited test names.
For documentation edits, `scripts/check.sh --text` runs the text gates without building. `scripts/budgets.py --text --write` recounts the words on each guide and in total.

## Budgets

`scripts/budgets.toml` holds budgets for counts of the library: rows of `docs/api.md`, public
fields and options fields, lines of code and branches, functions over 70 lines, of more than 5
arguments or over a cognitive complexity of 15, blocks nested deeper than 4, the findings of
clippy's three lints of lossy casts (a cast can count twice), inlining attributes, conditions on
features, `#[non_exhaustive]` and files over 1,000 lines; and the words of the guides
(`README.md` and `docs/` but for the API, architecture, benchmarks and verification pages) and
of `AGENTS.md`, outside code blocks and without table pipes or HTML tags. `scripts/budgets.py`, which
`scripts/check.sh` and CI run, counts them (each is defined in it) and fails where a count differs
from its number:

- A count that fell: lower its number in the same change.
- A count that rose: bring it down again, or raise its number in the same change, where a reviewer
  sees it and asks why.

`scripts/budgets.py --write` sets every number to its count, after a rebase onto changes that moved
them or a new toolchain in `rust-toolchain.toml` (the clippy counts are its lints' findings); read
its diff before committing it.

## Review

Before pushing, run `scripts/check.sh`, then have the reviewer agent read the change. In
[Claude Code](https://claude.com/claude-code), ask for the `reviewer` agent on your branch
([`.claude/agents/reviewer.md`](.claude/agents/reviewer.md)). It checks the change against the
rules in [CLAUDE.md](CLAUDE.md): correctness, the CPU/GPU twin and the other invariants,
deep-module design, the style guide, tests that fail on the unfixed code, measured performance and
docs that match the code. It reports each defect with the input that shows it. Fix what it finds,
or say in the pull request why a finding does not apply.

## Releases

Merging is not releasing. Changes collect on `main` and ship together, so a version stands for a
batch of changes rather than for each one.

- **The changelog.** A change a user would notice adds a line to `## [Unreleased]` in
  [CHANGELOG.md](CHANGELOG.md), under Keep a Changelog's headings (Added, Changed, Removed,
  Fixed). Mark with **Breaking:** whatever
  breaks code written against the last release.
- **Before a release.** A project that needs a merged change before it ships pins its commit,
  `batchplan = { git = "https://github.com/natsuku-lab/batchplan", rev = "<commit>" }`, and goes
  back to a version when the release is out. crates.io takes no crate with a git dependency, so
  this is for applications and unpublished crates. To try the changes from crates.io, cut a
  pre-release: `0.10.0-beta.1`, then `0.10.0-beta.2`. Cargo picks a pre-release only for a
  requirement that names one, so users of `0.9` never get it. One beta may break the last, and a
  requirement of one takes the next, so a project trying a beta pins it exactly
  (`batchplan = "=0.10.0-beta.1"`).
- **Patch or minor.** `cargo semver-checks --release-type minor`
  (`cargo install cargo-semver-checks --locked`) fails on a change to the interface that breaks
  the latest release on crates.io. It calls such a change major, which before 1.0 means the next
  minor version. A call that now behaves differently can break callers too, which only a reader
  sees. A batch that breaks nothing is a patch, even one that adds to the interface. Breaking
  changes wait on `main` for the next minor version.
- **When.** A patch whenever a fix should reach crates.io users. A minor release at most every
  two weeks, once a beta of it has run in the projects that use batchplan,
  [batchplan-ros](https://github.com/natsuku-lab/batchplan-ros) among them. A patch for a release
  that `main` has moved past with breaking changes goes on a branch from that release's last tag
  (`0.9.x` from `v0.9.0`). Changes reach the branch by pull request, so CI runs on them, and their
  changelog lines go to `main` too.
- **Three crates, one tag.** batchplan, the perception crate in `miru/` and the training-data
  crate in `datagen/` carry one version and ship together under one tag. The perception crate's
  package is `batchplan-miru`, as `miru` was taken on crates.io, and its library is still `miru`:
  code writes `use miru::..`. A dependent names it
  `miru = { package = "batchplan-miru", version = "0.18" }`. The training-data crate's package
  is `batchplan-data` and its library `batchplan_data`; it has no release on crates.io yet, and
  its first is batchplan's next.
- **Cutting one.**
  1. Set `version` under `[workspace.package]` in `Cargo.toml`, which every crate takes, the
     `batchplan` requirement under `[workspace.dependencies]` to the same, and `version` in
     `python/Cargo.toml` (the Python package's). The next build of each crate updates
     `Cargo.lock`, `demos/Cargo.lock` and `python/Cargo.lock`, and `scripts/check.sh` builds all
     three.
  2. For a release, not a beta, move the lines under `## [Unreleased]` to a new
     `## [0.10.0] - date`, and point the compare links at the end of the file at it.
  3. Open a pull request with the version changes, commit message `batchplan 0.10.0`, and merge
     it into `main` after the required checks pass. Wait for core CI on the merged commit too.
  4. `git tag -a v0.10.0 -m "batchplan 0.10.0" && git push origin v0.10.0`. The release workflow
     requires the tagged commit to be on `main` with a successful core CI push run on that exact
     commit, checks that the tag names the crates' version and that `cargo semver-checks` passes. It
     builds and tests Python wheels for Linux (x86-64 and ARM64), macOS (Intel and Apple Silicon)
     and Windows (x86-64), and builds and tests the source distribution. Once these pass, macOS
     aside, it publishes batchplan to crates.io, then `batchplan-miru` and `batchplan-data` once
     batchplan's version is on the index, and the Python package to PyPI as `batches`. The macOS
     wheels join the PyPI release when they pass: GitHub often cancels a macOS job it found no
     runner for, and then rerunning the failed jobs adds them.
     Rust's `0.10.0-beta.1` becomes Python's `0.10.0b1`; the import remains `batchplan`.
     Both registries use trusted publishing through `.github/workflows/release.yml` in the
     `release` environment, restricted to `v*` tags. No upload token is stored in GitHub.
     Pull requests that change Python packaging run the builds without publishing; a manual
     run also only builds. If PyPI fails after crates.io succeeds, rerun the failed job, not
     the completed crates.io job. Published versions cannot be replaced: fix a bad release
     with a new version and tag. If the tag is pushed before core CI finishes, wait for CI to pass
     and rerun the failed release jobs. Release tags cannot be moved or deleted. Publishing from a
     maintenance branch requires extending the release gate and CI to protect that branch first.
  5. After a release, move batchplan-ros to it.
- **1.0** waits for an interface we mean to keep. Two-digit minor versions until then are usual
  for Rust crates: nalgebra, glam and rapier are past 0.30. One decision comes first: how options
  and problems grow. Today a new field breaks callers' struct literals, and after 1.0 each one would
  take a major version.

## License

Contributions are dual-licensed under MIT or Apache-2.0, as the project is, unless you say
otherwise.
