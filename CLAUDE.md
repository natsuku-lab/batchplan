# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

batchplan is a Rust library for batched, collision-aware robot motion generation: IK and trajectory optimization over thousands of seeds, problems and worlds at once. It runs on any GPU wgpu supports (Vulkan, Metal, DX12) without CUDA or ROCm, and its CPU implementation produces the same numbers. A primary purpose is generating robot-learning training data: nominal demonstrations plus *recoveries* from perturbed states, exported as `.npy` arrays or LeRobot v3.0 datasets.

## Commands

```bash
cargo build --release --all-targets [--features lerobot] [--no-default-features [--features plan]]   # without `gpu`: CPU only, no wgpu; without `plan`: onboard kinematics/dynamics/collision/timing only
BATCHPLAN_REQUIRE_GPU=1 cargo test --release                    # every test, the guides' code included; without the env var, GPU tests skip silently when no adapter exists
BATCHPLAN_REQUIRE_GPU=1 cargo test --release --features lerobot # + the export tests and the README's and training-data guide's code
BATCHPLAN_REQUIRE_GPU=1 cargo test --release --features usd     # + the OpenUSD tests
cargo test --release --test gpu trajopt_directions_match_cpu_element_wise   # one test of one file in tests/
cargo fmt --check && cargo +nightly fmt --check -- --config imports_granularity=Module,hex_literal_case=Lower,format_macro_matchers=true   # 100 columns; the second checks the style guide's nightly-only options (CI runs both)
cargo clippy --release --all-targets [--features lerobot,usd | --no-default-features [--features plan]]   # zero warnings everywhere; CI denies them (lints in Cargo.toml)
cargo build --release --lib --target aarch64-unknown-linux-gnu --no-default-features [--features plan]     # the onboard and CPU-only robot builds CI checks
cargo doc --no-deps --features lerobot,usd                      # keep at zero warnings
scripts/check.sh                                                # every lint CI runs (rustfmt stable and nightly, clippy in each feature set, docs), on the library and demos/, warnings denied; run before every push
git tag -a v0.10.0 -m "batchplan 0.10.0" && git push origin v0.10.0   # a release or a beta (v0.10.0-beta.1), cut as CONTRIBUTING.md#releases says; release.yml runs cargo semver-checks and publishes to crates.io
cargo run --release --example <name> [-- args]                  # each example's header says what it runs and takes (examples/); the benchmark commands are in docs/benchmarks.md#reproducing
cargo run --release --features lerobot --example datagen -- --lerobot data/lerobot_demo 512 20   # --pick-place for pick-and-place, --file-mb N to split files sooner
REMOTE=user@host SSH_OPTS='...' scripts/sync.sh '<command>'     # rsync to ~/batchplan on a GPU box and run there
(cd demos && cargo clippy --release --all-targets && cargo run --release --bin handover -- 16 --save handover.rrd)   # Rerun demos: handover, pick, tasks, perception, replan (demos/README.md)
(cd python && BATCHPLAN_REQUIRE_GPU=1 uv run pytest)            # the Python bindings (python/, PyO3 and maturin), built and tested through `import batchplan`
(cd python && uv run --with mujoco python -m oracle --device both)   # the oracle (python/oracle/): a two-armed robot's tasks in MuJoCo through the Python package, measured in the simulator; a release check (docs/oracle.md)
cargo test --release -p batchplan-miru                          # miru (miru/), the workspace's other crate: what depth cameras show, as objects; its own rules and commands are in miru/AGENTS.md
```

Checking a LeRobot export with the real package needs a git-ignored `.venv`:

```bash
uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python "lerobot[dataset,training]==0.6.1"
.venv/bin/python scripts/validate_lerobot.py data/lerobot_demo
.venv/bin/lerobot-train --dataset.repo_id=local/batchplan --dataset.root=data/lerobot_demo --policy.type=act \
  --policy.device=cpu --policy.push_to_hub=false --steps=50 --batch_size=16 --num_workers=0 --save_checkpoint=false --wandb.enable=false --log_freq=10
```

In the same `.venv`:
- Rendering camera videos into an export with MuJoCo: `uv pip install --python .venv/bin/python mujoco fast-simplification`, then `scripts/replay_mujoco.py <dataset> <out_dir>`. It reads `meta/replay.json` (finger joints, cameras), which the exporting example writes.
- Checking scene bodies (`World::bodies`, `World::load`) against MuJoCo: `(cd python && uv run --with mujoco python ../scripts/validate_bodies.py [scene.xml ...])`, on its own scenes without an argument.
- Checking an MJCF robot against MuJoCo (kinematics, joints, contact excludes, self-collision, IK, plans): `(cd python && uv run python ../scripts/validate_mjcf.py model.xml [--ee SITE ...] [--lock JOINT=VALUE ...])`. `python/tests/test_mujoco.py` runs both scripts' checks; the dev group's `mujoco-core` brings MuJoCo.
- Checking USD loading against Pixar's `usd-core`: `uv pip install --python .venv/bin/python usd-core && .venv/bin/python scripts/validate_usd.py`, which runs `examples/usd_fk.rs` (feature `usd`) for batchplan's side.

## Design rules

These decisions are settled. Keep to them unless the user decides otherwise.

- **Batch-first.** Every query covers many items. Items reference worlds by index (`item_world`, `IkProblem.world`, `PlanProblem.world`), so one call spans many scenes.
- **Worlds live on the device.** `Device::upload(&[World]) -> Worlds` prepares worlds once (GPU buffers, CPU rotation matrices); every algorithm takes `&Worlds`. Each backend's `upload` returns its own form, which `Worlds::prepared` hands back. `npy::export` and `lerobot::export` take the `Robot` and `&[World]` (pass `&worlds`: `Worlds` derefs to the worlds uploaded). `Device::with_robot` shares the device id (and the GPU context or thread pool), so worlds stay valid when the robot changes, as with `Robot::attach`. Attached objects are fixed links appended after every robot link. A problem's `holding` is grouped inside the call (`held::by_hold`): each distinct hold runs on a `with_robot` device of its own, its spheres kept on the device (`held::Fits`).
- **One public handle, two hidden implementations.** `Device` (`device.rs`) is the only way to run batched work. `CpuBackend` and `GpuBackend` sit behind the crate-private `Backend` trait. Never make `Backend` public, and never add a way to call a backend that bypasses `Device`.
- **`Device` validates every batch** (array shapes, world indices, the device the worlds were uploaded to) before either backend sees it, so malformed input is an `Err` on both devices. New `Device` entry points must go through `check_batch`.
- **Algorithms are separate modules over shared types.** `ik`, `trajopt`, `timing`, `datagen`, `npy` and `lerobot` are plain functions taking `&Device`, `&Worlds` and the `types` (`Pose`, `JointTrajectory`, `Solved`). There are no planner plugins and no runtime configuration.
  - Algorithm modules own seeding (the shared `rng::Rng`), validation and selection, so both devices see bit-identical inputs.
- **Results carry their problems.** Use `IkResult::solved()` / `PlanResult::solved()`, which yield each problem with its best solution. Take the world from the problem, never from its position in the list.
- **Small interfaces.** `Robot` exposes accessors and pose queries only; its internals are `pub(crate)`. Prefer deepening an existing module to adding a new public one.
- **Compositions are built from the public primitives.** Nothing inside `pick` or `place`, or any call that composes others, does what a caller cannot do with `solve_ik`, `follow`, `plan`, `join` and the worlds' touches: where one needs more, that becomes a primitive first (`Touch::held`; `holding` on the problems of `solve_ik`, `follow`, `plan` and `join`). An abstraction has defaults and the options to change them, as which steps run and what each is checked against; a harness's policy (which try comes first, what it prefers) is composed outside the library.
- **Loaders stay thin.** A loader (`urdf.rs`, `mjcf.rs`, `usd.rs` behind feature `usd`) only translates a file into the crate-private `Model` (`description.rs`): a `RobotDescription` and static scene shapes. Kinematics, sphere fitting, self-collision analysis and `World::load` work on those, never on a file format. Format semantics are translated, not approximated away: MJCF mesh geoms become `Geometry::ConvexHull` because MuJoCo collides their hulls.
- **Distance grids err toward collision.** `sdf.rs` builders store at most the true signed distance per point, minus half a voxel diagonal (trilinear interpolation's largest overestimate). Keep that invariant when touching a builder; `tests/sdf.rs` checks it.
- **Typed errors at the surface.** Public functions return `batchplan::Error` (`error.rs`). A host matches on its kinds, so choose the kind deliberately (`ensure_input!`/`input!` for bad input), and name what was rejected and the value given. The format loaders and robot building keep `anyhow` internally for context chains; `Robot::load`, `World::load` and `CollisionModel::load` turn them into `Error::Load` with the path.
- **Embeddable.** Each device owns its rayon pool (`Device::cpu_threads`; the GPU device's has one thread per core).
  - Every parallel loop in `cpu.rs` and `gpu.rs` runs inside `self.pool.install` or on `cpu::run_searches`' broadcast, never on the global pool. `tests/threads.rs` counts OS threads; `tests/budget.rs` checks that a busy global pool does not hold up GPU plans.
  - Batches too small to be worth handing over (`SMALL_BATCH` clearances, `SMALL_EVALUATION` evaluations, a single search) run on the calling thread.
  - A loop over items that each run calls of a device (IK, a search, a tool path, a plan), as the candidates of each held object and each set of finger values do, runs through `Device::in_turns`, never a bare `par_iter`: such a call waits for work it hands the device's threads, and a thread that waits takes up another item on top of its own, so a few hundred at once overflow its stack. `in_turns` keeps as many in hand as the device has threads.
  - `Robot::attach` covers boxes, spheres, capsules and thin or slender cylinders directly (`spheres::cover_primitives`, microseconds) and fits other shapes on the caller's pool, or on the calling thread with plain loops (`spheres::fit(.., parallel: false)`), not on a local pool: one built with `use_current_thread()` leaves the thread registered with rayon for good, and every parallel loop it starts afterwards runs on that one thread.
  - `PlanOptions::time_budget` becomes a deadline passed to `Backend::search` (checked before every edge check) and `Backend::trajopt`. Without one, nothing waits or checks the clock, and results are deterministic.
- **USD stays optional.** The `openusd` crates are pinned exactly (`=0.7.0`, pre-1.0) and only built with feature `usd`.
- **Standalone, with optional bridges.**
  - The core has no middleware and reads no environment variables; only tests and examples do (`BATCHPLAN_REQUIRE_GPU`, `BENCH_LLVMPIPE`).
  - The Python bindings are a crate of their own (`python/`), an adapter over the public API: each value class holds the Rust value and names every field (`value_class!`), so a field added in Rust fails to build there until it is bound.
  - LeRobot export is behind the `lerobot` cargo feature, so the Arrow/Parquet dependencies stay optional.
  - `miru/` is a crate of its own in the workspace, published as package `batchplan-miru` with the library's version and in its release (its library is still `miru`): what depth cameras show, as objects. It is built on the library's public interface and the library never depends on it, in code, tests, examples or docs' code; what it needs of the library that the library does not offer becomes a public primitive of the library's first (`Device::install`, `sdf::on_shapes`).

## Invariants when editing

How the pieces work is in [`docs/architecture.md`](docs/architecture.md) and each module's doc comment. What is listed here must stay true for callers. A rule belongs here when it guards correctness or a promise the library makes, never to hold a measurement in place.

- **Remove the constraint; do not build around it.** Before adding a workaround to hot code (a second compiled copy, a cutoff constant, an inlining attribute, generated source, a rule in this file), name the constraint that makes it necessary and try removing that first. A workaround that stays carries the measurement that defends it in its comment, and goes when its constraint does.
- **The CPU and the GPU agree, by equivalence.** Both compute the same costs and gradients within `f32` tolerance and return valid, collision-free results. `cpu::collision` is the scalar reference the SIMD lanes and the kernels are held to (`lanes_match_the_scalar_twin_on_every_robot`, `tests/gpu.rs`, `tests/device.rs`). A change to the math, or to what collides, lands on both sides in the same change, with a parity test. The two need not be the same code function by function, nor the same to the bit: a kernel may take the structure a GPU wants (workgroup memory, subgroup reductions, fused passes, state kept on the device) as long as the parity tests hold. Grid building is held the same way (`grids.wgsl` / `sdf.rs`).
- **A link's bounding sphere holds its spheres whole.** Every check that rules a link out by `Robot::link_bounds` relies on it: each sphere at its full radius for the world's checks, and with its self-collision buffer where that widens it for the robot's own.
- **Shared structs are declared once** with `shader_struct!` in `gpu.rs`, and their WGSL is generated from it; WGSL structs pad to 16 bytes, so pad the Rust side to match. A kernel parameter goes in the right struct, is filled in `GpuBackend`, read as `P.<field>`, and mirrored in `cpu.rs`.
- **Workgroup memory is written before it is read, and lanes meet at barriers.** Pipelines skip workgroup zero-initialization, and lane kernels have no early returns.
- **Angles past a bound are one angle on the GPU.** Drivers approximate `acos` and `atan2` (RADV: 1e-4 rad, and 2e-5 of the angle), so a residual written as the difference of two angles is swamped where it is small. Rotate by the bound and take one `atan2`, as `angle_past` does; `sin` and `cos` are good to 3e-7. It holds because the bound is above zero (`ROTATION_FLOOR`): with a bound of zero the one angle would meet `atan2`'s cut at pi.
- **No fixed size limits on robots.** Per-configuration state lives in buffers sized to the robot and reused per thread; hot loops neither allocate nor clear.
- **Searches allocate nothing per query** (they reuse the buffer their thread lends them) and are built on the thread that runs them (`edges::Deferred`): glibc's allocator serializes a batch's threads otherwise.
- **SIMD dispatch happens once** per search or run of eight configurations, with no closure between the dispatch and the vector operations: a closure loses the dispatched level and runs about seven times slower.
- **A call's results do not depend on the batch.** A problem solves the same alone or among thousands, and without a time budget nothing reads the clock. Devices agree by equivalence (above): IK on a GPU rounds unlike the CPU, and by its lane count, so plans to poses, which `plan` solves IK for, inherit that.
- **Continuous joints** are checked and clamped with `Robot::bounds` / `Robot::within`, never `lower` / `upper`.
- **Timing does not depend on how finely a path is split.** A path split at its spans' middles (`spline::split`) is the same curve and must time within 3% of it (`a_split_path_takes_as_long`): `join` splits paths to space them alike, and tool paths are dense.
- **Being removed: leave working, add nothing in their style.**
  - Kernel loops written out as source (`loops_written_out`, `WRITTEN_OUT`): naga's loop counters are off behind one audited `unsafe` block (`build_kernels`) and one hand's least squares is ordinary WGSL over vectors (`Chol6`); the loops still written out (over the joints, and over the stacked hands' vectors of four joints) go when what they index stays in registers without a constant index.
  - The cutoff on screened IK seeds (`SCREENED_SEEDS`), which a selection that is a reduction does not need.
  - Type parameters and duplicated functions that exist only to steer the inliner.
  - Private arrays indexed at run time in the collision kernels past 64 link pairs or 32 joints (Mesa's RADV spills them, DX12's FXC refuses them): the answer is spheres placed in the world once per forward-kinematics pass, not more unrolling.

## Docs

- Study design precedents privately. In PR descriptions, release notes, documentation and code comments, describe what batchplan does in its own terms. Keep planner comparisons in the benchmarks.

- `README.md` is for people who use the library: the pitch, install, three quick-start snippets, the comparison, links and limitations. Everything else lives in `docs/`, one page per topic (`docs/README.md` indexes them). A page owns its topic; others link to it rather than repeat it.
- `AGENTS.md` is for coding agents that use the library: conventions, lifecycle, a task-to-call table, qualifying a robot, the output contract, a diagnosis checklist and footguns, each linking to the page that owns it. A change to what an agent must know (a convention, a failure reason, a call's cost) updates it too.
- `.claude/skills/create-oracle/` takes an agent from an MJCF robot and a list of tasks to a running oracle (`python/oracle/` is its worked example); `.agents/skills/create-oracle` links the folder for Codex. Write it from a finished oracle: a change to the oracle's code or what it found updates it.
- `AGENTS.override.md` links to this file, so Codex reads it here instead of `AGENTS.md`. `.agents/skills/` gives Codex the max-speed skill and the two reviewers, the library's and `miru`'s. Codex follows a linked skill folder but not a linked `SKILL.md`, so each reviewer's file lives there and `.claude/agents/reviewer.md` and `.claude/agents/miru-reviewer.md` link to them.
- Every Rust block in the README, `AGENTS.md` and the guides compiles as a doctest (`lib.rs`, `mod guides`; the README and `training-data.md` need `--features lerobot`). Mark them `rust,no_run` and run each once by hand when it changes.
- Numbers in the docs come from runs you can name: `docs/benchmarks.md` says how each was measured and how to reproduce it. When a change moves a number, rerun it and update every page that quotes it.
- A change a user would notice adds a line to `## [Unreleased]` in `CHANGELOG.md`, with **Breaking:** on what breaks code written against the last release. Merging is not releasing: releases batch what `main` collects (`CONTRIBUTING.md#releases`).
- This file holds lasting rules, not a log of changes: how the code works belongs in `docs/architecture.md` and the modules' doc comments. No page quotes test counts or lists the test files, which every new test would change.

## Style

The code follows [Google's Rust style guide](https://google.github.io/styleguide/rustguide.html). Lints check what they can: `[lints]` in `Cargo.toml` and `demos/Cargo.toml` for every target, and `lib.rs`'s attributes for the library alone (`missing_docs`, `missing_debug_implementations`, `unreachable_pub`, `unsafe_code` (denied but for one audited block, which builds the kernels without naga's loop counters, its `SAFETY` comment naming why every kernel loop ends), `must_use_candidate`, `unwrap_used` and `clippy.toml`'s ban on reading environment variables outside tests). Bun's rules that suit a library are lints too: no `todo!`, `unimplemented!` or `dbg!`, lazy defaults (`or_fun_call`), `clone_from` over assigning a clone, and a reason on every `allow`, as `expect` where the lint must keep firing. Decisions the guide leaves to the codebase:
- **Formatting.** rustfmt's defaults at 100 columns. Comments wrap at 100 too; the examples' hand-aligned usage blocks stay aligned. Long string literals are left as rustfmt leaves them.
- **Imports.** No globs, except `use super::*` in test modules and the rayon, fearless_simd and pyo3 preludes. Free functions are called through their module (`world::box_distance`, `datagen::handover`, `batchplan::plan`). Types are imported by name, except wgpu's and rerun's and names that would clash (`urdf_rs::Pose` beside `Pose`, `npy::ExportOptions` beside `lerobot::ExportOptions`, `Result`, `Error`, `Value`). A trait whose methods one function calls is imported in that function. Groups: std, external crates, then the crate.
- **Modules.** A module with children only declares and re-exports them: `rrt.rs` holds `rrt/connect.rs` (the search, its trees and samples) and `rrt/ahead.rs`, and what the helpers read of `Connect` is `pub(super)`.
- **API.** Constructors that return a `Result` are `try_new`. Public returns use named fields, not tuples (`Distance`, `Clearance`, `lower_corner`/`upper_corner`). Names are spelled out (`rotation_weight`, `acceleration_weight`, `gradient`), except terms of the field (`dof`, `ee_links`, `q`, `fx`, `dt`). `#[non_exhaustive]` marks what callers read but never build (results, `Trajectory`, `Recovery`) and the enums that may grow (`Obstacle`, `Occlusion`, `Origin`, `Error`); options, problems and value types (`Pose`, `JointState`, `PickPlace`, `Demonstration`, which exporters take from callers too) keep struct literals, under the guide's exceptions for struct update syntax and fixed structures. Options structs implement `Default`.
- **Implementation.** `expect` says why it cannot fail. Iterator chains are named before a `for` loop rather than built in its header, and sequential `for_each` is a `for` loop (rayon's parallel `for_each` stays). Assertions say why they hold. Tests never read through a poisoned mutex. Bare `bool` arguments carry a comment (`/* parallel */ true`).

## Working rules

- **Run `scripts/check.sh` and the reviewer before every push.** The script runs every lint CI runs, on the library and on `demos/`, which `cargo fmt` at the root does not reach. The reviewer agent (`.claude/agents/reviewer.md`) checks the change against these rules and reports verified defects. What a change touches under `miru/` goes to that crate's own reviewer instead (`.claude/agents/miru-reviewer.md`), which holds it against scenes of known truth read through three cameras and against its fit with the library; a change to both goes to both, each for its part.
- **Tests earn their place.** A test guards something load-bearing that can break silently: collision correctness, kinematics against a reference (MuJoCo, the scalar reference), results that do not depend on the batch, a consumer's flow end to end, a bug that happened. Not one per option, error message, doc sentence or bound field, and not a second that fails for the same reason as the first: widen a strong test (a parity test, the twin test) before adding one, and delete a test that no longer earns its place.
- **Plant the bug for those.** A load-bearing test is shown to fail on the unfixed code: one plant, the bug the test exists for. Assert that its inputs exercise the code (the smoothness test asserts its path isn't straight, because a straight path has zero smoothness gradient). No plants for wording, validation or pass-throughs.
- **Test through the interface** (`Device`, `solve_ik`, `plan`, the exporters). Internal unit tests are only for internal seams, such as sphere pairs and `unmet_limits`.
- **Compare optimizer steps by direction, not position.** The line search scales each L-BFGS step, so `step_directions` in `tests/gpu.rs` scales each path's step to its largest entry: step 1 is the negative gradient, later steps the two-loop recursion. Outcomes are compared through the full trajectory cost (`trajopt_lowers_the_cost_as_far_as_the_cpu`).
- **Performance claims need an A/B comparison on one machine.**
  - Build the previous commit in a `git worktree` with its own `CARGO_TARGET_DIR`, and alternate runs with the current code.
  - Check the load first; the dev machines often run other heavy work.
  - A single run proves nothing.
  - Cover every class the change touches (CPU and GPU, each robot, batch sizes); none may regress.
- **An inlining attribute carries its measurement.** `#[inline(always)]` or `#[inline(never)]` on hot code says in its comment what it bought and on which build; one without a measurement is removed and the removal measured. This workspace builds batchplan as one codegen unit (`Cargo.toml`) and a crate that depends on it builds it in sixteen, so a hot-path A/B covers both (`--config 'profile.release.package.batchplan.codegen-units=16'`), on x86 and on Apple silicon.
- **`unwrap`/`expect` only for invariants you can prove.** Fallible paths return errors.
- **The repo is public.** Keep hostnames, usernames and account details out of committed files.
- **Comments only for what the next reader can't quickly recover from the code.** No comments referencing conversation context. If a workaround needs a paragraph of justification, fix the code instead.
