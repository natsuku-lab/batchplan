---
name: max-speed
description: Make batchplan faster, or prove a change costs no speed. Use for IK, planning, trajectory optimization or kernel work on the GPU or CPU - latency, throughput, where the time goes, A/B runs, what a check costs.
---

# Max speed

Speed here is found by measuring and kept by proving no class got slower. CLAUDE.md's working rules say how an A/B is run; this adds what they leave out.

## First, the constraint

The large wins are structural, and they come from removing a constraint, not from tuning around it. Before shaping code for a few percent, ask what forces the cost: a dispatch per step, state that round-trips through global memory or the host, a pass over everything where a part would do, work repeated per item that could be done once. A workaround (a second compiled copy, a cutoff, an inlining attribute, generated source) is the last resort: it carries its measurement in its comment and goes when its constraint does. A three percent found by code shape is not worth a rule.

## The loop

1. **Split the time.** For the batch size in question, name the largest term: host work around the call (seeding, uploads, copies, assembling results), fixed cost per GPU call, serial steps, or total GPU work. `cargo run --release --example latency [-- --cpu]` times one call by kind. Done when you can say which term the change moves and what its floor is.
2. **Look at what else is running** before timing, your own stray processes included (`ps -Ao pcpu,comm -r | head` on macOS, `ps -eo pcpu,comm --sort=-pcpu | head` on Linux). A difference counts once it exceeds the spread between rounds. On a machine that stays busy, compare the best and the lower quartile of many alternated rounds, and the instructions a one-thread probe retires, which load moves far less than time (`/usr/bin/time -l` on macOS, which counts the kernel's work too; `perf stat -e instructions:u` on Linux, with `kernel.perf_event_paranoid` at 2 or below); where the outputs are bit-identical and the path's source is unchanged, a moved count is how the crate compiled, not work added, and the times and `nm -n` say whether it costs. Compare against main's code run beside the change, never against a number in the docs. A call of a few milliseconds on all threads lasts as long as its most preempted thread: under load, judge it on one thread.
3. **Attribute by switching one thing.** To say what a check or a transformation costs, build one scratch binary that toggles only that. A comparison against an older commit blames the wrong change. After putting a toggled or planted file back, `touch` it: cargo compares modification times, so a file restored with `mv` from a copy older than the build leaves the toggled build in place, and the next run measures the toggle again. To see where two builds differ, profile both (`samply record`) and sum the samples per function against `nm -n`, self and inclusive; `objdump -d` shows a function's size, its stack frame and whether it calls its callees or inlines them. Keep worktrees and target directories out of `/tmp`: macOS empties it when the disk runs low.
4. **Every class.** 1, 10, 100 and 1,000+ items; with collision spheres and without; IK with the push and without; hands that share joints; a robot of several hundred spheres; another robot; plans past obstacles. Metal, RADV and NVIDIA disagree, so a kernel change is measured on each. A CPU change is measured on x86 and on Apple silicon, built in one codegen unit and in sixteen (`--config 'profile.release.package.batchplan.codegen-units=N'`): Cargo ignores a dependency's `[profile]`, so a crate that uses batchplan builds it in sixteen. A class that comes out slower goes to the user with its number before anything merges.
5. **Outputs.** Checksum them before and after, and say what moves. A change to the kernels alone leaves the CPU's bit-identical; the two sides are held to each other by equivalence within `f32` tolerance, not to the bit.
6. **A name for every number.** A fixture goes into an example before the docs quote it.

## What decides speed

- **Small batches are serial.** A batch that does not fill the GPU takes as long as its steps one after another: fewer items save nothing; fewer steps, cheaper steps and fewer passes do. One submission, one readback and kept, pre-bound buffers for a small call.
- **Large batches are total work.** Leave out items that are done: seeds that have converged or are past the screening, paths whose optimization is over, a first round whose line-search steps are all the same step.
- **Host work is the floor of a large GPU batch.** Read the mapped buffer once, into where the data goes; build large buffers around their data. A contended host doubles large-batch times.
- **Dispatches cost more than their math.** Passes that only hand each other state belong in one kernel (an optimizer's cost, search, samples, gradient and direction), with several iterations per dispatch. State that fits lives in workgroup memory: a trajectory of 24 points and 7 joints is 504 bytes, its L-BFGS history a few kilobytes.
- **Do each piece of work once.** A sphere is placed in the world once per forward-kinematics pass, not once per obstacle and per pair; a reciprocal or a dot product used twice is kept; values every thread reads are loaded once.
- **State stays where it is used.** A map or an optimizer's state lives on the device and comes back only when the caller reads it. A full upload and readback per frame can cost more than the kernel.
- **Touch only what can change.** Voxels in the camera's frustum, obstacles within a bound's reach, the rows a step moved.
- **A selection is a reduction.** The best K of N is a pass with workgroup memory, not N squared reads.
- **Subgroup operations** (`Features::SUBGROUP`), where the adapter has them, replace trees of shared-memory barriers.
- **Loop counters off is necessary, not sufficient.** naga counts every loop round unless the module is created trusted with loop bounding off (one audited `unsafe`). Even then Metal and RADV do not unroll the joint loops, and a small private array (`jac`, `chol`) stays in registers only where every index is a constant: write the loops out (one-hand IK was 1.3-5.5x slower as plain loops, two-hand IK 1.05-1.38x).
- **Private arrays indexed at run time** spill to scratch on Mesa's RADV and do not compile under DX12's FXC. The cure is less state per thread, not more unrolling.
- **Time the whole call.** A piece made faster alone can slow the kernel it lives in.
- **On the CPU, an inlining attribute needs a measurement** in its comment, at one codegen unit and at sixteen, on x86 and on Apple silicon: LLVM decides differently per build and per architecture, and Cargo builds a dependency in sixteen.
- **Pipelines compile on the thread that asks.** Ask for each on a thread of its own (`together`): making a device went from 2.6 to 0.8 s cold. Measure compile times with the driver's shader cache defeated (change a constant in the source per run). Generated code must not depend on which object is held, or picking up another compiles shaders inside a call.

## Dead ends

- Constant loop bounds with the loops kept: faster on Metal, several times slower on an RTX 4090.
- Small GPU batches sent to the CPU: breaks "a call's results do not depend on the batch".
- ThinLTO across crates: a clean test build took 217 s rather than 52.

The changes that were kept, with their numbers, up to 0.11.0: https://github.com/natsuku-lab/batchplan/blob/v0.11.0/docs/benchmarks.md#how-the-speed-came.
