# Devices

A `Device` runs batched work: forward kinematics, collision costs and gradients, IK, trajectory optimization and grid building. There are two kinds, with one interface:

- `Device::gpu(&robot)` runs WGSL compute kernels through [wgpu](https://wgpu.rs) on Vulkan, Metal or DX12.
- `Device::cpu(&robot)` runs the same math on all CPU cores; `Device::cpu_threads(&robot, n)` on `n` threads it owns (0: one per core).

The two produce the same results (the test suite compares them throughout), so code written for one runs on the other. To prefer the GPU and fall back to the CPU:

```rust,no_run
use batchplan::{Device, Error, Robot, RobotOptions, World};

fn main() -> Result<(), Error> {
    let robot = Robot::load(
        "assets/ur5e/ur_description/urdf/ur5e.urdf",
        &RobotOptions::default(),
    )?;
    let device = Device::gpu(&robot).or_else(|_| Device::cpu(&robot))?;
    println!("planning on {}", device.name());
    let worlds = device.upload(&[World::default()])?; // uploaded once, used by every call
    let _ = worlds;
    Ok(())
}
```

A device is bound to its robot. `device.with_robot(&other)` gives a device for another robot (the same robot holding an object, say) that shares the GPU context or threads and every uploaded `Worlds`. Every batch is checked before either implementation sees it (array shapes, world indices, worlds uploaded to this device), so malformed input is an `Err` on both.

## Make once, warm up, reuse

Make one device per robot, upload each scene once, and reuse both for every call: never make a device or a robot inside a control loop. A GPU device compiles its main kernels when it is made, every pipeline on a thread of its own. The rest compile the first time they are needed: the collision pipelines for worlds that hold a distance grid, in the first upload that holds one (0.93 s for a Panda on an M4 Pro, 0.29 s on a Radeon 8060S); the kernels that keep constraints during trajectory optimization; the one that reads IK's error at a tool offset, in the first IK call that gives one; and the ones that build distance grids. Buffers grow to the largest batch they have carried. `device.warmup()?` builds all of those and runs one small call of each kind, so call it once after making the device and before timing anything, then warm up with a batch the size of those you time. A device made with `with_robot` shares the threads, and the kernels too for a robot of the same shape: the same robot, or one with locked joints held at new values (`Robot::relock`). For a robot of another shape, such as one holding an object, it builds its own, so warm it up as well. Uploading worlds is cheap ([changing a scene](perception.md#changing-a-scene)).

A call that holds builds the kernels of the robot holding so the first time, inside the call: warm each hold up beforehand on a device for the robot holding it, `device.with_robot(&robot.attach(&held.attachment(&robot)?)?)?.warmup()?`. Robots that differ only in what they hold share kernels, so any object warms up a hand; a hold by several hands (`Held::also`) or with touch links has kernels of its own. A place onto what another hand holds (`Place::onto`) runs on three robots, so warm all three: the robot holding the support (attach `onto.attachment`); holding the object as well (attach `held.attachment` to that one); and the same with the object let touch the support, its hold's `touch_links` naming the support, `RobotPart::Held(onto.hand)`. Unwarmed, the first such place spends seconds building them, inside its planning time.

## Which GPUs

The kernels use only core features: 32-bit floats, and no subgroups, float atomics or extensions. Any adapter wgpu exposes through Vulkan, Metal or DX12 should work if it allows 12 storage buffers per shader stage and 64-wide compute workgroups. Desktop drivers allow far more; browser WebGPU and some embedded GPUs do not. `Device::gpu` skips adapters that fall short; if none qualifies, its error names each adapter and what it lacks. OpenGL adapters are not used, nor are software renderers, which run the kernels on the CPU (Mesa's llvmpipe, SwiftShader, and DX12's WARP, which every Windows machine has): a machine with no other adapter gets the error, and `Device::cpu`, which is faster on the same cores. On a Raspberry Pi 5's four cores, the 512-problem `bench` solved 507 problems a second on llvmpipe and 1,772 on the CPU device ([benchmarks](benchmarks.md#on-a-raspberry-pi-5)). `Device::gpu_named(&robot, "llvmpipe")` still takes one by name, as the tests do on CI. A DX12 adapter's kernels are compiled as wgpu compiles them: by DXC if `dxcompiler.dll` is on the path, and otherwise by Microsoft's older FXC, which took 3.6 minutes to make a device on the software renderer where DXC took 7 s, and whose kernels returned a grasp half a metre off there. `Device::gpu_named(&robot, "radeon")` picks an adapter by name.

| Adapter | Status |
|---|---|
| AMD Radeon 8060S, Mesa RADV (Vulkan), Ubuntu 26.04 | Verified: all tests pass |
| Apple M4 Pro (Metal), macOS | Verified: all tests pass |
| NVIDIA GeForce RTX 4090, driver 595.112.07 (Vulkan), Ubuntu 22.04 | Verified at 0.15.0: all tests pass but one. Trajectory optimization among distance grids ends 5% above the CPU's cost there (1607.7 against 1531.3), where `gpu_grids::trajopt_lowers_the_cost_past_grids_as_far_as_the_cpu` allows 2% |
| NVIDIA Tesla T4, driver 595.91 (Vulkan), Ubuntu 24.04 | Verified at an early version (14 tests); not re-run since |
| Mesa llvmpipe (Vulkan on the CPU) | Verified in CI, by name: `Device::gpu` leaves it out, as it was 3.5 times slower than the CPU device on a Raspberry Pi 5 |
| Other NVIDIA cards and Jetson, Intel, DX12 on Windows | Untested |
| DX12's software renderer (WARP, "Microsoft Basic Render Driver") | Not used unless named: on four cores it had not finished one pick after 82 minutes, where the CPU device takes 16 ms |

What runs where:
- **Planning** searches each problem on CPU threads, with SIMD collision checks, on either device: branchy, early-exit searches suit CPUs, and both devices then plan identically to the same configurations. A goal given as a pose ends where the device's IK solves it, and a GPU's IK rounds differently.
- **The GPU** wins on large, dense batches: IK seeds, trajectory optimization and distance grids.
- **For one problem at a time,** the CPU device is often as fast, because each GPU call pays a fixed setup and readback cost.

See [Benchmarks](benchmarks.md).

## Embedding in a control process

batchplan can run inside a robot's own controller process, next to a fixed-rate control loop.

- **Onboard and CPU-only builds.** `default-features = false` drops both the `gpu` and `plan`
  features (no wgpu, no planners/IK/grasping, no `fearless_simd`), leaving
  kinematics, inverse dynamics (`Robot::torque`, `Robot::torque_into`), trajectory evaluation and
  braking (`Trajectory::at`, `Trajectory::stop`), and CPU collision checking (`Device::evaluate`,
  `Device::contacts`). Add `features = ["plan"]` for a CPU-only planner build without wgpu. CI
  builds both for `aarch64-unknown-linux-gnu`. Without `gpu`, `Device::gpu` returns an error.
- **Threads you control.** `Device::cpu_threads(&robot, n)` starts `n` workers and runs every batch on them, but for batches too small to be worth handing over (a servo step's checks, a few clearances, a single search; on a device of one thread, any batch of clearances), which run on the calling thread, never on rayon's global pool. Some work runs on the current rayon pool instead: loading a robot that needs sphere fitting, building mesh grids, the host's share of grid building, and timing `datagen`'s episodes. Call these inside your own pool's `install` to keep them there. `Robot::attach` covers boxes and spheres directly and fits other shapes on your pool if called inside one, otherwise on the calling thread alone.
- **Time budgets.** `PlanOptions::time_budget` returns the valid paths found within the budget ([Planning](planning.md#time-budgets-and-determinism)). Searches check it before every edge check; optimization checks it between rounds (on a GPU, between submissions of several rounds).
- **Allocation-free control ticks.** `trajectory.at(t, &mut state)` writes position, velocity and
  acceleration without allocating, and `robot.torque_into(&state, &mut effort)` writes inverse
  dynamics torques using the robot's cached rigid-body tree and a reusable thread-local workspace
  without allocating.
- **Typed errors.** Every public function returns `batchplan::Error`, whose kind a host can act on: `Input` (shapes, indices, options, geometry), `Load` (a robot or scene file, with its path), `Gpu`, `Threads`, `Unsafe` (a trajectory that breaks a limit) and `Write`.

`examples/control_loop.rs` puts these together, shaped like a ros2_control controller. A planner thread with a two-thread CPU device plans reaches under a 500 ms budget, checks each trajectory, and hands it over through a latest-value slot. A 50 Hz loop takes a new trajectory when one is ready, without waiting on a lock, and samples it with `at(t)`; otherwise it holds its pose.

```bash
cargo run --release --example control_loop -- 10    # run for 10 seconds
```

## Running on another machine

`REMOTE=user@host scripts/sync.sh '<command>'` rsyncs the checkout to `~/batchplan` on another machine (a GPU box, say) and runs the command there, keeping its build cache and data. Set `SSH_OPTS` for extra ssh flags.
