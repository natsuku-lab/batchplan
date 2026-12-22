<h1 align="center">batchplan</h1>

<p align="center">
  <em>Batched motion planning for robotics.</em>
</p>

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="https://raw.githubusercontent.com/natsuku-lab/batchplan/6df20c469ac4bc73a7f016716d77ecf656959b52/demos/gifs/warehouse.webp" />
  <img width="1135" alt="Taku carries a tote with both hands, brakes for a crossing cart and follows a new green path to the receiving stand" src="https://raw.githubusercontent.com/natsuku-lab/batchplan/6df20c469ac4bc73a7f016716d77ecf656959b52/demos/gifs/warehouse.gif" />
</picture>

<p align="center">
  <a href="#quick-start"><b>Quick start</b></a> ·
  <a href="docs/README.md">Docs</a> ·
  <a href="docs/api.md">API</a> ·
  <a href="docs/benchmarks.md">Benchmarks</a> ·
  <a href="#examples">Examples</a> ·
  <a href="demos/">Demos</a> ·
  <a href="docs/architecture.md">How it works</a>
</p>

<p align="center">
  <a href="https://github.com/natsuku-lab/batchplan/actions/workflows/ci.yml"><img src="https://github.com/natsuku-lab/batchplan/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
</p>

---

**batchplan is a Rust library for batched, collision-aware robot motion planning.** Solve IK, find paths, and generate trajectories within robot limits across many scenes in one call. IK, trajectory optimization and distance grids run on any GPU that [wgpu](https://wgpu.rs) supports (Vulkan, Metal or DX12), with no CUDA, no ROCm and no ROS, or on the CPU with the same results.

Use it standalone, through its [ROS 2 integration](https://github.com/natsuku-lab/batchplan-ros), or to generate [LeRobot training datasets](docs/training-data.md) with the optional crate `batchplan-data`. Perception that turns depth into objects is a separate, optional crate: [batchplan-miru](miru/README.md).

- **Plan:** batched IK, RRT-Connect on SIMD collision checks and B-spline paths, timed optimally within velocity, acceleration, jerk and hand speed limits. Keep a cup upright or a tray level between two hands, move in straight lines, pick and place, turn a knob, draw a drawer, join motions without stopping, start while the robot moves.
- **Live motion:** follow a trajectory as the world changes, replan or stop in time, servo the hand toward a moving target.
- **Robots:** URDF, MJCF or OpenUSD, with mimic, ball and floating joints and closed loops, or several robots assembled into one; collision spheres fitted automatically.
- **Worlds:** primitives, and distance grids from meshes, point clouds or fused depth images, with the links allowed to touch them.
- **Data** (`batchplan-data`)**:** reaches with recoveries, pick-and-place and handover episodes, exported as LeRobot v3.0 datasets or NumPy arrays.
- **Embeddable:** CPU-only builds, threads you own, time budgets and allocation-free sampling, for a robot's control process.

<img width="1135" height="654" alt="Five pedestal-mounted reBot arms reaching from opposite sides of a tilted bicycle frame, with sparks at the tubes and dropouts" src="https://raw.githubusercontent.com/natsuku-lab/batchplan/main/demos/gifs/many_arm_weld.gif" />

<p align="center"><em>Five reBot arms tack-weld a bicycle frame. The GIF shows a continuously checked 12.09 s schedule from the <a href="examples/many_arm_weld.rs">welding example</a>, including all 25 tacks, their dwells and the return to rest.</em></p>

## Install

```bash
cargo add batchplan
cargo add batchplan --features usd              # robots and scenes from OpenUSD
cargo add batchplan-miru --rename miru          # objects in depth images
cargo add batchplan-data --features lerobot     # LeRobot training datasets
pip install batches                             # Python: `import batchplan`
```

For [embedded controllers](docs/robots.md#embedding-in-a-control-process), `cargo add batchplan --no-default-features` omits the planner and GPU dependencies. Add `--features plan` for CPU-only planning.

[`batchplan-data`](docs/training-data.md) and [`batchplan-miru`](miru/README.md#adding-it) are optional crates built on the library. From Python, [batches on PyPI](https://pypi.org/project/batches/) binds the same calls with NumPy arrays in and out ([Python](docs/python.md)), with wheels for Linux (x86-64, ARM64), macOS and Windows (x86-64), Python 3.10 or newer; installing from source needs a Rust toolchain.

| Cargo feature | Default | Adds |
|---|---|---|
| `plan` | on | Motion planning, tool paths and tasks. |
| `gpu` | on | GPU devices through wgpu. Without it, batchplan is CPU-only and has no GPU dependencies. |
| `usd` | off | Robots and scenes from OpenUSD. |

batchplan builds on stable Rust 1.90 or later (1.96 with `usd`) with no build flags: its collision checks pick the widest SIMD the CPU has when the program runs (SSE2 to AVX-512 on x86-64, NEON on ARM).

<img width="1135" height="654" alt="A UR5e at each of many tables drawing a triangle, square, hexagon or star with a pen, every arm planned in one call" src="https://raw.githubusercontent.com/natsuku-lab/batchplan/main/demos/gifs/tool_paths.gif" />

<p align="center"><em>Twenty UR5e arms drawing with a pen, in straight lines planned in one call, the pen <a href="docs/perception.md#allowed-contacts">allowed to touch</a> the table and kept under 15 cm/s (<a href="demos/README.md#moving-the-hand-in-straight-lines">demo</a>).</em></p>

## Quick start

Both programs plan a joint move for the bundled UR5e in an empty scene. From the repository
root, save the Rust program as `examples/first.rs` and run `cargo run --release --example first`.
For Python, install this checkout with `pip install ./python` and run the program from the same root.

### Rust

```rust
use batchplan::{Device, Error, PlanProblem, Robot, World};

fn main() -> Result<(), Error> {
    let robot = Robot::load("assets/ur5e/ur_description/urdf/ur5e.urdf", &Default::default())?;
    let device = Device::cpu(&robot)?;
    let worlds = device.upload(&[World::default()])?;
    let goal = vec![0.5, -1.2, 1.0, -1.4, -1.5, 0.3];
    let problem = PlanProblem::new(robot.default_q(), goal);
    let plans = batchplan::plan(&device, &worlds, &[problem], &Default::default())?;
    let path = plans.at(0).expect("the UR5e can reach this goal in an empty scene");
    println!("{} control points", path.path.len() / robot.dof());
    Ok(())
}
```

### Python

```python
import batchplan as bp

robot = bp.Robot.load("assets/ur5e/ur_description/urdf/ur5e.urdf")
device = bp.Device.cpu(robot)
worlds = device.upload([bp.World()])
goal = [0.5, -1.2, 1.0, -1.4, -1.5, 0.3]
problem = bp.PlanProblem(0, robot.default_q, goal)
plan = bp.plan(device, worlds, [problem])[0]
assert isinstance(plan, bp.Planned), str(plan)
print(f"{len(plan.path)} control points")
```

## Where to find things

| | |
|---|---|
| [API](docs/api.md) | Every type and function, by task, with the guide for each. |
| [AGENTS.md](AGENTS.md) | For coding agents using batchplan: conventions, which call fits a task, reading results, and diagnosing a failed request. |
| [Planning](docs/planning.md) | Solving IK, planning around obstacles, diagnosing a failed search, and timing a path for a controller. |
| [Tool paths](docs/tool-paths.md) | Tracing tool waypoints and blending consecutive motions. |
| [Manipulation tasks](docs/tasks.md) | Picking, placing, and handing an object to another arm. |
| [Live motion](docs/live.md) | Following a trajectory as the scene changes, and servoing toward a moving target. |
| [Grasps](docs/grasps.md), [placing](docs/placing.md), [turning](docs/turning.md) | Grasps of what cameras see and the gripper they take; where to set a thing down; turning a knob and drawing a drawer. |
| [Robots](docs/robots.md) | File formats, joints, several arms and hands, collision spheres, holding objects, meshes, devices and embedding. |
| [Worlds and perception](docs/perception.md) | Obstacles, allowed contacts, scene files, distance grids, depth images, masking the robot, and fused maps. |
| [Training data](docs/training-data.md) | The optional crate `batchplan-data`: demonstrations as NumPy arrays or LeRobot datasets. |
| [Python](docs/python.md) | The Python package. |
| [Benchmarks](docs/benchmarks.md) | Every measurement, and the commands that reproduce it. |
| [Demos](demos/) | Handovers, pick-and-place, depth cameras and replanning, live in Rerun, and GIFs of tasks and tool paths. |

The [guide index](docs/README.md) lists every page by job.

## How it compares

Every planner below plans on one robot model, VAMP's spherized Panda, and one independent checker judges every output. The problems are the 262 final ones of MotionBenchMaker and MπNets, run with 5 seeds × 3 rounds on one AMD Ryzen AI Max+ 395, with 16 cores per planner. [Setup, matched settings and one core](docs/benchmarks.md#against-other-planners) · [Run it yourself](docs/benchmarks.md#reproducing)

**Paths:**

| Planner | Valid | Clear on the meshes | Time per query (median) | Valid paths/s | Path length |
|---|---|---|---|---|---|
| **batchplan** | **91.2%** | **86.6%** | **0.11 ms** | **42,842** | **1** |
| [VAMP](https://github.com/KavrakiLab/vamp) 0.6.4¹ | 87.6% | 67.3% | 0.16 ms | 31,517 | 1.11× |
| [RoboPlan](https://github.com/open-planning/roboplan) 0.7 | 84.7% | 68.9% | 75 ms | 72 | 1.44× |
| [OMPL](https://ompl.kavrakilab.org) 1.7¹ | 64.9% | 56.9% | 1.1 ms | 17 | 1.33× |
| [MoveIt 2](https://moveit.ai) Jazzy | 62.0% | 55.1% | 40 ms | 34 | 1.40× |

¹ On the scenes with cylinders as capsules, which VAMP and OMPL take. batchplan on those: 91.2% valid, 86.7% clear, 0.11 ms, 42,773 valid paths/s.

**Trajectories**, within the Panda's velocity, acceleration and jerk limits:

| Planner | Valid | Time per query (median) | Valid trajectories/s | Duration |
|---|---|---|---|---|
| **batchplan** | **91.2%** | **0.52 ms** | **17,677** | **1** |
| RoboPlan, Linear Blend | 84.0% | 82 ms | 69 | 1.17× |
| RoboPlan, Adaptive | 81.1% | 86 ms | 65 | 1.11× |
| RoboPlan, Cubic | 75.9% | 84 ms | 62 | 1.11× |
| RoboPlan, Hermite | 56.2% | 78 ms | 47 | 1.13× |
| MoveIt 2, TOTG | 2.5% | 49 ms | 1 | 1.07×² |
| MoveIt 2, Ruckig | 2.5% | 52 ms | 1 | 1.03×² |

<details>
<summary>Reading these numbers</summary>

Lengths and durations are relative to batchplan's, on the problems both solve validly. ² Over the 26 and 22 problems MoveIt 2 solves validly; over those it solves within 10% of the limits, its trajectories take 14% and 15% longer than batchplan's.

- 23 of the 262 problems start or end in collision, so no planner can pass 91.2%. batchplan solves all 3,585 of the other queries, and every path and trajectory it returns is valid.
- Per query, batchplan takes 17% less time than VAMP on 16 cores, and the two tie on one core. With matched settings (edges checked as finely, batchplan without its clearance, VAMP stopped at 10,000 samples), VAMP's 16 workers return more valid paths per second (61,501 against 51,759), and RoboPlan solves 89.1% against batchplan's 88.4%. [All of it](docs/benchmarks.md#reading-the-results).

</details>

### Batches and the GPU

Planning runs on CPU threads on either device; IK and trajectory optimization also run on the GPU. Each call here solves IK and plans a batch of tabletop grasps, end to end, in solved problems per second, the best of each machine's runs ([how it was measured](docs/benchmarks.md#gpu-and-cpu-throughput)):

| Problems per call | M4 Pro GPU | M4 Pro CPU (14 cores) | Radeon 8060S GPU | Ryzen AI Max+ 395 CPU (16 cores) |
|---|---|---|---|---|
| 1 | 532 | **4,320** | 764 | **3,946** |
| 8 | 3,002 | **11,706** | 5,344 | **12,639** |
| 64 | 10,777 | **23,603** | 20,476 | **37,891** |
| 512 | 22,586 | **33,953** | **66,921** | 61,243 |
| 4,096 | 39,786 | **41,259** | **98,772** | 73,143 |

A GPU call costs 1.3 ms on the Radeon (1.9 ms on the M4 Pro), so one problem at a time runs 5–8 times faster on the CPU. The Radeon overtakes its CPU at 512 problems per call and solves 1.4 times as many at 4,096; the M4 Pro's GPU only draws level with its CPU there.

## Working on batchplan

| | |
|---|---|
| [Contributing](CONTRIBUTING.md) | Building and testing, the style guide the code follows, and what a change needs. |
| [How it works](docs/architecture.md) | How the code fits together: a map of the modules, devices, planning, searches, collision, the GPU, tool paths, joins and tasks, timing and training data. |
| [Verification](docs/verification.md) | Running the tests, and what each one pins down. |
| [CLAUDE.md](CLAUDE.md) | The design rules, invariants and working rules, for people and coding agents. |

## Examples

| Command | What it does |
|---|---|
| `scripts/fetch_rebot.sh && cargo run --release -p batchplan-data --example handover` | Two reBot B601 arms hand blocks to each other in 512 scenes: the bimanual benchmark. Its header shows the LeRobot export and the MuJoCo replay with camera videos. |
| `cargo run --release --example bench -- 512` | IK and planning for 512 cluttered tabletop scenes, GPU against CPU. |
| `cargo run --release -p batchplan-data --example datagen -- data/demo 512 20` | Reaches and recoveries in 512 scenes, as `.npy` arrays at 20 fps. |
| `cargo run --release -p batchplan-data --features lerobot --example datagen -- --pick-place --lerobot data/pick 512 20` | Pick-and-place episodes as a LeRobot dataset. |
| `cargo run --release --example tasks` | Picks and places on 64 random tabletops: how many get through, where the rest stop, and how long a call takes. |
| `cargo run --release --example tool_paths` | Straight moves and pours of the Panda's hand, one at a time and 64 at once. |
| `cargo run --release --example depth` | Builds a distance grid from a rendered depth image and plans around it. |
| `cargo run --release --example control_loop -- 10` | A planner thread feeding a 50 Hz control loop. |
| `scripts/fetch_benchmark.sh && cargo run --release --example benchmark` | The 2,600 MotionBenchMaker and MπNets problems, on every device. |

[`demos/`](demos/) shows them live in [Rerun](https://rerun.io): handovers, pick-and-place around obstacles, tasks picked out of clutter, planning around what depth cameras see, replanning mid-motion, and the [GIFs](demos/README.md#gifs) on this page.

### With ROS 2

[batchplan-ros](https://github.com/natsuku-lab/batchplan-ros) is a ROS 2 node (Lyrical and Jazzy) that speaks MoveIt's messages without needing MoveIt: a `MoveGroup` action and an IK service, with the scene in each request, several goals planned in one batched call. It comes with a browser demo of a simulated Panda and an optional MoveIt planner plugin.

## Limitations

- **Spheres.** Planning sees the robot as spheres. `MeshModel` checks finished plans against the meshes on the CPU, and `Robot::qualify` measures how far the spheres reach past each link.
- **Payloads.** A held object collides as part of the robot but has no mass, unless a robot that keeps torque limits is given one ([payloads](docs/robots.md#holding-objects)).
- **Joints.** Each closed loop needs exactly one actuated joint. Ball and floating joints become Euler angles, which lose a direction of motion where the middle angle reaches ±90°.
- **Timing.** Jerk is held to its limit by smoothing the time-optimal profile, which costs time where a path turns sharply at speed: a wide blend through a sharp turn gains little over stopping ([joining motions](docs/benchmarks.md#joining-motions)). `Trajectory::check` samples at a fixed density, so it can miss a short jerk overshoot between samples.
- **Small batches on a GPU.** A GPU call costs milliseconds however small the batch ([Batches and the GPU](#batches-and-the-gpu)).
- **Generated episodes.** `batchplan-data`'s pick-and-place and handovers grasp upright boxes from above and have no recoveries; `pick` and `place` themselves take other shapes and grasps. Their camera videos replay them in MuJoCo kinematically, with no physics checking the grasps.
- **Maturity.** batchplan is before 1.0, and its interface may change between minor versions ([changelog](CHANGELOG.md)). It is tested on AMD (Vulkan) and Apple (Metal) GPUs, and on an NVIDIA RTX 4090 (Vulkan) at 0.15.0 with [one known difference](docs/robots.md#which-gpus).

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT), at your option.

The test robots under `assets/` keep their own licences, listed with their sources and changes in [assets/README.md](assets/README.md):

- The Franka Panda is from franka_ros and NVlabs/curobo (Apache-2.0). Its collision spheres in `assets/franka/panda_collision.json` are converted from cuRobo's `franka.yml` (Apache-2.0, © NVIDIA).
- The UR5e is from Universal Robots' ROS 2 description (BSD-3-Clause).
- The Robotiq 2F-85 is from PickNik's ros2_robotiq_gripper (BSD-3-Clause).
- The SO-101 is from TheRobotStudio's SO-ARM100 (Apache-2.0).

The reBot B601 arms that `datagen/examples/handover/` uses are not in the repository: `scripts/fetch_rebot.sh` downloads them from Seeed Studio's [reBot-DevArm](https://github.com/Seeed-Projects/reBot-DevArm) at a pinned commit (CERN-OHL-W-2.0).
