# Benchmarks

How each number the other pages quote was measured, and how to rerun it ([Reproducing](#reproducing)). The machines are an Apple M4 Pro (14 CPU cores, 20-core GPU, Metal) and an AMD Ryzen AI Max+ 395 (16 cores, 32 threads, Radeon 8060S, Vulkan/RADV, Ubuntu 26.04). Compare a rerun at the revision and with the options its section names.

Each section's **Runs** line gives the date, the revision, the statistic and the load: the one-minute load average, the runs' own threads included unless it says "from other work". The M4 Pro's runs of 2026-11-26 were in two sessions, one on battery and one on the charger, which agreed. *One unit* is batchplan built as one codegen unit, as this workspace builds it; *sixteen units*, as a dependent crate does. *Trimming off* is three more runs on the Ryzen with glibc's heap trimming off (`MALLOC_MMAP_THRESHOLD_=33554432 MALLOC_TRIM_THRESHOLD_=-1`) beside those with its allocator as it comes.

## Against other planners

One robot model for every planner, one checker for every output, one machine, planners in rotating order. The tables cover the 262 final problems; `scripts/report.py` regenerates each of them from the saved records ([commands](#reproducing)).

### Setup

| | |
|---|---|
| Robot | The Franka Panda of VAMP's spherized URDF: 59 spheres, fingers fixed 6.5 cm out, and the 34 disabled pairs of MoveIt's Panda SRDF. Every planner loads these files (`scripts/bench_model.py export`). On 2,250 fixture configurations (random, within half a millimetre of contact, and colliding), every planner's forward kinematics agrees with the judge's within 0.3 µm, and every collision verdict agrees (`scripts/parity.py`). |
| Problems | MotionBenchMaker's 800 and MπNets' 1,800 Panda problems from [robometrics](https://github.com/fishbotics/robometrics), with joint-space starts and goals: 520 tuning, 1,818 held-out baseline, 262 final problems. The final set was rerun during development and informed fixes; it is not an untouched test set. |
| Scenes | Exact boxes and cylinders for batchplan, RoboPlan and MoveIt 2. VAMP and OMPL take no cylinders, so they get each cylinder as the capsule around it, and batchplan runs those scenes too. Boxes the base sphere touches are cut around it for every planner; the base touches nothing in any problem. |
| Judge | `scripts/validate.py`, independent of every planner. It checks the start and goal, the joint bounds, and world and self collision on the spheres, sampled at most 0.005 rad apart. For trajectories it also checks velocity, acceleration (the reported velocities' rate of change) and jerk against the Panda's datasheet limits, with 1% tolerance. |
| On the meshes | A separate practical check (`compare mesh`, with batchplan's `MeshModel`): each output against the exact scene on the Panda's collision meshes, posed as the canonical model, with the SRDF's pairs. It covers the first round of each configuration. |
| Machine | AMD Ryzen AI Max+ 395, Ubuntu 26.04, otherwise idle. *16 cores* is CPUs 0–15, one thread per core; *one core* is CPU 2. |
| Runs | 5 seeds × 3 rounds per configuration (one core: 1 seed, 1 round), 5 s per query at most. A pass is every problem once with one seed. |

| Planner | Version | Timed per query | Defaults | Matched |
|---|---|---|---|---|
| batchplan | ef619b1 | `plan` on its scene: straight line or RRT-Connect, simplification, a B-spline; for trajectories, also `Trajectory::time` and sampling at 100 Hz | `PlanOptions::default()` | No clearance |
| [VAMP](https://github.com/KavrakiLab/vamp) | 0.6.4, C++, `-O3 -march=native` | Building the scene, RRT-Connect (1 rad steps), simplification | 100,000 samples | 10,000 samples |
| [OMPL](https://ompl.kavrakilab.org) | 1.7.0, C++, with VAMP's state checks | `RRTConnect`, `simplifySolution` | Edges checked every 1% of the space's extent | Every 1/32 rad |
| [RoboPlan](https://github.com/open-planning/roboplan) | 0.7.0, Python, Coal | Its scene, RRT-Connect, shortcutting; for trajectories, TOPP-RA in each of its four modes | Edge steps of 0.05 rad, 100,000 nodes | 1/32 rad |
| [MoveIt 2](https://moveit.ai) | Jazzy image, `moveit_py`, FCL | The planning pipeline (OMPL's RRTConnect, simplification); for trajectories, with TOTG or Ruckig and its validation | Edges every 1% of the space's extent | Every 1/32 rad |

On 16 cores the other planners run 16 single-threaded workers, one pinned to each core, each taking the next query; batchplan plans one query at a time on 16 threads (*time per query*), then each pass in one `plan` call (*valid/s*: valid outputs per second of a pass's wall time, failures included). The *relative* columns compare a row with batchplan's in its family, on the problems both solve validly, paired by problem: time as the geometric mean of the ratios, length and duration as the mean. The reports give 95% bootstrap intervals.

### Paths

On the exact scenes, 16 cores:

| Planner | Valid | On the meshes | Time per query (median / p99) | Valid/s | Time, relative | Length, relative |
|---|---|---|---|---|---|---|
| **batchplan** | **91.2%** | **86.6%** | **0.11 / 1.5 ms** | **42,842** | 1 | 1 |
| RoboPlan | 84.7% | 68.9% | 75 / 644 ms | 72 | 757× | 1.44× |
| MoveIt 2 | 62.0% | 55.1% | 40 / 1,660 ms | 34 | 444× | 1.40× |
| batchplan, matched | 88.4% | 67.6% | **0.10 / 0.7 ms** | **51,576** | 1 | 1 |
| RoboPlan, matched | **89.1%** | **71.4%** | 85 / 676 ms | 74 | 920× | 1.48× |
| MoveIt 2, matched | 87.3% | 67.5% | 271 / 5,004 ms | 20 | 3,119× | 1.42× |

On the capsule scenes, 16 cores:

| Planner | Valid | On the meshes | Time per query (median / p99) | Valid/s | Time, relative | Length, relative |
|---|---|---|---|---|---|---|
| **batchplan** | **91.2%** | **86.7%** | **0.11 / 1.5** ms | **42,773** | 1 | 1 |
| VAMP | 87.6% | 67.3% | 0.16 / **1.5** ms | 31,517 | 1.20× | 1.11× |
| OMPL | 64.9% | 56.9% | 1.1 / 5,056 ms | 17 | 10× | 1.33× |
| **batchplan, matched** | **88.5%** | 68.0% | **0.10 / 0.7 ms** | 51,759 | 1 | 1 |
| VAMP, matched | 87.5% | 67.3% | 0.14 / 1.1 ms | **61,501** | 1.07× | 1.14× |
| OMPL, matched | 85.8% | **68.8%** | 3.3 / 5,056 ms | 22 | 35× | 1.39× |

### Trajectories

On the exact scenes, 16 cores, from start and goal to a trajectory within the Panda's velocity, acceleration and jerk limits; RoboPlan in each of its TOPP-RA modes.

| Planner | Valid (within 10%) | On the meshes | Time per query (median / p99) | Valid/s | Time, relative | Duration, relative |
|---|---|---|---|---|---|---|
| **batchplan** | **91.2%** (91.2%) | **86.6%** | **0.52 / 1.8 ms** | **17,677** | 1 | 1 |
| RoboPlan, Hermite | 56.2% (64.1%) | 48.7% | 78 / 652 ms | 47 | 147× | 1.13× |
| RoboPlan, Cubic | 75.9% (79.6%) | 69.5% | 84 / 665 ms | 62 | 165× | 1.11× |
| RoboPlan, Adaptive | 81.1% (85.9%) | 73.9% | 86 / 700 ms | 65 | 167× | 1.11× |
| RoboPlan, Linear Blend | 84.0% (84.0%) | 68.3% | 82 / 670 ms | 69 | 162× | 1.17× |
| MoveIt 2, TOTG | 2.5% (63.0%) | 2.4% | 49 / 1,794 ms | 1 | 79× | 1.07×¹ |
| MoveIt 2, Ruckig | 2.5% (57.7%) | 2.2% | 52 / 1,721 ms | 1 | 76× | 1.03×¹ |

¹ Over the 26 and 22 problems MoveIt 2 solves validly. Over the problems it solves within 10% of the limits (235 and 232), its trajectories take 14% and 15% longer than batchplan's.

### One core

| Planner | Scenes | Valid | Time per query (median / p99) | Valid/s | Time, relative | Length or duration, relative |
|---|---|---|---|---|---|---|
| **batchplan** | exact | **91.2%** | **0.11 / 1.3 ms** | **4,895** | 1 | 1 |
| RoboPlan | exact | 83.6% | 37 / 536 ms | 9 | 400× | 1.47× |
| MoveIt 2 | exact | 59.9% | 39 / 1,749 ms | 6 | 468× | 1.34× |
| **batchplan** | capsules | **91.2%** | **0.11 / 1.2 ms** | **4,922** | 1 | 1 |
| VAMP | capsules | 88.2% | 0.13 / 1.4 ms | 4,062 | 1.01× | 1.13× |
| OMPL | capsules | 64.1% | 0.88 / 5,046 ms | 2 | 10× | 1.30× |
| **batchplan, matched** | capsules | **88.9%** | **0.11 / 0.6 ms** | **6,313** | 1 | 1 |
| VAMP, matched | capsules | 88.2% | 0.12 / 1.3 ms | 4,465 | 0.96× | 1.16× |
| **batchplan, trajectories** | exact | **91.2%** | **0.53 / 1.6 ms** | **1,641** | 1 | 1 |
| RoboPlan, Adaptive | exact | 82.4% | 46 / 590 ms | 8 | 90× | 1.13× duration |
| MoveIt 2, TOTG | exact | 1.9% | 44 / 1,131 ms | 0 | 50× | 0.86× duration, 5 problems |

### Repeated queries in one scene

25 queries in each of 20 scenes, 16 cores; each worker loads a scene once:

| Planner | Valid | On the meshes | Time per query (median / p99) | Valid/s | Time, relative | Length, relative |
|---|---|---|---|---|---|---|
| **batchplan** | **100%** | **99.4%** | **0.02 / 1.0 ms** | **92,666** | 1 | 1 |
| RoboPlan | 98.2% | 94.2% | 39 / 381 ms | 161 | 1,076× | 1.06× |
| MoveIt 2 | 61.6% | 60.5% | 25 / 75 ms | 352 | 724× | 1.05× |

### Reading the results

- **Endpoints.** 23 of the 262 problems start or end in collision on the model, so no planner can pass 91.2% valid. batchplan solves all 3,585 queries of the other 239, every output passing the judge; VAMP checks neither end and returns paths for those 23 too.
- **Speed.** batchplan answers in 0.11 ms (0.52 ms with its trajectory): 400 to 3,100 times sooner than RoboPlan and MoveIt 2 on the same spheres, 50 to 167 times for trajectories. Against VAMP on 16 cores, 17% less time per query at each library's defaults and 7% less matched; on one core the two tie (VAMP 1.01×, interval 0.95–1.08; matched 0.96×, interval 0.89–1.04).
- **Throughput.** One `plan` call returns 42,000–93,000 valid paths per second on 16 cores and 4,895–6,313 on one; only VAMP's 16 workers, matched, return more (61,501 against 51,759). A batch lasts as long as its slowest searches: batchplan's matched passes take 4.5 ms where its queries one at a time add up to 2.4 ms per core (VAMP's: 3.7 ms for 3.4). On the 1,818 held-out problems batchplan returns 38,814 valid paths per second against VAMP's 4,346, whose 100,000-sample searches of unsolvable problems set its pace, and 47,503 against 38,382 matched.
- **Quality.** VAMP's paths are 11–16% longer than batchplan's, RoboPlan's and MoveIt 2's 34–48%; RoboPlan's trajectories take 11–17% longer in every mode.
- **The clearance**, 1.5 cm while searching and 1 cm while shortcutting: 86.6% of batchplan's paths clear the meshes, and 67.6% without it (matched), where RoboPlan's longer paths are valid (89.1% against 88.4%) and clear (71.4% against 67.6%) slightly more often.
- **Tails.** p99 counts every query, failures included; the 5 s figures ran into the limit.

## The 2,600 problems on every device

`examples/benchmark.rs` runs every set in two modes: **plan**, to the set's first IK solution; and **IK + plan**, to the goal pose, `plan` solving IK and ending at the nearest collision-free solution ([pose goals](planning.md#planning-a-path)). A problem succeeds where the final `panda_hand` position is within 1 cm of the goal, its timed trajectory passes `Trajectory::check`, and independent CPU collision checks pass at 4× the planner's validation density, on cuRobo's spheres, which ship with batchplan. *Free ends* counts the problems whose start and given IK solution are collision-free on these spheres, which caps what planning can reach. Throughput runs each set as one batch; time per problem, the first 20 problems of each set one at a time.

**Runs:** best of three, 2026-11-29, 01d4f77; load 3.9 to 5.2 on the M4 Pro (its GPU also drives its display), 5.2 to 8.9 on the Ryzen and the Radeon; trimming off within 2%. All without `--meshes` but the mesh column: with it, the Ryzen's and the Radeon's IK + plan read 9,068 and 5,077 problems/s. The plan throughput of the Radeon and of the M4 Pro's GPU, and that GPU's plan p98, are from 9d49051 and bf2f5b9 (medians of three runs, each started at a load under 6), which 01d4f77 did not pass on unchanged searches. The CPUs' IK + plan problems/s and times are from [the runs of 2026-12-21](#the-runs-of-2026-12-21).

| Device | Free ends | Plan | IK + plan | IK + plan, clear on meshes | Plan, problems/s | Plan, time per problem (median / p98) | IK + plan, problems/s | IK + plan, time per problem (mean / p98) |
|---|---|---|---|---|---|---|---|---|
| M4 Pro CPU, 14 threads | 98.1% | 97.9% | 98.3% | 92.5% | 23,523 | 0.2 / 1.5 ms | 12,105 | under 1 / 2 ms |
| M4 Pro GPU | 98.1% | 97.9% | 98.3% | 92.5% | 22,734 | 0.2 / 1.4 ms | 6,546 | 3 / 7 ms |
| Ryzen AI Max+ 395, 32 threads | 98.1% | 97.9% | 98.3% | 92.4% | 39,544 | 0.1 / 1.1 ms | 17,957 | under 1 / 1 ms |
| Radeon 8060S | 98.1% | 97.9% | 98.3% | 92.3% | 34,121 | 0.1 / 1.1 ms | 11,592 | 2 / 4 ms |

Planning runs on CPU threads on both devices; the GPU accelerates goal IK. The motions take 1.3–3.4 s at the median across sets. Pose goals clear the meshes less often because IK chooses them on the spheres too.

## GPU and CPU throughput

`examples/bench.rs` solves IK and plans for 512 random scenes, each a table with 2–6 boxes and one top-down grasp target, at the defaults (IK: 64 seeds per target, 30 iterations at most, 4 of the seeds past the first 8). Every device solves the same 484 of 512 targets and plans all 484.

| Machine | IK seeds/s, GPU / CPU (64 per target, 4 of them past the first 8 steps) | Planning, problems/s | End to end, GPU | End to end, CPU |
|---|---|---|---|---|
| Ryzen AI Max+ 395 and Radeon 8060S | 5,554,000 / 4,881,000 | 379,000 | **66,921 problems/s** | 61,243 problems/s (32 threads) |
| M4 Pro | 1,706,000 / 2,652,000 | 231,000 | 22,586 problems/s | **33,953 problems/s** (14 threads) |

**Runs:** best of three back to back, 2026-11-29, the default build at 01d4f77; load 7.4 on the Ryzen, 6.0 to 6.5 on the M4 Pro. Warm-up and display activity move the M4 Pro's GPU most: at 512 its runs gave 16,575 to 22,586 problems/s end to end, at one problem a call 144 to 485. Trimming off, the Radeon reaches 23,464 problems/s at 64 a call and 78,962 at 512, every other figure within 5%: whether glibc hands back the freed pages of a call's megabytes of seeds depends on earlier allocations. The Ryzen's planning figure is from five runs on 2026-11-26 (load 17 to 25), which these did not pass on the same searches. The CPUs' IK and end-to-end figures, here and by batch size, and the M4 Pro's GPU at 1 and 4,096 a call are from [the runs of 2026-12-21](#the-runs-of-2026-12-21), which did not pass the Ryzen's earlier figure at one a call.

Uploading the 512 worlds takes 0.1 ms on the M4 Pro's CPU and 0.2 ms on its GPU: each obstacle prepared for the CPU's checks, and on the GPU one buffer write. A distance grid adds its values, uploaded once however many worlds share it.

By batch size, end to end, in solved problems per second:

| Problems per call | M4 Pro GPU | M4 Pro CPU | Radeon 8060S | Ryzen CPU |
|---|---|---|---|---|
| 1 | 532 | **4,320** | 764 | **3,946** |
| 8 | 3,002 | **11,706** | 5,344 | **12,639** |
| 64 | 10,777 | **23,603** | 20,476 | **37,891** |
| 512 | 22,586 | **33,953** | **66,921** | 61,243 |
| 4,096 | 39,786 | **41,259** | **98,772** | 73,143 |

### The runs of 2026-12-21

The CPU device has solved IK and optimized trajectories eight configurations at a time since then. Its times for IK, for plans to poses, for optimized plans and for picking on these two machines, on this page and in the README, are from these runs of that build, in turn with the build before it:

| Examples on every thread, before → after | M4 Pro, 14 threads | Ryzen AI Max+ 395, 32 threads |
|---|---|---|
| `bench 512`, IK | 1,285,000 → 2,652,000 seeds/s | 1,496,000 → 4,881,000 seeds/s |
| `bench 512`, end to end | 17,670 → 33,953 problems/s | 20,848 → 61,243 problems/s |
| `benchmark --device cpu`, IK + plan | 6,197 → 12,105 problems/s | 8,668 → 17,957 problems/s |
| The same with `--optimize 4` | 163 → 694 problems/s | 166 → 1,075 problems/s |
| `latency --cpu`, IK for 1,000 targets with spheres and the push | 36.1 → 14.9 ms | 31.4 → 8.7 ms |
| The same, 399 spheres among clutter | 180 → 117 ms | 163 → 51 ms |
| The same, 256 plans past a ball with 4 optimized seeds | 308 → 96 ms | 287 → 74 ms |
| `tasks 64`, 64 picks | 110 → 66.5 ms | 102 → 52.6 ms |

Every row solves as many problems before and after. Planning without optimized seeds, `evaluate` and clearances take as long as before.

**Runs:** the best of five rounds on the M4 Pro, load 16 to 35, and of six on the Ryzen under `nice -n 19`, in the *balanced* power profile, load 39 to 72, most of it other work; the examples' own threads are in both. One unit. The Ryzen ran the change before its last edits; three rounds of the finished one there, at a load of 75 to 106, solved as many problems and took these rows 1.9 to 4.8 times as fast as the build before, their own figures too loaded to quote.

### On a Raspberry Pi 5

The same 512 problems on a Raspberry Pi 5 (16 GB, four Cortex-A76 cores, Raspberry Pi OS on Debian 13), the CPU device on its four threads: IK at 127,913 seeds a second, planning at 28,527 problems a second, 1,772 solved problems a second end to end, the same 484 of 512. `cargo run --release --example latency -- --cpu` there: one IK target with collision spheres and the push away from obstacles in 0.377 ms; plans of 16 problems of 4 optimized seeds in 80.6 ms.

**Runs:** best of three back to back, 2026-11-29, 01d4f77, load about 4; the board at 47 °C, its fan on automatic, never throttled (`vcgencmd get_throttled` read `0x0` after). Its GPU is not used: batchplan needs 12 storage buffers per shader stage, and the Pi's V3D allows 8 ([which GPUs](robots.md#which-gpus)).

## Tool paths

`examples/tool_paths.rs` times `follow`, the path built and checked, on the Panda from its ready pose: 64 straight 10 cm moves in random directions, and 64 pours (half a radian about a random axis while the hand moves 3 mm). One move on a one-thread device is the median over the 64 of each one's median of five; 64 on every thread, the median of 200 calls after 20. **Runs:** best of three, 2026-11-29, 01d4f77; load 21 to 29 on the Ryzen, 17 to 26 on the M4 Pro.

| Machine | One move, one thread | 64 moves | 64 pours |
|---|---|---|---|
| Ryzen AI Max+ 395, 32 threads | 0.041 ms | 0.28 ms | 0.20 ms |
| M4 Pro, 14 threads | 0.035 ms | 0.37 ms | 0.23 ms |

`follow` retries a pose that a clamped step stops short of at a joint limit, holding the joints there. Its cost on one thread, in runs alternated with the code without it on 2026-11-28 (the moves above in one and sixteen units, the median of 41 calls); near the limits, the moves of the test `motions_keep_the_joint_limits`, which with the retry cover 25% more of their paths:

| One thread | M4 Pro | Ryzen |
|---|---|---|
| These 64 moves, which meet no limit, with or without the retry | 2.13 to 2.24 ms | 2.67 to 2.89 ms |
| 400 moves of 15 cm from starts near the Panda's limits, with the retry | 31.8 to 32.7 ms | 39.7 to 42.4 ms |
| The same, without it | 12.9 to 14.4 ms | 19.1 to 21.5 ms |

## Constraints along the path

`examples/constraints.rs` keeps the Panda's gripper upright on reaches past a pillar: a floor, a pillar 6 cm in radius and 0.6 m tall, and a zone 0.30–0.75 m out, ±0.45 m across and 0.25–0.70 m up. The start is in a corner of the zone (IK nearest the ready pose); each of the 53 goals is a random place in the zone at a random turn about the vertical, solved by IK from the start. The tool frame between the fingertips stays within the bound of straight down and turns freely.

*Alone* is the median of each problem on one thread; *one batch*, all in one `plan` call on every thread; the largest tilt is over every path sampled at 1 kHz once timed. **Runs:** Ryzen AI Max+ 395 (32 threads), best of three, 2026-11-29, 01d4f77, load about 25; the unconstrained batch's 0.6 ms, on unchanged searches, is the median of three earlier runs, each started at a load under 6:

| Bound | Solved | Alone | One batch | Largest tilt | Length | Optimized, 4 seeds |
|---|---|---|---|---|---|---|
| 1° | 53 of 53 | 0.12 ms | 2.9 ms | 0.56° | 2.211 rad | 26 shorter, 2.149 rad |
| 2° | 53 of 53 | 0.10 ms | 2.8 ms | 1.24° | 2.194 rad | 25 shorter, 2.143 rad |
| 5° | 53 of 53 | 0.07 ms | 2.2 ms | 4.99° | 2.189 rad | 25 shorter, 2.134 rad |
| 10° | 53 of 53 | 0.08 ms | 1.7 ms | 9.89° | 2.183 rad | 27 shorter, 2.111 rad |
| 5°, inside the zone | 53 of 53 | 0.07 ms | 2.7 ms | 4.93° | 2.209 rad | 25 shorter, 2.133 rad |
| none | 53 of 53 | 0.05 ms | 0.6 ms | 48.52° | 2.129 rad | |

- **The constraint costs**, at 5°, 0.02 ms more per problem alone and 3% more length. A constrained batch's searches take no help from idle threads, so its longest search sets its time.
- **Optimization** with 4 seeds takes 48 ms for the batch at 5° ([the runs of 2026-12-21](#the-runs-of-2026-12-21); 83 ms one configuration at a time) and keeps every bound; the optimized lengths are of the shortest valid seed.
- **Two arms carrying a tray level** over a block 25 cm tall (two Pandas, the right hand pinned in the left hand's frame, the left within 5° of straight down), from below the block's top to 5 places beyond it: 5 of 5 solved, 1.20 ms per problem alone, 1.6 ms in one batch (best of six runs, three at 64d3208, whose default sphere budget the two Pandas' spheres do not take). Optimization shortens the paths by 4% (2.460 to 2.369 rad on average).

## Picking and placing

`examples/tasks.rs` picks a box out of clutter on 64 random tabletops and sets it down at a free spot: a table, a box 3–7 cm wide and 4–10 cm tall, 2–5 more boxes up to 30 cm tall, and a spot 12 cm clear of them. Each `pick` tries every grasp `grasps` proposes for the box (16 or 24), each `place` both of its turns at the spot (`place_poses`). **Runs:** the best of five calls of each size after one that compiles the GPU's kernels; the best of three runs of the one-unit build, 2026-11-29, 01d4f77; load 19 to 29 on the Ryzen and its Radeon (trimming off within the runs' spread), 17 to 26 on the M4 Pro. The CPUs' picks, and the M4 Pro's 16 places, are from [the runs of 2026-12-21](#the-runs-of-2026-12-21).

| Device | Pick, 1 task | 16 | 64 | Place, 1 task | 16 | Through |
|---|---|---|---|---|---|---|
| Ryzen AI Max+ 395, 32 threads | 3.4 ms | 15.1 ms | 52.6 ms | 2.1 ms | 8.0 ms | 63 of 64 picks, every place |
| Radeon 8060S | 4.7 ms | 13.3 ms | 45.4 ms | 3.7 ms | 9.7 ms | the same |
| M4 Pro, 14 threads | 2.8 ms | 18.9 ms | 66.5 ms | 1.6 ms | 7.0 ms | the same |
| M4 Pro's GPU | 5.4 ms | 20.9 ms | 76.9 ms | 3.6 ms | 9.9 ms | the same |

The failed pick has every grasp blocked or out of reach. Grasp IK dominates picking: the Radeon passes its CPU from 16 tasks a call, and the M4 Pro's GPU does not pass its own by 64.

## Turning things about a line

`examples/turns.rs` turns things with the Panda (`articulate`): a knob, a bar 9 × 2.5 cm standing 3 cm proud of a dial 9 cm across on a box, its grips found on what two 640×480 depth images see (`grasps_on`, `narrow`, the floor at the dial's top) and ordered by their moment about its axis (`Grasp::moment`), turned a quarter turn about the axis; a cap 4 cm across unscrewed half a turn up a thread of 5 mm a turn; a lever 15 cm long swung 60 degrees about its hinge; a wheel 20 cm across turned 45 degrees by its rim, these three by the grips `grasps` proposes; and 64 such knobs at random places and turns, each in a world of its own, in one call. Times are the quickest of five calls in the one-unit build, the least of three runs on 2026-11-29 at 01d4f77: on the M4 Pro with its 14 threads, the CPU device and its GPU (Metal) at a load of 17 to 26; and on the Ryzen AI Max+ 395 with its 32 threads, the CPU device and its Radeon 8060S (RADV) at 17 to 30, the runs' own threads included (with glibc's heap trimming off, three more runs of each were within their spread). "First plan" is the call with `enough: Some(1)`, which tries the grips in their order 32 at a time; the cap's, the lever's and the wheel's times are every grip's and the first plan's. Since `follow` retries a pose its clamped steps stop short of with a step clamped, holding the joints at their limits (the counts above), a pose the clamped steps fail at with a step clamped is reached for again, whether the retry gets there or not, and a path that has taken the retry solves within the ranges from then on: against the code before the retry, in alternated runs on the Ryzen on 2026-11-29, the cap took 30 to 45% longer, the lever and the wheel 5 to 15%, the 64 knobs 12 to 13% and the knob the same. Of the steps' time over the whole example, summed over threads (two instrumented runs of each on the M4 Pro, the lesser), the paths that meet no limit took 29 µs each with and without the retry; those that meet one, 59 µs each before and 93 since.

| | Grips | Through | Where the rest stop |
|---|---|---|---|
| A knob, a quarter turn | 972 | 805 | 113 at the reach, 25 turning, 29 moving in (Ryzen: 23 turning, 31 moving in) |
| A cap, half a turn up its thread | 24 | 10 | 6 turning, 4 moving in, 4 moving away |
| A lever, 60 degrees about its hinge | 16 | 6 | 8 at the reach, 2 moving away |
| A wheel by its rim, 45 degrees | 16 | 4 | 4 at the reach, 2 turning, 1 moving in, 5 moving away |
| 64 knobs in 64 worlds | 60,374 | every knob | |

| Device | Knob, every grip | Knob, first plan | Cap | Lever | Wheel | 64 knobs, first plans |
|---|---|---|---|---|---|---|
| M4 Pro, 14 threads | 440 ms | 16.5 ms | 16.2 / 16.1 ms | 6.2 / 6.1 ms | 6.8 / 6.7 ms | 977 ms |
| M4 Pro's GPU | 453 ms | 20.4 ms | 19.3 / 18.9 ms | 7.7 / 7.5 ms | 8.5 / 8.4 ms | 970 ms |
| Ryzen AI Max+ 395, 32 threads | 362 ms | 14.3 ms | 15.5 / 14.7 ms | 6.6 / 6.1 ms | 6.8 / 6.6 ms | 848 ms |
| Radeon 8060S | 351 ms | 15.7 ms | 16.8 / 17.3 ms | 7.8 / 7.7 ms | 8.0 / 7.4 ms | 800 ms |

The counts are the same on both devices of a machine and on every run. At the knob the machines differ: of its 972 grips, 799 make the turn from the configuration IK finds nearest the start, which a pick would take, and 834 from some configuration IK finds at the grip on the M4 Pro, 797 and 836 on the Ryzen. Every configuration IK finds at a grip is followed through the turn: at the knob 4 to 35 at the default 64 seeds on the M4 Pro and 5 to 36 on the Ryzen, the median 19 on both, over the 859 grips it finds any at: most of a call that tries every grip.

`follow`'s retry at a joint limit ([tool paths](#tool-paths)) against the code without it, alternated on the Ryzen on 2026-11-29: the cap takes 30 to 45% longer, the lever and the wheel 5 to 15%, the 64 knobs 12 to 13%, the knob the same. Summed over threads over the whole example (two instrumented runs of each on the M4 Pro, the lesser), a path that meets no limit takes 29 µs either way, and one that meets a limit 93 µs against 59 µs without.

## Grasps of a surface

`examples/surface_grasps.rs` finds the grasps of what cameras see (`grasps_on`) for the Panda's hand of 22 spheres, open 8 cm, on the M4 Pro's 14 threads, the quickest of five calls (of three for the 64 bowls), the least of twelve runs of the one-unit build in two sessions on 2026-11-26 (one on battery, one on the charger, which agreed), at a load of 2.9 to 11.6:

| | Points | Grasps | Time |
|---|---|---|---|
| A bowl 11 cm across with a wall 8 mm thick, as points 2 mm apart with their normals | 9,201 | 1,980, all across its wall | 6.2 ms |
| A box on a table in two 640×480 depth images | 593,920, 12,492 of them the box's | 686 | 2.7 ms to read both images, 14.8 ms to grasp |
| LIBERO's bowl, its wall 3 mm thick and flared, seen from 40 cm above in one 640×480 depth image (focal length 313 pixels), its outer wall nowhere | 307,200, 6,728 of them the bowl's | none without a shell (`shell: None`); with a `shell` of 1.5 cm 1,132, 5.5 to 14.5 mm wide (5.5 to 11.5 mm at its rim) | 6.8 ms with the shell |
| That bowl 4 cm from a wall twice as tall, seen the same way | 307,200 | 654 with the shell; 698 where the fingers may come in narrower (`narrow`), every one narrower, down to 1.5 cm beside the wall | 6.3 ms with the shell, 8.2 ms with both |
| 64 such bowls in one call | 588,864 | 126,720 | 217 ms, 3.4 ms a bowl |

Nearly all of the time is the hand's check: each of a bowl's 673 pairs of patches from 16 directions, 22 spheres swept 10 cm against the points near them.

Each finger of each grasp is swept over the object's patches, to put first within each turn the grasps whose fingers meet the object first at their patches ([what comes back](grasps.md#what-comes-back)). Its cost was measured while the sweep could be left out, on the Ryzen AI Max+ 395 on one thread (the example built with `Device::cpu_threads(&robot, 1)`), the quickest of six runs, the machine's load between 4 and 15: the 64 bowls take 2.67 s with it against 2.51 s without (6 percent more), the bowl 41.7 ms against 39.2 (6 percent), the box 71.8 ms against 71.5 (under 1 percent). The two rows of LIBERO's bowl were timed without it, and it gives them the same grasps: timed again the same way on 2026-12-07, `8c94af7` without it against the change that made it a constant, at a load of 3 to 27, LIBERO's bowl takes 34.5 ms with it against 34.9 without, and beside the wall 28.9 ms against 29.1 with the fingers open and 48.3 against 47.5 where they may come in narrower, within the runs' spread.

## Rests on a surface

`examples/surface_rests.rs` finds where a held object rests on what cameras see (`rests_on`), and where to let it go to fall into a basket and into a bowl it barely fits (`falls_into`), at the default options (spots 1 cm apart, 8 turns, cells 2 mm wide, looking closer). **Runs:** the M4 Pro's 14 threads, the quickest of five calls (of three for the 64 boxes), the least of twelve runs of the one-unit build in two sessions on 2026-11-26, load 4.8 to 10.9; on one thread, the least of six runs in the same sessions, load 1.6 to 10.0:

| | Points | Rests | Time | On one thread |
|---|---|---|---|---|
| A box 4 by 6 by 5 cm on a table 60 cm square among three blocks, in two 640×480 depth images | 392,708, 359,217 of them the table's | 23,616 | 54.2 ms | 507 ms |
| A can in a basket 20 cm square, seen from above | 99,225 | 1,952, on its floor | 2.3 ms | 10.9 ms |
| That can let go over that basket to fall in (`falls_into`) | 99,225 | 1,152 places to let go at | 1.2 ms | 1.3 ms |
| A box of cream cheese 8.3 by 4.2 by 1.9 cm let go over a bowl 11.2 cm across that it barely fits (`falls_into`, looking closer) | 2,821 | none at the spots; 52 places looking closer, the first over the bowl's axis | 0.3 ms | 1.0 ms |
| A tray 12 by 6 cm across two bars 2 cm thick, 8 cm apart | 9,362 | 822 | 16.9 ms | 163 ms |
| A can 6.6 cm across laid along those bars, rolling in between them | 9,362 | 60, both ways round for each centimeter along them | 5.6 ms | 51.4 ms |
| A bottle 16 cm long laid flat on a rack sloping 30° against the lip at its foot, spots 2 mm apart at the one turn that lies flat | 10,117 | 150, all against the lip | 44.1 ms | 450 ms |
| A wine bottle 4.3 cm across stood upright on that rack against the bare lip | 10,117 | none; `rest_failures` says why (`Unheld`) in 0.5 ms, 1.3 ms on one thread | 0.5 ms | 1.3 ms |
| That bottle against the lip with a top 1 cm wide | 11,023 | 224, all against the lip | 0.6 ms | 2.1 ms |
| 64 boxes of as many heights on that table in one call | 392,708 | 1,511,244 | 3.10 s, 48.4 ms a box | 32.5 s |

The table is read once for the 64 boxes. A flat bottom on a flat top is judged in closed form; the tray and the bottle touch two stretches of support that push different ways, which takes a balance of forces per pose and most of their time. Rests and falls [look closer](placing.md#rests-on-what-cameras-see), with no `near` given, only where the spots find nothing, and of the scenes in the table only the bowl does: each other has rests or falls, but for the bare lip, where the bottle nowhere nearly rests. Over the bowl the spots find no fall, so it looks closer about the spot where the box lands the deepest under the rim. `scripts/validate_rests.py` lets go of up to 250 rests of each scene in MuJoCo, on the support as a height field: all stay on the table, in the basket and between the bars, 249 of 250 trays across the bars, 148 of 150 bottles laid on the rack, the others at the very end of the support, and 224 of 224 upright bottles against the lip with a top. It lets go of falls too, each for as long as its middle takes to drop to the lowest of the support and then a rest's second, and a fall stays in where its middle then lies under the rim, over the support, moving and turning no more in a second than a rest may in all: 250 of the 250 it tries of the can's 1,152 over the basket, and 52 of 52 of the box over the bowl. Rests come at every turn; those of a turn that sets the shape down as an earlier one does are copied from it, not found again. A can or capsule on its side that is not held where it is set down is rolled to where it lies lowest, eleven more set-downs for that spot and a second reading of its contacts, so one laid where it has no rest anywhere, as on a flat top, costs the most.

## Perception

`examples/perception.rs` times each call for a 640×480 image that shows the arm, each cell from a camera across the table and then from one on the Panda's palm looking along its fingers. The mask is padded 4 cm, for the Panda's 61 spheres and for a Panda fitted with 573.

**Runs:** the median the example prints of 21 calls (9 for a surface, a grid, a fuse and the map's calls), one unit; on the M4 Pro the least of twelve runs in two sessions on 2026-11-26, `perception --cpu 14` at a load of 6.0 to 12.4 and its GPU at 5.8 to 11.8; on the Ryzen AI Max+ 395 the least of six runs, `perception --cpu 32` at 1.12 to 3.95 and its Radeon at 3.63 to 4.3. GPU map-update rows updated from five alternated runs on 2026-12-23 on both GPUs.

The filter, the masks, the points and a surface are read on the host (the `--cpu` runs):

| | M4 Pro (14 threads) | Ryzen AI Max+ 395 (32 threads) |
|---|---|---|
| The image without the readings between two surfaces (`filtered`) | 0.73 ms, 0.73 ms | 0.93 ms, 0.93 ms |
| Which readings are the robot's (`robot_mask`), 61 spheres | 0.06 ms, 0.32 ms | 0.07 ms, 0.28 ms |
| The same, 573 spheres | 0.17 ms, 0.83 ms | 0.17 ms, 0.77 ms |
| The scene's three shapes left out too (`with_shapes`) | 0.21 ms, 0.27 ms | 0.22 ms, 0.28 ms |
| Which of the scene's three shapes each reading off the robot lies on (`sdf::on_shapes`) | 0.31 ms, 0.32 ms | 0.33 ms, 0.40 ms |
| A band of a pixel behind the robot's mask alone, 61 spheres (`with_band`) | 0.16 ms, 0.18 ms | 0.20 ms, 0.21 ms |
| The same behind the robot and the three shapes, which flag every reading of this scene already | 0.12 ms, 0.14 ms | 0.21 ms, 0.22 ms |
| The image's points (`points`) | 0.65 ms, 0.71 ms | 1.74 ms, 1.90 ms |
| A surface with the table's normals (`Surface::from_depth`; 148,461 and 208,100 normals) | 2.7 ms, 3.5 ms | 2.9 ms, 2.7 ms |

Fusing and grids run on the device:

| | M4 Pro (CPU, 14 threads) | M4 Pro (GPU) | Ryzen AI Max+ 395 (CPU, 32 threads) | Radeon 8060S (GPU) |
|---|---|---|---|---|
| Fusing the image into a 1.8M-voxel map, no mask | 1.5 ms, 1.3 ms | 0.9 ms, 0.9 ms | 3.1 ms, 2.4 ms | 0.6 ms, 0.6 ms |
| With a mask of 61 spheres | 1.9 ms, 1.5 ms | 1.2 ms, 1.2 ms | 3.4 ms, 2.8 ms | 0.8 ms, 0.9 ms |
| With a mask of 573 spheres | 2.1 ms, 1.8 ms | 1.4 ms, 1.5 ms | 3.7 ms, 2.8 ms | 1.1 ms, 1.1 ms |
| With the robot's mask and the scene's three shapes left out | 1.3 ms, 0.9 ms | 1.4 ms, 1.6 ms | 2.3 ms, 1.2 ms | 0.8 ms, 0.9 ms |
| Fusing the image into a 13.4M-voxel map (2.9 m by 2.9 m by 1.55 m), no mask | 2.1 ms, 1.4 ms | 2.7 ms, 2.7 ms | 4.9 ms, 3.0 ms | 1.3 ms, 1.3 ms |
| With a mask of 61 spheres | 2.8 ms, 1.8 ms | 3.5 ms, 3.3 ms | 6.0 ms, 3.3 ms | 2.1 ms, 2.0 ms |
| A 1 cm grid of the image, no mask (3.1M and 2.1M points) | 12.1 ms, 8.7 ms | 5.2 ms, 4.0 ms | 19.8 ms, 11.9 ms | 6.7 ms, 5.3 ms |
| With a mask of 61 spheres (2.3M and 1.6M points) | 9.9 ms, 7.4 ms | 4.6 ms, 3.8 ms | 14.5 ms, 10.8 ms | 5.4 ms, 4.9 ms |
| With a mask of 573 spheres | 10.1 ms, 7.6 ms | 4.7 ms, 4.0 ms | 14.6 ms, 10.8 ms | 6.1 ms, 5.0 ms |
| The 1.8M-voxel map's grid (`grid`), what no image observed free (`Occlusion::Free`) | 5.4 ms, 5.5 ms | 3.2 ms, 3.0 ms | 7.1 ms, 6.8 ms | 3.8 ms, 4.1 ms |
| The same with the robot's shadow free (`OccupiedExceptRobotShadow`) | 6.8 ms, 6.5 ms | 3.3 ms, 3.1 ms | 7.9 ms, 7.7 ms | 4.7 ms, 4.6 ms |
| The same with what no image observed solid within 5 cm of an occupied voxel (`Band(0.05)`) | 11.3 ms, 11.5 ms | 6.0 ms, 6.0 ms | 15.8 ms, 15.1 ms | 9.1 ms, 9.0 ms |

The map's own calls run on the calling thread, and a part's grid on the device. For the 1.8M-voxel map on the M4 Pro, from the same runs on either device:

| | Time |
|---|---|
| The part in a box of the scene (`part`) | 0.11 to 0.12 ms |
| That part's grid of 94,000 points | 1.0 to 1.3 ms |
| A copy of the map with a shape marked free, then cleared (`free`, `clear`) | 1.5 to 1.6 ms |
| Where the map is occupied, 11,000 to 18,000 voxels (`occupied`) | 0.06 to 0.07 ms |

## Spheres for what a hand holds

`examples/held_spheres.rs` covers four round shapes (`Held::spheres`) within the default 5 mm, with the default 64 spheres to spend and with 256, and within 2 and 1 mm with 64. **Runs:** M4 Pro, one call, the least of twelve runs of the one-unit build in two sessions on 2026-11-26, load 5.3 to 10.8.

| | Within | Spheres | Past its side | Past its ends | Time |
|---|---|---|---|---|---|
| A plate 13.9 cm across, 18 mm thick | 5 mm, 64 or 256 to spend | 75, its tiles' layer | 5.0 mm | 5.0 mm | 2.5 to 3.0 ms |
| | 2 mm | 364, its tiles' rings | 2.0 mm | 2.0 mm | 9.9 ms |
| | 1 mm | 1,017, its tiles' rings | 1.0 mm | 1.0 mm | 21 ms |
| A bowl 11.2 cm across, 5.1 cm deep | 5 mm, 64 or 256 to spend | 70, its tiles' rings | 5.0 mm | 5.0 mm | 1.8 to 2.0 ms |
| | 2 mm | 320 | 2.0 mm | 2.0 mm | 6.4 ms |
| | 1 mm | 908 | 1.0 mm | 1.0 mm | 14 ms |
| A can 6.6 cm across, 12 cm tall | 5 mm, 64 or 256 to spend | 35, its tiles' rings | 5.0 mm | 5.0 mm | 0.9 ms |
| | 2 mm | 176 | 2.0 mm | 2.0 mm | 3.8 ms |
| | 1 mm | 497 | 1.0 mm | 1.0 mm | 11 ms |
| A capsule 4 cm across, 14 cm long | 5 mm, 64 or 256 to spend | 5, covered | 3.6 mm | 3.6 mm | 0.02 ms |
| | 2 mm | 7 | 1.7 mm | 1.7 mm | 0.02 ms |
| | 1 mm | 9 | 1.0 mm | 1.0 mm | 0.02 ms |

The budget does not cap what a hand holds: each shape takes what its tolerance takes, the same with 64 to spend as with 256. Nothing is fitted: the bowl and the can take rings along their medial structure, and the plate too within 2 and 1 mm.

## Joining motions

`examples/join.rs` [joins](tool-paths.md#joining-motions) pick-like motions on one arm in free space: a transit planned from home or the last pre-grasp to a random pre-grasp configuration, then the hand's straight move in along its z (5 cm on the reBot, 3 cm on the SO-101); or the straight move back out, then the transit to the next pre-grasp. Each sequence is timed with its motions one after another, and joined. **Runs:** Ryzen AI Max+ 395, 32 threads, three runs, 2026-11-29, 01d4f77, load 16 to 23, the counts the same in each.

| Blend radius | reBot B601-DM, 60 sequences: joined | Sooner, mean (most) | SO-101, 34 sequences: joined | Sooner, mean (most) |
|---|---|---|---|---|
| 2 cm | 29 | 1.9% (8.8%) | 29 | 4.7% (15.2%) |
| 5 cm | 52 | 5.8% (15.0%) | 33 | 8.4% (17.0%) |
| 10 cm | 45 | 5.6% (19.9%) | 29 | 7.1% (18.3%) |

No sequence finished later joined. Joining took 12–14 ms for the reBot batch and 6–8 ms for the SO-101 batch, the best of the runs at each radius. A tight turn keeps its stop where a blend cannot shorten it under the jerk limit.

## Replanning while moving

`examples/timing.rs` replans Panda motions from halfway along their paths, with nonzero joint
velocities, timing them from those (`Timing::start`). In three alternating Ryzen runs, the timing change in
[008bc10](https://github.com/natsuku-lab/batchplan/commit/008bc10) reduced mean duration from 12.93 s to
3.76 s on 61 replans. Timing each path on one thread cost 1,160 µs instead of 735 µs.

In a wider set of 96 replans, 85 returned runnable paths. Before the change, 75 returned paths,
some of which could not run from their starts. The batch took
59 ms on either 14 or 32 threads, against 68 and 48 ms respectively: the improvement in
runnable motions came with a regression for that 32-thread batch. Later timing improvements
are measured below.

## Timing up to the limits

The time map of [#20](https://github.com/natsuku-lab/batchplan/pull/20) uses the full velocity and acceleration limits and keeps the jerk checks. `examples/timing.rs` and the 2,600-problem benchmark against its parent, on the M4 Pro, three alternating runs:

| | Before | Now |
|---|---|---|
| Planned from rest (438), mean duration | 2.323 s | 2.171 s (6.6% sooner) |
| The hand's straight moves (121) | 1.057 s | 1.025 s (3.0% sooner) |
| Replanned while moving (61) | 3.763 s | 3.548 s (5.7% sooner) |
| Timing each, one thread: from rest, straight moves | 302, 201 µs | 273, 189 µs |
| The 2,600 problems' motions, per set | | 2.2–7.1% sooner, 5.0% on average |
| The 2,600 problems, `ik+plan` per second, 14 threads | 1,733, 2,441, 2,421 | 2,437, 2,465, 2,426 |

Paths, lengths and solved problems are unchanged. [#27](https://github.com/natsuku-lab/batchplan/pull/27) and [#29](https://github.com/natsuku-lab/batchplan/pull/29) then cut moving-start timing from 1,172 to 475 µs on one Ryzen thread (three rotating runs, load under 6); on 1,393 Panda and SO-101 replans the mean duration changed by −0.2%, three took over 10% longer, at most 11.5%. Their stricter checks catch acceleration and jerk overshoots between samples and can refuse a stop that passed before ([changelog](../CHANGELOG.md); the contract: [replanning](planning.md#starting-from-a-moving-state)).

## Timing for less work

Timing works out each span's jerk cap once, rules out the joints far from their limits by multiplying rather than dividing, and weighs the time map's even samples once per check; the trajectories are the same to the bit. `examples/timing.rs` (the fastest of five passes per kind, on one thread) against 0.12.0 (`a45d2fd`). **Runs:** four alternating rounds on the Ryzen, one unit, load 4.8 to 6.9; the best of the rounds, per trajectory:

| | 0.12.0 | After |
|---|---:|---:|
| Planned from rest (438) | 301 µs | 234 µs |
| The hand's straight moves (121) | 222 µs | 179 µs |
| Replanned while moving (61) | 463 µs | 346 µs |
| Stopped a quarter of the way (438) | 954 µs | 744 µs |

The same four kinds, in the table's order, at best; on the M4 Pro *before* is 0.12.0 with the three merges after it (`cc59e0c`). Durations (2.1730, 1.0262, 3.5443 and 0.6320 s) are unchanged.

| Runs | Load | Before | After |
|---|---|---|---|
| Ryzen, sixteen units, three alternating rounds | 1.6 to 2.0 | 304, 225, 467, 957 µs | 242, 185, 359, 753 µs |
| Ryzen, five more runs of the branch alone | 3.5 to 3.8 | | 234, 178, 346, 740 µs |
| M4 Pro, one unit, four alternating rounds | 7 to 9 | 208, 149, 307, 647 µs | 172, 124, 255, 558 µs |
| M4 Pro, sixteen units | 12 to 19 | 208, 151, 314, 657 µs | 178, 128, 263, 549 µs |

A plan from a moving start times each spline it fits once, not again in a later round of the fit: 96 Panda replans from halfway along a motion took 0.96 ms each against 0.69 ms one at a time, and 26 ms against 10 ms as one batch, on that machine, with the same paths (a probe that is not among the examples).

```bash
cargo run --release --example timing
cargo run --release --config 'profile.release.package.batchplan.codegen-units=16' --example timing
```

## Stopping along the path

`Trajectory::stop` looks for the soonest stop with an interior-point method (`stop.rs`) and falls back on the evenly braking maps it tried before. `examples/timing.rs` stops its 438 planned motions a quarter of the way along (the fastest of five passes, on one thread) against `2e3a53a`. **Runs:** four alternating rounds, 2026-12-21, one unit, load 3.6 on the Ryzen (balanced power profile) and 3.1 on the M4 Pro; the best of the rounds, per stop, and the stops' mean duration:

| | Ryzen, `2e3a53a` | Ryzen, with it | M4 Pro, `2e3a53a` | M4 Pro, with it | Duration |
|---|---:|---:|---:|---:|---:|
| No torque limits | 726 µs | 76 µs | 543 µs | 50 µs | 0.632 to 0.576 s |
| `--torque` | 916 µs | 174 µs | 697 µs | 131 µs | 0.632 to 0.576 s |
| `--payload 3` | 1,135 µs | 249 µs | 882 µs | 190 µs | 0.631 to 0.579 s |

With sixteen units the stops take the same within 2%. The rows that time paths give the same durations in the same time, within 1% where both versions are compiled afresh.

Near a motion's end no stop is left but the end, and every map is tried in vain. 49 stops spread evenly over each of 64 motions between random configurations (a probe that is not among the examples; one thread, the fastest of three passes, two alternating rounds) take:

| | M4 Pro, `2e3a53a`: mean, 99th percentile | M4 Pro, with it | Ryzen, `2e3a53a` | Ryzen, with it | Refused |
|---|---:|---:|---:|---:|---:|
| Panda | 439, 843 µs | 90, 559 µs | 591, 1,114 µs | 131, 753 µs | 518 to 84 of 2,548 |
| UR5e | 393, 920 µs | 92, 569 µs | 542, 1,262 µs | 133, 787 µs | 433 to 41 of 1,568 |
| Two Pandas | 506, 1,688 µs | 346, 1,873 µs | 625, 1,886 µs | 457, 2,197 µs | 918 to 591 of 1,666 |

The two Pandas are refused fewer since, and in other times: [two arms](#two-arms).

Asked for every 10 ms of 327 Panda plans of the benchmark's problems (67,308 states; another probe), it refuses 1.6% of the states, against 14.8%, beside the run of refusals each motion ends with, and a robot that goes on to its path's end where a stop is refused comes to rest in 0.39 s on average, against 0.51 s.

```bash
cargo run --release --example timing
```

### Two arms

Arms planned together mostly share one clock, on paths with a control point every 10 ms; in one plan in twelve here each arm keeps a clock of its own. 200 problems for two Pandas between random free configurations, each planned motion stopped at 24 even times (a probe that is not among the examples), against `73cb99ef`. **Runs:** 2026-12-22, one unit, one thread, M4 Pro at a load of 3 to 4, the best of two alternating rounds; the refusals are counts, which the load does not change.

| | Refused in the first four fifths | Refused in the last | Mean, 99th percentile | Fail their own `check` |
|---|---:|---:|---:|---:|
| One clock (184 motions), `73cb99ef` | 427 of 3,680 | 497 of 736 | 469, 2,019 µs | 293 |
| One clock, with it | 109 of 3,680 | 450 of 736 | 395, 2,530 µs | 0 |
| A clock each (16 motions), `73cb99ef` | 320 of 320 | 64 of 64 | | |
| A clock each, with it | 1 of 320 | 10 of 64 | 590, 3,581 µs | 0 |

Of the 110 still refused in the first four fifths, 84 are asked for where the motion comes to rest by itself within 15% of the least time any stop takes. A stop that goes on for a moment first is looked for last, so only what was refused before, or rested later than the motion itself does, takes longer. One Panda, asked the same way, with its joints' torque limits kept where it carries a block (at 5 kg, 37 of the 200 problems get a motion that does):

| | Refused, `73cb99ef` | Refused, with it | Mean, 99th percentile, `73cb99ef` | With it |
|---|---:|---:|---:|---:|
| Nothing carried | 233 of 4,800 | 224 of 4,800 | 108, 571 µs | 108, 585 µs |
| 3 kg | 239 of 4,800 | 219 of 4,800 | 175, 1,006 µs | 185, 1,323 µs |
| 5 kg | 101 of 888 | 77 of 888 | 273, 1,712 µs | 432, 3,600 µs |

## Planning for time

`PlanOptions::timed` has the planner time its paths itself, on control points placed where the motion passes them at even times ([planning](planning.md#quicker-motions-optional)). `examples/benchmark.rs` plans the 2,600 problems, whose motions it checks as it does without the option: 97.9% of the problems are solved either way (97.8% with an optimized seed). **Runs:** three alternating rounds on each CPU device, 2026-12-21, the best of each; load 3.6 to 20 on the Ryzen (balanced power profile) and 10 to 40 on the M4 Pro, the runs' own threads and a build beside them included. The rows with `seeds: 1` are from three rounds of the build that optimizes eight configurations at a time, the same day (load 19 to 22 on the M4 Pro, 64 to 72 on the Ryzen, of which 49 stood with nothing running). The first and third rows leave out `Trajectory::time`, which the caller still has to call for them and which takes 0.17 ms a path on one M4 Pro thread.

| | Median motion | M4 Pro, plans/s | M4 Pro, one plan (median / p98) | Ryzen, plans/s | Ryzen, one plan (median / p98) |
|---|---:|---:|---:|---:|---:|
| Default options | 2.01 s | 22,619 | 0.2 / 1.4 ms | 37,830 | 0.1 / 1.1 ms |
| `timed` | 1.82 s | 12,163 | 0.5 / 2.0 ms | 15,893 | 0.5 / 2.3 ms |
| `seeds: 1` | 1.77 s | 2,647 | 4.3 / 8.1 ms | 3,816 | 2.8 / 5.0 ms |
| `seeds: 1`, `timed` | 1.70 s | 2,296 | 4.8 / 8.8 ms | 3,234 | 3.3 / 6.5 ms |

On 200 plans of two UR5es, which run on clocks of their own already, the mean motion goes from 1.551 to 1.477 s (4.8% sooner), and planning them all from 124 to 143 ms on the M4 Pro; 85% of the paths take a placed spline, and 91% of 327 Panda plans of the problems above. On 64 Panda moves between random configurations, which run at the velocity limits most of the way, motions are 2.5% sooner. Sampled at 400 Hz, no motion of either robot collides. (Probes that are not among the examples.)

A quicker motion has less room to brake: of the stops asked for at 14 even times over the first 56% of each of the 327 Panda plans, 4.5% are refused, against 1.4% on their paths timed by `Trajectory::time`. Of 200 plans of two UR5es between random free configurations (2026-12-22, with [stops of two arms](#two-arms)), 28% are, against 13%.

Short moves lose the most. Of 300 Panda moves from the ready pose in free space, to goals drawn up to so far from it at each joint but the last, which is held, and the same 14 stops of each planned one (M4 Pro, 2026-12-21, one run; the refusals are counts, which the load does not change):

| Farthest a joint goes | Mean motion | `timed` | Stops refused | `timed` |
|---|---:|---:|---:|---:|
| 0.25 rad | 0.646 s | 0.538 s | 7.4% | 60.9% |
| 0.5 rad | 0.835 s | 0.710 s | 10.3% | 51.6% |
| 1.5 rad | 1.238 s | 1.157 s | 0.4% | 20.8% |
| 3 rad | 1.694 s | 1.642 s | 0.0% | 1.6% |

```bash
cargo run --release --example benchmark -- --device cpu --timed          # --optimize 1 for the seed
```

## Timing with torque limits

`RobotOptions::torque` is opt-in. Off, `examples/timing.rs` (the fastest of five passes per kind, on one thread) against `bc3639f`, the best of alternating rounds, per trajectory. **Runs:** three rounds each, one unit, load 1.0 on the Ryzen and 7.9 on the M4 Pro:

| | Ryzen, `bc3639f` | Ryzen, with it | M4 Pro, `bc3639f` | M4 Pro, with it |
|---|---:|---:|---:|---:|
| Planned from rest (438) | 234.3 µs | 235.9 µs | 172.1 µs | 174.3 µs |
| The hand's straight moves (121) | 178.6 µs | 179.5 µs | 124.6 µs | 124.8 µs |
| Replanned while moving (61) | 346.2 µs | 347.5 µs | 255.2 µs | 256.7 µs |
| Stopped a quarter of the way (438) | 742.8 µs | 740.9 µs | 560.4 µs | 559.8 µs |

Sixteen units: five rounds on the Ryzen at 1.6 to 1.9 gave 241.7, 183.9, 356.6 and 752.3 µs against 243.6, 184.5, 358.0 and 752.9 µs, and three on the M4 Pro at 7.0 to 7.4 gave 180.0, 131.0, 268.4 and 551.3 µs against 177.5, 128.8, 263.1 and 547.4 µs. Timing without torque limits is generic over them (`topp::Unlimited`); the copy it runs is `bc3639f`'s size to the byte in the sixteen-unit builds (`assess`, `timed_map`, the stage bounds) and 16 bytes longer in `timed_map` in the one-unit build, so what moves the Ryzen's one-unit timings by under 1% is where the code sits.

Every trajectory is the same to the bit, by a digest over the time maps of 212 plans, their stops, caps near their ends and 48 replans, on both machines and builds.

On, the same examples with `--torque`, and with `--payload 3` carrying a 3 kg block 6 cm out from the palm (the Panda's rating). **Runs:** best of three, 2026-11-29, 01d4f77, load 17 to 27 on the Ryzen and 18 to 23 on the M4 Pro from other work, the timing on one thread. The straight moves average 1.137 s against 1.026 s without `follow`'s retry at a joint limit, since more of the 128 reach their end (91 against 86); per path they cost more only with their length (on the Ryzen, 187 µs against 179 at the commits either side of that change):

| | Ryzen, off | `--torque` | `--payload 3` | M4 Pro, off | `--torque` | `--payload 3` |
|---|---:|---:|---:|---:|---:|---:|
| Planned from rest (438) | 234 µs | 451 µs | 525 µs | 174 µs | 342 µs | 404 µs |
| The hand's straight moves (121) | 186 µs | 444 µs | 448 µs | 129 µs | 337 µs | 340 µs |
| Replanned while moving (61) | 345 µs | 593 µs | 830 µs | 254 µs | 454 µs | 639 µs |

[Stopping](#stopping-along-the-path) has its own table. The time goes to the inverse dynamics at every stage, the table of `A`, `B` and `G` (one kinematics pass and one sweep per stage: 0.45 µs on the Ryzen and 0.37 µs on the M4 Pro for the Panda's 7 joints, 0.80 and 0.63 µs for two Pandas' 14, on a path of 21 spans; a probe that is not among the examples), and to the checks of the smoothed map, which bounds per span rule out away from the limits.

Under the URDF's limits (no acceleration or jerk given: 5 rad/s² and 50 rad/s³) the arm alone never reaches its torques, and the durations are those without the option. Carrying 3 kg, motions from rest take 2.1950 s on average against 2.1730 s, replans from a moving start 3.5668 s against 3.5443 s with 4 of 61 refused (no timing from that start keeps the torques), and 432 of the 438 stops are found.

On 110 random Panda motions, under the URDF's limits and under Franka's (accelerations of 7.5 to 20 rad/s², jerks of 3,750 to 10,000 rad/s³), the mean duration and the limit each timed trajectory comes nearest, sampled at 1 kHz (a probe that is not among the examples):

| | Mean duration | Velocity | Acceleration | Jerk | Torque | Refused |
|---|---:|---:|---:|---:|---:|---:|
| URDF limits, alone | 2.1658 s | 60 | 36 | 14 | 0 | 0 |
| URDF limits, 3 kg | 2.1687 s | 55 | 27 | 13 | 15 | 0 |
| Franka's limits, alone | 1.7201 s | 57 | 53 | 0 | 0 | 0 |
| Franka's limits, 3 kg | 1.7643 s | 34 | 26 | 0 | 50 | 0 |
| Franka's limits, 5 kg | 1.9029 s | 2 | 3 | 0 | 12 | 93 |

Timed without torque limits, the 3 kg motions under Franka's limits take 1.7201 s and break them; at 5 kg, gravity alone needs more than a joint has along 93 of the 110 paths, which are refused.

```bash
cargo run --release --example timing -- --torque
cargo run --release --example timing -- --payload 3
```

## Tracking on the SO-101's servos

`examples/so101_tracking.rs` times random motions of the SO-101 in free space under several limits, and `scripts/so101_tracking.py` plays them in MuJoCo through the model of its Feetech STS3215 (7.4 V) servos that [BAM](https://github.com/Rhoban/bam) identified from recorded trajectories (model m6: the firmware's rate-limited P controller, PWM and supply limits, load-dependent friction). Each cell is the largest gap between the arm and the trajectory while it runs, the median over the motions, any joint; each motion starts settled under gravity, and every 2 ms step sends that step's target. The stock arm powers these servos from 5 V. Gain 16 is LeRobot's; 32 is the firmware's default.

| 165 motions | Duration | 5 V, gain 16 | 5 V, gain 32 | 7.4 V, gain 16 | 7.4 V, gain 32 |
|---|---|---|---|---|---|
| Limits as given | 1.70 s | 16.5° (7.4%) | 8.3° (7.3%) | 11.3° | 5.6° |
| Speed × 0.75 | 2.26 s | 13.0° (0.8%) | 6.5° (0.7%) | 8.7° | 4.4° |
| Acceleration × 0.5 | 2.15 s | 13.5° (0.8%) | 6.8° (0.7%) | 9.2° | 4.6° |
| Jerk × 0.25 | 2.35 s | 14.2° (1.5%) | 7.0° (1.4%) | 9.5° | 4.6° |

In brackets, the share of steps with a servo at its PWM limit; at 7.4 V none were. On the Ryzen, at 9d49051.

- **Speed, not jerk, sets how far the arm lags.** At about the same duration, a quarter of the jerk limit tracks no better than a slower speed or acceleration.
- **At 5 V the SO-101 cannot keep up with its limits at full speed.** Its servos sit at the PWM limit on 7.4% of steps, and the worst motion lags 58°; at 0.75 of the speed, 0.8% and 29°. `Timing::speed_scale`, or `RobotOptions::velocity_scale`, slows it.
- **[Joined](#joining-motions) pick-like sequences track as their motions do one after another:** 16.2° against 16.6° at 5 V, joined within 5 cm, finishing 8% sooner.

## Pick-and-place episodes

`datagen/examples/datagen.rs` with `--pick-place` makes [pick-and-place episodes](training-data.md#pick-and-place) of 512 random tabletop tasks, boxes of 512 sizes: 492 of the 512 get through, in 0.21 and 0.22 s on the Radeon 8060S.

**Runs:** two back to back, 2026-12-07, 3cddcef; load 2.1 and 2.0.

```bash
cargo run --release -p batchplan-data --example datagen -- --pick-place data/pick 512 20
```

## Bimanual handovers

`datagen/examples/handover/` generates [training episodes](training-data.md#handovers) on two reBot B601-DM arms 44 cm apart: one arm picks up a 24–28 cm block and passes it to the other, which places it, half in each direction. Three quarters of the tables have a wall, a screen with an opening, or posts, which both arms and the held block must clear. Each stage is batched across tasks. The fixture's settings are part of the measured workload: up to 30,000 search samples rather than the default 10,000 for its two-arm carries, four block sizes to share held-object models, and four seeds kept for place IK.

| 512 tasks | M4 Pro GPU | M4 Pro CPU, 14 threads | Radeon 8060S | Ryzen CPU (32 threads) |
|---|---|---|---|---|
| Handovers | 510 of 512 | 510 of 512 | 510 of 512 | 510 of 512 |
| Time | 0.47 s | 0.47 s | 0.28 s | 0.36 s |
| Episodes/s | 1,089 | 1,087 | 1,813 | 1,408 |

**Runs:** best of six per device, one unit; on the M4 Pro in two sessions on 2026-11-29, at 01d4f77 and at 64d3208 (whose default sphere budget for two arms these arms, fitted once and kept in `spheres.json`, do not take), load 5.5 to 6.4; on the Ryzen and its Radeon in one session on 2026-12-06, the generator in `batchplan-data` (`cargo run --release -p batchplan-data --example handover -- 512`, with `--cpu` for the CPU), load 3.2 to 9.1, where the generator as it was in the library, alternated with it, took 0.32 s and 0.38 s at best.

The 510 episodes hold about 110 minutes of motion at 30 fps, a 12.6 s median episode (12.7 s on the Ryzen); the two failures are at grasp IK.

## Spheres and meshes

Planning runs on spheres. `benchmark --meshes` checks each successful plan against the meshes with [`MeshModel`](robots.md#checking-against-meshes), at 4× the planner's validation density.

cuRobo's hand-tuned Panda spheres leave parts of its meshes uncovered, by up to 18 mm on `panda_link5`, so a path that only just clears the spheres can graze an obstacle on the meshes. That is why plans keep a [clearance](planning.md#planning-a-path) away from their ends, wider while searching than while shortcutting (`PlanOptions::clearance`, which searches keep one and a half times of). On the Ryzen's CPU device, one run each on 2026-11-29 at 01d4f77, with the two clearances set apart as the options then allowed, at a load of 16 to 30 (the runs' own threads included):

| Clearance, searching / shortcutting | Plan | Clear on the meshes | Path length (median) | Planning, problems/s |
|---|---|---|---|---|
| none | 95.5% | 56.5% | 3.43 rad | 42,853 |
| 1 cm / 1 cm | 97.9% | 92.6% | 3.46 rad | 35,967 |
| 1.5 cm / 1 cm (the default) | 97.9% | 92.9% | 3.46 rad | 35,368 |
| 2 cm / 0.75 cm | 97.9% | 91.8% | 3.46 rad | 35,653 |
| 2 cm / 1.25 cm | 97.9% | 93.3% | 3.46 rad | 35,187 |
| 2 cm / 2 cm | 97.9% | 93.5% | 3.50 rad | 34,489 |

Without clearance, paths pull taut against the spheres: the shortest, but 4 in 10 problems end with a path that touches the meshes. Below 1 cm in shortcuts, paths get no shorter but graze the meshes more often. A clearance costs 16–20% of planning throughput, and its width little: the runs that keep one are within 5% of each other.

Of the default options' 2,546 solved plans, 131 touch the meshes, and in 77 of those the start or the goal itself does. Of the other 54, planning again with twice the clearance and another `rng_seed` clears 39, and two more plans, with three and four times it, clear 45 in all. Checking the plans took several hundred times as long as planning them, so `plan` leaves the check to its caller ([how](robots.md#checking-against-meshes)). (b1fa21fa, one run, 2026-12-21, M4 Pro's CPU device at a load of 75 to 140; a probe that is not among the examples.)

Spheres fitted to the meshes (`--spheres fitted`) cover them completely, but their 3 cm overhang puts most of these tight scenes' starts or goals in collision: 40% of the problems have free ends on them.

## Fitting collision spheres

`examples/fitting.rs` times fitting a robot's spheres to the fixtures it names: each invocation warms up with one load, qualifies that model outside timing, and times three more loads, printing the model's checksum, sphere counts and measured overhangs beside the times. These runs set `self_collision_samples` to zero, leaving out the self-collision pair analysis.

The greedy cover finds a candidate's samples in columns as wide as the median candidate reaches, and growing the spheres finds a sample's spheres among about one cell per sphere. With those, against `b6ffaaa` without them. **Runs:** three alternating rounds on the M4 Pro with one caller thread, load 3.0 to 3.8, the same checksums; the best and the second-best of the rounds' best times, in milliseconds:

| Model / sphere budget | One unit before | One unit after | Sixteen before | Sixteen after |
|---|---:|---:|---:|---:|
| Stand / 512 | 339.4 / 344.1 | 262.5 / 263.3 | 353.4 / 354.1 | 272.3 / 278.8 |
| Panda / 1,200 | 314.6 / 315.4 | 266.2 / 270.4 | 321.6 / 321.6 | 274.6 / 281.3 |
| SO-101 / 700 | 126.6 / 127.4 | 116.8 / 117.8 | 130.4 / 131.1 | 120.9 / 124.2 |
| UR5e / 1,200 | 219.5 / 220.1 | 193.7 / 194.7 | 225.6 / 225.7 | 198.6 / 204.9 |

```bash
cargo run --release --example fitting -- 1 stand 512 0 3
cargo run --release --example fitting -- 1 panda 1200 0 3
# Default self-collision analysis, on fourteen threads:
cargo run --release --example fitting -- 14 panda 1200 10000 3
# A dependent crate's default codegen-unit count:
cargo run --release --config 'profile.release.package.batchplan.codegen-units=16' --example fitting -- 1 so101 700 0 3
```

The default budget is derived from the robot ([collision spheres](robots.md#collision-spheres)): 64 for one hand of at most ten links a joint moves, else six a link and at least 64 a hand. `examples/sphere_budget.rs` measures what that costs on the repository's robots it raises past 64, each against a budget of 64: two UR5e arms a metre apart (128 spheres), two Pandas 70 cm apart with their fingers held open (128), and the UR5e URDF carrying the 2F-85 on its flange (90).

Overhang and the pairs ignored for overlapping at rest (and how many of those meet, with `pair_meshes`) come from `qualify`; *free* is the share of 100,000 configurations drawn uniformly within the joint limits whose spheres are free of self-collision. Every call runs in an empty world: `evaluate` of those 100,000; IK at the default options, the push away from collisions among them, for 100 targets of every hand, each its pose at a configuration free at both budgets; plans of 16 between such configurations, the same at both budgets (solved counts in brackets).

**Runs:** the best of five runs after one, and the best of three rounds that alternate the two budgets; overhang, pairs and free shares are the same every run. CPU IK is from [the runs of 2026-12-21](#the-runs-of-2026-12-21). The Ryzen AI Max+ 395 and its Radeon 8060S, at a load of 9 to 14 from other work:

| Robot, budget | Overhang, most / median | Overlapping at rest (meeting) | Free | CPU `evaluate` | CPU IK | CPU plans | GPU `evaluate` | GPU IK | GPU plans | Loading |
|---|---|---|---|---|---|---|---|---|---|---|
| Two UR5e, 64 | 41.9 / 37.5 mm | 2 (2) | 32.4% | 7.5 ms | 1.8 ms (94) | 8.7 ms (8) | 3.9 ms | 1.7 ms | 8.6 ms | 0.30 s |
| Two UR5e, 128 | 31.1 / 27.2 mm | 1 (1) | 27.7% | 16.0 ms | 2.9 ms (97) | 2.8 ms (16) | 5.1 ms | 4.5 ms | 2.8 ms | 0.30 s |
| Two Pandas, 64 | 47.2 / 39.2 mm | 4 (0) | 4.0% | 10.6 ms | 2.2 ms (80) | 0.8 ms (16) | 6.1 ms | 5.1 ms | 0.7 ms | 0.27 s |
| Two Pandas, 128 | 30.4 / 26.2 mm | 1 (0) | 12.3% | 14.0 ms | 2.6 ms (87) | 26.9 ms (10) | 6.8 ms | 6.5 ms | 25.4 ms | 0.25 s |
| UR5e with the 2F-85, 64 | 33.1 / 29.7 mm | 16 (8) | 11.9% | 12.1 ms | 2.2 ms (100) | 9.6 ms (9) | 2.0 ms | 2.0 ms | 9.9 ms | 0.43 s |
| UR5e with the 2F-85, 90 | 30.7 / 25.2 mm | 9 (8) | 33.2% | 17.4 ms | 2.8 ms (100) | 19.9 ms (12) | 2.8 ms | 3.2 ms | 19.9 ms | 0.42 s |

The M4 Pro, the same way, at a load of 16 to 23 from other work:

| Robot, budget | CPU `evaluate` | CPU IK | CPU plans | GPU `evaluate` | GPU IK | GPU plans |
|---|---|---|---|---|---|---|
| Two UR5e, 64 | 9.0 ms | 3.5 ms (95) | 11.8 ms (8) | 5.3 ms | 4.9 ms | 11.7 ms |
| Two UR5e, 128 | 18.2 ms | 5.4 ms (97) | 3.9 ms (16) | 10.0 ms | 12.6 ms | 3.9 ms |
| Two Pandas, 64 | 12.5 ms | 3.9 ms (79) | 1.0 ms (16) | 11.2 ms | 8.4 ms | 1.0 ms |
| Two Pandas, 128 | 16.5 ms | 4.9 ms (88) | 35.0 ms (10) | 12.7 ms | 11.1 ms | 34.6 ms |
| UR5e with the 2F-85, 64 | 14.2 ms | 4.6 ms (100) | 13.4 ms (9) | 7.0 ms | 6.5 ms | 13.3 ms |
| UR5e with the 2F-85, 90 | 21.1 ms | 5.6 ms (100) | 29.2 ms (12) | 10.1 ms | 10.2 ms | 28.4 ms |

`evaluate` and IK take 1.1 to 2.7 times as long at the derived budget, the most for the two UR5e arms' IK on a GPU. Plans move both ways: the two UR5e arms solve all 16 problems where 64 spheres solved 8, in a third of the time; the two Pandas solve 10 where 64 spheres solved 16, with three pairs checked that 64 spheres dropped for overlapping at rest, none of which `pair_meshes` finds meeting.

At a budget of 1,024 spheres, links exceed 64 spheres (up to 178 on two UR5e arms and 104 on two Pandas), and self-collision groups each such link into 32-sphere spatial clusters on CPU and GPU. Before is `f28f5d1`, without clusters, after the change that adds them; both run the latter's `examples/sphere_budget.rs` (the former's takes only `64` or `derived`) with `-- 1024 two_ur5e` and `-- 1024 two_pandas`, the builds in turn.

**Runs:** the best of five calls after one, the better of two rounds that alternate which build runs first; each run started at a load of 0.2 to 5.1 on the Ryzen AI Max+ 395 and Radeon 8060S and 3.5 to 6.3 on the Apple M3 Max, which the runs' own threads raised to 7.3 and 7.4:

| Machine | Robot, 1,024 spheres (max link) | Overhang, most / median | CPU `evaluate` before → after | CPU IK before → after | GPU `evaluate` before → after | GPU IK before → after |
|---|---|---|---|---|---|---|
| Ryzen AI Max+ 395 / Radeon 8060S | Two UR5e, 1,020 (178) | 15.4 / 10.0 mm | 656 → **143 ms** (4.6×) | 192 → **61.0 ms** (3.1×) | 175 → **19.3 ms** (9.1×) | 196 → **22.2 ms** (8.8×) |
| Ryzen AI Max+ 395 / Radeon 8060S | Two Pandas, 1,019 (104) | 13.3 / 9.9 mm | 326 → **311 ms** | 57.3 → **45.9 ms** | 122 → **34.2 ms** (3.6×) | 131 → **30.9 ms** (4.2×) |
| M3 Max (14 threads / Metal) | Two UR5e, 1,020 (178) | 15.4 / 10.0 mm | 804 → **175 ms** (4.6×) | 323 → **86.1 ms** (3.8×) | 396 → **52.5 ms** (7.5×) | 389 → **35.5 ms** (11.0×) |
| M3 Max (14 threads / Metal) | Two Pandas, 1,019 (104) | 13.3 / 9.9 mm | 412 → **342 ms** | 98.0 → **63.8 ms** | 242 → **74.8 ms** (3.2×) | 178 → **40.4 ms** (4.4×) |

```bash
for round in 1 2 3; do for budget in 64 derived; do cargo run --release --example sphere_budget -- $budget; done; done
cargo run --release --example sphere_budget -- 1024 two_ur5e      # and two_pandas: clustered self-collision
cargo run --release --example sphere_budget -- derived --pairs   # and 64: the pairs that overlap at rest
```

## Many-arm welding

The bicycle cell has 25 tacks and returns each arm to its start. The example plans the legs,
scores assignments and orders on 0.1 s collision tables, then gives the stops to `plan` for
continuous certification. A step aside can reuse a planned leg to a tack pose with zero dwell.
Each of eight chains scores 200,000 schedules following 400,000 assignment moves shared by the
chains. At most eight schedules go to `plan`.

| Arms | Device | Makespan | Time to find the schedule |
|---:|---|---:|---:|
| 2 | Ryzen AI Max+ 395, CPU | 32.26 s | 1.15 s |
| 5 | Radeon 8060S, Vulkan | 12.09 s | 1.71 s |
| 5 | Apple M3 Max, Metal | 12.09 s | 2.08 s |
| 8 | Radeon 8060S, Vulkan | 10.80 s | 3.03 s |
| 8 | Apple M3 Max, Metal | 10.80 s | 3.67 s |

One run per device on 2026-12-08 with seed 2441 and the commands below. Search time starts
after loading the main cell and includes target IK, pair setup, search and certification.
Makespan includes travel, tack dwells and the return. The example also replays clearance and
checks the tool position at each tack.

With the same search effort and seed 1 on a Ryzen AI Max+ 395 CPU, all ten released RoboBallet
welding episodes per case completed. The search used the episode velocity limits, 15 rad/s²
acceleration, 500 rad/s³ jerk, 0.5 s dwells, the 6 mm penetration allowance and no return
home. Times are seconds of scheduled motion. cuArms reports 150 runs per case. [Table II](https://arxiv.org/pdf/2610.36250#page=6)

| Arms × targets | batchplan mean | batchplan median | cuArms final makespan |
|---|---:|---:|---:|
| 4 × 10 | 5.490 | 5.285 | 5.64 |
| 4 × 40 | 16.045 | 15.975 | 16.56 |
| 8 × 40 | 11.764 | 11.340 | 14.87 |

## Reproducing

This workspace builds batchplan as one codegen unit (`Cargo.toml`), and batchplan-data too; measurements before [#55](https://github.com/natsuku-lab/batchplan/pull/55) used sixteen unless stated otherwise. A crate that depends on batchplan builds it with its own profile; to build it as here, add `[profile.release.package.batchplan]` with `codegen-units = 1` to that crate's `Cargo.toml`, and `[profile.release.package.batchplan-data]` alike for the generators.

```bash
# GPU against CPU
cargo run --release --example bench -- 512

# Tool paths, and picks and places on random tabletops
cargo run --release --example tool_paths
cargo run --release --example tasks -- 64

# What each depth call costs for a 640×480 image, over a table and from the hand
cargo run --release --example perception             # -- --cpu [threads] on the CPU device

# Turning a knob, a cap, a lever and a wheel, and 64 knobs in one call
cargo run --release --example turns            # -- --gpu on the GPU

# Joining pick-like motions on one reBot (after scripts/fetch_rebot.sh), or the SO-101; timing by kind of path
cargo run --release --example join
cargo run --release --example join -- so101
cargo run --release --example latency             # one call's time by kind, on the GPU; -- --cpu on the CPU
cargo run --release --example timing

# Tracking on the SO-101's servos, on BAM's model of them
uv venv .venv-so101 --python 3.12
uv pip install --python .venv-so101/bin/python "better-actuator-models[mujoco]==1.0.3" mujoco==3.17.0 numpy==2.5.4
cargo run --release --example so101_tracking -- data/so101_tracking      # --sequences for joined pick-like motions
.venv-so101/bin/python scripts/so101_tracking.py data/so101_tracking      # --kp 32, --vin 7.4

# Two reBot arms handing blocks over (downloads the arm at a pinned commit, with checksums), and their camera videos
scripts/fetch_rebot.sh
cargo run --release -p batchplan-data --example handover -- 512  # add --cpu for the CPU device
cargo run --release -p batchplan-data --features lerobot --example handover -- 16 --lerobot data/handover
.venv/bin/python scripts/replay_mujoco.py data/handover data/handover_video

# The bicycle weld, and fifty one-shot joint-goal plans for the eight-arm cell
scripts/fetch_bicycle_frame.sh                     # also run scripts/fetch_rebot.sh above
cargo run --release --example many_arm_weld
cargo run --release --example many_arm_weld -- --cpu --arms 2
cargo run --release --example many_arm_weld -- --arms 8
cargo run --release --example many_arm_weld -- --arms 8 --reach

# The 2,600 problems on every device (downloads robometrics' YAML and VAMP's Panda spheres at pinned commits, with checksums)
scripts/fetch_benchmark.sh
cargo run --release --example benchmark                # the table's timings; with --meshes, its mesh column
cargo run --release --example benchmark -- --meshes    # --clearance M, --optimize S, --timed, --rng-seed N, --spheres curobo|vamp|fitted, --device gpu|cpu

# The gripper kept upright past a pillar, and kept inside the zone too
cargo run --release --example constraints -- 64 5
cargo run --release --example constraints -- 64 5 --zone

# The comparison with other planners: one spherized Panda for every planner, one judge
uv venv .venv-roboplan --python 3.12
uv pip install --python .venv-roboplan/bin/python roboplan==0.7.0 pyyaml numpy pytest
.venv-roboplan/bin/python scripts/bench_model.py export data/robometrics data/bench/inputs   # the canonical model and scenes, with checksums
.venv-roboplan/bin/pytest scripts/test_bench.py      # faults the judge and the parity check must catch
scripts/build_compare_cpp.sh                         # VAMP 0.6.4 and OMPL, in the moveit/moveit2:jazzy-release image
# The parity check: one command per planner, as scripts/parity.py's header lists them, then `parity.py compare`
scripts/run_suite.sh data/bench/final final          # every configuration in rotating rounds, each run judged
for d in data/bench/final/*/*/round1; do cargo run --release --example compare -- mesh data/bench/inputs "$d"; done
scripts/report_suite.sh data/bench/final             # the planner comparison tables
```
