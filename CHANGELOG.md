# Changelog

What changed in each release, for people upgrading, in the format of
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions follow
[Cargo's semver](https://doc.rust-lang.org/cargo/reference/semver.html): before 1.0, a new minor
version (0.9 → 0.10) may break the interface, and a patch (0.9.0 → 0.9.1) breaks nothing.
[Contributing](CONTRIBUTING.md#releases) says how releases are made.

## [Unreleased]

## [0.21.1] - 2026-12-24

### Changed

- GPU trajectory optimization, collision evaluation and buffer reuse now fuse `traj_grad` into
  `lbfgs_direction`, skip redundant round-0 line-search steps and post-reset gradient passes, hoist
  candidate spline loads, evaluate distance-only obstacle/grid helpers (`obstacle_distance_scalar`,
  `grid_distance_scalar`, `link_world_collision_cost`) when gradients are not needed, fuse
  `evaluate`/`clearance` and final `trajopt` readbacks into one submission, reuse scratch buffers
  within a 20 MiB per-device cap with FIFO eviction, and bound trajectory-optimization rounds per
  submission by sphere-samples (`traj_iters_per_submit`). Against 0.21.0 on an M4 Pro and a Radeon
  8060S: `evaluate` of 512 and 16,384 configurations takes 13.2% and 9.1% less time on M4 Pro
  (4.1% less at 512 on Radeon); `plans past a ball` (256 × 4 seeds) takes 3.3% and 3.6% less; and
  cluttered gridded trajectory optimization takes 10.2–15.0% less on M4 Pro and 8.2–13.0% less on
  Radeon.
- GPU collision, IK and trajectory-optimization kernels now use WGSL subgroup operations
  (`lanes_subgroup.wgsl`) for lane and workgroup reductions on Metal and Vulkan adapters verified
  at device creation to execute full power-of-two subgroups of 8 to 64 threads, falling back to
  workgroup-memory barriers (`lanes_workgroup.wgsl`) elsewhere (including DX12). Also keeps
  single-hand IK goals in registers without array pressure on multi-hand robots, ranks `ik_select`
  in shared memory for up to 64 seeds, and retunes the GPU `ik_lanes` cutoff by arm and named-hand
  count (64 cfg/sphere for one-arm subgroup IK, `25 * hands / 2` for two arms, and `lanes_for` for
  three or more arms). Against 0.21.0 on an M4 Pro and a Radeon 8060S: 300-target IK on a
  399-sphere Panda takes 19.7% and 31.5% less time (36.61 to 29.41 ms and 20.85 to 14.28 ms);
  1,000-target Panda IK in clutter and with a grid takes 3.6–9.4% less on M4 Pro and 2.5–8.5% less
  on Radeon; and 3–5 arm batches above 4,096 seeds take 14–61% less on M4 Pro and 19–76% less on
  Radeon (with zero regression on two arms of 398 spheres).
- `solve_ik` on robots whose hands share joints and have at most 12 degrees of freedom solves the
  stacked damped least-squares system in primal joint space (`Jᵀ J + λ² I`, with null-space
  collision push `λ² (Jᵀ J + λ² I)⁻¹ g`) on CPU, SIMD lanes and GPU. For two hands on a Panda
  (`examples/latency.rs`, 1 to 1,000 targets), GPU IK takes 44–55% less time on an M4 Pro
  (25.76 ms to 11.55 ms at 1,000 targets) and 72–81% less on a Radeon 8060S (19.00 ms to 4.90 ms
  at 1,000 targets); CPU IK takes 13–18% less on an M4 Pro and 9–20% less on a Ryzen AI Max+ 395
  at 10–1,000 targets.
- `OccupancyMap::integrate` on the GPU steps camera coordinates along each row, hoists the robot
  and hit bit-mask loads out of the four-voxel loop, and fuses clear, dispatch and readback into
  one submission with a reusable staging buffer, uploading four-aligned log-odds without an extra
  host copy (and without sizing unused distance-transform buffers). Fusing a 640×480 image into a
  13.4M-voxel map takes 24–34% less time on an M4 Pro (3.97–4.79 ms to 2.77–3.52 ms) and 76–83%
  less on a Radeon 8060S (7.82–9.25 ms to 1.36–2.18 ms); a 1.8M-voxel map takes 1–14% less time
  on both.
- `solve_ik` on the CPU hands its threads each problem once rather than once each to screen its
  seeds, measure them, choose among them and step the best further. Against 0.21.0 on every thread
  of a Ryzen AI Max+ 395 and an M4 Pro, IK for 10 targets takes a fifth to a quarter less time, for
  100 up to a tenth less and for 1,000 up to 7% less. On one thread, and with one seed, it takes
  the same. Results are the same to the bit.

## [0.21.0] - 2026-12-22

### Added

- `Handover::enough` (`Handover.enough` in Python) says how many plans will do, as `Pick::enough`
  does: meetings and grasps are tried in their order until that many get through, rather than
  every one. **Breaking:** a `Handover` written as a struct literal without `..Handover::new(..)`
  names it.
- `PlanOptions::timed` (`PlanOptions.timed` in Python) has `plan` return every answer as a
  trajectory at full speed, on control points placed along the path for time where that is quicker
  and stays as clear. Over the benchmark's 2,600 Panda problems the median motion takes 1.82 s
  rather than 2.01 s, and a single plan 0.5 ms rather than 0.2 ms, which leaves out timing the path
  yourself; with `seeds: 1` too it takes 1.70 s, for 3 to 5 ms a plan. A quicker motion has less
  room to brake: `Trajectory::stop` refuses more often on it, more than half the time on short
  moves. A problem's answer is then its quickest seed. **Breaking:** a `PlanOptions` written as a
  struct literal without `..Default::default()` names it.

### Changed

- `Trajectory::stop` looks for the soonest stop along the path rather than one that brakes evenly,
  and finds one from more states, about ten times as fast. From a fifth of the way along a straight
  path it takes 1.4% over the least time the limits allow on average. Asked every 10 ms of 327 Panda
  plans of the benchmark's problems, it refuses 1.6% of the states, rather than 14.8%, beside those
  at the end of a motion from which none is found any more, and the robot comes to rest in 0.39 s on
  average rather than 0.51 s (going on to the path's end where it refuses). A stop a quarter of the
  way along is found in 50 µs rather than 543 µs on an M4 Pro. Where no quicker stop is found, as
  where one would break a robot's torque limits, it brakes evenly as before. A `Follower` stops so
  too, and evenly where only that stays clear.
- `Trajectory::stop` stops two arms planned together. Arms on clocks of their own, which it always
  refused while they moved, slow as one, through the configurations they were checked at. Where
  braking at once would break a limit, as while a motion gathers speed, a stop goes on for a moment
  first. Of the stops asked for at even times over the first four fifths of two Pandas' plans, 3%
  are refused rather than 19%, and none that it returns fails its own `check`, where 9% did.
  **Breaking:** the motion of a stop that goes on first is not in `control_points`, on one clock
  either: read stops with `at` or `sample`.
- **Breaking:** a trajectory with joints on clocks of their own that the last release serialized
  does not load: plan it again.
- A `Follower` given a trajectory with joints on clocks of their own replans to where it ends, where
  it could head for another configuration.
- `Trajectory::stop` takes a time before the trajectory's start or past its end as that end of it,
  and refuses NaN.
- `Trajectory::at` takes 31 ns rather than 52 ns for a Panda and 37 ns rather than 54 ns for two on
  an M4 Pro. Its velocities and accelerations differ from the last release's by rounding: on paths
  with a point every 10 ms the accelerations were up to about 1e-3 rad/s² off.
- The CPU device solves IK and optimizes trajectories eight configurations at a time. On every
  thread of an M4 Pro and of a Ryzen AI Max+ 395, IK for 1,000 Panda targets with collision spheres
  takes 14.9 ms rather than 36.1 ms and 8.7 ms rather than 31.4 ms, and 256 plans past a ball with 4
  optimized seeds take 96 ms rather than 308 ms and 74 ms rather than 287 ms. A robot of several
  hundred spheres gains least, 1.5 and 3 times. IK from one or two seeds, `evaluate`, clearances and
  plans without optimized seeds take as long as before.
- What the CPU's IK returns differs from the last release's by rounding: every problem set measured
  solves as many targets, but where two solutions keep the same clearance to a few micrometres,
  `best` may name the other one, and a plan to a pose end there. A problem still solves the same to
  the bit alone or in a batch; solved again with another number of seeds, a seed's solution now
  agrees only to rounding.

## [0.20.3] - 2026-12-14

### Added

- Three Rerun demos cover [Warehouse and The Last Tray](demos/README.md#taku-deliveries),
  where Taku carries loads with both hands, and [electronics assembly](demos/README.md#electronics-assembly),
  where a SCARA tests reach and gripper clearance across fixture layouts.
- Python's `Held.from_mujoco_body` accepts hand indices alongside explicit `Grip` values in
  `also`. With `hand=0, also=[1]`, it measures both grasps from one MuJoCo body and configuration.

## [0.20.2] - 2026-12-09

### Changed

- Nothing in the interface or in what a call returns. Inside, a robot keeps one search mask fewer,
  a plan result is built and merged in one place, and a seed's length is written only with its
  path.

## [0.20.1] - 2026-12-09

### Changed

- Arms in the `many_arm_weld` search can step aside to a reachable tack pose with zero dwell.

### Fixed

- `Planned.length` measures the spline in `Planned.path`, including for independently timed arms,
  and is infinite when the path is empty.

## [0.20.0] - 2026-12-08

### Added

- The `many_arm_weld` example and GIF show five arms tack-welding a bicycle frame fetched with
  `scripts/fetch_bicycle_frame.sh`, with the example searching the assignment and order of tacks.
- `Goal::Stops` gives `plan` each hand's ordered stops, each with a dwell (`Stop`): `plan` routes
  the legs, or keeps a leg the stop carries, and returns one schedule for all the arms, checked
  collision-free continuously.

### Changed

- **Breaking:** `plan` now lets independent arms arrive as soon as they can within the synchronized
  duration (an independent two-arm plan now takes about 0.14 ms where it took about 0.03 ms, for a
  motion about 20% shorter), with `ongoing` added to `PlanProblem` literals (`None` for static
  holds), `MotionConflict` added to exhaustive `PlanFailure` matches and `Stops` to those of
  `Goal`.

### Fixed

- A distance grid with a negative touch allowance is checked whenever a link's bound overlaps the
  grid's box, on the CPU and the GPU; such a pair could be skipped while deep inside the grid.

### Removed

- `many_arm_weld` replaces the `two_arms`, `two_arm_queries` and `many_arms` measuring examples
  and `scripts/fetch_two_arm_queries.sh`.

## [0.19.1] - 2026-12-08

### Changed

- Searches with held joints cache stationary link poses and stationary-pair collision checks within
  each query, producing identical plans faster on one-hand moves and multi-arm order legs.
- Multi-chain robots (such as multi-arm cells and multi-finger hands) prune separated chains and
  sub-chains using a conservative kinematic bound hierarchy in CPU collision checks, speeding up
  many-arm planning and clearance queries with bit-identical plans.
- Planning skips trajectory optimization when contacts confirm a blocked start or every equivalent
  goal. `PlanResult::seeds` retains every slot, with an empty path, false validity and infinite
  length where optimized seeds previously could contain invalid paths with measured lengths.

## [0.19.0] - 2026-12-08

### Added

- The Python package ships type stubs and `py.typed` for type checkers and editors.
- `plan` can find a whole-robot path by moving three or more independent arms in turn.
- `Robot::ee_link(hand)` names the IK frame and `Robot::hand_chain(hand)` lists the links its
  joints move. `Robot::bounds(joint)` and `Robot::within(q)` account for continuous joints.
  `Device::clearance` returns world and self clearance without computing a gradient. Python
  exposes all five.
- The `many_arms` example measures collision checks, Reach queries and weld schedules on two,
  four and eight Panda arms, including joint travel and the time to complete each schedule.
- The README runs a first plan in Rust and Python. Separate guides cover planning, tool paths,
  manipulation tasks and live control. The robot guide covers device setup.
- The `/create-oracle` guide shows how to probe a movement plan against the reset scene, handle
  jointed fixtures and tight fits, identify which links own colliders, and trace a failed rollout.

### Changed

- **Breaking:** In Rust, use `Hand(0)`, `WorldId(1)` and `ObstacleId(3)` for hand, world and
  obstacle indices, including in `item_world` slices and training-data records. In miru,
  `Memory::held` and `Memory::riders` take a `Hand`, `Step::reach` pairs each pose with a
  `Hand`, and `Gripped::part` is an `ObstacleId`. Python still takes integers.
- **Breaking:** Rust problem and task constructors default to the first world. Write
  `PlanProblem::new(start, goal)` and set the `world` field for another world. Omit the world
  argument from `IkProblem::new`, `ToolPath::new`, `Pick::new`, `Place::new` and `Handover::new`
  too. Python still takes the world first.
- **Breaking:** Match `obstacle.shape` against `Shape` and read `obstacle.pose` as a field.
  Build an obstacle with `Obstacle::new(shape, pose)` and give it a name with `.named("table")`.
  A sphere keeps no rotation. Serialized worlds carry the pose, name and touches on each obstacle,
  including in the training-data export's `worlds.json`.
- **Breaking:** Replace direct access to a world's obstacle and name arrays with `world.add(o)`,
  `world[id]`, `world.get(id)`, `world.iter()` and `world.named(name)`. Keep the ids returned by
  `add` and `add_body`. Removing one obstacle preserves every other id. Use
  `world.add_always_touching(&robot)` to add the robot's permitted contacts in place.
- **Breaking:** Put each `Touch` on its obstacle, as in `world[id].touch.push(Touch::new(links))`.
  Use `Touch::held(hand)` for a held object. In place of `guarded` and `held_guarded`, set
  `clearance: Some(c)` on the touch. In miru, `GripCandidate::touches` takes pairs of
  `ObstacleId` and `Touch`.
- **Breaking:** In Python, use `world.add_body`, `world.remove` and `world[id] = obstacle` in
  place of `with_body`, `without` and `replace`. An uploaded world is read-only. Use
  `copy.copy(world)` for an editable copy, `world.items()` for ids and obstacles, and
  `obstacle.replace(pose=..., name=..., touch=...)` to change an obstacle. Set touches with
  `Touch(links, clearance=None)` or `Touch.held(hand, clearance=None)`. Unpack
  `world, geoms = World.sync_from_mujoco(model, data)` for the geom-to-obstacle ids and set
  touches on the resulting world in place of passing `touch=`.
- **Breaking:** Pass a `Vec<Held>` in `holding` on `IkProblem`, `PlanProblem`, `ToolPath`,
  `Sequence` and `FollowerOptions`. On `Pick`, `Place`, `Articulate` and `Handover` it carries
  what the other hands hold. In place of `for_held` and `for_held_offset`, set `holding` and
  the target offset (`tool_offsets` on IK and plan problems, `tool_offset` on a tool path).
  Use `held.object_offset()` for its frame, `held.offset_in_hand(in_object)` for a feature,
  or `held.hand_pose(object_pose)` for the hand pose. Python takes `holding=[held]`.
- **Breaking:** In place of `Device::holding` and `Device::contacts_holding`, pass the holds
  directly to `Device::contacts` or `Device::clearance`, one slice per item or `&[]` for none.
  In Python, pass `holding=[[held], ...]`. One upload can allow several hands' objects to touch
  obstacles. To let two held objects touch, name the other hand with `RobotPart::Held(hand)` in
  either hold. Repeated sets of holds reuse the device's cached attachments.
- **Breaking:** Read `Contact::World { part, against, distance }` or
  `Contact::SelfCollision { parts, distance }`. In contacts, `Held::touch_links` and
  `Touch::links`, use `RobotPart::Held(hand)` in place of `Held::link_name` or a fabricated
  link name. Actual link names convert to `RobotPart::Link`. Match `against` as a `WorldPart`
  to distinguish obstacles, the object being set down or handed over, and riders.
- **Breaking:** Read one answer per problem, in input order. In place of `ToolPathResult`,
  `JoinResult` and `TaskResult`, `follow` returns a vector of `Followed` (`path`, `fraction`,
  `stopped`), `join` a vector of `Joined` (`paths`, `blends`), and each task a vector with
  either the candidate plans or a `TaskFailure` for each problem. Python returns lists.
- **Breaking:** On `PlanResult` and `IkResult`, replace `solved()`, `Solved`, per-problem
  `best` and `nearest`, `IkResult::solution` and per-seed arrays with `at(i)`, `iter()` and
  `seeds(i)`. A plan's answer is its shortest valid `Planned` or a `PlanFailure`. IK gives
  `Some(IkSolutions)` with `best()` and `nearest(q)`, or `None`. Seeds are `Planned` and
  `IkSeed` respectively. In Python, index the result with `result[i]`. A successful plan has
  a control-point array. Its `result.seeds(i)` entries are `PlanSeed` objects whose `path`
  can be `None`.
- **Breaking:** Keep the original problems and pass them before the result to `ik::failures`
  and `batchplan_data::datagen::recovery_problems`. Python uses the same argument order in
  `bp.ik_failures` and `bp.datagen.recovery_problems`.
- **Breaking:** Import `datagen`, `npy` and `lerobot` from the new crate `batchplan_data`.
  Add the `batchplan-data` dependency and enable its `lerobot` feature for LeRobot exports.
  Python retains `batchplan.datagen`, `batchplan.npy` and `batchplan.lerobot`. For
  `reset_states`, allow for contact with the held object only from the hand's own links.
- **Breaking:** Replace `turn` and `pull` with `articulate`. Build
  `Articulate::new(start, object, grasps, stroke)` with `Stroke::Turn { screw, angle, support,
  stays }` or `Stroke::Pull { direction, distance }`. Python takes
  `bp.Articulate(world, start, object, grasps, stroke)` with `bp.Stroke.Turn` or
  `bp.Stroke.Pull`. In miru, `GripCandidate::turn` and `GripCandidate::pull` return `Articulate`.
- **Breaking:** Read a task's turn or pull motion from `plan.stroke`, and its outcome from
  `plan.effect` on `TaskPlan<E>`. A pick gives the `Held`. A place gives a `Placed` with
  `object`, `carried`, `falling`, `opening` and `onto` (the updated hold for a place onto
  another hand). An articulation gives `Some(Obstacle)` after a turn or `None` after a pull.
  A handover gives a `Handed` with `held` and `meeting`. Python reads the same outcomes from
  `plan.effect`. In miru, supply the effect type to `GripPlan`, `GripPlans` and `GripOutcome`.
- **Breaking:** Match `CandidateStop` by step to read its reason, the angle `turned` or the
  distance `pulled`. Use `stop.step()` and `stop.contacts()` in place of the fields. A failed
  transit carries its `PlanFailure` in `CandidateStop::Transit`. For a tool path, read the contacts
  from `ToolPathStop::Collision { contacts, .. }`. Python has a `CandidateStop` class per step.
- **Breaking:** Give a pull a target distinct from its grasp. A pull that rounds to its grasp
  is an input error. Handle `ToolPathStop::Stationary` when a stroke or straight leg rounds
  to its solved start.
- **Breaking:** Match each case of `IkFailure`, `PlanFailure`, `ToolPathStop`, `RestFailure`,
  `FollowStatus`, `ServoStatus`, `TaskStep`, `CandidateStop` and `Contact` explicitly.
  These and `TaskFailure` are exhaustive and implement `Display`. In Python, use `str()`
  for the diagnostic and a class pattern to read the fields of a failure, status, contact or part.
- **Breaking:** Match `PairMeshes` as `Apart`, `Meet` or `Undecided`, and
  `batchplan_data::datagen::Origin` as `Nominal` or `Recovery`. Both are exhaustive.
  Use the corresponding Python variants in place of `PairMeshes.Other` and `datagen.Origin.Other`.
- **Breaking:** Set `FollowerOptions::keeps` in place of `replan`. The default, `Keeps::Path`,
  stops on the path when motion ahead collides and holds a robot measured past `tolerance`.
  For a trajectory from `plan`, choose `Keeps::Goal` to replan to its endpoint as
  `replan: true` did. Python takes `FollowerOptions(keeps=Keeps.Goal)`.
- **Breaking:** When `Follower::tick` reports `FollowStatus::ReplanDiscarded`, cancel the queued
  replan and continue the original trajectory.
- **Breaking:** Set `RobotOptions::limit_tolerance` in place of `start_limit_tolerance` on
  `PlanOptions` and `ToolPathOptions`. The default is 1 mrad. `plan`, `follow` and the tasks
  clamp starts within that tolerance. Supply measured positions to `servo` and `Follower::tick`,
  and seeds to `solve_ik`, within the same tolerance. They clamp readings and seeds just past
  a limit and reject those farther out.
- **Breaking:** Set the start velocity and acceleration to zero for each joint in
  `PlanProblem::hold`.
- **Breaking:** Supply a finite pose with a unit rotation for each `HandConstraint`.
- **Breaking:** Match `Error::Input(_)` (in Python, catch `InputError`) in place of matching
  input-error text. Invalid limit tolerances are input errors. A strict start error names the
  joint and its bounds.
- **Breaking:** Use `Trajectory::time(&robot, path, &timing)` in place of `try_new`,
  `with_hand_speed` and `moving`. Put `speed_scale`, `hand_speeds`, `start` and `holding` on
  `Timing`, or use `Timing::default()` for full speed from rest. For a batch replace the
  speed scale and `PathTiming` arguments with `time(device, paths, timings)`. Verify with
  `trajectory.check(robot, None)` from rest or `Some(&state)` from motion, in place of
  `check_from`. Python uses `Trajectory(robot, path, ...)`, `time(device, paths, ...)` and
  `trajectory.check(robot, start=None)`. Batched timing checks each list has one entry per path.
- **Breaking:** Use `None` for uncapped `HandSpeed::linear`, `HandSpeed::angular` and
  `TaskOptions::tool_speed`, and a finite positive value for a cap. To slow the joints set
  `Timing::speed_scale`. The hand caps apply as given when the scale is below one.
- **Breaking:** Replace `PlanOptions::rrt` and `shortcut` with `clearance` for both stages
  and `max_samples` for the old `rrt.max_iterations`. Drop the other search and shortcut
  settings. Set `PlanOptions::rng_seed` to vary the search, goal IK and optimization together.
  In place of `goal_ik`, call `solve_ik` with custom options and plan to its joint solution,
  or let `plan` use `IkOptions::default()`.
- **Breaking:** Drop the following options from Rust literals and Python constructors.
  Their former defaults now apply.
  - `IkOptions`: `screening`, `rotation_weight`, `damping`, `collision_step` and `collision`.
    Read the collision margin from `IkOptions::COLLISION_MARGIN`.
  - `PlanOptions`: `iterations`, `collision`, `samples_per_span`, `history`, `initial_step`,
    `acceleration_weight`, `velocity_weight` and `validate_substeps`. Drop imports of
    `trajopt::MAX_HISTORY`.
  - `ToolPathOptions`: `rotation_step`, `resolution` and `iterations`. `TaskOptions`: `tool_path`
    and `held_spheres`. `FollowerOptions`: `plan`.
  - `ShapeGraspOptions`: `tip` and `overlap`. `SurfaceGraspOptions`: `first_touch` and `contact`.
    Read the contact radius from `SurfaceGraspOptions::CONTACT`. Call `grasp.moment(screw, gripper)`
    without an options argument.
  - `RestOptions`: `touching`, `clearance`, `friction`, `tipping`, `look_closer` and
    `seen_from_above_holds`. Read the cell size from `RestOptions::TOUCHING` and call
    `Surface::from_shapes(shapes)` without spacing. Python exposes all three distance constants.
  - Omit `RobotOptions::base_link` to use the description's root, and omit `SphereOptions::rng_seed`.
- **Breaking:** Replace `ServoOptions` with `servo(device, worlds, world, state, hand, target, dt)`
  and pass the control period in seconds. Gain, linear and angular speed, damping and stopping
  distances use their former defaults.
- **Breaking:** Call `join(device, worlds, sequences)` without `JoinOptions`.
- **Breaking:** Call `robot.qualify(pair_meshes)` with a boolean in place of `QualifyOptions`.
- Python enum constructors convert fields to the types returned by the library, including contact
  tuples and read-only configuration arrays.
- The GPU backend uses `wgpu` 31 and returns `Error::Gpu` if the device is lost at submission.

### Removed

- **Breaking:** Remove `Detour`, `FollowerOptions::detour` and matches on `FollowStatus::Resumed`.
  Choose `Keeps::Path` for motion that must keep its path or `Keeps::Goal` for a free-space replan.
- **Breaking:** Call `plan` for search and shortcutting. The `rrt` and `shortcut` modules,
  `rrt::connect`, `shortcut::shortcut`, `RrtProblem`, `RrtResult`, `RrtOptions` and
  `ShortcutOptions` are no longer public. Replace their `check` methods
  with `PlanOptions::check` (Python `options.check()`) to validate planning options.

### Fixed

- A follower holding the measured position reports `FollowStatus::Blocked` on subsequent clear
  ticks, including after a collision stop.
- Planning accepts RNG seeds through `u64::MAX`.
- GPU adapter discovery skips OpenGL to avoid a deadlock on NVIDIA under Vulkan. On Linux,
  repeated device creation keeps the NVIDIA Vulkan driver loaded so the adapter stays discoverable.
  A separate stall in device destruction remains. [Device notes](docs/robots.md#devices)
- Fitted spheres are centered inside a closed mesh that folds over itself or has an inward-facing
  shell. The same overhang bounds apply as for other closed meshes, including when loading a
  robot with `SphereOptions::max_overhang`.
- Self-collision filtering keeps rare cross-arm and joint-limit contacts checked. It discards a
  candidate pair only when it proves the links cannot meet over their full joint limits.
  Setting `SphereOptions::self_collision_samples` to zero keeps every candidate checked.
  `robot.qualify(true)` no longer reports separated meshes as meeting. To update a saved
  `CollisionModel`, refit with the original options and save it again. A cached model keeps
  its previously ignored pairs.

## [0.18.0] - 2026-12-06

### Added

- `IkFailure::ReachedWithoutPush { hands, configuration }`: where no seed reached the targets but
  the solve without the push away from obstacles did, free, `ik::failures` gives the original hand
  errors and that joint configuration.
- The `/create-oracle` skill sends each phase as one motion (`join` timed with `HandSpeed::near`,
  or one `ToolPath` through a gentle turn), caps a held tool at its tip
  (`HandSpeed::tool_offset`), holds a socket in the other hand on the device (`Device::holding`),
  and sets a pitched hand's height from its spheres; the robots guide says how
  (`Robot::hand_spheres`). It puts the hand's IK frame at the pinch centre, pitches grasps
  with `ShapeGraspOptions::tilt`, chooses a staged motion's orientation from one batch of IK and
  one of tool paths, and says what a roll band asks of `PoseTolerance` and how to find the axis an
  arm of fewer than six joints needs freed.
- `Device::holding(&[Held])`: a device whose robot holds each object as a call given it as
  `holding` does (fingers relocked, spheres fitted per shape and kept, payload carried), on the
  same hardware, so a problem's `holding` holds a second object in another hand on top. One that
  must meet the other names its link, `Held::link_name()`, in its `touch_links`. A hand that holds
  one already is an input error naming it, as are a hold by several hands (`Held::also`), which
  goes as a problem's `holding`, and a task working with a hand the device holds with. In Python,
  `device.holding([held])` and `held.link_name()`.
- A handover's meetings can tilt what is held: `MeetingOptions::tilts`, angles the giver's hand
  points from straight down toward the taker's side, each at eight turns of the hand about its own
  axis at every position `handover_poses` proposes. A quarter turn has the hands side on. The
  meetings that keep the object as the giver holds it have the giver's hand straight down after a
  pick from above and the taker's straight up under it, which arms over a table as high as their
  shoulders do not reach: every candidate stops at `TaskStep::Reach`. The tilted meetings come
  after those, only where asked for. In Python, `MeetingOptions(tilts=[...])` as the last argument
  of `handover_poses`, which may be left out.
- miru's `Memory` holds a thing of several shapes that a look gave as an object each, as a pot
  and its two handles: `Act::Picked` names the objects the hold's other shapes are (`parts`, as
  many as `Held::parts`), whatever each stands on. They leave the objects with it, each
  look's mask leaves them out, a let-go sets each down under its id where the pick's frame puts
  it (where a place plan's `TaskPlan::carried` has it), and a hand of two that lets go is the
  hold said otherwise, as before. Not modelled, and refused: a thing set on such a hold or such
  a hold on another, `Kept::surface_held` of one, one a restart brings back, and
  `Observed::picked` with one (`miru/docs/status.md`).
- miru's `Kept::surface_of(device, ids)`: what a look read of several objects as one surface,
  for `grasps_on` of a thing picked as one.
- **Breaking:** `grasps` can turn its grasps about their closing line: `ShapeGraspOptions::tilt`
  (radians; 0, square, as before, to the bit) gives each grasp once turned each way, its frame
  and closing line kept, for an arm that reaches a low object only pitched or a hand that takes
  it in a handover and sets it down upright. Over a `floor`, a turned grasp the floor rules out is
  left out, not drawn back. A `ShapeGraspOptions` literal needs the new field (`tilt: 0.0`);
  literals with `..ShapeGraspOptions::default()` are unaffected. In Python,
  `ShapeGraspOptions(tilt=0.5)`.
- **Breaking:** a hand speed cap can measure a frame fixed in the hand, as a held tool's tip:
  `HandSpeed::tool_offset` (in the hand's IK frame, as `Held::offset_in_hand` gives it) is the
  frame whose speed `linear` caps and whose distance to `near` decides where the cap holds; a hand
  that turns moves a tip faster than itself. `None` measures the hand's IK frame, as before, to
  the bit. A `HandSpeed` literal needs the new field (`tool_offset: None`). In Python,
  `HandSpeed(hand, 0.1, tool_offset=tip)`.
- `HandReach::excludes_at(target, tool, &options)`: the reach bound for a pose whose tolerances
  IK meets at a tool, at `tool` in the hand's IK frame, as `solve_ik` screens a problem with a
  tool offset. A hand turned within the rotation tolerance about the tool swings its wrist about
  the tool, not the hand's frame. In Python, `HandReach.excludes_at`.

### Changed

- A pick, place, handover, turn or pull whose IK misses a grasp or release goes on with the free
  configuration `ik::failures` finds without the push away from obstacles, where the candidate
  stopped at the reach as colliding, with no contacts: a task that succeeded before can plan an
  earlier candidate.
- **Breaking:** IK with a tool offset (`IkProblem::tool_offsets`, `PlanProblem::tool_offsets`,
  `for_held`, `for_held_offset`) meets its tolerances at the tool, where `HandResidual` and
  `follow` measure it, not at the hand's IK frame, which a turned hand can leave within them
  while the tool misses by the offset times the rotation error: `IkResult::position_error`,
  `success`, the screening and `plan`'s goal IK read the tool's position. A solution with the
  hand within the tolerances and the tool past them is no longer one, and one with the tool
  within them and the hand past them is. The steps still drive the hand's IK frame, so where an
  arm cannot cancel a turn left at the tool (one of five joints, or with a joint at its limit), a
  tool pose it can reach may still be reported missed. Calls without a tool offset are unchanged.
  On a GPU, a call with one reads the tool's error in a kernel of its own, which the first such
  call builds unless `Device::warmup` has.
- **Breaking:** `solve_ik` takes no steps for a problem with a target past the hand's reach bound
  (`Robot::hand_reach`, `HandReach::excludes_at` with the IK's options, at the hand's tool where it
  has one), which no configuration reaches within the tolerances: its seeds come back where they
  start, measured there as with `iterations: 0` (the position error at its tool where it has one),
  none successful, so its seeds' errors no longer say how near the hand comes: read that from
  `ik::failures`, which solves it once without the bound and the push, as it solved such a problem
  before, so the reasons are what they were. A place over every spot of a table, or a plan to a pose
  too far away, no longer runs the pushed solve for the poses out of reach. The other problems of a
  call solve as before, to the bit on the CPU and on a GPU, whose lanes still count every
  configuration of the call.
- **Breaking:** a pose out of reach says which hand misses and by how far.
  `PlanFailure::GoalUnreachable` and `IkFailure::Unreachable` carry `hands`, a `HandResidual` for
  each hand the IK targeted, in hand order: at the seed nearest the poses, but a hand that misses
  there, other than the one of those that misses most, at the seed nearest its own pose of those
  where it reaches it, where any does. So where no seed reaches the poses, at least one hand is
  not `converged`, and those not `converged` miss, the one with the largest error of those that
  miss at the seed nearest all the poses and any other at every seed. A task's candidate stopped
  at `TaskStep::Reach` as `ToolPathStop::Unreachable` fills `hands` the same way, each entry
  naming its hand (a handover's giver and taker, both hands of a pick by two). They are measured by
  forward kinematics on the host, from configurations IK returned, only for what failed. Match the
  variants as `PlanFailure::GoalUnreachable { .. }` and `IkFailure::Unreachable { .. }`, or with
  `{ hands }` to read them. `HandResidual` now lives in `ik` (`batchplan::ik::HandResidual`;
  `batchplan::HandResidual` is unchanged). In Python, `PlanFailure.GoalUnreachable` and
  `IkFailure.Unreachable` have the same `hands`.
- **Breaking:** `handover_poses` takes `&MeetingOptions` (`MeetingOptions::default()` for the
  meetings it gave before, which are `Handover::new`'s still).
- **Breaking:** miru's `Act::Picked` gains `parts`: a literal sets `parts: vec![]` for a thing of
  one shape, which is picked as before, with as many allocations, in about 160 ns of
  `Memory::after` where it took 125 (one pick among three objects, on one core of a Ryzen AI
  Max+ 395).
- **Breaking:** `Robot::spheres` (Python's `Robot.spheres` too) lists the spheres of a link of
  more than 64 in the order of its clusters (below), no longer in `collision_model()`'s, so code
  must not pair the two by index within such a link.
- The CPU device checks a batch of up to 1,024 clearances on its threads, rather than on the
  calling thread, once the batch's work reaches that of 256 of the Panda's configurations. A
  configuration's work counts the robot's links, its spheres and the pairs of its spheres it
  checks against each other, or, for a pair of links one of which is split into clusters (below),
  the pairs of their clusters. Before, every batch of up to 1,024 stayed on the calling thread,
  whatever the robot. Now the Panda's batches of 256 to 1,024 configurations go to the threads, and
  a robot whose configurations cost more sends fewer: two Pandas send batches of 57 or more, and
  two UR5e arms fitted to 512 spheres each any batch of more than eight, as the 64 seeds IK draws
  for one problem. Batches of more than 1,024 go to the threads as before, except on a device of
  one thread, which checks every batch on the calling thread: its one thread would do the same
  work after the handoff. Results are the same to the bit.
- Self-collision groups links with more than 64 collision spheres into 32-sphere spatial bounding
  clusters on both CPU (scalar and SIMD lanes) and GPU, and evaluates stored-frame GPU
  self-collision in the tighter link's local frame (entering stored frames whenever a robot has
  more than 64 checked link pairs or a non-attached link with more than 64 spheres). On multi-hand
  clustered robots, single-hand IK also skips immobile links and pairs via a 32-bit moving-joint
  mask; held objects of any sphere or cluster count share the same compiled GPU shaders. On
  `examples/sphere_budget.rs -- 1024`, two UR5e arms (1,020 spheres, up to 178 on a link) speed up
  by 9.1×/7.5× on GPU `evaluate` and 8.8×/11.0× on GPU IK (Radeon 8060S / M3 Max Metal), and
  4.6×/4.6× on CPU `evaluate` and 3.1×/3.8× on CPU IK; two Pandas (1,019 spheres, up to 104 on a
  link) speed up by 3.6×/3.2× on GPU `evaluate`, 4.2×/4.4× on GPU IK and 1.25×/1.5× on CPU IK.
  Results stay equivalent within `f32` rounding, moving for robots with more than 64 spheres on a
  link on CPU (whose spheres are spatially reordered and summed by cluster) and for robots with
  stored frames on GPU; robots with at most 64 link pairs and at most 64 spheres per link are
  unchanged to the bit.

### Fixed

- `plan` refused a pose goal as `GoalCollides` with no contacts, and `ik::failures` a target as
  `Collides` with none, when the solve without the push away from obstacles found a free solution:
  `plan` now takes that solution as its goal, and `ik::failures` reports `ReachedWithoutPush`.
- GPU `solve_ik` failed with a `wgpu` storage-buffer binding-size validation error when screening
  was enabled (`IkOptions::screening` with `kept < seeds`) and one problem's `seeds` exceeded the
  configurations that fit a single GPU chunk (for example, on a robot whose link frames live in
  storage memory on an adapter with a small `max_storage_buffer_binding_size`): rounding the chunk
  up to a whole problem oversized the binding. Such calls now run the screening steps in chunks,
  rank each problem's seeds on the host, and finish the `kept` seeds in a second pass; calls whose
  seeds fit a chunk run as before, to the bit.
- IK holding an object in two hands (`Held::also`), where the caller gave a hand it places a tool
  offset but no target: `IkResult::problems` gives that hand the placed target, at its IK frame
  and without the offset, as the solve measures it. It was left without a target there.
- A tool path stopped as `ToolPathStop::Unreachable` lists each tracked hand by its own solve: of
  hands that share no joint, those after the one that missed went unsolved and read a step short,
  not `converged`. Each is now solved for that step, so of the tracked hands, those not
  `converged` are the ones that stopped the path. A hand that holds the object with the path's
  hand (`Held::also`) is still solved only once every tracked hand reached its pose, and where
  one misses is listed where the step began. The path itself is unchanged, and the extra solves
  run only at a stop.
- A tool path with a `PoseTolerance` looser than the path's precisions, along the target's axes
  or the world's, stops as `ToolPathStop::Unreachable` less often where it can go on. Each
  iteration of a step's solve took only the axes past their bands, so its motion pushed others
  out, which the next took by turns until the iterations ran out; with `world_position` on a
  hand pitched off the world's axes, this stopped paths that went through with the target's axes
  or no tolerance. An axis inside its band that an iteration would push out is now held at the
  band's edge, and a swing inside its cone at the cone's edge on its way out, so such paths take
  another motion within their bands: in random trials, far more that stopped now go through than
  the reverse (a few that went through now stop, near a singularity, at a joint's limit or with
  joints held), and fewer that went through now meet a collision than collided and now go
  through. A path with no tolerance moves exactly as before.
- `HandReach::excludes` no longer rules out a target IK solves at a position tolerance of hundreds
  of metres or more, where IK's error in `f32` rounds short of the tolerance by more than the
  bound allowed, nor one a GPU solves turned up to 1e-4 rad past the rotation tolerance, where
  its driver's `atan2` reads the rotation error short.

## [0.17.0] - 2026-12-02

### Added

- Rust and Python pose-goal problems offer `with_vertical_approach` to constrain a vertical
  approach for each targeted hand.
- The worked MuJoCo oracle includes a constrained vertical approach for a grasp whose
  Cartesian path stopped short.
- Python clients can measure which named MuJoCo pads contact a body and how far it moves
  relative to the hand between two observations.
- Zero-allocation inverse dynamics for real-time control loops: `Robot::torque_into` reuses a
  prebuilt rigid-body dynamics tree cached on `Robot` (invalidated automatically by `attach`,
  `detach` and `relock`) and a thread-local workspace, running a direct single-sweep Featherstone
  RNEA pass instead of the three-sweep TOPP decomposition. `Robot::torque`, `Trajectory::torque_load`
  and `Trajectory::check` use the same cached dynamics and single-sweep pass.

### Changed

- **Breaking:** Rust’s `ToolPathStop::Unreachable` carries the waypoint index and per-hand
  residuals for a failed Cartesian solve. Match with `{ at, .. }` to read just the pose, and
  borrow stops when inspecting them by index. The Python binding exposes the same diagnostics.
- Cartesian `follow` reuses forward kinematics between independent hands and when reporting
  errors at an unreachable waypoint.
- The `/create-oracle` skill walks from the task’s success condition to an executed, measured rollout.
  It includes separate guidance for robot setup, phase failures and audits of existing policies.
- **Breaking:** Batched IK, collision-free planning, Cartesian `follow`, task synthesis (`pick`,
  `place`, `pull`, `turn`, `handover`), resting-pose search, `Follower`/`servo` and dataset export
  now sit behind the default `plan` Cargo feature (`default = ["gpu", "plan"]`). Onboard
  controllers can depend on `batchplan` with `default-features = false` for kinematics,
  `Robot::torque` / `torque_into`, trajectory evaluation/braking (`Trajectory::at` / `stop`), and
  CPU collision checking without compiling the planning or GPU stack.
  CPU-only planning builds use `default-features = false, features = ["plan"]`.

### Fixed

- Cartesian paths avoid unnecessary interior stops when a pose tolerance admits continuous
  motion or one joint reaches its limit while the others can keep moving. Repeated IK
  configurations at either endpoint no longer introduce a reverse move or a timed dwell.

## [0.16.0] - 2026-11-30

### Added

- Native simultaneous independent multi-hand `follow`: `ToolPath::also` (`HandPath`) tracks
  multiple hands through independent synchronized waypoints in a single full-robot trajectory with
  inter-arm self-collision checking (solving coupled shared joints as one stacked DLS system and
  disjoint arms simultaneously). Python: `HandPath`, `ToolPath(..., also=[...])`.
- Held-object and custom TCP-offset targeting in `plan`, `solve_ik` and `follow`:
  `PlanProblem::tool_offsets`, `IkProblem::tool_offsets`, `ToolPath::tool_offset`,
  `HandPath::tool_offset`, `for_held` / `for_held_offset` constructors, and `Held::object_pose`,
  `Held::object_offset`, `Held::offset_in_hand` and `Held::hand_pose`. In `follow`, straight
  moves, turns and tolerances are tracked directly at the offset frame.
- Partial-DoF and per-axis pose tolerances in `follow`: `PoseTolerance` (`exact`, `position_only`,
  `axis_aligned`, or per-axis position/rotation tolerances with optional world-frame position) on
  `ToolPath::tolerance` and `HandPath::tolerance`, allowing unconstrained spin/roll/yaw or finite
  slack bands without triggering `ToolPathStop::Unreachable` near wrist limits.
- Per-pair guarded clearance / surface-sliding margins: `Touch::clearance`, `Touch::guarded` and
  `Touch::held_guarded` across CPU scalar, CPU SIMD, GPU kernels, `contacts` and `MeshModel` —
  negative or zero margins allow smooth sliding along a surface without RRT/trajopt repulsion
  while still blocking deeper penetration; positive margins enforce extra standoff.
- Composing obstacle transforms and direct MuJoCo world sync: `Obstacle::transformed(pose)`
  composes `pose` on top of an obstacle's local frame (distinct from `Obstacle::placed`, which
  replaces it), `SdfGrid::from_convex_hull` builds a convex-hull distance grid, `Robot::link_names`
  lists link names, Python's `World.sync_from_mujoco(model, data, ...)` reads live colliding
  MuJoCo geoms directly via zero-copy NumPy buffers (including concave multi-geom fixtures,
  cylinders, articulated flaps and cached mesh convex-hull grids without converting excluded
  meshes), and Python's `Held.from_mujoco_body(model, data, body_name, robot, hand, q, ...)`
  builds multi-geom `Held` objects directly from live MuJoCo bodies.

### Fixed

- `Held::shapes_at` and `Held::holding` now preserve `Held::object`'s local pose (matching
  `Held::parts` and `Held::carries`) instead of overwriting it with `placed()`, preventing
  offset MuJoCo bodies from sinking into supports below their base.
- `plan` with `start_limit_tolerance > 0` now clamps held joints in `Goal::Joints` when they match
  a raw `start` joint clamped to its limit, avoiding the `start_limit_tolerance` + `hold`
  catch-22 on joint-goal problems.

### Changed

- **Breaking:** `ToolPath` gained `also`, `tool_offset` and `tolerance` (plus `ToolPath::new`);
  `PlanProblem` and `IkProblem` gained `tool_offsets`; `Touch` gained `clearance`. Struct literals
  constructing them directly should add the new fields or use struct update syntax with `::new`.

## [0.15.0] - 2026-11-29

### Added

- `Robot::qualify` reports every pair of links the collision model never checks
  (`Qualification::ignored`, `IgnoredPair`) and why (`IgnoreReason`: adjacent, an SRDF, an MJCF
  `<contact><exclude>`, a given model's list, an attached object, spheres that overlap at the
  default configuration, or meshes never seen colliding in the fit's samples). With
  `QualifyOptions::pair_meshes` (off by default: seconds for an arm, longer for denser meshes and
  more pairs), each ignored pair but adjacent links and attached objects also says what its meshes
  can do within the joint limits (`PairMeshes`): proven apart by branch and bound on their
  distance, found meeting and the deepest a search found, or neither. On the UR5e URDF,
  `base_link_inertia` and `upper_arm_link` are ignored for overlapping at rest and meet up to 8.5
  mm deep. A listed pair that meets is information, not an error: its author may ignore it on
  purpose, as where the collision meshes overstate the links. In Python,
  `qualify(pair_meshes=True)`, `Qualification.ignored`, `IgnoredPair`, `IgnoreReason` and
  `PairMeshes`.
- `Pick::parts`: an object of several shapes (a cap of a disk and a ring of walls, a mug and its
  handle) is picked up as one thing. The fingers may touch any of its shapes, so a grasp closes
  across them; they leave with it, and the hold has them as they are (`Held::parts`): every call
  that holds it checks them, a place sets them down with it (`TaskPlan::carried`), and what is
  set on it (`Place::onto`) may touch them as it may the object. Python: `Pick(parts=[...])`,
  `Held.parts`.
- `Surface::from_shapes`: known shapes (boxes, spheres, cylinders, capsules and distance grids,
  so a scene file's meshes and hulls) become the points over their surfaces with the normals out
  of them, every point of a surface within half the spacing asked of one (`RestOptions::touching`
  for `rests_on` and `falls_into`, so every cell over a top holds one), a point inside another of
  the shapes left out. More points than four times the cells `rests_on` reads at most is an input
  error naming the largest shape. A simulator's or a caller's support or container needs no
  camera. Python: `Surface.from_shapes`.
- `World::names`, `World::named` and `World::add_body`: a world keeps what a scene file calls
  each obstacle (`World::load` names each for its body, or a geom of the world body by its own
  name), adds a simulator's body named for it, and finds a task's `support` or a `Touch`'s
  obstacles by name. Python: `World.names`, `World.named`, `World.with_body`.
- The oracle (`python/oracle/`, `python -m oracle`): a two-armed robot of the repository's own
  in MuJoCo, driven through pick, place, handover, two-handed, bin, servo and follower tasks by
  the Python package alone, each measured in the simulator; a release check, not shipped
  ([oracle](docs/oracle.md)).
- `RobotOptions::frames` and `Frame { name, parent, pose }` (`Frame::new`): named frames a caller
  adds to a robot of any format, each fixed to a link, a frame of the description (an MJCF
  `<site>`) or another of them, a link of the robot where `ee_links` names it, as a site is. A
  hand whose tool frame does not keep the convention (z out of the hand along the fingers, y
  along their travel) takes one turned to fit, with no edit to its file. A frame that takes a
  link's or another frame's name, an unknown parent, parents that lead back to it and a pose that
  is no rotation are input errors that name it. Frames have no geometry, so a collision model
  loads with or without them. Python: `bp.Frame` and `RobotOptions(frames=[...])`.
- `Qualification::finger_directions`: per hand, which way its fingers point in its IK frame,
  measured from its palm's origin to the middle of its fingers' spheres; near (0, 0, 1) where the
  frame keeps the convention `grasps`, `pick`, `place`, `handover` and `Robot::tip` rely on.
  Python: `Qualification.finger_directions`.
- Python binds the rest of the library: depth images, robot masks, distance grids and fused maps
  (`DepthImage`, `RobotMask`, `SdfGrid`, `OccupancyMap`, `Occlusion`, `Obstacle.from_grid`,
  `sdf.on_shapes`), grasps of a surface (`grasps_on`, `Surface`, `Grasp.moment`), rests and falls
  (`rests_on`, `falls_into`, `rest_failures`, `Release.from_`), joining motions (`join`,
  `Sequence`), training data (`bp.datagen`, `bp.npy.export` and `bp.lerobot.export`, which the
  wheels now carry), `MeshModel`, `Robot.breach` and `Device.contacts_holding`. A
  `JointTrajectory` and a `Demonstration` can be built from data recorded elsewhere.
- `CollisionModel::ignores(a, b)`: whether two links are never checked against each other, in either
  order, and `CollisionModel::ignored_pairs()`, each such pair once, sorted. `self_collision_ignore`
  stores each pair under one of its two links (the file's format), so a link's entry need not list
  every link it is paired with. In Python, `CollisionModel.ignores` and `ignored_pairs`.
- `scripts/validate_mjcf.py`: an MJCF robot against MuJoCo's compile of the same file, link and
  hand-frame poses, joints and limits, contact excludes, self-collision both ways, the spheres'
  cover of MuJoCo's own geometry, IK and plans among boxes, each in MuJoCo; it exits 1 naming
  what mismatched. `python/tests/test_mujoco.py`
  runs it on a two-armed robot of primitives and the Menagerie models, and runs
  `scripts/validate_bodies.py` on its scenes, wherever the `mujoco` package installs (the dev
  group's `mujoco-core`, Python 3.11 and newer).
- Python: `IkProblem` takes its targets as a `PlanProblem`'s goal takes poses, a `Pose` for a
  robot with one hand or a `Pose` or `None` per hand, positionally or as `targets=`:
  `bp.IkProblem(0, (left, right))` and `targets=pose` were a `TypeError`. Calls that worked keep
  working.
- Joint torque limits in timing, opt-in: `RobotOptions::torque: Some(TorqueOptions { gravity })`
  keeps every joint's torque within its limit wherever a trajectory is timed, stopped or checked,
  from the links' masses and the joints' torque limits the description gives (URDF `<inertial>`
  and `effort`; MJCF `<inertial>` or the mass of a body's geoms as MuJoCo computes it,
  `armature`, `actuatorfrcrange`
  and joint actuators' `gear` times `forcerange`; OpenUSD `PhysicsMassAPI`, drive `maxForce` and
  `MjcActuator` force ranges). `JointLimits::torque` replaces a joint's limit. The torque along a
  path is TOPP's `A s̈ + B ṡ² + G`, from the recursive Newton-Euler algorithm at every stage.
  Loading with it refuses a robot whose moving links' masses are unknown, that gives no mass or no
  torque limit; `Qualification::massless` lists links with geometry and no mass. A path along
  which gravity alone needs more torque than a joint has is `Error::Unsafe`, naming the joint; in
  `pick` and `place` it is that candidate's own outcome, and a task none of whose candidates
  remains stops at `TaskStep::Timing`. `None`, the default, times every path as before, to the
  bit.
- What a hand carries weighs on its timing: `Held::payload`, `AttachedObject::inertial` and
  `Pick::payload` take an `Inertial { mass, centre_of_mass, inertia }` (`Inertial::solid` spreads
  a mass through a shape), carried by tasks, `time`, a `Follower`'s replans and stops, and a robot
  it is attached to. Without one, a held object weighs nothing. A payload in a hand whose object
  the device's robot has attached already would count twice, and is an input error. Hands that
  hold an object together, and a handover, refuse a payload: how its weight is shared is not
  determined.
- `Robot::torque(&JointState)`, the inverse dynamics at a state; `Robot::torque_limits()`;
  `Trajectory::torque_load(&robot)`, each joint's largest torque as a share of its limit.
- Python: `TorqueOptions`, `Inertial`, `RobotOptions.torque`, `JointLimits.torque`,
  `Held.payload`, `AttachedObject.inertial`, `Pick.payload`, `Robot.torque`,
  `Robot.torque_limits`, `Trajectory.torque_load`, `Qualification.massless`, and `time(...,
  holding=...)`.
- Python: `TaskStep.name`.

### Changed

- **Breaking:** `Device::gpu` no longer chooses any software renderer (an adapter wgpu reports as
  `DeviceType::Cpu`: Mesa's llvmpipe, SwiftShader, DX12's WARP), where before it left out only
  WARP: on a machine with no hardware adapter that qualifies it fails, naming the renderer it left
  out, so `Device::gpu(..).or_else(|_| Device::cpu(..))` falls to the CPU device, which is faster
  on the same cores. On a Raspberry Pi 5, whose V3D adapter does not qualify, `Device::gpu` had
  taken llvmpipe and solved 507 problems a second of the 512-problem `bench`, where the CPU device
  solves 1,772. Name one with `Device::gpu_named(&robot, "llvmpipe")`.
- **Breaking:** `SphereOptions::budget` is an `Option<usize>`. `None`, the default, derives the
  budget from the robot: six spheres for each link a joint moves that has collision geometry, and
  at least 64 for each hand (64 for a robot of none). A robot with one hand and at most ten such
  links keeps 64 and fits the same spheres as before, byte for byte (the Panda, both UR5e
  descriptions, the SO-101, the 2F-85). Every other robot fitted at the default gets more spheres,
  fits tighter and checks slower: two arms get at least 128 (two UR5e arms reach 31 mm past their
  meshes where 42, and CPU `evaluate` of 100,000 configurations takes 16.0 ms where 7.5), and so
  does an arm carrying a hand of several links (the UR5e URDF with the 2F-85: 15 links, 90
  spheres, 17.4 ms where 12.1; a Panda arm with the 2F-85 would get 96). `evaluate` and IK take
  1.1 to 2.7 times as long on the CPU and the GPU, and plans change both ways: the two UR5e arms
  solve 16 of 16 problems where 8, two Pandas 10 where 16 (`examples/sphere_budget.rs`,
  [benchmarks](docs/benchmarks.md#fitting-collision-spheres)). `Some(64)` gives the old default.
  `Qualification::budget` (a `SphereBudget`) reports what the robot got and whether it was
  derived, and the load errors name it and say whether it was. For an object a robot holds, the
  budget still caps nothing and only chooses its direct cover; `None` there is 64, as before.
  Python: `SphereOptions(budget=None)` by default, an int as before, `Qualification.budget`,
  `SphereBudget`.
- **Breaking:** `Robot::qualify` takes `&QualifyOptions` (`QualifyOptions::default()` for what it
  measured before).
- **Breaking:** `Held` and `Pick` gain `parts`: a literal that lists every field sets
  `parts: vec![]`.
- **Breaking:** `TaskPlan::falling` is a `Vec<Obstacle>`, the object and then each of its parts
  falling, empty where nothing falls, in place of an `Option` of the object alone. Python: a
  tuple, empty in place of `None`.
- miru's `Act::Picked` and `Observed::picked` refuse a hold of several shapes (`Held::parts`)
  with an input error: a memory does not model one yet (`miru/docs/status.md`).
- A place stops a release at which a part of the held object (`Held::parts`) sinks into a support
  deeper than the hold's spheres reach past it, at `TaskStep::Reach`: rests and falls are found
  for `Held::object` alone.
- **Breaking:** `World` gains `names`: a literal that lists every field sets `names: vec![]`.
- **Breaking:** `RobotOptions::default_q` takes the default configuration by joint name
  (`HashMap<String, f32>`, as an SRDF's `group_state` does), not in `Robot::joint_names` order,
  which a caller could learn only by loading the robot first; joints not named rest as before. A
  name the robot does not plan with is a load error naming it. Python: `default_q={...}`.
- **Breaking:** `servo` commands different states wherever a joint is at a bound, the hand would
  pass a speed cap, the joints are catching up with a solve that changed, or the arm is near a
  singular pose with less damping than its joints can follow. Steps of a reach at the default
  options that meet none of these are what they were but for the first of each motion, where the
  joints now speed up together.
  - A joint asked past its velocity limit, or toward an end of its range it must brake for, is
    held in the solve at the velocity it will have, and the others are solved for the rest of
    the hand's motion: a chain whose slide ran out of travel used to stop short of a pose its
    other joints reach, and now arrives.
  - The joints move toward what the solve asks as one, each by the same share of its change of
    velocity, so the hand's motion turns toward the one asked along a straight line; and they
    are slowed as one where the hand would pass `linear` or `angular`. Crossing a singular pose
    at the default damping the hand used to reach 1.2 times its cap; it now keeps within 2% of
    it.
  - `ServoOptions::damping` is the least damping. The hand's weakest direction is damped by
    more where the joints could not follow what the solve asks along it: the least that keeps
    their speed, acceleration and jerk within their limits on the way into a singular pose.
    With a fifth of the default damping, a Panda sent toward a target out of reach used to swing
    its hand back 0.29 m at ten times its cap; it now stalls once at full stretch, as a UR5e
    and chains with a slide and a mimic follower do. Crossing a singular pose with that damping
    the hand can still pass its cap, by up to 1.3 times; with none the status flickers there.
  - A step is `Stalled` by the share of the twist asked that the velocities asked of the joints
    give the hand, measured with the Jacobian. A pose the arm cannot take (a point in reach
    with a rotation it cannot have there) stalls it where no joint motion brings the pose
    nearer; clipped joint by joint, it used to go on past that.
- **Breaking:** a place or pick whose move in begins where the transit's world does not let it
  be, as an object lowered into what another hand holds from too near, stops at
  `TaskStep::Transit` as a collision (`CandidateStop::why` is `ToolPathStop::Collision`, with what
  collides in `contacts`), where it stopped with no reason, as a transit no plan was found for.
  `TaskFailure`'s sentence calls the step "planning the transit".
- **Breaking:** `RobotOptions` gains `frames`: a literal that lists every field sets
  `frames: vec![]`.
- **Breaking:** a tolerance `RobotOptions::sphere_tolerances` names is kept. Those links take the
  spheres their tolerances need first, each reaching at most twice its own; the links not named
  share what the budget leaves, at `SphereOptions::tolerance` scaled up by one factor where it is
  short. Before, every tolerance was scaled up by the same factor, so a tight one was not met and
  cost every other link overhang. Robots loaded with `sphere_tolerances` fit differently, and a
  budget that cannot hold the named links, with one sphere for each other link, is now a load
  error that says how many spheres they take, which take the most, the budget at which the robot
  fits as asked and the least that loads at all.
  To give a hand the budget first, name its links. Robots loaded without `sphere_tolerances` fit
  as before, sphere for sphere. `LinkQualification::tolerance` reports what each link's spheres
  were fitted to.
- The CPU's collision checks take a world's primitive obstacles and its distance grids apart, split
  when the world is uploaded, in one compiled copy for every world (27% to 41% less code in the
  searches' checks). With the grid's lookup out of the loops over primitives, those loops take the
  primitives' distances in line. On a Ryzen AI Max+ 395 and an M4 Pro, `evaluate` takes 16% to 23%
  less time, IK 11% to 17% (4% to 6% for a robot of 400 spheres), trajectory optimization 34% to
  40%, `contacts` 19% to 22%, and searches among distance grids 3% to 8%. Searches without grids
  and tool paths are within 1.3% either way, clearances between 3.4% less and 1.0% more, and
  clearances in a world with no obstacle at all up to 2.3% slower. Results are the same to the
  bit.
- **Breaking:** `PlanOptions::start_tolerance` and `ToolPathOptions::start_tolerance` are
  `start_limit_tolerance`, in Python too (`bp.PlanOptions(start_limit_tolerance=...)`), and
  `TaskOptions::plan.start_limit_tolerance` for tasks: the name says what it forgives, a start a
  little past its joint limits, and never a contact. A start against what a hand holds
  (`"held by hand N"`) is let touch it by the hand's links in `Held::touch_links`, which
  `PlanFailure::StartCollides`, `ToolPathStop::Collision`, `IkFailure::Collides`, `AGENTS.md`
  and the planning guide's handover section now say, the last with an example of a giver backing
  off what the taker holds.
- **Breaking:** `plan` draws the seeds of its goal IK for pose goals around the start, at spreads
  growing evenly to the joints' whole ranges (seed `s` of `n` within `s / (n - 1)` of each joint's
  range), where it drew them over the whole ranges: where the seed at the start falls short of the
  poses, as against a joint limit, the path still ends on a branch near the start, and an arm
  whose hand is at its pose already stays about where it is. Calls and options are unchanged, but
  plans to pose goals may end at other solutions than 0.14.0's. `solve_ik` draws its seeds as
  before.
- **Breaking:** `time` takes a `PathTiming` per path (`hand_speeds` and `holding`) in place of a
  list of hand speeds per path: `&[]` still caps nothing.
- **Breaking:** `Held`, `AttachedObject` and `Pick` have a new field (`payload`, `inertial`,
  `payload`), and `JointLimits` and `RobotOptions` one each (`torque`): struct literals that name
  every field name it (`None`).
- The GPU runs faster on worlds without distance grids. On an M4 Pro, against `main` before
  this change: the
  MotionBenchMaker and MπNets problems (2,600, 4 optimized seeds) plan at 815 problems/s instead
  of 554 and batch-1 in 14.2 ms instead of 17.5 (median); 256 plans of 4 optimized seeds take
  20% less time; IK with the push away from obstacles 11-24% less (24% for a UR5e among clutter),
  and for two hands that share joints 15-17% less; `evaluate` of 100,000 configurations 11% less.
  IK without collision spheres is unchanged within 4%. On a Radeon 8060S (RADV): the 2,600
  problems at 1,880 problems/s instead of 1,458, 256 plans 14% less, IK with the push 3-20% less,
  two hands 5-8% less, clearance of 100,000 configurations 19% less; IK without collision spheres
  unchanged within 9%.
- A GPU device builds 14 pipelines for its robot instead of 28: `Device::gpu` for a Panda takes
  1.17 s instead of 1.54 on an M4 Pro and 0.31 s instead of 0.54 on a Radeon 8060S with the
  driver's shader cache empty. The pipelines for distance grids are built by the first upload of
  a world that holds one (0.93 s on the M4 Pro, 0.29 s on the Radeon) or by `Device::warmup`
  before it, for every robot on the device, and with the kernels of any robot shape built after.
- Robots of many links run several times faster on a GPU. Past 64 pairs of links checked for
  self-collision (two arms, a robot of many joints) the kernels kept each link's frame in arrays
  indexed at run time, which drivers keep in memory; each configuration's frames are now placed once
  per kinematics pass, in workgroup memory where they fit in half of it and in device memory
  otherwise. Against the build before, six rounds alternated, for two Pandas: plans of 16 problems
  in 128 ms on an M4 Pro where they took 773, and 58 ms on a Radeon 8060S where they took 181; IK
  with the push at 500 targets 45% and 23% less. For a robot of 48 joints: IK at 100 targets in 145
  ms where it took 650, and 142 ms where it took 385; `evaluate` of 4,096 configurations 69% and 65%
  less. One class takes more: `evaluate` of 8,192 configurations of two Pandas on the Radeon, 0.93
  ms where it took 0.82. Robots of at most 64 such pairs take the kernels they had.
- Collision gradients on a GPU cost less: a link's force and moment go to the joints as the
  kernels walk the robot from its leaves, in place of a force and a moment kept per link until
  the end. Against the build before, six rounds alternated: on a Radeon 8060S IK with the push at
  1,000 targets takes 17% less, among clutter 17% (16-19% with a distance grid in the world), a
  399-sphere robot's 10-24%, two Pandas' IK 11-30% and a 48-joint robot's 8-10%; on an M4 Pro
  IK with the push 8-11% less, among clutter 10%, a 399-sphere robot's 11-14%, two Pandas' IK and
  plans 1-10%. Three classes take more on the M4 Pro: IK among clutter with a distance grid in
  the world 2.5-2.8%, and a 48-joint robot's IK at 100 targets 2.9%. IK for a robot without
  collision spheres skips its collision passes (on the Radeon 7-26% less at 1 to 10 targets).
- IK of two hands that share joints takes less again on a GPU, their stacked system held four
  joints to a vector: against the build without it, six rounds alternated, 10-20% less on a
  Radeon 8060S and up to 5% less on an M4 Pro. One hand's least squares is ordinary WGSL in
  place of code generated per robot, at the same speed.

- **Breaking:** where `follow`'s clamped steps stop at a pose with a joint at its limit, it
  retries that pose from the configuration before, holding each joint a step would carry past its
  limit there and solving the other joints for what it leaves of the hand's motion. A redundant
  arm (the Panda) now carries on along paths that stopped there (`Unreachable`): on the turn
  example's knob, 805 of its 972 grips get through rather than 779, and a box `datagen` set down
  turned half way round because its wrist ran out of range is set down as asked. Every call that
  follows a tool path inherits it (`pick` and `place`'s moves in and away, `turn`, `pull`,
  handovers, two-handed carries, `datagen`). Every path the clamped steps complete is the same to
  the bit. A pose the clamped steps fail at with a step clamped is reached for again, whether the
  retry gets there or not, and a path that has taken the retry solves within the ranges from then
  on: on the Ryzen the turn example's cap takes 30 to 45% longer, its 64 knobs 12 to 13%
  ([benchmarks](docs/benchmarks.md#turning-things-about-a-line)).

### Fixed

- A plan to a joint goal treated every joint's values a whole turn apart as one pose, a joint
  that slides included: on a slide with more than 2π m of travel a plan could end 2π m from its
  goal where that was nearer the start (asked from -3.5 m to 3.5 m, a cart ended at -2.78 m).
  Only joints that turn have whole turns now.
- `evaluate` on a CPU device handed every batch to the device's threads, however small: a call of
  a few configurations waited on them and set them spinning. It now checks a batch of up to 16
  on the calling thread, to the same bits. On `Device::cpu`, a `servo` step (median) takes 2.9 to
  4.1 µs without collision spheres, 6.8 to 9.5 µs with them and 8.4 to 12.5 µs when slowing,
  where it took 25 to 35, 27 to 35 and 36 to 42 µs (M4 Pro and Ryzen); `evaluate` of 9
  configurations with spheres takes 6 to 8 µs rather than 19 to 32.
- A link whose self-collision buffer is negative, narrowing its spheres for the robot's own
  checks, could pass through a world obstacle unseen: the bounding sphere every check rules a
  link out by was narrowed with them, so `evaluate`, IK, searches and the GPU kernels skipped the
  link while `contacts` reported the collision. The bound now holds each sphere whole. Robots
  without a negative buffer are unchanged.
- A collision sphere of zero radius inside a box read as clear in path searches, shortcuts and
  spline checks (the SIMD checks) with no margin, where `evaluate` and the kernels read a
  collision.
- A robot with more joints than an adapter's workgroup memory holds (61 at WebGPU's baseline of
  16 KiB, 125 at 32 KiB) runs on a GPU, where its device was refused: the lanes of a
  configuration pass each other as many joints as fit, in more rounds. A robot that fits runs as
  it did.
- On the GPU, a distance grid built from occupancy of one kind (all free or all occupied) no
  longer reads past its lookup table before the grid is refused, and is refused after one
  readback, not three.
- Continuous joints' limits go to the GPU as large finite values, not infinities, which a shader
  compiler may assume away.
- `grasps` over a `floor` dropped every side grasp tilted up by any amount as one from below, so
  a cylinder a simulator had settled 0.1 mrad off upright lost half its side grasps. A grasp is
  from below where the tilt drops the hand behind its frame, as far back as its spheres reach,
  past the room its frame and open fingertips keep over the floor.
- `Robot::gripper` refused `closed` joints the collision model was fitted with locked; the
  calibration moves nothing, so it takes them, and a hold at another opening is refused where it
  relocks them, as before.
- A `Follower` whose pending replan collided before taking over, as where what it went around
  moved on, stopped and ended `Blocked`; it now plans again, the later `Replanned` replacing the
  one before, or where its own trajectory is clear again keeps to it (`Following`).
- `falls_into`, `Robot::hand_links` and `Obstacle::bounds` say what they do: a fall onto what is
  already in a container counts where the rim is at least as high as the object's middle (price
  falls by `sunk` to have it land deepest); hand links may be an MJCF's `body/joint` links; the
  box is along the axes of the frame the pose is in.
- How to warm up a place onto what another hand holds on a GPU, whose first call built three
  robots' kernels inside its planning time ([devices](docs/devices.md#make-once-warm-up-reuse)).
- `follow` checks the start of a path that reaches no pose past it, as a path's steps are checked:
  a path that does not move the hand, or stops before its first step, from a start that collides
  (with the world, the robot's own links, or what `holding` holds) stops at `fraction` 0 with
  `ToolPathStop::Collision` and the start's contacts, as `plan` fails with `StartCollides`. It
  used to report a path that does not move the hand covered, and one stopped before its first
  step `Unreachable`.

## [0.14.0] - 2026-11-28

### Added

- Python: a `Pose` takes and gives a rotation scalar first, `(w, x, y, z)`, as MuJoCo orders a
  quaternion: `bp.Pose(position, rotation, scalar_first=True)` and `pose.rotation_scalar_first`.
  The guide names `mul_pose`, `inverse` and `is_unit`.
- `World::bodies(path, &SdfOptions)` and `Body`: what a scene file moves as one piece, by name,
  each body with its frame in the file (`pose`) and its collision shapes in that frame (`shapes`),
  read as `World::load` reads geoms; `Body::at(pose)` places the shapes where a simulator has the
  body now. `World::load` reads what the file fixes in place, so together they hold every
  colliding shape of the file but the robot's, each once. In MJCF, a body is a named body in the
  world body whose subtree has no joint but a free joint of its own, or a jointless mocap body; a
  free body MuJoCo aligns with its inertial frame (`<compiler alignfree>`, `<freejoint align>`)
  is refused by name. In OpenUSD (feature `usd`), a body is a rigid body no joint names, with the
  colliders it owns. A body without colliding geoms has no shapes.
  In Python, `World.bodies` and `Body`. `scripts/validate_bodies.py` checks both calls against
  MuJoCo.
- `ServoStep::contacts`: what a `servo` step that slows or halts does so for, nearest first, as
  `Device::contacts` lists it, at the configuration of the braking path that comes nearest: the
  world's obstacles, and the robot's own links only where they halted it. Empty for every other
  step, which allocates nothing for it.
- Python binds live motion: `Follower(robot, world, trajectory, now, options)` with `tick(device,
  worlds, now, measured)`, `trajectory` and `began`, `FollowerOptions`, `Detour` (its `from` as
  `from_`), `Tick` and `FollowStatus`; `servo(device, worlds, world, state, target, options)` with
  `ServoOptions`, `ServoStep` (with `contacts`) and `ServoStatus` (with `Stalled`). A tick or a
  step lets go of the interpreter while it checks and replans, and ticks of one follower from
  several threads take turns.

### Changed

- **Breaking:** `World::load` leaves out named MJCF mocap bodies (`mocap="true"`): they move, and
  their shapes now come from `World::bodies`. An unnamed one stays in the world.
- **Breaking:** `servo` steps short of a target they cannot approach, which were
  `ServoStatus::Normal`, are `ServoStatus::Stalled`, a new status: steps whose joints free to move
  give the hand less than a hundredth of the motion asked, as toward a target out of reach, one a
  singularity keeps the hand from, or one only joints at the ends of their ranges could bring it
  to. A caller that took `Normal` as moving toward the target reads them apart now.

## [0.13.2] - 2026-11-28

### Added

- `Obstacle::bounds()`: the least box along the frame's axes that holds an obstacle, its corners
  named (`Bounds { lower_corner, upper_corner }`); a distance grid's grown by how far it reads solid
  past its faces. In Python, `Obstacle.bounds()` and `Bounds`.
- miru's `Kept::riding(id)` and `Riding`: what a look read of a thing that rides on what a hand
  holds (`Under::Held`), which its mask leaves out with what carries it, answered from the look
  alone. `There` where a window of readings, the measure a look takes a thing by, lies in the
  rider's place where the hold has it, on its near side or inside it, and on nothing else of the
  hold, within three of its camera's deviations; else `Gone` where a window lies where their
  rays left the place, past it by more or onto its carrier where the place is longer along the ray
  than twice that; else `Unseen`. A thing so much smaller than its shape that the camera reads
  less than a window of it reads `Gone`. None only for an id that rode on nothing
  when the look was taken. A look only reports: a caller acts on `Gone` with `Act::Lost`.

## [0.13.1] - 2026-11-28

### Added

- `Surface::moved(by)`: a surface moved rigidly by a pose, its points and where each was seen
  from placed by it and its normals turned, as a thing seen where it stood is where a hand has
  carried it. A pose that is not finite with a unit rotation is an input error.
- miru's `Kept::surface_held(device, id, held, q)`: the surface of what a hand holds, for
  `rests_on` and `falls_into` onto it (`Place::onto`), in the world's frame where `held` has the
  object with the robot at `q`. For a thing the look saw standing, its readings carried from the
  frame of the room its shape takes up, the one a pick holds it in, so a whole program is planned
  from one look; for one the look saw in that hand, the readings the mask gave the hold, slip and
  what rides on it included, moved with the hand, less those two holds reach and those of what it
  was near, as a support it was lifted off. A hand other than the one the look saw it in, and the
  id of what rides on it, are input errors. `observe` keeps, for each hold of the memory, which
  readings each view's mask gave it.

## [0.13.0] - 2026-11-28

### Added

- **Breaking:** a place sets its object on or into what another hand holds. `Place` gains `onto`,
  that hand's `Held` (a `Place` literal sets `onto: None`; `Place::new` does). The object may
  touch it where it arrives and where it lies, not on the transit, and every joint that moves a
  hand that holds it stays where the start has it, so it does not move: on a robot whose arms hang
  from one torso, the torso stays. Before, such a place on a device that held the support stopped
  where the hand lets go, the object against it, or at its move away where the object's own touch
  links named it.
- Python binds what qualifying a robot needs: `Robot.qualify()`, a `Qualification` with each
  link's `LinkQualification` (`spheres`, `overhang`, `uncovered`, `gap`, `thickness`) and each
  hand's `tips`; `World.load(path, options)`, an MJCF scene's static geometry without its robot,
  with `SdfOptions` for its meshes' distance grids; `Device.contacts(worlds, item_world, q,
  within)`, each configuration's `Contact`s, nearest first; and `Device.evaluate(worlds,
  item_world, q, weights)`, an `Evaluation` of each configuration's clearances, collision cost
  and gradient under `CollisionWeights`. Configurations go in as `(items, dof)`; a batch of any
  other shape is an `InputError`.
- MJCF: a named `<site>` on a robot body may be named in `RobotOptions::ee_links` as a hand's
  frame, as a tool center point; it becomes a link only where it is named.
- `RobotOptions::lock_joints` and `Robot::relock` take a joint that follows another (a mimic)
  with the one that leads it, at the value the leader gives it, as both fingers of a coupled
  gripper. `relock` refused such a name.
- **Breaking:** what is set on or into a held thing rides on it. `Held` gains `carries`, shapes
  placed in the object's frame that every call holding it checks as part of it, each fitted with
  spheres of its own; a `Held` literal sets `carries: vec![]`, and constructors and pick plans give
  none. A place onto what another hand holds (`Place::onto`) now gives that hold carrying the
  object (`TaskPlan::held`), where the plan sets it down in the support's frame, so plans after it
  carry the object along. A place of a hold that carries sets them down with it: the move away
  checks the hand against each where it then stands, and `TaskPlan::carried` gives them in the
  world's frame. A handover passes them on in the taker's hold, and a robot mask
  (`DepthImage::robot_mask`) leaves them out with the object. A place onto a hold that carries
  already keeps the new object clear of what rides there: those stand where the start has them,
  obstacles nothing may touch, and the plan's hold carries both. An object that carries others set
  on what another hand holds is an input error. In Python, `Held.carries` and `TaskPlan.carried`.
- **Breaking:** miru's `Under` gains `Held`, a hold as a place onto it gives it: `Act::LetGo` onto
  it makes the thing let go ride on what that hand holds, in no hand and among no objects, the
  hand holding the hold given, and each look's mask leaves it out. A let-go of the carrier sets its
  riders down standing on it under their ids, a loss loses them, a hold said otherwise in one
  `Memory::after` carries them again (its `carries` as the let-go's, less what was taken off), and
  a pick or a loss of a rider takes it off. A hold a restart brings back carries its riders under
  new ids. `Memory::riders` gives a hand's riders' ids. A hold that does not follow from the
  memory's, a rider at no pose, and a pick whose `carries` the memory cannot name, are input
  errors.

### Changed

- **Breaking:** MJCF `<contact><exclude>` pairs of robot bodies are links that never collide,
  added to the collision model's ignored pairs as an SRDF's are. Before, they were not read, and
  a start MuJoCo accepts could be refused as a self-collision. A robot whose MJCF has them
  ignores those pairs from now on, and its fitted model lists them (the Menagerie 2F-85 gains
  six, its Panda one).
- **Breaking:** locking a joint that follows another without the one that leads it, or at a value
  the leader does not give it, is an error that names the leader. Before, the name was accepted
  and ignored.
- Faster:
  - Timing a path takes 20% to 25% less time on the Ryzen, with the same trajectories to the
    bit: from rest 22%, the hand's straight moves 20%, from a moving start (`Trajectory::moving`)
    25%, and stops (`Trajectory::stop`) 22% ([runs](docs/benchmarks.md#timing-for-less-work)).
    `Trajectory::check` weighs its samples the same way.
  - `plan` from a moving start times each spline it fits once, where its later rounds timed the
    same splines again, with the same paths.

### Fixed

- `miru::look` makes one object of a thing two cameras see different faces of, with no surface
  in common, where the one camera's face lies on the shape the other's readings give: a bar seen
  whole by a camera across the table and only by its far side by one beside it, cut by that
  image's border, was two objects, the side a second one of no thickness on the bar's face. The
  face joins within the readings' noise and a pixel's footprint, so a thing thinner than that
  lying flat against it is taken for it without masks; a hollow thing's face (a bowl's, a
  tray's) is not joined, nor one a stereo camera reads with stray readings along its edge
  (`miru/docs/status.md`).

## [0.12.0] - 2026-11-27

### Added

- **Breaking:** one object held by two hands. `Held` gains `also`, the other hands that hold it
  too, each by its grasp (`Grip { hand, grasp }`); a `Held` literal sets `also: vec![]` for one
  hand's hold. The object may touch the links of every hand that holds it, and every call that
  holds it keeps each at its grasp: `solve_ik` places the other hands from one hand's target,
  `plan` takes one hand's goal pose and keeps the hands pinned along the path (a start or a
  configuration goal with a hand off its grasp is an input error), `join`'s blends and a
  `Follower`'s replans keep them too, and `follow` takes the other hands along a path of one of
  them. **Breaking:** `Pick` gains `also`, a second hand that picks the object up with the first
  (`HandGrasps { hand, grasps }`, one grasp per grasp of the pick's, entry by entry, each pair a
  candidate costing both holds' sum); a `Pick` literal sets `also: None`. The plan's `held` names
  the second hand, and `place` sets down what two hands hold: both move in and back off one after
  the other, and the transit, the lift and the lower keep them at their grasps. `handover`
  refuses what two hands hold. In Python, `Held(hand, object, grasp, also=[Grip(hand, grasp)])`
  and `Pick(..., also=HandGrasps(hand, grasps))`.
- **Breaking:** `Held` gains `touch_links`, other links of the robot that may touch what is held,
  by name, beside those of the hands that hold it; a `Held` literal sets `touch_links: vec![]`.
  A hand that has let go of what another still holds backs off with its links there
  (`robot.hand_links(hand)`, as `String`s), and a hand that works on a held object touches it
  the same way. A name that is no link of the robot is an input error. In Python,
  `Held(..., touch_links=[...])`.
- miru's `Memory` takes a hold by two hands (`Held::also`) as each hand's: `Memory::held` gives it
  for either, a pick into either is refused while they hold it, and a let-go or a loss empties
  both. To say a held thing is held otherwise, let it go where it is and pick it as it is held
  then, in one `Memory::after`.

- **Breaking:** a task's candidates carry their own data and a cost. A pick's, a turn's and a
  pull's grasps are `Hold`s: the hand's `pose` in the object's frame, the fingers' `locked` values
  and a `cost`. `Hold::locked` replaces `Pick::locked`, so one pick takes grasps at different
  openings, and `Hold::new(pose, opening, &gripper)` holds a grasp of a surface at its opening. A
  place's poses are `Release`s in `Place::releases`, which replaces `Place::poses`: the object's
  `pose`, how far it `drop`s once let go (the move away is checked through the fall,
  `TaskPlan::falling`, and `TaskPlan::placed` is where it lands) and a `cost`. A task's plans come
  least cost first (`TaskPlan::cost`); the candidates are still tried in their order, and all
  costs 0 give the plans as before. `Grasp::unseen_span()` as a hold's cost puts grasps closing on
  two seen patches first. A `Pose` converts into either (cost 0, the fingers as loaded, no drop),
  and `Pick::new`, `Turn::new`, `Pull::new` and `Place::new` take any of them, so a list of poses
  passes as before, but for one whose type was inferred from the call (a `.collect()` into it, or
  an empty `vec![]`): name it `Vec<Pose>`. A `Pick` literal sets `grasps:
  poses.into_iter().map(Hold::from).collect()` and gives each hold the `locked` map it set; a
  `Place` literal's `poses` become `releases`. In Python, `Hold(pose, locked=..., cost=...)`,
  `Hold.at_opening(pose, opening, gripper)` and `Release(pose, drop=..., cost=...)`;
  `Pick.grasps` gives `Hold`s, `Pick.locked` is gone, and `Place.poses` is `Place.releases`.
- Grasps of what cameras see, whatever its shape: `grasps_on(&device, &gripper, &[Surface],
  &SurfaceGraspOptions)`. A `Surface` holds the points cameras saw, their normals, which are the
  object's and where each was seen from: `Surface::from_depth(&device, &image, &object,
  robot_mask, radius)` reads a depth image, `Surface::from_points` a cloud seen from one place,
  and `Surface::join` adds a view. A grasp closes on two seen patches that face away from each
  other within the gripper's capacity, the line between them inside both friction cones, with the
  hand and its straight way in clear of every point. Each `Grasp` gives the hand's `pose`, its two
  `contacts` and its `opening`. `examples/surface_grasps.rs` shows it; Python binds neither
  surfaces nor `grasps_on` yet. `SurfaceGraspOptions`:
  - `turns` (8), `approach` (10 cm), `floor`, `overlap` (1 cm) and `contact` (5 mm): the directions
    each pair of patches is grasped from, the straight way in, a height the hand stays over, how
    much of the fingers stays on the patches, a patch's radius.
  - `shell` (by default `Some(f32::INFINITY)`, a wall as thick as the gripper grasps; `None` turns
    it off): a wall seen from one side only, as a bowl's rim from above, is closed on across it to
    where the cameras saw past it, and the grasp is `one_sided`. A cloud fused from several views
    and given one place is grasped with `None`.
  - `first_touch` (on by default): grasps whose fingers close onto their patches before meeting
    any other part of the object come first. It adds and removes no grasp.
  - `narrow` (off by default): for a gripper whose jaws slide (`Gripper::sliding`), fingers come
    in narrower than they open where a wall or a neighbor stands near, at one of
    `Gripper::openings`, and no nearer their patches than 2.5 mm each.
  - `clearance` (0 by default): how far the hand's spheres stay from what they do not close on.
  - `near`: a point to grip near, the grasps nearest it first.
  - `close_on`: more approach angles and shallower insertions whose fingers close on a point,
    after the ordinary grasps.
  - `SurfaceGraspOptions::order_for_turn` and `Grasp::moment(&screw, &gripper, &options)`: grips
    for a turn, ordered by the moment their fingertips can give about its line.
  - `Grasp::closes_on(&gripper, at, radius)`: whether a ball lies between the fingers as they
    close.
  - `Robot::hand_spheres(hand)` (`HandSphere`): the hand's spheres in its IK frame, what
    `grasps_on` keeps clear. In Python, `Robot.hand_spheres`.
- Where a held object rests on what cameras see: `rests_on(&device, &[RestProblem], &[Surface],
  &RestOptions)`. A problem names the object, how it is turned as it is set down (`rotation`) and
  a surface whose `object` points are the support; each `Rest` gives the object's `pose`, the
  `support` it touches and how far it can be `tipping`. The object comes straight down, not tipped
  or slid into place; a can laid on its side rolls into a cradle or down to a lip.
  `Release::from(&rest)` carries a rest to a place. `examples/surface_rests.rs` shows it, and
  `scripts/validate_rests.py` lets each rest go in MuJoCo. Also:
  - `RestOptions`: `spacing` (1 cm), `turns` (8), `friction` (0.5), `tipping` (5°), `clearance`
    (1 cm) and `touching` (2 mm), and two that find more, both on by default: `look_closer`, for a
    rest narrower than the spots, and `seen_from_above_holds`, for a top whose normals were read at
    a slant.
  - `RestProblem::near`: a point to look closer around, the rests and falls nearest it first
    (`Rest::cost`, `Fall::cost`).
  - `falls_into(&device, &[RestProblem], &[Surface], &RestOptions)`: where to let an object go for
    it to fall into a container and stay. Each `Fall` gives the `pose` to let go at, how far it
    drops to where it lands (`drop`), how deep under the rim (`sunk`) and a `cost`;
    `Release::from(&fall)` carries it to a place. A tray, a plate or a table has none.
  - `rest_failures(&device, &problems, &surfaces, &rests, &options)`: why a problem has no rest
    (`RestFailure`: `Blocked`, `Tips`, `Unheld`, `Unsupported`), and what is in its way
    (`Blocking`).
- A hand as a parallel-jaw gripper, built once: `Robot::gripper(hand, &GripperCalibration)`, from
  the loaded and closed pad gaps and the finger joints at the closed command
  (`GripperCalibration::new(loaded_gap, closed_gap, closed)`), the widest it grasps
  (`capacity`, the loaded gap by default) and the pads' `friction` (0.5), checked against the
  model's stroke and joint locks. `grasps_on`, `grasps` and miru's grip calls take it.
  `Gripper::locked_at` and `opening_of` turn a gap into finger joint values and back, `openings`
  lists the openings `narrow` tries, and `tip` is how far its spheres reach past the hand's frame.
  In Python, `Robot.gripper`, `GripperCalibration` and `Gripper`.
- Turning a thing about a line in one call: `turn(&device, &worlds, &[Turn], &TaskOptions)`, a
  knob, a cap, a lever or a valve's wheel, composed of IK, `follow` and `plan` as `pick` is.
  `Turn::new(world, start, object, grasps, angle)` turns the object by `angle` about its `screw`
  (none: about the hand's own z axis). The hand holds the object through the turn, and what it
  sweeps is checked against everything but `Turn::support`. With `Turn::stays`, for a world that
  holds the part and what it turns in as one obstacle, the obstacle stays where it is and only the
  fingers may touch it. A plan has its `turn` between `approach` and
  `depart`, and a candidate that makes no turn stops at `TaskStep::Turn` with how far it turned
  (`CandidateStop::turned`). `examples/turns.rs` turns a knob, a cap, a lever and a wheel. In
  Python, `Turn` and `turn`.
- `Screw { point, direction, pitch }`, a line and how far a thing carried about it moves along it
  per radian, with `Screw::about(point, direction)`: `carry(pose, angle)` carries a pose about it,
  and `path(pose, angle, precision)` gives a tool path's waypoints along the arc. In Python,
  `Screw`.
- A straight draw by a handle: `pull(&device, &worlds, &[Pull], &TaskOptions)`. The hand keeps its
  orientation and moves a signed `distance` along `direction`; a plan has its `pull` between
  `approach` and `depart`, and a candidate stopped partway says how far it drew
  (`CandidateStop::pulled`, at `TaskStep::Pull`). A distance grid that stays where it is may be
  what a pull or a turn grips. In Python, `Pull` and `pull`.
- A pick can grasp one obstacle and lift the body it belongs to: `Pick::body`, a `PickBody` with
  the body's shape and the obstacles that leave with it, and `Pick::lift_world` builds the world
  to execute the lift in, the hold attached. In Python, `PickBody` and `Pick.lift_world`.
- A task stops at as many plans as will do: `Pick::enough`, `Place::enough`, `Turn::enough` and
  `Pull::enough` (`None` by default: every candidate is tried). With a count, the candidates are
  tried in their order a few at a time until that many get through: the plans are those trying
  every one gives, without the IK and motions of the rest, so a pick given the hundreds of grasps
  `grasps_on` finds stops after the first few. In Python, `Pick(..., enough=1)` and the same for
  the others.
- A place can let go as wide as it has room to: `Place::open`, finger values in the order
  preferred (empty by default: the hand opens to where it was loaded). Each release lets go at the
  first opening with which the hand is clear there and on its way out, and the plan names it
  (`TaskPlan::opening`). `Gripper::openings` with `Gripper::locked_at` offers the openings `narrow`
  grasps come in at. In Python, `Place(..., open=[...])` and `TaskPlan.opening`.
- A `Follower` can hold an object: `FollowerOptions::holding`, the `Held` the trajectory was
  planned holding. Its checks, stops, replans and re-anchors carry it, and contacts name it
  (`"held by hand 0"`). Its robot and the devices its ticks are given are those that do not hold
  it, as for a problem's `holding`.
- What configurations touch while they hold objects:
  `device.contacts_holding(&worlds, &item_world, &q, within, &holding)`, a `Held` or `None` per
  item, the held object's contacts listed under its link.
- Depth images and fused maps:
  - `image.filtered(&DepthFilter)`: the depths without the readings between two surfaces, which a
    grid or a map would hold as points in mid-air.
  - `image.points(robot_mask)`: each pixel's reading as a point.
  - `mask.with_shapes(&device, &image, &shapes, margin)`: shapes the world holds as obstacles of
    their own, left out of grids and maps as the robot is.
  - `mask.with_band(&device, &image, margin, pixels)`: also the readings a camera gives just behind
    an outline the mask flags, within `pixels` pixels of it.
  - `sdf::on_shapes(&device, &shapes, &points, &reach)` (`OnShape`): which of a world's shapes
    each point lies on, within its reach.
  - `map.with_weighing(Weighing::Latest)`: each image decides what it sees, for a caller that
    looks once every few seconds. `Weighing::Evidence`, the default, weighs as before.
  - `map.free`, `clear` and `occupy`: a shape's voxels marked free, never observed or occupied.
    `map.part(&region, padding)` is the map inside one region, as a map of its own;
    `map.counts()` (`MapCounts`) and `map.occupied()` say what a map holds.
  - `OccupancyMap::from_shape`, `refined`, `take_readings` and `take_surfaces`: a map of a
    primitive, a map refined into smaller voxels from the same views, and the voxels of chosen
    readings or pixels in a part of their own.
  - `examples/perception.rs` times each depth call for a 640×480 image.
- `batchplan-miru`, an optional crate published with batchplan's version and in its release: what
  depth cameras show, as objects. Its library is `miru`, so a dependent writes
  `miru = { package = "batchplan-miru", version = "0.12" }`. `miru::look` says which pixels are
  one thing, the shape of each and what it stands on, with the same id from one look to the next;
  `miru::observe` is a look through the library in one call, with a `Memory` told what the robot
  did (`Memory::after`) that gives the world each step plans against (`Memory::world`); and
  `Kept::surface`, `Observed::grip_worlds`, `Kept::turn_grips` and `Kept::extractions` give what
  grasps, turns and lifts out of containers need, and `Kept::surface_about` every reading about
  a point, for a place into a thing the look gave in pieces. The memory's map reaches as far as the robot
  does, within `MemoryOptions::lower_corner` and `upper_corner`, which a robot whose base travels
  needs. batchplan does not depend on it. `miru/docs/status.md` says where it stands.
- A limit on how far collision spheres reach past the geometry, whatever the budget:
  `SphereOptions::max_overhang` (`Some(0.0)` keeps every sphere inside; `None`, the default, fits
  as before). `LinkQualification::gap`, new in `Robot::qualify`, is how far the farthest surface
  outside the spheres lies from them: how deep an obstacle reaches into the link unseen. Under a
  limit the geometry must be closed: a link with open edges or a shell facing inward is refused
  with their count, and a collision model given with the options is held to the limit too. In
  Python, `SphereOptions(max_overhang=0.002)`.
- `Robot::hand_reach(hand)` (`HandReach`): an outer bound on the poses a hand reaches;
  `HandReach::excludes(target, &options)` rules a pose out before any IK. In Python,
  `Robot.hand_reach` and `HandReach.excludes`.
- `Pose::is_unit()`: whether a pose is finite with a unit rotation, as every call that takes one
  accepts. In Python, `Pose.is_unit`.
- `Device::install(op)` runs `op` on the device's threads, so a crate built on the library keeps
  its parallel loops there, as miru does.
- Options a host can check where they are set: `IkOptions::check()`, `PlanOptions::check()`,
  `RrtOptions::check()`, `ShortcutOptions::check()`, `ToolPathOptions::check()`,
  `JoinOptions::check()` and `TaskOptions::check()` return the `Error::Input` their call returns
  for them. In Python, `options.check()` raises it.

### Changed

- **Breaking:** a literal that lists every field needs the new ones: `Pick` `body: None` and
  `enough: None`; `Place` `open: vec![]` and `enough: None`; `Held`
  `spheres: SphereOptions::default()`; `TaskOptions` `held_spheres: SphereOptions::default()`;
  `FollowerOptions` `holding: None`; `SphereOptions` `max_overhang: None`. Options literals that
  end in `..Default::default()` are unaffected.
- **Breaking:** `GraspOptions` is two structs, each field with the default it had:
  `ShapeGraspOptions` (`depth`, `turns`, `tip`, `floor`, `overlap`, `along`) for
  `grasps(&object, &gripper, &ShapeGraspOptions)`, which takes the gripper, and
  `SurfaceGraspOptions` for `grasps_on`. `opening` and `friction` are gone: they are the
  gripper's, so a shape's grasps close across at most `Gripper::capacity` and over a floor keep
  their open fingers `Gripper::opening` apart. `ShapeGraspOptions::tip` is `None` by default, the
  gripper's `tip`, where it was 0: a literal that sets `floor` and relied on a tip of 0 sets
  `tip: Some(0.0)`. In Python, `grasps(object, gripper, options=None)` takes a
  `ShapeGraspOptions`, and `GraspOptions` is gone.
- **Breaking:** what a robot holds (`Robot::attach`, `Held`) is covered within its `tolerance` (5 mm
  by default) whatever the budget, which caps the robot's own spheres only, and its spheres hold all
  of it. So more of a tight passage reads as a contact, and clearances and contacts measured to a
  held object differ. A box, a cylinder, a capsule or a ball is covered directly where its tiles
  reach the tolerance; any other shape is fitted, once per object and device. The caller sets the
  cover: `Held::spheres`, and `TaskOptions::held_spheres` for what a pick or a moving turn carries,
  which the pick's `TaskPlan::held` hands to the place; a smaller tolerance fits closer, with more
  spheres. In Python, `Held(..., spheres=SphereOptions(tolerance=0.002))`.
  `examples/held_spheres.rs` gives the counts
  ([runs](docs/benchmarks.md#spheres-for-what-a-hand-holds)).
- **Breaking:** a robot mask judges each reading by where its point lies:
  `image.robot_mask(&robot, &q, padding, &holding)` flags a reading whose point is inside a
  collision sphere grown by the padding, and `RobotMask::on_robot`, a flag per pixel, replaces
  `RobotMask::depth`. A camera the hand carries keeps every reading past the hand, where it lost
  its whole image, and a camera across the table keeps the surfaces just past the arm's outline;
  a sensor's stray readings there, farther than the padding behind the arm, are obstacles, which
  `with_band` takes out. `holding` names what the hands hold (`&[]` for nothing): its readings are
  left out and the space it fills is free, without attaching it.
- **Breaking:** options a call cannot use are input errors where the call ran before: IK
  tolerances that are zero, negative or not a number; collision weights that are not finite,
  margins that are not numbers, and infinite margins with a weight on them; a plan's acceleration
  and velocity weights that are not finite; an infinite `initial_step`; and seeds, control points
  or samples per span past what 32 bits count, alone or as a batch's problems times their seeds.
  `Device::evaluate` refuses such weights and margins too, `ik::failures` the options `solve_ik`
  refuses, and `servo` a `slow_within` or `halt_within` that is not a number. A robot's
  `SphereOptions` are checked whether its spheres are fitted or given
  (`RobotOptions::collision_model`): a budget of zero, or a tolerance or voxel size that is not
  positive, is an `Error::Input` from `Robot::load`, `from_urdf` and `assemble`, where a given
  model ignored them and a fit gave an `Error::Load`.
- **Breaking:** `Clearance` (what `MeshModel::clearance` returns) is `#[non_exhaustive]`, as the
  other results are: a pattern that names both its fields ends in `..`, and callers no longer
  build one.
- **Breaking:** `TaskStep` has `Turn` and then `Pull` between `Reach` and `Approach`, the order
  the steps are checked in. The steps that were there keep their order among themselves, and as
  numbers (`as isize`, and in Python) `Approach`, `Depart` and `Transit` are 4, 5 and 6 where they
  were 2, 3 and 4.
- Faster:
  - Fitting a robot's spheres takes 7% to 23% less time, with the same fitted models
    ([runs](docs/benchmarks.md#fitting-collision-spheres)).
  - Fusing a frame or building a grid with a robot mask costs by the robot's volume, not by its
    spheres times the grid's points.
  - A frame fused into a map on the CPU device costs by what its camera sees, not by the map's
    size, with the same map to the byte.
  - `datagen::handover` fits a carried object once for all its grasps and `datagen::reset_states`
    once per shape, and a device for a robot holding an object of many spheres is made in time
    linear in them.
  - Two groups of one call that hold the same object fit its spheres once, where both fitted it.

### Removed

- **Breaking:** `SphereGeometry` and `SphereOptions::geometry`, in Python too: spheres are fitted
  to the links' collision geometry, the default before. A `SphereOptions` literal that names
  `geometry` drops it. The loaders no longer read visual geometry, so a URDF whose visual meshes
  cannot be found (in a package that neither `RobotOptions::package_dirs` nor the directories
  above the file hold, or at a relative path in a URDF given as text) now loads.
- The `benchmark` example's `--save` and `--check` modes, `scripts/compare_planners.py` and
  `scripts/cpp_planners.cc`: the earlier comparison with other planners, which
  `scripts/run_suite.sh` replaced and the docs stopped running in 0.11.0.

### Fixed

- A planned path's spline keeps 2 mm between the robot's links away from its ends, ramped as its
  margin from the world is, where it kept none: a curve cutting a corner past what the other hand
  held passed into it between the samples it was checked at.
- `place` refuses worlds uploaded to another device with no tasks too, as `pick` does, rather
  than returning no outcomes.
- A plan with a `time_budget` of `Duration::MAX` has no deadline, where it panicked, and a search
  with `RrtOptions::max_iterations` of `usize::MAX` that searches again without its clearance
  finds what it finds, where its count wrapped and it found nothing.
- A call that held objects in several hundred ways at once, as a `place` after each of a pick's
  plans with more than one candidate for each, could overflow the stack of one of the device's
  threads and abort the process. `place`, `pick`, `handover` and problems with a `holding` now
  keep no more holds in hand than the device has threads.
- **Breaking:** a mesh of more than one closed shell is inside where its surface winds around a
  point, for distance grids (`SdfGrid::from_mesh`, and scene meshes `World::load` reads), sphere
  fitting and `Robot::qualify`: a table's top no longer reads free above the end of a leg that runs
  up into it, a shell facing the other way no longer reads hollow, and a fit no longer puts spheres
  outside the link around a shell facing inward. Shells that overlap are their union, and a shell
  apart from the others is solid whichever way it faces. Grids of a single shell are bit for bit
  what they were, and every robot in this repository is fitted as before; a robot with such a mesh
  is fitted differently, and clearances and contacts measured to it differ.

## [0.11.0] - 2026-11-14

### Added

- **Breaking:** `PlanOptions::start_tolerance` and `ToolPathOptions::start_tolerance` optionally
  clamp measured starts just past a joint limit before the normal collision and constraint checks.
  Both default to zero, preserving strict validation. Larger or nonfinite violations are input
  errors; continuous joints, goals and start velocities are unchanged. `pick`, `place` and
  `handover` use `TaskOptions::plan.start_tolerance` for their initial states. Results retain the
  corrected starts. Exact options literals need the new field; Python options expose it too.
- **Breaking:** picks and holds say where the fingers are: `Pick::locked` and `Held::locked` hold
  the robot's locked joints (as `Robot::relock` takes them) at those values for that task, or
  while the object is held, so a rim between walls can be picked with the fingers part open and
  a hold checked where they closed. One call takes tasks and holds at many openings, a relocked
  robot for each group; empty, the default, is as loaded, to the bit. A `Pick` or `Held` literal
  needs `locked: HashMap::new()`. In Python, `Pick(..., locked={...})`, `Held(..., locked={...})`.
- **Breaking:** `Occlusion::Band(distance)`, for `SdfGrid::from_depth` and `OccupancyMap::grid`:
  solid within `distance` behind an observed surface, as seen from the camera, and free past it,
  in the robot's shadow and along pixels without a reading. In a map, unobserved space within
  `distance` of an occupied voxel is solid, in any direction, and the robot's shadow is free. A
  band that is not finite or is negative is an input error. `Occlusion` is no longer `Eq` (the
  band is an `f32`); from depth images, the other rules build the same grids as before.
- One hand can pass what it holds to another: `handover(&device, &worlds, &[Handover], &TaskOptions)`,
  with `Handover::new(&robot, world, start, held, to)`. Candidates are each meeting with each of the
  taker's grasps; both hands' IK solves at the meeting with the object standing there, each hand's
  straight move holds the other arm still, and the way to the meeting holds the object in the
  giver's hand. Every candidate that gets through comes back quickest first, naming its `meeting`
  (`TaskPlan::meeting`) and the taker's `held`. `handover_poses` proposes meetings where both arms
  reach and `handover_grasps` the taker's grasps at the object's other end. In Python, the same
  names.
- **Breaking:** `grasps` can hold an object toward its ends: `GraspOptions::along`, a fraction of
  half the side the fingers close on (0, the middle, as before), for a pick whose object one hand
  passes to another. A `GraspOptions` literal needs the new field (`along: 0.0`); literals with
  `..GraspOptions::default()` are unaffected. In Python, `GraspOptions(along=0.75)`.
- **Breaking:** a tool path can hold joints still: `ToolPath::hold` lists joints that stay where
  `start` has them along the whole path, as `PlanProblem::hold` and `IkProblem::hold` do, for a
  hand whose arm shares joints (a torso) with one that holds what it reaches for. The hand follows
  with the joints left, and stops where they cannot keep it on the path. A `ToolPath` literal
  needs the new field (`hold: vec![]`). In Python, `ToolPath(..., hold=[0, 1])`.
- **Breaking:** the straight moves of `pick` and `place` can be capped near the grasp or release
  alone: `TaskOptions::tool_speed_near` (meters) holds `tool_speed` within that distance of where
  the hand grasps or lets go, which the move in ends at and the move away starts from, and the
  rest of each move runs as fast as the joints allow. The handovers of `datagen::handover` take
  it too. `None`, the default, caps both moves all along, as before, to the bit. A `TaskOptions`
  literal needs the new field (`tool_speed_near: None`). In Python,
  `TaskOptions(tool_speed_near=0.02)`.
- **Breaking:** a `Follower` can follow a motion that joins a way to a move in, replanning only
  the way: `FollowerOptions::detour` takes a `Detour { from, until, then }`. The follower keeps
  the path before `from` and after `until`. Where the rest of the motion collides within that
  window, it plans to `then`'s first state (the move in as planned apart), from no sooner than
  `from`, then takes up `then` from rest there and reports `FollowStatus::Resumed { at,
  trajectory }`; along `then` it keeps the path. `None`, the default, changes nothing. A
  `FollowerOptions` literal needs the new field (`detour: None`).

- `CollisionModel::to_json` and `CollisionModel::from_json` give and take the JSON text `save`
  and `load` write and read, for a model sent where no file goes. In Python, `model.to_json()`
  and `CollisionModel.from_json(text)`.

- **Breaking:** a `Pick` or `Place` can leave its transit out and run each step in a world of its
  own. With `transit: false` a task solves its grasps or releases and its two straight moves
  alone, without checking its start, and keeps every candidate that passes them, so a program of
  tasks solves all its moves in two calls and the ways between them in one `plan`
  (`TaskPlan::begin` and `end` are where a way ends and the next begins), then joins them.
  `transit_world` and `depart_world` name the worlds of the start and the planned path and of the
  move away where they are not the task's `world`: the same obstacles, shaped or touched
  otherwise, as a transit that touches nothing the grasp may. `TaskPlan::transit` is an `Option`,
  `None` for a task without one, and `TaskPlan::motions` gives a plan's motions in order. Code
  reading `plan.transit` unwraps it or reads `plan.motions()`, and a struct literal that writes
  out every field of `Pick` or `Place` needs the three new ones. In Python, `Pick` and `Place`
  take `transit`, `transit_world` and `depart_world`, and `TaskPlan` has `motions` and `begin`.
- **Breaking:** `join` checks a sequence's blends with what a hand holds: `Sequence::holding`, a
  pick's `Held`, as `PlanProblem::holding`, so a carry joins into the move in of its place on the
  device without the object. A `Sequence` literal needs the new field (`holding: None`).
- A world can let what a hand comes to hold touch an obstacle: `Touch::held(obstacle, hand)`, for
  one hand in an upload, on the device that holds nothing. `solve_ik`, `follow` and `plan`
  problems with `holding` then rest their objects on what they are set down on in one call
  against one upload, as a device holding the object does with the world uploaded to it;
  problems that hold nothing are checked as without it. In Python, `Touch.held`.
- `time(&device, &paths, speed_scale, &hand_speeds)` times many planned paths in one call on the
  device's threads, each as `Trajectory::try_new` times one, or under its own list of hand speed
  caps (`&[]` caps none), and gives each path's trajectory or error in order. In Python,
  `time(device, paths, speed_scale=1.0, hand_speeds=None)`.
- **Breaking:** a hand speed cap can hold on part of a path: `HandSpeed::near`
  (`Near { point, radius }`) caps the hand only while its frame is within `radius` of `point`,
  so a way joined into the move to a grasp comes as fast as the joints allow and arrives slowly,
  and `Trajectory::with_hand_speed` takes several caps, each holding where it is. A `HandSpeed`
  literal needs `near: None`, and `with_hand_speed` takes a slice (`&[speed]`). A 15 cm way
  joined into a 6 cm move capped at 5 cm/s takes 2.21 s where the two take 2.26 s one after the
  other and the joined path 4.41 s capped throughout (a Panda, `tests/join.rs`). In Python,
  `HandSpeed(hand, linear, angular, near=Near(point, radius))`, and `with_hand_speed` takes one
  cap or a list.

- Publish the Python bindings as `batches` on PyPI (`import batchplan`). Version tags publish
  the Rust crate and Python wheels and source together, using trusted publishing.

- **Breaking:** `plan` takes the hands' poses as a goal: `PlanProblem::goal` is a `Goal`, a
  configuration (`Goal::Joints`) or a pose or `None` per hand (`Goal::Poses`), and
  `PlanProblem::new` takes either, a `Pose` for a one-handed robot. `plan` solves IK for every
  pose goal of the call in one batch, seeded from each start and keeping its held joints, what it
  holds and its constraints, and plans to the collision-free solution nearest the start up to
  whole turns. Poses no seed reaches collision-free are solved again with four times the seeds, up
  to sixteen times, while a `time_budget` lasts; those still unreached fail as
  `PlanFailure::GoalUnreachable`, or `GoalCollides` where IK reaches them only in collision.
  `PlanOptions::goal_ik` sets that IK. `PlanProblem::new` takes a configuration as a `Vec<f32>`,
  `&[f32]`, `&Vec<f32>`, `[f32; N]` or `&[f32; N]`; convert any other form with `to_vec()`. Code
  reading a goal as a slice reads `goal.joints()`, a struct literal wraps a configuration in
  `Goal::Joints`, and code that writes out every field of `PlanOptions` needs the new one. The benchmark's ik+plan mode plans to the
  goal pose this way. In Python, `PlanProblem` takes a `Pose`, or a `Pose` or `None` per hand, as
  its goal, beside `PlanOptions.goal_ik` and `PlanFailure.GoalUnreachable`.
- Python bindings, in `python/`: the `batchplan` package, built with maturin
  ([Python](docs/python.md)). Robots, assembled ones among them, obstacles and worlds, devices, IK
  (`solve_ik`, `ik_failures`), planning with hand constraints (`plan`), timing (`Trajectory`),
  tool paths (`follow`), whole tasks (`pick`, `place`, `grasps`, `place_poses`) and held objects,
  with NumPy arrays in and out, `batchplan::Error`'s kinds as exception classes, and the
  interpreter released while each call works. Values are frozen and changed with
  `replace(**changes)`, as Rust's struct update syntax does. Install it from the repository with
  `pip install "git+https://github.com/natsuku-lab/batchplan#subdirectory=python"`, which needs a
  Rust toolchain.
- **Breaking:** `PlanProblem::holding`, `IkProblem::holding` and `ToolPath::holding`: an object a
  hand holds (a `Held`, as `TaskPlan::held` gives it), per problem. One `plan`, `solve_ik` or
  `follow` call takes problems holding nothing, different objects, or one object by different
  grasps, and gives each what a device holding its object alone gives: it groups them by what
  they hold and runs a batch per group, in parallel, on the device's GPU or threads. Holding per
  problem took a device and a call per hold. Pass the device without the object; one already
  holding a `Held` in that hand is an `Error::Input`. Code that writes out every field of
  `IkProblem`, `PlanProblem` or `ToolPath` needs the new one (`holding: None`).
- `SphereOptions` implements `PartialEq`.
- **Breaking:** `GraspOptions::overlap`, 1 cm by default: the least the fingers reach into the
  object in a grasp from above over a `floor`. An object flatter than `tip` and the floor's
  clearance is now held from above with the fingertips at the floor and the frame over its top,
  as long as its top is at least `overlap` over the floor. `grasps` left out every grasp from
  above of such an object: an 8.8 x 4.8 x 1.85 cm package got only grasps from the sides, which
  put the hand into the table. Every grasp from above over a floor now keeps at least `overlap`
  of the fingers in the object, where it kept the frame inside it, so with `tip` under 1 cm (the
  default 0 among them) some it returned are left out. Code that writes out every field of
  `GraspOptions` needs the new one.
- **Breaking:** `FollowerOptions::replan`, on by default. Off, a `Follower` keeps its
  trajectory's path, as a motion along a tool path must: where the rest of the motion collides,
  it stops on the path, and where the robot is measured past `tolerance`, it holds it there,
  `Blocked`. In either case it used to plan a free-space motion to the goal, off the path. Code
  that writes out every field of `FollowerOptions` needs the new one.

### Changed

- Faster sphere fitting, with the same fitted collision models. Dense surface checks test four
  spheres at once: on one thread, fitting the stand with a 512-sphere budget takes 19% less time
  on an M4 Pro and 30% less on a Ryzen AI Max+ 395; the Panda with a 1,200-sphere budget takes
  4% and 11% less, respectively.
  These isolate fitting from self-collision analysis. The
  [benchmark guide](https://github.com/natsuku-lab/batchplan/blob/v0.11.0/docs/benchmarks.md#fitting-collision-spheres) gives the runs and
  `examples/fitting.rs` reproduces the fixtures.
- Faster CPU collision checks, contact queries, IK, planning, tasks, depth-grid construction and
  occupancy updates, with results the same to the bit. In six alternating runs, the best CPU
  times for 1,000 IK targets among clutter fell 9% on a Ryzen AI Max+ 395 and 4% on an M4 Pro;
  256 plans with four optimized seeds took 22% and 6% less time, respectively. The
  [benchmark guide](https://github.com/natsuku-lab/batchplan/blob/v0.11.0/docs/benchmarks.md#how-the-speed-came) gives the times, lower quartiles and
  build configurations. This workspace builds batchplan as one
  codegen unit (`[profile.release.package.batchplan] codegen-units = 1`), so a change measured here
  no longer moves with how rustc splits the crate; a crate that depends on batchplan can do the same.
- Published crates exclude development agent instructions and skills; the library-user
  `AGENTS.md` guide remains included.
- A world with a distance grid uploads without checking the grid's every value again: a grid is
  checked when it is made, and nothing changes one after. `pick` and `place` upload their worlds
  by the dozen, so a grid in the world cost each call that many passes over its values. The
  searches' and tool paths' collision checks and the CPU device's `clearance` also look a grid
  up without its gradient, which they never read.
- IK on the CPU device, and trajectory optimization's repairs on either, skip the self-collision
  sphere pairs that cannot add to the cost: a sphere past the margin from another link's
  bounding sphere is not checked against that link's spheres. Results are the same to the bit.
  A robot fitted with many spheres gains most: a `place` of four holds on a Panda of 512 spheres
  takes 11 ms on an M4 Pro where it took 18 ([Benchmarks](https://github.com/natsuku-lab/batchplan/blob/v0.11.0/docs/benchmarks.md#how-the-speed-came)).
- **Breaking:** IK screens its seeds. Every seed takes `IkOptions::screening` steps (8 by
  default), then only `IkOptions::kept` of each problem's (4) take the rest of `iterations`: those
  not yet at their targets, the nearest first, then seeds that have arrived. Where the steps push
  away from collisions (`collision_step` above 0, for a robot with collision spheres),
  collision-free seeds go before the others; elsewhere whether a seed collides after the
  screening says little about where it ends, and they go by their errors alone. The seeds left behind are returned as the screening left
  them. Code that writes out every field of `IkOptions` needs the two new ones, and
  `screening: 0` is the IK of before, as are problems of more than 32,768 seeds. On a GPU the
  screening, the choice and the remaining steps are one round trip, a small call is one
  submission, and its buffers are kept for the next. On an M4 Pro, 1,000 targets for a Panda
  with collision spheres take 36–39 ms where they took 68–82, and its CPU threads 95 ms where
  212, with 945 solved where 944; one target and ten take no longer than before, with the push
  or without. In RoboKit's IK benchmark on an RTX 4090 (a Panda without spheres), 1,000 targets
  take 3.1–3.3 ms where they took 3.6–3.7 and 2,000 take 6.1–6.3 ms where 7.2; 10 took
  0.77–0.80 ms where 0.71 before the changes for small calls, which are not measured there
  ([Historical benchmark][historical-robokit]). The 2,600 pose-goal problems solve as
  before (98.3%). In Python, `IkOptions.screening` and `IkOptions.kept`.
- Batched IK spends less time around the solve: a problem's seeds share its targets instead
  of each carrying a copy, large batches are seeded on the device's threads, buffers go to the
  GPU without an extra copy, and a robot without collision spheres skips the collision push,
  which is zero for it. The same results, bit for bit. In RoboKit's IK benchmark on an RTX 4090
  (a Panda, collision off, 64 seeds of 30 steps), 1,000 targets take 4.5 ms where they took
  10.8, 2,000 take 9.1 ms where 23.2, and one takes 0.9 ms where 1.26
  ([Historical benchmark][historical-robokit]).
- **Breaking:** `IkOptions::collision_step` must be finite: an infinite or NaN one is an input
  error. NaN and negative infinity used to mean no push, and positive infinity solved nothing
  (the CPU left every seed where it started).
- **Breaking:** `Device::gpu` no longer chooses DX12's software renderer (WARP, "Microsoft Basic
  Render Driver"), which every Windows machine has: it fails as it does where there is no
  adapter, naming the renderer it left out, so `Device::gpu(..).or_else(|_| Device::cpu(..))`
  falls to the CPU device. On a four-core machine that renderer had not finished one pick after
  82 minutes, where the CPU device takes 16 ms. `Device::gpu_named` still takes it by name.
- A distance grid costs a link nothing while the link keeps away from the grid's box: the
  collision checks rule the grid out by its box and the least value on the box's faces, as they
  rule other obstacles out by their distance, where every sphere used to be looked up in every
  grid. Among cluttered tabletops, IK for 1,000 targets with a grid 2 m from the arm in every
  world takes 28.8 ms on an M4 Pro's GPU where it took 35.7, and 67 ms on its CPU where 107;
  with the grid beside the table, 31.7 ms where 35.7, and 72 ms where 108
  (`examples/latency.rs`). `world_clearance` for a link past the margin from a grid is a bound
  from below, as it is for other obstacles. Uploads without a grid run the code they ran: the
  rule is in kernels, and in copies of the CPU's checks, that only worlds uploaded with a grid
  run ([Benchmarks](https://github.com/natsuku-lab/batchplan/blob/v0.11.0/docs/benchmarks.md#how-the-speed-came)).
- A GPU device is made sooner: its kernels' pipelines compile each on a thread of its own. With
  the driver's shader cache empty, `Device::gpu` takes 1.4 s on an M4 Pro where it took 2.6,
  though it now builds the kernels of uploads with grids as well, `Device::warmup` 0.7 s where
  2.0, and `Device::with_robot` for a robot holding an object 1.7 s where 3.0. The second set
  costs memory: a GPU device keeps 66 to 88 MB after it is made where it kept 35 to 37, and
  about 20 MB for each held shape where 9.
- GPU kernels leave naga fewer loops to count, and trajectory optimization on a GPU leaves out
  paths that are done. naga counts the rounds of every shader loop to rule out endless ones,
  which cost IK's short loops more than their work. One hand's damped least squares is now
  written out term by term for each robot, as its kinematics are, and the kernels' loops of a
  known count (over the joints, the hands, the line search's steps) are written out when the
  kernels are built. A path whose optimization is over, a steepest-descent search having found
  nothing better, takes no part in later rounds, as the CPU's already stopped. Of the lanes a
  small batch gives each configuration, one works out the IK step and the others take the
  configuration from it, and a robot's own link of 24 spheres or more takes them two to a round.
  On an M4 Pro, one target's default IK takes 0.34 ms where it took 1.14 for a Panda without
  collision spheres, and 0.92 ms where 2.03 with them; 1,000 targets take 1.7 and 22.1 ms where
  3.8 and 30.0; 256 plans with 4 optimized seeds take 83 ms where 94, and 16 take 15.9 ms where
  23.7 (`examples/latency.rs`). On a Radeon 8060S, before the last two of these changes, one
  target took 0.18 ms where 1.12, and 1.10 ms where 2.70. In RoboKit's IK benchmark on an RTX
  4090 one target takes 0.33–0.42 ms and ten 0.35–0.43, where RoboKit takes 0.57–0.59 and
  0.55–0.56 ([Historical benchmark][historical-robokit]). The crate has no `unsafe`: the
  kernels are built with every check naga makes, the loop counters among them, which on an M4
  Pro make optimized plans 4–7% slower and IK for hands that share joints 13–20%. Three kinds of
  call are slower than before: IK with the push for a robot of several hundred spheres (4–5%),
  plans to goals past an obstacle (5%) and `evaluate` (1.5–4%)
  ([Benchmarks](https://github.com/natsuku-lab/batchplan/blob/v0.11.0/docs/benchmarks.md#how-the-speed-came)). A GPU's results move in their last
  places, IK's and trajectory optimization's alike: a seed in thousands arrives or does not.
- Trajectories are sooner: time-optimal timing uses the full velocity and acceleration limits,
  and where its smoothed time map overshoots a limit, slows the profile there instead of
  stretching the whole motion for it. Planned Panda motions take 6.6% less time on average, the
  hand's straight moves 3.0%, replans from a moving start 5.7%, and the 2,600 benchmark
  problems' motions 5.0%, within the same limits (`Trajectory::check`); more joins are worth
  blending. Timing costs less than it did (a Ryzen thread): a path from rest 9% less, and one
  from a moving start 59% less (475 µs where 1,172), timed once with its start at the full
  limits, its candidate time maps turned down at a quarter of the checking density, and each
  map measured over the joints in contiguous rows. A moving start's timing and a stop's are
  also held to their limits either side of where they cross the path's knots, between the
  samples checked, where jerk could pass its limit by up to 12%, and in a stop acceleration
  by up to 20% and jerk by 19%: of 960 stops asked early in planned Panda motions 52 are
  refused where 40 were. Replans from a moving start take 11% less time one at a time on a
  Panda and 70% less on an SO-101; a batch of 96 Panda replans takes 65 ms where it took 61
  (within the runs' spread), since a moving start no timing fits costs more to turn down
  (2.0 ms where 1.6). A spline that cannot follow the start motion is then tried again,
  stopping at every waypoint, with less of that timing, which takes a further quarter off a
  Panda's replans one at a time and a sixth off the SO-101's (an M4 Pro)
  ([Benchmarks](docs/benchmarks.md#timing-up-to-the-limits)).
- **Breaking:** `IkOptions::default()` is 64 seeds of 30 steps of at most 1 rad, where it was 32
  seeds of 60 steps of at most 0.3 rad: at 0.3 rad, about half the seeds ran out of steps before
  converging. The same problems solve. Results carry 64 seeds per problem, and `TaskOptions`,
  `DemoOptions`, `PickPlaceOptions` and `PlanOptions::goal_ik` inherit the new IK; pass the old
  values to keep the old results.
- **Breaking:** An IK step that would move no joint by more than 1e-6 rad is not taken, on the
  CPU and the GPU alike: a seed that has come to rest stays exactly there, and CPU threads skip
  its remaining steps, which makes their IK about a fifth faster. Seeds can differ from before
  by a few microradians. Together with the new defaults, the 2,600 benchmark problems plan to
  pose goals 1.8 times as fast in batches on a Radeon 8060S (6,225 against 3,489 per second, and
  in 5 ms instead of 9 for one) and 1.18 times as fast on 32 CPU threads (3,344 against 2,836);
  IK for 512 tabletop targets takes 71 ms instead of 84 on those threads.
- `solve_ik` on a GPU checks the solved configurations' clearances in the same submission, from
  the configurations already on the GPU, and reads everything back at once: one wait per 65,536
  seeds instead of three, about 0.4 ms less per call.
- **Breaking:** `Robot::load`, `Robot::from_urdf` and `Robot::assemble` refuse a collision
  model whose spheres have a non-finite center or radius or a negative one, or whose
  self-collision buffer for a link is not finite or would shrink one of its spheres below nothing,
  naming the link and the value (`Error::Load`; `Error::Input` from `from_urdf`). Spheres fitted to
  geometry that is not finite, or so large it overflows, are refused alike. Such models loaded
  before, and a sphere smaller than nothing checked as farther from what it touched than it was.
- **Breaking:** `Held` is `batchplan::Held`, no longer also `batchplan::task::Held`.
- A device keeps the spheres it fits to held objects, the latest 64, and shares them with the
  devices `with_robot` makes from it. `pick`, `place` and every call holding a cylinder or a
  capsule fitted it again, which takes milliseconds; a box or a ball is covered in microseconds.
- **Breaking:** `FollowStatus::Stopping { contacts }` and `FollowStatus::Collides { at, contacts }`
  name what is in the way, as `Device::contacts` lists it: what the rest of the motion collided
  with where it was first found to, numbered as in the worlds of the tick the stop began at and
  repeated on every tick of the stop while it is clear, and what the robot collides with at
  `at`. A graze a GPU device's check finds just outside what its CPU threads list names the
  nearest within 0.1 mm. They said only that something collided. `Stopping` was a unit variant.
- **Breaking:** `grasps` keeps the open fingers above `GraspOptions::floor` too, `opening` apart
  and reaching `tip` past the frame, where it kept only the frame and the point between the
  fingertips. A grasp tilted about a bar over a support, as a drawer's handle, swung one open
  finger into it: of a bar whose top is 3.7 cm over a plate, every one of the 12 grasps tilted
  from above at 16 turns put a Panda's finger into the plate. They are now held as far out as
  keeps the finger over the floor, and left out where that holds less than `overlap`: the 4 left
  all pick it. Grasps from the side that close upright on an object standing on the table, their
  lower finger below the table's top, are left out too, so an object only those fit, such as a
  box too wide across its top to grasp from above, gets an `Error::Input` where it got them. An
  infinite `opening` is an `Error::Input`.

### Fixed

- A map no longer frees what another surface hides because the arm once hid it too: a voxel no
  image has observed is the robot's shadow only while nothing else has hidden it, whichever image
  came first. Under `Occlusion::OccupiedExceptRobotShadow` such a voxel is solid, where it read
  free.
- An obstacle whose rotation is a little off a unit quaternion (up to a thousandth is accepted)
  is turned, not stretched. Its frame was built from the quaternion as given, which scaled it
  by up to 0.4%: a 1.2 m box reached 2 mm past its ends, and a search, which first rules
  obstacles out by bounding spheres of their stated size, could pass a configuration that
  `evaluate` found 2 mm inside one. Frames are now built from the rotation made unit, on both
  devices and in `Obstacle::distance`; a rotation that is unit to rounding is used as it is, so
  results for those do not move. The same holds for a held object's shapes (`Robot::attach`
  and a problem's `holding`), whose spheres sat up to 0.2% nearer or farther along the object,
  for the obstacles `MeshModel::clearance` checks, and for a depth image's camera, whose
  readings were placed 0.2% nearer or farther (5 mm at 3 m) in `SdfGrid::from_depth`,
  `OccupancyMap::integrate` and `DepthImage::robot_mask`. A hold's grasp places its object by
  the grasp made unit, and `Robot::assemble` a part by its base made unit. A camera's pose and
  a part's base are now checked as other poses are: one that is not finite, or whose rotation
  is more than a thousandth off unit, is an `Error::Input`, where it built a wrong grid or
  robot without a word.

- GPU devices on Windows using the FXC DX12 shader compiler can build the hand-frame kernels.

- A plan from a moving start is optimized (`PlanOptions::seeds`) unless its path is within 2% of
  the straight line from the start: the line was measured from the path's first control point,
  which lies behind a moving start, so paths that bent by half as much again were left
  unoptimized.
- `Trajectory::stop` stops a motion from more of the states it passes through, and sooner. It
  refused where a joint ran within 0.6% of its velocity limit, since a stop's velocity was held
  to the margin under the limit even where it starts, and often while a motion still gathered
  speed, since braking at once breaks the jerk limit there, or stopped only by creeping to the
  path's end. It now also tries carrying on for one span with the motion's jerk, half of it or
  none before braking, and keeps the stop that ends soonest along the path. Trajectories timed
  up to the limits pass through such states more often. Through the first fifth of 48 planned
  Panda motions, 52 of 960 stops are refused where 153 were and one takes longer than going on
  where 66 did; of 19 states at a velocity limit, 9 stop where none did. A quarter of the way
  along 438 motions, stops last 0.633 s where they lasted 0.646, and take 0.62 ms to find where
  they took 0.73 (`examples/timing.rs`, which now times them, on an M4 Pro). A `Follower` that
  must stop where none is found keeps to its trajectory, which comes to rest at the path's end.
- Optimized seeds (`PlanOptions::seeds`) are validated as searched splines are checked: at samples no
  farther apart than `shortcut.resolution`, keeping the margin from the world searched splines keep
  away from their ends (2 mm, or `shortcut.clearance` if less). Validation kept no margin and
  sampled each span `validate_substeps` times however far it moved, so optimization, which pulls
  paths taut against obstacles, returned valid paths that collided between samples, as on picks
  under a table. Their lengths, which `best` compares, are measured at those samples too.
- `plan` refuses a start or a joint goal that is not finite. A continuous joint's range has no
  limits, so a start at infinity there passed the limit check and planned a path of infinite
  control points marked valid.
- `Trajectory::at` and `Trajectory::sample` keep each position between the control points it
  blends, so a path that runs along a joint limit never samples past it. Rounding left samples a
  unit or two in the last place past (up to 4.8e-7 rad), which limit checks with no tolerance
  refuse.
- `pick` builds each holding device where it moves with it again, so building one overlaps the
  other grasps' moves. 0.10.0 built them all first, which cost picks on a GPU device about 1.5%:
  64 picks of the tasks example (`cargo run --release --example tasks -- 64`) took 185.5 ms on
  an M4 Pro and take 183.2 ms now, against 181.5 ms in 0.9.0 (medians of seven alternated runs).
  The rest of that gap is in grasping and moving in, whose code did not change.
- `grasps` refuses an object whose size is negative or not finite, or whose rotation is not a
  unit quaternion, naming it, as uploading a world does.

## [0.10.0] - 2026-11-07

### Changed

- **Breaking:** `Robot::attach` refuses a shape whose size is negative or not finite, or whose
  rotation is not a unit quaternion to within 1e-3, as uploading a world does, naming the shape.
  0.9.0 attached such shapes with spheres that did not cover them. Normalize a rotation read
  with few digits, such as (0, 0, 0.71, 0.71), before attaching it.
- The model's `source` also gives the largest of each link's reach over its own tolerance.
- `Robot::attach` fits a single shape in its own frame and places its spheres by the shape's
  pose, so where it sits on its link no longer changes them, and `pick`, `place` and attaching
  `Held::attachment` give a held object the same spheres.
- `pick` and `place` fit each held object once and place its spheres by each grasp, where they
  attached it at each grasp and fitted it again: picks of cylinders and capsules spend less of
  their time attaching.

### Fixed

- `place` refuses a held object whose size is not finite, as an input error naming its task.
- A pick's contacts where it lifts the object name obstacles as the task's world numbers them:
  every obstacle after the picked one came back one index too low.
- Where the budget reaches every tolerance but cannot hold each link within its own, what it has
  left holds the spheres tighter. It used to go unspent, with spheres reaching up to twice their
  link's tolerance. A stand of two boxes held to 2 cm (`tests/robot.rs`) reached 36.6 mm with 379
  of 512 spheres, and now 24.1 mm with 502; the Panda at 1,200 spheres reached 9.5 mm against
  5 mm, and now 5.8 mm. The search for the least growth makes such fits two to three times as
  long: the Panda's at 1,200 spheres takes 0.20 s, where it took 0.10 s, and the stand's at 512
  0.13 s, where it took 0.05 s.
- Covers are refined until they reach every surface sample, where they stopped after 8 rounds,
  so large boxes keep to their tolerance where the budget allows: the stand reached 25.7 mm at
  1,024 spheres, and now 20.0 mm.

## [0.9.0] - 2026-11-06

### Changed

- Fitted spheres reach less far past thin parts. Each link's spheres reach at most twice its
  tolerance, scaled by what the budget allows, and less as the budget grows. Where the budget
  affords it, each closed link is held within its own tolerance. Parts thinner than 0.1 mm and
  vertices whose averaged normal leads out of the geometry may reach a little farther: at 2,048
  spheres the Panda's base reaches 5.18 mm against 5 mm. The model's `source` names the scale.
  Fitted models change, and saved models load as before.
- Spheres held that tight leave slivers of surface about a millimeter deep outside them:
  `LinkQualification::uncovered` reaches about 2% of a link, where it was a fraction of a
  percent.
- `Robot::qualify` measures on samples the fit did not draw.

## [0.8.0] - 2026-11-06

### Added

- `Robot::relock` holds joints locked at load at new values, and `Device::with_robot` takes the
  relocked robot without compiling kernels or uploading worlds again.
- `FollowerOptions::lead`: time after the planning budget for a replan to reach the robot.

### Changed

- **Breaking:** `FollowStatus::Replanned` carries the new trajectory: `Replanned { at, trajectory }`.
- **Breaking:** `FollowerOptions` gains `lead`, and `CollisionModel` gains `locked_joints`, the
  joints locked while fitting. A model fitted with locked joints must be loaded with them locked
  at the same values, and `relock` refuses to move them. Models saved before 0.8.0 load as before.

### Fixed

- `Device::evaluate` refuses configurations that are not finite, and `Robot::load` lock values
  that are not finite.
- GPU picks at small batches are as fast as in 0.6.1 again: IK that does not push away from
  obstacles no longer splits each configuration's work across GPU invocations, and robots with
  many spheres keep the split past 4,096 configurations.

Earlier releases have no notes beyond their commits.

[Unreleased]: https://github.com/natsuku-lab/batchplan/compare/v0.21.1...HEAD
[0.21.1]: https://github.com/natsuku-lab/batchplan/compare/v0.21.0...v0.21.1
[0.21.0]: https://github.com/natsuku-lab/batchplan/compare/v0.20.3...v0.21.0
[0.20.3]: https://github.com/natsuku-lab/batchplan/compare/v0.20.2...v0.20.3
[0.20.2]: https://github.com/natsuku-lab/batchplan/compare/v0.20.1...v0.20.2
[0.20.1]: https://github.com/natsuku-lab/batchplan/compare/v0.20.0...v0.20.1
[0.20.0]: https://github.com/natsuku-lab/batchplan/compare/v0.19.1...v0.20.0
[0.19.1]: https://github.com/natsuku-lab/batchplan/compare/v0.19.0...v0.19.1
[0.19.0]: https://github.com/natsuku-lab/batchplan/compare/v0.18.0...v0.19.0
[0.18.0]: https://github.com/natsuku-lab/batchplan/compare/v0.17.0...v0.18.0
[0.17.0]: https://github.com/natsuku-lab/batchplan/compare/v0.16.0...v0.17.0
[0.16.0]: https://github.com/natsuku-lab/batchplan/compare/v0.15.0...v0.16.0
[0.15.0]: https://github.com/natsuku-lab/batchplan/compare/v0.14.0...v0.15.0
[0.14.0]: https://github.com/natsuku-lab/batchplan/compare/v0.13.2...v0.14.0
[0.13.2]: https://github.com/natsuku-lab/batchplan/compare/v0.13.1...v0.13.2
[0.13.1]: https://github.com/natsuku-lab/batchplan/compare/v0.13.0...v0.13.1
[0.13.0]: https://github.com/natsuku-lab/batchplan/compare/v0.12.0...v0.13.0
[0.12.0]: https://github.com/natsuku-lab/batchplan/compare/v0.11.0...v0.12.0
[0.11.0]: https://github.com/natsuku-lab/batchplan/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/natsuku-lab/batchplan/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/natsuku-lab/batchplan/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/natsuku-lab/batchplan/compare/v0.7.0...v0.8.0

[historical-robokit]: https://github.com/natsuku-lab/batchplan/blob/9d7823a53148a3f571fd5615d0ebbd5818d8f1d4/docs/benchmarks.md#against-robokit
