# Architecture

Where batchplan's code lives, how the pieces fit, and why they have the shape they do. [`CLAUDE.md`](../CLAUDE.md) holds the rules for changing it; each module's doc comment holds its method, and each constant's comment the measurement behind its value.

A robot and its worlds go onto a device once. Every algorithm then takes the device, the worlds and a batch of problems, and answers each problem at its place in the batch.

## The code

```
src/
├── lib.rs           # the public API: re-exports, and the guides' code compiled as tests
│
│   loading a robot
├── robot.rs         # Robot: the kinematic tree, limits, hands, held objects
├── description.rs   # the one description every format loads into
├── urdf.rs          # ┐
├── mjcf.rs          # ├ loaders: a file into the description, nothing more
├── usd.rs           # ┘
├── loops.rs         # closed loops become mimic joints of their one motor
├── spheres.rs       # collision spheres fitted to the meshes (cuRobo's voxel method), and held objects' covers
├── pairs.rs         # what an ignored pair of links' meshes can do: apart, meeting, or undecided
├── meshes.rs        # exact clearance to the meshes, to check finished plans
│
│   worlds
├── world.rs         # obstacles, allowed contacts, scenes
├── sdf.rs           # distance grids from meshes, points and depth images; occupancy maps
├── winding.rs       # which points of a grid a closed mesh winds around: the inside of a mesh grid
│
│   running a batch
├── device.rs        # Device: checks every batch, then hands it to a backend
├── cpu.rs           # the CPU backend, the scalar twin of the GPU's math
├── lanes.rs         # SIMD collision checks and costs and IK steps, eight configurations at a time
├── gpu.rs           # the GPU backend (wgpu), kernels written per robot
├── *.wgsl           # the GPU's math, and grid building
├── edges.rs         # how searches ask for edge checks, and the threads that answer
│
│   motion
├── reach.rs         # HandReach: an outer bound on the poses a hand can reach
├── ik.rs            # solve_ik: damped least squares from many seeds
├── rrt/             # RRT-Connect, and idle threads that help long searches
├── constraint.rs    # HandConstraint: a hand kept upright, in a box or in another's frame
├── shortcut.rs      # simplifying a found path
├── spline.rs        # uniform cubic B-splines, the shape of every path
├── trajopt.rs       # plan: search, simplify, fit a spline, optionally optimize it
├── tool_path.rs     # follow: the hand in straight lines through poses
├── join.rs          # join: consecutive motions without stopping between them
├── gripper.rs       # Gripper: a hand as a parallel-jaw gripper, its measured widths and finger joints
├── task.rs          # pick, place and articulate: a whole task in one call
├── surface.rs       # grasps of what cameras see: surfaces from depth and points, pairs of patches
├── rest/            # rests_on and falls_into: where a held object stays on or in what was seen
├── handover.rs      # one hand passing what it holds to another, on the task layer's steps
├── held.rs          # Held: a held object's spheres, its devices, problems grouped by hold
├── timing.rs        # Trajectory: a path timed within the limits; stops; moving starts
├── timing/          # joints on clocks of their own: kept, slowed together, swept
├── topp.rs          # time-optimal timing (TOPP-RA), smoothed for jerk
├── stop.rs          # the soonest stop along a path
├── placing.rs       # planned paths on control points placed for time
├── interior.rs      # the interior-point solver under it
├── dynamics.rs      # masses and torque limits: inverse dynamics (RNEA) for torque-limited timing
├── live.rs          # Follower and servo: running a motion while the world changes
│
│   shared
├── types.rs         # Pose, JointTrajectory, StartMotion, Hand, WorldId, ObstacleId
├── error.rs         # Error: the kinds a host matches on
└── rng.rs           # the generator every algorithm seeds from
```

`demos/` (Rerun) and `python/` (PyO3) are crates of their own, so the library depends on no viewer and no Python. `miru/` (perception) and `datagen/` (training data, the crate `batchplan-data`) are built on the library's public calls.

## How it fits together

A call goes through `Device` (`device.rs`), which checks the batch and hands it to the CPU backend (`cpu.rs`, with `lanes.rs` for what runs in SIMD lanes) or the GPU backend (`gpu.rs` and the `*.wgsl` kernels) behind the crate-private `Backend` trait. The algorithm modules are free functions over the device, its uploaded `Worlds` and the shared types. Each owns its seeding (`rng.rs`: the options' seed mixed with the problem's own numbers), validation and choice of answer, so both devices see the same inputs and a problem draws alike in any batch.

Searches (`edges.rs`, `rrt/`, `shortcut.rs`, tool paths, joins) run on CPU threads on either device. The GPU runs the batched math: IK steps, trajectory optimization, `evaluate`, and building grids. `CLAUDE.md`'s design rules and invariants say which of these boundaries hold for good.

## Where the methods come from

Each method follows a published or shipped one, adapted to batches; the module's doc says where it differs. One path shape, the uniform cubic B-spline (`spline.rs`), serves planning, tool paths, joins, timing and checks.

| Method | Precedent | Module |
|---|---|---|
| RRT-Connect and its edge checks | VAMP | `rrt/`, `edges.rs` |
| Shortcuts and smoothing | VAMP's simplifier; HPP's partial shortcut | `shortcut.rs` |
| Searches under constraints | CBiRRT's projected walk | `constraint.rs` |
| A spline's stops eased into blends | OpenRAVE's smoother | `trajopt.rs` |
| Blends between motions | Pilz and UR blends at a radius | `join.rs` |
| Collision spheres | cuRobo's voxel method | `spheres.rs` |
| Time-optimal timing | TOPP-RA | `topp.rs` |
| The soonest stop | Debrouwere's jerk-limited path following by convex programs | `stop.rs` |
| Allowed contacts | MoveIt's allowed collision matrix | `world.rs` |
| Checks on the meshes | MoveIt with FCL | `meshes.rs` |
| Grasps of measured points | Dex-Net, GPD | `surface.rs` |

## Planning a path

`plan` (`trajopt.rs`) runs each problem as one search on one CPU thread; only optional trajectory optimization runs on the device, batched over every problem.

1. **Search** (`rrt::Connect`). RRT-Connect as VAMP runs it, sampling first from a tube around the straight line that widens to the joint ranges, and keeping a clearance from obstacles for its first samples. A straight line that is free, or one bent around the collision, skips the search. For independent arms, an order search can connect whole-robot waypoints with single-arm searches ([planning](planning.md)).
2. **Simplify** (`shortcut::Simplify`). The straight line, then passes of shortcuts and smoothing.
3. **Fit** (`trajopt::Fitting`). A B-spline through the simplified path, its control points spread by arc length. Where it collides, the nearest waypoint is pinned, then eased into the widest blend that keeps the spline valid. Splines keep the shortcuts' clearance from the world, then `SPLINE_MARGIN` (2 mm), and that margin between links but in a last round. Links are kept apart out of the searches' loop (`edges::keeps_apart`, whose comment has its cost).
4. **Repair.** A searched path left without a valid spline is optimized up to `REPAIR_ITERATIONS` (10) steps on its own thread. One found near the straight line is searched again over the joint ranges. The fit can double its control points (`Fitting::grow`, as FITPACK adds knots), up to as many as the path has waypoints. An ordered path that has grown sufficiently tries the joint ranges before its last repair. A seed's path can hold more control points than asked.
5. **Optimize** (optional, `PlanOptions::seeds`). The spline and further seeds are optimized together on the device by L-BFGS and validated densely; the shortest valid path wins.
6. **Time** (optional, `PlanOptions::timed`; `placing.rs`). Each valid path is timed as `Trajectory::time` does, then its control points are placed again, along it, where the motion passes them at even times: with uniform timing a spline's differences are its velocity, acceleration and jerk, and the interior-point method of the stops (`interior.rs`) finds the shortest knot interval that keeps them within the limits. The placed spline, 3% slower than it could be so that it can still be stopped, is taken where it is quicker and passes the first of the fit's clearance rounds that the path itself passes. Where samples cannot vouch for it, with no margin kept from the world or between links, or in place of a certified motion of arms on their own clocks, it has to be certified between them (`together::certified`). The quickest valid seed wins.

**Failure reasons** come from where a problem stopped: a search that never started (`Connect::blocked`: the start, or every goal, collides), one that drew all its samples, a path whose splines all failed, or a deadline. Contacts are found only for the colliding ends, in one batch after the searches.

**Constraints** (`constraint.rs`) are tested at every checked state, in the lanes after forward kinematics and before collision: a few dot products per eight states. A `Region` holds a problem's bounds as rows that projection and optimization both read. Searches walk in hops projected back inside the bounds; the spline is fitted through points on the path (`through_knots`); optimization adds the distance past each row to its cost, on the CPU (`Region::cost`) and in kernels built with `CONSTRAINED`. A constrained search takes no help from idle threads, whose forecasts are unconstrained.

## Searches

A search (RRT-Connect, simplification, a spline's check, a tool path, a join) is a state machine (`edges::Search`): it asks for an edge check, takes the answer and decides what to ask next. The CPU's SIMD lanes answer at once; a GPU device keeps a CPU copy of its worlds for them.

- **Edge checks** follow VAMP: eight states spread over the edge per pass, each pass stepping back, ending at the first collision. A link's spheres are placed only when its bounding sphere is near something, and a sphere around each obstacle rules it out before the exact test.
- **Scheduling.** Each thread takes the next search until none is left. Threads with nothing left check the edges a long search's next samples will ask for (`rrt/ahead.rs`). A search takes only an answer to its own query, bit for bit, so it grows the same trees as alone.

## Collision

The robot is spheres; obstacles are boxes, spheres, cylinders, capsules or distance grids. A configuration's cost sums the squared penetration of every sphere into every obstacle, and of every self-collision pair checked, within a margin. Gradients accumulate a wrench per link, and one reverse pass gives each joint its share.

- **Gating.** Each link has a bounding sphere, and an obstacle farther than the margin skips its spheres (a grid by its box and the least value on its faces). Where clearances are read, a link is skipped only past both the margin and the least clearance found so far, so clearances stay exact.
- **Large links.** A link of more than 64 spheres is split into clusters of 32 by position when the robot is built (`CLUSTER_MIN`, `CLUSTER_SIZE`, whose comments hold the measurements), and a pair with it is checked a pair of clusters at a time on every path. The GPU's clearance kernels use `self_pair_clearance`, whose loops are the same at every lane count, so clearances do not depend on it.
- **Grids kept apart.** Grid code costs worlds without grids time. On a GPU, the collision pipelines are built twice from one module, with the pipeline constant `HAS_GRIDS` off and then on, the second at the first upload that holds a grid (or at `warmup`). On the CPU an upload splits each world's obstacles by kind: primitives in loops without grids, grids in functions of their own (`cpu::grid_run`, `Lanes::grids_keep`, `Lanes::grids_clearance`).
- **Allowed contacts** become one link bit set per obstacle at upload, which every check skips. Links no joint moves are not checked against the world.
- **Contacts** (`Device::contacts`, `cpu::contacts`) are `collision`'s distances without its gates, on the CPU copy of the worlds, so both devices list the same.
- **SIMD** (`lanes.rs`): eight configurations in `f32x8` lanes at the widest level the CPU has, chosen once per search or run of eight. The searches check edges there, trajectory optimization prices a path's samples, and IK steps a problem's seeds, eight at a time (`Lanes::ik_at`), one at a time where only one or two are left (`IK_LANES_FROM`). A problem's runs of seeds go to any thread, and the thread that ends its screening chooses among them and steps the chosen on at once; more than eight chosen step on in a pass of their own. A device of one thread takes the whole batch through each step in turn. A last pass measures where the chosen end (`CpuBackend::ik`). A lane's result does not depend on what fills the others. `cpu::collision` and `cpu::ik_step` are the scalar twins they are tested against, and `evaluate` is the first of them: one configuration takes longer in lanes than there, and its results must not depend on the batch.

## The GPU

- **Layouts declared once.** Every struct the GPU reads is declared in Rust with `shader_struct!`, and its WGSL generated from it, with shared constants written in from their Rust values.
- **Kernels written per robot.** Metal and RADV keep a private array in registers only where every index is a constant (RADV spills the rest to scratch memory), and unroll no loops themselves. So `robot_wgsl_inner` writes the kinematics, Jacobians and collision cost link by link, each frame its own variable; loops of a known count are written out at build (`loops_written_out`); one hand's 6 × 6 least squares is a value of 3 × 3 blocks (`Chol6`); and hands that share joints on a robot of at most 12 degrees of freedom (`cpu::use_primal_stack`, mirrored in `cpu.rs` and `lanes.rs`) solve `(Jᵀ J + λ² I)` in primal form with constant-indexed lower-triangle operations (`primal_*`). `loops_written_out`'s and `primal_*`'s comments carry what writing them out saves; `CLAUDE.md` lists what is being removed.
- **No loop counters.** naga adds a counter to every shader loop. The kernels are built without them (`create_shader_module_trusted`) in the crate's one `unsafe` block, whose `SAFETY` comment says why each loop ends, and `kernel_loops_are_counted` holds every loop to a counted `for`.
- **Lanes per configuration.** Small batches give each configuration several invocations that split its sphere loops: up to 4,096 configurations, and further for IK by the robot's spheres, arms and named hands (`ik_lanes`, whose comment has the crossovers). The lanes and per-path trajectory kernels combine costs, clearances, gradients and L-BFGS reductions with subgroup operations (`lanes_subgroup.wgsl`) on Metal and Vulkan adapters verified at device creation to run full power-of-two subgroups of 8 to 64 threads (`can_use_subgroups`, `vulkan_subgroups_are_full` and per-pipeline `get_subgroup_size()` checks on Metal), and through workgroup memory and barriers (`lanes_workgroup.wgsl`) elsewhere; a parity test holds the two together. Its first lane takes the IK step and the others read the configuration from it (`lead`).
- **IK** is one round trip per chunk of 65,536 seeds (`IK_CHUNK`): the screening steps, a pass that ranks each problem's seeds (`ik_select`, one workgroup per problem in shared memory up to 64 seeds), the remaining steps of those chosen, and the clearances, read back together. Seeds of a problem past a hand's reach bound take no steps.
- **Trajectory optimization, submissions and buffer reuse.** Trajectory optimization runs L-BFGS with a parallel line search (`traj_costs`, `traj_search`, `traj_samples`, and `lbfgs_direction`, which folds in the sample-to-control-point gradient accumulation, skips redundant round-0 search steps and reuses unchanged gradients after history resets). Distance-only queries (`clearance`, `traj_costs`) evaluate scalar obstacle/grid distance twins (`obstacle_distance_scalar`, `grid_distance_scalar`, `link_world_collision_cost`). Rounds per submission are bounded by sphere-samples (`traj_iters_per_submit`, up to 32 without a deadline and 8 with one) so dense full-chunk calls stay clear of driver watchdogs, final readbacks fuse into the last submission (`evaluate`, `clearance`, `ik`, `trajopt`), and reusable scratch buffers stay within a 20 MiB per-device cap (`SPARE_TOTAL_BYTES` + `KEPT_FRAMES_BYTES`) with FIFO eviction. A path whose optimization is over is left out of every later pass, as `cpu.rs` ends its rounds.

## Tool paths, joins and tasks

- **`follow`** (`tool_path.rs`) steps the hand along the path by damped least squares from the configuration before, halving a step whose joint motion strays from the path; a step halved too often is a jump. A reach that fails after a step was clamped to a joint's range runs again with those joints held at their limits (`Reach::hold`, as `servo` does). A spline then passes through the configurations, checked densely; a collision cuts the motion back.
- **`join`** (`join.rs`) blends rest-to-rest paths within a radius at the hand, bridging each gap with a curve whose curvature rises from zero, and keeps a blend only where it finishes sooner than stopping. It checks only the spans that changed.
- **The tasks** (`task.rs`, `handover.rs`) run every task's candidates (grasps, place poses, meetings) through the same steps, each a batch across the tasks whose fingers and held object are alike: the start, IK at the grasp or release, the move in (followed backward, so it ends exactly there), the move away, the planned transit. Each step runs in the world its task names for it. A held object is a link attached to the robot, so lifts and carries run on a device for the holding robot, the object's spheres fitted once in its own frame and placed by each grasp.
- **`articulate`** follows each reachable grasp through its stroke before planning the approach and transit. Turns follow screw waypoints holding the object. Pulls follow a line with the fixture stationary.
- **Holding per problem.** `plan`, `solve_ik`, `follow` and `join` check every problem, group them by `holding` (`held::by_hold`), run each group on a device holding its objects (each attached in turn, those the worlds' touches number first: `held::attach_order`), in parallel, and gather the answers back in order. A device keeps the spheres of the latest 64 held objects (`held::Fits`), shared with the devices made from it.

## Grasps of what cameras see

`grasps_on` (`surface.rs`, whose doc has the method) closes on pairs of patches of measured points and checks the hand's spheres against the points, with no shape assumed. It takes from Dex-Net that a depth edge bounds a wall, and from GPD the camera each point was seen from, so a wall seen from one side is closed on where cameras saw past it. Dex-Net grasps from one overhead image along the camera's axis; GPD computes unseen space only for its classifier.

## Timing

A `Trajectory` (`timing.rs`) is the path plus a time map `s = σ(t)`, itself a uniform cubic B-spline, so a timed motion is sampled and checked as a path is. `Trajectory::time` keeps the faster of uniform timing, which bounds the whole curve exactly, and time-optimal timing (`topp.rs`): TOPP-RA, smoothed into the map, solved again slower where the map overshoots, and stretched by what overshoot remains.

`Trajectory::stop` keeps the path and finds a new time map from the state it is in (`stop.rs`): ten spans whose knot interval an interior-point method (`interior.rs`) shortens with the points between free, the velocity, acceleration and jerk rows along them held to their limits. It starts with the rows of the joints that come nearest to each limit, which are few, and adds those of a joint that a map found takes past one. What passes the limits between its samples is measured and taken off them for another go. Where that finds nothing, and where a robot's torque limits, which it does not model, turn its answer down, the stop is a map whose rate falls evenly to nothing. Where none does, or it would rest later than the motion does by itself, the stop goes on for a moment before it brakes, which takes the longest to look for. A `Follower` whose soonest stop collides tries that one too, which can take longer and travel less.

Joints on clocks of their own, as arms planned together or around an ongoing motion have them, share no path parameter to brake along. What they share is the time: a stop slows that, by one time map in front of the steps that lead from the trajectory's clock back to each source's (`timing/remaining.rs`), so the robot passes through the configurations it was checked at and no others. The same solver finds the map, along the joints as functions of the seconds (`timing/clocks.rs`), in pieces between every knot of every clock and path. A stop that goes on for a moment first is made the same way, on one clock too: a time map with even knots cannot hold the motion as it was and then brake, and a second one in front of it can. `Trajectory::check` holds such a trajectory to the limits along that composition, where a brake is at work, since a source that keeps them on its own clock need not on another.

With torque limits on, each stage carries `τ = A s̈ + B ṡ² + G` per joint from one Newton-Euler sweep (`dynamics.rs`): two more lines per joint beside acceleration's. Without them no table is built.

For ordered stops, `together/stops.rs` routes each hand on a copy of the robot that keeps its
requested joint turns and omits collisions between different arms. The fitter puts each leg on
a common knot grid. After a conflicting departure it tries the ready hand with the most time
remaining. Each provisional departure changes only the spline from its release knot onward.
The final sweep covers the entire assembled trajectory on its returned clock.

## Live motion

- **`Follower`** (`live.rs`) is built from the pieces above: `evaluate` on the rest of its motion every tick, `plan` with a `start_motion` and a time budget, `Trajectory::time` with `Timing::start` and `Trajectory::stop`. With `Keeps::Goal` it replans from where the robot will be once the budget has passed; with `Keeps::Path`, the default, it stops and holds. One that holds objects checks on the device the tick's device keeps for those holds, in the order the tick's worlds take (`held::sets_holders`), as a call holding them does.
- **`servo`** solves the hand's velocity with `follow`'s damped least squares and analytic Jacobian (`cpu::Reach`). Where a joint's bound binds, an active set holds it and solves the free joints (`Reach::hold`); near a singular pose, `Reach::ease` adds damping along the hand's weakest direction. One `evaluate` batch checks the braking paths from the commanded state and from braking now, with a 2 cm margin, so the clearances it acts on are exact. The comments in `cpu.rs` derive each step.

## Perception and training data

- **Distance grids** are a CPU/GPU twin (`sdf.rs` / `grids.wgsl`): voxels classified from depth images or points, then an exact distance transform in integers, so both devices build identical grids. On a GPU the host computes an image's bounds and the grid points the robot fills; the rest runs in kernels.
- **Map updates.** The GPU's `map_update` visits every voxel, four per thread, advancing camera
  coordinates along each row, hoisting the shared robot and hit bit-mask words, and reading back
  through a kept staging buffer in one submission; its cost follows the map's size. The CPU's
  visits, per row, only the span whose middles may project into the image (`sdf::span`), and past
  it the voxels holding a reading or inside the mask (`sdf::flagged`): the same map to the byte,
  at a cost that follows the view.
- **Shapes in a mask.** `with_shapes` measures a pixel against a shape only where the shape's box, grown by the margin and cut to the view, projects, so a shape behind the camera or beside its view costs nothing. Every shape but a grid is convex, so a fuse finds the space one fills as one run of voxels per row: a shape costs by the rows its box spans in the map.
- **The band** (`with_band`) finds each reading's nearest flagged depth within the band in a pass along the columns and one along the rows, which settles most readings at a cost of the image's pixels times the band.
- **Training data** is the crate `batchplan-data` (`datagen/src/datagen.rs`), which runs the planners in batches through their public calls; `npy` and `lerobot` export what it makes.

## The robot model

`Robot::load` reads the description, closes kinematic loops (each loop's passive joints become polynomial mimics of its one actuated joint, fitted to the loop's static equilibrium), expands ball, planar and floating joints into one-axis joints, numbers the actuated joints breadth first, and fits collision spheres unless a model is given. `Robot::assemble` does the same for several descriptions, their names prefixed.

## Collision spheres

`spheres.rs` fits a robot's spheres; [its module doc](https://docs.rs/batchplan/latest/batchplan/spheres/) has the method.

- **Inside a mesh** is where its surface winds around the point (`winding.rs`): overlapping shells are their union, a shell facing inward inside one facing outward is a cavity, and a sheet has no inside. The side of the nearest face is not used: it tells nothing where a shell faces inward or the surface folds over itself.
- **A limit on overhang** (`SphereOptions::max_overhang`) cuts each radius back to its center's depth plus the limit. A center's depth is its distance to the nearest face, one buried in another shell included, so near such a face it reads less than it is, and where two shells facing opposite ways overlap the overlap reads outside.
- **Round shapes** are measured on meshes of at least `SECTORS` (24) sides, which lie inside them by up to 0.9% of a cylinder's radius and 1.7% of a ball's or a capsule's. A held shape covered without a fit is held to the shape itself, so `qualify`, measuring on the mesh, reads up to that much more for it.
- **What a hand holds** (`robot::covered`) is covered within its tolerance, whatever the budget, by the first that serves: a direct cover (`spheres::cover_primitives`: a ball is itself, a box a grid of cells, a capsule a line of spheres, a disc rings, a rod a line), tiles of its surface (`spheres::cover_tiles`), or a fit. Direct and tiled covers hold every point of the shape by construction.
- **A held shape's fit** takes a grid of surface points (`spheres::surface_grid`) close enough that every surface point lies within `m` of one, fits within the tolerance less `m`, and grows each sphere by `m`: by the triangle inequality the surface is covered, and no sphere reaches past the tolerance.

## Performance

Performance claims come from alternating runs of two builds on one machine; [Benchmarks](benchmarks.md) gives each measurement with the run behind it.
