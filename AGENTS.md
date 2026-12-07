# Agent instructions

This file is for coding agents that use batchplan in a program. To change batchplan itself, read [`CLAUDE.md`](CLAUDE.md): its design rules, invariants and working rules. The guides under [`docs/`](docs/README.md) explain each topic in full; this page gathers what an agent needs first and links to them. From Python, the `batchplan` package makes the same calls by the same names; [Python](docs/python.md) says how they map and what it binds so far.

## Use batchplan: make once, warm up, reuse

Build the robot and its device once, warm the device, upload each scene once, and reuse all three for every request. Results are per problem: read each one's answer or its reason, never assume a batch succeeded together.

```rust,no_run
use batchplan::glam::{Quat, Vec3};
use batchplan::{
    Device, Error, Obstacle, PlanFailure, PlanOptions, PlanProblem, Pose, Robot, RobotOptions,
    Timing, Trajectory, World,
};

fn main() -> Result<(), Error> {
    // Once per robot: load it, check its spheres, make its device and warm it up.
    let options = RobotOptions {
        ee_links: vec!["tool0".into()],
        ..Default::default()
    };
    let robot = Robot::load("assets/ur5e/ur_description/urdf/ur5e.urdf", &options)?;
    for link in robot.qualify(/* pair_meshes */ false)?.links {
        println!("{}: spheres reach {:.1} mm past it", link.link, link.overhang * 1e3);
    }
    let device = Device::gpu(&robot).or_else(|_| Device::cpu(&robot))?;
    device.warmup()?;

    // Once per scene, and again whenever it changes: obstacles in the robot's frame, with the
    // links that always touch the table it stands on allowed to.
    let mut world = World::default();
    let table = Obstacle::cuboid(Vec3::new(0.3, 0.0, -0.02), Vec3::new(0.6, 0.6, 0.02));
    world.add(table.named("table"));
    world.add_always_touching(&robot);
    let worlds = device.upload(&[world])?;

    // Per request: a pose in the robot's frame (quaternions x, y, z, w), from the measured state
    // in `robot.joint_names()` order.
    let target = Pose::new(Vec3::new(0.4, 0.2, 0.3), Quat::from_xyzw(1.0, 0.0, 0.0, 0.0));
    let start = robot.default_q();
    // IK from the start finds where the path ends: the nearest collision-free solution.
    let problem = PlanProblem::new(start, target);
    let plans = batchplan::plan(&device, &worlds, &[problem], &PlanOptions::default())?;
    // One answer per problem: its path, or why it has none.
    match plans.at(0) {
        Ok(planned) => {
            let trajectory = Trajectory::time(&robot, planned.path, &Timing::default())?;
            trajectory.check(&robot, None)?;
            let samples = trajectory.sample(100.0)?; // positions, velocities, accelerations
            println!("{} samples over {:.2} s", samples.len(), trajectory.duration());
        }
        Err(PlanFailure::StartCollides { contacts }) => {
            for contact in contacts {
                println!("{contact}"); // a part of the robot, what it meets and how deep
            }
        }
        Err(why) => println!("no plan: {why}"),
    }
    Ok(())
}
```

### Conventions

- **Units.** Meters, radians (meters for prismatic joints), seconds, `f32` throughout.
- **Poses** are `Pose { position, rotation }` with [glam](https://docs.rs/glam) types, re-exported as `batchplan::glam`. glam's quaternions are x, y, z, w (`Quat::from_xyzw`), as ROS messages are; MuJoCo and Eigen's constructor are w, x, y, z. Rotations must be unit quaternions.
- **Frames.** Targets, obstacles and depth-camera poses are all in the robot's frame: its description's root link, or `world` for a robot made with `Robot::assemble`. Transform camera and map data into it first.
- **Joint order** is `robot.joint_names()`: the actuated joints after locking, numbered breadth first, so two arms' joints interleave. Map a controller's names to it; never assume the description's order. Options take joints by name (`lock_joints`, `default_q`, `joint_limits`), so none needs the order before the robot loads. Planar, ball and floating joints become one-axis joints named `<joint>_x`, `_theta` and so on ([robots](docs/robots.md#kinematics)).
- **Hands** are the IK frames of `RobotOptions::ee_links`, numbered in that order: links by name, an MJCF's named `<site>`s, or frames of `RobotOptions::frames`. For a gripper, use a frame between the fingertips, z out of the hand and y along the closing direction: what `grasps`, `pick`, `place`, `handover` and `Robot::tip` assume. Where the description has none, add one (`Frame::new(name, parent, pose)`, fixed to a link, a site or another frame) rather than editing the file ([hands](docs/robots.md#several-arms-several-hands)).
- **Indices** are newtypes over a position: a hand is a `Hand` (its place in `ee_links`), an uploaded world a `WorldId` (its place in the slice given to `upload`), an obstacle an `ObstacleId` (what `World::add` gave it, which no other obstacle's removal changes: `world[id]`); `.0` is the number. A problem is in `WorldId(0)` and a task's hand `Hand(0)` unless set: `PlanProblem { world: WorldId(1), ..PlanProblem::new(start, goal) }`. Python takes plain `int`s for all three.

### Lifecycle

- **Robot.** `Robot::load` fits collision spheres unless given a model: a fraction of a second for an arm at the default budget (derived from the robot: six spheres for each link a joint moves with geometry, at least 64 for each hand; 64 for one hand of at most ten such links), seconds for thousands of spheres; save `robot.collision_model()` and pass it back as `RobotOptions::collision_model` to load the same spheres every time.
- **Device.** One per robot (`Device::gpu`, falling back to `Device::cpu`), made once: never inside a control loop or per request. `device.warmup()` before timing anything ([devices](docs/devices.md#make-once-warm-up-reuse)).
- **Worlds.** `device.upload(&worlds)` once per scene. Uploads are cheap (0.1–0.2 ms for 512 tabletop worlds, [benchmarks](docs/benchmarks.md#gpu-and-cpu-throughput)), so a scene that changes is uploaded again; on a GPU device the first upload that holds a distance grid also compiles the pipelines for grids (up to a second), unless `warmup` has; there is no partial update ([changing a scene](docs/perception.md#changing-a-scene)).
- **Locked joints that move**, as a torso or head the robot plans without: `robot.relock(&values)` then `device.with_robot(&relocked)`, which compiles nothing and keeps the uploaded worlds. Fit the collision model with those joints free and load with it: a model records the joints it was fitted with locked, whose pairs that meet only at other values would go unchecked, and `relock` refuses to move them ([robots](docs/robots.md#kinematics)).
- **Held objects.** Pass a pick's `Held` on as `holding: vec![held]` on a `PlanProblem`, `IkProblem`, `ToolPath`, `Sequence`, `FollowerOptions` or a task another hand does (a place takes its own object as `held`), or per item to `device.contacts`, on the device without the objects: an object in each hand is an entry each, and one call takes problems holding different objects, a batch per set of holds. On a GPU, warm up holding an object in each hand that will hold one, and in each set of hands that will hold one together (`Held::also`) or with other links let touch it (`Held::touch_links`): the first call holding so builds its kernels. `device.with_robot(&robot.attach(&held.attachment(&robot)?)?)?.warmup()` warms one. A place onto what another hand holds (`Place::onto`) runs on three such robots: warm each ([devices](docs/devices.md#make-once-warm-up-reuse)). Holding is collision only unless the robot keeps torque limits and the hold gives its mass (`Held::payload`) ([torque limits](docs/planning.md#torque-limits)).
- **Live loops** call `Follower::tick` or `servo` each period and nothing that builds: pass the measured state to `tick` so a robot held back or pushed is held where it is (`Blocked`), or with `Keeps::Goal` followed from there. A controller in another process takes each replan from `FollowStatus::Replanned { at, trajectory }`, with `FollowerOptions::lead` for the time sending it takes. `Stopping { contacts }` and `Collides { at, contacts }` name what is in the way, links and obstacles as `PlanFailure::StartCollides` names them. `servo` takes the loop's period `dt` and returns the state to command for that long: pass the real period, since a loop that runs more often than it says moves the hand faster than its caps. A `servo` step that slows or halts names what for in `ServoStep::contacts`. A step that is `Stalled` gives the hand less than a hundredth of the motion asked: a target out of reach, at a singularity or behind a joint at its range end ([live motion](docs/planning.md#live-motion)). `servo` keeps each joint within its limits in the solve (a joint at a velocity limit or the end of its range is held and the others make up the hand's motion), slows the joints as one where the twist asked of them would pass its caps (0.1 m/s and 0.5 rad/s; the hand keeps within 2% of them), and damps the hand's weakest direction near a singular pose by what the joints need to follow it.

### Choose the call

| Task | Call | Guide |
|---|---|---|
| Forward kinematics | `robot.ee_pose(q, hand)`, `robot.link_pose(q, link)`, `robot.spheres(q)` | [robots](docs/robots.md) |
| Configurations for hand poses | `solve_ik`; `ik::failures` for why one has none | [IK](docs/planning.md#inverse-kinematics) |
| A collision-free path to a configuration or a hand pose | `plan`, then `time` (one path: `Trajectory::time`) | [planning](docs/planning.md#planning-a-path) |
| The hand along straight lines | `follow` | [tool paths](docs/planning.md#moving-the-hand-along-a-path) |
| Multiple hands along independent synchronized straight lines | `ToolPath::also` (`HandPath`), checked for inter-arm self-collision | [tool paths](docs/planning.md#moving-the-hand-along-a-path) |
| A Cartesian pour, sweep or descent with slack or free spin about an axis | `ToolPath::tolerance` (`PoseTolerance::axis_aligned`, `position_only`, or per-axis) | [tool paths](docs/planning.md#moving-the-hand-along-a-path) |
| Checking a MuJoCo grasp after closing and lifting | `batchplan.mujoco.observe_grasp` at both poses, then `drift_from` and the named pad contacts | [measuring a grasp](docs/python.md#measuring-a-grasp-in-mujoco) |
| Targeting a held object's frame or a custom TCP offset (spout, brush tip, plate centre) | `tool_offsets` on `PlanProblem` and `IkProblem`, `tool_offset` on `ToolPath`, from `Held::object_offset` / `offset_in_hand`; `Held::hand_pose` for the hand's pose that puts the object at one | [tool paths](docs/planning.md#moving-the-hand-along-a-path) |
| Sliding a hand or held object along a surface without blinding collision checking | `world[surface].touch.push(Touch { clearance: Some(c), ..Touch::new(links) })`, or `..Touch::held(hand)` | [allowed contacts](docs/perception.md#allowed-contacts) |
| A vertical approach for each targeted hand | `PlanProblem::with_vertical_approach` | [approach recovery](docs/oracle.md#replanning-a-vertical-approach) |
| One orientation for a staged motion, from candidates in preference order | `solve_ik` at the first stage, then `follow` from each solution through the rest, each batched over the candidates (from the measured configuration through every stage, for an arm already at the work) | [create-oracle](.claude/skills/create-oracle/tasks.md#choose-one-orientation-for-a-staged-motion) |
| A hand kept upright, in a box or relative to another hand | `HandConstraint` on the problem | [constraints](docs/planning.md#constraints-along-the-path) |
| A hand backing off, or working on, what another hand holds | `Held::touch_links` on the hold, as `robot.hand_links(hand).into_iter().map(RobotPart::from).collect()` | [holding objects](docs/robots.md#holding-objects) |
| Setting what one hand holds on or into what another holds | `Place::onto`, the other hand's `Held`, on the device without either; the plan's `Placed::onto` is that hold carrying the object (`Held::carries`): hold it from then on, and `place` of it sets both down (`Placed::carried`) | [onto what another hand holds](docs/planning.md#onto-what-another-hand-holds) |
| Where to set a thing on or into what another hand holds, from what cameras saw of it | `rests_on` or `falls_into` on the support's surface where that hand has it at the start (`Surface::moved`); from a look, `miru::Kept::surface_held` in the optional crate `batchplan-miru`, then `Place::onto` with each as a release | [miru: onto what a hand holds](miru/docs/grips.md#onto-what-a-hand-holds) |
| A support or container known as shapes (a simulator's, a scene file's) for `rests_on` or `falls_into` | `Surface::from_shapes(&shapes)` | [placing](docs/placing.md#rests-on-what-cameras-see) |
| An object in each of two hands at once (a pen in one, its cap in the other) | `holding: vec![pen, cap]` on the problems; for the two to meet, either names the other, `RobotPart::Held(hand)`, in its `touch_links` | [holding objects](docs/robots.md#holding-objects) |
| Two hands carrying one object | `Held::also` (a `Grip` per other hand), then `plan` with `holding` and one hand's goal pose, or `follow` with `holding` for a straight move | [holding objects](docs/robots.md#holding-objects) |
| Two hands picking up and setting down one object | `Pick::also` (a `HandGrasps`, one grasp per grasp of the pick's), then `place` with the plan's hold (`effect`) | [two hands](docs/planning.md#two-hands) |
| Picking up and setting down | `robot.gripper` once per hand, then `grasps`, `pick`, `place`; a plan's `effect` is what its task changed (a pick's `Held`, a place's `Placed`) | [tasks](docs/planning.md#picking-up-and-setting-down) |
| Preferring some candidates, and stopping at enough plans | `Hold::cost`, `Release::cost`, `Pick::enough`, `Place::enough`; among tasks, the least `TaskPlan::cost` | [costs](docs/planning.md#costs-and-how-many-will-do) |
| Picking up a body by one part | `Pick::object` (the part gripped), `Pick::body`, then `Pick::lift_world` for the lift | [bodies](docs/planning.md#worlds-bodies-and-other-arms) |
| Picking up an object of several shapes (a cap of a disk and walls, a mug and its handle) | `Pick::object` one of `world.named(name)`, `Pick::parts` the rest; grasps across them from `grasps_on` of `Surface::from_shapes`; the hold carries them all | [bodies](docs/planning.md#worlds-bodies-and-other-arms) |
| Fingers held at an opening other than as loaded | `Hold::new(pose, opening, &gripper)` per grasp, `Held::locked`, `Place::open`: many openings in one call | [finger openings](docs/grasps.md#finger-openings) |
| How low a pitched or side-on hand reaches, for fingertips at a height | `robot.hand_spheres(hand)` on `robot.relock(gripper.locked_at(opening))`, or the robot as loaded where its collision model locks the fingers | [hands](docs/robots.md#several-arms-several-hands) |
| Grasps of a measured object of any shape (a rim, a handle) | `Surface::from_depth` per camera, `join`, then `grasps_on`; in a pick, `Hold::new(pose, grasp.opening, &gripper)` | [grasps](docs/grasps.md#grasps-of-what-cameras-see) |
| Grasps whose fingers close on one reading | `SurfaceGraspOptions::close_on`, then `Grasp::closes_on` | [closing on a point](docs/grasps.md#closing-on-a-point) |
| Finger contact with a measured part (a rim, a handle) | `miru::Observed::grip_worlds`, then `GripWorlds::plan`, in the optional crate `batchplan-miru` | [miru: grips](miru/docs/grips.md#a-grip-on-part-of-an-object) |
| Where a held object rests on a measured support (a plate, a rack) | `rests_on`, then `place` with every rest as a release (`Release::from(&rest)`); `rest_failures` for why one has none | [rests](docs/placing.md#rests-on-what-cameras-see) |
| Letting go just above a measured rest | `Release::drop`; the follower's move away checked against `Placed::falling` | [releases](docs/placing.md#releases) |
| Where to let a held object fall into a measured container (a basket, a drawer) | `falls_into`, then `place` with every fall as a release (`Release::from(&fall)`); over every reading about the container, none flagged, where a segmentation gives it in pieces | [containers](docs/placing.md#letting-go-into-a-container) |
| Setting a held object down nearest a spot, from whichever of several picks gets it there | one `place` call, a `Place` per pick with releases costing their distance and `enough: Some(1)`; the least `TaskPlan::cost` | [placing](docs/placing.md#the-place-nearest-a-spot) |
| Turning a knob, a cap, a lever or a wheel | `turn` about a `Screw`, with what it turns on as `support`; measured grips from `grasps_on`, ordered by `SurfaceGraspOptions::order_for_turn` (with `shell: None`) | [turning](docs/turning.md#turning-a-thing-about-an-axis) |
| Grips to turn a control the cameras measured | `miru::Kept::turn_grips`, its groups planned in order with `turn`, in the optional crate `batchplan-miru` | [miru: grips](miru/docs/grips.md#turning-a-control) |
| Drawing a drawer by its handle | `pull` with the handle's obstacle, grasps in its frame, a world direction and signed meters | [drawing a handle](docs/turning.md#drawing-a-handle-along-a-line) |
| Passing an object from one hand to another | `pick` with `ShapeGraspOptions::along` (toward an end), then `handover` | [tasks](docs/planning.md#handing-over) |
| Passing on what was picked from above, or between arms that do not reach under it | `handover_poses` with `MeetingOptions::tilts` (a quarter turn has the hands side on) as `Handover::meetings` | [tasks](docs/planning.md#handing-over) |
| A program of picks and places planned together | `pick` and `place` with `transit: false`, then one `plan` and `join` | [tasks](docs/planning.md#a-program-of-tasks) |
| Motions run without stopping between them | `join` | [joins](docs/planning.md#joining-motions) |
| A motion timed for what the arm carries, within its joints' torques | `RobotOptions::torque` at load (the description's masses and torque limits; `qualify().massless` first), `Held::payload` or `Pick::payload` (`Inertial::solid`), then the usual calls; `robot.torque`, `trajectory.torque_load` | [torque limits](docs/planning.md#torque-limits) |
| A motion that comes fast and arrives slowly | `Trajectory::time` with a cap near the grasp (`Timing::hand_speeds`, `HandSpeed::near`); many paths: `time`; in `pick`/`place`: `TaskOptions::tool_speed_near` | [timing](docs/planning.md#executable-trajectories) |
| A held tool's tip (a pen, a peg, a brush) under a speed cap, or slowed near a point | `HandSpeed::tool_offset`, the tip as `Held::offset_in_hand` gives it: a cap without it measures the hand's IK frame, which a turning hand's tip outruns | [timing](docs/planning.md#executable-trajectories) |
| Running a motion while the world changes | `Follower`, `servo` | [live motion](docs/planning.md#live-motion) |
| A simulator's moving bodies as obstacles, their true shapes where it has them now | `World::load` and `World::bodies` once per scene file, then `world.add_body(&body, pose)` (`Obstacle::transformed` composes local offsets; `placed` replaces them); in Python, `World.sync_from_mujoco(model, data, robot=robot, exclude=...)` reads live MuJoCo geoms directly and gives the obstacle id of each geom it added | [perception](docs/perception.md#bodies-that-move) |
| Obstacles from depth images or point clouds | `SdfGrid`, `OccupancyMap`, `DepthImage::filtered`, `DepthImage::robot_mask` | [perception](docs/perception.md) |
| Objects in depth images: which pixels are one thing, its shape, what it stands on, the same id from look to look | `miru::look`, in the optional crate `batchplan-miru` | [miru](miru/README.md) |
| Which shape of a world each of a camera's readings lies on | `sdf::on_shapes` | [perception](docs/perception.md#shapes-the-caller-holds) |
| A perception library's labels and shapes, and what it needs back | `RobotMask::with_shapes`, `RobotMask::with_band`, `Surface::from_depth` with the labels as flags | [perception](docs/perception.md#with-a-perception-library) |
| One object as the cameras saw into it, space known empty or stale, and where a map is occupied | `OccupancyMap::part`, `free`, `clear`, `counts`, `occupied`, `take_surfaces` | [perception](docs/perception.md#what-a-caller-knows-and-one-objects-part) |
| Training data | `datagen`, `npy::export`, `lerobot::export`, in the optional crate `batchplan-data` | [training data](docs/training-data.md) |

IK finds configurations; a plan finds the path to one, or to a pose, solving IK from the start itself. Solve IK first only to choose among its solutions. Every call takes many problems, each naming its world: batch them rather than calling once per problem, since each GPU call has a fixed cost. A pose past the hand's reach bound (`robot.hand_reach(hand)`: `excludes`, or `excludes_at` for a pose given with a tool offset) costs `solve_ik` no steps, so poses out of reach among those asked for (every spot of a table, say) cost it little; `ik::failures`, and a task's reasons for its candidates, still solve them once to say how near each hand comes ([inverse kinematics](docs/planning.md#inverse-kinematics)). [API](docs/api.md) lists every call.

### Qualify the robot

A robot that loads may still have spheres unfit to plan with. Before planning with a new robot or a hand-tuned collision model ([qualifying a robot](docs/robots.md#qualifying-a-robot)):

1. `robot.qualify(false)`: each link's `overhang` past its geometry and the `tolerance` it was fitted to, the `uncovered` share of its surface, how deep the `gap` it leaves and its `thickness`, each hand's `tips` and `finger_directions`, and every pair of links never checked with why (`ignored`). With `qualify(true)` (seconds), each ignored pair but adjacent links and attached objects also says what its meshes can do (a pair a model, an SRDF or a description lists may meet on purpose, where its author judged the meshes overstate the links): a pair that reads `PairMeshes::Meet { depth }` really collides, at least that deep, and the robot's checks miss it: for `OverlapAtDefault`, give the two links more spheres (`SphereOptions::budget`, or `RobotOptions::sphere_tolerances` for them) until they no longer overlap at rest; for `NeverColliding`, raise `SphereOptions::self_collision_samples`; for either, load with `robot.collision_model()` less the pair in `self_collision_ignore` (`RobotOptions::collision_model`). A hand's fingers should point mostly along z in its frame (z the largest part, positive; a one-jawed hand leans toward its moving jaw); another axis largest means grasps approach along the wrong axis and `tips` measures something else: add a frame turned to fit (`RobotOptions::frames`) and name it in `ee_links`. Fingers whose overhang or tip is a large part of the smallest object you will grasp will collide with what it stands on; name the hand's links in `RobotOptions::sphere_tolerances`, which keeps their tolerances and gives them the budget first (the links not named share what is left), or use a finer `SphereOptions::voxel_size`. A kept tolerance bounds overhang at up to twice it, and halving it about doubles the spheres its link takes (the SO-101's jaws take 334, 693 and 1,408 spheres at 2, 1 and 0.5 mm): name only the links that need it, at the loosest tolerance the task allows. `Qualification::budget` says how many spheres the robot got and whether the budget was derived (`SphereOptions::budget` `None`: six for each link a joint moves with geometry, at least 64 for each hand) or given. Raise it where `qualify` with `pair_meshes` still shows `OverlapAtDefault` pairs that meet, or where the arms' overhang keeps a hand from its work; checks take longer with more spheres (two UR5e arms at 128: CPU `evaluate` of 100,000 configurations 16.0 ms against 7.5 at 64, [the sphere budget](docs/robots.md#collision-spheres)), so take the least that clears them and save the model. A budget too small for the links named is a load error that gives the budget at which the robot fits as asked and the least that loads at all (one sphere for each other link, far too coarse to plan with): raise `SphereOptions::budget` to the first, loosen a named tolerance or name fewer links. `SphereOptions::max_overhang` holds every sphere to a distance past the geometry instead, at the cost of coverage: read each link's `gap` after setting it, since an obstacle reaches that deep into the link unseen ([a limit on overhang](docs/robots.md#collision-spheres)).
2. `world.add_always_touching(&robot)` with the table the robot stands on: links that touch it in every configuration need a touch, or every plan's start collides.
3. Fingers that are part of the palm's link, as the SO-101's fixed jaw: name them in `RobotOptions::finger_links`, or grasps where they meet the object fail.
4. `device.contacts(&worlds, &item_world, &q, 0.0, &[])` at the default configuration, the SRDF's named states and a few others: each should collide with nothing.
5. An MJCF's `<contact><exclude>` pairs: `robot.collision_model().ignores(a, b)` for each, either way round (`self_collision_ignore` stores a pair under one of its links; `ignored_pairs()` lists each once). `scripts/validate_mjcf.py` checks this and the rest of the robot against MuJoCo itself ([qualifying a robot](docs/robots.md#qualifying-a-robot)).

### Read results

- A call answers each problem at its place in the batch. `follow`, `join` and the tasks return a `Vec`, one answer per problem: how far the hand went (`Followed { path, fraction, stopped }`), the joined motions (`Joined`), or a task's plans or its `TaskFailure`. Plans and IK keep their seeds: `plans.at(i)` is the shortest valid path (`Planned`) or its `PlanFailure`, `ik.at(i)` the problem's `IkSolutions` (`best()`, `nearest(&q)`) or `None` (`ik::failures` says why), `iter()` each in turn and `seeds(i)` every seed. `at` panics past the last problem. A failure prints as a sentence: print it before reading its fields.
- A plan is B-spline control points, not a trajectory: time a call's paths together with `time`, or one with `Trajectory::time` (`Timing::start` from a moving start), sample it with `at` or `sample`, and `check` it before it runs on hardware. Never send control points to a controller.
- A start up to `RobotOptions::limit_tolerance` (1 mrad) past a limit is clamped onto it: plans and straight moves start from the corrected start; goals and start motion remain as given ([measured starts](docs/planning.md#measured-starts-at-joint-limits)).
- Plans do not depend on the batch or the device; with a `time_budget`, they depend on the machine's speed. IK starts every problem from the same seeds in any batch, but a GPU rounds differently from the CPU, and differently on either side of where it switches how many invocations share a configuration (4,096 configurations, more for robots with many spheres), so solutions there can differ slightly, and so can plans to poses, which end where IK solves them.

### Diagnose a failed request, in order

Check these before raising budgets:

1. **The input.** An `Error::Input` names what was refused and the value given: shapes, joint order, unit quaternions, joint limits (a start within 1 mrad past one is [clamped onto it](docs/planning.md#measured-starts-at-joint-limits)), frames. Check options where they are set: `check()` on `IkOptions`, `PlanOptions`, `ToolPathOptions` and `TaskOptions` returns the error their call would. It refuses what a call cannot run with, not what is slow.
2. **The start.** `PlanFailure::StartCollides { contacts }` names each part of the robot and obstacle, or pair of parts (`Contact`: a `RobotPart`, a link or what a hand holds, against a `WorldPart`). A link touching the table in every configuration needs a touch (`add_always_touching`); a start inside a held object's spheres needs the object attached. A hand's link against what another hand holds (`RobotPart::Held(Hand(1))`), as the giver's hand links after a handover, needs that hand's links in the hold's `Held::touch_links` (`robot.hand_links(giver)`); `follow` stops there as `ToolPathStop::Collision` at `fraction` 0 ([handing over](docs/planning.md#handing-over)).
3. **The goal.** `GoalCollides` names the contacts. For a pose goal, `GoalUnreachable { hands }` gives each targeted hand's position and rotation errors. Of the hands that missed, the one with the largest error is measured at the seed nearest all targets. The others missed at every seed. If all hands converged, every free solution broke the constraints. A target may be beyond the arm's reach or a joint limit. If `robot.hand_reach(hand)` gives a bound, check `excludes(target, &IkOptions::default())`: no iterations reach a pose it excludes. For a tool offset, use `excludes_at` with the tool pose composed with the inverse offset and the offset's position. For a near miss, solve IK yourself with more iterations or more seeds `kept` after the screening (`kept` of `seeds` gives every seed every iteration), and plan to the configuration. If `ik::failures` returns `ReachedWithoutPush { hands, configuration }`, the hands measure the original miss and you can use the free configuration directly.
4. **The search.** `NoPath`: more `max_samples`, or the way is blocked. `NoSpline`: more `control_points`, or a slower start motion. `OutOfTime`: a longer `time_budget`.
5. **Tasks.** A `TaskFailure` prints where and why every candidate stopped; each `CandidateStop` has the `step` and the reason (`why`), a collision with its `contacts`, or at the transit the plan's own failure (`plan`), and prints as a sentence too. Obstacles are named by their ids in the world of the step (`world[id].name` names one): the task's world, or on a place's move away its `depart_world`; the object a place sets down or a handover passes is `WorldPart::Object`, what rides on it `WorldPart::Rider`, and what rides on the hold a place sets onto `WorldPart::OntoRider`. At `TaskStep::Reach`, `Unreachable { hands, .. }` means IK missed even without the collision push. Check the reach and joint limits of each hand outside tolerance. `HandResidual::hand` identifies it in a shared grasp or handover. A turn stopped at `TaskStep::Turn` says how far it `turned`; `Unreachable` there means every configuration IK found ran out of joint range, so give grips turned the other way about the axis ([turning](docs/turning.md#turning-a-thing-about-an-axis)). A handover whose candidates are all `Unreachable` at `TaskStep::Reach` after a pick from above has the giver's hand straight down at every meeting and the taker's under it: give meetings that tilt the object (`MeetingOptions::tilts`, [handing over](docs/planning.md#handing-over)). A pick of a low object whose side grasps are all `Unreachable` at `TaskStep::Reach`, by arms whose shoulders stand high over it, may reach them pitched: give grasps turned about their closing line (`ShapeGraspOptions::tilt`, [tasks](docs/planning.md#picking-up-and-setting-down)). With torque limits on, `TaskStep::Timing` means gravity alone needs more torque than a joint has along that candidate's motions: the `payload` is too heavy, or held too far out, for that grip. `grasps` says why it found none. Grasps near a support need `ShapeGraspOptions::floor`, which keeps the open fingers over it too; from above, they keep at least `overlap` of the fingers (1 cm) in the object, so an object whose top is less than that over the floor has none.
6. **Rests.** For a problem `rests_on` found no rest for, `rest_failures`, given the options the rests were found with, says how near the search came ([why no rest](docs/placing.md#why-no-rest)):

   | `RestFailure` | What to try |
   |---|---|
   | `Blocked` | A point is in the way: set the object down elsewhere, or flag the point if the object may lie on it. |
   | `Tips` | Its weight tips less than 5° before it goes: set it down elsewhere. Against a lip or a rim, a rest may lie in a strip narrower than the spacing: pass `RestProblem::near` there. |
   | `Unheld` | On a slope, give the rotation that lies flat on it, or flag the stop at its foot. |
   | `Unsupported` | Nothing flagged lies under it: flag the support's points. |

   On `Unheld` or `Tips`, a `blocked` point that is not the support's is part of what the object would lie against, left unflagged.
7. **Tool paths.** For an unreachable Cartesian waypoint, inspect the requested waypoint index and each hand’s target, position error, rotation error and convergence (`hands`; under a `PoseTolerance` the errors count its bands' slack and free axes, so `converged` is the test: `HandResidual`); a stop without a `waypoint` is a task's IK at the grasp or release (item 5). For a vertical approach with an alternative wrist configuration, see [replanning the approach](docs/oracle.md#replanning-a-vertical-approach). `Followed::stopped` says why a path stops short and `fraction` how far it got. `Collision` at `fraction` 0 is a start that collides, however short the path, with its `contacts`. Where a step fails after one was clamped to a joint's limit, `follow` retries it holding the joints at their limits and solving the others on, so `Unreachable` means the joints left cannot keep the hand on the path: past the arm's reach, at a limit on an arm with no joint to spare (six joints), at a singularity, or with too few joints left by `hold` ([tool paths](docs/planning.md#moving-the-hand-along-a-path)).

### Footguns

- For a contact move, keep `ToolPathOptions.precision` and `rotation_precision` tight enough for the working tip. Give the individual hand its allowed roll, yaw or lateral play with `PoseTolerance`. [Choosing contact tolerances](docs/planning.md#moving-the-hand-along-a-path)
- glam's quaternion order is x, y, z, w; a w-first source passed straight through turns the hand ([conventions](#conventions)).
- `PlanOptions::seeds` is 0: no trajectory optimization unless asked for ([trajectory optimization](docs/planning.md#trajectory-optimization-optional)).
- An obstacle's touches name links; what a problem's `holding` may touch is named with `Touch::held(hand)`. An upload numbers the held objects its touches name after the robot's links, in hand order, so a problem that holds one of them holds those named before it too, and one that holds an object they do not name holds every one they name; a task attaches its own object after its `holding`, so its object's touches go in its `support` ([holding objects](docs/robots.md#holding-objects)).
- `RobotOptions::limit_tolerance` clamps a start a little past its joint limits and forgives no contact: a start against what a hand holds needs the touching hand's links in `Held::touch_links` ([handing over](docs/planning.md#handing-over)).
- `holding` takes the device without the object: one already holding a `Held` in that hand is an `Error::Input` ([holding objects](docs/robots.md#holding-objects)).
- A held object's spheres reach past it by up to their tolerance (5 mm by default), and anything nearer reads as a contact: for a narrower gap, give a smaller tolerance in `Held::spheres` (a pick covers what it carries at the default), and leave room for where IK puts the hand (1 mm and 0.01 rad by default) ([holding objects](docs/robots.md#holding-objects)).
- A candidate's cost orders the plans that come back, not the order candidates are tried in: pass every candidate, those worth having first, with `enough` for how many plans will do ([costs](docs/planning.md#costs-and-how-many-will-do)).
- `grasps` returns poses in the object's frame; with a `floor`, pass the obstacle as it stands in the world ([tasks](docs/planning.md#picking-up-and-setting-down)).
- Open the gripper to a plan's opening before its transit, and follow its transit and move in on the robot relocked at the pick's `Held::locked` (its plan's `effect`), and a place's move away at the opening it let go at: the device for the robot as loaded sees the open fingers ([finger openings](docs/grasps.md#finger-openings)).
- `grasps_on` also closes on walls seen from one side (`SurfaceGraspOptions::shell`, on by default): those grasps come after the rest, `one_sided`, their `width()` the most the wall can be, and a cloud fused from several views needs `shell: None` ([walls seen from one side](docs/grasps.md#walls-seen-from-one-side)). Within each turn, grasps whose fingers meet the object before their patches come after the rest ([what comes back](docs/grasps.md#what-comes-back)).
- `grasps_on` checks the hand against the points with nothing to spare, and a planner's distance grids err toward collision: for worlds of grids, give `SurfaceGraspOptions::clearance` (2.5 mm suits grids a few millimeters fine), or a hand the points find clear is refused at its reach ([room a planner needs](docs/grasps.md#room-a-planner-needs)).
- A real depth camera reads points in mid-air along every edge: pass its depths through `image.filtered(&DepthFilter { noise, .. })`, with the camera's noise, before anything else reads them; a simulator's exact depth needs no filter ([readings between two surfaces](docs/perception.md#readings-between-two-surfaces)).
- `robot_mask` leaves out what a hand holds only where it is named (`holding`); an object in the hand that is not named reads as an obstacle ([masking the robot](docs/perception.md#masking-the-robot)).
- Beside the arm's or a shape's outline a camera reads points in mid-air, where fingers go. `mask.with_band(&device, &image, margin, pixels)` after `with_shapes` takes them. `pixels` is a fact of the camera (1 for sub-pixel disparity, half the window for block matching), not a knob ([shapes the caller holds](docs/perception.md#shapes-the-caller-holds)).
- A fused map keeps what it saw until a camera sees through it: tell it what the robot moved (`free` where it took something away, `clear` where something moved), and take `part` of what must be seen into, since under `Occlusion::Occupied` its grid walls in all no camera has seen ([what a caller knows](docs/perception.md#what-a-caller-knows-and-one-objects-part)).
- A map weighs each image as evidence, so an object put where cameras saw empty space takes up to three looks to fill it; a caller that acts on each look wants `map.with_weighing(Weighing::Latest)` ([fused maps](docs/perception.md#fused-maps)).
- `rests_on` sets the object straight down at the `rotation` given; nothing is tipped or slid into place. Flag every point it may lie on, give its true shape, and pass every rest to `place`. A rest narrower than the spot spacing is found about one place: pass `RestProblem::near` where you would have it ([rests](docs/placing.md#rests-on-what-cameras-see)).
- "Into" a container is `falls_into`, "on" is `rests_on`. Call the one the task asks for, not one and then the other. `falls_into` gives nothing for a tray, a plate or a table, nor over a support that stands beside the hollow ([letting go into a container](docs/placing.md#letting-go-into-a-container)).
- A task's world holds for all its steps unless `transit_world` or `depart_world` name others: what the hand may touch at the grasp, it may touch all the way from the start ([worlds](docs/planning.md#worlds-bodies-and-other-arms)).
- `TaskPlan::transit` is `None` for a task with `transit: false`, whose start is a seed and is not checked ([a program of tasks](docs/planning.md#a-program-of-tasks)).
- A turn checks what its object sweeps: name what it turns in or on in `Turn::support` (a cap's bottle, a lever's mount), or set `Turn::stays` where the world holds the part and its housing as one obstacle ([turning](docs/turning.md#turning-a-thing-about-an-axis)).
- With `RobotOptions::torque` on, a hold without `payload` weighs nothing: the arm keeps its own torque limits only. Torque limits cost time in every timing; a path along which gravity alone needs more than a joint has is `Error::Unsafe` when timed, not when planned ([torque limits](docs/planning.md#torque-limits)).
- `Robot::lower` and `upper` are ranges; continuous joints turn without limit and wrap ([kinematics](docs/robots.md#kinematics)).
- `Follower::tick` with `None` trusts the trajectory; on hardware, pass the measured state ([live motion](docs/planning.md#live-motion)).
- `FollowStatus::Stopping { contacts }` numbers obstacles as in the worlds of the tick the stop began at, on every tick of the stop: map them through those worlds, not the current ones ([live motion](docs/planning.md#live-motion)).
- A `Follower` keeps its trajectory's path by default; give it `keeps: Keeps::Goal` only for a trajectory from `plan`, never a tool path or a joined motion, which a replan leaves ([live motion](docs/planning.md#live-motion)).
