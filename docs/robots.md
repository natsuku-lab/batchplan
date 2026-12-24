# Robots and devices

`Robot::load(path, &RobotOptions)` loads a robot from URDF, MJCF or OpenUSD and gives it a collision model of spheres, fitted to its links or loaded from a file you commit. A `Device` runs batched work for one robot: `Device::gpu` on Vulkan, Metal or DX12 through [wgpu](https://wgpu.rs), or `Device::cpu` on CPU threads. Choose a [device](#devices) and reuse it.

```rust,no_run
use batchplan::{CollisionModel, Device, Error, Robot, RobotOptions, World};

fn main() -> Result<(), Error> {
    let path = "assets/ur5e/ur_description/urdf/ur5e.urdf";
    let options = RobotOptions {
        ee_links: vec!["tool0".into()], // the frame IK targets: one per hand
        ..Default::default()
    };
    let robot = Robot::load(path, &options)?;
    println!("{} joints: {:?}", robot.dof(), robot.joint_names());
    // Spheres are fitted at load: save them, and load the same ones from then on.
    robot.collision_model().save("ur5e_spheres.json")?;
    let options = RobotOptions {
        collision_model: Some(CollisionModel::load("ur5e_spheres.json")?),
        ..options
    };
    let robot = Robot::load(path, &options)?;
    // One device per robot: the GPU where there is one, else the CPU.
    let device = Device::gpu(&robot).or_else(|_| Device::cpu(&robot))?;
    device.warmup()?;
    let _worlds = device.upload(&[World::default()])?; // once per scene, used by every call
    Ok(())
}
```

## File formats

`Robot::load` picks a loader by extension. `scripts/validate_mjcf.py` checks an MJCF robot as loaded against MuJoCo's compile of the same file ([qualifying a robot](#qualifying-a-robot)).

- **URDF.** `package://` paths resolve through `RobotOptions::package_dirs`, then the directories above the file; URDF 1.2's acceleration and jerk limits are read. `Robot::from_urdf(text, &options)` loads one from its text, as ROS publishes `/robot_description`.
- **MJCF (`.xml`, `.mjcf`).** What kinematics and collision need: includes, default classes, the compiler's settings, every orientation form, `fromto`, and joint equalities as mimic joints. A named `<site>` may be a hand's frame. `<contact><exclude>` pairs never collide, as an SRDF's pairs. Bodies with a joint in their subtree are the robot; the rest is the scene ([`World::load`](perception.md#scenes), [`World::bodies`](perception.md#bodies-that-move)). MJCF has no velocity limits: `RobotOptions::max_velocity` (2 rad/s) applies.
- **OpenUSD (`.usd`, `.usda`, `.usdc`, `.usdz`; feature `usd`).** UsdPhysics rigid bodies are links, joined by revolute, prismatic, spherical and fixed joints. Lengths are scaled by `metersPerUnit` (centimetres where the stage sets none) and Y-up stages turned Z-up; revolute limits and angular velocity limits are read in degrees. Colliders are `PhysicsCollisionAPI` prims, instanced ones included; the ghost `Xform`s URDF converters leave become fixed frames; mimic joints come from `NewtonMimicAPI` or `PhysxMimicJointAPI`. `RobotOptions::variants` selects variants the file leaves unselected.

## Kinematics

- **Joints.** Revolute, continuous, prismatic and fixed joints load as they are. Planar, ball and floating joints become chains of one-axis joints: translations `<joint>_x`, `_y` and `_z`, whose limits `RobotOptions::joint_limits` gives, and rotations `_theta`, or `_rx`, `_ry` and `_rz` (intrinsic x-y-z angles, singular where `_ry` reaches ±90°).
- **Continuous joints** turn without limit and wrap: check and clamp them with `Robot::bounds` and `Robot::within`, since `lower` and `upper` are ranges. A goal on a joint whose range spans more than a turn is reached at the nearest equivalent that is free ([goals a turn away](planning.md#goals-a-turn-away)).
- **Mimic joints** follow their leader by a polynomial (linear in URDF and USD, up to quartic in MJCF). The leader's range shrinks so that every follower keeps its own limits.
- **Closed loops** (MJCF `connect`, USD joints that close a loop) need exactly one actuated joint and must close within 0.5 mm. The passive joints follow it by quartics fitted to the loop's static equilibrium, where MuJoCo settles it without contact.
- **Locked joints.** `RobotOptions::lock_joints` fixes joints by name: a gripper's fingers, or a torso the arm plans without. A mimic joint is locked through its leader. `robot.relock(&joints)` holds them at new values, and `device.with_robot(&relocked)` gives its device, compiling nothing and keeping the uploaded worlds.
- **A model fitted with joints locked** drops the pairs that never meet at those values, so it records them (`CollisionModel::locked_joints`): a robot loaded with it must lock them there, and `relock` refuses to move them. For joints that will move, fit with them free, then load locked with that model.
- **Limits.** `RobotOptions::joint_limits` replaces any joint's position, velocity, acceleration or jerk limit by name, as MoveIt's `joint_limits.yaml` does. `velocity_scale`, `acceleration_scale` and `jerk_scale`, each in (0, 1], scale every joint's: scaling by `s`, `s²` and `s³` makes each motion `1/s` times as long, replans included.
- **Reach.** `robot.hand_reach(hand)` bounds the poses a hand can reach (`None` for a chain it cannot bound). `excludes(pose, &ik_options)`, or `excludes_at` for a tool, is true only for a pose beyond it, which `solve_ik` then does not try ([inverse kinematics](planning.md#inverse-kinematics)).
- **Size.** No fixed limit: a 40-joint, 41-link test robot with more than 128 spheres runs on both devices.

## Several arms, several hands

`Robot::assemble(&[Part], &RobotOptions)` makes one robot of several descriptions, each with a prefix for its names and the pose of its root. The parts hang from one root link, `world`, options name links and joints with their prefixes, and `robot.parts()` lists the parts for a simulator to rebuild the robot.

```rust,no_run
use batchplan::glam::{Quat, Vec3};
use batchplan::{Error, Part, Pose, Robot, RobotOptions};

fn main() -> Result<(), Error> {
    let arm = |prefix: &str, y: f32| Part {
        path: "assets/ur5e/ur_description/urdf/ur5e.urdf".into(),
        prefix: prefix.into(),
        base: Pose::new(Vec3::new(0.0, y, 0.0), Quat::IDENTITY),
    };
    let options = RobotOptions {
        ee_links: vec!["left_tool0".into(), "right_tool0".into()],
        ..Default::default()
    };
    let robot = Robot::assemble(&[arm("left_", 0.5), arm("right_", -0.5)], &options)?;
    assert_eq!((robot.dof(), robot.hands()), (12, 2));
    Ok(())
}
```

A robot has one hand per `ee_links` entry, `Hand(0)` first; with none given, its one hand is the link with the most actuated joints above it. Joints are numbered breadth first, so two arms' joints interleave: `robot.hand_joints(hand)` tells them apart. IK takes a target or none for each hand. A [plan](planning.md) gives one path for the whole robot, including arms that wait.

**A hand's frame** has z out of the hand, along the fingers, which close along y. `grasps`, `pick`, `place`, `handover` and `tip` rely on it; `solve_ik`, `plan` and `follow` take any pose. Where a description's tool frame points another way, as an MJCF site with x along the fingers, add a frame rather than edit the file: `RobotOptions::frames` takes `Frame { name, parent, pose }`, fixed to a link, a site or another frame, and `ee_links` names it. `qualify` says which way each hand's fingers point ([qualifying a robot](#qualifying-a-robot)).

**Fingers.** `robot.finger_links(hand)` are the links with spheres below the palm, which may touch what the hand grasps; `robot.hand_links(hand)` adds the palm. Where a finger is part of the palm's link, as the SO-101's fixed jaw, name the hand's fingers, palm included, in `RobotOptions::finger_links`. `robot.tip(hand)` is how far the spheres reach past the frame along z. How low a pitched hand reaches is the largest `dot(center, d) + radius` over `robot.hand_spheres(hand)`, with `d` the world's down in the hand's frame, on the robot relocked at the grasp's opening (`robot.relock(gripper.locked_at(opening))`).

## Collision spheres

Planning checks the robot as spheres against exact primitives and distance grids, which is what lets it check thousands of configurations a millisecond. Without a collision model, `Robot::load` fits spheres to each link's geometry by cuRobo's voxel method and grows them until dense surface samples lie inside, so the model errs toward collision ([the method](https://docs.rs/batchplan/latest/batchplan/spheres/)). What a caller chooses:

| Choice | Default | Change it when |
|---|---|---|
| `SphereOptions::budget` | six for each link a joint moves that has geometry, and at least 64 for each hand: 64 for one hand of at most ten such links | `qualify` shows pairs dropped for overlapping at rest that meet, or overhang keeps a hand from its work |
| `RobotOptions::sphere_tolerances` | every link at `SphereOptions::tolerance`, scaled to fit the budget | the fingers' overhang matters beside the smallest object: name the hand's links, which then take the budget first |
| `SphereOptions::max_overhang` | none | no sphere may pass the geometry by more: what the budget cannot cover is left outside, as `qualify`'s `gap` |
| `RobotOptions::collision_model` | fit at load | once fitted: save `robot.collision_model()` and load it, so every run has the same spheres |

More spheres fit tighter and cost check time. Two UR5e arms reach 31 mm past their meshes at 128 spheres where 64 reached 42, and CPU `evaluate` of 100,000 configurations takes 16.0 ms against 7.5 on the Ryzen AI Max+ 395; at 128 they solve 16 of 16 problems where 64 solved 8, and two Pandas 10 where 16 ([every call](benchmarks.md#fitting-collision-spheres)). A named tolerance holds its link's overhang to twice it, and a tighter one takes the link more spheres: name only the links that need it, at the loosest tolerance the task allows.

A budget too small for the named links fails the load, giving the budget at which the robot fits as asked and the least that loads at all.

- **Collision-model files.** `save` writes the spheres, self-collision buffers, ignored pairs and the joints locked while fitting as JSON (`to_json` and `from_json` without a file). Commit it, and tune it by hand if needed: the repository's Panda uses cuRobo's hand-tuned spheres (`assets/franka/panda_collision.json`).
- **Self-collision pairs** drop adjacent links, pairs overlapping at rest, and pairs proven apart in geometry over joint limits (undecided pairs stay checked). `RobotOptions::srdf` and MJCF `<contact><exclude>` add disabled pairs.
- **Mounted robots.** Links no joint moves are not checked against the world, so a robot standing on its table does not collide with it. A moving link that touches the table in every configuration, as the SO-101's shoulder, needs a touch: `world.add_always_touching(&robot)` adds one for each such link.

Spheres against meshes, measured: [Spheres and meshes](benchmarks.md#spheres-and-meshes).

### Qualifying a robot

A robot that loads may still have spheres unfit to plan with. `robot.qualify(false)?` measures them against the geometry they cover (each field is in the [API](api.md)):

| Reading | Look for |
|---|---|
| Per link: `overhang`, `gap`, `uncovered`, `tolerance`, `thickness` | fingers whose overhang is a large part of the smallest object you grasp; a link a camera sees left uncovered; a `gap`, how deep an obstacle reaches into the link unseen, you do not accept |
| `budget` | how many spheres the robot got, and whether derived or given |
| `ignored` | every pair of links never checked, with why (`IgnoreReason`) |
| `tips`, `finger_directions` | each hand's fingers mostly along +z of its frame (a one-jawed hand leans toward its jaw); another axis largest means grasps approach along it: add a turned frame |
| `massless` | links with geometry and no mass, before keeping torque limits ([torque limits](planning.md#torque-limits)) |

`OverlapAtDefault` (spheres) and caller lists may still omit pairs that meet; `NeverColliding` pairs are proven apart over joint limits. `robot.qualify(true)` (seconds for an arm) says what each ignored pair's meshes can do within the joint limits (`PairMeshes`): `Apart`, proved; `Meet { depth }`, they collide at least that deep and the robot's checks miss it; or `Undecided`. On the UR5e URDF, `base_link_inertia` and `upper_arm_link` are ignored for overlapping at rest and meet 6 to 11 mm deep (`a_pair_ignored_for_overlapping_at_rest_is_reported_meeting`). For a pair that meets:

- `OverlapAtDefault`: more spheres for the two links (a larger budget, or tolerances for them) until they no longer overlap at rest;
- otherwise: load with `robot.collision_model()` less the pair in `self_collision_ignore`.

A pair that a model, an SRDF or a description lists may meet on purpose, where its author judged the meshes overstate the links. Then check with `device.contacts` that the default configuration and the SRDF's named states touch nothing the world does not allow. For an MJCF robot, `scripts/validate_mjcf.py model.xml --ee <site> ... --lock <joint>=<value> ...` checks the loaded robot against MuJoCo (poses, joints and limits, excluded pairs, contacts, the spheres' cover, IK and plans); its header says how.

## Holding objects

What a hand holds is part of the robot while it holds it. A problem's `holding` lists it as `Held`s, as a pick leaves them (`TaskPlan::effect`): the hand, the object in its own frame and the grasp. `solve_ik`, `plan`, `follow`, `join`, the tasks, a `Follower` (`FollowerOptions::holding`) and `device.contacts` check every state with it; an object in each hand is an entry each, so one hand keeps a pen while the other brings its cap. For what stays fixed to the robot, as a tool, `robot.attach(&AttachedObject)` gives a new robot, and `device.with_robot(&attached)` its device, sharing the threads and the uploaded worlds.

- **One call, many holds.** Problems may hold nothing, different objects, or one object by different grasps, as a pick's candidates do. The call groups them by what they hold and answers each as its group alone would; each group is a batch of its own, so a GPU pays its fixed cost once per group. Pass the device that holds none of them.
- **What a held object may touch.** Only the hands that hold it, unless a world or the hold says more. `Touch::held(hand)` on an obstacle lets what that hand holds touch it, as the table it is set down on ([allowed contacts](perception.md#allowed-contacts)); a problem holding one object that a world's touches name holds those named for earlier hands too, as the input error says. `Held::touch_links` names other parts of the robot: the links of a hand that let go and backs off (`robot.hand_links(hand)`), or what another hand holds (`RobotPart::Held(other)`) where two held objects must meet.
- **Spheres.** A held object is covered within `Held::spheres`' tolerance (5 mm by default), however many spheres that takes, and anything nearer reads as a contact: give a smaller tolerance for a narrower gap ([numbers](benchmarks.md#spheres-for-what-a-hand-holds)). Spheres, boxes, capsules and thin or slender cylinders are covered from their geometry where the budget allows; other shapes, stout cylinders among them, are fitted once per object, and the device keeps the latest 64 fits and 16 sets of holds.
- **Fingers and mass.** `Held::locked`, the fingers where they closed, relocks the robot that holds it. A robot that keeps torque limits carries the hold's `payload` as mass ([torque limits](planning.md#torque-limits)).
- **Tasks.** `pick`, `place`, `handover` and `articulate` take `holding` for what other hands carry through them, and refuse a hand that holds one. A task attaches its own object after them, so that object's touches go in its `support`.
- **On a GPU** the first call holding in a hand builds that robot's kernels, inside its time budget. Robots that differ only in what they hold share them: warm each hand you will hold in, `device.with_robot(&robot.attach(&held.attachment(&robot)?)?)?.warmup()?`. A hold by several hands, or with touch links, has kernels of its own: warm it the same way.

**Held by two hands.** `Held::also` names other hands that hold the object, each by its grasp (`Grip`), as two arms carry a tray. Every call keeps each hand at its grasp, as its rustdoc says: one hand's pose goal places the others, `follow` takes them along, two hands pick and place by pairs of grasps ([two hands](tasks.md#two-hands)), and `handover` refuses such a hold.

Carry it level with a `tilt` constraint on `hand`. A hand that closes on what another holds joins with the grasp it has then: with `object = robot.ee_pose(&q, held.hand).mul_pose(held.grasp.inverse())`, hand `h`'s grasp is `object.inverse().mul_pose(robot.ee_pose(&q, h))`.

**Several shapes, and what rides on it.** `Held::parts` are the object's other shapes, as a cap's walls ([an object of several shapes](tasks.md#worlds-bodies-and-other-arms)), and `Held::carries` what rides on it, as a lid on a carried pot: each in the object's frame, checked with it, and free to touch it. A place onto what another hand holds (`Place::onto`) gives that hold carrying what it set there; a place of a hold that carries sets them down with it (`Placed::carried`); a handover passes them on; a robot mask leaves them out with the object. `rests_on` and `falls_into` take `Held::object` alone.

```rust,no_run
use batchplan::glam::Vec3;
use batchplan::{
    Device, Error, Goal, Grip, Hand, Held, Obstacle, PlanProblem, PlanResult, Pose, Worlds,
};

/// Carries a bar that hand 0 holds by `left` and hand 1 by `right` to where hand 0 is at `goal`.
fn carry(
    device: &Device,
    worlds: &Worlds,
    start: &[f32],
    (left, right): (Pose, Pose),
    goal: Pose,
) -> Result<PlanResult, Error> {
    let bar = Held {
        hand: Hand(0),
        object: Obstacle::cuboid(Vec3::ZERO, Vec3::new(0.015, 0.16, 0.015)),
        grasp: left,
        also: vec![Grip { hand: Hand(1), grasp: right }],
        touch_links: vec![],
        locked: Default::default(),
        spheres: Default::default(),
        parts: vec![],
        carries: vec![],
        payload: None,
    };
    // Hand 0's goal pose alone: hand 1 follows from its grasp, and the path keeps it there.
    let carry = PlanProblem {
        holding: vec![bar],
        ..PlanProblem::new(start, Goal::Poses(vec![Some(goal), None]))
    };
    batchplan::plan(device, worlds, &[carry], &Default::default())
}
```

## Checking against meshes

Spheres approximate the links. `MeshModel::try_new(&robot)` loads each link's collision meshes, and `clearance(&worlds, &item_world, &q)` measures configurations' world and self clearance on them with exact distances, as MoveIt checks a scene with FCL. It runs on the CPU: check finished trajectories with it, not a search. Meshes are surfaces, so a link wholly inside a closed mesh does not touch it; against a distance grid, a link's clearance is the grid's distance at points within 5 mm of its surface, less 5 mm.

A plan that touches an obstacle on the meshes can be planned again with more clearance. Check the
start and the goal first: where one of them touches, no path between them clears the meshes.

```rust,no_run
use batchplan::glam::Vec3;
use batchplan::{
    Device, Error, MeshModel, Obstacle, PlanOptions, PlanProblem, Robot, RobotOptions, Timing,
    Trajectory, World, WorldId, Worlds,
};

/// Whether every one of the configurations `q` is clear in `world` on the meshes.
fn clear(
    meshes: &MeshModel,
    worlds: &Worlds,
    world: WorldId,
    q: &[f32],
    dof: usize,
) -> Result<bool, Error> {
    let near = meshes.clearance(worlds, &vec![world; q.len() / dof], q)?;
    Ok(near.iter().all(|c| c.world > 0.0 && c.self_collision > 0.0))
}

/// A motion from `start` to `goal` that is clear on the meshes; `None` where four plans find none.
fn plan_on_meshes(
    device: &Device,
    meshes: &MeshModel,
    worlds: &Worlds,
    start: &[f32],
    goal: &[f32],
) -> Result<Option<Trajectory>, Error> {
    let robot = device.robot();
    let world = WorldId(0);
    if !clear(meshes, worlds, world, &[start, goal].concat(), robot.dof())? {
        return Ok(None);
    }
    let problem = PlanProblem::new(start.to_vec(), goal.to_vec());
    for round in 1..=4u8 {
        let mut options = PlanOptions {
            rng_seed: round.into(),
            ..Default::default()
        };
        options.clearance *= f32::from(round);
        let plans = batchplan::plan(device, worlds, std::slice::from_ref(&problem), &options)?;
        let Ok(plan) = plans.at(0) else { continue };
        let motion = match plan.trajectory {
            Some(motion) => motion.clone(),
            None => Trajectory::time(robot, plan.path, &Timing::default())?,
        };
        // 32 samples a span: at 100 Hz a few grazes pass between the samples.
        let q = motion.sample(32.0 / motion.knot_interval)?.positions;
        if clear(meshes, worlds, world, &q, robot.dof())? {
            return Ok(Some(motion));
        }
    }
    Ok(None)
}

fn main() -> Result<(), Error> {
    let robot = Robot::load(
        "assets/ur5e/ur_description/urdf/ur5e.urdf",
        &RobotOptions::default(),
    )?;
    let meshes = MeshModel::try_new(&robot)?;
    let device = Device::cpu(&robot)?;
    let wall = Obstacle::cuboid(Vec3::new(1.0, 0.0, 0.4), Vec3::new(0.02, 0.5, 0.4));
    let worlds = device.upload(&[World::new(vec![wall])])?;
    let start = robot.default_q();
    let mut goal = start.to_vec();
    goal[0] += 1.0;

    let near = meshes.clearance(&worlds, &[WorldId(0)], start)?[0];
    println!(
        "start: {:.3} m from the wall, {:.3} m between links",
        near.world, near.self_collision
    );
    match plan_on_meshes(&device, &meshes, &worlds, start, &goal)? {
        Some(motion) => println!("clear on the meshes, {:.2} s", motion.duration()),
        None => println!("no plan clears the meshes"),
    }
    Ok(())
}
```

On the benchmark's Panda problems most of the plans that touch have a start or goal that does, and
one more plan at twice the clearance clears most of the others
([measured](benchmarks.md#spheres-and-meshes)). `PlanOptions::clearance` is kept from the world
alone: where two of the robot's own links touch, only the new `rng_seed` can help. The check takes
far longer than the plan, so make it on the motions you will run.

## Devices

Both devices run the same calls and agree within numerical tolerance. Rounding can change IK solutions, plans to poses and optimized trajectory costs. A depth voxel whose centre projects at a pixel boundary can fall in either pixel. Planning searches run on CPU threads on either device; a GPU wins on trajectory optimization, distance grids and large batches of IK seeds, how large depending on the GPU and the CPU beside it, and the CPU device on fewer problems a call, since each GPU call has a fixed cost ([Batches and the GPU](../README.md#batches-and-the-gpu)). `Device::cpu_threads(&robot, n)` runs on `n` threads it owns. Every batch is validated before either device sees it, so malformed input is an `Err` on both.

### Make once, warm up, reuse

Make one device per robot, upload each scene once, and reuse both: never make a robot or a device in a control loop. A GPU device compiles its main kernels when it is made, and the rest the first time each is needed: the grid collision kernels on the first upload that holds a grid, the constraint kernels, IK at a tool offset, grid building. `device.warmup()?` builds them all and runs one small call of each kind: call it before timing anything, then warm up with a batch the size you will time.

`device.with_robot(&other)` shares the threads and the uploaded worlds, and the kernels too for a robot of the same shape (relocked joints); a robot of another shape builds its own, so warm it as well.

A call that holds builds that robot's kernels the first time ([holding objects](#holding-objects) says how to warm them). A place onto what another hand holds (`Place::onto`) runs on three robots, so warm all three: the robot holding the support (attach `onto.attachment`), holding the object as well, and the same with the object let touch the support (its `touch_links` naming `RobotPart::Held(onto.hand)`). Unwarmed, the first such place spends seconds building them inside its planning time.

### Which GPUs

The kernels need only core features: 32-bit floats, no float atomics or extensions. Where a Metal or Vulkan adapter supports full power-of-two subgroups of 8 to 64 threads (verified at device creation), the kernels use subgroup operations for lane and workgroup reductions and fall back to workgroup memory elsewhere (DX12 included). Any Vulkan, Metal or DX12 adapter with 12 storage buffers per shader stage and 64-wide workgroups should work. `Device::gpu` skips adapters that fall short, naming what each lacks, and skips software renderers (llvmpipe, SwiftShader, WARP), on which `Device::cpu` is faster: on a Raspberry Pi 5's four cores the 512-problem `bench` solved 507 problems a second on llvmpipe and 1,772 on the CPU device ([benchmarks](benchmarks.md#on-a-raspberry-pi-5)). `Device::gpu_named(&robot, name)` takes an adapter by name. On DX12, put DXC (`dxcompiler.dll`) on the path: without it wgpu falls back to FXC, which compiles far slower, and whose kernels returned a grasp half a metre off on the software renderer (WARP).

| Adapter | Status |
|---|---|
| AMD Radeon 8060S, Mesa RADV (Vulkan), Ubuntu 26.04 | Verified: all tests pass |
| Apple M4 Pro (Metal), macOS | Verified: all tests pass |
| NVIDIA GeForce RTX 4090, driver 595.112.07 (Vulkan), Ubuntu 22.04 | Grid trajectory and guarded clearance tests pass. Concurrent device destruction can stall in the driver. |
| NVIDIA Tesla T4, driver 595.91 (Vulkan), Ubuntu 24.04 | Verified at an early version; not rerun |
| Mesa llvmpipe (Vulkan on the CPU) | Verified in CI, by name; `Device::gpu` leaves it out |
| Other NVIDIA cards and Jetson, Intel, DX12 on Windows | Untested |
| DX12's software renderer (WARP) | Not used unless named: on four cores it had not finished one pick after 82 minutes |

### Embedding in a control process

batchplan can run inside a robot's controller process, beside a fixed-rate loop:

- **CPU-only builds.** `default-features = false` drops the `gpu` and `plan` features, leaving kinematics, inverse dynamics (`Robot::torque`, `torque_into`), trajectory sampling and braking (`Trajectory::at`, `stop`) and CPU collision checks (`Device::evaluate`, `contacts`); add `features = ["plan"]` for a planner without wgpu. CI builds both for `aarch64-unknown-linux-gnu`.
- **Threads you own.** `Device::cpu_threads(&robot, n)` runs every batch on its `n` workers, and batches too small to hand over on the calling thread, never on rayon's global pool. Loading a robot that fits spheres and building mesh grids run on the current rayon pool, and `Robot::attach` fits on it, or on the calling thread outside one: call them inside your pool's `install` to keep them there.
- **Time budgets.** `PlanOptions::time_budget` returns the valid paths found within it ([Planning](planning.md#time-budgets-and-determinism)).
- **Allocation-free ticks.** `trajectory.at(t, &mut state)` and `robot.torque_into(&state, &mut effort)` allocate nothing.
- **Typed errors.** Every public function returns `batchplan::Error`, whose kind a host acts on: `Input`, `Load`, `Gpu`, `Threads`, `Unsafe` (a trajectory past a limit) or `Write`.

`cargo run --release --example control_loop -- 10` runs them together for ten seconds, shaped like a ros2_control controller: a planner thread on a two-thread CPU device plans reaches under a 500 ms budget and hands each checked trajectory to a 50 Hz loop through a latest-value slot.

## Robots in this repository

`assets/` holds test robots with their licences ([assets/README.md](../assets/README.md)):
- URDF: the Franka Panda (with cuRobo's hand-tuned spheres), the UR5e, the SO-101 and the Robotiq 2F-85 (one actuated joint driving five mimic joints);
- MJCF: MuJoCo Menagerie's Panda, UR5e and 2F-85;
- USD: newton-assets' UR5e and 2F-85, a Franka converted from the URDF with NVIDIA's urdf-usd-converter, and handwritten fixtures for each UsdPhysics convention.
