# Robots

`Robot::load(path, &RobotOptions)` loads a robot from URDF, MJCF or OpenUSD, builds its kinematic tree, and gives it a collision model of spheres, fitted to the links' geometry or loaded from a file you commit.

```rust,no_run
use batchplan::{CollisionModel, Error, Robot, RobotOptions};

fn main() -> Result<(), Error> {
    let options = RobotOptions {
        ee_links: vec!["tool0".into()], // the frame IK targets: one per hand
        ..Default::default()
    };
    let robot = Robot::load("assets/ur5e/ur_description/urdf/ur5e.urdf", &options)?;
    println!("{} joints: {:?}", robot.dof(), robot.joint_names());
    // Fitting spheres takes a few seconds; save the model and load it next time.
    robot.collision_model().save("ur5e_spheres.json")?;
    let fast = RobotOptions {
        collision_model: Some(CollisionModel::load("ur5e_spheres.json")?),
        ..options
    };
    let _same = Robot::load("assets/ur5e/ur_description/urdf/ur5e.urdf", &fast)?;
    Ok(())
}
```

## File formats

`Robot::load` picks a loader by extension.

- **URDF.** `package://` paths resolve through `RobotOptions::package_dirs`, then through the directories above the file. URDF 1.2's `acceleration` and `jerk` limits are read when present. `Robot::from_urdf(text, &options)` loads a URDF from its text, as ROS publishes it on `/robot_description`. With no file to start from, its `package://` paths resolve through `package_dirs` alone, and relative mesh paths are an error.
- **MJCF (`.xml`, `.mjcf`).** A native parser covers what kinematics and collision need: `<include>`, `<default>` classes and `childclass`, the compiler's angle units (degrees unless told otherwise), mesh directory and Euler sequence, every orientation form, bodies with several joints, `fromto`, and `<equality><joint>` as mimic joints with their full polynomial. A named `<site>` on a robot body is a frame `RobotOptions::ee_links` may name for a hand, as a tool center point: the site's pose in its body, and a link of the robot only when it is named (a body of the same name keeps the name). A site whose axes do not keep the hand's convention takes a frame of `RobotOptions::frames` on it ([hands](#several-arms-several-hands)). `<contact><exclude>` pairs of robot bodies are pairs of links that never collide, added to the collision model's as an SRDF's are: `robot.collision_model().ignores(a, b)` says whether a pair is, in either order, since the model stores each pair under one of its two links, and `ignored_pairs()` lists them once each. Body subtrees with a joint are the robot, free props included; jointless bodies and world geoms are the scene (see [`World::load`](perception.md#scenes)), but for mocap bodies, which with free props are the bodies a caller places ([`World::bodies`](perception.md#bodies-that-move)). MJCF has no velocity limits, so `RobotOptions::max_velocity` (2 rad/s) applies.
- **OpenUSD (`.usd`, `.usda`, `.usdc`, `.usdz`; cargo feature `usd`).** Built on the pure-Rust `openusd` crates (0.7.0, pinned).
  - UsdPhysics rigid bodies are links. The tree grows from the world over revolute, prismatic, spherical and fixed joints, using `localPos`/`localRot` on both sides; joints authored from child to parent are flipped.
  - Stage units (`metersPerUnit`, centimetres when unset) and Y-up stages are converted. Revolute limits and angular velocity limits are degrees.
  - Mimic joints come from `NewtonMimicAPI` or `PhysxMimicJointAPI`; collision geometry from `PhysicsCollisionAPI` prims, instanced ones included.
  - Ghost-link `Xform`s (such as an end-effector frame) become fixed frames. `RobotOptions::variants` selects variants the file leaves unselected.

## Kinematics

- **Joints.** Revolute, continuous, prismatic and fixed joints load directly. Planar, ball and floating joints (URDF `planar`/`floating`, MJCF `free`/`ball`, USD spherical joints) become chains of one-axis joints. Translations become `<joint>_x`, `_y` and `_z`, whose limits come from `RobotOptions::joint_limits`. Rotations become `_theta`, or `_rx`, `_ry` and `_rz` (intrinsic x-y-z angles, singular where `_ry` reaches ±90°).
- **Continuous joints** turn without limit: planning takes the short way round, and interpolation and distances wrap (RRT-Connect included). For any joint whose range spans more than a turn (the UR5e's ±2π), a goal is reached at whichever equivalent (a whole turn away) is nearest or free; see [Planning](planning.md#goals-a-turn-away).
- **Mimic joints** follow their leader by a polynomial of degree up to four (URDF and USD mimics are linear, MJCF joint equalities quartic). The leader's range and velocity limit shrink so that every mimic joint stays within its own limits.
- **Closed loops** (MJCF `connect`, USD joints that close a loop) are solved when loading. Each loop's passive joints follow its one actuated joint by quartics fitted to their static equilibrium: the least spring energy that closes the loop within their limits, which is what MuJoCo settles to without contact. MuJoCo Menagerie's Robotiq 2F-85 loads as one joint whose pads track MuJoCo's settled positions within 0.2 mm. A loop must have exactly one actuated joint and close within 0.5 mm.
- **Locked joints.** `RobotOptions::lock_joints` fixes joints at a value, such as a gripper's fingers, or a torso and head that a mobile manipulator plans without. A joint that follows another (a mimic) is locked through the one that leads it: lock the leader, and the follower may be named with it at the value the leader gives it, as both fingers of a coupled gripper at one opening; named alone, or at another value, it is an error that names the leader. `robot.relock(&joints)` holds them at new values, as when the torso has moved, taking the same names, and `device.with_robot(&relocked)` gives a device for it that compiles nothing and keeps the uploaded worlds. A fitted model ignores the pairs that never touch across sampled configurations of the joints that were free when it was fitted, so the model records the joints locked then and their values (`CollisionModel::locked_joints`): a robot loaded with it must lock them there, and `relock` leaves them. For joints that will move, fit the model with them free and load with it locked (`RobotOptions::collision_model`). Models saved before 0.8.0 have no record, so refit those.
- **Per-joint limits.** `RobotOptions::joint_limits` replaces any joint's position, velocity, acceleration or jerk limit by name (`JointLimits`, each optional, as in MoveIt's `joint_limits.yaml`), mimic joints included.
- **Slower limits.** `RobotOptions::velocity_scale`, `acceleration_scale` and `jerk_scale` (each in (0, 1], like MoveIt's scaling factors) scale every joint's limits when the robot loads. Planning, timing and checks keep to the scaled limits, so a robot slowed this way also replans mid-motion at its own pace. Scaling velocity by `s`, acceleration by `s²` and jerk by `s³` makes every motion `1/s` times as long.
- **What a hand can reach.** `robot.hand_reach(hand)` is an outer bound on the poses the hand can reach (`HandReach`), allowing every revolute joint a full turn; `None` for a chain with a prismatic or relockable joint, or fewer than two moving joints. `excludes(pose, &ik_options)` is true only where the pose lies beyond the bound by more than IK's position and rotation tolerances; for a tool's pose, `excludes_at(pose, tool, &ik_options)` takes the hand's IK-frame pose and the tool offset's position, where IK meets its tolerances and about which a turn within them swings the wrist. `solve_ik` does not try such a target ([inverse kinematics](planning.md#inverse-kinematics)). A pose it leaves open still needs IK.
- **Size.** Robots have no fixed size limit; a 40-joint, 41-link test robot with more than 128 spheres runs on both devices.

## Several arms, several hands

`Robot::assemble(&[Part], &RobotOptions)` makes one robot of several descriptions, such as two arms at a table. Each `Part` gives a description's path, a prefix for its link and joint names (`left_`, say) and the pose of its root link; the parts hang from one root link, `world`. Options name links and joints with their prefixes. `robot.parts()` lists the descriptions a robot came from, for a simulator to rebuild it.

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

A robot has one hand per entry of `ee_links`; with none given, its one hand is the link with the most actuated joints above it. `robot.ee_pose(&q, hand)` is a hand's pose, and `robot.hand_joints(hand)` the joints that move it. Joints are numbered breadth first, so two arms' joints interleave; `hand_joints` tells them apart. IK gives each hand a target or none (see [Planning](planning.md#inverse-kinematics)), and plans move every joint at once, so two arms arrive together.

A hand's fingers, `robot.finger_links(hand)`, are the links with spheres below its palm (the first link at or above its frame with spheres); they may touch what the hand grasps. Where a finger is part of the palm's link, as the SO-101's fixed jaw is part of `gripper_link`, name the hand's fingers, the palm among them: `RobotOptions::finger_links` maps a hand's `ee_links` entry to them. `robot.tip(hand)` is how far the hand's spheres reach past its frame along its z axis, the depth the fingertips go beyond a grasp. Along any direction `d` in the hand's frame the hand reaches the largest `dot(center, d) + radius` of `robot.hand_spheres(hand)`: with `d` the world's down in the hand's frame (`R⁻¹·(0, 0, −1)`, `R` the frame's rotation), a pitched or side-on hand's lowest point is its frame's height less that reach. The spheres are the hand the planner checks, as the locked joints hold the fingers, so relock them to the grasp's opening first, `robot.relock(gripper.locked_at(opening))`; where the collision model was fitted with the fingers locked, `relock` refuses to move them, and the opening loaded is the one to use. The spheres reach past the meshes by up to each link's `overhang`, so the point is at most that much below the meshes' lowest; where they leave a mesh uncovered, as under `SphereOptions::max_overhang`, the mesh reaches past them by up to the link's `gap` (both from `qualify`). An object the hand holds counts with spheres fitted as its `Held::spheres` says.

A hand's frame has its z axis out of the hand, along the fingers, and the fingers open along its y axis. Calls that grasp rely on it: grasps approach along z and retreat back along it (`grasps`, `pick`, `place`, `handover`), `tip` measures along it, and a `Gripper`'s jaws slide along y. `solve_ik`, `plan` and `follow` take a pose as a pose, whichever way the frame points. A description whose tool frame points another way, such as an MJCF `<site>` with x along the fingers, needs no edit: `RobotOptions::frames` adds named frames (`Frame { name, parent, pose }`), each fixed to a link, to a frame of the description or to another of them, for any format, and `ee_links` names one as a hand's frame. A frame turned a quarter turn about y from a site whose x runs along the fingers has its z along them. A frame is a link of the robot only where `ee_links` names it; its name may be no link's and no other frame's, and a parent named as both a body and a site is the body. Frames have no geometry, so a collision model fitted without them loads with them, and the other way round. `qualify` says which way the fingers point in each hand's frame ([qualifying a robot](#qualifying-a-robot)).

## Collision spheres

Planning checks the robot as a few dozen spheres against obstacles, which are exact primitives or distance grids. Spheres are what make thousands of configurations per millisecond possible on a GPU, as in cuRobo and VAMP.

- **Fitted spheres.** Without a collision model, spheres are fitted to each link's collision geometry by cuRobo's voxel method:
  1. Interior grid points become candidate spheres that touch the surface.
  2. A greedy cover picks the candidates that reach the most surface samples, each within the link's overhang beyond its radius. Samples no candidate reaches, on parts too thin for the grid, get candidates of their own: the largest sphere inside the geometry along the sample's inward normal that reaches it.
  3. A link `RobotOptions::sphere_tolerances` names keeps its tolerance: its cover is chosen at it and takes its spheres first. A search then finds one scale for the links not named, whose tolerance is `SphereOptions::tolerance`: the smallest at which their covers fit what the budget, below, leaves. To give the hands the budget first, name their links. A kept tolerance bounds the link's overhang at up to twice it, and halving a tolerance about doubles the spheres its link takes: the SO-101's jaws take 334 spheres at 2 mm, 693 at 1 mm and 1,408 at 0.5 mm. So name the links that need it, at the loosest tolerance the task allows. Where the named links' covers, with one sphere for each other link with geometry, take more than the budget, loading fails, one line per fact: how many spheres the named links take and which take the most; the budget at which the robot fits as asked, every other link at `SphereOptions::tolerance`; the least budget that loads at all, with one sphere for each other link, which then reaches far past its geometry; and that loosening a named tolerance or naming fewer links is the other way. Naming every link asks for all of them. On the SO-101 at 512 spheres, its links reach 6.3–9.1 mm past their geometry; with its jaws held to 2 mm, they take 334 spheres and reach 3.5–3.6 mm, and the rest of the arm, its tolerance scaled by 1.83, 9.7–12.7 mm (`links_given_a_tighter_tolerance_get_spheres_that_reach_less_far` fits both). At 256 spheres the jaws at 2 mm take more than the budget, and loading says so.
  4. Spheres grow until denser samples, one per 3 × 3 mm of surface (20,000 to 80,000 per link), lie inside them, so the model is conservative. A sphere would grow farther than twice its link's overhang only where the cover's samples lie far apart, so those dense samples join them and the search runs again. Where the budget reaches every tolerance, what it has left holds the spheres tighter: the least growth past each link's tolerance it affords, down to none. A stand's two boxes, 77 × 70 × 31 cm and 22 × 40 × 53 cm, held to 2 cm, reach 35.5, 24.1 and 20.0 mm at 384, 512 and 1,024 spheres (`a_budget_past_the_tolerances_holds_spheres_tighter` and `fitted_spheres_keep_each_links_tolerance_and_reach_less_as_the_budget_grows` fit them). Finding that growth takes a few more covers, so a fit at such a budget takes up to about three times as long: 0.13 s for the stand at 512 spheres, where the covers alone take 0.05 s, and 0.20 s for the Panda at 1,200, against 0.10 s.

  So no closed link's spheres reach farther than twice its tolerance at its own scale, 1 for a named link, and the scale falls as the budget grows: with the SO-101's jaws held to 2 mm, the rest of the arm reaches 12.7, 5.5 and 5.0 mm at 512, 1,024 and 2,048 spheres, and the jaws 3.6, 2.2 and 2.0 mm. Parts thinner than 0.1 mm, and vertices whose averaged normal leads out of the geometry both ways, get no candidates of their own and may reach a little farther: at 2,048 spheres the Panda's base reaches 5.18 mm against a 5 mm tolerance. The model's `source` records how far its spheres reach beyond the geometry, the largest of each link's reach over its own tolerance, and the scale: with 64 spheres, 3.0 cm on the UR5e and the Panda, 1.9 cm on the SO-101 and 1.2 cm on the 2F-85. Fresh surface samples land at most about a millimeter outside an arm's spheres at the default budget: 1.05 mm on the UR5e's forearm and 0.24 mm on the SO-101, as `qualify` reports each link's `gap`. Parts thinner than the grid (`SphereOptions::voxel_size`, 1 cm) get candidates of their own, but a finer grid gives them more.
- **The sphere budget.** `SphereOptions::budget` caps the robot's spheres (an object's, [below](#holding-objects), it does not). `None`, the default, derives it from the robot: six spheres for each link a joint moves that has collision geometry, and at least 64 for each hand (`RobotOptions::ee_links`; 64 for a robot of none). The floor is the 64 a single arm has always had, so each arm of a robot keeps at least what it fits with alone, and a robot with one hand and at most ten such links keeps 64 and fits the spheres it did before (the Panda, the UR5e, the SO-101 and the 2F-85, byte for byte). Six a link is the density those 64 give a seven-joint arm with a hand of three links, kept for robots of more: an arm carrying a hand of several links, as the UR5e with the 2F-85 (15 links, 90 spheres), gets more than 64, and two UR5e arms or two Pandas get 128. Links no joint moves, a base or a pedestal, are not counted, and share the budget all the same. `Some(n)` gives the budget outright; `qualify` reports what the robot got and whether it was derived (`Qualification::budget`). More spheres fit tighter and cost check time: two UR5e arms reach 31 mm past their meshes at 128 spheres where 64 reached 42, and CPU `evaluate` of 100,000 configurations takes 16.0 ms against 7.5; the UR5e with the 2F-85 reaches 31 mm where 33, and takes 17.4 ms against 12.1 ([numbers for every kind of call](benchmarks.md#fitting-collision-spheres)). Pairs the fit used to drop for overlapping at rest are checked, and plans change with them: the two UR5e arms solve 16 of 16 problems where 64 spheres solved 8, and the two Pandas 10 where 16. Raise the budget where `qualify` with `pair_meshes` shows pairs dropped for overlapping at rest that meet ([qualifying a robot](#qualifying-a-robot)), or where a link's overhang keeps the hand from what it must reach; save the fitted model so loading does not fit again.
- **A limit on overhang.** `SphereOptions::max_overhang` holds every sphere to that far past the geometry, whatever the budget: `Some(0.002)` to 2 mm, `Some(0.0)` inside it. Spheres are chosen as without it, and each radius is then cut back to its center's depth plus the limit. The budget is kept, so what it cannot cover within the limit is left outside the spheres, and an obstacle can reach that deep into a link unseen: `qualify` reports it as the link's `gap`, about what the spheres reach past the link without the limit, less the limit. Lower `tolerance` toward the limit and raise the budget until the gap is one you accept; a limit the fit already keeps changes nothing. A sphere's overhang is measured from how deep its center lies inside, so the geometry must be closed: a link whose mesh has open edges is refused with their count, and so is a link too thin for a center inside it under a limit of zero ([how depth is measured](architecture.md#collision-spheres)). A collision model given with the options is held to the limit as a fitted one is: a sphere that reaches farther is refused by its link and index, with how far it reaches. What a robot holds takes its own limit (`AttachedObject::spheres`, `Held::spheres`).
- **Collision-model files.** `robot.collision_model().save(path)` writes the spheres, self-collision buffers and ignored pairs as JSON, with the joints locked while fitting (`locked_joints`), which a robot loaded with it must lock at the same values. Commit it, tune it by hand if needed, and load it through `RobotOptions::collision_model`. `to_json` and `from_json` give and take the same text where no file goes. The repository's Panda uses cuRobo's hand-tuned spheres this way (`assets/franka/panda_collision.json`).
- **Self-collision pairs** follow MoveIt's setup assistant, which skips adjacent links, pairs whose spheres already overlap at the default configuration, and pairs whose meshes never touch across 10,000 random configurations (`SphereOptions::self_collision_samples`), or across 200,000 for a pair of links two hands move, as two arms' fingers, which meet only where both arms reach toward each other: on the oracle's two arms 10,000 left the hands' fingers unchecked against each other. `RobotOptions::srdf` adds the disabled pairs of a MoveIt SRDF, given as text, and an MJCF's `<contact><exclude>` pairs are added the same way.
- **Mounted robots.** Links that no joint moves (the base and anything fixed to it) are not checked against the world. They touch it the same way in every configuration, so a robot standing on its table is not in collision with it. They still collide with the robot's moving links. A moving link can touch the table in every configuration too, as the SO-101's shoulder turns just above its base: `world.add_always_touching(&robot)` finds such links by sampling, as MoveIt's setup assistant finds pairs that always collide, and lets each touch the obstacle it always touches.

How tight the spheres are is a trade-off you can measure: see [Spheres and meshes](benchmarks.md#spheres-and-meshes).

### Qualifying a robot

A robot that loads may still have spheres unfit to plan with. `robot.qualify(false)?` measures them against the geometry they cover. Per link with geometry and spheres (`LinkQualification`):

- `tolerance`: the tolerance its spheres were fitted to: its own where `RobotOptions::sphere_tolerances` names it, else `SphereOptions::tolerance` scaled up by what the budget left the links not named; `None` for a collision model's spheres;
- `overhang`: how far its spheres reach beyond the geometry, at most;
- `uncovered`: the share of its surface outside every sphere, from fresh samples: up to about 2% for fitted spheres, in slivers about a millimeter deep where links are held tight, and more where a hand-tuned model leaves gaps;
- `gap`: how far the farthest of that surface lies outside the spheres: how deep an obstacle can reach into the link unseen. Up to about a millimeter for spheres fitted to an arm's links and two or three on a stand's wide boxes (2.5 mm at the default budget), and what a limit on overhang costs where one is set (`SphereOptions::max_overhang`), which at zero leaves the whole surface outside;
- `thickness`: the geometry's thickest point, across; a link thinner than its overhang is mostly sphere.

`budget` is the sphere budget the robot was fitted within, `None` for a collision model given with the options: how many spheres (`SphereBudget::spheres`), and whether they were `derived` from the robot or given ([the sphere budget](#collision-spheres)).

`ignored` lists every pair of links the collision model never checks (`IgnoredPair`), as `CollisionModel::ignored_pairs` orders them, with why (`IgnoreReason`): `Adjacent`, `Srdf`, `Excluded` (an MJCF `<contact><exclude>`), `Model` (listed by a collision model given with the options), `Attached`, `OverlapAtDefault` (their spheres overlap at the default configuration) or `NeverColliding { samples }`. A contact between an ignored pair goes unseen. The last two rules decide on the spheres and on samples, as MoveIt's setup assistant and cuRobo do, and are not proof, and a list may be wrong: `robot.qualify(/* pair_meshes */ true)` also says, for each ignored pair but adjacent links and attached objects, what its meshes can do within the joint limits (`IgnoredPair::meshes`, a `PairMeshes`). A pair a model, an SRDF or a description lists that meets is information, not an error: their author may ignore it on purpose, as where the collision meshes overstate the links.

- `Apart`: branch and bound on the meshes' distance proves they cannot meet, nor one lie inside the other.
- `Meet { depth }`: they meet, `depth` deep at the deepest found, so at least that deep: the proof's own contact, a descent on their distance, the configurations of the joints between the two links on a grid fine enough that a step moves neither link more than half the depth measure's spacing (where that takes no more than 131,072 of them; else 131,072 drawn at random), then climbs from the deepest contacts. It is evidence, measured by how far any of one link's surface points (3 mm apart, at most 6,000 a link) lies inside the other, so a contact shallower than that spacing can read as none. On the UR5e URDF, `base_link_inertia` and `upper_arm_link` are ignored for overlapping at rest and meet up to 8.5 mm deep for shoulder lifts of 0.98 to 2.16 rad. The robot's checks miss such contacts. For a pair ignored for overlapping at rest, give the two links more spheres (a larger `SphereOptions::budget`, or tighter `RobotOptions::sphere_tolerances` for them) until their spheres no longer overlap there and the fit checks the pair; for one never seen colliding, raise `SphereOptions::self_collision_samples`; for either, load with `robot.collision_model()` less the pair in `self_collision_ignore` (`RobotOptions::collision_model`).
- `Undecided { distance }`: neither, with the least distance found.

It takes seconds for an arm, and longer for denser meshes and more pairs.

`tips` holds each hand's `tip`, and `finger_directions` which way each hand's fingers point in its frame, a unit vector measured from the robot: from where the hand is fixed to the arm (its palm's origin) to the middle of its fingers' spheres, `None` for a hand without fingers. A hand whose frame keeps the convention, z out of the hand, has z as its largest part, positive: the Panda's reads (0, 0, 1) to a thousandth, and a hand that grips with one moving jaw leans toward that jaw, since the reading takes in how far the fingers sit to one side (the SO-101's reads (-0.30, -0.01, 0.95)); one whose largest part is along another axis approaches its grasps along another axis than its fingers, and its `tip` measures something else, such as a camera bracket's reach. Give it a frame turned to fit ([hands](#several-arms-several-hands)) and qualify again. `massless` holds the links with geometry and no mass, and those whose mass the description leaves to a rule the loader does not follow: look at them before keeping torque limits ([torque limits](planning.md#torque-limits)). Check that the fingers' overhang and tip leave room to grasp the smallest object you will pick and to keep off what it stands on (see [Picking up and setting down](planning.md#picking-up-and-setting-down)); that no link the camera sees is uncovered; and, with `device.contacts`, that the default configuration and the SRDF's named states collide with nothing but what the world lets touch. `robot.spheres(&q)` places every sphere at a configuration, to draw them or mask the robot from a camera, and `robot.reach()` bounds how far they reach from the base in any configuration.

For an MJCF robot, `scripts/validate_mjcf.py model.xml --ee <site> ... --lock <joint>=<value> ...` checks the robot batchplan loads against MuJoCo's compile of the same file: link and hand-frame poses, the joints and their limits, that every `<contact><exclude>` pair is ignored, that every pair of bodies MuJoCo has in contact is listed by `device.contacts` (and how far apart the pairs it lists that MuJoCo does not are), that the spheres cover MuJoCo's own geometry, IK solutions and plans among boxes, each in MuJoCo. Its header says how to run it and what each check measures.

## Holding objects

`robot.attach(&AttachedObject)` follows MoveIt: the object becomes a frame fixed to a link that collides with the world and the rest of the robot, never with its link or `touch_links`; `detach` takes it off. Its spheres cover all of it within its tolerance (`AttachedObject::spheres`, `Held::spheres`; 5 mm by default), however many that takes: the budget caps only the robot's own spheres. For an object it only chooses whether boxes, spheres, capsules and thin cylinders are covered directly, cell by cell, where that takes no more spheres than the budget (64 where `None`) and than tiles of their surfaces, or by those tiles or a fit. Spheres, boxes, capsules and cylinders are covered from their geometry in microseconds to milliseconds. Anything else, as a cylinder no rings of spheres cover, is fitted, in tens of milliseconds, once per object and device. A smaller tolerance fits closer with more spheres, each checked wherever the object is ([numbers](benchmarks.md#spheres-for-what-a-hand-holds), [how](architecture.md#collision-spheres)). Its own limit on overhang (`max_overhang` in those options) holds its spheres back: a box, a cylinder or a capsule is still covered whole within the smaller of the limit and the tolerance unless the limit is zero, and anything else may be left partly outside them, as `qualify` measures; a shape without thickness is refused under a limit of zero. `device.with_robot(&held)` gives a device for the new robot that shares the old one's GPU or threads and uploaded worlds, so picking something up needs no new device or upload. Setting it down touches the surface it rests on: a world whose [`touch`](perception.md#allowed-contacts) lets the object's link touch the table, uploaded to the holding device. A robot that keeps torque limits carries what it holds as mass where it is given one (`AttachedObject::inertial`, `Held::payload`; [torque limits](planning.md#torque-limits)).

```rust,no_run
use batchplan::glam::Vec3;
use batchplan::{
    AttachedObject, Device, Error, Obstacle, Robot, RobotOptions, SphereOptions, World,
};

fn main() -> Result<(), Error> {
    let robot = Robot::load("assets/franka/franka_panda.urdf", &RobotOptions::default())?;
    let device = Device::cpu(&robot)?;
    let worlds = device.upload(&[World::default()])?;
    let held = robot.attach(&AttachedObject {
        name: "box".into(),
        link: "panda_hand".into(),
        shapes: vec![Obstacle::cuboid(
            Vec3::new(0.0, 0.0, 0.1),
            Vec3::splat(0.03),
        )],
        touch_links: vec!["panda_leftfinger".into(), "panda_rightfinger".into()],
        spheres: SphereOptions::default(),
        inertial: None,
    })?;
    let holding = device.with_robot(&held)?; // plans with the box, in the same `worlds`
    let _ = (holding, worlds);
    Ok(())
}
```

**What a problem holds.** `PlanProblem`, `IkProblem`, `ToolPath` and `Sequence` take `holding: Vec<Held>`, each a `Held` as a pick leaves it (`TaskPlan::held`): the hand, the object in its own frame and the grasp. An object in each hand is an entry each, so one hand keeps a pen while the other brings its cap, and every state is checked with both. One call takes problems holding nothing, different objects, or one object by different grasps, as the candidates a pick leaves each hold it by the grasp that got them through. It groups them by what they hold, runs each group as a batch of its own on a device holding it, in parallel, as `Held::attachment` attaches each (a part of the robot, `RobotPart::Held(hand)`), and gives the results in the problems' order, as each group's device alone would. Pass the device that holds none of them: a robot that already has one in that hand, or a hand in two holds, is an input error. Held objects are parts of the robot, checked against each other as any two are: where two of one `holding` must meet, either names the other, `RobotPart::Held(other.hand)`, in its `touch_links`. Worlds uploaded to the device serve every group, with the held objects touching nothing unless a world says what they may touch: `Touch::held(hand)` on an obstacle lets what that hand comes to hold touch it, as the table it is set down on. An upload numbers the held objects its touches name after the robot's own links, in hand order, so a problem that holds one of them holds those named before it too, and one that holds an object they do not name holds every one they name (an input error says which); problems holding nothing are checked as without them. So objects held by many grasps are set down in one call against one upload, each problem naming the world whose touches fit it. Each group is a batch of its own, so a GPU call pays its fixed cost once per group. A GPU device builds kernels for the robot holding something in a hand the first time a call holds one there, inside that call and its time budget; kernels are shared by robots of one shape, so warm up a device holding any object in each hand you will hold in, `device.with_robot(&robot.attach(&held.attachment(&robot)?)?)?.warmup()` (a hold by several hands, or one with touch links, has kernels of its own: below). A device keeps the spheres it fits to held objects (the latest 64), shared with the devices `with_robot` makes from it: fitting a cylinder or capsule takes milliseconds, and a call holding it would otherwise fit it again. It keeps too the robot and device it makes for each set of holds (the latest 16 sets), so a call that holds a set again, as a carry with a pen in one hand and its cap in the other does call after call, makes neither again; holds that differ only in the names and touches of what they hold share one. A hold's `locked` (the fingers where they closed) relocks the robot that holds it. A `Follower` carries holds through a live motion the same way (`FollowerOptions::holding`, [live motion](planning.md#live-motion)), and `device.contacts` lists what a configuration touches holding them, given per item ([contacts](planning.md#why-a-problem-failed)). A task (`pick`, `place`, `handover`, `turn`, `pull`) takes `holding` for what other hands carry through it, and refuses a hand that holds one; a call groups its tasks by what they hold as it groups problems, each task getting what it gets alone. It attaches its own object after them, so worlds that let that object touch obstacles (`Touch::held`) would number it before them: its `support` lets it touch what it rests on.

**Held by two hands.** `Held::also` names the other hands that hold the object too, each by its grasp (`Grip { hand, grasp }`, the hand's IK frame in the object's frame), as two arms carry a tray or a pot by its handles. The object stays fixed to `hand`, may touch the links of every hand that holds it, and is rigid between them, which every call that holds it keeps:

- **`solve_ik`:** a target for one of the hands places the others at their grasps. A target of its own for another of them must keep its pin (below), and is then taken as its grasp.
- **`plan`:** every state of the path keeps each hand at its grasp, as under a `HandConstraint` that pins it in `hand`'s frame ([constraints](planning.md#constraints-along-the-path), with a pin's floors: 2 mm along each axis of that frame, 0.02 rad of tilt and of twist). A pose goal for one hand is enough. A start, or a configuration given as the goal, with a hand off its grasp is an input error. The result's problems are as given.
- **`join` and a `Follower`:** blends and replans keep the hands at their grasps the same way, a blend at the states it is checked at ([the guarantee](planning.md#constraints-along-the-path)): between them it may stray past the pin by a fraction of a millimeter.
- **`follow`:** a path of one of the hands takes the others along, each kept where the start has it in that hand's frame, at every step and within the path's precisions between ([tool paths](planning.md#moving-the-hand-along-a-path)). The start must have them at their grasps, to what a pin allows, and the motion stops where one cannot keep up.
- **`pick` and `place`:** two hands pick an object up together by pairs of grasps (`Pick::also`), and set down what they hold together ([two hands](planning.md#two-hands)).
- **`handover`** passes what one hand holds, and refuses one held by two.

On a GPU, each set of hands that hold together has kernels of its own, built by the first call that holds so: warm up with that hold's own attachment, `device.with_robot(&robot.attach(&held.attachment(&robot)?)?)?.warmup()`.

Carrying it level is one more constraint, on `hand` (`tilt`). A hand that lets go leaves `also`; a hand that closes on what another holds joins it with the grasp it has then: with `object = robot.ee_pose(&q, held.hand).mul_pose(held.grasp.inverse())`, the grasp of hand `h` is `object.inverse().mul_pose(robot.ee_pose(&q, h))`.

**Other links that may touch it.** A hand that has let go still stands at the object, and a hold lets only the hands that hold it touch what is held. `Held::touch_links` names other parts of the robot that may (`RobotPart`: a link by name, as MoveIt's touch links do, or what another hand holds): that hand backs off with its links there, `touch_links: robot.hand_links(hand).into_iter().map(RobotPart::from).collect()`, on the hold (a `follow` or a `plan` holding it so), and a hand that works on what another holds is let touch it the same way. An object set on what another hand holds is a place's ([`Place::onto`](planning.md#onto-what-another-hand-holds)). It allows the contact and nothing more: those links are kept nowhere. A name that is no link of the robot is an input error. On a GPU a hold's touch links give it kernels of its own, as hands that hold together do: warm up with that hold's own attachment.

**An object of several shapes.** `Held::parts` lists the held object's other shapes, as the walls of a cap whose disk is `Held::object`, each placed in the object's frame, as a pick with `Pick::parts` leaves them ([an object of several shapes](planning.md#worlds-bodies-and-other-arms)). They are the object: what may touch it may touch them, a place sets them down with it (`TaskPlan::carried`, before what rides on it), the hand's fingers may touch them as it lets go, and what is set on the object (`Place::onto`) may touch them, where it may touch nothing that rides on it. They are fitted with spheres as what it carries is.

**What rides on it.** `Held::carries` lists what rides on the held object, set on or into it, as a lid on a pot a hand carries: each a shape placed in the object's frame. Every call that holds the object checks them with it, as shapes of its link (`Held::attachment` gives the object, then each in order): what may touch the object may touch them, the hands that hold it among them, and they touch it and one another freely. Each is covered by spheres of its own, fitted in its own frame by the hold's `spheres` and kept by the device as the object's are; attaching `Held::attachment` yourself fits the shapes together instead. The calls that make and end such holds:

- **A place onto what another hand holds** gives that hold carrying the object it set there (`TaskPlan::held`), in the support's frame where the plan sets it down ([onto what another hand holds](planning.md#onto-what-another-hand-holds)). Hold that from then on.
- **A place of a hold that carries** sets them down with it: the move away's world has each where it then stands, which no hand may touch, and `TaskPlan::carried` gives them in the world's frame, in order, to add to the world with `TaskPlan::placed`.
- **A handover** passes them on in the taker's hold; at the meeting they stand on the object, and no hand may touch them.
- **A robot mask** (`DepthImage::robot_mask`) leaves them out with the object.

`rests_on` and `falls_into` take a shape, not a hold: give them `Held::object`, and a held thing that carries others is rested as itself. A shape that is a distance grid or malformed is an input error.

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

Spheres only approximate the links. `MeshModel::try_new(&robot)` loads each link's collision meshes, and `clearance(&worlds, &item_world, &q)` measures a batch of configurations' world and self clearance on the meshes, as MoveIt checks a planning scene with FCL. It runs on the CPU, to check finished trajectories rather than inside planning:

- **Distances are exact** (parry3d's, found by branch and bound): about 110 µs per Panda configuration on an M4 Pro's 14 threads.
- **Meshes are surfaces**, as in FCL: a link entirely inside another closed mesh does not touch it.
- **Distance grids** hold no exact surface, so a link's clearance against one is the grid's distance at points covering its surface to within 5 mm, less 5 mm.
- Held objects are checked as part of the robot, and links no joint moves are skipped against the world, as in planning.

```rust,no_run
use batchplan::glam::Vec3;
use batchplan::{Error, MeshModel, Obstacle, Robot, RobotOptions, World, WorldId};

fn main() -> Result<(), Error> {
    let robot = Robot::load(
        "assets/ur5e/ur_description/urdf/ur5e.urdf",
        &RobotOptions::default(),
    )?;
    let meshes = MeshModel::try_new(&robot)?;
    let wall = Obstacle::cuboid(Vec3::new(1.0, 0.0, 0.4), Vec3::new(0.02, 0.5, 0.4));
    let worlds = vec![World::new(vec![wall])];
    let q = robot.default_q().to_vec(); // one configuration; pass a trajectory's samples to check it all
    let clear = meshes.clearance(&worlds, &[WorldId(0)], &q)?[0];
    println!(
        "{:.3} m from the wall, {:.3} m between links",
        clear.world, clear.self_collision
    );
    Ok(())
}
```

## Robots in this repository

`assets/` holds test robots with their licences ([assets/README.md](../assets/README.md)):
- URDF: the Franka Panda (with cuRobo's hand-tuned spheres), the UR5e, the SO-101 and the Robotiq 2F-85 (one actuated joint driving five mimic joints);
- MJCF: MuJoCo Menagerie's Panda, UR5e and 2F-85;
- USD: newton-assets' UR5e and 2F-85, a Franka converted from our URDF with NVIDIA's urdf-usd-converter, and handwritten fixtures for each UsdPhysics convention.
