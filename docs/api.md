# API

Everything a program uses, by task, as its rustdoc's first sentence: written by `scripts/api.py`
from the library's documentation, so edit the doc comment, not this page. Names are in
`batchplan::*` unless a module is shown. [docs.rs](https://docs.rs/batchplan) has every signature
and field; the guide named under each heading explains the behaviour.

Every batched call has the same shape: a `Device`, the `Worlds` uploaded to it, a slice of problems
that each name their world by index, and an options struct whose `Default` is a good start. Results
keep the problems they answer: `best(problem)` gives one problem's answer, and `solved()` yields
each solved problem with its index and answer.

Options and problems are built with struct update syntax (`..Default::default()`,
`..PlanProblem::new(..)`). Results, `Trajectory` and the enums that may grow are
`#[non_exhaustive]`: read their fields, and give a `match` on them a wildcard arm.

## Robots

Guide: [robots.md](robots.md).

| | |
|---|---|
| `CollisionModel` | A robot's collision spheres and self-collision settings, keyed by link name. Fields: `source`, `spheres`, `self_collision_buffer`, `self_collision_ignore`, `locked_joints`. |
| `CollisionModel::load(path)` | Reads a model written by `CollisionModel::save`. |
| `CollisionModel::save(path)` | Writes the model as JSON, to commit and hand-tune. |
| `CollisionModel::to_json()` | The model as the JSON text `CollisionModel::save` writes, to send where no file goes. |
| `CollisionModel::from_json(text)` | The model in JSON text, as `CollisionModel::to_json` and `CollisionModel::save` write it. |
| `CollisionModel::assemble(parts)` | The model of a robot made with `Robot::assemble`, from each part's own model and the prefix its names take: two arms fitted once share one model. |
| `CollisionModel::ignores(a, b)` | Whether links `a` and `b` are never checked against each other, in either order: `self_collision_ignore` stores the pair under one of them. |
| `CollisionModel::ignored_pairs()` | Every pair of links never checked against each other, once each, its names in order, the pairs sorted. |
| `JointLimits` | Limits replacing a joint's own: its description's, or the defaults in `RobotOptions` where the description gives none. Fields: `position`, `velocity`, `acceleration`, `jerk`, `torque`. |
| `RobotOptions` | How `Robot::load` and `Robot::assemble` build a robot from its description. Fields: `base_link`, `ee_links`, `frames`, `finger_links`, `default_q`, `lock_joints`, `joint_limits`, `package_dirs`, `collision_model`, `spheres`, `sphere_tolerances`, `srdf`, `variants`, `max_velocity`, `max_acceleration`, `max_jerk`, `velocity_scale`, `acceleration_scale`, `jerk_scale`, `torque`. |
| `Robot` | A robot's kinematic tree and collision-sphere model. |
| `Robot::load(path, o)` | Loads a robot from URDF, MJCF (`.xml`, `.mjcf`) or OpenUSD (`.usd*`, feature `usd`). |
| `Robot::from_urdf(urdf, o)` | Loads a robot from a URDF's text, as ROS publishes it on `/robot_description`. |
| `Robot::assemble(parts, o)` | A robot made of several descriptions, such as two arms at a table: each part's link and joint names get its prefix, its root link is fixed at its base, and the parts hang from one root link, `world`. |
| `Robot::parts()` | The descriptions the robot was loaded from: one for `Robot::load`, its parts for `Robot::assemble`. |
| `Robot::attach(object)` | This robot holding `object`, fixed to one of its links (`Robot::detach` lets go). Guide: [holding objects](robots.md#holding-objects). |
| `Robot::detach(name)` | This robot without the attached object `name`. |
| `Robot::relock(joints)` | This robot with joints it was loaded with locked (`RobotOptions::lock_joints`) held at new values, as a torso that has moved: the links they carry move, and nothing else changes, as if loaded there with the same collision model. Guide: [kinematics](robots.md#kinematics). |
| `Robot::name()` | The robot name from its description. |
| `Robot::dof()` | The number of actuated joints: the length of every configuration. |
| `Robot::joint_names()` | The actuated joints' names, in the order configurations hold them. |
| `Robot::link_names()` | Every link of the robot, by name, in tree order. |
| `Robot::lower()` | Each joint's lower position limit (radians, or meters for prismatic joints). |
| `Robot::upper()` | Each joint's upper position limit. |
| `Robot::continuous()` | Which joints are continuous: they turn without limit and their values wrap every 2π. |
| `Robot::max_velocity()` | Each joint's velocity limit (per second), with `RobotOptions::velocity_scale` applied. |
| `Robot::max_acceleration()` | Each joint's acceleration limit, with `RobotOptions::acceleration_scale` applied. |
| `Robot::max_jerk()` | Each joint's jerk limit, with `RobotOptions::jerk_scale` applied. |
| `Robot::default_q()` | The configuration plans start from by default and IK's first seed starts at. |
| `Robot::collision_model()` | The collision spheres in use, generated or as given. |
| `Robot::hands()` | The number of hands: IK target frames (`RobotOptions::ee_links`). |
| `Robot::ee_pose(q, hand)` | World pose of hand `hand`'s IK target frame at configuration `q`. |
| `Robot::hand_reach(hand)` | An outer bound for hand `hand`'s IK targets. |
| `Robot::hand_joints(hand)` | The joints that move hand `hand`, root first: the actuated joints of its chain (a mimic joint counts as its leader). |
| `Robot::hand_links(hand)` | Names of the links of hand `hand`, for `Touch`: the first link at or above its frame that has collision spheres (the Panda's `panda_hand`, above its tool frame) and every link below that one, its fingers and any object it holds, with the fingers `RobotOptions::finger_links` names. |
| `Robot::finger_links(hand)` | Names of the links hand `hand` grips with: those `RobotOptions::finger_links` names for it, or else the links below the first of `Robot::hand_links` that have collision spheres, its fingers (and any object it holds) without its palm. |
| `Robot::link_pose(q, link)` | World pose of the named link at configuration `q`. |
| `Robot::tip(hand)` | How far hand `hand`'s spheres reach past its IK frame along the frame's z axis at the default configuration (meters): how much deeper than a grasp the fingertips go, for `ShapeGraspOptions::tip`. |
| `Robot::qualify(o)` | How well the collision spheres fit the robot's geometry, link by link, how far each hand's reach past its frame, which way its fingers point in it, and the pairs of links never checked and why: what to check before planning with a new robot or a hand-tuned collision model (`Qualification`). Guide: [qualifying a robot](robots.md#qualifying-a-robot). |
| `Robot::gripper(hand, calibration)` | Hand `hand` as a parallel-jaw gripper (`Gripper`) with the widths, finger joints and friction a caller measured of it, for every call that grasps with it. Guide: [the gripper](grasps.md#the-gripper). |
| `Robot::hand_spheres(hand)` | Hand `hand`'s collision spheres at the default configuration, in its IK frame: its palm's and its fingers', as the locked joints hold them, and those of any object it holds (`Robot::hand_links`). |
| `Robot::spheres(q)` | Every collision sphere at configuration `q`, in the robot's frame, as `[x, y, z, radius]`, link by link: what the world is checked against, to mask the robot out of a camera's view or draw it. |
| `Robot::reach()` | How far from the origin of its frame the robot reaches (meters): a bound on its collision spheres' farthest points over every configuration within the joint limits, to leave out what a camera sees beyond it. |
| `Robot::breach(constraints, q)` | Why configuration `q` breaks `constraints`, if it does: the constraint, the bound and by how much, in words. |
| `Robot::torque_limits()` | Each joint's least and greatest torque (force, for a prismatic joint), N m or N: its description's or `JointLimits::torque`; infinite where there is none. Guide: [torque limits](planning.md#torque-limits). |
| `Robot::torque_into(state, out)` | Writes the torques (forces, for prismatic joints) that move the robot through `state`'s position at its velocities and accelerations, under the gravity of `RobotOptions::torque`, into `out`: its inverse dynamics by the recursive Newton-Euler algorithm, with each joint's armature. |
| `Robot::torque(state)` | The torques (forces, for prismatic joints) that move the robot through `state`'s position at its velocities and accelerations, under the gravity of `RobotOptions::torque`: its inverse dynamics, by the recursive Newton-Euler algorithm, with each joint's armature. |
| `Part` | A robot description placed in a robot made of several (see `Robot::assemble`). Fields: `path`, `prefix`, `base`. |
| `AttachedObject` | An object the robot holds, attached the way MoveIt attaches one: it becomes a frame fixed to `link` with spheres fitted to its shapes, collides with the world and the rest of the robot, and never with `link` or `touch_links` (such as the fingers holding it). Fields: `name`, `link`, `shapes`, `touch_links`, `spheres`, `inertial`. |
| `HandSphere` | One of a hand's collision spheres, in the hand's IK frame (`Robot::hand_spheres`). Fields: `center`, `radius`, `finger`, `side`. |
| `Frame` | A named frame fixed to a link, or to another frame, as an MJCF `<site>` is (`RobotOptions::frames`): a hand's IK frame where the description has none that keeps the convention `RobotOptions::ee_links` states, such as a tool frame turned so its z axis points along the fingers. Fields: `name`, `parent`, `pose`. |
| `Frame::new(name, parent, pose)` | The frame `name` fixed to `parent` at `pose`. |
| `SphereOptions` | How spheres are fitted to a robot's links. Fields: `budget`, `tolerance`, `max_overhang`, `voxel_size`, `self_collision_samples`, `rng_seed`. Guide: [collision spheres](robots.md#collision-spheres). |
| `Qualification` | How well a robot's collision spheres fit its geometry (`Robot::qualify`): a robot that loads may still have spheres unfit to plan with, such as fingers inside spheres too large to grasp small objects. Fields: `links`, `tips`, `finger_directions`, `massless`, `ignored`, `budget`. |
| `SphereBudget` | The budget a robot's spheres were fitted within (`Qualification::budget`). Fields: `spheres`, `derived`. |
| `QualifyOptions` | What `Robot::qualify` measures besides the spheres. Fields: `pair_meshes`. |
| `IgnoredPair` | A pair of links never checked against each other (`Qualification::ignored`). Fields: `links`, `reason`, `meshes`. |
| `IgnoreReason` | Why a pair of links is never checked (`IgnoredPair::reason`). Variants: `Adjacent`, `Srdf`, `Excluded`, `Model`, `Attached`, `OverlapAtDefault`, `NeverColliding`. |
| `PairMeshes` | What an ignored pair's meshes can do within the joint limits (`IgnoredPair::meshes`). Variants: `Apart`, `Meet`, `Undecided`. |
| `LinkQualification` | How well one link's spheres fit its geometry. Fields: `link`, `spheres`, `tolerance`, `overhang`, `uncovered`, `gap`, `thickness`. |
| `MeshModel` | A robot's links as triangle meshes, for clearances measured against its geometry. |
| `MeshModel::try_new(robot)` | Loads the meshes of `robot`'s links: their collision geometry. Guide: [checking against meshes](robots.md#checking-against-meshes). |
| `MeshModel::clearance(worlds, item_world, q)` | The clearances of each configuration (`[items, dof]`), from the obstacles of `worlds[item_world[i]]` its links may not touch, and between its links. |
| `Clearance` | A configuration's clearances in meters: zero where meshes touch or overlap, `1e30` where there is nothing to measure. Fields: `world`, `self_collision`. |
| `HandReach` | A necessary condition for a hand to reach a pose. |
| `HandReach::excludes(target, options)` | True only when even the closest point of the wrist circle lies beyond the arm's maximum reach, allowing both of IK's pose tolerances. Guide: [kinematics](robots.md#kinematics). |
| `HandReach::excludes_at(target, tool, options)` | `HandReach::excludes` where IK meets its tolerances at `tool`, a point in the hand's IK frame, as it does at a tool offset's position (`IkProblem::tool_offsets`): `target` is the IK frame's pose, for a tool's pose `tool_pose.mul_pose(offset.inverse())`. Guide: [kinematics](robots.md#kinematics). |
| `TorqueOptions` | How `Robot::load` keeps joint torques within their limits (`RobotOptions::torque`). Fields: `gravity`. |
| `Inertial` | A rigid body's mass and how it is spread, in a frame: its mass (kg), its centre of mass, and its inertia tensor about the centre of mass in the frame's axes (kg m²). Fields: `mass`, `centre_of_mass`, `inertia`. |
| `Inertial::MASSLESS` | A body of nothing: no mass, no inertia. |
| `Inertial::solid(mass, shape)` | A solid of `mass` kg filling `shape` evenly, in the frame `shape` is given in: its centre of mass at the shape's centre and its inertia the shape's, turned with it. |

## Worlds and perception

Guide: [perception.md](perception.md).

| | |
|---|---|
| `Obstacle` | A solid shape a robot must not touch, in world coordinates (meters). Variants: `Cuboid`, `Sphere`, `Cylinder`, `Capsule`, `Sdf`. |
| `Obstacle::from_grid(grid)` | The grid in world coordinates, as `Obstacle::from` makes it. |
| `Obstacle::cuboid(center, half_extents)` | An axis-aligned box; `Obstacle::placed` moves and turns it. |
| `Obstacle::sphere(center, radius)` | A ball. |
| `Obstacle::cylinder(center, radius, half_height)` | A cylinder along the z axis; `Obstacle::placed` moves and turns it. |
| `Obstacle::capsule(center, radius, half_length)` | A capsule along the z axis; `Obstacle::placed` moves and turns it. |
| `Obstacle::placed(pose)` | The obstacle moved so that its frame (centre and rotation) is `pose`, replacing any centre and rotation it already has. |
| `Obstacle::transformed(pose)` | The obstacle moved by `pose`, composing on top of its current frame (`self.placed(pose.mul_pose(self.pose()))`): for a shape given in a body's frame, `shape.transformed(body_pose)` places it in the world while keeping its local offset and rotation. |
| `Obstacle::bounds()` | The smallest box that holds the obstacle along the axes of the frame its pose is in, not its own: for an obstacle of a world, a box along the world's axes. |
| `Obstacle::pose()` | The obstacle's frame: its centre and rotation. |
| `Obstacle::distance(p)` | Signed distance from `p` to the obstacle surface, and its gradient. |
| `World` | One scene to plan in. Fields: `obstacles`, `touch`, `names`. |
| `World::new(obstacles)` | A world of `obstacles`, none of which any link may touch. |
| `World::named(name)` | The indices of the obstacles named `name`, in order: empty where none is, and for `""`, which names nothing. |
| `World::add_body(body, pose)` | Adds `body`'s shapes with its frame at `pose` (`Body::at`), named for the body: as a simulator's body where it is now. |
| `World::remove(obstacle)` | Takes obstacle `obstacle` out of the world, as a hand picking it up does, and returns it. |
| `World::always_touching(robot)` | Touches for the links of `robot` that touch an obstacle in every configuration, as the links just above a robot's base rest on the table it stands on: from rest there, every plan's start would collide. |
| `World::load(path, grids)` | The static collision geometry of a scene file: what the file fixes in place. |
| `World::bodies(path, grids)` | What a scene file moves as one piece, by name, each body with its collision shapes in its own frame, for a caller that knows where each is now, as a simulator does: `body.at(pose)` gives a world its obstacles. Guide: [bodies that move](perception.md#bodies-that-move). |
| `Touch` | Links that may touch one obstacle of a `World`, or keep a per-pair clearance bound against it. Fields: `obstacle`, `links`, `clearance`. Guide: [allowed contacts](perception.md#allowed-contacts). |
| `Touch::new(obstacle, links)` | Lets `links` touch obstacle `obstacle` freely: `Touch::new(0, robot.hand_links(0))`. |
| `Touch::guarded(obstacle, links, clearance)` | Sets a per-pair minimum signed distance `clearance` (meters) between `links` and obstacle `obstacle`: negative or zero for guarded surface sliding (e.g. `-0.004` lets spheres graze 4 mm into a tabletop or rack divider without plunging through it), positive for extra standoff. |
| `Touch::held(obstacle, hand)` | Lets what hand `hand` holds touch obstacle `obstacle`, as an object rests on what it is set down on: the object of a problem's `holding` (`Held`). Guide: [holding objects](robots.md#holding-objects). |
| `Touch::held_guarded(obstacle, hand, clearance)` | Sets a per-pair minimum signed distance `clearance` (meters) between what hand `hand` holds and obstacle `obstacle`, as `Touch::guarded` does for a robot link. |
| `Distance` | A signed distance to a surface, and its gradient. Fields: `value`, `gradient`. |
| `Bounds` | The corners of a box along the frame's axes (`Obstacle::bounds`). Fields: `lower_corner`, `upper_corner`. |
| `Body` | A rigid body of a scene file, by name (`World::bodies`): its collision shapes in its own frame, to place wherever it is now. Fields: `name`, `pose`, `shapes`. |
| `Body::at(pose)` | Its shapes with the body's frame at `pose`: obstacles for a world. |
| `SdfOptions` | How builders lay out a grid. Fields: `voxel`, `padding`. |
| `Intrinsics` | Pinhole intrinsics of a depth camera, in pixels. Fields: `fx`, `fy`, `cx`, `cy`. |
| `DepthFilter` | What a depth camera's readings are held to before they are used (`DepthImage::filtered`): how far apart two neighbouring readings of one surface can lie. Fields: `noise`, `steepest`, `deviations`. |
| `Occlusion` | What `SdfGrid::from_depth` assumes about space hidden behind observed surfaces, and `OccupancyMap::grid` about space no image has observed. Variants: `Free`, `Occupied`, `OccupiedExceptRobotShadow`, `Band`. |
| `DepthImage` | One depth image: z distances in meters, row by row, `width` pixels per row, with zero, negative or non-finite values for pixels without a reading. Fields: `depth`, `width`, `intrinsics`, `camera`. |
| `DepthImage::filtered(o)` | The image's depths with the readings that lie between two surfaces left out (0, as are pixels without a reading): those of pixels that mix a near surface with what lies behind it, which a depth camera gives along every edge and which a grid or a map would hold as points in mid-air. Guide: [readings between two surfaces](perception.md#readings-between-two-surfaces). |
| `DepthImage::points(robot)` | Each pixel's reading as a point in the frame the camera is posed in, row by row: pixel `i` is column `i % width` of row `i / width`, its centre at those whole coordinates. |
| `DepthImage::robot_mask(robot, q, padding, holding)` | Which of this image's readings are of `robot` at configuration `q`, or of what it holds: those whose points lie inside its collision spheres grown by `padding`, or within `padding` of an object of `holding` where its hand holds it (the fingers as each `Held` locks them), or of what rides on one (`Held::carries`). Guide: [masking the robot](perception.md#masking-the-robot). |
| `RobotMask` | Which of one depth image's readings are a robot's (`DepthImage::robot_mask`). Fields: `on_robot`. |
| `RobotMask::with_shapes(device, image, shapes, margin)` | The mask with shapes that stand in the world left out as the robot is: the cell's fixtures, and objects measured as shapes, which a `World` holds as obstacles of their own. Guide: [shapes the caller holds](perception.md#shapes-the-caller-holds). |
| `RobotMask::with_band(device, image, margin, pixels)` | The mask with the readings flagged that a camera gives just behind a flagged thing's outline: a sphere of the robot, an object it holds, or a shape. Guide: [shapes the caller holds](perception.md#shapes-the-caller-holds). |
| `SdfGrid` | Signed distances (meters, negative inside) on a regular grid in its own frame: `dims` points per axis, `voxel` apart, starting at `origin`, stored as half floats with x varying fastest. |
| `SdfGrid::try_new(dims, voxel, origin, distances)` | A grid holding `distances` at `dims` points (`dims[0] * dims[1] * dims[2]` values, x fastest), rounded to the nearest half float: no conservative offset is applied. |
| `SdfGrid::from_mesh(vertices, triangles, o)` | The distance field of a closed triangle mesh, in the mesh's frame: of the solid its surface winds around. |
| `SdfGrid::from_convex_hull(vertices, o)` | A distance grid for the convex hull of `vertices`, as MuJoCo collides meshes: negative inside the hull, erring toward collision as `SdfGrid::from_mesh` does. |
| `SdfGrid::from_points(device, points, o)` | The distance field of surface points, such as a point cloud. |
| `SdfGrid::from_depth(device, image, robot, behind, o)` | The distance field seen in one depth image. |
| `SdfGrid::dims()` | Grid points along x, y and z. |
| `SdfGrid::voxel()` | Meters between neighbouring grid points. |
| `SdfGrid::lower_corner()` | The grid's first point, its box's lower corner, in its frame. |
| `SdfGrid::upper_corner()` | The grid's last point, its box's upper corner, in its frame. |
| `SdfGrid::distance(p)` | Signed distance at `p` (in the grid's frame), and its gradient. |
| `OccupancyMap` | Occupancy fused from depth images over time, on a fixed grid in the world frame: per voxel, the log-odds that it is occupied, updated as OctoMap updates them (a hit adds 0.85, a miss -0.4, clamped to [-2, 3.5]). |
| `OccupancyMap::try_new(lo, hi, voxel)` | An unobserved map with `voxel` spacing whose points cover `lo..=hi`, weighing images as evidence (`Weighing::Evidence`). Guide: [fused maps](perception.md#fused-maps). |
| `OccupancyMap::with_weighing(weighing)` | The map, weighing the images it takes from now on as `weighing` says. |
| `OccupancyMap::integrate(device, image, robot)` | Fuses one depth image on `device`. |
| `OccupancyMap::occupancy(p)` | The probability that the voxel holding `p` is occupied; `None` if it was never observed or lies outside the map, or outside the region of a part of one. |
| `OccupancyMap::counts()` | How many voxels are occupied, free and never observed. |
| `OccupancyMap::occupied()` | The middles of the voxels more likely occupied than not, those `counts` counts as occupied, in the map's frame and in the order of the voxels, x fastest. |
| `OccupancyMap::part(region, padding)` | The part of the map inside `region`, a shape in the map's frame: a map of its own that reaches `padding` past the region's bounds, as a grid must reach past the solid it holds (`SdfOptions::padding`), with every voxel that does not reach into the region left out. |
| `OccupancyMap::free(shape, margin)` | Marks the voxels within `margin` of `shape` (in the map's frame) free, as one image weighed as evidence sees through them, or as they were where cameras saw through them more: space the caller knows is empty though no camera has looked, as where an object stood before the robot carried it away. Guide: [what a caller knows, and one object's part](perception.md#what-a-caller-knows-and-one-objects-part). |
| `OccupancyMap::clear(shape, margin)` | Marks the voxels within `margin` of `shape` (in the map's frame) never observed: what was seen there no longer holds, as where a drawer stood before it was pulled and where it stands now. |
| `OccupancyMap::grid(device, unknown)` | The distance grid of the map: voxels more likely occupied than not are solid, and voxels never observed are solid or free as `unknown` says. |
| `OccupancyMap::occupy(shape, margin)` | Marks the voxels within `margin` of `shape` occupied, with the weight of one hit or the voxel's existing evidence where it is stronger. |
| `OccupancyMap::from_shape(shape, o)` | A map of an analytic primitive as solid voxels, including every voxel its surface intersects. |
| `OccupancyMap::refined(device, views, divisions)` | Refines each voxel into `divisions` cubes along each edge, fusing the same views in the smaller cubes. |
| `OccupancyMap::take_readings(take, keep, padding, inside)` | Separates the occupied voxels that contain a reading of `take` and none of `keep`. |
| `OccupancyMap::take_surfaces(device, views, selected, padding, inside)` | Separates occupied cells hit by selected depth pixels. Guide: [what a caller knows, and one object's part](perception.md#what-a-caller-knows-and-one-objects-part). |
| `Weighing` | How much one image counts in a map (`OccupancyMap::with_weighing`). Variants: `Evidence`, `Latest`. |
| `MapCounts` | How many of a map's voxels are occupied, free and never observed (`OccupancyMap::counts`). Fields: `occupied`, `free`, `unobserved`. |
| `sdf::on_shapes(device, shapes, points, reach)` | Which of `shapes` each of `points` lies on: per point, the shape nearest it, as `Obstacle::distance` measures, where the point is no farther from that shape's surface than its `reach` (meters), as it never is inside the shape; of shapes as near, the first. Guide: [shapes the caller holds](perception.md#shapes-the-caller-holds). |
| `OnShape` | The shape a point lies on (`on_shapes`). Fields: `shape`, `distance`. |

## Devices

Guide: [devices.md](devices.md).

| | |
|---|---|
| `CollisionWeights` | The collision cost IK and trajectory optimization lower: each clearance's shortfall below its margin, weighted. Fields: `world`, `self_collision`, `margin`, `self_margin`. |
| `CollisionWeights::NONE` | Zero weights: evaluate clearances only. |
| `Evaluation` | Per-configuration collision evaluation, indexed by item. Fields: `world_clearance`, `self_clearance`, `cost`, `gradient`. |
| `Evaluation::collision_free(item)` | Whether item `item` clears the world and itself. |
| `Contact` | A link of the robot near an obstacle, or two of its links near each other: one of a configuration's `Device::contacts`. Variants: `World`, `SelfCollision`. |
| `Contact::distance()` | The signed distance between the two (meters): negative where they overlap. |
| `Device` | Runs batched IK, planning, optimization and grid building on a GPU or on CPU threads: the only way to run batched work. |
| `Device::cpu(robot)` | One thread per CPU core. |
| `Device::cpu_threads(robot, threads)` | `threads` worker threads (0: one per core), started now and owned by the device: batched work never runs on rayon's global pool or on threads the device did not start. |
| `Device::gpu(robot)` | The fastest GPU wgpu finds, or an error when built without the default `gpu` feature: Vulkan on Linux and Windows, Metal on macOS, DX12 as fallback. |
| `Device::gpu_named(robot, name)` | The first adapter whose name contains `name` (case-insensitive), e.g. `"radv"` or `"llvmpipe"`. |
| `Device::with_robot(robot)` | A device for `robot` on the same hardware: it shares this device's GPU or threads, and worlds uploaded to either work on both, except that worlds with touches need the links both robots have to match by name (`Device::upload`). |
| `Device::holding(helds)` | This device with its robot holding each of `helds` as a call given it as its `holding` holds it: the fingers relocked to `Held::locked`, each shape covered by spheres of its own, kept by the device as a call's are, free to touch the links of the hands that hold it and its `Held::touch_links`, its payload carried where the robot keeps torque limits. |
| `Device::upload(worlds)` | Prepares `worlds` for this device: the `Worlds` every batched call takes, which deref to the worlds uploaded. |
| `Device::warmup()` | Pays now what the first calls would: builds the kernels a GPU builds when first needed (for constrained trajectory optimization, for distance grids and for IK's tool offsets), then runs one small call of each kind on the device's threads and GPU: a collision check, IK and a step of trajectory optimization. |
| `Device::name()` | What runs the batches: the GPU adapter and its API, or the CPU's thread count. |
| `Device::robot()` | The robot it plans for. |
| `Device::evaluate(worlds, item_world, q, w)` | Collision cost, its gradient and clearances for each configuration in `q` (`[items, dof]`) against `worlds[item_world[item]]`. |
| `Device::contacts(worlds, item_world, q, within)` | What each configuration in `q` (`[items, dof]`) comes within `within` meters of in `worlds[item_world[item]]`, nearest first: every link and obstacle, and every pair of links checked against each other, whose spheres come that close. |
| `Device::contacts_holding(worlds, item_world, q, within, holding)` | `Device::contacts` for configurations that hold objects: `holding[item]` is what item `item` holds, or `None`. |
| `Device::install(op)` | Runs `op` on this device's threads, so that the parallel loops in it (rayon's) run there too and not on the global pool: how work done beside the device's own, as a crate built on this one does, keeps to the threads the device was given. |
| `Worlds` | Worlds prepared for one `Device` by `Device::upload`. |

## Inverse kinematics

Guide: [planning.md](planning.md#inverse-kinematics).

| | |
|---|---|
| `IkOptions` | How `solve_ik` searches. Fields: `seeds`, `iterations`, `screening`, `kept`, `damping`, `rotation_weight`, `max_step`, `collision_step`, `collision`, `position_tolerance`, `rotation_tolerance`, `rng_seed`. |
| `IkOptions::check()` | An `Error::Input` naming the first option `solve_ik` cannot run with, as the call itself returns it: for a host to refuse options when they are set. |
| `IkProblem` | Target poses for a robot's hands, in one world. Fields: `world`, `targets`, `seed`, `hold`, `holding`, `tool_offsets`. |
| `IkProblem::new(world, target)` | A one-handed robot's hand at `target` in world `world`, seeded from its default configuration, holding nothing. |
| `IkProblem::for_held(robot, world, held, target)` | Targets `held`'s object frame at `target` in world `world`, holding `held`. |
| `IkProblem::for_held_offset(robot, world, held, in_object, target)` | Targets a feature at `in_object` (in `held`'s object frame, such as a mug's spout or a plate's centre) at `target` in world `world`, holding `held`. |
| `IkResult` | Per-seed results for `problems`; items are problem-major (`item = problem * seeds + seed`). Fields: `problems`, `dof`, `seeds`, `q`, `position_error`, `rotation_error`, `world_clearance`, `self_clearance`, `success`. |
| `IkResult::solution(item)` | Item `item`'s configuration. |
| `IkResult::best(problem)` | The successful seed with the most obstacle clearance. |
| `IkResult::nearest(problem, q)` | The successful seed of `problem` nearest `q` (Euclidean in joint space), which keeps a small move on the same IK branch. |
| `IkResult::solved()` | Every problem with a successful seed, with its best configuration. |
| `HandResidual` | One hand where a pose is out of reach: its target, and how far from it the configuration that came nearest leaves it. Fields: `hand`, `target`, `position_error`, `rotation_error`, `converged`. |
| `IkFailure` | Why a problem of an `IkResult` has no solution (`failures`). Variants: `Unreachable`, `Collides`. |
| `ik::failures(device, worlds, result, o)` | Why each problem of `result`, solved by `solve_ik` with `o`, has no solution: `None` where it has one. |
| `solve_ik(device, worlds, problems, o)` | Collision-free IK for each problem from `IkOptions::seeds` seeds at once, in one `IkResult`: every seed's configuration, its errors and its clearances. |

## Planning

Guide: [planning.md](planning.md#planning-a-path).

| | |
|---|---|
| `PlanOptions` | How `plan` searches, shortens, fits and optimizes paths. Fields: `start_limit_tolerance`, `seeds`, `control_points`, `samples_per_span`, `iterations`, `history`, `initial_step`, `acceleration_weight`, `velocity_weight`, `collision`, `validate_substeps`, `rng_seed`, `rrt`, `shortcut`, `goal_ik`, `time_budget`. |
| `PlanOptions::check()` | An `Error::Input` naming the first option `plan` cannot run with, as the call itself returns it, those of its search, shortcuts and goal IK included: for a host to refuse options when they are set. |
| `trajopt::MAX_HISTORY` | The most steps L-BFGS can remember. |
| `PlanProblem` | A path from a start to a goal, in one world. Fields: `world`, `start`, `goal`, `start_motion`, `hold`, `constraints`, `holding`, `tool_offsets`. |
| `PlanProblem::new(world, start, goal)` | From `start` at rest to `goal` in world `world`, every joint free to move, holding nothing: a configuration (`Vec<f32>`, `&[f32]`) or one hand's pose (`Pose`). Guide: [holding objects](robots.md#holding-objects). |
| `PlanProblem::with_vertical_approach(robot, half_width, tilt, twist)` | Adds a vertical column around each targeted hand origin in a pose-goal problem. |
| `PlanProblem::for_held(robot, world, start, held, goal)` | Plans from `start` at rest to place `held`'s object frame at `goal` in world `world`, holding `held`. |
| `PlanProblem::for_held_offset(robot, world, start, held, in_object, goal)` | Plans from `start` at rest to place a feature at `in_object` (in `held`'s object frame, such as a plate's centre or a mug's spout) at `goal` in world `world`, holding `held`. |
| `Goal` | Where a path ends. Variants: `Joints`, `Poses`. |
| `Goal::joints()` | The configuration of a joint goal, or `None` for a pose goal. |
| `PlanFailure` | Why a problem of a `PlanResult` has no valid path, the first thing that stopped it. Variants: `StartCollides`, `GoalCollides`, `GoalUnreachable`, `NoPath`, `NoSpline`, `OutOfTime`. Guide: [why a problem failed](planning.md#why-a-problem-failed). |
| `PlanResult` | Per-seed results for `problems`; paths are problem-major (`item = problem * seeds + seed`). Fields: `problems`, `seeds`, `paths`, `valid`, `length`, `failures`. |
| `PlanResult::best(problem)` | The shortest valid seed. |
| `PlanResult::solved()` | Every problem with a valid seed, with its best path's control points (`[points, dof]`); `Trajectory::try_new` times one for execution. |
| `plan(device, worlds, problems, o)` | Plans a collision-free path for each problem, all in one batch: a search, shortcuts and smoothing, then a B-spline fitted along it and checked; with `PlanOptions::seeds`, trajectory optimization too. |
| `RrtOptions` | How `connect` searches. Fields: `range`, `resolution`, `max_iterations`, `rng_seed`, `clearance`, `clearance_ramp`. |
| `RrtOptions::check()` | An `Error::Input` naming the first option a search cannot run with, as the calls that take them return it: for a host to refuse options when they are set. |
| `RrtProblem` | A search from a start to any of a set of goals, in one world. Fields: `world`, `start`, `goals`, `hold`, `constraints`. |
| `RrtResult` | What `connect` found for each problem. Fields: `problems`, `paths`. |
| `rrt::connect(device, worlds, problems, o)` | Finds a collision-free waypoint path from each problem's start to one of its goals. |
| `ShortcutOptions` | How `shortcut` shortens paths. Fields: `resolution`, `passes`, `min_change`, `straighten`, `clearance`, `clearance_ramp`. |
| `ShortcutOptions::check()` | An `Error::Input` naming the first option shortcutting cannot run with, as the calls that take them return it: for a host to refuse options when they are set. |
| `shortcut::shortcut(device, worlds, world, paths, o)` | Shortens and smooths each path (`[k, dof]` waypoints in world `world[i]`) in place. |
| `HandConstraint` | Where hand `hand` may be at every point of a path: its origin within `position` of `pose.position` along each axis, its z axis within `tilt` of `pose`'s z axis, and turned about that axis within `twist` of `pose`'s turn, all in the world or, with `relative_to`, in another hand's frame. Fields: `hand`, `relative_to`, `pose`, `position`, `tilt`, `twist`. |
| `HandConstraint::new(hand, pose)` | Hand `hand` measured from `pose` in the world, with every bound free. Guide: [constraints along the path](planning.md#constraints-along-the-path). |
| `PoseTolerance` | Per-axis pose tolerances for `ToolPath` and `HandPath`: how far the tracked frame may stray from each interpolated pose along the path. Fields: `position`, `rotation`, `world_position`. |
| `PoseTolerance::new(position, rotation)` | Per-axis tolerances in the target pose's frame. |
| `PoseTolerance::exact(position, rotation)` | Tight isotropic tolerances on all 6 DoF (meters and radians). |
| `PoseTolerance::position_only(position)` | Constrains position within `position` (meters) along all three axes and leaves orientation completely free. |
| `PoseTolerance::axis_aligned(position, tilt)` | Constrains position within `position` (meters) and the tool's z axis within `tilt` (radians) of the target's z axis, leaving spin about z completely free. |
| `HandPath` | Another hand's synchronized path in a multi-hand `ToolPath`: its waypoints run in lockstep with the primary hand's, each waypoint `k` reached at the same phase as the primary hand's waypoint `k`. Fields: `hand`, `waypoints`, `tool_offset`, `tolerance`. |
| `HandPath::new(hand, waypoints)` | Hand `hand` through `waypoints`, targeting its IK frame with full 6-DoF precision. |
| `ToolPath` | A path for one or more hands to follow synchronously from a start configuration. Fields: `world`, `start`, `hand`, `waypoints`, `also`, `hold`, `holding`, `tool_offset`, `tolerance`. |
| `ToolPath::new(world, start, hand, waypoints)` | One hand from `start` through `waypoints` in world `world`, holding nothing. |
| `ToolPath::for_held(world, start, held, waypoints)` | Follows `waypoints` directly on `held`'s object frame in world `world`, holding `held`. |
| `ToolPath::for_held_offset(world, start, held, in_object, waypoints)` | Follows `waypoints` directly on a feature at `in_object` (in `held`'s object frame, such as a mug's spout or a brush's tip) in world `world`, holding `held`. |
| `ToolPathOptions` | How `follow` tracks a path. Fields: `start_limit_tolerance`, `step`, `rotation_step`, `precision`, `rotation_precision`, `resolution`, `iterations`. |
| `ToolPathOptions::check()` | An `Error::Input` naming the first option `follow` cannot run with, as the call itself returns it: for a host to refuse options when they are set. |
| `ToolPathResult` | What `follow` did with each path. Fields: `problems`, `fraction`, `stopped`, `paths`, `contacts`. |
| `ToolPathStop` | Why a tool path's motion stops short. Variants: `Unreachable`, `Collision`, `Jump`. |
| `follow(device, worlds, paths, o)` | Follows each path from its start as far as it goes (`ToolPathResult`), its steps checked for collision in its world. Guide: [moving the hand along a path](planning.md#moving-the-hand-along-a-path). |
| `Sequence` | Motions to run one after another in one world, each path starting where the one before ends. Fields: `world`, `paths`, `blends`, `constraints`, `holding`. |
| `JoinOptions` | How `join` checks its blends. Fields: `resolution`. |
| `JoinOptions::check()` | An `Error::Input` naming the first option `join` cannot run with, as the call itself returns it: for a host to refuse options when they are set. |
| `JoinResult` | What `join` did with each sequence. Fields: `problems`, `paths`, `blends`. |
| `join(device, worlds, sequences, o)` | Joins each sequence's motions into one path that passes each join without stopping, within the blend radius of it, where that is sooner and collision-free in the sequence's world (`JoinResult`). Guide: [joining motions](planning.md#joining-motions). |

## Tasks

Guide: [planning.md](planning.md#picking-up-and-setting-down).

| | |
|---|---|
| `Hold` | One way a hand may hold what it grips, as a pick, a turn or a pull tries it. Fields: `pose`, `locked`, `cost`. Guide: [finger openings](grasps.md#finger-openings), [costs and how many will do](planning.md#costs-and-how-many-will-do). |
| `Hold::new(pose, opening, gripper)` | The hand at `pose` with `gripper`'s pads `opening` apart (meters): as loaded where that is the loaded gap or more, else the fingers locked there (`Gripper::locked_at`). |
| `Release` | One place a hand may let go of what it holds, as a place tries it. Fields: `pose`, `drop`, `cost`. Guide: [releases](placing.md#releases). |
| `PickBody` | The body lifted when the hand grasps one part of a larger object. Fields: `shape`, `other_parts`. Guide: [worlds, bodies and other arms](planning.md#worlds-bodies-and-other-arms). |
| `Pick` | A hand picking up one obstacle of its world. Fields: `world`, `transit_world`, `depart_world`, `start`, `transit`, `hand`, `object`, `body`, `parts`, `grasps`, `also`, `approach`, `lift`, `support`, `constraints`, `enough`, `payload`. Guide: [finger openings](grasps.md#finger-openings). |
| `Pick::lift_world(departure)` | The world for executing the lift with the returned hold attached. |
| `Pick::new(world, start, object, grasps)` | Hand 0 picks up `object` of world `world` from `start` by any of `grasps` (holds, or poses held with the fingers as loaded), moving in 10 cm along the hand's z axis and lifting the object 10 cm, off nothing it rests on. |
| `Place` | A hand setting down the object it holds. Fields: `world`, `transit_world`, `depart_world`, `start`, `transit`, `idle`, `held`, `releases`, `lower`, `retreat`, `open`, `enough`, `support`, `onto`, `constraints`. Guide: [onto what another hand holds](planning.md#onto-what-another-hand-holds). |
| `Place::new(world, start, held, releases)` | Sets `held` down from `start` at any of `releases` (or poses, set down there) in world `world`, lowering it the last 10 cm and backing off 10 cm along the hand's z axis, onto nothing. |
| `TaskOptions` | How `pick`, `place`, `handover` and `turn` solve, follow, plan and time their steps. Fields: `held_spheres`, `ik`, `plan`, `tool_path`, `tool_speed`, `tool_speed_near`, `min_fraction`. |
| `TaskOptions::check()` | Validates the common task options and the options of each underlying solver. |
| `TaskStep` | A task's steps, in the order they are checked. Variants: `Start`, `Reach`, `Turn`, `Pull`, `Approach`, `Depart`, `Transit`, `Timing`. |
| `TaskPlan` | A task's motions by one candidate. Fields: `candidate`, `cost`, `transit`, `approach`, `turn`, `pull`, `depart`, `held`, `placed`, `carried`, `falling`, `opening`, `meeting`. |
| `TaskPlan::motions()` | Its motions in the order they run: the transit if it has one, the move in, the turn if it has one, or the draw for a pull, then the move away. |
| `TaskPlan::duration()` | Seconds its motions take, one after another. |
| `TaskPlan::begin()` | Where the move in begins, its first control point: where the transit ends, or a way planned apart must. |
| `TaskPlan::end()` | Where the departure comes to rest, its last control point: the start of the next task. |
| `CandidateStop` | Where one candidate stopped, and why. Fields: `step`, `why`, `contacts`, `turned`, `pulled`. |
| `TaskFailure` | Why none of a task's candidates got through: each one's step and reason, in the task's order. Fields: `candidates`. |
| `TaskFailure::step()` | The furthest step a candidate got to. |
| `TaskFailure::at(step)` | How many candidates stopped at `step`. |
| `TaskResult` | What `pick`, `place`, `handover`, `turn` or `pull` did with each task. Fields: `problems`, `outcomes`. |
| `pick(device, worlds, tasks, o)` | Picks up each task's object, trying each of its grasps. |
| `place(device, worlds, tasks, o)` | Sets down each task's held object, trying each of its releases. |
| `Pull` | A hand drawing a handle along a line. Fields: `world`, `transit_world`, `start`, `transit`, `hand`, `object`, `grasps`, `approach`, `direction`, `distance`, `constraints`, `enough`. |
| `Pull::new(world, start, object, grasps, direction, distance)` | Hand 0 grips `object` by any of `grasps`, draws it along the world direction by `distance` meters, then lets go. |
| `Turn` | A hand turning one obstacle of its world about a line, as a knob, a cap, a lever or a valve's wheel turns. Fields: `world`, `transit_world`, `start`, `transit`, `hand`, `object`, `grasps`, `approach`, `screw`, `angle`, `support`, `stays`, `constraints`, `enough`. |
| `Turn::new(world, start, object, grasps, angle)` | Hand 0 turns `object` of world `world` by `angle` radians about its own z axis, from `start` by any of `grasps`, moving in to the grasp and away from it 10 cm along that axis, the object turning and touching nothing as it turns. |
| `turn(device, worlds, tasks, o)` | Turns each task's object by its angle about its screw, trying each of its grasps. Guide: [turning a thing about an axis](turning.md#turning-a-thing-about-an-axis). |
| `pull(device, worlds, tasks, o)` | Plans each pull from the start through the approach, draw and departure. Guide: [drawing a handle along a line](turning.md#drawing-a-handle-along-a-line). |
| `HandGrasps` | A second hand's grasps of what a pick's hand picks up (`Pick::also`). Fields: `hand`, `grasps`. Guide: [two hands](planning.md#two-hands). |
| `Held` | An object a hand holds, or several hands together. Fields: `hand`, `object`, `parts`, `grasp`, `also`, `touch_links`, `locked`, `spheres`, `carries`, `payload`. Guide: [holding objects](robots.md#holding-objects). |
| `Held::object_pose(robot, q)` | Where the held object's frame stands in the world when `robot` is at `q`. |
| `Held::object_offset()` | The held object's frame in `self.hand`'s IK frame (`grasp.inverse()`): pass as a `tool_offset` to target the held object's frame directly. |
| `Held::offset_in_hand(in_object)` | A frame given in the held object's frame (such as a mug's spout, a plate's centre or a brush's tip) expressed in `self.hand`'s IK frame: pass as a `tool_offset` to target that feature directly. |
| `Held::link_name()` | The name of the link it is held as, `"held by hand {hand}"`: what another object's `Held::touch_links` names for the two to meet, as a cap meets its pen in the other hand (`Device::holding`), and what contacts name it by. |
| `Held::hand_pose(object_pose)` | The pose of `self.hand`'s IK frame that places the held object's frame at `object_pose`. |
| `Held::attachment(robot)` | The object as `robot` holds it, for `Robot::attach`: fixed to the hand's IK frame as the link `"held by hand {hand}"`, its shapes the object, its parts (`Held::parts`) and then what it carries (`Held::carries`), and free to touch the links (`Robot::hand_links`) of every hand that holds it and its `Held::touch_links`. |
| `Grip` | Another hand's hold of an object a hand holds (`Held::also`). Fields: `hand`, `grasp`. |
| `Handover` | One hand passing the object it holds to another hand of the same robot: both hands meet with it, the taker moves in to its grasp, and once the taker's gripper closes and the giver's opens, the giver moves off. Fields: `world`, `start`, `held`, `to`, `meetings`, `grasps`, `approach`, `retreat`, `constraints`. |
| `Handover::new(robot, world, start, held, to)` | `held` passed from its hand to hand `to` from `start` in world `world`: at the meetings `handover_poses` proposes, by the grasps `handover_grasps` gives, the taker moving in 10 cm and the giver backing off 10 cm, each along its z axis. |
| `handover(device, worlds, tasks, o)` | Passes each task's held object to the hand that takes it, trying each meeting with each of the taker's grasps: candidate `meeting * grasps.len() + grasp`. Guide: [handing over](planning.md#handing-over). |
| `handover_grasps(held)` | Grasps for the hand that takes `held`'s object from the hand that holds it, for `Handover::grasps`, in the object's frame. |
| `MeetingOptions` | How `handover_poses` proposes meetings. Fields: `tilts`. Guide: [handing over](planning.md#handing-over). |
| `handover_poses(robot, start, held, to, o)` | Poses of `held`'s object where hand `to` may take it from the hand that holds it, for `Handover::meetings`. |

## Grasps

Guide: [grasps.md](grasps.md).

| | |
|---|---|
| `GripperCalibration` | What a caller measures of a parallel-jaw hand, once, for `Robot::gripper`. Fields: `loaded_gap`, `closed_gap`, `capacity`, `closed`, `friction`. |
| `GripperCalibration::new(loaded_gap, closed_gap, closed)` | A hand whose pads stand `loaded_gap` apart as loaded and `closed_gap` apart with its finger joints at `closed`, grasping all it opens to (`capacity: None`), its pads' friction 0.5. |
| `Gripper` | One hand of a robot as a parallel-jaw gripper, from `Robot::gripper`: built once, taken by every call that grasps with it (`grasps`, `grasps_on`, `Grasp::closes_on`, `SurfaceGraspOptions::order_for_turn`, `Grasp::moment`). Guide: [finger openings](grasps.md#finger-openings). |
| `Gripper::hand()` | The robot's hand it is. |
| `Gripper::opening()` | How far apart the pads stand as the robot's locked joints hold the fingers (meters): the calibration's loaded gap, or its capacity where the two are one floating-point step apart, so that grasps, their closing regions and commands share one value. |
| `Gripper::closed_gap()` | How far apart the pads stand at the closed command (meters). |
| `Gripper::capacity()` | The widest thing the hand grasps (meters), at most `opening`. |
| `Gripper::openings()` | The openings a grasp of a surface may come in at where `SurfaceGraspOptions::narrow` lets it (meters), widest first: the loaded gap, then 15/16 of the capacity and each sixteenth of it less, to 1/16. |
| `Gripper::friction()` | The friction between a pad and what it presses on. |
| `Gripper::sliding()` | Whether the hand's joints, jaws and spheres move as opposed jaws sliding along its y axis between the closed and loaded gaps, as `SurfaceGraspOptions::narrow` takes them to (`Robot::gripper` says what is checked). |
| `Gripper::spheres()` | The hand's collision spheres in its IK frame, as `Robot::hand_spheres` gave them when the gripper was built: what its grasps are checked with. |
| `Gripper::tip()` | How far the hand's spheres reach past its IK frame along the frame's z axis (meters), as `Robot::tip` measured it when the gripper was built: how far a shape's grasps take the fingertips past the frame where their options name no `tip` (`ShapeGraspOptions::tip`). |
| `Gripper::locked_at(opening)` | The finger joints' values at which the pads stand `opening` apart (meters), as `Hold::locked`, `Place::open` and `Robot::relock` take them: each joint the calibration closes, between its closed value at the closed gap and its loaded value at the loaded gap, in proportion, whether or not the jaws slide. |
| `Gripper::opening_of(locked)` | How far apart the pads stand (meters) with the finger joints at `locked`, as `locked_at` relates them: where each joint the calibration closes stands between its closed and loaded values, the mean of those, between the closed and the loaded gap. |
| `Surface` | Points on the surfaces seen and the normals out of them, in one frame: what `grasps_on` finds grasps on. Fields: `points`, `normals`, `object`, `seen_from`. |
| `Surface::from_depth(device, image, object, robot, radius)` | What one depth image sees: a point for each reading off the robot, seen from the camera, and for each that shows the object (`object`, a flag per pixel; empty: every pixel does), the normal of the plane through the readings within `radius` of it (meters; about a fingertip's patch, 5 mm), toward the camera. Guide: [grasps of what cameras see](grasps.md#grasps-of-what-cameras-see). |
| `Surface::from_points(points, seen_from, radius)` | The surface `points` lie on, all of them the object's, as seen from `seen_from`: each with the normal of the plane through the points within `radius` of it (meters), toward `seen_from`, or none where they are too few or lie on one line. |
| `Surface::from_shapes(shapes, spacing)` | Points over the surfaces of known `shapes`, each with the unit normal out of its shape, as a simulator or a caller has them: what cameras that saw every side would read. |
| `Surface::join(other)` | Adds `other`'s points after this surface's: two views of one scene as one surface. |
| `Surface::moved(by)` | This surface moved rigidly by `by`: every point, normal and place it was seen from, as a thing seen where it stood is where a hand has carried it. |
| `Grasp` | A grasp `grasps_on` found. Fields: `pose`, `contacts`, `one_sided`, `opening`. |
| `Grasp::width()` | How far apart the two points it closes on are (meters): what the fingers close to, or for a `one_sided` grasp the most they may, the wall being no thicker. |
| `Grasp::unseen_span()` | How far it closes across what no camera saw (meters): its `width` where it is `one_sided`, 0 where both contacts were seen. Guide: [using them in a pick](grasps.md#using-them-in-a-pick). |
| `Grasp::closes_on(gripper, at, radius)` | Whether a ball in the surface's frame lies wholly in the gap this grasp closes, along its y axis. Guide: [closing on a point](grasps.md#closing-on-a-point). |
| `Grasp::moment(screw, gripper, o)` | The moment about `screw`'s line that the grasp's two fingertips can give what they hold, for each newton each presses with (meters): what turning it about the line asks of the grip, to order grips for a `turn` by, the most first. |
| `SurfaceGraspOptions` | How `grasps_on` proposes grasps of what cameras see for a parallel gripper whose IK frame lies between its fingertips, its z axis pointing out of the hand and its y axis along the fingers' closing direction. Fields: `turns`, `floor`, `overlap`, `contact`, `approach`, `shell`, `narrow`, `near`, `close_on`, `clearance`, `first_touch`. Guide: [walls seen from one side](grasps.md#walls-seen-from-one-side), [fingers that come in narrower](grasps.md#fingers-that-come-in-narrower), [room a planner needs](grasps.md#room-a-planner-needs), [closing on a point](grasps.md#closing-on-a-point), [what comes back](grasps.md#what-comes-back). |
| `SurfaceGraspOptions::order_for_turn(gripper, grasps, screw)` | Orders measured grasps by the moment their finger contacts can exert about this turn's axis, greatest first, with `gripper`'s friction and these options' `contact` (`Grasp::moment`). Guide: [turning a thing about an axis](turning.md#turning-a-thing-about-an-axis). |
| `grasps_on(device, gripper, surfaces, o)` | Grasps on each of `surfaces` for `gripper`, one of the hands of `device`'s robot, its fingers as the gripper's spheres hold them: each pair of patches the hand can close on, no farther apart than the gripper's capacity, is grasped from `turns` directions around its closing line, each both ways round, wherever the hand and its straight way in (`approach`) are clear of every point and over the `floor`, drawn back by up to what leaves `overlap` of the fingers on the patches. Guide: [grasps of what cameras see](grasps.md#grasps-of-what-cameras-see). |
| `ShapeGraspOptions` | How `grasps` proposes grasps of a box, ball, cylinder or capsule for a parallel gripper whose IK frame lies between its fingertips, its z axis pointing out of the hand and its y axis along the fingers' closing direction (as the examples' Panda `ee_link`). Fields: `depth`, `turns`, `tip`, `floor`, `overlap`, `along`, `tilt`. |
| `grasps(object, gripper, o)` | Grasps of a box, ball, cylinder or capsule in its frame, for `Pick::grasps`, by `gripper`: the hand facing each side and closing across what the gripper grasps (its `capacity`). Guide: [picking up and setting down](planning.md#picking-up-and-setting-down). |

## Placing

Guide: [placing.md](placing.md).

| | |
|---|---|
| `Fall` | A place `falls_into` found to let go at. Fields: `pose`, `drop`, `sunk`, `cost`. |
| `falls_into(device, problems, surfaces, o)` | For each of `problems`, in their order, poses to let go of its object at from which it falls into a hollow of its surface's support and is held in: over a basket, a bin, an open drawer. Guide: [letting go into a container](placing.md#letting-go-into-a-container). |
| `RestProblem` | One object `rests_on` sets down, on one of the call's surfaces. Fields: `object`, `surface`, `rotation`, `near`. |
| `RestProblem::new(object, surface)` | `object` set down upright, as it stands in its own frame, on surface `surface`. Guide: [rests on what cameras see](placing.md#rests-on-what-cameras-see). |
| `RestOptions` | How `rests_on` sets objects down. Fields: `turns`, `spacing`, `touching`, `clearance`, `tipping`, `friction`, `look_closer`, `seen_from_above_holds`. |
| `Rest` | A rest `rests_on` found. Fields: `pose`, `support`, `tipping`, `cost`. |
| `rests_on(device, problems, surfaces, o)` | Rests of each of `problems`, in their order: poses of the problem's object where it rests on its surface's `object` points, the support it may touch (empty: every point is), clear of every other point by `RestOptions::clearance` and under none: what is under a point that is not the support's is taken as solid too, so nothing rests under a shelf that is not flagged, however high it is. Guide: [rests on what cameras see](placing.md#rests-on-what-cameras-see). |
| `RestFailure` | Why a problem of `rests_on` has no rest (`rest_failures`): how near the search came. Variants: `Unsupported`, `Unheld`, `Tips`, `Blocked`. |
| `Blocking` | A point in the way of an object set down: within `RestOptions::clearance` of it, or over it. Fields: `point`, `support`. |
| `rest_failures(device, problems, surfaces, rests, o)` | Why each of `problems` has no rest, given `rests`, what `rests_on` found for them with `o`: `None` where it has one. Guide: [why no rest](placing.md#why-no-rest). |
| `place_poses(object, pose, turns)` | Poses that set `object` down at `pose` alike, for `Place::releases`: `pose` turned about the object's own z axis by its symmetries. Guide: [picking up and setting down](planning.md#picking-up-and-setting-down). |

## Timing

Guide: [planning.md](planning.md#executable-trajectories).

| | |
|---|---|
| `time(device, paths, speed_scale, each)` | Times each of `paths` as `Trajectory::try_new` times one, on the device's threads: the paths a call planned, timed in one call. |
| `PathTiming` | What one path of `time` keeps beside the robot's limits. Fields: `hand_speeds`, `holding`. |
| `JointState` | Joint position, velocity and acceleration at one instant. Fields: `position`, `velocity`, `acceleration`. |
| `JointState::new(dof)` | Zeros for `dof` joints, to fill with `Trajectory::at`. |
| `HandSpeed` | Caps on how fast a hand moves, on top of the joints' limits, for `Trajectory::with_hand_speed`. Fields: `hand`, `linear`, `angular`, `near`, `tool_offset`. |
| `Near` | The part of a path a `HandSpeed` holds on: where its capped frame (`HandSpeed::tool_offset`) is within `radius` of `point`. Fields: `point`, `radius`. |
| `Trajectory` | A rest-to-rest joint trajectory: a path whose first three and last three control points are equal, and the time map that runs along it. Fields: `dof`, `control_points`, `knot_interval`, `time_points`. |
| `Trajectory::try_new(robot, control_points, speed_scale)` | Times a planned path (`[points, dof]` control points, at least 7) as fast as the robot's velocity, acceleration and jerk limits allow, then slows it by `speed_scale` in (0, 1]. |
| `Trajectory::with_hand_speed(robot, control_points, speeds)` | Times a planned path as fast as `Trajectory::try_new` does while each of `speeds` keeps its hand under its caps too: along the whole path, as a tool moved along one (`follow`) may need, or only near a point (`HandSpeed::near`), as a motion joined into the move to a grasp needs to arrive slowly. |
| `Trajectory::moving(robot, control_points, motion)` | Times a path planned from a moving start (`PlanProblem::start_motion`) so that it starts with exactly that velocity and acceleration, which its first three control points encode. |
| `Trajectory::duration()` | Seconds from its start to where it comes to rest. |
| `Trajectory::start()` | The configuration it starts at: its first control point, or where a stop begins along its path. |
| `Trajectory::end()` | The configuration it comes to rest at: its last control point, or where a stop ends, short of its path's end. |
| `Trajectory::at(t, out)` | The state at time `t` (clamped to the trajectory), written into `out` without allocating. |
| `Trajectory::stop(robot, t)` | This trajectory from time `t` on, braking to rest along its path: a controlled stop, on a path already checked, for when the motion must not go on (an obstacle appeared, a replan failed). |
| `Trajectory::sample(hz)` | The trajectory sampled `hz` times per second, from its start to its exact end. |
| `Trajectory::check(robot)` | Verifies the trajectory is safe to run on `robot`: finite, at rest at both ends, within every position limit, and within every velocity, acceleration and jerk limit: exactly for uniform timing, at 64 points per time-map span otherwise. |
| `Trajectory::torque_load(robot)` | Each joint's largest torque along the trajectory as a share of its limit on that side, sampled as `Trajectory::check` samples it: 1 at the limit, 0 for a joint without one. Guide: [torque limits](planning.md#torque-limits). |
| `Trajectory::check_from(robot, start)` | `Trajectory::check` for a trajectory that starts in motion (`Trajectory::moving`): it must start at `start` instead of at rest, each position to 1e-4 of (1 + \|q\|) rad, and each velocity and acceleration to 1e-4 of its value plus the joint's limit. |

## Live motion

Guide: [planning.md](planning.md#live-motion).

| | |
|---|---|
| `FollowerOptions` | How a `Follower` checks and replans. Fields: `budget`, `lead`, `check_every`, `plan`, `constraints`, `holding`, `tolerance`, `replan`, `detour`. |
| `Detour` | A detour a `Follower` may take from a trajectory that joins a motion whose path may change with one whose path must not: a way joined into the straight move to a grasp, or a move away joined into the next way. Fields: `from`, `until`, `then`. |
| `FollowStatus` | What a `Follower` did at a tick. Variants: `Following`, `Replanned`, `Stopping`, `Collides`, `Resumed`, `Arrived`, `Blocked`, `Reanchored`. |
| `Tick` | The state to command at a tick, and what the follower did. Fields: `state`, `status`. |
| `Follower` | Follows a trajectory and replans it as the world changes. |
| `Follower::try_new(robot, world, trajectory, now, o)` | Follows `trajectory` in world `world` of the worlds each tick is given, from time `now` (seconds, on the caller's clock), toward where it ends, or with a detour, toward the start of its `then` and along it. |
| `Follower::trajectory()` | The trajectory it follows now. |
| `Follower::began()` | When the trajectory it follows now began (seconds, on the caller's clock). |
| `Follower::tick(device, worlds, now, measured)` | The state to command at `now`, given the state the robot was `measured` in, if known. |
| `ServoOptions` | How `servo` moves the hand. Fields: `hand`, `dt`, `gain`, `linear`, `angular`, `slow_within`, `halt_within`, `damping`. |
| `ServoStatus` | What a servo step did. Variants: `Normal`, `Slowing`, `Halted`, `Arrived`, `Stalled`. |
| `ServoStep` | One servo step: the state to command next, what the step did, and how far the hand is from the target (meters). Fields: `state`, `status`, `error`, `contacts`. |
| `servo(device, worlds, world, state, target, o)` | One servo step from `state` toward the hand at `target`, in world `world` of `worlds`: the joint state that best follows the hand velocity the pose's error asks for, within the joints' velocity, acceleration and jerk limits. |

## Training data

Guide: [training-data.md](training-data.md).

| | |
|---|---|
| `datagen::RecoveryOptions` | How `recovery_problems` perturbs planned paths. Fields: `per_trajectory`, `sigma`, `phase`, `rng_seed`. |
| `datagen::Recovery` | A planning problem that starts from a perturbed state of a planned path. Fields: `parent`, `phase`, `problem`. |
| `datagen::recovery_problems(device, worlds, result, o)` | Simulates policy mistakes: perturbs states along the best path of each solved problem and keeps the collision-free ones as problems toward the same goal. |
| `datagen::reset_states(device, worlds, demos, o)` | States to start episodes from, such as a reinforcement learner's reset bank: samples of `demos` with the joint noise of `o`, at rest, kept where they are collision-free. |
| `datagen::Origin` | Where a demonstration starts. Variants: `Nominal`, `Recovery`. |
| `datagen::Origin::parent()` | The demonstration a recovery branches from; `None` for nominal demonstrations. |
| `datagen::REACH_TASK` | The task of every reach demonstration. |
| `datagen::Demonstration` | One time-parameterized episode in `worlds[world]`. Fields: `origin`, `world`, `task`, `goal`, `trajectory`, `gripper`, `carried`. |
| `datagen::Carried` | An obstacle that moves during an episode: its index among the world's obstacles and its pose (the obstacle's own frame: centre and rotation) at each sample. Fields: `obstacle`, `poses`. |
| `datagen::DemoOptions` | How `demonstrations` solves, plans, perturbs and times its episodes. Fields: `ik`, `plan`, `recovery`, `start_noise`, `speed_scale`, `dt`, `rng_seed`. |
| `datagen::demonstrations(device, worlds, goals, o)` | Reach-to-pose demonstrations for each goal, followed by recoveries from perturbed states of those demonstrations. |
| `datagen::PickPlace` | One pick-and-place task: pick up the cuboid `object` of `worlds[world]` from above and set it down with its centre and rotation at `place`, or turned onto itself where it cannot be set down so (half a turn, or a quarter for a square footprint: the box looks the same). Fields: `world`, `object`, `place`, `support`. |
| `datagen::PickPlaceOptions` | How `pick_and_place` and `handover` grasp, move and time their episodes. Fields: `task`, `approach`, `grasp_depth`, `max_width`, `gripper_time`, `speed_scale`, `dt`, `rng_seed`. |
| `datagen::pick_and_place(device, worlds, tasks, o)` | Pick-and-place demonstrations, one per task that every step succeeds for; the others are skipped. |
| `datagen::Handover` | One handover: hand `from` picks up the cuboid `object` of `worlds[world]` and brings it to `meet`, where hand `to` takes it; then hand `to` sets it down at `place`. Fields: `world`, `object`, `from`, `to`, `meet`, `place`, `support`. |
| `datagen::handover(device, worlds, tasks, o)` | Handover demonstrations between two hands, one per task that every step succeeds for; the others are skipped. |
| `npy::ExportOptions` | How `export` writes the arrays. Fields: `metadata`. |
| `npy::export(root, robot, worlds, demos, o)` | Writes `demos` under `root`, which must not already hold a dataset. |
| `lerobot::ExportOptions` | How `export` writes a dataset. Fields: `robot_type`, `data_files_size_in_mb`. Feature `lerobot`. |
| `lerobot::export(root, robot, worlds, demos, o)` | Writes `demos` of `robot` in `worlds` as a LeRobot v3.0 dataset under `root`, which must not already hold one. Feature `lerobot`. |

## Shared types

Guide: [robots.md](robots.md) for poses and frames.

| | |
|---|---|
| `Pose` | A rigid placement: a position, then a rotation about it. Fields: `position`, `rotation`. |
| `Pose::IDENTITY` | No translation, no rotation. |
| `Pose::new(position, rotation)` | At `position`, turned by `rotation`. |
| `Pose::mul_pose(other)` | `other`, given in this pose's frame, in the frame this pose is given in. |
| `Pose::is_unit()` | Whether it is finite with a unit rotation (to 1e-3): a pose every call that takes one accepts. |
| `Pose::inverse()` | The frame this pose is given in, in this pose's frame. |
| `Solved` | A problem that has a solution: its position in the batch, the problem itself and its best solution (a configuration for IK, a path's `[points, dof]` B-spline control points for planning). Fields: `index`, `problem`, `solution`. |
| `StartMotion` | How the robot is already moving where a plan starts: joint velocity and acceleration. Fields: `velocity`, `acceleration`. |
| `JointTrajectory` | One trajectory sampled every `dt` seconds, row-major `[len, dof]`. Fields: `dof`, `dt`, `duration`, `positions`, `velocities`, `accelerations`. |
| `JointTrajectory::len()` | The number of samples. |
| `JointTrajectory::is_empty()` | Whether there are no samples. |
| `Screw` | A line a thing turns about, and how far it moves along the line as it turns: a knob or a valve's wheel turns about its axis, a lever about its hinge, and a cap about its axis as its thread carries it along. Fields: `point`, `direction`, `pitch`. |
| `Screw::about(point, direction)` | About the line through `point` along `direction`, moving nothing along it. |
| `Screw::carry(pose, angle)` | `pose` carried `angle` radians about the line, right-handed about `direction`, and `pitch * angle` along it. |
| `Screw::path(pose, angle, precision)` | The poses a frame at `pose` passes through carried `angle` radians about the line, after `pose` and up to it carried all the way (`carry`), as `ToolPath::waypoints` takes them: near enough together that the straight moves `follow` makes between them stray at most `precision` (meters) from the frame's true path. |
| `Error` | Every error batchplan returns, by what a host can do about it. Variants: `Input`, `Load`, `Gpu`, `Threads`, `Unsafe`, `Write`. |
| `error::Result` | What batchplan's functions return. |
| `rng::Rng` | SplitMix64: a small generator whose numbers depend only on its seed. |
| `rng::Rng::new(seed)` | A generator starting from `seed`. |
| `rng::Rng::next_u64()` | The next 64 random bits. |
| `rng::Rng::uniform()` | Uniform in [0, 1). |
| `rng::Rng::range(lo, hi)` | Uniform in [`lo`, `hi`). |
| `rng::Rng::normal()` | Standard normal (Box-Muller). |
| `glam` | The math types in batchplan's interface (`Vec3`, `Quat`), so callers use the same version. |
