# Worlds and perception

A `World` holds obstacles, each by the `ObstacleId` that `world.add(obstacle)` gave it, which no other obstacle's removal changes (`world[id]`); an obstacle carries its name and the links allowed to touch it. Worlds are uploaded to a [`Device`](devices.md) once (`device.upload(&worlds)`) and stay there. Every IK and planning call takes the uploaded `Worlds`, and each problem names its world by its place among them, a `WorldId`: the first, `WorldId(0)`, unless it sets another.

## Obstacles

An `Obstacle` is a `Shape` placed by a `pose` (its centre and rotation), with a `name` and its `touch`es.

| `Shape` | In its own frame |
|---|---|
| `Cuboid { half_extents }` | a box |
| `Sphere { radius }` | a sphere (placed with no rotation: it has no axes to turn) |
| `Cylinder { radius, half_height }` | a solid cylinder along its z axis |
| `Capsule { radius, half_length }` | a capsule around its z segment |
| `Sdf { grid }` | a signed distance grid, for any other shape |

`Obstacle::cuboid(center, half_extents)`, `sphere`, `cylinder` and `capsule` build the primitives axis-aligned, `Obstacle::new(shape, pose)` any, and `.named("table")` names one. `.placed(pose)` replaces an obstacle's frame with `pose`, whereas `.transformed(pose)` composes `pose` on top of its existing frame (`self.placed(pose.mul_pose(self.pose))`), keeping any local offset and rotation when moving a body's shapes. `Obstacle::from(grid)` puts a grid in world coordinates, where grids built from points and depth images belong. Primitives are exact.

## Changing a scene

Uploaded `Worlds` never change: a scene that changes is uploaded again. To move one obstacle, change it in your `World` (`world[id].pose = moved`) and upload the worlds; to take one out, `world.remove(id)`, which takes its touches with it and leaves every other id as it was. Every call after that takes the new `Worlds`, and the old ones stay valid for calls already holding them. An upload prepares each obstacle for the CPU's checks and, on a GPU, writes one buffer: 512 tabletop worlds took 0.1–0.2 ms on the M4 Pro ([Benchmarks](benchmarks.md#gpu-and-cpu-throughput)). A distance grid adds its values, uploaded once however many worlds share its `Arc`. So uploading per motion or per camera frame is cheap; what costs is building a grid from a depth image, not uploading it. Worlds work on every device made from the one they were uploaded to with `Device::with_robot`, as long as their touches name links both robots have.

## Allowed contacts

A grasp touches what it grasps. An obstacle's `touch` lists links that may touch it, as MoveIt's allowed collision matrix does for a scene: contact between them is not a collision, while every other link still keeps clear of the obstacle, and the touching links of every other obstacle. IK, planning, trajectory optimization, `Device::evaluate` and `MeshModel` all skip those pairs. `robot.hand_links(hand)` names a hand's links: the first link at or above its frame with collision spheres, and everything below it, its fingers included.

```rust,no_run
use batchplan::glam::Vec3;
use batchplan::{
    Device, Error, Hand, Obstacle, PlanOptions, PlanProblem, Robot, RobotOptions, Touch, World,
};

fn main() -> Result<(), Error> {
    let robot = Robot::load("assets/franka/franka_panda.urdf", &RobotOptions::default())?;
    let device = Device::cpu(&robot)?;
    let mut grasp = World::default();
    let can = grasp.add(Obstacle::cylinder(Vec3::new(0.5, 0.0, 0.1), 0.03, 0.06));
    grasp.add(Obstacle::cuboid(Vec3::new(0.5, 0.0, -0.02), Vec3::new(0.4, 0.4, 0.02)));
    // The hand may touch the can it closes on, not the table; the arm may touch neither.
    grasp[can].touch.push(Touch::new(robot.hand_links(Hand(0))));
    let worlds = device.upload(&[grasp])?;
    let (start, goal) = (robot.default_q().to_vec(), robot.default_q().to_vec());
    let problem = PlanProblem::new(start, goal); // goal: the grasp, solved by IK in this world
    let _ = batchplan::plan(&device, &worlds, &[problem], &PlanOptions::default())?;
    Ok(())
}
```

Link names are resolved when the worlds are uploaded, against the device's robot; an unknown name is an input error. A held object is a link of the robot holding it ([holding objects](robots.md#holding-objects)): a table it may rest on names it with `Touch::held(hand)`, the touch of `RobotPart::Held(hand)`, its one spelling, whether the device's robot holds it or not. Links that touch the table a robot stands on in every configuration need a touch too: `world.add_always_touching(&robot)` adds them ([mounted robots](robots.md#collision-spheres)).

**Guarded surface sliding and per-pair clearance bounds.** A plain `Touch::new` ignores contact between the link and obstacle altogether (`clearance: None`), which can let a hand plunge through a tabletop or fixture. A touch with a `clearance`, `Touch { clearance: Some(-0.004), ..Touch::new(links) }` (or `..Touch::held(hand)` for what a hand holds), sets a per-pair minimum signed distance instead:
- `clearance <= 0.0` (e.g. `0.0` or `-0.004` m for 4 mm sphere overhang) bypasses the planner's global standoff clearance and soft repulsion so the hand or held object can slide smoothly along a tabletop, rack divider or enclosure mouth, while still colliding, repelling and reporting contacts if spheres penetrate deeper than `clearance`.
- `clearance > 0.0` (e.g. `0.02` m) requires at least `clearance` meters of separation everywhere (IK, planning, `follow`, `evaluate`, `clearance`, `contacts`).

## Scenes

`World::load(path, &SdfOptions)` reads the static geometry of an MJCF or OpenUSD scene as obstacles. Planes become slabs and ellipsoids their bounding boxes. Meshes become distance grids of their convex hulls where the format collides them that way: MJCF always (as MuJoCo does), USD when `physics:approximation` is `convexHull`. Other USD approximations use the exact mesh.

### Bodies that move

`World::load` reads what a scene file fixes in place. What moves, `World::bodies(path, &SdfOptions)` reads: the bodies a simulator moves, by name, each with its collision shapes in its own frame. `body.at(pose)` places them with the body's frame at `pose`, as the simulator has it now: MuJoCo's `data.xpos` and `data.xquat` for the body, whose quaternion puts its scalar first (reorder it for glam; in Python, pass `scalar_first=True` to `Pose`). Together the two hold every colliding shape of the file but the robot's, each once. Both keep the file's names: `World::load` names each obstacle (`Obstacle::name`) for the body it belongs to, or a geom of the world body by its own name, and a body's shapes are named for it, which `world.add_body(&body, pose)` adds and gives the ids of, so `world.named("table")` gives a task's `support` and the obstacles a `Touch` goes on.

- In MJCF, a body is a named body directly in the world body whose subtree has no joint but a free joint of its own (`<freejoint>`, or `type="free"`, from its class or its body's `childclass` too), or none on a mocap body (`mocap="true"`). `body.pose` is its frame where the file places it.
- Its shapes are the colliding geoms of its whole subtree, nested bodies included, read as `World::load` reads them: primitives exact, meshes as distance grids of their convex hulls laid out by the options.
- A body with any other joint in its subtree (a door, a lidded box, a robot) is not one. Jointless bodies that are not mocap bodies, and geoms placed in the world body itself, are `World::load`'s. An unnamed mocap body stays in `World::load`'s world, since nothing could place it; an unnamed free body fails the load, as it fails `World::load`. A body whose geoms collide with nothing is returned with no shapes.
- MuJoCo moves the frame of a free body without children to its inertial frame where `<compiler alignfree="true"/>` or `<freejoint align="true"/>` says so, and its shapes, placed by the frame it reports, would be misplaced: `World::bodies` refuses such a body by name. Set the attribute false, for all bodies or on that body's `<freejoint>`.
- In OpenUSD (feature `usd`), a body is a rigid body (`PhysicsRigidBodyAPI`) that no joint names as `physics:body0` or `physics:body1`, free or kinematic, with the colliders it owns; `World::load` reads the colliders outside rigid bodies, so the split holds there too. `Robot::load` keeps such a body as a link fixed where it is authored.

`scripts/validate_bodies.py` checks all of this against MuJoCo itself, on its own scenes or yours. In Python, `World.sync_from_mujoco(model, data, robot=robot, exclude=...)` also reads every live colliding MuJoCo geom directly from `(model, data)` at its current `geom_xpos` and `geom_xmat` (including concave multi-geom fixtures, rotated cylinders, articulated flaps/doors/drawers, and cached convex-hull distance grids for meshes), and gives with the world the obstacle id of each geom it added, by MuJoCo geom id.

```rust,no_run
use batchplan::glam::{Quat, Vec3};
use batchplan::{Error, Pose, SdfOptions, World};

/// Where the simulator has a body now: MuJoCo's `data.xpos` and `data.xquat` for the body.
fn simulator(name: &str) -> ([f64; 3], [f64; 4]) {
    let _ = name;
    ([0.0; 3], [1.0, 0.0, 0.0, 0.0])
}

fn main() -> Result<(), Error> {
    let grids = SdfOptions::default();
    let fixed = World::load("scene.xml", &grids)?;
    let bodies = World::bodies("scene.xml", &grids)?;
    // At every step: the fixed obstacles, and every body where the simulator has it now.
    let mut world = fixed.clone();
    for body in &bodies {
        let (p, q) = simulator(&body.name);
        let position = Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32);
        // MuJoCo puts the quaternion's scalar first, glam last.
        let rotation = Quat::from_xyzw(q[1] as f32, q[2] as f32, q[3] as f32, q[0] as f32);
        world.add_body(body, Pose::new(position, rotation));
    }
    Ok(())
}
```

## Distance grids

An `SdfGrid` holds signed distances on a regular grid, stored as half floats and interpolated trilinearly on both devices. Worlds can share a grid through its `Arc`, and devices and exporters then store it once. `SdfOptions` lays grids out (1 cm voxels and 15 cm padding by default).

- **`SdfGrid::from_mesh(&vertices, &triangles, &options)`**: signed distances of a closed triangle mesh: to its nearest face, negative where the surface winds around the point. A mesh may hold several closed shells, as a CAD table's top and legs: where they overlap it is their union, a shell facing in is solid as one facing out is, and a shell facing in inside one facing out is a cavity. A shell that crosses itself is solid wherever it encloses space. Two limits: where two shells that face opposite ways overlap, the overlap reads free; and inside a solid, a face buried in another shell still counts as the nearest, so the depth read near it is less than the true one. Open or non-manifold meshes have no inside and are refused with the reason.
- **`SdfGrid::from_points(&device, &points, &options)`**: voxels holding a point are solid. A closed surface's inside reads as free beyond its shell.
- **`SdfGrid::from_depth(&device, &image, robot_mask, behind, &options)`**: one depth image (below).
- **`OccupancyMap`**: depth images fused over time (below).

**Grids err toward collision.** Each grid point holds at most the true signed distance (for points and depth images, the distance to the solid voxels as cubes), lowered by half a voxel diagonal: the most trilinear interpolation can overestimate by. A built grid therefore never reads farther from an obstacle than its geometry, and a wall thinner than a voxel still blocks. In return, obstacles grow: by up to a voxel diagonal for meshes, and about three voxels for points and depth images.

**Padding.** Outside its box, a grid reads the value at the nearest box point plus the distance to it. That is exact for collision checking when the box reaches beyond every surface by at least the collision margin plus the robot's largest sphere radius, which `SdfOptions::padding` sets. A grid's diagonal is limited to 4,096 voxels.

## Depth images

A `DepthImage` is one frame: z distances in meters row by row (zero, negative or non-finite where a pixel has no reading), its width, pinhole `Intrinsics`, and the camera's pose (OpenCV axes: x right, y down, z forward). `image.points(robot_mask)` gives each pixel's reading as a point in the frame the camera is posed in, pixel `i` being column `i % width` of row `i / width` with its centre at those whole coordinates, and `None` where the pixel has no reading or reads the robot (below). `from_depth` classifies each voxel by projecting its centre into the image, so an 8×8 time-of-flight array gives solid surfaces rather than 64 points. Dense images also mark the voxel of every pixel. Unobserved space is:
- free outside the image and along pixels without a reading;
- free or solid behind observed surfaces, as `Occlusion` says (`Occlusion::Occupied` is the safe choice for a single view that does not see the robot). `Occlusion::Band(distance)` makes solid only what lies within `distance` behind an observed surface in depth (along the camera's z axis), and space past it free: a drawer pulled out over a table walls in `distance` below what the camera sees of it, not the space under it down to the table. The band grows toward collision as surfaces do, and a band of 0 is `Occlusion::Free`.

### Readings between two surfaces

A depth camera reads a pixel that covers both a near surface and what lies behind it somewhere between the two. Those readings are points in mid-air along every edge: obstacles where nothing is, in the space beside an object that a hand reaches into. `image.filtered(&DepthFilter { noise, ..Default::default() })` gives the image's depths with them left out (0, as a pixel without a reading), for an image that the mask, the points, a surface, a grid and a map then read, as the example under [Fused maps](#fused-maps) does.

A reading is left out where, along a row, a column or a diagonal through its pixel, the pixel on one side is nearer by more than one surface can step, or has no reading, and the pixel on the other side is farther by more than that, or has no reading, at least one of the two a step. What one surface can step between two pixels is the width they are apart at that depth times the tangent of `steepest` (80 degrees from square on to the rays that meet it, at the image's middle; a few degrees steeper toward the corners of a wide lens), and `deviations` (4) of the noise in the difference of two readings. `noise` gives a reading's standard deviation at depth z as `noise[0] + noise[1] z + noise[2] z²`: for a stereo camera `[0, 0, e / (f b)]`, with a disparity error of `e` pixels, a focal length of `f` pixels and `b` meters between its two cameras. So:
- the surface in front keeps its readings up to its outline, and so does what lies behind it. A wire one pixel wide stays, and so does what is seen through a slit;
- a reading with a step on one side and no reading straight across from it goes: what the camera did not read there may be the other surface, as in the strip beside a near object that only one of a stereo camera's two cameras sees;
- depth without noise loses those readings and surfaces seen more edge-on than `steepest`, and nothing else. Depth with noise the filter is not told of loses readings of flat surfaces too, wherever noise sets neighbours that far apart;
- mixed readings that agree with one another stay, a few pixels along an edge. Fusing more than one image clears those: a view that sees through them counts against them.

It runs on the calling thread and takes as long whatever the image holds ([timings](benchmarks.md#perception)).

### Masking the robot

A camera that sees the arm would make it an obstacle to itself. `image.robot_mask(&robot, &q, padding, &holding)` says which of the image's readings are the robot's at configuration `q` (`RobotMask::on_robot`, a flag per pixel): those whose points lie inside its collision spheres grown by `padding`, or within `padding` of an object a hand holds. `holding` names those objects, a `Held` each as a problem's `holding` takes one, placed where its hand holds it and with the fingers where it locks them; `&[]` for a robot that holds nothing. With the mask passed to `from_depth`, `OccupancyMap::integrate` or `Surface::from_depth`:
- readings of the robot and of what it holds are not obstacles, and every other reading stays one, between the camera and the arm or past it. A reading is judged by where its point lies, not by what its ray passed: a camera the hand carries stands inside or beside the hand's grown spheres, and keeps all it sees past the hand;
- the space in front of the arm and the space it and what it holds fill are free, even with `Occlusion::Occupied`: nothing else can be where the robot is;
- the space only the arm hides (its shadow) is solid under `Occlusion::Occupied` and free under `Occlusion::OccupiedExceptRobotShadow`, which keeps what other surfaces hide solid. No camera sees behind the arm, so under `Occupied` its shadow walls in the space the arm reaches through next. What the shadow holds is unknown either way; `OccupiedExceptRobotShadow` accepts that so the arm can move, and so does `Occlusion::Band`. In maps, a voxel is shadow while only the robot has hidden it: once an image observes it, or hides it behind another surface, it is not shadow again, whatever the order of the images.

Grids from depth images grow toward collision by about three voxels, so set the mask's `padding` above that (4 cm for 1 cm voxels); otherwise the robot's surface touches the space it hides. The padding is also what covers a sensor's errors at the arm's outline: a pixel that mixes the arm with what lies behind it reads somewhere between the two, and such a reading farther than the padding behind the arm is the world's to the mask.

### Shapes the caller holds

A cell's fixtures and the objects a caller has measured as shapes are obstacles of their own in the `World`. Fused into a map as well, each would be held twice, and what reads of it would grow toward collision around the shape itself. `mask.with_shapes(&device, &image, &shapes, margin)` leaves them out as the robot is, for the image the mask was made of:
- a reading within the margin of a shape is the shape's: no obstacle, the space before it free, and what only it hides shadow;
- the space a shape fills is free in a grid or a map of the image, and with it every voxel that reaches into the shape, its middle within half a voxel's diagonal of it (those `map.part` keeps for it). That holds in every look, seen or not, as for the robot's space, but where the look reads something farther than the margin from every shape: such a reading fills its voxel as anywhere, and in a voxel that reaches into a shape it is kept as long as looks read it;
- a reading farther than the margin from every shape stays a reading like any other. What a shape does not cover, as the handle of a mug measured as a cylinder, is the map's.

`margin` is how far from a shape a reading at depth z may lie and be the shape's, `margin[0] + margin[1] z + margin[2] z²`: what the camera's noise reaches there, as three times a `DepthFilter`'s `noise`, and what the shapes and the camera's pose are off by. What only a shape hides is shadow as what only the robot hides is: solid under `Occlusion::Occupied`, and free under `OccupiedExceptRobotShadow` and `Band`, where a caller that gives shapes takes the space behind them for free.

The readings are told apart on the device's threads. A shape costs by what of it the camera may see: one behind the camera or beside its view costs nothing. A fuse with the mask frees the shapes' space as it frees the robot's, each shape costing by the rows its box spans in the map, and one outside the map nothing ([how](architecture.md#perception-and-training-data), [timings](benchmarks.md#perception)).

`sdf::on_shapes(&device, &shapes, &points, &reach)` says which shape each point lies on, where the mask says only that a reading lies on one: per point, the shape nearest it and the distance to that shape's surface (negative inside it), where that is no more than the point's reach; of shapes as near, the first. A point farther than its reach from every shape lies on none, and so does one given a negative reach, which is how a caller marks a pixel without a reading. A reading's reach is what its camera's noise allows at its depth. It is what a library that tells objects apart asks of the shapes a world is known to hold: a reading on the table is the table's, or the foot of a thing that stands on it. The distances are `Obstacle::distance`'s. Points that lie together, as an image's rows do, cost by the shapes near them, not by how many shapes there are ([timings](benchmarks.md#perception)).

A depth camera also reads the pixels beside a depth jump toward the other surface. Beside the outline of a shape or the arm, such a reading lies between it and what is behind it, farther than the margin or the padding from either, so it stays a reading: an obstacle in mid-air beside the object, where fingers go. The filter ([above](#readings-between-two-surfaces)) leaves out those far from both surfaces and keeps those near one. `mask.with_band(&device, &image, margin, pixels)` flags such readings as the thing's: a reading within `pixels` pixels (along rows, columns and diagonals) of a flagged reading of the robot, of what it holds or of a shape, behind that thing's surface by more than `margin` at its depth (as `with_shapes` takes it), on a ray that, carried on past the reading, does not enter the thing:
- `pixels` is how many pixels beside a jump the camera reads toward the other surface, which its depth method sets: one for a sensor that samples each pixel's disparity a fraction of a pixel off, up to half the window for a stereo block matcher. It is not a number to tune to a scene, and 0 changes nothing;
- a reading whose ray goes on into a thing lies in front of it and is never taken: a table given as a shape takes no reading of what stands on it, at any band and from any view;
- a reading level with a flagged surface is measured against the thing's surface, not against the flagged readings and their noise: within the margin of that surface it is kept;
- given up: an outline read too near, in front of the thing by more than the margin, stays a reading; and the honest readings just behind each flagged outline, `pixels` wide, are taken with the rest, as the table behind an object on it, or an object no shape explains that stands within the band behind another's outline;
- called after `with_shapes`, it grows the shapes' flags with the robot's; called before, the robot's alone. A flag the caller set on a reading of none of these things takes nothing. The space the mask frees in a grid or a map is what it was. Most readings are settled at a cost that goes by the image's pixels times `pixels` ([how](architecture.md#perception-and-training-data), [timings](benchmarks.md#perception)).

`RobotMask::on_robot` holds the flags, one per pixel, and a caller may set more of them: the readings of an object it is about to grasp, as whatever told them apart says, where a fitted shape does not cover the object and its readings would stand in the fingers' way.

## Fused maps

`OccupancyMap::try_new(lo, hi, voxel)` is a fixed grid in the world frame that fuses frames as OctoMap does. Each voxel holds the log-odds that it is occupied: a hit adds 0.85 and a miss subtracts 0.4, clamped to [−2, 3.5]. Something seen once and then seen through three times is free again; something seen in five images or more, nine times. Voxels behind readings, outside the image or beyond the map are not updated. On the CPU device a fuse visits only the voxels it can change, those the image may see, those holding one of its readings and those a mask frees, so its cost follows the view, not the map's size. On the GPU device a fuse sends the map to the device and reads it back, so its cost follows the map's size: a map of 1.8M voxels fuses several times quicker there, and one of 13M quicker on the CPU device (two 640×480 frames in 9.3 ms on the Ryzen's 32 threads against 19 on its Radeon, [Benchmarks](benchmarks.md#perception)). Any device fuses a map, whichever the plans run on, so a caller with a large map fuses it on a CPU device.

Those weights are the map's `Weighing`. `Weighing::Evidence`, the default, suits a stream of frames: what comes and goes settles, and one stray reading (noise, or a mixed pixel the filter kept) is outweighed by the looks that see through it. A caller that looks once every few seconds and acts on each look wants `map.with_weighing(Weighing::Latest)`: each image decides what it sees. A voxel it reads a surface in, or that holds one of its readings, is as surely occupied as a map holds anything (the upper clamp, 3.5), and a voxel its rays pass through is as surely free (the lower, −2). What the image does not see, outside it, behind its surfaces or along pixels without a reading, keeps what earlier images said, and space no image has observed, the robot's shadow and hidden space are marked as under `Evidence`. With a mask, the space the robot, what it holds and the mask's shapes fill is as surely free wherever it is, seen or not. One stray reading is then an obstacle until a look sees through it.

`map.grid(&device, unknown)` makes voxels more likely occupied than not solid, and voxels never observed as `unknown` says. A map keeps no rays, so under `Occlusion::Band(distance)` the band is every unobserved voxel within `distance` of an occupied one, in any direction: in front of a surface too where its pixels had no reading, and beside the view. The robot's shadow stays free. The band builds the grid twice.

```rust,no_run
use batchplan::glam::{Quat, Vec3};
use batchplan::{
    DepthFilter, DepthImage, Device, Error, Intrinsics, Obstacle, Occlusion, OccupancyMap, Pose,
    Robot, RobotOptions, World,
};

fn main() -> Result<(), Error> {
    let robot = Robot::load("assets/franka/franka_panda.urdf", &RobotOptions::default())?;
    let device = Device::gpu(&robot).or_else(|_| Device::cpu(&robot))?;
    let mut map =
        OccupancyMap::try_new(Vec3::new(-0.2, -0.8, -0.1), Vec3::new(1.2, 0.8, 1.0), 0.01)?;
    // Your camera's pose in OpenCV axes (z forward, y down): here 1.5 m up, looking down.
    let camera = Pose::new(
        Vec3::new(0.5, 0.0, 1.5),
        Quat::from_rotation_x(std::f32::consts::PI),
    );
    let intrinsics = Intrinsics {
        fx: 525.0,
        fy: 525.0,
        cx: 319.5,
        cy: 239.5,
    };
    let q = robot.default_q().to_vec(); // the arm's current state
    // A stereo camera's noise: 0.08 pixels of disparity, its two cameras 5 cm apart.
    let filter = DepthFilter {
        noise: [0.0, 0.0, 0.08 / (intrinsics.fx * 0.05)],
        ..Default::default()
    };
    for depth in frames() {
        let image = DepthImage {
            depth: &depth,
            width: 640,
            intrinsics,
            camera,
        };
        let depth = image.filtered(&filter)?; // no readings between two surfaces
        let image = DepthImage {
            depth: &depth,
            ..image
        };
        let mask = image.robot_mask(&robot, &q, 0.04, &[])?; // the arm is not an obstacle
        map.integrate(&device, &image, Some(&mask))?;
    }
    let grid = map.grid(&device, Occlusion::Occupied)?; // never-seen space is solid
    let world = World::new(vec![Obstacle::from(grid)]);
    let _worlds = device.upload(&[world])?;
    Ok(())
}

/// Depth frames from your camera driver.
fn frames() -> Vec<Vec<f32>> {
    vec![vec![1.0; 640 * 480]]
}
```

### What a caller knows, and one object's part

A map holds what the cameras saw. A caller knows more, and says so in the map's frame:

- **`map.free(&shape, margin)`** marks the voxels within `margin` of a shape free, as one image weighed as evidence sees through them, or as they were where cameras saw through them more: where an object stood before the robot carried it away, which no camera has looked at since. One reading there afterwards makes a voxel the shape held occupied again. A shape the world holds as an obstacle of its own is kept out of the map where images are fused, by the mask ([above](#shapes-the-caller-holds)).
- **`map.clear(&shape, margin)`** marks them never observed: what was seen there no longer holds, as where a drawer stood before it was pulled and where it stands now. A grid takes them as it is told to take never-observed space.
- **`map.occupy(&shape, margin)`** marks them occupied, with one hit's weight, or the weight a voxel holds where that is more: a shape the world held as an obstacle of its own goes back into the map when it stops being one. Images fused after it update those voxels as any.
- **`map.part(&region, padding)`** is the map inside one region, as a map of its own that reaches `padding` past the region's bounds (as a grid must reach past the solid it holds, [above](#distance-grids)), every voxel that does not reach into the region left out: no solid in its grid whatever `unknown` says. A voxel reaches into it where its middle lies within half a voxel's diagonal of it, so that a reading on the region's own face is kept whichever side of the face its voxel's middle lies. `map.part(&object, padding)?.grid(&device, Occlusion::Occupied)` is one object as the cameras saw into it: solid where a reading landed or nothing saw past, free where a camera saw in, and nothing around it, where the whole map's grid under `Occupied` would wall in everything no camera has seen. Where the region reaches past the map it was never observed, and past a part it is taken from, it is left out. A part takes no images: fuse into the map and take the part again. Its points cover the region and the padding whatever the map covers, so a region that reaches past the map costs by its own size, and one whose points would number more than 2^26 (67 million), or whose diagonal would reach 4,096 voxels, is an input error, as a grid that large is.
- **`map.counts()`** says how many voxels are occupied, free and never observed, of a part those inside its region: a region with free voxels was seen into, and one that is all occupied and never observed was not.
- **`map.occupied()`** says where: the middles of the voxels `counts` counts as occupied, in the map's frame, and of a part none it leaves out. A caller that keeps the shapes it holds out of the map ([`with_shapes`](#shapes-the-caller-holds)) asks it after each look. Where never-observed space is taken for free (`Occlusion::Free`), none means there is no grid to make, and otherwise `map.part(&bounds, padding)` around them is a grid of what is there and no more.

The shape is any `Obstacle`, turned as it is: a measured object's box, a ball about a grasp, a grid. These run on the calling thread ([timings](benchmarks.md#perception)).

One thing's voxels can also be taken out of the map as a map of their own, for a world that holds them as an obstacle apart from the rest, as a part the fingers may touch:

- **`map.take_readings(&take, &keep, padding, inside)`** takes out the occupied voxels that hold a point of `take` and none of `keep`, and pass `inside(middle, radius)`, the voxel's middle and the radius of the ball around it. It gives them as a part padded by `padding`, with their coordinates and occupancy and nothing else in it, and leaves them free in the map; `None` where it took none. Unknown and never-observed voxels stay.
- **`map.take_surfaces(&device, &views, selected, padding, inside)`** takes them by pixel, for the views whose labels are known: `selected(view, pixel)` says which readings are the thing's. A voxel is taken where a selected reading lands in it or its middle projects to a selected pixel within half a voxel of its depth, and stays where its box, as a camera sees it, meets a reading not selected at that reading's depth. Readings the mask flags count for neither. Unknown voxels, occupied voxels `refined` carried over from a parent no view resolved, and voxels no selected reading hits stay. Earlier looks fused into the map carry no labels: only the views given decide.
- **`map.refined(&device, &views, divisions)`** is the map with each voxel cut into `divisions` per edge, the views (an image and its mask each) fused again into the smaller voxels. Where the views show nothing, a smaller voxel keeps its parent's state; an occupied voxel no view reads again stays occupied throughout, as the views cannot place its matter more finely. A reading stays occupied though another view sees past it, the robot's shadow stays shadow only while no surface has hidden it, and a part's left-out voxels stay left out.
- **`OccupancyMap::from_shape(&shape, &options)`** is a map of one primitive (a distance grid is an input error), laid out as `options` lays out a grid: solid in every voxel whose middle lies within half a voxel's diagonal of the shape, so every voxel its surface crosses, and free elsewhere.

`examples/depth.rs` renders a 640×480 depth image of a tabletop scene, builds a grid of 172×192×72 points from it, and plans Panda reaches with the grid as the only obstacle. IK reaches 48 of 64 grasp targets (the others lie in the camera's shadow, which `Occlusion::Occupied` treats as solid); all 48 plan, and their closest approach to the true scene is 27.0 mm.

## With a perception library

batchplan reads depth; it does not say what things are. It cleans a camera's depths, says which readings are the robot's, keeps what the cameras saw of space and gives its distance field. A library that says what things are (which pixels are one thing, its shape, what it stands on, what is still there while hidden) meets batchplan at plain data, and batchplan depends on none. The program below stands in for any:

| | batchplan | The perception library |
|---|---|---|
| A camera's depths | Leaves out the readings between two surfaces (`filtered`) and says which are the robot's (`robot_mask`), for both to read | Reads them, with the robot's flags (`RobotMask::on_robot`) |
| Things | Takes each as a shape (an `Obstacle` in the `World`, a problem's `holding` once picked, and left out of the map by `with_shapes`) and as flags per pixel (`Surface::from_depth`, for `grasps_on`, `rests_on` and `falls_into`); gives the distance to a shape known beforehand (`obstacle.distance(point)`) | Tells them apart, measures each as a shape, says what each stands on, and keeps the ones no camera can see |
| Space | Holds what the cameras saw free, filled or never (`OccupancyMap`), and gives its distance field (`grid`, `part`) | Nothing |

### One memory for each thing

A scene remembered twice, as objects and as voxels, has to be kept in step by whoever uses both, and a fact said to one and not the other leaves a ghost. So each thing has one memory:

- **What the caller holds as a shape is left out of the map** ([above](#shapes-the-caller-holds)): the robot, what a hand holds, the cell's fixtures, and the objects the perception library measured, seen or kept unseen. The shape itself is the obstacle.
- **Everything else the cameras read is the map's**: what no object was made of, what a shape does not cover, and a thing whose shape is a poor solid, as a cabinet with a drawer open, for which the perception library's box only names a region (`map.part`).
- **A plan is checked against both together**, the shapes and the map's grid. Nothing is taken out of that but readings within the margin of a shape, and what a voxel that reaches into one held from looks that read it no longer, so where the two differ the plan is the more careful one. Three choices give some of that up, and are the caller's to make: an occlusion rule under which shadow is free, readings it flags itself, and a band behind the mask's flags ([above](#shapes-the-caller-holds)). The band's readings belong to no memory: they are left out as the shape's are, the ones a camera reads behind its outline and with them what lies just behind it. What stands in front of a shape, its rays going on into the shape, keeps its readings in the map.

```rust,no_run
use batchplan::glam::{Quat, Vec3};
use batchplan::{
    DepthFilter, DepthImage, Device, Error, Intrinsics, Obstacle, Occlusion, OccupancyMap, Pose,
    Robot, RobotOptions, Surface, Weighing, World,
};

/// Stands in for a perception library: what it says one look shows.
mod perception {
    use batchplan::Obstacle;
    use batchplan::glam::Vec3;

    /// The objects a look found, each measured as a shape, and per pixel which object its
    /// reading is of.
    #[derive(Default)]
    pub struct Scene {
        pub shapes: Vec<Obstacle>,
        pub object: Vec<Option<usize>>,
    }

    /// One camera's depths, which of them are the robot's and the distance to each shape known
    /// beforehand, after the scene before.
    pub fn look(
        depth: &[f32],
        robot: &[bool],
        known: &[&(dyn Fn(Vec3) -> f32 + Sync)],
        previous: Scene,
    ) -> Scene {
        let _ = (robot, known);
        Scene {
            shapes: previous.shapes,
            object: vec![None; depth.len()],
        }
    }
}

fn main() -> Result<(), Error> {
    let arm = Robot::load("assets/franka/franka_panda.urdf", &RobotOptions::default())?;
    let device = Device::gpu(&arm).or_else(|_| Device::cpu(&arm))?;
    let q = arm.default_q().to_vec();
    // The cell, known without looking: a table.
    let fixtures = [Obstacle::cuboid(
        Vec3::new(0.5, 0.0, -0.05),
        Vec3::new(0.5, 0.6, 0.05),
    )];
    // A caller that looks now and then lets each look decide what it sees.
    let mut map =
        OccupancyMap::try_new(Vec3::new(-0.2, -0.8, -0.1), Vec3::new(1.2, 0.8, 0.9), 0.01)?
            .with_weighing(Weighing::Latest);

    // One look. The depths come from your camera driver.
    let depth = vec![1.0; 640 * 480];
    let intrinsics = Intrinsics {
        fx: 525.0,
        fy: 525.0,
        cx: 319.5,
        cy: 239.5,
    };
    let image = DepthImage {
        depth: &depth,
        width: 640,
        intrinsics,
        camera: Pose::new(
            Vec3::new(0.5, 0.0, 1.5),
            Quat::from_rotation_x(std::f32::consts::PI),
        ),
    };
    // batchplan: the depths without readings between two surfaces, and the robot's readings.
    let filter = DepthFilter {
        noise: [0.0, 0.0, 0.08 / (intrinsics.fx * 0.05)],
        ..Default::default()
    };
    let depth = image.filtered(&filter)?;
    let image = DepthImage {
        depth: &depth,
        ..image
    };
    let robot = image.robot_mask(&arm, &q, 0.04, &[])?;

    // The perception library: what things there are. After a pick, a place or a pull, the scene
    // passed in says so: that is the one place such a fact is said.
    let distances: Vec<Box<dyn Fn(Vec3) -> f32 + Sync>> = fixtures
        .iter()
        .map(|fixture| Box::new(move |p| fixture.distance(p).value) as _)
        .collect();
    let known: Vec<&(dyn Fn(Vec3) -> f32 + Sync)> = distances.iter().map(|d| &**d).collect();
    let scene = perception::look(&depth, &robot.on_robot, &known, perception::Scene::default());

    // What is held as a shape is left out of the map: a reading is a shape's within three
    // deviations of the camera's noise and the 5 mm this cell's shapes and camera are known
    // to, and the space each shape fills is free there. Noise alone would leave a camera
    // stated without any a margin of zero. This camera reads the pixel beside each depth jump
    // toward the other surface: behind a shape's outline, on a ray that goes on past the shape,
    // that reading is the shape's too.
    let shapes: Vec<Obstacle> = fixtures.iter().chain(&scene.shapes).cloned().collect();
    let margin = [0.005, 0.0, 3.0 * filter.noise[2]];
    let held = (robot.clone())
        .with_shapes(&device, &image, &shapes, margin)?
        .with_band(&device, &image, margin, 1)?;
    map.integrate(&device, &image, Some(&held))?;

    // The world a plan is checked against: the shapes, and whatever was read that none
    // explains. Where they explain all of it, there is no grid to make.
    let mut obstacles = shapes;
    if map.counts().occupied > 0 {
        obstacles.push(Obstacle::from(map.grid(&device, Occlusion::Free)?));
    }
    let _worlds = device.upload(&[World::new(obstacles)])?;

    // Grasps and rests of one object are taken on its pixels: the library's labels are the
    // surface's flags, and the robot's mask alone stays the surface's mask.
    let object: Vec<bool> = scene.object.iter().map(|of| *of == Some(0)).collect();
    let _surface = Surface::from_depth(&device, &image, &object, Some(&robot), 0.005)?;
    Ok(())
}
```

The `perception` module stands in for the library; every call on batchplan's side is as a program run against one makes it, with the library's shapes turned into `Obstacle`s field for field.

Said once, each to the memory that holds the thing:
- **picked, placed, or gone**: to the scene. The map never held the object, so there is nothing to mark, and an object someone took away leaves the world in the look that sees its place empty;
- **an object kept unseen**, as one the arm hides: it stays a shape, and the map reads free where it stands because the shape explains that space. If someone took it meanwhile, plans stay clear of it until a camera sees through;
- **a pull or a push of something the map holds**, as a drawer: to the map, `map.clear(&shape, margin)` where it stood and where it stands.

A thing passes from one memory to the other as the map weighs images ([`Weighing`](#fused-maps)). One that becomes a shape is no longer read from that look on, but what earlier looks filled around it stays until seen through: `map.free(&shape, reach)` before the look is fused frees it at once, with a reach of the mask's margin and half a voxel's diagonal, so that it takes the voxels its readings fell in; after the fuse it would take what that look read beside the shape as well. One that stops being a shape is read from that look on, and solid once its readings outweigh the looks that saw its place empty, three at most; `map.clear(&shape, reach)` where it stood makes its first reading count. In a map where one image decides, as a caller that looks now and then wants, a thing that stops being a shape is solid at its first reading, and one that becomes a shape is free in that look as far as its voxels reach into it; `free` is then only for readings that lay farther from the shape than that.

Never-observed space is taken two ways, by where it lies:
- Around the scene it is free, as it is for a world of shapes alone: `map.grid(&device, Occlusion::Free)`, and none where `map.occupied()` gives no point. Where it gives a few, the grid of a `map.part` around them is all there is to make, however large the map.
- Inside a region the map holds for one large object it is solid: `map.part(&region, padding)?.grid(&device, Occlusion::Occupied)`. The copy the first grid is made of has that region marked free as far as the part reaches, `free(&region, 0.5 * 3f32.sqrt() * voxel)`, so the object's matter is in one grid only.

### An optional crate on this seam

`batchplan-miru` is one perception library built on this seam; batchplan does not depend on it. It tells objects apart in depth, keeps one memory of them across looks, gives the world to plan each step against, and finds grips of what the cameras measured. [Its README](../miru/README.md) has the `Cargo.toml` line and an example.

## Building grids on the GPU

Point clouds, depth images and maps become grids on the device they are given: in compute kernels on a GPU, on its threads on the CPU device ([how](architecture.md#perception-and-training-data)). A mask costs by the pixels the robot covers and, where it is used, by the volume it fills, not by how many spheres cover it: a robot fitted with several hundred spheres costs a frame what one of a few dozen does. [Benchmarks](benchmarks.md#perception) times every call for a 640×480 image on both machines.

- **The distance transform is exact on both devices**: Felzenszwalb and Huttenlocher's separable transform in integers, so GPUs and CPUs build identical grids from the same occupancy.
- **Classification projects voxel centres in floating point**, so a voxel within rounding of a pixel's edge may land either way: 70 of 1.67 million voxels on Metal, 51 on Mesa's RADV, for a 640×480 image of a table with the arm before it, masked out.
