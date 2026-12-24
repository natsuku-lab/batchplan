# Worlds and perception

A `World` holds the obstacles of one scene: each a shape placed by a pose, with a name and the parts of the robot allowed to touch it. `device.upload(&worlds)` prepares a batch of worlds once; every call takes the uploaded `Worlds`, and each problem names its world by its place in that batch, a `WorldId` (the first unless it sets another). What cameras see becomes distance grids in a world ([below](#distance-grids)).

```rust,no_run
use batchplan::glam::Vec3;
use batchplan::{
    Device, Error, Hand, Obstacle, PlanOptions, PlanProblem, Robot, RobotOptions, Touch, World,
};

fn main() -> Result<(), Error> {
    let robot = Robot::load("assets/franka/franka_panda.urdf", &RobotOptions::default())?;
    let device = Device::cpu(&robot)?;
    let mut world = World::default();
    let table = Obstacle::cuboid(Vec3::new(0.5, 0.0, -0.02), Vec3::new(0.4, 0.4, 0.02));
    world.add(table.named("table"));
    let can = world.add(Obstacle::cylinder(Vec3::new(0.5, 0.0, 0.1), 0.03, 0.06).named("can"));
    // The hand may touch the can it closes on, not the table; the arm may touch neither.
    world[can].touch.push(Touch::new(robot.hand_links(Hand(0))));
    // Links that touch the table the robot stands on in every configuration may touch it.
    world.add_always_touching(&robot);
    let worlds = device.upload(&[world])?;
    let start = robot.default_q().to_vec();
    let problem = PlanProblem::new(start.clone(), start); // in the first world
    let _ = batchplan::plan(&device, &worlds, &[problem], &PlanOptions::default())?;
    Ok(())
}
```

## Obstacles

An `Obstacle` is a `Shape` placed by a `pose`, with a `name` and its `touch`es. `world.add(obstacle)` gives its `ObstacleId`, which no other obstacle's removal changes: `world[id]`.

| `Shape` | In its own frame |
|---|---|
| `Cuboid { half_extents }` | a box |
| `Sphere { radius }` | a sphere (placed with no rotation) |
| `Cylinder { radius, half_height }` | a solid cylinder along its z axis |
| `Capsule { radius, half_length }` | a capsule around its z segment |
| `Sdf { grid }` | a signed distance grid, for any other shape |

`Obstacle::cuboid(center, half_extents)`, `sphere`, `cylinder` and `capsule` build the primitives axis-aligned, `Obstacle::new(shape, pose)` any, and `.named("table")` names one. `.placed(pose)` replaces an obstacle's frame, and `.transformed(pose)` composes `pose` on top of it, keeping a body's local offsets. `Obstacle::from(grid)` puts a grid built in world coordinates in a world. Primitives are exact.

## Changing a scene

Uploaded `Worlds` never change. To move an obstacle, change your `World` (`world[id].pose = moved`; `world.remove(id)` takes one out with its touches) and upload again; calls already holding the old `Worlds` keep them. Uploads are cheap: 512 tabletop worlds took 0.1–0.2 ms on the M4 Pro ([Benchmarks](benchmarks.md#gpu-and-cpu-throughput)), and a grid uploads once however many worlds share its `Arc`. What costs is building a grid from a depth image, not uploading it. Worlds serve every device made from theirs with `Device::with_robot`, as long as their touches name links both robots have.

## Allowed contacts

A grasp touches what it grasps. An obstacle's `touch` lists parts of the robot that may touch it, as MoveIt's allowed collision matrix does: contact between them is not a collision anywhere batchplan checks one, and every other link keeps clear. `robot.hand_links(hand)` names a hand's links, its fingers included. Names are resolved at upload against the device's robot; an unknown one is an input error.

- **What a hand holds** is `Touch::held(hand)`, as the table an object is set down on ([holding objects](robots.md#holding-objects)).
- **The table the robot stands on**: `world.add_always_touching(&robot)` adds a touch for each link that touches it in every configuration ([mounted robots](robots.md#collision-spheres)).
- **Sliding along a surface.** A plain touch ignores contact altogether, which can let a hand plunge through a tabletop. `Touch { clearance: Some(-0.004), ..Touch::new(links) }` (or `..Touch::held(hand)`) lets spheres graze 4 mm into the surface and slide along it without the planner's standoff, and still collides deeper; a positive clearance requires that much separation.

## Scenes

`World::load(path, &SdfOptions)` reads the static geometry of an MJCF or OpenUSD scene as obstacles, named for the bodies they belong to. Planes become slabs and ellipsoids their bounding boxes; meshes become distance grids of their convex hulls where the format collides them so (MJCF always, as MuJoCo does; USD where `physics:approximation` is `convexHull`), and of the exact mesh otherwise.

### Bodies that move

`World::bodies(path, &SdfOptions)` reads what a simulator moves: each body by name, with its collision shapes in its own frame. `world.add_body(&body, pose)` adds them where the simulator has the body now and gives their ids. With `World::load` that is every colliding shape of the file but the robot's, each once, and `world.named("table")` finds a task's `support` or where a touch goes.

- **In MJCF** a body is a named child of the world body whose subtree has no joint but a free joint of its own, or none on a mocap body. A body with any other joint (a door, a robot) is not one; an unnamed free body fails the load.
- **MuJoCo's `alignfree`** moves a childless free body's frame to its inertial frame, which would misplace its shapes: `World::bodies` refuses such a body by name; set the attribute false.
- **In OpenUSD** a body is a rigid body that no joint names, with the colliders it owns.

MuJoCo's body quaternions put the scalar first: reorder them for glam (in Python, `Pose(..., scalar_first=True)`). `scripts/validate_bodies.py` checks all of this against MuJoCo itself. In Python, `World.sync_from_mujoco(model, data, robot=robot, exclude=...)` reads every live colliding geom where MuJoCo has it, and gives the obstacle id of each.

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

An `SdfGrid` holds signed distances on a regular grid (half floats, interpolated trilinearly on both devices), for any shape that is not a primitive. Worlds that share a grid's `Arc` store it once. `SdfOptions` lays a grid out (1 cm voxels, 15 cm padding by default); `Obstacle::from(grid)` puts it in a world.

| Build | From | Inside |
|---|---|---|
| `SdfGrid::from_mesh(&vertices, &triangles, &options)` | a closed triangle mesh, one shell or several | negative where the surface winds around a point; open meshes are refused |
| `SdfGrid::from_points(&device, &points, &options)` | a point cloud | voxels holding a point are solid; a closed surface's inside reads free |
| `SdfGrid::from_depth(&device, &image, robot_mask, behind, &options)` | one depth image ([below](#depth-images)) | as `behind` says |
| `map.grid(&device, unknown)` | depth images fused over time ([below](#fused-maps)) | as `unknown` says |

The builders above lower distances conservatively, so even a subvoxel wall in a mesh still blocks. Obstacles grow by up to a voxel's diagonal for meshes and about three voxels for points and depth. `SdfGrid::try_new` rounds caller-supplied distances to half floats without an offset. Outside its box a grid reads the nearest box value plus the distance to it. Padding beyond the collision margin plus the largest robot sphere preserves the collision decision there. The clearance is approximate. The rules of each builder (several shells, a shell facing in, the 4,096-voxel diagonal) are in its rustdoc ([API](api.md)).

## Depth images

A `DepthImage` is one frame: z distances in meters row by row (zero, negative or not finite where a pixel has no reading), its width, pinhole `Intrinsics` and the camera's pose in the robot's frame, OpenCV axes (x right, y down, z forward). `from_depth` projects each voxel's centre into the image, so a sparse time-of-flight array gives surfaces, not points. Choose what hidden space is:

| `Occlusion` | Space behind what the camera sees | Use when |
|---|---|---|
| `Occupied` | solid, the robot's shadow included | one view that does not see the arm: the safe default |
| `OccupiedExceptRobotShadow` | solid, but what only the robot (or a mask's shape) hides is free | the arm is in view and must move through its own shadow |
| `Band(distance)` | solid within `distance` behind a surface, free past it | a thing over open space, as a drawer pulled out over a table |
| `Free` | free | only what was seen is an obstacle |

### Readings between two surfaces

A pixel that covers a near surface and what lies behind it reads somewhere between the two: a point in mid-air along every edge, where a hand reaches in. Filter a real camera's depths first and let everything else read the filtered image: `image.filtered(&DepthFilter { noise, ..Default::default() })` leaves those readings out (as 0). A simulator's exact depth needs no filter.

`noise` is the camera's standard deviation at depth z, `noise[0] + noise[1] z + noise[2] z²`; for a stereo camera `[0, 0, e / (f b)]` (disparity error `e` pixels, focal length `f` pixels, baseline `b` meters). What the filter keeps and drops is in [`DepthImage::filtered`](api.md); a few agreeing mixed pixels along an edge stay, and fusing a second view clears them. It runs on the calling thread ([timings](benchmarks.md#perception)).

### Masking the robot

A camera that sees the arm would make it an obstacle to itself. `image.robot_mask(&robot, &q, padding, &holding)` flags the readings inside the robot's spheres grown by `padding`, or within `padding` of what `holding` names a hand holds (`&[]` for nothing). Pass the mask to `from_depth`, `OccupancyMap::integrate` or `Surface::from_depth`: the robot's readings are not obstacles, the space it fills is free, and every other reading stays an obstacle, in front of the arm or past it.

- **Padding.** Above the three voxels a depth grid grows by: 4 cm for 1 cm voxels. The padding also takes the arm's outline pixels, which read between the arm and what is behind it.
- **What a hand holds.** Name it in `holding`: an object in the hand that is not named reads as an obstacle.
- **Shadow.** No camera sees behind the arm: under `Occupied` that space is solid and walls in where the arm reaches next; `OccupiedExceptRobotShadow` and `Band` take it as free. In a map a voxel is shadow only while nothing but the robot has hidden it.

### Shapes the caller holds

Fixtures and objects a caller has measured as shapes are obstacles of their own in the `World`; fused into a map as well, each would be held twice and grow around itself. `mask.with_shapes(&device, &image, &shapes, margin)` leaves them out of the image as the robot is: a reading within `margin` of a shape is the shape's, and the space a shape fills is free in the image's grid or map. `margin` at depth z is `margin[0] + margin[1] z + margin[2] z²`: three times the filter's `noise`, plus what the shapes and the camera's pose are off by. A shape behind the camera or out of its view costs nothing.

Beside an outline a camera also reads pixels toward the surface behind, outside any margin: an obstacle in mid-air where fingers go. `mask.with_band(&device, &image, margin, pixels)`, after `with_shapes`, flags readings within `pixels` of a flagged outline and behind it, on rays that do not enter the thing. `pixels` is a fact of the camera's depth method (1 for sub-pixel disparity, half the window for block matching), not a knob; 0 changes nothing. It also takes the honest readings just behind each outline, `pixels` wide. `RobotMask::on_robot` holds the flags, and a caller may set more, as the readings of an object it is about to grasp.

`sdf::on_shapes(&device, &shapes, &points, &reach)` says which shape each point lies on, and how far from its surface, where the mask says only that it lies on one: what a library that tells objects apart asks of the shapes a world is known to hold ([timings](benchmarks.md#perception)).

## Fused maps

`OccupancyMap::try_new(lo, hi, voxel)` is a fixed grid in the robot's frame that fuses images as OctoMap does: a hit adds 0.85 to a voxel's log-odds and a miss takes 0.4, clamped to [−2, 3.5]. Something seen once is free again after three looks through it; something seen five times or more, after nine. That is `Weighing::Evidence`, for a stream of frames. A caller that looks every few seconds and acts on each look wants `map.with_weighing(Weighing::Latest)`: each image decides what it sees, and one stray reading is an obstacle until a look sees through it.

Any device fuses a map, whichever device plans. The CPU device visits only the voxels an image can change, so its cost follows the view; a GPU device sends the map and reads it back, so its cost follows the map's size. For a large map where the view is a small part of it, check whether the CPU device wins: on a 13.4M-voxel map with the arm masked, the M4 Pro's CPU device takes 1.8–2.8 ms against 3.3–3.5 ms on its GPU, while the Radeon 8060S takes 2.0–2.1 ms against 3.3–6.0 ms on the Ryzen AI Max+ 395's CPU device ([Benchmarks](benchmarks.md#perception)). `map.grid(&device, unknown)` makes voxels more likely occupied than not solid, and never-observed ones as `unknown` says.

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
    // The camera's pose in OpenCV axes (z forward, y down): 1.5 m up, looking down.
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

`examples/depth.rs` plans Panda reaches with the grid of one rendered tabletop image as the only obstacle.

### What a caller knows, and one object's part

A map holds what the cameras saw. A caller knows more, and says so in the map's frame. Each call takes any `Obstacle` as the shape and runs on the calling thread ([timings](benchmarks.md#perception)):

| Call | Does | When |
|---|---|---|
| `map.free(&shape, margin)` | marks the voxels near the shape free, as a look through them would | the robot carried away what stood there |
| `map.clear(&shape, margin)` | marks them never observed | a drawer was pulled: where it stood and where it stands |
| `map.occupy(&shape, margin)` | marks them occupied, one hit's weight | a shape the world held as its own obstacle goes back to the map |
| `map.part(&region, padding)` | the map inside one region, as a map of its own | one object as the cameras saw into it: `map.part(&object, padding)?.grid(&device, Occlusion::Occupied)` |
| `map.counts()`, `map.occupied()` | how many voxels are occupied, free, never observed; where the occupied ones are | whether a region was seen into; whether there is any grid to make |
| `map.take_readings(..)`, `map.take_surfaces(..)` | takes one thing's voxels out as a part, by its points or by its pixels' labels | a world that holds that thing apart, as a part the fingers may touch |
| `map.refined(&device, &views, divisions)` | the map with each voxel cut finer, the views fused again | a thing to take out at a finer grain than the map was fused at |
| `OccupancyMap::from_shape(&shape, &options)` | a map of one primitive | a known shape in map form |

A part reaches `padding` past its region, as a grid must reach past what it holds, and its never-observed space is solid where the whole map's would wall in everything no camera saw. A part takes no images: fuse into the map and take the part again. Each call's rules are in its rustdoc ([API](api.md)).

## With a perception library

batchplan reads depth; it does not say what things are. A library that does (which pixels are one thing, its shape, what it stands on, what is still there while hidden) meets batchplan at plain data, and batchplan depends on none:

| | batchplan | The perception library |
|---|---|---|
| A camera's depths | leaves out readings between two surfaces (`filtered`), flags the robot's (`robot_mask`) | reads them with the robot's flags (`RobotMask::on_robot`) |
| Things | takes each as a shape (an `Obstacle`, a problem's `holding`, left out of the map by `with_shapes`) and as flags per pixel (`Surface::from_depth`, for grasps and rests) | tells them apart, measures each as a shape, keeps the ones no camera sees |
| Space | holds what the cameras saw free, filled or never (`OccupancyMap`), and gives its distance field | nothing |

Each thing has one memory, so no fact said to one is missed by the other:

- **A shape the caller holds is left out of the map**: the robot, what a hand holds, the fixtures, and the objects the library measured, seen or kept unseen. The shape is the obstacle.
- **Everything else the cameras read is the map's**: what no object was made of, what a shape does not cover, and a thing whose shape is a poor solid, as a cabinet with a drawer open, for which the library's box only names a region (`map.part`).
- **A plan is checked against both**: the shapes and the map's grid. Where the two differ, the plan is the more careful one, unless the caller chose an occlusion rule under which shadow is free, flagged readings itself, or took a band behind the mask's flags.

```rust,no_run
use batchplan::glam::{Quat, Vec3};
use batchplan::{
    DepthFilter, DepthImage, Device, Error, Intrinsics, Obstacle, Occlusion, OccupancyMap, Pose,
    Robot, RobotOptions, Surface, Weighing, World,
};

/// Stands in for a perception library: the objects one look found, each measured as a shape,
/// and per pixel which object its reading is of.
fn look(depth: &[f32], robot: &[bool]) -> (Vec<Obstacle>, Vec<Option<usize>>) {
    let _ = robot;
    (vec![], vec![None; depth.len()])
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

    // One look; the depths come from your camera driver.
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
    let (objects, labels) = look(&depth, &robot.on_robot);

    // The shapes are left out of the map: three deviations of the camera's noise and the 5 mm
    // the shapes and the camera are known to, and a band of the one pixel this camera reads
    // past each outline.
    let shapes: Vec<Obstacle> = fixtures.iter().chain(&objects).cloned().collect();
    let margin = [0.005, 0.0, 3.0 * filter.noise[2]];
    let held = (robot.clone())
        .with_shapes(&device, &image, &shapes, margin)?
        .with_band(&device, &image, margin, 1)?;
    map.integrate(&device, &image, Some(&held))?;

    // The world: the shapes, and whatever was read that none explains.
    let mut obstacles = shapes;
    if map.counts().occupied > 0 {
        obstacles.push(Obstacle::from(map.grid(&device, Occlusion::Free)?));
    }
    let _worlds = device.upload(&[World::new(obstacles)])?;

    // Grasps and rests of one object are taken on its pixels; the robot's mask stays the mask.
    let object: Vec<bool> = labels.iter().map(|of| *of == Some(0)).collect();
    let _surface = Surface::from_depth(&device, &image, &object, Some(&robot), 0.005)?;
    Ok(())
}
```

Each fact is said once, to the memory that holds the thing:

| What happened | Say it to |
|---|---|
| picked, placed or gone | the library's scene; the map never held the object |
| an object kept unseen, as one the arm hides | nothing: it stays a shape, and the map reads free where it stands |
| a pull or push of something the map holds, as a drawer | the map: `map.clear(&shape, margin)` where it stood and where it stands |
| a thing becomes a shape | `map.free(&shape, reach)` before the look is fused, with the mask's margin plus half a voxel's diagonal, so earlier looks' voxels go at once |
| a thing stops being a shape | `map.clear(&shape, reach)` where it stood, so its first reading counts |

Never-observed space is free around the scene (`map.grid(&device, Occlusion::Free)`, and no grid where `map.occupied()` is empty) and solid inside a region the map holds for one large object (`map.part(&region, padding)?.grid(&device, Occlusion::Occupied)`, with that region freed in the copy the first grid is made of, so the object's matter is in one grid only).

`batchplan-miru` is one such library, built on this seam: it tells objects apart in depth, keeps one memory of them across looks, gives the world to plan each step against, and finds grips of what the cameras measured ([its README](../miru/README.md)).

## Building grids on the GPU

Point clouds, depth images and maps become grids on the device they are given: compute kernels on a GPU, its threads on the CPU device ([how](architecture.md#perception-and-training-data)). A mask costs by the pixels the robot covers, not by its spheres. The distance transform is exact in integers on both devices (Felzenszwalb and Huttenlocher's), so both build identical grids from the same occupancy; classifying a voxel projects its centre in floating point, so one within rounding of a pixel's edge may land either way. [Benchmarks](benchmarks.md#perception) times every call for a 640×480 image on both machines.
