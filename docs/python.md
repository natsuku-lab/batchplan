# Python

The `batchplan` package binds the library for Python: the same calls, batches and results, with NumPy arrays in and out. It is the Rust code underneath, so a plan made from Python is the plan Rust makes, on the same GPU or threads.

## Installing

Install [batches from PyPI](https://pypi.org/project/batches/):

```bash
pip install batches
```

The distribution is named `batches`; the import is `batchplan`. Python 3.10 or newer is required.
Wheels are available for Linux (x86-64 and ARM64), macOS (Intel and Apple Silicon), and Windows
(x86-64). Installing a matching wheel needs no Rust toolchain. Building from source requires
[Rust](https://rustup.rs/).

For changes on `main` that have not reached PyPI, build from the repository:

```bash
pip install "git+https://github.com/natsuku-lab/batchplan#subdirectory=python"
```

To work on the bindings, `cd python && uv run pytest` builds them and runs their tests, those that check robots and scenes against MuJoCo among them (`tests/test_mujoco.py`, where the dev group's `mujoco-core` installs: Python 3.11 or newer, and not on Intel macOS).

## A whole program

```python
import batchplan as bp

robot = bp.Robot.load("assets/ur5e/ur_description/urdf/ur5e.urdf")
device = bp.Device.cpu(robot)  # bp.Device.gpu(robot) pays off from a few hundred problems

table = bp.Obstacle.cuboid((0.0, 0.0, -0.02), (1.0, 1.0, 0.02))
worlds = device.upload([bp.World([table])])

down = (1.0, 0.0, 0.0, 0.0)  # half a turn about x, scalar last
targets = [(0.4, 0.2, 0.3), (0.3, -0.3, 0.4)]
problems = [bp.PlanProblem(0, robot.default_q, bp.Pose(p, down)) for p in targets]
plans = bp.plan(device, worlds, problems)  # IK from the start finds where each path ends
for i, planned in enumerate(plans):  # one answer per problem: its path, or why it has none
    if isinstance(planned, bp.PlanFailure):
        print(f"motion {i}: {planned}")
        continue
    trajectory = bp.Trajectory(robot, planned.path)
    samples = trajectory.sample(100.0)  # positions, velocities, accelerations: (samples, dof)
    print(f"motion {i}: {trajectory.duration:.2f} s, {len(samples)} samples")
```

## How it maps to Rust

The names are Rust's: `Robot.load`, `Device.upload`, `solve_ik`, `plan`, `pick`, `follow`, `IkSolutions.best`. [The API page](api.md) lists them by task, and each guide explains what they do. What differs:

- **Values are frozen, but for a world under construction.** Poses, obstacles, problems and options can't change in place: `options.replace(seeds=4)` returns a copy with a field changed, as Rust's struct update syntax does, and `options.check()` raises the `InputError` a call would for them. A `World` is the exception while it is built, in place as Rust's is, because `add` gives back the new obstacle's id, which a frozen world would have to hand back beside a new world at every step: `table = world.add(bp.Obstacle.cuboid(center, half, name="table"))` gives the obstacle's id, `world[table]` is it, `world[table] = world[table].replace(touch=[...])` changes it, `world.remove(table)` takes it out without changing any other id, `world.items()` lists them with their ids, and `copy.copy(world)` copies one, ids and all. A world read back from an upload (`worlds[0]`) is frozen: it is a copy of what was uploaded, which a change would not reach, so a change raises `InputError`; change the world you built, or `copy.copy` of the one read back, and upload it again. Constructors take the fields Rust's `new` does, and any others by keyword: `bp.PlanProblem(0, start, goal, hold=[0])`, `bp.PlanOptions(seeds=2)`. Defaults are Rust's. `bp.IkOptions.COLLISION_MARGIN` is the world clearance below which IK pushes a seed away from an obstacle (0.01 m).
- **Arrays come out read-only.** Configurations and control points `(points, dof)` are NumPy arrays, `float32`; copy one to change it. Anything array-like goes in.
- **Answers come one per problem, in order.** `follow`, `join` and the tasks return lists: a `Followed` (`path`, `fraction`, `stopped`) per path, a `Joined` per sequence, and per task a tuple of `TaskPlan` or its `TaskFailure`; a plan's `effect`, what its task changed, is a pick's `Held`, a place's `Placed`, a turn's `Obstacle`, a pull's `None` or a handover's `Handed`, which a `match` on its class takes apart, and a failure's `candidates` are a `CandidateStop` class per step (`CandidateStop.Turn(turned=..., why=...)`), each with its `step` and `contacts`. A plan's and IK's results are sequences too, `result[i]`, `len(result)`, `for answer in result`, that keep every seed: a plan's answer is a `Planned` (`path` as control points `(points, dof)`, `valid`, `length`) or its `PlanFailure`; IK's an `IkSolutions` (`best`, `nearest(q)`) or `None`, why being `ik_failures(device, worlds, problems, result)`. `result.seeds(i)` lists a plan's or IK's seeds (`Planned`, `IkSeed`).
- **A name Python reserves ends in an underscore:** `Release.from_(rest)` is Rust's `Release::from(&rest)`.
- **What Rust calls through its module is in a submodule:** `bp.datagen.demonstrations`, `bp.npy.export`, `bp.lerobot.export`, `bp.sdf.on_shapes`.
- **Rotations are unit quaternions, scalar last:** `(x, y, z, w)`, as ROS, SciPy and glam order them. For one ordered scalar first, as MuJoCo's `xquat` is, `bp.Pose(position, (w, x, y, z), scalar_first=True)` takes it and `pose.rotation_scalar_first` gives it back.
- **Poses compose and invert:** `a.mul_pose(b)` is `a` followed by `b` in `a`'s frame, and `a.inverse()` undoes it, so a grasp of an object is `object.inverse().mul_pose(hand)` and where a hold has the object is `hand.mul_pose(grasp.inverse())`. `pose.is_unit()` says whether a call will take it.
- **A plan's goal is a configuration or poses:** an array, a `Pose` for a one-handed robot, or a `Pose` or `None` per hand, as Rust's `Goal` is. `problem.goal` gives poses back as that tuple. An `IkProblem` takes its targets the same way, positionally or as `targets=`: `bp.IkProblem(0, (left, right))`.
- **No-argument accessors are properties:** `robot.dof`, `robot.default_q`, `robot.collision_model`, `trajectory.duration`, `device.name`. Where the Rust guides write `robot.collision_model()`, Python reads `robot.collision_model`; calling it raises `TypeError`. Calls that do work keep their parentheses: `robot.qualify()`, `device.warmup()`.
- **Sequences come out as tuples, and maps as read-only views:** `obstacle.touch`, `bp.grasps(...)`, a task's plans, `options.lock_joints`.
- **Failures, statuses and contacts are classes per kind,** for `isinstance` or `match`, and `str()` gives the words Rust's `Display` does: `case bp.PlanFailure.StartCollides(contacts=contacts)`, `bp.Contact.World(part, against, distance)` with a `RobotPart` (`Link(name)`, `Held(hand)`) and a `WorldPart` (`Obstacle(index)`, ...), `bp.ToolPathStop.Collision(at, contacts)`. A link's name goes in where a `RobotPart` is taken.

## Picking up and setting down

A whole task in one call, as [planning](planning.md#picking-up-and-setting-down) explains:

```python
import batchplan as bp

options = bp.RobotOptions(
    ee_links=["ee_link"],
    lock_joints={"panda_finger_joint1": 0.04, "panda_finger_joint2": 0.04},
    default_q={"panda_joint2": -1.3, "panda_joint4": -2.5, "panda_joint6": 1.5, "panda_joint7": 0.8},
    collision_model=bp.CollisionModel.load("assets/franka/panda_collision.json"),
)
robot = bp.Robot.load("assets/franka/franka_panda.urdf", options)
device = bp.Device.cpu(robot)

table = bp.Obstacle.cuboid((0.4, 0.0, -0.02), (0.7, 0.8, 0.02))
box = bp.Obstacle.cuboid((0.45, 0.2, 0.03), (0.02, 0.03, 0.03))
worlds = device.upload([bp.World([table, box])])

hand = robot.gripper(0, bp.GripperCalibration(0.08, 0.0, {}))  # pads 8 cm apart; closed, touching
grasps = bp.grasps(box, hand, bp.ShapeGraspOptions(floor=0.005))
outcome = bp.pick(device, worlds, [bp.Pick(0, robot.default_q, 1, grasps, support=[0])])[0]
if isinstance(outcome, bp.TaskFailure):
    print(outcome)  # where each grasp stopped, and why
else:
    plan = outcome[0]  # the quickest of the grasps that got through
    print(f"{plan.duration:.2f} s, holding by grasp {plan.candidate}")
    # Run plan.transit and plan.approach, close the gripper, then run plan.depart. A task with
    # transit=False has no plan.transit: plan.begin is where a way planned apart must end.
```

### Measuring a grasp in MuJoCo

After closing the fingers, record which pads touch the object and its pose in the hand frame.
Pass the live simulation data and the command that executes the lift to this helper. It
refreshes the poses and contacts after each motion.

```python
def measure_lift(data, lift, *, body, site, pads):
    import mujoco
    from batchplan.mujoco import observe_grasp

    def sample():
        mujoco.mj_forward(data.model, data)
        return observe_grasp(data, body=body, site=site, pads=pads)

    closed = sample()
    lift()
    lifted = sample()
    return lifted.touching, lifted.drift_from(closed)
```

`touching` includes a pad when it has an active rigid contact with a geom on the object body
or its descendants. A configured MuJoCo contact margin can activate a contact before surfaces
touch. The object pose comes from the simulator at both samples, even if all pads missed.
Use the contact and drift measurements appropriate to the grasp before attaching the object
or lowering it onto a support. Importing this adapter requires MuJoCo.

### Holding a MuJoCo body

`Held.from_mujoco_body(model, data, body_name, robot, hand, q)` makes the hold of a live body
after `mj_forward`: its colliding geoms as the object and its parts, and the grasp from the
hand's pose at `q`. A mesh geom is held as its box in the geom's frame, so a bore or a slot is
there only where primitive geoms shape it. The bodies below the named one in the tree are held
with it unless `include_subtree=False`, which holds that body's geoms alone. Other keywords
(`spheres`, `touch_links`, `also`, `grasp`) change the hold as `Held.replace` does.

`World.sync_from_mujoco(..., exclude=[...])` leaves out what is held: a geom by its name, or a
body by its name with every body below it. For one link of a chain, name that link's geoms. It
gives, with the world, the obstacle id of every geom it added, by MuJoCo geom id:
`world, geoms = ...`, then `world[geoms[model.geom("table_top").id]]`.

## Qualifying a robot

Before planning with a new robot or a hand-tuned collision model, check its spheres and what its configurations collide with, as [qualifying a robot](robots.md#qualifying-a-robot) explains:

```python
import copy

import batchplan as bp

options = bp.RobotOptions(
    ee_links=["ee_link"],
    lock_joints={"panda_finger_joint1": 0.04, "panda_finger_joint2": 0.04},
    default_q={"panda_joint2": -1.3, "panda_joint4": -2.5, "panda_joint6": 1.5, "panda_joint7": 0.8},
    collision_model=bp.CollisionModel.load("assets/franka/panda_collision.json"),
)
robot = bp.Robot.load("assets/franka/franka_panda.urdf", options)
qualification = robot.qualify()  # reads the meshes: about as long as fitting spheres
for link in qualification.links:
    print(f"{link.link}: {link.overhang * 1e3:.1f} mm past it, {link.uncovered:.1%} uncovered")
print(f"the fingertips reach {qualification.tips[0] * 1e3:.1f} mm past the tool frame")
print(qualification.finger_directions[0])  # z largest and positive: the fingers point along z
for pair in qualification.ignored:  # every pair never checked, and why
    print(pair.links, pair.reason)

device = bp.Device.cpu(robot)
scene = bp.World.load("assets/menagerie/franka_emika_panda/scene.xml")  # the floor, not the Panda
ball = bp.Obstacle.sphere(robot.ee_pose(robot.default_q).position, 0.1)
with_ball = copy.copy(scene)
with_ball.add(ball)
worlds = device.upload([scene, with_ball])
q = [robot.default_q, robot.default_q]  # (items, dof): one configuration per item
free, blocked = device.contacts(worlds, [0, 1], q, 0.0)  # within 0: what collides
print(free)  # (): nothing
print(blocked[0])  # the deepest overlap: a link of the hand in the ball, obstacle 1
```

A hand whose fingers point another way in its frame, as a site with x along the fingers, takes a frame turned to fit, named as the hand: `bp.RobotOptions(ee_links=["grasp"], frames=[bp.Frame("grasp", "tcp", bp.Pose((0, 0, 0), (0, 0.7071068, 0, 0.7071068)))])` turns the site `tcp` a quarter turn about y, so z runs where x did. Each link `sphere_tolerances` names keeps its tolerance and takes the spheres it needs first; the others share what the budget leaves, and `link.tolerance` says what each was fitted to. A budget too small for the links named raises `LoadError` with how many spheres they take and the budget at which the robot fits as asked. `SphereOptions(budget=None)`, the default, derives the budget from the robot (six spheres for each link a joint moves that has geometry, at least 64 for each hand); an int sets it, and `robot.qualify().budget`, a `SphereBudget`, says how many spheres the robot got and whether they were `derived`.

`device.evaluate(worlds, item_world, q, weights)` gives the same configurations' clearances, collision cost and its gradient as arrays (`Evaluation`). `device.clearance(worlds, item_world, q)` gives their clearances alone, a `Clearance` each, without the cost and gradient: a configuration is free where both are at least zero.

## Live motion

A `Follower` runs a trajectory while the world changes, as [live motion](planning.md#live-motion) explains. Each `tick(device, worlds, now, measured=None)` returns a `Tick`: the `JointState` to command and a `FollowStatus` (`Following`, `Replanned`, `Stopping`, `Collides`, `Arrived`, `Blocked` or `Reanchored`). `Keeps` is an enum: a follower keeps its trajectory's path unless given `bp.FollowerOptions(keeps=bp.Keeps.Goal)`, for a trajectory from `plan` alone. The tick checks the rest of the motion against the worlds it is given. When the scene changes, upload the worlds again and pass the new ones to the next tick. A tick that replans takes up to `FollowerOptions.budget` (50 ms) and lets go of the interpreter meanwhile. Times are seconds in single precision: count them from a recent origin, as `time.monotonic() - t0`, since they hold a millisecond only below about 16,000 s (4.5 h); from `time.time()` the commanded state stops moving. A follower is ticked from one thread at a time: ticks from other threads wait their turn, and so do its `trajectory` and `began`, which read it. A follower whose tick panicked raises `RuntimeError`, not a `bp.Error`, from then on.

```python
import batchplan as bp

robot = bp.Robot.load("assets/ur5e/ur_description/urdf/ur5e.urdf")
device = bp.Device.cpu(robot)
free = device.upload([bp.World()])
goal = [0.5, -1.2, 1.0, -1.4, -1.5, 0.3]
planned = bp.plan(device, free, [bp.PlanProblem(0, robot.default_q, goal)])[0]
trajectory = bp.Trajectory(robot, planned.path)
replan = bp.FollowerOptions(keeps=bp.Keeps.Goal)  # a trajectory from `plan`
follower = bp.Follower(robot, 0, trajectory, 0.0, replan)
# A box appears where the hand will be halfway along, a tenth of the way in.
ahead = robot.ee_pose(trajectory.at(trajectory.duration / 2).position).position
boxed = device.upload([bp.World([bp.Obstacle.cuboid(ahead, (0.05, 0.05, 0.05))])])
for step in range(1000):  # 100 Hz
    now = step * 0.01
    tick = follower.tick(device, boxed if now > trajectory.duration / 10 else free, now)
    # Command tick.state here.
    if isinstance(tick.status, bp.FollowStatus.Replanned):
        print(f"replanned at {now:.2f} s, taking over at {tick.status.at:.2f} s")
    if isinstance(tick.status, (bp.FollowStatus.Arrived, bp.FollowStatus.Blocked)):
        print(tick.status)
        break
```

`servo(device, worlds, world, state, hand, target, dt)` takes one control step of a hand toward a pose that may move, for a loop that runs every `dt` seconds. It returns a `ServoStep` with the `JointState` to command, a `ServoStatus` (`Normal`, `Slowing`, `Halted`, `Stalled` or `Arrived`), the hand's distance from the target, and for a step that slows or halts, the `Contact`s it does so for. Keep the state between steps: each step starts from the state the previous step returned, velocity and acceleration included.

```python
import math

import batchplan as bp

robot = bp.Robot.load("assets/ur5e/ur_description/urdf/ur5e.urdf")
device = bp.Device.cpu(robot)
worlds = device.upload([bp.World()])
dt = 0.01  # the control loop's period (seconds)
state = bp.JointState(robot.default_q)  # at rest where the robot is
start = robot.ee_pose(robot.default_q)
for k in range(300):
    t = k * dt
    circling = (0.05 * math.cos(t) - 0.05, 0.05 * math.sin(t), 0.0)  # a 5 cm circle
    target = bp.Pose(start.position + circling, start.rotation)
    step = bp.servo(device, worlds, 0, state, 0, target, dt)
    state = step.state  # command it, and start the next step from it
print(f"{step.error * 1e3:.1f} mm from the target: {step.status}")
```

## What cameras see

Depth images become distance grids and fused maps, as [perception](perception.md) explains. A `DepthImage` takes its depths as a `float32` array `(height, width)`, its `Intrinsics` and the camera's `Pose` in OpenCV axes; `filtered`, `points` (`(height, width, 3)`, `NaN` where a pixel has no reading) and `RobotMask.on_robot` come back in the image's shape. Rust's struct update of an image is `image.replace(depth=...)`, and flags a caller sets on a mask `mask.replace(on_robot=...)`; flags per pixel are `(height, width)` or flat, and any other shape is an `InputError`. `Occlusion` is a class per kind (`Occlusion.Band(distance)`), `Weighing` an enum. An `OccupancyMap` changes in place (`integrate`, `free`, `clear`, `occupy`, `take_readings`, `take_surfaces`); the rest of its calls return a new map or grid. `take_surfaces` takes its selection as a `bool` array per view, the image's shape, where Rust takes a closure. `inside(middle, radius)` is a callable or `None`; while it runs the map is free for other calls, because a take works on a copy of the map and the map takes the copy only when the call succeeds. So an `inside` that raises leaves the map as it was, `inside` reading the map (`map.occupancy(middle)`) reads it as it was before the call, and a call from another thread that changes the map meanwhile makes the take raise `RuntimeError` rather than lose that change. `bp.sdf.on_shapes(device, shapes, points, reach)` gives an `OnShape` of arrays, per point the shape's index (-1 for none) and the distance (`NaN` for none). `SdfGrid(dims, voxel, origin, distances)` takes its distances flat or shaped `(nz, ny, nx)`, x fastest, so an array indexed `[x, y, z]` goes in as `a.transpose(2, 1, 0)`; `SdfGrid.from_mesh(vertices, triangles)` takes `(n, 3)` vertices and `(m, 3)` indices, and `Obstacle.from_grid(grid)` puts a grid in a world.

```python
import numpy as np

import batchplan as bp

robot = bp.Robot.load("assets/ur5e/ur_description/urdf/ur5e.urdf")
device = bp.Device.cpu(robot)
intrinsics = bp.Intrinsics(262.5, 262.5, 159.5, 119.5)
camera = bp.Pose((0.5, 0.0, 1.5), (1.0, 0.0, 0.0, 0.0))  # 1.5 m up, looking down
depth = np.full((240, 320), 1.5, dtype=np.float32)  # from your camera driver: the floor
image = bp.DepthImage(depth, intrinsics, camera)
# A stereo camera's noise: 0.08 pixels of disparity, its two cameras 5 cm apart.
noise = bp.DepthFilter(noise=(0.0, 0.0, 0.08 / (intrinsics.fx * 0.05)))
image = image.replace(depth=image.filtered(noise))  # no readings between two surfaces
mask = image.robot_mask(robot, robot.default_q, 0.04)  # the arm is not an obstacle

grid = bp.SdfGrid.from_depth(device, image, mask, bp.Occlusion.Occupied())
fused = bp.OccupancyMap((-0.2, -0.8, -0.1), (1.2, 0.8, 1.0), 0.02)
fused.integrate(device, image, mask)  # fuse every frame as it comes
print(fused.counts())
walls = fused.grid(device, bp.Occlusion.Free())  # what no camera saw is free
worlds = device.upload([bp.World([bp.Obstacle.from_grid(grid)])])
```

## Grasps of what cameras see

`grasps_on(device, gripper, surfaces, options)` finds a parallel gripper's grasps of any shape from points on it, as [grasps](grasps.md) explains: per surface, a tuple of `Grasp` (its `pose`, `contacts` `(2, 3)`, `one_sided`, `opening`, `width`, `unseen_span`, `closes_on`, `moment`). A `Surface` is points `(n, 3)` with their normals, a flag per point for the object (`object`) and where each was seen from (`seen_from`); `Surface.from_depth(device, image, object, robot_mask, radius)` reads one from a depth image, `Surface.from_points` from a cloud, `Surface.from_shapes(shapes)` from known shapes, and `surface.join(other)` returns the two views as one, where Rust adds them in place. `options.order_for_turn(gripper, grasps, screw)` returns the grasps in the order a turn wants them. `bp.SurfaceGraspOptions.CONTACT` is the radius of each fingertip's contact patch (0.005 m). A pick takes each grasp in the object's frame, its fingers locked where it comes in:

```python
import numpy as np

import batchplan as bp

options = bp.RobotOptions(
    ee_links=["ee_link"],
    lock_joints={"panda_finger_joint1": 0.04, "panda_finger_joint2": 0.04},
    default_q={"panda_joint2": -1.3, "panda_joint4": -2.5, "panda_joint6": 1.5, "panda_joint7": 0.8},
    collision_model=bp.CollisionModel.load("assets/franka/panda_collision.json"),
)
robot = bp.Robot.load("assets/franka/franka_panda.urdf", options)
device = bp.Device.cpu(robot)
table = bp.Obstacle.cuboid((0.4, 0.0, -0.02), (0.7, 0.8, 0.02))
box = bp.Obstacle.cuboid((0.45, 0.2, 0.03), (0.02, 0.03, 0.03))


def side(middle, normal, across, half):
    """Points 2 mm apart on one flat side, and the normals out of it."""
    u, v = np.meshgrid(*(np.arange(-h, h + 1e-3, 0.002) for h in half))
    points = np.asarray(middle) + u[..., None] * across[0] + v[..., None] * across[1]
    return points.reshape(-1, 3), np.tile(normal, (u.size, 1))


# What cameras saw of the box, its top and its sides; `Surface.from_depth` reads them from images.
x, y, z = np.eye(3)
sides = [side((0.45, 0.2, 0.06), z, (x, y), (0.02, 0.03))]
sides += [side((0.45 + s * 0.02, 0.2, 0.03), s * x, (y, z), (0.03, 0.03)) for s in (1, -1)]
sides += [side((0.45, 0.2 + s * 0.03, 0.03), s * y, (x, z), (0.02, 0.03)) for s in (1, -1)]
surface = bp.Surface(np.concatenate([p for p, _ in sides]), np.concatenate([n for _, n in sides]))

hand = robot.gripper(0, bp.GripperCalibration(0.08, 0.0, {}))
found = bp.grasps_on(device, hand, [surface], bp.SurfaceGraspOptions(floor=0.005, shell=None))[0]
holds = [bp.Hold.at_opening(box.pose.inverse().mul_pose(g.pose), g.opening, hand) for g in found]
worlds = device.upload([bp.World([table, box])])
pick = bp.Pick(0, robot.default_q, 1, holds, support=[0], enough=1)
outcome = bp.pick(device, worlds, [pick])[0]
print(f"{len(found)} grasps; the first plan grasps by {outcome[0].candidate}")
```

## Rests and falls

`rests_on(device, problems, surfaces, options)` gives, per `RestProblem`, a tuple of `Rest`s: poses where its object rests on what a `Surface` flags as the support, clear of the rest, as [placing](placing.md) explains. `bp.RestOptions.TOUCHING` is the support cell width and the greatest distance below the object that counts as touching (0.002 m). `falls_into` gives `Fall`s, where to let go of it over a hollow that holds it in, and `rest_failures` why a problem has no rest (`RestFailure.Unsupported`, `Unheld`, `Tips`, `Blocked`). `Release.from_(rest)` and `Release.from_(fall)` are Rust's `Release::from`, for `Place.releases`.

```python
import numpy as np

import batchplan as bp

robot = bp.Robot.load("assets/ur5e/ur_description/urdf/ur5e.urdf")
device = bp.Device.cpu(robot)
# A table's top 30 cm square at z = 0, read every 2 mm, all of it the support.
u, v = np.meshgrid(*2 * [np.arange(-0.15, 0.151, 0.002)])
top = np.stack([u.ravel(), v.ravel(), np.zeros(u.size)], axis=1)
table = bp.Surface(top, np.tile((0.0, 0.0, 1.0), (len(top), 1)))
can = bp.Obstacle.cylinder((0.0, 0.0, 0.0), 0.03, 0.06)
rests = bp.rests_on(device, [bp.RestProblem(can, 0, near=(0.05, 0.0, 0.0))], [table])[0]
releases = [bp.Release.from_(r) for r in rests]  # nearest the point first, for a place
print(f"{len(rests)} rests, the first at {rests[0].pose.position}")
```

## Joining motions

`join(device, worlds, sequences, options)` runs each `Sequence`'s motions one after another without stopping where blending is sooner and collision-free, as [planning](planning.md#joining-motions) explains. A `Sequence` takes its paths as control points `(points, dof)` each and a blend radius per join; it returns a `Joined` per sequence: a path for each stretch the robot moves without stopping (`paths`), and the radius each join blended within (`blends`, `None` where it stops).

```python
import batchplan as bp

robot = bp.Robot.load("assets/ur5e/ur_description/urdf/ur5e.urdf")
device = bp.Device.cpu(robot)
worlds = device.upload([bp.World()])
a, b, c = robot.default_q, [0.5, -1.2, 1.0, -1.4, -1.5, 0.3], [1.2, -1.0, 0.8, -1.4, -1.5, 0.3]
planned = bp.plan(device, worlds, [bp.PlanProblem(0, a, b), bp.PlanProblem(0, b, c)])
sequence = bp.Sequence(0, [planned[0].path, planned[1].path], [0.05])  # 5 cm about the join
joined = bp.join(device, worlds, [sequence])[0]
for path in joined.paths:  # one where the join blended
    print(f"{bp.Trajectory(robot, path).duration:.2f} s, blended within {joined.blends}")
```

## Training data

The submodule `bp.datagen` holds `demonstrations`, `pick_and_place`, `handover`, `recovery_problems` and `reset_states`, their options and tasks, and `Demonstration`s, each with its `Origin` (`Origin.Nominal()` or `Origin.Recovery(parent, phase)`), as [training data](training-data.md) explains: the package binds the crate `batchplan-data` for them and for the two exports, under the names Rust's modules have there. `bp.npy.export` writes them as NumPy arrays and `bp.lerobot.export` as a LeRobot v3.0 dataset; each takes its own `ExportOptions`. A `Demonstration` and a `JointTrajectory` can be built from data recorded elsewhere, for the exporters.

```python
import tempfile

import batchplan as bp

robot = bp.Robot.load("assets/ur5e/ur_description/urdf/ur5e.urdf")
device = bp.Device.cpu(robot)
worlds = device.upload([bp.World()])
down = (1.0, 0.0, 0.0, 0.0)
goals = [bp.IkProblem(0, bp.Pose(p, down)) for p in [(0.4, 0.2, 0.3), (0.3, -0.3, 0.4)]]
demos = bp.datagen.demonstrations(device, worlds, goals)  # each reach, then its recoveries
with tempfile.TemporaryDirectory() as root:
    bp.npy.export(f"{root}/npy", robot, worlds, demos)  # positions.npy (episodes, steps, dof)...
    bp.lerobot.export(f"{root}/lerobot", robot, worlds, demos)
recoveries = sum(isinstance(d.origin, bp.datagen.Origin.Recovery) for d in demos)
print(f"{len(demos)} episodes, {recoveries} of them recoveries")
```

`MeshModel(robot).clearance(worlds, item_world, q)` measures configurations against the links' meshes, a `Clearance` each. `robot.breach(constraints, q)` says why a configuration breaks hand constraints, or `None`, and `device.contacts(worlds, item_world, q, within, holding=...)` lists contacts for configurations that hold objects, a list of `Held`s per item.

## Errors

Every error batchplan reports is a `bp.Error`; each kind of `batchplan::Error` is its own subclass, to catch one or all: `InputError` (what the call was given), `LoadError` (a file), `GpuError`, `ThreadsError`, `UnsafeError` (a trajectory past a limit) and `WriteError`. An argument of the wrong type, an index out of range or a number past what its field holds raises Python's own `TypeError`, `IndexError` or `OverflowError` before batchplan sees it.

```python
import batchplan as bp

robot = bp.Robot.load("assets/ur5e/ur_description/urdf/ur5e.urdf")
device = bp.Device.cpu(robot)
worlds = device.upload([bp.World()])
try:
    bp.solve_ik(device, worlds, [bp.IkProblem(3, bp.Pose((0.4, 0.0, 0.3)))])
except bp.InputError as e:
    print(e)  # names the problem and the world it asked for
```

## Threads

Every call lets go of the interpreter while it works, so other Python threads run meanwhile, and calls from several threads run at once. The work itself runs on the device's own threads ([devices](robots.md#devices)).

## What it binds

Robots (`Robot.load`, `from_urdf`, `assemble` from `Part`s, hand frames added as `Frame`s (`RobotOptions.frames`), `attach`, `detach`, `relock`, forward kinematics and spheres, each hand's frame and links (`ee_link`, `hand_chain`, `hand_links`, `finger_links`), the limits configurations are held to (`bounds`, `within`), a hand as a `Gripper` from a `GripperCalibration` with `gripper`, `qualify` as a `Qualification` of `LinkQualification`s, its `SphereBudget` and `IgnoredPair`s, each with an `IgnoreReason` and, with `pair_meshes=True`, its `PairMeshes`; `CollisionModel` with `load`, `save`, `to_json`, `from_json`, `assemble`, and `ignores` and `ignored_pairs` for its pairs that are never checked), obstacles and worlds (`Obstacle.bounds`, a `Bounds` with its corners; `World.load` for MJCF scenes with the `SdfOptions` of their meshes' grids, `World.bodies` for what they move, by name, as `Body`s placed with `at` or added with `World.add_body`, `World.add`, `remove`, `named`, `items`, `add_always_touching`, `sync_from_mujoco`), devices (`Device.contacts` as `Contact`s, `Device.evaluate` as an `Evaluation` under `CollisionWeights`, `Device.clearance` as `Clearance`s), IK, planning with hand constraints, timing, tool paths (`follow`), whole tasks (`pick`, `place`, `handover`, `articulate` with a `Stroke`, a turn's about a `Screw`, their candidates as `Hold`s and `Release`s or poses, each plan's `cost`, `grasps`, `place_poses`, `handover_poses` with `MeetingOptions`, `handover_grasps`), held objects (`Held`, per problem as `holding`, with a `Grip` for each other hand that holds it too) and live motion (`Follower` with `FollowerOptions` and `Keeps`, its `Tick`s and `FollowStatus`; `servo`, its `ServoStep` and `ServoStatus`). What cameras see (`DepthImage` with `Intrinsics`, `filtered` by a `DepthFilter`, `points` and `robot_mask`; `RobotMask` with `with_shapes` and `with_band`; `SdfGrid` from a mesh, points, a depth image or its values, with its readers; `OccupancyMap` with its `Weighing`, `MapCounts` and every call; `Occlusion`; `Obstacle.from_grid`; `sdf.on_shapes`), grasps of a surface (`grasps_on`, `Surface`, `SurfaceGraspOptions` with `order_for_turn`, `Grasp` with `moment`), rests and falls (`rests_on`, `falls_into`, `rest_failures`, `RestProblem`, `RestOptions`, `Rest`, `Fall`, `RestFailure`, `Blocking`, `Release.from_`), joining motions (`join`, `Sequence`, `Joined`), training data (`datagen` with every call, its options, tasks and `Demonstration`s; `npy.export` and `lerobot.export`), `MeshModel` with its `Clearance`s and `Robot.breach`. Left out: `rng::Rng` and `Device::install`, which runs a Rust closure on the device's threads, and the optional crate `batchplan-miru`. OpenUSD files need the library's `usd` feature, which these builds leave out.
