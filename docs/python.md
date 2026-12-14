# Python bindings

Install the distribution `batches` and import `batchplan`. For this checkout, run
`pip install ./python` from the repository root. The [Python quick start](../README.md#quick-start)
plans a motion with the bundled robot. The package ships type stubs and `py.typed`.
The [task guides](README.md) cover the algorithms.

## Calling the Rust API from Python

| Rust | Python |
|---|---|
| `WorldId`, `Hand`, `ObstacleId` | Plain integers. Pass the world first in `bp.PlanProblem(world, start, goal)` and `bp.IkProblem(world, target)`. |
| Problem or options struct | Pass additional fields by keyword. Use `problem.replace(hold=[0])` to make a changed copy. |
| Accessor such as `robot.default_q()` | Property, e.g. `robot.default_q`, `trajectory.duration`, `solutions.best`. Methods that do work keep parentheses, e.g. `device.warmup()`. |
| `Goal::Joints`, `Goal::Poses` | A joint array, a single `Pose`, or a sequence with a pose or `None` per hand. |
| `Trajectory::time(robot, path, &timing)` | `bp.Trajectory(robot, path, speed_scale=1.0, hand_speeds=None, start=None, holding=None)`. |
| `time` on a batch | `bp.time(device, paths, ...)` takes a scalar or per-path speed scales. Give one entry per path for hand caps, starts or holds. Each result is a trajectory or the error it would raise alone. |
| Enum variant with fields | Match a class, e.g. `case bp.PlanFailure.StartCollides(contacts=contacts)`. Use `str(failure)` for its diagnostic. |
| `Release::from(&rest)` | `bp.Release.from_(rest)`. Data generators and exporters live in `bp.datagen`, `bp.npy` and `bp.lerobot`. |

Joint vectors and paths accept array-like inputs. Returned paths are read-only NumPy
`float32` arrays shaped `(points, dof)`. Copy one to edit it. Quaternions take `(x, y, z, w)`.
For a scalar-first source, use `bp.Pose(position, rotation, scalar_first=True)` and
`pose.rotation_scalar_first` on the way back.

## Editing a world

A world being built supports indexed assignment. An uploaded world is a snapshot. To change the
scene, edit the original or use `copy.copy(worlds[i])`, then upload again. Obstacle IDs survive
removal of other obstacles.

```python
import batchplan as bp

world = bp.World()
table = world.add(bp.Obstacle.cuboid((0, 0, -0.02), (1, 1, 0.02)))
world[table] = world[table].replace(name="table")
assert world[table].name == "table"
```

## Reading answers

Use `result[i]` or iterate in input order. For `plan`, an answer is a `Planned` or a
`PlanFailure`. For `solve_ik`, it is an `IkSolutions` or `None`. Both support `result.seeds(i)`.
A successful `Planned.path` is an array. A `PlanSeed.path` can be `None`. When contacts confirm a blocked endpoint, every seed has `path=None`, `valid=False` and infinite `length`.
Use `bp.ik_failures(device, worlds, problems, result)` only when a missed target needs explaining.

Each task returns a tuple of successful plans or a `TaskFailure` for each problem. Read
`plan.effect` as a `Held` for a pick, a `Placed` for a place, a `Handed` for a handover,
and an `Obstacle` or `None` for a turn or pull. Construct a stroke with
`bp.Stroke.Turn(angle, screw=..., support=...)` or `bp.Stroke.Pull(direction, distance)`.
Inspect failed candidates by class, e.g. `case bp.CandidateStop.Pull(pulled=distance, why=why)`.

The planning call releases the GIL while the device works. Multiple Python threads can submit work.
A malformed batch raises a subclass of `bp.Error`. A valid batch can contain failed problems.
Catch the former around the call and inspect the latter in its output.

```python
import batchplan as bp

robot = bp.Robot.load("assets/ur5e/ur_description/urdf/ur5e.urdf")
device = bp.Device.cpu(robot)
worlds = device.upload([bp.World()])
try:
    bp.solve_ik(device, worlds, [bp.IkProblem(3, bp.Pose((0.4, 0.0, 0.3)))])
except bp.InputError as error:
    print(error)
else:
    raise AssertionError("world 3 is outside this upload")
```

## Measuring a grasp in MuJoCo

After closing and again after lifting, call `mujoco.mj_forward(model, data)`, then
`batchplan.mujoco.observe_grasp(data, body=..., site=..., pads=...)`. Compare the two
observations with `lifted.drift_from(closed)`. The `touching` pads reflect active contacts,
which a MuJoCo contact margin can activate at positive distance.

## Holding a MuJoCo body

Load the arm-only MJCF with `robot = bp.Robot.load("arm.xml", options)`. Sync the full scene with
`bp.World.sync_from_mujoco(model, data, robot=robot)` so free props remain obstacles.

After `mujoco.mj_forward(model, data)`, build a hold from a live body with
`bp.Held.from_mujoco_body(model, data, name, robot, hand, q)`. If hands 0 and 1 carry a tray
together, `bp.Held.from_mujoco_body(model, data, "tray", robot, 0, q, also=[1])` measures both
grasps in the tray frame at the same configuration. An entry in `also` can also be a `bp.Grip`
when you know the grasp to keep.

Descendants are included unless `include_subtree=False`. A mesh geom is approximated by its box.
When syncing the held scene, exclude the held body's name for a subtree or its geom names for
one link. The call returns the world and a mapping from MuJoCo geom IDs to obstacle IDs.

## Working on the bindings

Regenerate stubs after binding changes with `cd python && uv run python ../scripts/stubs.py`.
The generator reads the built module, Rust signatures and PyO3’s inspection types for `In<T>`
and `Out<T>`. Only dynamic signatures need entries in `scripts/stubs.toml`.
