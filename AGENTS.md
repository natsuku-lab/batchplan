# Using batchplan

For changes to the library itself, read [CLAUDE.md](CLAUDE.md). To make a first plan in Rust or
Python, run the [quick start](README.md#quick-start).

## Conventions

- Give positions in meters, revolute joint values in radians, prismatic joint values in meters
  and times in seconds. Poses use unit quaternions in x, y, z, w order. Reorder MuJoCo's w-first
  quaternion before passing it to Rust.
- Transform targets, obstacles and camera poses into the robot root frame. An assembled robot's
  root is `world`. A grasp is the hand pose **in the object's frame**.
- Map controller joint names to `robot.joint_names()` after locking. The joints of arms sharing
  a root can interleave. Hands follow the order of `RobotOptions::ee_links`.
- Grasp proposals assume z along the fingers and y in their closing direction. Add a hand frame
  if the description's tool site uses different axes. [Hands and frames](docs/robots.md#several-arms-several-hands)

## Lifecycle

Load the robot, create and warm its device, and upload worlds outside the request loop. Submit
independent problems in a batch. Each problem's world index selects a scene from that upload.
Re-upload when the scene changes. Preserve obstacle IDs when building worlds for different
steps of a task. [Changing a scene](docs/perception.md#changing-a-scene)

Fit with movable fingers free before loading them locked. A fit made at one opening can omit
pairs that collide at another. Use `relock` and `with_robot` to change their opening while
keeping the uploaded worlds. Warm the holds you will use on a GPU before starting a timed loop.
[Devices and warm-up](docs/robots.md#make-once-warm-up-reuse)

## Choose the call

| When | Read |
|---|---|
| Choose an IK solution, find a route around obstacles, constrain a carry, or time a path for execution | [Planning](docs/planning.md) |
| Trace tool waypoints, allow tool-axis rotation, or blend paths without stopping | [Tool paths](docs/tool-paths.md) |
| Pick, place, pass an object between hands, or chain a task's motions and effect | [Manipulation tasks](docs/tasks.md) |
| Run a timed motion in a changing scene, handle tracking error, or servo to a moving target | [Live follower and servo](docs/live.md) |
| Build collision worlds from geometry, depth or a fused map | [Perception](docs/perception.md) |
| Generate finger openings and grasps from measured surfaces | [Grasps](docs/grasps.md) |
| Find where something rests on a support or falls inside a container | [Placing](docs/placing.md) |
| Run independently planned arms at the same time | [Coordinating independent paths](docs/planning.md#coordinating-independent-paths) |
| Turn a knob or draw a drawer along its joint | [Articulation](docs/turning.md) |
| Identify and track objects across depth views | [Perception crate](miru/README.md) |
| Generate demonstrations and export them for training | [Training data](docs/training-data.md) |
| Translate Rust examples to Python or read a live MuJoCo scene | [Python bindings](docs/python.md) |

For unlisted tasks, use the [guide index](docs/README.md). Look up calls and their arguments in the [API](docs/api.md).

## Qualify the robot

Before relying on a new model, inspect sphere gaps, overhang at the fingertips, and ignored pairs
whose meshes meet. Save the model you actually checked. Test contacts at the default and named
configurations in the mounted scene. If a fixed jaw is part of the palm's link, name it among
the finger links or valid grasps can fail. For MJCF, also check poses and contacts against
MuJoCo. [Qualification procedure](docs/robots.md#qualifying-a-robot)

## Read results

Keep the input problems with their results so failures can be mapped back to the correct scene.
Read each problem's answer, including failures inside a successful batch call. Print the failure
before tuning. Send sampled joint states to a controller. A plan's spline control points have
no timestamps and generally lie off the path.

## Diagnose a failed request, in order

1. On an input error, check units, frames, joint order and indices in the **same upload**.
2. For a contact, resolve the obstacle in the world of the step that reported it. After a pick,
   check whether its object is still in the world as well as in the hand. After a handover, check
   which links may still touch as the giver withdraws. [Holds and touches](docs/robots.md#holding-objects)
3. For a missed pose, inspect each hand's residual and the constraints before increasing search
   effort. Asking why IK missed can cost another solve. For a partial tool path, inspect the
   failed waypoint before accepting the prefix.
4. For a task, inspect the candidate's failed step before changing its grasps. A valid grasp can
   still fail on the way in, on departure, or in transit. For a measured support with no release,
   inspect the [rest failure](docs/placing.md#why-no-rest) first.

## Footguns

- Supplied IK seeds and live measurements follow the same joint limits as starts. A sensor reading
  beyond tolerance returns an input error. [Joint limits](docs/planning.md#measured-starts-at-joint-limits)
- A per-problem hold goes on the device **without** that hold attached. A world that allows held
  objects to touch obstacles binds those touches in hand order. [Holding objects](docs/robots.md#holding-objects)
- For grasps in clutter, keep the readings beside the object. A cloud fused from several views
  has lost the viewpoint evidence needed to infer a hidden wall. [One-sided walls](docs/grasps.md#walls-seen-from-one-side)
- A fused map retains an object until a camera sees through its old position. Clear what you
  know moved and mask what the hand now holds. [Map updates](docs/perception.md#what-a-caller-knows-and-one-objects-part)
- A continuous joint's stored lower and upper values describe a range for sampling. Use
  `bounds` or `within` to check a measured configuration. [Joint conventions](docs/robots.md#kinematics)
