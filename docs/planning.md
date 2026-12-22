# Planning

For a first plan from a robot file, run the [Rust or Python quick start](../README.md#quick-start).
Use `plan` when the robot may choose its route to a joint configuration or hand pose. If the tool
must trace a particular line on the way, use a [tool path](tool-paths.md).

## Planning a path

Give `PlanProblem::new(start, goal)` a configuration in the robot's joint order. The goal can be
joint values, a pose for a single hand, or `Goal::Poses` with one entry per hand. With a pose goal,
IK starts at and around the start and selects the nearest free solution that keeps the constraints.
IK leaves an untargeted hand's exclusive joints at their start values. List every joint that
must stay still along the route in `hold`. Pass objects the hands carry in [holding](robots.md#holding-objects).

Upload the scenes together. Set each problem's `world` to its scene's index (`WorldId(0)` by
default), then call `plan` once with the whole slice. Keep the problems if you will need their goals
or world IDs afterwards. Read each answer with `result.at(i)` or walk them in order with `iter()`.

The search tries the straight line and bends around obstructions. With three or more moving
independent arms, it can search the order of single-arm RRT-Connect motions, parking an arm at
its default posture to let another pass. This search needs a possible self-collision along a
candidate move and a clear opening. If no order succeeds, the remaining samples grow whole-robot
RRT-Connect trees. Other robots use those trees directly.
The planner shortcuts and smooths the route and fits a cubic B-spline. `PlanOptions::clearance`
requests room around world obstacles, tapering near both ends. It is a search preference. To check
a required clearance against the robot's actual meshes, see [mesh checks](robots.md#checking-against-meshes).

### Goals a turn away

An unheld joint can reach the goal at a whole-turn equivalent. A continuous joint can take the
long way if the shortest turn is blocked. Use the actual path endpoint when chaining motions.

### Measured starts at joint limits

Starts, supplied IK seeds and live measurements just beyond a joint stop are clamped.
`RobotOptions::limit_tolerance` defaults to 1 mrad (1 mm for prismatic joints). A larger
violation is an input error. If a joint goal copies the measured start on a held joint, it
receives the same correction. A moving start keeps its measured velocity and acceleration.

### Trajectory optimization (optional)

`PlanOptions::seeds` defaults to zero. Set it above zero to optimize additional splines and keep
the shortest valid path, or the shortest duration for coordinated arms. Inspect
`result.seeds(i)` to see which candidates passed. [Planning measurements](benchmarks.md)

### Quicker motions (optional)

Set `PlanOptions::timed` and every answer carries a `trajectory` at full speed. Where it is quicker,
its control points lie where the motion passes them at even times, which takes less time than
`Trajectory::time` of the same path: by how much, and what it costs, is
[measured](benchmarks.md#planning-for-time). It gains little on a long straight move, which runs at
the velocity limits most of the way. The motion cuts the path's corners a
little; it is checked as the path was, at the margin the path was accepted at: `clearance`, or less
where the path itself keeps less. A moving start, an `ongoing` motion and `Goal::Stops` keep the
timing they have without it, and an answer has no `trajectory` where gravity alone breaks a torque
limit along its path.

A quicker motion has less room to brake. Leave `timed` off where the robot has to be able to stop
along its path at any time: on short moves, of half a radian a joint or less, more than half of the
stops asked for are refused ([measured](benchmarks.md#planning-for-time)). A [task](tasks.md) with
the option in `TaskOptions::plan` times the placed path itself at full speed, which leaves less room
still.

With `timed`, a problem's answer is its quickest seed rather than its shortest, so
`seeds: 1, timed: true` optimizes the searched path once and keeps whichever of the two is
quicker. That gives the quickest motions, and optimization dominates the planning time.

For a speed scale, a payload or a hand's speed cap, time `path` yourself
([below](#executable-trajectories)).

### Time budgets and determinism

`PlanOptions::time_budget` limits search and optimization. The first round of pose-goal IK
always runs, work already submitted can finish, and validation still runs. Allow for that in a
controller deadline. Without a time budget the planner uses no clock. GPU rounding in pose-goal
IK can change the endpoint across devices or batch sizes.

For independent arm goals, `plan` fits each arm in time and keeps the shorter of that motion and
the synchronized one. A shared joint, shared grasp or hand constraint keeps the arms together.
Read the executable motion from `Planned.trajectory` when present. For an arm still travelling,
set `PlanProblem.ongoing` to its previous trajectory and elapsed seconds. List its joints in
`hold` and copy their current positions into both endpoints. The returned trajectory preserves
those joints on the original clock, including velocity and acceleration, then holds them at rest.
Use that trajectory directly: the geometric `path` alone carries no retained clock.
`Trajectory::stop` slows arms on clocks of their own as one, along the motion that was checked, and
a stop can be `ongoing` as any motion can.

### Stops

When several arms each work through a list of places, as tack welds or inspection poses, give
`Goal::Stops` one ordered list per hand. A `Stop` is the hand's joints and the seconds it rests
there. A rotary joint reaches the requested turn. `plan` routes each leg against the world and the hand's own arm, times all the routes
together and checks the whole schedule continuously. `Planned.trajectory` is that schedule. A hand
leaves a stop once its dwell is over and its next leg is clear of where the other hands are by
then, the hand with the most time left first. Where you have a leg planned already, put its path
in `Stop::path`. The fitter times that route on the common knot grid and checks the resulting
spline.

Which hand takes which stop, and in which order, is your choice. A leg without a route fails as
its own plan would. A collision found while fitting the routes gives `MotionConflict` with the
time and contacts. Try another order or add a stop that takes an arm out of the way. If the
continuous check cannot certify the spline, the fit can also return `NoSpline`.

## Inverse kinematics

Call `solve_ik` separately when you need configurations, your own IK tolerances or a particular
solution. `IkProblem::new(target)` targets a single hand. For several hands, give `targets`
one pose or `None` per hand. Set `seed` to the current configuration to start the first seed there.
On success choose `best()` for clearance or `nearest(q)` for joint distance. Pass the chosen
configuration to `plan` if a collision-free route to it is required.

`at(i)` gives `None` when no seed succeeded. Only call `ik::failures` if you need the reason.
It can solve missed problems again without the collision push. `ReachedWithoutPush` supplies a
free configuration you can use directly. `Collides` names contacts at a reaching seed.
`Unreachable` gives the residual for each targeted hand.

### Why a problem failed

| Plan failure | Next check |
|---|---|
| `StartCollides`, `GoalCollides` | Read the contacts against the problem's world. If a link is intended to touch an obstacle, scope a [touch](perception.md#allowed-contacts) to that pair. |
| `GoalUnreachable` | Inspect the hands' pose residuals and frames. If all hands converged, check the constraints. To change IK tolerances, solve separately and plan to its configuration. |
| `NoPath` | Inspect the passage and the collision model before increasing `max_samples`. |
| `NoSpline` | A route failed its spline or swept-clearance check. Try more `control_points` or a different route. |
| `MotionConflict` | Inspect the hand, time and contact witnesses. Change the free arm’s route or release time. |
| `OutOfTime` | Allow a longer budget. |

## Constraints along the path

Use `PlanProblem::constraints` when a hand must stay upright, inside a box or at another hand.
Start and goal must both satisfy the bounds. Set `HandConstraint::tilt` for a cup's allowed
angle from upright. Add `twist` to constrain its heading (a bounded twist requires a tilt bound
of at most π/2). Set `position` for a box about the reference position, and `relative_to` for
bounds measured in another hand's moving frame. Zero bounds still allow IK tolerance.
For a descent with a selected wrist orientation, see [vertical approaches](oracle.md#replanning-a-vertical-approach).

## Executable trajectories

Use the answer’s `trajectory` when present, as with `PlanOptions::timed`. Otherwise time its B-spline control points with
`Trajectory::time(robot, path, &timing)`. For a batch use `time(device, paths, timings)` with one
`Timing` per path, or an empty slice for defaults. Sample the returned trajectory at a frequency
in Hz with `sample`, or reuse a `JointState` and fill it at a time in seconds with `at`.

`Timing::speed_scale` slows the joints. To cap a hand or tool tip, set `hand_speeds` with a
`HandSpeed` at the desired `tool_offset`. Use `near` to slow only around the contact point.
`trajectory.check(robot, None)` checks the start at rest and the robot’s joint limits, including enabled torque limits. Recheck the scene during [live execution](live.md).

### Torque limits

Enable `RobotOptions::torque` when loading the robot. `TorqueOptions` describes the model's limits. Give gravity in the robot frame and inspect
`robot.qualify(false)?.massless` for missing inertials. Set the carried object's `Held::payload`
and pass that hold in `Timing::holding` on the robot without it attached. Gravity alone can exceed
a joint's limit, in which case slowing down cannot produce a feasible timing.

### Starting from a moving state

Set `PlanProblem::start_motion` to the measured velocity and acceleration at the start position.
Held joints must be at rest or match their `ongoing` motion. Give the same free-joint motion to `Timing::start`,
with full speed scale and empty hand caps. The first control points encode that motion. Check it with
`trajectory.check(robot, Some(&measured))`. A moving start may leave too little room to brake.
