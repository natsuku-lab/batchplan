# The oracle

The oracle is a consumer of the Python package, kept in the repository so its maintainers meet the
rough edges a user would before a user does. It is a scripted policy: it drives a two-armed robot
of its own through manipulation tasks in a MuJoCo simulation, using only `batchplan`'s public
Python interface, and measures every outcome in the simulator, whose state is the truth, never in
what the planner believes. It is a release check a person runs, not part of the package or of CI.

It lives in `python/oracle/`, beside the package and left out of its wheel and source archive:

- `assets/duo.xml`: the robot, written for it in primitives. A pedestal, two 7-joint arms and a
  parallel gripper on each whose second finger follows the first (`<equality><joint>`), position
  servos on every driven joint and a velocity term fed the trajectory's velocity on each arm
  joint, `<default>` classes, joint ranges in degrees, and `<contact><exclude>` pairs between
  links one apart. Each hand's tool `<site>` has x along the fingers, not the library's z, so the
  oracle adds turned frames (`RobotOptions(frames=...)`) as a user must.
- `assets/tabletop.xml`, `assets/assembly.xml`: scenes that include the robot. A table, free props
  (boxes, cylinders, a cube, a bin, a peg and a cap it seats into with 1.5 mm of clearance, a long
  box) and a mocap body, the intruder, moved by script.
- `description.py`: what the oracle needs to know of a robot (`Description`: its file, each
  hand's site, turned frame and gripper, a home configuration by joint name, the sphere options)
  and how it loads one; everything else, as which actuators drive which joints, is read from the
  MuJoCo model. `duo.py` is the description of the oracle's own robot and its scenes;
  `assets/duo_collision.json`, its spheres, fitted and committed as the robots guide says. Another
  robot is a description of its own and tasks of its own (the `create-oracle` skill,
  `.claude/skills/create-oracle/`). `python -m oracle.qualify [--write]` qualifies the robot
  as `AGENTS.md` says and checks it against MuJoCo: the hands' finger directions with the sites
  and with the turned frames, each link's spheres, what the default configuration touches, the
  hand frames against MuJoCo's sites, and every pair of links MuJoCo finds touching that the
  spheres find clear. `--write` saves the spheres.
- `oracle.py`: `Oracle`, for any description, which owns the robot, its device, the worlds and the simulator. Each
  operation reads the simulator into a world (`World.load` for what is fixed, `World.bodies` for
  what moves), makes the library's documented calls, streams the trajectories they return to the
  servos one physics step at a time, and records the largest tracking error and every contact of
  the robot's that should not have happened. Where it had to write more than glue, a comment
  marked `LIBRARY:` says what the library lacks.
- `tasks.py`: the tasks.

## Running it

```bash
cd python
uv run --with mujoco python -m oracle                       # every task, one seed, on the CPU
uv run --with mujoco python -m oracle --task b --seeds 20 --device both --json results.json
uv run --with mujoco python -m oracle --task j              # b over 20 seeds
uv run --with mujoco pytest tests/test_oracle.py            # the quick check the suite runs
```

`--task` takes letters or names, `--seed` the first seed, `--seeds` how many, `--device` `cpu`,
`gpu` or `both`. It prints one line per run (whether it succeeded, how far the object ended from
its goal, the largest tracking error, the planning time, the physics steps, and any contact that
should not have happened) and a summary table, and exits non-zero on any failure. A task that
fails for a reason the library owns stays in the suite, failing, and the summary marks it
expected to fail with the name of its finding (`EXPECTED` in `__main__.py`).

## Replanning a vertical approach

A stopped Cartesian `follow` can leave a feasible grasp at its endpoint. A free-space plan
to that pose may sweep an open finger through a neighboring part. For a vertical descent,
`oracle.oracle.vertical_approach` adds bounds to an existing pose-goal problem. Pass the
same grasp orientations selected for the approach, including the chosen orientation of a
symmetric gripper. Keep the observed start and the same world, held object and contact allowances.
If a prefix has already executed, remeasure the start and refresh the world first.

From `python/`, the example below lowers both hands from their measured poses in MuJoCo:

```python
import batchplan as bp
from oracle import duo
from oracle.oracle import Oracle, vertical_approach
from oracle.tasks import PARKED

o = Oracle(duo.TABLETOP, duo.DUO)
o.reset(PARKED)
start = o.q()
goals = []
for hand in range(o.robot.hands):
    pose = o.robot.ee_pose(start, hand)
    goals.append(bp.Pose(pose.position + [0, 0, -0.025], pose.rotation))
problem = bp.PlanProblem(0, start, goals)
bounded = vertical_approach(o.robot, problem, half_width=0.003, tilt=0.1, twist=0.1)
plans = bp.plan(o.device, o.upload(o.world()), [bounded])
path = plans.best(0)
if path is None:
    raise RuntimeError(plans.failures[0])
o.execute(bp.Trajectory(o.robot, path))
```

Each column bounds its hand origin around the target's world x and y coordinates, with
`half_width` of room beyond its endpoints in z. The tilt and twist bounds are relative to the
selected goal orientation. The minimum half-width is 1 mm and each angular bound must be
at least 0.01 rad, matching the planner’s resolution. A start outside the column makes `plan` refuse the problem. Use
`follow` for an oblique approach, a custom tool offset, or motion that requires the hands to
stay synchronized along the path. Even a valid plan bounds the modeled hand at checked states.
Measure the actual fingers along the executed motion and confirm they hold the part after lift.

## The tasks

| | Task | What it measures in the simulator |
|---|---|---|
| a | `reach-both` | Both hands to a pose each in one plan: each hand's distance and turn from its goal, and the largest joint travel. |
| b | `pick-place` | The left hand picks a box and sets it down elsewhere, turned, at the first of four sampled goals some way of picking it up reaches (a place planned from every pick plan, for every goal, in one call): the box's distance and turn (up to its half turns) from that goal. |
| c1 | `cylinder-lying` | The right hand picks a cylinder lying on its side and sets it down lying: its distance from the goal and the angle between their axes. |
| c2 | `cylinder-standing` | The same for a standing cylinder, by the left hand. |
| d | `handover` | The left hand picks a box toward one end, hands it to the right, which sets it down: the box against its goal. |
| e | `peg-in-cap` | The right hand holds a cap, the left seats a peg in it from above: how far the peg is off the cap's axis and short of seated. |
| f | `carry-long` | Two hands pick a long box by its ends and set it down together: the box against its goal. |
| g1 | `bin-drop` | The right hand lets a cube fall into a bin with a cube in a corner already, where `falls_into` finds room: whether it lies inside, on the bin's floor, and how far from where the place expected it. |
| g2 | `bin-take` | The right hand takes a cube out of the bin from above and sets it on the table: the cube against its goal. |
| h | `servo-intruder` | The left hand servos after a target sweeping across while the intruder comes down onto its way, waits and leaves: the statuses, what the steps slowed or halted for, and how far the hand ends from the target. |
| i | `follower-intruder` | A planned reach runs under a `Follower` while the intruder moves into its way: whether it replans and arrives, and how far the hand ends from its goal. |
| j | | `b` over 20 seeds, for a success rate. |

Every run also fails on any contact of the robot's the task did not allow: the fingers may touch
what they grasp, and nothing else of the robot may touch anything.
