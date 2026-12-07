# The oracle

The oracle is a scripted policy that drives a two-armed robot through manipulation tasks in MuJoCo, using only the public Python package, and measures every outcome in the simulator, never in what the planner believes. It is a release check a person runs, not part of the package or of CI. To build an oracle for another robot, use the [`create-oracle` skill](../.claude/skills/create-oracle/SKILL.md), which takes this one as its worked example.

It lives in `python/oracle/`, left out of the wheel: the robot and its scenes in MuJoCo (`assets/`; the tool sites have x along the fingers, so the oracle adds turned frames as a user must), the robot's description and committed spheres (`duo.py`, `assets/duo_collision.json`), `Oracle` (`oracle.py`: it reads the simulator into a world, makes the library's documented calls, streams each trajectory to the servos and records tracking errors and unwanted contacts; a comment marked `LIBRARY:` says where it needed more than glue), and the tasks (`tasks.py`). `python -m oracle.qualify [--write]` qualifies the robot as [`AGENTS.md`](../AGENTS.md#qualify-the-robot) says, checks it against MuJoCo, and with `--write` saves its spheres.

## Running it

```bash
cd python
uv run --with mujoco python -m oracle                       # every task, one seed, on the CPU
uv run --with mujoco python -m oracle --task b --seeds 20 --device both --json results.json
uv run --with mujoco pytest tests/test_oracle.py            # the quick check the suite runs
```

`python -m oracle --help` lists the flags. It prints a line per run and a summary, and exits non-zero on any failure. A task that fails for a reason the library owns stays in the suite, marked expected to fail with its finding's name (`EXPECTED` in `__main__.py`).

## Replanning a vertical approach

A free-space plan to a grasp a stopped `follow` left behind may sweep an open finger through a neighbouring part. For a vertical descent, `PlanProblem.with_vertical_approach` keeps each targeted hand's origin in a column around its target. Pass the orientations chosen for the approach and the measured start, in the same world and holding the same. From `python/`:

```python
import batchplan as bp
from oracle import duo
from oracle.oracle import Oracle
from oracle.tasks import PARKED

o = Oracle(duo.TABLETOP, duo.DUO)
o.reset(PARKED)
start = o.q()
goals = []
for hand in range(o.robot.hands):
    pose = o.robot.ee_pose(start, hand)
    goals.append(bp.Pose(pose.position + [0, 0, -0.025], pose.rotation))
problem = bp.PlanProblem(0, start, goals)
bounded = problem.with_vertical_approach(o.robot, half_width=0.003, tilt=0.1, twist=0.1)
planned = bp.plan(o.device, o.upload(o.world()), [bounded])[0]
if isinstance(planned, bp.PlanFailure):
    raise RuntimeError(str(planned))
o.execute(bp.Trajectory(o.robot, planned.path))
```

The rustdoc of `PlanProblem::with_vertical_approach` gives the column's bounds; a start outside it is refused. Use `follow` for an oblique approach, a tool offset, or hands that must stay in step. The bounds hold for the modelled hand at checked states: measure the real fingers along the motion, and that they hold the part after the lift.

## The tasks

Each task's docstring in `tasks.py` says what it does. Every run also fails on any contact but the fingers' on what they grasp.

| | Task | What the simulator measures |
|---|---|---|
| a | `reach-both` | Each hand against its goal, after one plan to a pose per hand. |
| b | `pick-place` | A box against the first of four goals a pick reaches. |
| c1, c2 | `cylinder-lying`, `cylinder-standing` | A cylinder against its goal, and the angle between their axes. |
| d | `handover` | A bar handed over and set down, against its goal. |
| e | `peg-in-cap` | A peg seated in a held cap: off its axis, short of seated. |
| f | `carry-long` | A long box picked and set down by two hands, against its goal. |
| g1, g2 | `bin-drop`, `bin-take` | A cube let fall into a bin where `falls_into` finds room; one taken out onto the table. |
| h | `servo-intruder` | `servo` after a moving target the intruder blocks: statuses, slowdowns, final distance. |
| i | `follower-intruder` | A `Follower` the intruder blocks: whether it replans and arrives. |
| j | | `b` over 20 seeds, for a success rate. |
