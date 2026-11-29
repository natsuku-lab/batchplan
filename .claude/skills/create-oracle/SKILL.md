---
name: create-oracle
description: Build an oracle for a robot - a scripted policy that drives an MJCF robot through manipulation tasks in MuJoCo with batchplan's Python package, every outcome measured in the simulator. Use when asked to create an oracle, a MuJoCo smoke suite for a robot against batchplan, or a scripted policy that plans with batchplan.
---

# Create an oracle

An **oracle** is a scripted policy: it reads a MuJoCo simulation into batchplan worlds, plans with the library's documented calls, streams the motions to the simulated actuators, and judges every task by what the **simulator** shows (where the object ended, what the robot touched, how well the joints tracked), never by what the planner believes. It stays **glue**. Where a task needs more than glue (pose arithmetic the library could offer, a retry, a tuned tolerance, a workaround for a refusal), write the smallest thing that works, mark it in the code with a `LIBRARY:` comment that says what the library lacks, and record it as a **finding**. The findings are the oracle's main product.

## The worked example

batchplan's repository holds one (`python/oracle/`; in another project, clone `https://github.com/natsuku-lab/batchplan`). Read it in this order before writing anything: `description.py`, `duo.py`, `oracle.py`, `tasks.py`, `__main__.py`, `qualify.py`, then `docs/oracle.md`. For a new robot:

- **Reused unchanged, by import from `oracle`:** `description.py` (`Description`, `Hand`, and `Actuators`, which finds each joint's position servo and velocity term in the model), `oracle.py` (`Oracle`: mirroring, execution, measurement, pick and place, and on a GPU the warm-ups for holding), `qualify.qualify(description, scenes, write)`, `__main__.main(tasks, description, expected)` (the runner: seeds, devices, the summary, `--json`), and from `tasks.py` the `Result`, `run` and the helpers (`placed`, `on_table`, `hand_down`, `distance`, `axis`, `angle_between`, `command`, `named`).
- **Written anew, in a package of your own beside it:** a description module in place of `duo.py` (the MJCF path, each hand's site, its frame turned to fit, its finger actuator's open and closed commands, its finger joints' open and closed values and the pads' gap, a home configuration by joint name, the sphere options), the scenes, the task functions and their `TASKS` table, and a `__main__.py` and `qualify.py` that call the two above with them. Leave your package out of the Python package's source archive and add it to ruff's first-party list, as `pyproject.toml` does for `oracle/` (the wheel packs only `batchplan/`).
- **What the code assumes of the MJCF:** it loads in MuJoCo; a position actuator on every planned joint and on each gripper's driving actuator (velocity actuators on the arm joints are fed the trajectory's velocity where present); the robot's root at the scene's origin, so the robot's frame is the world's; props as named free bodies (`<freejoint>`, not aligned), moving obstacles as named mocap bodies, the table a named body or geom (`Oracle(support=...)`, "table" by default). A file you did not write for the oracle (from a model collection, an arm and a gripper apart, a tendon-driven gripper) needs [`robot.md`](robot.md) first.

Each `tasks.py` task depends on its scene's props and positions and on which arm reaches where; the operations under it do not.

## Where the answers are

| Question | Place |
|---|---|
| Which call does a task, and how to read its refusal | `AGENTS.md`: "Choose the call", "Diagnose a failed request, in order" |
| Is the robot fit to plan with | `AGENTS.md`: "Qualify the robot"; `docs/robots.md`: "Qualifying a robot" |
| Spheres, budget, pairs never checked | [`spheres.md`](spheres.md) |
| A robot file you did not write (meshes, gains, the gripper's numbers, a home) | [`robot.md`](robot.md) |
| The call for each kind of task, and what goes wrong in MuJoCo | [`tasks.md`](tasks.md) |
| Starts, tolerances, timing, holding objects | `docs/planning.md`, `docs/placing.md` |
| What the worked example measures and found | `docs/oracle.md` |

## Steps

1. **Describe the robot.** Write its `Description` ([`robot.md`](robot.md) for a file you did not write). Done when the file loads in MuJoCo, `description.load()` loads, and every name in `robot.joint_names` is a joint of the MuJoCo model: the two orders differ (batchplan's is breadth first, two arms interleave), so map every value **by name**.
2. **Check it against MuJoCo, then qualify it.** First `scripts/validate_mjcf.py robot.xml --ee <each hand's site> --lock <finger joint>=<open value> ...` (from `python/`, with `uv run`): batchplan's joints, kinematics, contact excludes, self-collision, IK, plans and sphere coverage against MuJoCo's compile of the same file, at default spheres; it names each mismatch and why. Fix the file until it passes. Then qualify the description's own spheres, as `AGENTS.md` ("Qualify the robot") says, through `qualify()`, which checks those against MuJoCo too. Act on each line:
   - *Finger directions:* z the largest part and positive in each hand's frame. Otherwise turn the frame (`Frame(name, site, pose)`; a site with x along the fingers takes a quarter turn about y) and qualify again.
   - *Spheres:* the fingers' overhang and `tips` must leave room for the smallest object and the table under it, and every pair MuJoCo has touching must be one batchplan checks or one you have decided to leave. Where either fails, or the robot does not load on its budget, read [`spheres.md`](spheres.md): the budget, tolerances link by link, and each pair never checked with its remedy.
   - *Hand frames against MuJoCo's sites:* 0 mm; anything more means the frame or the joint mapping is wrong.
   - *The default configuration:* touches nothing in each scene.
   Then save the spheres and commit them ([`spheres.md`](spheres.md#saving-them)). Done when every line reads as above.
3. **Mirror the simulator.** `World.load(scene)` and `World.bodies(scene)` once; at each step the fixed world `with_body(body, Pose(xpos, xquat, scalar_first=True))` for every body, which names its obstacles for it (`world.named(body)`); the table a task's `support` names is the fixed world's `named("table")`. Leave a body out of the world while a problem holds it (`holding`), and keep one another hand holds in the world with a `Touch` for that hand's links. `scripts/validate_bodies.py` checks a scene's bodies against MuJoCo. Done when the default configuration plans a reach in the mirrored world.
4. **Execute through the actuators.** Stream `trajectory.at(t)` every physics step: the position to the servos, the velocity to the velocity terms; then hold the end while the robot settles. **Tracking error** is the largest `|q - q_desired|` over the run: a few mrad means the model's gains and gravity compensation are sound; tens of mrad means they are not, and every later measurement is the controller's, so fix the model first ([`robot.md`](robot.md) says how).
5. **Tasks, one at a time, simplest first:** a reach, then a pick and place, then the rest. For each kind of task, read [`tasks.md`](tasks.md) (the call, and what goes wrong that `AGENTS.md` does not say) alongside `AGENTS.md`'s "Choose the call" table and "Diagnose a failed request" checklist. When a call refuses, read every candidate's stop and contacts before changing anything: most refusals while building were the scene (out of reach, an obstacle moved into the robot), not the library. Done when the task passes on several seeds or fails for a reason recorded as a finding.
6. **Measure in the simulator, and record:** the object's final pose against its goal (up to its symmetries), every contact of a robot body that is not a finger on what it grasps (MuJoCo's contact list, by body), the largest tracking error, the physics steps, and the planning milliseconds. A task with any unwanted contact fails. Run every task on several seeds and on both devices (`Device.cpu`, `Device.gpu`). A GPU pays off from a few hundred problems, so an oracle's one-problem calls plan slower there: its planning times are no speed comparison.
7. **Report the findings,** most costly to a user first. For each: what you were trying to do; the call; what happened (the exact error, or the wrong motion with the simulator's numbers); what you did instead (the `LIBRARY:` comment); what would have made it right (a missing call, a misleading name or doc, a default wrong for the robot, a refusal with no remedy). Include what only cost reading time. A task that fails for the library's reason stays in the suite, failing, marked expected to fail with its finding's name.
