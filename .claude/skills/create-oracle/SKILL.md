---
name: create-oracle
description: Build an oracle for a robot - a scripted policy that drives an MJCF robot through manipulation tasks in MuJoCo with batchplan's Python package, every outcome measured in the simulator. Use when asked to create an oracle, a MuJoCo smoke suite for a robot against batchplan, or a scripted policy that plans with batchplan.
---

# Create an oracle

An **oracle** is a scripted policy: it reads a MuJoCo simulation into batchplan worlds, plans with the library's documented calls, streams the motions to the simulated actuators, and judges every task by what the **simulator** shows (where the object ended, what the robot touched, how well the joints tracked), never by what the planner believes. It stays **glue**. Where a task needs more than glue (pose arithmetic the library could offer, a retry, a tuned tolerance, a workaround for a refusal), write the smallest thing that works, mark it in the code with a `LIBRARY:` comment that says what the library lacks, and record it as a **finding**. The findings are the oracle's main product.

## The worked example

batchplan's repository holds one (`python/oracle/`; in another project, clone `https://github.com/natsuku-lab/batchplan`). Read it in this order before writing anything: `description.py`, `duo.py`, `oracle.py`, `tasks.py`, `__main__.py`, `qualify.py`, then `docs/oracle.md`. For a new robot:

- **Reused unchanged:** `description.py` (`Description`, `Hand`, and `Actuators`, which finds each joint's position servo and velocity term in the model), `oracle.py` (`Oracle`: mirroring, execution, measurement, pick and place), `qualify.py`'s `qualify()`, and the helpers at the top of `tasks.py` (`placed`, `on_table`, `axis`, `command`, `named`).
- **Written anew:** a description module in place of `duo.py` (the MJCF path, each hand's site, its turned frame, its finger actuator with its open and closed commands and its finger joints with their open values, a home configuration by joint name, the sphere options), the scenes, and the task functions; then point `__main__.py` and `qualify.py`'s `main` at them.
- **What the code assumes of the MJCF:** a position actuator on every planned joint and on each gripper's driving finger joint (velocity actuators on the arm joints are fed the trajectory's velocity where present); the robot's root at the scene's origin, so the robot's frame is the world's; props as named free bodies (`<freejoint>`, not aligned), moving obstacles as named mocap bodies.

Each `tasks.py` task depends on its scene's props and positions and on which arm reaches where; the operations under it do not.

## Steps

1. **Describe the robot.** Write its `Description`. Done when `description.load()` loads and every name in `robot.joint_names` is a joint of the MuJoCo model: the two orders differ (batchplan's is breadth first, two arms interleave), so map every value **by name**.
2. **Qualify it**, as `AGENTS.md` ("Qualify the robot") says, through `qualify()`, which also checks the robot against MuJoCo. Act on each line:
   - *Finger directions:* z the largest part and positive in each hand's frame. Otherwise turn the frame (`Frame(name, site, pose)`; a site with x along the fingers takes a quarter turn about y) and qualify again.
   - *Links:* the fingers' overhang and `tips` must leave room for the smallest object and the table under it; name the finger links in `sphere_tolerances` (each halving of a tolerance about doubles a link's spheres). A link no joint moves (a pedestal, a torso) can take most of the budget: give it a loose tolerance of its own. A budget too small is a `LoadError` that names the budget that fits; take it.
   - *Pairs MuJoCo finds touching that batchplan never checks:* raise `SphereOptions.self_collision_samples` (the default dropped the two hands' fingers on a two-armed robot) until none is left.
   - *Hand frames against MuJoCo's sites:* 0 mm; anything more means the frame or the joint mapping is wrong.
   - *The default configuration:* touches nothing in each scene.
   Then save the spheres (`--write`) and commit the file: every load must have the same ones. Done when every line reads as above.
3. **Mirror the simulator.** `World.load(scene)` and `World.bodies(scene)` once; at each step every body as `body.at(Pose(xpos, xquat, scalar_first=True))`. Leave a body out of the world while a problem holds it (`holding`), and keep one another hand holds in the world with a `Touch` for that hand's links. `scripts/validate_bodies.py` checks a scene's bodies against MuJoCo. Done when the default configuration plans a reach in the mirrored world.
4. **Execute through the actuators.** Stream `trajectory.at(t)` every physics step: the position to the servos, the velocity to the velocity terms; then hold the end while the robot settles. **Tracking error** is the largest `|q - q_desired|` over the run: a few mrad means the model's gains and gravity compensation are sound; tens of mrad means they are not, and every later measurement is the controller's, so fix the model first.
5. **Tasks, one at a time, simplest first:** a reach, then a pick and place, then the rest. For each kind of task, read [`tasks.md`](tasks.md) (the call, and what goes wrong that `AGENTS.md` does not say) alongside `AGENTS.md`'s "Choose the call" table and "Diagnose a failed request" checklist. When a call refuses, read every candidate's stop and contacts before changing anything: most refusals while building were the scene (out of reach, an obstacle moved into the robot), not the library. Done when the task passes on several seeds or fails for a reason recorded as a finding.
6. **Measure in the simulator, and record:** the object's final pose against its goal (up to its symmetries), every contact of a robot body that is not a finger on what it grasps (MuJoCo's contact list, by body), the largest tracking error, the physics steps, and the planning milliseconds. A task with any unwanted contact fails. Run every task on several seeds and on both devices (`Device.cpu`, `Device.gpu`).
7. **Report the findings,** most costly to a user first. For each: what you were trying to do; the call; what happened (the exact error, or the wrong motion with the simulator's numbers); what you did instead (the `LIBRARY:` comment); what would have made it right (a missing call, a misleading name or doc, a default wrong for the robot, a refusal with no remedy). Include what only cost reading time. A task that fails for the library's reason stays in the suite, failing, marked expected to fail with its finding's name.
