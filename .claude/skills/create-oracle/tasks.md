# Tasks: the call, and what goes wrong

Read the section for the task you are building. `AGENTS.md`'s table gives the call for every task and its checklist the order to diagnose a refusal in; this adds what building an oracle in MuJoCo showed and those do not say. Task headings with a function name refer to `python/oracle/tasks.py`. The contact checks also cover tasks audited on the T701.

## Every task

- **Start from the simulator's state** (`oracle.q()`), never from a plan's `end`: the robot settles a few mrad away, at times a hair past a joint limit. `start_limit_tolerance` on `PlanOptions` and `ToolPathOptions` (and `TaskOptions.plan` for `pick`, `place` and `handover`) clamps a start that far past a limit to it; a start in contact is still refused, by name.
- **Mirroring the scene.** Prefer `World.sync_from_mujoco(model, data, robot=robot, exclude=...)` for scenes with concave multi-geom fixtures, rotated cylinders, or articulated fixtures (box flaps, doors, drawers): it reads live `geom_xpos`/`geom_xmat` directly, caches mesh convex-hull grids, and names every obstacle by its body (or world geom) so `world.named(...)` works unchanged. If you compose transforms on an `Obstacle` manually, use `obstacle.transformed(pose)` (composes), never `obstacle.placed(pose)` (replaces its local offset/rotation).
- **Supports by name.** `World.load`, `World.sync_from_mujoco` and `World.with_body` name each obstacle for its body or geom: a task's `support` is `world.named("table")` (`Oracle(support=...)`), and a body's obstacles are `world.named(body)`.
- **Guarded surface sliding.** When a hand or held object must slide along a tabletop, rack divider, or enclosure mouth, use `Touch.guarded(obs, links, clearance)` or `Touch.held_guarded(obs, hand, clearance)` with a small negative or zero `clearance` (e.g. `-0.004` m for 4 mm sphere overhang) instead of binary `Touch`. Binary `Touch` blinds collision checking for the entire hand against that body and lets it plunge through; a guarded margin removes standoff repulsion while still blocking deeper penetration.
- **Reach.** Most early refusals (`Unreachable` at the grasp or the release, `Depart: Unreachable`) were poses past the arm's reach. Place props and goals where the arm reaches with its hand pointing down, and keep lifts short.
- **A body another hand holds** stays in the world, where the simulator has it, with a `Touch` for the holding hand's links (`Oracle.world`); otherwise the other hand's plans pass through it.
- **Targeting a held object or custom TCP offset.** Build multi-geom held objects directly from MuJoCo with `Held.from_mujoco_body(model, data, body_name, robot, hand, q)` (preserves the body's frame origin, all colliding geoms as `object` + `parts`, and live `grasp`), then use `PlanProblem.for_held(robot, world, q, held, goal, offset=...)`, `IkProblem.for_held(...)`, or `ToolPath.for_held(world, q, held, waypoints, offset=...)` (or `tool_offset` / `tool_offsets` with `Held.offset_in_hand`) instead of computing body-to-TCP transforms or bounding-box proxies by hand. In `follow`, rotations pivot directly around the offset (e.g., `mug_spout`, `brush_tip`, `plate_center`) instead of swinging it on a chord.
- **Cartesian pours, sweeps, and downward descents (`follow`).** Pass `tolerance=PoseTolerance.axis_aligned(0.001, 0.01)` (constrains position + tool Z axis, free spin about Z), `PoseTolerance.position_only(0.001)`, or per-axis `PoseTolerance((px, py, pz), (rx, ry, rz))` on `ToolPath` / `HandPath` so unconstrained roll/yaw does not hit `ToolPathStop.Unreachable` near wrist limits.
- **Stopped Cartesian waypoint.** On `ToolPathStop.Unreachable`, read `waypoint` and each entry in `hands`. Identify which tool missed and compare its position and rotation errors with its constrained axes before changing the grasp.
- **Simultaneous independent dual-arm strokes (`follow`).** Pass `also=[HandPath(other_hand, other_waypoints, tool_offset=..., tolerance=...)]` on `ToolPath` instead of batching two single-arm `follow` calls and post-checking `device.contacts`. Both arms move in lockstep (one coupled DLS solve if they share joints, independent simultaneous solves otherwise) and self-collision between the arms is checked along the whole spline.

## Contact motions

- **Known objects.** Give the asset a grasp site or a pair of handle sites, a local jaw direction, a calibrated opening and an approach offset. Resolve those sites against the live instance at phase entry. Keep the task recipe in terms of the intended object motion. Batch admissible destinations when several poses meet the same goal.
- **Thin parts on a table.** Inspect the actual pads and part when the jaws close. A Cartesian descent can stop a few millimetres short, then a successful free-space fallback can swing a finger through the part. For a vertical hand-origin descent, keep the selected wrist orientation and use `PlanProblem.with_vertical_approach` as in the [bounded approach example](../../../docs/oracle.md#replanning-a-vertical-approach). Compare the executed fingertip trace with the intended straight approach. Select a reachable pinch height that leaves clearance for the lower edge of each pitched pad and still catches the part. Verify elevation of both parts before debugging coaxial alignment.
- **Cloth.** Pin the supporting edge with one hand while the other folds a sleeve or flap. After that fold, locate the next edge on the deformed mesh and measure both hands' approach, lifted waypoint, landing and release. For unfolding, measure both edges along the same strip of fabric so a crumpled corner cannot shift the opposing grip. Check the spread and the cloth's position on its mat after release. Leave room for the open fingers to withdraw past one another. When the edge stays on its original side, remeasure it and retry from a different grasp angle within the episode budget.
- **Pulling a loaded cloth.** Angle the pull toward the receiving hand. Hold the cloth there while the other hand clears, then use the object's measured pose for pickup. Check whether the object rolled after the pull and whether the supporting fingers still touch the cloth. For a rigid payload, sample [`observe_grasp`](../../../docs/python.md#measuring-a-grasp-in-mujoco) after closing and after lifting. Check the named pads still touch and use `drift_from` to measure slip before carrying or lowering. An empty hand can drive into the destination when a pick misses.
- **Held tools.** Measure the working tip relative to the wrist after grasping. Choose each stroke from the current debris and receiver geometry, then keep its start and end fixed while in contact. A stray outside the pan mouth needs a stroke from its outside face toward the opening. Check where the debris settles after the tool withdraws. A piece crossing the lip during a stroke can trigger the evaluator before retraction.

## A reach (`reach_both`)

`plan` with a `PlanProblem` whose goal is a `Pose` or `None` per hand (`None` keeps that arm where it is). A pose goal may end on an IK branch far from the start: record each joint's travel, and treat a swing of more than about a radian on a short reach as a finding.

## Pick and place (`pick_place`, `cylinder_lying`, `cylinder_standing`)

- **Gripper:** `robot.gripper(hand, GripperCalibration(gap, 0.0, closed))`, `closed` the finger joints' values with the pads together (`Hand.closed_joints`). With a collision model fitted with the fingers locked, a hold at another opening than the loaded one is refused: grasp at the loaded opening, or fit the model with the fingers free.
- **Grasps:** `grasps(obstacle as it stands in the world, gripper, ShapeGraspOptions(floor=support top + 5 mm))`; for a body of several shapes, see [onto what another hand holds](#onto-what-another-hand-holds-peg_in_cap).
- **Steering the grasp** (from the side, from one side): filter the poses, or price them with `Hold(pose, cost=...)` so the cheapest plan that gets through runs first. Plans that get through come back least cost first.
- **After closing,** measure the grasp the fingers settled on, `object_pose.inverse().mul_pose(hand_pose)`, and hold that (`held.replace(grasp=...)`): the planned grasp is off by the slip.
- **Place:** the world without the object, `place_poses(held.object, goal, turns)` with the goal's height its resting height on the support, `Place.support` the table.
- **A goal the chosen grasp cannot reach:** a pick runs one grasp, and a goal at the edge of the arm's reach may suit none but another. Plan the place from every pick plan's `end`, holding by its `held`, for every goal you would accept, in one `place` call, and run the pick that gets one through (`Oracle.pick_and_place`).

## A handover (`handover`)

Pick toward one end (`ShapeGraspOptions(along=0.75)`), then `Handover(robot, world, q, held, to)`. The object must be long enough for two palms side by side along it: a 6 cm box failed every one of 72 candidates. Close the taker, open the giver, then run the departure; the taker's hold is the plan's `held`, measured again. For a short vessel, give the two hands distinct contact bands, such as upper rim and lower barrel. Command the object's upright pose for placement and check its tilt, its support and separation from both hands after withdrawal.

For fragile payloads, measure the normal load on each finger at each physics step. Sum the contacts on that finger and track the peak. Record impacts against the table or tools separately. During transfer, check that the receiver supports the object while it clears the donor's open jaws. Before opening the receiver, check the object's height and support contact. Continue the rollout through withdrawal and settling to catch a released vessel rocking over.

## Onto what another hand holds (`peg_in_cap`)

- A body of several shapes (a cap of a disk and a ring of walls) is picked as one thing: `Pick(object=its first obstacle, parts=the rest)`, grasps from `grasps_on` of `Surface.from_shapes(its shapes, RestOptions().touching)` with `shell=None`, each moved into the first shape's frame (`Oracle.pick` does both for any body `world.named` finds several of). Keep grasps that close across the whole cap, the IK frame on its axis: a grasp of one wall puts a finger inside, in the peg's way. The hold's frame is its first shape's, so measure the hold with that shape's pose in the body (`Body.shapes[0].pose`).
- The support is where the docs say: `robot.ee_pose(q, onto.hand).mul_pose(onto.grasp.inverse())`.
- **`Place.lower` must exceed how deep the object goes in.** Otherwise the move in begins with the object inside the support, which the transit may not touch, and every candidate stops at `TaskStep.Transit` as a collision, with the support's held link in its contacts.
- On a GPU the place runs on three robots, whose kernels its first call builds inside its planning time: `Oracle.place` warms them first (`Oracle.warm_onto`), as `docs/devices.md` says.
- Present the support with a `plan` holding it (`PlanProblem(..., holding=held)`) where the other arm reaches over it, and grip it from the side, away from where the other arm comes down.

## Two hands on one object (`carry_long`)

`Pick(..., also=HandGrasps(other_hand, grasps))`: the two lists go together entry by entry, so pass the product of each hand's grasps toward its own end (`along=0.75`, split by the grasp's position along the object). Close both, lift, then `place` with the plan's `held`, which names both hands.

## Into and out of a container (`bin_drop`, `bin_take`)

- Into it: `falls_into(device, [RestProblem(held.object, 0, near=the opening's middle)], [surface])`, then `place` with `Release.from_(fall)` for each fall and the container's shapes as `Place.support`. It takes a `Surface`: the container's shapes, and what is in it, become one with `Surface.from_shapes(shapes, RestOptions().touching)`.
- A fall onto what is already in the container is a fall: it is held in where the rim stands as high over where it lands as its middle over its bottom. Falls come nearest `near` first, each costing its distance, and a place runs the least cost first: to land on the floor, price each release by how deep under the rim it lands (`Release.from_(fall).replace(cost=-fall.sunk)`). Where the container's floor has no room past `RestOptions.clearance`, the only falls are onto what is in it.
- Out of it: grasps from above, the container's floor as the support and the grasps' floor, a lift that clears the walls.

When one hand holds a lid, stage the retrieving hand outside the opening while the lid rises. Read the grasp height from the object. Draw the object through the mouth as it lifts and hold the lid until the object clears. Inspect contact pairs and peak force to catch a wrist pressing into a side wall even on a successful retrieval.

For a pour, log each item's source and receiver membership before lifting, after tipping and after settling. Keep the receiver's lip in the plan. A high spout can send an item bouncing back over a rim after it first registers inside. Check the swept bowl during withdrawal as well as the fruit positions.

## Servoing after a moving target (`servo_intruder`)

`servo` at the control period, each step from the state the last returned (not the measured one), the world uploaded again each step with the obstacle where the simulator has it. Name what a step slowed or halted for through `ServoStep.contacts`. An obstacle that moves into the robot gives `Halted` with a clearance below zero: that is the scenario, so bring obstacles in from away from the arm and take them out the same way.

## Following a plan while the world moves (`follower_intruder`)

`Follower.tick(device, worlds, now, measured_state)` each period, the worlds uploaded again. An obstacle must be in place before the hand comes near it, or every tick reads `Collides`. A follower that ends `Blocked` found no way on: record it as the task's result.

When the simulation clock advances during policy inference, repeat the episode with different inference delays. Step the moving obstacle under the previous control and measure its actual position as the hand enters the crossing. Check minimum separation, payload support and obstacle tilt through withdrawal. Bound any wait for measured clearance.

Before starting a handover, check the payload and both wrists against the space the obstacle can sweep through until the donor withdraws. A vase returning through the exchange hit the mug during staging in one trial and a wrist during gripper closure in another. Raising the exchange until both cleared the measured rim prevented both contacts.
