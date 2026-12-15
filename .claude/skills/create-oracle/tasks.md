# Plan and diagnose contact motions

Choose the physical transition below. When a rollout goes wrong, start at the [first divergence](audit.md#first-divergence) between the command and the observed motion.

## The planner stops

Read the [failed request](../../../AGENTS.md#diagnose-a-failed-request-in-order). Inspect the named contact, failed waypoint and per-hand position and rotation errors that the operation provides. Check the measured start, reach, scene transforms and the axes the task actually constrains. If a valid motion exposes a library limitation, save the smallest reproducer, the diagnostic and any workaround with the failing case.

A path that stops short fails its phase, with its `stopped` (a collision's `contacts`, a miss's per-hand errors) and `fraction`. Another motion takes its place only where the phase chose a recovery in advance, with a bound on its tries. For a vertical approach that recovery keeps the selected wrist orientation: [bounded approach recovery](../../../docs/oracle.md#replanning-a-vertical-approach) on the hand origin. Check the executed pads clear nearby parts. For other directions or a tool offset, use a [Cartesian tool path](../../../docs/tool-paths.md#moving-the-hand-along-a-path). Coordinate simultaneous tool paths on the same robot with `ToolPath.also` so the planner checks both arms together.

## One owner per collider

In every call, each colliding geom is one of two things: an obstacle of the world, or part of one of the problem’s `holding`, a `Held` per object, the objects of both hands in one list. Taking hold moves a body’s geoms out of the world (`exclude`) and into `holding` by its measured grasp; letting go returns them. A body in two places shows as a start that collides with itself, `RobotPart.Held(0)` against its own obstacle. Rebuild the contact rules at each change: a rule written for a body as a held link no longer names it once it is an obstacle again, and the fingers leaving it need a world touch instead. [Holding objects](../../../docs/robots.md#holding-objects)

## Contact tolerances

Keep `ToolPathOptions.precision` at least as tight as the smallest contact-axis tolerance. Choose `rotation_precision` for the alignment the working tip needs. These set default path accuracy, and each step’s IK holds every hand, a shared hold’s partner included, to a tenth of them: 0.1 mm and 0.001 rad at batchplan’s defaults of 1 mm and 0.01 rad. Where a two-hand carry stops `Unreachable` with a hand’s errors about that size, set `precision` to what the contact needs. Give each `ToolPath` or `HandPath` its own `PoseTolerance` for axes the task can relax. For a scoop, allow the wrist its available yaw while bounding pitch and the distance to the bowl. Position bands use the target frame unless `world_position=True`. Measure the tip-to-surface gap at the end of a descent and keep the contact-normal band within the seating depth. [Cartesian tool paths](../../../docs/tool-paths.md#moving-the-hand-along-a-path)

Rotation bands are about the target’s axes: for a hand frame with Z along the fingers, Z is roll, and a wide roll band lets a `follow` end with the jaw turned by up to the band, each pad moved about the band times half the gap between the pads. An arm of fewer than six joints cannot hold every axis: free one it cannot hold. Which one depends on the arm and its pose, and a band must be wide enough for the turn the move asks: follow the move once per axis freed (a band of π) in one batch, and keep one covered.

## The arm stops between motions

Send each phase as one motion. Pass consecutive motions, such as the move over a contact and the stroke down to it, to `join` as one `Sequence`, and time each path it returns with a cap that holds only near the contact, `Trajectory(robot, path, hand_speeds=HandSpeed(hand, speed, near=Near(contact.position, radius)))`: the arm comes fast and arrives slowly. A join gains most where the motions carry on in about the same direction, and keeps a stop where a blend is not sooner as `Trajectory` times it without caps, which leaves your cap out: time the joined paths against the motions apart. Give a stroke’s waypoints to one `ToolPath`: through a gentle turn the hand keeps moving and ends sooner than with separate strokes. Through a sharper one it slows, or stops where its motion would leave the path’s `precision`, so the outcome depends on the angle and on `precision`, and separate strokes can end sooner: time both at a corner. [Joining motions](../../../docs/tool-paths.md#joining-motions)

## Choose one orientation for a staged motion

Solve IK at the first stage for every candidate orientation, in preference order, in one `solve_ik` batch, each problem’s `targets` a pose per hand. Give each solved candidate one `ToolPath` from its IK solution through the remaining stages, with the other hand’s stages as a `HandPath` in `also`, and follow them all in one batch. Take the first in preference order whose `fraction` is 1: its start configuration is where to `plan` to. For an arm already at the work, skip the IK and start every candidate’s path at the measured configuration, through every stage: its first leg is a straight move from where the arm is. `follow` keeps no clearance of its own, unlike `plan`, and stops only at contact: ask for clearance with a guarded touch on the obstacle, `world[k] = world[k].replace(touch=[*world[k].touch, bp.Touch(links, clearance=...)])`. [Cartesian tool paths](../../../docs/tool-paths.md#moving-the-hand-along-a-path)

## One hand stays on a surface

Carry the stationary hand’s guarded `Touch` into each subsequent world while the other hand moves. Resolve the surface name again with `world.named(...)` after each rebuild: a rebuilt world numbers its obstacles anew. Apply the same pad links and minimum signed distance until the anchor lifts. If a new call reports `StartCollides` or a Cartesian `Collision` at fraction zero, inspect the named pair. A pad resting at −10 mm in the collision model satisfied a −12 mm guard and violates a −8 mm guard. Keep the moving arm’s own clearance. [Guarded surface contact](../../../docs/perception.md#allowed-contacts)

## A grasp misses or slips

Check pad contact at closure and again after lifting. Measure object motion relative to the hand. In MuJoCo, [observe_grasp](../../../docs/python.md#measuring-a-grasp-in-mujoco) provides both observations. Recompute the grasp from the live object before a bounded retry. For thin parts, inspect the pad’s lower edge against the support as well as the intended pinch point.

## A pitched or side-on hand

For a pitched grasp of a shape with the jaw level, give `ShapeGraspOptions.tilt`: it turns each grasp about its closing line, so a level jaw stays level. [Turned grasps](../../../docs/tasks.md#picking-up-and-setting-down)

Set a pitched or side-on hand’s height from its lowest point, which `robot.hand_spheres(hand)` gives at any pitch, on the robot relocked at the grasp’s opening, `robot.relock(gripper.locked_at(opening))` (the loaded opening where the collision model locks the fingers): at some pitches the opening moves that point, so take it at each opening the grasp passes through, approaching, closed and released. Fingertips that reach below the pinch point put a mid-height bite into the support: raise the bite until every opening clears it. It is the hand the planner checks, so it needs no height measured per robot. [Hands](../../../docs/robots.md#several-arms-several-hands)

## Insert into a fixed or held socket

Align outside the opening. Once the grasp has settled, capture the hand pose in the object frame with `object_pose.inverse().mul_pose(hand_pose)`, using the planner’s hand frame. In MuJoCo, `Held.from_mujoco_body` captures this transform from the live body and measured joints. Reuse that `Held` through seating. Use later grasp observations to detect slip. If the part slipped, recover the grasp and measure it again.

Send the aligned approach and seating waypoints in one `follow` when contact permits a continuous stroke. When joining compatible paths, verify the entire blend stays within the insertion tolerances. [Joining motions](../../../docs/tool-paths.md#joining-motions) Keep deliberate stops for probing or force checks. If the other hand holds the socket, give every call both, `holding=[socket, plug]`, so every call checks both. Give the seating stroke alone the plug that may touch the socket, `plug.replace(touch_links=[bp.RobotPart.Held(socket.hand)])`. Verify insertion depth after withdrawal.

Where the gap at the mate is narrower than the held part’s spheres reach past it (up to their tolerance, 5 mm by default), fit them closer before allowing any contact: make the hold with `spheres=SphereOptions(tolerance=...)` under the gap, and read the clearance at the seated pose with `device.contacts(..., holding=[[socket, plug]])`. `Held.from_mujoco_body` holds a mesh geom as its box, so a bore or slot is seen only where primitive geoms shape it. [Holding a MuJoCo body](../../../docs/python.md#holding-a-mujoco-body) Then, into a fixed socket, let the part touch the flat it lands on alone, `bp.Touch.held(hand, clearance=...)` on the seat: pins, walls and stops stay checked. A socket the other hand holds is one link, which `touch_links` frees whole: check its pins and walls by the clearance read at the seated pose. Turn the part to the features’ yaw above their tops and descend straight. A descent that still stops on a pin is misaligned: measure the part in the hand again before changing a rule. [Holding objects](../../../docs/robots.md#holding-objects)

## A hinged, sprung or threaded fixture

Read the joint’s anchor and axis from the simulator when the phase starts (MuJoCo: `data.xanchor`, `data.xaxis`), so a turned or mirrored fixture needs no sign of its own. Before choosing the stroke’s direction, step the joint a little each way on a copy of the state and see where the feature you grasp and the end that does the work each go: across a pivot they move opposite ways, and a feature’s travel along one axis can reverse partway through the range.

Carry the grasp about the joint’s line: a straight pull fights the joint and slips off the grip. `articulate` with a `Stroke.Turn` plans the reach, the stroke about a `Screw` and the release, and checks what the part sweeps. For a stroke from where the hand already grips, as the way back, give one `ToolPath` the waypoints of `Screw(anchor, axis, pitch).path(hand_pose, angle, precision / 2)`, the pitch a thread’s lead over 2π, and follow them at `precision / 2`, as `articulate` does: half for how far the straight moves sag off the arc, half for how far the hand strays from them. Through it, either hold the part, with its mount as what it may touch, or leave it in the world with the hand let touch it, its sweep unchecked. [Turning](../../../docs/turning.md#turning-a-thing-about-an-axis)

To hold a sprung part open while the other hand works, keep the holding hand’s contact with the part as [a guarded rule](#one-hand-stays-on-a-surface) in each world the other hand plans in, and keep commanding that arm its last targets: its measured joints are where the spring has pulled it. Before each of the other hand’s commands, compare the two and fail the phase past a bound you set. Bring the part back by the reverse stroke under a speed cap until it meets what it closes on, since a hand opened at full deflection lets the spring throw it. Check the joint’s angle and what was seated after settling.

## Hand over a short or rounded vessel

Keep the donor upright on the upper band. If the wrists compete for space, move the receiver around the vessel to reach a separate lower band. Set its height from the distance the pads extend below the grasp and the clearance needed when the vessel rests on its base. Verify receiver pad contact, open the donor fully and check that its pads clear before retreat. Confirm the receiver alone supports the vessel through retreat. Watch a light vessel for tilt or drag.

## Lift with both hands

On opposing handles, match the pad heights and align each jaw’s closure axis with its handle before lifting. Set the primary hand’s measured grasp in `Held.grasp` and the partner’s in `Held.also`: in MuJoCo, `Held.from_mujoco_body(..., also=[partner])`, with the partner’s hand index, measures both from the one state. Check the load’s tilt on lift-off. Opposing pad moments can rock a load even when both hands maintain contact. A long straight carry at the pickup attitude can run a wrist out of range: lift straight with `follow`, `plan` with the same hold to above the seat, level under a `HandConstraint` tilt, then descend straight. Loaded arms sag unequally, so level the load from each end’s measured height before a descent onto a fit. [Shared grasps](../../../docs/tool-paths.md#moving-the-hand-along-a-path)

## Fold or pull loaded cloth

Locate the material edge on the deformed mesh after each fold or pull. Check which patch moved and where it landed after release. Before picking up a load, remeasure its pose and verify that the anchoring pads still press the cloth against its support. A brief contact high on a fold can vanish as the fold relaxes. If the anchor needs reseating near the base, use `plan` to reach a clear approach when a straight descent would clip the elbow or base. Confirm sustained support through pickup. After opening on cloth, withdraw along the fingers’ axis so the open fingertips slide out without dragging it.

If a MuJoCo `<flexcomp>` scene has a separate coplanar collision plane used only by the cloth, omit its named geom or dedicated body with `World.sync_from_mujoco(..., exclude=[...])`. Retain the real tabletop for the robot and payload and verify its presence in the planning world.

## One link of a cable or chain

Hold only the link the fingers close on, `Held.from_mujoco_body(..., include_subtree=False)`, and leave that link’s geoms out of the world by name: a body named in `exclude` takes every body below it. [Holding a MuJoCo body](../../../docs/python.md#holding-a-mujoco-body) The rest of the chain stays an obstacle, and the links that join the held one overlap its spheres from the start: let it touch those two, `bp.Touch.held(hand)` on each, in each world. Read the chain again before each motion, and choose each stroke from where its links are then, not from a link index fixed in advance. Move a tethered end on a sphere about its anchor with a radius under the tether’s length, so lifting it over an obstacle cannot pull it from the fingers. After release, check it stays seated through settling: a bent cable springs back. [Bodies that move](../../../docs/perception.md#bodies-that-move)

## Place or pour

Check the receiving surface and object orientation before opening. For fragile payloads, sum normal contacts per finger at each physics step and track impacts separately. For a container or pour, check each item’s final containment and the swept tool and rim during withdrawal. [Pick and place operations](../../../docs/tasks.md#picking-up-and-setting-down)

## A tool moves but the workpiece does not

Plan the motion of the working tip, edge or other feature using its measured offset on the held object. Cap the stroke’s speed there too, `HandSpeed(hand, speed, tool_offset=held.offset_in_hand(tip))`: the tip moves faster than the hand wherever the wrist turns. Choose the stroke endpoints from the current workpiece and receiver geometry. Keep the intended contact local with a guarded clearance. Verify tool-to-workpiece contact and its physical effect after the tool withdraws.

## A moving obstacle returns

Update its pose on the simulation clock, including time spent waiting for the next command. Check the swept space of the payload and each moving link through withdrawal. A clear path at the start of a transfer can close before it finishes. Bound the wait or choose a route with clearance for the return stroke. Replay with the relevant control delays and inspect minimum separation. [Live planning](../../../docs/live.md#live-motion)
