# Diagnose a phase

Start at the first difference between intended motion and measured execution. Use the relevant observation below.

## The planner stops

Read the [failed request](../../../AGENTS.md#diagnose-a-failed-request-in-order). Inspect the named contact, failed waypoint and per-hand position and rotation errors that the operation provides. Check the measured start, reach, scene transforms and the axes the task actually constrains. If a valid motion exposes a library limitation, save the smallest reproducer, the diagnostic and any workaround with the failing case.

For a stopped vertical approach, keep the selected wrist orientation and use [bounded approach recovery](../../../docs/oracle.md#replanning-a-vertical-approach) on the hand origin. Check the executed pads clear nearby parts. For other directions or a tool offset, use a [Cartesian tool path](../../../docs/planning.md#moving-the-hand-along-a-path). Coordinate simultaneous tool paths on the same robot with `ToolPath.also` so the planner checks both arms together.

## A grasp misses or slips

Check pad contact at closure and again after lifting. Measure object motion relative to the hand. In MuJoCo, [observe_grasp](../../../docs/python.md#measuring-a-grasp-in-mujoco) provides both observations. Recompute the grasp from the live object before a bounded retry. For thin parts, inspect the pad’s lower edge against the support as well as the intended pinch point.

For cloth, locate the material edge on the deformed mesh after each fold or pull. Check which patch was lifted and where it landed after release. A missed hem needs a fresh grasp. For a load riding on cloth, locate the load again before grasping it.

## A transfer or placement fails

Check who supports the payload at each transition. During a handover verify receiver contact, donor clearance and receiver-only ownership. For a shared carry, supply the hand grasps together. For fragile payloads, sum normal contacts per finger at each physics step and track impacts separately. Check the receiving surface and object orientation before opening, then observe the payload through retreat and settling.

For insertion onto a held support, keep the support in collision checking with contact allowed at the intended links. Begin the insertion far enough outside the opening for the transit to clear it. For a container or pour, check each item’s final containment and the swept tool and rim during withdrawal. [Pick and place operations](../../../docs/planning.md#picking-up-and-setting-down)

## A tool moves but the workpiece does not

Plan the motion of the working tip, edge or other feature using its measured offset on the held object. Choose the stroke endpoints from the current workpiece and receiver geometry. Keep the intended contact local with a guarded clearance. Verify tool-to-workpiece contact and its physical effect after the tool withdraws.

## A moving obstacle returns

Update its pose on the simulation clock, including time spent waiting for the next command. Check the swept space of the payload and each moving link through withdrawal. A clear path at the start of a transfer can close before it finishes. Bound the wait or choose a route with clearance for the return stroke. Replay with the relevant control delays and inspect minimum separation. [Live planning](../../../docs/planning.md#live-motion)
