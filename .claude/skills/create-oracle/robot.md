# Robot setup

Use the project’s existing state and control interfaces. For a new MuJoCo model, compile the MJCF in the simulator and load the same robot in batchplan. From the checkout, [validate the MJCF](../../../scripts/validate_mjcf.py) against MuJoCo and [qualify the collision model](../../../docs/robots.md#qualifying-a-robot).

| If the two disagree | Check |
| --- | --- |
| Tool pose | Map joint positions by name, including locked and coupled joints. Express goals and obstacles in the robot’s planning frame. Compare the configured end-effector transform with the corresponding simulator site, including any tool offset. |
| Grasp width or direction | Measure the gap between the inner pad surfaces at the open and closed commands. Distinguish actuator units from joint positions. Make the hand’s IK frame the pinch centre between the pads, Z along the fingers and Y along closure, adding one with `RobotOptions.frames` where the description has none: a grasp is then at the frame, with no offset to the pads per call. [Hands](../../../docs/robots.md#several-arms-several-hands) |
| Collision or clearance | Compare real contacts with fitted spheres at home and near the task’s narrowest clearance. Check fingertip overhang and excluded link pairs. Repair missing meshes or quantify the error of any substitute geometry. [Collision sphere guide](../../../docs/robots.md#collision-spheres) |
| Commanded and observed motion | Execute a short trajectory under the actual controller. Compare desired and measured joints over time, including the final hold. If it lags or sags, check actuator mapping, velocity commands and gravity compensation against the controller being modeled. |

Refresh moving and articulated obstacles from the simulator before planning. In MuJoCo, `World.sync_from_mujoco` reads their current collision geometry. Give a carried body [one owner](tasks.md#one-owner-per-collider), attached by its measured grasp. Before manipulating anything, verify a reach in the mirrored scene and inspect contacts during execution.

If you need a runner, the [worked example](../../../docs/oracle.md) shows how its description, position servos, gripper and scene fit together. Its Python helpers live in the source checkout.
