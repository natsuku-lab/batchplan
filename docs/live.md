# Live motion

## Following a trajectory

Start with `Follower::try_new(robot, world, trajectory, now, options)`. Call
`follower.tick(device, worlds, now, Some(&measured))` with the current uploaded worlds and
time in seconds on the caller's clock. Pass `None` for open-loop operation. Use a clock relative
to the start of the session so its `f32` seconds retain control-period precision. Pass measured
feedback when an arm can lag or be pushed. Set `tolerance` above normal tracking error.

Keep the default `Keeps::Path` for a tool path, a blended sequence or a grasp approach. The
follower brakes on the path when the scene blocks it. `Keeps::Goal` permits a new route to the
endpoint of a free-space plan at full joint speed scale, without the original hand-speed caps.
Pass the hand constraints and held objects in `FollowerOptions`. [Timing a path](planning.md#executable-trajectories)

| Tick status | Controller action |
|---|---|
| `Following`, `Arrived` | Command the returned state. At arrival the robot is at rest. |
| `Replanned { at, trajectory }` | Keep the old trajectory until the replacement takes over at `at`. Set `lead` to allow for transmission to a remote controller. |
| `Reanchored` | Switch immediately to the trajectory from the measured state. |
| `Stopping`, `Blocked` | Discard any pending replan. Follow the stop, or hold where blocked. A separate controller must stop locally. |
| `Collides { at, contacts }` | The follower cannot brake clear within the limits. Invoke the controller's independent stop and inspect the contacts. |

Resolve stopping contacts against the worlds from the tick where the stop began. A replan
starts from the state predicted at `now + budget + lead`. A later replan supersedes an earlier one.
An off-path measurement cancels the pending takeover even if reanchoring returns an error.
Before takeover, `Following` can mean the detour is still pending or has been dropped.
Stream `tick.state` to a remote controller that needs to follow that decision. The [control-loop example](../examples/control_loop.rs)
shows a separate planning worker feeding a fixed-rate joint controller.

## Servoing to a moving target

Call `servo(device, worlds, world, state, hand, target, dt)` once per control period. Command
the returned state for the next `dt` seconds. Pass the real period in seconds. A 2 ms controller
passing 10 ms would execute each step five times as fast as intended.

The hand slows near obstacles using the clearance along its braking path. On `Slowing` or
`Halted`, inspect the step's contacts. A nonpositive braking clearance means that even braking
now cannot keep the robot clear. `Stalled` means that the joints available for this step make
little progress toward the target. The arm can still be moving. Check joint ranges and target
reach before continuing. See the [servo example](../examples/servo_step.rs) for a step toward a wall.
