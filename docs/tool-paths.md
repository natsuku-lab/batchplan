# Tool paths

## Moving the hand along a path

Use `follow` for a tool that must pass through ordered waypoints, such as a pen on a surface.
`ToolPath::new(start, hand, waypoints)` begins at the hand pose of the start configuration and
interpolates straight segments with shortest-arc rotations. A blocked segment ends the motion.
Use [planning](planning.md) if the tool may detour.

```rust,no_run
use batchplan::glam::Vec3;
use batchplan::{
    Device, Error, Hand, HandSpeed, Pose, Robot, RobotOptions, Timing, ToolPath, ToolPathOptions,
    Trajectory, World,
};

fn main() -> Result<(), Error> {
    let robot = Robot::load("assets/franka/franka_panda.urdf", &RobotOptions::default())?;
    let device = Device::cpu(&robot)?;
    let worlds = device.upload(&[World::default()])?;
    let start = robot.default_q().to_vec();
    let hand = robot.ee_pose(&start, Hand(0));
    // Lower the hand 10 cm straight down, keeping its rotation.
    let down = Pose::new(hand.position - Vec3::new(0.0, 0.0, 0.1), hand.rotation);
    let path = ToolPath::new(start, Hand(0), vec![down]);
    let result = batchplan::follow(&device, &worlds, &[path], &ToolPathOptions::default())?;
    let followed = &result[0];
    if let Some(why) = &followed.stopped {
        println!("{:.0}% of the way: {why}", 100.0 * followed.fraction);
    }
    if !followed.path.is_empty() {
        // At 5 cm/s, turning as fast as the joints allow.
        let speed = HandSpeed {
            hand: Hand(0),
            linear: Some(0.05),
            angular: None,
            near: None,
            tool_offset: None,
        };
        let capped = Timing {
            hand_speeds: vec![speed],
            ..Timing::default()
        };
        let descent = Trajectory::time(&robot, &followed.path, &capped)?;
        println!("lowered in {:.2} s", descent.duration());
    }
    Ok(())
}
```

`Followed::fraction` measures progress by interpolation steps. Check `stopped` before treating a
partial descent as a completed grasp. A clear request with no displacement can be fully covered
with an empty path. A collision stop names the contacts. For an unreachable step, inspect its
waypoint index and each hand's residual at the attempted pose.

- For a brush tip, set `tool_offset` to the tip's pose in the hand and give waypoints for the tip.
  Use that offset for its speed cap as well.
- For contact work, `PoseTolerance::axis_aligned` can allow rotation about the tool's z axis.
  Use `position_only` where the orientation is free. Allow intended contact on the obstacle
  itself. [Allowed contacts](perception.md#allowed-contacts)
- For independent hands moving together, give `also` a `HandPath` per additional hand with
  corresponding waypoints. For hands carrying one rigid object together, pass their shared
  [hold](robots.md#holding-objects).

## Joining motions

To carry speed through a transition, call `join(device, worlds, sequences)`. Give each
`Sequence` consecutive rest-to-rest paths whose endpoints meet, one blend radius in meters per
junction, and the constraints and holds that apply throughout. A radius of zero keeps the stop.

A blend can leave either path only within the radius measured at every hand. It must clear the
world and finish sooner than stopping. `Joined::paths` contains one path per uninterrupted stretch.
[Time each stretch](planning.md#executable-trajectories) before execution. Keep a stop where the
gripper or what it holds changes.
