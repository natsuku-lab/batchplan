# Turning and pulling

Use `articulate` to turn a knob, unscrew a cap, swing a lever or draw a drawer.
One batch can mix turns and pulls. Supply [grasps](grasps.md) in the contact obstacle's frame.

## Turning a thing about an axis

For a hinge, give the turn its world-space axis and the ID of the mount the moving part may touch.

```rust,no_run
use std::collections::HashMap;

use batchplan::glam::Vec3;
use batchplan::{
    Articulate, CollisionModel, Device, Error, GripperCalibration, Hand, Obstacle, ObstacleId,
    Pose, Robot, RobotOptions, Screw, ShapeGraspOptions, Stroke, TaskOptions, World,
};

fn main() -> Result<(), Error> {
    let fingers = [
        ("panda_finger_joint1".to_string(), 0.04),
        ("panda_finger_joint2".to_string(), 0.04),
    ];
    let options = RobotOptions {
        ee_links: vec!["ee_link".into()],
        lock_joints: fingers.into_iter().collect(),
        collision_model: Some(CollisionModel::load("assets/franka/panda_collision.json")?),
        ..Default::default()
    };
    let robot = Robot::load("assets/franka/franka_panda.urdf", &options)?;
    let device = Device::cpu(&robot)?;
    // A lever on a post, its hinge upright through the post, swung 60 degrees.
    let table = Obstacle::cuboid(Vec3::new(0.4, 0.0, -0.02), Vec3::new(0.7, 0.8, 0.02));
    let hinge = Vec3::new(0.45, -0.2, 0.15);
    let post = Obstacle::cylinder(Vec3::new(hinge.x, hinge.y, 0.07), 0.015, 0.07);
    let arm = Obstacle::cuboid(
        hinge + Vec3::new(0.06, 0.0, 0.0075),
        Vec3::new(0.075, 0.01, 0.0075),
    );
    let hand = robot.gripper(Hand(0), &GripperCalibration::new(0.08, 0.0, HashMap::new()))?;
    let o = ShapeGraspOptions::default();
    let grasps = batchplan::grasps(&arm.placed(Pose::IDENTITY), &hand, &o)?;
    // The arm rests on the post as it swings: what it may touch.
    let swing = Stroke::Turn {
        screw: Some(Screw::about(hinge, Vec3::Z)),
        angle: 60f32.to_radians(),
        support: vec![ObstacleId(1)],
        stays: false,
    };
    let turn = Articulate::new(robot.default_q(), ObstacleId(2), grasps, swing);
    let worlds = device.upload(&[World::new(vec![table, post, arm])])?;
    match &batchplan::articulate(&device, &worlds, &[turn], &TaskOptions::default())?[0] {
        // Run the transit and the approach, close the gripper, run the turn, open it and run the
        // departure; the lever then stands where the plan's effect has it.
        Ok(plans) => {
            let lever = plans[0].effect.as_ref().expect("a turn places its object");
            println!("{:.1} s, the lever at {:?}", plans[0].duration(), lever.pose);
        }
        Err(why) => println!("no turn: {why}"),
    }
    Ok(())
}
```

- **The line.** `Screw { point, direction, pitch }` is a line in the world's frame and how far the object moves along it per radian: 0 for a knob, a wheel or a lever; 0.005 / 2π for a cap on a thread of 5 mm a turn. Without a screw the hand turns about its own z axis at the grasp, as a knob gripped on its axis turns.
- **The stroke.** The hand's frame is carried about the screw through `Screw::path`'s waypoints, followed within the tool path's precision: half for how far the straight moves between waypoints sag off the arc, half for how far the hand strays from them.
- **What may touch.** The hand holds the object through the turn, so its sweep is checked against the world and the arm, touching only the turn’s `support`: name everything it touches as it stands, or the turn stops before it starts (a cap sits on its bottle all the way round). Where one obstacle holds the part and its housing, as a knob a camera could not tell from its panel, set its `stays` flag: only the fingers may touch it, and nothing checks the sweep.
- **Running it.** Transit, approach, close, the turn (`TaskPlan::stroke`), open, departure; then replace the world obstacle with the one in `plan.effect`.
- **Why it stopped.** Every configuration IK finds at a grasp is followed through the turn. A candidate stopped at `TaskStep::Turn` says how far it turned (`CandidateStop::Turn { turned, why }`). If a wrist runs out of joint range, try grasps turned the other way about the axis.
- **Grips from what cameras saw.** `grasps_on` with `narrow` and a `floor` at the top of what the thing stands on, then `options.order_for_turn(&gripper, &mut grasps, Some(screw))` for the greatest moment about the axis first (`Grasp::moment`). With `shell: None`, only grips whose two sides were seen, since the moment reads the far contact. Make each a `Hold` [as for a pick](grasps.md#using-them-in-a-pick) and set `enough`, which stops the call at the first plans; a GPU device takes about as long as the CPU device ([timings](benchmarks.md#turning-things-about-a-line)).

## Drawing a handle along a line

Use `Articulate::new(start, object, grasps, Stroke::Pull { direction, distance })`.
The unit direction is in the world frame and the signed distance in meters. The hand keeps its
orientation during the draw. A hinged door takes a [turn](#turning-a-thing-about-an-axis).

The fixture stays at its measured pose throughout planning. Its handle may be a distance grid.
The arm is checked along the draw and its fingers may touch the handle. Check the moving
fixture’s swept volume separately. Run the approach, close the fingers, execute the stroke,
open and withdraw, with the transit first if requested. A pull’s effect is `None`. Measure
the resulting pose before updating the world, particularly if the controller stopped on force.
`CandidateStop::Pull { pulled, why }` gives the signed distance the planner reached before failure.

Run `cargo run --release --example turns -- --fixtures` for a drawer and a hinged door grasped
from rendered depth images.
