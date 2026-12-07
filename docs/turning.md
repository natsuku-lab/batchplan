# Turning and pulling

One task moves what the hand grips without lifting it, on a joint: `articulate`, whose `Stroke` turns it about a line (`Stroke::Turn`) or draws it along one (`Stroke::Pull`). It builds on `pick`'s steps ([picking up and setting down](planning.md#picking-up-and-setting-down)) and takes grips from `grasps`, or from `grasps_on` for what cameras see ([grasps](grasps.md)).

## Turning a thing about an axis

`articulate(&device, &worlds, &[Articulate], &TaskOptions)` with a `Stroke::Turn` turns something about a line in one call: a knob, a cap, a lever, a valve's wheel, a door's handle. It runs as a pick does, a candidate per grasp, with a turn between the move in and the move away: the hand follows its grasp carried about a `Screw` by the stroke's angle, the fingers closed on the object, then lets go and backs off. One call may hold turns and pulls together.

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
- **Why it stopped.** Every configuration IK finds at a grasp is followed through the turn. A candidate stopped at `TaskStep::Turn` says how far it turned (`CandidateStop::Turn { turned, why }`); `Unreachable` there means every configuration ran out of joint range: give grips turned the other way about the axis.
- **Grips from what cameras saw.** `grasps_on` with `narrow` and a `floor` at the top of what the thing stands on, then `options.order_for_turn(&gripper, &mut grasps, Some(screw))` for the greatest moment about the axis first (`Grasp::moment`). With `shell: None`, only grips whose two sides were seen, since the moment reads the far contact. Make each a `Hold` [as for a pick](grasps.md#using-them-in-a-pick) and set `enough`, which stops the call at the first plans; a GPU device takes about as long as the CPU device ([timings](benchmarks.md#turning-things-about-a-line)).

## Drawing a handle along a line

Use `Articulate::new(start, object, grasps, Stroke::Pull { direction, distance })` for a drawer. The grasps are in the contact obstacle's frame. The unit direction is in the world frame, and the signed distance is in meters. Each grip keeps its orientation as it travels that distance. For a door, use [a turn](#turning-a-thing-about-an-axis) with the hinge's point and direction.

Give `batchplan::articulate` the device, uploaded worlds, a slice of tasks and the task options. Each pull tries every IK solution at each grasp through the draw, then plans the approach, release and transit as a turn does. The hand's fingers may touch the indexed obstacle through the approach, draw and departure. A distance grid can be the contact obstacle for a pull or for a turn whose obstacle stays. A task that names a grid takes its grasps in that grid obstacle's frame, including its placement. Give the approach and transit worlds matching obstacle indices.

Run the transit and approach, close the gripper, run the draw (`TaskPlan::stroke`), open the gripper and run the departure. The fixture stays at its measured pose throughout planning, and the plan's `effect` is `None`. Measure the pulled part's new pose before updating the world. The arm is checked along its path. The moving drawer's swept volume is outside this model. A candidate stopped during the draw reports the signed meters planned, with its reason and contacts: `CandidateStop::Pull { pulled, why }`, at `TaskStep::Pull`. At an execution force stop the controller measures how far the handle actually travelled before updating the world.

Run `cargo run --release --example turns -- --fixtures` for a drawer and a hinged door grasped from two rendered depth images.
