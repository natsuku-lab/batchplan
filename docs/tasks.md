# Manipulation tasks

## Picking up and setting down

Give `pick` candidate grasps in the object's frame. Give `place` candidate release poses for the
object in the world. Each call returns one outcome per task. Run the selected plan's transit if
present, then its approach. Close the fingers for a pick or open them for a place before running
the departure. The task has already timed these motions.

```rust,no_run
use std::collections::HashMap;

use batchplan::glam::{Quat, Vec3};
use batchplan::{
    CollisionModel, Device, Error, GripperCalibration, Hand, Obstacle, Pick, Place, Pose, Robot,
    RobotOptions, ShapeGraspOptions, TaskOptions, World,
};

fn main() -> Result<(), Error> {
    // IK targets the grasp point between the open fingers, as `grasps` expects.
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
    let mut world = World::default();
    let table = Obstacle::cuboid(Vec3::new(0.4, 0.0, -0.02), Vec3::new(0.7, 0.8, 0.02));
    let table = world.add(table.named("table"));
    let block = Obstacle::cuboid(Vec3::new(0.45, 0.2, 0.03), Vec3::new(0.02, 0.03, 0.03));
    let block = world.add(block.named("block"));
    let o = TaskOptions::default();
    // By any grasp that fits the fingers, lifting the block off the table. The pads stand 8 cm
    // apart as loaded, and touch closed.
    let hand = robot.gripper(Hand(0), &GripperCalibration::new(0.08, 0.0, HashMap::new()))?;
    let shape = world[block].placed(Pose::IDENTITY);
    let grasps = batchplan::grasps(&shape, &hand, &ShapeGraspOptions::default())?;
    let pick = Pick {
        support: vec![table],
        ..Pick::new(robot.default_q(), block, grasps)
    };
    let worlds = device.upload(std::slice::from_ref(&world))?;
    let picked = match batchplan::pick(&device, &worlds, &[pick], &o)?.remove(0) {
        Ok(mut plans) => plans.remove(0),
        Err(why) => {
            println!("no pick: {why}");
            return Ok(());
        }
    };
    // Run the transit and the approach, close the gripper, run the departure. Then set the block
    // down 40 cm to the right, at any of its turns there, on the table it has left (which keeps
    // its id).
    world.remove(block)?;
    let worlds = device.upload(&[world])?;
    let to = Pose::new(Vec3::new(0.45, -0.2, 0.03), Quat::from_rotation_z(0.5));
    let held = picked.effect.clone();
    let place = Place {
        support: vec![table],
        ..Place::new(picked.end(), held, batchplan::place_poses(&shape, to, 8))
    };
    match &batchplan::place(&device, &worlds, &[place], &o)?[0] {
        Ok(plans) => println!("{:.1} s up, {:.1} s down", picked.duration(), plans[0].duration()),
        Err(why) => println!("no place: {why}"),
    }
    Ok(())
}
```

The pick's `effect` is the `Held` to pass to the next motion. Remove the picked obstacle from
the world once it moves with the hand. A place returns a `Placed` in `effect`. Put its `object`
and `carried` shapes back in the scene after release. For a drop, the departing arm must clear
the fall. [Releases and measured supports](placing.md)

Generate candidates from [gripper geometry or camera observations](grasps.md). For a handle on
a joint, use [articulate](turning.md) and execute its stroke between approach and departure.

### Costs and how many will do

The input order controls which candidates are tried first. `enough` limits how many successes
to keep, so put preferred candidates first. Successful plans are sorted by cost, then duration.
To choose a grasp for its *next* move, try a place for each successful pick from its `end()`
with its own `effect`. Compare complete pairs.

### Worlds, bodies and other arms

Keep obstacle IDs consistent across step worlds. `transit_world` lets a transit forbid a touch
the approach needs. A place's `depart_world` lets the scene change at release.
Name the surface the object may touch in `support`. If the fingers must close on several
obstacles that move together, name the others in `Pick::parts`. If they may touch just one
part of a larger body, use `Pick::body` for the geometry to carry.

A free hand's task can take other hands' objects in `holding`. A place takes its own object in
`held`. Use the device for the robot before attachment. [Holding objects](robots.md#holding-objects)

### A program of tasks

Set `transit: false` on a pick or place to solve only its contact moves. Check and plan the
route from your actual start to `plan.begin()` yourself. Use `plan.end()` as the next start.
Check where each candidate stopped with `CandidateStop::step()` and `contacts()`. Resolve
obstacle IDs in the world for that step. A transit stop carries its `PlanFailure`.

### Two hands

Pair the first hand's grasps with the second hand's grasps in `Pick::also`, entry by entry.
Each pair must leave room for both hands to close. Run the approach until both are in position,
then close both and lift. The pick's effect records both grips. Pass it intact to `place`.

### Onto what another hand holds

Set `Place::onto` to the other hand's hold and express releases in the world frame where the
support stands at the start. Keep that support in the other hand through departure. Afterwards
use `effect.onto`, which includes the new rider, and leave the rider out of the world. Adding
it as a world obstacle as well would make the carried object collide with itself.

### Handing over

Use `Handover::new(robot, start, held, to)` for a transfer between hands on one robot. Each
meeting is an object pose in the world. If the taker cannot reach underneath, add side-on
meetings with `MeetingOptions::tilts`. Leave space for the taker's fingers when choosing the
giver's grasp. At the end of the approach close the taker before opening the giver. Run the
giver's departure and carry `plan.effect.held` on the taker. The chosen meeting is
`plan.effect.meeting`.
