# Grasps

A pick takes its grasps as `Hold`s, each a pose of the hand in the picked object's frame ([picking up and setting down](tasks.md#picking-up-and-setting-down)). `grasps` proposes them for a box, ball, cylinder or capsule; `grasps_on` finds them for any shape from what cameras see of it. Both take the hand as a `Gripper`. Each option and its default is in the [API](api.md) and the rustdoc.

```rust,no_run
use std::collections::HashMap;

use batchplan::glam::Vec3;
use batchplan::{
    CollisionModel, Device, Error, GripperCalibration, Hand, Hold, Obstacle, ObstacleId, Pick,
    Robot, RobotOptions, Surface, SurfaceGraspOptions, TaskOptions, World,
};

fn main() -> Result<(), Error> {
    let options = RobotOptions {
        ee_links: vec!["ee_link".into()],
        lock_joints: [("panda_finger_joint1", 0.04), ("panda_finger_joint2", 0.04)]
            .map(|(joint, open)| (joint.to_string(), open))
            .into(),
        collision_model: Some(CollisionModel::load("assets/franka/panda_collision.json")?),
        ..Default::default()
    };
    let robot = Robot::load("assets/franka/franka_panda.urdf", &options)?;
    let device = Device::cpu(&robot)?;
    let gripper = robot.gripper(Hand(0), &GripperCalibration::new(0.08, 0.0, HashMap::new()))?;

    let table = Obstacle::cuboid(Vec3::new(0.4, 0.0, -0.02), Vec3::new(0.7, 0.8, 0.02));
    let block = Obstacle::cuboid(Vec3::new(0.45, 0.0, 0.03), Vec3::new(0.02, 0.03, 0.03));
    // Points on the block; from cameras, `Surface::from_depth` per image, then `join`.
    let surface = Surface::from_shapes(std::slice::from_ref(&block))?;
    let o = SurfaceGraspOptions {
        floor: Some(0.005), // the open fingers stay over the table
        ..Default::default()
    };
    let grasps = batchplan::grasps_on(&device, &gripper, &[surface], &o)?;

    // The surface's frame is the world's: a pick wants each grasp in the block's frame.
    let to_block = block.pose.inverse();
    let holds: Vec<Hold> = grasps[0]
        .iter()
        .map(|grasp| Hold::new(to_block.mul_pose(grasp.pose), grasp.opening, &gripper))
        .collect();
    let worlds = device.upload(&[World::new(vec![table, block])])?;
    let pick = Pick {
        support: vec![ObstacleId(0)],
        ..Pick::new(robot.default_q(), ObstacleId(1), holds)
    };
    match &batchplan::pick(&device, &worlds, &[pick], &TaskOptions::default())?[0] {
        Ok(plans) => println!("{} grasps get through", plans.len()),
        Err(why) => println!("{why}"),
    }
    Ok(())
}
```

## The gripper

`robot.gripper(hand, &GripperCalibration::new(loaded_gap, closed_gap, closed))` builds a hand's `Gripper` once: how far apart the pads stand as loaded and closed, and the finger joints' values commanded closed. Set `capacity` where the hand grasps less than it opens, and `friction` where the pads' is not 0.5. Build it from the robot the device runs, after any `attach` or `relock`, since grasps are checked with the hand's spheres as they were then, and pass the same gripper to every call that takes one.

## Grasps of what cameras see

A grasp closes on two patches of surface that face apart, within the gripper's capacity, the line between them inside each patch's friction cone (27° at a friction of 0.5): Dex-Net's test of a two-finger hold, with no shape assumed.

- **The surface.** `Surface::from_depth(&device, &image, &object, robot_mask, radius)` reads one image, `object` flagging the thing's pixels (a segmentation; empty for all), and `surface.join(other)` adds a view. `Surface::from_points` takes a cloud seen from one place and `Surface::from_shapes` known shapes. Keep the readings that are not the object's: the hand is kept clear of them.
- **`floor`** at the top of what the object stands on keeps the hand's frame and open fingertips over it. What no camera saw, as the shadow under a flared rim, the hand's check cannot know.
- **A carried thing.** `surface.moved(by)` is what was seen of a thing, moved to where a hand has carried it ([onto what another hand holds](tasks.md#onto-what-another-hand-holds)); its grasps are near the original's, not equal, as the search reads cells fixed in the surface's frame.

A surface's grasps are the same alone, among others and on either device ([timings](benchmarks.md#grasps-of-a-surface)).

## Walls seen from one side

A bowl seen from above shows its rim and inner wall, not its outer wall. `shell` (on by default) closes across such a wall where rays went past it, so `width()` is the most the wall can be and the `Grasp` is `one_sided`: judge it by something other than its width.

- **How thick.** LIBERO's bowl, its flared wall 3 mm thick, seen from 40 cm above in the M4 Pro run, is grasped 5.5 to 11.5 mm wide at its rim ([timings](benchmarks.md#grasps-of-a-surface)): `shell: Some(0.015)` suits it, and 4 mm finds nothing.
- **When to turn it off.** The evidence is each point's `seen_from`, and `Surface::from_points` takes a cloud as seen from one place: a cloud fused from several views needs `shell: None`, which closes only on patches seen from both sides.

One-sided grasps come after those of two seen patches.

## Fingers that come in narrower

Open fingers beside a drawer's wall or a neighbour are in it. `narrow: true`, for jaws that slide (`gripper.sliding()`), checks each grasp at `gripper.openings()` and gives it the `opening` that keeps the fingers farthest from what is not the object's: it moves no grasp the open hand has and adds those only narrower fingers clear. Lock the fingers there for the pick with `Hold::new(pose, grasp.opening, &gripper)` ([finger openings](#finger-openings)). On the M4 Pro, checking narrower openings for the Panda beside the bowl’s wall took 8.2 ms versus 6.3 ms with the fingers open ([timings](benchmarks.md#grasps-of-a-surface)).

## Room a planner needs

Without `clearance`, a hand the points find a millimetre clear of a drawer's front is refused at its reach by a planner whose distance grids err toward collision. Set `clearance: 0.0025` for grids a few millimetres fine. A handle that stands little proud of its panel then keeps too little finger on it: lower `overlap` to the patch's radius (`SurfaceGraspOptions::CONTACT`).

## Closing on a point

`close_on` is a point in the surface's frame the fingers must close at, as a reading on one bar among several. After the ordinary grasps come those at finer angles that close on it, then shallower insertions that enclose it, which can clear a palm the deepest insertion hits. `grasp.closes_on(&gripper, at, radius)` checks that a ball fits between the pads and clears the hand: apply it to the ordinary grasps too. `batchplan-miru` builds grips on part of an object on it ([grips](../miru/docs/grips.md)).

## What comes back

Per surface, every pair of patches from `turns` directions about its line, both ways round, as a `Grasp` (`pose`, `contacts`, `opening`) in the surface's frame, ordered for trying the first few: from above first, then turning to either side. Within a turn, two seen sides come before one, and fingers that close onto their patches before meeting the object elsewhere come before those a leaning wall would turn in the hand. `near` puts the grasps nearest a point first within each tier.

## Using them in a pick

Bring each pose into the picked obstacle's frame and hold it at its opening, as the example does. Where any grip will do and the next motion depends on how the object sits in the hand, give each hold `cost: grasp.unseen_span()`, which puts two seen contacts first. For a grip near a point, keep the cost 0 and the order. Pass every grasp and set `Pick::enough` ([how many will do](tasks.md#costs-and-how-many-will-do)).

## Finger openings

- **Narrower at the grasp.** A `Hold` may lock the fingers narrower (`Hold::locked`, which `Hold::new` sets from an opening), so one pick plans by grasps at several openings. Run each plan's transit and move in on the robot relocked at its `effect.locked` (`device.with_robot(&robot.relock(..)?)`), since the device for the robot as loaded sees the open fingers. Later calls holding the object keep `Held::locked`. Fit the collision model with the fingers free, as `relock` requires.
- **Opening to let go.** A place opens the hand to as loaded, so a spot without room for that is refused at its release. `Place::open` lists openings to try, widest first (`gripper.openings()`, `gripper.locked_at`); command the one the plan took (`Placed::opening`) and run the move away relocked there. Each opening tried costs a move away. After a missed grasp, open only as far as the fingers came in.
