# Placing

A place takes where it may let go of what the hand holds as `Release`s ([picking up and setting down](tasks.md#picking-up-and-setting-down)). `place_poses` gives a shape's symmetric turns at one spot; `rests_on` finds where it rests on a support cameras see, and `falls_into` where to let it go to fall into a container they see. Each option and its default is in the [API](api.md) and the rustdoc.

```rust,no_run
use batchplan::glam::Vec3;
use batchplan::{
    Device, Error, Obstacle, Release, RestOptions, RestProblem, Robot, RobotOptions, Surface,
};

fn main() -> Result<(), Error> {
    let robot = Robot::load("assets/franka/franka_panda.urdf", &RobotOptions::default())?;
    let device = Device::cpu(&robot)?;
    let o = RestOptions::default();
    // A shelf known as a shape; from cameras, `Surface::from_depth` with the shelf flagged.
    let shelf = Obstacle::cuboid(Vec3::new(0.5, 0.0, 0.3), Vec3::new(0.15, 0.25, 0.01));
    let surface = Surface::from_shapes(&[shelf])?;
    // A can 6 cm across and 10 cm tall, upright, as near the shelf's middle as it rests.
    let can = Obstacle::cylinder(Vec3::ZERO, 0.03, 0.05);
    let problem = RestProblem {
        near: Some(Vec3::new(0.5, 0.0, 0.31)),
        ..RestProblem::new(can, 0)
    };
    let (problems, surfaces) = ([problem], [surface]);
    let rests = batchplan::rests_on(&device, &problems, &surfaces, &o)?;
    if rests[0].is_empty() {
        let why = batchplan::rest_failures(&device, &problems, &surfaces, &rests, &o)?;
        if let Some(why) = &why[0] {
            println!("no rest: {why}");
        }
    }
    // Every rest is a release for `place`, which checks the hand and its way there.
    let releases: Vec<Release> = rests[0].iter().map(Release::from).collect();
    println!("{} releases, nearest the middle first", releases.len());
    Ok(())
}
```

## Releases

A `Release` is the object's `pose` where the hand lets go, how far it `drop`s from there, and a `cost`, as a hold's ([costs](tasks.md#costs-and-how-many-will-do)). A plain `Pose` is a release with no drop at cost 0; `Release::from(&rest)` and `Release::from(&fall)` take a rest's or a fall's.

- **Letting go above a rest.** Give the height above it as `drop`. The move away is checked against the object on its way down (`Placed::falling`): check the `Follower` that runs it against those too, the releasing fingers free to touch them. `Placed::object` is where it should land; verify where it settled.
- **How far the hand opens.** As loaded; `Place::open` names narrower openings for a spot without room ([finger openings](grasps.md#finger-openings)).

## Rests on what cameras see

`rests_on(&device, &[RestProblem], &[Surface], &RestOptions)` finds where a held object can be let go on a measured support and stay: a plate, a cabinet's top, a rack. Each problem gives the object in its own frame (a box, ball, cylinder or capsule), its `rotation` as it is set down, and its surface; a support known as shapes becomes one with `Surface::from_shapes(&shapes)`.

Over spots `spacing` apart, at `turns` turns about the vertical, the object comes straight down and rests where what it touches holds it with its weight tipped 5° any way. It is not tipped or slid into place, so on a slope give the rotation that lies flat on it; a can on its side rolls into a groove or against a lip. What to give:

- **The support's points, flagged** as the surface's `object` (an empty flag array selects all points, an all-false array selects none). Every other point is kept 1 cm away, with what lies under it solid: a shelf under another has rests only where the upper one is flagged too.
- **The object's true shape.** A round bottle given as a box rests on a ridge the bottle would roll off. A held object rests as `Held::object` alone, without its `parts` or what it `carries`: for one of several shapes, find rests for the shape that stands lowest, or a place stops where a part sinks into the support.
- **Where you would have it** (`RestProblem::near`), as a plate's middle: rests come nearest it first, costing their distance, and spots a cell apart are tried around it, which finds a rest narrower than the spacing (a bowl on a dished plate's ring). Leave it out for a whole table.
- A support seen from above can hold even where its normals face away. Overhanging faces can therefore yield false rests.

Pass every rest to `Place::releases`: two turns that set the shape down alike (a box's half turn) are two poses for the hand. Rests do not depend on the batch or the device ([timings](benchmarks.md#rests-on-a-surface)).

## Why no rest

`rest_failures(&device, &problems, &surfaces, &rests, &o)`, given the options the rests were found with, says for each problem without a rest how near the search came, as a `RestFailure` that prints its reason. It searches those problems again, and runs only when asked.

| `RestFailure` | What to try |
|---|---|
| `Blocked` | Set it down elsewhere, or flag the point in the way if the object may lie on it. |
| `Tips` | Choose a steadier support. Against a lip or rim a rest may lie in a strip narrower than the spacing: give `RestProblem::near` there. |
| `Unheld` | On a slope, give the rotation that lies flat on it, or flag the stop at its foot. |
| `Unsupported` | Nothing flagged lies under it: flag the support's points. |

On `Unheld` or `Tips`, a `blocked` point that is not the support's is part of what the object would lie against, left unflagged.

## Letting go into a container

A can into a basket, a bowl into an open drawer: the object falls and lands somewhere inside, and what matters is that it cannot leave. `falls_into` takes `rests_on`'s problems, surfaces and options and gives each `Fall`: a `pose` to let go at, 1 cm over the rim and clear of all around, the `drop` to where it lands and how deep under the rim (`sunk`). `Release::from(&fall)` takes the pose and the drop.

- **Into or onto.** A basket has rests on its rim and falls inside it: call the one the task asks for. A tray, a plate or a table gives no fall.
- **A floor it can see.** A floor, or a wall sloping in under the object, seen at least as deep as the object's middle is over its bottom; a floor no camera saw is no floor.
- **As deep as it goes.** Falls come nearest `near` first; to prefer the deepest, price each by `sunk` (`Release { cost: -fall.sunk, ..Release::from(&fall) }`).
- **Small objects.** An object narrower than about 1.6 cm at the defaults, as a standing pencil, has no falls, since gaps are judged as wide as the spots' spacing allows: space the spots nearer.
- **A container in pieces.** A hollow counts only where its rim lies within the bounds of the support's points, so where a segmentation splits a cabinet from its pulled-out drawer, give every reading about the container with an empty flag array, with the container as `near`.

## The place nearest a spot

Where several picks would each leave the object in the hand and it should go as near one spot as it can, give one `place` call a `Place` per pick (its plan's `end()` and `effect`), each with the releases nearest the spot first, costing their distance, and `enough: Some(1)`, as `rests_on` and `falls_into` give them for a problem with `near`. The least `TaskPlan::cost` among the tasks' first plans is the hold that sets the object down nearest the spot.
