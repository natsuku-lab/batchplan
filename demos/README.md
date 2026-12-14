# Demos

batchplan planning live in [Rerun](https://rerun.io), and the GIFs of the README and below. This is a crate of its own, so the library never depends on a viewer.

## In Rerun

| Demo | What it shows |
|---|---|
| [`chassis`](src/bin/chassis.rs) | A four-axis SCARA uses twin vacuum cups to seat a logic board, battery, camera and speaker. Raise a divider to change the route or move the feeder to the edge of reach. |
| [`connectors`](src/bin/connectors.rs) | The same arm loads five connectors, extends a dispensing tip, traces a 14 mm stroke on each and unloads the nest. Compare finger thickness and guide spacing at release. |
| `handover` | Two reBot B601 arms hand blocks to each other in 16 scenes at once, those of [`datagen/examples/handover/`](../datagen/examples/handover/). One `datagen::handover` call (`batchplan-data`) plans every episode. |
| `pick` | Pick-and-place on the Franka Panda in 16 scenes, each with a wall, posts, an arch or a cluster of boxes between the box and its place; in 14 of them it blocks the straight carry. |
| `tasks` | Whole tasks: in 16 scenes the Panda picks a box out of clutter (`batchplan::pick`, by any grasp `batchplan::grasps` proposes) and sets it down at a free spot (`batchplan::place`). Two calls plan every scene; a lid over one box and a crate over one spot show what a failed task reports. |
| `perception` | Three simulated depth cameras, the robot masked out of their images, fused into a distance grid that the robot then plans around. |
| `replan` | Robots replanning mid-motion from their current velocity and acceleration when boxes appear in their path, or first stopping on their path. |

Run them from this directory. Each opens the viewer, which needs the `rerun` command at the Rust crate's version (0.38.1):

```bash
uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python rerun-sdk==0.38.1
PATH="$PWD/.venv/bin:$PATH" cargo run --release --bin chassis
PATH="$PWD/.venv/bin:$PATH" cargo run --release --bin connectors -- 3   # first three layouts
../scripts/fetch_rebot.sh ../data/rebot                   # the reBot arms (CERN-OHL-W-2.0)
../scripts/fetch_panda_meshes.sh ../data/franka_visual    # the Panda's visual meshes (Apache-2.0); without them, its collision meshes
PATH="$PWD/.venv/bin:$PATH" cargo run --release --bin handover    # [scenes] [--gpu | --cpu]
PATH="$PWD/.venv/bin:$PATH" cargo run --release --bin pick
PATH="$PWD/.venv/bin:$PATH" cargo run --release --bin tasks
PATH="$PWD/.venv/bin:$PATH" cargo run --release --bin perception
PATH="$PWD/.venv/bin:$PATH" cargo run --release --bin replan
cargo run --release --bin handover -- 16 --save handover.rrd      # a recording instead; open it with `rerun handover.rrd`
```

## GIFs

### Electronics assembly

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="gifs/assembly.webp" />
  <img width="896" height="548" alt="A SCARA seats a logic board, then slimmer fingers clear the connector guides and a dispensing tip traces five strokes" src="gifs/assembly.gif" />
</picture>

The [two examples](src/assembly/) share a lightweight assembly planner for a four-axis
SCARA. They build the arm, grippers, fixtures and parts without mesh downloads.
Run either without a count to compare six layouts in Rerun.
**Workcells** shows the arm, **Tooling** isolates the tool and fixtures, and **Results**
reports the cycle time or the first failed operation. A blocked layout stays at a diagnostic pose.

The board passes over a 100 mm divider and around a 175 mm one. At 220 mm both the battery
placement and the camera pickup are reachable, but the transit between them is blocked.
The shoulder has to turn through an angle where the upper link hits the divider. The example
uses `Device::contacts` to find that angle and highlight the interfering bodies.

In the connector nest, 7 mm fingers span 36 mm when open. They can seat the first connector
but hit the 32 mm guides on withdrawal. Try 3 mm fingers or a 40 mm opening. Move the feeder
from +89 to +90 mm and the fifth pickup falls out of reach.

Each transfer batches the layouts sharing a tool through `batchplan::pick` and `batchplan::place`.
The next transfer uses the parts' actual release poses. `batchplan::follow` traces each stroke.
The Blender [animation](gifs/assembly.gif) uses Benchmaxx meshes and poses from the first
layout of each recording. Dashes show the planned path. A dot follows the tool centre,
each finger in the close-up or the dispensing tip. The blocked release shows the diagnostic
pose from connector layout 2. A [still](gifs/assembly.webp) shows the board placement.
The plans assume known poses and rigid grasps. The amber fill shows stroke progress.
There is no model of epoxy flow, suction or contact forces.

### Tack-welding a bicycle frame

<img width="1135" height="654" alt="Five pedestal-mounted reBot arms welding the head tube, seat cluster, bottom bracket and rear dropouts of an inclined bicycle frame" src="gifs/many_arm_weld.gif" />

The GIF shows a certified tack sequence from the [many-arm welding example](../examples/many_arm_weld.rs). Each arm moves to its next tack as its own dwell ends. The example can also refine the visit order. The motion was simulated in MuJoCo and rendered in Blender.

Bicycle frame: [NVIDIA SimReady `vehicle_bicycle_green_a01`](https://huggingface.co/datasets/nvidia/simready-assets/tree/dd1221ce6cb796f5a62dc6534bf9e902c995bfb2/vehicle_bicycle_green_a01), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), isolated from the bicycle and refinished. Arms: [Seeed Studio reBot B601-DM](https://github.com/Seeed-Projects/reBot-DevArm), [CERN-OHL-W-2.0](https://github.com/Seeed-Projects/reBot-DevArm/blob/9ac616955640702ed7836a636a17c22242dc7c38/LICENSE).

### Handovers

<img width="1135" height="654" alt="Two reBot arms at each of many tables handing a block over, around posts, screens and low walls" src="gifs/handover.gif" />

Two reBot B601 arms at each of 20 tables hand a block over, from the episodes of [`datagen/examples/handover/`](../datagen/examples/handover/): the giver picks it up (`batchplan::pick`), both arms move to meet at once, and the taker sets it down (`batchplan::place`) while the giver goes home (`Place::idle`).

### Picking up and setting down

<img width="1135" height="654" alt="A Panda at each of many tables carrying a box over or around a wall, posts, an arch or a cluster of boxes" src="gifs/pick_place.gif" />

A Panda at each of 20 tables picks a box up and sets it down on the other side of a wall, a row of posts, an arch or a cluster of boxes, so the carry has to go over or around it: the scenes of the `pick` demo, planned with `datagen::pick_and_place`. In front, the box goes over a 37 cm wall.

### Moving the hand in straight lines

<img width="1135" height="654" alt="A UR5e at each of many tables drawing a triangle, square, hexagon or star with a pen" src="gifs/tool_paths.gif" />

A UR5e at each of 20 tables draws a shape with a pen, in straight lines through its corners (`batchplan::follow`), every arm in one call: `cargo run --release --bin drawing -- <out_dir>` plans them and writes the motions. The pen may touch the table (`Obstacle::touch`; without it every pen stops just above it), and goes no faster than 15 cm/s (`Timing::hand_speeds`).

