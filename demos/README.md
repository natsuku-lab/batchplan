# Demos

batchplan planning live in [Rerun](https://rerun.io), and the GIFs of the README and below. This is a crate of its own, so the library never depends on a viewer.

## In Rerun

| Demo | What it shows |
|---|---|
| `handover` | Two reBot B601 arms hand blocks to each other in 16 scenes at once, those of [`datagen/examples/handover/`](../datagen/examples/handover/). One `datagen::handover` call (`batchplan-data`) plans every episode. |
| `pick` | Pick-and-place on the Franka Panda in 16 scenes, each with a wall, posts, an arch or a cluster of boxes between the box and its place; in 14 of them it blocks the straight carry. |
| `tasks` | Whole tasks: in 16 scenes the Panda picks a box out of clutter (`batchplan::pick`, by any grasp `batchplan::grasps` proposes) and sets it down at a free spot (`batchplan::place`). Two calls plan every scene; a lid over one box and a crate over one spot show what a failed task reports. |
| `perception` | Three simulated depth cameras, the robot masked out of their images, fused into a distance grid that the robot then plans around. |
| `replan` | Robots replanning mid-motion from their current velocity and acceleration when boxes appear in their path, or first stopping on their path. |
| [`warehouse`](src/bin/warehouse.rs) | Taku brakes for a crossing cart and plans a new route with both hands on a tote. |
| [`last_tray`](src/bin/last_tray.rs) | Taku tries the final push into each shelf before planning how to carry six rolls to the rack. |
| [`chassis`](src/bin/chassis.rs) and [`connectors`](src/bin/connectors.rs) | A SCARA seats four modules and handles five connectors. Vary the divider height, jaw thickness and guide spacing to find what blocks the arm. |

Run them from this directory. Each opens the viewer, which needs the `rerun` command at the Rust crate's version (0.38.1):

```bash
uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python rerun-sdk==0.38.1
../scripts/fetch_rebot.sh ../data/rebot                   # the reBot arms (CERN-OHL-W-2.0)
../scripts/fetch_panda_meshes.sh ../data/franka_visual    # the Panda's visual meshes (Apache-2.0); without them, its collision meshes
PATH="$PWD/.venv/bin:$PATH" cargo run --release --bin handover    # [scenes] [--gpu | --cpu]
PATH="$PWD/.venv/bin:$PATH" cargo run --release --bin pick
PATH="$PWD/.venv/bin:$PATH" cargo run --release --bin tasks
PATH="$PWD/.venv/bin:$PATH" cargo run --release --bin perception
PATH="$PWD/.venv/bin:$PATH" cargo run --release --bin replan
PATH="$PWD/.venv/bin:$PATH" cargo run --release --bin chassis
PATH="$PWD/.venv/bin:$PATH" cargo run --release --bin connectors
python3 ../scripts/fetch_taku.py                           # both Taku demos, once
PATH="$PWD/.venv/bin:$PATH" cargo run --release --bin warehouse
PATH="$PWD/.venv/bin:$PATH" cargo run --release --bin last_tray
cargo run --release --bin handover -- 16 --save handover.rrd      # a recording instead; open it with `rerun handover.rrd`
```

## GIFs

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

### Taku deliveries

Run either demo from `demos/` after fetching [Taku](../scripts/fetch_taku.py). Each opens on the
scene in its GIF. To compare all the layouts side by side, pass the scene count. With
`--save` you can record them without installing a viewer.

```bash
cargo run --release --bin warehouse -- 2 --save warehouse.rrd
cargo run --release --bin last_tray -- 3 --save last_tray.rrd
```

Both [Rust demos](src/taku/) solve the pickup with both hands on the handles, lift, plan the
carry and lower the load onto its support. They run on the CPU by default. Pass `--gpu` to
request a GPU, with CPU fallback. The base moves in the plane, the waist and arms move
together, and the load and its contents count toward collision clearance. The torque check
covers the robot itself. The planner does not model how the hands share the load's weight.

The GIFs show the corresponding MuJoCo runs rendered in Blender. Green dashes trace the
planned motion of the load and the dot marks progress. The Rust examples plan afresh and
draw the robot, collision geometry and active path in Rerun. The films also show the approach,
grasp, physical contacts and release, so the motions and timings can differ.

#### Warehouse

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="gifs/warehouse.webp" />
  <img width="720" alt="Taku lifts three cartons, stops for a cart and takes a wider green route to the receiving stand" src="gifs/warehouse.gif" />
</picture>

[Warehouse](src/taku/warehouse.rs) tries 25 base stances with `solve_ik`, plans the reachable
ones in a batch and times the paths together. It picks the quickest carry that leaves 20%
of the lower waist joint's torque in reserve. The solid green floor line in the film tracks
the base. When the cart crosses that route, `Follower` brakes on the path. A second search
starts from the stopped pose. The second scene keeps the cart parked for comparison.

#### The Last Tray

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="gifs/last_tray.webp" />
  <img width="720" alt="Taku carries six rolls around a cart and slides the pan into the rack below a second tray" src="gifs/last_tray.gif" />
</picture>

[The Last Tray](src/taku/bakery.rs) tests three reaches at each of two heights with
`follow`. Each push advances the base 48 cm with the arms fixed. A second pan blocks the
middle shelf, so only the low insertions survive. Compare the next two scenes with the
middle shelf free, first with the cart in the aisle and then with it parked.

[Taku and scene credits](taku-assets.md)

### Electronics assembly

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="gifs/assembly.webp" />
  <img width="720" alt="A SCARA seats a circuit board, fits a connector between guides and follows green paths to dispense five beads" src="gifs/assembly.gif" />
</picture>

The [assembly demo](src/assembly/) builds the arm, tools and fixtures in Rust without
a model download. Both programs compare six layouts by default. **Workcells** shows
each station, **Tooling** zooms in on the gripper and **Results** lists the cycle time
or the first blocked operation. A blocked layout holds the pose that explains the failure.

- [`chassis`](src/bin/chassis.rs) batches the picks and placements of a board, battery,
  camera pair and speaker. The board goes over a 100 mm divider and around a 175 mm one.
  At 220 mm the upper arm hits the divider on the way to the camera feeder.
- [`connectors`](src/bin/connectors.rs) seats five headers, traces a 14 mm stroke on each
  with `follow` and unloads them. The 7 mm fingers fit while gripping a header. Once open
  they span 36 mm and catch on the 32 mm guides. Compare the 3 mm fingers and 40 mm opening.

The Blender preview uses poses from the first layout of each recording and the blocked
release from the second connector layout. The green dashes show the plan, and the dot
tracks the tool or fingertips. Amber marks stroke progress. The planner assumes known
poses and rigid grasps.
