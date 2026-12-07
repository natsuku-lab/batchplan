# Training data

The crate `batchplan-data` (library `batchplan_data`, released with batchplan under its version) turns plans into datasets for robot learning: reaches with recoveries, pick-and-place episodes, handovers between two arms and reset states, exported as NumPy arrays or, with its feature `lerobot`, LeRobot v3.0 datasets:

```toml
[dependencies]
batchplan = "0.19"
batchplan-data = { version = "0.19", features = ["lerobot"] }
```

A reach to one goal, with its recoveries, written as a LeRobot dataset:

```rust,no_run
use batchplan::glam::{Quat, Vec3};
use batchplan::{Device, Error, IkProblem, Pose, Robot, RobotOptions, World};
use batchplan_data::datagen::{self, DemoOptions};
use batchplan_data::lerobot::{self, ExportOptions};

fn main() -> Result<(), Error> {
    let robot = Robot::load(
        "assets/ur5e/ur_description/urdf/ur5e.urdf",
        &RobotOptions::default(),
    )?;
    let device = Device::gpu(&robot).or_else(|_| Device::cpu(&robot))?;
    let worlds = device.upload(&[World::default()])?;
    let down = Quat::from_rotation_x(std::f32::consts::PI);
    let goals = vec![IkProblem::new(Pose::new(Vec3::new(0.4, 0.2, 0.3), down))];
    let demos = datagen::demonstrations(&device, &worlds, &goals, &DemoOptions::default())?;
    lerobot::export("data/my_dataset", &robot, &worlds, &demos, &ExportOptions::default())
}
```

Every generator plans as [`plan`](planning.md) does, batched over its tasks, with each joint straightened so a wrist does not swing one way and back. Each generator's steps and options are in its rustdoc ([`datagen.rs`](../datagen/src/datagen.rs)); `datagen/examples/` runs them on many scenes.

## Reaches and recoveries

`datagen::demonstrations` plans a reach to each goal from a noisy start, then plans back to the goal from collision-free states perturbed partway along: examples of getting back on track that raw planner output never holds. `datagen::recovery_problems` makes the perturbed problems alone, from your own plans.

## Pick-and-place

`datagen::pick_and_place` turns tasks (a box, where to set it down, what it rests on) into episodes: a top-down [`pick`](planning.md#picking-up-and-setting-down) by the first hand, then a `place`, with a second try where one fails (the hand turned half way round, or the box turned onto itself). The hand's IK frame must be the grasp point, z out of the gripper and y along the closing direction, as the Panda's `ee_link`. Each episode records the gripper's opening, the box's pose and a task string.

`datagen/examples/datagen.rs` with `--pick-place` completes 492 of 512 random tabletop tasks in 0.21 s on the Radeon 8060S ([measured](benchmarks.md#pick-and-place-episodes)).

```rust,no_run
use batchplan::glam::{Quat, Vec3};
use batchplan::{
    CollisionModel, Device, Error, Obstacle, ObstacleId, Pose, Robot, RobotOptions, World, WorldId,
};
use batchplan_data::datagen::{self, PickPlace, PickPlaceOptions};

fn main() -> Result<(), Error> {
    // IK targets the grasp point between the fingers. The fingers stay locked: episodes record the gripper apart.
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
    let device = Device::gpu(&robot).or_else(|_| Device::cpu(&robot))?;
    let table = Obstacle::cuboid(Vec3::new(0.4, 0.0, -0.02), Vec3::new(0.7, 0.8, 0.02));
    let block = Obstacle::cuboid(Vec3::new(0.45, 0.2, 0.03), Vec3::new(0.02, 0.03, 0.03));
    let worlds = vec![World::new(vec![table, block])];
    let place = Pose::new(Vec3::new(0.45, -0.2, 0.03), Quat::from_rotation_z(0.5));
    // The block rests on the table (obstacle 0) where it lies and where it goes.
    let tasks = [PickPlace {
        world: WorldId(0),
        object: ObstacleId(1),
        place,
        support: vec![ObstacleId(0)],
    }];
    let demos = datagen::pick_and_place(&device, &worlds, &tasks, &PickPlaceOptions::default())?;
    for d in &demos {
        println!("{}: {} samples", d.task, d.trajectory.len());
    }
    Ok(())
}
```

## Handovers

`datagen::handover` passes a box between two hands of one robot ([several arms](robots.md#several-arms-several-hands)): the giver picks it up, both arms meet, the taker closes and the giver lets go, then the taker sets it down while the giver goes home. That covers DexMimicGen's three kinds of subtask: one arm waiting for the other, both on their own errands, and both arriving together.

`datagen/examples/handover/` runs it on two reBot B601 arms at tables divided down the middle by a wall, a screen or posts; [benchmarks](benchmarks.md#bimanual-handovers) gives its success and speed.

## Reset states

Reinforcement learning that starts episodes from states along a task, as [OmniReset](https://arxiv.org/abs/2603.15789) and [AlphaNIST](https://alpha-nist.github.io/) do, needs a bank of valid states. `datagen::reset_states` samples any demonstrations with joint noise and keeps the collision-free states, each a one-sample `Demonstration` that `npy::export` writes as it writes episodes. Its check is conservative, so states right at a grasp or a set-down are rare.

From 510 handovers, 8 states each at the default 0.15 rad of noise (`cargo run --release -p batchplan-data --example handover -- 512 --resets <dir>`, with `--cpu` for the CPU device, on 2026-12-06), 2,058 of 4,080 are collision-free on the Ryzen's CPU device: 610 with the block in the left hand, 619 in the right and 829 on the table (2,053 on the Radeon, whose IK rounds differently). The check takes 0.01 s on the Ryzen's CPU device and 0.02 s on the Radeon.

## Camera images

batchplan renders no images. Both exports carry what a simulator needs to replay an episode, and `scripts/replay_mujoco.py` replays a LeRobot export kinematically in [MuJoCo](https://mujoco.org), writing a new dataset with a video per camera. Which finger joints each gripper drives and where the cameras are come from `meta/replay.json`, which the exporting program writes; `datagen/examples/handover/` writes one with an overhead camera and one on each wrist, as ALOHA has:

```json
{
  "grippers": {"left_gripper": [{"joint": "left_finger_left", "open": 0.035}, {"joint": "left_finger_right", "open": -0.035}], "...": []},
  "cameras": {
    "cam_high": {"pos": [-0.05, 0, 0.75], "target": [0.3, 0, 0], "fovy": 60},
    "cam_left_wrist": {"frame": "left_tcp", "pos": [0.08, 0, -0.04], "target": [0, 0, 0.08], "up": [-1, 0, 0], "fovy": 75}
  }
}
```

Visual meshes are simplified to 2,000 triangles as they load, as the reBot's CAD exports carry far more than a 640×480 camera shows.

## Exporting

`npy::export` writes one `.npy` file per field, which `numpy.load` reads with nothing else; `lerobot::export` writes a dataset that `LeRobotDataset(repo_id, root=path)` loads directly, written as it is converted so it can exceed memory. Their rustdoc lists the files and features ([`npy.rs`](../datagen/src/npy.rs), [`lerobot.rs`](../datagen/src/lerobot.rs)).

### Checking an export with LeRobot

`scripts/validate_lerobot.py` checks an export with the real `lerobot` package (0.6.1): every file loads, episode boundaries and actions are right, the normalization statistics match the frames, and action chunks are padded at episode ends.

```bash
uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python "lerobot[dataset,training]==0.6.1"
.venv/bin/python scripts/validate_lerobot.py data/my_dataset
.venv/bin/lerobot-train --dataset.repo_id=local/batchplan --dataset.root=data/my_dataset --policy.type=act \
  --policy.device=cpu --policy.push_to_hub=false --steps=50 --batch_size=16 --num_workers=0
```

It passes on reach exports spread over several episode-metadata files, on pick-and-place exports, and on two-arm handovers before and after `replay_mujoco.py` adds their videos; LeRobot's ACT policy trains on each with the command above.
