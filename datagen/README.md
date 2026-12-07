# batchplan-data

Training data from [batchplan](https://github.com/natsuku-lab/batchplan)'s plans: reaches with
recoveries from perturbed states, pick-and-place episodes, handovers between two arms and reset
states for reinforcement learning, with grippers, carried objects and task strings, timed within
the robot's limits. They export as NumPy arrays, or as LeRobot v3.0 datasets that `lerobot` loads
and trains on directly.

It is built on batchplan's public calls, which do not depend on it, and takes batchplan's devices,
worlds and problems. Its errors are batchplan's.

## Adding it

For a project beside a checkout named `batchplan`, use both crates from that checkout.

```toml
[dependencies]
batchplan = { path = "../batchplan" }
batchplan-data = { path = "../batchplan/datagen", features = ["lerobot"] }
```

The library is `batchplan_data`: the generators are in `batchplan_data::datagen`, the exports in
`batchplan_data::npy` and `batchplan_data::lerobot`. The feature `lerobot` adds the LeRobot export
and its Arrow and Parquet dependencies; without it, the NumPy export builds without them. The
feature `gpu`, on by default, is batchplan's own: without it, the generators run on CPU threads
only.

batchplan's [training-data guide](https://github.com/natsuku-lab/batchplan/blob/main/docs/training-data.md)
explains each generator and export, with examples, and the repository's
[`datagen/examples/`](https://github.com/natsuku-lab/batchplan/tree/main/datagen/examples) runs
them on many scenes.
