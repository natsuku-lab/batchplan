# Taku model and film credits

The [model fetcher](../scripts/fetch_taku.py) downloads [Taku and DynaClaw](https://github.com/google-deepmind/mujoco_menagerie/tree/c78175e250ba36b0c131b8886bdce64eb77bb22a/dyna_taku)
from MuJoCo Menagerie, © 2026 dyna robotics, [Apache 2.0](https://github.com/google-deepmind/mujoco_menagerie/blob/c78175e250ba36b0c131b8886bdce64eb77bb22a/dyna_taku/LICENSE).
It checks the [SHA-256 manifest](../scripts/taku.sha256) and leaves existing files intact.
The [Rust demos](src/taku/) lock the wheels, head and fingers, add pinch frames and plan
with a planar base. They draw the original visual meshes and simplified scene geometry.

The [films](README.md#taku-deliveries) show MuJoCo simulations rendered in Blender with
the free base, steered wheels, grippers and loose cargo. The credits below cover the
models in the GIFs and stills.

## Warehouse

NVIDIA [SimReady](https://huggingface.co/datasets/nvidia/simready-assets/tree/c87614185fef57102b9c9dc1d44b5fa7a2a5d844),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The scene uses a resized
[crate](https://huggingface.co/datasets/nvidia/simready-assets/tree/c87614185fef57102b9c9dc1d44b5fa7a2a5d844/crate_orange_a19)
with added rails and mounts and resized
[cartons](https://huggingface.co/datasets/nvidia/simready-assets/tree/c87614185fef57102b9c9dc1d44b5fa7a2a5d844/box_corrugated_brown_b09)
with labels and handling marks.

## The Last Tray

NVIDIA and Lightwheel, [PhysicalAI Robotics Manipulation Objects Kitchen](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Manipulation-Objects-Kitchen-MJCF/tree/420a04af939c34873e6839a586b70844baf28aab),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The scene uses converted
meshes, resized textures and fitted collision shapes. The 360 mm pan (`OvenTray010`)
has two clip-on handles. The rolls (`HotdogBun009`, `HotdogBun007`) and dough
(`CookieDoughBall008`) were scaled for the pans.

Kitchen props from the same collection include `FlourBag001`, `Basket045`, `Plant023`,
`DigitalScale004`, `StandMixer009`, `Pot054`, `Colander002` and `Jar002`. The scaled
paper cup (dishware_cup_paper_a01) comes from NVIDIA SimReady under CC BY 4.0.

The background includes a custom steel spatula with a silicone grip, the lemon from
[robosuite](https://github.com/ARISE-Initiative/robosuite/tree/5ce6643f3092639d08f7b0f90ed1c6a84f50552c)
and the Akita bowl, porcelain ramekin, porcelain mug and red coffee mug from
[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01).
