# Written by scripts/stubs.py from the built module and python/src: do not edit.
from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import final
from batchplan._types import JsonValue
from _typeshed import StrPath
from typing_extensions import Self, override
from batchplan import _native

@final
class ExportOptions:
    """How `npy.export` writes the arrays."""
    def __new__(cls, *, metadata: Mapping[str, JsonValue] = ...) -> Self: ...
    @property
    def metadata(self) -> MappingProxyType[str, JsonValue]:
        """Extra entries merged into `meta.json`, e.g. generation parameters: any mapping JSON
        can hold.
        """
    @override
    def __repr__(self) -> str: ...
    def replace(self, *, metadata: Mapping[str, JsonValue] = ...) -> ExportOptions:
        """A copy with the fields given changed."""

def export(
    root: StrPath,
    robot: _native.Robot,
    worlds: Iterable[_native.World],
    demos: Iterable[_native.datagen.Demonstration],
    options: ExportOptions | None = None,
) -> None:
    """Writes `demos` (`datagen.Demonstration`s) of `robot` in `worlds` (the `World`s they name)
    under `root`, which must not already hold a dataset:
    - `positions.npy`, `velocities.npy`: `(episodes, steps, dof)` float32, padded past each
      episode's `length` with its final position and zero velocity;
    - `gripper.npy`: `(episodes, steps, hands)` float32, each hand's gripper opening, padded with
      its final value;
    - `carried.npy` (int32, `(episodes,)`: the obstacle it moves, -1 if none) and
      `carried_pose.npy`: `(episodes, steps, 7)` float32, that obstacle's position and quaternion
      xyzw;
    - `task.npy`, `length.npy`, `parent.npy` (-1 for nominal), `world.npy` (int32) and `kind.npy`
      (uint8: 0 nominal, 1 recovery), `(episodes,)` each;
    - `goal_pose.npy`: `(episodes, 7)` float32;
    - `worlds.json` and `meta.json`.

    All demonstrations must share one sample period. `ExportOptions()` if not given.
    """

__all__ = ["ExportOptions", "export"]
