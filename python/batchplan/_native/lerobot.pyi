# Written by scripts/stubs.py from the built module and python/src: do not edit.
from collections.abc import Iterable
from typing import SupportsIndex, final
from _typeshed import StrPath
from typing_extensions import Self, override
from batchplan import _native

@final
class ExportOptions:
    """How `lerobot.export` writes a dataset."""
    def __new__(
        cls, *, robot_type: str | None = ..., data_files_size_in_mb: SupportsIndex = ...
    ) -> Self: ...
    @property
    def robot_type(self) -> str | None:
        """`robot_type` in `meta/info.json`; the URDF robot name when `None`."""
    @property
    def data_files_size_in_mb(self) -> int:
        """Frame data and episode metadata start a new file past this size, as LeRobot's own
        `data_files_size_in_mb`: 100.
        """
    @override
    def __repr__(self) -> str: ...
    def replace(
        self, *, robot_type: str | None = ..., data_files_size_in_mb: SupportsIndex = ...
    ) -> ExportOptions:
        """A copy with the fields given changed."""

def export(
    root: StrPath,
    robot: _native.Robot,
    worlds: Iterable[_native.World],
    demos: Iterable[_native.datagen.Demonstration],
    options: ExportOptions | None = None,
) -> None:
    """Writes `demos` (`datagen.Demonstration`s) of `robot` in `worlds` (the `World`s they name) as a
    LeRobot v3.0 dataset under `root`, which must not already hold one. All demonstrations must
    share a sample period that is a whole number of frames per second. It holds no camera images:
    for those, replay the episodes in a simulator. `ExportOptions()` if not given.
    """

__all__ = ["ExportOptions", "export"]
