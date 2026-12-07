# Written by scripts/stubs.py from the built module and python/src: do not edit.
from collections.abc import Iterable
from numpy.typing import ArrayLike
from batchplan import _native

def on_shapes(
    device: _native.Device, shapes: Iterable[_native.Obstacle], points: ArrayLike, reach: ArrayLike
) -> _native.OnShape:
    """Which of `shapes` each of `points` `(n, 3)` lies on: per point, the shape nearest it, as
    `Obstacle.distance` measures, where the point is no farther from that shape's surface than its
    `reach` (meters, one a point); of shapes as near, the first. None for a point farther than its
    reach from every shape, for one whose reach is negative or no number, as a caller marks a point
    it has none for, and for one with a coordinate that is no number. On the device's threads.
    """

__all__ = ["on_shapes"]
