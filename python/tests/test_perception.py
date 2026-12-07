"""What cameras see, as obstacles a plan goes around: depth images, distance grids, fused maps."""

import numpy as np
import pytest

import batchplan as bp
from conftest import devices

# A camera of 320 x 240 pixels, its pixels taller than wide and its principal point off centre, so
# a binding that swaps fx and fy, or cx and cy, sees another scene than the renderer drew.
K = bp.Intrinsics(262.5, 250.0, 150.0, 112.0)
DOWN = bp.Pose((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))  # OpenCV axes looking down: z to world -z
HALF = np.array([0.05, 0.05, 0.05])


def rotation(q) -> np.ndarray:
    """The matrix of a unit quaternion (x, y, z, w)."""
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def looking(eye, target) -> bp.Pose:
    """A camera at `eye` looking at `target`, in OpenCV axes (x right, y down, z forward)."""
    forward = np.subtract(target, eye) / np.linalg.norm(np.subtract(target, eye))
    right = np.cross(forward, (0.0, 0.0, 1.0))
    right /= np.linalg.norm(right)
    m = np.column_stack([right, np.cross(forward, right), forward])
    w = np.sqrt(max(0.0, 1.0 + np.trace(m))) / 2
    x, y, z = (m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]) / (4 * w)
    return bp.Pose(eye, (x, y, z, w))


def render(camera: bp.Pose, box: tuple, floor: float | None = None) -> np.ndarray:
    """Depth (height, width) of a box `(center, half)` seen from `camera`, 0 where none.

    With `floor`, the plane z = `floor` too.
    """
    u, v = np.meshgrid(np.arange(320.0), np.arange(240.0))
    rays = np.stack([(u - K.cx) / K.fx, (v - K.cy) / K.fy, np.ones_like(u)], axis=-1)
    # Along a ray of depth 1 per unit, the distance along it is the depth.
    d = rays @ rotation(camera.rotation).T
    o = np.asarray(camera.position, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        lo = (box[0] - box[1] - o) / d
        hi = (box[0] + box[1] - o) / d
        near = np.minimum(lo, hi).max(axis=-1)
        far = np.maximum(lo, hi).min(axis=-1)
        depth = np.where((near <= far) & (near > 0), near, np.inf)
        if floor is not None:
            t = (floor - o[2]) / d[..., 2]
            depth = np.minimum(depth, np.where(t > 0, t, np.inf))
    return np.where(np.isfinite(depth), depth, 0.0).astype(np.float32)


def sweep(robot: bp.Robot):
    """A sweep of the first joint whose middle has the hand where the box stands, and the box."""
    middle = np.array(robot.default_q)
    start, goal = middle.copy(), middle.copy()
    start[0], goal[0] = -1.2, 1.2
    center = np.asarray(robot.ee_pose(middle).position, float)
    return start, goal, (center, HALF)


def collides(device: bp.Device, robot: bp.Robot, path, box) -> bool:
    """Whether the path, timed, comes into the true box at any sample."""
    worlds = device.upload([bp.World([bp.Obstacle.cuboid(*box)])])
    q = bp.Trajectory(robot, path).sample(100.0).positions
    return any(device.contacts(worlds, [0] * len(q), q, 0.0))


def plan_around(device: bp.Device, robot: bp.Robot, grid: bp.SdfGrid, box, *, start, goal):
    """The plan of the sweep in a world of `grid` alone, clear of the true box."""
    worlds = device.upload([bp.World([bp.Obstacle.from_grid(grid)])])
    path = bp.plan(device, worlds, [bp.PlanProblem(0, start, goal)])[0]
    assert not isinstance(path, bp.PlanFailure), f"no way around the grid on {device}: {path}"
    assert not collides(device, robot, path.path, box), f"the plan meets the box on {device}"


def test_a_plan_goes_around_what_one_depth_image_shows(tasks_robot):
    start, goal, box = sweep(tasks_robot)
    camera = bp.Pose(box[0] + (0.0, 0.0, 2.0), DOWN.rotation)
    image = bp.DepthImage(render(camera, box), K, camera)
    for device in devices(tasks_robot):
        free = device.upload([bp.World()])
        straight = bp.plan(device, free, [bp.PlanProblem(0, start, goal)])[0]
        assert collides(device, tasks_robot, straight.path, box), "the box is in the sweep's way"

        grid = bp.SdfGrid.from_depth(device, image, None, bp.Occlusion.Occupied())
        # The grid reads no farther from the box than the box is, and above it, where the
        # camera saw space free, no nearer than the three voxels or so it grows by.
        rng = np.random.default_rng(1)
        lower, upper = np.asarray(grid.lower_corner), np.asarray(grid.upper_corner)
        top = box[0][2] + HALF[2]
        for p in rng.uniform(lower, upper, size=(300, 3)):
            true = bp.Obstacle.cuboid(*box).distance(p).value
            read = grid.distance(p).value
            assert read <= true + 1e-4, f"{p}: the grid reads {read} m, the box is {true} m"
            if p[2] > top + 4 * grid.voxel:
                assert read >= true - 4 * grid.voxel, f"{p}: {read} m, {true} m"
        plan_around(device, tasks_robot, grid, box, start=start, goal=goal)


def test_a_map_fused_from_two_views_is_an_obstacle_too(tasks_robot):
    start, goal, box = sweep(tasks_robot)
    above = bp.Pose(box[0] + (0.0, 0.0, 2.0), DOWN.rotation)
    beside = looking(box[0] + (0.9, 0.0, 0.6), box[0])
    center = box[0]
    lo = (center[0] - 0.6, -0.6, max(center[2] - 0.25, 0.05))
    hi = (center[0] + 0.3, 0.6, center[2] + 0.3)
    cameras = (above, beside)
    views = [(bp.DepthImage(render(c, box, floor=0.0), K, c), None) for c in cameras]
    selected = [render(c, box) > 0 for c in cameras]  # the box's pixels in each view
    for device in devices(tasks_robot):
        fused = bp.OccupancyMap(lo, hi, 0.01)
        for image, _ in views:
            fused.integrate(device, image)
        top = center + np.array([0.0, 0.0, HALF[2]])
        assert fused.occupancy(top) > 0.5, "the box's top is occupied"
        assert fused.occupancy(top + np.array([0.0, 0.0, 0.1])) < 0.5, "above it is free"
        # Space neither camera saw, the box's inside, is solid.
        grid = fused.grid(device, bp.Occlusion.Occupied())
        assert grid.distance(center).value < 0, "the box's middle is inside"
        plan_around(device, tasks_robot, grid, box, start=start, goal=goal)

        # An `inside` that raises partway leaves the map as it was.
        before, calls = fused.counts(), []

        def failing(middle, radius, calls=calls):
            calls.append(middle)
            if len(calls) > 20:
                raise ValueError("enough")
            return True

        with pytest.raises(ValueError):
            fused.take_surfaces(device, views, selected, 0.05, failing)
        after = fused.counts()
        assert len(calls) > 20 and (after.occupied, after.free) == (before.occupied, before.free)
        with pytest.raises(bp.InputError):
            fused.take_surfaces(device, views, [s.T for s in selected], 0.05)
        # The box's pixels take the box out of the map, as a part of its own.
        part = fused.take_surfaces(device, views, selected, 0.05)
        assert part.occupancy(top) > 0.5 and fused.occupancy(top) < 0.5, "the part holds the top"
        # Put back as a shape and taken by its voxels' middles, `inside` reading the map as it
        # was before the call.
        fused.occupy(bp.Obstacle.cuboid(*box), 0.0)
        occupied = fused.occupied()
        taken = fused.take_readings(
            occupied, np.zeros((0, 3)), 0.05, lambda middle, _, m=fused: m.occupancy(middle) > 0.5
        )
        assert taken.counts().occupied == len(occupied) > 0 and fused.counts().occupied == 0
