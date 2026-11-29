"""Grasps of a surface and rests on one, from points seen on it: picked, set down, let fall in."""

import numpy as np

import batchplan as bp
from conftest import devices, gripper_of

SPACING = 0.002


def face(middle, normal, across, half) -> tuple[np.ndarray, np.ndarray]:
    """Points `SPACING` apart on a flat patch, and their normals.

    The patch passes through `middle`, faces `normal` and is `half` wide along each of `across`.
    """
    a, b = (np.arange(-h, h + SPACING / 2, SPACING) for h in half)
    u, v = np.meshgrid(a, b)
    points = np.asarray(middle) + u[..., None] * across[0] + v[..., None] * across[1]
    points = points.reshape(-1, 3)
    return points, np.tile(normal, (len(points), 1))


def block(center, half) -> tuple[np.ndarray, np.ndarray]:
    """A box's top and sides, as cameras around and above it see them."""
    center, half = np.asarray(center, float), np.asarray(half, float)
    x, y, z = np.eye(3)
    patches = [face(center + half[2] * z, z, (x, y), half[:2])]
    for axis, along in ((0, 1), (1, 0)):
        for sign in (1.0, -1.0):
            normal = np.eye(3)[axis] * sign
            middle = center + normal * half[axis]
            patches.append(face(middle, normal, (np.eye(3)[along], z), (half[along], half[2])))
    return np.concatenate([p for p, _ in patches]), np.concatenate([n for _, n in patches])


def local(pose: bp.Pose, points: np.ndarray) -> np.ndarray:
    """`points` in the frame of `pose`."""
    x, y, z, w = pose.rotation
    m = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    return (points - np.asarray(pose.position)) @ m


def box_distance(half, pose: bp.Pose, points: np.ndarray) -> np.ndarray:
    """Signed distances of `points` from a box of `half` extents placed at `pose`."""
    q = np.abs(local(pose, points)) - half
    return np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(q.max(axis=-1), 0.0)


def can_distance(radius, half_height, pose: bp.Pose, points: np.ndarray) -> np.ndarray:
    """Signed distances of `points` from an upright cylinder placed at `pose`."""
    p = local(pose, points)
    q = np.stack([np.hypot(p[:, 0], p[:, 1]) - radius, np.abs(p[:, 2]) - half_height], axis=-1)
    return np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(q.max(axis=-1), 0.0)


def test_a_pick_holds_the_object_where_a_grasp_of_its_surface_put_it(tasks_robot):
    table = bp.Obstacle.cuboid((0.4, 0.0, -0.02), (0.7, 0.8, 0.02))
    box = bp.Obstacle.cuboid((0.45, 0.2, 0.03), (0.02, 0.03, 0.03))
    gripper = gripper_of(tasks_robot)
    surface = bp.Surface(*block((0.45, 0.2, 0.03), (0.02, 0.03, 0.03)))
    for device in devices(tasks_robot):
        options = bp.SurfaceGraspOptions(floor=0.005, shell=None)
        (grasps,) = bp.grasps_on(device, gripper, [surface], options)
        assert grasps, f"the box is grasped on {device}"
        assert all(not g.one_sided for g in grasps), "every side was seen"
        # Ordered for a turn about the box's upright axis, the greatest moment first.
        screw = bp.Screw(box.pose.position, (0.0, 0.0, 1.0))
        turning = options.order_for_turn(gripper, grasps, screw)
        moments = [g.moment(screw, gripper, options) for g in turning]
        assert moments == sorted(moments, reverse=True) and moments[0] > moments[-1], moments
        # Each grasp in the box's frame, its fingers locked where it comes in.
        holds = [
            bp.Hold.at_opening(box.pose.inverse().mul_pose(g.pose), g.opening, gripper)
            for g in grasps
        ]
        worlds = device.upload([bp.World([table, box])])
        task = bp.Pick(0, tasks_robot.default_q, 1, holds, support=[0], enough=1)
        outcome = bp.pick(device, worlds, [task]).outcomes[0]
        assert isinstance(outcome, tuple), f"{outcome} on {device}"
        plan = outcome[0]
        grasp = grasps[plan.candidate]
        assert plan.held.grasp == holds[plan.candidate].pose
        # The hand closes where the grasp is, and holds the box where it stood.
        hand = tasks_robot.ee_pose(plan.approach.end)
        np.testing.assert_allclose(hand.position, grasp.pose.position, atol=2e-3)
        held = hand.mul_pose(plan.held.grasp.inverse())
        np.testing.assert_allclose(held.position, box.pose.position, atol=2e-3)
        assert abs(np.dot(held.rotation, box.pose.rotation)) > 1 - 1e-4


def test_rests_lie_on_a_table_and_falls_land_inside_a_pen(tasks_robot):
    # A table 30 cm square, its top at 0, all of it the support, and a block standing on it that
    # is not.
    table, up = face((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), np.eye(3)[:2], (0.15, 0.15))
    standing, standing_normals = block((0.03, 0.0, 0.04), (0.03, 0.03, 0.04))
    on_table = bp.Surface(
        np.concatenate([table, standing]),
        np.concatenate([up, standing_normals]),
        object=np.arange(len(table) + len(standing)) < len(table),
    )
    # A pen 20 by 16 cm inside, its floor's top 1 cm up, its walls 1 cm thick and 8 cm over the
    # floor, all the support.
    floor, floor_up = face((0.0, 0.0, 0.01), (0.0, 0.0, 1.0), np.eye(3)[:2], (0.1, 0.08))
    walls = [
        block((x, y, 0.05), half)
        for x, y, half in (
            (-0.105, 0.0, (0.005, 0.09, 0.04)),
            (0.105, 0.0, (0.005, 0.09, 0.04)),
            (0.0, 0.085, (0.1, 0.005, 0.04)),
            (0.0, -0.085, (0.1, 0.005, 0.04)),
        )
    ]
    wall_points = np.concatenate([p for p, _ in walls])
    pen = bp.Surface(
        np.concatenate([floor, wall_points]),
        np.concatenate([floor_up, *(n for _, n in walls)]),
    )
    a_box = bp.Obstacle.cuboid((0.0, 0.0, 0.0), (0.02, 0.03, 0.025))
    can = bp.Obstacle.cylinder((0.0, 0.0, 0.0), 0.03, 0.04)
    options = bp.RestOptions()
    near = (0.04, -0.02, 0.0)  # where the can is wanted: its falls nearest there first
    for device in devices(tasks_robot):
        (rests,) = bp.rests_on(device, [bp.RestProblem(a_box, 0)], [on_table], options)
        assert rests, f"the box rests on the table on {device}"
        for rest in rests:
            assert abs(rest.pose.position[2] - 0.025) < 1e-4, f"on the table: {rest}"
            assert np.all(np.abs(rest.support[:, 2]) < 1e-6), "it touches the table's top"
            # Clear of the block by the clearance.
            nearest = box_distance((0.02, 0.03, 0.025), rest.pose, standing).min()
            assert nearest >= options.clearance - 1e-4, f"{nearest} m from the block: {rest}"

        (falls,) = bp.falls_into(device, [bp.RestProblem(can, 0, near=near)], [pen], options)
        assert falls, f"the can falls into the pen on {device}"
        assert any(f.cost > 0 for f in falls), "those away from the point cost how far"
        for fall in falls:
            at = np.asarray(fall.pose.position)
            # Let go a clearance over the walls' tops, inside them, it lands on the floor.
            assert abs(at[2] - 0.04 - (0.09 + options.clearance)) < 1e-4, fall
            assert np.all(np.abs(at[:2]) <= np.array([0.1, 0.08]) - 0.03 + 1e-4), fall
            assert abs(at[2] - fall.drop - (0.01 + 0.04)) < 1e-4, f"on the floor: {fall}"
            assert abs(fall.sunk - 0.08) < 1e-4, fall
            landed = bp.Pose(at - (0.0, 0.0, fall.drop), fall.pose.rotation)
            nearest = can_distance(0.03, 0.04, landed, wall_points).min()
            assert nearest >= -1e-4, f"in a wall by {-nearest} m: {fall}"
            release = bp.Release.from_(fall)  # lets go there, to drop as it does
            assert (release.pose, release.drop, release.cost) == (fall.pose, fall.drop, fall.cost)
