"""What the create-oracle skill (`.claude/skills/create-oracle/`) recommends holds when run."""

import math

import numpy as np

import batchplan as bp
from conftest import ASSETS

QUARTER_ABOUT_Y = (0.0, math.sqrt(0.5), 0.0, math.sqrt(0.5))


def hand_path(robot, q):
    """The hand's position at each row of `q`, `(samples, 3)`."""
    return np.array([robot.ee_pose(row).position for row in q])


def speeds(points, dt):
    """How fast a point moves between samples `dt` apart."""
    return np.linalg.norm(np.diff(points, axis=0), axis=1) / dt


def test_one_joined_motion_capped_near_the_grasp_beats_a_stop_start_chain(tasks_robot):
    """One `join` capped near the grasp ends sooner than a transit and a capped descent.

    A transit to 10 cm over a grasp and the straight descent to it, joined into one motion and
    capped within 5 cm of the grasp alone, keep the cap where it holds.
    """
    device = bp.Device.cpu(tasks_robot)
    worlds = device.upload([bp.World()])
    q = tasks_robot.default_q
    hand = tasks_robot.ee_pose(q)
    grasp = bp.Pose(np.add(hand.position, (0.15, 0.1, -0.15)), hand.rotation)
    above = bp.Pose(np.add(grasp.position, (0.0, 0.0, 0.1)), grasp.rotation)
    transit = bp.plan(device, worlds, [bp.PlanProblem(0, q, above)]).best(0)
    assert transit is not None, "the transit plans"
    descent = bp.follow(device, worlds, [bp.ToolPath(0, transit[-1], [grasp])]).paths[0]
    slow = bp.HandSpeed(0, 0.05)
    first = bp.Trajectory(tasks_robot, transit)
    chain = first.duration + bp.Trajectory.with_hand_speed(tasks_robot, descent, slow).duration
    joined = bp.join(device, worlds, [bp.Sequence(0, [transit, descent], [0.05])])
    assert len(joined.paths[0]) == 1 and joined.blends[0][0] is not None, joined.blends
    near = bp.HandSpeed(0, 0.05, near=bp.Near(grasp.position, 0.05))
    one = bp.Trajectory.with_hand_speed(tasks_robot, joined.paths[0][0], near)
    assert one.duration < chain, (one.duration, chain)
    timed = one.sample(1000.0)
    path = hand_path(tasks_robot, timed.positions)
    inside = np.linalg.norm(path[1:] - grasp.position, axis=1) < 0.045
    fastest = speeds(path, timed.dt)[inside].max()
    assert fastest <= 0.05 * 1.01, f"{fastest} m/s within the ball"
    assert np.linalg.norm(path[-1] - grasp.position) < 0.002, "it ends at the grasp"


def test_one_tool_path_through_a_gentle_turn_beats_a_stop_start_chain(tasks_robot):
    """One `ToolPath` through a gentle turn ends sooner than its two strokes one after the other.

    Two 10 cm strokes, the second turned 15 degrees down from the first, under one speed cap: the
    hand passes the corner moving.
    """
    device = bp.Device.cpu(tasks_robot)
    worlds = device.upload([bp.World()])
    q = tasks_robot.default_q
    hand = tasks_robot.ee_pose(q)
    corner = bp.Pose(np.add(hand.position, (0.15, 0.1, -0.05)), hand.rotation)
    before = bp.Pose(np.add(corner.position, (-0.1, 0.0, 0.0)), hand.rotation)
    turn = math.radians(15.0)
    end = np.add(corner.position, (0.1 * math.cos(turn), 0.0, -0.1 * math.sin(turn)))
    end = bp.Pose(end, hand.rotation)
    start = bp.follow(device, worlds, [bp.ToolPath(0, q, [before])]).paths[0][-1]
    cap = bp.HandSpeed(0, 0.1)
    both = bp.follow(device, worlds, [bp.ToolPath(0, start, [corner, end])]).paths[0]
    one = bp.Trajectory.with_hand_speed(tasks_robot, both, cap)
    first = bp.follow(device, worlds, [bp.ToolPath(0, start, [corner])]).paths[0]
    second = bp.follow(device, worlds, [bp.ToolPath(0, first[-1], [end])]).paths[0]
    chain = sum(
        bp.Trajectory.with_hand_speed(tasks_robot, p, cap).duration for p in (first, second)
    )
    assert one.duration < chain, (one.duration, chain)
    timed = one.sample(1000.0)
    path = hand_path(tasks_robot, timed.positions)
    nearest = np.linalg.norm(path - corner.position, axis=1)
    assert nearest.min() < 0.001, f"the one path passes {nearest.min()} m from the corner"
    at_corner = speeds(path, timed.dt)[min(nearest.argmin(), len(path) - 2)]
    assert at_corner > 0.05, f"the hand passes the corner at {at_corner} m/s"


def test_a_tools_tip_is_capped_through_its_offset_in_the_hand(tasks_robot):
    """A cap at `tool_offset=held.offset_in_hand(tip)` holds the tip of what the hand holds.

    A brush 30 cm long held by its end, the hand turning on its last joint: the tip, measured where
    the hold puts it, keeps under the cap; capped at the hand, which stands still, it does not.
    """
    brush = bp.Obstacle.cuboid((0.0, 0.0, 0.0), (0.01, 0.01, 0.15))
    held = bp.Held(0, brush, bp.Pose((0.0, 0.0, -0.13), QUARTER_ABOUT_Y))
    tip = bp.Pose((0.0, 0.0, 0.15))
    q = np.array(tasks_robot.default_q)
    path = np.array([q] * 19)
    path[:, -1] += 1.6 * (np.clip(np.arange(19), 2, 16) - 2) / 14.0
    at_tip = bp.HandSpeed(0, 0.1, tool_offset=held.offset_in_hand(tip))
    for cap, fastest in ((at_tip, (0.09, 0.101)), (bp.HandSpeed(0, 0.1), (0.3, math.inf))):
        timed = bp.Trajectory.with_hand_speed(tasks_robot, path, cap).sample(1000.0)
        tips = [
            held.object_pose(tasks_robot, row).mul_pose(tip).position for row in timed.positions
        ]
        top = speeds(np.array(tips), timed.dt).max()
        assert fastest[0] < top < fastest[1], f"the tip moves at {top} m/s"


def two_pandas():
    """Two Pandas 70 cm apart along y at the ready pose, fingers open, tool frames as hands."""
    panda = ASSETS / "franka/franka_panda.urdf"
    model = bp.CollisionModel.load(ASSETS / "franka/panda_collision.json")
    parts = [
        bp.Part(panda, "left_", bp.Pose((0.0, 0.35, 0.0))),
        bp.Part(panda, "right_", bp.Pose((0.0, -0.35, 0.0))),
    ]
    both = bp.CollisionModel.assemble([("left_", model), ("right_", model)])
    fingers = {f"{p}panda_finger_joint{j}": 0.04 for p in ("left_", "right_") for j in (1, 2)}
    options = bp.RobotOptions(
        ee_links=["left_ee_link", "right_ee_link"], lock_joints=fingers, collision_model=both
    )
    return bp.Robot.assemble(parts, options)


def test_the_other_hands_socket_is_held_by_the_device():
    """A device holding the socket checks it against the plug a problem holds.

    The right hand holds the socket (`Device.holding`) and the left the plug, each a bar from 5 cm
    off its hand to 3 cm past the middle between the hands, 6 cm into each other: the two collide,
    and nothing else does, until the plug's `touch_links` names the socket's link.
    """
    robot = two_pandas()
    ready = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]
    q = [ready[int(name[-1]) - 1] for name in robot.joint_names]

    def bar(hand, toward):
        """A bar hand `hand` holds, from 5 cm off it to 3 cm past y = 0, `toward` +1 or -1 in y."""
        at = robot.ee_pose(q, hand)
        near, far = at.position[1] + 0.05 * toward, 0.03 * toward
        middle = bp.Pose((at.position[0], (near + far) / 2, at.position[2]))
        shape = bp.Obstacle.cuboid((0.0, 0.0, 0.0), (0.01, abs(far - near) / 2, 0.01))
        return bp.Held(hand, shape, middle.inverse().mul_pose(at))

    plug, socket = bar(0, -1.0), bar(1, 1.0)
    device = bp.Device.cpu(robot)
    worlds = device.upload([bp.World()])
    holder = device.holding([socket])
    mating = plug.replace(touch_links=[socket.link_name()])
    met = holder.contacts_holding(worlds, [0, 0], [q, q], 0.0, [plug, mating])
    pair = {plug.link_name(), socket.link_name()}
    assert met[0] and all(set(getattr(c, "links", ())) == pair for c in met[0]), met[0]
    assert not met[1], met[1]


def lowest_point(robot, q, hand):
    """How low hand `hand`'s spheres reach at `q`, from `Robot.hand_spheres` alone."""
    frame = robot.ee_pose(q, hand)
    turn = bp.Pose(rotation=frame.rotation)
    down = turn.inverse().mul_pose(bp.Pose((0.0, 0.0, -1.0))).position
    reach = max(np.dot(s.center, down) + s.radius for s in robot.hand_spheres(hand))
    return frame.position[2] - reach


def about(axis, angle):
    """A turn of `angle` about axis `axis` (0, 1, 2: x, y, z)."""
    rotation = [0.0, 0.0, 0.0, math.cos(angle / 2)]
    rotation[axis] = math.sin(angle / 2)
    return bp.Pose(rotation=rotation)


def test_a_pitched_hands_lowest_point_comes_from_its_spheres(tasks_robot):
    """The hand's lowest point at any pitch comes from `Robot.hand_spheres`, as locked.

    At pitches from straight down to side on, each with the jaw level and turned upright, a table
    whose top is a millimeter under that point meets no link of the hand, and one a millimeter
    over it does: with the fingers open as loaded, and relocked nearly shut, which moves the
    lowest point by over a centimeter at one of the pitches.
    """
    shut = tasks_robot.relock({"panda_finger_joint1": 0.01, "panda_finger_joint2": 0.01})
    lows = {}
    for robot in (tasks_robot, shut):
        device = bp.Device.cpu(robot)
        free = device.upload([bp.World()])
        links = set(robot.hand_links(0))
        for pitch in (0.0, 0.5, 1.0, math.pi / 2):
            for roll in (0.0, math.pi / 2):
                turn = about(0, math.pi).mul_pose(about(1, pitch)).mul_pose(about(2, roll))
                target = bp.Pose((0.45, 0.0, 0.4), turn.rotation)
                ik = bp.solve_ik(
                    device, free, [bp.IkProblem(0, target, seed=tasks_robot.default_q)]
                )
                q = ik.nearest(0, tasks_robot.default_q)
                assert q is not None, (pitch, roll)
                low = lowest_point(robot, q, 0)
                lows.setdefault((pitch, roll), []).append(low)
                for top, meets in ((low - 0.001, False), (low + 0.001, True)):
                    table = bp.Obstacle.cuboid((0.45, 0.0, top - 0.05), (0.4, 0.4, 0.05))
                    worlds = device.upload([bp.World([table])])
                    met = device.contacts(worlds, [0], [q], 0.0)[0]
                    hit = any(getattr(c, "link", None) in links for c in met)
                    assert hit == meets, (pitch, roll, top, met)
    moved = max(abs(shut_low - open_low) for open_low, shut_low in lows.values())
    assert moved > 0.01, f"the fingers move the lowest point {moved} m at most"
