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
    """Two motions joined end sooner than one after the other, under the same cap near the grasp.

    A straight move to 10 cm over a grasp and the descent to it, every path timed with a cap of
    5 cm/s within 5 cm of the grasp alone: the paths `join` returns, blended where the two meet,
    end sooner than the two timed apart, come faster than the cap outside the ball, keep to it
    inside, and end at the grasp.
    """
    device = bp.Device.cpu(tasks_robot)
    worlds = device.upload([bp.World()])
    q = tasks_robot.default_q
    hand = tasks_robot.ee_pose(q)
    grasp = bp.Pose(np.add(hand.position, (0.15, 0.1, -0.15)), hand.rotation)
    above = bp.Pose(np.add(grasp.position, (0.0, 0.0, 0.1)), grasp.rotation)
    over = bp.follow(device, worlds, [bp.ToolPath(0, q, [above])])[0].path
    descent = bp.follow(device, worlds, [bp.ToolPath(0, over[-1], [grasp])])[0].path
    near = bp.HandSpeed(0, 0.05, near=bp.Near(grasp.position, 0.05))

    def timed(path):
        return bp.Trajectory(tasks_robot, path, hand_speeds=near)

    chain = sum(timed(path).duration for path in (over, descent))
    joined = bp.join(device, worlds, [bp.Sequence(0, [over, descent], [0.05])])[0]
    assert joined.blends[0] is not None, "the two blend"
    ones = [timed(path) for path in joined.paths]
    assert sum(one.duration for one in ones) < chain * 0.97, ([o.duration for o in ones], chain)
    inside, outside = [], []
    for one in ones:
        samples = one.sample(1000.0)
        path = hand_path(tasks_robot, samples.positions)
        within = np.linalg.norm(path[1:] - grasp.position, axis=1) < 0.045
        moving = speeds(path, samples.dt)
        inside.extend(moving[within])
        outside.extend(moving[~within])
    assert max(inside) <= 0.05 * 1.01, f"{max(inside)} m/s within the ball"
    assert max(outside) > 0.05 * 2, f"{max(outside)} m/s outside it"
    assert np.linalg.norm(path[-1] - grasp.position) < 0.002, "it ends at the grasp"


def test_one_tool_path_through_a_corner_against_two_strokes(tasks_robot):
    """One `ToolPath` through a turn ends sooner than its two strokes at 15 degrees, later at 90.

    Two 10 cm strokes, the second turned down from the first, under one speed cap, against the two
    followed and timed one after the other: at 15 degrees the one path passes the corner moving.
    """
    device = bp.Device.cpu(tasks_robot)
    worlds = device.upload([bp.World()])
    q = tasks_robot.default_q
    hand = tasks_robot.ee_pose(q)
    corner = bp.Pose(np.add(hand.position, (0.15, 0.1, -0.05)), hand.rotation)
    before = bp.Pose(np.add(corner.position, (-0.1, 0.0, 0.0)), hand.rotation)
    start = bp.follow(device, worlds, [bp.ToolPath(0, q, [before])])[0].path[-1]
    cap = bp.HandSpeed(0, 0.1)

    def one_and_strokes(degrees):
        """The one path's timing, and the two strokes' time, through a turn of `degrees`."""
        turn = math.radians(degrees)
        end = np.add(corner.position, (0.1 * math.cos(turn), 0.0, -0.1 * math.sin(turn)))
        end = bp.Pose(end, hand.rotation)
        both = bp.follow(device, worlds, [bp.ToolPath(0, start, [corner, end])])[0].path
        first = bp.follow(device, worlds, [bp.ToolPath(0, start, [corner])])[0].path
        second = bp.follow(device, worlds, [bp.ToolPath(0, first[-1], [end])])[0].path
        strokes = (bp.Trajectory(tasks_robot, p, hand_speeds=cap) for p in (first, second))
        return bp.Trajectory(tasks_robot, both, hand_speeds=cap), sum(t.duration for t in strokes)

    one, strokes = one_and_strokes(15.0)
    assert one.duration < strokes, (one.duration, strokes)
    timed = one.sample(1000.0)
    path = hand_path(tasks_robot, timed.positions)
    nearest = np.linalg.norm(path - corner.position, axis=1)
    assert nearest.min() < 0.001, f"the one path passes {nearest.min()} m from the corner"
    at_corner = speeds(path, timed.dt)[min(nearest.argmin(), len(path) - 2)]
    assert at_corner > 0.05, f"the hand passes the corner at {at_corner} m/s"
    sharp, strokes = one_and_strokes(90.0)
    assert sharp.duration > strokes * 1.03, (sharp.duration, strokes)


def test_a_tools_tip_is_capped_through_its_offset_in_the_hand(tasks_robot):
    """A cap at `tool_offset=held.offset_in_hand(tip)` holds the tip `held.object_pose` places.

    A brush 30 cm long held by its end, the hand turning on its last joint: the tip, measured where
    the hold puts it, moves at the cap and no faster.
    """
    brush = bp.Obstacle.cuboid((0.0, 0.0, 0.0), (0.01, 0.01, 0.15))
    held = bp.Held(0, brush, bp.Pose((0.0, 0.0, -0.13), QUARTER_ABOUT_Y))
    tip = bp.Pose((0.0, 0.0, 0.15))
    q = np.array(tasks_robot.default_q)
    path = np.array([q] * 19)
    path[:, -1] += 1.6 * (np.clip(np.arange(19), 2, 16) - 2) / 14.0
    at_tip = bp.HandSpeed(0, 0.1, tool_offset=held.offset_in_hand(tip))
    timed = bp.Trajectory(tasks_robot, path, hand_speeds=at_tip).sample(1000.0)
    tips = [held.object_pose(tasks_robot, row).mul_pose(tip).position for row in timed.positions]
    top = speeds(np.array(tips), timed.dt).max()
    assert 0.09 < top < 0.101, f"the tip moves at {top} m/s"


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
                assert ik[0] is not None, (pitch, roll)
                q = ik[0].nearest(tasks_robot.default_q)
                low = lowest_point(robot, q, 0)
                lows.setdefault((pitch, roll), []).append(low)
                for top, meets in ((low - 0.001, False), (low + 0.001, True)):
                    table = bp.Obstacle.cuboid((0.45, 0.0, top - 0.05), (0.4, 0.4, 0.05))
                    worlds = device.upload([bp.World([table])])
                    met = device.contacts(worlds, [0], [q], 0.0)[0]
                    parts = (getattr(c, "part", None) for c in met)
                    hit = any(isinstance(p, bp.RobotPart.Link) and p.name in links for p in parts)
                    assert hit == meets, (pitch, roll, top, met)
    moved = max(abs(shut_low - open_low) for open_low, shut_low in lows.values())
    assert moved > 0.01, f"the fingers move the lowest point {moved} m at most"


def test_one_batch_of_tool_paths_chooses_a_staged_motions_orientation():
    """The first candidate orientation whose `ToolPath` through the stages is covered whole.

    Both hands go down to a spot and back up, in preference order with their fingers opening
    across y, then along x. Each candidate's IK at the first stage, in one batch, starts its path
    through the rest, all followed in one batch; for arms already at the work, each path starts at
    the measured configuration instead and runs every stage. Either way, with nothing asked of
    the clearance the first is covered; guarded 1 cm off a post it passes 5 mm from
    (`Touch(links, clearance=0.01)`), the second is chosen. Its path starts at its IK solution,
    which a plan from the measured configuration reaches, and ends at the last stage.
    """
    robot = two_pandas()
    ready = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]
    q = [ready[int(name[-1]) - 1] for name in robot.joint_names]
    down = about(0, math.pi)
    candidates = [down, down.mul_pose(about(2, math.pi / 2))]
    spots = [(0.5, 0.3, 0.2), (0.5, -0.3, 0.2)]

    def stages(hand, turn):
        """Over hand `hand`'s spot, down to it and back up, turned `turn`."""
        x, y, z = spots[hand]
        return [bp.Pose((x, y, z + up), turn.rotation) for up in (0.1, 0.0, 0.1)]

    def path(start, turn, rest):
        """Both hands from `start` through their stages from `rest` on, turned `turn`."""
        return bp.ToolPath(
            0, start, stages(0, turn)[rest:], also=[bp.HandPath(1, stages(1, turn)[rest:])]
        )

    def first_covered(paths):
        """The index of the first of `paths` covered whole, with their result."""
        result = bp.follow(device, worlds, paths)
        return next(k for k, followed in enumerate(result) if followed.fraction == 1.0), result

    post = bp.Obstacle.cuboid((0.5, 0.417, 0.15), (0.01, 0.01, 0.15))
    links = [*robot.hand_links(0), *robot.hand_links(1)]
    device = bp.Device.cpu(robot)
    for touch, first in (([], 0), ([bp.Touch(links, clearance=0.01)], 1)):
        worlds = device.upload([bp.World([post.replace(touch=touch)])])
        at_the_work, _ = first_covered([path(q, turn, 0) for turn in candidates])
        firsts = [
            bp.IkProblem(0, targets=[stages(h, turn)[0] for h in (0, 1)], seed=q)
            for turn in candidates
        ]
        ik = bp.solve_ik(device, worlds, firsts)
        solved = [
            (k, solutions.nearest(q)) for k, solutions in enumerate(ik) if solutions is not None
        ]
        j, result = first_covered([path(start, candidates[k], 1) for k, start in solved])
        chosen, start = solved[j]
        covered = [followed.fraction for followed in result]
        assert at_the_work == chosen == first, (touch, at_the_work, chosen, covered)
    track = np.array(result[j].path)
    assert np.allclose(track[0], start, atol=1e-6), "it starts at its IK solution"
    for hand in (0, 1):
        end = robot.ee_pose(track[-1], hand).position
        assert np.linalg.norm(end - stages(hand, down)[-1].position) < 0.001, (hand, end)
    transit = bp.plan(device, worlds, [bp.PlanProblem(0, q, start)])[0]
    assert not isinstance(transit, bp.PlanFailure), transit


def test_a_wide_roll_band_leaves_the_jaw_turned(tasks_robot):
    """`PoseTolerance.rotation`'s z is roll about the fingers of a hand frame with z along them.

    A descent to a target turned 0.3 rad in roll from the hand ends turned to it with a tight
    roll band, and still 0.3 rad off it with a band of 0.35.
    """
    device = bp.Device.cpu(tasks_robot)
    free = device.upload([bp.World()])
    q = tasks_robot.default_q
    start = tasks_robot.ee_pose(q)
    target = bp.Pose(
        np.add(start.position, (0.0, 0.0, -0.1)), start.mul_pose(about(2, 0.3)).rotation
    )
    for band, left in ((0.01, 0.0), (0.35, 0.3)):
        tolerance = bp.PoseTolerance((0.001, 0.001, 0.001), (0.01, 0.01, band))
        result = bp.follow(device, free, [bp.ToolPath(0, q, [target], tolerance=tolerance)])[0]
        assert result.fraction == 1.0, result.stopped
        end = tasks_robot.ee_pose(result.path[-1])
        turn = target.inverse().mul_pose(end)
        roll = math.remainder(2 * math.atan2(turn.rotation[2], turn.rotation[3]), math.tau)
        assert abs(abs(roll) - left) < 0.005, f"the jaw ends {roll} rad from the target"


def test_the_so101_needs_an_axis_freed_that_its_pose_decides():
    """The SO-101, of five joints, moved 3 cm sideways at a fixed orientation.

    Held about every axis, the move stops at its first step. In one batch per wrist roll, freed
    about x or y (a band of pi) it completes and about z it does not; with a band of 0.1 rad, x
    completes it and y does not at a wrist roll of 0, the other way round at -0.8.
    """
    so101 = bp.Robot.load(
        ASSETS / "so101/so101_new_calib.urdf",
        bp.RobotOptions(ee_links=["gripper_frame_link"], lock_joints={"gripper": 0.0}),
    )
    assert len(so101.default_q) == 5
    device = bp.Device.cpu(so101)
    free = device.upload([bp.World()])
    for roll, banded in ((0.0, 0), (-0.8, 1)):
        q = [0.0, -0.3, 0.6, 0.8, roll]
        here = so101.ee_pose(q)
        aside = bp.Pose(np.add(here.position, (0.0, 0.03, 0.0)), here.rotation)
        paths = [bp.ToolPath(0, q, [aside])]
        for band in (math.pi, 0.1):
            for axis in range(3):
                rotation = [0.01, 0.01, 0.01]
                rotation[axis] = band
                tolerance = bp.PoseTolerance((0.001, 0.001, 0.001), tuple(rotation))
                paths.append(bp.ToolPath(0, q, [aside], tolerance=tolerance))
        result = bp.follow(device, free, paths)
        fraction, stopped = [followed.fraction for followed in result], result[0].stopped
        assert fraction[0] == 0.0, (roll, fraction[0])
        assert isinstance(stopped, bp.ToolPathStop.Unreachable), stopped
        covered = [axis for axis in range(3) if fraction[1 + axis] == 1.0]
        assert covered == [0, 1], (roll, "freed", fraction[1:4])
        covered = [axis for axis in range(3) if fraction[4 + axis] == 1.0]
        assert covered == [banded], (roll, "banded", fraction[4:7])


def test_plan_retains_the_other_arms_running_trajectory():
    robot = two_pandas()
    q = np.array(robot.default_q)
    for prefix in ["left_", "right_"]:
        for joint, value in [(2, -1.3), (4, -2.5), (6, 1.5), (7, 0.8)]:
            q[list(robot.joint_names).index(f"{prefix}panda_joint{joint}")] = value
    left, right = (list(robot.hand_joints(i)) for i in (0, 1))
    goal = q.copy()
    goal[left[0]] += 0.32
    goal[right[0]] += 0.03
    device = bp.Device.cpu(robot)
    worlds = device.upload([bp.World()])
    (first,) = bp.plan(device, worlds, [bp.PlanProblem(0, q, goal)])
    assert isinstance(first, bp.Planned) and first.trajectory is not None
    prior = first.trajectory
    elapsed = prior.duration * 0.751
    now = prior.at(elapsed)
    second = np.array(now.position)
    second[right[1]] += 0.10
    problem = bp.PlanProblem(0, now.position, second, hold=left, ongoing=(prior, elapsed))
    (result,) = bp.plan(device, worlds, [problem])
    assert isinstance(result, bp.Planned) and result.trajectory is not None
    motion = result.trajectory
    for t in np.linspace(0, motion.duration, 37, dtype=np.float32):
        a, b = prior.at(np.float32(elapsed) + t), motion.at(t)
        for field in ["position", "velocity", "acceleration"]:
            np.testing.assert_array_equal(getattr(a, field)[left], getattr(b, field)[left])
