"""IK, planning and timing through the package, on every device."""

import math
import threading
import time

import numpy as np
import pytest

import batchplan as bp
from conftest import ASSETS, devices, gripper_of, sweep, tasks_panda, ur5e

DOWN = (1.0, 0.0, 0.0, 0.0)  # half a turn about x: the tool pointing down
TABLE = bp.Obstacle.cuboid((0.0, 0.0, -0.02), (1.0, 1.0, 0.02))


def same_rotation(a, b) -> bool:
    """Quaternions `a` and `b` turn the same way: equal up to sign."""
    return abs(float(np.dot(a, b))) > 1 - 1e-4


def test_ik_reaches_each_target(ur5e_robot):
    targets = [bp.Pose((0.4, 0.2, 0.3), DOWN), bp.Pose((0.3, -0.3, 0.4), DOWN)]
    for device in devices(ur5e_robot):
        worlds = device.upload([bp.World([TABLE])])
        result = bp.solve_ik(device, worlds, [bp.IkProblem(0, t) for t in targets])
        assert len(result) == 2 and len(result.seeds(0)) == 64
        assert all(solutions is not None for solutions in result), device
        for solutions, target in zip(result, targets, strict=True):
            reached = ur5e_robot.ee_pose(solutions.best)
            np.testing.assert_allclose(reached.position, target.position, atol=1e-3)
            assert same_rotation(reached.rotation, target.rotation), device


def test_ik_reports_each_seed_as_forward_kinematics_measures_it(ur5e_robot):
    device = bp.Device.cpu(ur5e_robot)
    worlds = device.upload([bp.World()])
    target = bp.Pose((0.4, 0.2, 0.3), (0.0, 1.0, 0.0, 0.0))
    result = bp.solve_ik(device, worlds, [bp.IkProblem(0, target)], bp.IkOptions(iterations=3))
    seeds = result.seeds(0)
    for seed in seeds:
        position, rotation = seed.position_error, seed.rotation_error
        reached = ur5e_robot.ee_pose(seed.q)
        distance = np.linalg.norm(reached.position - target.position)
        angle = 2 * math.acos(min(1.0, abs(float(np.dot(reached.rotation, target.rotation)))))
        assert math.isclose(position, distance, abs_tol=1e-4), (position, distance)
        assert math.isclose(rotation, angle, abs_tol=2e-3), (rotation, angle)
    assert (len(seeds), len(seeds[0].q)) == (64, ur5e_robot.dof)
    four = bp.solve_ik(device, worlds, [bp.IkProblem(0, target)], bp.IkOptions(seeds=4))
    assert len(four.seeds(0)) == 4
    assert all(s.world_clearance > 1e20 for s in seeds), "nothing to collide with is far away"
    assert all(s.self_clearance < 1.0 for s in seeds), "the links are near one another"
    with pytest.raises(IndexError):
        result[1]
    with pytest.raises(IndexError):
        result.seeds(1)


def test_ik_holds_the_joints_it_is_told_to(ur5e_robot):
    device = bp.Device.cpu(ur5e_robot)
    worlds = device.upload([bp.World()])
    seed = ur5e_robot.default_q.copy()
    seed[0] = 0.3
    problem = bp.IkProblem(0, bp.Pose((0.4, 0.2, 0.3), DOWN), seed=seed, hold=[0])
    result = bp.solve_ik(device, worlds, [problem])
    held = [seed.q[0] for seed in result.seeds(0)]
    assert np.all(np.array(held) == np.float32(0.3)), "every seed keeps the held base joint"


def test_plans_run_from_start_to_goal_and_time_within_limits(ur5e_robot):
    goal = ur5e_robot.default_q.copy()
    goal[0] += 1.5
    for device in devices(ur5e_robot):
        worlds = device.upload([bp.World([TABLE])])
        problem = bp.PlanProblem(0, ur5e_robot.default_q, goal)
        result = bp.plan(device, worlds, [problem])
        planned = result[0]
        assert not isinstance(planned, bp.PlanFailure), (device, planned)
        assert len(result) == 1 and len(result.seeds(0)) == 1
        path = planned.path
        assert path.shape[1] == ur5e_robot.dof
        trajectory = bp.Trajectory(ur5e_robot, path)
        trajectory.check(ur5e_robot)
        assert trajectory.dof == ur5e_robot.dof
        np.testing.assert_allclose(trajectory.start, ur5e_robot.default_q, atol=1e-6)
        np.testing.assert_allclose(trajectory.end, goal, atol=1e-6)
        samples = trajectory.sample(100.0)
        assert samples.positions.shape == (len(samples), ur5e_robot.dof)
        assert math.isclose(samples.duration, trajectory.duration, rel_tol=1e-6)
        for i in (0, len(samples) // 3, len(samples) // 2):
            state = trajectory.at(i * samples.dt)
            np.testing.assert_allclose(samples.positions[i], state.position, atol=1e-5)
            np.testing.assert_allclose(samples.velocities[i], state.velocity, atol=1e-4)
            np.testing.assert_allclose(samples.accelerations[i], state.acceleration, atol=1e-3)
        spans = len(trajectory.time_points) - 3
        assert math.isclose(trajectory.knot_interval * spans, trajectory.duration, rel_tol=1e-5)
        half = bp.Trajectory(ur5e_robot, path, 0.5)
        # Many at once, on the device's threads: each as alone, an error in its place.
        timed = bp.time(device, [path, path, path[:3]], 0.5)
        assert isinstance(timed, tuple) and len(timed) == 3
        assert timed[0].duration == half.duration == timed[1].duration
        assert isinstance(timed[2], bp.InputError), timed[2]
        assert math.isclose(half.duration, 2 * trajectory.duration, rel_tol=1e-4)
        mid = trajectory.at(trajectory.duration / 2)
        assert np.any(mid.velocity != 0), "the state halfway is moving"


def test_results_answer_each_problem_in_its_place(ur5e_robot):
    device = bp.Device.cpu(ur5e_robot)
    worlds = device.upload([bp.World(), bp.World([TABLE])])
    targets = [bp.Pose((0.4, 0.2, 0.3), DOWN), bp.Pose((0.3, -0.3, 0.4), DOWN)]
    asked = [bp.IkProblem(1, targets[0]), bp.IkProblem(0, targets[1])]
    ik = bp.solve_ik(device, worlds, asked)
    assert all(solutions is not None for solutions in ik)
    problems = [
        bp.PlanProblem(p.world, ur5e_robot.default_q, solutions.best)
        for p, solutions in zip(asked, ik, strict=True)
    ]
    plans = bp.plan(device, worlds, problems)
    assert len(plans) == 2 and not any(isinstance(p, bp.PlanFailure) for p in plans)
    assert len(plans.seeds(0)) == 1
    assert len(bp.plan(device, worlds, problems, bp.PlanOptions(seeds=2)).seeds(0)) == 3
    for i in range(len(problems)):
        (searched,) = plans.seeds(i)
        assert isinstance(searched, bp.PlanSeed) and isinstance(plans[i], bp.Planned)
        np.testing.assert_array_equal(searched.path, plans[i].path)
        assert searched.valid and np.isfinite(searched.length) and searched.length > 0


def test_held_joints_stay_along_the_path(ur5e_robot):
    device = bp.Device.cpu(ur5e_robot)
    start = ur5e_robot.default_q
    goal = start.copy()
    goal[1:3] += (-1.0, 1.2)
    between = (ur5e_robot.ee_pose(start).position + ur5e_robot.ee_pose(goal).position) / 2
    worlds = device.upload([bp.World([TABLE, bp.Obstacle.cuboid(between, (0.05, 0.05, 0.05))])])
    free = bp.plan(device, worlds, [bp.PlanProblem(0, start, goal)])[0].path
    assert np.ptp(free[:, 0]) > 0.1, "around the box, a free plan turns the base"
    held = bp.plan(device, worlds, [bp.PlanProblem(0, start, goal, hold=[0])])[0].path
    assert np.all(held[:, 0] == start[0]), "a held base stays"


def test_a_start_in_collision_names_what_it_touches(ur5e_robot):
    device = bp.Device.cpu(ur5e_robot)
    block = bp.Obstacle.sphere(ur5e_robot.ee_pose(ur5e_robot.default_q).position, 0.1)
    worlds = device.upload([bp.World([TABLE, block])])
    goal = ur5e_robot.default_q.copy()
    goal[0] += 1.0
    plans = bp.plan(
        device, worlds, [bp.PlanProblem(0, ur5e_robot.default_q, goal)], bp.PlanOptions(seeds=2)
    )
    seeds = plans.seeds(0)
    assert len(seeds) == 3, "the searched and both optimization slots remain available"
    for seed in seeds:
        assert isinstance(seed, bp.PlanSeed) and seed.path is None, "a blocked start has no path"
        assert not seed.valid and seed.length == float("inf"), (
            "an untried seed has no finite length"
        )
    failure = plans[0]
    match failure:
        case bp.PlanFailure.StartCollides(
            contacts=[bp.Contact.World(part=bp.RobotPart.Link(name=link)) as contact, *_]
        ):
            assert link.startswith("wrist"), contact
        case other:
            pytest.fail(f"the start is in the block: {other!r}")
    assert contact.against == bp.WorldPart.Obstacle(1) and contact.distance < 0
    # In words, as Rust prints them: the nearest contact first.
    assert str(contact).startswith(f"{link} is "), str(contact)
    assert str(failure).startswith(f"the start collides: {contact}"), str(failure)
    assert str(contact.distance) == str(np.float32(contact.distance)), "f32 as written"
    backward = bp.plan(device, worlds, [bp.PlanProblem(0, goal, ur5e_robot.default_q)])[0]
    assert isinstance(backward, bp.PlanFailure.GoalCollides), backward


def test_unreachable_targets_say_so(ur5e_robot):
    device = bp.Device.cpu(ur5e_robot)
    worlds = device.upload([bp.World()])
    target = bp.Pose((3.0, 0.0, 0.3), DOWN)
    reach = ur5e_robot.hand_reach()
    assert reach.excludes(target) and reach.excludes_at(target, (0.0, 0.0, 0.1))
    problems = [bp.IkProblem(0, target)]
    result = bp.solve_ik(device, worlds, problems)
    failures = bp.ik_failures(device, worlds, problems, result)
    assert isinstance(failures, tuple) and isinstance(failures[0], bp.IkFailure.Unreachable)
    (hand,) = failures[0].hands
    assert hand.hand == 0 and hand.target == target and not hand.converged, hand
    # Within ten meters of the target, a seed reaches it.
    loose = bp.IkOptions(position_tolerance=10.0, rotation_tolerance=10.0)
    assert not reach.excludes(target, loose)
    collides = bp.ik_failures(device, worlds, problems, result, loose)[0]
    assert isinstance(collides, bp.IkFailure.Collides), collides


def test_a_pose_goal_ends_with_the_hand_at_the_pose(ur5e_robot):
    target = bp.Pose((0.4, 0.2, 0.3), DOWN)
    problem = bp.PlanProblem(0, ur5e_robot.default_q, target)
    assert problem.goal == (target,), "poses come back as one per hand"
    for device in devices(ur5e_robot):
        worlds = device.upload([bp.World([TABLE])])
        path = bp.plan(device, worlds, [problem])[0].path
        reached = ur5e_robot.ee_pose(path[-1])
        np.testing.assert_allclose(reached.position, target.position, atol=1.5e-3)
        assert same_rotation(reached.rotation, target.rotation), device


def test_goals_are_configurations_or_a_pose_per_hand(ur5e_robot):
    start = ur5e_robot.default_q
    target = bp.Pose((0.4, 0.2, 0.3), DOWN)
    joints = bp.PlanProblem(0, start, list(start))
    assert isinstance(joints.goal, np.ndarray) and np.array_equal(joints.goal, start)
    assert bp.PlanProblem(0, start, iter(start)).goal.shape == start.shape
    for strings in (["1.5", "2.5"], [b"1.5", b"2.5"]):
        assert bp.PlanProblem(0, start, strings).goal.tolist() == [1.5, 2.5]
    assert bp.PlanProblem(0, [0.0], 0.5).goal.tolist() == [0.5], "one joint's configuration"
    assert bp.PlanProblem(0, [0.0], np.float32(0.5)).goal.tolist() == [0.5]
    poses = bp.PlanProblem(0, start, [target])
    assert poses.goal == (target,) and poses.replace(goal=poses.goal).goal == (target,)
    assert bp.PlanProblem(0, start, (target, None)).goal == (target, None)
    with pytest.raises(TypeError):
        bp.PlanProblem(0, start, [target, 1.0])
    device = bp.Device.cpu(ur5e_robot)
    worlds = device.upload([bp.World()])
    with pytest.raises(bp.InputError, match=r"problem 0.*hands"):
        bp.plan(device, worlds, [bp.PlanProblem(0, start, (target, None))])


def test_a_hand_goes_through_its_stops_and_rests_at_each(ur5e_robot):
    start = ur5e_robot.default_q
    first, second = start.copy(), start.copy()
    first[0] += 0.6
    second[1] -= 0.4
    stops = [bp.Stop(first, 0.3), bp.Stop(second, dwell=0.2)]
    problem = bp.PlanProblem(0, start, iter([iter(stops)]))
    assert problem.goal == (tuple(stops),) and stops[0].path is None
    device = bp.Device.cpu(ur5e_robot)
    worlds = device.upload([bp.World()])
    plain = bp.PlanProblem(0, start, first)
    with pytest.raises(bp.InputError, match=r"problem 1.*dwell"):
        bp.plan(device, worlds, [plain, problem.replace(goal=[[stops[0].replace(dwell=-1.0)]])])
    with pytest.raises(bp.InputError, match=r"problem 1.*goal"):
        bp.plan(device, worlds, [problem, plain.replace(goal=[0.0])])
    alone = bp.plan(device, worlds, [bp.PlanProblem(0, start, first)])[0]
    assert not isinstance(alone, bp.PlanFailure), alone
    # The first leg as the caller had it planned, the second left to `plan`.
    given = [stops[0].replace(path=alone.path), stops[1]]
    for goal in ([stops], [given]):
        planned = bp.plan(device, worlds, [bp.PlanProblem(0, start, goal)])[0]
        assert not isinstance(planned, bp.PlanFailure), planned
        trajectory = planned.trajectory
        assert trajectory is not None, "stops come back as one timed schedule"
        np.testing.assert_allclose(trajectory.end, second, atol=1e-6)
        samples = trajectory.sample(200.0)
        resting = np.all(np.abs(samples.positions - first) < 1e-5, axis=1)
        assert resting.sum() / 200.0 >= 0.3 - 0.01, "the hand rests at its first stop"


def test_ik_takes_targets_as_a_plan_takes_its_goals_poses(ur5e_robot):
    left, right = bp.Pose((0.4, 0.2, 0.3), DOWN), bp.Pose((0.3, -0.3, 0.4), DOWN)
    goal = bp.PlanProblem(0, ur5e_robot.default_q, (left, right)).goal
    problem = bp.IkProblem(0, (left, right))  # was a TypeError
    assert problem.targets == goal and bp.IkProblem(0, targets=goal).targets == goal


def test_pose_goals_out_of_reach_say_so(ur5e_robot):
    device = bp.Device.cpu(ur5e_robot)
    worlds = device.upload([bp.World()])
    far = bp.PlanProblem(0, ur5e_robot.default_q, bp.Pose((3.0, 0.0, 0.3), DOWN))
    failure = bp.plan(device, worlds, [far])[0]
    assert isinstance(failure, bp.PlanFailure.GoalUnreachable)
    assert repr(failure).startswith("PlanFailure.GoalUnreachable(hands=(HandResidual(hand=0,")
    # The pose is 3 m out, past the UR5e's reach of under 1 m.
    (hand,) = failure.hands
    assert not hand.converged and hand.position_error > 1.5, hand


def test_errors_raise_their_kind():
    robot_path = ASSETS / "ur5e/ur_description/urdf/ur5e.urdf"
    with pytest.raises(bp.LoadError, match=r"missing\.urdf"):
        bp.Robot.load(robot_path.with_name("missing.urdf"))
    robot = bp.Robot.load(robot_path)
    device = bp.Device.cpu(robot)
    worlds = device.upload([bp.World()])
    with pytest.raises(bp.InputError, match="world 3"):
        bp.solve_ik(device, worlds, [bp.IkProblem(3, bp.Pose((0.4, 0.0, 0.3), DOWN))])
    assert issubclass(bp.InputError, bp.Error)
    with pytest.raises(bp.InputError):
        robot.ee_pose(robot.default_q, hand=1)
    with pytest.raises(IndexError):
        worlds[1]
    with pytest.raises(IndexError):
        worlds[-2]
    assert isinstance(worlds[-1], bp.World)
    plans = bp.plan(device, worlds, [bp.PlanProblem(0, robot.default_q, robot.default_q)])
    with pytest.raises(IndexError):
        plans[1]
    assert not isinstance(plans[-1], bp.PlanFailure), "counted from the end, as a sequence"


def reaches(robot: bp.Robot, n: int, seed: int = 3):
    """`n` random reaches, each with a 10 cm ball where the hand is halfway through it."""
    rng = np.random.default_rng(seed)
    q = rng.uniform(robot.lower, robot.upper, size=(2, n, robot.dof)).astype(np.float32)
    middles = [robot.ee_pose((a + b) / 2).position for a, b in zip(q[0], q[1], strict=True)]
    worlds = [bp.World([bp.Obstacle.sphere(m, 0.1)]) for m in middles]
    problems = [bp.PlanProblem(i, a, b) for i, (a, b) in enumerate(zip(q[0], q[1], strict=True))]
    return worlds, problems


def test_failures_say_which_step_stopped_them(tasks_robot):
    device = bp.Device.cpu(tasks_robot)
    scene, problems = reaches(tasks_robot, 64)
    worlds = device.upload(scene)
    no_samples = bp.PlanOptions(max_samples=0)
    planned = bp.plan(device, worlds, problems, no_samples)
    failures = [f for f in planned if isinstance(f, bp.PlanFailure)]
    ends = (bp.PlanFailure.StartCollides, bp.PlanFailure.GoalCollides)
    searched = [f for f in failures if not isinstance(f, ends)]
    assert searched and all(isinstance(f, bp.PlanFailure.NoPath) for f in searched), searched
    no_time = bp.PlanOptions(time_budget=0.0)
    failures = list(bp.plan(device, worlds, problems, no_time))
    assert all(isinstance(f, bp.PlanFailure.OutOfTime) for f in failures), failures


def test_a_folded_arm_names_both_links_it_folds_onto(ur5e_robot):
    device = bp.Device.cpu(ur5e_robot)
    folded = ur5e_robot.default_q.copy()
    folded[2] = 2.9
    worlds = device.upload([bp.World()])
    failure = bp.plan(device, worlds, [bp.PlanProblem(0, folded, ur5e_robot.default_q)])[0]
    contacts = failure.contacts
    pairs = [c.parts for c in contacts if isinstance(c, bp.Contact.SelfCollision)]
    link = bp.RobotPart.Link
    assert (link("upper_arm_link"), link("wrist_2_link")) in pairs, contacts
    assert all(c.distance < 0 for c in contacts), "a folded arm overlaps itself"


def test_ik_says_what_a_target_collides_with(ur5e_robot):
    device = bp.Device.cpu(ur5e_robot)
    target = bp.Pose((0.4, 0.2, 0.3), DOWN)
    worlds = device.upload([bp.World([bp.Obstacle.sphere(target.position, 0.05)])])
    problems = [bp.IkProblem(0, target)]
    failure = bp.ik_failures(device, worlds, problems, bp.solve_ik(device, worlds, problems))[0]
    assert isinstance(failure, bp.IkFailure.Collides)
    assert failure.contacts[0].against == bp.WorldPart.Obstacle(0)


def test_nearest_takes_the_successful_seed_closest_to_a_configuration(ur5e_robot):
    device = bp.Device.cpu(ur5e_robot)
    # A ball above the target, which every seed clears by its own distance.
    worlds = device.upload([bp.World([bp.Obstacle.sphere((0.4, 0.2, 0.6), 0.05)])])
    result = bp.solve_ik(device, worlds, [bp.IkProblem(0, bp.Pose((0.4, 0.2, 0.3), DOWN))])
    solutions = result[0]
    seeds = result.seeds(0)
    found = [s.q for s in seeds if s.success]
    assert len(found) > 1, "several seeds succeed, so nearest and best can differ"
    for toward in found:
        np.testing.assert_array_equal(solutions.nearest(toward), toward)
    clearance = np.array([s.world_clearance if s.success else -np.inf for s in seeds])
    assert np.sum(clearance == clearance.max()) == 1, "one seed is the clearest"
    clearest = np.argmax(clearance)
    np.testing.assert_array_equal(solutions.best, seeds[clearest].q)


def test_options_given_as_maps_reach_the_robot(ur5e_robot):
    pan = "shoulder_pan_joint"
    locked = bp.Robot.load(
        ASSETS / "ur5e/ur_description/urdf/ur5e.urdf", bp.RobotOptions(lock_joints={pan: 0.5})
    )
    assert locked.dof == 5 and pan not in locked.joint_names
    limited = bp.Robot.load(
        ASSETS / "ur5e/ur_description/urdf/ur5e.urdf",
        bp.RobotOptions(joint_limits={pan: bp.JointLimits(position=(-1.0, 1.0), velocity=0.5)}),
    )
    assert (limited.lower[0], limited.upper[0], limited.max_velocity[0]) == (-1.0, 1.0, 0.5)
    assert isinstance(limited.joint_names, tuple)
    rates = bp.RobotOptions(joint_limits={pan: bp.JointLimits(acceleration=3.0, jerk=30.0)})
    rated = bp.Robot.load(ASSETS / "ur5e/ur_description/urdf/ur5e.urdf", rates)
    assert (rated.max_acceleration[0], rated.max_jerk[0]) == (3.0, 30.0)

    # A joint to relock is locked with spheres fitted while it was free.
    free = ur5e_robot.collision_model
    path = ASSETS / "ur5e/ur_description/urdf/ur5e.urdf"
    held = bp.Robot.load(path, bp.RobotOptions(lock_joints={pan: 0.5}, collision_model=free))
    q = held.default_q
    moved = held.relock({pan: 1.0})
    before, after = held.link_pose(q, "tool0"), moved.link_pose(q, "tool0")
    assert np.linalg.norm(before.position - after.position) > 0.1, "the base turned"
    text = (ASSETS / "ur5e/ur_description/urdf/ur5e.urdf").read_text()
    # From text, `package://` meshes are found through `package_dirs`.
    options = bp.RobotOptions(lock_joints={pan: 0.5}, package_dirs=[ASSETS / "ur5e"])
    from_text = bp.Robot.from_urdf(text, options)
    assert from_text.dof == 5


TURNTABLE = """<robot name="turntable">
  <link name="base"/>
  <link name="table"><collision><origin xyz="0.2 0 0.05"/>
    <geometry><box size="0.4 0.06 0.06"/></geometry></collision></link>
  <link name="arm"><collision><origin xyz="0.1 0 0"/>
    <geometry><box size="0.2 0.05 0.05"/></geometry></collision></link>
  <joint name="turn" type="continuous"><parent link="base"/><child link="table"/>
    <origin xyz="0 0 0.1"/><axis xyz="0 0 1"/></joint>
  <joint name="shoulder" type="revolute"><parent link="table"/><child link="arm"/>
    <origin xyz="0.4 0 0.05"/><axis xyz="0 1 0"/>
    <limit lower="-1" upper="1" velocity="2" effort="1"/></joint>
</robot>"""


def test_robots_report_their_joints_reach_and_links(ur5e_robot):
    turntable = bp.Robot.from_urdf(TURNTABLE)
    assert turntable.name == "turntable" and ur5e_robot.name == "ur5e"
    assert turntable.continuous.tolist() == [True, False]
    q = ur5e_robot.default_q
    assert not ur5e_robot.continuous.any() and ur5e_robot.continuous.dtype == bool
    assert 1.0 < ur5e_robot.reach < 1.5, "the UR5e reaches about 1.3 m"
    assert ur5e_robot.hand_joints(0) == tuple(range(6))
    assert 0.0 < ur5e_robot.tip(0) < 0.1
    assert bp.Pose.IDENTITY.is_unit() and not bp.Pose(rotation=(0, 0, 0, 2)).is_unit()
    np.testing.assert_allclose(ur5e_robot.link_pose(q, "base_link").position, 0.0, atol=1e-6)
    tool, hand = ur5e_robot.link_pose(q, "tool0"), ur5e_robot.ee_pose(q)
    # The hand's spheres in its IK frame reach along its z axis as far as `tip` says, and placed by
    # the hand's pose they are spheres the robot has there.
    spheres = ur5e_robot.hand_spheres(0)
    assert spheres and isinstance(spheres[0], bp.HandSphere)
    assert max(s.center[2] + s.radius for s in spheres) == pytest.approx(ur5e_robot.tip(0))
    everywhere = ur5e_robot.spheres(q)
    for sphere in spheres:
        placed = hand.mul_pose(bp.Pose(sphere.center)).position
        gaps = np.abs(everywhere - [*placed, sphere.radius]).max(axis=1)
        assert gaps.min() < 1e-5, f"{sphere} is no sphere of the robot's"
    # What the hand holds is among them: a ball fixed to it adds its spheres, placed by the hand's
    # pose where the robot holding it has them.
    palm = ur5e_robot.hand_links(0)[0]
    ball = bp.Obstacle.sphere((0.0, 0.0, 0.05), 0.02)
    holding = ur5e_robot.attach(bp.AttachedObject("ball", palm, [ball]))
    held = holding.spheres(q)[len(everywhere) :]
    holds = holding.hand_spheres(0)
    assert len(held) > 0 and len(holds) == len(spheres) + len(held)
    placed = [[*hand.mul_pose(bp.Pose(s.center)).position, s.radius] for s in holds]
    for row in held:
        assert np.abs(np.array(placed) - row).max(axis=1).min() < 1e-5, f"{row} is no hand sphere"
    with pytest.raises(bp.InputError):
        ur5e_robot.hand_spheres(1)
    np.testing.assert_allclose(tool.position, hand.position, atol=1e-6)
    assert same_rotation(tool.rotation, hand.rotation)
    assert np.linalg.norm(ur5e_robot.link_pose(q, "wrist_1_link").position - hand.position) > 0.1
    assert ur5e_robot.link_pose(q, "no_such_link") is None


def test_two_arms_assemble_into_one_robot():
    panda = ASSETS / "franka/franka_panda.urdf"
    model = bp.CollisionModel.load(ASSETS / "franka/panda_collision.json")
    parts = [
        bp.Part(panda, "left_", bp.Pose((0.0, 0.35, 0.0))),
        bp.Part(panda, "right_", bp.Pose((0.0, -0.35, 0.0))),
    ]
    both = bp.CollisionModel.assemble([("left_", model), ["right_", model]])
    assert len(both.spheres) == 2 * len(model.spheres)
    assert all(link.startswith(("left_", "right_")) for link in both.spheres)
    for link, others in both.self_collision_ignore.items():
        side = link.split("_")[0]
        assert all(o.startswith(side + "_") for o in others), (link, others)
    fingers = {f"{p}panda_finger_joint{j}": 0.04 for p in ("left_", "right_") for j in (1, 2)}
    options = bp.RobotOptions(
        ee_links=["left_ee_link", "right_ee_link"], lock_joints=fingers, collision_model=both
    )
    robot = bp.Robot.assemble(parts, options)
    assert (robot.dof, robot.hands) == (14, 2) and robot.parts == tuple(parts)
    assert all(n.startswith(("left_", "right_")) for n in robot.joint_names)
    q = robot.default_q
    left, right = robot.ee_pose(q, 0), robot.ee_pose(q, 1)
    assert math.isclose(left.position[1] - right.position[1], 0.7, abs_tol=1e-5), (
        "bases 70 cm apart"
    )
    device = bp.Device.cpu(robot)
    worlds = device.upload([bp.World()])
    result = bp.solve_ik(device, worlds, [bp.IkProblem(0, targets=[left, right])])
    assert result[0] is not None, "both hands reach where they stand"

    with pytest.raises(bp.InputError, match="pair"):
        bp.CollisionModel.assemble([("left_", model, 1)])
    loaded = bp.Robot.load(panda, bp.RobotOptions(collision_model=model))
    assert loaded.parts == (bp.Part(panda),), "one part, unprefixed, at the origin"


def test_writing_and_gpus_fail_as_their_kinds(ur5e_robot, tmp_path):
    with pytest.raises(bp.WriteError):
        ur5e_robot.collision_model.save(tmp_path / "missing" / "model.json")
    with pytest.raises(bp.GpuError):
        bp.Device.gpu(ur5e_robot, name="no adapter has this name")
    assert bp.Device.cpu(ur5e_robot, threads=2).name.startswith("cpu")


def test_hands_name_their_links_and_fingers(tasks_robot):
    links, fingers = tasks_robot.hand_links(0), tasks_robot.finger_links(0)
    assert "panda_hand" in links and "panda_hand" not in fingers
    assert set(fingers) == {"panda_leftfinger", "panda_rightfinger"}
    assert set(fingers) < set(links)
    assert tasks_robot.ee_link(0) == "ee_link"
    assert list(tasks_robot.hand_chain(0)) == [f"panda_link{k}" for k in range(1, 8)]
    lower, upper = tasks_robot.bounds(0)
    assert (lower, upper) == pytest.approx((tasks_robot.lower[0], tasks_robot.upper[0]))
    assert tasks_robot.within(tasks_robot.default_q)
    assert not tasks_robot.within([upper + 0.1, *tasks_robot.default_q[1:]])


def test_collision_models_save_and_load(tasks_robot, tmp_path):
    model = tasks_robot.collision_model
    model.save(tmp_path / "model.json")
    loaded = bp.CollisionModel.load(tmp_path / "model.json")
    assert loaded == model and len(loaded.spheres) > 5
    # The same text without a file.
    text = model.to_json()
    assert text == (tmp_path / "model.json").read_text()
    assert bp.CollisionModel.from_json(text) == model
    with pytest.raises(bp.InputError, match="collision model"):
        bp.CollisionModel.from_json(text[: len(text) // 2])


def test_trajectories_start_moving_stop_and_cap_the_hand(ur5e_robot):
    device = bp.Device.cpu(ur5e_robot)
    worlds = device.upload([bp.World([TABLE])])
    start, goal = ur5e_robot.default_q, ur5e_robot.default_q.copy()
    goal[0] += 1.5
    velocity = np.zeros(ur5e_robot.dof, np.float32)
    velocity[0] = 0.3
    motion = bp.StartMotion(velocity, np.zeros_like(velocity))
    moving = bp.PlanProblem(0, start, goal, start_motion=motion)
    path = bp.plan(device, worlds, [moving])[0].path
    trajectory = bp.Trajectory(ur5e_robot, path, start=motion)
    np.testing.assert_allclose(trajectory.at(0.0).velocity, velocity, atol=1e-4)
    trajectory.check(ur5e_robot, bp.JointState(start, velocity))
    with pytest.raises(bp.UnsafeError):
        trajectory.check(ur5e_robot)  # it doesn't start at rest

    still = bp.Trajectory(
        ur5e_robot, bp.plan(device, worlds, [bp.PlanProblem(0, start, goal)])[0].path
    )
    t = still.duration / 3
    stopped = still.stop(ur5e_robot, t)
    np.testing.assert_allclose(stopped.start, still.at(t).position, atol=1e-5)
    stopped.check(ur5e_robot, still.at(t))
    assert still.sample(100.0).dt == 0.01
    # Many at once, each with its own start and speed scale.
    timed = bp.time(device, [path, still.control_points], [1.0, 0.5], start=[motion, None])
    assert timed[0].duration == trajectory.duration
    assert timed[1].duration == bp.Trajectory(ur5e_robot, still.control_points, 0.5).duration
    for keyword, what in (
        ("speed_scale", "speed scales"),
        ("start", "starts"),
        ("hand_speeds", "lists of hand speeds"),
        ("holding", "holds"),
    ):
        with pytest.raises(bp.InputError, match=f"0 {what} for 1 paths"):
            bp.time(device, [path], **{keyword: []})
    with pytest.raises(bp.InputError, match="1 speed scales for 2 paths"):
        bp.time(device, [path, path], speed_scale=[0.5])
    with pytest.raises(bp.InputError, match="1 starts for 2 paths"):
        bp.time(device, [path, path], start=[motion])

    slow = bp.Trajectory(ur5e_robot, still.control_points, hand_speeds=bp.HandSpeed(0, 0.05))
    assert slow.duration > 2 * still.duration, "a 5 cm/s cap slows a long reach"
    # The same cap near the goal alone: slower than none, far sooner than throughout; one cap or
    # a list of them, and many paths timed at once, each under its own.
    arrive = bp.Near(ur5e_robot.ee_pose(goal).position, 0.08)
    assert arrive.radius == pytest.approx(0.08)
    near = bp.HandSpeed(0, 0.05, near=arrive)
    assert near.near.point == pytest.approx(arrive.point) and slow.duration > 0
    arriving = bp.Trajectory(ur5e_robot, still.control_points, hand_speeds=[near])
    assert still.duration < arriving.duration < 0.7 * slow.duration
    timed = bp.time(
        device, [still.control_points] * 3, hand_speeds=[[], [near], near.replace(near=None)]
    )
    assert [t.duration for t in timed] == [still.duration, arriving.duration, slow.duration]
    with pytest.raises(bp.InputError):
        bp.time(device, [still.control_points] * 3, hand_speeds=[[near]])
    with pytest.raises(bp.InputError):
        bp.Trajectory(
            ur5e_robot,
            still.control_points,
            hand_speeds=bp.HandSpeed(0, 0.05, near=bp.Near(arrive.point, 0.0)),
        )
    wrist = start.copy()
    wrist[5] += 2.0
    turn = bp.plan(device, worlds, [bp.PlanProblem(0, start, wrist)])[0].path
    uncapped = bp.Trajectory(ur5e_robot, turn)
    turning = bp.HandSpeed(0, angular=0.2)
    capped = bp.Trajectory(ur5e_robot, turn, hand_speeds=turning)
    assert capped.duration > 2 * uncapped.duration, "0.2 rad/s slows two radians of the wrist"
    # A cap at a tool's tip, 30 cm out from the axis the wrist turns about, where the hand's
    # frame stands nearly still.
    at_hand = bp.Trajectory(ur5e_robot, turn, hand_speeds=bp.HandSpeed(0, 0.1))
    tip = bp.HandSpeed(0, 0.1, tool_offset=bp.Pose((0.3, 0.0, 0.0)))
    at_tip = bp.Trajectory(ur5e_robot, turn, hand_speeds=tip)
    assert at_tip.duration > 2 * at_hand.duration, "the tip sweeps faster than the hand moves"

    slowed = bp.Robot.load(
        ASSETS / "ur5e/ur_description/urdf/ur5e.urdf", bp.RobotOptions(velocity_scale=0.1)
    )
    with pytest.raises(bp.UnsafeError):
        still.check(slowed)


def test_a_table_up_to_the_shoulder_is_always_touched(ur5e_robot):
    # The shoulder turns about the base's axis at one height, so a table up to it touches it in
    # every configuration.
    floor = bp.Obstacle.cuboid((0.0, 0.0, 0.05), (1.0, 1.0, 0.07))
    world = bp.World([floor])
    world.add_always_touching(ur5e_robot)
    assert world[0].touch, "the shoulder's links touch the table"


def two_ur5e():
    """Two UR5e parts a meter apart, to fit spheres for."""
    path = ASSETS / "ur5e/ur_description/urdf/ur5e.urdf"
    return [bp.Part(path, "a_"), bp.Part(path, "b_", bp.Pose((0.0, 1.0, 0.0)))]


def targets(robot, problems):
    return [bp.IkProblem(p.world, robot.ee_pose(p.goal)) for p in problems]


def out_of_reach(problems):
    return [bp.IkProblem(p.world, bp.Pose((3.0, 0.0, 0.3))) for p in problems]


def failures_of(robot, device, worlds, problems):
    """`ik_failures` for targets no seed reaches, so it solves every one again."""
    far = out_of_reach(problems)
    result = bp.solve_ik(device, worlds, far)
    return lambda: bp.ik_failures(device, worlds, far, result)


def timings(robot, device, worlds, problems):
    """`time`, of the reaches' planned paths over and over."""
    planned = bp.plan(device, worlds, problems)
    paths = [p.path for p in planned if not isinstance(p, bp.PlanFailure)]
    return lambda: bp.time(device, paths * (6000 // len(paths)))


def tool_paths(robot, device, worlds, problems):
    """`follow`, 10 cm down from each reach's start."""
    paths = []
    for p in problems:
        hand = robot.ee_pose(p.start)
        down = bp.Pose(hand.position - np.array((0.0, 0.0, 0.1)), hand.rotation)
        paths.append(bp.ToolPath(p.world, p.start, [down]))
    return lambda: bp.follow(device, worlds, paths)


def picks(robot, device, _worlds, problems):
    """`pick`, of a box in front of the robot from each reach's start."""
    box = bp.Obstacle.cuboid((0.45, 0.2, 0.03), (0.02, 0.03, 0.03))
    worlds = device.upload([bp.World([box])])
    grasps = bp.grasps(box, gripper_of(robot))
    tasks = [bp.Pick(0, robot.default_q, 0, grasps) for _ in problems]
    return lambda: bp.pick(device, worlds, tasks)


def places(robot, device, _worlds, problems):
    """`place`, of a box held from above, from each reach's start."""
    box = bp.Obstacle.cuboid((0.0, 0.0, 0.0), (0.02, 0.03, 0.03))
    grasp = bp.grasps(box, gripper_of(robot))[0]
    held = bp.Held(0, box, grasp)
    worlds = device.upload([bp.World()])
    poses = bp.place_poses(box, bp.Pose((0.45, 0.0, 0.03)), 4)
    tasks = [bp.Place(0, robot.default_q, held, poses) for _ in problems]
    return lambda: bp.place(device, worlds, tasks)


def checking_tick(robot, device, _worlds, _problems):
    """A follower's tick on a sweep slowed to minutes, the rest of which it checks every ms."""
    slow = bp.Trajectory(robot, sweep(robot, device).control_points, 0.002)
    follower = bp.Follower(robot, 0, slow, 0.0, bp.FollowerOptions(check_every=0.001))
    free = device.upload([bp.World()])

    def tick():
        status = follower.tick(device, free, 0.0).status
        assert isinstance(status, bp.FollowStatus.Following), status

    return tick


# Each call, with enough reaches that it takes a while on two threads: per call, the reaches and
# what makes the call to time from them.
LONG_CALLS = {
    "place": (1024, places),
    "follow": (8000, tool_paths),
    "pick": (16, picks),
    "solve_ik": (2400, lambda r, d, w, p: lambda: bp.solve_ik(d, w, targets(r, p))),
    "plan": (4000, lambda r, d, w, p: lambda: bp.plan(d, w, p)),
    "time": (32, timings),
    "ik_failures": (1000, failures_of),
    "Robot.load": (1, lambda *_: lambda: [ur5e() for _ in range(3)]),
    "Robot.assemble": (1, lambda *_: lambda: bp.Robot.assemble(two_ur5e())),
    "Follower.tick": (1, checking_tick),
}


@pytest.mark.parametrize("call", LONG_CALLS)
def test_calls_let_other_threads_run(tasks_robot, call):
    # While a call works, the main thread runs: it resumes soon after the call begins and keeps
    # running through it. A call that held the interpreter would keep it waiting until the end.
    n, prepare = LONG_CALLS[call]
    device = bp.Device.cpu(tasks_robot, threads=2)
    scene, problems = reaches(tasks_robot, n)
    worlds = device.upload(scene)
    run = prepare(tasks_robot, device, worlds, problems)
    started, done = threading.Event(), threading.Event()
    began, took = [], []

    def work():
        # A call that raises ends the loop below too, and fails the test after it.
        began.append(time.perf_counter())
        started.set()
        try:
            run()
            took.append(time.perf_counter() - began[0])
        except Exception as e:  # noqa: BLE001 (raised again after the loop, in the test)
            took.append(e)
        finally:
            done.set()

    worker = threading.Thread(target=work)
    worker.start()
    started.wait()
    first = last = time.perf_counter()
    while not done.is_set():
        last = time.perf_counter()
    worker.join()
    if isinstance(took[0], Exception):
        raise took[0]
    assert took[0] > 0.1, f"{call} is long enough to tell: {took[0]:.3f} s"
    assert first - began[0] < took[0] / 4, "the main thread resumed while the call ran"
    assert last - first > took[0] / 2, "and kept running through it"


def test_a_start_a_hair_past_a_limit_is_clamped_onto_it_and_starts_the_path(tasks_robot):
    corrected = tasks_robot.default_q.copy()
    corrected[0] = tasks_robot.upper[0]
    measured = corrected.copy()
    measured[0] = np.nextafter(corrected[0], np.float32(math.inf))
    assert measured[0] > corrected[0], "the input must be outside its limit"
    goal = corrected.copy()
    goal[0] -= 0.1
    problem = bp.PlanProblem(0, measured, goal)
    strict = tasks_panda(limit_tolerance=0.0)
    for device, strict_device in zip(devices(tasks_robot), devices(strict), strict=True):
        worlds = device.upload([bp.World()])
        with pytest.raises(bp.InputError, match="start"):
            bp.plan(strict_device, strict_device.upload([bp.World()]), [problem])
        result = bp.plan(device, worlds, [problem])
        manual = bp.plan(device, worlds, [bp.PlanProblem(0, corrected, goal)])
        assert not isinstance(result[0], bp.PlanFailure), result[0]
        np.testing.assert_array_equal(result[0].path, manual[0].path)
        np.testing.assert_array_equal(result[0].path[0], corrected)
        np.testing.assert_array_equal(problem.start, measured)


def test_transformed_guarded_clearance_for_held_and_pose_tolerance(tasks_robot):
    # Obstacle.transformed composes local offsets instead of overwriting them like placed().
    local = bp.Pose((0.1, -0.05, 0.02), (0.0, 0.0, math.sin(0.3), math.cos(0.3)))
    body = bp.Pose((0.4, 0.2, 0.3), (0.0, math.sin(0.2), 0.0, math.cos(0.2)))
    cyl = bp.Obstacle.cylinder((0.0, 0.0, 0.0), 0.02, 0.05).placed(local)
    moved = cyl.transformed(body)
    expected = body.mul_pose(local)
    np.testing.assert_allclose(moved.pose.position, expected.position, atol=1e-5)

    # Guarded clearance allows sliding while blocking plunging.
    q = tasks_robot.default_q
    hand = tasks_robot.ee_pose(q, 0)
    tip_z = min(
        float(hand.mul_pose(bp.Pose(s.center)).position[2] - s.radius)
        for s in tasks_robot.hand_spheres(0)
    )
    table = bp.Obstacle.cuboid(
        (float(hand.position[0]), float(hand.position[1]), tip_z + 0.005 - 0.02),
        (0.12, 0.18, 0.02),
    )
    links = tasks_robot.hand_links(0)
    w_slide = bp.World([table.replace(touch=[bp.Touch(links, clearance=-0.012)])])
    assert w_slide[0].touch[0].clearance == pytest.approx(-0.012)
    device = bp.Device.cpu(tasks_robot)
    worlds = device.upload([w_slide])
    across = bp.Pose(hand.position + np.array([0.0, 0.06, 0.0]), hand.rotation)
    plunge = bp.Pose(hand.position - np.array([0.0, 0.0, 0.03]), hand.rotation)
    res = bp.follow(
        device,
        worlds,
        [bp.ToolPath(0, q, [across]), bp.ToolPath(0, q, [plunge])],
    )
    assert res[0].fraction == 1.0
    assert res[1].fraction < 1.0 and isinstance(res[1].stopped, bp.ToolPathStop.Collision)

    # Held-object / custom TCP offset targeting in follow, solve_ik and plan.
    mug = bp.Obstacle.cylinder((0.0, 0.0, 0.0), 0.03, 0.05)
    held = bp.Held(0, mug, bp.Pose((0.03, 0.0, 0.0)))
    spout = bp.Pose((-0.03, 0.0, 0.04))
    spout_start = held.object_pose(tasks_robot, q).mul_pose(spout)
    tilt = bp.Pose((0.0, 0.0, 0.0), (math.sin(0.3), 0.0, 0.0, math.cos(0.3)))
    pour_end = bp.Pose(spout_start.position, tilt.mul_pose(spout_start).rotation)
    empty = device.upload([bp.World()])
    followed = bp.follow(
        device,
        empty,
        [
            bp.ToolPath(
                0,
                q,
                [pour_end],
                holding=[held],
                tool_offset=held.offset_in_hand(spout),
            )
        ],
    )
    assert followed[0].fraction == 1.0, followed[0].stopped
    goal_spout = bp.Pose(spout_start.position + np.array([0.04, 0.05, -0.04]), spout_start.rotation)
    ik = bp.solve_ik(
        device,
        empty,
        [bp.IkProblem(0, goal_spout, holding=[held], tool_offsets=[held.offset_in_hand(spout)])],
    )
    assert ik[0] is not None
    reached = held.object_pose(tasks_robot, ik[0].best).mul_pose(spout)
    np.testing.assert_allclose(reached.position, goal_spout.position, atol=2e-3)
    planned = bp.plan(
        device,
        empty,
        [
            bp.PlanProblem(
                0, q, goal_spout, holding=[held], tool_offsets=[held.offset_in_hand(spout)]
            )
        ],
    )
    assert not isinstance(planned[0], bp.PlanFailure), planned[0]

    # Partial-DoF PoseTolerance.axis_aligned completes near a wrist limit.
    q_lim = q.copy()
    q_lim[6] = tasks_robot.upper[6] - 0.01
    h0 = tasks_robot.ee_pose(q_lim, 0)
    spin = bp.Pose((0.0, 0.0, 0.0), (0.0, 0.0, math.sin(0.9), math.cos(0.9)))
    down = bp.Pose(h0.position - np.array([0.0, 0.0, 0.1]), h0.mul_pose(spin).rotation)
    tol_res = bp.follow(
        device,
        empty,
        [
            bp.ToolPath(0, q_lim, [down], hold=[4]),
            bp.ToolPath(
                0,
                q_lim,
                [down],
                hold=[4],
                tolerance=bp.PoseTolerance.axis_aligned(0.001, 0.01),
            ),
        ],
    )
    assert tol_res[0].fraction < 1.0
    assert tol_res[1].fraction == 1.0


def test_simultaneous_multi_hand_follow():
    urdf = ASSETS / "franka/franka_panda.urdf"
    model = bp.CollisionModel.load(ASSETS / "franka/panda_collision.json")
    parts = [
        bp.Part(urdf, "left_", bp.Pose((0.0, 0.4, 0.0))),
        bp.Part(urdf, "right_", bp.Pose((0.0, -0.4, 0.0))),
    ]
    ready = {
        f"{side}panda_joint{j}": v
        for side in ("left_", "right_")
        for j, v in ((2, -0.785), (4, -2.356), (6, 1.571), (7, 0.785))
    }
    lock = {f"{side}panda_finger_joint{j}": 0.04 for side in ("left_", "right_") for j in (1, 2)}
    robot = bp.Robot.assemble(
        parts,
        bp.RobotOptions(
            ee_links=["left_ee_link", "right_ee_link"],
            default_q=ready,
            lock_joints=lock,
            collision_model=bp.CollisionModel.assemble([("left_", model), ("right_", model)]),
        ),
    )
    q = robot.default_q
    l0, r0 = robot.ee_pose(q, 0), robot.ee_pose(q, 1)
    l1 = bp.Pose(l0.position + np.array([0.05, 0.04, -0.04]), l0.rotation)
    r1 = bp.Pose(r0.position + np.array([0.05, -0.04, 0.04]), r0.rotation)
    device = bp.Device.cpu(robot)
    worlds = device.upload([bp.World()])
    path = bp.ToolPath(0, q, [l1], hand=0, also=[bp.HandPath(1, [r1])])
    res = bp.follow(device, worlds, [path])[0]
    assert res.fraction == 1.0, res.stopped
    end = res.path[-1]
    np.testing.assert_allclose(robot.ee_pose(end, 0).position, l1.position, atol=1e-3)
    np.testing.assert_allclose(robot.ee_pose(end, 1).position, r1.position, atol=1e-3)

    # Hold both arms still and move only one requested tool feature. Its offset is in the
    # hand frame, so measuring at the bare hand reports a spurious error on the stationary arm.
    offset = bp.Pose([0.03, 0.01, -0.02])
    starts = [h.mul_pose(offset) for h in (l0, r0)]
    for moving in (1, 0):
        goals = list(starts)
        goals[moving] = bp.Pose(
            np.add(goals[moving].position, (0.03, 0, 0)), goals[moving].rotation
        )
        path = bp.ToolPath(
            0,
            q,
            [starts[0], goals[0]],
            tool_offset=offset,
            hold=list(range(robot.dof)),
            also=[bp.HandPath(1, [starts[1], goals[1]], tool_offset=offset)],
        )
        stop = bp.follow(device, worlds, [path])[0].stopped
        assert isinstance(stop, bp.ToolPathStop.Unreachable)
        assert stop.at.position[1] == pytest.approx(starts[moving].position[1])
        assert stop.waypoint == 1
        assert [h.hand for h in stop.hands] == [0, 1]
        for h in stop.hands:
            assert h.converged == (h.hand != moving)
            error = np.linalg.norm(h.target.position - starts[h.hand].position)
            assert h.position_error == pytest.approx(error, abs=1e-6)
            assert h.rotation_error < 1e-4
        assert stop.hands[moving].position_error > 0.001

    untracked = bp.ToolPathStop.Unreachable(l0)
    assert untracked.at == l0 and untracked.waypoint is None and untracked.hands == ()
