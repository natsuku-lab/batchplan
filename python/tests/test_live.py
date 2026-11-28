"""Live motion through the package: a follower and servo steps, as `tests/live.rs` runs them."""

import itertools
import math

import numpy as np
import pytest

import batchplan as bp
from conftest import box_at, devices, sweep

DT = 0.02
ENDS = (bp.FollowStatus.Arrived, bp.FollowStatus.Blocked)


def clear(device, worlds, q) -> bool:
    """Whether configuration `q` touches nothing in world 0 of `worlds`."""
    return device.contacts(worlds, [0], [q], 0.0)[0] == ()


def clear_along(device, worlds, trajectory) -> bool:
    """Whether every state of `trajectory`, a hundredth of a second apart, is clear."""
    times = np.linspace(0.0, trajectory.duration, math.ceil(trajectory.duration / 0.01) + 1)
    q = [trajectory.at(t).position for t in times]
    return all(c == () for c in device.contacts(worlds, [0] * len(q), q, 0.0))


def follow(follower, device, worlds_at, duration):
    """Ticks `follower` every `DT` until it arrives or is blocked: each tick's time and result."""
    ticks, t = [], 0.0
    while t < 4 * duration:
        tick = follower.tick(device, worlds_at(t), t)
        ticks.append((t, tick))
        if isinstance(tick.status, ENDS):
            break
        t += DT
    return ticks


def test_a_follower_in_an_unchanged_world_commands_its_trajectory(tasks_robot):
    device = bp.Device.cpu(tasks_robot)
    worlds = device.upload([bp.World()])
    trajectory = sweep(tasks_robot, device)
    follower = bp.Follower(tasks_robot, 0, trajectory, 0.0)
    ticks = follow(follower, device, lambda _: worlds, trajectory.duration)
    statuses = [tick.status for _, tick in ticks]
    assert isinstance(statuses[-1], bp.FollowStatus.Arrived), statuses[-1]
    assert all(isinstance(s, bp.FollowStatus.Following) for s in statuses[:-1]), statuses
    assert ticks[-1][0] >= trajectory.duration, "it arrives at the trajectory's end"
    for t, tick in ticks:
        expected = trajectory.at(t)
        np.testing.assert_allclose(tick.state.position, expected.position, atol=1e-6)
        np.testing.assert_allclose(tick.state.velocity, expected.velocity, atol=1e-5)
    assert follower.began == 0.0


def test_a_box_moved_into_its_way_is_replanned_around(tasks_robot):
    device = bp.Device.cpu(tasks_robot)
    first = sweep(tasks_robot, device)
    duration = first.duration
    free = device.upload([bp.World()])
    boxed = device.upload([bp.World([box_at(tasks_robot, first, 0.6 * duration)])])
    assert not clear(device, boxed, first.at(0.6 * duration).position), "the box blocks the path"
    budget = bp.FollowerOptions().budget
    follower = bp.Follower(tasks_robot, 0, first, 0.0)
    ticks, t, replanned = [], 0.0, None
    while t < 4 * duration:
        worlds = boxed if t >= 0.3 * duration else free
        before, began = follower.trajectory, follower.began
        tick = follower.tick(device, worlds, t)
        assert clear(device, worlds, tick.state.position), (t, tick.status)
        if isinstance(tick.status, bp.FollowStatus.Replanned):
            at = tick.status.at
            assert abs(at - (t + budget)) < 1e-4, "it takes over a budget after the tick"
            assert np.array_equal(follower.trajectory.control_points, before.control_points), (
                "the old trajectory runs until the takeover"
            )
            replanned = (before, began, at, tick.status.trajectory)
        ticks.append(tick)
        if isinstance(tick.status, ENDS):
            break
        t += DT
    assert isinstance(ticks[-1].status, bp.FollowStatus.Arrived), ticks[-1].status
    assert replanned is not None, "the box made it replan"
    old, began, at, handed = replanned
    # The replan handed over takes over, from the state the old trajectory reaches then.
    new = follower.trajectory
    assert np.array_equal(new.control_points, handed.control_points)
    assert abs(follower.began - at) < 1e-6
    was, now = old.at(at - began), new.at(0.0)
    np.testing.assert_allclose(was.position, now.position, atol=1e-4)
    np.testing.assert_allclose(was.velocity, now.velocity, atol=1e-2)


def test_a_wall_over_the_goal_stops_it_at_rest_naming_the_wall(tasks_robot):
    device = bp.Device.cpu(tasks_robot)
    first = sweep(tasks_robot, device)
    duration = first.duration
    free = device.upload([bp.World()])
    # Over where the sweep ends: no replan reaches a goal inside it.
    walled = device.upload([bp.World([box_at(tasks_robot, first, duration)])])
    follower = bp.Follower(tasks_robot, 0, first, 0.0)
    ticks = follow(follower, device, lambda t: walled if t >= 0.2 * duration else free, duration)
    for t, tick in ticks:
        assert clear(device, walled, tick.state.position), (t, tick.status)
    statuses = [tick.status for _, tick in ticks]
    stops = [s for s in statuses if isinstance(s, bp.FollowStatus.Stopping)]
    assert stops, statuses
    for s in stops:
        assert s.contacts, "a stop names what it is for"
        for c in s.contacts:
            assert isinstance(c, bp.Contact.World) and c.obstacle == 0 and c.distance <= 0, c
    assert isinstance(statuses[-1], bp.FollowStatus.Blocked), statuses[-1]
    np.testing.assert_allclose(ticks[-1][1].state.velocity, 0.0, atol=1e-4)


ROD = bp.Held(0, bp.Obstacle.cuboid((0.0, 0.0, 0.0), (0.02, 0.02, 0.12)), bp.Pose((0, 0, -0.12)))


def test_a_follower_holding_a_rod_replans_it_clear(tasks_robot):
    for device in devices(tasks_robot):
        replans_the_rod_around_a_box(tasks_robot, device)


def replans_the_rod_around_a_box(robot, device):
    """A follower carrying `ROD` replans around a box only the rod would hit, the rod clear."""
    carry = sweep(robot, device, holding=ROD)
    duration = carry.duration
    # A box at the rod's far end, 21 cm out of the hand, where the sweep has it at 0.6 of its
    # duration: in the rod's way and clear of the arm.
    hand = robot.ee_pose(carry.at(0.6 * duration).position)
    tip = hand.mul_pose(bp.Pose((0.0, 0.0, 0.21))).position
    free = device.upload([bp.World()])
    blocked = device.upload([bp.World([bp.Obstacle.cuboid(tip, (0.03, 0.03, 0.03))])])
    holder = device.with_robot(robot.attach(ROD.attachment(robot)))
    assert clear_along(device, blocked, carry), device
    assert not clear_along(holder, blocked, carry), device
    follower = bp.Follower(robot, 0, carry, 0.0, bp.FollowerOptions(holding=ROD))

    def worlds_at(t):
        return blocked if t >= 0.3 * duration else free

    ticks = follow(follower, device, worlds_at, duration)
    for t, tick in ticks:
        assert clear(holder, worlds_at(t), tick.state.position), (device, t, tick.status)
        if isinstance(tick.status, bp.FollowStatus.Replanned):
            assert clear_along(holder, blocked, tick.status.trajectory), device
    statuses = [tick.status for _, tick in ticks]
    assert any(isinstance(s, bp.FollowStatus.Replanned) for s in statuses), statuses
    assert isinstance(statuses[-1], bp.FollowStatus.Arrived), (device, statuses[-1])


def test_a_robot_held_back_is_followed_from_where_it_is_measured(tasks_robot):
    device = bp.Device.cpu(tasks_robot)
    worlds = device.upload([bp.World()])
    first = sweep(tasks_robot, device)
    duration = first.duration
    follower = bp.Follower(tasks_robot, 0, first, 0.0)
    t = 0.4 * duration
    # A servo a little short of its command: the trajectory goes on as it was.
    commanded = first.at(t)
    short = commanded.replace(position=commanded.position - np.eye(7)[0] * 0.1)
    tick = follower.tick(device, worlds, t, short)
    assert isinstance(tick.status, bp.FollowStatus.Following), tick.status
    assert tick.state == commanded
    # Held back where it was a third of the way earlier: a new trajectory from there, now.
    held = first.at(0.1 * duration)
    tick = follower.tick(device, worlds, t, held)
    assert isinstance(tick.status, bp.FollowStatus.Reanchored), tick.status
    farthest = np.max(np.abs(held.position - commanded.position))
    assert abs(tick.status.off - farthest) < 1e-5 and tick.status.off > 0.2, tick.status
    np.testing.assert_allclose(tick.state.position, held.position, atol=1e-5)
    assert abs(follower.began - t) < 1e-6, (follower.began, t)
    ticks = follow(follower, device, lambda _: worlds, 2 * duration)
    assert isinstance(ticks[-1][1].status, bp.FollowStatus.Arrived), ticks[-1][1].status


def test_a_motion_too_near_its_end_to_stop_names_what_it_collides_with(tasks_robot):
    for device in devices(tasks_robot):
        # At full speed, 0.2 s from the end, with a box over the hand at the goal: the path ends
        # sooner than any stop would, so it runs to its end, into the box.
        first = bp.Trajectory(tasks_robot, sweep(tasks_robot, device).control_points, 1.0)
        duration = first.duration
        follower = bp.Follower(tasks_robot, 0, first, 0.0)
        worlds = device.upload([bp.World([box_at(tasks_robot, first, duration)])])
        status = follower.tick(device, worlds, duration - 0.2).status
        assert isinstance(status, bp.FollowStatus.Collides), (device, status)
        # When the robot meets the box: already, at the tick, or before the path ends.
        assert duration - 0.2 - 1e-5 <= status.at <= duration + 1e-5, (status.at, duration)
        assert status.contacts, status
        for c in status.contacts:
            assert isinstance(c, bp.Contact.World) and c.obstacle == 0 and c.distance <= 0, c


def test_a_detour_takes_up_its_then_from_rest(tasks_robot):
    device = bp.Device.cpu(tasks_robot)
    free = device.upload([bp.World()])
    first = sweep(tasks_robot, device)
    duration = first.duration
    back = bp.plan(device, free, [bp.PlanProblem(0, first.end, tasks_robot.default_q)]).best(0)
    then = bp.Trajectory(tasks_robot, back, 0.5)
    boxed = device.upload([bp.World([box_at(tasks_robot, first, 0.6 * duration)])])
    options = bp.FollowerOptions(detour=bp.Detour(0.0, duration, then))
    follower = bp.Follower(tasks_robot, 0, first, 0.0, options)
    ticks = follow(
        follower,
        device,
        lambda t: boxed if t >= 0.3 * duration else free,
        duration + then.duration,
    )
    statuses = [tick.status for _, tick in ticks]
    kinds = [type(s).__name__ for s in statuses]
    runs = [k for i, k in enumerate(kinds) if i == 0 or k != kinds[i - 1]]
    assert runs == ["Following", "Replanned", "Following", "Resumed", "Following", "Arrived"], runs
    resumes = [(t, tick.status) for t, tick in ticks]
    at, resumed = next((t, s) for t, s in resumes if isinstance(s, bp.FollowStatus.Resumed))
    assert np.array_equal(resumed.trajectory.control_points, then.control_points)
    assert abs(resumed.at - at) < 1e-6, "it takes over at once, without a lead"
    assert np.array_equal(follower.trajectory.control_points, then.control_points)
    assert follower.began == resumed.at


def servo_until(device, worlds, start, target, steps, options=None):
    """Servo steps from `start` toward `target` until it arrives or rests, at most `steps`.

    The states commanded, from `start` on, and the steps.
    """
    state = bp.JointState(start)
    states, steps_taken, still = [state], [], 0
    for _ in range(steps):
        step = bp.servo(device, worlds, 0, state, target, options)
        state = step.state
        states.append(state)
        steps_taken.append(step)
        still = 0 if np.any(np.abs(state.velocity) > 1e-4) else still + 1
        if isinstance(step.status, bp.ServoStatus.Arrived) or still > 50:
            break
    return states, steps_taken


def within_limits(robot, states, dt):
    """Every step keeps the ranges and the velocity, acceleration and jerk limits."""
    v_max, a_max, j_max = robot.max_velocity, robot.max_acceleration, robot.max_jerk
    for k, (a, b) in enumerate(itertools.pairwise(states)):
        assert np.all((robot.lower <= b.position) & (b.position <= robot.upper)), k
        assert np.all(np.abs(b.velocity) <= v_max * 1.0001), k
        change = (b.velocity - a.velocity) / dt
        assert np.all(np.abs(change - b.acceleration) <= 1e-3 * a_max), (k, change)
        assert np.all(np.abs(b.acceleration) <= a_max * 1.0001), k
        assert np.all(np.abs((b.acceleration - a.acceleration) / dt) <= j_max * 1.0001), k


def turned(rotation, angle):
    """`rotation` turned by `angle` about its own z axis."""
    about_z = (0.0, 0.0, math.sin(angle / 2), math.cos(angle / 2))
    return bp.Pose(rotation=rotation).mul_pose(bp.Pose(rotation=about_z)).rotation


def test_servo_reaches_a_free_target_within_the_limits(tasks_robot):
    device = bp.Device.cpu(tasks_robot)
    worlds = device.upload([bp.World()])
    start = tasks_robot.default_q
    hand = tasks_robot.ee_pose(start)
    target = bp.Pose(hand.position + np.array((0.06, -0.05, -0.04)), turned(hand.rotation, 0.2))
    states, steps = servo_until(device, worlds, start, target, 4000)
    assert isinstance(steps[-1].status, bp.ServoStatus.Arrived), steps[-1]
    assert all(s.contacts == () for s in steps), "nothing to slow for"
    reached = tasks_robot.ee_pose(states[-1].position)
    assert np.linalg.norm(reached.position - target.position) < 1e-3
    within_limits(tasks_robot, states, bp.ServoOptions().dt)


def test_servo_halts_before_a_wall_without_entering_it(tasks_robot):
    device = bp.Device.cpu(tasks_robot)
    start = tasks_robot.default_q
    hand = tasks_robot.ee_pose(start)
    target = bp.Pose(hand.position + np.array((0.4, 0.0, 0.0)), hand.rotation)
    wall = bp.Obstacle.cuboid(hand.position + np.array((0.25, 0.0, 0.0)), (0.01, 0.12, 0.12))
    worlds = device.upload([bp.World([wall])])
    assert device.evaluate(worlds, [0], [start]).world_clearance[0] > 0.05, "it starts clear"
    states, steps = servo_until(device, worlds, start, target, 3000)
    statuses = [s.status for s in steps]
    assert isinstance(statuses[-1], bp.ServoStatus.Halted), statuses[-1]
    options = bp.ServoOptions()
    slowing = [s for s in statuses if isinstance(s, bp.ServoStatus.Slowing)]
    assert slowing, "it slows before it halts"
    for s in slowing:
        assert options.halt_within < s.clearance < options.slow_within, s
    assert 0 < statuses[-1].clearance < options.slow_within, "it halts short of the wall"
    halted = next(k for k, s in enumerate(statuses) if isinstance(s, bp.ServoStatus.Halted))
    assert not any(isinstance(s, bp.ServoStatus.Normal) for s in statuses[halted:])
    assert all(clear(device, worlds, s.position) for s in states), "no step enters the wall"
    reached = tasks_robot.ee_pose(states[-1].position).position
    assert reached[0] > hand.position[0] + 0.03, "it moved toward the wall"
    # Each step that slows or halts names the wall, nearest first; no other step names anything.
    for step in steps:
        if isinstance(step.status, (bp.ServoStatus.Slowing, bp.ServoStatus.Halted)):
            first = step.contacts[0]
            assert isinstance(first, bp.Contact.World) and first.obstacle == 0, step
            assert first.link.startswith("panda_") and first.distance < options.slow_within, step
        else:
            assert step.contacts == (), step
    within_limits(tasks_robot, states, bp.ServoOptions().dt)


def test_servo_brakes_a_joint_before_the_end_of_its_range(tasks_robot):
    device = bp.Device.cpu(tasks_robot)
    worlds = device.upload([bp.World()])
    start = tasks_robot.default_q
    hand = tasks_robot.ee_pose(start)
    # Three radians about the hand's own axis: past the end of the last joint's range.
    target = bp.Pose(hand.position, turned(hand.rotation, 3.0))
    states, _ = servo_until(device, worlds, start, target, 1500)
    last = states[-1].position
    ends = np.minimum(tasks_robot.upper - last, last - tasks_robot.lower)
    assert np.any(ends < 0.05), "a joint reaches the end of its range"
    within_limits(tasks_robot, states, bp.ServoOptions().dt)


def test_servo_toward_a_target_out_of_reach_stalls(tasks_robot):
    device = bp.Device.cpu(tasks_robot)
    worlds = device.upload([bp.World()])
    start = tasks_robot.default_q
    hand = tasks_robot.ee_pose(start)
    target = bp.Pose(hand.position + np.array((1.5, 0.0, 0.0)), hand.rotation)
    errors, statuses, state = [], [], bp.JointState(start)
    states = [state]
    for _ in range(2000):
        step = bp.servo(device, worlds, 0, state, target)
        errors.append(step.error)
        statuses.append(step.status)
        state = step.state
        states.append(state)
    # Normal while its joints can bring the hand nearer, then stalled from the step they cannot.
    stalled = next(k for k, s in enumerate(statuses) if isinstance(s, bp.ServoStatus.Stalled))
    assert all(isinstance(s, bp.ServoStatus.Normal) for s in statuses[:stalled]), statuses
    assert all(isinstance(s, bp.ServoStatus.Stalled) for s in statuses[stalled:]), statuses
    assert errors[-1] < errors[0] - 0.2, "it reached toward the target"
    assert errors[-1] > 0.5, "and stays far short of it"
    within_limits(tasks_robot, states, bp.ServoOptions().dt)


def fields(cls) -> set[str]:
    """The names of a class's properties."""
    return {n for n, v in vars(cls).items() if type(v).__name__ == "getset_descriptor"}


def test_live_options_round_trip_every_field(tasks_robot):
    device = bp.Device.cpu(tasks_robot)
    trajectory = sweep(tasks_robot, device)
    follower = bp.FollowerOptions()
    assert (follower.budget, follower.lead, follower.check_every) == (0.05, 0.0, 0.02)
    assert (follower.tolerance, follower.replan) == (0.2, True)
    assert (follower.constraints, follower.holding, follower.detour) == ((), None, None)
    servo = bp.ServoOptions()
    assert (servo.hand, servo.dt, servo.gain, servo.linear, servo.angular) == (0, 0.01, 4, 0.1, 0.5)
    assert (servo.slow_within, servo.halt_within, servo.damping) == (0.02, 0.002, 0.05)
    detour = bp.Detour(0.5, 1.0, trajectory)
    assert (detour.from_, detour.until) == (0.5, 1.0)
    changes = {
        bp.FollowerOptions: {
            "budget": 0.1,
            "lead": 0.03,
            "check_every": 0.01,
            "plan": bp.PlanOptions(seeds=2),
            "constraints": (bp.HandConstraint(0, bp.Pose(), tilt=0.2),),
            "holding": ROD,
            "tolerance": 0.3,
            "replan": False,
            "detour": detour,
        },
        bp.ServoOptions: {
            "hand": 1,
            "dt": 0.002,
            "gain": 2.0,
            "linear": 0.2,
            "angular": 0.25,
            "slow_within": 0.03,
            "halt_within": 0.004,
            "damping": 0.1,
        },
        bp.Detour: {
            "from_": 0.25,
            "until": 0.75,
            "then": bp.Trajectory(tasks_robot, trajectory.control_points, 0.25),
        },
    }
    values = {bp.FollowerOptions: follower, bp.ServoOptions: servo, bp.Detour: detour}
    for cls, fields_changed in changes.items():
        assert set(fields_changed) == fields(cls), cls
        for name, value in fields_changed.items():
            changed = values[cls].replace(**{name: value})
            assert repr(getattr(changed, name)) == repr(value), (cls, name)
            assert repr(getattr(values[cls], name)) != repr(value), "the original is unchanged"
        if cls is not bp.Detour:
            assert repr(cls(**fields_changed)) == repr(values[cls].replace(**fields_changed))


def test_bad_live_inputs_are_input_errors(tasks_robot):
    device = bp.Device.cpu(tasks_robot)
    worlds = device.upload([bp.World()])
    trajectory = sweep(tasks_robot, device)

    def follower(**changes):
        return bp.Follower(tasks_robot, 0, trajectory, 0.0, bp.FollowerOptions(**changes))

    for changes in ({"check_every": 1e-8}, {"check_every": math.inf}, {"lead": -0.01}):
        with pytest.raises(bp.InputError, match="checks at least 1 ms apart"):
            follower(**changes)
    with pytest.raises(bp.InputError, match="positive tolerance"):
        follower(tolerance=0.0)
    with pytest.raises(bp.InputError, match="resolution"):
        follower(plan=bp.PlanOptions(rrt=bp.RrtOptions(resolution=0.0)))
    detour = bp.Detour(0.0, 0.5, trajectory)
    with pytest.raises(bp.InputError, match="a detour needs replan on"):
        follower(detour=detour, replan=False)
    with pytest.raises(bp.InputError, match="a detour's window runs forward"):
        follower(detour=detour.replace(from_=1.0))
    with pytest.raises(bp.InputError, match="a finite start time"):
        bp.Follower(tasks_robot, 0, trajectory, math.nan)
    ticked = follower()
    with pytest.raises(bp.InputError, match="a tick at a finite time"):
        ticked.tick(device, worlds, math.nan)
    with pytest.raises(bp.InputError, match="a measured state needs 7"):
        ticked.tick(device, worlds, 0.0, bp.JointState([0.0, 0.0]))
    state = bp.JointState(tasks_robot.default_q)
    hand = tasks_robot.ee_pose(state.position)
    with pytest.raises(bp.InputError, match="a finite target"):
        bp.servo(device, worlds, 0, state, bp.Pose((math.nan, 0.0, 0.0)))
    moving = bp.JointState(state.position, [math.nan] + [0.0] * 6)
    with pytest.raises(bp.InputError, match="a finite state"):
        bp.servo(device, worlds, 0, moving, hand)
    bad = {
        "dt": (math.inf, "finite positive period"),
        "linear": (-0.1, "positive speed caps"),
        "slow_within": (math.nan, "servo needs slow_within"),
        "hand": (1, "hand 1 of 1"),
    }
    for name, (value, message) in bad.items():
        with pytest.raises(bp.InputError, match=message):
            bp.servo(device, worlds, 0, state, hand, bp.ServoOptions(**{name: value}))
    bp.servo(device, worlds, 0, state, hand, bp.ServoOptions(slow_within=math.inf))
