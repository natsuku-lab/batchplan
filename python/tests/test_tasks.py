"""Picks, places, tool paths, held objects and hand constraints through the package."""

import math

import numpy as np
import pytest

import batchplan as bp
from conftest import ASSETS, devices, gripper_of

TABLE, BOX = 0, 1
HALF = (0.02, 0.03, 0.03)


def scene(*more: bp.Obstacle) -> bp.World:
    """A table with its top at z = 0 and a 4 x 6 x 6 cm box on it, then `more`."""
    table = bp.Obstacle.cuboid((0.4, 0.0, -0.02), (0.7, 0.8, 0.02))
    box = bp.Obstacle.cuboid((0.45, 0.2, HALF[2]), HALF)
    return bp.World([table, box, *more])


def box_grasps(robot: bp.Robot) -> list[bp.Pose]:
    options = bp.ShapeGraspOptions(floor=0.005)
    return bp.grasps(scene()[BOX], gripper_of(robot), options)


def test_grasps_and_place_poses_follow_their_options(tasks_robot):
    box, gripper = scene()[BOX], gripper_of(tasks_robot)
    floored = bp.grasps(box, gripper, bp.ShapeGraspOptions(floor=0.005))
    assert 0 < len(floored) < len(bp.grasps(box, gripper)), "a floor leaves out grasps from below"
    can = bp.Obstacle.cylinder((0.0, 0.0, 0.05), 0.03, 0.05)
    assert len(bp.place_poses(can, bp.Pose((0.4, 0.0, 0.05)), 6)) == 6


def test_a_picked_box_is_carried_and_set_down(tasks_robot):
    for device in devices(tasks_robot):
        worlds = device.upload([scene()])
        task = bp.Pick(0, tasks_robot.default_q, BOX, box_grasps(tasks_robot), support=[TABLE])
        outcome = bp.pick(device, worlds, [task])[0]
        assert isinstance(outcome, tuple) and outcome, f"{outcome} on {device}"
        plan = outcome[0]
        assert all(p.cost == 0.0 for p in outcome), "poses hold at cost 0"
        # The slowest that gets through costing least comes first, the rest as they came.
        assert len(outcome) > 1, outcome
        cheap = outcome[-1].candidate
        costed = task.replace(
            grasps=[g.replace(cost=0.0 if k == cheap else 1.0) for k, g in enumerate(task.grasps)]
        )
        by_cost = bp.pick(device, worlds, [costed])[0]
        assert [p.candidate for p in by_cost] == [cheap] + [p.candidate for p in outcome[:-1]]
        assert [p.cost for p in by_cost] == [0.0] + [1.0] * (len(outcome) - 1), by_cost
        for motion in (plan.transit, plan.approach, plan.depart):
            motion.check(tasks_robot)
        np.testing.assert_array_equal(plan.transit.start, tasks_robot.default_q)
        np.testing.assert_array_equal(plan.approach.start, plan.transit.end)
        grasp = task.grasps[plan.candidate].pose
        at = scene()[BOX].pose.mul_pose(grasp)
        grasped = tasks_robot.ee_pose(plan.approach.end)
        np.testing.assert_allclose(grasped.position, at.position, atol=2e-3)
        lifted = tasks_robot.ee_pose(plan.depart.end)
        np.testing.assert_allclose(lifted.position, at.position + task.lift, atol=2e-3)
        held = plan.effect
        assert isinstance(held, bp.Held) and plan.stroke is None
        assert held.hand == 0 and held.grasp == grasp
        attached = held.attachment(tasks_robot)
        assert attached.link == "ee_link", attached
        assert set(attached.touch_links) == set(tasks_robot.hand_links(0)), "it may touch the hand"
        motions = plan.transit.duration + plan.approach.duration + plan.depart.duration
        assert math.isclose(plan.duration, motions, rel_tol=1e-5)
        assert str(plan.duration) == str(np.float32(plan.duration)), "f32 as written"
        assert [m.duration for m in plan.motions] == [
            plan.transit.duration,
            plan.approach.duration,
            plan.depart.duration,
        ]
        np.testing.assert_array_equal(plan.begin, plan.transit.end)

        # The moves alone, each step in a world it names: no transit, from a start left unchecked.
        alone = task.replace(transit=False, transit_world=0, depart_world=0)
        assert (alone.transit, alone.transit_world, alone.depart_world) == (False, 0, 0)
        assert (task.transit, task.transit_world, task.depart_world) == (True, None, None)
        moves = bp.pick(device, worlds, [alone])[0][0]
        assert moves.transit is None and len(moves.motions) == 2
        assert isinstance(moves.motions, tuple)
        np.testing.assert_array_equal(moves.begin, moves.approach.start)
        assert math.isclose(
            moves.duration, moves.approach.duration + moves.depart.duration, rel_tol=1e-5
        )

        # Set it down 20 cm along y, in the world without it.
        without = device.upload([bp.World([scene()[TABLE]])])
        spot = bp.Pose((0.45, 0.0, HALF[2]))
        poses = bp.place_poses(held.object, spot, 4)
        assert len(poses) == 2, "a box with unequal x and y sides sets down two ways"
        place = bp.Place(0, plan.end, held, poses, support=[TABLE])
        placed = bp.place(device, without, [place])[0]
        assert isinstance(placed, tuple) and placed, f"{placed} on {device}"
        match placed[0].effect:
            case bp.Placed(object=object, carried=carried, onto=None):
                np.testing.assert_allclose(object.pose.position, spot.position, atol=2e-3)
                assert carried == (), "nothing rode on the box"
            case other:
                raise AssertionError(f"a place's effect is where it set the box down: {other}")
        assert [r.drop for r in place.releases] == [0.0, 0.0], "poses set it down there"
        costly = place.replace(releases=[bp.Release(p, cost=1.0) for p in poses])
        costed = bp.place(device, without, [costly])[0]
        assert costed[0].cost == 1.0 and costed[0].effect.falling == (), costed
        far = place.replace(releases=[bp.Pose((2.0, 0.0, HALF[2]))])
        assert isinstance(bp.place(device, without, [far])[0], bp.TaskFailure)
        with pytest.raises(bp.InputError, match="finite"):
            bp.place(device, without, [place.replace(releases=[bp.Release(spot, cost=math.nan)])])
        # It names no opening to let go at; with the loaded one named, its plan says so.
        assert placed[0].effect.opening is None
        loaded = bp.place(device, without, [place.replace(open=[{}])])[0]
        assert loaded[0].effect.opening == 0

        slow = bp.TaskOptions(tool_speed=0.02)
        lowered = bp.place(device, without, [place], slow)[0][0]
        assert lowered.approach.duration > 3 * placed[0].approach.duration, "2 cm/s against 10"
        result = bp.pick(device, worlds, [task], slow)
        assert len(result) == 1
        crawl = result[0][0]
        assert crawl.approach.duration > 3 * plan.approach.duration, "2 cm/s against 10 cm/s"
        # The same cap within 2 cm of the grasp alone: sooner than all along, the same path.
        near = bp.TaskOptions(tool_speed=0.02, tool_speed_near=0.02)
        assert near.tool_speed_near == pytest.approx(0.02)
        brief = bp.pick(device, worlds, [task], near)[0][0]
        np.testing.assert_array_equal(brief.approach.control_points, crawl.approach.control_points)
        assert brief.approach.duration < 0.6 * crawl.approach.duration, "capped near the grasp"


def test_a_task_no_grasp_gets_through_says_where_each_stopped(tasks_robot):
    device = bp.Device.cpu(tasks_robot)
    far = bp.Obstacle.cuboid((2.0, 0.0, HALF[2]), HALF)
    worlds = device.upload([bp.World([scene()[TABLE], far])])
    options = bp.ShapeGraspOptions(floor=0.005)
    grasps = bp.grasps(far, gripper_of(tasks_robot), options)
    failure = bp.pick(device, worlds, [bp.Pick(0, tasks_robot.default_q, 1, grasps)])[0]
    assert isinstance(failure, bp.TaskFailure)
    assert failure.step == bp.TaskStep.Reach
    assert failure.at(bp.TaskStep.Reach) == len(grasps)
    assert all(
        isinstance(c, bp.CandidateStop.Reach) and isinstance(c.why, bp.ToolPathStop.Unreachable)
        for c in failure.candidates
    )
    assert all(c.step == bp.TaskStep.Reach for c in failure.candidates)
    assert "reach" in str(failure).lower(), str(failure)


def test_a_tool_path_goes_as_far_as_it_is_clear(tasks_robot):
    device = bp.Device.cpu(tasks_robot)
    q = tasks_robot.default_q
    hand = tasks_robot.ee_pose(q)
    down = bp.Pose(hand.position - np.array((0.0, 0.0, 0.1)), hand.rotation)
    clear = device.upload([bp.World()])
    result = bp.follow(device, clear, [bp.ToolPath(0, q, [down])])
    assert len(result) == 1 and result[0].fraction == 1.0 and result[0].stopped is None
    reached = tasks_robot.ee_pose(result[0].path[-1])
    np.testing.assert_allclose(reached.position, down.position, atol=2e-3)
    coarse = bp.follow(device, clear, [bp.ToolPath(0, q, [down])], bp.ToolPathOptions(step=0.05))
    assert len(coarse[0].path) < len(result[0].path), "longer steps, fewer points"
    with pytest.raises(bp.InputError, match="hand"):
        bp.follow(device, clear, [bp.ToolPath(0, q, [down], hand=1)])
    # Across from a base turned to 0.4 rad, which the free motion turns further.
    turned = np.array(q, dtype=np.float32)
    turned[0] = 0.4
    start = tasks_robot.ee_pose(turned)
    across = bp.Pose(start.position + np.array((0.0, 0.1, 0.0)), start.rotation)
    free = bp.follow(device, clear, [bp.ToolPath(0, turned, [across])])[0]
    assert np.abs(free.path[:, 0] - 0.4).max() > 0.01, "free, the base turns"
    held = bp.follow(device, clear, [bp.ToolPath(0, turned, [across], hold=[0])])[0]
    assert held.fraction == 1.0, held.stopped
    assert np.all(held.path[:, 0] == turned[0]), "the held base stays"
    with pytest.raises(bp.InputError, match="holds joint 99"):
        bp.follow(device, clear, [bp.ToolPath(0, q, [down], hold=[99])])

    # A slab whose top is 5 cm below the hand, halfway down its path.
    block = bp.Obstacle.cuboid(hand.position - np.array((0.0, 0.0, 0.07)), (0.1, 0.1, 0.02))
    blocked = device.upload([bp.World([block])])
    result = bp.follow(device, blocked, [bp.ToolPath(0, q, [down])])[0]
    assert 0 < result.fraction < 1
    assert isinstance(result.stopped, bp.ToolPathStop.Collision)
    assert result.stopped.contacts[0].against == bp.WorldPart.Obstacle(0)


def test_holding_and_constraints_reach_the_planner(tasks_robot):
    device = bp.Device.cpu(tasks_robot)
    worlds = device.upload([bp.World()])
    q = tasks_robot.default_q
    hand = tasks_robot.ee_pose(q)
    nowhere = bp.Held(5, bp.Obstacle.sphere((0.0, 0.0, 0.0), 0.02), bp.Pose.IDENTITY)
    with pytest.raises(bp.InputError, match="hand 5"):
        bp.solve_ik(device, worlds, [bp.IkProblem(0, hand, holding=[nowhere])])
    with pytest.raises(bp.InputError, match="hand 5"):
        bp.plan(device, worlds, [bp.PlanProblem(0, q, q, holding=[nowhere])])
    with pytest.raises(bp.InputError, match="hand 5"):
        bp.follow(device, worlds, [bp.ToolPath(0, q, [hand], holding=[nowhere])])
    away = bp.Pose(hand.position + np.array((0.5, 0.0, 0.0)), hand.rotation)
    pinned = bp.HandConstraint(0, away, position=(0.0, 0.0, 0.0))
    with pytest.raises(bp.InputError, match="start"):
        bp.plan(device, worlds, [bp.PlanProblem(0, q, q, constraints=[pinned])])


def test_an_attached_object_moves_with_the_hand(tasks_robot):
    q = tasks_robot.default_q
    ball = bp.Obstacle.sphere((0.0, 0.0, 0.2), 0.03)  # 20 cm past the hand: past its fingers
    held = tasks_robot.attach(bp.AttachedObject("ball", "panda_hand", [ball]))
    assert len(held.spheres(q)) > len(tasks_robot.spheres(q))
    assert held.link_pose(q, "ball") is not None
    assert len(held.detach("ball").spheres(q)) == len(tasks_robot.spheres(q))
    device = bp.Device.cpu(tasks_robot)
    worlds = device.upload([bp.World()])
    holding = device.with_robot(held)
    assert holding.robot is held
    result = bp.solve_ik(holding, worlds, [bp.IkProblem(0, tasks_robot.ee_pose(q))])
    assert result[0] is not None
    # An obstacle where only the ball reaches collides on the device made for the held robot.
    # The object's frame is the hand link's; the ball sits 20 cm out from it.
    at_ball = held.link_pose(q, "ball").mul_pose(bp.Pose((0.0, 0.0, 0.2))).position
    shelf = holding.upload([bp.World([bp.Obstacle.sphere(at_ball, 0.02)])])
    away = q.copy()
    away[0] += 0.5
    move = [bp.PlanProblem(0, q, away)]
    failure = bp.plan(holding, shelf, move)[0]
    assert isinstance(failure, bp.PlanFailure.StartCollides), failure
    assert any(c.part == bp.RobotPart.Link("ball") for c in failure.contacts), failure.contacts
    clear = bp.plan(device, shelf, move)[0]
    assert not isinstance(clear, bp.PlanFailure), f"the bare hand clears it: {clear}"


def test_grasps_into_the_table_name_what_they_collide_with(tasks_robot):
    # Without the table as the box's support, the fingers that reach it collide with it.
    device = bp.Device.cpu(tasks_robot)
    worlds = device.upload([scene()])
    task = bp.Pick(0, tasks_robot.default_q, BOX, box_grasps(tasks_robot))
    failure = bp.pick(device, worlds, [task])[0]
    assert isinstance(failure, bp.TaskFailure)
    colliding = [c.contacts for c in failure.candidates if c.contacts]
    assert colliding, failure.candidates
    things = (bp.WorldPart.Obstacle(TABLE), bp.WorldPart.Obstacle(BOX))
    assert all(contacts[0].against in things for contacts in colliding)


def test_a_transit_that_breaks_its_constraints_stops_there(tasks_robot):
    # Pinned within a centimetre of where it starts, the hand can't reach where any move in
    # begins.
    device = bp.Device.cpu(tasks_robot)
    worlds = device.upload([scene()])
    start = tasks_robot.ee_pose(tasks_robot.default_q)
    pinned = bp.HandConstraint(0, start, position=(0.01, 0.01, 0.01))
    task = bp.Pick(
        0,
        tasks_robot.default_q,
        BOX,
        box_grasps(tasks_robot),
        support=[TABLE],
        constraints=[pinned],
    )
    failure = bp.pick(device, worlds, [task])[0]
    assert isinstance(failure, bp.TaskFailure)
    assert failure.step == bp.TaskStep.Transit, failure
    assert isinstance(failure.candidates, tuple)
    constrained = [c for c in failure.candidates if isinstance(c, bp.CandidateStop.Constrained)]
    assert constrained and constrained[0].step == bp.TaskStep.Transit, failure.candidates


def test_a_handover_is_bound_with_its_defaults(tasks_robot):
    bar = bp.Obstacle.cuboid((0.0, 0.0, 0.0), (0.12, 0.02, 0.02))
    middle = bp.grasps(bar, gripper_of(tasks_robot))
    ends = bp.grasps(bar, gripper_of(tasks_robot), bp.ShapeGraspOptions(along=0.75))
    assert bp.ShapeGraspOptions(along=0.75).along == 0.75 and len(ends) == 2 * len(middle)
    # From a side, toward the +x end; the taker holds the -x end.
    toward_end = max(ends, key=lambda g: g.position[0])
    held = bp.Held(0, bar, toward_end)
    taken = bp.handover_grasps(held)
    assert len(taken) == 2 and toward_end.position[0] > 0.08
    for g in taken:
        assert abs(g.position[0] + toward_end.position[0]) < 1e-6, g
    q = tasks_robot.default_q
    task = bp.Handover(tasks_robot, 0, q, held, 1, approach=0.05)
    assert task.to == 1 and task.approach == 0.05 and task.grasps == taken
    assert task.meetings == (), "a robot of one hand has nowhere to meet"
    device = bp.Device.cpu(tasks_robot)
    worlds = device.upload([bp.World()])
    with pytest.raises(bp.InputError, match="hand 1"):
        bp.handover(device, worlds, [task])


def test_a_bar_is_handed_from_one_arm_to_the_other():
    panda = ASSETS / "franka/franka_panda.urdf"
    model = bp.CollisionModel.load(ASSETS / "franka/panda_collision.json")
    parts = [
        bp.Part(panda, "left_", bp.Pose((0.0, 0.35, 0.0))),
        bp.Part(panda, "right_", bp.Pose((0.0, -0.35, 0.0))),
    ]
    both = bp.CollisionModel.assemble([("left_", model), ("right_", model)])
    fingers = {f"{p}panda_finger_joint{j}": 0.04 for p in ("left_", "right_") for j in (1, 2)}
    ready = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]
    start = {f"{p}panda_joint{j + 1}": v for p in ("left_", "right_") for j, v in enumerate(ready)}
    options = bp.RobotOptions(
        ee_links=["left_ee_link", "right_ee_link"], lock_joints=fingers, collision_model=both
    )
    robot = bp.Robot.assemble(parts, options)
    q = [start[name] for name in robot.joint_names]
    device = bp.Device.cpu(robot)
    hand = robot.ee_pose(q, 0).position
    table = bp.Obstacle.cuboid((0.3, 0.0, -0.02), (0.6, 0.9, 0.02))
    bar = bp.Obstacle.cuboid((hand[0] + 0.2, hand[1], 0.02), (0.02, 0.12, 0.02))
    worlds = device.upload([bp.World([table, bar]), bp.World([table])])
    grasps = bp.grasps(bar, gripper_of(robot), bp.ShapeGraspOptions(along=0.75))
    picked = bp.pick(device, worlds, [bp.Pick(0, q, 1, grasps, support=[0])])
    plan = picked[0][0]
    task = bp.Handover(robot, 1, plan.end, plan.effect, 1)
    meetings = bp.handover_poses(robot, plan.end, plan.effect, 1)
    assert task.meetings == meetings and len(meetings) > 10
    side_on = bp.MeetingOptions(tilts=[math.pi / 2])
    tilted = bp.handover_poses(robot, plan.end, plan.effect, 1, side_on)
    assert tilted[: len(meetings)] == meetings and len(tilted) > len(meetings)
    handed = bp.handover(device, worlds, [task])
    plans = handed[0]
    assert len(plans) > 1, plans
    first = plans[0]
    assert isinstance(first.effect, bp.Handed)
    assert first.effect.meeting == task.meetings[first.candidate // len(task.grasps)]
    grasp = task.grasps[first.candidate % len(task.grasps)]
    assert first.effect.held.hand == 1 and first.effect.held.grasp == grasp


def test_a_gripper_turns_widths_into_finger_joints_and_back(tasks_robot):
    closed = {"panda_finger_joint1": 0.0, "panda_finger_joint2": 0.0}
    fixed = bp.GripperCalibration(0.08, 0.0, {})
    assert (fixed.loaded_gap, fixed.closed_gap, fixed.friction) == (0.08, 0.0, 0.5)
    assert fixed.capacity is None and fixed.closed == {}
    calibration = bp.GripperCalibration(0.08, 0.0, closed, capacity=0.06)
    assert calibration.friction == 0.5
    assert bp.GripperCalibration(0.08, 0.0, closed, friction=2.0).friction == 2.0
    gripper = tasks_robot.gripper(0, calibration)
    assert gripper.hand == 0 and gripper.sliding
    assert (gripper.opening, gripper.capacity, gripper.closed_gap) == (0.08, 0.06, 0.0)
    assert gripper.openings[0] == 0.08 and gripper.openings[1] == pytest.approx(0.06 * 15 / 16)
    assert len(gripper.spheres) == len(tasks_robot.hand_spheres(0))
    # Between closed and as loaded, each finger at half the opening; past either, the nearer.
    assert gripper.locked_at(0.08) == {name: 0.04 for name in closed}
    assert gripper.locked_at(0.0) == closed and gripper.locked_at(0.1) == gripper.locked_at(0.08)
    half = gripper.locked_at(0.03)
    assert half == pytest.approx({name: 0.015 for name in closed})
    assert gripper.opening_of(half) == pytest.approx(0.03) and gripper.opening_of({}) == 0.08
    # Fingers the calibration does not close neither move nor slide.
    still = tasks_robot.gripper(0, fixed)
    assert not still.sliding and still.locked_at(0.03) == {}
    for wrong in [calibration.replace(capacity=0.09), calibration.replace(closed={"x": 0.0})]:
        with pytest.raises(bp.InputError):
            tasks_robot.gripper(0, wrong)


def test_holds_and_picks_say_where_the_fingers_are(tasks_robot):
    box = bp.Obstacle.cuboid((0.0, 0.0, 0.0), (0.02, 0.03, 0.03))
    narrow = {"panda_finger_joint1": 0.01, "panda_finger_joint2": 0.01}
    held = bp.Held(0, box, bp.Pose((0.0, 0.0, 0.0)), locked=narrow)
    assert held.locked == narrow and bp.Held(0, box, bp.Pose((0.0, 0.0, 0.0))).locked == {}
    grasps = bp.grasps(box, gripper_of(tasks_robot))
    loaded = tasks_robot.gripper(0, bp.GripperCalibration(0.08, 0.0, dict.fromkeys(narrow, 0.0)))
    assert bp.Hold.at_opening(grasps[0], loaded.opening, loaded).locked == {}, "as loaded"
    wider = bp.Hold.at_opening(grasps[0], 0.09, loaded)
    assert wider.locked == {} and wider.pose == grasps[0] and wider.cost == 0.0
    narrowed = bp.Hold.at_opening(grasps[0], 0.02, loaded)
    assert narrowed.locked == loaded.locked_at(0.02) and narrowed.locked and narrowed.cost == 0.0
    assert loaded.locked_at(loaded.opening), "written out, the loaded lock is not empty"
    pick = bp.Pick(0, tasks_robot.default_q, 1, [bp.Hold(g, locked=narrow) for g in grasps])
    assert all(h.locked == narrow and h.cost == 0.0 for h in pick.grasps)
    assert [h.pose for h in pick.grasps] == list(grasps)
    assert all(h.locked == {} for h in bp.Pick(0, tasks_robot.default_q, 1, grasps).grasps)
    assert bp.Pick(0, tasks_robot.default_q, 1, grasps).enough is None
    place = bp.Place(0, tasks_robot.default_q, held, [bp.Pose((0.4, 0.0, 0.03))])
    assert place.open == () and place.enough is None and place.replace(enough=1).enough == 1
    opening = bp.Place(0, tasks_robot.default_q, held, place.releases, open=[{}, narrow])
    assert opening.open == ({}, narrow)
    assert bp.Pick(0, tasks_robot.default_q, 1, grasps, enough=2).enough == 2
    closed = {"panda_finger_joint1": 0.0, "panda_finger_joint2": 0.0}
    gripper = tasks_robot.gripper(0, bp.GripperCalibration(0.08, 0.0, closed))
    openings = gripper.openings
    assert len(openings) == 16 and openings[0] == 0.08 and gripper.tip == tasks_robot.tip(0)
    assert openings[1:] == pytest.approx([0.08 * (16 - k) / 16 for k in range(1, 16)])
    device = bp.Device.cpu(tasks_robot)
    worlds = device.upload([bp.World([box])])
    with pytest.raises(bp.InputError, match="locked"):
        bp.pick(
            device,
            worlds,
            [bp.Pick(0, tasks_robot.default_q, 0, [bp.Hold(g, locked={"x": 0.0}) for g in grasps])],
        )


def test_a_knob_is_turned_in_place_and_a_screw_carries_a_pose(tasks_robot):
    # A bar 9 x 2.5 x 3 cm on the table, gripped from above at its middle across it, 1 cm under
    # its top: the hand's z axis down, its y axis across the bar.
    half = (0.045, 0.0125, 0.015)
    knob = bp.Obstacle.cuboid((0.5, 0.05, half[2]), half)
    table = scene()[TABLE]
    grasp = bp.Pose((0.0, 0.0, half[2] - 0.01), (0.0, 1.0, 0.0, 0.0))
    at = knob.pose.mul_pose(grasp)
    for device in devices(tasks_robot):
        worlds = device.upload([bp.World([table, knob])])
        turn = bp.Stroke.Turn(math.pi / 2, support=[TABLE])
        task = bp.Articulate(0, tasks_robot.default_q, 1, [grasp], turn)
        assert turn.screw is None and task.approach == pytest.approx(0.1)
        match task.stroke:
            case bp.Stroke.Turn(support=support, stays=stays):
                assert tuple(support) == (TABLE,) and not stays
        outcome = bp.articulate(device, worlds, [task])[0]
        assert isinstance(outcome, tuple) and outcome, f"{outcome} on {device}"
        plan = outcome[0]
        assert [m.duration for m in plan.motions] == [
            m.duration for m in (plan.transit, plan.approach, plan.stroke, plan.depart)
        ]
        np.testing.assert_array_equal(plan.stroke.start, plan.approach.end)
        np.testing.assert_array_equal(plan.depart.start, plan.stroke.end)
        # In place: about the hand's own z axis, which points down through the bar's middle.
        about = bp.Screw(at.position, (0.0, 0.0, -1.0))
        end = about.carry(at, math.pi / 2)
        ended = tasks_robot.ee_pose(plan.stroke.end)
        np.testing.assert_allclose(ended.position, at.position, atol=1e-3)
        assert abs(np.dot(ended.rotation, end.rotation)) > 1 - 1e-4
        np.testing.assert_allclose(
            plan.effect.pose.rotation, (0.0, 0.0, -math.sqrt(0.5), math.sqrt(0.5)), atol=1e-6
        )
        # A post where the fingers come halfway round stops the turn there, saying how far.
        post = bp.Obstacle.cuboid(
            (0.5 + 0.06 * math.sqrt(0.5), 0.05 + 0.06 * math.sqrt(0.5), half[2]),
            (0.008, 0.008, half[2]),
        )
        blocked = device.upload([bp.World([table, knob, post])])
        failure = bp.articulate(device, blocked, [task])[0]
        assert isinstance(failure, bp.TaskFailure)
        assert failure.step == bp.TaskStep.Turn and failure.at(bp.TaskStep.Turn) == 1
        match failure.candidates[0]:
            case bp.CandidateStop.Turn(turned=turned, why=bp.ToolPathStop.Collision()) as stop:
                assert 0.1 < turned < math.pi / 4, turned
                assert stop.step == bp.TaskStep.Turn and stop.contacts, stop
                assert stop.contacts is stop.why.contacts
                assert str(stop).startswith("at the turn: collides"), str(stop)
            case stop:
                raise AssertionError(f"the post stops the turn: {stop!r}")
        with pytest.raises(bp.InputError, match="other than 0"):
            bp.articulate(device, worlds, [task.replace(stroke=bp.Stroke.Turn(0.0))])
    # A screw's waypoints along its helix, up to the pose carried all the way.
    screw = bp.Screw((0.5, 0.0, 0.2), (0.0, 0.0, 1.0), pitch=0.001)
    frame = bp.Pose((0.6, 0.0, 0.2))
    waypoints = screw.path(frame, math.pi / 2, 1e-3)
    assert len(waypoints) > 1 and waypoints[-1] == screw.carry(frame, math.pi / 2)
    np.testing.assert_allclose(
        waypoints[-1].position, (0.5, 0.1, 0.2 + 0.001 * math.pi / 2), atol=1e-6
    )
    with pytest.raises(bp.InputError, match="unit"):
        bp.Screw((0.0, 0.0, 0.0), (0.0, 0.0, 2.0)).path(frame, 1.0, 1e-3)


def test_a_drawer_is_drawn_along_the_signed_world_direction(tasks_robot):
    handle = bp.Obstacle.cuboid((0.50, 0.05, 0.015), (0.045, 0.0125, 0.015))
    grasp = bp.Pose((0.0, 0.0, 0.005), (0.0, 1.0, 0.0, 0.0))
    draw = bp.Stroke.Pull((1.0, 0.0, 0.0), -0.08)
    task = bp.Articulate(0, tasks_robot.default_q, 1, [grasp], draw, enough=1)
    device = bp.Device.cpu(tasks_robot)
    worlds = device.upload([bp.World([scene()[TABLE], handle])])
    result = bp.articulate(device, worlds, [task])
    plan = result[0][0]
    assert len(plan.motions) == 4 and plan.effect is None, "measure the new pose after a pull"
    np.testing.assert_allclose(
        tasks_robot.ee_pose(plan.stroke.end).position, (0.42, 0.05, 0.02), atol=1e-3
    )
    assert bp.TaskStep.Reach < bp.TaskStep.Pull < bp.TaskStep.Approach
    steps = ["Start", "Reach", "Turn", "Pull", "Approach", "Depart", "Transit"]
    assert [int(getattr(bp.TaskStep, s)) for s in steps] == list(range(7)), "Rust's numbers"
    for stroke, message in [
        (bp.Stroke.Pull((1.0, 0.0, 0.0), 0.0), "distance"),
        (bp.Stroke.Pull((0, 2, 0), -0.08), "direction"),
    ]:
        with pytest.raises(bp.InputError, match=message):
            bp.articulate(device, worlds, [task.replace(stroke=stroke)])


def test_split_pick_lets_the_held_object_touch_its_support_in_the_departure_world():
    box = scene()[BOX]
    table = scene()[TABLE]
    part = bp.Obstacle.sphere((0.45, 0.2, 0.05), 0.01)
    body = bp.PickBody(box, [0])
    pick = bp.Pick(0, [], 2, [], body=body, support=[1])
    departure = pick.lift_world(bp.World([box, table, part]))
    assert pick.body.shape.pose == box.pose and pick.body.other_parts == (0,)
    assert list(departure) == [1] and departure[1].pose == table.pose, "the table keeps its id"
    assert departure[1].touch == (bp.Touch.held(0),)
