"""What a hand holds (`holding=`) reaches the calls that check it for collisions."""

import numpy as np
import pytest

import batchplan as bp
from conftest import devices


def test_what_a_hand_holds_collides_where_it_meets_an_obstacle(tasks_robot):
    """A ball held 20 cm past the hand, where the hand itself meets nothing.

    A ball of the world there stops a plan, an IK problem and a tool path that hold it, and none
    that do not. On a device that holds it (`Device.holding`) a plan holding nothing is stopped,
    and one holding it again is refused.
    """
    q = tasks_robot.default_q
    hand = tasks_robot.ee_pose(q)
    # The hand's frame 20 cm back along its z axis from the ball's middle.
    held = bp.Held(0, bp.Obstacle.sphere((0.0, 0.0, 0.0), 0.03), bp.Pose((0.0, 0.0, -0.2)))
    ball = hand.mul_pose(bp.Pose((0.0, 0.0, 0.2))).position
    away = q.copy()
    away[0] += 0.5
    # A tool path 2 cm aside, along which the held ball stays in the ball of the world.
    aside = bp.Pose(hand.position + np.array((0.0, 0.02, 0.0)), hand.rotation)
    for device in devices(tasks_robot):
        worlds = device.upload([bp.World([bp.Obstacle.sphere(ball, 0.02)])])
        name = device.name
        plans = [bp.PlanProblem(0, q, away, holding=h) for h in (held, None)]
        failures = bp.plan(device, worlds, plans)
        assert isinstance(failures[0], bp.PlanFailure.StartCollides), (name, failures[0])
        assert any(c.part == bp.RobotPart.Held(0) for c in failures[0].contacts), failures[0]
        assert not isinstance(failures[1], bp.PlanFailure), f"{name}: the bare hand clears it"
        problems = [bp.IkProblem(0, hand, seed=q, holding=h) for h in (held, None)]
        ik = bp.solve_ik(device, worlds, problems, bp.IkOptions(seeds=1))
        assert ik[0] is None, f"{name}: IK holding the ball"
        assert ik[1] is not None, f"{name}: IK with the bare hand"
        paths = [bp.ToolPath(0, q, [aside], holding=h) for h in (held, None)]
        stopped = [followed.stopped for followed in bp.follow(device, worlds, paths)]
        assert isinstance(stopped[0], bp.ToolPathStop.Collision), (name, stopped[0])
        assert stopped[1] is None, f"{name}: the bare hand follows"
        holder = device.holding([held])
        failure = bp.plan(holder, worlds, plans[1:])[0]
        assert isinstance(failure, bp.PlanFailure.StartCollides), (name, failure)
        assert any(c.part == bp.RobotPart.Held(held.hand) for c in failure.contacts), failure
        with pytest.raises(bp.InputError, match="hand 0 holds an object"):
            bp.plan(holder, worlds, plans[:1])
