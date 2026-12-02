"""The oracle still runs: a reach of both hands and a pick-and-place, in MuJoCo, on one seed.

The oracle itself is the test of the library (`python -m oracle`, a release check); this only
notices when the oracle breaks. It needs MuJoCo: `uv run --with mujoco pytest`.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")

# The oracle sits beside the package source, outside the wheel. Its folder goes last on the path,
# so `batchplan` still resolves to the installed package (a wheel under test has no source tree's
# native module), and only `oracle` comes from here.
sys.path.append(str(Path(__file__).resolve().parents[1]))

import batchplan as bp
from oracle import duo
from oracle.oracle import Oracle, vertical_approach
from oracle.tasks import PARKED, TASKS, run


@pytest.mark.parametrize("key", ["a", "b"])
def test_the_oracle_runs_a_task(key):
    name, scene, task = TASKS[key]
    result = run(Oracle(scene, duo.DUO, "cpu"), name, task, 0, "cpu")
    assert result.success, result
    assert result.steps > 0 and result.planning_ms > 0.0, "it planned and ran in the simulator"


def test_vertical_replan_keeps_each_hand_in_its_column():
    o = Oracle(duo.TABLETOP, duo.DUO)
    o.reset(PARKED)
    start = o.q()
    goals = []
    for hand in range(o.robot.hands):
        pose = o.robot.ee_pose(start, hand)
        goals.append(bp.Pose(np.add(pose.position, (0, 0, -0.025)), pose.rotation))
    worlds = o.upload(o.world())
    problem = bp.PlanProblem(0, start, goals)
    for tilt, twist in ((0.001, 0.1), (0.1, 0.001)):
        with pytest.raises(ValueError, match=r"at least 0\.01 rad"):
            vertical_approach(o.robot, problem, half_width=0.003, tilt=tilt, twist=twist)
    descent = vertical_approach(o.robot, problem, half_width=0.003, tilt=0.1, twist=0.1)
    result = bp.plan(o.device, worlds, [descent])
    path = result.best(0)
    assert path is not None, result.failures[0]
    o.execute(bp.Trajectory(o.robot, path))
    for hand, goal in enumerate(goals):
        assert np.linalg.norm(o.hand_pose(hand).position - goal.position) < 0.003

    # The same right hand can reach a point 2 cm to the side in free space. It cannot
    # recover a descent to it while staying inside the new goal's vertical column.
    goals[1] = bp.Pose(np.add(goals[1].position, (0.02, 0, 0)), goals[1].rotation)
    sideways = problem.replace(goal=goals)
    assert bp.plan(o.device, worlds, [sideways]).best(0) is not None
    bounded = vertical_approach(o.robot, sideways, half_width=0.003, tilt=0.1, twist=0.1)
    with pytest.raises(bp.InputError, match="start breaks its constraints: hand 1"):
        bp.plan(o.device, worlds, [bounded])
