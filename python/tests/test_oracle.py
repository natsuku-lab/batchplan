"""The oracle still runs its tasks in MuJoCo, on one seed.

A reach of both hands, a pick-and-place, a cap of several shapes picked by grasps of their surface,
and a cube let fall into a bin, the last two reading supports and objects known as shapes
(`Surface.from_shapes`).

The oracle itself is the test of the library (`python -m oracle`, a release check); this only
notices when the oracle breaks. It needs MuJoCo: `uv run --with mujoco pytest`.
"""

import sys
from inspect import signature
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
from oracle.oracle import Oracle
from oracle.qualify import qualify
from oracle.tasks import PARKED, TASKS, placed, run


@pytest.mark.parametrize("key", ["a", "b", "e", "g1"])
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
        with pytest.raises(bp.InputError, match=r"at least 0\.01 rad"):
            problem.with_vertical_approach(o.robot, half_width=0.003, tilt=tilt, twist=twist)
    descent = problem.with_vertical_approach(o.robot, half_width=0.003, tilt=0.1, twist=0.1)
    path = bp.plan(o.device, worlds, [descent])[0]
    assert not isinstance(path, bp.PlanFailure), path
    o.execute(bp.Trajectory(o.robot, path.path))
    for hand, goal in enumerate(goals):
        assert np.linalg.norm(o.hand_pose(hand).position - goal.position) < 0.003

    # Either hand can reach sideways in free space. Starting outside that hand's
    # vertical column must reject its bounded recovery.
    for hand, goal in enumerate(goals):
        displaced = goals.copy()
        displaced[hand] = bp.Pose(np.add(goal.position, (0.02, 0, 0)), goal.rotation)
        sideways = problem.replace(goal=displaced)
        assert not isinstance(bp.plan(o.device, worlds, [sideways])[0], bp.PlanFailure)
        bounded = sideways.with_vertical_approach(o.robot, half_width=0.003, tilt=0.1, twist=0.1)
        with pytest.raises(bp.InputError, match=f"start breaks its constraints: hand {hand}"):
            bp.plan(o.device, worlds, [bounded])


@pytest.mark.parametrize(
    ("method", "args"),
    [
        (Oracle.grip, (None, 0, True)),
        (Oracle.hold, (None, 1.0, frozenset(), False)),
        (Oracle.pick, (None, 0, "box", bp.ShapeGraspOptions())),
        (duo.DUO.options, (False,)),
        (duo.DUO.load, (False,)),
        (qualify, (duo.DUO, [], True)),
        (placed, (None, "box", bp.Pose(), None, False, 2)),
    ],
)
def test_oracle_positional_calls_bind(method, args):
    signature(method).bind(*args)
