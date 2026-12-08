"""A user's program, typed, that runs here and type-checks against the package's stubs.

`scripts/check.sh` checks this file with basedpyright, whose `assert_type`s hold only where the
stubs give the types the calls return, and whose `assert_never`s only where a `match` names every
kind of failure or stop.
"""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from typing_extensions import assert_never, assert_type

import batchplan as bp

ASSETS = Path(__file__).resolve().parents[2] / "assets"


def test_a_typed_program_plans_times_and_picks() -> None:
    options = bp.RobotOptions(
        ee_links=["ee_link"],
        lock_joints={"panda_finger_joint1": 0.04, "panda_finger_joint2": 0.04},
        default_q={"panda_joint2": -1.3, "panda_joint4": -2.5, "panda_joint6": 1.5},
        collision_model=bp.CollisionModel.load(ASSETS / "franka/panda_collision.json"),
    )
    robot = bp.Robot.load(ASSETS / "franka/franka_panda.urdf", options)
    device = bp.Device.cpu(robot)
    world = bp.World()
    table = world.add(bp.Obstacle.cuboid((0.4, 0.0, -0.02), (0.7, 0.8, 0.02), name="table"))
    box = world.add(bp.Obstacle.cuboid((0.45, 0.2, 0.03), (0.02, 0.03, 0.03), name="box"))
    assert_type(iter(world), Iterator[int])
    worlds = device.upload([world])

    down = bp.Pose((0.4, -0.2, 0.3), (1.0, 0.0, 0.0, 0.0))
    plans = bp.plan(device, worlds, [bp.PlanProblem(0, robot.default_q, down)])
    answer = plans[0]
    seed = assert_type(plans.seeds(0)[0], bp.PlanSeed)
    assert_type(seed.path, NDArray[np.float32] | None)
    # Case by case, each on its line: basedpyright says where a case can never match, but not
    # within a pattern wrapped in parentheses.
    match answer:
        case bp.Planned():
            planned = answer
        case bp.PlanFailure.StartCollides(contacts=contacts):
            raise AssertionError(f"the start collides: {contacts}")
        case bp.PlanFailure.GoalCollides(contacts=contacts):
            raise AssertionError(f"the goal collides: {contacts}")
        case bp.PlanFailure.GoalUnreachable(hands=hands):
            raise AssertionError(f"the goal is out of reach: {hands}")
        case bp.PlanFailure.MotionConflict(hand=hand, time=time, contacts=contacts):
            raise AssertionError(f"hand {hand} collides at {time} s: {contacts}")
        case bp.PlanFailure.NoPath() | bp.PlanFailure.NoSpline() | bp.PlanFailure.OutOfTime():
            raise AssertionError(f"no plan: {answer}")
        case _:
            assert_never(answer)
    assert_type(planned.path, NDArray[np.float32])
    assert_type(bp.time(device, [planned.path]), tuple[bp.Trajectory | bp.Error, ...])
    trajectory = bp.Trajectory(robot, planned.path)
    assert_type(trajectory.duration, float)
    # NumPy's scalars go in where a number does.
    halfway = trajectory.at(np.float32(trajectory.duration / 2))
    assert_type(halfway.position, NDArray[np.float32])

    followed = bp.follow(device, worlds, [bp.ToolPath(0, robot.default_q, [down])])[0]
    stopped = followed.stopped
    match stopped:
        case None:
            end = "the whole path"
        case bp.ToolPathStop.Stationary():
            end = str(stopped)
        case bp.ToolPathStop.Unreachable() | bp.ToolPathStop.Collision() | bp.ToolPathStop.Jump():
            end = str(stopped)
        case _:
            assert_never(stopped)
    assert end, "a stop prints as words"

    gripper = robot.gripper(0, bp.GripperCalibration(0.08, 0.0, {}))
    options = bp.ShapeGraspOptions(floor=0.005)
    grasps = bp.grasps(world[box], gripper, options)
    pick = bp.Pick(0, robot.default_q, box, grasps, support=[table])
    outcome = bp.pick(device, worlds, [pick])[0]
    assert not isinstance(outcome, bp.TaskFailure), outcome
    assert_type(outcome[0].depart, bp.Trajectory)


def wrong(robot: bp.Robot, worlds: bp.Worlds) -> None:
    """Calls the type check must refuse, never run.

    Each line's comment names the error it must raise, and a line that raises none fails the
    check, as one would against stubs that typed the parameter or the return `Any`.
    """
    _ = bp.Device.cpu(worlds)  # pyright: ignore[reportArgumentType]
    _ = bp.PlanProblem(0, robot.default_q, robot.default_q, hodl=[0])  # pyright: ignore[reportCallIssue]
    _ = bp.plan(bp.Device.cpu(robot), worlds, [bp.IkProblem(0)])  # pyright: ignore[reportArgumentType]
    _name: str = robot.default_q  # pyright: ignore[reportAssignmentType]
    _ = bp.Keeps.Path < bp.Keeps.Goal  # pyright: ignore[reportOperatorIssue, reportUnknownVariableType]
    _ = bp.Planned()  # pyright: ignore[reportCallIssue]
    _ = bp.PlanSeed()  # pyright: ignore[reportCallIssue]
    _ = bp.IkProblem(0, bp.Pose(), targets=[bp.Pose()])  # pyright: ignore[reportArgumentType]
    _ = bp.World.sync_from_mujoco(1, 2)  # pyright: ignore[reportArgumentType]
    _ = bp.npy.ExportOptions(metadata={"bad": object()})  # pyright: ignore[reportArgumentType]


def test_numeric_input_protocols() -> None:
    class Index:
        def __index__(self) -> int:
            return 1

    assert bp.Intrinsics(Index(), 1, 0, 0).fx == 1
    assert bp.datagen.DemoOptions(speed_scale=[0.5, 1.0]).speed_scale == (0.5, 1.0)
