"""Robots from the repository's assets, and the devices the tests run on."""

import os
from pathlib import Path

import pytest

import batchplan as bp

ASSETS = Path(__file__).resolve().parents[2] / "assets"


def ur5e() -> bp.Robot:
    """The UR5e with its fitted spheres."""
    return bp.Robot.load(ASSETS / "ur5e/ur_description/urdf/ur5e.urdf")


def panda() -> bp.Robot:
    """The Panda with its committed collision model and its hand as the IK frame."""
    model = bp.CollisionModel.load(ASSETS / "franka/panda_collision.json")
    options = bp.RobotOptions(ee_links=["panda_hand"], collision_model=model)
    return bp.Robot.load(ASSETS / "franka/franka_panda.urdf", options)


def tasks_panda(limit_tolerance: float = 0.001) -> bp.Robot:
    """The Panda as the examples load it: its tool frame as the hand, fingers held open.

    It clamps a start up to `limit_tolerance` past a limit onto it.
    """
    model = bp.CollisionModel.load(ASSETS / "franka/panda_collision.json")
    options = bp.RobotOptions(
        ee_links=["ee_link"],
        lock_joints={"panda_finger_joint1": 0.04, "panda_finger_joint2": 0.04},
        default_q={
            "panda_joint2": -1.3,
            "panda_joint4": -2.5,
            "panda_joint6": 1.5,
            "panda_joint7": 0.8,
        },
        collision_model=model,
        limit_tolerance=limit_tolerance,
    )
    return bp.Robot.load(ASSETS / "franka/franka_panda.urdf", options)


def gripper_of(robot: bp.Robot) -> bp.Gripper:
    """Hand 0 of `robot` as a gripper whose pads stand 8 cm apart, for grasps of a shape."""
    return robot.gripper(0, bp.GripperCalibration(0.08, 0.0, {}))


def sweep(robot: bp.Robot, device: bp.Device, holding: bp.Held | None = None) -> bp.Trajectory:
    """A sweep across the front of `tasks_panda`, at half speed, holding `holding`.

    Fast enough that a box ahead needs a replan, slow enough that a way around exists.
    """
    start = [-1.2, -0.6, 0.0, -2.2, 0.0, 1.6, 0.8]
    goal = [1.2, -0.4, 0.3, -2.0, 0.3, 1.9, 0.5]
    worlds = device.upload([bp.World()])
    held = [holding] if holding is not None else []
    path = bp.plan(device, worlds, [bp.PlanProblem(0, start, goal, holding=held)])[0]
    assert not isinstance(path, bp.PlanFailure), f"a free sweep plans: {path}"
    return bp.Trajectory(robot, path.path, 0.5)


def box_at(robot: bp.Robot, trajectory: bp.Trajectory, t: float) -> bp.Obstacle:
    """A box 10 cm wide over where the hand is at time `t` of `trajectory`."""
    hand = robot.ee_pose(trajectory.at(t).position)
    return bp.Obstacle.cuboid(hand.position, (0.05, 0.05, 0.05))


def devices(robot: bp.Robot) -> list[bp.Device]:
    """The CPU, and a GPU when one exists.

    Without one, GPU cases skip unless `BATCHPLAN_REQUIRE_GPU` is set, as in the Rust tests.
    """
    found = [bp.Device.cpu(robot)]
    try:
        try:
            found.append(bp.Device.gpu(robot))
        except bp.GpuError as error:
            # `Device.gpu` leaves software renderers out: Mesa's llvmpipe, as on CI, is taken by
            # name. Any other error stays.
            if "software renderer" not in str(error):
                raise
            found.append(bp.Device.gpu(robot, name="llvmpipe"))
    except bp.GpuError:
        if os.environ.get("BATCHPLAN_REQUIRE_GPU"):
            raise
    return found


@pytest.fixture(scope="session")
def ur5e_robot() -> bp.Robot:
    return ur5e()


@pytest.fixture(scope="session")
def panda_robot() -> bp.Robot:
    return panda()


@pytest.fixture(scope="session")
def tasks_robot() -> bp.Robot:
    return tasks_panda()
