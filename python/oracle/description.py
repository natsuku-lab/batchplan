"""What the oracle needs to know of a robot, and how it loads one from that.

A `Description` names a robot's MJCF file, its hands (the site or body each is at, the frame
turned to fit the library's convention, the finger actuator and the values it opens and closes
at, the finger joints), a home configuration by joint name, and the sphere options. Everything
else the oracle reads from the MuJoCo model: which actuators drive which joints, and which bodies
are the robot's. `oracle.duo` is the description of the oracle's own robot; another robot is a
description of its own.
"""

from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

import batchplan as bp


@dataclass(frozen=True)
class Hand:
    """One hand: where its frame is, and how its gripper opens and closes."""

    # The site (or body) the hand's frame is fixed to in the MJCF.
    at: str
    # The frame the library plans the hand by: `at` turned so z runs along the fingers and y
    # along their travel. Its name is the hand's `ee_links` entry.
    frame: bp.Frame
    # The position actuator that drives the fingers, and its commands open and closed.
    actuator: str
    open: float
    closed: float
    # The finger joints, as the robot plans with them: at their open values, locked.
    joints: dict[str, float]
    # The pads' distance apart when open, for `GripperCalibration.loaded_gap`.
    gap: float
    # The finger joints' values with the pads together, for `GripperCalibration.closed`: none
    # where the gripper's openings are not known.
    closed_joints: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Description:
    """A robot the oracle can run: its file, hands, home and spheres."""

    robot: Path
    hands: tuple[Hand, ...]
    # Every planned joint's home value (radians), by name.
    home: dict[str, float]
    spheres: bp.SphereOptions = field(default_factory=bp.SphereOptions)
    sphere_tolerances: dict[str, float] = field(default_factory=dict)
    # The committed spheres, where there are some; fitted at every load otherwise.
    collision_model: Path | None = None

    def options(self, fitted: bool = True) -> bp.RobotOptions:
        """The options the robot loads with.

        The hands' frames, the fingers locked open, the home, and the committed spheres
        (`fitted=False` fits them again).
        """
        fingers = {name: value for hand in self.hands for name, value in hand.joints.items()}
        options = bp.RobotOptions(
            ee_links=[hand.frame.name for hand in self.hands],
            frames=[hand.frame for hand in self.hands],
            lock_joints=fingers,
            spheres=self.spheres,
            sphere_tolerances=self.sphere_tolerances,
        )
        if fitted and self.collision_model is not None and self.collision_model.exists():
            options = options.replace(collision_model=bp.CollisionModel.load(self.collision_model))
        # LIBRARY: `default_q` is positional, in `joint_names` order, which is breadth first and
        # interleaves two arms: it is known only once the robot has loaded, so it loads twice.
        names = bp.Robot.load(self.robot, options).joint_names
        return options.replace(default_q=[self.home[name] for name in names])

    def load(self, fitted: bool = True) -> bp.Robot:
        """The robot, loaded as the oracle plans with it."""
        return bp.Robot.load(self.robot, self.options(fitted))


@dataclass(frozen=True)
class Actuators:
    """Which of a MuJoCo model's actuators drive each planned joint, read from the model.

    A position servo per joint, and a velocity term where it has one, fed the trajectory's
    velocity.
    """

    position: np.ndarray
    # Per joint, the velocity actuator's index, or -1.
    velocity: np.ndarray

    @staticmethod
    def of(model: mujoco.MjModel, joints: list[str]) -> "Actuators":
        """The actuators of `joints`, by what each transmits to and its bias.

        A position servo's bias pulls toward its command (`biasprm[1]` < 0); a velocity term's
        only damps.
        """
        position, velocity = [], []
        for name in joints:
            joint = model.joint(name).id
            mine = [
                a
                for a in range(model.nu)
                if model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT
                and model.actuator_trnid[a, 0] == joint
            ]
            servo = [a for a in mine if model.actuator_biasprm[a, 1] < 0.0]
            damper = [
                a
                for a in mine
                if model.actuator_biasprm[a, 1] == 0.0 and model.actuator_biasprm[a, 2] < 0.0
            ]
            if not servo:
                raise ValueError(f"joint {name!r} has no position actuator in the model")
            position.append(servo[0])
            velocity.append(damper[0] if damper else -1)
        return Actuators(np.array(position), np.array(velocity))
