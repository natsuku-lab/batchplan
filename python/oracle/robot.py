"""The oracle's robot as a user would set it up: the options it loads with, and its spheres."""

import math
from pathlib import Path

import batchplan as bp

ASSETS = Path(__file__).resolve().parent / "assets"
ROBOT = ASSETS / "duo.xml"
TABLETOP = ASSETS / "tabletop.xml"
ASSEMBLY = ASSETS / "assembly.xml"
# The spheres `python -m oracle.qualify --write` fitted, committed so every load has the same ones.
COLLISION_MODEL = ASSETS / "duo_collision.json"

SIDES = ("left", "right")
# The fingers as the robot plans with them: open, the pads 8 cm apart.
OPEN = 0.04
FINGERS = {f"{side}_finger{suffix}": OPEN for side in SIDES for suffix in ("", "_mimic")}
# Each hand's site has x along its fingers; the library's hands have z there. A frame turned a
# quarter turn about the site's y axis has z where the site has x, and keeps y as the closing
# direction.
QUARTER_ABOUT_Y = bp.Pose((0.0, 0.0, 0.0), (0.0, math.sqrt(0.5), 0.0, math.sqrt(0.5)))
HAND_FRAMES = [bp.Frame(f"{side}_grasp", f"{side}_tcp", QUARTER_ABOUT_Y) for side in SIDES]
# Ready: each arm bent at the elbow, its hand pointing down 9 cm over the table's near half.
READY = {"j1": 0.0, "j2": 30.0, "j3": 0.0, "j4": 90.0, "j5": 0.0, "j6": 60.0, "j7": 0.0}
# What the fit holds tighter than the rest: the fingers, to grasp a 2.4 cm peg and keep off the
# table under it. At 2 mm each finger took 105 spheres and the palms at 3 mm 123 each, past a
# budget of 400 (the load error said so, and what would fit).
TOLERANCES = {f"{side}_finger_{pad}": 0.003 for side in SIDES for pad in "ab"}
# The pedestal is a link no joint moves; held to 3 cm it leaves the arms most of the budget.
TOLERANCES["base"] = 0.03
SPHERES = bp.SphereOptions(budget=768, self_collision_samples=200_000)


def options(fitted: bool = True) -> bp.RobotOptions:
    """The options the robot loads with: the turned hand frames, the fingers open, and the
    committed spheres (`fitted=False` fits them again)."""
    base = bp.RobotOptions(
        ee_links=[frame.name for frame in HAND_FRAMES],
        frames=HAND_FRAMES,
        lock_joints=FINGERS,
        spheres=SPHERES,
        sphere_tolerances=TOLERANCES,
    )
    if fitted:
        base = base.replace(collision_model=bp.CollisionModel.load(COLLISION_MODEL))
    # LIBRARY: `default_q` is positional, in `joint_names` order, which is breadth first and
    # interleaves the arms: it is known only once the robot has loaded, so it loads twice.
    names = bp.Robot.load(ROBOT, base).joint_names
    ready = [math.radians(READY[name.split("_", 1)[1]]) for name in names]
    return base.replace(default_q=ready)


def load(fitted: bool = True) -> bp.Robot:
    """The robot, loaded as the oracle plans with it."""
    return bp.Robot.load(ROBOT, options(fitted))
