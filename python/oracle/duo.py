"""The oracle's own robot, described as `oracle.description` takes a robot, and its scenes."""

import math
from pathlib import Path

import batchplan as bp
from oracle.description import Description, Hand

ASSETS = Path(__file__).resolve().parent / "assets"
TABLETOP = ASSETS / "tabletop.xml"
ASSEMBLY = ASSETS / "assembly.xml"

SIDES = ("left", "right")
# Each hand's site has x along its fingers; the library's hands have z there. A frame turned a
# quarter turn about the site's y axis has z where the site has x, and keeps y as the closing
# direction.
QUARTER_ABOUT_Y = bp.Pose((0.0, 0.0, 0.0), (0.0, math.sqrt(0.5), 0.0, math.sqrt(0.5)))
# Each finger opens 4 cm, the pads 8 cm apart, as the robot plans with them; closed, they meet.
OPEN = 0.04
# Home: each arm bent at the elbow, its hand pointing down 9 cm over the table's near half.
READY = {"j1": 0.0, "j2": 30.0, "j3": 0.0, "j4": 90.0, "j5": 0.0, "j6": 60.0, "j7": 0.0}
# What the fit holds tighter than the rest: the fingers, to grasp a 2.4 cm peg and keep off the
# table under it. At 2 mm each finger took 105 spheres and the palms at 3 mm 123 each, past a
# budget of 400 (the load error said so, and what would fit). The pedestal is a link no joint
# moves: held to 3 cm it leaves the arms most of the budget. The default 10,000 configurations
# that find pairs never in contact (200,000 for pairs of the two arms) left a finger unchecked
# against its own arm's second link; 200,000 check every pair MuJoCo finds touching
# (`python -m oracle.qualify`).
TOLERANCES = {f"{side}_finger_{pad}": 0.003 for side in SIDES for pad in "ab"}
TOLERANCES["base"] = 0.03

DUO = Description(
    robot=ASSETS / "duo.xml",
    hands=tuple(
        Hand(
            at=f"{side}_tcp",
            frame=bp.Frame(f"{side}_grasp", f"{side}_tcp", QUARTER_ABOUT_Y),
            actuator=f"{side}_finger",
            open=OPEN,
            closed=0.0,
            joints={f"{side}_finger": OPEN, f"{side}_finger_mimic": OPEN},
            gap=2 * OPEN,
            closed_joints={f"{side}_finger": 0.0},
        )
        for side in SIDES
    ),
    home={
        f"{side}_{joint}": math.radians(value) for side in SIDES for joint, value in READY.items()
    },
    spheres=bp.SphereOptions(budget=768, self_collision_samples=200_000),
    sphere_tolerances=TOLERANCES,
    # The spheres `python -m oracle.qualify --write` fitted, committed so every load has them.
    collision_model=ASSETS / "duo_collision.json",
)
