"""Robots and scenes against MuJoCo itself, where the `mujoco` package is installed.

The checks are those of `scripts/validate_mjcf.py` and `scripts/validate_bodies.py`, imported.
"""

import functools
import importlib.util
import tempfile
from pathlib import Path

import numpy as np
import pytest

from conftest import ASSETS

pytest.importorskip("mujoco")

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def script(name):
    """A script of `scripts/` as a module, to call its checks."""
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


validate_mjcf = script("validate_mjcf")
validate_bodies = script("validate_bodies")


def arm(side, y, tilt, tool, follow):
    """One arm of seven joints on the base, and the joint equality its fingers follow.

    Its hand has two fingers, the second following the first by `follow`, and a tool frame whose
    orientation `tool` turns the hand's -z, along the fingers, into the frame's +x.
    """
    s = side
    body = f"""
      <body name="{s}_link1" pos="0 {y} 0.72" euler="{tilt} 0 0">
        <joint name="{s}_j1" axis="0 0 1" range="-170 170"/>
        <geom class="shoulder" fromto="0 0 0 0 0 -0.1"/>
        <body name="{s}_link2" pos="0 0 -0.12">
          <joint name="{s}_j2" axis="0 1 0" range="-100 100"/>
          <geom fromto="0 0 0 0 0 -0.08"/>
          <body name="{s}_link3" pos="0 0 -0.1">
            <joint name="{s}_j3" axis="0 0 1"/>
            <geom fromto="0 0 -0.02 0 0 -0.26"/>
            <body name="{s}_link4" pos="0 0 -0.32">
              <joint name="{s}_j4" axis="0 1 0" pos="0 0 0.02" range="-150 150"/>
              <geom size="0.035" fromto="0 0 0 0 0 -0.05"/>
              <geom class="visual"/>
              <body name="{s}_link5" pos="0 0 -0.09">
                <joint name="{s}_j5" axis="0 0 1"/>
                <geom fromto="0 0 -0.02 0 0 -0.22"/>
                <body name="{s}_link6" pos="0 0 -0.27">
                  <joint name="{s}_j6" axis="1 0 0" range="-120 120"/>
                  <geom size="0.035" fromto="-0.03 0 0 0.03 0 0"/>
                  <body name="{s}_link7" pos="0 0 -0.06">
                    <joint name="{s}_j7" axis="0 0 1" range="-175 175"/>
                    <geom type="box" size="0.035 0.035 0.015" pos="0 0 -0.015"/>
                    <body name="{s}_hand" pos="0 0 -0.04">
                      <geom type="box" size="0.025 0.06 0.015" pos="0 0 -0.015"/>
                      <site name="{s}_tool" pos="0 0 -0.12" {tool}/>
                      <body name="{s}_finger_a" pos="0 0 -0.03" childclass="finger">
                        <joint name="{s}_slide_a" axis="0 1 0"/>
                        <geom pos="0 0.016 -0.04"/>
                      </body>
                      <body name="{s}_finger_b" pos="0 0 -0.03" childclass="finger">
                        <joint name="{s}_slide_b" axis="0 -1 0"/>
                        <geom pos="0 -0.016 -0.04"/>
                      </body>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>"""
    return body, f'<joint joint1="{s}_slide_b" joint2="{s}_slide_a" polycoef="{follow}"/>'


def two_arms():
    """A robot of primitives with what a real dual-arm MJCF has.

    Two seven-joint arms on a base, fingers coupled by joint equalities, tool frames as sites
    turned from their bodies, contact excludes between links that are not parent and child,
    default classes, and limits in degrees.
    """
    left, left_couple = arm("l", 0.33, 20, 'euler="0 90 0"', "0 1 0 0 0")
    right, right_couple = arm("r", -0.33, -20, 'xyaxes="0 0 -1 0 1 0"', "0.001 0.9 0 0 0")
    joints = [f"{s}_j{k}" for s in "lr" for k in range(1, 8)] + ["l_slide_a", "r_slide_a"]
    actuators = "\n".join(f'    <position joint="{j}" kp="100"/>' for j in joints)
    return f"""<mujoco model="two_arms">
  <compiler angle="degree"/>
  <default>
    <default class="arm">
      <joint damping="1" range="-160 160"/>
      <geom type="capsule" size="0.04"/>
      <default class="shoulder"><geom size="0.05"/></default>
      <default class="finger">
        <joint type="slide" range="0 0.04"/>
        <geom type="box" size="0.01 0.008 0.04"/>
      </default>
      <default class="visual">
        <geom type="sphere" size="0.06" contype="0" conaffinity="0"/>
      </default>
    </default>
  </default>
  <worldbody>
    <body name="base" childclass="arm">
      <geom type="box" size="0.12 0.25 0.4" pos="0 0 0.4"/>{left}{right}
    </body>
  </worldbody>
  <contact>
    <exclude body1="base" body2="l_link2"/>
    <exclude body1="base" body2="r_link2"/>
    <exclude body1="l_link3" body2="l_link5"/>
    <exclude body1="r_link5" body2="r_link3"/>
    <exclude body1="l_finger_a" body2="l_finger_b"/>
    <exclude body1="r_finger_a" body2="r_finger_b"/>
    <exclude body1="l_hand" body2="r_hand"/>
  </contact>
  <equality>
    {left_couple}
    {right_couple}
  </equality>
  <actuator>
{actuators}
  </actuator>
</mujoco>"""


MENAGERIE = ASSETS / "menagerie"
ROBOTS = {
    "two arms": (None, ["l_tool", "r_tool"], {}),
    "ur5e": (MENAGERIE / "universal_robots_ur5e/ur5e.xml", ["attachment_site"], {}),
    "panda": (MENAGERIE / "franka_emika_panda/panda.xml", ["hand"], {"finger_joint2": 0.04}),
    "2f85": (MENAGERIE / "robotiq_2f85/2f85.xml", [], {}),
}


@functools.cache
def reports(robot):
    """Every check's report on `robot`, run once."""
    path, ee, lock = ROBOTS[robot]
    if path is None:
        path = Path(tempfile.mkdtemp()) / "two_arms.xml"
        path.write_text(two_arms())
    return validate_mjcf.run(validate_mjcf.Pair(path, ee, lock))


# Mismatches a robot shows for what the library does, each by its robot, check and kind: the
# rest of that check must hold all the same.
KNOWN = {
    ("two arms", "self_collision", "overlap at default"): (
        "pairs whose spheres overlap at the default configuration are never checked, and with "
        "the default budget of 64 spheres for 21 links l_link5's and l_link7's do (63 mm past the "
        "links), though the links are 70 mm apart there; MuJoCo has them up to 12 mm deep in 5% "
        "of configurations"
    ),
    ("two arms", "self_collision", "never touched"): (
        "pairs that never touched in the 10,000 configurations the fit samples are never "
        "checked, and contacts between the arms as rare as a few in 20,000 configurations "
        "escape them: MuJoCo has l_link4 in r_link7 and l_finger_b in r_hand up to 30 mm deep"
    ),
}

CASES = [(robot, c.__name__) for robot in ROBOTS for c in validate_mjcf.CHECKS]


@pytest.mark.parametrize(("robot", "check"), CASES)
def test_robots_are_what_mujoco_compiles(robot, check):
    report = reports(robot)[check]
    if report.skipped:
        pytest.skip(report.skipped)
    known = [
        f for (r, c, kind) in KNOWN if (r, c) == (robot, check) for f in report.kinds.get(kind, [])
    ]
    unexplained = [f for f in report.failures if f not in known]
    assert not unexplained, "\n".join([robot, *report.lines, *unexplained])


@pytest.mark.parametrize(
    ("robot", "check", "kind"),
    [
        pytest.param(*key, marks=pytest.mark.xfail(reason=why, strict=True))
        for key, why in KNOWN.items()
    ],
)
def test_known_defects_are_still_there(robot, check, kind):
    report = reports(robot)[check]
    assert not report.kinds.get(kind), "\n".join([robot, *report.lines, *report.kinds[kind]])


def test_the_two_arms_exercise_every_check():
    counts = {name: report.counts for name, report in reports("two arms").items()}
    assert counts["excludes"]["near"] > 0, "the excluded pairs come near one another"
    collision = counts["self_collision"]
    assert collision["touching"] > 100 and collision["listed"] > 100, collision
    assert counts["ik"]["solved"] >= validate_mjcf.IK_TARGETS // 2, counts["ik"]
    plans = counts["plans"]
    assert plans["blocked"] > 0 and plans["solved"] == plans["plans"], plans


def test_scene_bodies_are_what_mujoco_compiles(tmp_path, capsys):
    rng = np.random.default_rng(7)
    paths = validate_bodies.own_scenes(tmp_path)
    matched = [validate_bodies.validate(path, rng) for path in paths]
    assert all(matched), capsys.readouterr().out
