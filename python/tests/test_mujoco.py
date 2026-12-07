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


def test_world_sync_from_mujoco_matches_live_geoms_and_excludes_robot(tmp_path):
    import mujoco

    import batchplan as bp

    xml = """<mujoco model="sync_scene">
  <compiler angle="degree"/>
  <asset>
    <mesh name="wedge" vertex="0 0 0  0.06 0 0  0 0.06 0  0 0 0.06"/>
  </asset>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1"/>
    <geom name="visual_only" type="sphere" size="0.5" pos="0 0 1" contype="0" conaffinity="0"/>
    <body name="rack" pos="0.45 0.0 0.2" euler="0 0 30">
      <geom name="rack_base" type="box" size="0.08 0.12 0.01"/>
      <geom name="rack_post_l" type="cylinder" size="0.012 0.06" pos="0 0.1 0.07" euler="15 0 0"/>
      <geom name="rack_post_r" type="cylinder" size="0.012 0.06" pos="0 -0.1 0.07" euler="-15 0 0"/>
    </body>
    <body name="flap" pos="0.3 0.25 0.15">
      <joint name="flap_hinge" type="hinge" axis="1 0 0" range="-90 90"/>
      <geom name="flap_plate" type="box" size="0.06 0.05 0.005" pos="0 0.05 0"/>
    </body>
    <body name="wedge_prop" pos="0.35 -0.2 0.05">
      <freejoint/>
      <geom name="wedge_geom" type="mesh" mesh="wedge"/>
    </body>
    <body name="held_prop" pos="0.2 0.0 0.3">
      <freejoint/>
      <geom type="cylinder" size="0.02 0.04"/>
    </body>
    <body name="arm_base" pos="0 0 0">
      <geom type="box" size="0.05 0.05 0.05"/>
      <body name="arm_link1" pos="0 0 0.1">
        <joint name="arm_j1" axis="0 0 1" range="-180 180"/>
        <geom type="capsule" fromto="0 0 0 0 0 0.2" size="0.03"/>
      </body>
    </body>
  </worldbody>
</mujoco>"""
    robot_xml = """<mujoco model="arm">
  <compiler angle="degree"/>
  <worldbody>
    <body name="arm_base" pos="0 0 0">
      <geom type="box" size="0.05 0.05 0.05"/>
      <body name="arm_link1" pos="0 0 0.1">
        <joint name="arm_j1" axis="0 0 1" range="-180 180"/>
        <geom type="capsule" fromto="0 0 0 0 0 0.2" size="0.03"/>
      </body>
    </body>
  </worldbody>
</mujoco>"""
    scene = tmp_path / "sync_scene.xml"
    scene.write_text(xml)
    robot_path = tmp_path / "arm.xml"
    robot_path.write_text(robot_xml)
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    robot = bp.Robot.load(robot_path, bp.RobotOptions(ee_links=["arm_link1"]))

    # Swing the hinged box flap to 60 deg and move the free wedge prop.
    data.qpos[model.joint("flap_hinge").qposadr[0]] = np.deg2rad(60.0)
    mujoco.mj_forward(model, data)

    world, geoms = bp.World.sync_from_mujoco(model, data, robot=robot, exclude=["held_prop"])
    assert len(world.named("floor")) == 1
    assert len(world.named("rack")) == 3
    assert len(world.named("flap")) == 1
    assert len(world.named("wedge_prop")) == 1
    # Robot, visual-only geom, and excluded body are omitted.
    assert world.named("arm_base") == []
    assert world.named("arm_link1") == []
    assert world.named("held_prop") == []
    assert world.named("visual_only") == []
    assert len(world) == 6
    # Each geom it added by its id, and none of those it left out.
    assert sorted(geoms.values()) == list(world), "every obstacle came from one geom"
    omitted = ("held_prop", "arm_base", "arm_link1")
    left_out = {model.geom("visual_only").id} | {
        g for g in range(model.ngeom) if model.body(model.geom_bodyid[g]).name in omitted
    }
    assert not left_out & set(geoms), geoms

    # Verify live flap position and rotated rack cylinders match MuJoCo geom_xpos to 1e-5 m.
    flap_gid = model.geom("flap_plate").id
    flap_obs = world[geoms[flap_gid]]
    assert geoms[flap_gid] in world.named("flap")
    np.testing.assert_allclose(flap_obs.pose.position, data.geom_xpos[flap_gid], atol=1e-5)
    for gname in ("rack_base", "rack_post_l", "rack_post_r"):
        gid = model.geom(gname).id
        obs = world[geoms[gid]]
        assert obs.name == "rack", "named for its body"
        np.testing.assert_allclose(obs.pose.position, data.geom_xpos[gid], atol=1e-5)

    # Swing flap to -45 deg and re-sync: obstacle tracks live pose directly.
    data.qpos[model.joint("flap_hinge").qposadr[0]] = np.deg2rad(-45.0)
    mujoco.mj_forward(model, data)
    world2, geoms2 = bp.World.sync_from_mujoco(model, data, robot=robot, exclude=["held_prop"])
    flap_obs2 = world2[geoms2[flap_gid]]
    np.testing.assert_allclose(flap_obs2.pose.position, data.geom_xpos[flap_gid], atol=1e-5)
    assert np.linalg.norm(flap_obs2.pose.position - flap_obs.pose.position) > 0.05


def test_sync_from_mujoco_skips_excluded_high_poly_meshes_and_held_from_mujoco_body(tmp_path):
    """Cached sync_from_mujoco skips excluded meshes and Held.from_mujoco_body keeps offsets."""
    import time

    import batchplan as bp

    mujoco = pytest.importorskip("mujoco")

    # Build a 20,000-vertex excluded visual mesh on the robot + a small colliding scene mesh +
    # a multi-geom mug body whose origin is at its base z = 0 (offset cuboid + handle + mesh rim).
    rng = np.random.default_rng(0)
    big_pts = rng.uniform(-0.05, 0.05, size=(20_000, 3))
    big_str = " ".join(f"{x:.4f} {y:.4f} {z:.4f}" for x, y, z in big_pts)
    rim_verts = (
        "-0.03 -0.03 0  0.03 -0.03 0  0.03 0.03 0  -0.03 0.03 0  "
        "-0.03 -0.03 0.01  0.03 -0.03 0.01  0.03 0.03 0.01  -0.03 0.03 0.01"
    )
    xml = f"""<mujoco model="mesh_perf_and_held">
  <asset>
    <mesh name="huge_robot_visual" vertex="{big_str}"/>
    <mesh name="small_wedge" vertex="0 0 0  0.08 0 0  0 0.06 0  0 0 0.05"/>
    <mesh name="mug_rim" vertex="{rim_verts}"/>
  </asset>
  <worldbody>
    <geom name="table" type="box" pos="0 0 -0.02" size="0.5 0.5 0.02"/>
    <body name="arm_base" pos="0 0 0">
      <geom type="mesh" mesh="huge_robot_visual" contype="0" conaffinity="0"/>
      <body name="arm_link1" pos="0.3 0 0.2">
        <joint name="arm_j1" axis="0 0 1" range="-180 180"/>
        <geom type="capsule" fromto="0 0 0 0 0 0.05" size="0.02"/>
      </body>
    </body>
    <body name="scene_wedge" pos="0.5 0.2 0.02">
      <geom name="wedge_g" type="mesh" mesh="small_wedge"/>
    </body>
    <body name="coffee_mug" pos="0.3 0 0.1">
      <geom name="mug_body" type="box" pos="0 0 0.048" size="0.035 0.035 0.048"/>
      <geom name="mug_handle" type="cylinder" pos="0.045 0 0.05" size="0.01 0.025"/>
      <geom name="mug_rim_g" type="mesh" mesh="mug_rim" pos="0 0 0.096"/>
    </body>
  </worldbody>
</mujoco>"""
    robot_xml = """<mujoco model="arm">
  <worldbody>
    <body name="arm_base" pos="0 0 0">
      <body name="arm_link1" pos="0.3 0 0.2">
        <joint name="arm_j1" axis="0 0 1" range="-180 180"/>
        <geom type="capsule" fromto="0 0 0 0 0 0.05" size="0.02"/>
      </body>
    </body>
  </worldbody>
</mujoco>"""
    scene = tmp_path / "perf.xml"
    scene.write_text(xml)
    rpath = tmp_path / "arm.xml"
    rpath.write_text(robot_xml)
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    robot = bp.Robot.load(rpath, bp.RobotOptions(ee_links=["arm_link1"]))

    # 1st call populates cache; 2nd call must NOT convert the 20k excluded robot vertices.
    w1, _ = bp.World.sync_from_mujoco(model, data, robot=robot, exclude=["coffee_mug"])
    assert len(w1.named("scene_wedge")) == 1
    t0 = time.perf_counter()
    for _ in range(10):
        w2, _ = bp.World.sync_from_mujoco(model, data, robot=robot, exclude=["coffee_mug"])
    avg_ms = (time.perf_counter() - t0) * 1e3 / 10.0
    assert len(w2.named("scene_wedge")) == 1
    assert avg_ms < 5.0, f"cached sync_from_mujoco took {avg_ms:.2f} ms (expected < 5 ms)"

    # Held.from_mujoco_body builds multi-geom Held preserving body-frame origin & offsets.
    q = robot.default_q
    held = bp.Held.from_mujoco_body(model, data, "coffee_mug", robot, 0, q)
    assert len(held.parts) == 2
    np.testing.assert_allclose(held.object.pose.position, [0.0, 0.0, 0.048], atol=1e-5)
    np.testing.assert_allclose(held.object_pose(robot, q).position, [0.3, 0.0, 0.1], atol=1e-5)
    # Table sits 10 cm below mug base (z = 0 vs base z = 0.1): zero contacts on CPU and GPU.
    dev = bp.Device.cpu(robot)
    worlds = dev.upload([w2])
    contacts = dev.contacts(worlds, [0], q.reshape(1, -1), 0.0, holding=[[held]])
    assert contacts == ((),)
    # Table raised to z = 0.08 (still 2 cm below mug base z = 0.1): still zero contacts (would
    # have plunged 28 mm deep if Held wiped the +0.048 m local offset).
    high_table = bp.World([bp.Obstacle.cuboid([0.3, 0.0, 0.06], [0.2, 0.2, 0.02])])
    worlds_high = dev.upload([high_table])
    assert dev.contacts(worlds_high, [0], q.reshape(1, -1), 0.0, holding=[[held]]) == ((),)


def test_observe_grasp_across_a_lift():
    """Only object/pad contacts count; a common rigid lift leaves the grasp unchanged."""
    import mujoco

    from batchplan.mujoco import observe_grasp

    model = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <worldbody>
        <body name="hand" mocap="true">
          <site name="tcp" pos=".01 0 0" euler="30 0 0"/>
          <geom name="left" type="box" size=".01 .01 .02" pos="-.059 0 0"/>
          <geom name="right" type="box" size=".01 .01 .02" pos=".059 0 0"/>
          <geom name="palm" type="box" size=".03 .01 .02" pos="0 -.06 0"/>
          <geom name="spare" type="sphere" size=".014" pos=".3 0 0"/>
        </body>
        <flexcomp name="cloth" type="grid" dim="2" count="3 3 1" spacing=".02 .02 .02"
                  radius=".001" mass=".02" pos=".3 0 .01"><edge equality="true"/></flexcomp>
        <body name="cargo">
          <freejoint/>
          <body name="shell">
            <geom name="barrel" type="box" size=".05 .02 .02"/>
          </body>
        </body>
      </worldbody>
    </mujoco>""")
    data = mujoco.MjData(model)
    joint_start = model.jnt_qposadr[model.body("cargo").jntadr[0]]
    cargo = data.qpos[joint_start : joint_start + 7]

    def sample():
        mujoco.mj_forward(model, data)
        return observe_grasp(data, body="cargo", site="tcp", pads=("left", "right", "spare"))

    before = sample()
    assert before.touching == {"left", "right"}
    assert any(model.geom("spare").id in pair and -1 in pair for pair in data.contact.geom), (
        "the spare pad touches only the flex"
    )

    cargo[:3] = data.mocap_pos[0] = [0, 0, 0.3]
    cargo[3:] = data.mocap_quat[0] = [np.cos(0.6), 0, 0, np.sin(0.6)]
    lifted = sample()
    assert lifted.touching == before.touching
    assert lifted.drift_from(before) == pytest.approx((0, 0), abs=1e-6)

    # Move the body off the fingers but against the palm in the rotated hand frame.
    cargo[:3] += np.array([np.sin(1.2), -np.cos(1.2), 0]) * 0.043
    cargo[3:] = [np.cos(0.7), 0, 0, np.sin(0.7)]
    missed = sample()
    assert missed.touching == set()
    assert any(
        set(pair) == {model.geom("palm").id, model.geom("barrel").id} for pair in data.contact.geom
    ), "the palm still touches the barrel"
    assert missed.drift_from(before) == pytest.approx((0.043, 0.2), abs=1e-6)
