"""The robot's inverse dynamics against MuJoCo's own (`mj_inverse`).

MuJoCo compiles each model's masses, armature and joints itself, so this checks what the MJCF
loader translates and the recursive Newton-Euler sweep together: on the Menagerie's Panda (its
fingers one joint here, two held together there) and UR5e, on a chain whose bodies take their
masses from their geoms, a primitive of each kind and a mesh, and on one that takes them from
geoms but for a body that has an `<inertial>` and no geoms. Damping, friction, springs and
constraints are off on MuJoCo's side: batchplan's torques have none of them.
"""

import xml.etree.ElementTree as ET

import numpy as np
import pytest

import batchplan as bp
from conftest import ASSETS

mujoco = pytest.importorskip("mujoco")

# Bodies without `<inertial>`, whose masses MuJoCo takes from their geoms.
SOLIDS = """<mujoco model="solids">
  <compiler angle="radian" meshdir="{meshes}"/>
  <asset><mesh name="link4" file="link4.obj"/></asset>
  <worldbody>
    <body name="a" pos="0 0 0.3">
      <joint name="turn" axis="0 0 1"/>
      <geom type="box" size="0.05 0.02 0.03" pos="0.2 0 0" euler="0.3 0.2 0.1"/>
      <geom type="sphere" size="0.04" pos="0.3 0.05 0" density="500"/>
      <body name="b" pos="0.4 0 0">
        <joint name="lift" axis="0 1 0" range="-2 2" armature="0.02"/>
        <geom type="capsule" fromto="0 0 0 0.25 0 0.05" size="0.03"/>
        <geom type="cylinder" size="0.03 0.05" pos="0.1 0.1 0" mass="0.7"/>
        <geom type="ellipsoid" size="0.03 0.04 0.05" pos="0 -0.1 0"/>
        <geom type="box" size="0.1 0.1 0.1" group="6"/>
        <body name="c" pos="0.3 0 0">
          <joint name="slide" type="slide" axis="1 0 0" range="0 0.2"/>
          <geom type="mesh" mesh="link4" euler="0.5 0 0"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator><motor joint="turn" gear="2" ctrlrange="-30 30"/></actuator>
</mujoco>
"""

# Masses from geoms everywhere (`inertiafromgeom="true"`), where MuJoCo keeps the `<inertial>` of a
# body with no geoms.
FROM_GEOMS = """<mujoco model="from_geoms">
  <compiler angle="radian" inertiafromgeom="true"/>
  <worldbody>
    <body name="a" pos="0 0 0.3">
      <joint name="turn" axis="0 1 0"/>
      <inertial pos="0.3 0 0.05" mass="2" diaginertia="0.01 0.02 0.03"/>
      <body name="b" pos="0.4 0 0">
        <joint name="lift" axis="0 1 0" range="-2 2"/>
        <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.05"/>
      </body>
    </body>
  </worldbody>
  <actuator><motor joint="turn" ctrlrange="-30 30"/></actuator>
</mujoco>
"""
INLINE = {"solids": SOLIDS, "from_geoms": FROM_GEOMS}


def without_meshes(path, out):
    """The model at `path` without its mesh assets and the geoms of them, written to `out`.

    The repository keeps Menagerie's models without their meshes, and their bodies give their
    `<inertial>`, so leaving the meshes out changes no mass.
    """
    tree = ET.parse(path)
    for parent in tree.getroot().iter():
        for child in list(parent):
            if child.tag == "mesh" or (child.tag == "geom" and "mesh" in child.attrib):
                parent.remove(child)
    tree.write(out)
    return out


@pytest.mark.parametrize(
    "name",
    ["franka_emika_panda/panda.xml", "universal_robots_ur5e/ur5e.xml", "solids", "from_geoms"],
)
def test_inverse_dynamics_match_mujoco(name, tmp_path):
    if name in INLINE:
        meshes = ASSETS / "franka/meshes/collision"
        path = tmp_path / f"{name}.xml"
        path.write_text(INLINE[name].format(meshes=meshes))
        compiled = path
    else:
        path = ASSETS / "menagerie" / name
        compiled = without_meshes(path, tmp_path / path.name)
    options = bp.RobotOptions(collision_model=bp.CollisionModel(), torque=bp.TorqueOptions())
    robot = bp.Robot.load(path, options)
    model = mujoco.MjModel.from_xml_path(str(compiled))
    model.dof_damping[:] = 0.0
    model.dof_frictionloss[:] = 0.0
    model.jnt_stiffness[:] = 0.0
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONSTRAINT
    data = mujoco.MjData(model)
    ours = list(robot.joint_names)
    joints = [model.joint(i).name for i in range(model.njnt)]
    # A joint MuJoCo holds to another by an equality follows it here, one for one, its torque
    # borne by the joint it follows: the Panda's fingers.
    follows = {}
    for e in range(model.neq):
        pair = [joints[model.eq_obj1id[e]], joints[model.eq_obj2id[e]]]
        follower = next(j for j in pair if j not in ours)
        follows[follower] = next(j for j in pair if j in ours)
    assert all(j in ours or j in follows for j in joints), "every joint is one of the robot's"
    rng = np.random.default_rng(3)
    for _ in range(16):
        q = rng.uniform(robot.lower, robot.upper)
        v = rng.uniform(-2.0, 2.0, robot.dof)
        a = rng.uniform(-10.0, 10.0, robot.dof)
        for i, joint in enumerate(joints):
            k = ours.index(follows.get(joint, joint))
            data.qpos[model.jnt_qposadr[i]] = q[k]
            data.qvel[model.jnt_dofadr[i]] = v[k]
            data.qacc[model.jnt_dofadr[i]] = a[k]
        mujoco.mj_inverse(model, data)
        expected = np.zeros(robot.dof)
        for i, joint in enumerate(joints):
            k = ours.index(follows.get(joint, joint))
            expected[k] += data.qfrc_inverse[model.jnt_dofadr[i]]
        assert np.abs(expected).max() > 1.0, "the state needs torque"
        torque = robot.torque(bp.JointState(q, v, a))
        np.testing.assert_allclose(torque, expected, rtol=1e-4, atol=2e-3)
