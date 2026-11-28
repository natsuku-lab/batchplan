"""Cross-checks batchplan's scene bodies (`World.bodies`, `World.load`) against MuJoCo itself.

    cd python && uv run --with mujoco python ../scripts/validate_bodies.py [scene.xml ...]

`uv run` in `python/` builds the bindings, as the Python tests do. With no argument the script
writes its own scenes to a temporary folder and checks those. For each file, MuJoCo compiles it,
and then:

- at the file's configuration, each body's `xpos` and `xquat` against `Body.pose`;
- with every free body moved to a random pose through `qpos` and every mocap body through
  `mocap_pos` and `mocap_quat`, for every colliding geom of every body, the obstacle
  `body.at(pose from xpos, xquat)` gives against MuJoCo's `geom_xpos`, `geom_xmat`, `geom_size`
  and `geom_type`. A primitive's centre and axes are compared directly, its sizes by signed
  distances 1 cm out along its axes (to 1e-5 m). An ellipsoid is batchplan's box of its radii,
  so it is compared along its axes only; a plane is batchplan's slab below its surface, so its
  surface is compared and not its extent (MuJoCo's collides as infinite). A mesh geom is a
  distance grid of its hull, and MuJoCo recentres and turns mesh frames, so every vertex of
  MuJoCo's mesh, placed in the world, must read inside the grid or within a voxel of it, and the
  vertices farthest along 14 directions (on the hull) within a voxel diagonal of its surface;
- the count: `World.load` and every body's shapes hold as many shapes as MuJoCo has colliding
  geoms (`contype` or `conaffinity` non-zero) outside the robot, the subtrees with a joint that
  are not bodies.

It prints one line per file, and each mismatch with its body, geom and both values; it exits 1 on
any mismatch, and for a file batchplan refuses (such as a free body MuJoCo aligns with its
inertial frame).
"""

import math
import sys
import tempfile
from pathlib import Path

import mujoco
import numpy as np

import batchplan as bp

TOLERANCE = 1e-5
OUT = 0.01


def matrix(q):
    """The rotation matrix of a scalar-last unit quaternion."""
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def random_quat(rng):
    """A uniformly random unit quaternion, scalar first."""
    q = rng.normal(size=4)
    return q / np.linalg.norm(q)


class Check:
    def __init__(self, path):
        self.path = path
        self.failures = []

    def near(self, what, got, wanted, tolerance=TOLERANCE):
        got, wanted = np.asarray(got, float), np.asarray(wanted, float)
        if not np.all(np.abs(got - wanted) <= tolerance):
            self.failures.append(f"{what}: batchplan {np.round(got, 6)}, MuJoCo {np.round(wanted, 6)}")

    def reads(self, what, obstacle, point, wanted, tolerance=TOLERANCE):
        self.near(f"{what} at {np.round(point, 4)}", obstacle.distance(point).value, wanted, tolerance)


def subtree(model, root):
    """The bodies of `root`'s subtree, in MuJoCo's order (depth first, as batchplan reads them)."""
    return [b for b in range(model.nbody) if b == root or is_below(model, b, root)]


def is_below(model, body, root):
    while body != 0:
        body = model.body_parentid[body]
        if body == root:
            return True
    return False


def collides(model, g):
    return model.geom_contype[g] != 0 or model.geom_conaffinity[g] != 0


def compare_primitive(check, what, obstacle, kind, center, axes, size, voxel):
    check.near(f"{what} centre", obstacle.pose.position, center)
    ours = matrix(obstacle.pose.rotation)
    g = mujoco.mjtGeom
    if kind == g.mjGEOM_SPHERE:
        check.reads(what, obstacle, center + axes[:, 0] * (size[0] + OUT), OUT)
    elif kind in (g.mjGEOM_BOX, g.mjGEOM_ELLIPSOID):
        check.near(f"{what} axes", np.abs(np.sum(ours * axes, axis=0)), [1, 1, 1])
        for i in range(3):
            check.reads(f"{what} side {i}", obstacle, center + axes[:, i] * (size[i] + OUT), OUT)
    elif kind in (g.mjGEOM_CYLINDER, g.mjGEOM_CAPSULE):
        check.near(f"{what} axis", abs(float(ours[:, 2] @ axes[:, 2])), 1.0)
        cap = size[1] + (size[0] if kind == g.mjGEOM_CAPSULE else 0.0)
        check.reads(f"{what} end", obstacle, center + axes[:, 2] * (cap + OUT), OUT)
        check.reads(f"{what} side", obstacle, center + axes[:, 0] * (size[0] + OUT), OUT)
    elif kind == g.mjGEOM_PLANE:
        check.near(f"{what} normal", abs(float(ours[:, 2] @ axes[:, 2])), 1.0)
        check.reads(f"{what} surface", obstacle, center + axes[:, 2] * OUT, OUT)
    else:
        check.failures.append(f"{what}: MuJoCo geom type {kind} is not compared")


def compare_mesh(check, what, obstacle, model, g, center, axes, voxel):
    mesh = model.geom_dataid[g]
    start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
    world = center + model.mesh_vert[start : start + count] @ axes.T
    reads = np.array([obstacle.distance(v).value for v in world])
    worst = float(reads.max())
    if worst > voxel:
        check.failures.append(f"{what}: a vertex reads {worst:.5f} outside, past the voxel {voxel}")
    directions = [np.eye(3)[i] * s for i in range(3) for s in (1, -1)]
    directions += [np.array([a, b, c]) / math.sqrt(3) for a in (1, -1) for b in (1, -1) for c in (1, -1)]
    for d in directions:
        on_hull = reads[int(np.argmax(world @ d))]
        if on_hull < -voxel * math.sqrt(3):
            check.failures.append(f"{what}: the hull vertex farthest along {np.round(d, 3)} reads {on_hull:.5f}")


def validate(path, rng):
    check = Check(path)
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    options = bp.SdfOptions()
    try:
        bodies = bp.World.bodies(path, options)
        fixed = bp.World.load(path, options)
    except bp.LoadError as e:
        print(f"{path}: refused: {e}")
        return False

    ids = {}
    for body in bodies:
        b = model.body(body.name).id
        ids[body.name] = b
        check.near(f"{body.name} position", body.pose.position, data.xpos[b])
        q = np.asarray(body.pose.rotation_scalar_first)
        check.near(f"{body.name} rotation", abs(float(q @ data.xquat[b])), 1.0)

    for body in bodies:
        b = ids[body.name]
        position, rotation = rng.uniform(-0.5, 0.5, size=3) + [0, 0, 0.5], random_quat(rng)
        if model.body_mocapid[b] >= 0:
            data.mocap_pos[model.body_mocapid[b]] = position
            data.mocap_quat[model.body_mocapid[b]] = rotation
        else:
            address = model.jnt_qposadr[model.body_jntadr[b]]
            data.qpos[address : address + 7] = np.concatenate([position, rotation])
    mujoco.mj_forward(model, data)

    shapes = 0
    for body in bodies:
        b = ids[body.name]
        pose = bp.Pose(data.xpos[b], data.xquat[b], scalar_first=True)
        placed = body.at(pose)
        geoms = [
            g
            for sub in subtree(model, b)
            for g in range(model.body_geomadr[sub], model.body_geomadr[sub] + model.body_geomnum[sub])
            if collides(model, g)
        ]
        shapes += len(placed)
        if len(placed) != len(geoms):
            check.failures.append(f"{body.name}: {len(placed)} shapes, MuJoCo {len(geoms)} colliding geoms")
            continue
        for obstacle, g in zip(placed, geoms, strict=True):
            name = model.geom(g).name or f"geom {g}"
            what = f"{body.name}/{name}"
            center, axes = data.geom_xpos[g], data.geom_xmat[g].reshape(3, 3)
            if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                compare_mesh(check, what, obstacle, model, g, center, axes, options.voxel)
            else:
                kind = mujoco.mjtGeom(int(model.geom_type[g]))
                compare_primitive(check, what, obstacle, kind, center, axes, model.geom_size[g], options.voxel)

    # Colliding geoms off the robot: in the world body, or in a root subtree with no joint, or in a
    # body batchplan returns.
    returned = set(ids.values())
    jointed = {r for r in range(1, model.nbody) if any(model.body_jntnum[s] for s in subtree(model, r))}
    off_robot = 0
    for g in range(model.ngeom):
        root = model.body_rootid[model.geom_bodyid[g]]
        if collides(model, g) and (root == 0 or root in returned or root not in jointed):
            off_robot += 1
    if len(fixed.obstacles) + shapes != off_robot:
        check.failures.append(
            f"count: {len(fixed.obstacles)} fixed + {shapes} body shapes, MuJoCo {off_robot} colliding geoms off the robot"
        )
    print(
        f"{path}: {len(bodies)} bodies with {shapes} shapes, {len(fixed.obstacles)} fixed obstacles, "
        f"{off_robot} colliding geoms off the robot in MuJoCo: "
        + ("all match" if not check.failures else f"{len(check.failures)} mismatches")
    )
    for f in check.failures:
        print(f"  {f}")
    return not check.failures


CUBES_OBJ = "\n".join(
    [
        f"v {x + (0.5 if i & 4 else -0.5)} {0.5 if i & 2 else -0.5} {0.5 if i & 1 else -0.5}"
        for x in (-1.5, 1.5)
        for i in range(8)
    ]
    + [
        f"f {a + base} {b + base} {c + base}"
        for base in (0, 8)
        for a, b, c in [
            (1, 3, 4), (1, 4, 2), (5, 6, 8), (5, 8, 7), (1, 2, 6), (1, 6, 5),
            (3, 7, 8), (3, 8, 4), (1, 5, 7), (1, 7, 3), (2, 4, 8), (2, 8, 6),
        ]
    ]
)

# The props of `tests/mjcf.rs`, with a mesh part turned and offset in its body.
PROPS = """<mujoco model="props">
  <compiler angle="radian"/>
  <asset><mesh name="cubes" file="cubes.obj" scale="0.02 0.02 0.02"/></asset>
  <default>
    <default class="prop">
      <geom type="box" size="0.02 0.03 0.04"/>
      <default class="ghost"><geom contype="0" conaffinity="0"/></default>
    </default>
    <default class="loose"><joint type="free"/></default>
  </default>
  <worldbody>
    <geom name="floor" type="plane" size="1 1 0.1"/>
    <body name="table" pos="0.6 0 0.4" euler="0 0 0.3">
      <geom type="box" size="0.3 0.4 0.02" pos="0 0 -0.02"/>
      <geom type="sphere" size="0.1" contype="0" conaffinity="0"/>
    </body>
    <body name="box" pos="0.5 0.1 0.45" quat="0.9238795 0 0 0.3826834">
      <freejoint/>
      <geom name="box" type="box" size="0.02 0.03 0.04"/>
    </body>
    <body name="can" pos="0.4 -0.2 0.43" axisangle="0 0 1 0.7">
      <joint type="free"/>
      <geom name="can" type="cylinder" size="0.03 0.05" pos="0.01 0.02 0.03" axisangle="1 0 0 1.5707963"/>
    </body>
    <body name="stack" pos="0.3 0.3 0.5" axisangle="0 0 1 0.5">
      <freejoint/>
      <geom name="base" type="ellipsoid" size="0.03 0.02 0.01" euler="0.1 0.2 0.3"/>
      <body name="inner" pos="0.1 0 0" axisangle="0 1 0 0.4">
        <body name="tip" pos="0 0.05 0" axisangle="1 0 0 0.3">
          <geom name="tip" type="capsule" size="0.01 0.05" pos="0 0 0.02"/>
          <geom name="rod" type="capsule" fromto="0 0 0 0.05 0.02 0.01" size="0.005"/>
        </body>
      </body>
    </body>
    <body name="crate" pos="0.2 -0.4 0.45" childclass="prop">
      <freejoint/>
      <geom name="crate"/>
      <geom class="ghost" type="sphere" size="0.2"/>
    </body>
    <body name="shelf" pos="0.9 0.5 0.3" euler="0.2 0 0" childclass="prop">
      <geom pos="0 0 0.1"/>
      <body name="bracket" pos="0 0.1 0" euler="0 0 0.5">
        <geom type="sphere" size="0.02" pos="0.03 0 0"/>
      </body>
    </body>
    <body name="puck" pos="0.7 -0.3 0.42">
      <joint class="loose"/>
      <geom name="puck" type="cylinder" size="0.04 0.01"/>
    </body>
    <body name="ball" pos="0.6 0.3 0.43" childclass="loose">
      <joint/>
      <geom name="ball" type="sphere" size="0.03"/>
    </body>
    <body name="part" pos="0.1 -0.2 0.5" euler="0.4 0 0.2">
      <freejoint/>
      <geom name="cubes" type="mesh" mesh="cubes" pos="0 0.1 0" euler="0 0.3 0"/>
    </body>
    <body name="tray" pos="0.2 0.3 0.42" euler="0 0 0.2" mocap="true">
      <geom name="tray" type="box" size="0.1 0.05 0.01" pos="0 0 0.01"/>
      <body name="lip" pos="0.1 0 0.02" euler="0.3 0 0">
        <geom name="lip" type="box" size="0.005 0.05 0.01"/>
      </body>
    </body>
    <body name="marker" pos="0.1 0.1 0.1">
      <freejoint/>
      <geom type="sphere" size="0.01" contype="0" conaffinity="0"/>
    </body>
    <body name="door" pos="1 0 0.5">
      <joint name="hinge" axis="0 0 1"/>
      <geom type="box" size="0.01 0.3 0.4" pos="0 0.3 0"/>
    </body>
    <body name="lidded" pos="0.8 0.2 0.45">
      <freejoint/>
      <geom type="box" size="0.05 0.05 0.05"/>
      <body name="lid" pos="0 0 0.05">
        <joint name="lid_hinge" axis="1 0 0"/>
        <geom type="box" size="0.05 0.05 0.005"/>
      </body>
    </body>
    <body name="arm">
      <joint name="shoulder" axis="0 0 1"/>
      <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03"/>
    </body>
  </worldbody>
</mujoco>"""

# A floor, a jointless table, a free mug and a mocap hand.
SPLIT = """<mujoco><worldbody>
  <geom name="floor" type="plane" size="1 1 0.1"/>
  <body name="table" pos="0.5 0 0.2"><geom type="box" size="0.3 0.3 0.2"/></body>
  <body name="mug" pos="0.5 0 0.45"><freejoint/><geom name="mug" type="cylinder" size="0.04 0.05"/></body>
  <body name="hand" pos="0 0.5 0.5" mocap="true"><geom name="hand" type="sphere" size="0.05"/></body>
</worldbody></mujoco>"""


def own_scenes(folder):
    folder = Path(folder)
    (folder / "cubes.obj").write_text(CUBES_OBJ)
    paths = []
    for name, text in [("props.xml", PROPS), ("split.xml", SPLIT)]:
        (folder / name).write_text(text)
        paths.append(folder / name)
    return paths


def main():
    rng = np.random.default_rng(7)
    with tempfile.TemporaryDirectory() as folder:
        paths = [Path(p) for p in sys.argv[1:]] or own_scenes(folder)
        ok = [validate(p, rng) for p in paths]
    sys.exit(0 if all(ok) else 1)


if __name__ == "__main__":
    main()
