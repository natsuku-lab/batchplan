"""Cross-checks batchplan's MJCF robots (`Robot.load`) against MuJoCo itself.

    cd python && uv run python ../scripts/validate_mjcf.py model.xml [--ee SITE_OR_BODY ...] \
        [--lock JOINT=VALUE ...]

`uv run` in `python/` builds the bindings and brings MuJoCo, as the Python tests do (the dev
group's `mujoco-core`). The robot loads with `RobotOptions(ee_links=--ee, lock_joints=--lock)` and
spheres fitted to its geometry. MuJoCo leaves out meshes whose files are missing (through
`MjSpec`), as batchplan does those of geoms that do not collide; where a colliding geom's is
missing, batchplan loads with an empty `CollisionModel` and only what needs no geometry is
compared. Each check measures against MuJoCo's compile of the same file, with configurations drawn
within MuJoCo's joint ranges and every joint that follows another (`<equality><joint>`) set by its
polynomial, since `mj_forward` does not enforce equalities:

1. joints: batchplan's are the hinge and slide joints an actuator drives (every one, without
   actuators), less followers and locked joints, each once and after the joints that move it
   (batchplan numbers them breadth first, which it says where that is not MuJoCo's `qpos` order),
   with MuJoCo's `jnt_range` as limits and unlimited hinges continuous. Where batchplan plans with
   a joint MuJoCo lacks, every check that needs the mapping fails;
2. forward kinematics: at 200 configurations, every robot body's pose against `xpos` and `xquat`
   and every `--ee` frame's against MuJoCo's body of that name, or its site (`site_xpos`,
   `site_xmat`), to 1e-5 m and 1e-5 rad. Bodies below a joint no actuator drives (a loop's, which
   MuJoCo settles by simulating) are not compared;
3. contact excludes: `CollisionModel.ignores` holds every `<exclude>` pair, and at 2,000
   configurations `Device.contacts` never lists one within 2 cm (MuJoCo's distances say how often
   the pairs come that near); skipped for a model without excludes;
4. self-collision: at 2,000 configurations, every pair of robot bodies MuJoCo has in contact
   (`data.contact` with `dist < 0`, which leaves out excluded and parent-child pairs) is a pair
   `Device.contacts(..., 0)` lists, but where it is shallower than the gaps `Robot.qualify`
   measures on the two links, each at most the fit's 5 mm tolerance. Each miss is named by why:
   its pair's spheres overlap at the default configuration, the pair never touched in the fit's
   samples, it is adjacent past bodies without geometry, or the spheres are apart. The pairs
   batchplan lists that MuJoCo has apart (`mj_geomDistance`) are counted, with the farthest; they
   are bounded only by a limit on overhang, which these fits do not set. MuJoCo must have some
   pair in contact;
5. IK: 50 targets, MuJoCo's hand frames at random configurations batchplan finds clear of
   collision: each solution `solve_ik` returns puts MuJoCo's frames within `IkOptions`'
   tolerances of them;
6. plans: three boxes where random configurations put the hand, each 10% of the robot's reach
   across and leaving at least half the configurations that clear the robot clear (fewer than
   three fails), added to MuJoCo's model and to a world; four plans between collision-free
   configurations, those whose straight line runs through a box first: every 5 ms sample of
   every trajectory has no contact between the robot and a box deeper than 0.1 mm in MuJoCo;
7. coverage: points on the surface of every colliding geom MuJoCo has on the robot (a mesh's
   vertices and face centres, a lattice on a primitive) lie within the spheres the world is
   checked against (`Robot.spheres`) that ride on that link, plus the fit's 5 mm tolerance, at
   three configurations. It reads neither random contacts nor `qualify`.

A call a check makes that raises a `batchplan.Error` fails that check, and the others report.
It prints a line per check with what it measured, then each mismatch, and exits 1 on any
mismatch or a model either side refuses. `python/tests/test_mujoco.py` runs the same checks on a
two-armed robot of primitives and on the Menagerie models in `assets/menagerie`.
"""

import argparse
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

import batchplan as bp

FK_TOLERANCE = 1e-5
CONFIGURATIONS = 200
CONTACT_CONFIGURATIONS = 2000
COVERAGE_CONFIGURATIONS = 3
NEAR = 0.02
IK_TARGETS = 50
PLANS = 4
BOX_SCALE = 0.05
SAMPLE_HZ = 200.0
PLAN_DEPTH = 1e-4
# A contact or a distance MuJoCo and batchplan both measure, in f32 against f64.
SLACK = 1e-5
SHOWN = 8


@dataclass
class Report:
    """What one check measured: a line per measure, a line per mismatch, and counts by name.

    `kinds` names the mismatches that have one cause, by the cause, so that a known one can be
    told from the rest; each is also in `failures`.
    """

    check: str
    lines: list[str] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    counts: dict[str, float] = field(default_factory=dict)
    skipped: str | None = None
    kinds: dict[str, list[str]] = field(default_factory=dict)

    def fail(self, text, kind=None):
        self.failures.append(text)
        if kind:
            self.kinds.setdefault(kind, []).append(text)

    def unmapped(self, pair):
        """Fails the check where batchplan plans with joints MuJoCo lacks, as a renamed one."""
        if pair.mapped():
            return False
        lacking = [n for n, j in zip(pair.robot.joint_names, pair.dofs, strict=True) if j is None]
        self.fail(f"batchplan plans with joints MuJoCo lacks: {lacking}")
        return True


def spec_of(path):
    """MuJoCo's spec of `path` without the meshes whose files are missing and the geoms of them,
    and how many of those geoms collide."""
    spec = mujoco.MjSpec.from_file(str(path))
    folder = Path(path).parent / (spec.meshdir or "")
    # A mesh without a name is named by its file, as MuJoCo names it.
    named = {m.name or Path(m.file).stem: m for m in spec.meshes}
    missing = {n for n, m in named.items() if not (folder / m.file).exists()}
    colliding = 0
    for g in list(spec.geoms):
        if g.type == mujoco.mjtGeom.mjGEOM_MESH and g.meshname in missing:
            colliding += bool(g.contype or g.conaffinity)
            spec.delete(g)
    for name in missing:
        spec.delete(named[name])
    return spec, len(missing), colliding


def quat_angle(a, b):
    """The angle between two scalar-first unit quaternions (radians)."""
    out = np.zeros(4)
    conj = np.array([a[0], -a[1], -a[2], -a[3]])
    mujoco.mju_mulQuat(out, conj, np.asarray(b, float))
    return 2 * math.atan2(float(np.linalg.norm(out[1:])), abs(float(out[0])))


def mat_quat(mat):
    out = np.zeros(4)
    mujoco.mju_mat2Quat(out, np.asarray(mat, float).reshape(9))
    return out


def poly(c, x):
    return c[0] + c[1] * x + c[2] * x**2 + c[3] * x**3 + c[4] * x**4


class Pair:
    """A robot file as MuJoCo compiles it and as batchplan loads it, with the joints mapped."""

    def __init__(self, path, ee=(), lock=None):
        self.path = Path(path)
        self.ee = list(ee)
        self.lock = dict(lock or {})
        self.spec, self.missing, colliding = spec_of(path)
        # Without the meshes of colliding geoms, only what needs no geometry is compared.
        self.collision = colliding == 0
        self.model = self.spec.compile()
        self.data = mujoco.MjData(self.model)
        options = bp.RobotOptions(ee_links=self.ee, lock_joints=self.lock)
        if not self.collision:
            options = options.replace(collision_model=bp.CollisionModel())
        self.robot = bp.Robot.load(self.path, options)
        self.device = bp.Device.cpu(self.robot)
        self.empty = self.device.upload([bp.World()])
        m = self.model
        self.joint = {m.joint(j).name: j for j in range(m.njnt)}
        self.followers = {}
        for e in range(m.neq):
            if int(m.eq_type[e]) == int(mujoco.mjtEq.mjEQ_JOINT) and m.eq_obj2id[e] >= 0:
                self.followers[int(m.eq_obj1id[e])] = (int(m.eq_obj2id[e]), m.eq_data[e, :5])
        self.dofs = [self.joint.get(name) for name in self.robot.joint_names]
        self.robot_bodies = robot_bodies(m)
        self.names = {b: m.body(b).name for b in range(m.nbody)}
        self.geoms = {b: [] for b in range(m.nbody)}
        for g in range(m.ngeom):
            if m.geom_contype[g] or m.geom_conaffinity[g]:
                self.geoms[int(m.geom_bodyid[g])].append(g)
        self._qualification = None

    def qualification(self):
        if self._qualification is None:
            self._qualification = {q.link: q for q in self.robot.qualify().links}
        return self._qualification

    def mapped(self):
        """Whether every joint batchplan plans with is a joint of MuJoCo's."""
        return all(j is not None for j in self.dofs)

    def random_q(self, rng, n):
        """`n` configurations in batchplan's joint order, within MuJoCo's ranges."""
        m = self.model
        lower, upper = np.array(self.robot.lower), np.array(self.robot.upper)
        for i, j in enumerate(self.dofs):
            if m.jnt_limited[j]:
                lower[i], upper[i] = m.jnt_range[j]
        return rng.uniform(lower, upper, size=(n, len(self.dofs))).astype(np.float32)

    def qpos(self, q):
        """MuJoCo's `qpos` for batchplan's configuration `q`."""
        m = self.model
        out = m.qpos0.copy()
        for j, v in zip(self.dofs, q, strict=True):
            out[m.jnt_qposadr[j]] = v
        for name, v in self.lock.items():
            out[m.jnt_qposadr[self.joint[name]]] = v
        for _ in range(len(self.followers)):
            for f, (leader, c) in self.followers.items():
                fa, la = m.jnt_qposadr[f], m.jnt_qposadr[leader]
                out[fa] = m.qpos0[fa] + poly(c, out[la] - m.qpos0[la])
        return out

    def set(self, q, model=None, data=None):
        """Puts MuJoCo at `q` with its kinematics and contacts computed."""
        if model is None:
            model, data = self.model, self.data
        data.qpos[:] = self.qpos(q)
        mujoco.mj_forward(model, data)

    def frame(self, name, data=None):
        """MuJoCo's pose of a hand frame, a body or a site, as position and scalar-first quat: a
        body of the name before a site, as batchplan keeps the body's name."""
        data = self.data if data is None else data
        body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body >= 0:
            return data.xpos[body].copy(), data.xquat[body].copy()
        site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, name)
        return data.site_xpos[site].copy(), mat_quat(data.site_xmat[site])

    def body_distance(self, a, b, distmax):
        """The least `mj_geomDistance` between the colliding geoms of bodies `a` and `b`."""
        best = distmax
        for g1 in self.geoms[a]:
            for g2 in self.geoms[b]:
                best = min(
                    best, mujoco.mj_geomDistance(self.model, self.data, g1, g2, distmax, None)
                )
        return best


def robot_bodies(m):
    """Bodies of root subtrees with a joint that are not free bodies: the robot, as batchplan
    reads it."""
    roots = {}
    for b in range(1, m.nbody):
        roots.setdefault(int(m.body_rootid[b]), []).append(b)
    out = []
    for root, bodies in roots.items():
        joints = [
            j for b in bodies for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b])
        ]
        free = [j for j in joints if int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)]
        if joints and not (len(joints) == 1 and free and m.jnt_bodyid[free[0]] == root):
            out.extend(bodies)
    return out


def driven(m):
    """Joints an actuator drives, directly or through a fixed tendon; every joint without any."""
    if m.nu == 0:
        return set(range(m.njnt))
    out = set()
    for a in range(m.nu):
        kind, target = int(m.actuator_trntype[a]), int(m.actuator_trnid[a, 0])
        if kind in (int(mujoco.mjtTrn.mjTRN_JOINT), int(mujoco.mjtTrn.mjTRN_JOINTINPARENT)):
            out.add(target)
        elif kind == int(mujoco.mjtTrn.mjTRN_TENDON):
            first = m.tendon_adr[target]
            for w in range(first, first + m.tendon_num[target]):
                if int(m.wrap_type[w]) == int(mujoco.mjtWrap.mjWRAP_JOINT):
                    out.add(int(m.wrap_objid[w]))
    return out


def moving(m, j):
    kinds = (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)
    return int(m.jnt_type[j]) in [int(k) for k in kinds]


def joints(pair, rng):
    report = Report("joints")
    m, robot = pair.model, pair.robot
    bodies = set(pair.robot_bodies)
    on_robot = [j for j in range(m.njnt) if m.jnt_bodyid[j] in bodies]
    locked = {pair.joint[n] for n in pair.lock if n in pair.joint}
    for name in pair.lock:
        if name not in pair.joint:
            report.failures.append(f"--lock names '{name}', which MuJoCo has no joint of")
    actuated = driven(m)
    expected = [
        j
        for j in on_robot
        if moving(m, j) and j in actuated and j not in pair.followers and j not in locked
    ]
    others = [m.joint(j).name for j in on_robot if not moving(m, j)]
    names = list(robot.joint_names)
    wanted = [m.joint(j).name for j in expected]
    if sorted(names) != sorted(wanted) or len(set(names)) != len(names):
        report.failures.append(f"batchplan plans with {names}, MuJoCo's driven joints are {wanted}")
    report.counts.update(dof=len(names), followers=len(pair.followers), locked=len(locked))
    report.lines.append(
        f"joints: {len(names)} planned, {len(pair.followers)} following another, {len(locked)} "
        f"locked, {len(on_robot) - len(expected) - len(pair.followers) - len(locked) - len(others)}"
        " driven by none (a loop's)"
        + (f", {len(others)} ball or free, not compared" if others else "")
    )
    if report.unmapped(pair):
        return report
    # Every joint comes after the joints above it.
    position = {j: i for i, j in enumerate(pair.dofs)}
    for i, j in enumerate(pair.dofs):
        above = [a for a in pair.dofs if a != j and is_above(m, a, j)]
        late = [m.joint(a).name for a in above if position[a] > i]
        if late:
            report.failures.append(f"{m.joint(j).name} comes before {late}, which move it")
    qpos_order = sorted(pair.dofs, key=lambda j: m.jnt_qposadr[j])
    if pair.dofs != qpos_order:
        report.lines.append(
            "  batchplan's order is not MuJoCo's qpos order: map configurations by name "
            f"({names[:4]}... against {[m.joint(j).name for j in qpos_order][:4]}...)"
        )
    continuous = list(robot.continuous)
    for i, j in enumerate(pair.dofs):
        name = m.joint(j).name
        if m.jnt_limited[j]:
            lo, hi = m.jnt_range[j]
            got = (robot.lower[i], robot.upper[i])
            if abs(got[0] - lo) > SLACK * max(1, abs(lo)) or abs(got[1] - hi) > SLACK * max(
                1, abs(hi)
            ):
                report.failures.append(f"{name}: limits {got}, MuJoCo {(float(lo), float(hi))}")
        elif int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_HINGE) and not continuous[i]:
            report.failures.append(
                f"{name}: MuJoCo's hinge is unlimited, batchplan's not continuous"
            )
    return report


def is_above(m, a, j):
    """Whether joint `a` moves joint `j`: on `j`'s body before it, or on a body above."""
    ba, bj = m.jnt_bodyid[a], m.jnt_bodyid[j]
    if ba == bj:
        return a < j
    b = bj
    while b != 0:
        b = m.body_parentid[b]
        if b == ba:
            return True
    return False


def compared_bodies(pair):
    """Robot bodies whose pose the planned, locked and following joints give."""
    m = pair.model
    settled = set(pair.dofs) | set(pair.followers) | {pair.joint[n] for n in pair.lock}
    out = []
    for b in pair.robot_bodies:
        chain, ok = b, True
        while chain != 0:
            first, count = m.body_jntadr[chain], m.body_jntnum[chain]
            if any(j not in settled for j in range(first, first + count)):
                ok = False
            chain = m.body_parentid[chain]
        if ok:
            out.append(b)
    return out


def forward_kinematics(pair, rng):
    report = Report("forward kinematics")
    if report.unmapped(pair):
        return report
    robot = pair.robot
    bodies = compared_bodies(pair)
    worst = {}
    for k, q in enumerate(pair.random_q(rng, CONFIGURATIONS)):
        pair.set(q)
        frames = []
        for b in bodies:
            name = pair.names[b]
            frames.append((name, robot.link_pose(q, name), pair.data.xpos[b], pair.data.xquat[b]))
        for hand, name in enumerate(pair.ee):
            position, quat = pair.frame(name)
            frames.append((f"hand {hand} ({name})", robot.ee_pose(q, hand), position, quat))
        for name, pose, position, quat in frames:
            if pose is None:
                worst[name] = (math.inf, math.inf, k)
                continue
            dp = float(np.linalg.norm(np.asarray(pose.position) - position))
            dr = quat_angle(pose.rotation_scalar_first, quat)
            if dp + dr > sum(worst.get(name, (0, 0, 0))[:2]):
                worst[name] = (dp, dr, k)
    dp = max((w[0] for w in worst.values()), default=0.0)
    dr = max((w[1] for w in worst.values()), default=0.0)
    report.counts.update(position=dp, rotation=dr, bodies=len(bodies))
    skipped = len(pair.robot_bodies) - len(bodies)
    report.lines.append(
        f"forward kinematics: {len(bodies)} bodies and {len(pair.ee)} hand frames at "
        f"{CONFIGURATIONS} configurations: worst {dp:.1e} m, {dr:.1e} rad"
        + (f"; {skipped} bodies below a loop's joints not compared" if skipped else "")
    )
    bad = sorted(
        ((name, w) for name, w in worst.items() if w[0] > FK_TOLERANCE or w[1] > FK_TOLERANCE),
        key=lambda item: -(item[1][0] + item[1][1]),
    )
    for name, (p, r, k) in bad[:SHOWN]:
        what = "no such link" if math.isinf(p) else f"{p:.2e} m and {r:.2e} rad off"
        report.failures.append(f"{name}: {what} at configuration {k}")
    if len(bad) > SHOWN:
        report.failures.append(f"... and {len(bad) - SHOWN} more frames")
    return report


def excluded_pairs(pair):
    m = pair.model
    bodies = set(pair.robot_bodies)
    pairs = []
    for signature in m.exclude_signature:
        a, b = int(signature) >> 16, int(signature) & 0xFFFF
        if a in bodies and b in bodies:
            pairs.append((a, b))
    return pairs


def excludes(pair, rng):
    report = Report("contact excludes")
    names = pair.names
    pairs = excluded_pairs(pair)
    model = pair.robot.collision_model
    for a, b in pairs:
        if not model.ignores(names[a], names[b]):
            report.failures.append(
                f"<exclude body1='{names[a]}' body2='{names[b]}'> is not ignored"
            )
    report.counts.update(pairs=len(pairs), ignored=len(model.ignored_pairs()))
    line = (
        f"contact excludes: {len(pairs)} pairs, {len(pairs) - len(report.failures)} ignored by the "
        f"collision model (of the {len(model.ignored_pairs())} pairs it ignores)"
    )
    if not pairs:
        report.skipped = "the model excludes no pair of robot bodies"
        return report
    if not pair.collision or report.unmapped(pair):
        report.lines.append(line)
        return report
    excluded = {frozenset((names[a], names[b])) for a, b in pairs}
    qs = pair.random_q(rng, CONTACT_CONFIGURATIONS)
    contacts = pair.device.contacts(pair.empty, [0] * len(qs), qs, NEAR)
    near = listed = 0
    for q, found in zip(qs, contacts, strict=True):
        pair.set(q)
        if any(pair.body_distance(a, b, NEAR) < NEAR for a, b in pairs):
            near += 1
        touching = [c for c in found if isinstance(c, bp.Contact.SelfCollision)]
        for c in touching:
            links = frozenset(part.name for part in c.parts)
            if links in excluded:
                listed += 1
                if listed <= SHOWN:
                    report.failures.append(
                        f"{tuple(links)} is excluded and listed at {c.distance:.4f} m"
                    )
    if listed > SHOWN:
        report.failures.append(f"... {listed} listings of excluded pairs in all")
    report.counts.update(near=near, listed=listed)
    report.lines.append(
        f"{line}; at {len(qs)} configurations, MuJoCo has an excluded pair within {NEAR} m in "
        f"{near}, batchplan lists one {listed} times"
    )
    return report


def placed_model_spheres(pair, q):
    """Each link's spheres as the collision model gives them, placed at `q`, by link name."""
    out = {}
    for link, spheres in pair.robot.collision_model.spheres.items():
        pose = pair.robot.link_pose(q, link)
        spheres = np.asarray(spheres, float)
        if pose is None or not len(spheres):
            continue
        rotation = rotation_of(pose.rotation_scalar_first)
        centers = spheres[:, :3] @ rotation.T + np.asarray(pose.position)
        out[link] = np.column_stack([centers, spheres[:, 3]])
    return out


def rotation_of(quat):
    out = np.zeros(9)
    mujoco.mju_quat2Mat(out, np.asarray(quat, float))
    return out.reshape(3, 3)


def overlapping_at_default(pair):
    """Pairs of links whose spheres, buffers included, overlap at the default configuration."""
    buffers = pair.robot.collision_model.self_collision_buffer
    placed = placed_model_spheres(pair, pair.robot.default_q)
    links = sorted(placed)
    out = set()
    for i, a in enumerate(links):
        for b in links[i + 1 :]:
            sa, sb = placed[a], placed[b]
            apart = np.linalg.norm(sa[:, None, :3] - sb[None, :, :3], axis=2)
            reach = sa[:, None, 3] + sb[None, :, 3] + buffers.get(a, 0.0) + buffers.get(b, 0.0)
            if np.any(apart < reach):
                out.add(frozenset((a, b)))
    return out


def solid_parent(pair, b):
    """The nearest body above `b` with colliding geoms: the link batchplan pairs it with as
    adjacent."""
    m = pair.model
    while b != 0:
        b = int(m.body_parentid[b])
        if pair.geoms[b]:
            return b
    return None


# Why a pair MuJoCo has in contact goes unlisted: kinds of `Report.kinds`.
MISSED = {
    "overlap at default": "a pair whose spheres overlap at the default configuration, never checked",
    "never touched": "a pair the collision model ignores as never touching in its samples",
    "adjacent": "a pair adjacent past bodies without geometry, never checked",
    "spheres apart": "a checked pair whose spheres are apart",
}


def self_collision(pair, rng):
    report = Report("self-collision")
    if not pair.collision:
        report.skipped = "the meshes of colliding geoms are missing: no geometry to compare"
        return report
    if report.unmapped(pair):
        return report
    m, names = pair.model, pair.names
    bodies = set(pair.robot_bodies)
    qualified = pair.qualification()
    model = pair.robot.collision_model
    at_default = overlapping_at_default(pair)
    # The surface a link's spheres leave out, as `qualify` measures it, but no more than the fit's
    # tolerance: a fit covers its link to within that, and spheres that shrank leave more out,
    # which `qualify`, measuring those spheres, would allow. `coverage` checks the spheres
    # against MuJoCo's geometry itself.
    tolerance = bp.SphereOptions().tolerance
    # How far apart two links batchplan lists may be is bounded only by a limit on overhang,
    # which the fit here has none of.
    limit = bp.SphereOptions().max_overhang

    def gap(link):
        q = qualified.get(link)
        return min(q.gap, tolerance) if q else 0.0

    def kind(a, b):
        if not model.ignores(a, b):
            return "spheres apart"
        if frozenset((a, b)) in at_default:
            return "overlap at default"
        ia, ib = m.body(a).id, m.body(b).id
        if solid_parent(pair, ia) == ib or solid_parent(pair, ib) == ia:
            return "adjacent"
        return "never touched"

    qs = pair.random_q(rng, CONTACT_CONFIGURATIONS)
    contacts = pair.device.contacts(pair.empty, [0] * len(qs), qs, 0.0)
    touching = listed = apart = beyond = 0
    missed = {k: 0 for k in MISSED}
    deep = {k: 0 for k in MISSED}
    worst_apart = (0.0, None, None)
    worst_missed = (0.0, None, None)
    for k, (q, found) in enumerate(zip(qs, contacts, strict=True)):
        pair.set(q)
        theirs = {}
        d = pair.data
        for i in range(d.ncon):
            a, b = int(m.geom_bodyid[d.contact.geom1[i]]), int(m.geom_bodyid[d.contact.geom2[i]])
            if d.contact.dist[i] < 0 and a in bodies and b in bodies and a != b:
                key = frozenset((names[a], names[b]))
                theirs[key] = max(theirs.get(key, 0.0), -float(d.contact.dist[i]))
        pairs = [c.parts for c in found if isinstance(c, bp.Contact.SelfCollision)]
        ours = {frozenset(part.name for part in parts) for parts in pairs}
        touching += len(theirs)
        listed += len(ours)
        for key, depth in theirs.items():
            if key in ours:
                continue
            a, b = sorted(key)
            why = kind(a, b)
            missed[why] += 1
            if depth > gap(a) + gap(b) + SLACK:
                deep[why] += 1
                if deep[why] <= SHOWN:
                    report.fail(
                        f"{a} and {b} are {depth * 1e3:.2f} mm deep in MuJoCo at configuration {k}, "
                        f"past their gaps ({(gap(a) + gap(b)) * 1e3:.2f} mm), unlisted: "
                        f"{MISSED[why]}",
                        why,
                    )
            if depth > worst_missed[0]:
                worst_missed = (depth, (a, b), k)
        for key in ours - set(theirs):
            a, b = sorted(key)
            bound = math.inf if limit is None else 2 * limit
            distance = pair.body_distance(m.body(a).id, m.body(b).id, 1.0)
            if distance > 0:
                apart += 1
            if distance > worst_apart[0]:
                worst_apart = (distance, (a, b), k)
            if distance > bound + SLACK:
                beyond += 1
                if beyond <= SHOWN:
                    report.fail(
                        f"{a} and {b} are listed at configuration {k}, {distance * 1e3:.2f} mm apart "
                        f"in MuJoCo, past the limit on overhang twice ({bound * 1e3:.2f} mm)"
                    )
    for why, n in deep.items():
        if n > SHOWN:
            report.fail(f"... {n} unlisted contacts past the gaps in all: {MISSED[why]}", why)
    if beyond > SHOWN:
        report.fail(f"... {beyond} listings past the limit in all")
    if touching == 0:
        report.fail(f"MuJoCo has no pair of robot bodies in contact at {len(qs)} configurations")
    report.counts.update(
        touching=touching,
        missed=sum(missed.values()),
        deep=sum(deep.values()),
        apart=apart,
        beyond=beyond,
        listed=listed,
    )
    report.lines.append(
        f"self-collision at {len(qs)} configurations: MuJoCo has {touching} pairs of bodies in "
        f"contact, batchplan lists {listed}; {sum(missed.values())} of MuJoCo's unlisted ("
        + ", ".join(
            f"{missed[w]} {w}, {deep[w]} of them past the gaps" for w in MISSED if missed[w]
        )
        + ")"
        + (
            f", the deepest {worst_missed[0] * 1e3:.2f} mm ({worst_missed[1][0]}, "
            f"{worst_missed[1][1]}, configuration {worst_missed[2]})"
            if worst_missed[1]
            else ""
        )
    )
    report.lines.append(
        f"  of batchplan's listings, {apart} are apart in MuJoCo"
        + (
            f", the farthest {worst_apart[0] * 1e3:.2f} mm ({worst_apart[1][0]}, "
            f"{worst_apart[1][1]}, configuration {worst_apart[2]})"
            if worst_apart[1]
            else ""
        )
        + (
            "; unbounded: the fit has no limit on overhang"
            if limit is None
            else f"; {beyond} farther than twice the limit on overhang"
        )
    )
    return report


def surface(m, g, spacing):
    """Points on geom `g`'s surface in its own frame: a mesh's vertices and face centres, a
    lattice about `spacing` apart on a primitive's."""
    kind, size = int(m.geom_type[g]), m.geom_size[g]
    t = mujoco.mjtGeom

    def ball(n):
        # Fibonacci points on the unit sphere.
        k = np.arange(n) + 0.5
        z = 1 - 2 * k / n
        phi = k * math.pi * (3 - math.sqrt(5))
        r = np.sqrt(1 - z * z)
        return np.column_stack([r * np.cos(phi), r * np.sin(phi), z])

    def count(area):
        return max(16, int(area / spacing**2))

    def ring(radius, z):
        n = max(8, int(2 * math.pi * radius / spacing))
        a = np.linspace(0, 2 * math.pi, n, endpoint=False)
        return np.column_stack([radius * np.cos(a), radius * np.sin(a), np.full(n, z)])

    if kind == int(t.mjGEOM_MESH):
        mesh = m.geom_dataid[g]
        v0, nv = m.mesh_vertadr[mesh], m.mesh_vertnum[mesh]
        f0, nf = m.mesh_faceadr[mesh], m.mesh_facenum[mesh]
        vertices = m.mesh_vert[v0 : v0 + nv].astype(float)
        faces = m.mesh_face[f0 : f0 + nf]
        return np.vstack([vertices, vertices[faces].mean(axis=1)])
    if kind == int(t.mjGEOM_SPHERE):
        return ball(count(4 * math.pi * size[0] ** 2)) * size[0]
    if kind == int(t.mjGEOM_ELLIPSOID):
        return ball(count(4 * math.pi * max(size) ** 2)) * size
    if kind in (int(t.mjGEOM_CAPSULE), int(t.mjGEOM_CYLINDER)):
        r, h = size[0], size[1]
        side = [ring(r, z) for z in np.linspace(-h, h, max(2, int(2 * h / spacing) + 1))]
        if kind == int(t.mjGEOM_CAPSULE):
            cap = ball(count(4 * math.pi * r * r)) * r
            ends = [cap[cap[:, 2] >= 0] + [0, 0, h], cap[cap[:, 2] < 0] - [0, 0, h]]
        else:
            discs = [ring(rr, 0) for rr in np.linspace(0, r, max(2, int(r / spacing) + 1))]
            disc = np.vstack(discs)
            ends = [disc + [0, 0, h], disc - [0, 0, h]]
        return np.vstack(side + ends)
    if kind == int(t.mjGEOM_BOX):
        axes = [np.linspace(-s, s, max(2, int(2 * s / spacing) + 1)) for s in size]
        faces = []
        for i in range(3):
            j, k = [a for a in range(3) if a != i]
            u, w = np.meshgrid(axes[j], axes[k])
            for sign in (-1, 1):
                face = np.zeros((u.size, 3))
                face[:, i], face[:, j], face[:, k] = sign * size[i], u.ravel(), w.ravel()
                faces.append(face)
        return np.vstack(faces)
    return np.zeros((0, 3))


def coverage(pair, rng):
    report = Report("coverage")
    if not pair.collision:
        report.skipped = "the meshes of colliding geoms are missing: no geometry to compare"
        return report
    if report.unmapped(pair):
        return report
    m, robot = pair.model, pair.robot
    tolerance = bp.SphereOptions().tolerance
    qs = pair.random_q(rng, COVERAGE_CONFIGURATIONS)
    links = [b for b in pair.robot_bodies if pair.geoms[b]]
    # Which of the spheres the world is checked against (`Robot.spheres`) ride on each link:
    # those still in place in its frame across the configurations, its own and those of links
    # fixed to it, which move as it does.
    spheres = [np.asarray(robot.spheres(q), float) for q in qs]
    frames = {b: [robot.link_pose(q, pair.names[b]) for q in qs] for b in links}
    surfaces = {}
    for b in links:
        surfaces[b] = [(g, surface(m, g, tolerance)) for g in pair.geoms[b]]
    worst, outside, points = {}, 0, 0
    for b in links:
        name = pair.names[b]
        if any(f is None for f in frames[b]):
            report.fail(f"{name}: no such link")
            continue
        local = []
        for f, s in zip(frames[b], spheres, strict=True):
            rotation = rotation_of(f.rotation_scalar_first)
            local.append((s[:, :3] - np.asarray(f.position)) @ rotation)
        rides = np.max([np.linalg.norm(x - local[0], axis=1) for x in local], axis=0) < 1e-4
        if not rides.any():
            report.fail(f"{name}: no sphere moves with it, though MuJoCo collides its geoms")
            continue
        for q, s in zip(qs, spheres, strict=True):
            pair.set(q)
            own = s[rides]
            for g, local_points in surfaces[b]:
                world = (
                    pair.data.geom_xpos[g] + local_points @ pair.data.geom_xmat[g].reshape(3, 3).T
                )
                beyond = np.full(len(world), np.inf)
                for start in range(0, len(world), 4096):
                    chunk = world[start : start + 4096]
                    d = (
                        np.linalg.norm(chunk[:, None, :] - own[None, :, :3], axis=2)
                        - own[None, :, 3]
                    )
                    beyond[start : start + 4096] = d.min(axis=1)
                points += len(world)
                out = beyond > tolerance + SLACK
                outside += int(out.sum())
                if out.any() and beyond.max() > worst.get(name, (0.0, 0))[0]:
                    worst[name] = (float(beyond.max()), int(out.sum()))
    for name, (distance, n) in sorted(worst.items(), key=lambda item: -item[1][0])[:SHOWN]:
        report.fail(
            f"{name}: {n} points of MuJoCo's geometry outside its spheres by more than the "
            f"{tolerance * 1e3:g} mm tolerance, the farthest by {distance * 1e3:.2f} mm"
        )
    report.counts.update(points=points, outside=outside)
    report.lines.append(
        f"coverage: {points} points on the surfaces of MuJoCo's geoms of {len(links)} links at "
        f"{len(qs)} configurations, {outside} outside their links' spheres by more than "
        f"{tolerance * 1e3:g} mm"
    )
    return report


def ik(pair, rng):
    report = Report("IK")
    if not pair.ee:
        report.skipped = "no --ee frames to target"
        return report
    if report.unmapped(pair):
        return report
    options = bp.IkOptions()
    # Reachable as IK solves: where configurations clear of collision put the hands.
    samples = pair.random_q(rng, 20 * IK_TARGETS)
    found = pair.device.contacts(pair.empty, [0] * len(samples), samples, 0.0)
    free = [q for q, c in zip(samples, found, strict=True) if not c][:IK_TARGETS]
    targets = []
    for q in free:
        pair.set(q)
        targets.append(tuple(bp.Pose(*pair.frame(name), scalar_first=True) for name in pair.ee))
    problems = [bp.IkProblem(0, poses) for poses in targets]
    result = bp.solve_ik(pair.device, pair.empty, problems)
    solved = [(index, solutions) for index, solutions in enumerate(result) if solutions]
    worst_p = worst_r = 0.0
    for index, solutions in solved:
        pair.set(solutions.best)
        for hand, (name, target) in enumerate(zip(pair.ee, targets[index], strict=True)):
            position, quat = pair.frame(name)
            dp = float(np.linalg.norm(position - np.asarray(target.position)))
            dr = quat_angle(quat, target.rotation_scalar_first)
            worst_p, worst_r = max(worst_p, dp), max(worst_r, dr)
            if dp > options.position_tolerance + SLACK or dr > options.rotation_tolerance + SLACK:
                report.failures.append(
                    f"target {index}, hand {hand} ({name}): solved, and {dp * 1e3:.3f} mm and "
                    f"{dr:.2e} rad off in MuJoCo (tolerances {options.position_tolerance} m, "
                    f"{options.rotation_tolerance} rad)"
                )
    if not solved:
        report.failures.append(f"IK solved none of {len(targets)} reachable targets")
    report.counts.update(
        targets=len(targets), solved=len(solved), position=worst_p, rotation=worst_r
    )
    report.lines.append(
        f"IK: {len(solved)} of {len(targets)} targets solved; in MuJoCo, the hands {worst_p * 1e3:.3f} "
        f"mm and {worst_r:.1e} rad from them at worst (tolerances "
        f"{options.position_tolerance * 1e3:g} mm, {options.rotation_tolerance:g} rad)"
    )
    return report


def plans(pair, rng):
    report = Report("plans")
    if not pair.collision:
        report.skipped = "the meshes of colliding geoms are missing: no geometry to compare"
        return report
    if report.unmapped(pair):
        return report
    robot = pair.robot
    half = BOX_SCALE * robot.reach
    samples = pair.random_q(rng, 400)
    items = [0] * len(samples)
    clear = sum(not c for c in pair.device.contacts(pair.empty, items, samples, 0.0))
    # Each box where a configuration has the hand, but not where the robot always is, as about
    # its base: one that leaves at least half the configurations clear of the robot clear.
    centers = []
    for i in rng.permutation(len(samples)):
        box = bp.Obstacle.cuboid(robot.ee_pose(samples[i]).position, (half, half, half))
        found = pair.device.contacts(pair.device.upload([bp.World([box])]), items, samples, 0.0)
        if sum(not c for c in found) >= clear / 2:
            centers.append(box.pose.position)
        if len(centers) == 3:
            break
    spec, _, _ = spec_of(pair.path)
    names = [f"validate_mjcf box {k}" for k in range(len(centers))]
    for name, c in zip(names, centers, strict=True):
        spec.worldbody.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[half] * 3,
            pos=c,
            contype=0x7FFFFFFF,
            conaffinity=0x7FFFFFFF,
        )
    if len(centers) < 3:
        report.fail(
            f"{len(centers)} of 3 boxes leave half the configurations clear: nowhere to plan around"
        )
        return report
    model = spec.compile()
    data = mujoco.MjData(model)
    boxes = {model.geom(name).id for name in names}
    bodies = set(pair.robot_bodies)
    world = bp.World([bp.Obstacle.cuboid(c, (half, half, half)) for c in centers])
    worlds = pair.device.upload([world])

    def deepest(q):
        """The deepest contact between the robot and a box in MuJoCo at `q`, and its body."""
        pair.set(q, model, data)
        depth, body = 0.0, None
        for i in range(data.ncon):
            g1, g2 = int(data.contact.geom1[i]), int(data.contact.geom2[i])
            if (g1 in boxes) == (g2 in boxes):
                continue
            other = int(model.geom_bodyid[g2 if g1 in boxes else g1])
            if other in bodies and -data.contact.dist[i] > depth:
                depth, body = -float(data.contact.dist[i]), model.body(other).name
        return depth, body

    found = pair.device.contacts(worlds, [0] * len(samples), samples, 0.0)
    free = [q for q, c in zip(samples, found, strict=True) if not c and deepest(q)[0] == 0.0]
    candidates = [(free[i], free[i + 1]) for i in range(0, len(free) - 1, 2)]
    # Pairs whose straight line runs through a box first, so the plans must go around.
    line = np.linspace(0, 1, 21)
    blocks = [any(deepest(a + t * (b - a))[0] > 0 for t in line) for a, b in candidates]
    order = sorted(range(len(candidates)), key=lambda i: not blocks[i])[:PLANS]
    chosen = [candidates[i] for i in order]
    blocked = sum(blocks[i] for i in order)
    if not chosen:
        report.failures.append("no two collision-free configurations among the samples")
        return report
    result = bp.plan(pair.device, worlds, [bp.PlanProblem(0, a, b) for a, b in chosen])
    planned = [(i, p) for i, p in enumerate(result) if not isinstance(p, bp.PlanFailure)]
    checked, worst = 0, (0.0, None, None, None)
    for index, path in planned:
        positions = bp.Trajectory(robot, path).sample(SAMPLE_HZ).positions
        for k, q in enumerate(positions):
            depth, body = deepest(q)
            checked += 1
            if depth > worst[0]:
                worst = (depth, body, index, k / SAMPLE_HZ)
            if depth > PLAN_DEPTH:
                report.failures.append(
                    f"plan {index} at {k / SAMPLE_HZ:.3f} s: {body} {depth * 1e3:.2f} mm into a box"
                )
    if len(report.failures) > SHOWN:
        report.failures[SHOWN:] = [f"... {len(report.failures) - SHOWN} more samples"]
    solved = len(planned)
    if not solved:
        report.failures.append(f"none of {len(chosen)} plans solved: {list(result)}")
    report.counts.update(
        plans=len(chosen), solved=solved, blocked=blocked, samples=checked, depth=worst[0]
    )
    report.lines.append(
        f"plans: {solved} of {len(chosen)} solved among {len(centers)} boxes {2 * half * 1e3:.0f} mm wide "
        f"({blocked} with the straight line through one); {checked} samples at {SAMPLE_HZ:g} Hz, "
        + (
            f"the deepest {worst[0] * 1e3:.3f} mm ({worst[1]}, plan {worst[2]} at {worst[3]:.3f} s)"
            if worst[1]
            else "none touching a box"
        )
    )
    return report


# `coverage` comes last so that adding it left each other check's draws as they were.
CHECKS = [joints, forward_kinematics, excludes, self_collision, ik, plans, coverage]


def run(pair, seed=0):
    """Every check on `pair` by name, each with its own generator, so that one's draws do not
    move another's."""
    out = {}
    for i, check in enumerate(CHECKS):
        try:
            out[check.__name__] = check(pair, np.random.default_rng([seed, i]))
        except bp.Error as e:
            # A call the check makes refused: that check fails, and the others still report.
            report = Report(check.__name__.replace("_", " "))
            report.fail(f"{type(e).__name__}: {e}")
            out[check.__name__] = report
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model", type=Path)
    parser.add_argument("--ee", nargs="*", default=[], help="hand frames: sites or bodies")
    parser.add_argument("--lock", nargs="*", default=[], help="JOINT=VALUE")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    lock = {}
    for item in args.lock:
        name, _, value = item.partition("=")
        lock[name] = float(value)
    try:
        pair = Pair(args.model, args.ee, lock)
    except (bp.Error, ValueError) as e:
        print(f"{args.model}: refused: {e}")
        return 1
    print(
        f"{args.model}: {pair.robot.dof} joints, {pair.robot.hands} hands, "
        f"{len(pair.robot_bodies)} robot bodies"
        + (f"; {pair.missing} mesh files missing" if pair.missing else "")
        + ("" if pair.collision else ", colliding geoms' among them: kinematics only")
    )
    failed = False
    for report in run(pair, args.seed).values():
        if report.skipped:
            print(f"{report.check}: skipped: {report.skipped}")
            continue
        for line in report.lines:
            print(line)
        for failure in report.failures:
            print(f"  MISMATCH {failure}")
        failed |= bool(report.failures)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
