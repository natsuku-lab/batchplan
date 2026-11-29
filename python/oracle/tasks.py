"""The oracle's tasks, each measured in the simulator, never by what the planner believes.

Each sets a scene up from a seed and runs the oracle.

Each task is a function of an `Oracle` (on the scene the task names) and a seed, returning a
`Result`. `TASKS` lists them in order, with the scene each needs.
"""

import math
import time
import traceback
from dataclasses import dataclass, field

import mujoco
import numpy as np

import batchplan as bp
from oracle import duo
from oracle.oracle import Oracle, Refused, explain

TABLE_TOP = 0.70
# Every prop of the tabletop scene where a task leaves it: along the table's far edge, out of the
# way. Quaternions are scalar last.
LYING = (math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5))
PARKED = {
    "box": bp.Pose((0.9, 0.42, TABLE_TOP + 0.025)),
    "can_lying": bp.Pose((0.9, 0.22, TABLE_TOP + 0.025), LYING),
    "can_standing": bp.Pose((0.9, 0.02, TABLE_TOP + 0.05)),
    "cube": bp.Pose((0.9, -0.12, TABLE_TOP + 0.02)),
    "bar": bp.Pose((0.75, 0.3, TABLE_TOP + 0.015)),
    "bin": bp.Pose((0.52, -0.36, TABLE_TOP)),
    "bin_cube": bp.Pose((0.52, -0.36, TABLE_TOP + 0.028)),
    "peg": bp.Pose((0.9, 0.3, TABLE_TOP + 0.07)),
    "cap": bp.Pose((0.9, -0.3, TABLE_TOP)),
    "long_box": bp.Pose((0.88, 0.0, TABLE_TOP + 0.025)),
}
# How near a set-down prop must come to its goal, in the simulator.
PLACED_WITHIN = 0.01
TURNED_WITHIN = 0.1


@dataclass
class Result:
    """One run of one task, as the simulator measured it."""

    task: str
    seed: int
    device: str
    success: bool = False
    # The refusal or error that ended the run early, as the library or Python said it.
    error: str | None = None
    # How far the object (or hand) ended from its goal: meters and radians.
    position_error: float | None = None
    rotation_error: float | None = None
    # The largest joint tracking error over every motion (radians).
    tracking: float = 0.0
    # Contacts of the robot's that should not have happened: "body/body" to the deepest (m).
    touched: dict[str, float] = field(default_factory=dict)
    steps: int = 0
    planning_ms: float = 0.0
    notes: dict = field(default_factory=dict)
    expected: str | None = None


def yaw(angle: float) -> tuple[float, float, float, float]:
    """A turn about the world's z axis, scalar last."""
    return (0.0, 0.0, math.sin(angle / 2), math.cos(angle / 2))


def angle_between(a: bp.Pose, b: bp.Pose) -> float:
    """The angle of the rotation from one pose's rotation to the other's.

    From the relative rotation's vector part, which keeps small angles that an arccosine of the
    quaternions' dot product loses to single precision.
    """
    x, y, z, w = (float(c) for c in a.inverse().mul_pose(b).rotation)
    return 2.0 * math.atan2(math.sqrt(x * x + y * y + z * z), abs(w))


def axis(pose: bp.Pose, k: int = 2) -> np.ndarray:
    """A pose's axis `k` in the frame it is in."""
    unit = np.zeros(3)
    unit[k] = 1.0
    return np.asarray(pose.mul_pose(bp.Pose(unit)).position) - np.asarray(pose.position)


def axis_angle(a: bp.Pose, b: bp.Pose, k: int = 2) -> float:
    """The angle between two poses' axes `k`, either way along them."""
    dot = abs(float(np.dot(axis(a, k), axis(b, k))))
    return math.acos(min(1.0, dot))


def distance(a: bp.Pose, b: bp.Pose) -> float:
    """How far apart two poses' origins are."""
    return float(np.linalg.norm(np.subtract(a.position, b.position)))


def placed(
    o: Oracle,
    name: str,
    goal: bp.Pose,
    result: Result,
    symmetric_axis: bool = False,
    turns: int = 2,
):
    """Measures a settled prop against its goal, and says whether it got there.

    A box's turn counts up to its `turns` symmetric turns about z, a cylinder's axis either way.
    """
    o.hold(0.5)
    at = o.pose(name)
    result.position_error = distance(at, goal)
    if symmetric_axis:
        result.rotation_error = axis_angle(at, goal)
    else:
        turned = [
            goal.mul_pose(bp.Pose((0, 0, 0), yaw(2 * math.pi * k / turns))) for k in range(turns)
        ]
        result.rotation_error = min(angle_between(at, t) for t in turned)
    return result.position_error < PLACED_WITHIN and result.rotation_error < TURNED_WITHIN


def on_table(rng: np.random.Generator, x: tuple, y: tuple, z: float, turn: float = 0.0) -> bp.Pose:
    """A pose at a random spot in a box of the table, turned up to `turn` about z."""
    return bp.Pose((rng.uniform(*x), rng.uniform(*y), z), yaw(rng.uniform(-turn, turn)))


def hand_down(o: Oracle, hand: int, position) -> bp.Pose:
    """A hand at `position`, turned as at the default configuration: pointing down."""
    ready = o.robot.ee_pose(o.robot.default_q, hand)
    return bp.Pose(position, ready.rotation)


# The tasks.


def reach_both(o: Oracle, rng: np.random.Generator, result: Result) -> bool:
    """Both hands to poses at once: one plan to a pose per hand."""
    o.reset(PARKED)
    goals = [
        hand_down(o, 0, (rng.uniform(0.38, 0.5), rng.uniform(0.12, 0.3), rng.uniform(0.82, 0.92))),
        hand_down(
            o, 1, (rng.uniform(0.38, 0.5), rng.uniform(-0.3, -0.12), rng.uniform(0.82, 0.92))
        ),
    ]
    start = o.q()
    trajectory = o.reach(goals)
    errors = [distance(o.hand_pose(h), goals[h]) for h in range(2)]
    turns = [angle_between(o.hand_pose(h), goals[h]) for h in range(2)]
    result.position_error, result.rotation_error = max(errors), max(turns)
    # A pose goal may be reached on a branch far from the start: how far each joint went.
    travel = np.abs(np.asarray(trajectory.end) - start)
    result.notes["largest joint travel (rad)"] = round(float(travel.max()), 3)
    result.notes["duration (s)"] = round(trajectory.duration, 2)
    return result.position_error < 0.005 and result.rotation_error < 0.02


def pick_place(o: Oracle, rng: np.random.Generator, result: Result) -> bool:
    """Pick a box with the left hand and set it down elsewhere on the table, turned."""
    start = on_table(rng, (0.38, 0.5), (0.1, 0.24), TABLE_TOP + 0.025, math.pi / 4)
    o.reset({**PARKED, "box": start})
    goal = on_table(rng, (0.38, 0.5), (-0.06, 0.06), TABLE_TOP + 0.025, math.pi / 2)
    o.pick(0, "box")
    table = o.under(o.world(["box"]), o.holds[0][0].object.placed(goal))
    held = o.holds[0][0]
    o.place(0, bp.place_poses(held.object, goal, 0), table)
    return placed(o, "box", goal, result)


def cylinder_lying(o: Oracle, rng: np.random.Generator, result: Result) -> bool:
    """Pick a cylinder lying on its side with the right hand, and set it down lying elsewhere."""
    lying = bp.Pose((0, 0, 0), LYING)
    start = on_table(rng, (0.4, 0.5), (-0.22, -0.1), TABLE_TOP + 0.025, math.pi / 3)
    start = start.mul_pose(lying)
    o.reset({**PARKED, "can_lying": start})
    goal = on_table(rng, (0.4, 0.5), (-0.06, 0.04), TABLE_TOP + 0.025, math.pi / 3).mul_pose(lying)
    o.pick(1, "can_lying")
    held = o.holds[1][0]
    table = o.under(o.world(["can_lying"]), o.holds[1][0].object.placed(goal))
    o.place(1, bp.place_poses(held.object, goal, 8), table)
    return placed(o, "can_lying", goal, result, symmetric_axis=True)


def cylinder_standing(o: Oracle, rng: np.random.Generator, result: Result) -> bool:
    """Pick a standing cylinder with the left hand, and set it down standing elsewhere."""
    start = on_table(rng, (0.4, 0.52), (0.06, 0.2), TABLE_TOP + 0.05)
    o.reset({**PARKED, "can_standing": start})
    goal = on_table(rng, (0.38, 0.5), (-0.04, 0.06), TABLE_TOP + 0.05)
    o.pick(0, "can_standing")
    held = o.holds[0][0]
    table = o.under(o.world(["can_standing"]), o.holds[0][0].object.placed(goal))
    o.place(0, bp.place_poses(held.object, goal, 8), table)
    return placed(o, "can_standing", goal, result, symmetric_axis=True)


def handover(o: Oracle, rng: np.random.Generator, result: Result) -> bool:
    """The left hand picks a bar toward one end, hands it to the right, which sets it down."""
    start = on_table(rng, (0.4, 0.48), (0.12, 0.2), TABLE_TOP + 0.015, math.pi / 8)
    o.reset({**PARKED, "bar": start})
    o.pick(0, "bar", bp.ShapeGraspOptions(along=0.75), lift=(0.0, 0.0, 0.15))
    held, name = o.holds[0]
    task = bp.Handover(o.robot, 0, o.q(), held, 1)
    worlds = o.upload(o.world([name]))
    outcome = o.timed(bp.handover, o.device, worlds, [task]).outcomes[0]
    if isinstance(outcome, bp.TaskFailure):
        raise Refused(f"handover: {outcome}; {explain(outcome)}")
    plan = outcome[0]
    allowed = o.contact_pairs(0, name) | o.contact_pairs(1, name)
    o.execute(plan.transit, allowed)
    o.execute(plan.approach, allowed)
    o.grip(1, True, allowed)
    o.grip(0, False, allowed)
    o.execute(plan.depart, allowed)
    del o.holds[0]
    o.holds[1] = (o.measured_hold(plan.held, name), name)
    goal = on_table(rng, (0.4, 0.5), (-0.2, -0.1), TABLE_TOP + 0.015, math.pi / 4)
    table = o.under(o.world([name]), o.holds[1][0].object.placed(goal))
    o.place(1, bp.place_poses(held.object, goal, 0), table)
    return placed(o, name, goal, result)


def from_above(grasp: bp.Pose) -> bool:
    """Whether a grasp comes down on its object: the hand's z axis pointing down in its frame."""
    return float(axis(grasp)[2]) < -0.9


def peg_in_cap(o: Oracle, rng: np.random.Generator, result: Result) -> bool:
    """The left hand seats a peg in a cap the right hand holds, 1.5 mm of clearance.

    The right hand picks the cap up and holds it; the left picks the peg up from above.
    """
    peg = on_table(rng, (0.4, 0.48), (0.1, 0.2), TABLE_TOP + 0.07)
    cap = on_table(rng, (0.4, 0.48), (-0.2, -0.1), TABLE_TOP, math.pi)
    o.reset({**PARKED, "peg": peg, "cap": cap})
    # LIBRARY: a hold is one shape, and a pick's fingers may touch one part of a body: a cap
    # made of a disk and a ring of walls is gripped across two walls. So the pick sees the cap
    # as the solid cylinder around it, in place of its parts.
    world = o.world()
    parts = set(o.index["cap"])
    around = bp.Pose((0.0, 0.0, 0.05))
    solid = bp.Obstacle.cylinder((0, 0, 0), 0.0215, 0.05).placed(o.pose("cap").mul_pose(around))
    kept = [ob for k, ob in enumerate(world.obstacles) if k not in parts]
    touch = [t for t in world.touch if t.obstacle not in parts]
    world = bp.World([*kept, solid], touch=touch)

    # The right hand takes the cap from the side, its top open to the peg, and prefers its own
    # side (its z axis toward +y), its wrist away from where the left arm will come down.
    def from_the_side(grasp: bp.Pose) -> bool:
        return abs(float(axis(grasp)[2])) < 0.5

    def toward_left(grasp: bp.Pose) -> float:
        return -float(axis(solid.pose.mul_pose(grasp))[1])

    o.pick(
        1,
        "cap",
        bp.ShapeGraspOptions(along=0.4),
        lift=(0.0, 0.0, 0.15),
        world=world,
        index=len(kept),
        offset=around,
        keep=from_the_side,
        cost=toward_left,
    )
    o.pick(0, "peg", bp.ShapeGraspOptions(depth=0.01), lift=(0.0, 0.0, 0.1), keep=from_above)
    cap_held = o.holds[1][0]
    # The right hand brings the cap, upright, low and toward the left arm, which reaches over it:
    # the arms are short for a 14 cm peg over a 10 cm cap.
    middle = bp.Pose((0.42, 0.06, 0.77), o.pose("cap").mul_pose(around).rotation)
    o.reach([None, middle.mul_pose(cap_held.grasp)], holding=1)
    # Where the cap is, as the place guide gives it, and the peg seated in it: its bottom on the
    # disk, 1 cm over the cap's base, the peg 14 cm long.
    support = o.robot.ee_pose(o.q(), 1).mul_pose(cap_held.grasp.inverse())
    seat = bp.Pose((0.0, 0.0, 0.01 + 0.07 - 0.05))
    releases = bp.place_poses(o.holds[0][0].object, support.mul_pose(seat), 8)
    # Lowered 11 cm, from with the peg clear over the rim: it goes 9 cm into the cap. With less,
    # the move in begins with the peg in the cap, which the transit may not touch, and every
    # candidate stopped at `Transit: no path`, with nothing said of why.
    o.place(0, releases, [], onto=1, lower=(0.0, 0.0, -0.11))
    o.hold(0.5)
    # The peg in the cap's frame: on its axis, and as deep as the disk lets it go.
    inside = o.pose("cap").inverse().mul_pose(o.pose("peg"))
    radial = float(np.linalg.norm(np.asarray(inside.position)[:2]))
    depth = float(inside.position[2]) - (0.01 + 0.07)
    result.position_error = math.hypot(radial, depth)
    result.rotation_error = axis_angle(inside, bp.Pose.IDENTITY)
    result.notes["off the cap's axis (mm)"] = round(radial * 1e3, 1)
    result.notes["short of seated (mm)"] = round(-depth * 1e3, 1)
    return radial < 0.002 and abs(depth) < 0.003


def carry_long(o: Oracle, rng: np.random.Generator, result: Result) -> bool:
    """Two hands pick up a long box by its ends, carry it, and set it down together."""
    start = on_table(rng, (0.42, 0.48), (-0.03, 0.03), TABLE_TOP + 0.025, math.pi / 12)
    o.reset({**PARKED, "long_box": start})
    world = o.world()
    index = o.index["long_box"][0]
    obstacle = world.obstacles[index]
    support = o.under(world, obstacle)
    floor = o.top(world, support)
    options = bp.ShapeGraspOptions(along=0.75)
    # The left hand takes the end toward +y, the right the end toward -y.
    left = [g for g in o.grasps(0, obstacle, floor, options) if g.position[1] > 0.05]
    right = [g for g in o.grasps(1, obstacle, floor, options) if g.position[1] < -0.05]
    pairs = [(a, b) for a in left for b in right]
    task = bp.Pick(
        0,
        o.q(),
        index,
        [a for a, _ in pairs],
        hand=0,
        also=bp.HandGrasps(1, [b for _, b in pairs]),
        support=support,
        lift=(0.0, 0.0, 0.1),
    )
    worlds = o.upload(world)
    outcome = o.timed(bp.pick, o.device, worlds, [task]).outcomes[0]
    if isinstance(outcome, bp.TaskFailure):
        raise Refused(f"pick by two hands: {outcome}; {explain(outcome)}")
    plan = outcome[0]
    allowed = o.contact_pairs(0, "long_box") | o.contact_pairs(1, "long_box")
    o.execute(plan.transit)
    o.execute(plan.approach, allowed)
    o.grip(0, True, allowed)
    o.grip(1, True, allowed)
    o.execute(plan.depart, allowed)
    held = plan.held
    o.holds[0] = (held, "long_box")
    goal = bp.Pose(
        np.asarray(start.position)
        + np.array((rng.uniform(-0.1, -0.06), rng.uniform(-0.04, 0.04), 0.0)),
        start.rotation,
    )
    table = o.under(o.world(["long_box"]), o.holds[0][0].object.placed(goal))
    worlds = o.upload(o.world(["long_box"]))
    place = bp.Place(0, o.q(), held, bp.place_poses(held.object, goal, 0), support=table)
    outcome = o.timed(bp.place, o.device, worlds, [place]).outcomes[0]
    if isinstance(outcome, bp.TaskFailure):
        raise Refused(f"place by two hands: {outcome}; {explain(outcome)}")
    plan = outcome[0]
    o.execute(plan.transit, allowed)
    o.execute(plan.approach, allowed)
    o.grip(0, False, allowed)
    o.grip(1, False, allowed)
    o.execute(plan.depart, allowed)
    del o.holds[0]
    return placed(o, "long_box", goal, result)


def surface_of(o: Oracle, bodies: list[str], spacing: float = 0.004) -> bp.Surface:
    """Points on the top and sides of the boxes of `bodies`, with their normals.

    As the simulator has them: what cameras over the table would see of them.

    LIBRARY: `falls_into` and `rests_on` take a `Surface`, which only cameras or points make: a
    simulator's (or a caller's) known shapes have no way into one, so they are sampled here.
    """
    points, normals = [], []
    for name in bodies:
        body = o.model.body(name).id
        geoms = [g for g in range(o.model.ngeom) if o.model.geom_bodyid[g] == body]
        for g in geoms:
            assert o.model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX, "a box"
            half = o.model.geom_size[g]
            center = o.data.geom_xpos[g]
            frame = o.data.geom_xmat[g].reshape(3, 3)
            for k in range(3):
                for sign in (-1.0, 1.0):
                    normal = frame[:, k] * sign
                    if normal[2] < -0.1:
                        continue
                    u, v = (j for j in range(3) if j != k)
                    us = np.arange(-half[u], half[u] + 1e-9, spacing)
                    vs = np.arange(-half[v], half[v] + 1e-9, spacing)
                    for a in us:
                        for b in vs:
                            local = np.zeros(3)
                            local[k], local[u], local[v] = sign * half[k], a, b
                            points.append(center + frame @ local)
                            normals.append(normal)
    return bp.Surface(np.array(points), np.array(normals))


def bin_drop(o: Oracle, rng: np.random.Generator, result: Result) -> bool:
    """The right hand lets a cube fall into a bin, where `falls_into` finds room by another."""
    cube = on_table(rng, (0.4, 0.5), (-0.12, -0.04), TABLE_TOP + 0.02, math.pi / 4)
    # The cube already in the bin sits in a corner: room for another lies in the opposite one.
    corner = np.asarray(PARKED["bin"].position) + np.array((0.03, 0.03, 0.028))
    o.reset({**PARKED, "cube": cube, "bin_cube": bp.Pose(corner)})
    o.pick(1, "cube")
    held = o.holds[1][0]
    middle = np.asarray(o.pose("bin").position)
    problem = bp.RestProblem(held.object, 0, near=tuple(middle))
    falls = o.timed(bp.falls_into, o.device, [problem], [surface_of(o, ["bin", "bin_cube"])])[0]
    if not falls:
        raise Refused("falls_into: no fall into the bin")
    o.world(["cube"])
    # Falls come nearest `near` first, each costing its distance, and one onto the cube already
    # in the bin is a fall: it is held in. Those deepest under the rim (`sunk`) land on the
    # bin's floor, so they cost least.
    result.notes["falls (sunk mm)"] = sorted({round(f.sunk * 1e3) for f in falls})
    deepest = sorted(falls, key=lambda fall: -fall.sunk)[:16]
    releases = [bp.Release.from_(fall).replace(cost=-fall.sunk) for fall in deepest]
    plan = o.place(1, releases, o.index["bin"])
    o.hold(1.0)
    at = np.asarray(o.pose("cube").position)
    floor = TABLE_TOP + 0.008 + 0.02
    # How far from where the place expected it to land.
    result.position_error = distance(o.pose("cube"), plan.placed.pose)
    result.notes["cube over the bin's floor (mm)"] = round(float(at[2] - floor) * 1e3, 1)
    inside = bool(np.all(np.abs(at[:2] - middle[:2]) < 0.062 - 0.02))
    return inside and abs(at[2] - floor) < 0.005


def bin_take(o: Oracle, rng: np.random.Generator, result: Result) -> bool:
    """The right hand takes a cube out of a bin, from above, and sets it on the table."""
    o.reset(PARKED)
    world = o.world()
    floor_index = o.index["bin"][0]
    o.pick(
        1,
        "bin_cube",
        world=world,
        index=o.index["bin_cube"][0],
        support=[floor_index],
        keep=from_above,
        lift=(0.0, 0.0, 0.12),
    )
    goal = on_table(rng, (0.4, 0.5), (-0.14, -0.04), TABLE_TOP + 0.02, math.pi / 4)
    table = o.under(o.world(["bin_cube"]), o.holds[1][0].object.placed(goal))
    o.place(1, bp.place_poses(o.holds[1][0].object, goal, 0), table)
    return placed(o, "bin_cube", goal, result, turns=4)


def command(o: Oracle, state: bp.JointState, seconds: float) -> None:
    """Commands a joint state for a control period: its position and velocity, held."""
    target = np.asarray(state.position)
    o.data.ctrl[o.position] = target
    o.data.ctrl[o.velocity] = np.asarray(state.velocity)[o.fed]
    for _ in range(round(seconds / o.dt)):
        o.step(o.holding(), target)


def named(o: Oracle, contacts) -> set[str]:
    """What contacts name, the world's obstacles by the body they belong to."""
    names = set()
    owner = {k: name for name, ks in o.index.items() for k in ks}
    for contact in contacts:
        if isinstance(contact, bp.Contact.World):
            names.add(owner.get(contact.obstacle, f"fixed obstacle {contact.obstacle}"))
        elif isinstance(contact, bp.Contact.SelfCollision):
            names.add("/".join(contact.links))
    return names


def intruder_at(o: Oracle, position) -> None:
    """Puts the intruder at `position` and updates the simulator's poses."""
    o.move_mocap("intruder", position)
    mujoco.mj_forward(o.model, o.data)


def servo_intruder(o: Oracle, rng: np.random.Generator, result: Result) -> bool:
    """The left hand servos after a moving target while the intruder blocks its way.

    The target sweeps 30 cm across; the intruder comes onto its way, waits there and leaves. The
    hand slows, says what for, halts if it must, and goes on once the way is clear.
    """
    o.reset(PARKED)
    options = bp.ServoOptions(hand=0)
    start = o.hand_pose(0)
    travel = np.array((0.0, -0.3, 0.0))
    crossing = np.asarray(start.position) + 0.75 * travel + (rng.uniform(-0.02, 0.02), 0.0, 0.0)
    far = crossing + np.array((0.45, 0.0, 0.0))
    state = bp.JointState(o.q())
    statuses: dict[str, int] = {}
    slowed_for: set[str] = set()
    times = []
    step = None
    target = start
    for k in range(1000):
        t = k * options.dt
        # In from the table's far side over 0.5 s from t = 0.5 s, there until t = 4.5 s, then
        # back out the way it came: away from the arm.
        there = min(max((t - 0.5) / 0.5, 0.0), 1.0) - min(max((t - 4.5) / 0.5, 0.0), 1.0)
        intruder_at(o, far + there * (crossing - far))
        target = bp.Pose(np.asarray(start.position) + travel * min(1.0, t / 4.0), start.rotation)
        worlds = o.upload(o.world())
        begin = time.perf_counter()
        step = o.timed(bp.servo, o.device, worlds, 0, state, target, options)
        times.append(time.perf_counter() - begin)
        kind = type(step.status).__name__
        statuses[kind] = statuses.get(kind, 0) + 1
        if step.contacts:
            slowed_for |= named(o, step.contacts)
        state = step.state
        touched = len(o.measured.touched)
        command(o, state, options.dt)
        if len(o.measured.touched) > touched and "first touch" not in result.notes:
            clearance = getattr(step.status, "clearance", None)
            result.notes["first touch"] = f"{t:.2f} s, {kind}, clearance {clearance}"
    o.hold(0.3)
    result.position_error = distance(o.hand_pose(0), target)
    result.rotation_error = angle_between(o.hand_pose(0), target)
    result.notes["statuses"] = statuses
    result.notes["slowed or halted for"] = sorted(slowed_for)
    result.notes["servo step (ms)"] = round(1e3 * float(np.mean(times)), 2)
    stopped = statuses.get("Slowing", 0) + statuses.get("Halted", 0)
    return result.position_error < 0.005 and stopped > 0 and "intruder" in slowed_for


def follower_intruder(o: Oracle, rng: np.random.Generator, result: Result) -> bool:
    """A planned reach runs under a `Follower` while the intruder slides onto its way.

    The left hand's reach runs at 40% of full speed; the intruder comes in from the table's far
    side onto the middle of it. The follower replans around it and arrives.
    """
    o.reset(PARKED)
    goal = hand_down(o, 0, (rng.uniform(0.36, 0.4), rng.uniform(-0.04, 0.0), 0.86))
    worlds = o.upload(o.world())
    problem = bp.PlanProblem(0, o.q(), [goal, None])
    plans = o.timed(bp.plan, o.device, worlds, [problem])
    if plans.best(0) is None:
        raise Refused(f"plan: {plans.failures[0]}")
    trajectory = bp.Trajectory(o.robot, plans.best(0), 0.4)
    follower = bp.Follower(o.robot, 0, trajectory, 0.0)
    duration = trajectory.duration
    ahead = np.asarray(o.robot.ee_pose(trajectory.at(0.5 * duration).position, 0).position)
    away = ahead + np.array((0.45, 0.0, 0.0))
    statuses: dict[str, int] = {}
    stopped_for: set[str] = set()
    last = None
    dt = 0.01
    replans = 0
    for k in range(round((3 * duration + 6) / dt)):
        now = k * dt
        # In from the table's far side, in place before the hand is a tenth of the way.
        slid = min(max((now - 0.02 * duration) / (0.08 * duration), 0.0), 1.0)
        intruder_at(o, away + slid * (ahead - away))
        worlds = o.upload(o.world())
        tick = o.timed(follower.tick, o.device, worlds, now, o.state())
        last = tick.status
        kind = type(last).__name__
        statuses[kind] = statuses.get(kind, 0) + 1
        if isinstance(last, (bp.FollowStatus.Stopping, bp.FollowStatus.Collides)):
            stopped_for |= named(o, last.contacts)
        touched = len(o.measured.touched)
        command(o, tick.state, dt)
        if len(o.measured.touched) > touched and "first touch" not in result.notes:
            result.notes["first touch"] = f"{now:.2f} s, {kind}"
        if isinstance(last, bp.FollowStatus.Arrived):
            break
        if isinstance(last, bp.FollowStatus.Blocked):
            # LIBRARY: a blocked follower is done; the guide says to plan again from where the
            # robot rests, so the oracle plans once more and follows that.
            if replans:
                break
            replans += 1
            again = bp.PlanProblem(0, o.q(), [goal, None])
            plans = o.timed(bp.plan, o.device, worlds, [again])
            if plans.best(0) is None:
                result.notes["plan from blocked"] = str(plans.failures[0])
                break
            follower = bp.Follower(o.robot, 0, bp.Trajectory(o.robot, plans.best(0), 0.4), now)
    o.hold(0.3)
    result.position_error = distance(o.hand_pose(0), goal)
    result.rotation_error = angle_between(o.hand_pose(0), goal)
    result.notes["statuses"] = statuses
    if stopped_for:
        result.notes["stopped for"] = sorted(stopped_for)
    result.notes["planned (s)"] = round(duration, 2)
    if replans:
        result.notes["planned again from blocked"] = replans
    arrived = isinstance(last, bp.FollowStatus.Arrived)
    return arrived and statuses.get("Replanned", 0) > 0 and result.position_error < 0.005


TASKS = {
    "a": ("reach-both", duo.TABLETOP, reach_both),
    "b": ("pick-place", duo.TABLETOP, pick_place),
    "c1": ("cylinder-lying", duo.TABLETOP, cylinder_lying),
    "c2": ("cylinder-standing", duo.TABLETOP, cylinder_standing),
    "d": ("handover", duo.TABLETOP, handover),
    "e": ("peg-in-cap", duo.ASSEMBLY, peg_in_cap),
    "f": ("carry-long", duo.ASSEMBLY, carry_long),
    "g1": ("bin-drop", duo.TABLETOP, bin_drop),
    "g2": ("bin-take", duo.TABLETOP, bin_take),
    "h": ("servo-intruder", duo.TABLETOP, servo_intruder),
    "i": ("follower-intruder", duo.TABLETOP, follower_intruder),
}


def run(o: Oracle, name: str, task, seed: int, device: str) -> Result:
    """Runs one task on one seed, catching what ends it early, and measures it.

    The task is a function of the oracle, a random generator and the result it fills in.
    """
    result = Result(task=name, seed=seed, device=device)
    begin = time.perf_counter()
    try:
        result.success = bool(task(o, np.random.default_rng(seed), result))
    except Refused as refusal:
        result.error = str(refusal)
    except Exception as error:
        result.error = f"{type(error).__name__}: {error}"
        result.notes["trace"] = traceback.format_exc(limit=4)
    measured = o.measured
    result.tracking = measured.tracking
    result.touched = dict(measured.touched)
    result.steps = measured.steps
    result.planning_ms = measured.planning_ms
    result.notes["wall (s)"] = round(time.perf_counter() - begin, 1)
    if result.touched:
        result.success = False
    return result
