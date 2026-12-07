"""A scripted policy that plans with batchplan and acts in MuJoCo, whose state is the truth.

`Oracle` owns the robot, its device and the simulator. Each operation reads the simulator into a
world, makes one or two of the library's documented calls, and runs what they return on the
simulated robot, measuring what happened there. Glue the library could have spared a user is
marked `LIBRARY:` where it is written.
"""

import copy
import math
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeVar

import mujoco
import numpy as np

import batchplan as bp
from oracle.description import Actuators, Description

# How long the simulator runs after a motion's end, holding its last state, before the next.
SETTLE = 0.3
# How long a gripper takes to close or open.
GRIP = 0.5
# Pairs of the simulator's bodies, by name, that may touch.
Pairs = frozenset[frozenset[str]]
NONE: Pairs = frozenset()
Result = TypeVar("Result")


@dataclass
class Measured:
    """What the simulator saw while the oracle ran its motions."""

    steps: int = 0
    tracking: float = 0.0
    touched: dict[str, float] = field(default_factory=dict)
    planning_ms: float = 0.0

    def touch(self, pair: str, depth: float) -> None:
        """Records a contact that should not have happened, keeping the deepest."""
        self.touched[pair] = min(self.touched.get(pair, 0.0), depth)


class Refused(Exception):
    """A call returned no plan: its failure, as the library said it."""


def holding(plan: bp.TaskPlan) -> bp.Held:
    """What a pick's plan holds."""
    effect = plan.effect
    assert isinstance(effect, bp.Held), "a pick holds what it picked up"
    return effect


def explain(failure: bp.TaskFailure) -> str:
    """The failure as the library says it, and the contacts that stopped its candidates most."""
    pairs: dict[str, int] = {}
    for stop in failure.candidates:
        for contact in stop.contacts[:2]:
            match contact:
                case bp.Contact.World(part=part, against=against):
                    pair = f"{part} against {against}"
                case bp.Contact.SelfCollision(parts=(one, other)):
                    pair = f"{one} against {other}"
            pairs[pair] = pairs.get(pair, 0) + 1
    common = sorted(pairs.items(), key=lambda item: -item[1])[:6]
    return f"{failure}; contacts {dict(common)}"


class Oracle:
    """The robot, its device and its worlds, and the simulator they plan for.

    Args:
        scene: An MJCF scene that includes the robot.
        description: The robot's description.
        device: "cpu" or "gpu".
        robot: The robot, if already loaded (`description.load()` otherwise).
        support: What props stand on, by its name in the scene: a task's `support`.
    """

    def __init__(
        self,
        scene: Path,
        description: Description,
        device: str = "cpu",
        robot: bp.Robot | None = None,
        support: str = "table",
    ) -> None:
        """Makes the robot's device, loads the scene into MuJoCo and batchplan, and maps them."""
        self.description: Description = description
        self.support: str = support
        self.robot: bp.Robot = robot or description.load()
        self.device: bp.Device = (
            bp.Device.gpu(self.robot) if device == "gpu" else bp.Device.cpu(self.robot)
        )
        self.device.warmup()
        self.on_gpu: bool = device == "gpu"
        if self.on_gpu:
            self.warm_holding()
        self.model: mujoco.MjModel = mujoco.MjModel.from_xml_path(str(scene))
        self.data: mujoco.MjData = mujoco.MjData(self.model)
        self.dt: float = self.model.opt.timestep
        self.fixed: bp.World = bp.World.load(scene)
        self.fixed.add_always_touching(self.robot)
        self.bodies: dict[str, bp.Body] = {body.name: body for body in bp.World.bodies(scene)}
        names = self.robot.joint_names
        joints = [self.model.joint(name) for name in names]
        self.qpos: np.ndarray = np.array([j.qposadr[0] for j in joints])
        self.qvel: np.ndarray = np.array([j.dofadr[0] for j in joints])
        actuators = Actuators.of(self.model, list(names))
        self.position: np.ndarray = actuators.position
        # The joints with a velocity term, and their actuators.
        self.fed: np.ndarray = actuators.velocity >= 0
        self.velocity: np.ndarray = actuators.velocity[self.fed]
        self.fingers: list[int] = [
            self.model.actuator(hand.actuator).id for hand in description.hands
        ]
        # The robot's bodies: every body under the root of a planned joint's body.
        roots = {int(self.model.body_rootid[self.model.jnt_bodyid[j.id]]) for j in joints}
        self.robot_bodies: set[int] = {
            b for b in range(self.model.nbody) if int(self.model.body_rootid[b]) in roots
        }
        self.measured: Measured = Measured()
        # What each hand holds: its hold, and the body's name.
        self.holds: dict[int, tuple[bp.Held, str]] = {}
        self.grippers: list[bp.Gripper] = [
            self.robot.gripper(k, bp.GripperCalibration(hand.gap, 0.0, hand.closed_joints))
            for k, hand in enumerate(description.hands)
        ]

    def warm_onto(self, support: bp.Held, held: bp.Held) -> None:
        """Builds the GPU kernels of the three robots a place of `held` onto `support` runs on.

        As `docs/robots.md` says: holding the support, holding both, and holding both with the
        object let touch the support.
        """
        holding = self.robot.attach(support.attachment(self.robot))
        touching = held.replace(touch_links=[*held.touch_links, bp.RobotPart.Held(support.hand)])
        for robot in (
            holding,
            holding.attach(held.attachment(holding)),
            holding.attach(touching.attachment(holding)),
        ):
            self.device.with_robot(robot).warmup()

    def warm_holding(self) -> None:
        """Builds the GPU kernels for holding something in each hand, and in every hand at once.

        As the lifecycle in `AGENTS.md` says: otherwise the first call that holds builds them
        inside its planning time.
        """
        box = bp.Obstacle.cuboid((0.0, 0.0, 0.0), (0.02, 0.02, 0.02))
        grasp = bp.Pose((0.0, 0.0, 0.0))
        hands = range(len(self.description.hands))
        holds = [bp.Held(hand, box, grasp) for hand in hands]
        if len(hands) > 1:
            others = [bp.Grip(hand, grasp) for hand in hands if hand != 0]
            holds.append(bp.Held(0, box, grasp, also=others))
        for held in holds:
            holding = self.robot.attach(held.attachment(self.robot))
            self.device.with_robot(holding).warmup()

    # The simulator.

    def reset(self, placements: dict[str, bp.Pose] | None = None) -> None:
        """Puts the robot home, its fingers open and the props at `placements`, and settles."""
        mujoco.mj_resetData(self.model, self.data)
        q = np.asarray(self.robot.default_q)
        self.data.qpos[self.qpos] = q
        for hand in self.description.hands:
            for name, value in hand.joints.items():
                self.data.qpos[self.model.joint(name).qposadr[0]] = value
        # Placements may name every scene's props; this scene places its own.
        mine = {name: pose for name, pose in (placements or {}).items() if name in self.bodies}
        for name, pose in mine.items():
            address = self.model.joint(name).qposadr[0]
            self.data.qpos[address : address + 3] = pose.position
            self.data.qpos[address + 3 : address + 7] = pose.rotation_scalar_first
        self.data.ctrl[self.position] = q
        self.data.ctrl[self.velocity] = 0.0
        for k, hand in enumerate(self.description.hands):
            self.data.ctrl[self.fingers[k]] = hand.open
        mujoco.mj_forward(self.model, self.data)
        self.measured = Measured()
        self.holds = {}
        self.hold(SETTLE, check=False)

    def q(self) -> np.ndarray:
        """The robot's joints, in `robot.joint_names` order."""
        return self.data.qpos[self.qpos].astype(np.float32)

    def state(self) -> bp.JointState:
        """The robot's joints, measured, with their velocities."""
        return bp.JointState(self.q(), self.data.qvel[self.qvel].astype(np.float32))

    def pose(self, body: str) -> bp.Pose:
        """Where the simulator has a body now."""
        b = self.model.body(body).id
        return bp.Pose(self.data.xpos[b], self.data.xquat[b], scalar_first=True)

    def hand_pose(self, hand: int) -> bp.Pose:
        """Where the simulator has a hand's frame: its site or body, turned as its frame is."""
        description = self.description.hands[hand]
        rotation = np.zeros(4)
        try:
            site = self.model.site(description.at).id
            position, matrix = self.data.site_xpos[site], self.data.site_xmat[site]
        except KeyError:
            body = self.model.body(description.at).id
            position, matrix = self.data.xpos[body], self.data.xmat[body]
        mujoco.mju_mat2Quat(rotation, matrix)
        at = bp.Pose(position, rotation, scalar_first=True)
        return at.mul_pose(description.frame.pose)

    def move_mocap(self, body: str, position: np.ndarray) -> None:
        """Puts a mocap body at `position`."""
        mocap = self.model.body(body).mocapid[0]
        self.data.mocap_pos[mocap] = position

    def step(self, allowed: Pairs = NONE, target: np.ndarray | None = None) -> None:
        """One physics step, recording the tracking error and the contacts not `allowed`.

        The error is how far the joints are from `target`; `allowed` holds pairs of body names.
        """
        if target is not None:
            error = float(np.max(np.abs(self.data.qpos[self.qpos] - target)))
            self.measured.tracking = max(self.measured.tracking, error)
        mujoco.mj_step(self.model, self.data)
        self.measured.steps += 1
        for k in range(self.data.ncon):
            contact = self.data.contact[k]
            if contact.dist >= 0.0:
                continue
            a = int(self.model.geom_bodyid[contact.geom1])
            b = int(self.model.geom_bodyid[contact.geom2])
            if a not in self.robot_bodies and b not in self.robot_bodies:
                continue
            pair = tuple(sorted((self.model.body(a).name, self.model.body(b).name)))
            if frozenset(pair) in allowed:
                continue
            self.measured.touch("/".join(pair), float(contact.dist))

    def holding(self) -> Pairs:
        """The contacts the fingers of every hand that holds something make with it."""
        pairs = NONE
        for hand, (_, name) in self.holds.items():
            pairs |= self.contact_pairs(hand, name)
        return pairs

    def hold(self, seconds: float, allowed: Pairs = NONE, *, check: bool = True) -> None:
        """Steps the simulator with the commands as they are."""
        allowed = allowed | self.holding()
        for _ in range(round(seconds / self.dt)):
            if check:
                self.step(allowed)
            else:
                mujoco.mj_step(self.model, self.data)

    def execute(self, trajectory: bp.Trajectory, allowed: Pairs = NONE) -> None:
        """Streams a trajectory to the servos, one state per physics step, then settles.

        What the hands hold, they may touch.
        """
        allowed = allowed | self.holding()
        duration = trajectory.duration
        for k in range(math.ceil(duration / self.dt) + 1):
            state = trajectory.at(min(k * self.dt, duration))
            target = np.asarray(state.position)
            self.data.ctrl[self.position] = target
            self.data.ctrl[self.velocity] = np.asarray(state.velocity)[self.fed]
            self.step(allowed, target)
        self.hold(SETTLE, allowed)

    def grip(self, hand: int, *, closed: bool, allowed: Pairs = NONE) -> None:
        """Closes or opens a hand's fingers and waits for them."""
        description = self.description.hands[hand]
        self.data.ctrl[self.fingers[hand]] = description.closed if closed else description.open
        self.hold(GRIP, allowed)

    def contact_pairs(self, hand: int, body: str) -> Pairs:
        """The contacts a hand's fingers may make with a body it grasps."""
        fingers = self.robot.finger_links(hand)
        return frozenset(frozenset((finger, body)) for finger in fingers)

    # The library's view of the simulator.

    def world(self, without: Iterable[str] = ()) -> bp.World:
        """The fixed scene and every body where the simulator has it now, but `without`.

        Each obstacle is named for its body (`World.named`). A body a hand holds may touch that
        hand's links.
        """
        without = set(without)
        world = copy.copy(self.fixed)
        for name, body in self.bodies.items():
            if name not in without:
                world.add_body(body, self.pose(name))
        for hand, (_, name) in self.holds.items():
            touch = bp.Touch(self.robot.hand_links(hand))
            for k in world.named(name):
                world[k] = world[k].replace(touch=[*world[k].touch, touch])
        return world

    def top(self, world: bp.World, support: list[int]) -> float:
        """The height of the highest top among `support`, which stand unrotated."""
        return max(float(world[k].bounds().upper_corner[2]) for k in support)

    def timed(self, call: Callable[..., Result], *args: object) -> Result:
        """A call of the library, its time added to the planning time."""
        begin = time.perf_counter()
        result = call(*args)
        self.measured.planning_ms += 1e3 * (time.perf_counter() - begin)
        return result

    def upload(self, *worlds: bp.World) -> bp.Worlds:
        """The worlds, uploaded, the time counted as planning."""
        return self.timed(self.device.upload, list(worlds))

    # Operations.

    def reach(self, goals: Sequence[bp.Pose | None], holding: int | None = None) -> bp.Trajectory:
        """Moves the hands to poses by one plan, carrying what hand `holding` holds.

        `None` keeps that arm still.
        """
        held, name = self.holds[holding] if holding is not None else (None, None)
        worlds = self.upload(self.world([name] if name else []))
        problem = bp.PlanProblem(0, self.q(), goals, holding=[held] if held else [])
        path = self.timed(bp.plan, self.device, worlds, [problem])[0]
        if isinstance(path, bp.PlanFailure):
            raise Refused(f"plan: {path}")
        assert path.path is not None, "an answer has a path"
        trajectory = bp.Trajectory(self.robot, path.path)
        self.execute(trajectory)
        return trajectory

    def line(
        self, hand: int, waypoints: list[bp.Pose], holding: tuple[bp.Held, str] | None = None
    ) -> None:
        """Moves a hand straight through poses (`follow`) at 10 cm/s, holding `holding`."""
        held, name = holding if holding else (None, None)
        worlds = self.upload(self.world([name] if name else []))
        path = bp.ToolPath(0, self.q(), waypoints, hand=hand, holding=[held] if held else [])
        followed = self.timed(bp.follow, self.device, worlds, [path])[0]
        if followed.stopped is not None or followed.path is None:
            raise Refused(f"follow: {followed.fraction:.0%}, {followed.stopped}")
        speed = bp.HandSpeed(hand, 0.1)
        allowed = self.contact_pairs(hand, name) if name else NONE
        self.execute(bp.Trajectory(self.robot, followed.path, hand_speeds=speed), allowed)

    def grasps(
        self, hand: int, obstacle: bp.Obstacle, floor: float, options: bp.ShapeGraspOptions
    ) -> tuple[bp.Pose, ...]:
        """Grasps of a primitive as it stands, the fingers kept 5 mm over `floor`."""
        return bp.grasps(obstacle, self.grippers[hand], options.replace(floor=floor + 0.005))

    def pick(
        self,
        hand: int,
        name: str,
        *,
        options: bp.ShapeGraspOptions | None = None,
        lift: tuple[float, float, float] = (0.0, 0.0, 0.1),
        support: list[int] | None = None,
        keep: Callable[[bp.Pose], bool] | None = None,
        cost: Callable[[bp.Pose], float] | None = None,
        choose: Callable[[tuple[bp.TaskPlan, ...]], bp.TaskPlan] | None = None,
    ) -> bp.Held:
        """Picks a body up with a hand, by grasps of its shapes, and runs the pick.

        A body of one shape by `grasps` of it (`options`); one of several by `grasps_on` of the
        surface of them all, each grasp in its first shape's frame and the others its `parts`.
        `keep` filters the grasps, and `cost` prices each (`Hold.cost`). The cheapest plan runs,
        or the one `choose` picks of them all. Returns the hold, with the grasp the simulator
        shows once the fingers have closed.
        """
        world = self.world()
        index, *parts = world.named(name)
        obstacle = world[index]
        support = support if support is not None else world.named(self.support)
        floor = self.top(world, support)
        if parts:
            shapes = [world[k] for k in (index, *parts)]
            surface = bp.Surface.from_shapes(shapes)
            on_surface = bp.SurfaceGraspOptions(floor=floor + 0.005, shell=None)
            gripper = self.grippers[hand]
            found = bp.grasps_on(self.device, gripper, [surface], on_surface)[0]
            to_object = obstacle.pose.inverse()
            grasps = [
                bp.Hold.at_opening(to_object.mul_pose(g.pose), g.opening, gripper) for g in found
            ]
        else:
            poses = self.grasps(hand, obstacle, floor, options or bp.ShapeGraspOptions())
            grasps = [bp.Hold(pose) for pose in poses]
        kept = [h for h in grasps if keep is None or keep(h.pose)]
        if not kept:
            raise Refused(f"pick {name}: none of its {len(grasps)} grasps kept")
        grasps = kept if cost is None else [h.replace(cost=cost(h.pose)) for h in kept]
        # Priced, the cheapest that gets through runs: tried cheapest first, the first to get
        # through is that one (`Pick.enough`), and the rest are not tried.
        enough = None
        if cost is not None and choose is None:
            grasps.sort(key=lambda h: h.cost)
            enough = 1
        task = bp.Pick(
            0,
            self.q(),
            index,
            grasps,
            hand=hand,
            support=support,
            lift=lift,
            parts=parts,
            enough=enough,
        )
        worlds = self.upload(world)
        outcome = self.timed(bp.pick, self.device, worlds, [task])[0]
        if isinstance(outcome, bp.TaskFailure):
            raise Refused(f"pick {name}: {explain(outcome)}")
        plan = outcome[0] if choose is None else choose(outcome)
        allowed = self.contact_pairs(hand, name)
        assert plan.transit is not None, "a pick moves to and holds"
        self.execute(plan.transit)
        self.execute(plan.approach, allowed)
        self.grip(hand, closed=True, allowed=allowed)
        self.execute(plan.depart, allowed)
        held = self.measured_hold(holding(plan), name, self.bodies[name].shapes[0].pose)
        self.holds[hand] = (held, name)
        return held

    def pick_and_place(self, hand: int, name: str, goals: list[bp.Pose], turns: int) -> bp.Pose:
        """Picks a body up and sets it down at the first of `goals` a way of picking it reaches.

        As the planning guide composes them: a place planned from every pick plan's end, holding
        by its grasp, for every goal, in one call. Returns the goal it was set down at.
        """
        world = self.world([name])
        whole = self.world()
        object = whole[whole.named(name)[0]]
        table = world.named(self.support)
        chosen: list[bp.Pose] = []

        def choose(plans: tuple[bp.TaskPlan, ...]) -> bp.TaskPlan:
            worlds = self.upload(world)
            places = [
                bp.Place(
                    0,
                    plan.end,
                    holding(plan),
                    bp.place_poses(object, goal, turns),
                    support=table,
                )
                for goal in goals
                for plan in plans
            ]
            outcomes = self.timed(bp.place, self.device, worlds, places)
            for k, outcome in enumerate(outcomes):
                if not isinstance(outcome, bp.TaskFailure):
                    chosen.append(goals[k // len(plans)])
                    return plans[k % len(plans)]
            raise Refused(f"place {name}: no pick reaches any of {len(goals)} goals")

        self.pick(hand, name, choose=choose)
        goal = chosen[0]
        held = self.holds[hand][0]
        self.place(hand, bp.place_poses(held.object, goal, turns), table)
        return goal

    def measured_hold(
        self, held: bp.Held, name: str, offset: bp.Pose = bp.Pose.IDENTITY
    ) -> bp.Held:
        """A hold with its grasp as the simulator has it, where the fingers settled the object.

        In the hand's frame, as the robots guide gives it; the object's frame is at `offset` in
        the body's.
        """
        hand = self.robot.ee_pose(self.q(), held.hand)
        frame = self.pose(name).mul_pose(offset)
        return held.replace(grasp=frame.inverse().mul_pose(hand))

    def place(
        self,
        hand: int,
        releases: Iterable[bp.Release | bp.Pose],
        support: list[int],
        onto: int | None = None,
        lower: tuple[float, float, float] = (0.0, 0.0, -0.1),
    ) -> bp.TaskPlan:
        """Sets what a hand holds down at any of `releases`, and runs the place.

        On `support`, or on what hand `onto` holds.
        """
        held, name = self.holds[hand]
        without = [name] + ([self.holds[onto][1]] if onto is not None else [])
        worlds = self.upload(self.world(without))
        support_hold = self.holds[onto][0] if onto is not None else None
        if support_hold is not None and self.on_gpu:
            self.warm_onto(support_hold, held)
        task = bp.Place(
            0, self.q(), held, releases, support=support, onto=support_hold, lower=lower
        )
        outcome = self.timed(bp.place, self.device, worlds, [task])[0]
        if isinstance(outcome, bp.TaskFailure):
            raise Refused(f"place {name}: {explain(outcome)}")
        plan = outcome[0]
        allowed = self.contact_pairs(hand, name)
        if onto is not None:
            allowed |= self.contact_pairs(onto, self.holds[onto][1])
        assert plan.transit is not None, "a place moves to where it lets go"
        self.execute(plan.transit, allowed)
        self.execute(plan.approach, allowed)
        self.grip(hand, closed=False, allowed=allowed)
        self.execute(plan.depart, allowed)
        del self.holds[hand]
        return plan
