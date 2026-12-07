# Written by scripts/stubs.py from the built module and python/src: do not edit.
from collections.abc import Iterable
from typing import SupportsFloat, SupportsIndex, final
from numpy.typing import ArrayLike, NDArray
from typing_extensions import Never, Self, disjoint_base, override
import numpy as np
from batchplan import _native

@final
class Carried:
    """An obstacle that moves during an episode: its index among the world's obstacles and its
    pose (the obstacle's own frame) at each sample.
    """
    def __new__(cls, obstacle: SupportsIndex, poses: Iterable[_native.Pose]) -> Self: ...
    @property
    def obstacle(self) -> int:
        """Its index among the world's obstacles."""
    @property
    def poses(self) -> tuple[_native.Pose, ...]:
        """Its pose at each sample of the trajectory."""
    @override
    def __repr__(self) -> str: ...
    def replace(
        self, *, obstacle: SupportsIndex = ..., poses: Iterable[_native.Pose] = ...
    ) -> Carried:
        """A copy with the fields given changed."""

@final
class DemoOptions:
    """How `demonstrations` solves, plans, perturbs and times its episodes."""
    def __new__(
        cls,
        *,
        ik: _native.IkOptions = ...,
        plan: _native.PlanOptions = ...,
        recovery: RecoveryOptions = ...,
        start_noise: SupportsFloat | SupportsIndex = ...,
        speed_scale: tuple[SupportsFloat | SupportsIndex, SupportsFloat | SupportsIndex] = ...,
        dt: SupportsFloat | SupportsIndex = ...,
        rng_seed: SupportsIndex = ...,
    ) -> Self: ...
    @property
    def ik(self) -> _native.IkOptions:
        """IK for the goals."""
    @property
    def plan(self) -> _native.PlanOptions:
        """Planning, nominal and recovery."""
    @property
    def recovery(self) -> RecoveryOptions:
        """Perturbations for the recoveries."""
    @property
    def start_noise(self) -> float:
        """Standard deviation of the joint noise added to the default pose for start states
        (radians): 0.3. Starts that collide fall back to the default pose.
        """
    @property
    def speed_scale(self) -> tuple[float, float]:
        """Each demonstration's speed scale, a fraction of the fastest timing within the robot's
        limits, is drawn uniformly from this range: (0.6, 1.0).
        """
    @property
    def dt(self) -> float:
        """Sample period of the trajectories (seconds): 0.05."""
    @property
    def rng_seed(self) -> int:
        """Seed of the start noise and speed scales."""
    @override
    def __repr__(self) -> str: ...
    def replace(
        self,
        *,
        ik: _native.IkOptions = ...,
        plan: _native.PlanOptions = ...,
        recovery: RecoveryOptions = ...,
        start_noise: SupportsFloat | SupportsIndex = ...,
        speed_scale: tuple[SupportsFloat | SupportsIndex, SupportsFloat | SupportsIndex] = ...,
        dt: SupportsFloat | SupportsIndex = ...,
        rng_seed: SupportsIndex = ...,
    ) -> DemoOptions:
        """A copy with the fields given changed."""

@final
class Demonstration:
    """One time-parameterized episode in `worlds[world]`, as `demonstrations`, `pick_and_place` and
    `handover` make them and `npy.export` and `lerobot.export` write them.
    """
    def __new__(
        cls,
        world: SupportsIndex,
        task: str,
        goal: _native.Pose,
        trajectory: _native.JointTrajectory,
        gripper: ArrayLike,
        *,
        origin: Origin = ...,
        carried: Carried | None = ...,
    ) -> Self: ...
    @property
    def origin(self) -> Origin.Nominal | Origin.Recovery:
        """How the episode starts (`Origin`)."""
    @property
    def world(self) -> int:
        """The world the episode happens in."""
    @property
    def task(self) -> str:
        """What the episode does, in words; exporters index the distinct tasks."""
    @property
    def goal(self) -> _native.Pose:
        """The pose the episode drives toward: the IK frame's for a reach, the object's for
        pick-and-place.
        """
    @property
    def trajectory(self) -> _native.JointTrajectory:
        """The robot's joints, sampled every `trajectory.dt` seconds (`JointTrajectory`)."""
    @property
    def gripper(self) -> NDArray[np.float32]:
        """Each hand's gripper opening at each sample, `(samples, hands)`: 1 open, 0 closed."""
    @property
    def carried(self) -> Carried | None:
        """An obstacle of the world that moves during the episode, such as a carried object
        (`Carried`), or `None`.
        """
    def replace(
        self,
        *,
        origin: Origin = ...,
        world: SupportsIndex = ...,
        task: str = ...,
        goal: _native.Pose = ...,
        trajectory: _native.JointTrajectory = ...,
        gripper: ArrayLike = ...,
        carried: Carried | None = ...,
    ) -> Demonstration:
        """A copy with the fields given changed."""
    @override
    def __repr__(self) -> str: ...

@final
class Handover:
    """One handover: hand `from_` picks up the cuboid `object` of `worlds[world]` and brings it
    to `meet`, where hand `to` takes it; then hand `to` sets it down at `place`. The object,
    `meet` and `place` must be upright.
    """
    def __new__(
        cls,
        world: SupportsIndex,
        object: SupportsIndex,
        from_: SupportsIndex,
        to: SupportsIndex,
        meet: _native.Pose,
        place: _native.Pose,
        *,
        support: Iterable[SupportsIndex] = ...,
    ) -> Self: ...
    @property
    def world(self) -> int:
        """The world holding the object."""
    @property
    def object(self) -> int:
        """The object's index among the world's obstacles: a cuboid."""
    @property
    def from_(self) -> int:
        """The hand that picks the object up. `from` in Rust."""
    @property
    def to(self) -> int:
        """The hand that takes it and sets it down."""
    @property
    def meet(self) -> _native.Pose:
        """Where the object is handed over (its centre and rotation), held by both hands."""
    @property
    def place(self) -> _native.Pose:
        """Where the taker sets it down, or turned onto itself about its z axis where it cannot
        set it down so.
        """
    @property
    def support(self) -> tuple[int, ...]:
        """Obstacles the object rests on where it lies and where it is set down, by index."""
    @override
    def __repr__(self) -> str: ...
    def replace(
        self,
        *,
        world: SupportsIndex = ...,
        object: SupportsIndex = ...,
        from_: SupportsIndex = ...,
        to: SupportsIndex = ...,
        meet: _native.Pose = ...,
        place: _native.Pose = ...,
        support: Iterable[SupportsIndex] = ...,
    ) -> Handover:
        """A copy with the fields given changed."""

@disjoint_base
class Origin:
    """Where a demonstration starts."""
    @final
    class Nominal(Origin):
        """From a start state toward the goal."""

        __match_args__ = ()
        def __new__(cls) -> Self: ...
        def __getitem__(self, key: SupportsIndex, /) -> Never: ...
        def __len__(self) -> int: ...

    @final
    class Recovery(Origin):
        """From a perturbed state of demonstration `parent`, `phase` of the way along it: a
        replanned recovery (`parent` an index into the same output), or that state alone
        (`reset_states`, `parent` an index into the demonstrations it perturbs).
        """

        __match_args__ = ("parent", "phase")
        def __new__(cls, parent: SupportsIndex, phase: SupportsFloat) -> Self: ...
        @property
        def parent(self) -> int: ...
        @property
        def phase(self) -> float: ...

    @override
    def __repr__(self) -> str: ...

@final
class PickPlace:
    """One pick-and-place task: pick up the cuboid `object` of `worlds[world]` from above and set
    it down with its centre and rotation at `place`, or turned onto itself where it cannot be
    set down so. Both must be upright.
    """
    def __new__(
        cls,
        world: SupportsIndex,
        object: SupportsIndex,
        place: _native.Pose,
        *,
        support: Iterable[SupportsIndex] = ...,
    ) -> Self: ...
    @property
    def world(self) -> int:
        """The world holding the object."""
    @property
    def object(self) -> int:
        """The object's index among the world's obstacles: a cuboid."""
    @property
    def place(self) -> _native.Pose:
        """Where the object's centre and rotation end up, or turned onto itself about its z axis."""
    @property
    def support(self) -> tuple[int, ...]:
        """Obstacles the object rests on where it lies and where it is set down, by index: it may
        touch them as it is lifted off and as it is set down.
        """
    @override
    def __repr__(self) -> str: ...
    def replace(
        self,
        *,
        world: SupportsIndex = ...,
        object: SupportsIndex = ...,
        place: _native.Pose = ...,
        support: Iterable[SupportsIndex] = ...,
    ) -> PickPlace:
        """A copy with the fields given changed."""

@final
class PickPlaceOptions:
    """How `pick_and_place` and `handover` grasp, move and time their episodes."""
    def __new__(
        cls,
        *,
        task: _native.TaskOptions = ...,
        approach: SupportsFloat | SupportsIndex = ...,
        grasp_depth: SupportsFloat | SupportsIndex = ...,
        max_width: SupportsFloat | SupportsIndex = ...,
        gripper_time: SupportsFloat | SupportsIndex = ...,
        speed_scale: tuple[SupportsFloat | SupportsIndex, SupportsFloat | SupportsIndex] = ...,
        dt: SupportsFloat | SupportsIndex = ...,
        rng_seed: SupportsIndex = ...,
    ) -> Self: ...
    @property
    def task(self) -> _native.TaskOptions:
        """Picking the object up and setting it down (`pick`, `place`): by default the hand is
        uncapped on the straight moves, and a move in or away may be shortened to 30% of its
        length where an obstacle blocks the rest.
        """
    @property
    def approach(self) -> float:
        """How far above the grasp and the place pose the gripper moves in from and backs off to
        (meters): 0.1.
        """
    @property
    def grasp_depth(self) -> float:
        """How far below the object's top the gripper holds it (meters): 0.02."""
    @property
    def max_width(self) -> float:
        """The widest object the gripper closes on (meters): 0.08."""
    @property
    def gripper_time(self) -> float:
        """How long closing or opening the gripper takes (seconds): 0.5."""
    @property
    def speed_scale(self) -> tuple[float, float]:
        """Each motion is slowed by a speed scale drawn uniformly from this range: (0.6, 1.0)."""
    @property
    def dt(self) -> float:
        """Sample period of the trajectories (seconds): 0.05."""
    @property
    def rng_seed(self) -> int:
        """Seed of the speed scales."""
    @override
    def __repr__(self) -> str: ...
    def replace(
        self,
        *,
        task: _native.TaskOptions = ...,
        approach: SupportsFloat | SupportsIndex = ...,
        grasp_depth: SupportsFloat | SupportsIndex = ...,
        max_width: SupportsFloat | SupportsIndex = ...,
        gripper_time: SupportsFloat | SupportsIndex = ...,
        speed_scale: tuple[SupportsFloat | SupportsIndex, SupportsFloat | SupportsIndex] = ...,
        dt: SupportsFloat | SupportsIndex = ...,
        rng_seed: SupportsIndex = ...,
    ) -> PickPlaceOptions:
        """A copy with the fields given changed."""

REACH_TASK: str

@final
class Recovery:
    """A planning problem that starts from a perturbed state of a planned path."""
    @property
    def parent(self) -> int:
        """The index in the batch of the problem whose best path was perturbed."""
    @property
    def phase(self) -> float:
        """Fraction of the nominal path where the perturbation happened."""
    @property
    def problem(self) -> _native.PlanProblem:
        """From the perturbed state to the parent's goal (`PlanProblem`)."""
    @override
    def __repr__(self) -> str: ...

@final
class RecoveryOptions:
    """How `recovery_problems` and `reset_states` perturb planned paths."""
    def __new__(
        cls,
        *,
        per_trajectory: SupportsIndex = ...,
        sigma: SupportsFloat | SupportsIndex = ...,
        phase: tuple[SupportsFloat | SupportsIndex, SupportsFloat | SupportsIndex] = ...,
        rng_seed: SupportsIndex = ...,
    ) -> Self: ...
    @property
    def per_trajectory(self) -> int:
        """Perturbed states drawn per solved path; those that collide are dropped: 2."""
    @property
    def sigma(self) -> float:
        """Standard deviation of the joint-space perturbation (radians): 0.15."""
    @property
    def phase(self) -> tuple[float, float]:
        """Range of path fractions where perturbations happen: (0.2, 0.8)."""
    @property
    def rng_seed(self) -> int:
        """Seed of the perturbations."""
    @override
    def __repr__(self) -> str: ...
    def replace(
        self,
        *,
        per_trajectory: SupportsIndex = ...,
        sigma: SupportsFloat | SupportsIndex = ...,
        phase: tuple[SupportsFloat | SupportsIndex, SupportsFloat | SupportsIndex] = ...,
        rng_seed: SupportsIndex = ...,
    ) -> RecoveryOptions:
        """A copy with the fields given changed."""

def demonstrations(
    device: _native.Device,
    worlds: _native.Worlds,
    goals: Iterable[_native.IkProblem],
    options: DemoOptions | None = None,
) -> tuple[Demonstration, ...]:
    """Reach-to-pose demonstrations for each goal (`IkProblem`s, each targeting the first hand),
    followed by recoveries from perturbed states of those demonstrations: a tuple of
    `Demonstration`. Goals without a collision-free IK solution or plan are skipped.
    `DemoOptions()` if not given.
    """

def handover(
    device: _native.Device,
    worlds: Iterable[_native.World],
    tasks: Iterable[Handover],
    options: PickPlaceOptions | None = None,
) -> tuple[Demonstration, ...]:
    """Handover demonstrations between two hands, one per task (`Handover`) that every step succeeds
    for, in `worlds` (`World`s): the giver picks the object up, both arms bring it to `meet`, the
    taker takes it and sets it down. `PickPlaceOptions()` if not given.
    """

def pick_and_place(
    device: _native.Device,
    worlds: Iterable[_native.World],
    tasks: Iterable[PickPlace],
    options: PickPlaceOptions | None = None,
) -> tuple[Demonstration, ...]:
    """Pick-and-place demonstrations, one per task (`PickPlace`) that every step succeeds for, in
    `worlds` (`World`s, uploaded by the call): a pick by the first hand from the default
    configuration, then a place, each motion slowed by its own speed scale. The robot's IK frame
    is the grasp point, its z axis out of the gripper and its y axis along the closing direction.
    `PickPlaceOptions()` if not given.
    """

def recovery_problems(
    device: _native.Device,
    worlds: _native.Worlds,
    problems: Iterable[_native.PlanProblem],
    result: _native.PlanResult,
    options: RecoveryOptions | None = None,
) -> tuple[Recovery, ...]:
    """Simulates policy mistakes: perturbs states along the best path of each of `problems` that
    `result` (a `PlanResult` of them) solved and keeps the collision-free ones as problems toward
    the same goal, a tuple of `Recovery`. Planning them yields demonstrations of recovering from
    off-nominal states. `RecoveryOptions()` if not given.
    """

def reset_states(
    device: _native.Device,
    worlds: Iterable[_native.World],
    demos: Iterable[Demonstration],
    options: RecoveryOptions | None = None,
) -> tuple[Demonstration, ...]:
    """States to start episodes from, such as a reinforcement learner's reset bank: samples of `demos`
    with the joint noise of `options`, at rest, kept where they are collision-free in `worlds` (the
    `World`s the demonstrations name). Each is a one-sample `Demonstration` whose origin is
    `Origin.Recovery` with `parent` an index into `demos`. `RecoveryOptions()` if not given.
    """

__all__ = [
    "RecoveryOptions",
    "Recovery",
    "Origin",
    "Carried",
    "Demonstration",
    "DemoOptions",
    "PickPlace",
    "PickPlaceOptions",
    "Handover",
    "REACH_TASK",
    "demonstrations",
    "recovery_problems",
    "reset_states",
    "pick_and_place",
    "handover",
]
