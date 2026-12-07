# Written by scripts/stubs.py from the built module and python/src: do not edit.
from collections import abc
from collections.abc import Callable, Iterable, Iterator, Mapping
from pathlib import Path
from types import MappingProxyType
from typing import ClassVar, SupportsFloat, SupportsIndex, final
from _typeshed import StrPath
from numpy.typing import ArrayLike, NDArray
from typing_extensions import Never, Self, disjoint_base, override
import builtins
import numpy as np

@final
class AttachedObject:
    """An object fixed to one of a robot's links, for `Robot.attach`: checked as part of the
    robot, and never with `link` or `touch_links` (such as the fingers holding it).
    """
    def __new__(
        cls,
        name: str,
        link: str,
        shapes: Iterable[Obstacle],
        *,
        touch_links: Iterable[str] = ...,
        spheres: SphereOptions = ...,
        inertial: Inertial | None = ...,
    ) -> Self: ...
    @property
    def name(self) -> str:
        """The object's frame name, which must not name a link of the robot."""
    @property
    def link(self) -> str:
        """The link holding it."""
    @property
    def shapes(self) -> tuple[Obstacle, ...]:
        """The object's shapes, placed in `link`'s frame. Distance grids are not supported."""
    @property
    def touch_links(self) -> tuple[str, ...]:
        """Other links it may touch."""
    @property
    def spheres(self) -> SphereOptions:
        """How spheres cover the shapes: they hold all of them and reach no more than `tolerance`
        past them, however many spheres that takes, which `budget` does not cap. A single shape
        is fitted in its own frame, so where it sits on `link` does not change its spheres.
        """
    @property
    def inertial(self) -> Inertial | None:
        """Its mass in `link`'s frame (`Inertial`), which a robot that keeps torque limits
        carries. `None`: it weighs nothing.
        """
    @override
    def __repr__(self) -> str: ...
    def replace(
        self,
        *,
        name: str = ...,
        link: str = ...,
        shapes: Iterable[Obstacle] = ...,
        touch_links: Iterable[str] = ...,
        spheres: SphereOptions = ...,
        inertial: Inertial | None = ...,
    ) -> AttachedObject:
        """A copy with the fields given changed."""

@final
class Blocking:
    """A point in the way of an object set down: within `RestOptions.clearance` of it, or over it."""
    @property
    def point(self) -> NDArray[np.float32]:
        """The point, the first the check meets."""
    @property
    def support(self) -> bool:
        """Whether it is the support's own, an underside of it that faces down, and not a reading
        left unflagged.
        """
    @override
    def __repr__(self) -> str: ...

@final
class Body:
    """A rigid body of a scene file, by name (`World.bodies`): its collision shapes in its own frame,
    to place wherever it is now.
    """
    @property
    def name(self) -> str:
        """Its name in the file."""
    @property
    def pose(self) -> Pose:
        """Its frame where the file places it, in the file's world frame."""
    @property
    def shapes(self) -> tuple[Obstacle, ...]:
        """Its collision shapes, each placed in the body's frame."""
    def at(self, pose: Pose) -> tuple[Obstacle, ...]:
        """Its shapes with the body's frame at `pose`: obstacles for a world. `at(body.pose)` places
        them where the file has them.
        """
    @override
    def __repr__(self) -> str: ...

@final
class Bounds:
    """The corners of a box along the frame's axes that holds an obstacle (`Obstacle.bounds`)."""
    @property
    def lower_corner(self) -> NDArray[np.float32]:
        """Its least corner (meters)."""
    @property
    def upper_corner(self) -> NDArray[np.float32]:
        """Its greatest corner."""
    @override
    def __repr__(self) -> str: ...
    def replace(self, *, lower_corner: ArrayLike = ..., upper_corner: ArrayLike = ...) -> Bounds:
        """A copy with the fields given changed."""

@final
class CandidateStop:
    """Where one candidate stopped, and why."""
    @property
    def step(self) -> TaskStep:
        """The step it did not get past."""
    @property
    def why(self) -> ToolPathStop.Unreachable | ToolPathStop.Collision | ToolPathStop.Jump | None:
        """What stopped it there: a pose out of reach, a collision or a jump at the start, at IK and
        at the straight moves; at the transit, a collision where the move in begins, which the
        transit's world does not let it touch, or `None` where no plan was found (`plan` says why).
        At `Reach`, `Unreachable` means IK missed even without the collision push. `None` at
        `Timing`. A collision's `contacts` number obstacles as the world of the step does (the
        task's, or on a place's move away its `depart_world`), and name the object a place sets
        down or a handover passes, and what rides on it or on what it is set on, as a `WorldPart`.
        """
    @property
    def plan(
        self,
    ) -> (
        PlanFailure.StartCollides
        | PlanFailure.GoalCollides
        | PlanFailure.GoalUnreachable
        | PlanFailure.NoPath
        | PlanFailure.NoSpline
        | PlanFailure.OutOfTime
        | None
    ):
        """At `TaskStep.Transit`, where `why` is `None`: why the transit has no plan (a
        `PlanFailure`).
        """
    @property
    def turned(self) -> float | None:
        """At `TaskStep.Turn`: how far the hand turned before it stopped (radians, signed as the
        task's angle), from the configuration that turned it farthest. `None` at every other step.
        """
    @property
    def pulled(self) -> float | None:
        """At `TaskStep.Pull`, the planned part of the draw in signed meters."""
    @override
    def __str__(self) -> str: ...
    @override
    def __repr__(self) -> str: ...

@final
class Clearance:
    """A configuration's clearances in meters, 1e30 where there is nothing to measure: the meshes' from
    `MeshModel.clearance`, zero where they touch or overlap; the collision spheres' from
    `Device.clearance`, negative where they overlap.
    """
    @property
    def world(self) -> float:
        """From the links to the world's obstacles."""
    @property
    def self_collision(self) -> float:
        """Between the link pairs checked for self-collision."""
    @override
    def __repr__(self) -> str: ...

@final
class CollisionModel:
    """Collision spheres and self-collision settings by link, as a file stores them: fitted when a
    robot loads without one; saved to commit and hand-tune.
    """
    def __new__(
        cls,
        *,
        source: str | None = ...,
        spheres: Mapping[str, ArrayLike] = ...,
        self_collision_buffer: Mapping[str, SupportsFloat] = ...,
        self_collision_ignore: Mapping[str, Iterable[str]] = ...,
        locked_joints: Mapping[str, SupportsFloat] = ...,
    ) -> Self: ...
    @property
    def source(self) -> str | None:
        """Where the spheres came from (provenance, licence)."""
    @property
    def spheres(self) -> MappingProxyType[str, NDArray[np.float32]]:
        """Per link: spheres, `(n, 4)` as `x, y, z, radius` in the link frame."""
    @property
    def self_collision_buffer(self) -> MappingProxyType[str, float]:
        """Per link: extra radius used only for self-collision."""
    @property
    def self_collision_ignore(self) -> MappingProxyType[str, tuple[str, ...]]:
        """Link pairs never checked against each other, each stored under one of its two links
        (as the file stores them), so a link's entry need not list every link it is
        paired with: ask `ignores`, or list the pairs with `ignored_pairs`.
        """
    @property
    def locked_joints(self) -> MappingProxyType[str, float]:
        """Joints locked while fitting, at their values."""
    @staticmethod
    def load(path: StrPath) -> CollisionModel:
        """Reads a model written by `save`."""
    @staticmethod
    def assemble(parts: Iterable[tuple[str, CollisionModel]]) -> CollisionModel:
        """The model of a robot made with `Robot.assemble`, from each part's own model and the
        prefix its names take, as `(prefix, model)` pairs: two arms fitted once share one
        model. Links of different parts are always checked against each other.
        """
    def save(self, path: StrPath) -> None:
        """Writes the model as JSON."""
    def to_json(self) -> str:
        """The model as the JSON text `save` writes, to send where no file goes."""
    @staticmethod
    def from_json(text: str) -> CollisionModel:
        """The model in JSON text, as `to_json` and `save` write it."""
    def ignores(self, a: str, b: str) -> bool:
        """Whether links `a` and `b` are never checked against each other, in either order:
        `self_collision_ignore` stores the pair under one of them.
        """
    def ignored_pairs(self) -> tuple[tuple[str, str], ...]:
        """Every pair of links never checked against each other, once each, as `(a, b)` with
        the names in order, the pairs sorted.
        """
    @override
    def __eq__(self, value: builtins.object, /) -> bool: ...
    __hash__: ClassVar[None]  # type: ignore[assignment]  # pyright: ignore[reportIncompatibleMethodOverride]
    @override
    def __ne__(self, value: builtins.object, /) -> bool: ...
    @override
    def __repr__(self) -> str: ...
    def replace(
        self,
        *,
        source: str | None = ...,
        spheres: Mapping[str, ArrayLike] = ...,
        self_collision_buffer: Mapping[str, SupportsFloat] = ...,
        self_collision_ignore: Mapping[str, Iterable[str]] = ...,
        locked_joints: Mapping[str, SupportsFloat] = ...,
    ) -> CollisionModel:
        """A copy with the fields given changed."""

@final
class CollisionWeights:
    """The collision cost IK and trajectory optimization lower: each clearance's shortfall below
    its margin, weighted. The default weighs nothing.
    """
    def __new__(
        cls,
        *,
        world: SupportsFloat = ...,
        self_collision: SupportsFloat = ...,
        margin: SupportsFloat = ...,
        self_margin: SupportsFloat = ...,
    ) -> Self: ...
    @property
    def world(self) -> float:
        """Weight of the world cost."""
    @property
    def self_collision(self) -> float:
        """Weight of the self-collision cost."""
    @property
    def margin(self) -> float:
        """Obstacle clearance below which the world cost activates (meters)."""
    @property
    def self_margin(self) -> float:
        """Self clearance below which the self-collision cost activates (meters)."""
    @override
    def __repr__(self) -> str: ...
    def replace(
        self,
        *,
        world: SupportsFloat = ...,
        self_collision: SupportsFloat = ...,
        margin: SupportsFloat = ...,
        self_margin: SupportsFloat = ...,
    ) -> CollisionWeights:
        """A copy with the fields given changed."""

@disjoint_base
class Contact:
    """A part of the robot near something of the world, or two of its parts near each other."""
    @override
    def __str__(self) -> str: ...
    @override
    def __repr__(self) -> str: ...
    @final
    class World(Contact):
        """A part of the robot (a `RobotPart`) and what it comes near (a `WorldPart`), and the signed
        distance from the part's spheres to it (meters), negative where they overlap.
        """

        __match_args__ = ("part", "against", "distance")
        def __new__(cls, part: RobotPart, against: WorldPart, distance: SupportsFloat) -> Self: ...
        @property
        def part(self) -> RobotPart.Link | RobotPart.Held: ...
        @property
        def against(
            self,
        ) -> WorldPart.Obstacle | WorldPart.Object | WorldPart.Rider | WorldPart.OntoRider: ...
        @property
        def distance(self) -> float: ...

    @final
    class SelfCollision(Contact):
        """Two parts of the robot that are checked against each other, and the signed distance
        between their spheres (meters), self-collision buffers included.
        """

        __match_args__ = ("parts", "distance")
        def __new__(cls, parts: tuple[RobotPart, RobotPart], distance: SupportsFloat) -> Self: ...
        @property
        def parts(
            self,
        ) -> tuple[RobotPart.Link | RobotPart.Held, RobotPart.Link | RobotPart.Held]: ...
        @property
        def distance(self) -> float: ...

@final
class DepthFilter:
    """What a depth camera's readings are held to before they are used (`DepthImage.filtered`):
    how far apart two neighbouring readings of one surface can lie.
    """
    def __new__(
        cls,
        *,
        noise: ArrayLike = ...,
        steepest: SupportsFloat = ...,
        deviations: SupportsFloat = ...,
    ) -> Self: ...
    @property
    def noise(self) -> tuple[float, float, float]:
        """The camera's noise: a reading at depth `z` has a standard deviation of
        `noise[0] + noise[1] * z + noise[2] * z * z` (meters). A stereo camera's grows with the
        square of the depth, `(0, 0, e / (f * b))` for a disparity error of `e` pixels, a focal
        length of `f` pixels and a baseline of `b` meters; a time-of-flight camera's has the
        first two. Zeros for depth without noise.
        """
    @property
    def steepest(self) -> float:
        """The most a surface is turned from square on to the rays that meet it for its readings
        to be taken as one surface's (radians): 80 degrees.
        """
    @property
    def deviations(self) -> float:
        """How many standard deviations of the difference between two readings noise alone is
        taken to reach: 4, which one pair in sixteen thousand exceeds.
        """
    @override
    def __repr__(self) -> str: ...
    def replace(
        self,
        *,
        noise: ArrayLike = ...,
        steepest: SupportsFloat = ...,
        deviations: SupportsFloat = ...,
    ) -> DepthFilter:
        """A copy with the fields given changed."""

@final
class DepthImage:
    """One depth image: z distances in meters, `(height, width)`, with zero, negative or non-finite
    values for pixels without a reading, its camera's pinhole `Intrinsics` and the camera's pose
    (x right, y down, z forward, as in OpenCV) in the frame grids and maps are built in.
    """
    def __new__(cls, depth: ArrayLike, intrinsics: Intrinsics, camera: Pose) -> Self: ...
    @property
    def depth(self) -> NDArray[np.float32]:
        """Meters along the camera's z axis, `(height, width)`."""
    @property
    def width(self) -> int:
        """Pixels per row."""
    @property
    def intrinsics(self) -> Intrinsics:
        """The camera's pinhole model."""
    @property
    def camera(self) -> Pose:
        """The camera's pose in the frame grids and maps are built in."""
    def replace(
        self, *, depth: ArrayLike = ..., intrinsics: Intrinsics = ..., camera: Pose = ...
    ) -> DepthImage:
        """A copy with the fields given changed: `depth`, `intrinsics`, `camera`. A depth of another
        shape gives the image that shape.
        """
    def filtered(self, filter: DepthFilter | None = None) -> NDArray[np.float32]:
        """The image's depths with the readings that lie between two surfaces left out (0, as are
        pixels without a reading), `(height, width)`: those of pixels that mix a near surface with
        what lies behind it, which a depth camera gives along every edge. Filter first, then mask,
        read points, surfaces, grids and maps from `image.replace(depth=filtered)`.
        `DepthFilter()` if not given.
        """
    def points(self, robot: RobotMask | None = None) -> NDArray[np.float32]:
        """Each pixel's reading as a point in the frame the camera is posed in, `(height, width, 3)`:
        `NaN` where the pixel has no reading or its reading is the robot's (`robot`, this image's
        mask).
        """
    def robot_mask(
        self,
        robot: Robot,
        q: ArrayLike,
        padding: SupportsFloat,
        holding: Iterable[Held] | None = None,
    ) -> RobotMask:
        """Which of this image's readings are of `robot` at configuration `q`, or of what it holds
        (`holding`, a `Held` each, as a problem's `holding` takes one): those whose points lie
        inside its collision spheres grown by `padding` (meters), or within `padding` of a held
        object where its hand holds it. Pass it to `SdfGrid.from_depth`, `OccupancyMap.integrate`
        or `Surface.from_depth`: readings of the robot are then not obstacles, and the space it
        fills is free. Grids from depth images grow toward collision by about three voxels; pad
        by more.
        """
    @override
    def __repr__(self) -> str: ...

@final
class Device:
    """Runs batched IK, planning and optimization on a GPU or on CPU threads: the only way to run
    batched work. Each device owns its threads.
    """
    @property
    def robot(self) -> Robot:
        """The robot it plans for."""
    @staticmethod
    def cpu(robot: Robot, threads: SupportsIndex | None = None) -> Device:
        """CPU threads: `threads` worker threads, or one per core if not given, started now and owned
        by the device.
        """
    @staticmethod
    def gpu(robot: Robot, name: str | None = None) -> Device:
        """A GPU through wgpu: the fastest one found (Vulkan on Linux and Windows, Metal on macOS,
        DX12 as fallback, and software renderers such as llvmpipe only by name), or the first
        adapter whose name contains `name` (case-insensitive), e.g. `"radv"` or `"llvmpipe"`.
        """
    def with_robot(self, robot: Robot) -> Device:
        """A device for `robot` on the same hardware: it shares this device's GPU or threads, and
        worlds uploaded to either work on both, except that worlds with touches need the links both
        robots have to match by name. Use it when the robot changes, as when it picks up an object
        or a locked joint moves, without starting a device or uploading worlds again.
        """
    def upload(self, worlds: Iterable[World]) -> Worlds:
        """Prepares `worlds` for this device: every batched call takes the result. Errors if an
        obstacle has non-finite or negative sizes or a rotation that is not a unit quaternion,
        or if a touch names a link the robot lacks.
        """
    def warmup(self) -> None:
        """Pays now what the first calls would: builds the kernels a GPU builds when first needed,
        then runs one small call of each kind. Call it once after making the device and before
        timing anything.
        """
    def contacts(
        self,
        worlds: Worlds,
        item_world: Iterable[SupportsIndex],
        q: ArrayLike,
        within: SupportsFloat,
        holding: Iterable[Iterable[Held]] | None = None,
    ) -> tuple[tuple[Contact.World | Contact.SelfCollision, ...], ...]:
        """What each configuration comes within `within` meters of, nearest first: per row of `q`,
        `(items, dof)`, in world `item_world[row]`, a tuple of `Contact`s, each a part of the robot
        and what it comes near, or two parts checked against each other. `within=0` lists what
        collides, to say
        why a start or a goal is in collision. The checks' rules hold: links may touch what the
        obstacles' `touch` lets them, links no joint moves are not checked against the world, and
        pairs the collision model ignores are left out. Both devices list the same, measured on
        the device's CPU threads. `holding`, per row, the `Held`s it holds, as a problem's
        `holding` (`None`: none holds anything): what a held object comes near is listed as
        `RobotPart.Held`, and what it may touch is the worlds' `Touch.held`. Raises
        `InputError` for a `q` not shaped `(len(item_world), dof)` or not finite, a world index
        past `worlds`, worlds uploaded to another device, a `within` that is not finite, or holds
        not one per row or that the robot cannot take, naming the row.
        """
    def evaluate(
        self,
        worlds: Worlds,
        item_world: Iterable[SupportsIndex],
        q: ArrayLike,
        weights: CollisionWeights | None = None,
    ) -> Evaluation:
        """The collision cost `weights` define, its gradient and the clearances of each row of `q`,
        `(items, dof)`, in world `item_world[row]`. `CollisionWeights()`, the default, weighs
        nothing and measures clearances only. A clearance is exact below its margin and wherever
        it is negative; above the margin it is a lower bound that stays above it, so raise the
        margins to read larger clearances exactly. Raises `InputError` as `contacts` does, and for
        weights that make the cost not a number: a weight that is not finite, a margin that is not
        a number, or an infinite margin with a weight on it.
        """
    def clearance(
        self,
        worlds: Worlds,
        item_world: Iterable[SupportsIndex],
        q: ArrayLike,
        holding: Iterable[Iterable[Held]] | None = None,
    ) -> tuple[Clearance, ...]:
        """The world and self clearance of each row of `q`, `(items, dof)`, in world `item_world[row]`,
        on the robot's spheres, a `Clearance` each: what a check of which configurations are free
        needs, without the cost and gradient `evaluate` computes. Negative where spheres overlap;
        exact up to zero and above it a lower bound that stays above it, so a configuration is free
        where both are at least zero. `holding` is what each row holds, as for `contacts`. Raises
        `InputError` as `contacts` does.
        """
    @property
    def name(self) -> str:
        """What runs the batches: the GPU adapter and its API, or the CPU's thread count."""
    @override
    def __repr__(self) -> str: ...

@final
class Distance:
    """A signed distance to a surface, and its gradient."""
    @property
    def value(self) -> float:
        """Meters: negative inside."""
    @property
    def gradient(self) -> NDArray[np.float32]:
        """How the distance grows with the point: the unit outward direction, except inside
        distance grids, where it is the interpolation's gradient.
        """
    @override
    def __repr__(self) -> str: ...
    def replace(self, *, value: SupportsFloat = ..., gradient: ArrayLike = ...) -> Distance:
        """A copy with the fields given changed."""

class Error(Exception):
    """Every error batchplan reports; its subclasses are `batchplan::Error`'s kinds."""

@final
class Evaluation:
    """What `Device.evaluate` measured, per item. Clearances are 1e30 where there is nothing to check:
    an empty world, or no pairs of links checked against each other.
    """
    @property
    def world_clearance(self) -> NDArray[np.float32]:
        """Per item: the signed distance from the robot's spheres to the nearest obstacle (meters),
        negative where they overlap.
        """
    @property
    def self_clearance(self) -> NDArray[np.float32]:
        """Per item: the signed distance between the closest pair of the robot's spheres checked
        against each other (meters), self-collision buffers included.
        """
    @property
    def cost(self) -> NDArray[np.float32]:
        """Per item: the collision cost the weights define."""
    @property
    def gradient(self) -> NDArray[np.float32]:
        """The cost's gradient with respect to each joint, `(items, dof)`."""
    def collision_free(self, item: SupportsIndex) -> bool:
        """Whether item `item` clears the world and itself."""
    def __len__(self) -> int: ...
    @override
    def __repr__(self) -> str: ...

@final
class Fall:
    """A place `falls_into` found to let go at. `Release.from_(fall)` lets go there, to drop as it
    does, at the fall's cost.
    """
    @property
    def pose(self) -> Pose:
        """The object's frame where it is let go, in the surface's frame."""
    @property
    def drop(self) -> float:
        """How far it drops from `pose`, straight down, to where it lands as it is (meters): a
        place's `Release.drop`.
        """
    @property
    def sunk(self) -> float:
        """How far under the lowest of the hollow's rim the object's bottom lands (meters): what it
        would have to be lifted by to leave.
        """
    @property
    def cost(self) -> float:
        """How far it is let go from the problem's `near`, in x and y (meters): 0 where the problem
        has none.
        """
    @override
    def __repr__(self) -> str: ...

@disjoint_base
class FollowStatus:
    """What a `Follower` did at a tick."""
    @override
    def __str__(self) -> str: ...
    @override
    def __repr__(self) -> str: ...
    @final
    class Following(FollowStatus):
        """On its trajectory, the rest of it clear."""

        __match_args__ = ()
        def __new__(cls) -> Self: ...
        def __getitem__(self, key: SupportsIndex, /) -> Never: ...
        def __len__(self) -> int: ...

    @final
    class Replanned(FollowStatus):
        """The rest of the motion collided; `trajectory` takes over at `at` (seconds, on the caller's
        clock), from the state the old one reaches then. Until then the follower keeps commanding
        the old one, and `Follower.trajectory` is still it. A replan that collides before it takes
        over is dropped: a later `Replanned` replaces it, and a `Following` before `at` keeps the
        old trajectory, which is then clear.
        """

        __match_args__ = ("at", "trajectory")
        def __new__(cls, at: SupportsFloat, trajectory: Trajectory) -> Self: ...
        @property
        def at(self) -> float: ...
        @property
        def trajectory(self) -> Trajectory: ...

    @final
    class Stopping(FollowStatus):
        """No way around in time, or none sought (`Keeps.Path`): stopping on its path, the stop
        clear. `contacts` is what the rest of the motion collided with where it was first found
        to, as `Device.contacts` lists it: nearest first, its obstacles numbered as in the worlds
        given to the tick the stop began at. The same at every tick of the stop while the stop is
        clear. Where a GPU device's check finds a graze its CPU threads put a hair outside, the
        nearest contact, less than 0.1 mm away.
        """

        __match_args__ = ("contacts",)
        def __new__(cls, contacts: tuple[Contact, ...]) -> Self: ...
        @property
        def contacts(self) -> tuple[Contact.World | Contact.SelfCollision, ...]: ...

    @final
    class Collides(FollowStatus):
        """The motion it is on collides at `at` (seconds, on the caller's clock) and no stop within
        the limits ends short of it: stop the robot some other way. `contacts` is what it collides
        with then, its obstacles numbered as in the worlds given to this tick; at a graze, as for
        `Stopping`.
        """

        __match_args__ = ("at", "contacts")
        def __new__(cls, at: SupportsFloat, contacts: tuple[Contact, ...]) -> Self: ...
        @property
        def at(self) -> float: ...
        @property
        def contacts(self) -> tuple[Contact.World | Contact.SelfCollision, ...]: ...

    @final
    class Arrived(FollowStatus):
        """At the goal, at rest."""

        __match_args__ = ()
        def __new__(cls) -> Self: ...
        def __getitem__(self, key: SupportsIndex, /) -> Never: ...
        def __len__(self) -> int: ...

    @final
    class Blocked(FollowStatus):
        """At rest short of the goal after a stop: plan again from here, or give up. A follower that
        cannot or does not plan from a measured state past its tolerance holds the robot there,
        blocked.
        """

        __match_args__ = ()
        def __new__(cls) -> Self: ...
        def __getitem__(self, key: SupportsIndex, /) -> Never: ...
        def __len__(self) -> int: ...

    @final
    class Reanchored(FollowStatus):
        """The measured state was farther from the trajectory than `FollowerOptions.tolerance`, by
        `off` at its farthest joint (radians or meters), as an arm held back or pushed: a new
        trajectory from the measured state takes over now.
        """

        __match_args__ = ("off",)
        def __new__(cls, off: SupportsFloat) -> Self: ...
        @property
        def off(self) -> float: ...

@final
class Followed:
    """How far the hand followed one path (`follow(..)[i]`): the motion from the start to the
    last pose it reaches, as B-spline control points `(points, dof)` for `Trajectory`, or `None`
    where it reaches nothing past the start (`path`); how much of the path it covers, from 0 to 1,
    in steps, a path that does not move the hand covered (`fraction`); and why it stops short,
    where it does (`stopped`, a `ToolPathStop`).
    """
    @property
    def path(self) -> NDArray[np.float32] | None: ...
    @property
    def fraction(self) -> float: ...
    @property
    def stopped(
        self,
    ) -> ToolPathStop.Unreachable | ToolPathStop.Collision | ToolPathStop.Jump | None: ...
    @override
    def __repr__(self) -> str: ...

@final
class Follower:
    """Follows a trajectory as the world changes, stopping on its path, or replanning it, where the
    rest collides: each `tick` gives the state to command and checks the rest of the motion
    against the worlds it is given, which are uploaded again as the scene changes. Ticks from
    several threads take turns.
    """
    def __new__(
        cls,
        robot: Robot,
        world: SupportsIndex,
        trajectory: Trajectory,
        now: SupportsFloat,
        options: FollowerOptions | None = None,
    ) -> Self: ...
    def tick(
        self, device: Device, worlds: Worlds, now: SupportsFloat, measured: JointState | None = None
    ) -> Tick:
        """The state to command at `now`, given the `JointState` the robot was `measured` in, if
        known. First, when the measured state is farther from the trajectory than the tolerance,
        a new trajectory from it (`FollowStatus.Reanchored`), or a hold there where it does not
        replan; then, when the rest of the motion collides in `worlds`, a replan from the state the
        robot will be in at `now + budget + lead`, or a controlled stop when none is found in time,
        the collision comes sooner or it does not replan. A tick that replans takes as long as the
        plan does, up to `budget`.
        `device` is one for the robot the follower was made with, not holding what it holds.
        `now` is on the clock the follower was made with: seconds from a recent origin.
        """
    @property
    def trajectory(self) -> Trajectory:
        """The trajectory it follows now."""
    @property
    def began(self) -> float:
        """When the trajectory it follows now began (seconds, on the caller's clock)."""
    @override
    def __repr__(self) -> str: ...

@final
class FollowerOptions:
    """How a `Follower` checks and replans."""
    def __new__(
        cls,
        *,
        budget: SupportsFloat = ...,
        lead: SupportsFloat = ...,
        check_every: SupportsFloat = ...,
        plan: PlanOptions = ...,
        constraints: Iterable[HandConstraint] = ...,
        holding: Iterable[Held] = ...,
        tolerance: SupportsFloat = ...,
        keeps: Keeps = ...,
    ) -> Self: ...
    @property
    def budget(self) -> float:
        """The time a replan may take (seconds): 50 ms. It starts from where the robot will be
        once this and `lead` have passed.
        """
    @property
    def lead(self) -> float:
        """The time a replan has after its budget to reach the robot before it takes over
        (seconds): 0, for a controller in the same process. A controller elsewhere, sent each
        replan as `FollowStatus.Replanned` hands it over, needs about as long as sending takes.
        Only replans wait for it: a stop, a re-anchor and a collision take effect at the tick
        that reports them, and each drops a replan sent before. On `Stopping`, `Collides` or
        `Blocked` such a controller stops the robot itself; on `Reanchored` it takes up
        `Follower.trajectory` from `Follower.began` as soon as it can.
        """
    @property
    def check_every(self) -> float:
        """Spacing in time of the checks along the rest of the motion (seconds), at least 1 ms:
        20 ms.
        """
    @property
    def plan(self) -> PlanOptions:
        """How replans are planned; their time budget is `budget`."""
    @property
    def constraints(self) -> tuple[HandConstraint, ...]:
        """Where the hands must stay along replans (`HandConstraint`), as the trajectory was
        planned to keep them. A replan that would start where they break stops instead.
        """
    @property
    def holding(self) -> tuple[Held, ...]:
        """Objects the hands hold along the motion (`Held`s), as the trajectory was planned
        holding them: empty, nothing. The rest of the motion is checked with them in the hands,
        and replans carry them; at most one of them has a mass to time. As for a problem's
        `holding`, the robot and the devices its ticks are given are those that do not hold
        them, and what they may touch is named with `Touch.held`. The first tick on a device
        builds the device that holds them, which later ticks on that device reuse; a tick on
        another device builds one for it. On a GPU that builds kernels too where no call there
        has held so yet, as the plan the trajectory came from has. Where more hands than one
        hold one (`Held.also`), replans keep each at its grasp, as under `constraints` that pin
        them.
        """
    @property
    def tolerance(self) -> float:
        """How far a joint of the measured state a tick is given may be from where the trajectory
        has it at that tick (radians, or meters for a prismatic joint) before the follower
        holds the robot there, or with `Keeps.Goal` plans again from the measured state: 0.2.
        Set it above how far the robot lags its commands at speed. Within it, as a servo
        settles short under load, plans continue from the trajectory's own states, so commands
        do not step.
        """
    @property
    def keeps(self) -> Keeps:
        """What it keeps where the rest of its motion collides or the robot is measured past
        `tolerance` (`Keeps`): `Keeps.Path`.
        """
    @override
    def __repr__(self) -> str: ...
    def replace(
        self,
        *,
        budget: SupportsFloat = ...,
        lead: SupportsFloat = ...,
        check_every: SupportsFloat = ...,
        plan: PlanOptions = ...,
        constraints: Iterable[HandConstraint] = ...,
        holding: Iterable[Held] = ...,
        tolerance: SupportsFloat = ...,
        keeps: Keeps = ...,
    ) -> FollowerOptions:
        """A copy with the fields given changed."""

@final
class Frame:
    """A named frame fixed to a link, or to another frame, as an MJCF `<site>` is
    (`RobotOptions.frames`): a hand's IK frame where the description has none that keeps the
    convention `RobotOptions.ee_links` states, such as a tool frame turned so its z axis points
    along the fingers.
    """
    def __new__(cls, name: str, parent: str, pose: Pose | None = None) -> Self: ...
    @property
    def name(self) -> str:
        """Its name, which no link and no other frame of the robot has."""
    @property
    def parent(self) -> str:
        """What it is fixed to: a link, a frame of the description (an MJCF `<site>`), or another
        of `RobotOptions.frames`. A name that is a link's and a site's means the link.
        """
    @property
    def pose(self) -> Pose:
        """Its pose in its parent's frame."""
    @override
    def __eq__(self, value: builtins.object, /) -> bool: ...
    __hash__: ClassVar[None]  # type: ignore[assignment]  # pyright: ignore[reportIncompatibleMethodOverride]
    @override
    def __ne__(self, value: builtins.object, /) -> bool: ...
    @override
    def __repr__(self) -> str: ...
    def replace(self, *, name: str = ..., parent: str = ..., pose: Pose = ...) -> Frame:
        """A copy with the fields given changed."""

class GpuError(Error):
    """No GPU can run the kernels, or the GPU failed while working."""

@final
class Grasp:
    """A grasp `grasps_on` found."""
    @property
    def pose(self) -> Pose:
        """The hand's IK frame in the surface's frame: between the fingertips, its z axis out of the
        hand and its y axis along the closing direction.
        """
    @property
    def contacts(self) -> NDArray[np.float32]:
        """Where the fingers press, `(2, 3)`, in the surface's frame: the first on the side the
        frame's y axis points from.
        """
    @property
    def one_sided(self) -> bool:
        """Whether one of the two contacts was not seen (`SurfaceGraspOptions.shell`): it is where
        the cameras saw past the wall, so the wall ends at or before it.
        """
    @property
    def opening(self) -> float:
        """How far apart the fingers come in to it (meters): `Gripper.opening`, or less where they
        may come in narrower (`SurfaceGraspOptions.narrow`). Hold it there for a pick:
        `Hold.at_opening(pose, grasp.opening, gripper)`.
        """
    @property
    def width(self) -> float:
        """How far apart the two points it closes on are (meters): what the fingers close to, or for
        a one-sided grasp the most they may.
        """
    @property
    def unseen_span(self) -> float:
        """How far it closes across what no camera saw (meters): its width where it is one-sided, 0
        where both contacts were seen. As a `Hold.cost`, a pick's plans come those closing on two
        seen patches first.
        """
    def closes_on(self, gripper: Gripper, at: ArrayLike, radius: SupportsFloat) -> bool:
        """Whether a ball at `at` (the surface's frame) of `radius` lies wholly in the gap this grasp
        closes, clear of every sphere of the hand at its opening. Pass the gripper `grasps_on`
        found it with.
        """
    def moment(
        self, screw: Screw, gripper: Gripper, options: SurfaceGraspOptions | None = None
    ) -> float:
        """The moment about `screw`'s line that the grasp's two fingertips can give what they hold,
        for each newton each presses with (meters): what turning it about the line asks of the
        grip, to order grips for a `turn` by. It reads the gripper's friction and the options'
        `contact` (`SurfaceGraspOptions()` if not given).
        """
    @override
    def __repr__(self) -> str: ...

@final
class Grip:
    """Another hand's hold of an object a hand holds (`Held.also`)."""
    def __new__(cls, hand: SupportsIndex, grasp: Pose) -> Self: ...
    @property
    def hand(self) -> int:
        """The hand."""
    @property
    def grasp(self) -> Pose:
        """Its IK frame in the object's frame: the grasp it holds the object by."""
    @override
    def __repr__(self) -> str: ...
    def replace(self, *, hand: SupportsIndex = ..., grasp: Pose = ...) -> Grip:
        """A copy with the fields given changed."""

@final
class Gripper:
    """One hand of a robot as a parallel-jaw gripper, from `Robot.gripper`."""
    @property
    def hand(self) -> int:
        """The robot's hand it is."""
    @property
    def opening(self) -> float:
        """How far apart the pads stand as the robot's locked joints hold the fingers (meters)."""
    @property
    def closed_gap(self) -> float:
        """How far apart the pads stand at the closed command (meters)."""
    @property
    def capacity(self) -> float:
        """The widest thing the hand grasps (meters)."""
    @property
    def openings(self) -> tuple[float, ...]:
        """The openings a grasp of a surface may come in at where it may come in narrower (meters),
        widest first: the loaded gap, then 15/16 of the capacity and each sixteenth of it less. A
        place may let go at the same (`Place.open`), each as the finger joints' values
        (`locked_at`).
        """
    @property
    def friction(self) -> float:
        """The friction between a pad and what it presses on."""
    @property
    def tip(self) -> float:
        """How far the hand's spheres reach past its IK frame along the frame's z axis (meters), as
        `Robot.tip` measured it when the gripper was built: a shape's grasps' where their options
        name no `tip`.
        """
    @property
    def sliding(self) -> bool:
        """Whether the hand's joints, jaws and spheres move as opposed jaws sliding along its y axis
        between the closed and loaded gaps.
        """
    @property
    def spheres(self) -> tuple[HandSphere, ...]:
        """The hand's collision spheres in its IK frame, as `Robot.hand_spheres` gave them when the
        gripper was built.
        """
    def locked_at(self, opening: SupportsFloat) -> MappingProxyType[str, float]:
        """The finger joints' values at which the pads stand `opening` apart (meters), as
        `Hold.locked`, `Place.open` and `Robot.relock` take them: each joint the calibration
        closes, between its closed value at the closed gap and its loaded value at the loaded gap,
        in proportion. An opening outside the two gaps is taken at the nearer.
        """
    def opening_of(self, locked: Mapping[str, SupportsFloat]) -> float:
        """How far apart the pads stand (meters) with the finger joints at `locked`, as `locked_at`
        relates them. A joint `locked` does not name stands as loaded.
        """
    @override
    def __repr__(self) -> str: ...

@final
class GripperCalibration:
    """What a caller measures of a parallel-jaw hand, once, for `Robot.gripper`."""
    def __new__(
        cls,
        loaded_gap: SupportsFloat,
        closed_gap: SupportsFloat,
        closed: Mapping[str, SupportsFloat],
        capacity: SupportsFloat | None = None,
        friction: SupportsFloat = 0.5,
    ) -> Self: ...
    @property
    def loaded_gap(self) -> float:
        """How far apart the pads stand as the robot's locked joints hold the fingers (meters)."""
    @property
    def closed_gap(self) -> float:
        """How far apart the pads stand with the finger joints at `closed` (meters)."""
    @property
    def capacity(self) -> float | None:
        """The widest thing the hand grasps (meters), at most `loaded_gap`: `None`, the loaded gap."""
    @property
    def closed(self) -> MappingProxyType[str, float]:
        """The finger joints at the closed command, by name, each a joint the robot was loaded
        with locked; none where no finger moves.
        """
    @property
    def friction(self) -> float:
        """The friction between a pad and what it presses on: 0.5, as Dex-Net samples grasps with."""
    @override
    def __eq__(self, value: builtins.object, /) -> bool: ...
    __hash__: ClassVar[None]  # type: ignore[assignment]  # pyright: ignore[reportIncompatibleMethodOverride]
    @override
    def __ne__(self, value: builtins.object, /) -> bool: ...
    @override
    def __repr__(self) -> str: ...
    def replace(
        self,
        *,
        loaded_gap: SupportsFloat = ...,
        closed_gap: SupportsFloat = ...,
        capacity: SupportsFloat | None = ...,
        closed: Mapping[str, SupportsFloat] = ...,
        friction: SupportsFloat = ...,
    ) -> GripperCalibration:
        """A copy with the fields given changed."""

@final
class HandConstraint:
    """Where hand `hand` may be at every point of a path: its origin within `position` of
    `pose.position` along each axis, its z axis within `tilt` of `pose`'s z axis, and turned
    about that axis within `twist` of `pose`'s turn, all in the world or, with `relative_to`, in
    another hand's frame. A new one leaves all three free; set the ones that matter: a tray
    carried upright is `HandConstraint(0, pose, tilt=0.17)`.
    """
    def __new__(
        cls,
        hand: SupportsIndex,
        pose: Pose,
        *,
        relative_to: SupportsIndex | None = ...,
        position: ArrayLike = ...,
        tilt: SupportsFloat = ...,
        twist: SupportsFloat = ...,
    ) -> Self: ...
    @property
    def hand(self) -> int:
        """The hand (`RobotOptions.ee_links`)."""
    @property
    def relative_to(self) -> int | None:
        """The hand whose frame `pose` and the bounds are in, moving with it; `None` for the
        world.
        """
    @property
    def pose(self) -> Pose:
        """The pose the bounds are measured from."""
    @property
    def position(self) -> NDArray[np.float32]:
        """How far the hand's origin may be from `pose.position` along each axis of the world, or
        of the hand it is relative to (meters): a box. Infinity leaves an axis free.
        """
    @property
    def tilt(self) -> float:
        """How far the hand's z axis may tilt from `pose`'s z axis (radians): a cone. π or more
        leaves it free.
        """
    @property
    def twist(self) -> float:
        """How far the hand may turn about its z axis from `pose`'s turn, once its tilt is taken
        out (radians). π or more leaves it free. A bounded twist needs a tilt bound of at most
        π/2.
        """
    @override
    def __repr__(self) -> str: ...
    def replace(
        self,
        *,
        hand: SupportsIndex = ...,
        relative_to: SupportsIndex | None = ...,
        pose: Pose = ...,
        position: ArrayLike = ...,
        tilt: SupportsFloat = ...,
        twist: SupportsFloat = ...,
    ) -> HandConstraint:
        """A copy with the fields given changed."""

@final
class HandGrasps:
    """A second hand's grasps of what a pick's hand picks up (`Pick.also`)."""
    def __new__(cls, hand: SupportsIndex, grasps: Iterable[Hold | Pose]) -> Self: ...
    @property
    def hand(self) -> int:
        """The hand: another of the robot's than the pick's."""
    @property
    def grasps(self) -> tuple[Hold, ...]:
        """Its ways of holding the object (`Hold`s, or poses held with the fingers as loaded),
        as `Pick.grasps` are, in the same frame: one for each of them, entry by entry.
        """
    @override
    def __repr__(self) -> str: ...
    def replace(
        self, *, hand: SupportsIndex = ..., grasps: Iterable[Hold | Pose] = ...
    ) -> HandGrasps:
        """A copy with the fields given changed."""

@final
class HandPath:
    """Another hand's synchronized path in a multi-hand `ToolPath`: its waypoints run in
    lockstep with the primary hand's.
    """
    def __new__(
        cls,
        hand: SupportsIndex,
        waypoints: Iterable[Pose],
        *,
        tool_offset: Pose | None = ...,
        tolerance: PoseTolerance | None = ...,
    ) -> Self: ...
    @property
    def hand(self) -> int:
        """The hand (`RobotOptions.ee_links`)."""
    @property
    def waypoints(self) -> tuple[Pose, ...]:
        """Poses this hand passes through after its start, in the robot's frame; must have the
        same length as the primary `ToolPath.waypoints`.
        """
    @property
    def tool_offset(self) -> Pose | None:
        """Optional frame fixed in `hand`'s IK frame that `waypoints` target (in `hand`'s frame)."""
    @property
    def tolerance(self) -> PoseTolerance | None:
        """Optional per-axis pose tolerances for this hand."""
    @override
    def __eq__(self, value: builtins.object, /) -> bool: ...
    __hash__: ClassVar[None]  # type: ignore[assignment]  # pyright: ignore[reportIncompatibleMethodOverride]
    @override
    def __ne__(self, value: builtins.object, /) -> bool: ...
    @override
    def __repr__(self) -> str: ...
    def replace(
        self,
        *,
        hand: SupportsIndex = ...,
        waypoints: Iterable[Pose] = ...,
        tool_offset: Pose | None = ...,
        tolerance: PoseTolerance | None = ...,
    ) -> HandPath:
        """A copy with the fields given changed."""

@final
class HandReach:
    """An outer bound on the poses of one hand."""
    def excludes(self, target: Pose, options: IkOptions | None = None) -> bool:
        """Whether the requested pose lies beyond the arm even allowing IK's pose tolerances. For a
        tool's pose, see `excludes_at`.
        """
    def excludes_at(self, target: Pose, tool: ArrayLike, options: IkOptions | None = None) -> bool:
        """`excludes` where IK meets its tolerances at `tool`, a point in the hand's IK frame, as it
        does at a tool offset's position (`IkProblem.tool_offsets`): `target` is the IK frame's
        pose, for a tool's pose `tool_pose.mul_pose(offset.inverse())`.
        """

@final
class HandResidual:
    """A targeted hand and its errors at the configuration that came nearest. For a tracked hand
    on a tool path, this is the last iterate of its solve, together with the tracked hands it
    shares joints with. A hand that holds the object with the path's hand stays where the step
    began unless every tracked hand reached its pose. For IK, the nearest seeds are chosen as
    `IkFailure.Unreachable` describes. For a hand under a tool path's
    `PoseTolerance`, both errors count the slack of its bands and the whole of its free axes, so a
    hand within its bands can read far from its target: `converged` is the test, each constrained
    axis within its band to the IK's tolerances.
    """
    @property
    def hand(self) -> int:
        """Index in the robot's end effectors."""
    @property
    def target(self) -> Pose:
        """The target of the frame measured: the hand's IK frame, or its tool offset where one is
        given. On a tool path, interpolated between its waypoints.
        """
    @property
    def position_error(self) -> float:
        """Euclidean position error in meters over all axes."""
    @property
    def rotation_error(self) -> float:
        """Angular distance in radians over all axes."""
    @property
    def converged(self) -> bool:
        """Whether the constrained axes meet the IK's tolerances: on a tool path, for a tracked hand,
        whether it could have taken the step.
        """
    @override
    def __repr__(self) -> str: ...

@final
class HandSpeed:
    """Caps on how fast a hand moves, on top of the joints' limits, for
    `Trajectory.with_hand_speed` and `time`. `math.inf` leaves one uncapped.
    """
    def __new__(
        cls,
        hand: SupportsIndex,
        linear: SupportsFloat = ...,
        angular: SupportsFloat = ...,
        near: Near | None = None,
        tool_offset: Pose | None = None,
    ) -> Self: ...
    @property
    def hand(self) -> int:
        """The hand, as `Robot.ee_pose` numbers them."""
    @property
    def linear(self) -> float:
        """The largest speed of the capped frame (`tool_offset`), meters per second."""
    @property
    def angular(self) -> float:
        """The largest rate at which it turns, radians per second."""
    @property
    def near(self) -> Near | None:
        """Where the caps hold: while the capped frame is this near a point, as on the last
        centimeters to a grasp, with the rest of the path as fast as the joints allow.
        `None` caps the whole path.
        """
    @property
    def tool_offset(self) -> Pose | None:
        """The capped frame, fixed in the hand's IK frame, as `ToolPath.tool_offset` and
        `Held.offset_in_hand` give it: a held tool's tip. Its position alone counts. `None`:
        the hand's IK frame.
        """
    @override
    def __repr__(self) -> str: ...
    def replace(
        self,
        *,
        hand: SupportsIndex = ...,
        linear: SupportsFloat = ...,
        angular: SupportsFloat = ...,
        near: Near | None = ...,
        tool_offset: Pose | None = ...,
    ) -> HandSpeed:
        """A copy with the fields given changed."""

@final
class HandSphere:
    """One of a hand's collision spheres, in the hand's IK frame (`Robot.hand_spheres`)."""
    @property
    def center(self) -> NDArray[np.float32]:
        """Its center in the hand's IK frame, `(x, y, z)` in meters."""
    @property
    def radius(self) -> float:
        """Its radius (meters)."""
    @property
    def finger(self) -> bool:
        """Whether its link is one of `Robot.finger_links` for the hand: a finger's, or, where the
        fingers are found rather than named (`RobotOptions.finger_links`), a held object's too.
        """
    @property
    def side(self) -> float:
        """For a sphere whose link is one of `Robot.finger_links`, which way along the frame's y
        axis its link's spheres stand from the frame, 1 or -1: the way a finger moves as the
        fingers open. 0 for any other sphere, and for one of such a link that stands to neither
        side.
        """
    @override
    def __repr__(self) -> str: ...

@final
class Handover:
    """One hand passing the object it holds to another hand of the same robot."""
    def __new__(
        cls,
        robot: Robot,
        world: SupportsIndex,
        start: ArrayLike,
        held: Held,
        to: SupportsIndex,
        *,
        meetings: Iterable[Pose] = ...,
        grasps: Iterable[Pose] = ...,
        approach: SupportsFloat = ...,
        retreat: SupportsFloat = ...,
        constraints: Iterable[HandConstraint] = ...,
        holding: Iterable[Held] = ...,
    ) -> Self: ...
    @property
    def world(self) -> int:
        """The world's index in the batch. The held object is not one of its obstacles."""
    @property
    def start(self) -> NDArray[np.float32]:
        """Where the robot starts, at rest, the giving hand holding the object."""
    @property
    def held(self) -> Held:
        """What the giving hand holds, and how: a pick's `TaskPlan.held`."""
    @property
    def to(self) -> int:
        """The hand that takes it."""
    @property
    def meetings(self) -> tuple[Pose, ...]:
        """Poses of the object's frame where it changes hands, in the robot's frame; any one will
        do. `handover_poses` proposes some where both arms reach.
        """
    @property
    def grasps(self) -> tuple[Pose, ...]:
        """Poses of the taking hand's IK frame that grasp the object, in the object's frame.
        `handover_grasps` turns the giver's grasp to the object's other end.
        """
    @property
    def approach(self) -> float:
        """How far back along its own z axis the taking hand begins to move in (meters)."""
    @property
    def retreat(self) -> float:
        """How far back along its own z axis the giving hand moves once it lets go (meters)."""
    @property
    def constraints(self) -> tuple[HandConstraint, ...]:
        """Where the hands must stay on the way to the meeting (`HandConstraint`)."""
    @property
    def holding(self) -> tuple[Held, ...]:
        """What other hands hold through the task (`Held`s, as a problem's `holding`), each
        checked as part of the robot: empty, nothing. Tasks of a call that hold alike run as a
        batch of their own.
        """
    @override
    def __repr__(self) -> str: ...
    def replace(
        self,
        *,
        world: SupportsIndex = ...,
        start: ArrayLike = ...,
        held: Held = ...,
        to: SupportsIndex = ...,
        meetings: Iterable[Pose] = ...,
        grasps: Iterable[Pose] = ...,
        approach: SupportsFloat = ...,
        retreat: SupportsFloat = ...,
        constraints: Iterable[HandConstraint] = ...,
        holding: Iterable[Held] = ...,
    ) -> Handover:
        """A copy with the fields given changed."""

@final
class Held:
    """An object a hand holds, or several hands together: `TaskPlan.held` after a pick, and what
    `PlanProblem.holding`, `IkProblem.holding` and `ToolPath.holding` take.
    """
    def __new__(
        cls,
        hand: SupportsIndex,
        object: Obstacle,
        grasp: Pose,
        *,
        also: Iterable[Grip] = ...,
        touch_links: Iterable[RobotPart | str] = ...,
        locked: Mapping[str, SupportsFloat] = ...,
        spheres: SphereOptions = ...,
        parts: Iterable[Obstacle] = ...,
        carries: Iterable[Obstacle] = ...,
        payload: Inertial | None = ...,
    ) -> Self: ...
    @property
    def hand(self) -> int:
        """The hand holding it: with several, the one whose frame the object is fixed to."""
    @property
    def object(self) -> Obstacle:
        """Its shape in the held object's frame (centered at the origin or offset in the body's
        frame; its local pose is preserved when placed, like `parts`).
        """
    @property
    def grasp(self) -> Pose:
        """The hand's IK frame in the object's frame: the grasp that holds it."""
    @property
    def also(self) -> tuple[Grip, ...]:
        """Other hands that hold it too, each by its grasp, as two hands carry a tray: none,
        `hand` holds it alone. The object may touch the links of each, and every call that
        holds it keeps each hand at its grasp: a pose given for one of them places the others,
        and every state of a path is checked to.
        """
    @property
    def touch_links(self) -> tuple[RobotPart.Link | RobotPart.Held, ...]:
        """Other parts of the robot that may touch it (`RobotPart`, or a link's name), beside the
        links of the hands that hold it: a hand that has let go of it and has still to back
        off, or one that works on what another holds (`Robot.hand_links`), or what another
        hand holds (`RobotPart.Held`) where the two meet. Empty: none.
        """
    @property
    def locked(self) -> MappingProxyType[str, float]:
        """Joints the robot was loaded with locked, at the values they keep while it holds the
        object, as `Robot.relock` takes them: the fingers where they closed on it. Empty: as
        loaded.
        """
    @property
    def spheres(self) -> SphereOptions:
        """How spheres cover it: they hold all of it and reach no more than `tolerance` (5 mm)
        past it, however many spheres that takes, which `budget` does not cap. A smaller
        tolerance fits closer, with more.
        """
    @property
    def parts(self) -> tuple[Obstacle, ...]:
        """Its other shapes, where it is several (a cap of a disk and a ring of walls), each
        placed in the object's frame: they are the object as `object` is, and what is set on it
        may touch them. `Pick.parts` gives a pick's. Empty: `object` alone.
        """
    @property
    def carries(self) -> tuple[Obstacle, ...]:
        """What rides on the object, set on or into it: each a shape placed in the object's
        frame. Every call that holds the object checks them as part of it. A place onto what
        another hand holds gives that hold with its object added (`TaskPlan.held`). Empty:
        nothing.
        """
    @property
    def payload(self) -> Inertial | None:
        """Its mass in its own frame, with what it carries (`Inertial`), for a robot that keeps
        torque limits (`RobotOptions.torque`): every motion that holds it is timed, stopped and
        checked carrying it. `None`: it weighs nothing, and the arm keeps its own limits only.
        Hands that hold it together cannot carry a mass.
        """
    def attachment(self, robot: Robot) -> AttachedObject:
        """The object as `robot` holds it, for `Robot.attach`: fixed to the hand's IK frame as a
        link contacts name `RobotPart.Held(hand)`, and free to touch the links
        (`Robot.hand_links`) of every hand that holds it and its `touch_links`.
        """
    def object_pose(self, robot: Robot, q: ArrayLike) -> Pose:
        """Where the held object's frame stands in the world when `robot` is at `q`."""
    def object_offset(self) -> Pose:
        """The held object's frame in `hand`'s IK frame (`grasp.inverse()`): pass as a
        `tool_offset` to target the held object's frame directly.
        """
    def offset_in_hand(self, in_object: Pose) -> Pose:
        """A frame given in the held object's frame (such as a mug's spout, a plate's centre or a
        brush's tip) expressed in `hand`'s IK frame.
        """
    @staticmethod
    def from_mujoco_body(
        model: builtins.object,
        data: builtins.object,
        body_name: str,
        robot: Robot,
        hand: SupportsIndex,
        q: ArrayLike,
        *,
        include_subtree: bool = True,
        exclude: Iterable[str] | None = None,
        object: Obstacle = ...,
        grasp: Pose = ...,
        also: Iterable[Grip] = ...,
        touch_links: Iterable[RobotPart | str] = ...,
        locked: Mapping[str, SupportsFloat] = ...,
        spheres: SphereOptions = ...,
        parts: Iterable[Obstacle] = ...,
        carries: Iterable[Obstacle] = ...,
        payload: Inertial | None = ...,
    ) -> Held:
        """Builds a `Held` directly from a live MuJoCo body (after `mj_forward`), preserving its
        body-frame origin, all colliding geoms (primary shape as `object` and remaining geoms
        as `parts`, with mesh geoms wrapped as tight geom-local cuboids), and the live `grasp`
        computed from `robot.ee_pose(q, hand)`. Extra keyword arguments (`touch_links`,
        `locked`, `spheres`, `also`, `carries`, `payload`, `grasp`) override defaults.
        """
    @override
    def __repr__(self) -> str: ...
    def hand_pose(self, object_pose: Pose) -> Pose:
        """The pose of `hand`'s IK frame that places the held object's frame at `object_pose`."""
    def replace(
        self,
        *,
        hand: SupportsIndex = ...,
        object: Obstacle = ...,
        grasp: Pose = ...,
        also: Iterable[Grip] = ...,
        touch_links: Iterable[RobotPart | str] = ...,
        locked: Mapping[str, SupportsFloat] = ...,
        spheres: SphereOptions = ...,
        parts: Iterable[Obstacle] = ...,
        carries: Iterable[Obstacle] = ...,
        payload: Inertial | None = ...,
    ) -> Held:
        """A copy with the fields given changed."""

@final
class Hold:
    """One way a hand may hold what it grips, as a pick, a turn or a pull tries it. Where a task
    takes holds, a `Pose` is one with the fingers as loaded, at cost 0.
    """
    def __new__(
        cls, pose: Pose, *, locked: Mapping[str, SupportsFloat] = ..., cost: SupportsFloat = ...
    ) -> Self: ...
    @property
    def pose(self) -> Pose:
        """The hand's IK frame, in the object's frame (its center and rotation)."""
    @property
    def locked(self) -> MappingProxyType[str, float]:
        """Joints the robot was loaded with locked, at the values they keep through the task by
        this hold, as `Robot.relock` takes them (`Gripper.locked_at` gives the fingers'): the
        fingers opened only as far as the grasp has room for. A call's holds are grouped by
        these; each plan's `held` starts with its hold's. Empty: as loaded.
        """
    @property
    def cost(self) -> float:
        """What the caller holds against this hold, in any unit: 0. A task's plans come least cost
        first, the quickest among equals; the holds are tried in their order as given.
        """
    @override
    def __repr__(self) -> str: ...
    @staticmethod
    def at_opening(pose: Pose, opening: SupportsFloat, gripper: Gripper) -> Hold:
        """The hand at `pose` with `gripper`'s pads `opening` apart (meters), at cost 0, as
        Rust's `Hold::new`: the fingers as loaded where that is the loaded gap or more (an
        empty `locked`, which keeps a pick of such holds as one of poses), else locked there
        (`Gripper.locked_at`).
        """
    def replace(
        self,
        *,
        pose: Pose = ...,
        locked: Mapping[str, SupportsFloat] = ...,
        cost: SupportsFloat = ...,
    ) -> Hold:
        """A copy with the fields given changed."""

@disjoint_base
class IgnoreReason:
    """Why a pair of links is never checked (`IgnoredPair.reason`)."""
    @final
    class Adjacent(IgnoreReason):
        """A link and its nearest ancestor with geometry."""

        __match_args__ = ()
        def __new__(cls) -> Self: ...
        def __getitem__(self, key: SupportsIndex, /) -> Never: ...
        def __len__(self) -> int: ...

    @final
    class Srdf(IgnoreReason):
        """The SRDF (`RobotOptions.srdf`) disables it."""

        __match_args__ = ()
        def __new__(cls) -> Self: ...
        def __getitem__(self, key: SupportsIndex, /) -> Never: ...
        def __len__(self) -> int: ...

    @final
    class Excluded(IgnoreReason):
        """The description excludes it: an MJCF `<contact><exclude>`."""

        __match_args__ = ()
        def __new__(cls) -> Self: ...
        def __getitem__(self, key: SupportsIndex, /) -> Never: ...
        def __len__(self) -> int: ...

    @final
    class Model(IgnoreReason):
        """The collision model given with the options lists it."""

        __match_args__ = ()
        def __new__(cls) -> Self: ...
        def __getitem__(self, key: SupportsIndex, /) -> Never: ...
        def __len__(self) -> int: ...

    @final
    class Attached(IgnoreReason):
        """An attached object and the link it is attached to, or a link it may touch."""

        __match_args__ = ()
        def __new__(cls) -> Self: ...
        def __getitem__(self, key: SupportsIndex, /) -> Never: ...
        def __len__(self) -> int: ...

    @final
    class OverlapAtDefault(IgnoreReason):
        """Their spheres overlap at the default configuration."""

        __match_args__ = ()
        def __new__(cls) -> Self: ...
        def __getitem__(self, key: SupportsIndex, /) -> Never: ...
        def __len__(self) -> int: ...

    @final
    class NeverColliding(IgnoreReason):
        """Their meshes never intersected in `samples` configurations drawn at random
        (`SphereOptions.self_collision_samples`).
        """

        __match_args__ = ("samples",)
        def __new__(cls, samples: SupportsIndex) -> Self: ...
        @property
        def samples(self) -> int: ...

    @final
    class Other(IgnoreReason):
        """A reason these bindings don't know yet, as batchplan describes it."""

        __match_args__ = ("description",)
        def __new__(cls, description: str) -> Self: ...
        @property
        def description(self) -> str: ...

@final
class IgnoredPair:
    """A pair of links never checked against each other (`Qualification.ignored`)."""
    @property
    def links(self) -> tuple[str, str]:
        """The two links' names, sorted."""
    @property
    def reason(
        self,
    ) -> (
        IgnoreReason.Adjacent
        | IgnoreReason.Srdf
        | IgnoreReason.Excluded
        | IgnoreReason.Model
        | IgnoreReason.Attached
        | IgnoreReason.OverlapAtDefault
        | IgnoreReason.NeverColliding
        | IgnoreReason.Other
    ):
        """Why the pair is never checked, an `IgnoreReason`."""
    @property
    def meshes(
        self,
    ) -> PairMeshes.Apart | PairMeshes.Meet | PairMeshes.Undecided | PairMeshes.Other | None:
        """What its meshes can do within the joint limits, a `PairMeshes`, where
        `qualify(pair_meshes=True)` asked, the pair is neither adjacent nor attached, and both links
        have geometry; else `None`.
        """
    @override
    def __repr__(self) -> str: ...

@disjoint_base
class IkFailure:
    """Why a problem of an `IkResult` has no solution."""
    @override
    def __str__(self) -> str: ...
    @override
    def __repr__(self) -> str: ...
    @final
    class Unreachable(IkFailure):
        """No seed reaches the targets within the tolerances, even without the push away from
        obstacles. A target may be beyond the arm's reach or a joint limit, or need more seeds
        or iterations. When diagnosis solves without the push, its seeds give the errors.
        Otherwise the original seeds give them. `hands` gives each targeted hand,
        in hand order, at the seed nearest the targets (the least largest position error over the
        hands plus `rotation_weight` times largest rotation error), but a hand not `converged`
        there, other than the one of those that misses most, at the seed nearest its own target of
        those where it is `converged`, where any is. So at least one hand is not `converged`, and
        those not `converged` miss, the one with the largest error of those that miss at the seed
        nearest all the targets and any other at every seed.
        """

        __match_args__ = ("hands",)
        def __new__(cls, hands: tuple[HandResidual, ...]) -> Self: ...
        @property
        def hands(self) -> tuple[HandResidual, ...]: ...

    @final
    class Collides(IkFailure):
        """Seeds reach the targets, but only in collision: what the one with the most clearance
        collides with, nearest first. A link against what a hand holds (`RobotPart.Held`) may
        be of a hand that works on it: name that hand's links (`Robot.hand_links`) in the hold's
        `Held.touch_links`, and they may touch it.
        """

        __match_args__ = ("contacts",)
        def __new__(cls, contacts: tuple[Contact, ...]) -> Self: ...
        @property
        def contacts(self) -> tuple[Contact.World | Contact.SelfCollision, ...]: ...

    @final
    class ReachedWithoutPush(IkFailure):
        """No seed in the result reached the targets, but a seed reached them collision-free without
        the push away from obstacles. `hands` gives the original hand errors as for `Unreachable`.
        `configuration` gives the joint values in robot order of the reaching seed with the greatest
        minimum world and self clearance. Use it as a joint goal or IK seed, or lower
        `collision_step` or the collision margin to help `solve_ik` reach such poses itself.
        """

        __match_args__ = ("hands", "configuration")
        def __new__(
            cls, hands: tuple[HandResidual, ...], configuration: NDArray[np.float32]
        ) -> Self: ...
        @property
        def hands(self) -> tuple[HandResidual, ...]: ...
        @property
        def configuration(self) -> NDArray[np.float32]: ...

@final
class IkOptions:
    """How `solve_ik` searches."""
    def __new__(
        cls,
        *,
        seeds: SupportsIndex = ...,
        iterations: SupportsIndex = ...,
        screening: SupportsIndex = ...,
        kept: SupportsIndex = ...,
        damping: SupportsFloat = ...,
        rotation_weight: SupportsFloat = ...,
        max_step: SupportsFloat = ...,
        collision_step: SupportsFloat = ...,
        collision: CollisionWeights = ...,
        position_tolerance: SupportsFloat = ...,
        rotation_tolerance: SupportsFloat = ...,
        rng_seed: SupportsIndex = ...,
    ) -> Self: ...
    @property
    def seeds(self) -> int:
        """Starting configurations per problem: the problem's seed or the robot's default
        configuration, then random ones within the joint limits.
        """
    @property
    def iterations(self) -> int:
        """Damped-least-squares steps per seed, at most: one that has come to rest takes no more."""
    @property
    def screening(self) -> int:
        """Of `iterations`, the steps every seed takes before only `kept` of each problem's go
        on; 0 (or `iterations` and more) for every seed to take them all, as they do with
        more than 32,768 seeds per problem.
        """
    @property
    def kept(self) -> int:
        """Seeds per problem that go on past `screening`: those not yet at their targets, the
        nearest first, then seeds that have arrived; collision-free seeds before the others
        where the steps push away from collisions. The others are returned as the screening
        left them.
        """
    @property
    def damping(self) -> float:
        """Damped-least-squares damping (lambda)."""
    @property
    def rotation_weight(self) -> float:
        """Meters of position error equivalent to one radian of rotation error."""
    @property
    def max_step(self) -> float:
        """Largest joint change per iteration (radians)."""
    @property
    def collision_step(self) -> float:
        """Step along the null-space-projected collision gradient."""
    @property
    def collision(self) -> CollisionWeights:
        """The collision cost that gradient comes from."""
    @property
    def position_tolerance(self) -> float:
        """Largest position error of a successful seed (meters), at the hand's IK frame or,
        where `IkProblem.tool_offsets` gives one, at the tool frame. The steps drive the
        hand's IK frame either way, so where an arm cannot cancel a turn left at the tool (one
        of five joints, or with a joint at its limit), a tool pose it can reach may still be
        reported missed.
        """
    @property
    def rotation_tolerance(self) -> float:
        """Largest rotation error of a successful seed (radians)."""
    @property
    def rng_seed(self) -> int:
        """Seed of the random starting configurations. Each problem draws its own from it and its
        targets and seed, so a problem's starting configurations do not depend on the others in
        its batch.
        """
    @override
    def __repr__(self) -> str: ...
    def check(self) -> None:
        """Raises the `InputError` the call raises for these options, naming the first one it
        cannot run with: for a host to refuse options when they are set.
        """
    def replace(
        self,
        *,
        seeds: SupportsIndex = ...,
        iterations: SupportsIndex = ...,
        screening: SupportsIndex = ...,
        kept: SupportsIndex = ...,
        damping: SupportsFloat = ...,
        rotation_weight: SupportsFloat = ...,
        max_step: SupportsFloat = ...,
        collision_step: SupportsFloat = ...,
        collision: CollisionWeights = ...,
        position_tolerance: SupportsFloat = ...,
        rotation_tolerance: SupportsFloat = ...,
        rng_seed: SupportsIndex = ...,
    ) -> IkOptions:
        """A copy with the fields given changed."""

@final
class IkProblem:
    """Target poses for a robot's hands, in one world."""
    def __new__(
        cls,
        world: SupportsIndex,
        target: Pose | Iterable[Pose | None] | None = None,
        *,
        targets: Pose | Iterable[Pose | None] = ...,
        seed: ArrayLike | None = ...,
        hold: Iterable[SupportsIndex] = ...,
        holding: Iterable[Held] = ...,
        tool_offsets: Pose | Iterable[Pose | None] = ...,
    ) -> Self: ...
    @property
    def world(self) -> int:
        """The world's index in the batch."""
    @property
    def targets(self) -> tuple[Pose | None, ...]:
        """Each hand's target pose (see `RobotOptions.ee_links`), or `None` to hold the joints
        only that hand moves where the seed has them, as an arm that waits: a `Pose` for a
        robot with one hand, or a `Pose` or `None` per hand, as a `PlanProblem`'s goal takes
        poses. They come back as that tuple.
        """
    @property
    def seed(self) -> NDArray[np.float32] | None:
        """Where seed 0 starts instead of the robot's default configuration: the current state,
        for a target close to it (see `IkResult.nearest`). Every seed starts held joints here.
        """
    @property
    def hold(self) -> tuple[int, ...]:
        """Joints that stay where the seed has them, in every seed, even where a targeted hand
        moves on them: a mobile base placed beside a table while its arms reach.
        """
    @property
    def holding(self) -> tuple[Held, ...]:
        """Objects the hands hold (`Held`s), as a pick leaves them: each checked as part of the
        robot, as attaching it (`Held.attachment`) would check it, an object in each hand an
        entry each. Empty: nothing.
        """
    @property
    def tool_offsets(self) -> tuple[Pose | None, ...]:
        """Optional per-hand tool frame offset in each hand's IK frame (empty, a single `Pose`,
        or a `Pose` or `None` per hand): each targeted hand's pose targets that offset frame
        instead of the hand's IK frame, and the IK tolerances are met there. The steps drive
        the hand's IK frame toward the target moved back by the offset, so where an arm cannot
        cancel a turn left at the tool (one of five joints, or with a joint at its limit), a
        tool pose it can reach may still be reported missed.
        """
    @override
    def __repr__(self) -> str: ...
    def replace(
        self,
        *,
        world: SupportsIndex = ...,
        targets: Pose | Iterable[Pose | None] = ...,
        seed: ArrayLike | None = ...,
        hold: Iterable[SupportsIndex] = ...,
        holding: Iterable[Held] = ...,
        tool_offsets: Pose | Iterable[Pose | None] = ...,
    ) -> IkProblem:
        """A copy with the fields given changed."""

@final
class IkResult:
    """What `solve_ik` found: problem `i`'s solutions, `result[i]`, an `IkSolutions`, or `None` where
    no seed reached the targets collision-free (why costs another solve: `ik_failures`).
    `seeds(i)` says how each seed of problem `i` ended.
    """
    def __len__(self) -> int: ...
    def __getitem__(self, key: SupportsIndex, /) -> IkSolutions | None: ...
    def seeds(self, problem: SupportsIndex) -> tuple[IkSeed, ...]:
        """How each seed of problem `problem` ended, in order (`IkSeed`s): seed 0 from the
        problem's seed or the robot's default configuration.
        """
    @override
    def __repr__(self) -> str: ...

@final
class IkSeed:
    """How one seed of a problem ended (`IkResult.seeds`): its configuration `q`, its errors from
    the targets (meters and radians, the worst over the targeted hands), its clearances from the
    world and between the robot's own links (meters), and whether it is a solution (`success`:
    within both tolerances, collision-free).
    """
    @property
    def q(self) -> NDArray[np.float32]: ...
    @property
    def position_error(self) -> float: ...
    @property
    def rotation_error(self) -> float: ...
    @property
    def world_clearance(self) -> float: ...
    @property
    def self_clearance(self) -> float: ...
    @property
    def success(self) -> bool: ...
    @override
    def __repr__(self) -> str: ...

@final
class IkSolutions:
    """A problem's solutions (`IkResult[i]`): the configurations of its seeds that reached its
    targets within the tolerances, collision-free; `IkResult.seeds(i)` gives each, its `success`
    set.
    """
    @property
    def best(self) -> NDArray[np.float32]:
        """The solution with the most obstacle clearance."""
    def nearest(self, q: ArrayLike) -> NDArray[np.float32]:
        """The solution nearest `q` (Euclidean in joint space), which keeps a small move on the same
        IK branch: from the robot's current state, the one to go to.
        """
    @override
    def __repr__(self) -> str: ...

@final
class Inertial:
    """A rigid body's mass and how it is spread, in a frame: `Held.payload`,
    `AttachedObject.inertial`, `Pick.payload`.
    """
    def __new__(
        cls,
        mass: SupportsFloat,
        centre_of_mass: ArrayLike | None = None,
        inertia: ArrayLike | None = None,
    ) -> Self: ...
    @property
    def mass(self) -> float:
        """Kilograms."""
    @property
    def centre_of_mass(self) -> NDArray[np.float32]:
        """Meters, in the frame."""
    @property
    def inertia(self) -> NDArray[np.float32]:
        """About the centre of mass, in the frame's axes, kg m²: `(3, 3)`, symmetric."""
    @staticmethod
    def solid(mass: SupportsFloat, shape: Obstacle) -> Inertial:
        """A solid of `mass` kg filling `shape` evenly, in the frame `shape` is given in."""
    @override
    def __eq__(self, value: builtins.object, /) -> bool: ...
    __hash__: ClassVar[None]  # type: ignore[assignment]  # pyright: ignore[reportIncompatibleMethodOverride]
    @override
    def __ne__(self, value: builtins.object, /) -> bool: ...
    @override
    def __repr__(self) -> str: ...
    def replace(
        self,
        *,
        mass: SupportsFloat = ...,
        centre_of_mass: ArrayLike = ...,
        inertia: ArrayLike = ...,
    ) -> Inertial:
        """A copy with the fields given changed."""

class InputError(Error):
    """The call cannot work with what it was given: array shapes, world indices, worlds uploaded to another device, options out of range, degenerate geometry."""

@final
class Intrinsics:
    """Pinhole intrinsics of a depth camera, in pixels."""
    def __new__(
        cls, fx: SupportsFloat, fy: SupportsFloat, cx: SupportsFloat, cy: SupportsFloat
    ) -> Self: ...
    @property
    def fx(self) -> float:
        """Focal length along the image's rows."""
    @property
    def fy(self) -> float:
        """Focal length along its columns."""
    @property
    def cx(self) -> float:
        """The principal point's column."""
    @property
    def cy(self) -> float:
        """The principal point's row."""
    @override
    def __repr__(self) -> str: ...
    def replace(
        self,
        *,
        fx: SupportsFloat = ...,
        fy: SupportsFloat = ...,
        cx: SupportsFloat = ...,
        cy: SupportsFloat = ...,
    ) -> Intrinsics:
        """A copy with the fields given changed."""

@final
class JoinOptions:
    """How `join` checks its blends."""
    def __new__(cls, *, resolution: SupportsFloat = ...) -> Self: ...
    @property
    def resolution(self) -> float:
        """Joint-space spacing of collision checks, as `RrtOptions.resolution`: 1/32."""
    @override
    def __repr__(self) -> str: ...
    def check(self) -> None:
        """Raises the `InputError` the call raises for these options, naming the first one it
        cannot run with: for a host to refuse options when they are set.
        """
    def replace(self, *, resolution: SupportsFloat = ...) -> JoinOptions:
        """A copy with the fields given changed."""

@final
class Joined:
    """One sequence's motions as joined (`join(..)[i]`): one rest-to-rest path (control points
    `(points, dof)`, for `Trajectory`) for each stretch the robot moves without stopping, in order,
    every join blended giving one path and every stop starting another (`paths`); and per join, the
    radius its blend turns within (meters), no more than its `Sequence.blends` radius, or `None`
    where the motion stops (`blends`).
    """
    @property
    def paths(self) -> tuple[NDArray[np.float32], ...]: ...
    @property
    def blends(self) -> tuple[float | None, ...]: ...
    @override
    def __repr__(self) -> str: ...

@final
class JointLimits:
    """Limits replacing a joint's own: its description's, or the defaults in `RobotOptions` where
    the description gives none. Each is optional, as in MoveIt's `joint_limits.yaml`.
    """
    def __new__(
        cls,
        *,
        position: tuple[SupportsFloat, SupportsFloat] | None = ...,
        velocity: SupportsFloat | None = ...,
        acceleration: SupportsFloat | None = ...,
        jerk: SupportsFloat | None = ...,
        torque: SupportsFloat | None = ...,
    ) -> Self: ...
    @property
    def position(self) -> tuple[float, float] | None:
        """`(lower, upper)`; giving them makes a continuous joint an ordinary one."""
    @property
    def velocity(self) -> float | None:
        """rad/s or m/s."""
    @property
    def acceleration(self) -> float | None:
        """rad/s² or m/s²."""
    @property
    def jerk(self) -> float | None:
        """rad/s³ or m/s³."""
    @property
    def torque(self) -> float | None:
        """N m or N, each way: replaces the description's torque (or force) limit, for
        `RobotOptions.torque`.
        """
    @override
    def __eq__(self, value: builtins.object, /) -> bool: ...
    __hash__: ClassVar[None]  # type: ignore[assignment]  # pyright: ignore[reportIncompatibleMethodOverride]
    @override
    def __ne__(self, value: builtins.object, /) -> bool: ...
    @override
    def __repr__(self) -> str: ...
    def replace(
        self,
        *,
        position: tuple[SupportsFloat, SupportsFloat] | None = ...,
        velocity: SupportsFloat | None = ...,
        acceleration: SupportsFloat | None = ...,
        jerk: SupportsFloat | None = ...,
        torque: SupportsFloat | None = ...,
    ) -> JointLimits:
        """A copy with the fields given changed."""

@final
class JointState:
    """Joint position, velocity and acceleration at one instant."""
    def __new__(
        cls,
        position: ArrayLike,
        velocity: ArrayLike | None = None,
        acceleration: ArrayLike | None = None,
    ) -> Self: ...
    @property
    def position(self) -> NDArray[np.float32]:
        """Per joint, radians (meters for prismatic joints)."""
    @property
    def velocity(self) -> NDArray[np.float32]:
        """Per joint, per second."""
    @property
    def acceleration(self) -> NDArray[np.float32]:
        """Per joint, per second squared."""
    @override
    def __eq__(self, value: builtins.object, /) -> bool: ...
    __hash__: ClassVar[None]  # type: ignore[assignment]  # pyright: ignore[reportIncompatibleMethodOverride]
    @override
    def __ne__(self, value: builtins.object, /) -> bool: ...
    @override
    def __repr__(self) -> str: ...
    def replace(
        self, *, position: ArrayLike = ..., velocity: ArrayLike = ..., acceleration: ArrayLike = ...
    ) -> JointState:
        """A copy with the fields given changed."""

@final
class JointTrajectory:
    """One trajectory sampled every `dt` seconds: arrays are `(samples, dof)`."""
    def __new__(
        cls,
        dt: SupportsFloat,
        duration: SupportsFloat,
        positions: ArrayLike,
        velocities: ArrayLike,
        accelerations: ArrayLike,
    ) -> Self: ...
    @property
    def dof(self) -> int:
        """Joints per sample."""
    @property
    def dt(self) -> float:
        """Seconds between samples."""
    @property
    def duration(self) -> float:
        """Seconds from the first sample to the last, which lands exactly on the motion's end (so the
        last interval may be shorter than `dt`).
        """
    @property
    def positions(self) -> NDArray[np.float32]:
        """`(samples, dof)`, radians (meters for prismatic joints)."""
    @property
    def velocities(self) -> NDArray[np.float32]:
        """`(samples, dof)`, per second."""
    @property
    def accelerations(self) -> NDArray[np.float32]:
        """`(samples, dof)`, per second squared."""
    def __len__(self) -> int: ...
    @override
    def __repr__(self) -> str: ...

@final
class Keeps:
    """What a `Follower` keeps where the rest of its motion collides, or the robot is measured past
    `FollowerOptions.tolerance`: the trajectory's path, or only its goal. `Path` is right for any
    trajectory; `Goal` only for one from `plan`, whose path was the planner's choice. A tool path
    (`follow`) or a joined motion (`join`) must keep its path, as the hand's straight move to a
    grasp or away from it must, and the follower cannot tell where a trajectory came from: the
    caller says.
    """

    Path: ClassVar[Keeps]
    Goal: ClassVar[Keeps]
    @override
    def __eq__(self, value: builtins.object, /) -> bool: ...
    @override
    def __hash__(self) -> int: ...
    def __int__(self) -> int: ...
    @override
    def __ne__(self, value: builtins.object, /) -> bool: ...
    @override
    def __repr__(self) -> str: ...

@final
class LinkQualification:
    """How well one link's spheres fit its geometry (`Qualification.links`)."""
    @property
    def link(self) -> str:
        """The link's name."""
    @property
    def spheres(self) -> int:
        """How many collision spheres it has."""
    @property
    def tolerance(self) -> float | None:
        """The tolerance its spheres were fitted to (meters): its own, where
        `RobotOptions.sphere_tolerances` names it, which the fit keeps; else
        `SphereOptions.tolerance` scaled up by what the budget left the links not named. `None`
        for spheres a collision model gave and an attached object's.
        """
    @property
    def overhang(self) -> float:
        """How far its spheres reach beyond its geometry, at most (meters)."""
    @property
    def uncovered(self) -> float:
        """The share of its surface outside every sphere, from 0 to 1, on fresh samples: up to about
        0.02 for fitted spheres, more where a hand-tuned model leaves gaps.
        """
    @property
    def gap(self) -> float:
        """How far the farthest of that surface lies outside the spheres (meters), 0 where none does:
        how deep an obstacle can reach into the link unseen.
        """
    @property
    def thickness(self) -> float:
        """How thick its geometry is where thickest (meters): the largest sphere inside it, across. A
        link thinner than its overhang is mostly sphere.
        """
    @override
    def __repr__(self) -> str: ...

class LoadError(Error):
    """A robot, scene or collision-model file could not be read or understood."""

@final
class MapCounts:
    """How many of a map's voxels are occupied, free and never observed (`OccupancyMap.counts`)."""
    @property
    def occupied(self) -> int:
        """Voxels more likely occupied than not."""
    @property
    def free(self) -> int:
        """Voxels observed and not more likely occupied than not."""
    @property
    def unobserved(self) -> int:
        """Voxels no image has observed: outside every image, along pixels without a reading, or
        hidden behind a surface or the robot.
        """
    @override
    def __repr__(self) -> str: ...

@final
class MeetingOptions:
    """How `handover_poses` proposes meetings."""
    def __new__(cls, *, tilts: ArrayLike = ...) -> Self: ...
    @property
    def tilts(self) -> NDArray[np.float32]:
        """Angles the giver's hand points from straight down toward the taker's side (radians),
        for meetings that turn the object as well: none by default. With a quarter turn the
        hands meet side on, each reaching in level from its own side, where the meetings that
        keep the object's tilt have the giver's hand straight down after a pick from above
        and the taker's straight up under it. For each angle, at every position, the giver's
        hand comes at eight turns about its own z axis. These meetings come after the ones
        that keep the tilt.
        """
    @override
    def __repr__(self) -> str: ...
    def replace(self, *, tilts: ArrayLike = ...) -> MeetingOptions:
        """A copy with the fields given changed."""

@final
class MeshModel:
    """A robot's links as triangle meshes, for clearances measured against its geometry, as MoveIt
    checks a planning scene with FCL: for finished trajectories, not for inner loops. Meshes are
    surfaces; links no joint moves are not checked against the world; primitive obstacles are
    solid, and against a distance grid a link's clearance is the grid's distance at points covering
    its surface to within 5 mm, less 5 mm.
    """
    def __new__(cls, robot: Robot) -> Self: ...
    def clearance(
        self, worlds: Iterable[World], item_world: Iterable[SupportsIndex], q: ArrayLike
    ) -> tuple[Clearance, ...]:
        """The clearances of each configuration, `q` `(items, dof)`, from the obstacles of
        `worlds[item_world[i]]` (`World`s) its links may not touch, and between its links: a tuple
        of `Clearance`, one per item. Runs on rayon's global thread pool, not on a device's
        threads.
        """
    @override
    def __repr__(self) -> str: ...

@final
class Near:
    """The part of a path a `HandSpeed` holds on: where its capped frame
    (`HandSpeed.tool_offset`) is within `radius` of `point`.
    """
    def __new__(cls, point: ArrayLike, radius: SupportsFloat) -> Self: ...
    @property
    def point(self) -> NDArray[np.float32]:
        """The point, in the robot's frame."""
    @property
    def radius(self) -> float:
        """How far from it the caps reach, meters."""
    @override
    def __repr__(self) -> str: ...
    def replace(self, *, point: ArrayLike = ..., radius: SupportsFloat = ...) -> Near:
        """A copy with the fields given changed."""

@final
class Obstacle:
    """Something in a world: a box, ball, cylinder or capsule, made axis-aligned at a center, or a
    distance grid, which `World.load` makes of a scene's mesh, with what it is called (`name`) and
    what may touch it (`touch`). `placed` sets its frame (center and rotation) to a pose; `replace`
    changes its `pose`, `name` or `touch`.
    """
    @staticmethod
    def cuboid(center: ArrayLike, half_extents: ArrayLike, *, name: str | None = None) -> Obstacle:
        """A box at `center` reaching `half_extents` along each axis (meters)."""
    @staticmethod
    def sphere(center: ArrayLike, radius: SupportsFloat, *, name: str | None = None) -> Obstacle:
        """A ball."""
    @staticmethod
    def cylinder(
        center: ArrayLike,
        radius: SupportsFloat,
        half_height: SupportsFloat,
        *,
        name: str | None = None,
    ) -> Obstacle:
        """A solid cylinder along z, `half_height` above and below its center."""
    @staticmethod
    def capsule(
        center: ArrayLike,
        radius: SupportsFloat,
        half_length: SupportsFloat,
        *,
        name: str | None = None,
    ) -> Obstacle:
        """A capsule around the z segment from `-half_length` to `half_length` about its center."""
    @staticmethod
    def from_grid(grid: SdfGrid, *, name: str | None = None) -> Obstacle:
        """A distance grid (`SdfGrid`) in world coordinates, its frame the world's, where grids built
        from points, depth images and maps belong; `placed` moves it. Obstacles of one grid share
        its values.
        """
    def placed(self, pose: Pose) -> Obstacle:
        """The obstacle moved so that its frame (center and rotation) is `pose`: the center it was
        made at is replaced. To compose `pose` on top of the obstacle's current frame (such as
        placing a local geom by its body's pose), use `transformed`.
        """
    def transformed(self, pose: Pose) -> Obstacle:
        """The obstacle moved by `pose`, composing on top of its current frame
        (`self.placed(pose.mul_pose(self.pose))`): keeps any local offset and rotation, unlike
        `placed`, which replaces them.
        """
    @property
    def pose(self) -> Pose:
        """The obstacle's frame: its center and rotation. A sphere is placed with no rotation."""
    @property
    def name(self) -> str | None:
        """What it is called, or `None`: several may share a name, as the parts of one body do.
        `World.named` finds them.
        """
    @property
    def touch(self) -> tuple[Touch, ...]:
        """What may touch it in a world (`Touch`s), as fingers touch what they grasp."""
    def replace(
        self, *, pose: Pose = ..., name: str | None = ..., touch: Iterable[Touch] = ...
    ) -> Obstacle:
        """A copy with `pose`, `name` or `touch` changed:
        `world[k] = world[k].replace(touch=[*world[k].touch, bp.Touch.held(0)])`.
        """
    def bounds(self) -> Bounds:
        """The smallest box that holds it along the axes of the frame its pose is in, not its own:
        for an obstacle of a world, a box along the world's axes.
        """
    def distance(self, p: ArrayLike) -> Distance:
        """The signed distance from point `p` to its surface, and the distance's gradient."""
    @override
    def __repr__(self) -> str: ...

@disjoint_base
class Occlusion:
    """What `SdfGrid.from_depth` assumes about space hidden behind observed surfaces, and
    `OccupancyMap.grid` about space no image has observed.
    """
    @override
    def __repr__(self) -> str: ...
    @final
    class Free(Occlusion):
        """Only observed surfaces are obstacles."""

        __match_args__ = ()
        def __new__(cls) -> Self: ...
        def __getitem__(self, key: SupportsIndex, /) -> Never: ...
        def __len__(self) -> int: ...

    @final
    class Occupied(Occlusion):
        """Everything behind an observed surface, as seen from the camera, is solid, the robot's
        shadow included.
        """

        __match_args__ = ()
        def __new__(cls) -> Self: ...
        def __getitem__(self, key: SupportsIndex, /) -> Never: ...
        def __len__(self) -> int: ...

    @final
    class OccupiedExceptRobotShadow(Occlusion):
        """As `Occupied`, except the space only the robot hides, or a shape the mask was given, which
        is free; in a map, space no image has hidden behind another surface either.
        """

        __match_args__ = ()
        def __new__(cls) -> Self: ...
        def __getitem__(self, key: SupportsIndex, /) -> Never: ...
        def __len__(self) -> int: ...

    @final
    class Band(Occlusion):
        """Within `distance` (meters) behind an observed surface, in depth as seen from the camera,
        is solid; past it, the shadow of the robot and of the mask's shapes and pixels without a
        reading are free. In a map, space no image has observed is solid within `distance` of an
        occupied voxel, in any direction, and the robot's shadow is free.
        """

        __match_args__ = ("distance",)
        def __new__(cls, distance: SupportsFloat) -> Self: ...
        @property
        def distance(self) -> float: ...

@final
class OccupancyMap:
    """Depth images fused over time, as OctoMap fuses them: a fixed grid in the world frame whose
    voxels hold the log-odds that they are occupied. `grid` makes a distance grid of it. A map
    changes in place (`integrate`, `free`, `clear`, `occupy`, `take_readings`, `take_surfaces`);
    calls from several threads take turns.
    """
    def __new__(cls, lo: ArrayLike, hi: ArrayLike, voxel: SupportsFloat) -> Self: ...
    @staticmethod
    def from_shape(shape: Obstacle, options: SdfOptions | None = None) -> OccupancyMap:
        """A map of one primitive obstacle (a distance grid raises `InputError`), laid out as
        `options` lays out a grid: solid in every voxel whose middle lies within half a voxel's
        diagonal of the shape, free elsewhere. `SdfOptions()` if not given.
        """
    def with_weighing(self, weighing: Weighing) -> OccupancyMap:
        """A copy that weighs the images it takes from then on as `weighing` says."""
    def integrate(self, device: Device, image: DepthImage, robot: RobotMask | None = None) -> None:
        """Fuses one depth image on `device`: voxels in front of a reading are misses, voxels at it
        and those holding a reading's point are hits, and the rest are not updated. With a
        `RobotMask`, pixels that see the robot only clear the space in front of it, and the space
        the robot fills is a miss wherever it is.
        """
    def occupancy(self, p: ArrayLike) -> float | None:
        """The probability that the voxel holding `p` is occupied; `None` if it was never observed
        or lies outside the map, or outside the region of a part of one.
        """
    def counts(self) -> MapCounts:
        """How many voxels are occupied, free and never observed; of a part, those inside its region."""
    def occupied(self) -> NDArray[np.float32]:
        """The middles of the voxels more likely occupied than not, `(n, 3)`, in the map's frame, x
        fastest.
        """
    def part(self, region: Obstacle, padding: SupportsFloat) -> OccupancyMap:
        """The part of the map inside `region`, a shape in the map's frame: a map of its own that
        reaches `padding` past the region's bounds, every voxel that does not reach into the region
        left out. `map.part(object, padding).grid(device, Occlusion.Occupied())` is the object as
        the cameras saw into it. A part takes no images.
        """
    def free(self, shape: Obstacle, margin: SupportsFloat) -> None:
        """Marks the voxels within `margin` of `shape` free, as where an object stood before the
        robot carried it away.
        """
    def clear(self, shape: Obstacle, margin: SupportsFloat) -> None:
        """Marks the voxels within `margin` of `shape` never observed: what was seen there no longer
        holds, as where a drawer stood before it was pulled and where it stands now.
        """
    def occupy(self, shape: Obstacle, margin: SupportsFloat) -> None:
        """Marks the voxels within `margin` of `shape` occupied, with one hit's weight or the
        voxel's own where that is more: a shape the world held as an obstacle of its own goes back
        into the map.
        """
    def grid(self, device: Device, unknown: Occlusion) -> SdfGrid:
        """The distance grid of the map, built on `device`: voxels more likely occupied than not are
        solid, and voxels never observed are solid or free as `unknown` (an `Occlusion`) says.
        Raises `InputError` if nothing is solid.
        """
    def refined(
        self,
        device: Device,
        views: Iterable[tuple[DepthImage, RobotMask | None]],
        divisions: SupportsIndex,
    ) -> OccupancyMap:
        """The map with each voxel cut into `divisions` per edge, `views` (pairs of a `DepthImage`
        and its `RobotMask` or `None`) fused again into the smaller voxels. Where the views show
        nothing, a smaller voxel keeps its parent's state.
        """
    def take_readings(
        self,
        take: ArrayLike,
        keep: ArrayLike,
        padding: SupportsFloat,
        inside: Callable[[NDArray[np.float32], float], builtins.object] | None = None,
    ) -> OccupancyMap | None:
        """Takes out the occupied voxels that hold a point of `take` `(n, 3)` and none of `keep`, and
        pass `inside(middle, radius)`, the voxel's middle and the radius of the ball around it (all
        do without it), as a part padded by `padding`, leaving them free in the map; `None` where
        it took none.
        """
    def take_surfaces(
        self,
        device: Device,
        views: Iterable[tuple[DepthImage, RobotMask | None]],
        selected: Iterable[ArrayLike],
        padding: SupportsFloat,
        inside: Callable[[NDArray[np.float32], float], builtins.object] | None = None,
    ) -> OccupancyMap | None:
        """Takes out the voxels of the readings `selected` flags, per view a `bool` array of the
        view's image shape, `(height, width)`, for `views` (pairs of a `DepthImage` and its
        `RobotMask` or `None`) whose labels are known: a voxel is taken where a selected reading
        lands in it or its middle projects to a selected pixel within half a voxel of its depth,
        and stays where its box, as a camera sees it, meets a reading not selected. They must pass
        `inside(middle, radius)` too, where it is given. A part padded by `padding`, or `None`
        where it took none.
        """
    @override
    def __repr__(self) -> str: ...

@final
class OnShape:
    """Which shape each point lies on (`sdf.on_shapes`), per point: `shape`, the shape's index among
    those given, -1 where the point lies on none; and `distance`, how far from that shape's
    surface the point lies (meters, negative inside it), `NaN` where it lies on none.
    """
    @property
    def shape(self) -> NDArray[np.int64]:
        """Per point, the shape it lies on, or -1 (`int64`)."""
    @property
    def distance(self) -> NDArray[np.float32]:
        """Per point, its distance from that shape's surface, or `NaN` (`float32`)."""
    @override
    def __repr__(self) -> str: ...

@disjoint_base
class PairMeshes:
    """What an ignored pair's meshes can do within the joint limits (`IgnoredPair.meshes`)."""
    @final
    class Apart(PairMeshes):
        """They cannot meet at any joint values within the limits, nor one lie inside the other, by
        branch and bound on their distance.
        """

        __match_args__ = ()
        def __new__(cls) -> Self: ...
        def __getitem__(self, key: SupportsIndex, /) -> Never: ...
        def __len__(self) -> int: ...

    @final
    class Meet(PairMeshes):
        """They meet, `depth` deep at the deepest found (meters): evidence, not a bound. Depth is how
        far any of one link's surface points, at most 3 mm apart and at most 6,000 a link, lies
        inside the other. The robot's checks can miss their contacts up to this deep.
        """

        __match_args__ = ("depth",)
        def __new__(cls, depth: SupportsFloat) -> Self: ...
        @property
        def depth(self) -> float: ...

    @final
    class Undecided(PairMeshes):
        """Neither proven apart nor found meeting; `distance` is the least found (meters)."""

        __match_args__ = ("distance",)
        def __new__(cls, distance: SupportsFloat) -> Self: ...
        @property
        def distance(self) -> float: ...

    @final
    class Other(PairMeshes):
        """An outcome these bindings don't know yet, as batchplan describes it."""

        __match_args__ = ("description",)
        def __new__(cls, description: str) -> Self: ...
        @property
        def description(self) -> str: ...

@final
class Part:
    """A robot description placed in a robot made of several (see `Robot.assemble`)."""
    def __new__(cls, path: StrPath, prefix: str = ..., base: Pose | None = None) -> Self: ...
    @property
    def path(self) -> Path:
        """The description file: URDF or MJCF."""
    @property
    def prefix(self) -> str:
        """Prefixed to every link and joint name of the description, such as `left_`."""
    @property
    def base(self) -> Pose:
        """Where the description's root link sits in the robot's frame."""
    @override
    def __eq__(self, value: builtins.object, /) -> bool: ...
    __hash__: ClassVar[None]  # type: ignore[assignment]  # pyright: ignore[reportIncompatibleMethodOverride]
    @override
    def __ne__(self, value: builtins.object, /) -> bool: ...
    @override
    def __repr__(self) -> str: ...
    def replace(self, *, path: StrPath = ..., prefix: str = ..., base: Pose = ...) -> Part:
        """A copy with the fields given changed."""

@final
class Pick:
    """A hand picking up one obstacle of its world."""
    def __new__(
        cls,
        world: SupportsIndex,
        start: ArrayLike,
        object: SupportsIndex,
        grasps: Iterable[Hold | Pose],
        *,
        transit_world: SupportsIndex | None = ...,
        depart_world: SupportsIndex | None = ...,
        transit: bool = ...,
        hand: SupportsIndex = ...,
        body: PickBody | None = ...,
        parts: Iterable[SupportsIndex] = ...,
        also: HandGrasps | None = ...,
        approach: SupportsFloat = ...,
        lift: ArrayLike = ...,
        support: Iterable[SupportsIndex] = ...,
        constraints: Iterable[HandConstraint] = ...,
        enough: SupportsIndex | None = ...,
        payload: Inertial | None = ...,
        holding: Iterable[Held] = ...,
    ) -> Self: ...
    @property
    def world(self) -> int:
        """The world's index in the batch: the one the hand grasps and moves in in, and every
        other step's unless that names its own.
        """
    @property
    def transit_world(self) -> int | None:
        """The world the start is checked and the transit planned in, where it is another: as
        many obstacles as `world` has, in its order, shaped or touched otherwise.
        """
    @property
    def depart_world(self) -> int | None:
        """The world the object is lifted in, where it is another, likewise."""
    @property
    def start(self) -> NDArray[np.float32]:
        """Where the robot starts, at rest."""
    @property
    def transit(self) -> bool:
        """Whether the path from the start to where the move in begins is planned: `True`.
        Without it the plans hold the two straight moves alone (`TaskPlan.begin` is where a
        way to them ends), and the start, which is not checked for collision, only says which
        solution of a grasp is nearest and where the joints other hands move wait.
        """
    @property
    def hand(self) -> int:
        """The hand that picks it up."""
    @property
    def object(self) -> int:
        """The contact obstacle, by index. Grasps are expressed in its frame."""
    @property
    def body(self) -> PickBody | None:
        """The whole body carried when the fingers grasp a part of it."""
    @property
    def parts(self) -> tuple[int, ...]:
        """The object's other shapes, by index, as `World.named` finds a body's: the fingers may
        touch them as they may `object`, they leave with it, and the hold has them as they are
        (`Held.parts`). Empty: none.
        """
    @property
    def grasps(self) -> tuple[Hold, ...]:
        """Ways of holding the object (`Hold`s, or poses held with the fingers as loaded), each
        in the object's frame (its center and rotation); any one will do. `grasps` proposes
        poses for a box, ball, cylinder or capsule.
        """
    @property
    def also(self) -> HandGrasps | None:
        """A second hand that takes hold of the object with `hand`, by grasps of its own in the
        same frame (`HandGrasps`): `None`, `hand` picks it up alone. The two lists go together
        entry by entry, candidate `k` the pair of `grasps[k]` and `also.grasps[k]`, its cost
        the sum and its locked joints both holds'; `held` names the second hand in
        `Held.also`.
        """
    @property
    def approach(self) -> float:
        """How far back along its own z axis the hand begins to move in to a grasp (meters)."""
    @property
    def lift(self) -> NDArray[np.float32]:
        """Where the hand takes the object once it holds it, in the world's frame (meters)."""
    @property
    def support(self) -> tuple[int, ...]:
        """Obstacles the object rests on, by index: it may touch them as it leaves."""
    @property
    def constraints(self) -> tuple[HandConstraint, ...]:
        """Where the hands must stay along the transit. The start must keep them; a grasp whose
        move in begins where they break stops at the transit. A task without its transit has
        no use for them.
        """
    @property
    def enough(self) -> int | None:
        """How many plans will do: `None`, every grasp is tried. With a count, the grasps are
        tried in their order, a few at a time, until that many have got through, and the
        plans are the first that many in the grasps' order, least cost first and the quickest
        among equals.
        """
    @property
    def payload(self) -> Inertial | None:
        """What it picks weighs (`Inertial`), in the frame of the shape it lifts, for a robot that
        keeps torque limits: the move away carries it, and `TaskPlan.held` gives it as
        `Held.payload`. `None`: it weighs nothing.
        """
    @property
    def holding(self) -> tuple[Held, ...]:
        """What other hands hold through the task (`Held`s, as a problem's `holding`), each
        checked as part of the robot: empty, nothing. Tasks of a call that hold alike run as a
        batch of their own.
        """
    def lift_world(self, departure: World) -> World:
        """The world for executing the lift with the returned hold attached."""
    @override
    def __repr__(self) -> str: ...
    def replace(
        self,
        *,
        world: SupportsIndex = ...,
        transit_world: SupportsIndex | None = ...,
        depart_world: SupportsIndex | None = ...,
        start: ArrayLike = ...,
        transit: bool = ...,
        hand: SupportsIndex = ...,
        object: SupportsIndex = ...,
        body: PickBody | None = ...,
        parts: Iterable[SupportsIndex] = ...,
        grasps: Iterable[Hold | Pose] = ...,
        also: HandGrasps | None = ...,
        approach: SupportsFloat = ...,
        lift: ArrayLike = ...,
        support: Iterable[SupportsIndex] = ...,
        constraints: Iterable[HandConstraint] = ...,
        enough: SupportsIndex | None = ...,
        payload: Inertial | None = ...,
        holding: Iterable[Held] = ...,
    ) -> Pick:
        """A copy with the fields given changed."""

@final
class PickBody:
    """The full shape to carry and the other obstacles that leave when one part is picked up."""
    def __new__(cls, shape: Obstacle, other_parts: abc.Sequence[SupportsIndex]) -> Self: ...
    @property
    def shape(self) -> Obstacle:
        """The whole body's collision shape, at its pose in the world."""
    @property
    def other_parts(self) -> tuple[int, ...]:
        """The other obstacle indices that depart with the contact part, each given once."""
    @override
    def __repr__(self) -> str: ...
    def replace(
        self, *, shape: Obstacle = ..., other_parts: Iterable[SupportsIndex] = ...
    ) -> PickBody:
        """A copy with the fields given changed."""

@final
class Place:
    """A hand setting down the object it holds."""
    def __new__(
        cls,
        world: SupportsIndex,
        start: ArrayLike,
        held: Held,
        releases: Iterable[Release | Pose],
        *,
        transit_world: SupportsIndex | None = ...,
        depart_world: SupportsIndex | None = ...,
        transit: bool = ...,
        idle: ArrayLike | None = ...,
        lower: ArrayLike = ...,
        retreat: SupportsFloat = ...,
        open: Iterable[Mapping[str, SupportsFloat]] = ...,
        enough: SupportsIndex | None = ...,
        support: Iterable[SupportsIndex] = ...,
        onto: Held | None = ...,
        constraints: Iterable[HandConstraint] = ...,
        holding: Iterable[Held] = ...,
    ) -> Self: ...
    @property
    def world(self) -> int:
        """The world's index in the batch: the one the hand moves in in to where it lets go, and
        every other step's unless that names its own. The held object is not one of its
        obstacles.
        """
    @property
    def transit_world(self) -> int | None:
        """The world the start is checked and the transit planned in, where it is another: as
        many obstacles as `world` has, in its order, shaped or touched otherwise.
        """
    @property
    def depart_world(self) -> int | None:
        """The world the hand backs off in, where it is another, likewise."""
    @property
    def start(self) -> NDArray[np.float32]:
        """Where the robot starts, at rest, holding the object."""
    @property
    def transit(self) -> bool:
        """Whether the path from the start to where the move in begins is planned: `True`.
        Without it the plans hold the two straight moves alone (`TaskPlan.begin` is where a
        way to them ends), and the start, which is not checked for collision, only says which
        solution of a release is nearest and where the joints other hands move wait, unless
        `idle` says so.
        """
    @property
    def idle(self) -> NDArray[np.float32] | None:
        """Where the joints only other hands move go on the transit, as a configuration of which
        only those joints count: another arm going home while this one carries the object.
        `None` keeps them where `start` has them. Where two hands hold the object, only the
        joints neither moves count.
        """
    @property
    def held(self) -> Held:
        """What the hand holds, and how: a pick's `TaskPlan.held`. Where another hand holds it
        too (`Held.also`, one other), the start has both at their grasps and they set it down
        together: the lower keeps the other at its grasp, both grippers open, and each hand
        backs off in turn.
        """
    @property
    def releases(self) -> tuple[Release, ...]:
        """Where to let go of the object (`Release`s, or poses to set it down at); any one will
        do. `place_poses` gives an object's symmetric turns at one spot.
        """
    @property
    def lower(self) -> NDArray[np.float32]:
        """How the hand moves in to where it lets go, in the world's frame (meters)."""
    @property
    def retreat(self) -> float:
        """How far back along its own z axis the hand moves once it lets go (meters)."""
    @property
    def open(self) -> tuple[MappingProxyType[str, float], ...]:
        """Values the fingers may open to where the hand lets go, each as `Held.locked` names
        them, in the order preferred: a release lets go at the first with which the hand, where
        it lets go and on its move away, is clear, and its plan says which
        (`TaskPlan.opening`). The release is then solved with the fingers where they hold the
        object, not where the robot was loaded with them. Joints an opening does not name are
        as loaded. Empty: the hand opens to where the robot was loaded with them.
        """
    @property
    def enough(self) -> int | None:
        """How many plans will do: `None`, every release is tried. With a count, the releases are
        tried in their order, a few at a time, until that many have got through, and the plans
        are the first that many in the releases' order, least cost first and the quickest
        among equals.
        """
    @property
    def support(self) -> tuple[int, ...]:
        """Obstacles the object is set on, by index: it may touch them as it arrives."""
    @property
    def onto(self) -> Held | None:
        """What other hands hold that the object is set on or into: their `Held`, where `start`
        has it, on a device without it too. The object may touch it where it arrives and
        where it lies, not on the transit, and every joint that moves a hand that holds it
        stays where `start` has it through the whole place. `None`: set on nothing a hand
        holds.
        """
    @property
    def constraints(self) -> tuple[HandConstraint, ...]:
        """Where the hands must stay along the transit, as a cup carried upright. The start must
        keep them; a pose whose move in begins where they break stops at the transit. A task
        without its transit has no use for them.
        """
    @property
    def holding(self) -> tuple[Held, ...]:
        """What other hands hold through the task (`Held`s, as a problem's `holding`), each
        checked as part of the robot: empty, nothing. Tasks of a call that hold alike run as a
        batch of their own.
        """
    @override
    def __repr__(self) -> str: ...
    def replace(
        self,
        *,
        world: SupportsIndex = ...,
        transit_world: SupportsIndex | None = ...,
        depart_world: SupportsIndex | None = ...,
        start: ArrayLike = ...,
        transit: bool = ...,
        idle: ArrayLike | None = ...,
        held: Held = ...,
        releases: Iterable[Release | Pose] = ...,
        lower: ArrayLike = ...,
        retreat: SupportsFloat = ...,
        open: Iterable[Mapping[str, SupportsFloat]] = ...,
        enough: SupportsIndex | None = ...,
        support: Iterable[SupportsIndex] = ...,
        onto: Held | None = ...,
        constraints: Iterable[HandConstraint] = ...,
        holding: Iterable[Held] = ...,
    ) -> Place:
        """A copy with the fields given changed."""

@disjoint_base
class PlanFailure:
    """Why a problem of a `PlanResult` has no valid path, the first thing that stopped it."""
    @override
    def __str__(self) -> str: ...
    @override
    def __repr__(self) -> str: ...
    @final
    class StartCollides(PlanFailure):
        """The start collides, with `contacts`, nearest first: plan from a free state. A link against
        what a hand holds (`RobotPart.Held`) may be of a hand that has let go of it and has
        still to back off, or of one that works on it: name that hand's links
        (`Robot.hand_links`) in the hold's `Held.touch_links`, and they may touch it.
        """

        __match_args__ = ("contacts",)
        def __new__(cls, contacts: tuple[Contact, ...]) -> Self: ...
        @property
        def contacts(self) -> tuple[Contact.World | Contact.SelfCollision, ...]: ...

    @final
    class GoalCollides(PlanFailure):
        """The goal collides, and so does every equivalent of it a whole turn away; for a pose
        goal, IK reaches the poses only in collision, at the solution with the most clearance.
        `contacts` says with what, nearest first.
        """

        __match_args__ = ("contacts",)
        def __new__(cls, contacts: tuple[Contact, ...]) -> Self: ...
        @property
        def contacts(self) -> tuple[Contact.World | Contact.SelfCollision, ...]: ...

    @final
    class GoalUnreachable(PlanFailure):
        """No configuration IK finds reaches the goal's poses within its tolerances, keeping the
        problem's held joints and constraints: they lie beyond the arm's reach or its joint limits,
        or need more seeds or iterations than `PlanOptions.goal_ik` gives. `hands` gives each hand
        the goal's IK targets as `IkFailure.Unreachable` does, from the last round or its retry
        without the collision push. The hands not `converged` miss, the one with the
        largest error at the seed nearest all the poses and any other at every seed. Where every
        hand has converged, IK reached the poses, but none of its solutions keeps the problem's
        constraints.
        """

        __match_args__ = ("hands",)
        def __new__(cls, hands: tuple[HandResidual, ...]) -> Self: ...
        @property
        def hands(self) -> tuple[HandResidual, ...]: ...

    @final
    class NoPath(PlanFailure):
        """The search drew every sample it may (`RrtOptions.max_iterations`) without joining the
        start to the goal: the way is blocked, or too narrow for the samples given.
        """

        __match_args__ = ()
        def __new__(cls) -> Self: ...
        def __getitem__(self, key: SupportsIndex, /) -> Never: ...
        def __len__(self) -> int: ...

    @final
    class NoSpline(PlanFailure):
        """A path was found, but no spline along it (fitted, repaired, or with more control points)
        checked collision-free, or followed the start's motion.
        """

        __match_args__ = ()
        def __new__(cls) -> Self: ...
        def __getitem__(self, key: SupportsIndex, /) -> Never: ...
        def __len__(self) -> int: ...

    @final
    class OutOfTime(PlanFailure):
        """The time budget ran out first."""

        __match_args__ = ()
        def __new__(cls) -> Self: ...
        def __getitem__(self, key: SupportsIndex, /) -> Never: ...
        def __len__(self) -> int: ...

@final
class PlanOptions:
    """How `plan` searches, shortens, fits and optimizes paths."""
    def __new__(
        cls,
        *,
        start_limit_tolerance: SupportsFloat = ...,
        seeds: SupportsIndex = ...,
        control_points: SupportsIndex = ...,
        samples_per_span: SupportsIndex = ...,
        iterations: SupportsIndex = ...,
        history: SupportsIndex = ...,
        initial_step: SupportsFloat = ...,
        acceleration_weight: SupportsFloat = ...,
        velocity_weight: SupportsFloat = ...,
        collision: CollisionWeights = ...,
        validate_substeps: SupportsIndex = ...,
        rng_seed: SupportsIndex = ...,
        rrt: RrtOptions = ...,
        shortcut: ShortcutOptions = ...,
        goal_ik: IkOptions = ...,
        time_budget: SupportsFloat | None = ...,
    ) -> Self: ...
    @property
    def start_limit_tolerance(self) -> float:
        """Largest start-position violation to clamp, in radians (meters for prismatic joints).
        Default 0 is strict. Larger violations are errors; continuous joints stay unchanged.
        Goals and start velocities stay unchanged. It forgives joint limits, not contacts:
        see `PlanFailure.StartCollides`.
        """
    @property
    def seeds(self) -> int:
        """Seeds trajectory optimization runs per problem, besides the searched path: its spline,
        the straight lines to the goal and its equivalents, then bends through random via
        points. 0 keeps the searched path as it is.
        """
    @property
    def control_points(self) -> int:
        """B-spline control points per path, including the three pinned at each end (at least 7).
        A searched path that no spline this size follows is fitted again with twice as many.
        """
    @property
    def samples_per_span(self) -> int:
        """Collision samples per span during optimization."""
    @property
    def iterations(self) -> int:
        """L-BFGS steps of trajectory optimization."""
    @property
    def history(self) -> int:
        """Steps L-BFGS remembers (1 to 8)."""
    @property
    def initial_step(self) -> float:
        """Largest joint change of a step without history: the first, and any after a reset."""
    @property
    def acceleration_weight(self) -> float:
        """Weight of squared second differences of control points."""
    @property
    def velocity_weight(self) -> float:
        """Weight of squared differences of control points (path length)."""
    @property
    def collision(self) -> CollisionWeights:
        """Collision cost of the optimization."""
    @property
    def validate_substeps(self) -> int:
        """Samples per span splines are checked at, at least: more where samples would lie
        farther apart than `shortcut.resolution`.
        """
    @property
    def rng_seed(self) -> int:
        """Seed of the optimization seeds' random via points. Each problem draws its own from it
        and its start and goal, so a problem's plan does not depend on the others in its batch.
        """
    @property
    def rrt(self) -> RrtOptions:
        """Searching for each path: RRT-Connect after the straight line."""
    @property
    def shortcut(self) -> ShortcutOptions:
        """Shortening and smoothing the path found."""
    @property
    def goal_ik(self) -> IkOptions:
        """IK for pose goals: its seeds, iterations and tolerances. Problems it finds no
        collision-free solution for are solved again with four times the seeds, up to sixteen
        times.
        """
    @property
    def time_budget(self) -> float | None:
        """Seconds after which optimizing and searching stop and the best valid paths so far are
        returned; validation still runs after it. Pose goals' first round of IK counts toward
        it and always runs; their later rounds do not start once it has passed. Results then
        depend on machine speed; without a budget they are the same on every run.
        """
    @override
    def __repr__(self) -> str: ...
    def check(self) -> None:
        """Raises the `InputError` the call raises for these options, naming the first one it
        cannot run with: for a host to refuse options when they are set.
        """
    def replace(
        self,
        *,
        start_limit_tolerance: SupportsFloat = ...,
        seeds: SupportsIndex = ...,
        control_points: SupportsIndex = ...,
        samples_per_span: SupportsIndex = ...,
        iterations: SupportsIndex = ...,
        history: SupportsIndex = ...,
        initial_step: SupportsFloat = ...,
        acceleration_weight: SupportsFloat = ...,
        velocity_weight: SupportsFloat = ...,
        collision: CollisionWeights = ...,
        validate_substeps: SupportsIndex = ...,
        rng_seed: SupportsIndex = ...,
        rrt: RrtOptions = ...,
        shortcut: ShortcutOptions = ...,
        goal_ik: IkOptions = ...,
        time_budget: SupportsFloat | None = ...,
    ) -> PlanOptions:
        """A copy with the fields given changed."""

@final
class PlanProblem:
    """A path from a start to a goal, a configuration or a pose per hand, in one world."""
    def __new__(
        cls,
        world: SupportsIndex,
        start: ArrayLike,
        goal: ArrayLike | Pose | Iterable[Pose | None],
        *,
        start_motion: StartMotion | None = ...,
        hold: Iterable[SupportsIndex] = ...,
        constraints: Iterable[HandConstraint] = ...,
        holding: Iterable[Held] = ...,
        tool_offsets: Pose | Iterable[Pose | None] = ...,
    ) -> Self: ...
    @property
    def world(self) -> int:
        """The world's index in the batch."""
    @property
    def start(self) -> NDArray[np.float32]:
        """Where the path starts."""
    @property
    def goal(self) -> NDArray[np.float32] | tuple[Pose | None, ...]:
        """Where the path ends: a configuration, or a pose per hand.

        A configuration is reached up to whole turns: continuous joints turn the short way (or
        the long way, if that is the one that is free), and a joint whose range spans more than
        a turn may end a turn away from this value when that is nearer or free.

        Poses are a `Pose` for a robot with one hand, or a `Pose` or `None` per hand (for
        `None`, the joints only that hand moves stay where `start` has them), and come back as
        that tuple. `plan`
        solves IK for them from `start`, its other seeds drawn around it at spreads growing to
        the joints' whole ranges (`PlanOptions.goal_ik`, with more seeds where those find
        nothing collision-free), and the path ends at the collision-free solution nearest
        `start`, up to whole turns, that keeps the problem's constraints.
        """
    @property
    def start_motion(self) -> StartMotion | None:
        """How the robot is already moving at `start`, to replan mid-motion; `None` starts at
        rest.
        """
    @property
    def hold(self) -> tuple[int, ...]:
        """Joints that stay where `start` has them, as an arm that waits while another moves;
        `goal` has the same values there.
        """
    @property
    def constraints(self) -> tuple[HandConstraint, ...]:
        """Where the hands must stay along the whole path, as a tray carried upright; `start` and
        `goal` must keep them. Every state the path is checked at keeps them.
        """
    @property
    def holding(self) -> tuple[Held, ...]:
        """Objects the hands hold along the path (`Held`s), as a pick leaves them: each checked
        as part of the robot, as attaching it (`Held.attachment`) would check it, an object in
        each hand an entry each. Empty: nothing.
        """
    @property
    def tool_offsets(self) -> tuple[Pose | None, ...]:
        """Optional per-hand tool frame offset in each hand's IK frame (empty, a single `Pose`,
        or a `Pose` or `None` per hand): for a pose goal, each targeted hand's pose targets
        that offset frame instead of the hand's IK frame, and `goal_ik`'s tolerances are met
        there. Its steps drive the hand's IK frame toward the target moved back by the offset,
        so where an arm cannot cancel a turn left at the tool (one of five joints, or with a
        joint at its limit), a tool pose it can reach may still be reported unreachable.
        """
    @override
    def __repr__(self) -> str: ...
    def replace(
        self,
        *,
        world: SupportsIndex = ...,
        start: ArrayLike = ...,
        goal: ArrayLike | Pose | Iterable[Pose | None] = ...,
        start_motion: StartMotion | None = ...,
        hold: Iterable[SupportsIndex] = ...,
        constraints: Iterable[HandConstraint] = ...,
        holding: Iterable[Held] = ...,
        tool_offsets: Pose | Iterable[Pose | None] = ...,
    ) -> PlanProblem:
        """A copy with the fields given changed."""
    def with_vertical_approach(
        self, robot: Robot, *, half_width: SupportsFloat, tilt: SupportsFloat, twist: SupportsFloat
    ) -> PlanProblem:
        """Bound each targeted hand origin to a vertical column about its goal, preserving the
        problem's other constraints. Half-width is in world meters, tilt and twist in radians.
        """

@final
class PlanResult:
    """What `plan` found: problem `i`'s answer, `result[i]`, its shortest valid path (a `Planned`:
    `path`, `valid` and `length`), or a `PlanFailure` saying why it has none. `seeds(i)` gives each
    seed's path: the searched one, then the optimized ones.
    """
    def __len__(self) -> int: ...
    def __getitem__(
        self, key: SupportsIndex, /
    ) -> (
        Planned
        | PlanFailure.StartCollides
        | PlanFailure.GoalCollides
        | PlanFailure.GoalUnreachable
        | PlanFailure.NoPath
        | PlanFailure.NoSpline
        | PlanFailure.OutOfTime
    ): ...
    def seeds(self, problem: SupportsIndex) -> tuple[Planned, ...]:
        """Every seed of problem `problem`, in order (`Planned`s): the searched path, then
        `PlanOptions.seeds` optimized ones.
        """
    @override
    def __repr__(self) -> str: ...

@final
class Planned:
    """A planned path: a problem's answer (`PlanResult[i]`), or one of its seeds
    (`PlanResult.seeds`): its path as B-spline control points `(points, dof)` for `Trajectory`, or
    `None` for a seed that has none; whether it passed validation, collision-free along it
    (`valid`, always for an answer); and its joint-space `length`.
    """
    @property
    def path(self) -> NDArray[np.float32] | None: ...
    @property
    def valid(self) -> bool: ...
    @property
    def length(self) -> float: ...
    @override
    def __repr__(self) -> str: ...

@final
class Pose:
    """A position and a rotation: a frame relative to another. Rotations are unit quaternions,
    scalar last, `(x, y, z, w)`, as ROS, SciPy and glam order them. For one ordered scalar
    first, `(w, x, y, z)`, as MuJoCo orders them, pass `scalar_first=True` and read
    `rotation_scalar_first`.
    """
    def __new__(
        cls,
        position: ArrayLike | None = None,
        rotation: ArrayLike | None = None,
        *,
        scalar_first: bool = False,
    ) -> Self: ...
    @property
    def position(self) -> NDArray[np.float32]:
        """`(x, y, z)`, in meters."""
    @property
    def rotation(self) -> NDArray[np.float32]:
        """`(x, y, z, w)`."""
    @property
    def rotation_scalar_first(self) -> NDArray[np.float32]:
        """The rotation with its scalar first, `(w, x, y, z)`, as MuJoCo orders a quaternion."""
    IDENTITY: ClassVar[Pose]
    def mul_pose(self, other: Pose) -> Pose:
        """This pose followed by `other`, in this pose's frame:
        `world_from_hand.mul_pose(hand_from_tool)`.
        """
    def inverse(self) -> Pose:
        """The pose that undoes this one."""
    def is_unit(self) -> bool:
        """Whether it is finite with a unit rotation (to 1e-3): a pose every call that takes one
        accepts.
        """
    @override
    def __eq__(self, value: builtins.object, /) -> bool: ...
    __hash__: ClassVar[None]  # type: ignore[assignment]  # pyright: ignore[reportIncompatibleMethodOverride]
    @override
    def __ne__(self, value: builtins.object, /) -> bool: ...
    @override
    def __repr__(self) -> str: ...
    def replace(self, *, position: ArrayLike = ..., rotation: ArrayLike = ...) -> Pose:
        """A copy with the fields given changed."""

@final
class PoseTolerance:
    """Per-axis pose tolerances for `ToolPath` and `HandPath`.

    An infinite component (`float("inf")`, or `>= pi` for a rotation axis) leaves that axis
    unconstrained: `PoseTolerance.axis_aligned` constrains position and the tool's z axis
    while letting the hand spin freely about z; `PoseTolerance.position_only` constrains
    position alone.
    """
    def __new__(
        cls, position: ArrayLike, rotation: ArrayLike, *, world_position: bool = False
    ) -> Self: ...
    @property
    def position(self) -> NDArray[np.float32]:
        """Allowed position error along each axis (meters: x, y, z). `inf` leaves an axis free."""
    @property
    def rotation(self) -> NDArray[np.float32]:
        """Allowed rotation error about each axis of the target pose (radians: x, y, z).
        `inf` (or `>= pi`) leaves that axis free.
        """
    @property
    def world_position(self) -> bool:
        """Whether `position` is measured along the world's axes (`True`) or the target pose's
        local axes (`False`, default).
        """
    @staticmethod
    def exact(position: SupportsFloat, rotation: SupportsFloat) -> PoseTolerance:
        """Tight isotropic tolerances on all 6 DoF (meters and radians)."""
    @staticmethod
    def position_only(position: SupportsFloat) -> PoseTolerance:
        """Constrains position within `position` (meters) and leaves orientation free."""
    @staticmethod
    def axis_aligned(position: SupportsFloat, tilt: SupportsFloat) -> PoseTolerance:
        """Constrains position within `position` (meters) and the tool's z axis within `tilt`
        (radians), leaving spin about z completely free.
        """
    @override
    def __eq__(self, value: builtins.object, /) -> bool: ...
    __hash__: ClassVar[None]  # type: ignore[assignment]  # pyright: ignore[reportIncompatibleMethodOverride]
    @override
    def __ne__(self, value: builtins.object, /) -> bool: ...
    @override
    def __repr__(self) -> str: ...
    def replace(
        self, *, position: ArrayLike = ..., rotation: ArrayLike = ..., world_position: bool = ...
    ) -> PoseTolerance:
        """A copy with the fields given changed."""

@final
class Pull:
    """A hand drawing a handle along a line while the fixture stays in the planning world."""
    def __new__(
        cls,
        world: SupportsIndex,
        start: ArrayLike,
        object: SupportsIndex,
        grasps: Iterable[Hold | Pose],
        direction: ArrayLike,
        distance: SupportsFloat,
        *,
        transit_world: SupportsIndex | None = ...,
        transit: bool = ...,
        hand: SupportsIndex = ...,
        approach: SupportsFloat = ...,
        constraints: Iterable[HandConstraint] = ...,
        enough: SupportsIndex | None = ...,
        holding: Iterable[Held] = ...,
    ) -> Self: ...
    @property
    def world(self) -> int:
        """The world's index in the batch: the one the hand grips, draws and lets go in, and the
        transit's unless `transit_world` names another.
        """
    @property
    def transit_world(self) -> int | None:
        """The world the start is checked and the transit planned in, where it is another: as
        many obstacles as `world` has, in its order, shaped or touched otherwise.
        """
    @property
    def start(self) -> NDArray[np.float32]:
        """Where the robot starts, at rest."""
    @property
    def transit(self) -> bool:
        """Whether the path from the start to where the move in begins is planned: `True`.
        Without it the plans hold the moves in and away and the draw alone (`TaskPlan.begin`
        is where a way to them ends).
        """
    @property
    def hand(self) -> int:
        """The hand that draws it."""
    @property
    def object(self) -> int:
        """The contact obstacle's index in the world. A stationary distance grid may be contacted."""
    @property
    def grasps(self) -> tuple[Hold, ...]:
        """Ways of holding the object (`Hold`s, or poses held with the fingers as loaded), each
        in the object's frame, as `Pick.grasps`; any one will do.
        """
    @property
    def approach(self) -> float:
        """How far back along its own z axis the hand begins to move in to a grasp, and moves
        away to once it lets go (meters).
        """
    @property
    def direction(self) -> NDArray[np.float32]:
        """The line's unit direction in the world frame."""
    @property
    def distance(self) -> float:
        """Signed nonzero distance along the line in meters."""
    @property
    def constraints(self) -> tuple[HandConstraint, ...]:
        """Where the hands must stay along the transit, as a pick's."""
    @property
    def enough(self) -> int | None:
        """How many plans will do, as `Pick.enough`: `None`, every grasp is tried."""
    @property
    def holding(self) -> tuple[Held, ...]:
        """What other hands hold through the task (`Held`s, as a problem's `holding`), each
        checked as part of the robot: empty, nothing. Tasks of a call that hold alike run as a
        batch of their own.
        """
    @override
    def __repr__(self) -> str: ...
    def replace(
        self,
        *,
        world: SupportsIndex = ...,
        transit_world: SupportsIndex | None = ...,
        start: ArrayLike = ...,
        transit: bool = ...,
        hand: SupportsIndex = ...,
        object: SupportsIndex = ...,
        grasps: Iterable[Hold | Pose] = ...,
        approach: SupportsFloat = ...,
        direction: ArrayLike = ...,
        distance: SupportsFloat = ...,
        constraints: Iterable[HandConstraint] = ...,
        enough: SupportsIndex | None = ...,
        holding: Iterable[Held] = ...,
    ) -> Pull:
        """A copy with the fields given changed."""

@final
class Qualification:
    """How well a robot's collision spheres fit its geometry, from `Robot.qualify`: a robot that loads
    may still have spheres unfit to plan with, such as fingers inside spheres too large to grasp
    small objects.
    """
    @property
    def links(self) -> tuple[LinkQualification, ...]:
        """Every link with both geometry and spheres, in the robot's order."""
    @property
    def tips(self) -> tuple[float, ...]:
        """Per hand: how far its spheres reach past its IK frame along the frame's z axis (meters),
        as `Robot.tip` gives it.
        """
    @property
    def finger_directions(self) -> tuple[NDArray[np.float32] | None, ...]:
        """Per hand: which way its fingers point in its IK frame, a unit `(x, y, z)`, measured from
        the robot at its default configuration: from where the hand is fixed to the arm (its
        palm's origin) to the middle of its fingers' spheres. A hand whose frame keeps the
        convention `RobotOptions.ee_links` states, z out of the hand, has z as its largest part,
        positive (a hand with one moving jaw leans toward that jaw); one whose largest part is along
        another axis approaches its grasps, and measures its tip, along another axis than its
        fingers: give it a frame turned to fit (`RobotOptions.frames`). `None` for a hand
        without finger spheres.
        """
    @property
    def massless(self) -> tuple[str, ...]:
        """Links with geometry and no mass, and links whose mass the description defines by a rule
        its loader does not follow: what to look at before `RobotOptions.torque`.
        """
    @property
    def ignored(self) -> tuple[IgnoredPair, ...]:
        """Every pair of links the collision model never checks against each other, as
        `CollisionModel.ignored_pairs` orders them, each an `IgnoredPair` that says why: a contact
        between them goes unseen.
        """
    @property
    def budget(self) -> SphereBudget | None:
        """The budget the spheres were fitted within as the robot loaded, a `SphereBudget` that says
        whether it was given or derived from the robot (`SphereOptions.budget`); what it left each
        link is its `tolerance`. `None` where the options gave the collision model.
        """
    @override
    def __repr__(self) -> str: ...

@final
class Release:
    """One place a hand may let go of what it holds, as a place tries it. Where a place takes
    releases, a `Pose` is one that sets the object down there, at cost 0.
    """
    def __new__(
        cls, pose: Pose, *, drop: SupportsFloat = ..., cost: SupportsFloat = ...
    ) -> Self: ...
    @property
    def pose(self) -> Pose:
        """The object's frame where the hand lets go of it."""
    @property
    def drop(self) -> float:
        """How far the object drops once let go, in meters along world -z, to where it is
        expected to rest at the same attitude: 0, set down there. The move away is checked
        against the object through that drop (`TaskPlan.falling`).
        """
    @property
    def cost(self) -> float:
        """What the caller holds against this release, as `Hold.cost`: 0."""
    @override
    def __repr__(self) -> str: ...
    @staticmethod
    def from_(source: Rest | Fall | Pose) -> Release:
        """Rust's `Release::from`: from a `Rest`, the object set down where it rests, and from a
        `Fall`, let go there to drop as it does, each at its cost; from a `Pose`, set down
        there at cost 0.
        """
    def replace(
        self, *, pose: Pose = ..., drop: SupportsFloat = ..., cost: SupportsFloat = ...
    ) -> Release:
        """A copy with the fields given changed."""

@final
class Rest:
    """A rest `rests_on` found. `Release.from_(rest)` sets the object down there, at the rest's cost."""
    @property
    def pose(self) -> Pose:
        """The object's frame where it rests, in the surface's frame."""
    @property
    def support(self) -> NDArray[np.float32]:
        """What it touches, `(n, 3)`: the corners of the convex hull, seen from above, of the
        support's points that touch it, anticlockwise from above, each at its height.
        """
    @property
    def tipping(self) -> float:
        """How far its weight can be tipped, any way, before its contacts no longer hold it
        (radians): at least `RestOptions.tipping`.
        """
    @property
    def cost(self) -> float:
        """How far it rests from the problem's `near`, in x and y (meters): 0 where the problem has
        none. A place's release takes it as its cost.
        """
    @override
    def __repr__(self) -> str: ...

@disjoint_base
class RestFailure:
    """Why a problem of `rests_on` has no rest (`rest_failures`): how near the search came."""
    @override
    def __str__(self) -> str: ...
    @override
    def __repr__(self) -> str: ...
    @final
    class Unsupported(RestFailure):
        """Nothing of the support lies under the object anywhere it was set down."""

        __match_args__ = ()
        def __new__(cls) -> Self: ...
        def __getitem__(self, key: SupportsIndex, /) -> Never: ...
        def __len__(self) -> int: ...

    @final
    class Unheld(RestFailure):
        """Set down at `pose`, it touches the support (`support`, as `Rest.support`) and that does
        not hold it. `push` is the unit mean of the directions the support pushes it along there,
        zero where it touches nothing; `blocked` what would be in its way there even if it were
        held (`Blocking`), or `None`.
        """

        __match_args__ = ("pose", "support", "push", "blocked")
        def __new__(
            cls,
            pose: Pose,
            support: NDArray[np.float32],
            push: NDArray[np.float32],
            blocked: Blocking | None,
        ) -> Self: ...
        @property
        def pose(self) -> Pose: ...
        @property
        def support(self) -> NDArray[np.float32]: ...
        @property
        def push(self) -> NDArray[np.float32]: ...
        @property
        def blocked(self) -> Blocking | None: ...

    @final
    class Tips(RestFailure):
        """It is held at `pose`, but its weight can be tipped only by `tipping` (radians), less than
        `RestOptions.tipping`; `blocked` what would be in its way there even if it held.
        """

        __match_args__ = ("pose", "support", "tipping", "blocked")
        def __new__(
            cls,
            pose: Pose,
            support: NDArray[np.float32],
            tipping: SupportsFloat,
            blocked: Blocking | None,
        ) -> Self: ...
        @property
        def pose(self) -> Pose: ...
        @property
        def support(self) -> NDArray[np.float32]: ...
        @property
        def tipping(self) -> float: ...
        @property
        def blocked(self) -> Blocking | None: ...

    @final
    class Blocked(RestFailure):
        """It rests (`rest`, a `Rest`), but for a point in its way (`by`, a `Blocking`)."""

        __match_args__ = ("rest", "by")
        def __new__(cls, rest: Rest, by: Blocking) -> Self: ...
        @property
        def rest(self) -> Rest: ...
        @property
        def by(self) -> Blocking: ...

@final
class RestOptions:
    """How `rests_on` and `falls_into` set objects down. The surfaces' frame has its z axis up,
    against gravity.
    """
    def __new__(
        cls,
        *,
        turns: SupportsIndex = ...,
        spacing: SupportsFloat = ...,
        touching: SupportsFloat = ...,
        clearance: SupportsFloat = ...,
        tipping: SupportsFloat = ...,
        friction: SupportsFloat = ...,
        look_closer: bool = ...,
        seen_from_above_holds: bool = ...,
    ) -> Self: ...
    @property
    def turns(self) -> int:
        """The turns about the vertical each spot is tried at, from a problem's `rotation` round a
        whole turn: 8.
        """
    @property
    def spacing(self) -> float:
        """How far apart the spots its middle is set down over lie, seen from above (meters):
        1 cm.
        """
    @property
    def touching(self) -> float:
        """How near under the object a support point counts as touching it (meters): 2 mm."""
    @property
    def clearance(self) -> float:
        """How far every point that is not the support's stays from the object (meters): 1 cm,
        so that `place` checks it clear where it was found clear.
        """
    @property
    def tipping(self) -> float:
        """How far the object's weight must be able to tip, any way, with its contacts still
        holding it (radians), in [0, π/2): 5°.
        """
    @property
    def friction(self) -> float:
        """The friction between the object and what it rests on: 0.5."""
    @property
    def look_closer(self) -> bool:
        """Whether a rest narrower than the spots are apart is looked for closer about one place
        a turn: `True`.
        """
    @property
    def seen_from_above_holds(self) -> bool:
        """Whether a support point whose normal faces down holds the object up where it was seen
        from above: `True`, since the normals of a top read with noise can face down in
        places.
        """
    @override
    def __repr__(self) -> str: ...
    def replace(
        self,
        *,
        turns: SupportsIndex = ...,
        spacing: SupportsFloat = ...,
        touching: SupportsFloat = ...,
        clearance: SupportsFloat = ...,
        tipping: SupportsFloat = ...,
        friction: SupportsFloat = ...,
        look_closer: bool = ...,
        seen_from_above_holds: bool = ...,
    ) -> RestOptions:
        """A copy with the fields given changed."""

@final
class RestProblem:
    """One object `rests_on` or `falls_into` sets down, on one of the call's surfaces."""
    def __new__(
        cls,
        object: Obstacle,
        surface: SupportsIndex,
        *,
        rotation: ArrayLike = ...,
        near: ArrayLike | None = ...,
    ) -> Self: ...
    @property
    def object(self) -> Obstacle:
        """The object: its shape in its own frame, as `Held.object` has it (its pose is not
        read), its centre of mass at its middle. A box, ball, cylinder or capsule; not a
        distance grid.
        """
    @property
    def surface(self) -> int:
        """The surface it is set down on, by its index among the call's."""
    @property
    def rotation(self) -> NDArray[np.float32]:
        """How it is turned at its first rests, in the surface's frame: no rotation, upright as it
        stands in its own frame.
        """
    @property
    def near(self) -> NDArray[np.float32] | None:
        """Where the caller would have it set down, if it rests near there: a point in the
        surface's frame, its height not read. The rests and falls then come nearest it first,
        each costing that distance. `None`.
        """
    @override
    def __eq__(self, value: builtins.object, /) -> bool: ...
    __hash__: ClassVar[None]  # type: ignore[assignment]  # pyright: ignore[reportIncompatibleMethodOverride]
    @override
    def __ne__(self, value: builtins.object, /) -> bool: ...
    @override
    def __repr__(self) -> str: ...
    def replace(
        self,
        *,
        object: Obstacle = ...,
        surface: SupportsIndex = ...,
        rotation: ArrayLike = ...,
        near: ArrayLike | None = ...,
    ) -> RestProblem:
        """A copy with the fields given changed."""

@final
class Robot:
    """A robot's kinematic tree and collision spheres, from URDF or MJCF. Immutable once loaded."""
    @staticmethod
    def load(path: StrPath, options: RobotOptions | None = None) -> Robot:
        """Loads a URDF or MJCF file. Collision spheres are fitted unless `options.collision_model`
        gives them.
        """
    @staticmethod
    def assemble(parts: Iterable[Part], options: RobotOptions | None = None) -> Robot:
        """A robot made of several descriptions, such as two arms at a table: each part's link and
        joint names get its prefix, its root link is fixed at its base, and the parts hang from one
        root link, `world`. The options name links and joints with their prefixes; give each arm's
        hand in `ee_links`.
        """
    @property
    def parts(self) -> tuple[Part, ...]:
        """The descriptions the robot was loaded from: one for `Robot.load`, its parts for
        `Robot.assemble`.
        """
    @staticmethod
    def from_urdf(urdf: str, options: RobotOptions | None = None) -> Robot:
        """A robot from a URDF's text, as ROS publishes it on `/robot_description`."""
    @property
    def name(self) -> str:
        """The robot name from its description."""
    @property
    def dof(self) -> int:
        """The number of actuated joints: the length of every configuration."""
    @property
    def joint_names(self) -> tuple[str, ...]:
        """The actuated joints' names, in the order configurations hold them."""
    @property
    def link_names(self) -> tuple[str, ...]:
        """Every link of the robot, by name, in tree order."""
    @property
    def lower(self) -> NDArray[np.float32]:
        """Each joint's lower position limit (radians, or meters for prismatic joints)."""
    @property
    def upper(self) -> NDArray[np.float32]:
        """Each joint's upper position limit."""
    @property
    def continuous(self) -> NDArray[np.bool_]:
        """Which joints are continuous: they turn without limit and their values wrap every 2π. For
        them, `lower` and `upper` give the turn (−π to π) that seeds and samples come from, not
        limits.
        """
    @property
    def default_q(self) -> NDArray[np.float32]:
        """The configuration plans start from by default and IK's first seed starts at."""
    @property
    def max_velocity(self) -> NDArray[np.float32]:
        """Each joint's velocity limit (per second), with `RobotOptions.velocity_scale` applied."""
    @property
    def max_acceleration(self) -> NDArray[np.float32]:
        """Each joint's acceleration limit, with `RobotOptions.acceleration_scale` applied."""
    @property
    def max_jerk(self) -> NDArray[np.float32]:
        """Each joint's jerk limit, with `RobotOptions.jerk_scale` applied."""
    @property
    def collision_model(self) -> CollisionModel:
        """The collision spheres in use, generated or as given."""
    @property
    def hands(self) -> int:
        """The number of hands: IK target frames (`RobotOptions.ee_links`)."""
    @property
    def reach(self) -> float:
        """How far from the origin of its frame the robot reaches (meters): a bound on its collision
        spheres' farthest points over every configuration within the joint limits.
        """
    def hand_reach(self, hand: SupportsIndex = 0) -> HandReach | None:
        """An outer bound on this hand's poses, or None for a chain without a certificate."""
    def breach(self, constraints: Iterable[HandConstraint], q: ArrayLike) -> str | None:
        """Why configuration `q` breaks `constraints` (`HandConstraint`s), if it does: the
        constraint, the bound and by how much, in words; `None` where it keeps them. Bounds below
        IK's precision count as `plan` counts them, so this is the test a plan's start and goals
        must pass. Raises `InputError` for constraints the robot can't keep, as `plan` refuses
        them, or a `q` without one finite value per joint.
        """
    def ee_pose(self, q: ArrayLike, hand: SupportsIndex = 0) -> Pose:
        """World pose of hand `hand`'s IK target frame at configuration `q`."""
    def link_pose(self, q: ArrayLike, link: str) -> Pose | None:
        """World pose of the named link at configuration `q`, or `None` if the robot has no such
        link.
        """
    def hand_joints(self, hand: SupportsIndex) -> tuple[int, ...]:
        """The joints that move hand `hand`, root first: the actuated joints of its chain (a mimic
        joint counts as its leader).
        """
    def hand_links(self, hand: SupportsIndex) -> tuple[str, ...]:
        """Names of the links of hand `hand`, for `Touch`: the first link at or above its frame that
        has collision spheres and every link below that one, its fingers and any object it holds.
        Links, not bodies: an MJCF body whose joint sits off its origin, or that has several
        joints, loads as a link named `body/joint` for each such joint, without geometry, then the
        body's own; those names are no MuJoCo body's.
        """
    def finger_links(self, hand: SupportsIndex) -> tuple[str, ...]:
        """Names of the links hand `hand` grips with: those `RobotOptions.finger_links` names for it,
        or else its links below the palm that have collision spheres. Empty for a hand with none,
        such as a suction cup or a bare flange.
        """
    def ee_link(self, hand: SupportsIndex) -> str:
        """The name of hand `hand`'s IK frame: the link `RobotOptions.ee_links` names for it, with its
        part's prefix on a robot made of parts, as `link_pose` takes it.
        """
    def hand_chain(self, hand: SupportsIndex) -> tuple[str, ...]:
        """Names of the links on the way to hand `hand`'s IK frame that a joint of their own moves,
        root first, as `link_pose` takes them; `hand_joints` lists the joints that move them. The
        first is the link the root-most of those joints moves: an arm's shoulder where the arm
        stands on a fixed base, but a torso the hands share, or a mobile base, where a joint moves
        those.
        """
    def bounds(self, joint: SupportsIndex) -> tuple[float, float]:
        """Joint `joint`'s position limits, `(lower, upper)`: `lower` and `upper`, but unbounded for a
        continuous joint, which turns without limit. What a configuration is checked and clamped
        against.
        """
    def within(self, q: ArrayLike) -> bool:
        """Whether every joint of `q` is within its `bounds`: any value of a continuous joint is."""
    def tip(self, hand: SupportsIndex) -> float:
        """How far hand `hand`'s spheres reach past its IK frame along the frame's z axis at the
        default configuration (meters): how much deeper than a grasp the fingertips go, for
        `ShapeGraspOptions.tip`. Negative where every sphere stays short of the frame. Along z, as
        a hand's frame points out of the hand (`RobotOptions.ee_links`): for a frame whose fingers
        point another way (`Qualification.finger_directions`) it measures something else, until a
        frame turned to fit stands in (`RobotOptions.frames`).
        """
    def gripper(self, hand: SupportsIndex, calibration: GripperCalibration) -> Gripper:
        """Hand `hand` as a parallel-jaw gripper with the widths, finger joints and friction a
        caller measured of it, for every call that grasps with it. A calibration that contradicts
        itself or the model raises `InputError`; `Gripper.sliding` says whether its jaws slide.
        Its `closed` joints may be ones the collision model was fitted with locked: a hold at
        another opening than the loaded one relocks them, which `Robot.relock` then refuses.
        """
    def hand_spheres(self, hand: SupportsIndex) -> tuple[HandSphere, ...]:
        """Hand `hand`'s collision spheres at the default configuration, in its IK frame: its palm's
        and its fingers', as the locked joints hold them, and those of any object it holds.
        Placed by a pose of the frame, they are the hand there, whatever the arm does.
        """
    def spheres(self, q: ArrayLike) -> NDArray[np.float32]:
        """Every collision sphere at configuration `q`, in the robot's frame, `(n, 4)` as
        `x, y, z, radius`, link by link: what the world is checked against. Within a link of more
        than 64 spheres they come in the order of its clusters, not `collision_model`'s: do not pair
        the two by index.
        """
    def attach(self, object: AttachedObject) -> Robot:
        """The robot holding `object`, fixed to one of its links: its spheres fitted to the object's
        shapes and checked as part of the robot. Make a device for it with `Device.with_robot`, so
        the uploaded worlds keep working.
        """
    def qualify(self, pair_meshes: bool = False) -> Qualification:
        """How well the collision spheres fit the robot's geometry, link by link, how far each hand's
        spheres reach past its IK frame, which way its fingers point in it, and the pairs of links
        never checked and why: what to check before planning with a new robot or a hand-tuned
        collision model. Measured against the geometry the spheres are fitted to, with
        `RobotOptions.spheres`' seed. It reads the mesh files, so it takes about as long as
        fitting, and `pair_meshes` (off by default) seconds more: for each ignored pair but adjacent
        links and attached objects, what its meshes can do (`IgnoredPair.meshes`). Raises
        `LoadError` where a mesh cannot be read.
        """
    def detach(self, name: str) -> Robot:
        """The robot without the attached object named `name`."""
    def relock(self, joints: Mapping[str, SupportsFloat]) -> Robot:
        """The robot with joints it locked at load held at new values, as a torso that moved: by
        name, each one it locked.
        """
    @override
    def __repr__(self) -> str: ...
    @property
    def torque_limits(self) -> list[tuple[float, float]]:
        """Each joint's `(least, greatest)` torque (force, for a prismatic joint), N m or N:
        infinite where there is none.
        """
    def torque(self, state: JointState) -> NDArray[np.float32]:
        """The torques that move the robot through `state` (a `JointState`) under the gravity of
        `RobotOptions.torque`: its inverse dynamics, with each joint's armature.
        """

@final
class RobotMask:
    """Which of one depth image's readings are a robot's (`DepthImage.robot_mask`), or of the shapes
    a caller holds (`with_shapes`), or read just behind them (`with_band`).
    """
    @property
    def on_robot(self) -> NDArray[np.bool_]:
        """Per pixel, `(height, width)`: whether its reading is of the robot, of what it holds, or of
        a shape the mask was given. A caller may flag more, with `replace(on_robot=flags)`, as the
        readings of an object it is about to grasp: a flagged reading is left out of a grid or a
        map as the robot's is.
        """
    def replace(self, *, on_robot: ArrayLike = ...) -> RobotMask:
        """A copy with `on_robot` changed: flags of the same image, `(height, width)`."""
    def with_shapes(
        self, device: Device, image: DepthImage, shapes: Iterable[Obstacle], margin: ArrayLike
    ) -> RobotMask:
        """The mask with `shapes` (obstacles, in the image's frame) left out as the robot is: a
        reading within `margin` of a shape is that shape's, and the space a shape fills is free in
        a grid or a map of the image. `margin` is `(c0, c1, c2)`: a reading at depth `z` may lie
        `c0 + c1 * z + c2 * z * z` meters from a shape and be its. `image` is the image the mask was
        made of; its rows are read on the device's threads.
        """
    def with_band(
        self, device: Device, image: DepthImage, margin: ArrayLike, pixels: SupportsIndex
    ) -> RobotMask:
        """The mask with the readings flagged that a camera gives just behind a flagged thing's
        outline, within `pixels` pixels of it and behind its surface by more than `margin` at
        their depth (as `with_shapes` takes it), on a ray that does not enter the thing. `pixels`
        is the camera's: 1 for a sensor that samples disparity a fraction of a pixel off, half the
        window for a stereo block matcher; 0 changes nothing.
        """
    @override
    def __repr__(self) -> str: ...

@final
class RobotOptions:
    """How `Robot.load` and `Robot.assemble` build a robot from its description."""
    def __new__(
        cls,
        *,
        base_link: str | None = ...,
        ee_links: Iterable[str] = ...,
        frames: Iterable[Frame] = ...,
        finger_links: Mapping[str, Iterable[str]] = ...,
        default_q: Mapping[str, SupportsFloat] = ...,
        lock_joints: Mapping[str, SupportsFloat] = ...,
        joint_limits: Mapping[str, JointLimits] = ...,
        package_dirs: Iterable[StrPath] = ...,
        collision_model: CollisionModel | None = ...,
        spheres: SphereOptions = ...,
        sphere_tolerances: Mapping[str, SupportsFloat] = ...,
        srdf: str | None = ...,
        max_velocity: SupportsFloat = ...,
        max_acceleration: SupportsFloat = ...,
        max_jerk: SupportsFloat = ...,
        velocity_scale: SupportsFloat = ...,
        acceleration_scale: SupportsFloat = ...,
        jerk_scale: SupportsFloat = ...,
        torque: TorqueOptions | None = ...,
    ) -> Self: ...
    @property
    def base_link(self) -> str | None:
        """Root of the planned tree; defaults to the description's root link."""
    @property
    def ee_links(self) -> tuple[str, ...]:
        """IK target frames, one per hand (end effector): links by name, an MJCF's named
        `<site>`s on the robot's bodies, or `frames`. Defaults to the link with the most
        actuated joints above it. Set it for robots with grippers, and name each hand of a
        robot with several. A hand's frame has its z axis out of the hand, along its fingers,
        and they open along its y axis: grasps approach along z, and `Robot.tip` measures along
        it. `Qualification.finger_directions` says which way a hand's fingers point in its
        frame.
        """
    @property
    def frames(self) -> tuple[Frame, ...]:
        """Named frames fixed to links (`Frame`), as an MJCF's `<site>`s are, for a description
        of any format: a tool frame the description lacks, or one of its frames turned so its
        z axis points along the fingers. A frame is a link of the robot where `ee_links` names
        it, and only there.
        """
    @property
    def finger_links(self) -> MappingProxyType[str, tuple[str, ...]]:
        """Per hand, by its link in `ee_links`: the links it grips with, for a hand whose fingers
        are not the links below its palm, as a gripper whose fixed jaw is part of the palm's
        link (then name the palm too). Hands left out keep the links below their palm.
        """
    @property
    def default_q(self) -> MappingProxyType[str, float]:
        """Where the robot rests by default (`Robot.default_q`), by joint name, as an SRDF's
        `group_state` names them: no order to know before the robot loads. A joint not named
        rests at zero where its limits contain zero, else in the middle of its range. A name
        that is no joint the robot plans with, or a value outside its limits, raises
        `LoadError` naming it.
        """
    @property
    def lock_joints(self) -> MappingProxyType[str, float]:
        """Joints held at a value and removed from planning (mimics of a locked joint follow it).
        A joint that follows another is locked through its leader: it may be named with the
        leader, at the value the leader gives it, and is an error named alone or elsewhere.
        """
    @property
    def joint_limits(self) -> MappingProxyType[str, JointLimits]:
        """Limits by joint name, replacing the description's; mimic joints may be named too. The
        scales below apply on top. Planar, ball and floating joints become joints named
        `<joint>_x`, `_y`, `_z` (translations, which need position limits from here) and
        `_theta` or `_rx`, `_ry`, `_rz` (rotations).
        """
    @property
    def package_dirs(self) -> tuple[Path, ...]:
        """Directories searched for `package://` packages: each is a package or holds packages.
        Directories above the description file are searched after these.
        """
    @property
    def collision_model(self) -> CollisionModel | None:
        """Collision spheres; fitted to the description's geometry with `spheres` when `None`."""
    @property
    def spheres(self) -> SphereOptions:
        """How spheres are fitted when there is no `collision_model`, and the `max_overhang` one
        given is held to; checked either way.
        """
    @property
    def sphere_tolerances(self) -> MappingProxyType[str, float]:
        """Per link, by name: how far its spheres may reach beyond its geometry (meters), in place
        of `spheres.tolerance`, as fingers fitted tighter than the arm so they can grasp small
        objects. A tolerance named here is kept: these links take the spheres they need first,
        and the links not named share what the budget leaves, all at `spheres.tolerance`
        scaled up by one factor where it is short. Name the hands' links to give them the
        budget first. A kept tolerance bounds overhang at up to twice it, and halving one about
        doubles the spheres its link takes: name the links that need it, at the loosest
        tolerance the task allows. A budget that cannot hold the named links, with one sphere
        for each other link, is a `LoadError` that says how many spheres they take, the budget
        at which the robot fits as asked, and the least that loads at all.
        """
    @property
    def srdf(self) -> str | None:
        """A MoveIt SRDF's text, whose disabled collision pairs are added to the collision
        model's.
        """
    @property
    def max_velocity(self) -> float:
        """Velocity limit (rad/s or m/s) for joints whose description gives none (MJCF has none)."""
    @property
    def max_acceleration(self) -> float:
        """Acceleration limit (rad/s² or m/s²) for joints whose description gives none."""
    @property
    def max_jerk(self) -> float:
        """Jerk limit (rad/s³ or m/s³) for joints whose description gives none."""
    @property
    def velocity_scale(self) -> float:
        """Scales every joint's velocity limit, its description's or `max_velocity`, in (0, 1].
        Plans, timings and checks all keep within the scaled limits.
        """
    @property
    def acceleration_scale(self) -> float:
        """Scales every joint's acceleration limit, in (0, 1]."""
    @property
    def jerk_scale(self) -> float:
        """Scales every joint's jerk limit, in (0, 1]."""
    @property
    def torque(self) -> TorqueOptions | None:
        """Keeps every joint's torque within its limit wherever a trajectory is timed, stopped or
        checked, from the links' masses and the joints' torque limits the description gives,
        under this gravity. Opt-in: timing takes 1.3 to 2.6 times as long with it. An object
        held (`Held.payload`) or attached (`AttachedObject.inertial`) without a mass weighs
        nothing: the arm keeps its own limits only. `None`: torque is not kept.
        """
    @override
    def __repr__(self) -> str: ...
    def replace(
        self,
        *,
        base_link: str | None = ...,
        ee_links: Iterable[str] = ...,
        frames: Iterable[Frame] = ...,
        finger_links: Mapping[str, Iterable[str]] = ...,
        default_q: Mapping[str, SupportsFloat] = ...,
        lock_joints: Mapping[str, SupportsFloat] = ...,
        joint_limits: Mapping[str, JointLimits] = ...,
        package_dirs: Iterable[StrPath] = ...,
        collision_model: CollisionModel | None = ...,
        spheres: SphereOptions = ...,
        sphere_tolerances: Mapping[str, SupportsFloat] = ...,
        srdf: str | None = ...,
        max_velocity: SupportsFloat = ...,
        max_acceleration: SupportsFloat = ...,
        max_jerk: SupportsFloat = ...,
        velocity_scale: SupportsFloat = ...,
        acceleration_scale: SupportsFloat = ...,
        jerk_scale: SupportsFloat = ...,
        torque: TorqueOptions | None = ...,
    ) -> RobotOptions:
        """A copy with the fields given changed."""

@disjoint_base
class RobotPart:
    """A part of the robot: one of its links, by name, or what a hand holds. Where a part may touch
    something (`Touch.links`, `Held.touch_links`), a link's name is one too.
    """
    @override
    def __str__(self) -> str: ...
    @override
    def __repr__(self) -> str: ...
    @final
    class Link(RobotPart):
        """A link of the robot, by its name."""

        __match_args__ = ("name",)
        def __new__(cls, name: str) -> Self: ...
        @property
        def name(self) -> str: ...

    @final
    class Held(RobotPart):
        """What hand `hand` holds."""

        __match_args__ = ("hand",)
        def __new__(cls, hand: SupportsIndex) -> Self: ...
        @property
        def hand(self) -> int: ...

    @override
    def __eq__(self, value: builtins.object, /) -> bool: ...
    @override
    def __hash__(self) -> int: ...
    @override
    def __ne__(self, value: builtins.object, /) -> bool: ...

@final
class RrtOptions:
    """How the search for each path runs: RRT-Connect after the straight line."""
    def __new__(
        cls,
        *,
        range: SupportsFloat = ...,
        resolution: SupportsFloat = ...,
        max_iterations: SupportsIndex = ...,
        rng_seed: SupportsIndex = ...,
        clearance: SupportsFloat = ...,
        clearance_ramp: SupportsFloat = ...,
    ) -> Self: ...
    @property
    def range(self) -> float:
        """Longest edge a tree grows by (joint-space distance)."""
    @property
    def resolution(self) -> float:
        """Spacing of collision checks along edges (joint-space distance), at least 1e-4."""
    @property
    def max_iterations(self) -> int:
        """Samples a problem draws from the joint ranges before it gives up. 0 tries only the
        straight lines and their bends.
        """
    @property
    def rng_seed(self) -> int:
        """Where in the Halton sequence samples start."""
    @property
    def clearance(self) -> float:
        """Clearance edges keep from the world (meters), shrinking to zero within
        `clearance_ramp` (joint-space distance) of the start and the goals, which may touch the
        world.
        """
    @property
    def clearance_ramp(self) -> float:
        """Joint-space distance from the path's ends over which the clearance ramps up."""
    @override
    def __repr__(self) -> str: ...
    def replace(
        self,
        *,
        range: SupportsFloat = ...,
        resolution: SupportsFloat = ...,
        max_iterations: SupportsIndex = ...,
        rng_seed: SupportsIndex = ...,
        clearance: SupportsFloat = ...,
        clearance_ramp: SupportsFloat = ...,
    ) -> RrtOptions:
        """A copy with the fields given changed."""

@final
class Screw:
    """A line a thing turns about, and how far it moves along the line as it turns: a knob or a
    valve's wheel about its axis, a lever about its hinge, a cap about its axis as its thread
    carries it along.
    """
    def __new__(
        cls, point: ArrayLike, direction: ArrayLike, pitch: SupportsFloat = 0.0
    ) -> Self: ...
    @property
    def point(self) -> NDArray[np.float32]:
        """A point on the line (meters)."""
    @property
    def direction(self) -> NDArray[np.float32]:
        """The line's direction, a unit vector: a positive angle turns right-handed about it."""
    @property
    def pitch(self) -> float:
        """How far a thing carried about the line moves along `direction` for each radian it
        turns (meters): 0 for a turn about an axis.
        """
    def carry(self, pose: Pose, angle: SupportsFloat) -> Pose:
        """`pose` carried `angle` radians about the line, right-handed about `direction`, and
        `pitch * angle` along it.
        """
    def path(self, pose: Pose, angle: SupportsFloat, precision: SupportsFloat) -> tuple[Pose, ...]:
        """The poses a frame at `pose` passes through carried `angle` about the line, after `pose`
        and up to it carried all the way, as `ToolPath.waypoints` takes them: near enough
        together that the straight moves `follow` makes between them stray at most
        `precision` (meters) from its true path. Raises `InputError` for a screw that is not
        finite or not unit, a pose that is not, an angle that is not finite or a precision not
        above 0.
        """
    @override
    def __eq__(self, value: builtins.object, /) -> bool: ...
    __hash__: ClassVar[None]  # type: ignore[assignment]  # pyright: ignore[reportIncompatibleMethodOverride]
    @override
    def __ne__(self, value: builtins.object, /) -> bool: ...
    @override
    def __repr__(self) -> str: ...
    def replace(
        self, *, point: ArrayLike = ..., direction: ArrayLike = ..., pitch: SupportsFloat = ...
    ) -> Screw:
        """A copy with the fields given changed."""

@final
class SdfGrid:
    """Signed distances (meters, negative inside) on a regular grid in its own frame, stored as half
    floats and interpolated trilinearly. Built grids err toward collision: each point holds at most
    the true signed distance, lowered by half a voxel diagonal. `Obstacle.from_grid` puts one in a
    world; worlds that share a grid object share its values on the device.
    """
    def __new__(
        cls,
        dims: abc.Sequence[SupportsIndex],
        voxel: SupportsFloat,
        origin: ArrayLike,
        distances: ArrayLike,
    ) -> Self: ...
    @staticmethod
    def from_mesh(
        vertices: ArrayLike, triangles: ArrayLike, options: SdfOptions | None = None
    ) -> SdfGrid:
        """The distance field of a closed triangle mesh, in the mesh's frame: `vertices` `(n, 3)`,
        `triangles` `(m, 3)` indices into them. Open or non-manifold meshes have no inside and
        raise `InputError`. `SdfOptions()` if not given.
        """
    @staticmethod
    def from_convex_hull(vertices: ArrayLike, options: SdfOptions | None = None) -> SdfGrid:
        """The distance field of the convex hull of `vertices` `(n, 3)`, as MuJoCo collides meshes.
        `SdfOptions()` if not given.
        """
    @staticmethod
    def from_points(
        device: Device, points: ArrayLike, options: SdfOptions | None = None
    ) -> SdfGrid:
        """The distance field of surface points `(n, 3)`, such as a point cloud: voxels holding a
        point are solid. Built on `device`. `SdfOptions()` if not given.
        """
    @staticmethod
    def from_depth(
        device: Device,
        image: DepthImage,
        robot: RobotMask | None,
        behind: Occlusion,
        options: SdfOptions | None = None,
    ) -> SdfGrid:
        """The distance field seen in one depth image, spanning the observed points plus the
        padding: space outside the image and along pixels without a reading is free, and space
        behind observed surfaces is what `behind` (an `Occlusion`) says. With a `RobotMask`
        (`robot`, or `None`), its readings are not obstacles and the space the robot fills is free.
        Built on `device`. `SdfOptions()` if not given.
        """
    @property
    def dims(self) -> tuple[int, int, int]:
        """Grid points along x, y and z."""
    @property
    def voxel(self) -> float:
        """Meters between neighbouring grid points."""
    @property
    def lower_corner(self) -> NDArray[np.float32]:
        """The grid's first point, its box's lower corner, in its frame."""
    @property
    def upper_corner(self) -> NDArray[np.float32]:
        """The grid's last point, its box's upper corner, in its frame."""
    def distance(self, p: ArrayLike) -> Distance:
        """The signed distance at point `p` (in the grid's frame), and its gradient."""
    @override
    def __eq__(self, value: builtins.object, /) -> bool: ...
    __hash__: ClassVar[None]  # type: ignore[assignment]  # pyright: ignore[reportIncompatibleMethodOverride]
    @override
    def __ne__(self, value: builtins.object, /) -> bool: ...
    @override
    def __repr__(self) -> str: ...

@final
class SdfOptions:
    """How a distance grid is laid out, as `World.load` builds one for each mesh of a scene."""
    def __new__(cls, *, voxel: SupportsFloat = ..., padding: SupportsFloat = ...) -> Self: ...
    @property
    def voxel(self) -> float:
        """Spacing of the grid points (meters)."""
    @property
    def padding(self) -> float:
        """How far the grid reaches beyond the geometry (meters); beyond it, distances are
        extrapolated. Keep it at least the collision margin plus the robot's largest sphere
        radius.
        """
    @override
    def __repr__(self) -> str: ...
    def replace(self, *, voxel: SupportsFloat = ..., padding: SupportsFloat = ...) -> SdfOptions:
        """A copy with the fields given changed."""

@final
class Sequence:
    """Motions to run one after another in one world, each path starting where the one before ends."""
    def __new__(
        cls,
        world: SupportsIndex,
        paths: Iterable[ArrayLike],
        blends: ArrayLike,
        *,
        constraints: Iterable[HandConstraint] = ...,
        holding: Iterable[Held] = ...,
    ) -> Self: ...
    @property
    def world(self) -> int:
        """Index of its world in the uploaded batch."""
    @property
    def paths(self) -> tuple[NDArray[np.float32], ...]:
        """The motions' paths in order: rest-to-rest B-spline control points `(points, dof)` each."""
    @property
    def blends(self) -> NDArray[np.float32]:
        """Per join, one fewer than the paths, its blend radius (meters): near it, the joined path
        leaves the paths only while every hand is within this distance of where it is at the
        join. 0 stops there.
        """
    @property
    def constraints(self) -> tuple[HandConstraint, ...]:
        """Where the hands must stay (`HandConstraint`): every blend keeps them, and a join whose
        blends all break them stops.
        """
    @property
    def holding(self) -> tuple[Held, ...]:
        """Objects the hands hold through the sequence (`Held`s), as a pick leaves them: every blend
        is checked with each. Empty: nothing.
        """
    def replace(
        self,
        *,
        world: SupportsIndex = ...,
        paths: Iterable[ArrayLike] = ...,
        blends: ArrayLike = ...,
        constraints: Iterable[HandConstraint] = ...,
        holding: Iterable[Held] = ...,
    ) -> Sequence:
        """A copy with the fields given changed."""
    @override
    def __repr__(self) -> str: ...

@final
class ServoOptions:
    """How `servo` moves the hand."""
    def __new__(
        cls,
        *,
        hand: SupportsIndex = ...,
        dt: SupportsFloat = ...,
        gain: SupportsFloat = ...,
        linear: SupportsFloat = ...,
        angular: SupportsFloat = ...,
        slow_within: SupportsFloat = ...,
        halt_within: SupportsFloat = ...,
        damping: SupportsFloat = ...,
    ) -> Self: ...
    @property
    def hand(self) -> int:
        """The hand that moves."""
    @property
    def dt(self) -> float:
        """The control period (seconds): 10 ms."""
    @property
    def gain(self) -> float:
        """Gain from the pose's error to the hand's velocity (1/s): 4."""
    @property
    def linear(self) -> float:
        """Cap on the hand's speed (m/s): 0.1."""
    @property
    def angular(self) -> float:
        """Cap on how fast it turns (rad/s): 0.5."""
    @property
    def slow_within(self) -> float:
        """Clearance where it would come to rest, braking from the state it commands, below which
        it slows (meters): 2 cm, as MoveIt Servo's scene threshold.
        """
    @property
    def halt_within(self) -> float:
        """Clearance where it would come to rest at which it brakes to rest instead (meters):
        2 mm.
        """
    @property
    def damping(self) -> float:
        """The least damping of the least-squares solve: 0.05. Along a direction the arm moves the
        hand in weakly, with singular value `s`, the solve gives the hand
        `s² / (s² + damping²)` of the motion asked, so more damping reads steps near a singular
        pose as `ServoStatus.Stalled` sooner, with the hand still creeping on. The hand's
        weakest direction is damped by more where the joints could not follow what this much
        asks along it. With none at all the status changes back and forth at a singular pose.
        """
    @override
    def __repr__(self) -> str: ...
    def replace(
        self,
        *,
        hand: SupportsIndex = ...,
        dt: SupportsFloat = ...,
        gain: SupportsFloat = ...,
        linear: SupportsFloat = ...,
        angular: SupportsFloat = ...,
        slow_within: SupportsFloat = ...,
        halt_within: SupportsFloat = ...,
        damping: SupportsFloat = ...,
    ) -> ServoOptions:
        """A copy with the fields given changed."""

@disjoint_base
class ServoStatus:
    """What a servo step did."""
    @override
    def __str__(self) -> str: ...
    @override
    def __repr__(self) -> str: ...
    @final
    class Normal(ServoStatus):
        """Moving toward the target at the speed the gain and caps allow."""

        __match_args__ = ()
        def __new__(cls) -> Self: ...
        def __getitem__(self, key: SupportsIndex, /) -> Never: ...
        def __len__(self) -> int: ...

    @final
    class Slowing(ServoStatus):
        """Slowed because braking would bring it near an obstacle: `clearance` where it would rest
        (meters).
        """

        __match_args__ = ("clearance",)
        def __new__(cls, clearance: SupportsFloat) -> Self: ...
        @property
        def clearance(self) -> float: ...

    @final
    class Halted(ServoStatus):
        """Braking to rest short of an obstacle: `clearance`, the least along the way (meters). At
        zero or below, no stop within the limits ends short of contact.
        """

        __match_args__ = ("clearance",)
        def __new__(cls, clearance: SupportsFloat) -> Self: ...
        @property
        def clearance(self) -> float: ...

    @final
    class Arrived(ServoStatus):
        """At the target (within a millimeter and a hundredth of a radian) and nearly at rest."""

        __match_args__ = ()
        def __new__(cls) -> Self: ...
        def __getitem__(self, key: SupportsIndex, /) -> Never: ...
        def __len__(self) -> int: ...

    @final
    class Stalled(ServoStatus):
        """Short of the target, with the joints free to move giving the hand less than a hundredth
        of the motion asked of it: a target out of reach, one a singularity keeps the hand from,
        or one only joints at the ends of their ranges could bring it to. It is about this step's
        command, not about being at rest: a robot still coasting down is stalled where it can no
        longer approach the target.
        """

        __match_args__ = ()
        def __new__(cls) -> Self: ...
        def __getitem__(self, key: SupportsIndex, /) -> Never: ...
        def __len__(self) -> int: ...

@final
class ServoStep:
    """One servo step: the state to command next, what the step did, how far the hand is from the
    target, and what it slows or halts for.
    """
    @property
    def state(self) -> JointState:
        """Position, velocity and acceleration to command for the next `dt` (`JointState`): the
        state the next step starts from.
        """
    @property
    def status(
        self,
    ) -> (
        ServoStatus.Normal
        | ServoStatus.Slowing
        | ServoStatus.Halted
        | ServoStatus.Arrived
        | ServoStatus.Stalled
    ):
        """What the step did (`ServoStatus`)."""
    @property
    def error(self) -> float:
        """The hand's distance from the target's position before the step (meters)."""
    @property
    def contacts(self) -> tuple[Contact.World | Contact.SelfCollision, ...]:
        """What it slows or halts for, nearest first, as `Device.contacts` lists it: what the robot
        comes within `slow_within` of at the configuration that comes nearest on the braking path
        that decided it, from the state it would command at full speed; at a graze, within 0.1 mm
        more, as a GPU device's clearances and its CPU threads' may differ. Pairs of the robot's
        own links only where they halted it, at contact; otherwise only the world's obstacles.
        Empty for a step that does neither.
        """
    @override
    def __repr__(self) -> str: ...

@final
class ShapeGraspOptions:
    """How `grasps` proposes grasps of a box, ball, cylinder or capsule for a parallel gripper,
    which gives the widths: a grasp closes across at most its capacity, and the open fingers
    stand its loaded gap apart.
    """
    def __new__(
        cls,
        *,
        depth: SupportsFloat = ...,
        turns: SupportsIndex = ...,
        tip: SupportsFloat | None = ...,
        floor: SupportsFloat | None = ...,
        overlap: SupportsFloat = ...,
        along: SupportsFloat = ...,
        tilt: SupportsFloat = ...,
    ) -> Self: ...
    @property
    def depth(self) -> float:
        """How far in from the object's surface the IK frame holds it (meters): 2 cm. Above a
        `floor`, a grasp from above may hold it less deep, its frame even outside the object.
        """
    @property
    def turns(self) -> int:
        """Grasps spread around a round object's axis: 8."""
    @property
    def tip(self) -> float | None:
        """How far the fingers reach past the IK frame along its z axis (meters): `None`, the
        gripper's (`Gripper.tip`, as `Robot.tip` measures it).
        """
    @property
    def floor(self) -> float | None:
        """A height the hand's frame and its open fingers stay above, in the frame the object is
        placed in (meters): the top of the table it stands on, and room to spare. A grasp from
        above that would take them lower holds the object less deep, and one that leaves less
        than `overlap` of the fingers in it is left out, as are grasps from the side whose lower
        finger would be under the floor, and grasps from below: tilted up so far that the hand
        behind the frame, as far back as its spheres reach, would drop past the room the frame
        and the open fingertips keep over the floor. `None` for no floor.
        """
    @property
    def overlap(self) -> float:
        """The least the fingers reach into the object, from their tips, in a grasp from above
        over a `floor` (meters): 1 cm. An object whose top is less than this over the floor has
        no grasp from above.
        """
    @property
    def along(self) -> float:
        """How far toward the ends a grasp holds the object, along the side the fingers close on
        rather than across, as a fraction of half that side, in [0, 1): 0, the middle. Above
        0, each grasp comes once toward each end; a hand that will pass the object to another
        (`handover`) holds it toward one end, as 0.75.
        """
    @property
    def tilt(self) -> float:
        """How far each grasp is turned about its closing line, the hand's y axis through its
        frame, from square to the side it faces (radians), in [0, pi/2): 0, square. Above 0,
        each grasp comes once turned each way instead, its frame and closing line where the
        square grasp has them, as deep as it would hold with no floor: first by `tilt`, which
        turns the hand's z axis toward the square grasp's x axis, then by `-tilt`. A side grasp
        of an upright mug comes pitched down and pitched up, for an arm that reaches a low
        object only pitched. Over a `floor`, a turned grasp is kept by the square grasps'
        rules but never drawn back to a shallower depth, and `overlap` is not asked of it.
        """
    @override
    def __repr__(self) -> str: ...
    def replace(
        self,
        *,
        depth: SupportsFloat = ...,
        turns: SupportsIndex = ...,
        tip: SupportsFloat | None = ...,
        floor: SupportsFloat | None = ...,
        overlap: SupportsFloat = ...,
        along: SupportsFloat = ...,
        tilt: SupportsFloat = ...,
    ) -> ShapeGraspOptions:
        """A copy with the fields given changed."""

@final
class ShortcutOptions:
    """How the path found is shortened and smoothed."""
    def __new__(
        cls,
        *,
        resolution: SupportsFloat = ...,
        passes: SupportsIndex = ...,
        min_change: SupportsFloat = ...,
        straighten: bool = ...,
        clearance: SupportsFloat = ...,
        clearance_ramp: SupportsFloat = ...,
    ) -> Self: ...
    @property
    def resolution(self) -> float:
        """Spacing of collision checks along new edges (joint-space distance), at least 1e-4."""
    @property
    def passes(self) -> int:
        """Passes of shortcutting and smoothing at most; they stop early once a pass changes
        nothing.
        """
    @property
    def min_change(self) -> float:
        """Smoothing moves a waypoint, and straightening a joint shortens the path, only by at
        least this much (joint-space distance); infinity turns both off.
        """
    @property
    def straighten(self) -> bool:
        """Straighten each joint in turn after the first pass's shortcuts: about 1% shorter paths
        on the Panda benchmark, and 13-18% on pick-and-place carries.
        """
    @property
    def clearance(self) -> float:
        """Clearance new edges keep from the world (meters), so the path does not pull taut
        against obstacles. It shrinks to zero within `clearance_ramp` (joint-space distance) of
        the path's ends, which may touch the world.
        """
    @property
    def clearance_ramp(self) -> float:
        """Joint-space distance from the path's ends over which the clearance ramps up."""
    @override
    def __repr__(self) -> str: ...
    def replace(
        self,
        *,
        resolution: SupportsFloat = ...,
        passes: SupportsIndex = ...,
        min_change: SupportsFloat = ...,
        straighten: bool = ...,
        clearance: SupportsFloat = ...,
        clearance_ramp: SupportsFloat = ...,
    ) -> ShortcutOptions:
        """A copy with the fields given changed."""

@final
class SphereBudget:
    """The budget a robot's spheres were fitted within (`Qualification.budget`)."""
    @property
    def spheres(self) -> int:
        """Spheres for the whole robot, at most."""
    @property
    def derived(self) -> bool:
        """Whether it was derived from the robot, where `SphereOptions.budget` is `None`, rather than
        given.
        """
    @override
    def __repr__(self) -> str: ...

@final
class SphereOptions:
    """How spheres are fitted to a robot's links."""
    def __new__(
        cls,
        *,
        budget: SupportsIndex | None = ...,
        tolerance: SupportsFloat = ...,
        max_overhang: SupportsFloat | None = ...,
        voxel_size: SupportsFloat = ...,
        self_collision_samples: SupportsIndex = ...,
        rng_seed: SupportsIndex = ...,
    ) -> Self: ...
    @property
    def budget(self) -> int | None:
        """For a robot's links, spheres for the whole robot, at most. `None`, the default, derives
        it from the robot: six spheres for each link a joint moves that has collision geometry,
        and at least 64 for each hand (`RobotOptions.ee_links`; 64 for a robot of none), so a
        robot with one hand and at most ten such links gets 64, an arm with a hand of several
        links six for each (90 for the UR5e with the 2F-85), and two arms at least 128
        (`Qualification.budget` reports what it got). More spheres fit tighter and take longer
        to check. The links `RobotOptions.sphere_tolerances` names take what their tolerances
        need first, and the rest share what is left; a budget too small for them is a
        `LoadError` with the budget that fits the robot as asked. For an object a robot holds
        (`AttachedObject.spheres`, `Held.spheres`) it caps nothing: the object takes as many
        spheres as its tolerance does, and the budget only chooses whether its boxes, spheres,
        capsules and thin cylinders are covered directly (no more spheres than this) or by
        tiles of their surfaces or a fit. `None` there is 64.
        """
    @property
    def tolerance(self) -> float:
        """How far spheres may reach beyond the geometry (meters) before the fit spends more of
        the budget: every link's but those `RobotOptions.sphere_tolerances` names. When the
        budget cannot reach it, the fit uses the smallest overhang it can, the same for every
        link it applies to, with the spheres the named links leave.
        An object a robot holds always reaches it, however many spheres that takes, and is
        held whole by its spheres unless `max_overhang` holds them back.
        """
    @property
    def max_overhang(self) -> float | None:
        """The farthest any sphere may reach beyond the geometry (meters), whatever the budget;
        0 keeps every sphere inside. It leaves surface outside the spheres where the budget
        cannot cover it within that (a held box, cylinder or capsule is covered whole), and
        needs closed geometry. `None`: no limit.
        """
    @property
    def voxel_size(self) -> float:
        """Largest spacing of the interior grid that proposes sphere centers (meters). Small links
        use a finer grid.
        """
    @property
    def self_collision_samples(self) -> int:
        """Random configurations used to find link pairs that never collide."""
    @property
    def rng_seed(self) -> int:
        """Seed of the fit's random choices and those configurations."""
    @override
    def __eq__(self, value: builtins.object, /) -> bool: ...
    __hash__: ClassVar[None]  # type: ignore[assignment]  # pyright: ignore[reportIncompatibleMethodOverride]
    @override
    def __ne__(self, value: builtins.object, /) -> bool: ...
    @override
    def __repr__(self) -> str: ...
    def replace(
        self,
        *,
        budget: SupportsIndex | None = ...,
        tolerance: SupportsFloat = ...,
        max_overhang: SupportsFloat | None = ...,
        voxel_size: SupportsFloat = ...,
        self_collision_samples: SupportsIndex = ...,
        rng_seed: SupportsIndex = ...,
    ) -> SphereOptions:
        """A copy with the fields given changed."""

@final
class StartMotion:
    """How the robot is already moving where a plan starts: joint velocity and acceleration."""
    def __new__(cls, velocity: ArrayLike, acceleration: ArrayLike) -> Self: ...
    @property
    def velocity(self) -> NDArray[np.float32]:
        """Per joint, rad/s (m/s for prismatic joints)."""
    @property
    def acceleration(self) -> NDArray[np.float32]:
        """Per joint, rad/s² (m/s²)."""
    @override
    def __eq__(self, value: builtins.object, /) -> bool: ...
    __hash__: ClassVar[None]  # type: ignore[assignment]  # pyright: ignore[reportIncompatibleMethodOverride]
    @override
    def __ne__(self, value: builtins.object, /) -> bool: ...
    @override
    def __repr__(self) -> str: ...
    def replace(self, *, velocity: ArrayLike = ..., acceleration: ArrayLike = ...) -> StartMotion:
        """A copy with the fields given changed."""

@final
class Surface:
    """Points on the surfaces seen and the normals out of them, in one frame: what `grasps_on`
    finds grasps on, and `rests_on` and `falls_into` set objects down on.
    """
    def __new__(
        cls,
        points: ArrayLike,
        normals: ArrayLike,
        *,
        object: ArrayLike = ...,
        seen_from: ArrayLike = ...,
    ) -> Self: ...
    @property
    def points(self) -> NDArray[np.float32]:
        """Points on surfaces `(n, 3)`, in meters."""
    @property
    def normals(self) -> NDArray[np.float32]:
        """Per point, the unit normal out of its surface, toward where it was seen from, or zero
        where how the surface faces is not known, `(n, 3)`. Only the object's are read.
        """
    @property
    def object(self) -> NDArray[np.bool_]:
        """Per point, whether it lies on the object to grasp (`bool`): grasps close on the
        object's points alone, and nothing else may lie between the fingers. Empty: every
        point does.
        """
    @property
    def seen_from(self) -> NDArray[np.float32]:
        """Per point, where it was seen from (the camera's position), `(n, 3)`: the ray from there
        to the point crossed empty space, which `SurfaceGraspOptions.shell` reads. Not finite
        where it is not known; empty: not known for any point.
        """
    @staticmethod
    def from_depth(
        device: Device,
        image: DepthImage,
        object: ArrayLike,
        robot: RobotMask | None,
        radius: SupportsFloat,
    ) -> Surface:
        """What one depth image sees: a point for each reading off the robot (`robot`, the
        image's `RobotMask`, or `None`), seen from the camera, and for each that shows the
        object (`object`, flags `(height, width)`; empty: every pixel does), the normal of the
        plane through the readings within `radius` of it (meters; about a fingertip's patch,
        5 mm), toward the camera. The image's rows are read on the device's threads.
        """
    @staticmethod
    def from_points(points: ArrayLike, seen_from: ArrayLike, radius: SupportsFloat) -> Surface:
        """The surface `points` `(n, 3)` lie on, all of them the object's, as seen from
        `seen_from`: each with the normal of the plane through the points within `radius` of
        it, toward `seen_from`. A cloud fused from several views and given one place reads as
        one camera's view: grasp it with `shell=None`.
        """
    @staticmethod
    def from_shapes(shapes: Iterable[Obstacle], spacing: SupportsFloat) -> Surface:
        """Points over the surfaces of known `shapes` (`Obstacle`s), each with the unit normal
        out of its shape, every point of a surface within half of `spacing` of one: for
        `rests_on` and `falls_into`, `RestOptions().touching`, the cells they read the support
        in, so every cell over a top holds one. Too many points in all is an `InputError`. A
        point inside another of the shapes is left out, and a distance grid's surface is where
        its distance is zero. Every point is the object's; where it was seen from is not known.
        """
    def join(self, other: Surface) -> Surface:
        """A copy with `other`'s points after this surface's: two views of one scene as one
        surface (Rust's `Surface::join`, which adds them in place). Where one of the two says
        which of its points are the object's and the other does not, every point of the other
        is; where one says where its points were seen from and the other does not, the other's
        are not known (infinite).
        """
    def moved(self, by: Pose) -> Surface:
        """This surface moved rigidly by `by`: every point, normal and place it was seen from, as
        a thing seen where it stood is where a hand has carried it.
        """
    @override
    def __eq__(self, value: builtins.object, /) -> bool: ...
    __hash__: ClassVar[None]  # type: ignore[assignment]  # pyright: ignore[reportIncompatibleMethodOverride]
    @override
    def __ne__(self, value: builtins.object, /) -> bool: ...
    @override
    def __repr__(self) -> str: ...
    def replace(
        self,
        *,
        points: ArrayLike = ...,
        normals: ArrayLike = ...,
        object: ArrayLike = ...,
        seen_from: ArrayLike = ...,
    ) -> Surface:
        """A copy with the fields given changed."""

@final
class SurfaceGraspOptions:
    """How `grasps_on` proposes grasps of what cameras see for a parallel gripper whose IK frame
    lies between its fingertips, its z axis out of the hand and its y axis along the closing
    direction. The gripper gives the widths, the pads' friction and the hand's spheres.
    """
    def __new__(
        cls,
        *,
        turns: SupportsIndex = ...,
        floor: SupportsFloat | None = ...,
        overlap: SupportsFloat = ...,
        contact: SupportsFloat = ...,
        approach: SupportsFloat = ...,
        shell: SupportsFloat | None = ...,
        narrow: bool = ...,
        near: ArrayLike | None = ...,
        close_on: ArrayLike | None = ...,
        clearance: SupportsFloat = ...,
        first_touch: bool = ...,
    ) -> Self: ...
    @property
    def turns(self) -> int:
        """The directions each pair of patches is grasped from around the line between them: 8."""
    @property
    def floor(self) -> float | None:
        """A height the hand's frame and its open fingers stay above, in the surface's frame
        (meters): the top of the table the object stands on, and room to spare. `None` for
        no floor.
        """
    @property
    def overlap(self) -> float:
        """The least of the fingers that stays on the patches they close on where the hand is
        drawn back to stay clear (meters): 1 cm.
        """
    @property
    def contact(self) -> float:
        """The radius of the patch a fingertip presses on (meters): 5 mm."""
    @property
    def approach(self) -> float:
        """How far the hand comes in straight along its z axis to a grasp, a way that must be
        clear of what was seen (meters): 10 cm, a pick's `approach`.
        """
    @property
    def shell(self) -> float | None:
        """The thickest wall seen from one side only that a grasp may close across (meters):
        `math.inf`, a wall as thick as the gripper grasps; 1.5 cm suits a bowl's rim seen from
        above. `None` closes only on patches seen from both sides.
        """
    @property
    def narrow(self) -> bool:
        """Whether the fingers may come in less open than the gripper's opening, for a gripper
        whose jaws slide (`Gripper.sliding`): `False`. Each grasp then says its
        `Grasp.opening`.
        """
    @property
    def near(self) -> NDArray[np.float32] | None:
        """A point to grip near, in the surface's frame: `None`. With one, within each tier the
        pairs whose middles lie nearest it come first. It orders the grasps and finds no
        others.
        """
    @property
    def close_on(self) -> NDArray[np.float32] | None:
        """A point to enclose between the pads: `None`. With one, after the ordinary grasps come
        approaches about nearby contact pairs whose fingers close on it, then shallower
        insertions of grasps that enclose it.
        """
    @property
    def clearance(self) -> float:
        """How far the hand's spheres stay from what they do not close on, on their way in and
        at the grasp (meters): 0. 2.5 mm suits a world of distance grids a few millimeters
        fine.
        """
    @property
    def first_touch(self) -> bool:
        """Whether, within each turn, grasps whose fingers close onto their patches before they
        meet any other part of what was seen of the object come first: `True`.
        """
    @override
    def __repr__(self) -> str: ...
    def order_for_turn(
        self, gripper: Gripper, grasps: Iterable[Grasp], screw: Screw | None = None
    ) -> tuple[Grasp, ...]:
        """`grasps` ordered by the moment their fingertips can exert about this turn's axis,
        greatest first, with `gripper`'s friction and these options' `contact`
        (`Grasp.moment`), equal moments in the order given: Rust's `order_for_turn`, which
        orders them in place. `screw` is the measured screw in the grasps' frame, or `None` to
        turn each hand about its own z axis.
        """
    def replace(
        self,
        *,
        turns: SupportsIndex = ...,
        floor: SupportsFloat | None = ...,
        overlap: SupportsFloat = ...,
        contact: SupportsFloat = ...,
        approach: SupportsFloat = ...,
        shell: SupportsFloat | None = ...,
        narrow: bool = ...,
        near: ArrayLike | None = ...,
        close_on: ArrayLike | None = ...,
        clearance: SupportsFloat = ...,
        first_touch: bool = ...,
    ) -> SurfaceGraspOptions:
        """A copy with the fields given changed."""

@final
class TaskFailure:
    """Why none of a task's candidates got through: each one's step and reason, in the task's order.
    `str()` of it is a sentence saying where they stopped.
    """
    @property
    def candidates(self) -> tuple[CandidateStop, ...]:
        """Per candidate: where it stopped."""
    @property
    def step(self) -> TaskStep:
        """The furthest step a candidate got to."""
    def at(self, step: TaskStep) -> int:
        """How many candidates stopped at `step`."""
    @override
    def __str__(self) -> str: ...
    @override
    def __repr__(self) -> str: ...

@final
class TaskOptions:
    """How `pick`, `place`, `handover` and `turn` solve, follow, plan and time their steps."""
    def __new__(
        cls,
        *,
        held_spheres: SphereOptions = ...,
        ik: IkOptions = ...,
        plan: PlanOptions = ...,
        tool_path: ToolPathOptions = ...,
        tool_speed: SupportsFloat = ...,
        tool_speed_near: SupportsFloat | None = ...,
        min_fraction: SupportsFloat = ...,
    ) -> Self: ...
    @property
    def held_spheres(self) -> SphereOptions:
        """Sphere fit for objects carried by a pick or a moving turn: holding all of it, within its
        tolerance, however many spheres that takes.
        """
    @property
    def ik(self) -> IkOptions:
        """IK at each grasp or release."""
    @property
    def plan(self) -> PlanOptions:
        """The planned paths from the start; start_limit_tolerance also corrects the task's initial
        configuration, even when its transit is disabled.
        """
    @property
    def tool_path(self) -> ToolPathOptions:
        """The straight moves."""
    @property
    def tool_speed(self) -> float:
        """The hand's speed cap on the straight moves (m/s): 10 cm/s. `math.inf` leaves it
        uncapped, the moves as fast as the joints' limits allow.
        """
    @property
    def tool_speed_near(self) -> float | None:
        """Where the cap holds (m): within this distance of the hand's position at the grasp or
        release, which the move in ends at and the move away starts from, the rest of each
        move as fast as the joints' limits allow (`HandSpeed.near`). `None`: along all of both.
        """
    @property
    def min_fraction(self) -> float:
        """How much of each straight move a candidate must make, in (0, 1]: 1, all of it. Less
        lets an obstacle shorten the move in or away rather than stop the candidate; a move
        stopped short for any other reason still stops it.
        """
    @override
    def __repr__(self) -> str: ...
    def check(self) -> None:
        """Validates the options of the task and all its solver stages."""
    def replace(
        self,
        *,
        held_spheres: SphereOptions = ...,
        ik: IkOptions = ...,
        plan: PlanOptions = ...,
        tool_path: ToolPathOptions = ...,
        tool_speed: SupportsFloat = ...,
        tool_speed_near: SupportsFloat | None = ...,
        min_fraction: SupportsFloat = ...,
    ) -> TaskOptions:
        """A copy with the fields given changed."""

@final
class TaskPlan:
    """A task's motions by one candidate: run the transit and the approach, close (pick) or open
    (place) the gripper, then run the departure; after a turn, close the gripper, run the turn and
    open it before the departure.
    """
    @property
    def candidate(self) -> int:
        """The candidate: its index among the task's grasps or releases."""
    @property
    def cost(self) -> float:
        """Its hold's or release's cost (`Hold.cost`, `Release.cost`); 0 for a handover's."""
    @property
    def transit(self) -> Trajectory | None:
        """The planned path from the start to where the move in begins; `None` for a task that
        leaves its transit out.
        """
    @property
    def motions(self) -> tuple[Trajectory, ...]:
        """Its motions in the order they run: the transit if it has one, the move in, the turn if it
        has one, the move away.
        """
    @property
    def begin(self) -> NDArray[np.float32]:
        """Where the move in begins, its first control point: where the transit ends, or a way
        planned apart must.
        """
    @property
    def approach(self) -> Trajectory:
        """The straight move in. The gripper closes (pick) or opens (place) at its end; in a
        handover the taker's closes, then the giver's opens.
        """
    @property
    def turn(self) -> Trajectory | None:
        """After a turn, the hand turning the object, the fingers closed on it, from where the move in
        ends to where the move away starts; `None` for the rest.
        """
    @property
    def pull(self) -> Trajectory | None:
        """A pull's straight draw from the grasp with the fingers closed."""
    @property
    def depart(self) -> Trajectory:
        """The straight move away: holding the object after a pick; the giver's after a handover."""
    @property
    def held(self) -> Held | None:
        """After a pick, what the hand holds; after a handover, what the taker holds; after a place
        onto what another hand holds (`Place.onto`), that hold carrying the object.
        """
    @property
    def placed(self) -> Obstacle | None:
        """After a place, the object where it was set down, to add to the world; after a turn, the
        object where the turn leaves it, to put in the world in its place, or where it stood where
        it stays (`Turn.stays`).
        """
    @property
    def carried(self) -> tuple[Obstacle, ...]:
        """After a place of an object of several shapes (`Held.parts`) or one that carries others
        (`Held.carries`), each of its parts and then each of those where it then stands, in the
        world's frame and in their order; empty for every other plan.
        """
    @property
    def falling(self) -> tuple[Obstacle, ...]:
        """For a place with a fall, the released object's collision enclosures during departure: the
        object's and then each of its parts' (`Held.parts`). Empty for every other plan.
        """
    @property
    def opening(self) -> int | None:
        """After a place that says how far its hand may open (`Place.open`), which of those the
        hand lets go at and moves away with, by index.
        """
    @property
    def meeting(self) -> Pose | None:
        """After a handover, the object's pose where it changed hands, in the robot's frame."""
    @property
    def duration(self) -> float:
        """Seconds its motions take, one after another."""
    @property
    def end(self) -> NDArray[np.float32]:
        """Where the departure comes to rest, its last control point: the start of the next task."""
    @override
    def __repr__(self) -> str: ...

@final
class TaskStep:
    """A task's steps, in the order they are checked."""
    @override
    def __str__(self) -> str: ...
    @property
    def name(self) -> str:
        """The step's name, as `TaskStep.Reach` is `"Reach"`."""
    Start: ClassVar[TaskStep]
    Reach: ClassVar[TaskStep]
    Turn: ClassVar[TaskStep]
    Pull: ClassVar[TaskStep]
    Approach: ClassVar[TaskStep]
    Depart: ClassVar[TaskStep]
    Transit: ClassVar[TaskStep]
    Timing: ClassVar[TaskStep]
    @override
    def __eq__(self, value: builtins.object, /) -> bool: ...
    def __ge__(self, value: Self, /) -> bool: ...
    def __gt__(self, value: Self, /) -> bool: ...
    @override
    def __hash__(self) -> int: ...
    def __int__(self) -> int: ...
    def __le__(self, value: Self, /) -> bool: ...
    def __lt__(self, value: Self, /) -> bool: ...
    @override
    def __ne__(self, value: builtins.object, /) -> bool: ...
    @override
    def __repr__(self) -> str: ...

class ThreadsError(Error):
    """The CPU device could not start its threads."""

@final
class Tick:
    """The state to command at a tick, and what the follower did."""
    @property
    def state(self) -> JointState:
        """Position, velocity and acceleration to command (`JointState`)."""
    @property
    def status(
        self,
    ) -> (
        FollowStatus.Following
        | FollowStatus.Replanned
        | FollowStatus.Stopping
        | FollowStatus.Collides
        | FollowStatus.Arrived
        | FollowStatus.Blocked
        | FollowStatus.Reanchored
    ):
        """What happened at this tick (`FollowStatus`)."""
    @override
    def __repr__(self) -> str: ...

@final
class ToolPath:
    """A path for one or more hands to follow synchronously from a start configuration."""
    def __new__(
        cls,
        world: SupportsIndex,
        start: ArrayLike,
        waypoints: Iterable[Pose],
        *,
        hand: SupportsIndex = ...,
        also: Iterable[HandPath] = ...,
        hold: Iterable[SupportsIndex] = ...,
        holding: Iterable[Held] = ...,
        tool_offset: Pose | None = ...,
        tolerance: PoseTolerance | None = ...,
    ) -> Self: ...
    @property
    def world(self) -> int:
        """Index of its world in the uploaded batch."""
    @property
    def start(self) -> NDArray[np.float32]:
        """Where the robot starts; each hand's path starts at its tracked frame's pose there."""
    @property
    def hand(self) -> int:
        """The primary hand that follows `waypoints`."""
    @property
    def waypoints(self) -> tuple[Pose, ...]:
        """Poses the primary hand (or its `tool_offset` frame) passes through after its start."""
    @property
    def also(self) -> tuple[HandPath, ...]:
        """Additional hands that follow independent synchronized paths at the same time as
        `hand`, waypoint by waypoint, in a single collision-checked trajectory.
        """
    @property
    def hold(self) -> tuple[int, ...]:
        """Joints that stay where `start` has them along the whole path."""
    @property
    def holding(self) -> tuple[Held, ...]:
        """Objects the hands hold (`Held`s), as a pick leaves them: each checked as part of the
        robot, as attaching it (`Held.attachment`) would check it, an object in each hand an
        entry each. Empty: nothing.
        """
    @property
    def tool_offset(self) -> Pose | None:
        """Optional frame fixed in `hand`'s IK frame that `waypoints` target (in `hand`'s frame)."""
    @property
    def tolerance(self) -> PoseTolerance | None:
        """Optional per-axis pose tolerances for `hand`."""
    @override
    def __repr__(self) -> str: ...
    def replace(
        self,
        *,
        world: SupportsIndex = ...,
        start: ArrayLike = ...,
        hand: SupportsIndex = ...,
        waypoints: Iterable[Pose] = ...,
        also: Iterable[HandPath] = ...,
        hold: Iterable[SupportsIndex] = ...,
        holding: Iterable[Held] = ...,
        tool_offset: Pose | None = ...,
        tolerance: PoseTolerance | None = ...,
    ) -> ToolPath:
        """A copy with the fields given changed."""

@final
class ToolPathOptions:
    """How `follow` tracks a path."""
    def __new__(
        cls,
        *,
        start_limit_tolerance: SupportsFloat = ...,
        step: SupportsFloat = ...,
        rotation_step: SupportsFloat = ...,
        precision: SupportsFloat = ...,
        rotation_precision: SupportsFloat = ...,
        resolution: SupportsFloat = ...,
        iterations: SupportsIndex = ...,
    ) -> Self: ...
    @property
    def start_limit_tolerance(self) -> float:
        """Largest start-position violation to clamp, in radians (meters for prismatic joints).
        Default 0 is strict. Larger violations are errors; continuous joints stay unchanged.
        The path begins at the corrected configuration. It forgives joint limits, not
        contacts: see `ToolPathStop.Collision`.
        """
    @property
    def step(self) -> float:
        """Largest step of the hand between configurations (meters): 5 mm, at least 10 µm."""
    @property
    def rotation_step(self) -> float:
        """Largest turn of the hand between configurations (radians): 0.05, at least 1e-5."""
    @property
    def precision(self) -> float:
        """Default position accuracy along the path, in meters (0.001). This also scales IK
        convergence. Set per-axis contact allowances on the tracked hand with `PoseTolerance`.
        """
    @property
    def rotation_precision(self) -> float:
        """Default orientation accuracy along the path, in radians (0.01). This also scales IK
        convergence. Give a hand intentional roll or yaw freedom with `PoseTolerance`.
        """
    @property
    def resolution(self) -> float:
        """Joint-space spacing of collision checks, as `RrtOptions.resolution`."""
    @property
    def iterations(self) -> int:
        """Damped-least-squares iterations per step at most: 30. Each configuration is held to a
        tenth of the precisions.
        """
    @override
    def __repr__(self) -> str: ...
    def check(self) -> None:
        """Raises the `InputError` the call raises for these options, naming the first one it
        cannot run with: for a host to refuse options when they are set.
        """
    def replace(
        self,
        *,
        start_limit_tolerance: SupportsFloat = ...,
        step: SupportsFloat = ...,
        rotation_step: SupportsFloat = ...,
        precision: SupportsFloat = ...,
        rotation_precision: SupportsFloat = ...,
        resolution: SupportsFloat = ...,
        iterations: SupportsIndex = ...,
    ) -> ToolPathOptions:
        """A copy with the fields given changed."""

@disjoint_base
class ToolPathStop:
    """Why a tool path's motion stops short, and the pose it stops before (`at`)."""
    @override
    def __str__(self) -> str: ...
    @override
    def __repr__(self) -> str: ...
    @final
    class Unreachable(ToolPathStop):
        """No configuration near the last one reaches this pose: it lies beyond the arm's reach or
        its joint limits, at a singularity the arm cannot step through, or where the joints a path
        holds (`ToolPath.hold`) leave too few to keep the hand on it.
        """

        __match_args__ = ("at", "waypoint", "hands")
        def __new__(
            cls,
            at: Pose,
            waypoint: SupportsIndex | None = None,
            hands: tuple[HandResidual, ...] = ...,
        ) -> Self: ...
        @property
        def at(self) -> Pose: ...
        @property
        def waypoint(self) -> int | None: ...
        @property
        def hands(self) -> tuple[HandResidual, ...]: ...

    @final
    class Collision(ToolPathStop):
        """The hand's next step collides, or the start does, with `contacts`, nearest first. At the
        start (`fraction` 0), a link against what a hand holds (`RobotPart.Held`) may be of a
        hand that has let go of it and backs off, or of one that works on it: name that hand's
        links (`Robot.hand_links`) in the hold's `Held.touch_links`, and they may touch it.
        """

        __match_args__ = ("at", "contacts")
        def __new__(cls, at: Pose, contacts: tuple[Contact, ...] = ...) -> Self: ...
        @property
        def at(self) -> Pose: ...
        @property
        def contacts(self) -> tuple[Contact.World | Contact.SelfCollision, ...]: ...

    @final
    class Jump(ToolPathStop):
        """Configurations reach the poses on either side of this one, but the joints would jump
        between them, as a wrist spins half a turn at a singularity.
        """

        __match_args__ = ("at",)
        def __new__(cls, at: Pose) -> Self: ...
        @property
        def at(self) -> Pose: ...

@final
class TorqueOptions:
    """How `Robot.load` keeps joint torques within their limits (`RobotOptions.torque`)."""
    def __new__(cls, *, gravity: ArrayLike = ...) -> Self: ...
    @property
    def gravity(self) -> NDArray[np.float32]:
        """Gravity's acceleration in the robot's frame, m/s²: `(0, 0, -9.81)` for a robot
        standing upright.
        """
    @override
    def __eq__(self, value: builtins.object, /) -> bool: ...
    __hash__: ClassVar[None]  # type: ignore[assignment]  # pyright: ignore[reportIncompatibleMethodOverride]
    @override
    def __ne__(self, value: builtins.object, /) -> bool: ...
    @override
    def __repr__(self) -> str: ...
    def replace(self, *, gravity: ArrayLike = ...) -> TorqueOptions:
        """A copy with the fields given changed."""

@final
class Touch:
    """Parts of the robot that may touch an obstacle (`Obstacle.touch`), or keep a per-pair
    clearance bound against it. With `clearance=None` (default), contact between them is
    ignored altogether; with a finite `clearance` (meters), negative or zero values allow
    guarded surface sliding while still blocking deeper penetration, and positive values
    require extra standoff.
    """
    def __new__(
        cls, links: Iterable[RobotPart | str], clearance: SupportsFloat | None = None
    ) -> Self: ...
    @property
    def links(self) -> tuple[RobotPart.Link | RobotPart.Held, ...]:
        """Parts of the robot (`RobotPart`): its links, such as a hand's (`Robot.hand_links`),
        by name, or what a hand holds.
        """
    @property
    def clearance(self) -> float | None:
        """Minimum allowed signed distance (meters), or `None` to ignore contact altogether."""
    @staticmethod
    def held(hand: SupportsIndex, clearance: SupportsFloat | None = None) -> Touch:
        """Lets what hand `hand` holds touch the obstacle, as an object rests on what it is set
        down on: the object of a problem's `holding`; with `clearance`, as `Touch` guards a
        link.
        """
    @override
    def __eq__(self, value: builtins.object, /) -> bool: ...
    __hash__: ClassVar[None]  # type: ignore[assignment]  # pyright: ignore[reportIncompatibleMethodOverride]
    @override
    def __ne__(self, value: builtins.object, /) -> bool: ...
    @override
    def __repr__(self) -> str: ...
    def replace(
        self, *, links: Iterable[RobotPart | str] = ..., clearance: SupportsFloat | None = ...
    ) -> Touch:
        """A copy with the fields given changed."""

@final
class Trajectory:
    """A rest-to-rest joint trajectory: a path whose first three and last three control points are
    equal, and the time map that runs along it. A trajectory from a moving start
    (`Trajectory.moving`) starts with the motion its first control points encode; a controlled stop
    (`Trajectory.stop`) starts partway along its path and comes to rest before its end.
    `Trajectory.check` verifies one before it runs.
    """
    def __new__(
        cls, robot: Robot, control_points: ArrayLike, speed_scale: SupportsFloat = 1.0
    ) -> Self: ...
    @staticmethod
    def with_hand_speed(
        robot: Robot, control_points: ArrayLike, speeds: HandSpeed | Iterable[HandSpeed]
    ) -> Trajectory:
        """Times a planned path as fast as `Trajectory(...)` does while each of `speeds` (one
        `HandSpeed` or several) keeps its hand under its caps too: along the whole path, as a
        tool moved along one may need, or only near a point (`HandSpeed.near`), as a motion
        joined into the move to a grasp needs to arrive slowly. `check` checks the joints' limits
        only.
        """
    @staticmethod
    def moving(robot: Robot, control_points: ArrayLike, motion: StartMotion) -> Trajectory:
        """Times a path planned from a moving start (`PlanProblem.start_motion`) so that it starts
        with exactly that velocity and acceleration. Raises `UnsafeError` if no timing of the path
        from that motion keeps the limits, as when it cannot brake in time.
        """
    @property
    def dof(self) -> int:
        """Joints per configuration."""
    @property
    def control_points(self) -> NDArray[np.float32]:
        """The path, `(points, dof)`: a uniform cubic B-spline over `s` from 0 to `points - 3` spans."""
    @property
    def knot_interval(self) -> float:
        """Seconds per span of the time map."""
    @property
    def time_points(self) -> NDArray[np.float32]:
        """The time map's control points: a uniform cubic B-spline in `s`, from 0 at the start to the
        path's span count at the end (or from and to where a stop starts and ends).
        """
    @property
    def duration(self) -> float:
        """Seconds from its start to where it comes to rest."""
    @property
    def start(self) -> NDArray[np.float32]:
        """The configuration it starts at: its first control point, or where a stop begins along its
        path.
        """
    @property
    def end(self) -> NDArray[np.float32]:
        """The configuration it comes to rest at: its last control point, or where a stop ends,
        short of its path's end. The start of the motion that follows.
        """
    def at(self, t: SupportsFloat) -> JointState:
        """The state at time `t` (clamped to the trajectory)."""
    def stop(self, robot: Robot, t: SupportsFloat) -> Trajectory:
        """This trajectory from time `t` on, braking to rest along its path: a controlled stop, for
        when the motion must not go on. It starts in exactly the state at `t`; verify it with
        `check_from`. Raises `UnsafeError` if no such stop ends before the path does.
        """
    def sample(self, hz: SupportsFloat) -> JointTrajectory:
        """The trajectory sampled `hz` times per second, from its start to its exact end."""
    def check(self, robot: Robot) -> None:
        """Verifies the trajectory is safe to run on `robot`: finite, at rest at both ends, within
        every position limit, and within every velocity, acceleration and jerk limit, and where
        the robot keeps torque limits, every torque limit. Raises `UnsafeError` if not.
        """
    def torque_load(self, robot: Robot) -> NDArray[np.float32]:
        """Each joint's largest torque along the trajectory as a share of its limit on that side:
        1 at the limit, 0 for a joint without one. For a robot loaded with `RobotOptions.torque`.
        """
    def check_from(self, robot: Robot, start: JointState) -> None:
        """`check` for a trajectory that starts in motion (`Trajectory.moving`): it must start at
        `start` instead of at rest.
        """
    @override
    def __repr__(self) -> str: ...

@final
class Turn:
    """A hand turning one obstacle of its world about a line, as a knob, a cap, a lever or a
    valve's wheel turns.
    """
    def __new__(
        cls,
        world: SupportsIndex,
        start: ArrayLike,
        object: SupportsIndex,
        grasps: Iterable[Hold | Pose],
        angle: SupportsFloat,
        *,
        transit_world: SupportsIndex | None = ...,
        transit: bool = ...,
        hand: SupportsIndex = ...,
        approach: SupportsFloat = ...,
        screw: Screw | None = ...,
        support: Iterable[SupportsIndex] = ...,
        stays: bool = ...,
        constraints: Iterable[HandConstraint] = ...,
        enough: SupportsIndex | None = ...,
        holding: Iterable[Held] = ...,
    ) -> Self: ...
    @property
    def world(self) -> int:
        """The world's index in the batch: the one the hand grips, turns and lets go in, and the
        transit's unless `transit_world` names another.
        """
    @property
    def transit_world(self) -> int | None:
        """The world the start is checked and the transit planned in, where it is another: as
        many obstacles as `world` has, in its order, shaped or touched otherwise.
        """
    @property
    def start(self) -> NDArray[np.float32]:
        """Where the robot starts, at rest."""
    @property
    def transit(self) -> bool:
        """Whether the path from the start to where the move in begins is planned: `True`.
        Without it the plans hold the moves in and away and the turn alone (`TaskPlan.begin`
        is where a way to them ends).
        """
    @property
    def hand(self) -> int:
        """The hand that turns it."""
    @property
    def object(self) -> int:
        """The contact obstacle by index. A distance grid can be gripped where it stays."""
    @property
    def grasps(self) -> tuple[Hold, ...]:
        """Ways of holding the object (`Hold`s, or poses held with the fingers as loaded), each
        in the object's frame, as `Pick.grasps`; any one will do.
        """
    @property
    def approach(self) -> float:
        """How far back along its own z axis the hand begins to move in to a grasp, and moves
        away to once it lets go (meters).
        """
    @property
    def screw(self) -> Screw | None:
        """The line the object turns about and how far it moves along it as it turns, in the
        world's frame (`Screw`). `None` is the hand's own z axis through its IK frame at the
        grasp, without a pitch: a turn in place.
        """
    @property
    def angle(self) -> float:
        """How far it turns (radians), right-handed about the screw's direction, or about the
        hand's z axis where there is no screw: not 0.
        """
    @property
    def support(self) -> tuple[int, ...]:
        """Obstacles the object may touch as it turns, by index: what it turns in or on, as a
        lever's mount, a cap's bottle or the panel a knob sits in, as `Pick.support`. Not read
        where the object `stays`.
        """
    @property
    def stays(self) -> bool:
        """Whether the obstacle stays where it is while the hand turns: `False`, the whole
        obstacle turns, held by the hand and checked where it sweeps against everything else
        but `support`. `True` where the world holds the part that turns and what it turns in
        as one obstacle: then the obstacle stays where it is, the fingers alone may touch it,
        and nothing checks the part's sweep.
        """
    @property
    def constraints(self) -> tuple[HandConstraint, ...]:
        """Where the hands must stay along the transit, as a pick's."""
    @property
    def enough(self) -> int | None:
        """How many plans will do, as `Pick.enough`: `None`, every grasp is tried."""
    @property
    def holding(self) -> tuple[Held, ...]:
        """What other hands hold through the task (`Held`s, as a problem's `holding`), each
        checked as part of the robot: empty, nothing. Tasks of a call that hold alike run as a
        batch of their own.
        """
    @override
    def __repr__(self) -> str: ...
    def replace(
        self,
        *,
        world: SupportsIndex = ...,
        transit_world: SupportsIndex | None = ...,
        start: ArrayLike = ...,
        transit: bool = ...,
        hand: SupportsIndex = ...,
        object: SupportsIndex = ...,
        grasps: Iterable[Hold | Pose] = ...,
        approach: SupportsFloat = ...,
        screw: Screw | None = ...,
        angle: SupportsFloat = ...,
        support: Iterable[SupportsIndex] = ...,
        stays: bool = ...,
        constraints: Iterable[HandConstraint] = ...,
        enough: SupportsIndex | None = ...,
        holding: Iterable[Held] = ...,
    ) -> Turn:
        """A copy with the fields given changed."""

class UnsafeError(Error):
    """A trajectory breaks a joint range or a motion limit."""

@final
class Weighing:
    """How much one image counts in a map (`OccupancyMap.with_weighing`)."""

    Evidence: ClassVar[Weighing]
    Latest: ClassVar[Weighing]
    @override
    def __eq__(self, value: builtins.object, /) -> bool: ...
    @override
    def __hash__(self) -> int: ...
    def __int__(self) -> int: ...
    @override
    def __ne__(self, value: builtins.object, /) -> bool: ...
    @override
    def __repr__(self) -> str: ...

@final
class World:
    """One scene to plan in, built in place: `add` gives each obstacle an id, which no other
    obstacle's removal changes, and `world[id]` is that obstacle. Problems name their world by its
    index in the list uploaded with `Device.upload`. A world read back from an upload (`worlds[0]`)
    is a copy of what was uploaded, which a change would not reach: it raises `InputError` on any,
    and `copy.copy` of it gives one to change and upload again.
    """
    def __new__(cls, obstacles: Iterable[Obstacle] | None = None) -> Self: ...
    def add(self, obstacle: Obstacle) -> int:
        """Adds `obstacle` and gives its id:
        `table = world.add(bp.Obstacle.cuboid(..., name="table"))`.
        """
    def remove(self, id: SupportsIndex) -> Obstacle:
        """Takes obstacle `id` out, as a hand picking it up does, and returns it: every other
        obstacle keeps its id. Raises `InputError` for an id the world does not have.
        """
    def __getitem__(self, key: SupportsIndex, /) -> Obstacle: ...
    def __setitem__(self, key: SupportsIndex, value: Obstacle, /) -> None: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[int]: ...
    def items(self) -> list[tuple[int, Obstacle]]:
        """Each obstacle with its id, `(id, obstacle)`, in the order of their ids."""
    def named(self, name: str) -> list[int]:
        """The ids of the obstacles named `name`, in order: empty where none is."""
    def add_body(self, body: Body, pose: Pose) -> list[int]:
        """Adds `body`'s shapes where its frame is at `pose`, named for the body, and gives their
        ids: a simulator's body where it is now.
        """
    def add_always_touching(self, robot: Robot) -> None:
        """Lets the links that touch an obstacle in every configuration touch it, as a link turning
        just above the base touches its table: one `Touch` added to each such obstacle.
        """
    @staticmethod
    def load(path: StrPath, options: SdfOptions | None = None) -> World:
        """What an MJCF scene (`.xml`, `.mjcf`) fixes in place: the geoms of the world body and of
        bodies without joints, but for named mocap bodies, which move (`World.bodies` reads
        them), in the scene's frame. With `World.bodies`, every colliding shape of the file
        but the robot's, each once. A robot in the same
        file is left out, so a scene that includes its robot loads as what the robot plans
        around. Planes become slabs below their surface, ellipsoids their bounding boxes, and
        meshes distance grids of their convex hulls, as MuJoCo collides them, laid out by
        `options` (`SdfOptions()` if not given). Each obstacle is named (`Obstacle.name`) for the
        body it belongs to, or a geom of the world body by its own name, so a table is
        `world.named("table")`. Nothing touches any. Raises `LoadError`
        naming the file where it cannot be read or understood, OpenUSD files among them:
        these builds leave out the library's `usd` feature.
        """
    @staticmethod
    def bodies(path: StrPath, options: SdfOptions | None = None) -> tuple[Body, ...]:
        """What an MJCF scene (`.xml`, `.mjcf`) moves as one piece, by name, each body with its
        collision shapes in its own frame, for a caller that knows where each is now, as a
        simulator does: `world.add_body(body, pose)` adds its shapes, with MuJoCo's pose
        `Pose(data.xpos[i], data.xquat[i], scalar_first=True)`. `World.load` reads what the
        file fixes in place; together they hold every colliding shape but the robot's, each
        once. A body is a named body directly in the world body whose subtree has no joint but
        a free joint of its own, or none on a mocap body. Its shapes are the colliding geoms of
        its whole subtree, as `World.load` reads them, meshes as distance grids laid out by
        `options` (`SdfOptions()` if not given), each named for the body. Bodies with any other
        joint (a door, a robot) are not bodies, and jointless bodies that are not mocap bodies
        are `World.load`'s, as is an unnamed mocap body; an unnamed free body fails the load, as
        it fails `World.load`. A body without colliding geoms has no shapes. In file order.
        Raises `LoadError` naming the file where it cannot be read or understood, for a free
        body MuJoCo aligns with its inertial frame (`alignfree`, `<freejoint align>`), naming
        it, and for OpenUSD files: these builds leave out the library's `usd` feature.
        """
    @staticmethod
    def sync_from_mujoco(
        model: builtins.object,
        data: builtins.object,
        *,
        robot: Robot | None = None,
        exclude: Iterable[str] | None = None,
        sdf_options: SdfOptions | None = None,
    ) -> tuple[World, dict[int, int]]:
        """A `World` read from a live MuJoCo `(model, data)` pair, and the id it gave each geom:
        `world, geoms = World.sync_from_mujoco(...)`, `geoms` a dict from MuJoCo geom id to
        obstacle id. Reads every colliding geom (`contype != 0 or conaffinity != 0`) at its
        current `data.geom_xpos` and `data.geom_xmat`, covering static fixtures, concave
        multi-geom assemblies, cylinders, capsules, meshes (as cached convex-hull distance
        grids), free bodies, mocap bodies and articulated fixtures (flaps, doors, drawers). Each
        obstacle is named for its body, or a geom of the world body by its own name.

        Pass `robot` to omit the robot's bodies automatically, `exclude` for body or geom
        names to omit (such as a currently held object), and `sdf_options` for mesh grids.
        """
    def __copy__(self) -> World: ...
    @override
    def __repr__(self) -> str: ...

@disjoint_base
class WorldPart:
    """What a part of the robot comes near: an obstacle of the world by its index, or in a task's
    stop, the object it sets down or hands over (`part` none, or one of its `Held.parts`), what
    rides on it (`Held.carries`), or what rides on the hold a place sets it onto.
    """
    @override
    def __str__(self) -> str: ...
    @override
    def __repr__(self) -> str: ...
    @final
    class Obstacle(WorldPart):
        """Obstacle `index` of the world."""

        __match_args__ = ("index",)
        def __new__(cls, index: SupportsIndex) -> Self: ...
        @property
        def index(self) -> int: ...

    @final
    class Object(WorldPart):
        """The object a task sets down or hands over: its `Held.object` (`part` none) or one of its
        `Held.parts`.
        """

        __match_args__ = ("part",)
        def __new__(cls, part: SupportsIndex | None) -> Self: ...
        @property
        def part(self) -> int | None: ...

    @final
    class Rider(WorldPart):
        """What rides on that object: its `Held.carries[index]`."""

        __match_args__ = ("index",)
        def __new__(cls, index: SupportsIndex) -> Self: ...
        @property
        def index(self) -> int: ...

    @final
    class OntoRider(WorldPart):
        """What rides on the hold a place sets its object onto: that hold's `Held.carries[index]`."""

        __match_args__ = ("index",)
        def __new__(cls, index: SupportsIndex) -> Self: ...
        @property
        def index(self) -> int: ...

    @override
    def __eq__(self, value: builtins.object, /) -> bool: ...
    @override
    def __hash__(self) -> int: ...
    @override
    def __ne__(self, value: builtins.object, /) -> bool: ...

@final
class Worlds:
    """Worlds prepared for one `Device` by `Device.upload`. On a GPU their obstacles and distance
    grids stay in device memory, so every call that takes them reuses one upload. They read as the
    list of worlds uploaded.
    """
    def __len__(self) -> int: ...
    def __getitem__(self, key: SupportsIndex, /) -> World: ...
    @override
    def __repr__(self) -> str: ...

class WriteError(Error):
    """Writing a file (a dataset or a collision model) failed."""

__version__: str

from . import datagen as datagen

def falls_into(
    device: Device,
    problems: Iterable[RestProblem],
    surfaces: Iterable[Surface],
    options: RestOptions | None = None,
) -> tuple[tuple[Fall, ...], ...]:
    """For each of `problems`, in their order, a tuple of `Fall`: poses to let go of its object at
    from which it falls into a hollow of its surface's support and is held in, over a basket, a
    bin, an open drawer. The object is not followed as it falls; what is found is that it cannot
    leave. Problems and options are read as `rests_on` reads them. `RestOptions()` if not given.
    """

def follow(
    device: Device,
    worlds: Worlds,
    paths: Iterable[ToolPath],
    options: ToolPathOptions | None = None,
) -> list[Followed]:
    """Follows each path from its start as far as it goes, its steps checked for collision in its
    world: a list of one `Followed` per path, in order. Paths run in parallel on the device's
    threads. Paths that hold an object run as a batch for each object and grasp; `device` must not
    hold one in that hand already.
    """

def grasps(
    object: Obstacle, gripper: Gripper, options: ShapeGraspOptions | None = None
) -> tuple[Pose, ...]:
    """Grasps of a box, ball, cylinder or capsule in its frame, for `Pick.grasps`, by `gripper`: the
    hand facing each side and closing across what the gripper grasps. With a `floor`, the object's
    pose places it: pass a world's obstacle as it stands. Raises `InputError` saying why where no
    grasp fits.
    """

def grasps_on(
    device: Device,
    gripper: Gripper,
    surfaces: Iterable[Surface],
    options: SurfaceGraspOptions | None = None,
) -> tuple[tuple[Grasp, ...], ...]:
    """Grasps on each of `surfaces` for `gripper`, one of the hands of `device`'s robot: per surface,
    a tuple of `Grasp` in an order whose first few are worth trying first. Each pair of patches the
    hand can close on, no farther apart than the gripper's capacity, is grasped from `turns`
    directions around its closing line, wherever the hand and its straight way in are clear of
    every point and over the `floor`. Build the gripper from the robot the device runs. The
    surfaces run on the device's threads. `SurfaceGraspOptions()` if not given.
    """

def handover(
    device: Device,
    worlds: Worlds,
    handovers: Iterable[Handover],
    options: TaskOptions | None = None,
) -> list[tuple[TaskPlan, ...] | TaskFailure]:
    """Passes each task's held object to the hand that takes it, trying each meeting with each of the
    taker's grasps: candidate `meeting * len(grasps) + grasp`. The object stands where it changes
    hands, the giver's hand and the taker's fingers free to touch it; each hand's straight move
    holds the other's joints still. Run the transit and the approach, close the taker's gripper,
    open the giver's, then run the departure. `device` is the robot's without the object.
    """

def handover_grasps(held: Held) -> tuple[Pose, ...]:
    """Grasps for the hand that takes `held`'s object, for `Handover.grasps`, at the object's other
    end: the giver's grasp turned half about the axis nearest its approach other than the one
    toward the end it holds (from the same side), and about the axis across both (from the other
    side).
    """

def handover_poses(
    robot: Robot,
    start: ArrayLike,
    held: Held,
    to: SupportsIndex,
    options: MeetingOptions | None = None,
) -> tuple[Pose, ...]:
    """Poses of `held`'s object where hand `to` may take it, for `Handover.meetings`: where both arms
    reach, in front of and halfway between their shoulders as `start` has them, the object at its
    tilt in the giver's hand, its held end facing the giver; then, at each place again, turned for
    each of `MeetingOptions.tilts`.
    """

def ik_failures(
    device: Device,
    worlds: Worlds,
    problems: Iterable[IkProblem],
    result: IkResult,
    options: IkOptions | None = None,
) -> tuple[IkFailure.Unreachable | IkFailure.Collides | IkFailure.ReachedWithoutPush | None, ...]:
    """Why each of `problems`, solved with `options` into `result`, has no solution: `None` where it
    has one. Problems no seed reached are solved once more without the push away from obstacles.
    A retry that reaches only in collision supplies the contacts. If it finds a free solution,
    `ReachedWithoutPush` gives its configuration and the original hand errors. That solve costs
    what theirs did, so it runs only when asked for, here. A problem past a hand's reach bound
    takes no steps in `solve_ik` and is solved here without the bound or the push, whatever
    `collision_step`, to measure how near each hand comes.
    """

def join(
    device: Device,
    worlds: Worlds,
    sequences: Iterable[Sequence],
    options: JoinOptions | None = None,
) -> list[Joined]:
    """Joins each sequence's motions into one path that passes each join without stopping, within the
    blend radius of it, where that is sooner and collision-free in the sequence's world: a list of
    one `Joined` per sequence, in order. Sequences run on the device's threads; those that hold an
    object run as a batch for each object and grasp, on a device holding it, and `device` must not
    hold one in that hand already. `JoinOptions()` if not given.
    """

from . import lerobot as lerobot

from . import npy as npy

def pick(
    device: Device, worlds: Worlds, picks: Iterable[Pick], options: TaskOptions | None = None
) -> list[tuple[TaskPlan, ...] | TaskFailure]:
    """Picks up each task's object, trying each of its grasps. IK solves at the grasp, where the
    fingers may touch the object, and the move in runs backward from there. The move away holds the
    object, which may touch what it rests on. Run the transit and the approach, close the gripper,
    then run the departure holding the object (`Held.attachment`).
    """

def place(
    device: Device, worlds: Worlds, places: Iterable[Place], options: TaskOptions | None = None
) -> list[tuple[TaskPlan, ...] | TaskFailure]:
    """Sets down each task's held object, trying each of its releases. IK solves where the hand lets
    go, holding the object, which may touch what it is set on there and on the move in, run backward
    from there. Run transit and approach holding the object, open the gripper, then follow the
    departure. The releasing fingers may touch the object. When a fall is specified, check the
    follower against the returned `falling` obstacle through departure. Verify the expected landing
    in `placed` after release. Each task attaches its `held` to the robot on `device`.
    """

def place_poses(object: Obstacle, pose: Pose, turns: SupportsIndex) -> tuple[Pose, ...]:
    """Poses that set `object` down at `pose` alike, for `Place.releases`: `pose` turned about the
    object's own z axis by its symmetries. A box gives 2, or 4 where its x and y sides match; a
    ball, cylinder or capsule `turns` (at least 1); a distance grid `pose` alone.
    """

def plan(
    device: Device,
    worlds: Worlds,
    problems: Iterable[PlanProblem],
    options: PlanOptions | None = None,
) -> PlanResult:
    """Plans a collision-free path for each problem, all in one batch: a search, shortcuts and
    smoothing, then a B-spline fitted along it and checked; with `PlanOptions.seeds`, trajectory
    optimization too. `result[i]` is problem `i`'s shortest path (a `Planned`), or why it has
    none.
    """

def pull(
    device: Device, worlds: Worlds, pulls: Iterable[Pull], options: TaskOptions | None = None
) -> list[tuple[TaskPlan, ...] | TaskFailure]:
    """Plans each grip, straight draw and release in a fixed world. The draw keeps its orientation,
    and a stop along it reports its signed distance in meters.
    """

def rest_failures(
    device: Device,
    problems: Iterable[RestProblem],
    surfaces: Iterable[Surface],
    rests: Iterable[Iterable[Rest]],
    options: RestOptions | None = None,
) -> tuple[
    RestFailure.Unsupported | RestFailure.Unheld | RestFailure.Tips | RestFailure.Blocked | None,
    ...,
]:
    """Why each of `problems` has no rest, given `rests`, what `rests_on` found for them with
    `options`: per problem a `RestFailure`, or `None` where it has one. The search runs again as
    `rests_on` ran it, so pass the options the rests were found with. It costs one to two more
    searches of the problems with no rest.
    """

def rests_on(
    device: Device,
    problems: Iterable[RestProblem],
    surfaces: Iterable[Surface],
    options: RestOptions | None = None,
) -> tuple[tuple[Rest, ...], ...]:
    """Rests of each of `problems` (`RestProblem`s) on `surfaces` (`Surface`s), in their order: per
    problem, a tuple of `Rest`, poses of its object where it rests on its surface's `object`
    points (the support; empty flags: every point is), clear of every other point by
    `RestOptions.clearance` and under none. They come at every turn, the first few spread over the
    support, or nearest the problem's `near` first. The problems run on the device's threads.
    `RestOptions()` if not given.
    """

from . import sdf as sdf

def servo(
    device: Device,
    worlds: Worlds,
    world: SupportsIndex,
    state: JointState,
    target: Pose,
    options: ServoOptions | None = None,
) -> ServoStep:
    """One control step from `state` toward the hand at `target`, in world `world` of `worlds`: the
    joint state that best follows the hand velocity the pose's error asks for, within the joints'
    velocity, acceleration and jerk limits. It is slowed where braking from that state would bring
    the robot near an obstacle and braked to rest where it would bring it within
    `ServoOptions.halt_within`, and each joint brakes in time to rest within its range. A step that
    slows or halts lists what for (`ServoStep.contacts`); one whose free joints give the hand under
    a hundredth of the motion asked is `ServoStatus.Stalled`. A caller
    holds the `JointState` between steps: each step starts from the one the last returned
    (`ServoStep.state`), its velocity and acceleration with it, and the first from where the robot
    is, at rest.
    """

def solve_ik(
    device: Device, worlds: Worlds, problems: Iterable[IkProblem], options: IkOptions | None = None
) -> IkResult:
    """Collision-free IK from many seeds per problem, all in one batch. A problem with a target past
    a hand's reach bound (an outer bound on the poses the hand can reach, allowing IK's
    tolerances) takes no steps: its seeds come back where they start, as with `iterations=0`, their
    errors and clearances measured there, and none succeeds; `ik_failures` solves it without the
    bound to say how near each hand comes. The other problems solve as they would without it.
    """

def time(
    device: Device,
    paths: Iterable[ArrayLike],
    speed_scale: SupportsFloat = 1.0,
    hand_speeds: Iterable[HandSpeed | Iterable[HandSpeed]] | None = None,
    holding: Iterable[Held | None] | None = None,
) -> tuple[Trajectory | Error, ...]:
    """Times each of `paths` (control points, `(points, dof)` each) as `Trajectory` times one, on
    the device's threads: the paths a call planned, timed in one call. With `hand_speeds`, one
    list of `HandSpeed` per path, each path keeps its hands under its list's caps as
    `Trajectory.with_hand_speed` does, and with `holding`, one `Held` or `None` per path, each is
    timed carrying what it holds where the robot keeps torque limits, before `speed_scale` slows
    it. A tuple holding each path's trajectory, or the error it would raise alone, in the paths'
    order.
    """

def turn(
    device: Device, worlds: Worlds, turns: Iterable[Turn], options: TaskOptions | None = None
) -> list[tuple[TaskPlan, ...] | TaskFailure]:
    """Turns each task's object by its angle about its screw, trying each of its grasps: IK at the
    grasp, where the fingers may touch the object, then the turn followed from every configuration
    IK finds there, nearest the start first, within the tool path's precision of its true arc; a
    grasp gets through where some configuration makes the whole turn and the moves in and away.
    The hand holds the object through the turn, which checks what it sweeps against everything
    else but its `support`, unless it `stays`. Run the transit and the approach, close the
    gripper, run the turn, open the gripper, then run the departure, and put `placed` in the world
    in the object's place.
    """

__all__ = [
    "Error",
    "InputError",
    "LoadError",
    "GpuError",
    "ThreadsError",
    "UnsafeError",
    "WriteError",
    "Pose",
    "Screw",
    "Bounds",
    "Distance",
    "Obstacle",
    "Touch",
    "SdfOptions",
    "World",
    "Body",
    "JointLimits",
    "SphereOptions",
    "CollisionModel",
    "Part",
    "Frame",
    "HandSphere",
    "GripperCalibration",
    "Gripper",
    "RobotOptions",
    "Robot",
    "HandReach",
    "Qualification",
    "SphereBudget",
    "LinkQualification",
    "IgnoredPair",
    "IgnoreReason",
    "PairMeshes",
    "RobotPart",
    "WorldPart",
    "Contact",
    "Device",
    "Worlds",
    "Evaluation",
    "IkOptions",
    "IkProblem",
    "IkResult",
    "IkSolutions",
    "IkSeed",
    "HandResidual",
    "IkFailure",
    "CollisionWeights",
    "solve_ik",
    "ik_failures",
    "RrtOptions",
    "ShortcutOptions",
    "PlanOptions",
    "StartMotion",
    "PlanProblem",
    "PlanFailure",
    "PlanResult",
    "Planned",
    "plan",
    "JointState",
    "Near",
    "HandSpeed",
    "JointTrajectory",
    "Trajectory",
    "time",
    "Held",
    "Grip",
    "AttachedObject",
    "HandConstraint",
    "TorqueOptions",
    "Inertial",
    "PoseTolerance",
    "HandPath",
    "ToolPathOptions",
    "ToolPath",
    "ToolPathStop",
    "Followed",
    "follow",
    "FollowerOptions",
    "Keeps",
    "FollowStatus",
    "Tick",
    "Follower",
    "ServoOptions",
    "ServoStatus",
    "ServoStep",
    "servo",
    "ShapeGraspOptions",
    "TaskOptions",
    "Hold",
    "Release",
    "HandGrasps",
    "Pick",
    "PickBody",
    "Place",
    "MeetingOptions",
    "Handover",
    "Turn",
    "Pull",
    "TaskStep",
    "TaskPlan",
    "CandidateStop",
    "TaskFailure",
    "pick",
    "place",
    "handover",
    "turn",
    "pull",
    "handover_grasps",
    "handover_poses",
    "grasps",
    "place_poses",
    "Intrinsics",
    "DepthFilter",
    "Occlusion",
    "Weighing",
    "DepthImage",
    "RobotMask",
    "SdfGrid",
    "MapCounts",
    "OccupancyMap",
    "OnShape",
    "sdf",
    "Surface",
    "Grasp",
    "SurfaceGraspOptions",
    "grasps_on",
    "RestProblem",
    "RestOptions",
    "Rest",
    "Fall",
    "Blocking",
    "RestFailure",
    "rests_on",
    "falls_into",
    "rest_failures",
    "Sequence",
    "JoinOptions",
    "Joined",
    "join",
    "Clearance",
    "MeshModel",
    "datagen",
    "npy",
    "lerobot",
    "__version__",
]
