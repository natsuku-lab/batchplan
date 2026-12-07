//! Poses, obstacles and worlds.

use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

use batchplan::glam::{Mat3, Quat, Vec3};
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::error::{InputError, OrRaise};
use crate::field::{Deferred, Field, In, Out, tuple_field, value_class};

value_class! {
    /// A position and a rotation: a frame relative to another. Rotations are unit quaternions,
    /// scalar last, `(x, y, z, w)`, as ROS, SciPy and glam order them. For one ordered scalar
    /// first, `(w, x, y, z)`, as MuJoCo orders them, pass `scalar_first=True` and read
    /// `rotation_scalar_first`.
    Pose(batchplan::Pose) {
        /// `(x, y, z)`, in meters.
        position: Vec3,
        /// `(x, y, z, w)`.
        rotation: Quat,
    }
    methods {
        /// A pose at `position`, turned by `rotation`: `(x, y, z, w)`, or `(w, x, y, z)` with
        /// `scalar_first=True`. Left out, the origin and no rotation.
        #[new]
        #[pyo3(signature = (position = None, rotation = None, *, scalar_first = false))]
        fn new(
            position: Option<Deferred<'_, '_, In<Vec3>>>,
            rotation: Option<crate::field::ArrayLike<'_, '_>>,
            scalar_first: bool,
        ) -> PyResult<Self> {
            let position = position.map(Deferred::read).transpose()?;
            let position = position.map(|v| v.0).unwrap_or(Vec3::ZERO);
            // One given scalar first is read, and named where it is refused, in that order.
            let given = match (rotation, scalar_first) {
                (Some(r), true) => {
                    let q = crate::field::floats_of(&r.0, 4, "a quaternion (w, x, y, z)")?;
                    Some(Quat::from_xyzw(q[1], q[2], q[3], q[0]))
                }
                (Some(r), false) => Some(Quat::from_py(&r.0)?),
                (None, _) => None,
            };
            Ok(Self(batchplan::Pose::new(position, given.unwrap_or(Quat::IDENTITY))))
        }

        /// The rotation with its scalar first, `(w, x, y, z)`, as MuJoCo orders a quaternion.
        #[getter]
        fn rotation_scalar_first(&self, py: Python<'_>) -> PyResult<Out<Quat>> {
            let q = self.0.rotation;
            Quat::from_xyzw(q.w, q.x, q.y, q.z).out(py)
        }

        /// No translation, no rotation.
        #[classattr]
        #[pyo3(name = "IDENTITY")]
        fn identity() -> Self {
            Self(batchplan::Pose::IDENTITY)
        }

        /// This pose followed by `other`, in this pose's frame:
        /// `world_from_hand.mul_pose(hand_from_tool)`.
        fn mul_pose(&self, other: &Self) -> Self {
            Self(self.0.mul_pose(other.0))
        }

        /// The pose that undoes this one.
        fn inverse(&self) -> Self {
            Self(self.0.inverse())
        }

        /// Whether it is finite with a unit rotation (to 1e-3): a pose every call that takes one
        /// accepts.
        fn is_unit(&self) -> bool {
            self.0.is_unit()
        }

        fn __eq__(&self, other: &Self) -> bool {
            self.0 == other.0
        }
    }
}

value_class! {
    /// A line a thing turns about, and how far it moves along the line as it turns: a knob or a
    /// valve's wheel about its axis, a lever about its hinge, a cap about its axis as its thread
    /// carries it along.
    Screw(batchplan::Screw) {
        /// A point on the line (meters).
        point: Vec3,
        /// The line's direction, a unit vector: a positive angle turns right-handed about it.
        direction: Vec3,
        /// How far a thing carried about the line moves along `direction` for each radian it
        /// turns (meters): 0 for a turn about an axis.
        pitch: f32,
    }
    methods {
        /// The line through `point` along `direction`, moving `pitch` along it a radian.
        #[new]
        #[pyo3(signature = (point, direction, pitch = 0.0))]
        fn new(
            point: Deferred<'_, '_, In<Vec3>>,
            direction: Deferred<'_, '_, In<Vec3>>,
            pitch: f32,
        ) -> PyResult<Self> {
            let point = point.read()?;
            let direction = direction.read()?;
            Ok(Self(batchplan::Screw {
                pitch,
                ..batchplan::Screw::about(point.0, direction.0)
            }))
        }

        /// `pose` carried `angle` radians about the line, right-handed about `direction`, and
        /// `pitch * angle` along it.
        fn carry(&self, pose: &Pose, angle: f32) -> Pose {
            Pose(self.0.carry(pose.0, angle))
        }

        /// The poses a frame at `pose` passes through carried `angle` about the line, after `pose`
        /// and up to it carried all the way, as `ToolPath.waypoints` takes them: near enough
        /// together that the straight moves `follow` makes between them stray at most
        /// `precision` (meters) from its true path. Raises `InputError` for a screw that is not
        /// finite or not unit, a pose that is not, an angle that is not finite or a precision not
        /// above 0.
        fn path(
            &self,
            py: Python<'_>,
            pose: &Pose,
            angle: f32,
            precision: f32,
        ) -> PyResult<Out<Vec<batchplan::Pose>>> {
            self.0.path(pose.0, angle, precision).or_raise()?.out(py)
        }

        fn __eq__(&self, other: &Self) -> bool {
            self.0 == other.0
        }
    }
}

value_class! {
    /// The corners of a box along the frame's axes that holds an obstacle (`Obstacle.bounds`).
    Bounds(batchplan::Bounds) {
        /// Its least corner (meters).
        lower_corner: Vec3,
        /// Its greatest corner.
        upper_corner: Vec3,
    }
}

value_class! {
    /// A signed distance to a surface, and its gradient.
    Distance(batchplan::Distance) {
        /// Meters: negative inside.
        value: f32,
        /// How the distance grows with the point: the unit outward direction, except inside
        /// distance grids, where it is the interpolation's gradient.
        gradient: Vec3,
    }
}

/// Something in a world: a box, ball, cylinder or capsule, made axis-aligned at a center, or a
/// distance grid, which `World.load` makes of a scene's mesh, with what it is called (`name`) and
/// what may touch it (`touch`). `placed` sets its frame (center and rotation) to a pose; `replace`
/// changes its `pose`, `name` or `touch`.
#[pyclass(module = "batchplan", frozen)]
#[derive(Clone)]
pub(crate) struct Obstacle(pub(crate) batchplan::Obstacle);

impl Obstacle {
    /// `obstacle` called `name`, where one is given.
    fn named(obstacle: batchplan::Obstacle, name: Option<String>) -> Self {
        Self(batchplan::Obstacle { name, ..obstacle })
    }
}

#[pymethods]
impl Obstacle {
    /// A box at `center` reaching `half_extents` along each axis (meters).
    #[staticmethod]
    #[pyo3(signature = (center, half_extents, *, name = None))]
    fn cuboid(
        center: Deferred<'_, '_, In<Vec3>>,
        half_extents: Deferred<'_, '_, In<Vec3>>,
        name: Option<String>,
    ) -> PyResult<Self> {
        let center = center.read()?;
        let half_extents = half_extents.read()?;
        let (center, half_extents) = (center.0, half_extents.0);
        Ok(Self::named(
            batchplan::Obstacle::cuboid(center, half_extents),
            name,
        ))
    }

    /// A ball.
    #[staticmethod]
    #[pyo3(signature = (center, radius, *, name = None))]
    fn sphere(
        center: Deferred<'_, '_, In<Vec3>>,
        radius: f32,
        name: Option<String>,
    ) -> PyResult<Self> {
        let center = center.read()?;
        Ok(Self::named(
            batchplan::Obstacle::sphere(center.0, radius),
            name,
        ))
    }

    /// A solid cylinder along z, `half_height` above and below its center.
    #[staticmethod]
    #[pyo3(signature = (center, radius, half_height, *, name = None))]
    fn cylinder(
        center: Deferred<'_, '_, In<Vec3>>,
        radius: f32,
        half_height: f32,
        name: Option<String>,
    ) -> PyResult<Self> {
        let center = center.read()?;
        let cylinder = batchplan::Obstacle::cylinder(center.0, radius, half_height);
        Ok(Self::named(cylinder, name))
    }

    /// A capsule around the z segment from `-half_length` to `half_length` about its center.
    #[staticmethod]
    #[pyo3(signature = (center, radius, half_length, *, name = None))]
    fn capsule(
        center: Deferred<'_, '_, In<Vec3>>,
        radius: f32,
        half_length: f32,
        name: Option<String>,
    ) -> PyResult<Self> {
        let center = center.read()?;
        let capsule = batchplan::Obstacle::capsule(center.0, radius, half_length);
        Ok(Self::named(capsule, name))
    }

    /// A distance grid (`SdfGrid`) in world coordinates, its frame the world's, where grids built
    /// from points, depth images and maps belong; `placed` moves it. Obstacles of one grid share
    /// its values.
    #[staticmethod]
    #[pyo3(signature = (grid, *, name = None))]
    fn from_grid(grid: &crate::sdf::SdfGrid, name: Option<String>) -> Self {
        let shape = batchplan::Shape::Sdf {
            grid: grid.0.clone(),
        };
        Self::named(
            batchplan::Obstacle::new(shape, batchplan::Pose::IDENTITY),
            name,
        )
    }

    /// The obstacle moved so that its frame (center and rotation) is `pose`: the center it was
    /// made at is replaced. To compose `pose` on top of the obstacle's current frame (such as
    /// placing a local geom by its body's pose), use `transformed`.
    fn placed(&self, pose: &Pose) -> Self {
        Self(self.0.placed(pose.0))
    }

    /// The obstacle moved by `pose`, composing on top of its current frame
    /// (`self.placed(pose.mul_pose(self.pose))`): keeps any local offset and rotation, unlike
    /// `placed`, which replaces them.
    fn transformed(&self, pose: &Pose) -> Self {
        Self(self.0.transformed(pose.0))
    }

    /// The obstacle's frame: its center and rotation. A sphere is placed with no rotation.
    #[getter]
    fn pose(&self) -> Pose {
        Pose(self.0.pose)
    }

    /// What it is called, or `None`: several may share a name, as the parts of one body do.
    /// `World.named` finds them.
    #[getter]
    fn name(&self) -> Option<&str> {
        self.0.name.as_deref()
    }

    /// What may touch it in a world (`Touch`s), as fingers touch what they grasp.
    #[getter]
    fn touch(&self, py: Python<'_>) -> PyResult<Out<Vec<batchplan::Touch>>> {
        self.0.touch.out(py)
    }

    /// A copy with `pose`, `name` or `touch` changed:
    /// `world[k] = world[k].replace(touch=[*world[k].touch, bp.Touch.held(0)])`.
    #[pyo3(signature = (**changes))]
    fn replace(&self, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut obstacle = self.0.clone();
        crate::field::change_fields! { Obstacle(changes, value) {
            pose: In<batchplan::Pose> => obstacle = obstacle.placed(value.0),
            name: In<Option<String>> => obstacle.name = value.0,
            touch: In<Vec<batchplan::Touch>> => obstacle.touch = value.0,
        } " to change: its pose, name or touch" }
        Ok(Self(obstacle))
    }

    /// The smallest box that holds it along the axes of the frame its pose is in, not its own:
    /// for an obstacle of a world, a box along the world's axes.
    fn bounds(&self) -> Bounds {
        Bounds(self.0.bounds())
    }

    /// The signed distance from point `p` to its surface, and the distance's gradient.
    fn distance(&self, p: In<Vec3>) -> PyResult<Distance> {
        Ok(Distance(self.0.distance(p.0)))
    }

    #[expect(
        clippy::wildcard_enum_match_arm,
        reason = "`Shape` is non-exhaustive: a match on it outside its crate needs a wildcard"
    )]
    fn __repr__(&self) -> String {
        let o = &self.0;
        let shape = match &o.shape {
            // A grid's values run to millions: its frame says which it is.
            batchplan::Shape::Sdf { .. } => "Sdf { grid: .. }".to_string(),
            other => format!("{other:?}"),
        };
        format!(
            "Obstacle {{ shape: {shape}, pose: {:?}, name: {:?}, touch: {:?} }}",
            o.pose, o.name, o.touch
        )
    }
}

impl Field for batchplan::Obstacle {
    crate::field::hints!(class Obstacle);
    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(Bound::new(py, Obstacle(self.clone()))?.into_any())
    }
    fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(value.cast::<Obstacle>()?.get().0.clone())
    }
}

value_class! {
    /// Parts of the robot that may touch an obstacle (`Obstacle.touch`), or keep a per-pair
    /// clearance bound against it. With `clearance=None` (default), contact between them is
    /// ignored altogether; with a finite `clearance` (meters), negative or zero values allow
    /// guarded surface sliding while still blocking deeper penetration, and positive values
    /// require extra standoff.
    Touch(batchplan::Touch) {
        /// Parts of the robot (`RobotPart`): its links, such as a hand's (`Robot.hand_links`),
        /// by name, or what a hand holds.
        links: Vec<batchplan::RobotPart>,
        /// Minimum allowed signed distance (meters), or `None` to ignore contact altogether.
        clearance: Option<f32>,
    }
    methods {
        #[new]
        #[pyo3(signature = (links, clearance = None))]
        fn new(
            links: Deferred<'_, '_, In<Vec<batchplan::RobotPart>>>, clearance: Option<f32>,
        ) -> PyResult<Self> {
            let links = links.read()?;
            Ok(Self(batchplan::Touch {
                clearance,
                ..batchplan::Touch::new(links.0)
            }))
        }

        /// Lets what hand `hand` holds touch the obstacle, as an object rests on what it is set
        /// down on: the object of a problem's `holding`; with `clearance`, as `Touch` guards a
        /// link.
        #[staticmethod]
        #[pyo3(signature = (hand, clearance = None))]
        fn held(hand: usize, clearance: Option<f32>) -> Self {
            Self(batchplan::Touch {
                clearance,
                ..batchplan::Touch::held(batchplan::Hand(hand))
            })
        }

        fn __eq__(&self, other: &Self) -> bool {
            self.0 == other.0
        }
    }
}

value_class! {
    /// How a distance grid is laid out, as `World.load` builds one for each mesh of a scene.
    SdfOptions(batchplan::SdfOptions) {
        /// Spacing of the grid points (meters).
        voxel: f32,
        /// How far the grid reaches beyond the geometry (meters); beyond it, distances are
        /// extrapolated. Keep it at least the collision margin plus the robot's largest sphere
        /// radius.
        padding: f32,
    }
    methods {
        #[new]
        #[pyo3(signature = (**changes))]
        fn new(changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
            Ok(Self(Self::changed(Default::default(), changes)?))
        }
    }
}

/// One scene to plan in, built in place: `add` gives each obstacle an id, which no other
/// obstacle's removal changes, and `world[id]` is that obstacle. Problems name their world by its
/// index in the list uploaded with `Device.upload`. A world read back from an upload (`worlds[0]`)
/// is a copy of what was uploaded, which a change would not reach: it raises `InputError` on any,
/// and `copy.copy` of it gives one to change and upload again.
#[pyclass(module = "batchplan")]
pub(crate) struct World {
    pub(crate) world: batchplan::World,
    /// Read back from an upload, and so refusing changes.
    uploaded: bool,
}

impl World {
    /// `world`, to build on.
    pub(crate) fn built(world: batchplan::World) -> Self {
        Self {
            world,
            uploaded: false,
        }
    }

    /// `world` as read back from an upload, refusing changes.
    pub(crate) fn uploaded(world: batchplan::World) -> Self {
        Self {
            world,
            uploaded: true,
        }
    }

    /// An `InputError` where it was read back from an upload.
    fn changing(&self) -> PyResult<()> {
        if self.uploaded {
            return Err(InputError::new_err(
                "this world was read back from an upload, a copy that a change would not reach: \
                 change the world you built and upload it again, or upload `copy.copy` of this \
                 one changed",
            ));
        }
        Ok(())
    }

    /// Obstacle `id`'s id, or a `KeyError` where the world does not have it, a negative one
    /// among them.
    fn has(&self, id: isize) -> PyResult<batchplan::ObstacleId> {
        let id_of = usize::try_from(id).ok().map(batchplan::ObstacleId);
        let has = id_of.filter(|&k| self.world.get(k).is_some());
        has.ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(id))
    }
}

#[pymethods]
impl World {
    /// A world of `obstacles` (`Obstacle`s), their ids `0, 1, ..` in order.
    #[new]
    #[pyo3(signature = (obstacles = None))]
    fn new(obstacles: Option<In<Vec<batchplan::Obstacle>>>) -> PyResult<Self> {
        let obstacles = obstacles.map(|v| v.0).unwrap_or_default();
        Ok(Self::built(batchplan::World::new(obstacles)))
    }

    /// Adds `obstacle` and gives its id:
    /// `table = world.add(bp.Obstacle.cuboid(..., name="table"))`.
    fn add(&mut self, obstacle: &Obstacle) -> PyResult<usize> {
        self.changing()?;
        Ok(self.world.add(obstacle.0.clone()).0)
    }

    /// Takes obstacle `id` out, as a hand picking it up does, and returns it: every other
    /// obstacle keeps its id. Raises `InputError` for an id the world does not have.
    fn remove(&mut self, id: isize) -> PyResult<Obstacle> {
        self.changing()?;
        let Ok(k) = usize::try_from(id) else {
            return Err(InputError::new_err(format!(
                "obstacle {id} is not in the world"
            )));
        };
        let removed = self.world.remove(batchplan::ObstacleId(k));
        removed.or_raise().map(Obstacle)
    }

    /// Obstacle `id`; a `KeyError` where the world does not have it.
    fn __getitem__(&self, id: isize) -> PyResult<Obstacle> {
        Ok(Obstacle(self.world[self.has(id)?].clone()))
    }

    /// Puts `obstacle` in obstacle `id`'s place, as `world[k] = world[k].replace(touch=...)`
    /// changes what may touch it; a `KeyError` where the world does not have `id`.
    fn __setitem__(&mut self, id: isize, obstacle: &Obstacle) -> PyResult<()> {
        self.changing()?;
        let k = self.has(id)?;
        self.world[k] = obstacle.0.clone();
        Ok(())
    }

    /// How many obstacles it has.
    fn __len__(&self) -> usize {
        self.world.iter().count()
    }

    /// The obstacles' ids, in order.
    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let ids: Vec<usize> = self.world.iter().map(|(id, _)| id.0).collect();
        ids.into_pyobject(py)?.try_iter().map(Bound::into_any)
    }

    /// Each obstacle with its id, `(id, obstacle)`, in the order of their ids.
    fn items(&self) -> Vec<(usize, Obstacle)> {
        let items = self.world.iter().map(|(id, o)| (id.0, Obstacle(o.clone())));
        items.collect()
    }

    /// The ids of the obstacles named `name`, in order: empty where none is.
    fn named(&self, name: &str) -> Vec<usize> {
        self.world.named(name).into_iter().map(|id| id.0).collect()
    }

    /// Adds `body`'s shapes where its frame is at `pose`, named for the body, and gives their
    /// ids: a simulator's body where it is now.
    fn add_body(&mut self, body: &Body, pose: &Pose) -> PyResult<Vec<usize>> {
        self.changing()?;
        let ids = self.world.add_body(&body.0, pose.0).into_iter();
        Ok(ids.map(|id| id.0).collect())
    }

    /// Lets the links that touch an obstacle in every configuration touch it, as a link turning
    /// just above the base touches its table: one `Touch` added to each such obstacle.
    fn add_always_touching(&mut self, robot: &crate::robot::Robot) -> PyResult<()> {
        self.changing()?;
        self.world.add_always_touching(&robot.0);
        Ok(())
    }

    /// What an MJCF scene (`.xml`, `.mjcf`) fixes in place: the geoms of the world body and of
    /// bodies without joints, but for named mocap bodies, which move (`World.bodies` reads
    /// them), in the scene's frame. With `World.bodies`, every colliding shape of the file
    /// but the robot's, each once. A robot in the same
    /// file is left out, so a scene that includes its robot loads as what the robot plans
    /// around. Planes become slabs below their surface, ellipsoids their bounding boxes, and
    /// meshes distance grids of their convex hulls, as MuJoCo collides them, laid out by
    /// `options` (`SdfOptions()` if not given). Each obstacle is named (`Obstacle.name`) for the
    /// body it belongs to, or a geom of the world body by its own name, so a table is
    /// `world.named("table")`. Nothing touches any. Raises `LoadError`
    /// naming the file where it cannot be read or understood, OpenUSD files among them:
    /// these builds leave out the library's `usd` feature.
    #[staticmethod]
    #[pyo3(signature = (path, options = None))]
    fn load(py: Python<'_>, path: PathBuf, options: Option<&SdfOptions>) -> PyResult<Self> {
        let options = options.map(|o| o.0).unwrap_or_default();
        py.detach(|| batchplan::World::load(path, &options))
            .or_raise()
            .map(Self::built)
    }

    /// What an MJCF scene (`.xml`, `.mjcf`) moves as one piece, by name, each body with its
    /// collision shapes in its own frame, for a caller that knows where each is now, as a
    /// simulator does: `world.add_body(body, pose)` adds its shapes, with MuJoCo's pose
    /// `Pose(data.xpos[i], data.xquat[i], scalar_first=True)`. `World.load` reads what the
    /// file fixes in place; together they hold every colliding shape but the robot's, each
    /// once. A body is a named body directly in the world body whose subtree has no joint but
    /// a free joint of its own, or none on a mocap body. Its shapes are the colliding geoms of
    /// its whole subtree, as `World.load` reads them, meshes as distance grids laid out by
    /// `options` (`SdfOptions()` if not given), each named for the body. Bodies with any other
    /// joint (a door, a robot) are not bodies, and jointless bodies that are not mocap bodies
    /// are `World.load`'s, as is an unnamed mocap body; an unnamed free body fails the load, as
    /// it fails `World.load`. A body without colliding geoms has no shapes. In file order.
    /// Raises `LoadError` naming the file where it cannot be read or understood, for a free
    /// body MuJoCo aligns with its inertial frame (`alignfree`, `<freejoint align>`), naming
    /// it, and for OpenUSD files: these builds leave out the library's `usd` feature.
    #[staticmethod]
    #[pyo3(signature = (path, options = None))]
    fn bodies(
        py: Python<'_>,
        path: PathBuf,
        options: Option<&SdfOptions>,
    ) -> PyResult<Out<Vec<batchplan::Body>>> {
        let options = options.map(|o| o.0).unwrap_or_default();
        py.detach(|| batchplan::World::bodies(path, &options))
            .or_raise()?
            .out(py)
    }

    /// A `World` read from a live MuJoCo `(model, data)` pair, and the id it gave each geom:
    /// `world, geoms = World.sync_from_mujoco(...)`, `geoms` a dict from MuJoCo geom id to
    /// obstacle id. Reads every colliding geom (`contype != 0 or conaffinity != 0`) at its
    /// current `data.geom_xpos` and `data.geom_xmat`, covering static fixtures, concave
    /// multi-geom assemblies, cylinders, capsules, meshes (as cached convex-hull distance
    /// grids), free bodies, mocap bodies and articulated fixtures (flaps, doors, drawers). Each
    /// obstacle is named for its body, or a geom of the world body by its own name.
    ///
    /// Pass `robot` to omit the robot's bodies automatically, `exclude` for body or geom
    /// names to omit, and `sdf_options` for mesh grids. Excluding a body removes its descendants
    /// too. To omit one link of a chain, name just its geoms.
    #[staticmethod]
    #[pyo3(signature = (
        model,
        data,
        *,
        robot = None,
        exclude = None,
        sdf_options = None
    ))]
    fn sync_from_mujoco(
        model: &Bound<'_, PyAny>,
        data: &Bound<'_, PyAny>,
        robot: Option<&crate::robot::Robot>,
        exclude: Option<Deferred<'_, '_, In<Vec<String>>>>,
        sdf_options: Option<&SdfOptions>,
    ) -> PyResult<(Self, HashMap<usize, usize>)> {
        let (world, geoms) = sync_mujoco_world(model, data, robot, exclude, sdf_options)?;
        Ok((Self::built(world), geoms))
    }

    /// A copy with the same ids, for `copy.copy(world)`: what is changed in it leaves this one.
    /// A copy of a world read back from an upload takes changes.
    fn __copy__(&self) -> Self {
        Self::built(self.world.clone())
    }

    fn __repr__(&self) -> String {
        format!("World({} obstacles)", self.world.iter().count())
    }
}

impl Field for batchplan::World {
    crate::field::hints!(class World);

    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(Bound::new(py, World::built(self.clone()))?.into_any())
    }
    fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(value.cast::<World>()?.borrow().world.clone())
    }
}

/// A rigid body of a scene file, by name (`World.bodies`): its collision shapes in its own
/// frame, to place wherever it is now.
#[pyclass(module = "batchplan", frozen)]
pub(crate) struct Body(batchplan::Body);

#[pymethods]
impl Body {
    /// Its name in the file.
    #[getter]
    fn name(&self) -> &str {
        &self.0.name
    }

    /// Its frame where the file places it, in the file's world frame.
    #[getter]
    fn pose(&self) -> Pose {
        Pose(self.0.pose)
    }

    /// Its collision shapes, each placed in the body's frame.
    #[getter]
    fn shapes(&self, py: Python<'_>) -> PyResult<Out<Vec<batchplan::Obstacle>>> {
        self.0.shapes.out(py)
    }

    /// Its shapes with the body's frame at `pose`: obstacles for a world. `at(body.pose)` places
    /// them where the file has them.
    fn at(&self, py: Python<'_>, pose: &Pose) -> PyResult<Out<Vec<batchplan::Obstacle>>> {
        self.0.at(pose.0).out(py)
    }

    fn __repr__(&self) -> String {
        format!(
            "Body(name={:?}, pose={:?}, {} shapes)",
            self.0.name,
            self.0.pose,
            self.0.shapes.len()
        )
    }
}

impl Field for batchplan::Body {
    crate::field::hints!(class Body);
    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(Bound::new(py, Body(self.clone()))?.into_any())
    }
    fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(value.cast::<Body>()?.get().0.clone())
    }
}

tuple_field!(
    batchplan::Body,
    batchplan::Obstacle,
    batchplan::Touch,
    batchplan::World
);

/// Poses for a robot's hands: a `Pose` for a robot with one hand, or a sequence holding a `Pose`
/// or `None` per hand, which is how they go out. `IkProblem.targets` and a `PlanProblem`'s goal
/// of poses both take them so.
impl Field for Vec<Option<batchplan::Pose>> {
    crate::field::hints!(
        crate::field::union_hint!(
            batchplan::Pose::INPUT,
            pyo3::type_hint_subscript!(
                pyo3::type_hint_identifier!("collections.abc", "Iterable"),
                Option::<batchplan::Pose>::INPUT
            )
        ),
        crate::field::tuple_hint!(Option::<batchplan::Pose>::OUTPUT)
    );

    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let items: Vec<Bound<'py, PyAny>> =
            self.iter().map(|v| v.to_py(py)).collect::<PyResult<_>>()?;
        Ok(pyo3::types::PyTuple::new(py, items)?.into_any())
    }
    fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(pose) = value.cast::<Pose>() {
            return Ok(vec![Some(pose.get().0)]);
        }
        let items = crate::field::items(value)?;
        items
            .iter()
            .map(Option::<batchplan::Pose>::from_py)
            .collect()
    }
}

/// MuJoCo geom type constants (`mjtGeom`).
const MJ_GEOM_PLANE: i32 = 0;
const MJ_GEOM_SPHERE: i32 = 2;
const MJ_GEOM_CAPSULE: i32 = 3;
const MJ_GEOM_ELLIPSOID: i32 = 4;
const MJ_GEOM_CYLINDER: i32 = 5;
const MJ_GEOM_BOX: i32 = 6;
const MJ_GEOM_MESH: i32 = 7;

/// Half thickness and half extent of the slab a MuJoCo plane becomes, matching `World::load`.
const PLANE_SLAB: f32 = 0.05;
const PLANE_EXTENT: f32 = 50.0;

struct MeshKey {
    hash: u64,
    verts: Vec<[u32; 3]>,
    voxel: u32,
    padding: u32,
}

impl MeshKey {
    fn hash_slice(raw: &[f32], o: batchplan::SdfOptions) -> u64 {
        let mut h = DefaultHasher::new();
        (raw.len() / 3).hash(&mut h);
        for c in raw.as_chunks::<3>().0 {
            [c[0].to_bits(), c[1].to_bits(), c[2].to_bits()].hash(&mut h);
        }
        o.voxel.to_bits().hash(&mut h);
        o.padding.to_bits().hash(&mut h);
        h.finish()
    }

    fn matches_slice(&self, hash: u64, raw: &[f32], o: batchplan::SdfOptions) -> bool {
        self.hash == hash
            && self.voxel == o.voxel.to_bits()
            && self.padding == o.padding.to_bits()
            && self.verts.len() * 3 == raw.len()
            && self.verts.iter().zip(raw.as_chunks::<3>().0).all(|(a, b)| {
                a[0] == b[0].to_bits() && a[1] == b[1].to_bits() && a[2] == b[2].to_bits()
            })
    }

    fn from_slice(hash: u64, raw: &[f32], o: batchplan::SdfOptions) -> Self {
        let verts = raw
            .as_chunks::<3>()
            .0
            .iter()
            .map(|c| [c[0].to_bits(), c[1].to_bits(), c[2].to_bits()])
            .collect();
        Self {
            hash,
            verts,
            voxel: o.voxel.to_bits(),
            padding: o.padding.to_bits(),
        }
    }
}

type HullCache = Mutex<VecDeque<(MeshKey, Arc<batchplan::SdfGrid>)>>;

/// Bounded LRU cache of convex-hull distance grids built from MuJoCo mesh geoms. Cache hits do no
/// heap allocation and never convert excluded meshes.
fn cached_hull_grid_f32(
    raw: &[f32],
    options: batchplan::SdfOptions,
) -> PyResult<Arc<batchplan::SdfGrid>> {
    static CACHE: OnceLock<HullCache> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(VecDeque::new()));
    let hash = MeshKey::hash_slice(raw, options);
    {
        let mut guard = cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(pos) = guard
            .iter()
            .position(|(k, _)| k.matches_slice(hash, raw, options))
        {
            let entry = guard.remove(pos).expect("index is in range");
            let grid = entry.1.clone();
            guard.push_front(entry);
            return Ok(grid);
        }
    }
    let verts: Vec<Vec3> = raw
        .as_chunks::<3>()
        .0
        .iter()
        .map(|c| Vec3::new(c[0], c[1], c[2]))
        .collect();
    let grid = Arc::new(batchplan::SdfGrid::from_convex_hull(&verts, &options).or_raise()?);
    let key = MeshKey::from_slice(hash, raw, options);
    let mut guard = cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if guard.len() >= 64 {
        guard.pop_back();
    }
    guard.push_front((key, grid.clone()));
    Ok(grid)
}

/// Reads null-terminated names from MuJoCo's `model.names` byte buffer at each `adr` offset.
fn read_mj_names(names: &[u8], adrs: &[i32]) -> Vec<String> {
    adrs.iter()
        .map(|&adr| {
            let start = adr as usize;
            if adr < 0 || start >= names.len() {
                return String::new();
            }
            let rest = &names[start..];
            let end = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
            String::from_utf8_lossy(&rest[..end]).into_owned()
        })
        .collect()
}

/// Extracts a 1D `int32` NumPy attribute zero-copy when C-contiguous (MuJoCo's default).
fn attr_i32_vec(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<i32>> {
    let attr = obj.getattr(name)?;
    if let Ok(arr) = attr.extract::<PyReadonlyArray1<'_, i32>>()
        && let Ok(slice) = arr.as_slice()
    {
        return Ok(slice.to_vec());
    }
    attr.call_method0("tolist")?.extract()
}

/// Extracts a 2D `float64` NumPy attribute as a flat slice (`rows * cols`) zero-copy when
/// C-contiguous.
fn attr_f64_flat(obj: &Bound<'_, PyAny>, name: &str, cols: usize) -> PyResult<Vec<f64>> {
    let attr = obj.getattr(name)?;
    if let Ok(arr) = attr.extract::<PyReadonlyArray2<'_, f64>>()
        && let Ok(slice) = arr.as_slice()
    {
        return Ok(slice.to_vec());
    }
    let rows: Vec<Vec<f64>> = attr
        .call_method1("reshape", ((-1i64, cols as i64),))?
        .call_method0("tolist")?
        .extract()?;
    Ok(rows.into_iter().flatten().collect())
}

/// Lazy zero-copy view of `model.mesh_vert` (`float32` in MuJoCo, with `float64` fallback),
/// loaded only when a non-excluded colliding mesh geom is encountered.
enum MeshVerts<'py> {
    F32(PyReadonlyArray2<'py, f32>),
    F64(Vec<f32>),
}

impl<'py> MeshVerts<'py> {
    fn load(model: &Bound<'py, PyAny>) -> PyResult<Self> {
        let attr = model.getattr("mesh_vert")?;
        if let Ok(arr) = attr.extract::<PyReadonlyArray2<'py, f32>>()
            && arr.as_slice().is_ok()
        {
            return Ok(Self::F32(arr));
        }
        if let Ok(arr) = attr.extract::<PyReadonlyArray2<'py, f64>>()
            && let Ok(slice) = arr.as_slice()
        {
            return Ok(Self::F64(slice.iter().map(|&v| v as f32).collect()));
        }
        let rows: Vec<[f64; 3]> = attr.call_method0("tolist")?.extract()?;
        Ok(Self::F64(
            rows.into_iter()
                .flat_map(|v| [v[0] as f32, v[1] as f32, v[2] as f32])
                .collect(),
        ))
    }

    fn slice(&self, adr: usize, num: usize) -> &[f32] {
        let full = match self {
            Self::F32(arr) => arr.as_slice().expect("verified contiguous"),
            Self::F64(v) => v.as_slice(),
        };
        &full[adr * 3..(adr + num) * 3]
    }
}

fn mat3_from_row_major_f64(m: &[f64]) -> (Mat3, Quat) {
    let rot_mat = Mat3::from_cols(
        Vec3::new(m[0] as f32, m[3] as f32, m[6] as f32),
        Vec3::new(m[1] as f32, m[4] as f32, m[7] as f32),
        Vec3::new(m[2] as f32, m[5] as f32, m[8] as f32),
    );
    (rot_mat, Quat::from_mat3(&rot_mat).normalize())
}

/// The world of `model`'s colliding geoms where `data` has them, and the obstacle id each geom
/// it added got, by geom id.
fn sync_mujoco_world(
    model: &Bound<'_, PyAny>,
    data: &Bound<'_, PyAny>,
    robot: Option<&crate::robot::Robot>,
    exclude: Option<Deferred<'_, '_, In<Vec<String>>>>,
    sdf_options: Option<&SdfOptions>,
) -> PyResult<(batchplan::World, HashMap<usize, usize>)> {
    let ngeom: usize = model.getattr("ngeom")?.extract()?;
    let nbody: usize = model.getattr("nbody")?.extract()?;
    let names_bytes: Vec<u8> = model.getattr("names")?.extract()?;
    let body_names = read_mj_names(&names_bytes, &attr_i32_vec(model, "name_bodyadr")?);
    let geom_names = read_mj_names(&names_bytes, &attr_i32_vec(model, "name_geomadr")?);
    let jnt_names = read_mj_names(&names_bytes, &attr_i32_vec(model, "name_jntadr")?);
    let body_parentid = attr_i32_vec(model, "body_parentid")?;
    let jnt_bodyid = attr_i32_vec(model, "jnt_bodyid")?;

    let mut excluded_names: HashSet<String> = HashSet::new();
    if let Some(ex) = exclude {
        for name in ex.read()?.0 {
            excluded_names.insert(name);
        }
    }
    let mut excluded_bodies = vec![false; nbody];
    if let Some(r) = robot {
        let link_set: HashSet<&str> = r.0.link_names().into_iter().collect();
        let joint_set: HashSet<&str> = r.0.joint_names().iter().map(String::as_str).collect();
        for (b, name) in body_names.iter().enumerate().skip(1) {
            if link_set.contains(name.as_str()) {
                excluded_bodies[b] = true;
            }
        }
        for (j, name) in jnt_names.iter().enumerate() {
            if joint_set.contains(name.as_str()) {
                let b = jnt_bodyid[j] as usize;
                if b > 0 && b < nbody {
                    excluded_bodies[b] = true;
                }
            }
        }
    }
    for (b, name) in body_names.iter().enumerate().skip(1) {
        if excluded_names.contains(name) {
            excluded_bodies[b] = true;
        }
    }
    // Propagate body exclusions down the kinematic tree (MuJoCo orders parents before children).
    for b in 1..nbody {
        let p = body_parentid[b] as usize;
        if p > 0 && p < nbody && excluded_bodies[p] {
            excluded_bodies[b] = true;
        }
    }

    let geom_type = attr_i32_vec(model, "geom_type")?;
    let geom_contype = attr_i32_vec(model, "geom_contype")?;
    let geom_conaffinity = attr_i32_vec(model, "geom_conaffinity")?;
    let geom_bodyid = attr_i32_vec(model, "geom_bodyid")?;
    let geom_dataid = attr_i32_vec(model, "geom_dataid")?;
    let geom_size = attr_f64_flat(model, "geom_size", 3)?;
    let geom_xpos = attr_f64_flat(data, "geom_xpos", 3)?;
    let geom_xmat = attr_f64_flat(data, "geom_xmat", 9)?;

    let sdf_opts = sdf_options.map(|o| o.0).unwrap_or_default();
    let mut mesh_vert: Option<MeshVerts<'_>> = None;
    let mut mesh_vertadr: Option<Vec<i32>> = None;
    let mut mesh_vertnum: Option<Vec<i32>> = None;

    let mut world = batchplan::World::default();
    let mut geoms = HashMap::new();
    for g in 0..ngeom {
        if geom_contype[g] == 0 && geom_conaffinity[g] == 0 {
            continue;
        }
        let b = geom_bodyid[g] as usize;
        if b < nbody && excluded_bodies[b] {
            continue;
        }
        let gname = geom_names.get(g).map(String::as_str).unwrap_or("");
        if !gname.is_empty() && excluded_names.contains(gname) {
            continue;
        }
        let xp = &geom_xpos[g * 3..(g + 1) * 3];
        let pos = Vec3::new(xp[0] as f32, xp[1] as f32, xp[2] as f32);
        let (rot_mat, rot) = mat3_from_row_major_f64(&geom_xmat[g * 9..(g + 1) * 9]);
        let sz = &geom_size[g * 3..(g + 1) * 3];
        let obstacle = match geom_type[g] {
            MJ_GEOM_PLANE => batchplan::Obstacle::new(
                batchplan::Shape::Cuboid {
                    half_extents: Vec3::new(PLANE_EXTENT, PLANE_EXTENT, PLANE_SLAB),
                },
                batchplan::Pose::new(pos - rot_mat * Vec3::Z * PLANE_SLAB, rot),
            ),
            MJ_GEOM_SPHERE => batchplan::Obstacle::sphere(pos, sz[0] as f32),
            MJ_GEOM_CAPSULE => batchplan::Obstacle::new(
                batchplan::Shape::Capsule {
                    radius: sz[0] as f32,
                    half_length: sz[1] as f32,
                },
                batchplan::Pose::new(pos, rot),
            ),
            MJ_GEOM_ELLIPSOID | MJ_GEOM_BOX => batchplan::Obstacle::new(
                batchplan::Shape::Cuboid {
                    half_extents: Vec3::new(sz[0] as f32, sz[1] as f32, sz[2] as f32),
                },
                batchplan::Pose::new(pos, rot),
            ),
            MJ_GEOM_CYLINDER => batchplan::Obstacle::new(
                batchplan::Shape::Cylinder {
                    radius: sz[0] as f32,
                    half_height: sz[1] as f32,
                },
                batchplan::Pose::new(pos, rot),
            ),
            MJ_GEOM_MESH => {
                if mesh_vert.is_none() {
                    mesh_vert = Some(MeshVerts::load(model)?);
                    mesh_vertadr = Some(attr_i32_vec(model, "mesh_vertadr")?);
                    mesh_vertnum = Some(attr_i32_vec(model, "mesh_vertnum")?);
                }
                let mid = geom_dataid[g] as usize;
                let adr = mesh_vertadr.as_ref().expect("loaded")[mid] as usize;
                let num = mesh_vertnum.as_ref().expect("loaded")[mid] as usize;
                let raw = mesh_vert.as_ref().expect("loaded").slice(adr, num);
                let grid = cached_hull_grid_f32(raw, sdf_opts)?;
                batchplan::Obstacle::new(
                    batchplan::Shape::Sdf { grid },
                    batchplan::Pose::new(pos, rot),
                )
            }
            other => {
                return Err(crate::error::InputError::new_err(format!(
                    "geom {g} ('{gname}') has unsupported MuJoCo geom type {other}"
                )));
            }
        };
        let label = if b > 0 {
            let bname = body_names.get(b).map(String::as_str).unwrap_or("");
            if !bname.is_empty() { bname } else { gname }
        } else {
            gname
        };
        let obstacle = match label {
            "" => obstacle,
            label => obstacle.named(label),
        };
        geoms.insert(g, world.add(obstacle).0);
    }
    Ok((world, geoms))
}

/// Reads a MuJoCo body's live world pose and all colliding geoms of that body (and its subtree
/// when `include_subtree` is true) expressed as primitive `Obstacle`s in the body's frame. Mesh
/// geoms become tight oriented cuboids in their own geom frame (since `Held` does not hold SDF
/// grids).
pub(crate) fn mujoco_body_shapes(
    model: &Bound<'_, PyAny>,
    data: &Bound<'_, PyAny>,
    body_name: &str,
    include_subtree: bool,
    exclude: Option<Deferred<'_, '_, In<Vec<String>>>>,
) -> PyResult<(batchplan::Pose, Vec<batchplan::Obstacle>)> {
    let ngeom: usize = model.getattr("ngeom")?.extract()?;
    let nbody: usize = model.getattr("nbody")?.extract()?;
    let names_bytes: Vec<u8> = model.getattr("names")?.extract()?;
    let body_names = read_mj_names(&names_bytes, &attr_i32_vec(model, "name_bodyadr")?);
    let geom_names = read_mj_names(&names_bytes, &attr_i32_vec(model, "name_geomadr")?);
    let body_parentid = attr_i32_vec(model, "body_parentid")?;

    let root = body_names
        .iter()
        .enumerate()
        .skip(1)
        .find_map(|(b, name)| (name == body_name).then_some(b))
        .ok_or_else(|| {
            crate::error::InputError::new_err(format!("MuJoCo body '{body_name}' not found"))
        })?;

    let mut excluded_names: HashSet<String> = HashSet::new();
    if let Some(ex) = exclude {
        for name in ex.read()?.0 {
            excluded_names.insert(name);
        }
    }
    let mut wanted = vec![false; nbody];
    wanted[root] = true;
    if include_subtree {
        for b in (root + 1)..nbody {
            let p = body_parentid[b] as usize;
            if p < nbody && wanted[p] && !excluded_names.contains(&body_names[b]) {
                wanted[b] = true;
            }
        }
    }

    let body_xpos = attr_f64_flat(data, "xpos", 3)?;
    let body_xmat = attr_f64_flat(data, "xmat", 9)?;
    let bp = &body_xpos[root * 3..(root + 1) * 3];
    let (_, brot) = mat3_from_row_major_f64(&body_xmat[root * 9..(root + 1) * 9]);
    let body_pose = batchplan::Pose::new(Vec3::new(bp[0] as f32, bp[1] as f32, bp[2] as f32), brot);
    let inv_body = body_pose.inverse();

    let geom_type = attr_i32_vec(model, "geom_type")?;
    let geom_contype = attr_i32_vec(model, "geom_contype")?;
    let geom_conaffinity = attr_i32_vec(model, "geom_conaffinity")?;
    let geom_bodyid = attr_i32_vec(model, "geom_bodyid")?;
    let geom_dataid = attr_i32_vec(model, "geom_dataid")?;
    let geom_size = attr_f64_flat(model, "geom_size", 3)?;
    let geom_xpos = attr_f64_flat(data, "geom_xpos", 3)?;
    let geom_xmat = attr_f64_flat(data, "geom_xmat", 9)?;

    let mut mesh_vert: Option<MeshVerts<'_>> = None;
    let mut mesh_vertadr: Option<Vec<i32>> = None;
    let mut mesh_vertnum: Option<Vec<i32>> = None;

    let mut shapes = Vec::new();
    for g in 0..ngeom {
        if geom_contype[g] == 0 && geom_conaffinity[g] == 0 {
            continue;
        }
        let b = geom_bodyid[g] as usize;
        if b >= nbody || !wanted[b] {
            continue;
        }
        let gname = geom_names.get(g).map(String::as_str).unwrap_or("");
        if !gname.is_empty() && excluded_names.contains(gname) {
            continue;
        }
        let xp = &geom_xpos[g * 3..(g + 1) * 3];
        let (_, grot) = mat3_from_row_major_f64(&geom_xmat[g * 9..(g + 1) * 9]);
        let gpose = batchplan::Pose::new(Vec3::new(xp[0] as f32, xp[1] as f32, xp[2] as f32), grot);
        let in_body = inv_body.mul_pose(gpose);
        let sz = &geom_size[g * 3..(g + 1) * 3];
        let shape = match geom_type[g] {
            MJ_GEOM_SPHERE => batchplan::Obstacle::sphere(in_body.position, sz[0] as f32),
            MJ_GEOM_CAPSULE => batchplan::Obstacle::new(
                batchplan::Shape::Capsule {
                    radius: sz[0] as f32,
                    half_length: sz[1] as f32,
                },
                batchplan::Pose::new(in_body.position, in_body.rotation),
            ),
            MJ_GEOM_ELLIPSOID | MJ_GEOM_BOX => batchplan::Obstacle::new(
                batchplan::Shape::Cuboid {
                    half_extents: Vec3::new(sz[0] as f32, sz[1] as f32, sz[2] as f32),
                },
                batchplan::Pose::new(in_body.position, in_body.rotation),
            ),
            MJ_GEOM_CYLINDER => batchplan::Obstacle::new(
                batchplan::Shape::Cylinder {
                    radius: sz[0] as f32,
                    half_height: sz[1] as f32,
                },
                batchplan::Pose::new(in_body.position, in_body.rotation),
            ),
            MJ_GEOM_MESH => {
                if mesh_vert.is_none() {
                    mesh_vert = Some(MeshVerts::load(model)?);
                    mesh_vertadr = Some(attr_i32_vec(model, "mesh_vertadr")?);
                    mesh_vertnum = Some(attr_i32_vec(model, "mesh_vertnum")?);
                }
                let mid = geom_dataid[g] as usize;
                let adr = mesh_vertadr.as_ref().expect("loaded")[mid] as usize;
                let num = mesh_vertnum.as_ref().expect("loaded")[mid] as usize;
                let raw = mesh_vert.as_ref().expect("loaded").slice(adr, num);
                if num == 0 {
                    continue;
                }
                let (mut lo, mut hi) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
                for c in raw.as_chunks::<3>().0 {
                    let p = Vec3::new(c[0], c[1], c[2]);
                    lo = lo.min(p);
                    hi = hi.max(p);
                }
                let center = 0.5 * (lo + hi);
                let half = (0.5 * (hi - lo)).max(Vec3::splat(1e-4));
                batchplan::Obstacle::cuboid(center, half).transformed(in_body)
            }
            other => {
                return Err(crate::error::InputError::new_err(format!(
                    "body '{body_name}' geom {g} ('{gname}') has unsupported MuJoCo geom type \
                     {other} for Held"
                )));
            }
        };
        shapes.push(shape);
    }
    if shapes.is_empty() {
        return Err(crate::error::InputError::new_err(format!(
            "MuJoCo body '{body_name}' has no colliding geoms"
        )));
    }
    Ok((body_pose, shapes))
}
