//! Poses, obstacles and worlds.

use std::collections::{HashSet, VecDeque};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

use batchplan::glam::{Mat3, Quat, Vec3};
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::error::OrRaise;
use crate::field::{Field, tuple_field, value_class};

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
            position: Option<&Bound<'_, PyAny>>,
            rotation: Option<&Bound<'_, PyAny>>,
            scalar_first: bool,
        ) -> PyResult<Self> {
            let position = position.map(Vec3::from_py).transpose()?.unwrap_or(Vec3::ZERO);
            // One given scalar first is read, and named where it is refused, in that order.
            let given = match (rotation, scalar_first) {
                (Some(r), true) => {
                    let q = crate::field::floats_of(r, 4, "a quaternion (w, x, y, z)")?;
                    Some(Quat::from_xyzw(q[1], q[2], q[3], q[0]))
                }
                (Some(r), false) => Some(Quat::from_py(r)?),
                (None, _) => None,
            };
            Ok(Self(batchplan::Pose::new(position, given.unwrap_or(Quat::IDENTITY))))
        }

        /// The rotation with its scalar first, `(w, x, y, z)`, as MuJoCo orders a quaternion.
        #[getter]
        fn rotation_scalar_first<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
            let q = self.0.rotation;
            Quat::from_xyzw(q.w, q.x, q.y, q.z).to_py(py)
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
            point: &Bound<'_, PyAny>,
            direction: &Bound<'_, PyAny>,
            pitch: f32,
        ) -> PyResult<Self> {
            Ok(Self(batchplan::Screw {
                pitch,
                ..batchplan::Screw::about(Vec3::from_py(point)?, Vec3::from_py(direction)?)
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
        fn path<'py>(
            &self,
            py: Python<'py>,
            pose: &Pose,
            angle: f32,
            precision: f32,
        ) -> PyResult<Bound<'py, PyAny>> {
            self.0.path(pose.0, angle, precision).or_raise()?.to_py(py)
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
/// distance grid, which `World.load` makes of a scene's mesh. `placed` sets its frame (center and
/// rotation) to a pose.
#[pyclass(module = "batchplan", frozen)]
#[derive(Clone)]
pub(crate) struct Obstacle(pub(crate) batchplan::Obstacle);

#[pymethods]
impl Obstacle {
    /// A box at `center` reaching `half_extents` along each axis (meters).
    #[staticmethod]
    fn cuboid(center: &Bound<'_, PyAny>, half_extents: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self(batchplan::Obstacle::cuboid(
            Vec3::from_py(center)?,
            Vec3::from_py(half_extents)?,
        )))
    }

    /// A ball.
    #[staticmethod]
    fn sphere(center: &Bound<'_, PyAny>, radius: f32) -> PyResult<Self> {
        Ok(Self(batchplan::Obstacle::sphere(
            Vec3::from_py(center)?,
            radius,
        )))
    }

    /// A solid cylinder along z, `half_height` above and below its center.
    #[staticmethod]
    fn cylinder(center: &Bound<'_, PyAny>, radius: f32, half_height: f32) -> PyResult<Self> {
        Ok(Self(batchplan::Obstacle::cylinder(
            Vec3::from_py(center)?,
            radius,
            half_height,
        )))
    }

    /// A capsule around the z segment from `-half_length` to `half_length` about its center.
    #[staticmethod]
    fn capsule(center: &Bound<'_, PyAny>, radius: f32, half_length: f32) -> PyResult<Self> {
        Ok(Self(batchplan::Obstacle::capsule(
            Vec3::from_py(center)?,
            radius,
            half_length,
        )))
    }

    /// A distance grid (`SdfGrid`) in world coordinates, its frame the world's, where grids built
    /// from points, depth images and maps belong; `placed` moves it. Obstacles of one grid share
    /// its values.
    #[staticmethod]
    fn from_grid(grid: &crate::sdf::SdfGrid) -> Self {
        Self(batchplan::Obstacle::Sdf {
            grid: grid.0.clone(),
            center: Vec3::ZERO,
            rotation: Quat::IDENTITY,
        })
    }

    /// The obstacle moved so that its frame (center and rotation) is `pose`: the center it was
    /// made at is replaced. Spheres keep no rotation. To compose `pose` on top of the obstacle's
    /// current frame (such as placing a local geom by its body's pose), use `transformed`.
    fn placed(&self, pose: &Pose) -> Self {
        Self(self.0.placed(pose.0))
    }

    /// The obstacle moved by `pose`, composing on top of its current frame
    /// (`self.placed(pose.mul_pose(self.pose))`): keeps any local offset and rotation, unlike
    /// `placed`, which replaces them. Spheres keep no rotation.
    fn transformed(&self, pose: &Pose) -> Self {
        Self(self.0.transformed(pose.0))
    }

    /// The obstacle's frame: its center and rotation.
    #[getter]
    fn pose(&self) -> Pose {
        Pose(self.0.pose())
    }

    /// The smallest box that holds it along the axes of the frame its pose is in, not its own:
    /// for an obstacle of a world, a box along the world's axes.
    fn bounds(&self) -> Bounds {
        Bounds(self.0.bounds())
    }

    /// The signed distance from point `p` to its surface, and the distance's gradient.
    fn distance(&self, p: &Bound<'_, PyAny>) -> PyResult<Distance> {
        Ok(Distance(self.0.distance(Vec3::from_py(p)?)))
    }

    #[expect(
        clippy::wildcard_enum_match_arm,
        reason = "`Obstacle` is non-exhaustive: a match on it outside its crate needs a wildcard"
    )]
    fn __repr__(&self) -> String {
        match &self.0 {
            // A grid's values run to millions: its frame says which it is.
            batchplan::Obstacle::Sdf {
                center, rotation, ..
            } => format!("Sdf {{ grid: .., center: {center:?}, rotation: {rotation:?} }}"),
            other => format!("{other:?}"),
        }
    }
}

impl Field for batchplan::Obstacle {
    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(Bound::new(py, Obstacle(self.clone()))?.into_any())
    }
    fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(value.cast::<Obstacle>()?.get().0.clone())
    }
}

value_class! {
    /// Links that may touch one obstacle of a `World`, or keep a per-pair clearance bound against
    /// it. With `clearance=None` (default), contact between them is ignored altogether; with a
    /// finite `clearance` (meters), negative or zero values allow guarded surface sliding while
    /// still blocking deeper penetration, and positive values require extra standoff.
    Touch(batchplan::Touch) {
        /// The obstacle's index in `World.obstacles`.
        obstacle: batchplan::ObstacleId,
        /// Parts of the robot (`RobotPart`): its links, such as a hand's (`Robot.hand_links`),
        /// by name, or what a hand holds.
        links: Vec<batchplan::RobotPart>,
        /// Minimum allowed signed distance (meters), or `None` to ignore contact altogether.
        clearance: Option<f32>,
    }
    methods {
        #[new]
        #[pyo3(signature = (obstacle, links, clearance = None))]
        fn new(
            obstacle: usize,
            links: &Bound<'_, PyAny>,
            clearance: Option<f32>,
        ) -> PyResult<Self> {
            let links = Vec::<batchplan::RobotPart>::from_py(links)?;
            let touch = match clearance {
                None => batchplan::Touch::new(batchplan::ObstacleId(obstacle), links),
                Some(c) => batchplan::Touch::guarded(batchplan::ObstacleId(obstacle), links, c),
            };
            Ok(Self(touch))
        }

        /// Sets a per-pair minimum signed distance `clearance` (meters) between `links` and
        /// obstacle `obstacle`: negative or zero for guarded surface sliding, positive for extra
        /// standoff.
        #[staticmethod]
        fn guarded(obstacle: usize, links: &Bound<'_, PyAny>, clearance: f32) -> PyResult<Self> {
            Ok(Self(batchplan::Touch::guarded(
                batchplan::ObstacleId(obstacle),
                Vec::<batchplan::RobotPart>::from_py(links)?,
                clearance,
            )))
        }

        /// Lets what hand `hand` holds touch obstacle `obstacle`, as an object rests on what it
        /// is set down on: the object of a problem's `holding`. The device that holds nothing
        /// takes it, for one hand in an upload.
        #[staticmethod]
        fn held(obstacle: usize, hand: usize) -> Self {
            let (obstacle, hand) = (batchplan::ObstacleId(obstacle), batchplan::Hand(hand));
            Self(batchplan::Touch::held(obstacle, hand))
        }

        /// Sets a per-pair minimum signed distance `clearance` (meters) between what hand `hand`
        /// holds and obstacle `obstacle`, as `Touch.guarded` does for a robot link.
        #[staticmethod]
        fn held_guarded(obstacle: usize, hand: usize, clearance: f32) -> Self {
            let (obstacle, hand) = (batchplan::ObstacleId(obstacle), batchplan::Hand(hand));
            Self(batchplan::Touch::held_guarded(obstacle, hand, clearance))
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

value_class! {
    /// One scene to plan in. Problems name their world by its index in the list uploaded with
    /// `Device.upload`.
    World(batchplan::World) {
        /// Everything in the scene; uploading checks each is well formed.
        obstacles: Vec<batchplan::Obstacle>,
        /// Links allowed to touch particular obstacles.
        touch: Vec<batchplan::Touch>,
        /// What each obstacle is called: `names[k]` names `obstacles[k]`, and obstacles past the
        /// end, or named `""`, have none. Several may share a name, as the parts of one body do.
        /// `World.load` names each by the file's body (or the world's own geom), `with_body` by
        /// the body, and `named` finds them. Uploading refuses more names than obstacles.
        names: Vec<String>,
    }
    methods {
        #[new]
        #[pyo3(signature = (obstacles = None, **changes))]
        fn new(
            obstacles: Option<&Bound<'_, PyAny>>,
            changes: Option<&Bound<'_, PyDict>>,
        ) -> PyResult<Self> {
            let obstacles = obstacles.map(Vec::from_py).transpose()?.unwrap_or_default();
            Ok(Self(Self::changed(batchplan::World::new(obstacles), changes)?))
        }

        /// What an MJCF scene (`.xml`, `.mjcf`) fixes in place: the geoms of the world body and of
        /// bodies without joints, but for named mocap bodies, which move (`World.bodies` reads
        /// them), in the scene's frame. With `World.bodies`, every colliding shape of the file
        /// but the robot's, each once. A robot in the same
        /// file is left out, so a scene that includes its robot loads as what the robot plans
        /// around. Planes become slabs below their surface, ellipsoids their bounding boxes, and
        /// meshes distance grids of their convex hulls, as MuJoCo collides them, laid out by
        /// `options` (`SdfOptions()` if not given). Each obstacle is named (`names`) for the body
        /// it belongs to, or a geom of the world body by its own name, so a table is
        /// `world.named("table")`. The world has no touches. Raises `LoadError`
        /// naming the file where it cannot be read or understood, OpenUSD files among them:
        /// these builds leave out the library's `usd` feature.
        #[staticmethod]
        #[pyo3(signature = (path, options = None))]
        fn load(py: Python<'_>, path: PathBuf, options: Option<&SdfOptions>) -> PyResult<Self> {
            let options = options.map(|o| o.0).unwrap_or_default();
            py.detach(|| batchplan::World::load(path, &options))
                .or_raise()
                .map(Self)
        }

        /// What an MJCF scene (`.xml`, `.mjcf`) moves as one piece, by name, each body with its
        /// collision shapes in its own frame, for a caller that knows where each is now, as a
        /// simulator does: `body.at(pose)` gives a world its obstacles, with MuJoCo's pose
        /// `Pose(data.xpos[i], data.xquat[i], scalar_first=True)`. `World.load` reads what the
        /// file fixes in place; together they hold every colliding shape but the robot's, each
        /// once. A body is a named body directly in the world body whose subtree has no joint but
        /// a free joint of its own, or none on a mocap body. Its shapes are the colliding geoms of
        /// its whole subtree, as `World.load` reads them, meshes as distance grids laid out by
        /// `options` (`SdfOptions()` if not given). Bodies with any other joint (a door, a robot)
        /// are not bodies, and jointless bodies that are not mocap bodies are `World.load`'s, as
        /// is an unnamed mocap body; an unnamed free body fails the load, as it fails
        /// `World.load`. A body without colliding geoms has no shapes. In file order. Raises
        /// `LoadError` naming the file where it cannot be read or understood, for a free body
        /// MuJoCo aligns with its inertial frame (`alignfree`, `<freejoint align>`), naming it,
        /// and for OpenUSD files: these builds leave out the library's `usd` feature.
        #[staticmethod]
        #[pyo3(signature = (path, options = None))]
        fn bodies<'py>(
            py: Python<'py>,
            path: PathBuf,
            options: Option<&SdfOptions>,
        ) -> PyResult<Bound<'py, PyAny>> {
            let options = options.map(|o| o.0).unwrap_or_default();
            py.detach(|| batchplan::World::bodies(path, &options))
                .or_raise()?
                .to_py(py)
        }

        /// The indices of the obstacles named `name`, in order: empty where none is, and for `""`.
        fn named(&self, name: &str) -> Vec<usize> {
            self.0.named(name).into_iter().map(|obstacle| obstacle.0).collect()
        }

        /// A copy with `body`'s shapes added where its frame is at `pose`, named for the body
        /// (Rust's `World::add_body`): a simulator's body where it is now.
        fn with_body(&self, body: &Body, pose: &Pose) -> Self {
            let mut world = self.0.clone();
            world.add_body(&body.0, pose.0);
            Self(world)
        }

        /// A copy without obstacle `obstacle`, as a hand picking it up takes it (Rust's
        /// `World::remove`): its touches and name go with it, and those of the obstacles after
        /// it follow them down.
        fn without(&self, obstacle: usize) -> PyResult<Self> {
            let mut world = self.0.clone();
            world.remove(batchplan::ObstacleId(obstacle)).or_raise()?;
            Ok(Self(world))
        }

        /// The links that touch an obstacle in every configuration, as a link turning just
        /// above the base touches its table.
        fn always_touching<'py>(
            &self,
            py: Python<'py>,
            robot: &crate::robot::Robot,
        ) -> PyResult<Bound<'py, PyAny>> {
            self.0.always_touching(&robot.0).to_py(py)
        }

        /// Builds a `World` directly from a live MuJoCo `(model, data)` pair: reads every
        /// colliding geom (`contype != 0 or conaffinity != 0`) at its current `data.geom_xpos`
        /// and `data.geom_xmat`, covering static fixtures, concave multi-geom assemblies,
        /// cylinders, capsules, meshes (as cached convex-hull distance grids), free bodies,
        /// mocap bodies and articulated fixtures (flaps, doors, drawers).
        ///
        /// Pass `robot` to omit the robot's bodies automatically, `exclude` for body or geom
        /// names to omit (such as a currently held object), `sdf_options` for mesh grids, and
        /// `touch` for allowed or guarded contacts.
        #[staticmethod]
        #[pyo3(signature = (
            model,
            data,
            *,
            robot = None,
            exclude = None,
            sdf_options = None,
            touch = None
        ))]
        fn sync_from_mujoco(
            model: &Bound<'_, PyAny>,
            data: &Bound<'_, PyAny>,
            robot: Option<&crate::robot::Robot>,
            exclude: Option<&Bound<'_, PyAny>>,
            sdf_options: Option<&SdfOptions>,
            touch: Option<&Bound<'_, PyAny>>,
        ) -> PyResult<Self> {
            sync_mujoco_world(model, data, robot, exclude, sdf_options, touch).map(Self)
        }
    }
}

/// A rigid body of a scene file, by name (`World.bodies`): its collision shapes in its own frame,
/// to place wherever it is now.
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
    fn shapes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.0.shapes.to_py(py)
    }

    /// Its shapes with the body's frame at `pose`: obstacles for a world. `at(body.pose)` places
    /// them where the file has them.
    fn at<'py>(&self, py: Python<'py>, pose: &Pose) -> PyResult<Bound<'py, PyAny>> {
        self.0.at(pose.0).to_py(py)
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

fn sync_mujoco_world(
    model: &Bound<'_, PyAny>,
    data: &Bound<'_, PyAny>,
    robot: Option<&crate::robot::Robot>,
    exclude: Option<&Bound<'_, PyAny>>,
    sdf_options: Option<&SdfOptions>,
    touch: Option<&Bound<'_, PyAny>>,
) -> PyResult<batchplan::World> {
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
        for name in Vec::<String>::from_py(ex)? {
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

    let mut obstacles = Vec::new();
    let mut names = Vec::new();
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
            MJ_GEOM_PLANE => batchplan::Obstacle::Cuboid {
                center: pos - rot_mat * Vec3::Z * PLANE_SLAB,
                half_extents: Vec3::new(PLANE_EXTENT, PLANE_EXTENT, PLANE_SLAB),
                rotation: rot,
            },
            MJ_GEOM_SPHERE => batchplan::Obstacle::Sphere {
                center: pos,
                radius: sz[0] as f32,
            },
            MJ_GEOM_CAPSULE => batchplan::Obstacle::Capsule {
                center: pos,
                rotation: rot,
                radius: sz[0] as f32,
                half_length: sz[1] as f32,
            },
            MJ_GEOM_ELLIPSOID | MJ_GEOM_BOX => batchplan::Obstacle::Cuboid {
                center: pos,
                half_extents: Vec3::new(sz[0] as f32, sz[1] as f32, sz[2] as f32),
                rotation: rot,
            },
            MJ_GEOM_CYLINDER => batchplan::Obstacle::Cylinder {
                center: pos,
                rotation: rot,
                radius: sz[0] as f32,
                half_height: sz[1] as f32,
            },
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
                batchplan::Obstacle::Sdf {
                    grid,
                    center: pos,
                    rotation: rot,
                }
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
        obstacles.push(obstacle);
        names.push(label.to_string());
    }
    let touches = touch
        .map(Vec::<batchplan::Touch>::from_py)
        .transpose()?
        .unwrap_or_default();
    Ok(batchplan::World {
        obstacles,
        touch: touches,
        names,
    })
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
    exclude: Option<&Bound<'_, PyAny>>,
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
        for name in Vec::<String>::from_py(ex)? {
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
            MJ_GEOM_SPHERE => batchplan::Obstacle::Sphere {
                center: in_body.position,
                radius: sz[0] as f32,
            },
            MJ_GEOM_CAPSULE => batchplan::Obstacle::Capsule {
                center: in_body.position,
                rotation: in_body.rotation,
                radius: sz[0] as f32,
                half_length: sz[1] as f32,
            },
            MJ_GEOM_ELLIPSOID | MJ_GEOM_BOX => batchplan::Obstacle::Cuboid {
                center: in_body.position,
                half_extents: Vec3::new(sz[0] as f32, sz[1] as f32, sz[2] as f32),
                rotation: in_body.rotation,
            },
            MJ_GEOM_CYLINDER => batchplan::Obstacle::Cylinder {
                center: in_body.position,
                rotation: in_body.rotation,
                radius: sz[0] as f32,
                half_height: sz[1] as f32,
            },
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
