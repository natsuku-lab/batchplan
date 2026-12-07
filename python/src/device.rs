//! Devices, the worlds uploaded to them, and the contacts and clearances they measure.

use numpy::PyArrayDyn;
use pyo3::exceptions::PyIndexError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::cached::Cached;
use crate::error::OrRaise;
use crate::field::{self, ArrayLike, Deferred, Field, In, Out, Tuple, tuple_field, value_class};
use crate::meshes::Clearance;
use crate::robot::Robot;
use crate::world::World;

value_class! {
    /// The collision cost IK and trajectory optimization lower: each clearance's shortfall below
    /// its margin, weighted. The default weighs nothing.
    CollisionWeights(batchplan::CollisionWeights) {
        /// Weight of the world cost.
        world: f32,
        /// Weight of the self-collision cost.
        self_collision: f32,
        /// Obstacle clearance below which the world cost activates (meters).
        margin: f32,
        /// Self clearance below which the self-collision cost activates (meters).
        self_margin: f32,
    }
    methods {
        #[new]
        #[pyo3(signature = (**changes))]
        fn new(changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
            Ok(Self(Self::changed(Default::default(), changes)?))
        }
    }
}

/// A part of the robot: one of its links, by name, or what a hand holds. Where a part may touch
/// something (`Touch.links`, `Held.touch_links`), a link's name is one too.
#[pyclass(module = "batchplan", frozen, eq, hash)]
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) enum RobotPart {
    /// A link of the robot, by its name.
    Link { name: String },
    /// What hand `hand` holds.
    Held { hand: usize },
}

impl RobotPart {
    pub(crate) fn new(py: Python<'_>, value: &batchplan::RobotPart) -> PyResult<Self> {
        use batchplan::RobotPart as Native;
        Ok(match value {
            Native::Link(name) => Self::Link {
                name: <String as crate::field::Mirror>::from_native(py, name)?,
            },
            Native::Held(batchplan::Hand(hand)) => Self::Held {
                hand: <usize as crate::field::Mirror>::from_native(py, hand)?,
            },
        })
    }
    fn native(&self, py: Python<'_>) -> PyResult<batchplan::RobotPart> {
        use batchplan::RobotPart as Native;
        Ok(match self {
            Self::Link { name } => {
                let name = crate::field::Mirror::native(name, py)?;
                Native::Link(name)
            }
            Self::Held { hand } => {
                let hand = crate::field::Mirror::native(hand, py)?;
                Native::Held(batchplan::Hand(hand))
            }
        })
    }
}

#[pymethods]
impl RobotPart {
    /// The part in words, as batchplan prints it: a link's name, or what a hand holds.
    fn __str__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(self.native(py)?.to_string())
    }
    fn __repr__(&self, _py: Python<'_>) -> PyResult<String> {
        Ok(match self {
            Self::Link { name } => format!("RobotPart.Link({name:?})"),
            Self::Held { hand } => format!("RobotPart.Held({hand})"),
        })
    }
}

impl Field for batchplan::RobotPart {
    crate::field::hints!(
        crate::field::union_hint!(
            <RobotPart as pyo3::PyTypeInfo>::TYPE_HINT,
            String::INPUT_TYPE
        ),
        <RobotPart as pyo3::PyTypeInfo>::TYPE_HINT
    );

    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(RobotPart::new(py, self)?.into_pyobject(py)?.into_any())
    }
    fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(name) = value.extract::<String>() {
            return Ok(batchplan::RobotPart::Link(name));
        }
        value.cast::<RobotPart>()?.get().native(value.py())
    }
}

tuple_field!(batchplan::RobotPart);

/// What a part of the robot comes near: an obstacle of the world by its index, or in a task's
/// stop, the object it sets down or hands over (`part` none, or one of its `Held.parts`), what
/// rides on it (`Held.carries`), or what rides on the hold a place sets it onto.
#[pyclass(module = "batchplan", frozen, eq, hash)]
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) enum WorldPart {
    /// Obstacle `index` of the world.
    Obstacle { index: usize },
    /// The object a task sets down or hands over: its `Held.object` (`part` none) or one of its
    /// `Held.parts`.
    Object { part: Option<usize> },
    /// What rides on that object: its `Held.carries[index]`.
    Rider { index: usize },
    /// What rides on the hold a place sets its object onto: that hold's `Held.carries[index]`.
    OntoRider { index: usize },
}

impl WorldPart {
    pub(crate) fn new(py: Python<'_>, value: &batchplan::WorldPart) -> PyResult<Self> {
        use batchplan::WorldPart as Native;
        Ok(match value {
            Native::Obstacle(batchplan::ObstacleId(index)) => Self::Obstacle {
                index: <usize as crate::field::Mirror>::from_native(py, index)?,
            },
            Native::Object { part } => Self::Object {
                part: <Option<usize> as crate::field::Mirror>::from_native(py, part)?,
            },
            Native::Rider(index) => Self::Rider {
                index: <usize as crate::field::Mirror>::from_native(py, index)?,
            },
            Native::OntoRider(index) => Self::OntoRider {
                index: <usize as crate::field::Mirror>::from_native(py, index)?,
            },
        })
    }
    fn native(&self, py: Python<'_>) -> PyResult<batchplan::WorldPart> {
        use batchplan::WorldPart as Native;
        Ok(match self {
            Self::Obstacle { index } => {
                let index = crate::field::Mirror::native(index, py)?;
                Native::Obstacle(batchplan::ObstacleId(index))
            }
            Self::Object { part } => Native::Object {
                part: crate::field::Mirror::native(part, py)?,
            },
            Self::Rider { index } => {
                let index = crate::field::Mirror::native(index, py)?;
                Native::Rider(index)
            }
            Self::OntoRider { index } => {
                let index = crate::field::Mirror::native(index, py)?;
                Native::OntoRider(index)
            }
        })
    }
}

#[pymethods]
impl WorldPart {
    /// What it is in words, as batchplan prints it.
    fn __str__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(self.native(py)?.to_string())
    }
    fn __repr__(&self, _py: Python<'_>) -> PyResult<String> {
        Ok(match self {
            Self::Obstacle { index } => format!("WorldPart.Obstacle({index})"),
            Self::Object { part: None } => "WorldPart.Object(None)".to_owned(),
            Self::Object { part: Some(k) } => format!("WorldPart.Object({k})"),
            Self::Rider { index } => format!("WorldPart.Rider({index})"),
            Self::OntoRider { index } => format!("WorldPart.OntoRider({index})"),
        })
    }
}

impl Field for batchplan::WorldPart {
    crate::field::hints!(class WorldPart);
    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(WorldPart::new(py, self)?.into_pyobject(py)?.into_any())
    }
    fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        value.cast::<WorldPart>()?.get().native(value.py())
    }
}

impl crate::field::Mirror for Tuple<Out<batchplan::RobotPart>, true> {
    type Native = [batchplan::RobotPart; 2];
    fn from_native(py: Python<'_>, parts: &Self::Native) -> PyResult<Self> {
        Self::new(py, [parts[0].out(py)?, parts[1].out(py)?])
    }
    fn native(&self, py: Python<'_>) -> PyResult<Self::Native> {
        let (a, b): (Bound<'_, PyAny>, Bound<'_, PyAny>) = self.bind(py).extract()?;
        Ok([Field::from_py(&a)?, Field::from_py(&b)?])
    }
    fn repr(&self, py: Python<'_>) -> PyResult<String> {
        Ok(self.bind(py).repr()?.to_string())
    }
}

/// A part of the robot near something of the world, or two of its parts near each other.
#[pyclass(module = "batchplan", frozen)]
pub(crate) enum Contact {
    /// A part of the robot (a `RobotPart`) and what it comes near (a `WorldPart`), and the
    /// signed distance from the part's spheres to it (meters), negative where they overlap.
    World {
        part: Out<batchplan::RobotPart>,
        against: Out<batchplan::WorldPart>,
        distance: f64,
    },
    /// Two parts of the robot that are checked against each other, and the signed distance
    /// between their spheres (meters), self-collision buffers included.
    SelfCollision {
        parts: Tuple<Out<batchplan::RobotPart>, true>,
        distance: f64,
    },
}

impl Contact {
    pub(crate) fn new(py: Python<'_>, value: &batchplan::Contact) -> PyResult<Self> {
        use batchplan::Contact as Native;
        Ok(match value {
            Native::World {
                part,
                against,
                distance,
            } => Self::World {
                part: <Out<batchplan::RobotPart> as crate::field::Mirror>::from_native(py, part)?,
                against: <Out<batchplan::WorldPart> as crate::field::Mirror>::from_native(
                    py, against,
                )?,
                distance: <f64 as crate::field::Mirror>::from_native(py, distance)?,
            },
            Native::SelfCollision { parts, distance } => Self::SelfCollision {
                parts:
                    <Tuple<Out<batchplan::RobotPart>, true> as crate::field::Mirror>::from_native(
                        py, parts,
                    )?,
                distance: <f64 as crate::field::Mirror>::from_native(py, distance)?,
            },
        })
    }
    fn native(&self, py: Python<'_>) -> PyResult<batchplan::Contact> {
        use batchplan::Contact as Native;
        Ok(match self {
            Self::World {
                part,
                against,
                distance,
            } => Native::World {
                part: crate::field::Mirror::native(part, py)?,
                against: crate::field::Mirror::native(against, py)?,
                distance: crate::field::Mirror::native(distance, py)?,
            },
            Self::SelfCollision { parts, distance } => Native::SelfCollision {
                parts: crate::field::Mirror::native(parts, py)?,
                distance: crate::field::Mirror::native(distance, py)?,
            },
        })
    }
}

#[pymethods]
impl Contact {
    /// The contact in words, as batchplan prints it.
    fn __str__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(self.native(py)?.to_string())
    }
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(match self {
            Self::World {
                part,
                against,
                distance,
            } => format!(
                "Contact.World(part={}, against={}, distance={})",
                crate::field::Mirror::repr(part, py)?,
                crate::field::Mirror::repr(against, py)?,
                crate::field::Mirror::repr(distance, py)?
            ),
            Self::SelfCollision { parts, distance } => format!(
                "Contact.SelfCollision(parts={}, distance={})",
                crate::field::Mirror::repr(parts, py)?,
                crate::field::Mirror::repr(distance, py)?
            ),
        })
    }
}

impl Field for batchplan::Contact {
    crate::field::hints!(class Contact);
    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(Contact::new(py, self)?.into_pyobject(py)?.into_any())
    }
    fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        value.cast::<Contact>()?.get().native(value.py())
    }
}

tuple_field!(batchplan::Contact);

/// Runs batched IK, planning and optimization on a GPU or on CPU threads: the only way to run
/// batched work. Each device owns its threads.
#[pyclass(module = "batchplan", frozen)]
pub(crate) struct Device {
    pub(crate) device: batchplan::Device,
    robot: Py<Robot>,
}

#[pymethods]
impl Device {
    /// CPU threads: `threads` worker threads, or one per core if not given, started now and owned
    /// by the device.
    #[staticmethod]
    #[pyo3(signature = (robot, threads = None))]
    fn cpu(py: Python<'_>, robot: Py<Robot>, threads: Option<usize>) -> PyResult<Self> {
        let device = {
            let r = &robot.get().0;
            py.detach(|| match threads {
                Some(n) => batchplan::Device::cpu_threads(r, n),
                None => batchplan::Device::cpu(r),
            })
            .or_raise()?
        };
        Ok(Self { device, robot })
    }

    /// A GPU through wgpu: the fastest one found (Vulkan on Linux and Windows, Metal on macOS,
    /// DX12 as fallback, and software renderers such as llvmpipe only by name), or the first
    /// adapter whose name contains `name` (case-insensitive), e.g. `"radv"` or `"llvmpipe"`.
    #[staticmethod]
    #[pyo3(signature = (robot, name = None))]
    fn gpu(py: Python<'_>, robot: Py<Robot>, name: Option<&str>) -> PyResult<Self> {
        let device = {
            let r = &robot.get().0;
            py.detach(|| match name {
                Some(name) => batchplan::Device::gpu_named(r, name),
                None => batchplan::Device::gpu(r),
            })
            .or_raise()?
        };
        Ok(Self { device, robot })
    }

    /// A device for `robot` on the same hardware: it shares this device's GPU or threads, and
    /// worlds uploaded to either work on both, except that worlds with touches need the links both
    /// robots have to match by name. Use it when the robot changes, as when it picks up an object
    /// or a locked joint moves, without starting a device or uploading worlds again.
    fn with_robot(&self, py: Python<'_>, robot: Py<Robot>) -> PyResult<Self> {
        let device = {
            let r = &robot.get().0;
            py.detach(|| self.device.with_robot(r)).or_raise()?
        };
        Ok(Self { device, robot })
    }

    /// Prepares `worlds` for this device: every batched call takes the result. Errors if an
    /// obstacle has non-finite or negative sizes or a rotation that is not a unit quaternion,
    /// or if a touch names a link the robot lacks.
    fn upload(&self, py: Python<'_>, worlds: In<Vec<batchplan::World>>) -> PyResult<Worlds> {
        let uploaded = py.detach(|| self.device.upload(&worlds.0)).or_raise()?;
        Ok(Worlds(uploaded))
    }

    /// Pays now what the first calls would: builds the kernels a GPU builds when first needed,
    /// then runs one small call of each kind. Call it once after making the device and before
    /// timing anything.
    fn warmup(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.device.warmup()).or_raise()
    }

    /// What each configuration comes within `within` meters of, nearest first: per row of `q`,
    /// `(items, dof)`, in world `item_world[row]`, a tuple of `Contact`s, each a part of the robot
    /// and what it comes near, or two parts checked against each other. `within=0` lists what
    /// collides, to say
    /// why a start or a goal is in collision. The checks' rules hold: links may touch what the
    /// obstacles' `touch` lets them, links no joint moves are not checked against the world, and
    /// pairs the collision model ignores are left out. Both devices list the same, measured on
    /// the device's CPU threads. `holding`, per row, the `Held`s it holds, as a problem's
    /// `holding` (`None`: none holds anything): what a held object comes near is listed as
    /// `RobotPart.Held`, and what it may touch is the worlds' `Touch.held`. Raises
    /// `InputError` for a `q` not shaped `(len(item_world), dof)` or not finite, a world index
    /// past `worlds`, worlds uploaded to another device, a `within` that is not finite, or holds
    /// not one per row or that the robot cannot take, naming the row.
    #[pyo3(signature = (worlds, item_world, q, within, holding = None))]
    fn contacts(
        &self,
        py: Python<'_>,
        worlds: &Worlds,
        item_world: Deferred<'_, '_, In<Vec<batchplan::WorldId>>>,
        q: ArrayLike<'_, '_>,
        within: f32,
        holding: Option<Deferred<'_, '_, In<Vec<Vec<batchplan::Held>>>>>,
    ) -> PyResult<Out<Vec<Vec<batchplan::Contact>>>> {
        let item_world = item_world.read()?;
        let q = &q.0;
        let q = field::rows(q, self.device.robot().dof(), "q")?;
        let holds = holding
            .map(Deferred::read)
            .transpose()?
            .map(|v| v.0)
            .unwrap_or_default();
        let holding: Vec<&[batchplan::Held]> = holds.iter().map(Vec::as_slice).collect();
        let contacts = py
            .detach(|| {
                self.device
                    .contacts(&worlds.0, &item_world.0, &q, within, &holding)
            })
            .or_raise()?;
        contacts.out(py)
    }

    /// The collision cost `weights` define, its gradient and the clearances of each row of `q`,
    /// `(items, dof)`, in world `item_world[row]`. `CollisionWeights()`, the default, weighs
    /// nothing and measures clearances only. A clearance is exact below its margin and wherever
    /// it is negative; above the margin it is a lower bound that stays above it, so raise the
    /// margins to read larger clearances exactly. Raises `InputError` as `contacts` does, and for
    /// weights that make the cost not a number: a weight that is not finite, a margin that is not
    /// a number, or an infinite margin with a weight on it.
    #[pyo3(signature = (worlds, item_world, q, weights = None))]
    fn evaluate(
        &self,
        py: Python<'_>,
        worlds: &Worlds,
        item_world: Deferred<'_, '_, In<Vec<batchplan::WorldId>>>,
        q: ArrayLike<'_, '_>,
        weights: Option<&CollisionWeights>,
    ) -> PyResult<Evaluation> {
        let item_world = item_world.read()?;
        let q = &q.0;
        let dof = self.device.robot().dof();
        let q = field::rows(q, dof, "q")?;
        let weights = weights.map(|w| w.0).unwrap_or_default();
        let result = py
            .detach(|| self.device.evaluate(&worlds.0, &item_world.0, &q, &weights))
            .or_raise()?;
        Ok(Evaluation {
            result,
            dof,
            world_clearance: Cached::default(),
            self_clearance: Cached::default(),
            cost: Cached::default(),
            gradient: Cached::default(),
        })
    }

    /// The world and self clearance of each row of `q`, `(items, dof)`, in world `item_world[row]`,
    /// on the robot's spheres, a `Clearance` each: what a check of which configurations are free
    /// needs, without the cost and gradient `evaluate` computes. Negative where spheres overlap;
    /// exact up to zero and above it a lower bound that stays above it, so a configuration is free
    /// where both are at least zero. `holding` is what each row holds, as for `contacts`. Raises
    /// `InputError` as `contacts` does.
    #[pyo3(signature = (worlds, item_world, q, holding = None))]
    fn clearance<'py>(
        &self,
        py: Python<'py>,
        worlds: &Worlds,
        item_world: In<Vec<batchplan::WorldId>>,
        q: ArrayLike<'_, '_>,
        holding: Option<Deferred<'_, '_, In<Vec<Vec<batchplan::Held>>>>>,
    ) -> PyResult<Tuple<Clearance>> {
        let q = &q.0;
        let q = field::rows(q, self.device.robot().dof(), "q")?;
        let holds = holding
            .map(Deferred::read)
            .transpose()?
            .map(|v| v.0)
            .unwrap_or_default();
        let holding: Vec<&[batchplan::Held]> = holds.iter().map(Vec::as_slice).collect();
        let clearances = py
            .detach(|| {
                self.device
                    .clearance(&worlds.0, &item_world.0, &q, &holding)
            })
            .or_raise()?;
        Tuple::new(py, clearances.into_iter().map(Clearance))
    }

    /// What runs the batches: the GPU adapter and its API, or the CPU's thread count.
    #[getter]
    fn name(&self) -> String {
        self.device.name()
    }

    /// The robot it plans for.
    #[getter]
    fn robot(&self, py: Python<'_>) -> Py<Robot> {
        self.robot.clone_ref(py)
    }

    fn __repr__(&self) -> String {
        format!("Device({:?})", self.device.name())
    }
}

/// Worlds prepared for one `Device` by `Device.upload`. On a GPU their obstacles and distance
/// grids stay in device memory, so every call that takes them reuses one upload. They read as the
/// list of worlds uploaded.
#[pyclass(module = "batchplan", frozen, sequence)]
pub(crate) struct Worlds(pub(crate) batchplan::Worlds);

#[pymethods]
impl Worlds {
    fn __len__(&self) -> usize {
        self.0.len()
    }

    /// World `index`, as uploaded: a copy that refuses changes.
    fn __getitem__(&self, index: isize) -> PyResult<World> {
        let world = &self.0[field::index(index, self.0.len(), "world")?];
        Ok(World::uploaded(world.clone()))
    }

    fn __repr__(&self) -> String {
        format!("Worlds({} uploaded)", self.0.len())
    }
}

/// What `Device.evaluate` measured, per item. Clearances are 1e30 where there is nothing to check:
/// an empty world, or no pairs of links checked against each other.
#[pyclass(module = "batchplan", frozen)]
pub(crate) struct Evaluation {
    result: batchplan::Evaluation,
    dof: usize,
    world_clearance: Cached<PyArrayDyn<f32>>,
    self_clearance: Cached<PyArrayDyn<f32>>,
    cost: Cached<PyArrayDyn<f32>>,
    gradient: Cached<PyArrayDyn<f32>>,
}

#[pymethods]
impl Evaluation {
    /// Per item: the signed distance from the robot's spheres to the nearest obstacle (meters),
    /// negative where they overlap.
    #[getter]
    fn world_clearance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
        self.world_clearance.get(py, || {
            field::ndarray(
                py,
                &self.result.world_clearance,
                &[self.result.world_clearance.len()],
            )
        })
    }

    /// Per item: the signed distance between the closest pair of the robot's spheres checked
    /// against each other (meters), self-collision buffers included.
    #[getter]
    fn self_clearance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
        self.self_clearance.get(py, || {
            field::ndarray(
                py,
                &self.result.self_clearance,
                &[self.result.self_clearance.len()],
            )
        })
    }

    /// Per item: the collision cost the weights define.
    #[getter]
    fn cost<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
        self.cost.get(py, || {
            field::ndarray(py, &self.result.cost, &[self.result.cost.len()])
        })
    }

    /// The cost's gradient with respect to each joint, `(items, dof)`.
    #[getter]
    fn gradient<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
        let shape = [self.result.cost.len(), self.dof];
        self.gradient
            .get(py, || field::ndarray(py, &self.result.gradient, &shape))
    }

    /// Whether item `item` clears the world and itself.
    fn collision_free(&self, item: usize) -> PyResult<bool> {
        let n = self.result.cost.len();
        if item >= n {
            return Err(PyIndexError::new_err(format!("item {item} of {n}")));
        }
        Ok(self.result.collision_free(item))
    }

    fn __len__(&self) -> usize {
        self.result.cost.len()
    }

    fn __repr__(&self) -> String {
        let items = self.result.cost.len();
        let free = (0..items)
            .filter(|&i| self.result.collision_free(i))
            .count();
        format!("Evaluation({items} items, {free} collision-free)")
    }
}

tuple_field!(Vec<batchplan::Held>);
