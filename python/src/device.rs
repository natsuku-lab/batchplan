//! Devices, the worlds uploaded to them, and the contacts and clearances they measure.

use pyo3::exceptions::PyIndexError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::cached::Cached;
use crate::error::OrRaise;
use crate::field::{self, Field, tuple_field, value_class};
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

#[pymethods]
impl RobotPart {
    /// The part in words, as batchplan prints it: a link's name, or what a hand holds.
    fn __str__(&self) -> String {
        self.native().to_string()
    }

    fn __repr__(&self) -> String {
        match self {
            Self::Link { name } => format!("RobotPart.Link({name:?})"),
            Self::Held { hand } => format!("RobotPart.Held({hand})"),
        }
    }
}

impl RobotPart {
    /// The part as batchplan has it.
    fn native(&self) -> batchplan::RobotPart {
        match self {
            Self::Link { name } => batchplan::RobotPart::Link(name.clone()),
            Self::Held { hand } => batchplan::RobotPart::Held(batchplan::Hand(*hand)),
        }
    }
}

impl Field for batchplan::RobotPart {
    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        use pyo3::IntoPyObjectExt;
        match self {
            batchplan::RobotPart::Link(name) => RobotPart::Link { name: name.clone() },
            batchplan::RobotPart::Held(hand) => RobotPart::Held { hand: hand.0 },
        }
        .into_bound_py_any(py)
    }
    fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(name) = value.extract::<String>() {
            return Ok(batchplan::RobotPart::Link(name));
        }
        Ok(value.cast::<RobotPart>()?.get().native())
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

#[pymethods]
impl WorldPart {
    /// What it is in words, as batchplan prints it.
    fn __str__(&self) -> String {
        self.native().to_string()
    }

    fn __repr__(&self) -> String {
        match self {
            Self::Obstacle { index } => format!("WorldPart.Obstacle({index})"),
            Self::Object { part: None } => "WorldPart.Object(None)".to_owned(),
            Self::Object { part: Some(k) } => format!("WorldPart.Object({k})"),
            Self::Rider { index } => format!("WorldPart.Rider({index})"),
            Self::OntoRider { index } => format!("WorldPart.OntoRider({index})"),
        }
    }
}

impl WorldPart {
    fn new(thing: batchplan::WorldPart) -> Self {
        match thing {
            batchplan::WorldPart::Obstacle(obstacle) => Self::Obstacle { index: obstacle.0 },
            batchplan::WorldPart::Object { part } => Self::Object { part },
            batchplan::WorldPart::Rider(index) => Self::Rider { index },
            batchplan::WorldPart::OntoRider(index) => Self::OntoRider { index },
        }
    }

    /// The part as batchplan has it.
    fn native(&self) -> batchplan::WorldPart {
        match *self {
            Self::Obstacle { index } => {
                batchplan::WorldPart::Obstacle(batchplan::ObstacleId(index))
            }
            Self::Object { part } => batchplan::WorldPart::Object { part },
            Self::Rider { index } => batchplan::WorldPart::Rider(index),
            Self::OntoRider { index } => batchplan::WorldPart::OntoRider(index),
        }
    }
}

/// A part of the robot near something of the world, or two of its parts near each other.
#[pyclass(module = "batchplan", frozen)]
pub(crate) enum Contact {
    /// A part of the robot (a `RobotPart`) and what it comes near (a `WorldPart`), and the signed
    /// distance from the part's spheres to it (meters), negative where they overlap.
    World {
        part: Py<PyAny>,
        against: Py<PyAny>,
        distance: f64,
    },
    /// Two parts of the robot that are checked against each other, and the signed distance
    /// between their spheres (meters), self-collision buffers included.
    SelfCollision { parts: Py<PyTuple>, distance: f64 },
}

impl Field for batchplan::Contact {
    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        use pyo3::IntoPyObjectExt;
        let mirror = match self {
            batchplan::Contact::World {
                part,
                against,
                distance,
            } => Contact::World {
                part: part.to_py(py)?.unbind(),
                against: WorldPart::new(*against).into_py_any(py)?,
                distance: field::shortest(*distance),
            },
            batchplan::Contact::SelfCollision { parts, distance } => Contact::SelfCollision {
                parts: PyTuple::new(py, [parts[0].to_py(py)?, parts[1].to_py(py)?])?.unbind(),
                distance: field::shortest(*distance),
            },
        };
        mirror.into_bound_py_any(py)
    }
    fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        let py = value.py();
        Ok(match value.cast::<Contact>()?.get() {
            Contact::World {
                part,
                against,
                distance,
            } => batchplan::Contact::World {
                part: Field::from_py(part.bind(py))?,
                against: against.bind(py).cast::<WorldPart>()?.get().native(),
                distance: field::narrow(*distance),
            },
            Contact::SelfCollision { parts, distance } => {
                let (a, b): (Bound<'_, PyAny>, Bound<'_, PyAny>) = parts.bind(py).extract()?;
                batchplan::Contact::SelfCollision {
                    parts: [Field::from_py(&a)?, Field::from_py(&b)?],
                    distance: field::narrow(*distance),
                }
            }
        })
    }
}

#[pymethods]
impl Contact {
    /// The contact in words, as batchplan prints it.
    fn __str__(slf: &Bound<'_, Self>) -> PyResult<String> {
        Ok(batchplan::Contact::from_py(slf.as_any())?.to_string())
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(match self {
            Self::World {
                part,
                against,
                distance,
            } => format!(
                "Contact.World(part={}, against={}, distance={distance})",
                part.bind(py).repr()?,
                against.bind(py).repr()?
            ),
            Self::SelfCollision { parts, distance } => format!(
                "Contact.SelfCollision(parts={}, distance={distance})",
                parts.bind(py).repr()?
            ),
        })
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

    /// This device with its robot holding each of `helds` (`Held`s) as a call given it as its
    /// `holding` holds it: fingers relocked to `Held.locked`, each shape covered by spheres of its
    /// own, free to touch the links of the hands that hold it and its `touch_links`, its payload
    /// carried. For objects held in different hands at once: a problem's `holding` on the device
    /// it gives holds its object on top. Held objects are checked against each other as any two
    /// parts are: for two that must meet, one names the other (`RobotPart.Held`) in its
    /// `touch_links`. On the same hardware, so worlds uploaded to this device serve it. Tasks
    /// refuse a hand it holds with. Raises `InputError` naming a hand that holds an object
    /// already, here or earlier in `helds`, the hands of a hold by more than one (`Held.also`),
    /// which goes as a problem's `holding`, and a hold the robot cannot take.
    fn holding(&self, py: Python<'_>, helds: &Bound<'_, PyAny>) -> PyResult<Self> {
        let helds = Vec::<batchplan::Held>::from_py(helds)?;
        let device = py.detach(|| self.device.holding(&helds)).or_raise()?;
        let robot = Py::new(py, Robot(device.robot().clone()))?;
        Ok(Self { device, robot })
    }

    /// Prepares `worlds` for this device: every batched call takes the result. Errors if an
    /// obstacle has non-finite or negative sizes or a rotation that is not a unit quaternion,
    /// or if a touch names an obstacle the world lacks or a link the
    /// robot lacks.
    fn upload(&self, py: Python<'_>, worlds: &Bound<'_, PyAny>) -> PyResult<Worlds> {
        let worlds = Vec::<batchplan::World>::from_py(worlds)?;
        let uploaded = py.detach(|| self.device.upload(&worlds)).or_raise()?;
        Ok(Worlds(uploaded))
    }

    /// Pays now what the first calls would: builds the kernels a GPU builds when first needed,
    /// then runs one small call of each kind. Call it once after making the device and before
    /// timing anything.
    fn warmup(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.device.warmup()).or_raise()
    }

    /// What each configuration comes within `within` meters of, nearest first: per row of `q`,
    /// `(items, dof)`, in world `item_world[row]`, a tuple of `Contact`s, each a link and an
    /// obstacle or two links checked against each other. `within=0` lists what collides, to say
    /// why a start or a goal is in collision. The checks' rules hold: links may touch what the
    /// world's `touch` lets them, links no joint moves are not checked against the world, and
    /// pairs the collision model ignores are left out. Both devices list the same, measured on
    /// the device's CPU threads. Raises `InputError` for a `q` not shaped `(len(item_world),
    /// dof)` or not finite, a world index past `worlds`, worlds uploaded to another device, or a
    /// `within` that is not finite.
    fn contacts<'py>(
        &self,
        py: Python<'py>,
        worlds: &Worlds,
        item_world: &Bound<'_, PyAny>,
        q: &Bound<'_, PyAny>,
        within: f32,
    ) -> PyResult<Bound<'py, PyAny>> {
        let item_world = Vec::<batchplan::WorldId>::from_py(item_world)?;
        let q = field::rows(q, self.device.robot().dof(), "q")?;
        let contacts = py
            .detach(|| self.device.contacts(&worlds.0, &item_world, &q, within))
            .or_raise()?;
        contacts.to_py(py)
    }

    /// `contacts` for configurations that hold objects: `holding[item]` is what item `item` holds
    /// (a `Held`), or `None`. The device is the one that does not hold them, as for a problem's
    /// `holding`: what a held object comes near is listed as `RobotPart.Held`, and
    /// what it may touch is the worlds' `Touch.held`. Raises as `contacts` does, and where the
    /// holds are not one per item or one is a hold the robot cannot take, naming its item.
    fn contacts_holding<'py>(
        &self,
        py: Python<'py>,
        worlds: &Worlds,
        item_world: &Bound<'_, PyAny>,
        q: &Bound<'_, PyAny>,
        within: f32,
        holding: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let item_world = Vec::<batchplan::WorldId>::from_py(item_world)?;
        let q = field::rows(q, self.device.robot().dof(), "q")?;
        let holds = field::items(holding)?
            .into_iter()
            .map(|h| Option::<batchplan::Held>::from_py(&h));
        let holds: Vec<Option<batchplan::Held>> = holds.collect::<PyResult<_>>()?;
        let holding: Vec<Option<&batchplan::Held>> = holds.iter().map(Option::as_ref).collect();
        let contacts = py
            .detach(|| (self.device).contacts_holding(&worlds.0, &item_world, &q, within, &holding))
            .or_raise()?;
        contacts.to_py(py)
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
        item_world: &Bound<'_, PyAny>,
        q: &Bound<'_, PyAny>,
        weights: Option<&CollisionWeights>,
    ) -> PyResult<Evaluation> {
        let item_world = Vec::<batchplan::WorldId>::from_py(item_world)?;
        let dof = self.device.robot().dof();
        let q = field::rows(q, dof, "q")?;
        let weights = weights.map(|w| w.0).unwrap_or_default();
        let result = py
            .detach(|| self.device.evaluate(&worlds.0, &item_world, &q, &weights))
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
    /// where both are at least zero. Raises `InputError` as `contacts` does.
    fn clearance<'py>(
        &self,
        py: Python<'py>,
        worlds: &Worlds,
        item_world: &Bound<'_, PyAny>,
        q: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let item_world = Vec::<batchplan::WorldId>::from_py(item_world)?;
        let q = field::rows(q, self.device.robot().dof(), "q")?;
        let clearances = py
            .detach(|| self.device.clearance(&worlds.0, &item_world, &q))
            .or_raise()?;
        PyTuple::new(py, clearances.into_iter().map(Clearance))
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

    fn __getitem__(&self, index: isize) -> PyResult<World> {
        let n = self.0.len();
        let i = if index < 0 {
            n.checked_sub(index.unsigned_abs())
        } else {
            Some(index.unsigned_abs()).filter(|&i| i < n)
        };
        let i = i.ok_or_else(|| PyIndexError::new_err(format!("world {index} of {n}")))?;
        Ok(World(self.0[i].clone()))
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
    world_clearance: Cached,
    self_clearance: Cached,
    cost: Cached,
    gradient: Cached,
}

#[pymethods]
impl Evaluation {
    /// Per item: the signed distance from the robot's spheres to the nearest obstacle (meters),
    /// negative where they overlap.
    #[getter]
    fn world_clearance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.world_clearance
            .get(py, || self.result.world_clearance.to_py(py))
    }

    /// Per item: the signed distance between the closest pair of the robot's spheres checked
    /// against each other (meters), self-collision buffers included.
    #[getter]
    fn self_clearance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.self_clearance
            .get(py, || self.result.self_clearance.to_py(py))
    }

    /// Per item: the collision cost the weights define.
    #[getter]
    fn cost<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.cost.get(py, || self.result.cost.to_py(py))
    }

    /// The cost's gradient with respect to each joint, `(items, dof)`.
    #[getter]
    fn gradient<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let shape = [self.result.cost.len(), self.dof];
        self.gradient
            .get(py, || field::array(py, &self.result.gradient, &shape))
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
