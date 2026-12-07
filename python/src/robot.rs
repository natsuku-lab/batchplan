//! Robots and how they load.

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;

use batchplan::glam::Vec3;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::cached::Cached;
use crate::error::{InputError, OrRaise};
use crate::field::{self, Field, tuple_field, value_class};
use crate::timing::JointState;
use crate::world::Pose;

value_class! {
    /// Limits replacing a joint's own: its description's, or the defaults in `RobotOptions` where
    /// the description gives none. Each is optional, as in MoveIt's `joint_limits.yaml`.
    JointLimits(batchplan::JointLimits) {
        /// `(lower, upper)`; giving them makes a continuous joint an ordinary one.
        position: Option<[f32; 2]>,
        /// rad/s or m/s.
        velocity: Option<f32>,
        /// rad/s² or m/s².
        acceleration: Option<f32>,
        /// rad/s³ or m/s³.
        jerk: Option<f32>,
        /// N m or N, each way: replaces the description's torque (or force) limit, for
        /// `RobotOptions.torque`.
        torque: Option<f32>,
    }
    methods {
        #[new]
        #[pyo3(signature = (**changes))]
        fn new(changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
            Ok(Self(Self::changed(Default::default(), changes)?))
        }

        fn __eq__(&self, other: &Self) -> bool {
            self.0 == other.0
        }
    }
}

value_class! {
    /// How spheres are fitted to a robot's links.
    SphereOptions(batchplan::SphereOptions) {
        /// For a robot's links, spheres for the whole robot, at most. `None`, the default, derives
        /// it from the robot: six spheres for each link a joint moves that has collision geometry,
        /// and at least 64 for each hand (`RobotOptions.ee_links`; 64 for a robot of none), so a
        /// robot with one hand and at most ten such links gets 64, an arm with a hand of several
        /// links six for each (90 for the UR5e with the 2F-85), and two arms at least 128
        /// (`Qualification.budget` reports what it got). More spheres fit tighter and take longer
        /// to check. The links `RobotOptions.sphere_tolerances` names take what their tolerances
        /// need first, and the rest share what is left; a budget too small for them is a
        /// `LoadError` with the budget that fits the robot as asked. For an object a robot holds
        /// (`AttachedObject.spheres`, `Held.spheres`) it caps nothing: the object takes as many
        /// spheres as its tolerance does, and the budget only chooses whether its boxes, spheres,
        /// capsules and thin cylinders are covered directly (no more spheres than this) or by
        /// tiles of their surfaces or a fit. `None` there is 64.
        budget: Option<usize>,
        /// How far spheres may reach beyond the geometry (meters) before the fit spends more of
        /// the budget: every link's but those `RobotOptions.sphere_tolerances` names. When the
        /// budget cannot reach it, the fit uses the smallest overhang it can, the same for every
        /// link it applies to, with the spheres the named links leave.
        /// An object a robot holds always reaches it, however many spheres that takes, and is
        /// held whole by its spheres unless `max_overhang` holds them back.
        tolerance: f32,
        /// The farthest any sphere may reach beyond the geometry (meters), whatever the budget;
        /// 0 keeps every sphere inside. It leaves surface outside the spheres where the budget
        /// cannot cover it within that (a held box, cylinder or capsule is covered whole), and
        /// needs closed geometry. `None`: no limit.
        max_overhang: Option<f32>,
        /// Largest spacing of the interior grid that proposes sphere centers (meters). Small links
        /// use a finer grid.
        voxel_size: f32,
        /// Random configurations used to find link pairs that never collide.
        self_collision_samples: usize,
    }
    methods {
        #[new]
        #[pyo3(signature = (**changes))]
        fn new(changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
            Ok(Self(Self::changed(Default::default(), changes)?))
        }

        fn __eq__(&self, other: &Self) -> bool {
            self.0 == other.0
        }
    }
}

value_class! {
    /// Collision spheres and self-collision settings by link, as a file stores them: fitted when a
    /// robot loads without one; saved to commit and hand-tune.
    CollisionModel(batchplan::CollisionModel) {
        /// Where the spheres came from (provenance, licence).
        source: Option<String>,
        /// Per link: spheres, `(n, 4)` as `x, y, z, radius` in the link frame.
        spheres: BTreeMap<String, Vec<[f32; 4]>>,
        /// Per link: extra radius used only for self-collision.
        self_collision_buffer: BTreeMap<String, f32>,
        /// Link pairs never checked against each other, each stored under one of its two links
        /// (as the file stores them), so a link's entry need not list every link it is
        /// paired with: ask `ignores`, or list the pairs with `ignored_pairs`.
        self_collision_ignore: BTreeMap<String, Vec<String>>,
        /// Joints locked while fitting, at their values.
        locked_joints: BTreeMap<String, f32>,
    }
    methods {
        #[new]
        #[pyo3(signature = (**changes))]
        fn new(changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
            Ok(Self(Self::changed(Default::default(), changes)?))
        }

        /// Reads a model written by `save`.
        #[staticmethod]
        fn load(py: Python<'_>, path: PathBuf) -> PyResult<Self> {
            py.detach(|| batchplan::CollisionModel::load(path)).or_raise().map(Self)
        }

        /// The model of a robot made with `Robot.assemble`, from each part's own model and the
        /// prefix its names take, as `(prefix, model)` pairs: two arms fitted once share one
        /// model. Links of different parts are always checked against each other.
        #[staticmethod]
        fn assemble(parts: &Bound<'_, PyAny>) -> PyResult<Self> {
            let parts = Vec::<(String, batchplan::CollisionModel)>::from_py(parts)?;
            let named: Vec<(&str, &batchplan::CollisionModel)> =
                parts.iter().map(|(p, m)| (p.as_str(), m)).collect();
            Ok(Self(batchplan::CollisionModel::assemble(&named)))
        }

        /// Writes the model as JSON.
        fn save(&self, py: Python<'_>, path: PathBuf) -> PyResult<()> {
            py.detach(|| self.0.save(path)).or_raise()
        }

        /// The model as the JSON text `save` writes, to send where no file goes.
        fn to_json(&self) -> String {
            self.0.to_json()
        }

        /// The model in JSON text, as `to_json` and `save` write it.
        #[staticmethod]
        fn from_json(text: &str) -> PyResult<Self> {
            batchplan::CollisionModel::from_json(text).or_raise().map(Self)
        }

        /// Whether links `a` and `b` are never checked against each other, in either order:
        /// `self_collision_ignore` stores the pair under one of them.
        fn ignores(&self, a: &str, b: &str) -> bool {
            self.0.ignores(a, b)
        }

        /// Every pair of links never checked against each other, once each, as `(a, b)` with
        /// the names in order, the pairs sorted.
        fn ignored_pairs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
            let pairs = self.0.ignored_pairs();
            PyTuple::new(py, pairs.iter().map(|[a, b]| (a, b)))
        }

        fn __eq__(&self, other: &Self) -> bool {
            self.0 == other.0
        }
    }
}

value_class! {
    /// A robot description placed in a robot made of several (see `Robot.assemble`).
    Part(batchplan::Part) {
        /// The description file: URDF or MJCF.
        path: PathBuf,
        /// Prefixed to every link and joint name of the description, such as `left_`.
        prefix: String,
        /// Where the description's root link sits in the robot's frame.
        base: batchplan::Pose,
    }
    methods {
        /// The description at `path`, its names prefixed with `prefix`, its root at `base` (the
        /// robot's origin if not given).
        #[new]
        #[pyo3(signature = (path, prefix = String::new(), base = None))]
        fn new(path: PathBuf, prefix: String, base: Option<&Pose>) -> Self {
            Self(batchplan::Part {
                path,
                prefix,
                base: base.map_or(batchplan::Pose::IDENTITY, |b| b.0),
            })
        }

        fn __eq__(&self, other: &Self) -> bool {
            self.0 == other.0
        }
    }
}

value_class! {
    /// A named frame fixed to a link, or to another frame, as an MJCF `<site>` is
    /// (`RobotOptions.frames`): a hand's IK frame where the description has none that keeps the
    /// convention `RobotOptions.ee_links` states, such as a tool frame turned so its z axis points
    /// along the fingers.
    Frame(batchplan::Frame) {
        /// Its name, which no link and no other frame of the robot has.
        name: String,
        /// What it is fixed to: a link, a frame of the description (an MJCF `<site>`), or another
        /// of `RobotOptions.frames`. A name that is a link's and a site's means the link.
        parent: String,
        /// Its pose in its parent's frame.
        pose: batchplan::Pose,
    }
    methods {
        /// The frame `name` fixed to `parent` at `pose` (the parent's own frame if not given).
        #[new]
        #[pyo3(signature = (name, parent, pose = None))]
        fn new(name: String, parent: String, pose: Option<&Pose>) -> Self {
            Self(batchplan::Frame::new(
                name,
                parent,
                pose.map_or(batchplan::Pose::IDENTITY, |p| p.0),
            ))
        }

        fn __eq__(&self, other: &Self) -> bool {
            self.0 == other.0
        }
    }
}

tuple_field!(
    batchplan::Part,
    batchplan::Frame,
    (String, batchplan::CollisionModel)
);

/// One of a hand's collision spheres, in the hand's IK frame (`Robot.hand_spheres`).
#[pyclass(module = "batchplan", frozen)]
pub(crate) struct HandSphere(batchplan::HandSphere);

#[pymethods]
impl HandSphere {
    /// Its center in the hand's IK frame, `(x, y, z)` in meters.
    #[getter]
    fn center<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.0.center.to_py(py)
    }

    /// Its radius (meters).
    #[getter]
    fn radius(&self) -> f64 {
        field::shortest(self.0.radius)
    }

    /// Whether its link is one of `Robot.finger_links` for the hand: a finger's, or, where the
    /// fingers are found rather than named (`RobotOptions.finger_links`), a held object's too.
    #[getter]
    fn finger(&self) -> bool {
        self.0.finger
    }

    /// For a sphere whose link is one of `Robot.finger_links`, which way along the frame's y
    /// axis its link's spheres stand from the frame, 1 or -1: the way a finger moves as the
    /// fingers open. 0 for any other sphere, and for one of such a link that stands to neither
    /// side.
    #[getter]
    fn side(&self) -> f64 {
        field::shortest(self.0.side)
    }

    fn __repr__(&self) -> String {
        let batchplan::HandSphere {
            center,
            radius,
            finger,
            side,
            ..
        } = self.0;
        format!(
            "HandSphere(center={:?}, radius={radius}, finger={finger}, side={side})",
            center.to_array()
        )
    }
}

value_class! {
    /// How `Robot.load` and `Robot.assemble` build a robot from its description.
    RobotOptions(batchplan::RobotOptions) {
        /// IK target frames, one per hand (end effector): links by name, an MJCF's named
        /// `<site>`s on the robot's bodies, or `frames`. Defaults to the link with the most
        /// actuated joints above it. Set it for robots with grippers, and name each hand of a
        /// robot with several. A hand's frame has its z axis out of the hand, along its fingers,
        /// and they open along its y axis: grasps approach along z, and `Robot.tip` measures along
        /// it. `Qualification.finger_directions` says which way a hand's fingers point in its
        /// frame.
        ee_links: Vec<String>,
        /// Named frames fixed to links (`Frame`), as an MJCF's `<site>`s are, for a description
        /// of any format: a tool frame the description lacks, or one of its frames turned so its
        /// z axis points along the fingers. A frame is a link of the robot where `ee_links` names
        /// it, and only there.
        frames: Vec<batchplan::Frame>,
        /// Per hand, by its link in `ee_links`: the links it grips with, for a hand whose fingers
        /// are not the links below its palm, as a gripper whose fixed jaw is part of the palm's
        /// link (then name the palm too). Hands left out keep the links below their palm.
        finger_links: HashMap<String, Vec<String>>,
        /// Where the robot rests by default (`Robot.default_q`), by joint name, as an SRDF's
        /// `group_state` names them: no order to know before the robot loads. A joint not named
        /// rests at zero where its limits contain zero, else in the middle of its range. A name
        /// that is no joint the robot plans with, or a value outside its limits, raises
        /// `LoadError` naming it.
        default_q: HashMap<String, f32>,
        /// Joints held at a value and removed from planning (mimics of a locked joint follow it).
        /// A joint that follows another is locked through its leader: it may be named with the
        /// leader, at the value the leader gives it, and is an error named alone or elsewhere.
        lock_joints: HashMap<String, f32>,
        /// Limits by joint name, replacing the description's; mimic joints may be named too. The
        /// scales below apply on top. Planar, ball and floating joints become joints named
        /// `<joint>_x`, `_y`, `_z` (translations, which need position limits from here) and
        /// `_theta` or `_rx`, `_ry`, `_rz` (rotations).
        joint_limits: HashMap<String, batchplan::JointLimits>,
        /// How far past a joint's limit a start may read and still be planned from (radians, or
        /// meters for a prismatic joint): 1 mrad, as a joint held at its stop reads a hair past
        /// it. `plan`, `follow` and the tasks clamp such a start onto the limit before using it,
        /// and the path starts at the corrected configuration. A start farther out raises
        /// `InputError` naming the joint, its value and its limits. 0 is strict. It forgives joint
        /// limits, not contacts.
        limit_tolerance: f32,
        /// Directories searched for `package://` packages: each is a package or holds packages.
        /// Directories above the description file are searched after these.
        package_dirs: Vec<PathBuf>,
        /// Collision spheres; fitted to the description's geometry with `spheres` when `None`.
        collision_model: Option<batchplan::CollisionModel>,
        /// How spheres are fitted when there is no `collision_model`, and the `max_overhang` one
        /// given is held to; checked either way.
        spheres: batchplan::SphereOptions,
        /// Per link, by name: how far its spheres may reach beyond its geometry (meters), in place
        /// of `spheres.tolerance`, as fingers fitted tighter than the arm so they can grasp small
        /// objects. A tolerance named here is kept: these links take the spheres they need first,
        /// and the links not named share what the budget leaves, all at `spheres.tolerance`
        /// scaled up by one factor where it is short. Name the hands' links to give them the
        /// budget first. A kept tolerance bounds overhang at up to twice it, and halving one about
        /// doubles the spheres its link takes: name the links that need it, at the loosest
        /// tolerance the task allows. A budget that cannot hold the named links, with one sphere
        /// for each other link, is a `LoadError` that says how many spheres they take, the budget
        /// at which the robot fits as asked, and the least that loads at all.
        sphere_tolerances: HashMap<String, f32>,
        /// A MoveIt SRDF's text, whose disabled collision pairs are added to the collision
        /// model's.
        srdf: Option<String>,
        /// Velocity limit (rad/s or m/s) for joints whose description gives none (MJCF has none).
        max_velocity: f32,
        /// Acceleration limit (rad/s² or m/s²) for joints whose description gives none.
        max_acceleration: f32,
        /// Jerk limit (rad/s³ or m/s³) for joints whose description gives none.
        max_jerk: f32,
        /// Scales every joint's velocity limit, its description's or `max_velocity`, in (0, 1].
        /// Plans, timings and checks all keep within the scaled limits.
        velocity_scale: f32,
        /// Scales every joint's acceleration limit, in (0, 1].
        acceleration_scale: f32,
        /// Scales every joint's jerk limit, in (0, 1].
        jerk_scale: f32,
        /// Keeps every joint's torque within its limit wherever a trajectory is timed, stopped or
        /// checked, from the links' masses and the joints' torque limits the description gives,
        /// under this gravity. Opt-in: timing takes 1.3 to 2.6 times as long with it. An object
        /// held (`Held.payload`) or attached (`AttachedObject.inertial`) without a mass weighs
        /// nothing: the arm keeps its own limits only. `None`: torque is not kept.
        torque: Option<batchplan::TorqueOptions>,
    }
    hidden { variants }
    methods {
        #[new]
        #[pyo3(signature = (**changes))]
        fn new(changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
            Ok(Self(Self::changed(Default::default(), changes)?))
        }
    }
}

value_class! {
    /// What a caller measures of a parallel-jaw hand, once, for `Robot.gripper`.
    GripperCalibration(batchplan::GripperCalibration) {
        /// How far apart the pads stand as the robot's locked joints hold the fingers (meters).
        loaded_gap: f32,
        /// How far apart the pads stand with the finger joints at `closed` (meters).
        closed_gap: f32,
        /// The widest thing the hand grasps (meters), at most `loaded_gap`: `None`, the loaded gap.
        capacity: Option<f32>,
        /// The finger joints at the closed command, by name, each a joint the robot was loaded
        /// with locked; none where no finger moves.
        closed: HashMap<String, f32>,
        /// The friction between a pad and what it presses on: 0.5, as Dex-Net samples grasps with.
        friction: f32,
    }
    methods {
        #[new]
        #[pyo3(signature = (loaded_gap, closed_gap, closed, capacity = None, friction = 0.5))]
        fn new(
            loaded_gap: f32,
            closed_gap: f32,
            closed: &Bound<'_, PyAny>,
            capacity: Option<f32>,
            friction: f32,
        ) -> PyResult<Self> {
            let closed = HashMap::<String, f32>::from_py(closed)?;
            Ok(Self(batchplan::GripperCalibration {
                capacity,
                friction,
                ..batchplan::GripperCalibration::new(loaded_gap, closed_gap, closed)
            }))
        }

        fn __eq__(&self, other: &Self) -> bool {
            self.0 == other.0
        }
    }
}

/// One hand of a robot as a parallel-jaw gripper, from `Robot.gripper`.
#[pyclass(module = "batchplan", frozen)]
pub(crate) struct Gripper(pub(crate) batchplan::Gripper);

#[pymethods]
impl Gripper {
    /// The robot's hand it is.
    #[getter]
    fn hand(&self) -> usize {
        self.0.hand().0
    }

    /// How far apart the pads stand as the robot's locked joints hold the fingers (meters).
    #[getter]
    fn opening(&self) -> f64 {
        field::shortest(self.0.opening())
    }

    /// How far apart the pads stand at the closed command (meters).
    #[getter]
    fn closed_gap(&self) -> f64 {
        field::shortest(self.0.closed_gap())
    }

    /// The widest thing the hand grasps (meters).
    #[getter]
    fn capacity(&self) -> f64 {
        field::shortest(self.0.capacity())
    }

    /// The openings a grasp of a surface may come in at where it may come in narrower (meters),
    /// widest first: the loaded gap, then 15/16 of the capacity and each sixteenth of it less. A
    /// place may let go at the same (`Place.open`), each as the finger joints' values
    /// (`locked_at`).
    #[getter]
    fn openings<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let openings = self.0.openings().into_iter().map(field::shortest);
        PyTuple::new(py, openings)
    }

    /// The friction between a pad and what it presses on.
    #[getter]
    fn friction(&self) -> f64 {
        field::shortest(self.0.friction())
    }

    /// How far the hand's spheres reach past its IK frame along the frame's z axis (meters), as
    /// `Robot.tip` measured it when the gripper was built: how far a shape's grasps (`grasps`)
    /// take the fingertips past the frame.
    #[getter]
    fn tip(&self) -> f64 {
        field::shortest(self.0.tip())
    }

    /// Whether the hand's joints, jaws and spheres move as opposed jaws sliding along its y axis
    /// between the closed and loaded gaps.
    #[getter]
    fn sliding(&self) -> bool {
        self.0.sliding()
    }

    /// The hand's collision spheres in its IK frame, as `Robot.hand_spheres` gave them when the
    /// gripper was built.
    #[getter]
    fn spheres<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let spheres = self.0.spheres().iter().copied();
        let spheres: Vec<Bound<'py, HandSphere>> = spheres
            .map(|sphere| Bound::new(py, HandSphere(sphere)))
            .collect::<PyResult<_>>()?;
        Ok(PyTuple::new(py, spheres)?.into_any())
    }

    /// The finger joints' values at which the pads stand `opening` apart (meters), as
    /// `Hold.locked`, `Place.open` and `Robot.relock` take them: each joint the calibration
    /// closes, between its closed value at the closed gap and its loaded value at the loaded gap,
    /// in proportion. An opening outside the two gaps is taken at the nearer.
    fn locked_at<'py>(&self, py: Python<'py>, opening: f32) -> PyResult<Bound<'py, PyAny>> {
        self.0.locked_at(opening).to_py(py)
    }

    /// How far apart the pads stand (meters) with the finger joints at `locked`, as `locked_at`
    /// relates them. A joint `locked` does not name stands as loaded.
    fn opening_of(&self, locked: &Bound<'_, PyAny>) -> PyResult<f64> {
        let locked = HashMap::<String, f32>::from_py(locked)?;
        Ok(field::shortest(self.0.opening_of(&locked)))
    }

    fn __repr__(&self) -> String {
        format!(
            "Gripper(hand={}, opening={}, closed_gap={}, capacity={}, friction={}, sliding={})",
            self.0.hand().0,
            self.0.opening(),
            self.0.closed_gap(),
            self.0.capacity(),
            self.0.friction(),
            if self.0.sliding() { "True" } else { "False" }
        )
    }
}

/// An outer bound on the poses of one hand.
#[pyclass(module = "batchplan", frozen)]
pub(crate) struct HandReach(batchplan::HandReach);

#[pymethods]
impl HandReach {
    /// Whether the requested pose lies beyond the arm even allowing IK's pose tolerances. For a
    /// tool's pose, see `excludes_at`.
    #[pyo3(signature = (target, options = None))]
    fn excludes(&self, target: &Pose, options: Option<&crate::ik::IkOptions>) -> bool {
        let defaults = batchplan::IkOptions::default();
        self.0
            .excludes(target.0, options.map_or(&defaults, |o| &o.0))
    }

    /// `excludes` where IK meets its tolerances at `tool`, a point in the hand's IK frame, as it
    /// does at a tool offset's position (`IkProblem.tool_offsets`): `target` is the IK frame's
    /// pose, for a tool's pose `tool_pose.mul_pose(offset.inverse())`.
    #[pyo3(signature = (target, tool, options = None))]
    fn excludes_at(
        &self,
        target: &Pose,
        tool: &Bound<'_, PyAny>,
        options: Option<&crate::ik::IkOptions>,
    ) -> PyResult<bool> {
        let defaults = batchplan::IkOptions::default();
        let options = options.map_or(&defaults, |o| &o.0);
        Ok(self.0.excludes_at(target.0, Vec3::from_py(tool)?, options))
    }
}

/// How well a robot's collision spheres fit its geometry, from `Robot.qualify`: a robot that loads
/// may still have spheres unfit to plan with, such as fingers inside spheres too large to grasp
/// small objects.
#[pyclass(module = "batchplan", frozen)]
pub(crate) struct Qualification(batchplan::Qualification, Cached);

#[pymethods]
impl Qualification {
    /// Every link with both geometry and spheres, in the robot's order.
    #[getter]
    fn links<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.1.get(py, || {
            let links = self.0.links.iter().cloned().map(LinkQualification);
            Ok(PyTuple::new(py, links)?.into_any())
        })
    }

    /// Per hand: how far its spheres reach past its IK frame along the frame's z axis (meters),
    /// as `Robot.tip` gives it.
    #[getter]
    fn tips<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.0.tips.iter().copied().map(field::shortest))
    }

    /// Per hand: which way its fingers point in its IK frame, a unit `(x, y, z)`, measured from
    /// the robot at its default configuration: from where the hand is fixed to the arm (its
    /// palm's origin) to the middle of its fingers' spheres. A hand whose frame keeps the
    /// convention `RobotOptions.ee_links` states, z out of the hand, has z as its largest part,
    /// positive (a hand with one moving jaw leans toward that jaw); one whose largest part is along
    /// another axis approaches its grasps, and measures its tip, along another axis than its
    /// fingers: give it a frame turned to fit (`RobotOptions.frames`). `None` for a hand
    /// without finger spheres.
    #[getter]
    fn finger_directions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let directions = self.0.finger_directions.iter().map(|d| d.to_py(py));
        PyTuple::new(py, directions.collect::<PyResult<Vec<_>>>()?)
    }

    /// Links with geometry and no mass, and links whose mass the description defines by a rule
    /// its loader does not follow: what to look at before `RobotOptions.torque`.
    #[getter]
    fn massless<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.0.massless)
    }

    /// Every pair of links the collision model never checks against each other, as
    /// `CollisionModel.ignored_pairs` orders them, each an `IgnoredPair` that says why: a contact
    /// between them goes unseen.
    #[getter]
    fn ignored<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let pairs = self.0.ignored.iter().cloned().map(IgnoredPair);
        PyTuple::new(py, pairs)
    }

    /// The budget the spheres were fitted within as the robot loaded, a `SphereBudget` that says
    /// whether it was given or derived from the robot (`SphereOptions.budget`); what it left each
    /// link is its `tolerance`. `None` where the options gave the collision model.
    #[getter]
    fn budget(&self) -> Option<SphereBudget> {
        self.0.budget.map(SphereBudget)
    }

    fn __repr__(&self) -> String {
        let budget = self
            .0
            .budget
            .map_or_else(|| "None".to_string(), |b| SphereBudget(b).__repr__());
        format!(
            "Qualification({} links, tips={:?}, finger_directions={:?}, budget={budget})",
            self.0.links.len(),
            self.0.tips,
            self.0.finger_directions
        )
    }
}

/// The budget a robot's spheres were fitted within (`Qualification.budget`).
#[pyclass(module = "batchplan", frozen)]
pub(crate) struct SphereBudget(batchplan::SphereBudget);

#[pymethods]
impl SphereBudget {
    /// Spheres for the whole robot, at most.
    #[getter]
    fn spheres(&self) -> usize {
        self.0.spheres
    }

    /// Whether it was derived from the robot, where `SphereOptions.budget` is `None`, rather than
    /// given.
    #[getter]
    fn derived(&self) -> bool {
        self.0.derived
    }

    fn __repr__(&self) -> String {
        let batchplan::SphereBudget {
            spheres, derived, ..
        } = self.0;
        let derived = if derived { "True" } else { "False" };
        format!("SphereBudget(spheres={spheres}, derived={derived})")
    }
}

/// A pair of links never checked against each other (`Qualification.ignored`).
#[pyclass(module = "batchplan", frozen)]
pub(crate) struct IgnoredPair(batchplan::IgnoredPair);

#[pymethods]
impl IgnoredPair {
    /// The two links' names, sorted.
    #[getter]
    fn links(&self) -> (String, String) {
        let [a, b] = self.0.links.clone();
        (a, b)
    }

    /// Why the pair is never checked, an `IgnoreReason`.
    #[getter]
    fn reason(&self) -> IgnoreReason {
        IgnoreReason::new(&self.0.reason)
    }

    /// What its meshes can do within the joint limits, a `PairMeshes`, where
    /// `qualify(pair_meshes=True)` asked, the pair is neither adjacent nor attached, and both links
    /// have geometry; else `None`.
    #[getter]
    fn meshes(&self) -> Option<PairMeshes> {
        self.0.meshes.as_ref().map(PairMeshes::new)
    }

    fn __repr__(&self) -> String {
        let batchplan::IgnoredPair {
            links,
            reason,
            meshes,
            ..
        } = &self.0;
        format!("IgnoredPair(links={links:?}, reason={reason:?}, meshes={meshes:?})")
    }
}

/// Why a pair of links is never checked (`IgnoredPair.reason`).
#[pyclass(module = "batchplan", frozen)]
pub(crate) enum IgnoreReason {
    /// A link and its nearest ancestor with geometry.
    Adjacent(),
    /// The SRDF (`RobotOptions.srdf`) disables it.
    Srdf(),
    /// The description excludes it: an MJCF `<contact><exclude>`.
    Excluded(),
    /// The collision model given with the options lists it.
    Model(),
    /// An attached object and the link it is attached to, or a link it may touch.
    Attached(),
    /// Their spheres overlap at the default configuration.
    OverlapAtDefault(),
    /// Their meshes never intersected in `samples` configurations drawn at random
    /// (`SphereOptions.self_collision_samples`).
    NeverColliding { samples: usize },
    /// A reason these bindings don't know yet, as batchplan describes it.
    Other { description: String },
}

impl IgnoreReason {
    fn new(reason: &batchplan::IgnoreReason) -> Self {
        use batchplan::IgnoreReason as R;
        match reason {
            R::Adjacent => Self::Adjacent(),
            R::Srdf => Self::Srdf(),
            R::Excluded => Self::Excluded(),
            R::Model => Self::Model(),
            R::Attached => Self::Attached(),
            R::OverlapAtDefault => Self::OverlapAtDefault(),
            R::NeverColliding { samples } => Self::NeverColliding { samples: *samples },
            other => Self::Other {
                description: format!("{other:?}"),
            },
        }
    }
}

/// What an ignored pair's meshes can do within the joint limits (`IgnoredPair.meshes`).
#[pyclass(module = "batchplan", frozen)]
pub(crate) enum PairMeshes {
    /// They cannot meet at any joint values within the limits, nor one lie inside the other, by
    /// branch and bound on their distance.
    Apart(),
    /// They meet, `depth` deep at the deepest found (meters): evidence, not a bound. Depth is how
    /// far any of one link's surface points, at most 3 mm apart and at most 6,000 a link, lies
    /// inside the other. The robot's checks can miss their contacts up to this deep.
    Meet { depth: f64 },
    /// Neither proven apart nor found meeting; `distance` is the least found (meters).
    Undecided { distance: f64 },
    /// An outcome these bindings don't know yet, as batchplan describes it.
    Other { description: String },
}

impl PairMeshes {
    fn new(meshes: &batchplan::PairMeshes) -> Self {
        use batchplan::PairMeshes as M;
        match meshes {
            M::Apart => Self::Apart(),
            M::Meet { depth } => Self::Meet {
                depth: field::shortest(*depth),
            },
            M::Undecided { distance } => Self::Undecided {
                distance: field::shortest(*distance),
            },
            other => Self::Other {
                description: format!("{other:?}"),
            },
        }
    }
}

/// How well one link's spheres fit its geometry (`Qualification.links`).
#[pyclass(module = "batchplan", frozen)]
pub(crate) struct LinkQualification(batchplan::LinkQualification);

#[pymethods]
impl LinkQualification {
    /// The link's name.
    #[getter]
    fn link(&self) -> &str {
        &self.0.link
    }

    /// How many collision spheres it has.
    #[getter]
    fn spheres(&self) -> usize {
        self.0.spheres
    }

    /// The tolerance its spheres were fitted to (meters): its own, where
    /// `RobotOptions.sphere_tolerances` names it, which the fit keeps; else
    /// `SphereOptions.tolerance` scaled up by what the budget left the links not named. `None`
    /// for spheres a collision model gave and an attached object's.
    #[getter]
    fn tolerance(&self) -> Option<f64> {
        self.0.tolerance.map(field::shortest)
    }

    /// How far its spheres reach beyond its geometry, at most (meters).
    #[getter]
    fn overhang(&self) -> f64 {
        field::shortest(self.0.overhang)
    }

    /// The share of its surface outside every sphere, from 0 to 1, on fresh samples: up to about
    /// 0.02 for fitted spheres, more where a hand-tuned model leaves gaps.
    #[getter]
    fn uncovered(&self) -> f64 {
        field::shortest(self.0.uncovered)
    }

    /// How far the farthest of that surface lies outside the spheres (meters), 0 where none does:
    /// how deep an obstacle can reach into the link unseen.
    #[getter]
    fn gap(&self) -> f64 {
        field::shortest(self.0.gap)
    }

    /// How thick its geometry is where thickest (meters): the largest sphere inside it, across. A
    /// link thinner than its overhang is mostly sphere.
    #[getter]
    fn thickness(&self) -> f64 {
        field::shortest(self.0.thickness)
    }

    fn __repr__(&self) -> String {
        let batchplan::LinkQualification {
            link,
            spheres,
            tolerance,
            overhang,
            uncovered,
            gap,
            thickness,
            ..
        } = &self.0;
        let tolerance = tolerance.map_or("None".to_string(), |t| t.to_string());
        format!(
            "LinkQualification(link={link:?}, spheres={spheres}, tolerance={tolerance}, \
             overhang={overhang}, uncovered={uncovered}, gap={gap}, thickness={thickness})"
        )
    }
}

/// A robot's kinematic tree and collision spheres, from URDF or MJCF. Immutable once loaded.
#[pyclass(module = "batchplan", frozen)]
pub(crate) struct Robot(pub(crate) batchplan::Robot);

#[pymethods]
impl Robot {
    /// Loads a URDF or MJCF file. Collision spheres are fitted unless `options.collision_model`
    /// gives them.
    #[staticmethod]
    #[pyo3(signature = (path, options = None))]
    fn load(py: Python<'_>, path: PathBuf, options: Option<&RobotOptions>) -> PyResult<Self> {
        let options = options.map_or_else(batchplan::RobotOptions::default, |o| o.0.clone());
        py.detach(|| batchplan::Robot::load(path, &options))
            .or_raise()
            .map(Self)
    }

    /// A robot made of several descriptions, such as two arms at a table: each part's link and
    /// joint names get its prefix, its root link is fixed at its base, and the parts hang from one
    /// root link, `world`. The options name links and joints with their prefixes; give each arm's
    /// hand in `ee_links`.
    #[staticmethod]
    #[pyo3(signature = (parts, options = None))]
    fn assemble(
        py: Python<'_>,
        parts: &Bound<'_, PyAny>,
        options: Option<&RobotOptions>,
    ) -> PyResult<Self> {
        let parts = Vec::<batchplan::Part>::from_py(parts)?;
        let options = options.map_or_else(batchplan::RobotOptions::default, |o| o.0.clone());
        py.detach(|| batchplan::Robot::assemble(&parts, &options))
            .or_raise()
            .map(Self)
    }

    /// The descriptions the robot was loaded from: one for `Robot.load`, its parts for
    /// `Robot.assemble`.
    #[getter]
    fn parts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.0.parts().to_vec().to_py(py)
    }

    /// A robot from a URDF's text, as ROS publishes it on `/robot_description`.
    #[staticmethod]
    #[pyo3(signature = (urdf, options = None))]
    fn from_urdf(py: Python<'_>, urdf: &str, options: Option<&RobotOptions>) -> PyResult<Self> {
        let options = options.map_or_else(batchplan::RobotOptions::default, |o| o.0.clone());
        py.detach(|| batchplan::Robot::from_urdf(urdf, &options))
            .or_raise()
            .map(Self)
    }

    /// The robot name from its description.
    #[getter]
    fn name(&self) -> &str {
        self.0.name()
    }

    /// The number of actuated joints: the length of every configuration.
    #[getter]
    fn dof(&self) -> usize {
        self.0.dof()
    }

    /// The actuated joints' names, in the order configurations hold them.
    #[getter]
    fn joint_names<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.0.joint_names().to_vec().to_py(py)
    }

    /// Every link of the robot, by name, in tree order.
    #[getter]
    fn link_names<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let names: Vec<String> = self.0.link_names().into_iter().map(String::from).collect();
        names.to_py(py)
    }

    /// Each joint's lower position limit (radians, or meters for prismatic joints).
    #[getter]
    fn lower<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.0.lower().to_vec().to_py(py)
    }

    /// Each joint's upper position limit.
    #[getter]
    fn upper<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.0.upper().to_vec().to_py(py)
    }

    /// Which joints are continuous: they turn without limit and their values wrap every 2π. For
    /// them, `lower` and `upper` give the turn (−π to π) that seeds and samples come from, not
    /// limits.
    #[getter]
    fn continuous<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        field::array(py, self.0.continuous(), &[self.0.dof()])
    }

    /// The configuration plans start from by default and IK's first seed starts at.
    #[getter]
    fn default_q<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.0.default_q().to_vec().to_py(py)
    }

    /// Each joint's velocity limit (per second), with `RobotOptions.velocity_scale` applied.
    #[getter]
    fn max_velocity<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.0.max_velocity().to_vec().to_py(py)
    }

    /// Each joint's acceleration limit, with `RobotOptions.acceleration_scale` applied.
    #[getter]
    fn max_acceleration<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.0.max_acceleration().to_vec().to_py(py)
    }

    /// Each joint's jerk limit, with `RobotOptions.jerk_scale` applied.
    #[getter]
    fn max_jerk<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.0.max_jerk().to_vec().to_py(py)
    }

    /// The collision spheres in use, generated or as given.
    #[getter]
    fn collision_model(&self) -> CollisionModel {
        CollisionModel(self.0.collision_model().clone())
    }

    /// The number of hands: IK target frames (`RobotOptions.ee_links`).
    #[getter]
    fn hands(&self) -> usize {
        self.0.hands()
    }

    /// How far from the origin of its frame the robot reaches (meters): a bound on its collision
    /// spheres' farthest points over every configuration within the joint limits.
    #[getter]
    fn reach(&self) -> f64 {
        field::shortest(self.0.reach())
    }

    /// An outer bound on this hand's poses, or None for a chain without a certificate.
    #[pyo3(signature = (hand = 0))]
    fn hand_reach(&self, hand: usize) -> PyResult<Option<HandReach>> {
        self.check_hand(hand)?;
        Ok(self.0.hand_reach(batchplan::Hand(hand)).map(HandReach))
    }

    /// Why configuration `q` breaks `constraints` (`HandConstraint`s), if it does: the
    /// constraint, the bound and by how much, in words; `None` where it keeps them. Bounds below
    /// IK's precision count as `plan` counts them, so this is the test a plan's start and goals
    /// must pass. Raises `InputError` for constraints the robot can't keep, as `plan` refuses
    /// them, or a `q` without one finite value per joint.
    fn breach(
        &self,
        constraints: &Bound<'_, PyAny>,
        q: &Bound<'_, PyAny>,
    ) -> PyResult<Option<String>> {
        let constraints = Vec::<batchplan::HandConstraint>::from_py(constraints)?;
        let q = Vec::<f32>::from_py(q)?;
        self.0.breach(&constraints, &q).or_raise()
    }

    /// World pose of hand `hand`'s IK target frame at configuration `q`.
    #[pyo3(signature = (q, hand = 0))]
    fn ee_pose(&self, q: &Bound<'_, PyAny>, hand: usize) -> PyResult<Pose> {
        let q = self.configuration(q)?;
        self.check_hand(hand)?;
        Ok(Pose(self.0.ee_pose(&q, batchplan::Hand(hand))))
    }

    /// World pose of the named link at configuration `q`, or `None` if the robot has no such
    /// link.
    fn link_pose(&self, q: &Bound<'_, PyAny>, link: &str) -> PyResult<Option<Pose>> {
        let q = self.configuration(q)?;
        Ok(self.0.link_pose(&q, link).map(Pose))
    }

    /// The joints that move hand `hand`, root first: the actuated joints of its chain (a mimic
    /// joint counts as its leader).
    fn hand_joints<'py>(&self, py: Python<'py>, hand: usize) -> PyResult<Bound<'py, PyAny>> {
        self.check_hand(hand)?;
        self.0.hand_joints(batchplan::Hand(hand)).to_py(py)
    }

    /// Names of the links of hand `hand`, for `Touch`: the first link at or above its frame that
    /// has collision spheres and every link below that one, its fingers and any object it holds.
    /// Links, not bodies: an MJCF body whose joint sits off its origin, or that has several
    /// joints, loads as a link named `body/joint` for each such joint, without geometry, then the
    /// body's own; those names are no MuJoCo body's.
    fn hand_links<'py>(&self, py: Python<'py>, hand: usize) -> PyResult<Bound<'py, PyAny>> {
        self.check_hand(hand)?;
        let links: Vec<String> = self
            .0
            .hand_links(batchplan::Hand(hand))
            .into_iter()
            .map(String::from)
            .collect();
        links.to_py(py)
    }

    /// Names of the links hand `hand` grips with: those `RobotOptions.finger_links` names for it,
    /// or else its links below the palm that have collision spheres. Empty for a hand with none,
    /// such as a suction cup or a bare flange.
    fn finger_links<'py>(&self, py: Python<'py>, hand: usize) -> PyResult<Bound<'py, PyAny>> {
        self.check_hand(hand)?;
        let links: Vec<String> = self
            .0
            .finger_links(batchplan::Hand(hand))
            .into_iter()
            .map(String::from)
            .collect();
        links.to_py(py)
    }

    /// The name of hand `hand`'s IK frame: the link `RobotOptions.ee_links` names for it, with its
    /// part's prefix on a robot made of parts, as `link_pose` takes it.
    fn ee_link(&self, hand: usize) -> PyResult<String> {
        self.check_hand(hand)?;
        Ok(self.0.ee_link(batchplan::Hand(hand)).to_string())
    }

    /// Names of the links on the way to hand `hand`'s IK frame that a joint of their own moves,
    /// root first, as `link_pose` takes them; `hand_joints` lists the joints that move them. The
    /// first is the link the root-most of those joints moves: an arm's shoulder where the arm
    /// stands on a fixed base, but a torso the hands share, or a mobile base, where a joint moves
    /// those.
    fn hand_chain<'py>(&self, py: Python<'py>, hand: usize) -> PyResult<Bound<'py, PyAny>> {
        self.check_hand(hand)?;
        let links: Vec<String> = self
            .0
            .hand_chain(batchplan::Hand(hand))
            .into_iter()
            .map(String::from)
            .collect();
        links.to_py(py)
    }

    /// Joint `joint`'s position limits, `(lower, upper)`: `lower` and `upper`, but unbounded for a
    /// continuous joint, which turns without limit. What a configuration is checked and clamped
    /// against.
    fn bounds(&self, joint: usize) -> PyResult<(f64, f64)> {
        if joint >= self.0.dof() {
            return Err(InputError::new_err(format!(
                "joint {joint} out of range: the robot has {}",
                self.0.dof()
            )));
        }
        let [lower, upper] = self.0.bounds(joint);
        Ok((field::shortest(lower), field::shortest(upper)))
    }

    /// Whether every joint of `q` is within its `bounds`: any value of a continuous joint is.
    fn within(&self, q: &Bound<'_, PyAny>) -> PyResult<bool> {
        Ok(self.0.within(&self.configuration(q)?))
    }

    /// How far hand `hand`'s spheres reach past its IK frame along the frame's z axis at the
    /// default configuration (meters): how much deeper than a grasp the fingertips go, as a
    /// shape's grasps (`grasps`) take it. Negative where every sphere stays short of the frame.
    /// Along z, as a hand's frame points out of the hand (`RobotOptions.ee_links`): for a frame
    /// whose fingers point another way (`Qualification.finger_directions`) it measures something
    /// else, until a frame turned to fit stands in (`RobotOptions.frames`).
    fn tip(&self, hand: usize) -> PyResult<f64> {
        self.check_hand(hand)?;
        Ok(field::shortest(self.0.tip(batchplan::Hand(hand))))
    }

    /// Hand `hand` as a parallel-jaw gripper with the widths, finger joints and friction a
    /// caller measured of it, for every call that grasps with it. A calibration that contradicts
    /// itself or the model raises `InputError`; `Gripper.sliding` says whether its jaws slide.
    /// Its `closed` joints may be ones the collision model was fitted with locked: a hold at
    /// another opening than the loaded one relocks them, which `Robot.relock` then refuses.
    fn gripper(&self, hand: usize, calibration: &GripperCalibration) -> PyResult<Gripper> {
        self.0
            .gripper(batchplan::Hand(hand), &calibration.0)
            .or_raise()
            .map(Gripper)
    }

    /// Hand `hand`'s collision spheres at the default configuration, in its IK frame: its palm's
    /// and its fingers', as the locked joints hold them, and those of any object it holds.
    /// Placed by a pose of the frame, they are the hand there, whatever the arm does.
    fn hand_spheres<'py>(&self, py: Python<'py>, hand: usize) -> PyResult<Bound<'py, PyAny>> {
        self.check_hand(hand)?;
        let spheres = self.0.hand_spheres(batchplan::Hand(hand)).into_iter();
        let spheres: Vec<Bound<'py, HandSphere>> = spheres
            .map(|sphere| Bound::new(py, HandSphere(sphere)))
            .collect::<PyResult<_>>()?;
        Ok(pyo3::types::PyTuple::new(py, spheres)?.into_any())
    }

    /// Every collision sphere at configuration `q`, in the robot's frame, `(n, 4)` as
    /// `x, y, z, radius`, link by link: what the world is checked against. Within a link of more
    /// than 64 spheres they come in the order of its clusters, not `collision_model`'s: do not pair
    /// the two by index.
    fn spheres<'py>(&self, py: Python<'py>, q: &Bound<'_, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let q = self.configuration(q)?;
        self.0.spheres(&q).to_py(py)
    }

    /// The robot holding `object`, fixed to one of its links: its spheres fitted to the object's
    /// shapes and checked as part of the robot. Make a device for it with `Device.with_robot`, so
    /// the uploaded worlds keep working.
    fn attach(&self, py: Python<'_>, object: &crate::held::AttachedObject) -> PyResult<Self> {
        py.detach(|| self.0.attach(&object.0)).or_raise().map(Self)
    }

    /// How well the collision spheres fit the robot's geometry, link by link, how far each hand's
    /// spheres reach past its IK frame, which way its fingers point in it, and the pairs of links
    /// never checked and why: what to check before planning with a new robot or a hand-tuned
    /// collision model. Measured against the geometry the spheres are fitted to. It reads the mesh
    /// files, so it takes about as long as fitting, and `pair_meshes` (off by default) seconds
    /// more: for each ignored pair but adjacent links and attached objects, what its meshes can do
    /// (`IgnoredPair.meshes`). Raises `LoadError` where a mesh cannot be read.
    #[pyo3(signature = (pair_meshes = false))]
    fn qualify(&self, py: Python<'_>, pair_meshes: bool) -> PyResult<Qualification> {
        let qualified = py.detach(|| self.0.qualify(pair_meshes)).or_raise()?;
        Ok(Qualification(qualified, Cached::default()))
    }

    /// The robot without the attached object named `name`.
    fn detach(&self, name: &str) -> PyResult<Self> {
        self.0.detach(name).or_raise().map(Self)
    }

    /// The robot with joints it locked at load held at new values, as a torso that moved: by
    /// name, each one it locked.
    fn relock(&self, joints: &Bound<'_, PyAny>) -> PyResult<Self> {
        let joints = HashMap::<String, f32>::from_py(joints)?;
        self.0.relock(&joints).or_raise().map(Self)
    }

    fn __repr__(&self) -> String {
        format!("Robot(name={:?}, dof={})", self.0.name(), self.0.dof())
    }

    /// Each joint's `(least, greatest)` torque (force, for a prismatic joint), N m or N:
    /// infinite where there is none.
    #[getter]
    fn torque_limits(&self) -> Vec<(f64, f64)> {
        let limits = self.0.torque_limits().iter();
        limits
            .map(|&[lo, hi]| (field::shortest(lo), field::shortest(hi)))
            .collect()
    }

    /// The torques that move the robot through `state` (a `JointState`) under the gravity of
    /// `RobotOptions.torque`: its inverse dynamics, with each joint's armature.
    fn torque<'py>(&self, py: Python<'py>, state: &JointState) -> PyResult<Bound<'py, PyAny>> {
        self.0.torque(&state.0).or_raise()?.to_py(py)
    }
}

impl Robot {
    /// `q` as floats, checked to have one per joint.
    fn configuration(&self, q: &Bound<'_, PyAny>) -> PyResult<Vec<f32>> {
        field::floats_of(q, self.0.dof(), "a configuration")
    }

    fn check_hand(&self, hand: usize) -> PyResult<()> {
        if hand < self.0.hands() {
            Ok(())
        } else {
            Err(InputError::new_err(format!(
                "hand {hand} out of range: the robot has {}",
                self.0.hands()
            )))
        }
    }
}
