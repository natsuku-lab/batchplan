//! Picking objects up, setting them down and turning them, each a whole task in one call.

use std::collections::HashMap;

use batchplan::glam::Vec3;
use pyo3::IntoPyObjectExt;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::device::{Device, Worlds};
use crate::error::OrRaise;
use crate::field::{self, Field, tuple_field, value_class};
use crate::held::Held;
use crate::robot::{Gripper, Robot};
use crate::timing::Trajectory;
use crate::world::{Obstacle, Pose, World};

value_class! {
    /// How `grasps` proposes grasps of a box, ball, cylinder or capsule for a parallel gripper,
    /// which gives the widths: a grasp closes across at most its capacity, and the open fingers
    /// stand its loaded gap apart.
    ShapeGraspOptions(batchplan::ShapeGraspOptions) {
        /// How far in from the object's surface the IK frame holds it (meters): 2 cm. Above a
        /// `floor`, a grasp from above may hold it less deep, its frame even outside the object.
        depth: f32,
        /// Grasps spread around a round object's axis: 8.
        turns: usize,
        /// A height the hand's frame and its open fingers stay above, in the frame the object is
        /// placed in (meters): the top of the table it stands on, and room to spare. The fingers
        /// reach past the frame as far as the hand's spheres do (`Gripper.tip`). A grasp from
        /// above that would take them lower holds the object less deep, and one that leaves less
        /// than 1 cm of the fingers in it is left out (an object whose top is less than that over
        /// the floor has no grasp from above), as are grasps from the side whose lower finger
        /// would be under the floor, and grasps from below: tilted up so far that the hand behind
        /// the frame, as far back as its spheres reach, would drop past the room the frame and the
        /// open fingertips keep over the floor. `None` for no floor.
        floor: Option<f32>,
        /// How far toward the ends a grasp holds the object, along the side the fingers close on
        /// rather than across, as a fraction of half that side, in [0, 1): 0, the middle. Above
        /// 0, each grasp comes once toward each end; a hand that will pass the object to another
        /// (`handover`) holds it toward one end, as 0.75.
        along: f32,
        /// How far each grasp is turned about its closing line, the hand's y axis through its
        /// frame, from square to the side it faces (radians), in [0, pi/2): 0, square. Above 0,
        /// each grasp comes once turned each way instead, its frame and closing line where the
        /// square grasp has them, as deep as it would hold with no floor: first by `tilt`, which
        /// turns the hand's z axis toward the square grasp's x axis, then by `-tilt`. A side grasp
        /// of an upright mug comes pitched down and pitched up, for an arm that reaches a low
        /// object only pitched. Over a `floor`, a turned grasp is kept by the square grasps'
        /// rules but never drawn back to a shallower depth, and the overlap is not asked of it.
        tilt: f32,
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
    /// How `pick`, `place`, `handover` and `articulate` solve, follow, plan and time their steps.
    TaskOptions(batchplan::TaskOptions) {
        /// IK at each grasp or release.
        ik: batchplan::IkOptions,
        /// The planned paths from the start.
        plan: batchplan::PlanOptions,
        /// The hand's speed cap on the straight moves (m/s): 10 cm/s. `None` leaves it uncapped,
        /// the moves as fast as the joints' limits allow.
        tool_speed: Option<f32>,
        /// Where the cap holds (m): within this distance of the hand's position at the grasp or
        /// release, which the move in ends at and the move away starts from, the rest of each
        /// move as fast as the joints' limits allow (`HandSpeed.near`). `None`: along all of both.
        tool_speed_near: Option<f32>,
        /// How much of each straight move a candidate must make, in (0, 1]: 1, all of it. Less
        /// lets an obstacle shorten the move in or away rather than stop the candidate; a move
        /// stopped short for any other reason still stops it.
        min_fraction: f32,
    }
    methods {
        #[new]
        #[pyo3(signature = (**changes))]
        fn new(changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
            Ok(Self(Self::changed(Default::default(), changes)?))
        }

        /// Validates the options of the task and all its solver stages.
        fn check(&self) -> PyResult<()> {
            self.0.check().or_raise()
        }
    }
}

value_class! {
    /// The full shape to carry and the other obstacles that leave when one part is picked up.
    PickBody(batchplan::PickBody) {
        /// The whole body's collision shape, at its pose in the world.
        shape: batchplan::Obstacle,
        /// The other obstacle indices that depart with the contact part, each given once.
        other_parts: Vec<batchplan::ObstacleId>,
    }
    methods {
        #[new]
        #[pyo3(signature = (shape, other_parts))]
        fn new(shape: &Obstacle, other_parts: Vec<usize>) -> Self {
            let other_parts = other_parts.into_iter().map(batchplan::ObstacleId).collect();
            Self(batchplan::PickBody { shape: shape.0.clone(), other_parts })
        }
    }
}

value_class! {
    /// One way a hand may hold what it grips, as a pick, a turn or a pull tries it. Where a task
    /// takes holds, a `Pose` is one with the fingers as loaded, at cost 0.
    Hold(batchplan::Hold) or batchplan::Pose {
        /// The hand's IK frame, in the object's frame (its center and rotation).
        pose: batchplan::Pose,
        /// Joints the robot was loaded with locked, at the values they keep through the task by
        /// this hold, as `Robot.relock` takes them (`Gripper.locked_at` gives the fingers'): the
        /// fingers opened only as far as the grasp has room for. A call's holds are grouped by
        /// these; each plan's `held` starts with its hold's. Empty: as loaded.
        locked: HashMap<String, f32>,
        /// What the caller holds against this hold, in any unit: 0. A task's plans come least cost
        /// first, the quickest among equals; the holds are tried in their order as given.
        cost: f32,
    }
    methods {
        /// The hand at `pose`, the fingers as loaded, at cost 0, but for what `changes` names.
        #[new]
        #[pyo3(signature = (pose, **changes))]
        fn new(pose: &Pose, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
            Ok(Self(Self::changed(batchplan::Hold::from(pose.0), changes)?))
        }

        /// The hand at `pose` with `gripper`'s pads `opening` apart (meters), at cost 0, as
        /// Rust's `Hold::new`: the fingers as loaded where that is the loaded gap or more (an
        /// empty `locked`, which keeps a pick of such holds as one of poses), else locked there
        /// (`Gripper.locked_at`).
        #[staticmethod]
        fn at_opening(pose: &Pose, opening: f32, gripper: &Gripper) -> Self {
            Self(batchplan::Hold::new(pose.0, opening, &gripper.0))
        }
    }
}

value_class! {
    /// One place a hand may let go of what it holds, as a place tries it. Where a place takes
    /// releases, a `Pose` is one that sets the object down there, at cost 0.
    Release(batchplan::Release) or batchplan::Pose {
        /// The object's frame where the hand lets go of it.
        pose: batchplan::Pose,
        /// How far the object drops once let go, in meters along world -z, to where it is
        /// expected to rest at the same attitude: 0, set down there. The move away is checked
        /// against the object through that drop (`Placed.falling`).
        drop: f32,
        /// What the caller holds against this release, as `Hold.cost`: 0.
        cost: f32,
    }
    methods {
        /// The object set down at `pose`, at cost 0, but for what `changes` names.
        #[new]
        #[pyo3(signature = (pose, **changes))]
        fn new(pose: &Pose, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
            Ok(Self(Self::changed(batchplan::Release::from(pose.0), changes)?))
        }

        /// Rust's `Release::from`: from a `Rest`, the object set down where it rests, and from a
        /// `Fall`, let go there to drop as it does, each at its cost; from a `Pose`, set down
        /// there at cost 0.
        #[staticmethod]
        fn from_(source: &Bound<'_, PyAny>) -> PyResult<Self> {
            if let Ok(rest) = source.cast::<crate::rest::Rest>() {
                return Ok(Self(batchplan::Release::from(&rest.get().0)));
            }
            if let Ok(fall) = source.cast::<crate::rest::Fall>() {
                return Ok(Self(batchplan::Release::from(&fall.get().0)));
            }
            Ok(Self(batchplan::Release::from(batchplan::Pose::from_py(source)?)))
        }
    }
}

tuple_field!(batchplan::Hold, batchplan::Release);

value_class! {
    /// A second hand's grasps of what a pick's hand picks up (`Pick.also`).
    HandGrasps(batchplan::HandGrasps) {
        /// The hand: another of the robot's than the pick's.
        hand: batchplan::Hand,
        /// Its ways of holding the object (`Hold`s, or poses held with the fingers as loaded),
        /// as `Pick.grasps` are, in the same frame: one for each of them, entry by entry.
        grasps: Vec<batchplan::Hold>,
    }
    methods {
        #[new]
        fn new(hand: usize, grasps: &Bound<'_, PyAny>) -> PyResult<Self> {
            let grasps = Vec::<batchplan::Hold>::from_py(grasps)?;
            Ok(Self(batchplan::HandGrasps { hand: batchplan::Hand(hand), grasps }))
        }
    }
}

value_class! {
    /// A hand picking up one obstacle of its world.
    Pick(batchplan::Pick) {
        /// The world's index in the batch: the one the hand grasps and moves in in, and every
        /// other step's unless that names its own.
        world: batchplan::WorldId,
        /// The world the start is checked and the transit planned in, where it is another: as
        /// many obstacles as `world` has, in its order, shaped or touched otherwise.
        transit_world: Option<batchplan::WorldId>,
        /// The world the object is lifted in, where it is another, likewise.
        depart_world: Option<batchplan::WorldId>,
        /// Where the robot starts, at rest.
        start: Vec<f32>,
        /// Whether the path from the start to where the move in begins is planned: `True`.
        /// Without it the plans hold the two straight moves alone (`TaskPlan.begin` is where a
        /// way to them ends), and the start, which is not checked for collision, only says which
        /// solution of a grasp is nearest and where the joints other hands move wait.
        transit: bool,
        /// The hand that picks it up.
        hand: batchplan::Hand,
        /// The contact obstacle, by index. Grasps are expressed in its frame.
        object: batchplan::ObstacleId,
        /// The whole body carried when the fingers grasp a part of it.
        body: Option<batchplan::PickBody>,
        /// The object's other shapes, by index, as `World.named` finds a body's: the fingers may
        /// touch them as they may `object`, they leave with it, and the hold has them as they are
        /// (`Held.parts`). Empty: none.
        parts: Vec<batchplan::ObstacleId>,
        /// Ways of holding the object (`Hold`s, or poses held with the fingers as loaded), each
        /// in the object's frame (its center and rotation); any one will do. `grasps` proposes
        /// poses for a box, ball, cylinder or capsule.
        grasps: Vec<batchplan::Hold>,
        /// A second hand that takes hold of the object with `hand`, by grasps of its own in the
        /// same frame (`HandGrasps`): `None`, `hand` picks it up alone. The two lists go together
        /// entry by entry, candidate `k` the pair of `grasps[k]` and `also.grasps[k]`, its cost
        /// the sum and its locked joints both holds'; `held` names the second hand in
        /// `Held.also`.
        also: Option<batchplan::HandGrasps>,
        /// How far back along its own z axis the hand begins to move in to a grasp (meters).
        approach: f32,
        /// Where the hand takes the object once it holds it, in the world's frame (meters).
        lift: Vec3,
        /// Obstacles the object rests on, by index: it may touch them as it leaves.
        support: Vec<batchplan::ObstacleId>,
        /// Where the hands must stay along the transit. The start must keep them; a grasp whose
        /// move in begins where they break stops at the transit. A task without its transit has
        /// no use for them.
        constraints: Vec<batchplan::HandConstraint>,
        /// How many plans will do: `None`, every grasp is tried. With a count, the grasps are
        /// tried in their order, a few at a time, until that many have got through, and the
        /// plans are the first that many in the grasps' order, least cost first and the quickest
        /// among equals.
        enough: Option<usize>,
        /// What it picks weighs (`Inertial`), in the frame of the shape it lifts, for a robot that
        /// keeps torque limits: the move away carries it, and the plan's hold gives it as
        /// `Held.payload`. `None`: it weighs nothing.
        payload: Option<batchplan::Inertial>,
        /// What other hands hold through the task (`Held`s, as a problem's `holding`), each
        /// checked as part of the robot: empty, nothing. Tasks of a call that hold alike run as a
        /// batch of their own.
        holding: Vec<batchplan::Held>,
    }
    methods {
        /// The world for executing the lift with the returned hold attached.
        fn lift_world(&self, departure: &World) -> PyResult<World> {
            self.0.lift_world(&departure.world).map(World::built).or_raise()
        }

        /// Hand 0 picks up `object` of world `world` from `start` by any of `grasps`, moving in
        /// 10 cm along the hand's z axis and lifting the object 10 cm, off nothing it rests on.
        #[new]
        #[pyo3(signature = (world, start, object, grasps, **changes))]
        fn new(
            world: usize,
            start: &Bound<'_, PyAny>,
            object: usize,
            grasps: &Bound<'_, PyAny>,
            changes: Option<&Bound<'_, PyDict>>,
        ) -> PyResult<Self> {
            let pick = batchplan::Pick {
                world: batchplan::WorldId(world),
                ..batchplan::Pick::new(
                    Vec::<f32>::from_py(start)?,
                    batchplan::ObstacleId(object),
                    Vec::<batchplan::Hold>::from_py(grasps)?,
                )
            };
            Ok(Self(Self::changed(pick, changes)?))
        }
    }
}

value_class! {
    /// A hand setting down the object it holds.
    Place(batchplan::Place) {
        /// The world's index in the batch: the one the hand moves in in to where it lets go, and
        /// every other step's unless that names its own. The held object is not one of its
        /// obstacles.
        world: batchplan::WorldId,
        /// The world the start is checked and the transit planned in, where it is another: as
        /// many obstacles as `world` has, in its order, shaped or touched otherwise.
        transit_world: Option<batchplan::WorldId>,
        /// The world the hand backs off in, where it is another, likewise.
        depart_world: Option<batchplan::WorldId>,
        /// Where the robot starts, at rest, holding the object.
        start: Vec<f32>,
        /// Whether the path from the start to where the move in begins is planned: `True`.
        /// Without it the plans hold the two straight moves alone (`TaskPlan.begin` is where a
        /// way to them ends), and the start, which is not checked for collision, only says which
        /// solution of a release is nearest and where the joints other hands move wait, unless
        /// `idle` says so.
        transit: bool,
        /// Where the joints only other hands move go on the transit, as a configuration of which
        /// only those joints count: another arm going home while this one carries the object.
        /// `None` keeps them where `start` has them. Where two hands hold the object, only the
        /// joints neither moves count.
        idle: Option<Vec<f32>>,
        /// What the hand holds, and how: a pick's `TaskPlan.effect`. Where another hand holds it
        /// too (`Held.also`, one other), the start has both at their grasps and they set it down
        /// together: the lower keeps the other at its grasp, both grippers open, and each hand
        /// backs off in turn.
        held: batchplan::Held,
        /// Where to let go of the object (`Release`s, or poses to set it down at); any one will
        /// do. `place_poses` gives an object's symmetric turns at one spot.
        releases: Vec<batchplan::Release>,
        /// How the hand moves in to where it lets go, in the world's frame (meters).
        lower: Vec3,
        /// How far back along its own z axis the hand moves once it lets go (meters).
        retreat: f32,
        /// Values the fingers may open to where the hand lets go, each as `Held.locked` names
        /// them, in the order preferred: a release lets go at the first with which the hand, where
        /// it lets go and on its move away, is clear, and its plan says which
        /// (`Placed.opening`). The release is then solved with the fingers where they hold the
        /// object, not where the robot was loaded with them. Joints an opening does not name are
        /// as loaded. Empty: the hand opens to where the robot was loaded with them.
        open: Vec<HashMap<String, f32>>,
        /// How many plans will do: `None`, every release is tried. With a count, the releases are
        /// tried in their order, a few at a time, until that many have got through, and the plans
        /// are the first that many in the releases' order, least cost first and the quickest
        /// among equals.
        enough: Option<usize>,
        /// Obstacles the object is set on, by index: it may touch them as it arrives.
        support: Vec<batchplan::ObstacleId>,
        /// What other hands hold that the object is set on or into: their `Held`, where `start`
        /// has it, on a device without it too. The object may touch it where it arrives and
        /// where it lies, not on the transit, and every joint that moves a hand that holds it
        /// stays where `start` has it through the whole place. `None`: set on nothing a hand
        /// holds.
        onto: Option<batchplan::Held>,
        /// Where the hands must stay along the transit, as a cup carried upright. The start must
        /// keep them; a pose whose move in begins where they break stops at the transit. A task
        /// without its transit has no use for them.
        constraints: Vec<batchplan::HandConstraint>,
        /// What other hands hold through the task (`Held`s, as a problem's `holding`), each
        /// checked as part of the robot: empty, nothing. Tasks of a call that hold alike run as a
        /// batch of their own.
        holding: Vec<batchplan::Held>,
    }
    methods {
        /// Sets `held` down from `start` at any of `releases` in world `world`, lowering it the
        /// last 10 cm and backing off 10 cm along the hand's z axis, onto nothing.
        #[new]
        #[pyo3(signature = (world, start, held, releases, **changes))]
        fn new(
            world: usize,
            start: &Bound<'_, PyAny>,
            held: &Held,
            releases: &Bound<'_, PyAny>,
            changes: Option<&Bound<'_, PyDict>>,
        ) -> PyResult<Self> {
            let place = batchplan::Place {
                world: batchplan::WorldId(world),
                ..batchplan::Place::new(
                    Vec::<f32>::from_py(start)?,
                    held.0.clone(),
                    Vec::<batchplan::Release>::from_py(releases)?,
                )
            };
            Ok(Self(Self::changed(place, changes)?))
        }
    }
}

value_class! {
    /// How `handover_poses` proposes meetings.
    MeetingOptions(batchplan::MeetingOptions) {
        /// Angles the giver's hand points from straight down toward the taker's side (radians),
        /// for meetings that turn the object as well: none by default. With a quarter turn the
        /// hands meet side on, each reaching in level from its own side, where the meetings that
        /// keep the object's tilt have the giver's hand straight down after a pick from above
        /// and the taker's straight up under it. For each angle, at every position, the giver's
        /// hand comes at eight turns about its own z axis. These meetings come after the ones
        /// that keep the tilt.
        tilts: Vec<f32>,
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
    /// One hand passing the object it holds to another hand of the same robot.
    Handover(batchplan::Handover) {
        /// The world's index in the batch. The held object is not one of its obstacles.
        world: batchplan::WorldId,
        /// Where the robot starts, at rest, the giving hand holding the object.
        start: Vec<f32>,
        /// What the giving hand holds, and how: a pick's `TaskPlan.effect`.
        held: batchplan::Held,
        /// The hand that takes it.
        to: batchplan::Hand,
        /// Poses of the object's frame where it changes hands, in the robot's frame; any one will
        /// do. `handover_poses` proposes some where both arms reach.
        meetings: Vec<batchplan::Pose>,
        /// Poses of the taking hand's IK frame that grasp the object, in the object's frame.
        /// `handover_grasps` turns the giver's grasp to the object's other end.
        grasps: Vec<batchplan::Pose>,
        /// How far back along its own z axis the taking hand begins to move in (meters).
        approach: f32,
        /// How far back along its own z axis the giving hand moves once it lets go (meters).
        retreat: f32,
        /// Where the hands must stay on the way to the meeting (`HandConstraint`).
        constraints: Vec<batchplan::HandConstraint>,
        /// What other hands hold through the task (`Held`s, as a problem's `holding`), each
        /// checked as part of the robot: empty, nothing. Tasks of a call that hold alike run as a
        /// batch of their own.
        holding: Vec<batchplan::Held>,
    }
    methods {
        /// `held` passed from its hand to hand `to` from `start` in world `world`: at the meetings
        /// `handover_poses` proposes, by the grasps `handover_grasps` gives, the taker moving in
        /// 10 cm and the giver backing off 10 cm, each along its z axis.
        #[new]
        #[pyo3(signature = (robot, world, start, held, to, **changes))]
        fn new(
            robot: &Robot,
            world: usize,
            start: &Bound<'_, PyAny>,
            held: &Held,
            to: usize,
            changes: Option<&Bound<'_, PyDict>>,
        ) -> PyResult<Self> {
            let handover = batchplan::Handover {
                world: batchplan::WorldId(world),
                ..batchplan::Handover::new(
                    &robot.0,
                    Vec::<f32>::from_py(start)?,
                    held.0.clone(),
                    batchplan::Hand(to),
                )
            };
            Ok(Self(Self::changed(handover, changes)?))
        }
    }
}

value_class! {
    /// A hand moving one obstacle of its world on a joint by a grasp of it: turning it about a
    /// line, as a knob, a cap, a lever or a valve's wheel turns, or drawing it along one, as a
    /// drawer's handle draws (`Stroke`).
    Articulate(batchplan::Articulate) {
        /// The world's index in the batch: the one the hand grips, moves the object and lets go
        /// in, and the transit's unless `transit_world` names another.
        world: batchplan::WorldId,
        /// The world the start is checked and the transit planned in, where it is another: as
        /// many obstacles as `world` has, in its order, shaped or touched otherwise.
        transit_world: Option<batchplan::WorldId>,
        /// Where the robot starts, at rest.
        start: Vec<f32>,
        /// Whether the path from the start to where the move in begins is planned: `True`.
        /// Without it the plans hold the moves in and away and the stroke alone (`TaskPlan.begin`
        /// is where a way to them ends).
        transit: bool,
        /// The hand that moves it.
        hand: batchplan::Hand,
        /// The object by index. A distance grid can be gripped where it stays where it is (a
        /// pull, or a turn that `stays`).
        object: batchplan::ObstacleId,
        /// Ways of holding the object (`Hold`s, or poses held with the fingers as loaded), each
        /// in the object's frame, as `Pick.grasps`; any one will do.
        grasps: Vec<batchplan::Hold>,
        /// How far back along its own z axis the hand begins to move in to a grasp, and moves
        /// away to once it lets go (meters).
        approach: f32,
        /// How the hand moves the object once it holds it: a `Stroke.Turn` or a `Stroke.Pull`.
        stroke: batchplan::Stroke,
        /// Where the hands must stay along the transit, as a pick's.
        constraints: Vec<batchplan::HandConstraint>,
        /// How many plans will do, as `Pick.enough`: `None`, every grasp is tried.
        enough: Option<usize>,
        /// What other hands hold through the task (`Held`s, as a problem's `holding`), each
        /// checked as part of the robot: empty, nothing. Tasks of a call that hold alike run as a
        /// batch of their own.
        holding: Vec<batchplan::Held>,
    }
    methods {
        /// Hand 0 moves `object` of world `world` by `stroke` from `start` by any of `grasps`,
        /// moving in to the grasp and away from it 10 cm along the hand's z axis.
        #[new]
        #[pyo3(signature = (world, start, object, grasps, stroke, **changes))]
        fn new(
            world: usize,
            start: &Bound<'_, PyAny>,
            object: usize,
            grasps: &Bound<'_, PyAny>,
            stroke: &Bound<'_, PyAny>,
            changes: Option<&Bound<'_, PyDict>>,
        ) -> PyResult<Self> {
            let task = batchplan::Articulate {
                world: batchplan::WorldId(world),
                ..batchplan::Articulate::new(
                    Vec::<f32>::from_py(start)?,
                    batchplan::ObstacleId(object),
                    Vec::<batchplan::Hold>::from_py(grasps)?,
                    batchplan::Stroke::from_py(stroke)?,
                )
            };
            Ok(Self(Self::changed(task, changes)?))
        }
    }
}

/// How an `Articulate`'s hand moves the object it holds: `Stroke.Turn` about a line, or
/// `Stroke.Pull` along one.
#[pyclass(module = "batchplan", frozen)]
pub(crate) enum Stroke {
    /// Turning it about a line: `screw` (a `Screw`; `None`, the hand's own z axis through its IK
    /// frame at the grasp, a turn in place) by `angle` radians, right-handed about its direction,
    /// not 0. The object may touch `support` (obstacle indices: what it turns in or on) as it
    /// turns; where it `stays`, the obstacle stays where it is, the fingers alone may touch it, and
    /// nothing checks the part's sweep, as for a knob a camera could not tell from its panel.
    #[pyo3(constructor = (angle, screw = None, support = Python::attach(|py| {
        PyTuple::empty(py).into_any().unbind()
    }), stays = false))]
    Turn {
        angle: f64,
        screw: Option<Py<PyAny>>,
        support: Py<PyAny>,
        stays: bool,
    },
    /// Drawing it `distance` meters, signed and not 0, along the unit `direction` in the world's
    /// frame, the hand keeping its turn; the obstacle stays where it is.
    Pull { direction: Py<PyAny>, distance: f64 },
}

impl Stroke {
    /// The stroke as batchplan has it.
    fn native(&self, py: Python<'_>) -> PyResult<batchplan::Stroke> {
        Ok(match self {
            Self::Turn {
                angle,
                screw,
                support,
                stays,
            } => batchplan::Stroke::Turn {
                screw: screw
                    .as_ref()
                    .map(|s| Field::from_py(s.bind(py)))
                    .transpose()?,
                angle: field::narrow(*angle),
                support: Field::from_py(support.bind(py))?,
                stays: *stays,
            },
            Self::Pull {
                direction,
                distance,
            } => batchplan::Stroke::Pull {
                direction: Field::from_py(direction.bind(py))?,
                distance: field::narrow(*distance),
            },
        })
    }
}

#[pymethods]
impl Stroke {
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(match self {
            Self::Turn {
                angle,
                screw,
                support,
                stays,
            } => format!(
                "Stroke.Turn(angle={angle}, screw={}, support={}, stays={})",
                screw.into_pyobject(py)?.repr()?,
                support.bind(py).repr()?,
                if *stays { "True" } else { "False" }
            ),
            Self::Pull {
                direction,
                distance,
            } => format!(
                "Stroke.Pull(direction={}, distance={distance})",
                direction.bind(py).repr()?
            ),
        })
    }
}

impl Field for batchplan::Stroke {
    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let mirror = match self {
            batchplan::Stroke::Turn {
                screw,
                angle,
                support,
                stays,
            } => Stroke::Turn {
                angle: field::shortest(*angle),
                screw: screw.map(|s| s.to_py(py).map(Bound::unbind)).transpose()?,
                support: support.to_py(py)?.unbind(),
                stays: *stays,
            },
            batchplan::Stroke::Pull {
                direction,
                distance,
            } => Stroke::Pull {
                direction: direction.to_py(py)?.unbind(),
                distance: field::shortest(*distance),
            },
        };
        mirror.into_bound_py_any(py)
    }
    fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        value.cast::<Stroke>()?.get().native(value.py())
    }
}

tuple_field!(
    batchplan::Pick,
    batchplan::Place,
    batchplan::Handover,
    batchplan::Articulate
);

/// A task's steps, in the order they are checked.
#[pyclass(module = "batchplan", frozen, eq, eq_int, ord, hash)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd)]
pub(crate) enum TaskStep {
    /// The start, checked for collision.
    Start,
    /// IK at the grasp or release, using a free configuration found without the collision push
    /// if the original seeds missed.
    Reach,
    /// An articulation's turn (`Stroke.Turn`), from a configuration at the grasp: checked before
    /// the straight moves.
    Turn,
    /// An articulation's straight draw (`Stroke.Pull`) from the grasp.
    Pull,
    /// The straight move in, to there.
    Approach,
    /// The straight move away: lifting the object, or backing off from it.
    Depart,
    /// The planned path from the start to where the move in begins.
    Transit,
    /// Timing its motions: none keeps the joints' limits, as a torque gravity alone breaks.
    Timing,
}

#[pymethods]
impl TaskStep {
    /// The step in words, as batchplan prints it: `"the move in"` for `Approach`.
    fn __str__(&self) -> String {
        self.rust().to_string()
    }

    /// The step's name, as `TaskStep.Reach` is `"Reach"`.
    #[getter]
    fn name(&self) -> &'static str {
        match self {
            Self::Start => "Start",
            Self::Reach => "Reach",
            Self::Turn => "Turn",
            Self::Pull => "Pull",
            Self::Approach => "Approach",
            Self::Depart => "Depart",
            Self::Transit => "Transit",
            Self::Timing => "Timing",
        }
    }
}

impl TaskStep {
    fn new(step: batchplan::TaskStep) -> Self {
        match step {
            batchplan::TaskStep::Start => Self::Start,
            batchplan::TaskStep::Reach => Self::Reach,
            batchplan::TaskStep::Turn => Self::Turn,
            batchplan::TaskStep::Pull => Self::Pull,
            batchplan::TaskStep::Approach => Self::Approach,
            batchplan::TaskStep::Depart => Self::Depart,
            batchplan::TaskStep::Transit => Self::Transit,
            batchplan::TaskStep::Timing => Self::Timing,
        }
    }

    fn rust(self) -> batchplan::TaskStep {
        match self {
            Self::Start => batchplan::TaskStep::Start,
            Self::Reach => batchplan::TaskStep::Reach,
            Self::Turn => batchplan::TaskStep::Turn,
            Self::Pull => batchplan::TaskStep::Pull,
            Self::Approach => batchplan::TaskStep::Approach,
            Self::Depart => batchplan::TaskStep::Depart,
            Self::Transit => batchplan::TaskStep::Transit,
            Self::Timing => batchplan::TaskStep::Timing,
        }
    }
}

/// A plan of one of the calls, as `TaskPlan` holds it: its effect's type is the call's.
enum Plan {
    Pick(batchplan::TaskPlan<batchplan::Held>),
    Place(batchplan::TaskPlan<batchplan::Placed>),
    Moved(batchplan::TaskPlan<Option<batchplan::Obstacle>>),
    Handover(batchplan::TaskPlan<batchplan::Handed>),
}

/// `$body` with `$plan` bound to the plan, whatever its call.
macro_rules! each_plan {
    ($self:expr, $plan:ident => $body:expr) => {
        match &$self.0 {
            Plan::Pick($plan) => $body,
            Plan::Place($plan) => $body,
            Plan::Moved($plan) => $body,
            Plan::Handover($plan) => $body,
        }
    };
}

/// A task's motions by one candidate, and what they change (`effect`): run the transit and the
/// approach, close (pick) or open (place) the gripper, then run the departure; after an
/// articulation, close the gripper, run the stroke and open it before the departure. The effect is
/// a pick's `Held`, a place's `Placed`, a turn's `Obstacle`, a pull's `None`, or a
/// handover's `Handed`.
#[pyclass(module = "batchplan", frozen)]
pub(crate) struct TaskPlan(Plan);

#[pymethods]
impl TaskPlan {
    /// The candidate: its index among the task's grasps or releases.
    #[getter]
    fn candidate(&self) -> usize {
        each_plan!(self, plan => plan.candidate)
    }

    /// Its hold's or release's cost (`Hold.cost`, `Release.cost`); 0 for a handover's.
    #[getter]
    fn cost(&self) -> f64 {
        field::shortest(each_plan!(self, plan => plan.cost))
    }

    /// The planned path from the start to where the move in begins; `None` for a task that
    /// leaves its transit out.
    #[getter]
    fn transit(&self) -> Option<Trajectory> {
        each_plan!(self, plan => plan.transit.clone().map(Trajectory))
    }

    /// Its motions in the order they run: the transit if it has one, the move in, the stroke if
    /// it has one, the move away.
    #[getter]
    fn motions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let motions: Vec<Trajectory> =
            each_plan!(self, plan => plan.motions().cloned().map(Trajectory).collect());
        PyTuple::new(py, motions)
    }

    /// Where the move in begins, its first control point: where the transit ends, or a way
    /// planned apart must.
    #[getter]
    fn begin<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        each_plan!(self, plan => plan.begin().to_vec()).to_py(py)
    }

    /// The straight move in. The gripper closes (pick) or opens (place) at its end; in a
    /// handover the taker's closes, then the giver's opens.
    #[getter]
    fn approach(&self) -> Trajectory {
        Trajectory(each_plan!(self, plan => plan.approach.clone()))
    }

    /// An articulation's stroke, the fingers closed on the object, from where the move in ends
    /// to where the move away starts; `None` for a pick's, a place's and a handover's.
    #[getter]
    fn stroke(&self) -> Option<Trajectory> {
        each_plan!(self, plan => plan.stroke.clone().map(Trajectory))
    }

    /// The straight move away: holding the object after a pick; the giver's after a handover.
    #[getter]
    fn depart(&self) -> Trajectory {
        Trajectory(each_plan!(self, plan => plan.depart.clone()))
    }

    /// What the task changed: after a pick what the hand holds (a `Held`), after a place where
    /// the object was set down (a `Placed`), after a turn the `Obstacle` it leaves, after a pull
    /// `None`, after a handover what the taker holds and where (a `Handed`).
    #[getter]
    fn effect(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match &self.0 {
            Plan::Pick(plan) => Held(plan.effect.clone()).into_py_any(py),
            Plan::Place(plan) => Placed(plan.effect.clone()).into_py_any(py),
            Plan::Moved(plan) => plan.effect.clone().map(Obstacle).into_py_any(py),
            Plan::Handover(plan) => Handed(plan.effect.clone()).into_py_any(py),
        }
    }

    /// Seconds its motions take, one after another.
    #[getter]
    fn duration(&self) -> f64 {
        field::shortest(each_plan!(self, plan => plan.duration()))
    }

    /// Where the departure comes to rest, its last control point: the start of the next task.
    #[getter]
    fn end<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        each_plan!(self, plan => plan.end().to_vec()).to_py(py)
    }

    fn __repr__(&self) -> String {
        let (candidate, duration) = each_plan!(self, plan => (plan.candidate, plan.duration()));
        format!("TaskPlan(candidate={candidate}, duration={duration} s)")
    }
}

/// Where a place left the object it set down: its plan's `effect`.
#[pyclass(module = "batchplan", frozen)]
pub(crate) struct Placed(batchplan::Placed);

#[pymethods]
impl Placed {
    /// The object where it was set down, to add to the world.
    #[getter]
    fn object(&self) -> Obstacle {
        Obstacle(self.0.object.clone())
    }

    /// For an object of several shapes (`Held.parts`) or one that carries others
    /// (`Held.carries`), each of its parts and then each of those where it then stands, in the
    /// world's frame and in their order; empty for the rest.
    #[getter]
    fn carried<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.0.carried.iter().cloned().map(Obstacle))
    }

    /// For a release with a drop, the released object's collision enclosures during departure:
    /// the object's and then each of its parts' (`Held.parts`); empty for a release without one.
    #[getter]
    fn falling<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.0.falling.iter().cloned().map(Obstacle))
    }

    /// For a place that says how far its hand may open (`Place.open`), which of those the hand
    /// lets go at and moves away with, by index; `None` for one that names none.
    #[getter]
    fn opening(&self) -> Option<usize> {
        self.0.opening
    }

    /// For a place onto what another hand holds (`Place.onto`), that hold carrying the object;
    /// `None` for a place onto nothing a hand holds.
    #[getter]
    fn onto(&self) -> Option<Held> {
        self.0.onto.clone().map(Held)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "Placed(object={}, opening={:?})",
            Obstacle(self.0.object.clone())
                .into_bound_py_any(py)?
                .repr()?,
            self.0.opening
        ))
    }
}

/// What a handover leaves: its plan's `effect`.
#[pyclass(module = "batchplan", frozen)]
pub(crate) struct Handed(batchplan::Handed);

#[pymethods]
impl Handed {
    /// What the taker holds, and how.
    #[getter]
    fn held(&self) -> Held {
        Held(self.0.held.clone())
    }

    /// The object's pose where it changed hands, in the robot's frame.
    #[getter]
    fn meeting(&self) -> Pose {
        Pose(self.0.meeting)
    }

    fn __repr__(&self) -> String {
        format!(
            "Handed(hand={}, meeting={:?})",
            self.0.held.hand.0, self.0.meeting
        )
    }
}

/// Where one candidate stopped, a class per step, and what stopped it there: `Start(contacts)`,
/// `Reach(why)`, `Turn(turned, why)`, `Pull(pulled, why)`, `Approach(why)`, `Depart(why)`,
/// `Constrained()`, `Transit(failure)` and `Timing()`. A `why` is a `ToolPathStop` (at the reach
/// never a jump; `Unreachable` there means IK missed even without the collision push), `turned`
/// how far the hand turned (radians, signed as the angle) and `pulled` how far it drew (meters)
/// from the configuration that got farthest, and a transit's `failure` a `PlanFailure`.
/// `Constrained()` is a move in that begins where the task's constraints break. A collision's
/// contacts number obstacles as the world of the step does, and name the object a place sets
/// down or a handover passes, and what rides on it or on what it is set on, as a `WorldPart`.
#[pyclass(module = "batchplan", frozen)]
pub(crate) enum CandidateStop {
    Start { contacts: Py<PyAny> },
    Reach { why: Py<PyAny> },
    Turn { turned: f64, why: Py<PyAny> },
    Pull { pulled: f64, why: Py<PyAny> },
    Approach { why: Py<PyAny> },
    Depart { why: Py<PyAny> },
    Constrained(),
    Transit { failure: Py<PyAny> },
    Timing(),
}

impl CandidateStop {
    fn new(py: Python<'_>, stop: &batchplan::CandidateStop) -> PyResult<Self> {
        let why = |why: &batchplan::ToolPathStop| why.to_py(py).map(Bound::unbind);
        Ok(match stop {
            batchplan::CandidateStop::Start { contacts } => Self::Start {
                contacts: contacts.to_py(py)?.unbind(),
            },
            batchplan::CandidateStop::Reach(stop) => Self::Reach { why: why(stop)? },
            batchplan::CandidateStop::Turn { turned, why: stop } => Self::Turn {
                turned: field::shortest(*turned),
                why: why(stop)?,
            },
            batchplan::CandidateStop::Pull { pulled, why: stop } => Self::Pull {
                pulled: field::shortest(*pulled),
                why: why(stop)?,
            },
            batchplan::CandidateStop::Approach(stop) => Self::Approach { why: why(stop)? },
            batchplan::CandidateStop::Depart(stop) => Self::Depart { why: why(stop)? },
            batchplan::CandidateStop::Constrained => Self::Constrained(),
            batchplan::CandidateStop::Transit(failure) => Self::Transit {
                failure: crate::plan::PlanFailure::new(py, failure)?.into_py_any(py)?,
            },
            batchplan::CandidateStop::Timing => Self::Timing(),
        })
    }

    /// The stop as batchplan has it.
    fn native(&self, py: Python<'_>) -> PyResult<batchplan::CandidateStop> {
        let why = |why: &Py<PyAny>| batchplan::ToolPathStop::from_py(why.bind(py));
        Ok(match self {
            Self::Start { contacts } => batchplan::CandidateStop::Start {
                contacts: Field::from_py(contacts.bind(py))?,
            },
            Self::Reach { why: stop } => batchplan::CandidateStop::Reach(why(stop)?),
            Self::Turn { turned, why: stop } => batchplan::CandidateStop::Turn {
                turned: field::narrow(*turned),
                why: why(stop)?,
            },
            Self::Pull { pulled, why: stop } => batchplan::CandidateStop::Pull {
                pulled: field::narrow(*pulled),
                why: why(stop)?,
            },
            Self::Approach { why: stop } => batchplan::CandidateStop::Approach(why(stop)?),
            Self::Depart { why: stop } => batchplan::CandidateStop::Depart(why(stop)?),
            Self::Constrained() => batchplan::CandidateStop::Constrained,
            Self::Transit { failure } => batchplan::CandidateStop::Transit(
                failure
                    .bind(py)
                    .cast::<crate::plan::PlanFailure>()?
                    .get()
                    .native(py)?,
            ),
            Self::Timing() => batchplan::CandidateStop::Timing,
        })
    }
}

#[pymethods]
impl CandidateStop {
    /// The step it did not get past.
    #[getter]
    fn step(&self) -> TaskStep {
        match self {
            Self::Start { .. } => TaskStep::Start,
            Self::Reach { .. } => TaskStep::Reach,
            Self::Turn { .. } => TaskStep::Turn,
            Self::Pull { .. } => TaskStep::Pull,
            Self::Approach { .. } => TaskStep::Approach,
            Self::Depart { .. } => TaskStep::Depart,
            Self::Constrained() | Self::Transit { .. } => TaskStep::Transit,
            Self::Timing() => TaskStep::Timing,
        }
    }

    /// What collides where it stopped, nearest first: empty where no collision stopped it.
    #[getter]
    fn contacts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        use crate::plan::PlanFailure;
        use crate::tool_path::ToolPathStop;
        match self {
            Self::Start { contacts } => return Ok(contacts.bind(py).clone()),
            Self::Reach { why }
            | Self::Turn { why, .. }
            | Self::Pull { why, .. }
            | Self::Approach { why }
            | Self::Depart { why } => {
                if let ToolPathStop::Collision { contacts, .. } =
                    why.bind(py).cast::<ToolPathStop>()?.get()
                {
                    return Ok(contacts.bind(py).clone().into_any());
                }
            }
            Self::Transit { failure } => {
                if let PlanFailure::StartCollides { contacts }
                | PlanFailure::GoalCollides { contacts } =
                    failure.bind(py).cast::<PlanFailure>()?.get()
                {
                    return Ok(contacts.bind(py).clone());
                }
            }
            Self::Constrained() | Self::Timing() => {}
        }
        Ok(PyTuple::empty(py).into_any())
    }

    /// Where it stopped and why, in words, as batchplan prints it.
    fn __str__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(self.native(py)?.to_string())
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let why = |why: &Py<PyAny>| -> PyResult<String> { Ok(why.bind(py).repr()?.to_string()) };
        Ok(match self {
            Self::Start { contacts } => format!("CandidateStop.Start(contacts={})", why(contacts)?),
            Self::Reach { why: stop } => format!("CandidateStop.Reach(why={})", why(stop)?),
            Self::Turn { turned, why: stop } => {
                format!("CandidateStop.Turn(turned={turned}, why={})", why(stop)?)
            }
            Self::Pull { pulled, why: stop } => {
                format!("CandidateStop.Pull(pulled={pulled}, why={})", why(stop)?)
            }
            Self::Approach { why: stop } => format!("CandidateStop.Approach(why={})", why(stop)?),
            Self::Depart { why: stop } => format!("CandidateStop.Depart(why={})", why(stop)?),
            Self::Constrained() => "CandidateStop.Constrained()".to_owned(),
            Self::Transit { failure } => {
                format!("CandidateStop.Transit(failure={})", why(failure)?)
            }
            Self::Timing() => "CandidateStop.Timing()".to_owned(),
        })
    }
}

/// Why none of a task's candidates got through: each one's step and reason, in the task's order.
/// `str()` of it is a sentence saying where they stopped.
#[pyclass(module = "batchplan", frozen)]
pub(crate) struct TaskFailure(batchplan::TaskFailure);

#[pymethods]
impl TaskFailure {
    /// Per candidate: where it stopped.
    #[getter]
    fn candidates<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let stops = self
            .0
            .candidates
            .iter()
            .map(|stop| CandidateStop::new(py, stop));
        PyTuple::new(py, stops.collect::<PyResult<Vec<_>>>()?)
    }

    /// The furthest step a candidate got to.
    #[getter]
    fn step(&self) -> TaskStep {
        TaskStep::new(self.0.step())
    }

    /// How many candidates stopped at `step`.
    fn at(&self, step: &TaskStep) -> usize {
        self.0.at(step.rust())
    }

    fn __str__(&self) -> String {
        self.0.to_string()
    }

    fn __repr__(&self) -> String {
        format!("TaskFailure({:?})", self.0.to_string())
    }
}

/// Each task's answer as Python has it: the motions of every candidate that got through, least
/// cost first and the quickest among equals (a tuple of `TaskPlan`, each held as `plan` makes it),
/// or where each stopped (a `TaskFailure`).
fn outcomes<E>(
    py: Python<'_>,
    result: Vec<Result<Vec<batchplan::TaskPlan<E>>, batchplan::TaskFailure>>,
    plan: fn(batchplan::TaskPlan<E>) -> Plan,
) -> PyResult<Vec<Py<PyAny>>> {
    let outcomes = result.into_iter().map(|outcome| match outcome {
        Ok(plans) => {
            let plans = plans.into_iter().map(|p| TaskPlan(plan(p)));
            PyTuple::new(py, plans)?.into_py_any(py)
        }
        Err(failure) => TaskFailure(failure).into_py_any(py),
    });
    outcomes.collect()
}

/// Picks up each task's object, trying each of its grasps. IK solves at the grasp, where the
/// fingers may touch the object, and the move in runs backward from there. The move away holds the
/// object, which may touch what it rests on. Run the transit and the approach, close the gripper,
/// then run the departure holding the object (`Held.attachment`).
#[pyfunction]
#[pyo3(signature = (device, worlds, picks, options = None))]
pub(crate) fn pick(
    py: Python<'_>,
    device: &Device,
    worlds: &Worlds,
    picks: &Bound<'_, PyAny>,
    options: Option<&TaskOptions>,
) -> PyResult<Vec<Py<PyAny>>> {
    let picks = Vec::<batchplan::Pick>::from_py(picks)?;
    let options = options.map(|o| o.0.clone()).unwrap_or_default();
    let result = py
        .detach(|| batchplan::pick(&device.device, &worlds.0, &picks, &options))
        .or_raise()?;
    outcomes(py, result, Plan::Pick)
}

/// Sets down each task's held object, trying each of its releases. IK solves where the hand lets
/// go, holding the object, which may touch what it is set on there and on the move in, run backward
/// from there. Run transit and approach holding the object, open the gripper, then follow the
/// departure. The releasing fingers may touch the object. When a fall is specified, check the
/// follower against the plan's `falling` obstacles through departure (`Placed`). Verify the
/// expected landing at its `object` after release. Each task attaches its `held` to the robot on
/// `device`.
#[pyfunction]
#[pyo3(signature = (device, worlds, places, options = None))]
pub(crate) fn place(
    py: Python<'_>,
    device: &Device,
    worlds: &Worlds,
    places: &Bound<'_, PyAny>,
    options: Option<&TaskOptions>,
) -> PyResult<Vec<Py<PyAny>>> {
    let places = Vec::<batchplan::Place>::from_py(places)?;
    let options = options.map(|o| o.0.clone()).unwrap_or_default();
    let result = py
        .detach(|| batchplan::place(&device.device, &worlds.0, &places, &options))
        .or_raise()?;
    outcomes(py, result, Plan::Place)
}

/// Passes each task's held object to the hand that takes it, trying each meeting with each of the
/// taker's grasps: candidate `meeting * len(grasps) + grasp`. The object stands where it changes
/// hands, the giver's hand and the taker's fingers free to touch it; each hand's straight move
/// holds the other's joints still. Run the transit and the approach, close the taker's gripper,
/// open the giver's, then run the departure. `device` is the robot's without the object.
#[pyfunction]
#[pyo3(signature = (device, worlds, handovers, options = None))]
pub(crate) fn handover(
    py: Python<'_>,
    device: &Device,
    worlds: &Worlds,
    handovers: &Bound<'_, PyAny>,
    options: Option<&TaskOptions>,
) -> PyResult<Vec<Py<PyAny>>> {
    let handovers = Vec::<batchplan::Handover>::from_py(handovers)?;
    let options = options.map(|o| o.0.clone()).unwrap_or_default();
    let result = py
        .detach(|| batchplan::handover(&device.device, &worlds.0, &handovers, &options))
        .or_raise()?;
    outcomes(py, result, Plan::Handover)
}

/// Moves each task's object by its stroke (`Stroke`), trying each of its grasps: IK at the grasp,
/// where the fingers may touch the object, then the stroke followed from every configuration IK
/// finds there, nearest the start first, a turn within the tool path's precision of its true arc;
/// a grasp gets through where some configuration makes the whole stroke and the moves in and away.
/// The hand holds a turned object through the turn, which checks what it sweeps against everything
/// else but its `support`, unless it `stays`; a pull's object stays. Run the transit and the
/// approach, close the gripper, run the stroke (`TaskPlan.stroke`), open the gripper, then run the
/// departure. Put a turn's effect in the world. A pull returns `None`. Measure the pulled
/// part's new pose before updating its world.
#[pyfunction]
#[pyo3(signature = (device, worlds, tasks, options = None))]
pub(crate) fn articulate(
    py: Python<'_>,
    device: &Device,
    worlds: &Worlds,
    tasks: &Bound<'_, PyAny>,
    options: Option<&TaskOptions>,
) -> PyResult<Vec<Py<PyAny>>> {
    let tasks = Vec::<batchplan::Articulate>::from_py(tasks)?;
    let options = options.map(|o| o.0.clone()).unwrap_or_default();
    let result = py
        .detach(|| batchplan::articulate(&device.device, &worlds.0, &tasks, &options))
        .or_raise()?;
    outcomes(py, result, Plan::Moved)
}

/// Grasps for the hand that takes `held`'s object, for `Handover.grasps`, at the object's other
/// end: the giver's grasp turned half about the axis nearest its approach other than the one
/// toward the end it holds (from the same side), and about the axis across both (from the other
/// side).
#[pyfunction]
pub(crate) fn handover_grasps<'py>(py: Python<'py>, held: &Held) -> PyResult<Bound<'py, PyTuple>> {
    PyTuple::new(
        py,
        batchplan::handover_grasps(&held.0).into_iter().map(Pose),
    )
}

/// Poses of `held`'s object where hand `to` may take it, for `Handover.meetings`: where both arms
/// reach, in front of and halfway between their shoulders as `start` has them, the object at its
/// tilt in the giver's hand, its held end facing the giver; then, at each place again, turned for
/// each of `MeetingOptions.tilts`.
#[pyfunction]
#[pyo3(signature = (robot, start, held, to, options = None))]
pub(crate) fn handover_poses<'py>(
    py: Python<'py>,
    robot: &Robot,
    start: &Bound<'_, PyAny>,
    held: &Held,
    to: usize,
    options: Option<&MeetingOptions>,
) -> PyResult<Bound<'py, PyTuple>> {
    let start = Vec::<f32>::from_py(start)?;
    let options = options.map(|o| o.0.clone()).unwrap_or_default();
    let poses = batchplan::handover_poses(&robot.0, &start, &held.0, batchplan::Hand(to), &options);
    PyTuple::new(py, poses.into_iter().map(Pose))
}

/// Grasps of a box, ball, cylinder or capsule in its frame, for `Pick.grasps`, by `gripper`: the
/// hand facing each side and closing across what the gripper grasps. With a `floor`, the object's
/// pose places it: pass a world's obstacle as it stands. Raises `InputError` saying why where no
/// grasp fits.
#[pyfunction]
#[pyo3(signature = (object, gripper, options = None))]
pub(crate) fn grasps<'py>(
    py: Python<'py>,
    object: &Obstacle,
    gripper: &Gripper,
    options: Option<&ShapeGraspOptions>,
) -> PyResult<Bound<'py, PyTuple>> {
    let options = options.map(|o| o.0).unwrap_or_default();
    let found = batchplan::grasps(&object.0, &gripper.0, &options).or_raise()?;
    PyTuple::new(py, found.into_iter().map(Pose))
}

/// Poses that set `object` down at `pose` alike, for `Place.releases`: `pose` turned about the
/// object's own z axis by its symmetries. A box gives 2, or 4 where its x and y sides match; a
/// ball, cylinder or capsule `turns` (at least 1); a distance grid `pose` alone.
#[pyfunction]
pub(crate) fn place_poses<'py>(
    py: Python<'py>,
    object: &Obstacle,
    pose: &Pose,
    turns: usize,
) -> PyResult<Bound<'py, PyTuple>> {
    let poses = batchplan::place_poses(&object.0, pose.0, turns);
    PyTuple::new(py, poses.into_iter().map(Pose))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<ShapeGraspOptions>()?;
    m.add_class::<TaskOptions>()?;
    m.add_class::<Hold>()?;
    m.add_class::<Release>()?;
    m.add_class::<HandGrasps>()?;
    m.add_class::<Pick>()?;
    m.add_class::<PickBody>()?;
    m.add_class::<Place>()?;
    m.add_class::<MeetingOptions>()?;
    m.add_class::<Handover>()?;
    m.add_class::<Articulate>()?;
    m.add_class::<Stroke>()?;
    m.add_class::<TaskStep>()?;
    m.add_class::<TaskPlan>()?;
    m.add_class::<Placed>()?;
    m.add_class::<Handed>()?;
    m.add_class::<CandidateStop>()?;
    m.add_class::<TaskFailure>()?;
    m.add_function(wrap_pyfunction!(pick, m)?)?;
    m.add_function(wrap_pyfunction!(place, m)?)?;
    m.add_function(wrap_pyfunction!(handover, m)?)?;
    m.add_function(wrap_pyfunction!(articulate, m)?)?;
    m.add_function(wrap_pyfunction!(handover_grasps, m)?)?;
    m.add_function(wrap_pyfunction!(handover_poses, m)?)?;
    m.add_function(wrap_pyfunction!(grasps, m)?)?;
    m.add_function(wrap_pyfunction!(place_poses, m)?)?;
    Ok(())
}
