//! Whole tasks in one call: a hand picking up an object ([`pick`]), setting down the one it holds
//! ([`place`]), and turning one about a line or drawing one along a line ([`articulate`]). Each is
//! three motions from rest to rest: a planned path from the start to where the hand begins to move
//! in, a straight move in (to the grasp, or down to where the object goes), and a straight move
//! away (lifting the object, or backing off from it). The gripper closes or opens between the
//! second and the third; a turn's hand closes, turns the object, and opens between them, and a
//! pull's draws it along its line. Every motion is checked with the fingers where the robot was
//! loaded with them, so open them first, unless the task says otherwise: a pick's, a turn's or a
//! pull's grasps may keep them narrower ([`Hold::locked`]), a hold says where they closed
//! ([`Held::locked`]), and a place may name how far they open where it lets go ([`Place::open`]).
//!
//! A task's candidates, its grasps or the poses it may set the object at, run with every other
//! task's, step by step, each step a batch for those whose fingers and held object are alike: IK
//! at each grasp or release, the moves in (run backward from there, so they end exactly there),
//! the moves away, then planned paths for those still going. Every candidate that passes every step
//! comes back, least cost first ([`Hold::cost`], [`Release::cost`]) and the quickest among equals.
//! When none does, each candidate's step and reason come back instead.
//!
//! A task may leave its transit out (`transit: false`) and give the two straight moves alone: a
//! program of many tasks solves all their moves in one call, plans the ways between them in one
//! [`plan`](crate::plan) and joins them ([`join`](crate::join())). Each step may run in a world of
//! its own (`transit_world`, `depart_world`), so that what the hand may touch at the grasp is not
//! what it may touch on the way there.

use std::borrow::Cow;
use std::collections::HashMap;
use std::f32::consts::{FRAC_PI_2, TAU};
use std::fmt;
use std::ops::Range;

use glam::{Mat3, Quat, Vec3};
use rayon::prelude::*;

use crate::constraint::{self, HandConstraint};
use crate::device::{Contact, Device, Nearest, RobotPart, WorldPart, Worlds};
use crate::dynamics::{Carried, Inertial};
use crate::edges::{self, Deferred, EdgeQuery, Search, Wanted};
use crate::error::{Error, Result, ensure_input, input};
use crate::gripper::Gripper;
use crate::held::{self, Fitted, Grip, Held};
use crate::ik::{self, IkFailure, IkOptions, IkProblem, IkResult};
use crate::robot::Robot;
use crate::spheres::SphereOptions;
use crate::surface::Surface;
use crate::timing::{HandSpeed, Near, Timing, Trajectory};
use crate::tool_path::{self, Followed, ToolPath, ToolPathOptions, ToolPathStop};
use crate::trajopt::{self, PlanFailure, PlanOptions, PlanProblem};
use crate::types::{Hand, ObstacleId, Pose, Screw, WorldId};
use crate::world::{Obstacle, Shape, Touch, World};

/// One way a hand may hold what it grips, as a pick, a turn or a pull tries it.
#[derive(Clone, Debug, PartialEq)]
pub struct Hold {
    /// The hand's IK frame, in the object's frame (its center and rotation).
    pub pose: Pose,
    /// Joints the robot was loaded with locked, at the values they keep through the task by this
    /// hold, as [`Robot::relock`] takes them: the fingers opened only as far as the grasp has room
    /// for, as a rim between walls lets them ([`Grasp::opening`](crate::Grasp::opening)). A joint
    /// that carries a hand (a torso) is refused. A call's holds are grouped by these, a relocked
    /// robot for each group, and each pick's plan's hold ([`TaskPlan::effect`]) starts with its
    /// hold's (overwrite them with where the fingers closed). Empty: as loaded.
    pub locked: HashMap<String, f32>,
    /// What the caller holds against this hold, in any unit (0 by default): a task's plans come
    /// least cost first, the quickest among equals. It does not change the order holds are tried
    /// in, which is theirs as given. Finite.
    pub cost: f32,
}

impl Hold {
    /// The hand at `pose` with `gripper`'s pads `opening` apart (meters): as loaded where that is
    /// the loaded gap or more, else the fingers locked there ([`Gripper::locked_at`]). Cost 0. For
    /// a grasp of a surface, `Hold::new(to_object.mul_pose(grasp.pose), grasp.opening, &gripper)`,
    /// `to_object` taking the surface's frame to the object's.
    #[must_use]
    pub fn new(pose: Pose, opening: f32, gripper: &Gripper) -> Self {
        let locked = match opening >= gripper.opening() {
            true => HashMap::new(),
            false => gripper.locked_at(opening),
        };
        Self {
            pose,
            locked,
            cost: 0.0,
        }
    }
}

/// The hand at the pose with the fingers as loaded, at cost 0.
impl From<Pose> for Hold {
    fn from(pose: Pose) -> Self {
        Self {
            pose,
            locked: HashMap::new(),
            cost: 0.0,
        }
    }
}

/// One place a hand may let go of what it holds, as a place tries it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Release {
    /// The object's frame where the hand lets go of it.
    pub pose: Pose,
    /// How far the object drops once let go, in meters along world −z, to where it is expected
    /// to rest at the same attitude: 0, it is set down there. Finite and not negative. The move
    /// away is checked against an enclosure of the object through that drop
    /// ([`Placed::falling`]), and [`Placed::object`] is where it lands; the caller verifies
    /// where it settled. [`falls_into`](crate::falls_into) gives the drop it found.
    pub drop: f32,
    /// What the caller holds against this release, as [`Hold::cost`]; finite.
    pub cost: f32,
}

/// Setting the object down at the pose, at cost 0.
impl From<Pose> for Release {
    fn from(pose: Pose) -> Self {
        Self {
            pose,
            drop: 0.0,
            cost: 0.0,
        }
    }
}

/// The body lifted when the hand grasps one part of a larger object.
#[derive(Clone, Debug, PartialEq)]
pub struct PickBody {
    /// Collision shape of the entire body at its initial pose in the world. A distance grid
    /// cannot be attached. The returned hold uses this shape's frame.
    pub shape: Obstacle,
    /// World obstacles that leave with the grasped part. They remain collidable on approach.
    /// Give each once, excluding the grasped part and supports.
    pub other_parts: Vec<ObstacleId>,
}

/// A hand picking up one obstacle of its world.
#[derive(Clone, Debug)]
pub struct Pick {
    /// The world in the batch, the first by default: the one the hand grasps and moves in in, and
    /// every other step's unless that names its own.
    pub world: WorldId,
    /// The world the start is checked and the transit planned in, where it is another: as many
    /// obstacles as `world` has, by the same ids, shaped or touched ([`Obstacle::touch`]) otherwise.
    pub transit_world: Option<WorldId>,
    /// The world the object is lifted in, where it is another, likewise.
    pub depart_world: Option<WorldId>,
    /// Where the robot starts, at rest.
    pub start: Vec<f32>,
    /// Whether the path from the start to where the move in begins is planned: true. Without it
    /// the plans hold the two straight moves alone ([`TaskPlan::begin`] is where a way to them
    /// ends), and the start, which is not checked for collision, only says which solution of a
    /// grasp is nearest and where the joints other hands move wait.
    pub transit: bool,
    /// The hand that picks it up.
    pub hand: Hand,
    /// The obstacle the fingers may touch on approach. Grasps are in this obstacle's frame.
    /// A grid can be gripped when `body` supplies the shape carried on departure.
    pub object: ObstacleId,
    /// What moves when `object` is only the contact part. None lifts that obstacle alone.
    pub body: Option<PickBody>,
    /// The object's other shapes, as [`World::named`] finds a body's: a cap of a disk
    /// and a ring of walls, a mug and its handle. The fingers may touch them as they may
    /// `object`, so a grasp may close across them; they leave with it, and the hold has them as
    /// they are ([`Held::parts`]), each placed in its frame: every call that holds it checks
    /// them, a place sets them down with it, and what is set on it may touch them. Each once,
    /// and none of them `object`, a support, one of `body`'s other parts or a distance grid.
    /// Empty: none.
    pub parts: Vec<ObstacleId>,
    /// Ways of holding the object, each a pose of the hand's IK frame in the object's frame (its
    /// center and rotation), the fingers' locks and a cost; any one will do. [`grasps`] proposes
    /// poses for a box, ball, cylinder or capsule, [`Hold::new`] holds a grasp of a surface.
    pub grasps: Vec<Hold>,
    /// A second hand that takes hold of the object with `hand`, by grasps of its own in the
    /// same frame as `grasps`: none, `hand` picks it up alone. The two lists go together entry
    /// by entry, as long as each other: candidate `k` is the pair of `grasps[k]` and
    /// `also.grasps[k]`, its cost the sum of the two and its locked joints both holds' (a joint
    /// both name at different values is refused). Which pairs to try, in what order, is the
    /// caller's: `enough` takes the first that many in that order. IK solves both hands at once
    /// at the grasp, where each hand's fingers may touch the object. The move in is `hand`'s
    /// straight move in, the second waiting where its own begins, then the second's, `hand`
    /// waiting at its grasp, with a rest between; the lift is `hand`'s, the second kept at its
    /// grasp ([`ToolPath::holding`]), and the plan's hold names it in [`Held::also`].
    pub also: Option<HandGrasps>,
    /// How far back along its own z axis the hand begins to move in to a grasp (meters).
    pub approach: f32,
    /// Where the hand takes the object once it holds it, in the world's frame (meters).
    pub lift: Vec3,
    /// Obstacles the object rests on: it may touch them as it leaves.
    pub support: Vec<ObstacleId>,
    /// Where the hands must stay along the transit ([`HandConstraint`]), as MTC's Connect stage
    /// takes path constraints. The start must keep them; a grasp whose move in begins where they
    /// break stops at the transit. A task without its transit has no use for them.
    pub constraints: Vec<HandConstraint>,
    /// How many plans will do: `None`, every grasp is tried. With a count, the grasps are tried
    /// in their order, 32 of them and then twice as many each time, until that many have got
    /// through, and the task's plans are the first that many in the grasps' order to get
    /// through, least cost first and the quickest among equals: those that trying every grasp
    /// gives, without the IK and the motions of the grasps after them (on a GPU, whose IK rounds
    /// by the size of its batch, to that rounding). Put the grasps worth having first, as
    /// [`grasps_on`](crate::grasps_on) gives them, and set it to the plans you will use: a cost
    /// orders what comes back, not what is tried. A task none gets through has tried every one,
    /// and says where each stopped.
    pub enough: Option<usize>,
    /// What it picks weighs, with its `parts`, in the frame of the shape it lifts (`body`'s, or the
    /// obstacle's), for a robot that keeps torque limits
    /// ([`RobotOptions::torque`](crate::RobotOptions::torque)): the move away carries it, and the
    /// plan's hold ([`TaskPlan::effect`]) gives it as [`Held::payload`]. `None`: it weighs
    /// nothing, and the arm keeps its own limits only.
    pub payload: Option<Inertial>,
    /// What other hands hold through the task ([`Held`]s, as a problem's `holding`), each checked
    /// as part of the robot at every step: empty, nothing. A call runs the tasks that hold alike
    /// as a batch of their own, as it runs problems, and a task works with a hand that holds none.
    pub holding: Vec<Held>,
}

impl Pick {
    /// The world for executing the lift with the returned hold attached. Pass the original
    /// departure world of this pick. The moving parts leave it, every other obstacle keeping its
    /// id, and the held link may touch the listed supports. Obstacles the world lacks give an
    /// input error.
    pub fn lift_world(&self, departure: &World) -> Result<World> {
        self.check_parts(departure, format_args!("pick"))?;
        for &support in &self.support {
            ensure_input!(
                departure.get(support).is_some() && support != self.object,
                "pick support {} must be another of the world's obstacles",
                support.0
            );
        }
        self.lift_in(departure, &self.leaving(), self.hand)
    }

    fn lift_in(&self, departure: &World, parts: &[ObstacleId], hand: Hand) -> Result<World> {
        let mut world = departure.clone();
        for &part in parts {
            world.remove(part)?;
        }
        if self.hand == hand {
            for &support in &self.support {
                world[support].touch.push(Touch::held(hand));
            }
        }
        Ok(world)
    }

    fn check_parts(&self, world: &World, what: fmt::Arguments<'_>) -> Result<()> {
        ensure_input!(
            world.get(self.object).is_some(),
            "{what}: obstacle {} is not in the world",
            self.object.0
        );
        let others = self
            .body
            .as_ref()
            .map_or(&[][..], |body| &body.other_parts[..]);
        for (k, &part) in self.parts.iter().enumerate() {
            let obstacle = world.get(part);
            ensure_input!(
                part != self.object
                    && !self.parts[..k].contains(&part)
                    && !self.support.contains(&part)
                    && !others.contains(&part),
                "{what}: part {} must be another obstacle than the object {}, its parts {:?}, \
                 its supports {:?} and its body's other parts {:?}",
                part.0,
                self.object.0,
                numbers(&self.parts[..k]),
                numbers(&self.support),
                numbers(others)
            );
            ensure_input!(
                obstacle.is_some_and(|o| !matches!(o.shape, Shape::Sdf { .. })),
                "{what}: part {} must be one of the world's obstacles and no distance grid",
                part.0
            );
        }
        if let Some(body) = &self.body {
            for (k, &part) in body.other_parts.iter().enumerate() {
                ensure_input!(
                    world.get(part).is_some()
                        && part != self.object
                        && !body.other_parts[..k].contains(&part)
                        && !self.support.contains(&part),
                    "{what}: body part {} must be a distinct obstacle of the world, separate from the contact part {} and supports {:?}",
                    part.0,
                    self.object.0,
                    numbers(&self.support)
                );
            }
        }
        Ok(())
    }

    /// The obstacles removed on lift. An ordinary pick borrows its one.
    fn leaving(&self) -> Cow<'_, [ObstacleId]> {
        let others = self
            .body
            .as_ref()
            .map_or(&[][..], |body| &body.other_parts[..]);
        if others.is_empty() && self.parts.is_empty() {
            return Cow::Borrowed(std::slice::from_ref(&self.object));
        }
        let mut parts = [others, &self.parts].concat();
        parts.push(self.object);
        Cow::Owned(parts)
    }

    /// Hand 0 picks up `object` of the first world from `start` by any of `grasps` (holds, or
    /// poses held with the fingers as loaded), moving in 10 cm along the hand's z axis and lifting
    /// the object 10 cm, off nothing it rests on.
    #[must_use]
    pub fn new(
        start: impl Into<Vec<f32>>,
        object: ObstacleId,
        grasps: impl IntoIterator<Item: Into<Hold>>,
    ) -> Self {
        Self {
            world: WorldId::default(),
            transit_world: None,
            depart_world: None,
            start: start.into(),
            transit: true,
            hand: Hand::default(),
            object,
            body: None,
            parts: vec![],
            grasps: grasps.into_iter().map(Into::into).collect(),
            also: None,
            approach: 0.1,
            lift: Vec3::Z * 0.1,
            support: vec![],
            constraints: vec![],
            enough: None,
            payload: None,
            holding: vec![],
        }
    }
}

/// A hand setting down the object it holds.
#[derive(Clone, Debug)]
pub struct Place {
    /// The world in the batch, the first by default: the one the hand moves in in to where it
    /// lets go, and every other step's unless that names its own. The held object is not one of
    /// its obstacles.
    pub world: WorldId,
    /// The world the start is checked and the transit planned in, where it is another: as many
    /// obstacles as `world` has, by the same ids, shaped or touched ([`Obstacle::touch`]) otherwise.
    pub transit_world: Option<WorldId>,
    /// The world the hand backs off in, where it is another, likewise.
    pub depart_world: Option<WorldId>,
    /// Where the robot starts, at rest, holding the object.
    pub start: Vec<f32>,
    /// Whether the path from the start to where the move in begins is planned: true. Without it
    /// the plans hold the two straight moves alone ([`TaskPlan::begin`] is where a way to them
    /// ends), and the start, which is not checked for collision, only says which solution of a
    /// release is nearest and where the joints other hands move wait, unless `idle` says so.
    pub transit: bool,
    /// Where the joints only other hands move go on the transit, as a configuration of which only
    /// those joints count: another arm going home while this one carries the object to where it
    /// goes. They wait there through the moves in and away. None keeps them where `start` has
    /// them. Where two hands hold the object, only the joints neither moves count.
    pub idle: Option<Vec<f32>>,
    /// What the hand holds, and how: a pick's [`TaskPlan::effect`]. Where another hand holds it
    /// too ([`Held::also`], one other), the start has both at their grasps, IK solves both at
    /// once where the object is let go of, and the move in is `held.hand`'s straight move with
    /// the other kept at its grasp ([`ToolPath::holding`]); both grippers open at its end, and
    /// the move away is `held.hand` backing off `retreat` along its z axis while the other
    /// waits, then the other backing off along its own, with a rest between.
    pub held: Held,
    /// Where to let go of the object, each its pose, how far it drops from there and a cost; any
    /// one will do. [`place_poses`] gives an object's symmetric turns at one spot,
    /// [`rests_on`](crate::rests_on) where it rests on a support cameras see and
    /// [`falls_into`](crate::falls_into) where to let it go to fall into a hollow of one.
    pub releases: Vec<Release>,
    /// How the hand moves in to where it lets go, in the world's frame (meters).
    pub lower: Vec3,
    /// How far back along its own z axis the hand moves once it lets go (meters).
    pub retreat: f32,
    /// Values the fingers may open to where the hand lets go, each as [`Held::locked`] names
    /// them, in the order preferred: a pose lets go at the first with which the hand, where it
    /// lets go and on its move away, is clear, and its plan says which ([`Placed::opening`]).
    /// The release is then solved with the fingers where they hold the object, not where the
    /// robot was loaded with them, so a hand can set an object down where it has no room to open
    /// all the way. Joints an opening does not name are where the robot was loaded with them,
    /// whatever the hold has them at. An opening is tried only where the fingers stopped the one
    /// before; a pose none clears stops at its departure, with what the last one tried met.
    /// Empty: the hand opens to where the robot was loaded with them.
    pub open: Vec<HashMap<String, f32>>,
    /// How many plans will do: `None`, every release is tried. With a count, the releases are
    /// tried in their order, 32 of them and then twice as many each time, until that many have got
    /// through, and the task's plans are the first that many in the releases' order to get
    /// through, least cost first and the quickest among equals: those that trying every release
    /// gives, without the IK and the motions of those after them (on a GPU, whose IK rounds by the
    /// size of its batch, to that rounding). Put the releases worth having first, as `rests_on`
    /// and `falls_into` give those nearest a point first. A task none gets through has tried every
    /// one, and says where each stopped.
    pub enough: Option<usize>,
    /// Obstacles the object is set on: it may touch them as it arrives.
    pub support: Vec<ObstacleId>,
    /// What other hands hold that the object is set on or into, as a peg goes into a socket the
    /// other hand holds: their hold, as `held` is this hand's, where `start` has it. `device` is
    /// the robot's without it too. The object may touch it where it arrives (where the hand lets
    /// go and on the move in) and where it lies (on the move away), and nowhere on the transit.
    /// Every joint that moves a hand that holds it stays where `start` has it through the whole
    /// place, whatever `idle` says of it, so what the object is set on stays where it is: a
    /// torso both arms hang from does not move. None: the object is set on nothing a hand holds.
    /// A hand of `held` cannot hold it too, and two hands do not set their object on it, nor one
    /// an object that carries others. The plan's [`Placed::onto`] is this hold carrying the
    /// object where it is set down.
    pub onto: Option<Held>,
    /// Where the hands must stay along the transit ([`HandConstraint`]), as a cup carried upright
    /// to where it goes. The start must keep them; a pose whose move in begins where they break
    /// stops at the transit. A task without its transit has no use for them.
    pub constraints: Vec<HandConstraint>,
    /// What other hands hold through the task, beside `held` and `onto` ([`Held`]s, as a
    /// problem's `holding`), each checked as part of the robot at every step: empty, nothing. A
    /// call runs the tasks that hold alike as a batch of their own, as it runs problems, and a
    /// task works with a hand that holds none.
    pub holding: Vec<Held>,
}

impl Place {
    /// Sets `held` down from `start` at any of `releases` (or poses, set down there) in the first
    /// world, lowering it the last 10 cm and backing off 10 cm along the hand's z axis, onto
    /// nothing.
    #[must_use]
    pub fn new(
        start: impl Into<Vec<f32>>,
        held: Held,
        releases: impl IntoIterator<Item: Into<Release>>,
    ) -> Self {
        Self {
            world: WorldId::default(),
            transit_world: None,
            depart_world: None,
            start: start.into(),
            transit: true,
            idle: None,
            held,
            releases: releases.into_iter().map(Into::into).collect(),
            lower: Vec3::Z * -0.1,
            retreat: 0.1,
            open: vec![],
            enough: None,
            support: vec![],
            onto: None,
            constraints: vec![],
            holding: vec![],
        }
    }
}

/// How [`pick`], [`place`], [`handover`](crate::handover()) and [`articulate`] solve, follow,
/// plan and time their steps.
#[derive(Clone, Debug)]
pub struct TaskOptions {
    /// IK at each grasp or release.
    pub ik: IkOptions,
    /// The planned paths from the start.
    pub plan: PlanOptions,
    /// The hand's speed cap on the straight moves and on a turn (m/s): 10 cm/s. `None` leaves it
    /// uncapped, the moves as fast as the joints' limits allow.
    pub tool_speed: Option<f32>,
    /// Where the cap holds on the straight moves (m): within this distance of the hand's position
    /// at the grasp or release, which the move in ends at and the move away starts from, the rest
    /// of each move as fast as the joints' limits allow ([`HandSpeed::near`]). `None`: along all
    /// of both. A turn, which the hand holds the object through, is capped all along whatever
    /// this says.
    pub tool_speed_near: Option<f32>,
    /// How much of each straight move a candidate must make, in (0, 1]: 1, all of it. Less lets
    /// an obstacle shorten the move in or away rather than stop the candidate; a move stopped
    /// short for any other reason (out of reach, a jump) still stops it.
    pub min_fraction: f32,
}

impl TaskOptions {
    /// Validates the common task options and the options of each underlying solver. This also
    /// checks stages a particular candidate may never reach.
    pub fn check(&self) -> Result<()> {
        check_options(self)?;
        self.ik.check()?;
        self.plan.check()
    }
}

impl Default for TaskOptions {
    fn default() -> Self {
        Self {
            ik: IkOptions::default(),
            plan: PlanOptions::default(),
            tool_speed: Some(0.1),
            tool_speed_near: None,
            min_fraction: 1.0,
        }
    }
}

/// A task's steps, in the order they are checked.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum TaskStep {
    /// The start, checked for collision. A task without its transit skips it.
    Start,
    /// IK at the grasp or release, using a free configuration found without the collision push
    /// if the original seeds missed.
    Reach,
    /// The turn of an articulation ([`Stroke::Turn`]), the hand following the grasp about the
    /// screw from a configuration at the grasp: checked before the straight moves, which then run
    /// from the configurations that make it. A pick, a place or a handover skips it.
    Turn,
    /// The straight draw of an articulation ([`Stroke::Pull`]), checked from each configuration at
    /// the grasp, as a turn is.
    Pull,
    /// The straight move in, to there.
    Approach,
    /// The straight move away: lifting the object, or backing off from it.
    Depart,
    /// The planned path from the start to where the move in begins. A task without its transit
    /// skips it.
    Transit,
    /// Timing its motions: no timing keeps them within the joints' limits, as where gravity alone
    /// needs more torque than a joint has carrying the object ([`RobotOptions::torque`]).
    ///
    /// [`RobotOptions::torque`]: crate::RobotOptions::torque
    Timing,
}

impl fmt::Display for TaskStep {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            TaskStep::Start => "the start",
            TaskStep::Reach => "the grasp or release",
            TaskStep::Turn => "the turn",
            TaskStep::Pull => "the draw",
            TaskStep::Approach => "the move in",
            TaskStep::Depart => "the move away",
            TaskStep::Transit => "the transit",
            TaskStep::Timing => "timing",
        })
    }
}

const STEPS: [TaskStep; 6] = [
    TaskStep::Start,
    TaskStep::Reach,
    TaskStep::Turn,
    TaskStep::Approach,
    TaskStep::Depart,
    TaskStep::Transit,
];

/// A task's motions by one candidate, and what they change (`effect`): a pick's is what the hand
/// then holds ([`Held`]), a place's where the object was set down ([`Placed`]), a turn's
/// `Some` of the obstacle after the turn, a pull's `None`, a handover's what the taker
/// holds and where ([`Handed`](crate::Handed)).
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct TaskPlan<E> {
    /// The candidate: its index among the task's grasps or releases (for a pick by two hands,
    /// its pairs, [`Pick::also`]).
    pub candidate: usize,
    /// Its hold's or release's cost ([`Hold::cost`], [`Release::cost`]), the sum of a pair's; 0
    /// for a handover's.
    pub cost: f32,
    /// The planned path from the start to where the move in begins; none for a task that leaves
    /// its transit out.
    pub transit: Option<Trajectory>,
    /// The straight move in. The gripper closes (pick, turn, pull) or opens (place) at its end; in
    /// a handover the taker's closes, then the giver's opens. Two hands that pick up an object
    /// together move in one after the other, and both grippers close at its end.
    pub approach: Trajectory,
    /// An articulation's stroke ([`Stroke`]), from where the move in ends to where the move away
    /// starts: the hand turning the object or drawing it along its line, the fingers closed on
    /// it. Open the gripper after it. Every [`articulate`] plan has one; a pick's, a place's and a
    /// handover's none.
    pub stroke: Option<Trajectory>,
    /// The straight move away: holding the object after a pick; the giver's after a handover.
    pub depart: Trajectory,
    /// What the task changed.
    pub effect: E,
}

/// Where a place left the object it set down: the plan's effect ([`TaskPlan::effect`]).
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Placed {
    /// The object where it was set down, to add to the world. After a place onto what another
    /// hand holds, it rides there ([`Placed::onto`]): leave it out of a world for a call that
    /// holds that.
    pub object: Obstacle,
    /// For an object of several shapes ([`Held::parts`]) or one that carries others
    /// ([`Held::carries`]), each of its parts and then each of those where it then stands, in the
    /// world's frame and in their order, to add to the world with `object`: empty for the rest.
    pub carried: Vec<Obstacle>,
    /// For a release with a positive drop ([`Release::drop`]), the released object as the move
    /// away is checked against it: the object and then each of its parts, each enclosing it where
    /// it is let go, where it lands and the way between. Check the follower against these with
    /// the releasing fingers allowed to touch them. Empty for a release without a drop.
    pub falling: Vec<Obstacle>,
    /// For a place that says how far its hand may open ([`Place::open`]), which of those the hand
    /// lets go at and moves away with, by index; none for one that names none.
    pub opening: Option<usize>,
    /// For a place onto what another hand holds ([`Place::onto`]), that hold as it is now: its
    /// [`Held::carries`] with the object and its parts appended, where the plan sets them down in
    /// the frame of what holds it (whose pose is
    /// `robot.ee_pose(q, onto.hand).mul_pose(onto.grasp.inverse())` where the hand lets go), less
    /// the release's drop. Every call after that holds it carries the object. None for a place
    /// onto nothing a hand holds.
    pub onto: Option<Held>,
}

impl<E> TaskPlan<E> {
    /// Its motions in the order they run: the transit if it has one, the move in, the stroke if
    /// it has one, then the move away.
    pub fn motions(&self) -> impl Iterator<Item = &Trajectory> {
        let transit = self.transit.iter().chain([&self.approach]);
        transit.chain(self.stroke.iter()).chain([&self.depart])
    }

    /// Seconds its motions take, one after another.
    #[must_use]
    pub fn duration(&self) -> f32 {
        self.motions().map(Trajectory::duration).sum()
    }

    /// Where the move in begins, its first control point: where the transit ends, or a way planned
    /// apart must.
    #[must_use]
    pub fn begin(&self) -> &[f32] {
        &self.approach.control_points[..self.approach.dof]
    }

    /// Where the departure comes to rest, its last control point: the start of the next task.
    #[must_use]
    pub fn end(&self) -> &[f32] {
        let points = &self.depart.control_points;
        &points[points.len() - self.depart.dof..]
    }
}

/// Where one candidate stopped, by the step it did not get past ([`CandidateStop::step`]), and what
/// stopped it there.
///
/// A collision says what collides ([`Device::contacts`]), nearest first: at the start, at the IK
/// solution with the most clearance that reaches the grasp or release, holding the object at the
/// solution nearest the rest where every one collides holding it (a place), or at the straight
/// move's or the stroke's next step. Obstacles are numbered as in the world of the task's step (its
/// world, or on the move away its `depart_world`). The object a place sets down or a handover
/// passes, where it stands, is [`WorldPart::Object`], what rides on it ([`Held::carries`])
/// [`WorldPart::Rider`], and in a place onto what another hand holds ([`Place::onto`]) what rides
/// on that hold, which nothing may touch, [`WorldPart::OntoRider`].
#[derive(Clone, Debug, PartialEq)]
pub enum CandidateStop {
    /// The start collides, with these.
    Start {
        /// What collides, nearest first.
        contacts: Vec<Contact>,
    },
    /// No configuration at the grasp or release: out of reach ([`ToolPathStop::Unreachable`],
    /// IK missed even without the collision push), or every one collides
    /// ([`ToolPathStop::Collision`]). A part of a placed object sunk into a support where it lands
    /// stops its release here, each support it is in named with what the hand holds
    /// ([`RobotPart::Held`]) and how deep the part goes (a negative distance). Never a jump.
    Reach(ToolPathStop),
    /// The turn of an articulation ([`Stroke::Turn`]) stopped short from every configuration at
    /// the grasp.
    Turn {
        /// How far the hand turned before it stopped (radians, signed as the task's angle), from
        /// the configuration at the grasp that turned it farthest.
        turned: f32,
        /// Why that one stopped.
        why: ToolPathStop,
    },
    /// The draw of an articulation ([`Stroke::Pull`]) stopped short from every configuration at
    /// the grasp.
    Pull {
        /// How far the hand drew it before it stopped (meters, signed as the task's distance),
        /// from the configuration at the grasp that drew it farthest.
        pulled: f32,
        /// Why that one stopped.
        why: ToolPathStop,
    },
    /// The straight move in stopped short.
    Approach(ToolPathStop),
    /// The straight move away stopped short.
    Depart(ToolPathStop),
    /// The move in begins where the task's constraints break, so no transit is planned to it.
    Constrained,
    /// No transit was planned: why. [`PlanFailure::GoalCollides`] where the move in begins
    /// collides in the transit's world, which does not let the object touch what it may touch
    /// from there on, as an object lowered into what another hand holds from too near.
    Transit(PlanFailure),
    /// No timing keeps its motions within the joints' limits, as where gravity alone needs more
    /// torque than a joint has carrying the object ([`RobotOptions::torque`]).
    ///
    /// [`RobotOptions::torque`]: crate::RobotOptions::torque
    Timing,
}

impl CandidateStop {
    /// The step it did not get past.
    #[must_use]
    pub fn step(&self) -> TaskStep {
        match self {
            Self::Start { .. } => TaskStep::Start,
            Self::Reach(_) => TaskStep::Reach,
            Self::Turn { .. } => TaskStep::Turn,
            Self::Pull { .. } => TaskStep::Pull,
            Self::Approach(_) => TaskStep::Approach,
            Self::Depart(_) => TaskStep::Depart,
            Self::Constrained | Self::Transit(_) => TaskStep::Transit,
            Self::Timing => TaskStep::Timing,
        }
    }

    /// What collides where it stopped, nearest first: at the start, at the grasp or release, on a
    /// straight move or the stroke, or where the transit starts or ends. Empty where no collision
    /// stopped it.
    #[must_use]
    pub fn contacts(&self) -> &[Contact] {
        match self {
            Self::Start { contacts }
            | Self::Transit(
                PlanFailure::StartCollides { contacts }
                | PlanFailure::GoalCollides { contacts }
                | PlanFailure::MotionConflict { contacts, .. },
            ) => contacts,
            Self::Reach(why)
            | Self::Turn { why, .. }
            | Self::Pull { why, .. }
            | Self::Approach(why)
            | Self::Depart(why) => match why {
                ToolPathStop::Collision { contacts, .. } => contacts,
                ToolPathStop::Unreachable { .. }
                | ToolPathStop::Jump { .. }
                | ToolPathStop::Stationary => &[],
            },
            Self::Transit(
                PlanFailure::GoalUnreachable { .. }
                | PlanFailure::NoPath
                | PlanFailure::NoSpline
                | PlanFailure::OutOfTime,
            )
            | Self::Constrained
            | Self::Timing => &[],
        }
    }

    /// How a sentence counts it: out of reach, colliding or jumping, or none of those.
    fn kind(&self) -> Option<&'static str> {
        let why = match self {
            Self::Start { .. }
            | Self::Transit(
                PlanFailure::GoalCollides { .. } | PlanFailure::MotionConflict { .. },
            ) => {
                return Some("colliding");
            }
            Self::Reach(why)
            | Self::Turn { why, .. }
            | Self::Pull { why, .. }
            | Self::Approach(why)
            | Self::Depart(why) => why,
            Self::Transit(
                PlanFailure::StartCollides { .. }
                | PlanFailure::GoalUnreachable { .. }
                | PlanFailure::NoPath
                | PlanFailure::NoSpline
                | PlanFailure::OutOfTime,
            )
            | Self::Constrained
            | Self::Timing => return None,
        };
        Some(match why {
            ToolPathStop::Unreachable { .. } => "out of reach",
            ToolPathStop::Collision { .. } => "colliding",
            ToolPathStop::Jump { .. } => "jumping",
            ToolPathStop::Stationary => "stationary",
        })
    }
}

impl fmt::Display for CandidateStop {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let step = self.step();
        match self {
            Self::Start { contacts } => write!(f, "at {step}: collides{}", Nearest(contacts)),
            Self::Reach(why) | Self::Approach(why) | Self::Depart(why) => {
                write!(f, "at {step}: {why}")
            }
            Self::Turn { turned, why } => {
                write!(f, "at {step}: {why}, after turning {turned:.3} rad")
            }
            Self::Pull { pulled, why } => {
                write!(f, "at {step}: {why}, after drawing {:.1} mm", 1e3 * pulled)
            }
            Self::Constrained => write!(
                f,
                "at {step}: the move in begins where the task's constraints break"
            ),
            Self::Transit(failure) => write!(f, "at {step}: {failure}"),
            Self::Timing => write!(
                f,
                "no timing keeps its motions within the joints' torque limits"
            ),
        }
    }
}

/// Why none of a task's candidates got through: each one's step and reason, in the task's order.
#[derive(Clone, Debug, PartialEq)]
pub struct TaskFailure {
    /// Per candidate: where it stopped.
    pub candidates: Vec<CandidateStop>,
}

impl TaskFailure {
    /// The furthest step a candidate got to.
    #[must_use]
    pub fn step(&self) -> TaskStep {
        self.candidates
            .iter()
            .map(CandidateStop::step)
            .max()
            .unwrap_or(TaskStep::Start)
    }

    /// How many candidates stopped at `step`.
    #[must_use]
    pub fn at(&self, step: TaskStep) -> usize {
        self.candidates.iter().filter(|c| c.step() == step).count()
    }
}

impl fmt::Display for TaskFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let n = self.candidates.len();
        if self.at(TaskStep::Start) == n {
            return write!(f, "the start collides");
        }
        write!(f, "none of {n} candidates got through:")?;
        let mut first = true;
        for step in [
            TaskStep::Start,
            TaskStep::Reach,
            TaskStep::Turn,
            TaskStep::Pull,
            TaskStep::Approach,
            TaskStep::Depart,
            TaskStep::Transit,
            TaskStep::Timing,
        ] {
            let here: Vec<&CandidateStop> = self
                .candidates
                .iter()
                .filter(|c| c.step() == step)
                .collect();
            if here.is_empty() {
                continue;
            }
            let doing = match step {
                TaskStep::Start => "starting in collision",
                TaskStep::Reach => "at the grasp or release",
                TaskStep::Turn => "turning",
                TaskStep::Pull => "pulling",
                TaskStep::Approach => "moving in",
                TaskStep::Depart => "moving away",
                TaskStep::Transit => "planning the transit",
                TaskStep::Timing => "timed past a joint's torque limit",
            };
            write!(f, "{} {} {doing}", if first { "" } else { "," }, here.len())?;
            first = false;
            let count = |kind: &str| here.iter().filter(|c| c.kind() == Some(kind)).count();
            let reasons: Vec<String> = ["out of reach", "colliding", "jumping", "stationary"]
                .into_iter()
                .map(|what| (count(what), what))
                .filter(|&(k, _)| k > 0)
                .map(|(k, what)| format!("{k} {what}"))
                .collect();
            if !reasons.is_empty() {
                write!(f, " ({})", reasons.join(", "))?;
            }
        }
        Ok(())
    }
}

/// A task's answer: the motions of every candidate that got through, least cost first and the
/// quickest among equals ([`TaskPlan::cost`]), never none; or where each candidate stopped.
pub(crate) type Outcome<E> = std::result::Result<Vec<TaskPlan<E>>, TaskFailure>;

/// Picks up each task's object, trying each of its grasps. IK solves at the grasp, where the
/// fingers ([`Robot::finger_links`], or the hand's links if it has none) may touch the object, and
/// the move in runs backward from there. The move away holds the object, which may touch what it
/// rests on. Run the transit and the approach, close the gripper, then run the departure holding
/// the object ([`Held::attachment`], on the robot relocked at [`Held::locked`]). A pick by two
/// hands ([`Pick::also`]) tries pairs of grasps, both hands' fingers free to touch the object.
pub fn pick(
    device: &Device,
    worlds: &Worlds,
    tasks: &[Pick],
    o: &TaskOptions,
) -> Result<Vec<std::result::Result<Vec<TaskPlan<Held>>, TaskFailure>>> {
    let corrected = device
        .robot()
        .correct_starts(tasks, "task", |t| &t.start, |t| &mut t.start)?;
    check_picks(device.robot(), worlds, &corrected, o)?;
    let holding: Vec<&[Held]> = corrected.iter().map(|t| &t.holding[..]).collect();
    held::by_task_hold(device, worlds, &holding, |device, numbers| {
        let tasks = held::subset(&corrected, numbers);
        if tasks.iter().any(|t| t.also.is_some()) {
            return by_pairs(device, worlds, &tasks, numbers, o);
        }
        by_grasps(device, worlds, &tasks, o, picked)
    })
}

/// Each task's plans by its grasps, as [`Pick::enough`] and [`Hold::locked`] say how a pick's are
/// tried, `each` ([`picked`] or [`articulated`]) running checked tasks with some of their grasps
/// that keep the robot's locked joints as its device's robot has them.
fn by_grasps<T: Gripping, E: Send>(
    device: &Device,
    worlds: &Worlds,
    tasks: &[T],
    o: &TaskOptions,
    each: impl Fn(&Device, &Worlds, &[T], &TaskOptions) -> Result<Vec<Outcome<E>>> + Sync,
) -> Result<Vec<Outcome<E>>> {
    device.check_worlds(worlds)?;
    let whole = |t: &T| t.plans_wanted().is_none() && t.holds().iter().all(|h| h.locked.is_empty());
    if tasks.iter().all(whole) {
        return each(device, worlds, tasks, o);
    }
    let counts: Vec<usize> = tasks.iter().map(|t| t.holds().len()).collect();
    let enough: Vec<Option<usize>> = tasks.iter().map(Gripping::plans_wanted).collect();
    let outcomes = in_waves(&counts, &enough, |next| {
        // A relocked robot for each set of locked joints' values, and for it each task with
        // the grasps that keep them, a batch of their own, the groups in parallel; a device
        // for it builds nothing, and the worlds stay valid.
        let mut groups: Vec<Group<'_>> = vec![];
        for (i, t) in tasks.iter().enumerate() {
            for grasp in next[i].clone() {
                let locked = &t.holds()[grasp].locked;
                let k = groups.iter().position(|g| g.locked == locked);
                let k = k.unwrap_or_else(|| {
                    groups.push(Group {
                        locked,
                        tasks: vec![],
                    });
                    groups.len() - 1
                });
                match groups[k].tasks.last_mut() {
                    Some((task, grasps)) if *task == i => grasps.push(grasp),
                    _ => groups[k].tasks.push((i, vec![grasp])),
                }
            }
        }
        let results: Vec<Vec<Outcome<E>>> = device.in_turns(&mut groups, |_, group| {
            let mine: Vec<T> = group
                .tasks
                .iter()
                .map(|(i, grasps)| tasks[*i].by(grasps))
                .collect();
            if group.locked.is_empty() {
                each(device, worlds, &mine, o)
            } else {
                let relocked = device.with_robot(&device.robot().relock(group.locked)?)?;
                each(&relocked, worlds, &mine, o)
            }
        })?;
        let mut wave: Vec<Wave<E>> = tasks.iter().map(|_| Wave::default()).collect();
        for (group, result) in groups.iter().zip(results) {
            for ((i, grasps), outcome) in group.tasks.iter().zip(result) {
                wave[*i].take(outcome, |k| grasps[k]);
            }
        }
        Ok(wave)
    })?;
    Ok(outcomes)
}

/// What some of a task's candidates came to: the plans of those that got through, and where the
/// others stopped where none did, each numbered as the task's candidates are.
pub(crate) struct Wave<E> {
    plans: Vec<TaskPlan<E>>,
    stops: Vec<(usize, CandidateStop)>,
}

impl<E> Default for Wave<E> {
    fn default() -> Self {
        Self {
            plans: vec![],
            stops: vec![],
        }
    }
}

impl<E> Wave<E> {
    /// Adds the `outcome` of a call given some of the task's candidates, the call's `k`th being
    /// the task's `numbered(k)`th.
    pub(crate) fn take(&mut self, outcome: Outcome<E>, numbered: impl Fn(usize) -> usize) {
        match outcome {
            Ok(found) => self.plans.extend(found.into_iter().map(|plan| TaskPlan {
                candidate: numbered(plan.candidate),
                ..plan
            })),
            Err(failure) => {
                let stops = failure.candidates.into_iter().enumerate();
                self.stops
                    .extend(stops.map(|(k, stop)| (numbered(k), stop)));
            }
        }
    }
}

/// Each task's plans by its candidates tried in their order: all of them (`counts`, per task),
/// or, where only some plans will do (`enough`), [`FEW`] of them and then twice as many each
/// time until that many have got through. `tried` plans the candidates it is given per task
/// (none for a task that has enough) and says what they came to. A task's plans are the first
/// that many in its candidates' order, least cost first and the quickest among equals
/// ([`by_cost`]); one without a plan has tried every candidate, and says where each stopped.
pub(crate) fn in_waves<E>(
    counts: &[usize],
    enough: &[Option<usize>],
    mut tried: impl FnMut(&[Range<usize>]) -> Result<Vec<Wave<E>>>,
) -> Result<Vec<Outcome<E>>> {
    let mut plans: Vec<Vec<TaskPlan<E>>> = counts.iter().map(|_| vec![]).collect();
    let mut stops: Vec<Vec<Option<CandidateStop>>> =
        counts.iter().map(|&count| vec![None; count]).collect();
    // How many of each task's candidates have been tried, and how many more a task that wants
    // only some plans tries at a time.
    let mut from = vec![0; counts.len()];
    let mut few = FEW;
    loop {
        let next = (0..counts.len()).map(|i| {
            let more = match enough[i] {
                Some(enough) if plans[i].len() >= enough => 0,
                Some(enough) => few.max(enough),
                None => counts[i],
            };
            from[i]..counts[i].min(from[i] + more)
        });
        let next: Vec<Range<usize>> = next.collect();
        if next.iter().all(Range::is_empty) {
            break;
        }
        for (i, wave) in tried(&next)?.into_iter().enumerate() {
            plans[i].extend(wave.plans);
            for (candidate, stop) in wave.stops {
                stops[i][candidate] = Some(stop);
            }
            from[i] = next[i].end;
        }
        few *= 2;
    }
    let outcomes = plans.into_iter().zip(stops).zip(enough);
    let outcomes = outcomes.map(|((mut plans, stops), enough)| {
        if plans.is_empty() {
            let candidates = stops.into_iter();
            return Err(TaskFailure {
                candidates: candidates
                    .map(|stop| stop.expect("a task without a plan has tried every candidate"))
                    .collect(),
            });
        }
        plans.sort_by_key(|plan| plan.candidate);
        plans.truncate(enough.unwrap_or(usize::MAX));
        plans.sort_by(by_cost);
        Ok(plans)
    });
    Ok(outcomes.collect())
}

/// How many grasps a pick that wants only some plans ([`Pick::enough`]) tries first, and how
/// many releases a place that does ([`Place::enough`]), or meetings by a grasp each a handover
/// ([`Handover::enough`](crate::Handover::enough)): enough that their IK is one batch worth
/// sending, and twice as many each time after.
const FEW: usize = 32;

/// The order a task's plans come back in: least cost first, the quickest among equals, and of
/// those as quick, in the order they came.
fn by_cost<E>(a: &TaskPlan<E>, b: &TaskPlan<E>) -> std::cmp::Ordering {
    let cost = a.cost.partial_cmp(&b.cost);
    cost.expect("costs are checked finite")
        .then_with(|| a.duration().total_cmp(&b.duration()))
}

/// The candidates of a call's places that open their fingers alike where they let go, each with
/// its world among those the hands back off in.
struct Opening<'a, 'c> {
    open: &'a HashMap<String, f32>,
    worlds: Vec<WorldId>,
    candidates: Vec<&'c mut Candidate>,
}

/// The grasps of a call's picks or turns that keep the robot's locked joints at one set of values.
struct Group<'a> {
    locked: &'a HashMap<String, f32>,
    /// Each task with one, and its grasps that do, in order.
    tasks: Vec<(usize, Vec<usize>)>,
}

/// That `robot` can pick these tasks in `worlds` with options `o`.
fn check_picks(robot: &Robot, worlds: &Worlds, tasks: &[Pick], o: &TaskOptions) -> Result<()> {
    check_options(o)?;
    // The locked joints' values found good, each once however many grasps keep them.
    let mut checked: Vec<&HashMap<String, f32>> = vec![];
    for (i, t) in tasks.iter().enumerate() {
        let world = check_task(
            robot,
            worlds,
            i,
            &Steps::of_pick(t),
            &t.start,
            ("hand", t.hand),
            &t.holding,
        )?;
        t.check_parts(world, format_args!("task {i}"))?;
        if let Some(body) = &t.body {
            ensure_input!(
                !matches!(body.shape.shape, Shape::Sdf { .. }),
                "task {i}: a distance grid cannot be carried as the pick body"
            );
            body.shape
                .check()
                .map_err(|e| input!("task {i}: pick body {:?} {e}", body.shape))?;
        } else {
            check_object(world, i, t.object.0, "picked up")?;
        }
        check_poses(i, "grasp", t.grasps.iter().map(|h| &h.pose))?;
        ensure_input!(
            t.approach.is_finite()
                && t.approach > 0.0
                && t.lift.is_finite()
                && t.lift != Vec3::ZERO,
            "task {i} needs a positive approach and a finite lift that moves, got {} m and {}",
            t.approach,
            t.lift
        );
        check_support(i, world, &t.support, Some(t.object))?;
        check_tries(robot, i, t, &mut checked)?;
        if let Some(also) = &t.also {
            check_second(robot, i, t, also, &mut checked)?;
        }
    }
    Ok(())
}

/// The obstacles' numbers, as a message prints them: `[2, 3]`.
fn numbers(obstacles: &[ObstacleId]) -> Vec<usize> {
    obstacles.iter().map(|o| o.0).collect()
}

/// That task `i`'s `object` is one of `world`'s obstacles and can be gripped to be `done` so: not
/// a distance grid.
fn check_object(world: &World, i: usize, object: usize, done: &str) -> Result<()> {
    let obstacle = world
        .get(ObstacleId(object))
        .ok_or_else(|| input!("task {i}: obstacle {object} is not in the world"))?;
    ensure_input!(
        !matches!(obstacle.shape, Shape::Sdf { .. }),
        "task {i}: obstacle {object} is a distance grid, which cannot be {done}"
    );
    Ok(())
}

/// That task `i` wants at least one plan and holds by grasps of finite cost that keep locked
/// joints the robot has at values it may take: each set of values checked once among those in
/// `checked`.
fn check_tries<'a>(
    robot: &Robot,
    i: usize,
    t: &'a impl Gripping,
    checked: &mut Vec<&'a HashMap<String, f32>>,
) -> Result<()> {
    ensure_input!(
        t.plans_wanted() != Some(0),
        "task {i}: at least one plan must be enough, got 0"
    );
    check_costs(i, "grasp", t.holds().iter().map(|h| h.cost))?;
    for (grasp, hold) in t.holds().iter().enumerate() {
        if !checked.contains(&&hold.locked) {
            held::check_locked(robot, &hold.locked, &format!("task {i}, grasp {grasp}"))?;
            checked.push(&hold.locked);
        }
    }
    Ok(())
}

/// That each of task `i`'s candidates (its grasps or releases, called `what`) costs a finite
/// amount.
fn check_costs(i: usize, what: &str, costs: impl Iterator<Item = f32>) -> Result<()> {
    let mut costs = costs.enumerate();
    if let Some((k, cost)) = costs.find(|(_, cost)| !cost.is_finite()) {
        return Err(input!(
            "task {i}: {what} {k} must cost a finite amount, got {cost}"
        ));
    }
    Ok(())
}

/// [`pick`] for checked tasks that keep the robot's locked joints as `device`'s robot has them.
fn picked(
    device: &Device,
    worlds: &Worlds,
    tasks: &[Pick],
    o: &TaskOptions,
) -> Result<Vec<Outcome<Held>>> {
    let robot = device.robot();
    let mut candidates = vec![];
    for (t, task) in tasks.iter().enumerate() {
        let object = worlds[task.world.0][task.object].pose.rigid();
        for (index, hold) in task.grasps.iter().enumerate() {
            let at = object.mul_pose(hold.pose.rigid());
            let poses = [
                behind(at, task.approach),
                at,
                Pose::new(at.position + task.lift, at.rotation),
            ];
            let steps = Steps::of_pick(task);
            let mut c = Candidate::new(t, index, &steps, task.hand, &task.start, poses);
            if task.also.is_some() {
                let held = held(task, worlds, index);
                c.partner = Some(Partner::picking(robot, task, held, object, index));
            }
            candidates.push(c);
        }
    }

    // Starts clear of everything, the object included.
    let worlds_of: Vec<WorldId> = tasks
        .iter()
        .map(|t| Steps::of_pick(t).transit_world)
        .collect();
    start(
        device,
        worlds,
        &mut live(&mut candidates, TaskStep::Start),
        &worlds_of,
    )?;

    // The grasp and the move in to it, the fingers touching the object.
    if !live(&mut candidates, TaskStep::Reach).is_empty() {
        let touching: Vec<World> = tasks
            .iter()
            .map(|t| {
                let mut w = worlds[t.world.0].clone();
                let links = |hand: Hand| match t.body {
                    Some(_) => robot.finger_links(hand),
                    None => fingers(robot, hand),
                };
                let mut touching = links(t.hand);
                if let Some(also) = &t.also {
                    touching.extend(links(also.hand));
                }
                let parts = std::iter::once(t.object).chain(t.parts.iter().copied());
                for part in parts {
                    w[part].touch.push(Touch::new(touching.clone()));
                }
                w
            })
            .collect();
        let touching = device.upload(&touching)?;
        reach(
            device,
            &touching,
            &mut live(&mut candidates, TaskStep::Reach),
            &by_task,
            &o.ik,
        )?;
        let mut moving = live(&mut candidates, TaskStep::Approach);
        straight(device, &touching, &mut moving, &by_task, Leg::In, o)?;
    }

    // Away with the object, as each grasp holds it, touching what it rests on: on a device per
    // way of holding it (candidates that hold theirs alike share one), each built and run in
    // parallel. Holders for one hand name the held object's link alike, so one upload per hand
    // serves them all.
    let departing = live(&mut candidates, TaskStep::Depart);
    if !departing.is_empty() {
        let mut alike: Vec<(Held, Vec<&mut Candidate>)> = vec![];
        for c in departing {
            let holding = held(&tasks[c.task], worlds, c.index);
            match alike.iter_mut().find(|(h, _)| *h == holding) {
                Some((_, group)) => group.push(c),
                None => alike.push((holding, vec![c])),
            }
        }
        let holding: Vec<&Held> = alike.iter().map(|(h, _)| h).collect();
        let fitted = Fitted::new(device, robot, &holding)?;
        let holder = |k: usize, held: &Held| fitted.holder(device, robot, k, held);
        // The worlds a hand lifts in: each without its object, the held link of that hand's
        // tasks touching their supports.
        let removed: Vec<_> = tasks.iter().map(Pick::leaving).collect();
        let lifting = |hand: Hand| {
            tasks
                .iter()
                .zip(&removed)
                .map(|(t, parts)| t.lift_in(&worlds[Steps::of_pick(t).depart_world.0], parts, hand))
                .collect::<Result<Vec<World>>>()
        };
        let mut lifted: Vec<(Hand, Worlds)> = vec![];
        for (k, (holding, _)) in alike.iter().enumerate() {
            if lifted.iter().all(|(hand, _)| *hand != holding.hand) {
                lifted.push((
                    holding.hand,
                    holder(k, holding)?.upload(&lifting(holding.hand)?)?,
                ));
            }
        }
        device.in_turns(&mut alike, |k, (holding, group)| {
            let (_, uploaded) = lifted
                .iter()
                .find(|(hand, _)| *hand == holding.hand)
                .expect("every hand that lifts has its worlds");
            // Built where it is used, so that building one overlaps the other groups' moves.
            straight(
                &holder(k, holding)?,
                uploaded,
                group,
                &by_task,
                Leg::Away,
                o,
            )?;
            Ok(())
        })?;
    }

    // From the start, around the object.
    let constraints: Vec<&[HandConstraint]> = tasks.iter().map(|t| &t.constraints[..]).collect();
    transit(
        device,
        worlds,
        &mut live(&mut candidates, TaskStep::Transit),
        &constraints,
        &o.plan,
    )?;

    let picked = |c: &Candidate| held(&tasks[c.task], worlds, c.index);
    let outcomes = choose(
        device,
        tasks.len(),
        &candidates,
        o,
        |c| (picked(c), tasks[c.task].grasps[c.index].cost),
        // What it picks weighs on the move away.
        |c| Ok([None, None, picked(c).carried(robot)?]),
        None,
    )?;
    Ok(outcomes)
}

/// Sets down each task's held object, trying each of its releases. IK solves where the hand lets
/// go, holding the object, which may touch what it is set on there and on the move in, run backward
/// from there. Run transit and approach holding the object, open the gripper, then follow the
/// departure. The releasing fingers may touch the object. When a fall is specified, check the
/// follower against the plan's `falling` obstacles through departure ([`Placed`]). Verify the
/// expected landing at its `object` after release. If the task specifies [`Place::open`], the solver keeps the fingers
/// at the holding aperture until release, then backs off at the first clear opening
/// ([`Placed::opening`]): open the gripper that far, and follow the departure on the robot
/// relocked there. A task that says how many plans will do ([`Place::enough`]) tries its releases
/// in their order until that many have got through. `device` is the robot's without the object;
/// each task's `held` is attached to it here. What two hands hold ([`Held::also`]) they set down
/// together ([`Place::held`]), the transit keeping both at their grasps. What the object carries
/// ([`Held::carries`]) is set down with it: the move away's world has each where it then stands,
/// which no hand may touch, and the plan says where ([`Placed::carried`]). A place onto what
/// another hand holds ([`Place::onto`]) gives that hold carrying the object ([`Placed::onto`]).
pub fn place(
    device: &Device,
    worlds: &Worlds,
    tasks: &[Place],
    o: &TaskOptions,
) -> Result<Vec<std::result::Result<Vec<TaskPlan<Placed>>, TaskFailure>>> {
    let corrected = device
        .robot()
        .correct_starts(tasks, "task", |t| &t.start, |t| &mut t.start)?;
    check_places(device.robot(), worlds, &corrected, o)?;
    let holding: Vec<&[Held]> = corrected.iter().map(|t| &t.holding[..]).collect();
    held::by_task_hold(device, worlds, &holding, |device, numbers| {
        let tasks = held::subset(&corrected, numbers);
        if tasks.iter().any(|t| t.onto.is_some()) {
            onto_held(device, worlds, &tasks, o)
        } else {
            tried(device, worlds, &tasks, o, None)
        }
    })
}

fn check_places(robot: &Robot, worlds: &Worlds, tasks: &[Place], o: &TaskOptions) -> Result<()> {
    check_options(o)?;
    // The openings checked so far: tasks that offer the same ones check them once.
    let mut opened: Vec<&HashMap<String, f32>> = vec![];
    for (i, t) in tasks.iter().enumerate() {
        let world = check_task(
            robot,
            worlds,
            i,
            &Steps::of_place(t),
            &t.start,
            ("held.hand", t.held.hand),
            &t.holding,
        )?;
        t.held
            .check_for_task(robot, worlds, &t.holding, &format!("task {i}: held"))?;
        if let Some(onto) = &t.onto {
            check_onto(robot, worlds, i, t, onto)?;
        }
        if let Some(idle) = &t.idle {
            ensure_input!(
                idle.len() == robot.dof(),
                "task {i}: idle joints need a configuration of {} values, got {}",
                robot.dof(),
                idle.len()
            );
            let within = |j: usize| {
                let [lo, hi] = robot.bounds(j);
                idle[j].is_finite() && idle[j] >= lo && idle[j] <= hi
            };
            // The joints the idle configuration counts for: those no hand that holds the object
            // moves, nor one that holds what it is set on.
            let supporting = t.onto.iter().flat_map(Held::hands).map(|(hand, _)| hand);
            let also: Vec<usize> = (t.held.also.iter().map(|grip| grip.hand))
                .chain(supporting)
                .flat_map(|hand| robot.hand_joints(hand))
                .collect();
            let mut waiting = robot.idle_joints(t.held.hand).into_iter();
            if let Some(j) = waiting.find(|j| !also.contains(j) && !within(*j)) {
                return Err(input!(
                    "task {i}: idle joint {j} at {}, outside its limits",
                    idle[j]
                ));
            }
        }
        if !t.held.also.is_empty() {
            check_two_hands(robot, i, t)?;
        }
        check_poses(i, "release", t.releases.iter().map(|r| &r.pose))?;
        let mut drops = t.releases.iter().enumerate();
        if let Some((k, r)) = drops.find(|(_, r)| !(r.drop.is_finite() && r.drop >= 0.0)) {
            return Err(input!(
                "task {i}: release {k} needs a finite drop of at least 0, got {} m",
                r.drop
            ));
        }
        check_costs(i, "release", t.releases.iter().map(|r| r.cost))?;
        ensure_input!(
            t.lower.is_finite()
                && t.lower != Vec3::ZERO
                && t.retreat.is_finite()
                && t.retreat > 0.0,
            "task {i} needs a finite lowering that moves and a positive retreat, got {} and {} m",
            t.lower,
            t.retreat
        );
        check_support(i, world, &t.support, None)?;
        ensure_input!(
            t.enough != Some(0),
            "task {i}: at least one plan must be enough, got 0"
        );
        for (k, open) in t.open.iter().enumerate() {
            if !opened.contains(&open) {
                held::check_locked(robot, open, &format!("task {i}: opening {k}"))?;
                opened.push(open);
            }
        }
    }
    Ok(())
}

/// What a place's object is set on that other hands hold ([`Place::onto`]), on the device that
/// holds it: the hold, the joints that move it, and where the hold carries others
/// ([`Held::carries`]), a device holding it without them, for the steps where the object may
/// touch it.
struct Onto<'a> {
    held: &'a Held,
    still: Vec<usize>,
    bare: Option<Device>,
}

impl Onto<'_> {
    /// Where the support's frame is where `robot` stands at `q`.
    fn support_at(&self, robot: &Robot, q: &[f32]) -> Pose {
        robot
            .ee_pose(q, self.held.hand)
            .mul_pose(self.held.grasp.rigid().inverse())
    }

    /// The hold after an object's `shapes` (it and its parts), in the world's frame, are set on it
    /// where `robot` lets go at `q`: carrying them too, each in its own frame.
    fn carrying(&self, robot: &Robot, q: &[f32], shapes: &[Obstacle]) -> Held {
        let on = self.support_at(robot, q).inverse();
        let mut held = self.held.clone();
        let placed = shapes.iter().map(|s| s.placed(on.mul_pose(s.pose.rigid())));
        held.carries.extend(placed);
        held
    }

    /// What rides on the support, in the world's frame, where `robot` stands at `start`: where
    /// it stays through the place, whose joints that move the support stay at the start.
    fn riders_at<'b>(
        &'b self,
        robot: &'b Robot,
        start: &'b [f32],
    ) -> impl Iterator<Item = Obstacle> + 'b {
        let support = (!self.held.carries.is_empty()).then(|| self.support_at(robot, start));
        support
            .into_iter()
            .flat_map(|support| self.held.carried_at(support))
    }

    /// The device the object may touch the support on: one holding it without what rides on it,
    /// which stands in those steps' worlds instead, where it carries anything.
    fn touched_on<'b>(&'b self, device: &'b Device) -> &'b Device {
        self.bare.as_ref().unwrap_or(device)
    }
}

/// [`place`] for checked tasks: every release of each, or as many as will do
/// ([`Place::enough`]). `device` holds what they set their objects on (`onto`), where they do.
fn tried(
    device: &Device,
    worlds: &Worlds,
    tasks: &[Place],
    o: &TaskOptions,
    onto: Option<&Onto<'_>>,
) -> Result<Vec<Outcome<Placed>>> {
    if tasks.iter().all(|t| t.enough.is_none()) {
        return placed(device, worlds, tasks, o, onto);
    }
    let counts: Vec<usize> = tasks.iter().map(|t| t.releases.len()).collect();
    let enough: Vec<Option<usize>> = tasks.iter().map(|t| t.enough).collect();
    in_waves(&counts, &enough, |next| {
        // The tasks with releases to try, each with those alone.
        let going: Vec<usize> = (0..tasks.len()).filter(|&i| !next[i].is_empty()).collect();
        let some = going.iter().map(|&i| Place {
            releases: tasks[i].releases[next[i].clone()].to_vec(),
            ..tasks[i].clone()
        });
        let some: Vec<Place> = some.collect();
        let result = placed(device, worlds, &some, o, onto)?;
        let mut wave: Vec<Wave<Placed>> = tasks.iter().map(|_| Wave::default()).collect();
        for (&i, outcome) in going.iter().zip(result) {
            wave[i].take(outcome, |k| next[i].start + k);
        }
        Ok(wave)
    })
}

/// [`place`] for checked tasks, every release of each. `device` holds what they set their
/// objects on (`onto`), where they do.
fn placed(
    device: &Device,
    worlds: &Worlds,
    tasks: &[Place],
    o: &TaskOptions,
    onto: Option<&Onto<'_>>,
) -> Result<Vec<Outcome<Placed>>> {
    let robot = device.robot();
    // A device holding each task's object, built in parallel; tasks holding theirs alike share one.
    // Every step below runs each holder's candidates as a batch of their own, as many holders
    // at a time as the device has threads (`Device::in_turns`).
    let mut helds: Vec<&Held> = vec![];
    let mut holder_of = vec![];
    for t in tasks {
        let h = match helds.iter().position(|held| **held == t.held) {
            Some(h) => h,
            None => {
                helds.push(&t.held);
                helds.len() - 1
            }
        };
        holder_of.push(h);
    }
    let holders = held::holders(device, robot, &helds)?;
    let mut candidates = vec![];
    for (t, task) in tasks.iter().enumerate() {
        for (index, release) in task.releases.iter().enumerate() {
            let at = release.pose.mul_pose(task.held.grasp);
            let poses = [
                Pose::new(at.position - task.lower, at.rotation),
                at,
                behind(at, task.retreat),
            ];
            let hand = task.held.hand;
            let steps = Steps::of_place(task);
            let mut c = Candidate::new(t, index, &steps, hand, &task.start, poses);
            if !task.held.also.is_empty() {
                c.partner = Some(Partner::placing(robot, task, release.pose));
            }
            if let Some(idle) = &task.idle {
                let waiting = match &c.partner {
                    Some(partner) => partner.idle.clone(),
                    None => robot.idle_joints(hand),
                };
                for j in waiting {
                    c.rest[j] = idle[j];
                }
            }
            if let Some(onto) = onto {
                for &j in &onto.still {
                    c.rest[j] = c.start[j];
                }
                c.still.clone_from(&onto.still);
            }
            candidates.push(c);
        }
    }

    // Starts clear of everything, holding the object.
    let worlds_of: Vec<WorldId> = tasks
        .iter()
        .map(|t| Steps::of_place(t).transit_world)
        .collect();
    let mut starting = by_holder(live(&mut candidates, TaskStep::Start), &holder_of, &holders);
    device.in_turns(&mut starting, |h, group| {
        start(&holders[h], worlds, group, &worlds_of)
    })?;

    // Where the objects arrive they may touch what another hand holds that they are set on, but
    // not what rides on that: holders that let them, built once a candidate gets that far, on a
    // device holding the support without its riders, which stand in the worlds of those steps.
    let touching = match onto {
        Some(onto) if candidates.iter().any(|c| c.stop.is_none()) => {
            Some(arriving_on(onto.touched_on(device), &helds, onto)?)
        }
        _ => None,
    };
    let at_arrival = |h: usize| touching.as_ref().map_or(&holders[h], |holders| &holders[h]);

    // Where the hand lets go, and the move in to there, the object touching what it is set on.
    // Where the hand lets go fixes where the object is, so IK for the robot alone solves every
    // task in one batch; each task's solutions are then checked holding its object, nearest its
    // rest first, as searches check them. Holders for one hand name the held object's link
    // alike, so one upload per hand serves them all.
    let arriving = |hand: Hand| -> Vec<World> {
        tasks
            .iter()
            .map(|t| {
                let mut w = worlds[t.world.0].clone();
                if t.held.hand == hand {
                    for &support in &t.support {
                        w[support].touch.push(Touch::held(hand));
                    }
                }
                let riding = onto
                    .into_iter()
                    .flat_map(|onto| onto.riders_at(robot, &t.start));
                for rider in riding {
                    w.add(rider);
                }
                w
            })
            .collect()
    };
    // Rests and falls are found for `Held::object` alone, and the object may touch its supports
    // where it arrives: a part of it (`Held::parts`) sunk into one where it lands is no rest. Each
    // task's parts, covered as `Surface::on_shapes` covers them at the step their spheres reach
    // past them by, are checked against its supports there: one deeper in a support than that
    // stops the release.
    let sinking: Vec<Option<Surface>> = tasks
        .iter()
        .map(|t| match t.held.parts.is_empty() || t.support.is_empty() {
            true => Ok(None),
            false => Surface::on_shapes(&t.held.parts, t.held.spheres.tolerance).map(Some),
        })
        .collect::<Result<_>>()?;
    for c in live(&mut candidates, TaskStep::Reach) {
        let (t, Some(parts)) = (&tasks[c.task], &sinking[c.task]) else {
            continue;
        };
        let release = t.releases[c.index];
        let mut lands = release.pose.rigid();
        lands.position.z -= release.drop;
        let world = &worlds[t.world.0];
        let support = t.support.iter().map(|&s| {
            let depth = |p: &Vec3| world[s].distance(lands.position + lands.rotation * *p);
            let deepest = parts.points.iter().map(|p| depth(p).value);
            (s, deepest.fold(f32::INFINITY, f32::min))
        });
        let sunk: Vec<Contact> = support
            .filter(|&(_, deepest)| deepest < -t.held.spheres.tolerance)
            .map(|(obstacle, distance)| Contact::World {
                part: RobotPart::Held(t.held.hand),
                against: WorldPart::Obstacle(obstacle),
                distance,
            })
            .collect();
        if !sunk.is_empty() {
            c.stop = Some(ToolPathStop::Collision {
                at: c.poses[1],
                contacts: sunk,
            });
        }
    }
    let mut arrived: Vec<(Hand, Worlds)> = vec![];
    let as_loaded = HashMap::new();
    let reaching = live(&mut candidates, TaskStep::Reach).into_iter();
    let mut reaching: Vec<&mut Candidate> = reaching.filter(|c| c.stop.is_none()).collect();
    if !reaching.is_empty() {
        for c in &reaching {
            if arrived.iter().all(|(hand, _)| *hand != c.hand) {
                let holder = at_arrival(holder_of[c.task]);
                arrived.push((c.hand, holder.upload(&arriving(c.hand))?));
            }
        }
        // The fingers each release is solved with: where the robot was loaded with them, to
        // which the hand opens there; or, for a task that says how far its hand opens, where
        // they hold the object. Those solved alike are side by side, a batch on a robot relocked
        // so; where all are, the candidates keep their order.
        let solved_with = |c: &Candidate| match &tasks[c.task] {
            t if t.open.is_empty() => &as_loaded,
            t => &t.held.locked,
        };
        let mut alike: Vec<&HashMap<String, f32>> = vec![];
        for c in &reaching {
            if !alike.contains(&solved_with(c)) {
                alike.push(solved_with(c));
            }
        }
        reaching.sort_by_key(|c| alike.iter().position(|with| *with == solved_with(c)));
        let mut lots: Vec<(Range<usize>, Option<Device>)> = vec![];
        for with in alike {
            let from = lots.last().map_or(0, |(lot, _)| lot.end);
            let count = reaching[from..]
                .iter()
                .take_while(|c| solved_with(c) == with)
                .count();
            let relocked = match with.is_empty() {
                true => None,
                false => Some(device.with_robot(&robot.relock(with)?)?),
            };
            lots.push((from..from + count, relocked));
        }
        let solve_lot = |(lot, relocked): &(Range<usize>, Option<Device>)| {
            let given = |_: usize, c: &Candidate| c.world;
            let on = relocked.as_ref().unwrap_or(device);
            solve(on, worlds, &reaching[lot.clone()], &given, &o.ik)
        };
        let solved: Vec<(Vec<IkProblem>, IkResult)> = match &mut lots[..] {
            [one] => vec![solve_lot(one)?],
            lots => device.in_turns(lots, |_, lot| solve_lot(lot))?,
        };
        let mut solutions: Vec<Vec<f32>> = vec![];
        for ((lot, relocked), (problems, solved)) in lots.iter().zip(&solved) {
            let on = relocked.as_ref().unwrap_or(device);
            let failures = ik::failures(on, worlds, problems, solved, &o.ik)?;
            let lot = reaching[lot.clone()].iter_mut().zip(failures);
            solutions.extend(
                lot.enumerate()
                    .map(|(k, (c, f))| reach_solutions(c, solved, k, f)),
            );
        }
        let mut mine: Vec<Vec<usize>> = holders.iter().map(|_| vec![]).collect();
        for (i, c) in reaching.iter().enumerate() {
            mine[holder_of[c.task]].push(i);
        }
        let uploaded_for = |hand: Hand| {
            let (_, uploaded) = arrived
                .iter()
                .find(|(h, _)| *h == hand)
                .expect("every hand that lets go has its worlds");
            uploaded
        };
        let found: Vec<Vec<Option<usize>>> = device.in_turns(&mut mine, |h, mine| {
            let Some(&first) = mine.first() else {
                return Ok(vec![]);
            };
            let lists = mine
                .iter()
                .map(|&i| (reaching[i].task, solutions[i].clone()))
                .collect();
            first_free(at_arrival(h), uploaded_for(reaching[first].hand), lists)
        })?;
        let n = robot.dof();
        // Per holder, the candidates whose every solution collides holding the object.
        let mut holding: Vec<Vec<usize>> = holders.iter().map(|_| vec![]).collect();
        for (&i, found) in mine.iter().flatten().zip(found.into_iter().flatten()) {
            let c = &mut reaching[i];
            match found {
                Some(k) => {
                    c.grasped = solutions[i][k * n..(k + 1) * n].to_vec();
                    c.past_reach();
                }
                None if solutions[i].is_empty() => {}
                None => {
                    c.stop = Some(ToolPathStop::Collision {
                        at: c.poses[1],
                        contacts: vec![],
                    });
                    holding[holder_of[c.task]].push(i);
                }
            }
        }
        // What the nearest solution collides with, holding the object.
        for (h, colliding) in holding.iter().enumerate() {
            let Some(&first) = colliding.first() else {
                continue;
            };
            let holder = at_arrival(h);
            let item_world: Vec<WorldId> = colliding
                .iter()
                .map(|&i| WorldId(reaching[i].task))
                .collect();
            let q: Vec<f32> = colliding
                .iter()
                .flat_map(|&i| solutions[i][..n].iter().copied())
                .collect();
            let uploaded = uploaded_for(reaching[first].hand);
            let contacts = holder.contacts(uploaded, &item_world, &q, 0.0, &[])?;
            for (&i, contacts) in colliding.iter().zip(contacts) {
                met(&mut reaching[i].stop, contacts);
            }
        }
    }
    let mut moving = by_holder(
        live(&mut candidates, TaskStep::Approach),
        &holder_of,
        &holders,
    );
    device.in_turns(&mut moving, |h, group| {
        let Some(hand) = group.first().map(|c| c.hand) else {
            return Ok(());
        };
        let (_, uploaded) = arrived
            .iter()
            .find(|(h, _)| *h == hand)
            .expect("every hand that lets go has its worlds");
        straight(at_arrival(h), uploaded, group, &by_task, Leg::In, o)
    })?;

    // Back from the object where it stands, the fingers touching it: a world for each.
    let leaving = live(&mut candidates, TaskStep::Depart);
    if !leaving.is_empty() {
        let left: Vec<World> = leaving
            .iter()
            .map(|c| {
                let t = &tasks[c.task];
                let mut w = worlds[Steps::of_place(t).depart_world.0].clone();
                let release = t.releases[c.index];
                let mut letting_go: Vec<RobotPart> =
                    (fingers(robot, t.held.hand).into_iter().map(RobotPart::from)).collect();
                for grip in &t.held.also {
                    letting_go.extend(fingers(robot, grip.hand).into_iter().map(RobotPart::from));
                }
                // Where it lies it rests on what it was set on.
                letting_go.extend(onto.map(|onto| RobotPart::Held(onto.held.hand)));
                for shape in t.held.shapes_at(release.pose) {
                    let fallen = shape.falling(release.drop);
                    w.add(Obstacle {
                        touch: vec![Touch::new(letting_go.clone())],
                        ..fallen
                    });
                }
                // What rides on it is set down with it, touched by no hand.
                for rider in t.held.carried_at(release.pose) {
                    w.add(rider.falling(release.drop));
                }
                // And what rides on what it was set on, after them.
                let riding = onto
                    .into_iter()
                    .flat_map(|onto| onto.riders_at(robot, &t.start));
                for rider in riding {
                    w.add(rider);
                }
                w
            })
            .collect();
        // The hand backs off on the device the object may touch the support on.
        let device = onto.map_or(device, |onto| onto.touched_on(device));
        let robot = device.robot();
        let left = device.upload(&left)?;
        // The hand opens to the first of its task's openings with which it is clear there and
        // on its way back: those that open alike are a batch on a robot relocked so, and those
        // the fingers stop try their next. A task that names none opens to where the robot was
        // loaded.
        let unnamed = [as_loaded];
        let openings = |c: &Candidate| match &tasks[c.task].open[..] {
            [] => &unnamed[..],
            open => open,
        };
        // Only a stop that is the fingers' own can end otherwise at another opening: out of
        // reach, a jump and what the arm or the palm meets are the same at each.
        let of_fingers = |c: &Candidate| {
            // Of either hand of two that let go together.
            let mut letting_go = fingers(robot, c.hand);
            if let Some(partner) = &c.partner {
                letting_go.extend(fingers(robot, partner.hand));
            }
            let theirs = |part: &RobotPart| matches!(part, RobotPart::Link(link) if letting_go.contains(&link.as_str()));
            match &c.stop {
                Some(ToolPathStop::Collision { contacts, .. }) => {
                    contacts.iter().all(|contact| match contact {
                        Contact::World { part, .. } => theirs(part),
                        Contact::SelfCollision { parts, .. } => parts.iter().any(theirs),
                    })
                }
                Some(
                    ToolPathStop::Unreachable { .. }
                    | ToolPathStop::Jump { .. }
                    | ToolPathStop::Stationary,
                )
                | None => false,
            }
        };
        let departing = leaving.first().map_or(0, |c| c.passed);
        let mut waiting: Vec<(WorldId, &mut Candidate)> = (0..).map(WorldId).zip(leaving).collect();
        let mut round = 0;
        while !waiting.is_empty() {
            let mut lots: Vec<Opening<'_, '_>> = vec![];
            for (world, c) in waiting.drain(..) {
                let open = &openings(c)[round];
                let k = lots.iter().position(|lot| lot.open == open);
                let k = k.unwrap_or_else(|| {
                    lots.push(Opening {
                        open,
                        worlds: vec![],
                        candidates: vec![],
                    });
                    lots.len() - 1
                });
                lots[k].worlds.push(world);
                lots[k].candidates.push(c);
            }
            let away = |lot: &mut Opening<'_, '_>| {
                let each = |k: usize, _: &Candidate| lot.worlds[k];
                if lot.open.is_empty() {
                    return straight(device, &left, &mut lot.candidates, &each, Leg::Away, o);
                }
                let relocked = device.with_robot(&robot.relock(lot.open)?)?;
                straight(&relocked, &left, &mut lot.candidates, &each, Leg::Away, o)
            };
            match &mut lots[..] {
                [one] => away(one)?,
                lots => drop(device.in_turns(lots, |_, lot| away(lot))?),
            }
            for lot in lots {
                for (world, c) in lot.worlds.into_iter().zip(lot.candidates) {
                    let named = !tasks[c.task].open.is_empty();
                    if c.passed > departing {
                        c.opening = named.then_some(round);
                    } else if round + 1 < openings(c).len() && of_fingers(c) {
                        c.stop = None;
                        waiting.push((world, c));
                    }
                }
            }
            round += 1;
        }
    }
    // What the stops met past the obstacles of the tasks' worlds, named.
    let arriving = |c: &Candidate| Extras {
        obstacles: worlds[tasks[c.task].world.0].next_id().0,
        shapes: 0,
        riders: 0,
    };
    name_met(
        &mut candidates,
        &[TaskStep::Reach, TaskStep::Approach],
        arriving,
    );
    let leaving = |c: &Candidate| {
        let t = &tasks[c.task];
        Extras {
            obstacles: worlds[Steps::of_place(t).depart_world.0].next_id().0,
            shapes: 1 + t.held.parts.len(),
            riders: t.held.carries.len(),
        }
    };
    name_met(&mut candidates, &[TaskStep::Depart], leaving);

    // From the start, holding the object, every hand that holds it kept at its grasp.
    let mut going = by_holder(
        live(&mut candidates, TaskStep::Transit),
        &holder_of,
        &holders,
    );
    let pinned: Vec<Cow<'_, [HandConstraint]>> = tasks
        .iter()
        .map(|t| held::pinned(std::slice::from_ref(&t.held), &t.constraints))
        .collect();
    let constraints: Vec<&[HandConstraint]> = pinned.iter().map(|c| &c[..]).collect();
    device.in_turns(&mut going, |h, group| {
        transit(&holders[h], worlds, group, &constraints, &o.plan)
    })?;

    // Where the object lands: where it is let go, less the drop.
    let landing = |release: Release| {
        let mut at = release.pose;
        at.position.z -= release.drop;
        at
    };
    // The object's shapes where it lands, and the hold it leaves set on what another hand holds.
    let lands = |c: &Candidate| {
        let release = tasks[c.task].releases[c.index];
        let shapes: Vec<Obstacle> = tasks[c.task].held.shapes_at(landing(release)).collect();
        let onto = onto.map(|onto| onto.carrying(robot, &c.grasped, &shapes));
        (shapes, onto)
    };
    let leaves = |c: &Candidate| {
        let t = &tasks[c.task];
        let release = t.releases[c.index];
        let (shapes, onto) = lands(c);
        let falling = match release.drop > 0.0 {
            true => (t.held.shapes_at(release.pose))
                .map(|s| s.falling(release.drop))
                .collect(),
            false => vec![],
        };
        let mut shapes = shapes.into_iter();
        let object = shapes
            .next()
            .expect("an object's shapes begin with its own");
        let carried = shapes.chain(t.held.carried_at(landing(release))).collect();
        let placed = Placed {
            object,
            carried,
            falling,
            opening: c.opening,
            onto,
        };
        (placed, release.cost)
    };
    // What it sets down weighs on the transit and the move in, and what it leaves held, on the
    // move away.
    let carrying = |c: &Candidate| {
        let carried = tasks[c.task].held.carried(robot)?;
        let after = match lands(c).1 {
            Some(held) => held.carried(robot)?,
            None => None,
        };
        Ok([carried, carried, after])
    };
    choose(device, tasks.len(), &candidates, o, leaves, carrying, None)
}

/// [`place`] where tasks set their objects on what other hands hold ([`Place::onto`]): the tasks
/// set on one hold run together on a device that holds it, as tasks set on none run on `device`
/// ([`held::by_hold`]), and the outcomes come in the tasks' order.
fn onto_held(
    device: &Device,
    worlds: &Worlds,
    tasks: &[Place],
    o: &TaskOptions,
) -> Result<Vec<Outcome<Placed>>> {
    let robot = device.robot();
    let supports: Vec<&[Held]> = tasks.iter().map(|t| t.onto.as_slice()).collect();
    let groups = held::by_hold(device, worlds, &supports, |on, set_on| {
        let support = set_on.first().and_then(|&i| supports[i].first());
        let onto = support.map(|held| -> Result<Onto<'_>> {
            let mut still: Vec<usize> = (held.hands())
                .flat_map(|(hand, _)| robot.hand_joints(hand))
                .collect();
            still.sort_unstable();
            still.dedup();
            // Where it carries others, a device holding it bare, as `on` holds it with them.
            let bare = Held {
                carries: vec![],
                ..held.clone()
            };
            let bare = match held.carries.is_empty() {
                true => None,
                false => Some(held::holders(device, robot, &[&bare])?.remove(0)),
            };
            Ok(Onto { held, still, bare })
        });
        let onto = onto.transpose()?;
        tried(on, worlds, &held::subset(tasks, set_on), o, onto.as_ref())
    })?;
    let mut outcomes: Vec<_> = tasks.iter().map(|_| None).collect();
    for (set_on, done) in groups {
        for (i, outcome) in set_on.into_iter().zip(done) {
            outcomes[i] = Some(outcome);
        }
    }
    let outcomes = outcomes.into_iter();
    Ok(outcomes
        .map(|outcome| outcome.expect("each task is set on one of the supports"))
        .collect())
}

/// A device holding each of `helds` on `device`, which holds what they are set on: as
/// [`held::holders`] gives, but that each object may touch `onto` there.
fn arriving_on(device: &Device, helds: &[&Held], onto: &Onto) -> Result<Vec<Device>> {
    let touching: Vec<Held> = helds
        .iter()
        .map(|held| {
            let mut held = (*held).clone();
            held.touch_links.push(RobotPart::Held(onto.held.hand));
            held
        })
        .collect();
    let touching: Vec<&Held> = touching.iter().collect();
    held::holders(device, device.robot(), &touching)
}

/// Whether task `i` can set its object on `onto`, what other hands hold: an `Error::Input` where
/// not.
fn check_onto(robot: &Robot, worlds: &Worlds, i: usize, t: &Place, onto: &Held) -> Result<()> {
    // On the device that holds `onto`, the link after the robot's own is that one's: a touch
    // these worlds give what the task's hand comes to hold would fall to it.
    ensure_input!(
        worlds
            .link_name(robot.links.len() + t.holding.len())
            .is_none(),
        "task {i}: these worlds let what hand {} holds touch obstacles (`Touch::held`), which \
             does not carry to a place onto what another hand holds (`onto`): name the obstacles \
             the object is set on with `support`",
        t.held.hand.0
    );
    onto.check_for_task(
        robot,
        worlds,
        &t.holding,
        &format!("task {i}: what the object is set on (`onto`)"),
    )?;
    if let Some(off) = onto.off_its_grasps(robot, &t.start) {
        return Err(input!(
            "task {i}: at the start, what the object is set on (`onto`): {off}"
        ));
    }
    ensure_input!(
        t.held.also.is_empty(),
        "task {i}: an object {} hands hold cannot be set on what another holds (`onto`)",
        t.held.also.len() + 1
    );
    ensure_input!(
        t.held.carries.is_empty(),
        "task {i}: an object that carries {} others (`carries`) cannot be set on what another \
         hand holds (`onto`)",
        t.held.carries.len()
    );
    ensure_input!(
        onto.hands().all(|(hand, _)| hand != t.held.hand),
        "task {i}: hand {} holds the object and what it is set on (`onto`), which other hands \
         must hold",
        t.held.hand.0
    );
    Ok(())
}

/// Poses that set `object` down at `pose` alike, for [`Place::releases`]: `pose` turned about the
/// object's own z axis by its symmetries. A box gives 2, or 4 where its x and y sides match; a
/// ball, cylinder or capsule `turns` (at least 1); a distance grid `pose` alone.
#[must_use]
pub fn place_poses(object: &Obstacle, pose: Pose, turns: usize) -> Vec<Pose> {
    let count = match object.shape {
        Shape::Cuboid { half_extents } => {
            if (half_extents.x - half_extents.y).abs() < 1e-6 {
                4
            } else {
                2
            }
        }
        Shape::Sphere { .. } | Shape::Cylinder { .. } | Shape::Capsule { .. } => turns.max(1),
        Shape::Sdf { .. } => 1,
    };
    (0..count)
        .map(|k| {
            let turn = Quat::from_rotation_z(TAU * k as f32 / count as f32);
            Pose::new(pose.position, pose.rotation * turn)
        })
        .collect()
}

/// How [`grasps`] proposes grasps of a box, ball, cylinder or capsule for a parallel gripper
/// whose IK frame lies between its fingertips, its z axis pointing out of the hand and its y axis
/// along the fingers' closing direction (as the examples' Panda `ee_link`). The gripper gives the
/// widths: a grasp closes across at most its [`capacity`](crate::Gripper::capacity), and the open
/// fingers stand its loaded gap ([`opening`](crate::Gripper::opening)) apart.
#[derive(Clone, Copy, Debug)]
pub struct ShapeGraspOptions {
    /// How far in from the object's surface the IK frame holds it (meters): 2 cm. Above a `floor`,
    /// a grasp from above may hold it less deep, its frame even outside the object.
    pub depth: f32,
    /// Grasps spread around a round object's axis, and turned about each of its ends: 8.
    pub turns: usize,
    /// A height the hand's frame and its open fingers stay above, in the frame the object is
    /// placed in (meters): the top of the table it stands on, and room to spare, for the fingers'
    /// thickness too. The fingers are taken open, the gripper's loaded gap apart, and reaching
    /// past the frame as far as the hand's spheres do ([`Gripper::tip`](crate::Gripper::tip), as
    /// [`Robot::tip`] measures it), so one sits lower where the closing direction is not level. A
    /// grasp from above that would take them lower holds the object less deep, its frame above the
    /// object if need be, and one that leaves less than 1 cm of the fingers in it is left out (as
    /// MoveIt Grasps' minimum depth for the Panda: an object whose top is less than that over the
    /// floor has no grasp from above), as are grasps from the side whose lower finger would be
    /// under the floor, and grasps from below: tilted up so far that the hand behind the frame, as
    /// far back as its spheres reach, would drop past the room the frame and the open fingertips
    /// keep over the floor. So a side grasp of an object a hair off upright stays. `None` for no
    /// floor.
    pub floor: Option<f32>,
    /// How far toward the ends a grasp holds the object, along the side the fingers close on
    /// rather than across, as a fraction of half that side, in [0, 1): 0, the middle. Above 0,
    /// each grasp comes once toward each end; a hand that will pass the object to another
    /// ([`handover`](crate::handover())) holds it toward one end, as 0.75, leaving the other to
    /// the hand that takes it. A ball's grasps, and a round object's from its ends or closing along
    /// its axis, stay in the middle; those closing around its side slide along the axis.
    pub along: f32,
    /// How far each grasp is turned about its closing line, the hand's y axis through its frame,
    /// from square to the side it faces (radians), in [0, pi/2): 0, square. Above 0, each grasp
    /// comes once turned each way instead, its frame and closing line where the square grasp has
    /// them, as deep as it would hold with no floor: first by `tilt`, which turns the hand's z
    /// axis toward the square grasp's x axis (right-handed about y), then by `-tilt`. A side
    /// grasp of an upright mug comes pitched down and pitched up: an arm whose shoulders stand
    /// high over a low object may reach it only pitched, and a hand that takes it so in a
    /// handover can set it down upright. Over a `floor`, a turned grasp is kept by the square
    /// grasps' rules, its frame and open fingertips over the floor and not from below, but is
    /// never drawn back to a shallower depth, and the overlap is not asked of it.
    pub tilt: f32,
}

/// The least the fingers reach into the object, from their tips, in a grasp from above over a
/// floor (meters): as MoveIt Grasps' minimum depth for the Panda. An object whose top is less than
/// this over the floor has no grasp from above.
const OVERLAP: f32 = 0.01;

impl Default for ShapeGraspOptions {
    fn default() -> Self {
        Self {
            depth: 0.02,
            turns: 8,
            floor: None,
            along: 0.0,
            tilt: 0.0,
        }
    }
}

/// Grasps of a box, ball, cylinder or capsule in its frame, for [`Pick::grasps`], by `gripper`:
/// the hand facing each side and closing across what the gripper grasps (its
/// [`capacity`](crate::Gripper::capacity)). A box is grasped on each
/// face, closing along either axis of the face it fits across, each both ways round; a ball like
/// a box its size; a cylinder or capsule from `turns` directions around its side, closing around
/// it or along it, and from `turns` turns at each end; each turned both ways about its closing
/// line where `tilt` is above 0. With a `floor`, the object's pose places it: pass a world's
/// obstacle as it stands. An `Error::Input` saying why where no grasp fits: the
/// object is wider than the gripper grasps every way, or every grasp would take the open fingers
/// below the floor or hold less than 1 cm of them.
pub fn grasps(object: &Obstacle, gripper: &Gripper, o: &ShapeGraspOptions) -> Result<Vec<Pose>> {
    let tip = gripper.tip();
    ensure_input!(
        o.depth >= 0.0 && o.turns > 0,
        "grasps need a depth of at least 0 and a turn, got {} m and {}",
        o.depth,
        o.turns
    );
    let (capacity, open) = (gripper.capacity(), gripper.opening());
    if let Some(floor) = o.floor {
        ensure_input!(floor.is_finite(), "the floor must be finite, got {floor}");
        // Infinite for a hand without spheres (`Robot::tip`).
        ensure_input!(
            tip.is_finite(),
            "grasps over a floor need how far the fingertips reach past the frame, got {tip} m: \
             hand {} has no spheres",
            gripper.hand().0
        );
    }
    ensure_input!(
        (0.0..1.0).contains(&o.along),
        "grasps hold the object toward its ends by a fraction in [0, 1), got {}",
        o.along
    );
    ensure_input!(
        (0.0..FRAC_PI_2).contains(&o.tilt),
        "grasps turn about their closing line by an angle in [0, pi/2) radians, got {}",
        o.tilt
    );
    ensure_input!(
        !matches!(object.shape, Shape::Sdf { .. }),
        "a distance grid has no grasps"
    );
    object
        .check()
        .map_err(|e| input!("the object to grasp: {e}, got {object:?}"))?;
    let fits = |width: f32| width <= capacity;
    let placed = object.pose;
    // How far the hand reaches back from its frame, against its z axis, as its spheres do: a
    // grasp tilted up by `a` (its z axis's height) lowers that end of the hand by about this
    // times `a`. A hand without spheres is taken as reaching back without end, so that every
    // grasp tilted up counts as from below.
    let behind = match gripper.spheres() {
        [] => f32::INFINITY,
        spheres => spheres
            .iter()
            .map(|s| s.radius - s.center.z)
            .fold(0.0, f32::max),
    };
    // The hand's z axis along `toward`, its fingers closing along `closing`, `depth` in from a
    // surface `surface` from the frame's origin and `shift` along it, or less deep where that takes
    // the frame or an open finger below the floor; none where that leaves less than `OVERLAP` of
    // the fingers in the object. Turned by `turn` about `closing` through the frame's origin, as
    // deep as with no floor, or none where the floor leaves it out.
    let mut fitting = 0;
    let mut hold = |toward: Vec3, closing: Vec3, surface: f32, shift: Vec3, turn: f32| {
        fitting += 1;
        let turned = turn != 0.0;
        let square = Quat::from_mat3(&Mat3::from_cols(closing.cross(toward), closing, toward));
        let rotation = if turned {
            square * Quat::from_rotation_y(turn)
        } else {
            square
        };
        let mut depth = o.depth.min(surface);
        if let Some(floor) = o.floor {
            // The frame, and the lower open fingertip: `tip` along the hand's z axis and half the
            // loaded gap across, lower where the closing direction is not level. `height` is
            // that of a point `reach` along `toward` and `below` under it, at a depth `d`; the
            // lowest sets how deep a grasp from above goes. Turned, the hand's z axis leans from
            // `toward` to the square grasp's x axis, whose height is `aside`: the fingertip
            // reaches `tip` by the turn's cosine along `toward` and by its sine along that axis.
            // `rise` is the height of the hand's z axis.
            let down = (placed.rotation * toward).z;
            let spread = (placed.rotation * closing).z.abs() * open / 2.0;
            let mut points = [(0.0, 0.0), (tip, spread)];
            let mut rise = down;
            if turned {
                let (sin, cos) = turn.sin_cos();
                let aside = (placed.rotation * closing.cross(toward)).z;
                points[1] = (tip * cos, spread - tip * sin * aside);
                rise = cos * down + sin * aside;
            }
            let base = placed.position.z + (placed.rotation * shift).z;
            let height =
                |d: f32, (reach, below): (f32, f32)| base + down * (d - surface + reach) - below;
            // A square grasp from above is drawn back over the floor; a turned one keeps its depth.
            let from_above = !turned && down < -1e-6;
            if from_above {
                for (reach, below) in points {
                    if height(depth, (reach, below)) < floor {
                        depth = surface - reach + (floor + below - base) / down;
                    }
                }
            }
            let shallow = from_above && depth + tip < OVERLAP;
            let lowest = points
                .iter()
                .map(|&p| height(depth, p))
                .fold(f32::INFINITY, f32::min);
            let under = lowest < floor - 1e-6;
            // From below, the rest of the hand lies lower still: a grasp tilted up is one where
            // that takes the hand behind the frame past the room its frame and open fingertips
            // keep over the floor. A grasp from the side of an object the simulator or a camera
            // has a hair off upright keeps it. cuRobo's `plan_grasp` and RoboKit filter no
            // direction: the palm's collision at the grasp decides, which `pick` checks at
            // `TaskStep::Reach` too; this leaves out early, by the hand's own reach behind its
            // frame, grasps that check would find in the floor.
            let from_below = rise > 1e-6 && behind * rise > lowest - floor;
            if from_below || shallow || under {
                return None;
            }
        }
        Some(Pose::new(shift - toward * (surface - depth), rotation))
    };
    // Each grasp square, or turned by `tilt` each way.
    let mut grasp = |toward: Vec3, closing: Vec3, surface: f32, shift: Vec3| {
        let mut at = |turn: f32| hold(toward, closing, surface, shift, turn);
        let held = if o.tilt == 0.0 {
            [at(0.0), None]
        } else {
            [at(o.tilt), at(-o.tilt)]
        };
        held.into_iter().flatten()
    };
    // Where along a side of half length `half`, running along `side`, the grasps hold: the middle,
    // or toward each end.
    let shifts = |side: Vec3, half: f32| -> Vec<Vec3> {
        if o.along == 0.0 {
            vec![Vec3::ZERO]
        } else {
            [1.0, -1.0].map(|end| side * end * o.along * half).to_vec()
        }
    };
    let mut out = vec![];
    let around = |turn: usize| {
        let angle = TAU * turn as f32 / o.turns as f32;
        Vec3::new(angle.cos(), angle.sin(), 0.0)
    };
    let narrowest = match object.shape {
        Shape::Cuboid { half_extents } => {
            sides(half_extents, &fits, &shifts, &mut grasp, &mut out);
            2.0 * half_extents.min_element()
        }
        Shape::Sphere { radius } => {
            let middle = |_: Vec3, _: f32| vec![Vec3::ZERO];
            sides(Vec3::splat(radius), &fits, &middle, &mut grasp, &mut out);
            2.0 * radius
        }
        Shape::Cylinder {
            radius,
            half_height: length,
        }
        | Shape::Capsule {
            radius,
            half_length: length,
        } => {
            let end = match object.shape {
                Shape::Capsule { .. } => length + radius,
                Shape::Cuboid { .. }
                | Shape::Sphere { .. }
                | Shape::Cylinder { .. }
                | Shape::Sdf { .. } => length,
            };
            for turn in 0..o.turns {
                let outward = around(turn);
                for sign in [1.0, -1.0] {
                    if fits(2.0 * radius) {
                        for shift in shifts(Vec3::Z, length) {
                            let closing = sign * Vec3::Z.cross(outward);
                            out.extend(grasp(-outward, closing, radius, shift));
                        }
                    }
                    if fits(2.0 * end) {
                        out.extend(grasp(-outward, sign * Vec3::Z, radius, Vec3::ZERO));
                    }
                }
            }
            if fits(2.0 * radius) {
                for sign in [1.0, -1.0] {
                    for turn in 0..o.turns {
                        out.extend(grasp(-sign * Vec3::Z, around(turn), end, Vec3::ZERO));
                    }
                }
            }
            2.0 * radius.min(end)
        }
        Shape::Sdf { .. } => unreachable!("distance grids are refused above"),
    };
    if out.is_empty() {
        return Err(if fitting == 0 {
            input!(
                "no grasp fits: the object is {:.1} cm across where narrowest, and the hand grasps {:.1} cm",
                narrowest * 100.0,
                capacity * 100.0
            )
        } else {
            // Turned grasps are not drawn back, so `OVERLAP` leaves none of them out.
            let (turned, short) = if o.tilt == 0.0 {
                let short = format!(
                    ", or hold less than {:.1} cm of the fingers",
                    OVERLAP * 100.0
                );
                (String::new(), short)
            } else {
                let turned = format!(" turned grasps ({} rad either way)", o.tilt);
                (turned, String::new())
            };
            input!(
                "no grasp keeps the hand above the floor at {:.3} m: each of the {fitting}{turned} that fit between the fingers would take the frame or the open fingers, {:.1} cm apart and reaching {:.1} cm past it, lower{short}",
                o.floor.unwrap_or_default(),
                open * 100.0,
                tip * 100.0
            )
        });
    }
    Ok(out)
}

/// A box's grasps: from each face, closing along each axis of the face it fits across, both ways,
/// at each of `shifts` along the face's other axis.
fn sides<P: IntoIterator<Item = Pose>>(
    half: Vec3,
    fits: &impl Fn(f32) -> bool,
    shifts: &impl Fn(Vec3, f32) -> Vec<Vec3>,
    grasp: &mut impl FnMut(Vec3, Vec3, f32, Vec3) -> P,
    out: &mut Vec<Pose>,
) {
    for face in 0..3 {
        for sign in [1.0, -1.0] {
            let outward = Vec3::AXES[face] * sign;
            let spanned = (0..3).filter(|&a| a != face && fits(2.0 * half[a]));
            for across in spanned {
                let along = 3 - face - across;
                for turn in [1.0, -1.0] {
                    for shift in shifts(Vec3::AXES[along], half[along]) {
                        let closing = Vec3::AXES[across] * turn;
                        out.extend(grasp(-outward, closing, half[face], shift));
                    }
                }
            }
        }
    }
}

/// One candidate of a task on its way through the steps.
pub(crate) struct Candidate {
    pub(crate) task: usize,
    /// Its index among the task's grasps or poses.
    pub(crate) index: usize,
    /// Its task's world in the batch given.
    world: WorldId,
    /// The world its start is checked and its transit planned in.
    transit_world: WorldId,
    /// Whether its task plans the transit, and so checks the start.
    transits: bool,
    hand: Hand,
    start: Vec<f32>,
    /// Where the joints only other hands move wait after the transit: the start, but for a
    /// place's idle joints.
    rest: Vec<f32>,
    /// The hand's IK frame where the move in begins, where it ends (the grasp or release) and
    /// where the move away ends.
    poses: [Pose; 3],
    /// How many steps it has passed.
    passed: usize,
    /// What stopped it, if something did.
    stop: Option<ToolPathStop>,
    /// Why its transit has no plan, where it has none.
    unplanned: Option<PlanFailure>,
    /// The configuration at the grasp or release, where both straight moves start.
    grasped: Vec<f32>,
    /// Which of its place's openings it lets go at, where the place names some.
    opening: Option<usize>,
    /// Its motions: in, away and from the start, as control points.
    approach: Vec<f32>,
    depart: Vec<f32>,
    transit: Vec<f32>,
    /// The transit as the planner timed it ([`PlanOptions::timed`]).
    transit_timed: Option<Trajectory>,
    /// In a handover: the giver, which holds the object at the grasp too, and its IK frame's pose
    /// there; it moves away, the joints the other hand moves held on each straight move, and the
    /// object's pose where it changes hands.
    pub(crate) giver: Option<Giver>,
    /// In a pick or a place by two hands: the second hand.
    partner: Option<Partner>,
    /// Joints that stay where the start has them at every step: those that move what a place's
    /// object is set on ([`Place::onto`]).
    still: Vec<usize>,
}

/// What a handover's candidate asks of the hand that gives the object.
pub(crate) struct Giver {
    pub(crate) hand: Hand,
    /// Its IK frame's pose at the meeting.
    pub(crate) at: Pose,
    /// The joints held still on the taker's move in (the giver's) and on the giver's move away
    /// (the taker's).
    pub(crate) hold_in: Vec<usize>,
    pub(crate) hold_away: Vec<usize>,
    /// The joints neither hand moves, which wait where the start has them through the transit.
    pub(crate) idle: Vec<usize>,
    /// The object's pose where it changes hands.
    pub(crate) meeting: Pose,
}

impl Candidate {
    pub(crate) fn new(
        task: usize,
        index: usize,
        steps: &Steps<'_>,
        hand: Hand,
        start: &[f32],
        poses: [Pose; 3],
    ) -> Self {
        Self {
            task,
            index,
            world: steps.world,
            transit_world: steps.transit_world,
            transits: steps.transit,
            hand,
            start: start.to_vec(),
            rest: start.to_vec(),
            poses,
            passed: 0,
            stop: None,
            unplanned: None,
            grasped: vec![],
            opening: None,
            approach: vec![],
            depart: vec![],
            transit: vec![],
            transit_timed: None,
            giver: None,
            partner: None,
            still: vec![],
        }
    }

    /// Passes the reach, and the turn that a pick, a place or a handover does not make.
    fn past_reach(&mut self) {
        self.passed += 2;
    }

    /// A try of this candidate of a turn from configuration `q` at its grasp, which IK found: past
    /// its reach, at its turn.
    fn tried_from(&self, q: &[f32]) -> Self {
        Self {
            task: self.task,
            index: self.index,
            world: self.world,
            transit_world: self.transit_world,
            transits: self.transits,
            hand: self.hand,
            start: self.start.clone(),
            rest: self.rest.clone(),
            poses: self.poses,
            passed: self.passed + 1,
            stop: None,
            unplanned: None,
            grasped: q.to_vec(),
            opening: None,
            approach: vec![],
            depart: vec![],
            transit: vec![],
            transit_timed: None,
            giver: None,
            partner: None,
            still: vec![],
        }
    }

    /// The hand that moves away: its own, or a handover's giver.
    fn away_hand(&self) -> Hand {
        self.giver.as_ref().map_or(self.hand, |g| g.hand)
    }
}

/// Puts `found` in `stop`, a collision found without what collides.
fn met(stop: &mut Option<ToolPathStop>, found: Vec<Contact>) {
    if let Some(ToolPathStop::Collision { contacts, .. }) = stop {
        *contacts = found;
    }
}

/// What the contacts of a collision in `stop` meet of the world, to name as another world does.
fn met_against(stop: &mut Option<ToolPathStop>) -> impl Iterator<Item = &mut WorldPart> {
    let contacts = match stop {
        Some(ToolPathStop::Collision { contacts, .. }) => &mut contacts[..],
        Some(
            ToolPathStop::Unreachable { .. } | ToolPathStop::Jump { .. } | ToolPathStop::Stationary,
        )
        | None => &mut [],
    };
    contacts.iter_mut().filter_map(|contact| match contact {
        Contact::World { against, .. } => Some(against),
        Contact::SelfCollision { .. } => None,
    })
}

/// What follows a task's world's own obstacles in the world one of its steps runs in, in order:
/// the shapes of the object it sets down or hands over ([`Held::object`], then its parts), what
/// rides on it, then what rides on the hold a place sets it onto.
#[derive(Clone, Copy)]
pub(crate) struct Extras {
    /// The ids the task's world has given ([`World::next_id`]), removed or not: what follows
    /// takes the next.
    pub(crate) obstacles: usize,
    /// The object's shapes: none where the step's world has no object.
    pub(crate) shapes: usize,
    /// What rides on the object.
    pub(crate) riders: usize,
}

impl Extras {
    /// What obstacle `k` of the step's world is to the task.
    fn thing(self, k: ObstacleId) -> WorldPart {
        match k.0.checked_sub(self.obstacles) {
            None => WorldPart::Obstacle(k),
            Some(s) if s < self.shapes => WorldPart::Object {
                part: s.checked_sub(1),
            },
            Some(s) if s < self.shapes + self.riders => WorldPart::Rider(s - self.shapes),
            Some(s) => WorldPart::OntoRider(s - self.shapes - self.riders),
        }
    }
}

/// Names what each candidate that stopped at one of `steps` met as its task does, `extras` saying
/// what follows its world's obstacles in the world of that step.
pub(crate) fn name_met(
    candidates: &mut [Candidate],
    steps: &[TaskStep],
    extras: impl Fn(&Candidate) -> Extras,
) {
    for c in candidates.iter_mut() {
        if !STEPS.get(c.passed).is_some_and(|step| steps.contains(step)) {
            continue;
        }
        let extras = extras(c);
        for against in met_against(&mut c.stop) {
            if let WorldPart::Obstacle(k) = *against {
                *against = extras.thing(k);
            }
        }
    }
}

/// The candidates that have got to `step`.
pub(crate) fn live(candidates: &mut [Candidate], step: TaskStep) -> Vec<&mut Candidate> {
    let passed = STEPS
        .iter()
        .position(|&s| s == step)
        .expect("every step is listed");
    candidates
        .iter_mut()
        .filter(|c| c.passed == passed)
        .collect()
}

/// `live` in groups by the holder of their task (`holder_of`), a group per holder.
pub(crate) fn by_holder<'a>(
    live: Vec<&'a mut Candidate>,
    holder_of: &[usize],
    holders: &[Device],
) -> Vec<Vec<&'a mut Candidate>> {
    let mut groups: Vec<Vec<&mut Candidate>> = holders.iter().map(|_| vec![]).collect();
    for c in live {
        groups[holder_of[c.task]].push(c);
    }
    groups
}

/// Whether each of `starting` starts clear of its task's transit world (`worlds_of`). One whose
/// task plans no transit passes unchecked.
pub(crate) fn start(
    device: &Device,
    worlds: &Worlds,
    starting: &mut [&mut Candidate],
    worlds_of: &[WorldId],
) -> Result<()> {
    let mut checked = vec![];
    for c in starting.iter_mut() {
        if c.transits {
            checked.push(c);
        } else {
            c.passed += 1;
        }
    }
    if checked.is_empty() {
        return Ok(());
    }
    let lists = checked
        .iter()
        .map(|c| (worlds_of[c.task].0, c.start.clone()))
        .collect();
    let free = first_free(device, worlds, lists)?;
    let mut colliding = vec![];
    for (c, free) in checked.into_iter().zip(free) {
        if free.is_some() {
            c.passed += 1;
        } else {
            let at = device.robot().ee_pose(&c.start, c.hand);
            c.stop = Some(ToolPathStop::Collision {
                at,
                contacts: vec![],
            });
            colliding.push(c);
        }
    }
    let item_world: Vec<WorldId> = colliding.iter().map(|c| worlds_of[c.task]).collect();
    let q: Vec<f32> = colliding
        .iter()
        .flat_map(|c| c.start.iter().copied())
        .collect();
    let contacts = device.contacts(worlds, &item_world, &q, 0.0, &[])?;
    for (c, contacts) in colliding.into_iter().zip(contacts) {
        met(&mut c.stop, contacts);
    }
    Ok(())
}

/// IK at each candidate's grasp or release in the world of `worlds` that `worlds_of` gives it,
/// nearest its rest.
pub(crate) fn reach(
    device: &Device,
    worlds: &Worlds,
    live: &mut [&mut Candidate],
    worlds_of: &dyn Fn(usize, &Candidate) -> WorldId,
    o: &IkOptions,
) -> Result<()> {
    if live.is_empty() {
        return Ok(());
    }
    let (problems, solved) = solve(device, worlds, live, worlds_of, o)?;
    let failures = ik::failures(device, worlds, &problems, &solved, o)?;
    for (i, (c, failure)) in live.iter_mut().zip(failures).enumerate() {
        let grasped = match failure {
            Some(failure) => classify(c, failure),
            None => solved.nearest(i, &c.rest).map(<[f32]>::to_vec),
        };
        if let Some(q) = grasped {
            c.grasped = q;
            c.past_reach();
        }
    }
    Ok(())
}

/// IK at each candidate's grasp or release, in the world of `worlds` that `worlds_of` gives it,
/// seeded from its rest: the problems and what they found.
fn solve(
    device: &Device,
    worlds: &Worlds,
    live: &[&mut Candidate],
    worlds_of: &dyn Fn(usize, &Candidate) -> WorldId,
    o: &IkOptions,
) -> Result<(Vec<IkProblem>, IkResult)> {
    let hands = device.robot().hands();
    let problems: Vec<IkProblem> = live
        .iter()
        .enumerate()
        .map(|(k, c)| IkProblem {
            world: worlds_of(k, c),
            targets: (0..hands)
                .map(Hand)
                .map(|h| match (&c.giver, &c.partner) {
                    (Some(giver), _) if giver.hand == h => Some(giver.at),
                    (_, Some(partner)) if partner.hand == h => Some(partner.at),
                    _ => (h == c.hand).then_some(c.poses[1]),
                })
                .collect(),
            seed: Some(c.rest.clone()),
            hold: c.still.clone(),
            holding: vec![],
            tool_offsets: vec![],
        })
        .collect();
    let solved = ik::solve_ik(device, worlds, &problems, o)?;
    Ok((problems, solved))
}

/// Returns the free configuration [`ik::failures`] found without the push. Otherwise records
/// what stopped the candidate at reach.
fn classify(c: &mut Candidate, failure: IkFailure) -> Option<Vec<f32>> {
    let at = c.poses[1];
    let stop = match failure {
        IkFailure::ReachedWithoutPush { configuration, .. } => return Some(configuration),
        IkFailure::Collides { contacts } => ToolPathStop::Collision { at, contacts },
        IkFailure::Unreachable { hands } => ToolPathStop::Unreachable {
            at,
            waypoint: None,
            hands,
        },
    };
    c.stop = Some(stop);
    None
}

/// A candidate's free configurations as `[k, dof]`, nearest its rest first, or the one found
/// without the push.
/// Records the reach stop where neither solve found one.
fn reach_solutions(
    c: &mut Candidate,
    result: &IkResult,
    problem: usize,
    failure: Option<IkFailure>,
) -> Vec<f32> {
    if let Some(failure) = failure {
        return classify(c, failure).unwrap_or_default();
    }
    let q = &c.rest;
    let distance = |item: usize| {
        let s = result.solution(item);
        s.iter().zip(q).map(|(a, b)| (a - b).powi(2)).sum::<f32>()
    };
    let mut items: Vec<usize> = (result.items(problem))
        .filter(|&i| result.success[i])
        .collect();
    items.sort_by(|&a, &b| distance(a).total_cmp(&distance(b)));
    items
        .into_iter()
        .flat_map(|i| result.solution(i).iter().copied())
        .collect()
}

/// A search for the first collision-free configuration of a list: each as an edge that does not
/// move.
struct FirstFree {
    world: usize,
    configurations: Vec<f32>,
    n: usize,
    asked: bool,
    found: Option<usize>,
}

impl Search for FirstFree {
    fn request(&mut self, buffer: &mut Vec<f32>) -> Option<EdgeQuery> {
        if self.asked || self.configurations.is_empty() {
            return None;
        }
        self.asked = true;
        let mut edges = edges::reuse(buffer);
        for q in self.configurations.chunks(self.n) {
            edges.extend_from_slice(q);
            edges.extend_from_slice(q);
        }
        Some(EdgeQuery {
            world: self.world,
            edges,
            wanted: Some(Wanted::FirstValid),
            spacing: 1.0,
            keep: None,
            region: None,
            held: None,
        })
    }

    fn answer(&mut self, answer: usize) {
        self.found = (answer < self.configurations.len() / self.n).then_some(answer);
    }
}

/// The first collision-free configuration of each list (`[k, dof]` in its world of `worlds`),
/// checked on `device`'s threads as searches are: on the CPU, with no GPU call.
fn first_free(
    device: &Device,
    worlds: &Worlds,
    lists: Vec<(usize, Vec<f32>)>,
) -> Result<Vec<Option<usize>>> {
    let n = device.robot().dof();
    let mut searches: Vec<_> = lists
        .into_iter()
        .map(|(world, configurations)| {
            Deferred::new(None, move || FirstFree {
                world,
                configurations,
                n,
                asked: false,
                found: None,
            })
        })
        .collect();
    let mut running: Vec<&mut dyn Search> =
        searches.iter_mut().map(|s| s as &mut dyn Search).collect();
    device.search(worlds, &mut running, None)?;
    Ok(searches.into_iter().map(|s| s.into_inner().found).collect())
}

/// The straight moves.
#[derive(Clone, Copy)]
pub(crate) enum Leg {
    /// In to the grasp or release, followed backward from there and reversed.
    In,
    /// Away from it.
    Away,
}

/// Each candidate's straight move from its grasp or release, in the world of `worlds` that
/// `worlds_of` gives it: kept if it covers all of it, or at least `o.min_fraction` where an
/// obstacle stops it.
pub(crate) fn straight(
    device: &Device,
    worlds: &Worlds,
    live: &mut [&mut Candidate],
    worlds_of: &dyn Fn(usize, &Candidate) -> WorldId,
    leg: Leg,
    o: &TaskOptions,
) -> Result<()> {
    if live.is_empty() {
        return Ok(());
    }
    if live.iter().any(|c| c.partner.is_some()) {
        return by_two_hands(device, worlds, live, worlds_of, leg, o);
    }
    let n = device.robot().dof();
    let paths: Vec<ToolPath> = live
        .iter()
        .enumerate()
        .map(|(k, c)| ToolPath {
            world: worlds_of(k, c),
            start: c.grasped.clone(),
            hand: match leg {
                Leg::In => c.hand,
                Leg::Away => c.away_hand(),
            },
            waypoints: vec![match leg {
                Leg::In => c.poses[0],
                Leg::Away => c.poses[2],
            }],
            hold: match (&c.giver, leg) {
                (None, _) => c.still.clone(),
                (Some(giver), Leg::In) => giver.hold_in.clone(),
                (Some(giver), Leg::Away) => giver.hold_away.clone(),
            },
            holding: vec![],
            also: vec![],
            tool_offset: None,
            tolerance: None,
        })
        .collect();
    let result = tool_path::follow(device, worlds, &paths, &ToolPathOptions::default())?;
    for (c, followed) in live.iter_mut().zip(result) {
        match task_motion(followed, o.min_fraction) {
            Ok(path) => {
                match leg {
                    Leg::In => c.approach = path.chunks(n).rev().flatten().copied().collect(),
                    Leg::Away => c.depart = path,
                }
                c.passed += 1;
            }
            Err(why) => c.stop = Some(why),
        }
    }
    Ok(())
}

/// A planned path from each candidate's start to where its move in begins, the joints only other
/// hands move held where they rest there already, keeping its task's `constraints`. A candidate
/// whose move in begins where they break gets none. One whose task plans no transit passes
/// without one.
pub(crate) fn transit(
    device: &Device,
    worlds: &Worlds,
    live: &mut [&mut Candidate],
    constraints: &[&[HandConstraint]],
    o: &PlanOptions,
) -> Result<()> {
    let robot = device.robot();
    let n = robot.dof();
    let passing = live.iter_mut().filter(|c| !c.transits);
    for c in passing {
        c.passed += 1;
    }
    let keeping: Vec<usize> = (0..live.len())
        .filter(|&k| {
            let c = &live[k];
            c.transits && constraint::breach(robot, constraints[c.task], &c.approach[..n]).is_none()
        })
        .collect();
    if keeping.is_empty() {
        return Ok(());
    }
    let problems: Vec<PlanProblem> = keeping
        .iter()
        .map(|&k| {
            let c = &live[k];
            let idle = match (&c.giver, &c.partner) {
                (Some(giver), _) => giver.idle.clone(),
                (_, Some(partner)) => partner.idle.clone(),
                _ => robot.idle_joints(c.hand),
            };
            let still = c.still.iter().filter(|j| !idle.contains(j));
            let still: Vec<usize> = still.copied().collect();
            PlanProblem {
                hold: idle
                    .into_iter()
                    .filter(|&j| c.rest[j] == c.start[j])
                    .chain(still)
                    .collect(),
                constraints: constraints[c.task].to_vec(),
                world: c.transit_world,
                ..PlanProblem::new(c.start.clone(), &c.approach[..n])
            }
        })
        .collect();
    let result = trajopt::plan(device, worlds, &problems, o)?;
    for (k, answer) in result.iter().enumerate() {
        let c = &mut live[keeping[k]];
        match answer {
            Ok(planned) => {
                c.transit = planned.path.to_vec();
                c.transit_timed = planned.trajectory.filter(|_| o.timed).cloned();
                c.passed += 1;
            }
            Err(unplanned) => c.unplanned = Some(unplanned.clone()),
        }
    }
    Ok(())
}

/// An articulation's stop at its stroke, for a candidate that stopped there and why: how far the
/// try that got farthest went ([`articulated`]).
pub(crate) type Stroked<'a> = &'a dyn Fn(&Candidate, ToolPathStop) -> CandidateStop;

/// Each task's candidates that passed every step, timed, least cost first and the quickest among
/// equals ([`by_cost`]), with what each changes and costs (`leaves`); or where each candidate
/// stopped, `stroked` saying how far an articulation's stroke went. `carrying` gives what the
/// transit, the move in and the move away carry as mass ([`Held::carried`]).
pub(crate) fn choose<E: Clone + Send>(
    device: &Device,
    tasks: usize,
    candidates: &[Candidate],
    o: &TaskOptions,
    leaves: impl Fn(&Candidate) -> (E, f32) + Sync,
    carrying: impl Fn(&Candidate) -> Result<[Option<Carried>; 3]> + Sync,
    stroked: Option<Stroked<'_>>,
) -> Result<Vec<Outcome<E>>> {
    let robot = device.robot();
    let complete: Vec<&Candidate> = candidates
        .iter()
        .filter(|c| c.passed == STEPS.len())
        .collect();
    // A robot holding an object keeps its joints and their limits, so the bare robot times every
    // motion, carrying the object's mass where it keeps torque limits. Timing is most of what is
    // left to do, so the device's threads share it.
    let time = |c: &&Candidate| -> Result<TaskPlan<E>> {
        let [on_transit, on_approach, on_depart] = carrying(c)?;
        // The cap on the straight moves; with `tool_speed_near`, it holds near the hand's
        // position at `q`.
        let speed = |hand: Hand, q: &[f32]| HandSpeed {
            hand,
            linear: o.tool_speed,
            angular: None,
            near: o.tool_speed_near.map(|radius| Near {
                point: robot.ee_pose(q, hand).position,
                radius,
            }),
            tool_offset: None,
        };
        let n = robot.dof();
        // The move in ends at the grasp or release, and the move away starts there.
        let (in_end, away_start) = (&c.approach[c.approach.len() - n..], &c.depart[..n]);
        // A second hand is held under the cap on its own move too.
        let capped =
            |path: &[f32], hand: Hand, q: &[f32], carried: Option<&Carried>| match &c.partner {
                None => Trajectory::capped(robot, path, 1.0, &[speed(hand, q)], carried),
                Some(partner) => {
                    let caps = [speed(hand, q), speed(partner.hand, q)];
                    Trajectory::capped(robot, path, 1.0, &caps, carried)
                }
            };
        let (effect, cost) = leaves(c);
        Ok(TaskPlan {
            candidate: c.index,
            cost,
            transit: match c.transits {
                // The plan's own timing, but where the hand carries mass the planner knew nothing of.
                true if on_transit.is_none() && c.transit_timed.is_some() => {
                    c.transit_timed.clone()
                }
                true => Some(Trajectory::capped(
                    robot,
                    &c.transit,
                    1.0,
                    &[],
                    on_transit.as_ref(),
                )?),
                false => None,
            },
            approach: capped(&c.approach, c.hand, in_end, on_approach.as_ref())?,
            stroke: None,
            depart: capped(&c.depart, c.away_hand(), away_start, on_depart.as_ref())?,
            effect,
        })
    };
    let timed: Vec<Result<TaskPlan<E>>> =
        device.install(|| complete.par_iter().map(time).collect());
    // A candidate whose motions no timing keeps within the limits (a torque gravity alone breaks)
    // stops there, as one that fails a step does.
    let mut plans: Vec<Vec<TaskPlan<E>>> = vec![vec![]; tasks];
    for (c, plan) in complete.iter().zip(timed) {
        match plan {
            Ok(plan) => plans[c.task].push(plan),
            Err(Error::Unsafe(_)) => {}
            Err(other) => return Err(other),
        }
    }
    Ok(plans
        .into_iter()
        .enumerate()
        .map(|(t, mut plans)| {
            if plans.is_empty() {
                let mine = candidates.iter().filter(|c| c.task == t);
                return Err(TaskFailure {
                    candidates: mine.map(|c| stopped(c, stroked)).collect(),
                });
            }
            plans.sort_by(by_cost);
            Ok(plans)
        })
        .collect())
}

/// Where candidate `c`, which did not get through, stopped and why, `stroked` saying how far an
/// articulation's stroke went.
fn stopped(c: &Candidate, stroked: Option<Stroked<'_>>) -> CandidateStop {
    let step = match STEPS.get(c.passed) {
        None => return CandidateStop::Timing,
        Some(TaskStep::Transit) => {
            return match &c.unplanned {
                Some(failure) => CandidateStop::Transit(failure.clone()),
                None => CandidateStop::Constrained,
            };
        }
        Some(&step) => step,
    };
    let why = c
        .stop
        .clone()
        .expect("start, reach and each rejected task motion record a stop");
    match (step, why) {
        (TaskStep::Start, ToolPathStop::Collision { contacts, .. }) => {
            CandidateStop::Start { contacts }
        }
        (TaskStep::Reach, why) => CandidateStop::Reach(why),
        (TaskStep::Turn, why) => {
            stroked.expect("only an articulation stops at its stroke: the rest pass it")(c, why)
        }
        (TaskStep::Approach, why) => CandidateStop::Approach(why),
        (TaskStep::Depart, why) => CandidateStop::Depart(why),
        (
            TaskStep::Start | TaskStep::Pull | TaskStep::Transit | TaskStep::Timing,
            ToolPathStop::Unreachable { .. }
            | ToolPathStop::Collision { .. }
            | ToolPathStop::Jump { .. }
            | ToolPathStop::Stationary,
        ) => unreachable!("a start stops by a collision, and the steps listed are those above"),
    }
}

/// A candidate's world in a batch of one world per task.
fn by_task(_: usize, c: &Candidate) -> WorldId {
    WorldId(c.task)
}

/// The links of hand `hand` that may touch what it grasps: its fingers, or the whole hand if it
/// has none.
pub(crate) fn fingers(robot: &Robot, hand: Hand) -> Vec<&str> {
    let fingers = robot.finger_links(hand);
    if fingers.is_empty() {
        robot.hand_links(hand)
    } else {
        fingers
    }
}

/// What `task`'s grasp `index` leaves the hand holding, with the second hand of a pick by two at
/// its grasp of the pair. Its spheres ([`Held::spheres`]) are fitted at [`SphereOptions`]'
/// defaults, as a moving turn's are: all of it, within 5 mm of it, however many spheres that
/// takes. The returned hold keeps them for a place, whose own `Held::spheres` may fit it closer to
/// narrow walls.
fn held(task: &Pick, worlds: &Worlds, index: usize) -> Held {
    let world = &worlds[task.world.0];
    let part = &world[task.object];
    // A grasp of the part as one of what is carried.
    let carried = |grasp: Pose| match &task.body {
        Some(body) => body
            .shape
            .pose
            .rigid()
            .inverse()
            .mul_pose(part.pose.rigid().mul_pose(grasp.rigid())),
        None => grasp,
    };
    let shape = task.body.as_ref().map_or(part, |body| &body.shape);
    // Each of the object's other shapes where it stands in the frame of what is held, bare, as
    // an object a hand holds is.
    let frame = shape.pose.rigid().inverse();
    let parts = task.parts.iter().map(|&k| &world[k]);
    let parts = parts.map(|p| p.placed(frame.mul_pose(p.pose.rigid())).bare());
    let also = task.also.iter().map(|also| Grip {
        hand: also.hand,
        grasp: carried(also.grasps[index].pose),
    });
    Held {
        parts: parts.collect(),
        carries: vec![],
        touch_links: vec![],
        also: also.collect(),
        locked: task.grasps[index].locked.clone(),
        hand: task.hand,
        object: shape.placed(Pose::IDENTITY).bare(),
        grasp: carried(task.grasps[index].pose),
        spheres: SphereOptions::default(),
        payload: task.payload,
    }
}

/// `pose` moved `distance` back along its own z axis.
pub(crate) fn behind(pose: Pose, distance: f32) -> Pose {
    Pose::new(
        pose.position - pose.rotation * Vec3::Z * distance,
        pose.rotation,
    )
}

/// That task `i` has `poses` (its grasps' or releases', called `what`), each finite with a unit
/// rotation.
pub(crate) fn check_poses<'a>(
    i: usize,
    what: &str,
    poses: impl ExactSizeIterator<Item = &'a Pose>,
) -> Result<()> {
    ensure_input!(poses.len() > 0, "task {i} has no {what}s");
    for (k, pose) in poses.enumerate() {
        pose.check(format_args!("task {i}: {what} {k}"))?;
    }
    Ok(())
}

pub(crate) fn check_options(o: &TaskOptions) -> Result<()> {
    ensure_input!(
        o.tool_speed
            .is_none_or(|speed| speed.is_finite() && speed > 0.0),
        "the tool speed must be finite and positive, got {:?}",
        o.tool_speed
    );
    if let Some(radius) = o.tool_speed_near {
        ensure_input!(
            radius.is_finite() && radius > 0.0,
            "tool_speed_near must be a positive distance, got {radius} m"
        );
    }
    ensure_input!(
        o.min_fraction > 0.0 && o.min_fraction <= 1.0,
        "min_fraction must be in (0, 1], got {}",
        o.min_fraction
    );
    Ok(())
}

/// The world each step of a task runs in, and whether it plans its transit.
pub(crate) struct Steps<'a> {
    pub(crate) world: WorldId,
    pub(crate) transit_world: WorldId,
    pub(crate) depart_world: WorldId,
    pub(crate) transit: bool,
    pub(crate) constraints: &'a [HandConstraint],
}

impl<'a> Steps<'a> {
    fn of_pick(t: &'a Pick) -> Self {
        Self {
            world: t.world,
            transit_world: t.transit_world.unwrap_or(t.world),
            depart_world: t.depart_world.unwrap_or(t.world),
            transit: t.transit,
            constraints: &t.constraints,
        }
    }

    fn of_place(t: &'a Place) -> Self {
        Self {
            world: t.world,
            transit_world: t.transit_world.unwrap_or(t.world),
            depart_world: t.depart_world.unwrap_or(t.world),
            transit: t.transit,
            constraints: &t.constraints,
        }
    }
}

/// Task `i`'s world, after checking its steps' worlds, its start and its hand.
pub(crate) fn check_task<'a>(
    robot: &Robot,
    worlds: &'a Worlds,
    i: usize,
    steps: &Steps<'_>,
    start: &[f32],
    (argument, hand): (&str, Hand),
    holding: &[Held],
) -> Result<&'a World> {
    let w = worlds.check(steps.world, format_args!("task {i}"))?;
    for (step, other) in [
        ("transit", steps.transit_world),
        ("depart", steps.depart_world),
    ] {
        if other == steps.world {
            continue;
        }
        let o = worlds.check(other, format_args!("task {i}: {step}"))?;
        let ids = |w: &World| w.iter().map(|(id, _)| id).collect::<Vec<_>>();
        ensure_input!(
            ids(o) == ids(w),
            "task {i}: {step} {other} has other obstacles than {}; a step's world holds the same \
             obstacles, by the same ids",
            steps.world
        );
    }

    robot.check_hand(hand, format_args!("task {i}: {argument} names "))?;
    ensure_input!(
        !held::occupied(robot, holding, hand),
        "task {i}: hand {} holds an object already, one of the task's `holding`: work with \
         another hand",
        hand.0
    );
    constraint::check(robot, steps.constraints, &format!("task {i}"))?;
    if steps.transit
        && let Some(why) = constraint::breach(robot, steps.constraints, start)
    {
        return Err(input!("task {i}: the start breaks its constraints: {why}"));
    }
    Ok(w)
}

fn check_support(
    i: usize,
    world: &World,
    support: &[ObstacleId],
    object: Option<ObstacleId>,
) -> Result<()> {
    if let Some(&s) = support
        .iter()
        .find(|&&s| world.get(s).is_none() || Some(s) == object)
    {
        return Err(input!(
            "task {i}: support {} must be another of the world's obstacles",
            s.0
        ));
    }
    Ok(())
}

/// A hand moving one obstacle of its world on a joint by a grasp of it ([`articulate`]): turning
/// it about a line, as a knob, a cap, a lever or a valve's wheel turns, or drawing it along one, as
/// a drawer's handle draws ([`Stroke`]).
#[derive(Clone, Debug)]
pub struct Articulate {
    /// The world in the batch, the first by default: the one the hand grips, moves the object and
    /// lets go in, and the transit's unless `transit_world` names another.
    pub world: WorldId,
    /// The world the start is checked and the transit planned in, where it is another: as many
    /// obstacles as `world` has, by the same ids, shaped or touched ([`Obstacle::touch`]) otherwise.
    pub transit_world: Option<WorldId>,
    /// Where the robot starts, at rest.
    pub start: Vec<f32>,
    /// Whether the path from the start to where the move in begins is planned: true. Without it
    /// the plans hold the moves in and away and the stroke alone ([`TaskPlan::begin`] is where a
    /// way to them ends), and the start, which is not checked for collision, only says which
    /// configuration at a grasp is nearest and where the joints other hands move wait.
    pub transit: bool,
    /// The hand that moves it.
    pub hand: Hand,
    /// The object: an obstacle of the world. A distance grid may only be gripped where it stays
    /// where it is (a pull, or a turn that `stays`).
    pub object: ObstacleId,
    /// Ways of holding the object, each a pose of the hand's IK frame in the object's frame (its
    /// center and rotation), as [`Pick::grasps`]; any one will do.
    pub grasps: Vec<Hold>,
    /// How far back along its own z axis the hand begins to move in to a grasp, and moves away to
    /// once it lets go (meters).
    pub approach: f32,
    /// How the hand moves the object once it holds it.
    pub stroke: Stroke,
    /// Where the hands must stay along the transit ([`HandConstraint`]), as a pick's. The start
    /// must keep them; a grasp whose move in begins where they break stops at the transit.
    pub constraints: Vec<HandConstraint>,
    /// How many plans will do, as [`Pick::enough`]: `None`, every grasp is tried; with a count,
    /// the grasps are tried in their order, 32 and then twice as many each time, until that many
    /// have got through.
    pub enough: Option<usize>,
    /// What other hands hold through the task ([`Held`]s, as a problem's `holding`), each checked
    /// as part of the robot at every step: empty, nothing. A call runs the tasks that hold alike
    /// as a batch of their own, as it runs problems, and a task works with a hand that holds none.
    pub holding: Vec<Held>,
}

/// How an [`Articulate`]'s hand moves the object it holds, its plan's stroke
/// ([`TaskPlan::stroke`]).
#[derive(Clone, Debug)]
pub enum Stroke {
    /// Turning it about a line, the hand carried about it ([`Screw::path`]).
    Turn {
        /// The line the object turns about and how far it moves along it as it turns, in the
        /// world's frame: a knob's or a wheel's axis, a lever's hinge, a cap's axis and its
        /// thread's pitch. None is the hand's own z axis through its IK frame at the grasp,
        /// without a pitch: a turn in place, as a knob gripped on its axis turns.
        screw: Option<Screw>,
        /// How far it turns (radians), right-handed about the screw's direction, or about the
        /// hand's z axis where there is no screw: not 0.
        angle: f32,
        /// Obstacles the object may touch as it turns: what it turns in or on, as a lever's mount,
        /// a cap's bottle or the panel a knob sits in, as [`Pick::support`] is what a picked object
        /// may touch as it leaves. Not read where the object `stays`.
        support: Vec<ObstacleId>,
        /// Whether the obstacle stays where it is while the hand turns: false, the whole obstacle
        /// turns, held by the hand through the turn and checked where it sweeps against everything
        /// else of the world but `support`. True where the world holds the part that turns and
        /// what it turns in as one obstacle, as a knob a camera could not tell from its panel:
        /// then the obstacle stays where it is, the fingers alone may touch it, and nothing checks
        /// the part's sweep.
        stays: bool,
    },
    /// Drawing it along a straight line, the hand keeping its turn. The obstacle stays where it
    /// is, as the fixture a handle is on: the fingers alone may touch it, and the drawer's own
    /// sweep is outside the plan.
    Pull {
        /// The line's unit direction in the world's frame, whatever the grasp.
        direction: Vec3,
        /// How far along it (meters), signed: not 0.
        distance: f32,
    },
}

impl Articulate {
    /// Hand 0 moves `object` of the first world by `stroke` from `start` by any of `grasps` (holds,
    /// or poses held with the fingers as loaded), moving in to the grasp and away from it 10 cm
    /// along the hand's z axis.
    #[must_use]
    pub fn new(
        start: impl Into<Vec<f32>>,
        object: ObstacleId,
        grasps: impl IntoIterator<Item: Into<Hold>>,
        stroke: Stroke,
    ) -> Self {
        Self {
            world: WorldId::default(),
            transit_world: None,
            start: start.into(),
            transit: true,
            hand: Hand::default(),
            object,
            grasps: grasps.into_iter().map(Into::into).collect(),
            approach: 0.1,
            stroke,
            constraints: vec![],
            enough: None,
            holding: vec![],
        }
    }

    /// The task as [`articulated`] runs it.
    fn articulation(&self) -> Articulation<'_> {
        let (support, stays) = match &self.stroke {
            Stroke::Turn { support, stays, .. } => (&support[..], *stays),
            Stroke::Pull { .. } => (&[][..], true),
        };
        Articulation {
            steps: Steps {
                world: self.world,
                transit_world: self.transit_world.unwrap_or(self.world),
                depart_world: self.world,
                transit: self.transit,
                constraints: &self.constraints,
            },
            start: &self.start,
            hand: self.hand,
            object: self.object,
            grasps: &self.grasps,
            support,
            approach: self.approach,
            stays,
            stroke: &self.stroke,
        }
    }
}

/// Moves each task's object by its stroke ([`Stroke`]), trying each of its grasps. IK solves at
/// the grasp, where the fingers ([`Robot::finger_links`], or for a turn of a primitive the hand's
/// links where it has none) may touch the object, and the stroke is followed from every
/// configuration it finds there, nearest the start first: a turn's hand carried about its screw
/// ([`Screw::path`]) and kept within the tool path's precision of its true arc (half of it for how
/// far the straight moves between the screw's waypoints sag from the arc, half for how far the
/// hand strays from them), a pull's drawn straight to its distance. A grasp gets through where
/// some configuration at it makes the whole stroke within the joints' ranges and clear of the
/// world, then the moves in and away: the nearest such is its plan's. So a grasp is not lost where
/// the configuration nearest the start runs into a joint limit halfway and another at the same
/// grasp makes it; where none does, its stop says how far the one that got farthest went
/// ([`CandidateStop::Turn`], [`CandidateStop::Pull`]). [`TaskOptions::min_fraction`] holds for the
/// moves in and away; the stroke is made whole or not at all.
///
/// The hand holds a turned object through the turn, as a pick's lift holds what it picked up: the
/// object is part of the robot there, and its world is the task's without it, so what the object
/// sweeps is checked against everything else of the world but its `support`, and against the arm.
/// A pull's object, or a turn's that `stays`, stays where it is instead, the fingers alone free to
/// touch it, and nothing checks the part's sweep. Through the reach and the move in the fingers may
/// touch the object, and nothing else of the robot may; the move away goes back along the hand's z
/// axis from where the stroke ends, the fingers free to touch the object where it stands. The
/// stroke is timed with the hand under [`TaskOptions::tool_speed`] all along. Run the transit and
/// the approach, close the gripper, run the stroke ([`TaskPlan::stroke`]), open the gripper, then
/// run the departure. A turn's [`TaskPlan::effect`] is `Some` of the obstacle to put back in its
/// world, turned or at its original pose for a turn that stays. A pull's effect is `None`. Measure
/// the pulled part's new pose before updating the world.
pub fn articulate(
    device: &Device,
    worlds: &Worlds,
    tasks: &[Articulate],
    o: &TaskOptions,
) -> Result<Vec<Outcome<Option<Obstacle>>>> {
    let corrected = device
        .robot()
        .correct_starts(tasks, "task", |t| &t.start, |t| &mut t.start)?;
    check_articulations(device.robot(), worlds, &corrected, o)?;
    let holding: Vec<&[Held]> = corrected.iter().map(|t| &t.holding[..]).collect();
    held::by_task_hold(device, worlds, &holding, |device, numbers| {
        let tasks = held::subset(&corrected, numbers);
        by_grasps(device, worlds, &tasks, o, |device, worlds, group, o| {
            let motions: Vec<_> = group.iter().map(Articulate::articulation).collect();
            articulated(device, worlds, &motions, o)
        })
    })
}

impl Stroke {
    /// How far it goes: a turn's angle, a pull's distance.
    fn amount(&self) -> f32 {
        match *self {
            Self::Turn { angle, .. } => angle,
            Self::Pull { distance, .. } => distance,
        }
    }

    fn check(&self, i: usize) -> Result<()> {
        match *self {
            Self::Turn { screw, angle, .. } => {
                if let Some(screw) = screw {
                    screw.check().map_err(|e| input!("task {i}: {e}"))?;
                }
                ensure_input!(
                    angle.is_finite() && angle != 0.0,
                    "task {i} turns by a finite angle other than 0, got {angle} rad"
                );
            }
            Self::Pull {
                direction,
                distance,
            } => {
                ensure_input!(
                    direction.is_finite() && (direction.length() - 1.0).abs() < 1e-3,
                    "task {i} needs a unit pull direction, got {direction}"
                );
                ensure_input!(
                    distance.is_finite() && distance != 0.0,
                    "task {i} needs a finite nonzero pull distance, got {distance} m"
                );
            }
        }
        Ok(())
    }

    /// A pull uses the measured finger links alone. A turn keeps its grasp convention for a
    /// robot whose hand has no finger links when it grips a primitive.
    fn contact(&self, robot: &Robot, hand: Hand, shape: &Obstacle) -> Touch {
        let links = match (self, &shape.shape) {
            (Self::Pull { .. }, _) | (_, Shape::Sdf { .. }) => robot.finger_links(hand),
            (Self::Turn { .. }, _) => fingers(robot, hand),
        };
        Touch::new(links)
    }
}

/// At this grasp's IK pose, resolve a turn about the tool's own axis.
fn screw_at(screw: Option<Screw>, at: Pose) -> Screw {
    screw.unwrap_or_else(|| Screw::about(at.position, (at.rotation * Vec3::Z).normalize()))
}

/// What [`articulated`] reads of a task, once a group of grasps has its fingers relocked.
struct Articulation<'a> {
    steps: Steps<'a>,
    start: &'a [f32],
    hand: Hand,
    object: ObstacleId,
    grasps: &'a [Hold],
    support: &'a [ObstacleId],
    approach: f32,
    stays: bool,
    stroke: &'a Stroke,
}

fn check_articulations(
    robot: &Robot,
    worlds: &Worlds,
    tasks: &[Articulate],
    o: &TaskOptions,
) -> Result<()> {
    check_options(o)?;
    let mut checked = vec![];
    for (i, task) in tasks.iter().enumerate() {
        let t = task.articulation();
        let world = check_task(
            robot,
            worlds,
            i,
            &t.steps,
            t.start,
            ("hand", t.hand),
            &task.holding,
        )?;
        if t.stays {
            ensure_input!(
                world.get(t.object).is_some(),
                "task {i}: obstacle {} is not in the world",
                t.object.0
            );
        } else {
            check_object(world, i, t.object.0, "turned")?;
        }
        check_poses(i, "grasp", t.grasps.iter().map(|h| &h.pose))?;
        ensure_input!(
            t.approach.is_finite() && t.approach > 0.0,
            "task {i} needs a positive approach, got {} m",
            t.approach
        );
        t.stroke.check(i)?;
        if let Stroke::Pull { distance, .. } = *t.stroke {
            let step = ToolPathOptions::default().step;
            let steps = (distance.abs() / step).ceil() as usize;
            Vec::<(Pose, f32)>::new()
                .try_reserve_exact(steps.saturating_add(1))
                .map_err(|_| input!("task {i}: a pull of {distance} m at steps of {step} m needs more poses than can be held"))?;
        }
        check_support(i, world, t.support, Some(t.object))?;
        check_tries(robot, i, task, &mut checked)?;
        let object = world[t.object].pose.rigid();
        for (g, hold) in t.grasps.iter().enumerate() {
            let at = object.mul_pose(hold.pose.rigid());
            match *t.stroke {
                Stroke::Turn { screw, angle, .. } => {
                    screw_at(screw, at)
                        .count(at, angle, ToolPathOptions::default().precision / 2.0)
                        .map_err(|e| input!("task {i}, grasp {g}: {e}"))?;
                }
                Stroke::Pull {
                    direction,
                    distance,
                } => {
                    let direction = direction.normalize();
                    let end = at.position + direction * distance;
                    at.check(format_args!("task {i}, grasp {g}: the start pose"))?;
                    ensure_input!(
                        end.distance(at.position).is_finite(),
                        "task {i}, grasp {g}: drawing from {at:?} by {distance} m along {direction} ends at {end}"
                    );
                    if end == at.position {
                        let least = smallest_pull(at.position, direction, distance);
                        return Err(input!(
                            "task {i}, grasp {g}: a pull of {distance} m rounds to its start; the smallest distance that moves in this direction is {least} m"
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

/// Positive float bits increase with magnitude. Search only after a pull rounded to its start,
/// using the stroke's own multiply and add so ties round the same way.
fn smallest_pull(start: Vec3, direction: Vec3, distance: f32) -> f32 {
    let (mut still, mut moved) = (distance.abs().to_bits(), f32::MAX.to_bits());
    while moved - still > 1 {
        let mid = still.midpoint(moved);
        if start + direction * f32::from_bits(mid).copysign(distance) == start {
            still = mid;
        } else {
            moved = mid;
        }
    }
    f32::from_bits(moved).copysign(distance)
}

/// How a turn is followed: at half the tool path's precision, the other half being for how far
/// the straight moves between the screw's waypoints sag from the arc. The two add, and neither is
/// held tighter than the other.
fn turning_options() -> ToolPathOptions {
    ToolPathOptions {
        precision: ToolPathOptions::default().precision / 2.0,
        ..ToolPathOptions::default()
    }
}

/// Checked articulations whose grasps keep the device robot's locked joints.
fn articulated(
    device: &Device,
    worlds: &Worlds,
    tasks: &[Articulation<'_>],
    o: &TaskOptions,
) -> Result<Vec<Outcome<Option<Obstacle>>>> {
    let robot = device.robot();
    let n = robot.dof();
    let turning = turning_options();
    // Per grasp of each task, in order: a candidate, the waypoints its stroke follows and the
    // object as the stroke leaves it.
    let mut candidates = vec![];
    let mut ways: Vec<Vec<Pose>> = vec![];
    let mut placed = vec![];
    let mut first = vec![];
    for (t, task) in tasks.iter().enumerate() {
        first.push(candidates.len());
        let object = &worlds[task.steps.world.0][task.object];
        for (index, hold) in task.grasps.iter().enumerate() {
            let at = object.pose.rigid().mul_pose(hold.pose.rigid());
            let (end, path, left) = match *task.stroke {
                Stroke::Turn { screw, angle, .. } => {
                    let screw = screw_at(screw, at);
                    let left = if task.stays {
                        object.clone()
                    } else {
                        object.placed(screw.carry(object.pose.rigid(), angle))
                    };
                    (
                        screw.carry(at, angle),
                        screw.path(at, angle, turning.precision)?,
                        Some(left),
                    )
                }
                Stroke::Pull {
                    direction,
                    distance,
                } => {
                    let end =
                        Pose::new(at.position + direction.normalize() * distance, at.rotation);
                    (end, vec![end], None)
                }
            };
            let poses = [behind(at, task.approach), at, behind(end, task.approach)];
            candidates.push(Candidate::new(
                t,
                index,
                &task.steps,
                task.hand,
                task.start,
                poses,
            ));
            ways.push(path);
            placed.push(left);
        }
    }
    let id = |c: &Candidate| first[c.task] + c.index;

    // Starts clear of everything, the object included.
    let worlds_of: Vec<WorldId> = tasks.iter().map(|t| t.steps.transit_world).collect();
    start(
        device,
        worlds,
        &mut live(&mut candidates, TaskStep::Start),
        &worlds_of,
    )?;

    // Each configuration IK finds at a grasp, the fingers touching the object, is a try of its
    // own, nearest the start first.
    let mut tries: Vec<Candidate> = vec![];
    let mut reaching = live(&mut candidates, TaskStep::Reach);
    let touching: Vec<World> = tasks
        .iter()
        .map(|t| {
            let mut w = worlds[t.steps.world.0].clone();
            let contact = t.stroke.contact(robot, t.hand, &w[t.object]);
            w[t.object].touch.push(contact);
            w
        })
        .collect();
    let touching = device.upload(&touching)?;
    if !reaching.is_empty() {
        let (problems, solved) = solve(device, &touching, &reaching, &by_task, &o.ik)?;
        let failures = ik::failures(device, &touching, &problems, &solved, &o.ik)?;
        for (k, (c, failure)) in reaching.iter_mut().zip(failures).enumerate() {
            let found = reach_solutions(c, &solved, k, failure);
            tries.extend(found.chunks(n).map(|q| c.tried_from(q)));
        }
    }

    // Every try's stroke: where it is whole, its motion (`made`); where not, how far it got.
    let path_of = |c: &Candidate| ToolPath {
        world: WorldId(c.task),
        ..ToolPath::new(c.grasped.clone(), c.hand, ways[id(c)].clone())
    };
    let mut made: Vec<Vec<f32>> = vec![vec![]; tries.len()];
    let mut progress: Vec<Option<f32>> = vec![None; tries.len()];
    let mut take = |i: usize, c: &mut Candidate, followed: Followed| {
        let fraction = followed.fraction;
        match task_motion(followed, 1.0) {
            Ok(path) => {
                made[i] = path;
                c.passed += 1;
            }
            Err(why) => {
                progress[i] = Some(if matches!(why, ToolPathStop::Stationary) {
                    0.0
                } else {
                    fraction * tasks[c.task].stroke.amount()
                });
                c.stop = Some(why);
            }
        }
    };
    // Where the obstacle stays, the fingers turn or draw in it: the tries of the turns one batch,
    // those of the pulls another, each followed at its stroke's precision.
    let (staying, holding): (Vec<usize>, Vec<usize>) =
        (0..tries.len()).partition(|&i| tasks[tries[i].task].stays);
    let (pulling, staying): (Vec<usize>, Vec<usize>) = (staying.into_iter())
        .partition(|&i| matches!(tasks[tries[i].task].stroke, Stroke::Pull { .. }));
    for (group, along) in [(staying, &turning), (pulling, &ToolPathOptions::default())] {
        if group.is_empty() {
            continue;
        }
        let paths: Vec<ToolPath> = group.iter().map(|&i| path_of(&tries[i])).collect();
        let followed = tool_path::follow(device, &touching, &paths, along)?;
        for (&i, followed) in group.iter().zip(followed) {
            take(i, &mut tries[i], followed);
        }
    }
    // Where it turns, the hand holds it as the grasp does, in its task's world without it,
    // touching the task's support: the tries of each grasp a batch on a device holding it, built
    // and run as a pick's lifts are, the object's spheres fitted once.
    let mut grips: Vec<(Held, Vec<usize>)> = vec![];
    for i in holding {
        let c = &tries[i];
        match grips.last_mut() {
            Some((_, group)) if id(&tries[group[0]]) == id(c) => group.push(i),
            _ => {
                let t = &tasks[c.task];
                let held = Held {
                    parts: vec![],
                    carries: vec![],
                    touch_links: vec![],
                    also: vec![],
                    locked: t.grasps[c.index].locked.clone(),
                    hand: t.hand,
                    object: worlds[t.steps.world.0][t.object]
                        .placed(Pose::IDENTITY)
                        .bare(),
                    grasp: t.grasps[c.index].pose,
                    // As a pick's (`held`).
                    spheres: SphereOptions::default(),
                    payload: None,
                };
                grips.push((held, vec![i]));
            }
        }
    }
    if !grips.is_empty() {
        let helds: Vec<&Held> = grips.iter().map(|(held, _)| held).collect();
        let fitted = Fitted::new(device, robot, &helds)?;
        // One upload per hand: what one hand holds is the link its worlds name.
        let without = |hand: Hand| {
            tasks
                .iter()
                .map(|t| {
                    let mut w = worlds[t.steps.world.0].clone();
                    w.remove(t.object)?;
                    if t.hand == hand {
                        for &support in t.support {
                            w[support].touch.push(Touch::held(hand));
                        }
                    }
                    Ok(w)
                })
                .collect::<Result<Vec<World>>>()
        };
        let mut uploads: Vec<(Hand, Worlds)> = vec![];
        for (held, _) in &grips {
            if uploads.iter().all(|(hand, _)| *hand != held.hand) {
                uploads.push((held.hand, device.upload(&without(held.hand)?)?));
            }
        }
        let each = device.in_turns(&mut grips, |k, (held, group)| {
            let (_, uploaded) = uploads
                .iter()
                .find(|(hand, _)| *hand == held.hand)
                .expect("every hand that turns an object has its worlds");
            // Built where it is used, so that building one overlaps the other grasps' turns.
            let holder = fitted.holder(device, robot, k, held)?;
            let paths: Vec<ToolPath> = group.iter().map(|&i| path_of(&tries[i])).collect();
            tool_path::follow(&holder, uploaded, &paths, &turning)
        })?;
        for ((_, group), followed) in grips.iter().zip(each) {
            for (&i, followed) in group.iter().zip(followed) {
                take(i, &mut tries[i], followed);
            }
        }
    }

    // In to the grasp from each configuration that makes the turn, then away from where it ends,
    // in a world per grasp with the object where the turn leaves it.
    let mut moving = live(&mut tries, TaskStep::Approach);
    straight(device, &touching, &mut moving, &by_task, Leg::In, o)?;
    let departing = STEPS.iter().position(|&s| s == TaskStep::Depart);
    let departing = departing.expect("every step is listed");
    for (c, made) in tries.iter_mut().zip(&made) {
        if c.passed == departing {
            c.grasped = made[made.len() - n..].to_vec();
        }
    }
    let mut leaving = live(&mut tries, TaskStep::Depart);
    if !leaving.is_empty() {
        let mut grasps: Vec<usize> = leaving.iter().map(|c| id(c)).collect();
        grasps.dedup();
        let left: Vec<World> = grasps
            .iter()
            .map(|&g| {
                let c = &candidates[g];
                let t = &tasks[c.task];
                let mut w = worlds[t.steps.world.0].clone();
                // Where the turn leaves it, with the touches it had.
                if let Some(object) = &placed[g] {
                    w[t.object] = object.clone();
                }
                let contact = t.stroke.contact(robot, t.hand, &w[t.object]);
                w[t.object].touch.push(contact);
                w
            })
            .collect();
        let left = device.upload(&left)?;
        let in_its = |_: usize, c: &Candidate| {
            let g = grasps.binary_search(&id(c));
            WorldId(g.expect("every grasp moving away has its world"))
        };
        straight(device, &left, &mut leaving, &in_its, Leg::Away, o)?;
    }

    // Each grasp's try: the first, nearest the start, that is through the move away; or where
    // none is, the one that got farthest, nearest first, and at the turn the one that turned
    // farthest.
    let mut chosen: Vec<Option<usize>> = vec![None; candidates.len()];
    let far = |i: usize| progress[i].unwrap_or(0.0).abs();
    let mut tries = tries.into_iter().enumerate().peekable();
    while let Some((mut b, mut best)) = tries.next() {
        let g = id(&best);
        while let Some((i, next)) = tries.next_if(|(_, c)| id(c) == g) {
            if next.passed > best.passed || next.passed == best.passed && far(i) > far(b) {
                (b, best) = (i, next);
            }
        }
        candidates[g] = best;
        chosen[g] = Some(b);
    }

    // From the start, around the object as it stands.
    let constraints: Vec<&[HandConstraint]> = tasks.iter().map(|t| t.steps.constraints).collect();
    transit(
        device,
        worlds,
        &mut live(&mut candidates, TaskStep::Transit),
        &constraints,
        &o.plan,
    )?;

    // A stop at the stroke says how far the try that got farthest went.
    let stroked = |c: &Candidate, why: ToolPathStop| {
        let tried = chosen[id(c)].expect("a candidate at its stroke has tried it");
        let made = progress[tried].expect("a try that stops at its stroke says how far it got");
        match tasks[c.task].stroke {
            Stroke::Turn { .. } => CandidateStop::Turn { turned: made, why },
            Stroke::Pull { .. } => CandidateStop::Pull { pulled: made, why },
        }
    };
    let mut outcomes = choose(
        device,
        tasks.len(),
        &candidates,
        o,
        |c| (placed[id(c)].clone(), tasks[c.task].grasps[c.index].cost),
        // What the hand turns or pulls stays where it is fixed.
        |_| Ok([None; 3]),
        Some(&stroked),
    )?;
    // Each plan's stroke, timed with the hand under the tool speed all along it, which the hand
    // holds the object through, the plans then in their order again ([`by_cost`]).
    let mut plans: Vec<(usize, &mut TaskPlan<Option<Obstacle>>)> = vec![];
    for (t, outcome) in outcomes.iter_mut().enumerate() {
        if let Ok(found) = outcome {
            plans.extend(found.iter_mut().map(|plan| (t, plan)));
        }
    }
    let timed = |(t, plan): &mut (usize, &mut TaskPlan<Option<Obstacle>>)| -> Result<()> {
        let tried = chosen[first[*t] + plan.candidate].expect("a plan's grasp has its try");
        let cap = HandSpeed {
            hand: tasks[*t].hand,
            linear: o.tool_speed,
            angular: None,
            near: None,
            tool_offset: None,
        };
        let trajectory = Trajectory::time(
            robot,
            &made[tried],
            &Timing {
                hand_speeds: vec![cap],
                ..Timing::default()
            },
        )?;
        plan.stroke = Some(trajectory);
        Ok(())
    };
    device.install(|| plans.par_iter_mut().try_for_each(timed))?;
    let succeeded = outcomes.iter_mut().filter_map(|o| o.as_mut().ok());
    for found in succeeded {
        found.sort_by(by_cost);
    }
    Ok(outcomes)
}

/// A task that grips its object by any of its grasps, each keeping the robot's locked joints at
/// values of its own, tried as [`Pick::enough`] says: a pick or an articulation.
trait Gripping: Clone + Send + Sync {
    fn holds(&self) -> &[Hold];
    fn plans_wanted(&self) -> Option<usize>;
    /// The task by its grasps `grasps` alone.
    fn by(&self, grasps: &[usize]) -> Self;
}

impl Gripping for Pick {
    fn holds(&self) -> &[Hold] {
        &self.grasps
    }

    fn plans_wanted(&self) -> Option<usize> {
        self.enough
    }

    /// The second hand's grasps of a pick by two are subset alike, a pair each.
    fn by(&self, grasps: &[usize]) -> Self {
        let some = |all: &[Hold]| -> Vec<Hold> { grasps.iter().map(|&g| all[g].clone()).collect() };
        Pick {
            grasps: some(&self.grasps),
            also: self.also.as_ref().map(|also| HandGrasps {
                hand: also.hand,
                grasps: some(&also.grasps),
            }),
            ..self.clone()
        }
    }
}

impl Gripping for Articulate {
    fn holds(&self) -> &[Hold] {
        &self.grasps
    }

    fn plans_wanted(&self) -> Option<usize> {
        self.enough
    }

    fn by(&self, grasps: &[usize]) -> Self {
        Articulate {
            grasps: grasps.iter().map(|&g| self.grasps[g].clone()).collect(),
            ..self.clone()
        }
    }
}

/// A second hand's grasps of what a pick's hand picks up ([`Pick::also`]).
#[derive(Clone, Debug)]
pub struct HandGrasps {
    /// The hand: another of the robot's than the pick's.
    pub hand: Hand,
    /// Its ways of holding the object, as [`Pick::grasps`] are, in the same frame: one for each
    /// of them, entry by entry, each the second hand's hold of that pair.
    pub grasps: Vec<Hold>,
}

/// What a candidate of a pick or a place by two hands asks of the second hand.
struct Partner {
    hand: Hand,
    /// Its IK frame's pose at the grasp or release.
    at: Pose,
    /// Where its own straight move begins (a pick's move in) or ends (a place's move away).
    off: Pose,
    /// The joints held still on the first hand's own straight move (the second's) and on the
    /// second's (the first's).
    hold_first: Vec<usize>,
    hold_second: Vec<usize>,
    /// The joints neither hand moves, which wait where the start has them through the transit.
    idle: Vec<usize>,
    /// What both hands hold, and the straight move on which they hold it: the first hand's, the
    /// second kept at its grasp. On the other, each hand moves on its own in turn.
    held: Held,
    holding: Leg,
}

impl Partner {
    /// The second hand of pair `index` of `task`, whose object's pose is `object`, as both hands
    /// hold it once they lift it (`held`): at its grasp, its own move in beginning the task's
    /// approach back along its z axis. Out of line, as `ik::hands_placed` says.
    #[inline(never)]
    fn picking(robot: &Robot, task: &Pick, held: Held, object: Pose, index: usize) -> Self {
        let also = task
            .also
            .as_ref()
            .expect("a pick by two hands has a second hand");
        let at = object.mul_pose(also.grasps[index].pose.rigid());
        let off = behind(at, task.approach);
        Self::new(robot, task.hand, also.hand, [at, off], held, Leg::Away)
    }

    /// The other hand that holds `task`'s object (checked one, [`check_two_hands`]) where the
    /// object is let go of at `release`: at its grasp there, its own move away ending the task's
    /// retreat back along its z axis. Out of line, as `ik::hands_placed` says.
    #[inline(never)]
    fn placing(robot: &Robot, task: &Place, release: Pose) -> Self {
        let other = task.held.also[0];
        let at = release.mul_pose(other.grasp);
        let off = behind(at, task.retreat);
        Self::new(
            robot,
            task.held.hand,
            other.hand,
            [at, off],
            task.held.clone(),
            Leg::In,
        )
    }

    /// Hand `hand` holding with hand `first`, at `at` and moving to or from `off`.
    fn new(
        robot: &Robot,
        first: Hand,
        hand: Hand,
        [at, off]: [Pose; 2],
        held: Held,
        holding: Leg,
    ) -> Self {
        let (firsts, seconds) = (robot.hand_joints(first), robot.hand_joints(hand));
        let idle = robot
            .idle_joints(first)
            .into_iter()
            .filter(|j| !seconds.contains(j))
            .collect();
        Self {
            hand,
            at,
            off,
            hold_first: seconds,
            hold_second: firsts,
            idle,
            held,
            holding,
        }
    }

    /// Whether both hands hold the object on `leg`.
    fn holds_on(&self, leg: Leg) -> bool {
        matches!(
            (self.holding, leg),
            (Leg::In, Leg::In) | (Leg::Away, Leg::Away)
        )
    }
}

/// [`pick`] for checked tasks of which some are by two hands: each of those with its pairs'
/// locked joints and costs folded into its grasps ([`paired`]), named by its number in the call
/// (`numbers`). Out of line, as `ik::hands_placed` says.
#[inline(never)]
fn by_pairs(
    device: &Device,
    worlds: &Worlds,
    tasks: &[Pick],
    numbers: &[usize],
    o: &TaskOptions,
) -> Result<Vec<Outcome<Held>>> {
    let paired: Vec<Pick> = numbers
        .iter()
        .zip(tasks)
        .map(|(&i, t)| paired(i, t))
        .collect::<Result<_>>()?;
    by_grasps(device, worlds, &paired, o, picked)
}

/// Task `i` as [`by_grasps`] tries it: each grasp with the locked joints of its pair's two holds
/// and the sum of their costs, the second hand's holds as they are. A task by one hand as it is.
fn paired(i: usize, t: &Pick) -> Result<Pick> {
    let Some(also) = &t.also else {
        return Ok(t.clone());
    };
    let mut grasps = Vec::with_capacity(t.grasps.len());
    for (k, (first, second)) in t.grasps.iter().zip(&also.grasps).enumerate() {
        let mut locked = first.locked.clone();
        for (joint, &value) in &second.locked {
            if let Some(was) = locked.insert(joint.clone(), value)
                && was != value
            {
                return Err(input!(
                    "task {i}: pair {k} locks joint '{joint}' at {was} by the first hand's grasp \
                     and at {value} by the second's; a pair keeps each locked joint at one value"
                ));
            }
        }
        let cost = first.cost + second.cost;
        ensure_input!(
            cost.is_finite(),
            "task {i}: pair {k}'s grasps cost {} and {}, which add up past a finite cost",
            first.cost,
            second.cost
        );
        grasps.push(Hold {
            pose: first.pose,
            locked,
            cost,
        });
    }
    Ok(Pick {
        grasps,
        ..t.clone()
    })
}

/// That task `i`'s second hand (`also`) is another of `robot`'s hands than `hand`, and holds by
/// a grasp for each of the task's `grasps`, as [`check_tries`] checks a task's: each set of locked
/// joints' values checked once among those in `checked`. Out of line, as `ik::hands_placed` says.
#[inline(never)]
fn check_second<'a>(
    robot: &Robot,
    i: usize,
    task: &Pick,
    also: &'a HandGrasps,
    checked: &mut Vec<&'a HashMap<String, f32>>,
) -> Result<()> {
    let hand = task.hand;
    let grasps = task.grasps.len();
    robot.check_hand(also.hand, format_args!("task {i}: also.hand names "))?;
    ensure_input!(
        also.hand != hand,
        "task {i}: hand {} takes hold with hand {}, and must be another of the robot's {} hands",
        also.hand.0,
        hand.0,
        robot.hands()
    );
    ensure_input!(
        !held::occupied(robot, &task.holding, also.hand),
        "task {i}: hand {} takes hold too, and holds an object already, one of the task's \
         `holding`: take hold with another hand",
        also.hand.0
    );
    ensure_input!(
        also.grasps.len() == grasps,
        "task {i} has {grasps} grasps and {} of the second hand's; they go together entry by \
         entry, a pair each",
        also.grasps.len()
    );
    let what = "second hand's grasp";
    check_poses(i, what, also.grasps.iter().map(|h| &h.pose))?;
    check_costs(i, what, also.grasps.iter().map(|h| h.cost))?;
    for (s, hold) in also.grasps.iter().enumerate() {
        if !checked.contains(&&hold.locked) {
            held::check_locked(robot, &hold.locked, &format!("task {i}, {what} {s}"))?;
            checked.push(&hold.locked);
        }
    }
    Ok(())
}

/// That task `i`'s object, which other hands hold too, is held by one other, and that its start
/// has both at their grasps. Out of line, as `ik::hands_placed` says.
#[inline(never)]
fn check_two_hands(robot: &Robot, i: usize, t: &Place) -> Result<()> {
    ensure_input!(
        t.held.also.len() == 1,
        "task {i}: {} other hands hold the object with hand {}, and a place sets down what two \
         hold",
        t.held.also.len(),
        t.held.hand.0
    );
    if let Some(off) = t.held.off_its_grasps(robot, &t.start) {
        return Err(input!("task {i}: at the start, {off}"));
    }
    Ok(())
}

/// A task needs a motion for each leg. A clear path that rounds to its start is complete for
/// `follow` but has no controls to execute.
fn task_motion(
    followed: Followed,
    min_fraction: f32,
) -> std::result::Result<Vec<f32>, ToolPathStop> {
    let blocked = matches!(followed.stopped, Some(ToolPathStop::Collision { .. }));
    if !followed.path.is_empty()
        && (followed.fraction == 1.0 || blocked && followed.fraction >= min_fraction)
    {
        Ok(followed.path)
    } else {
        Err(followed.stopped.unwrap_or(ToolPathStop::Stationary))
    }
}

/// [`straight`] for candidates of which some move with a second hand ([`Partner`]). On the leg
/// both hands hold the object on, the first hand moves with the second kept at its grasp
/// ([`ToolPath::holding`], on `device`, which holds it). On the other, each hand moves on its
/// own, the other's joints held, one after the other: in to the grasp or release, the first hand
/// and then the second, followed backward from there, the second first; away from it, the first
/// and then the second. The two make one path with a rest between, where they meet.
/// Out of line, as `ik::hands_placed` says.
#[inline(never)]
fn by_two_hands(
    device: &Device,
    worlds: &Worlds,
    live: &mut [&mut Candidate],
    worlds_of: &dyn Fn(usize, &Candidate) -> WorldId,
    leg: Leg,
    o: &TaskOptions,
) -> Result<()> {
    let n = device.robot().dof();
    // Each candidate with its world: by one hand, holding with two, or two hands in turn.
    let (mut alone, mut holding, mut in_turn) = (vec![], vec![], vec![]);
    for (k, c) in live.iter_mut().enumerate() {
        let world = worlds_of(k, c);
        match &c.partner {
            None => alone.push((world, &mut **c)),
            Some(partner) if partner.holds_on(leg) => holding.push((world, &mut **c)),
            Some(_) => in_turn.push((world, &mut **c)),
        }
    }
    let goal = |c: &Candidate| match leg {
        Leg::In => c.poses[0],
        Leg::Away => c.poses[2],
    };
    let reversed = |path: &[f32]| -> Vec<f32> { path.chunks(n).rev().flatten().copied().collect() };
    if !alone.is_empty() {
        let (in_worlds, mut alone): (Vec<WorldId>, Vec<&mut Candidate>) = alone.into_iter().unzip();
        let in_its = |k: usize, _: &Candidate| in_worlds[k];
        straight(device, worlds, &mut alone, &in_its, leg, o)?;
    }
    if !holding.is_empty() {
        let paths: Vec<ToolPath> = holding
            .iter()
            .map(|(world, c)| ToolPath {
                holding: c
                    .partner
                    .iter()
                    .map(|partner| partner.held.clone())
                    .collect(),
                world: *world,
                ..ToolPath::new(c.grasped.clone(), c.hand, vec![goal(c)])
            })
            .collect();
        let result = tool_path::followed(device, worlds, &paths, &ToolPathOptions::default())?;
        for ((_, c), followed) in holding.into_iter().zip(result) {
            match task_motion(followed, o.min_fraction) {
                Ok(path) => {
                    match leg {
                        Leg::In => c.approach = reversed(&path),
                        Leg::Away => c.depart = path,
                    }
                    c.passed += 1;
                }
                Err(why) => c.stop = Some(why),
            }
        }
    }
    if in_turn.is_empty() {
        return Ok(());
    }
    // Each hand's move in the order they run from the grasp or release: its hand, where it goes
    // and the joints it holds.
    let moves = |c: &Candidate, round: usize| {
        let partner = c.partner.as_ref().expect("two hands in turn have a second");
        match (leg, round) {
            (Leg::In, 0) | (Leg::Away, 1) => {
                (partner.hand, partner.off, partner.hold_second.clone())
            }
            _ => (c.hand, goal(c), partner.hold_first.clone()),
        }
    };
    let mut earlier: Vec<Vec<f32>> = vec![vec![]; in_turn.len()];
    let mut going: Vec<usize> = (0..in_turn.len()).collect();
    for round in 0..2 {
        let paths: Vec<ToolPath> = going
            .iter()
            .map(|&k| {
                let (world, c) = &in_turn[k];
                let (hand, to, hold) = moves(c, round);
                let start = match round {
                    0 => c.grasped.clone(),
                    _ => earlier[k][earlier[k].len() - n..].to_vec(),
                };
                ToolPath {
                    hold,
                    world: *world,
                    ..ToolPath::new(start, hand, vec![to])
                }
            })
            .collect();
        let result = tool_path::follow(device, worlds, &paths, &ToolPathOptions::default())?;
        let mut next = vec![];
        for (&k, followed) in going.iter().zip(result) {
            let c = &mut *in_turn[k].1;
            let path = match task_motion(followed, o.min_fraction) {
                Ok(path) => path,
                Err(why) => {
                    c.stop = Some(why);
                    continue;
                }
            };
            if round == 0 {
                earlier[k] = path;
                next.push(k);
                continue;
            }
            // They meet where the first ends and the second starts, three control points each.
            let first = &earlier[k];
            match leg {
                Leg::In => {
                    let mut path = reversed(&path);
                    path.extend_from_slice(&reversed(first)[3 * n..]);
                    c.approach = path;
                }
                Leg::Away => {
                    let mut joined = first.clone();
                    joined.extend_from_slice(&path[3 * n..]);
                    c.depart = joined;
                }
            }
            c.passed += 1;
        }
        going = next;
    }
    Ok(())
}
