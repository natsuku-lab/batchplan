//! Moving a hand along a set path: straight lines between poses and the shortest rotation between
//! their rotations, followed from a start configuration by inverse kinematics a few millimeters at
//! a time, as MoveIt's Cartesian paths are. Each path is a search (`edges`): it steps along on one
//! of the device's threads, fits a spline through its steps, and asks for the spline to be checked
//! for collision, cutting it back to where it collides. Where the hand holds an object with other
//! hands ([`Held::also`]), each step takes them along, kept at their grasps (`Partners`).

use glam::{Mat3, Quat, Vec3};

use crate::cpu::Reach;
use crate::device::{Contact, Device, Worlds};
use crate::edges::{self, Deferred, EdgeQuery, Search};
use crate::error::{Result, ensure_input};
use crate::held::{self, Held};
use crate::ik::IkOptions;
use crate::lanes::LANES;
use crate::robot::Robot;
use crate::spline;
use crate::types::Pose;

/// A path for one hand to follow from a start configuration.
#[derive(Clone, Debug)]
pub struct ToolPath {
    /// Index of its world in the uploaded batch.
    pub world: u32,
    /// Where the robot starts; the path starts at the hand's pose there.
    pub start: Vec<f32>,
    /// The hand that follows the path. Only the joints that move it move, and those that keep
    /// other hands on what it holds with them (`holding`).
    pub hand: usize,
    /// Poses the hand passes through after its start, in the robot's frame.
    pub waypoints: Vec<Pose>,
    /// Joints that stay where `start` has them along the whole path, as an arm that holds an
    /// object another hand reaches for (`Robot::hand_joints` lists an arm's) where the two share
    /// joints. The hand follows the path with the joints left; where they cannot keep it on the
    /// path, its motion stops there.
    pub hold: Vec<usize>,
    /// An object a hand holds, as a pick leaves it: checked as part of the robot, as attaching it
    /// ([`Held::attachment`]) would check it. `None` holds nothing. Where `hand` holds it with
    /// other hands ([`Held::also`]), they move with it, the object rigid between them: `start`
    /// must have each at its grasp, to what a pin allows, and each keeps the place in `hand`'s
    /// frame it has there, at every step and along the motion within the path's precisions, on
    /// the joints of its own chain that `hand` does not move. The motion stops where one cannot
    /// keep up. A hand that does not hold it follows no path on joints that move one that does,
    /// unless the path holds them.
    pub holding: Option<Held>,
}

/// How [`follow`] tracks a path.
#[derive(Clone, Debug)]
pub struct ToolPathOptions {
    /// Largest start-position violation to clamp to a joint's limit, in radians (meters for
    /// prismatic joints): 0, strict. Must be finite and nonnegative. Larger violations are input
    /// errors; continuous joints are unchanged. The hand's path and collision checks start from
    /// the corrected configuration, which the result's problem retains. It forgives joint limits,
    /// not contacts: a start against what a hand holds stops as [`ToolPathStop::Collision`],
    /// which says what to do.
    pub start_limit_tolerance: f32,
    /// Largest step of the hand between configurations (meters): 5 mm, at least 10 µm.
    pub step: f32,
    /// Largest turn of the hand between configurations (radians): 0.05, at least 1e-5.
    pub rotation_step: f32,
    /// How far the hand may stray from the path (meters): 1 mm.
    pub precision: f32,
    /// How far its rotation may stray from the path's (radians): 0.01.
    pub rotation_precision: f32,
    /// Joint-space spacing of collision checks, as [`RrtOptions::resolution`](crate::RrtOptions).
    pub resolution: f32,
    /// Damped-least-squares iterations per step at most: 30. Each configuration is held to a
    /// tenth of the precisions.
    pub iterations: u32,
}

impl Default for ToolPathOptions {
    fn default() -> Self {
        Self {
            start_limit_tolerance: 0.0,
            step: 0.005,
            rotation_step: 0.05,
            precision: 0.001,
            rotation_precision: 0.01,
            resolution: 1.0 / 32.0,
            iterations: 30,
        }
    }
}

/// The finest `step` and `rotation_step` [`follow`] takes (meters and radians): 10 µm, a tenth of
/// an arm's repeatability. A step near zero would split a path into unbounded poses.
const MIN_STEP: f32 = 1e-5;

/// What [`follow`] did with each path.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct ToolPathResult {
    /// The paths, in order.
    pub problems: Vec<ToolPath>,
    /// Per path: how much of it the motion covers, from 0 to 1, in steps: each stretch between
    /// poses counts its length over `step` or its turn over `rotation_step`, whichever is more. A
    /// path that does not move the hand is covered, unless its start collides.
    pub fraction: Vec<f32>,
    /// Per path: why the motion stops short, where it does.
    pub stopped: Vec<Option<ToolPathStop>>,
    /// Per path: the motion from the start to the last pose it reaches, as B-spline control
    /// points (`[points, dof]`, three equal at each end) for
    /// [`Trajectory::try_new`](crate::Trajectory::try_new). It stops only where it must to keep
    /// the precision, as at a sharp turn. Empty where it reaches nothing past the start.
    pub paths: Vec<Vec<f32>>,
    /// Per path stopped by a collision: what the hand's next step, or the start, collides with
    /// ([`Device::contacts`](crate::Device::contacts)), nearest first. Empty for the rest.
    pub contacts: Vec<Vec<Contact>>,
}

impl ToolPathResult {
    /// The results for groups of `paths` (`parts`, each with its paths' indices), as one.
    fn gather(paths: &[ToolPath], parts: Vec<(Vec<usize>, Self)>) -> Self {
        let mut parts = parts;
        if parts.len() == 1 && parts[0].0.len() == paths.len() {
            let (_, whole) = parts.remove(0);
            return whole;
        }
        let mut out = Self {
            problems: paths.to_vec(),
            fraction: vec![0.0; paths.len()],
            stopped: vec![None; paths.len()],
            paths: vec![vec![]; paths.len()],
            contacts: vec![vec![]; paths.len()],
        };
        for (mine, mut part) in parts {
            for (k, &i) in mine.iter().enumerate() {
                out.fraction[i] = part.fraction[k];
                out.stopped[i] = part.stopped[k];
                out.paths[i] = std::mem::take(&mut part.paths[k]);
                out.contacts[i] = std::mem::take(&mut part.contacts[k]);
            }
        }
        out
    }
}

/// Why a tool path's motion stops short.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum ToolPathStop {
    /// No configuration near the last one reaches this pose: it lies beyond the arm's reach or at
    /// joint limits the other joints cannot make up for, at a singularity the arm cannot step
    /// through, or where the joints a path holds ([`ToolPath::hold`]) leave too few to keep the
    /// hand on it; or another hand that holds the object with it ([`ToolPath::holding`]) cannot
    /// reach its place there.
    Unreachable {
        /// The pose it stops before.
        at: Pose,
    },
    /// The hand's next step collides, or the start does: then the motion covers none of the path,
    /// as a plan from it fails with [`PlanFailure::StartCollides`](crate::PlanFailure). At the
    /// start, a link against what a hand holds (`"held by hand 1"` among
    /// [`ToolPathResult::contacts`]) may be of a hand that has let go of it and backs off, or one
    /// that works on it: name that hand's links ([`Robot::hand_links`]) in the hold's
    /// [`Held::touch_links`], and they may touch it.
    Collision {
        /// The pose it stops before.
        at: Pose,
    },
    /// Configurations reach the poses on either side of this one, but the joints would jump
    /// between them, as a wrist spins half a turn at a singularity: no motion between them keeps
    /// the hand within the precision of the path, or another hand that holds the object with it
    /// within that of its place.
    Jump {
        /// The pose it stops before.
        at: Pose,
    },
}

/// Follows each path from its start as far as it goes ([`ToolPathResult`]), its steps checked for
/// collision in its world. Paths run in parallel on the device's threads. Paths that hold an object
/// ([`ToolPath::holding`]) run as a batch for each object and grasp, in parallel, on the device's
/// hardware; `device` must not hold one in that hand already.
pub fn follow(
    device: &Device,
    worlds: &Worlds,
    paths: &[ToolPath],
    o: &ToolPathOptions,
) -> Result<ToolPathResult> {
    let robot = device.robot();
    let corrected = robot.correct_starts(
        paths,
        o.start_limit_tolerance,
        "path",
        |p| &p.start,
        |p| &mut p.start,
    )?;
    let paths = corrected.as_ref();
    check(robot, worlds, paths, o)?;
    let holds: Vec<Option<&Held>> = paths.iter().map(|p| p.holding.as_ref()).collect();
    let parts = held::by_hold(device, &holds, |on, items| {
        followed(on, worlds, &held::subset(paths, items), o)
    })?;
    Ok(ToolPathResult::gather(paths, parts))
}

impl ToolPathOptions {
    /// An `Error::Input` naming the first option [`follow`] cannot run with, as the call itself
    /// returns it: for a host to refuse options when they are set.
    pub fn check(&self) -> Result<()> {
        Robot::check_start_limit_tolerance(self.start_limit_tolerance)?;
        let steps = MIN_STEP..f32::INFINITY;
        ensure_input!(
            steps.contains(&self.step) && steps.contains(&self.rotation_step),
            "steps must be finite and at least {MIN_STEP}, got {} m and {} rad",
            self.step,
            self.rotation_step
        );
        ensure_input!(
            self.precision > 0.0 && self.rotation_precision > 0.0,
            "precisions must be positive, got {} m and {} rad",
            self.precision,
            self.rotation_precision
        );
        edges::check_resolution("the resolution", self.resolution)?;
        ensure_input!(self.iterations > 0, "the IK needs at least one iteration");
        Ok(())
    }
}

/// Whether `paths` and `o` can be followed by `robot` in `worlds`.
fn check(robot: &Robot, worlds: &Worlds, paths: &[ToolPath], o: &ToolPathOptions) -> Result<()> {
    let n = robot.dof();
    o.check()?;
    for (i, p) in paths.iter().enumerate() {
        ensure_input!(
            p.start.len() == n,
            "path {i}: a start of {} joints, not {n}",
            p.start.len()
        );
        ensure_input!(
            robot.within(&p.start),
            "path {i}: the start {:?} leaves the joint limits",
            p.start
        );
        ensure_input!(
            p.hand < robot.hands(),
            "path {i}: hand {} of {}",
            p.hand,
            robot.hands()
        );
        ensure_input!(
            (p.world as usize) < worlds.len(),
            "path {i}: world {} of {}",
            p.world,
            worlds.len()
        );
        ensure_input!(!p.waypoints.is_empty(), "path {i} has no waypoints");
        if let Some(&j) = p.hold.iter().find(|&&j| j >= n) {
            return Err(crate::error::input!(
                "path {i}: holds joint {j} of a robot with {n}"
            ));
        }
        let finite = |w: &Pose| w.position.is_finite() && w.rotation.is_finite();
        ensure_input!(
            p.waypoints.iter().all(finite) && p.start.iter().all(|v| v.is_finite()),
            "path {i} is not finite"
        );
        if let Some(held) = &p.holding {
            held.check(robot, worlds, &format!("path {i}"))?;
            held.check_moved_by(robot, p.hand, &p.hold, &format!("path {i}"))?;
            if let Some(off) = held.off_its_grasps(robot, &p.start) {
                return Err(crate::error::input!("path {i}: at the start, {off}"));
            }
        }
    }
    Ok(())
}

/// [`follow`] for `paths`, checked, holding what `device` holds. A path whose hand holds its
/// object with other hands has a search of another kind ([`Others`]): a call of one kind is one
/// batch, and one of both a batch of each.
pub(crate) fn followed(
    device: &Device,
    worlds: &Worlds,
    paths: &[ToolPath],
    o: &ToolPathOptions,
) -> Result<ToolPathResult> {
    let robot = device.robot();
    let together = |path: &ToolPath| {
        let held = path.holding.as_ref();
        held.is_some_and(|held| held.partners(path.hand).next().is_some())
    };
    let with_others = |path| Partners::of(robot, path);
    if !paths.iter().any(together) {
        return searched(device, worlds, paths, o, |_| ());
    }
    if paths.iter().all(together) {
        return searched(device, worlds, paths, o, with_others);
    }
    let (holding, alone): (Vec<usize>, Vec<usize>) =
        (0..paths.len()).partition(|&i| together(&paths[i]));
    let lone = searched(device, worlds, &held::subset(paths, &alone), o, |_| ())?;
    let held = searched(
        device,
        worlds,
        &held::subset(paths, &holding),
        o,
        with_others,
    )?;
    let parts = vec![(alone, lone), (holding, held)];
    Ok(ToolPathResult::gather(paths, parts))
}

/// [`followed`] for paths of one kind, `others` giving each its search's.
fn searched<'a, O: Others>(
    device: &'a Device,
    worlds: &Worlds,
    paths: &'a [ToolPath],
    o: &'a ToolPathOptions,
    others: impl Fn(&'a ToolPath) -> O + Copy + Send,
) -> Result<ToolPathResult> {
    let robot = device.robot();
    let n = robot.dof();
    let mut searches: Vec<_> = paths
        .iter()
        .map(|path| Deferred::new(None, move || Follow::new(robot, path, o, others(path))))
        .collect();
    let mut running: Vec<&mut dyn Search> =
        searches.iter_mut().map(|s| s as &mut dyn Search).collect();
    device.search(worlds, &mut running, None)?;
    let mut result = ToolPathResult {
        problems: paths.to_vec(),
        fraction: Vec::with_capacity(paths.len()),
        stopped: Vec::with_capacity(paths.len()),
        paths: Vec::with_capacity(paths.len()),
        contacts: vec![vec![]; paths.len()],
    };
    // Each collided path's group of samples, checked whole: its first contacts are the collision's.
    let (mut collided, mut item_world, mut q) = (vec![], vec![], vec![]);
    for (i, search) in searches.into_iter().enumerate() {
        let done = search.into_inner();
        if matches!(done.stop, Some(ToolPathStop::Collision { .. })) {
            let samples = done.collided.len() / n;
            collided.push((i, item_world.len()..item_world.len() + samples));
            item_world.extend(std::iter::repeat_n(paths[i].world, samples));
            q.extend_from_slice(&done.collided);
        }
        result.fraction.push(done.covered);
        result.stopped.push(done.stop);
        result.paths.push(done.control);
    }
    let mut contacts = device.contacts(worlds, &item_world, &q, 0.0)?;
    for (i, group) in collided {
        if let Some(first) = contacts[group].iter_mut().find(|c| !c.is_empty()) {
            result.contacts[i] = std::mem::take(first);
        }
    }
    Ok(result)
}

/// Halvings of a step, at most, before the joints' motion between configurations is called a jump:
/// the hand then strays from the path over less than a 256th of a step.
const MAX_SPLITS: u32 = 8;

/// Spline samples per span checked against the path's precision, ends excluded.
const PRECISION_SAMPLES: usize = 4;

/// The share of a step's motion, in precisions, below which its turn does not place a sample
/// along it, which saves an arccosine per sample of a step that only moves.
const TURN_SHARE: f32 = 1e-3;

/// The share of the precisions each configuration is held to by its IK.
const TOLERANCE: f32 = 0.1;

/// How far past a joint limit a control point may lie, for rounding: well inside the slack
/// `Trajectory::check` allows.
const LIMIT_SLACK: f32 = 1e-6;

/// Spline samples per span for its collision check, at least.
const CHECK_SAMPLES: usize = 4;

/// A pose along the path and how far along it lies, from 0 to 1.
#[derive(Clone, Copy, Debug)]
struct Point {
    position: Vec3,
    rotation: Quat,
    along: f32,
}

impl Point {
    fn at(pose: Pose, along: f32) -> Point {
        Point {
            position: pose.position,
            rotation: pose.rotation,
            along,
        }
    }

    fn between(a: &Point, b: &Point, t: f32) -> Point {
        Point {
            position: a.position.lerp(b.position, t),
            rotation: a.rotation.slerp(b.rotation, t),
            along: a.along + (b.along - a.along) * t,
        }
    }

    fn target(&self) -> (Vec3, Mat3) {
        (self.position, Mat3::from_quat(self.rotation))
    }

    fn pose(&self) -> Pose {
        Pose::new(self.position, self.rotation)
    }

    /// How far `pose` strays from the path between `self` and `to`, from the point of it `pose`
    /// is nearest and from the path's rotation there (meters, radians). Nearest weighs position
    /// and rotation each by its precision, so a step that mostly turns is placed by its turn.
    /// Pinned into each kind of search (`Others`), as [`points`] is: shared by two, x86 builds
    /// left them out of line of the search of one hand, which had them inline as their one caller.
    #[inline(always)]
    fn deviation(&self, to: &Point, pose: &Pose, o: &ToolPathOptions) -> [f32; 2] {
        let span = to.position - self.position;
        let turn = self.rotation.angle_between(to.rotation);
        // How far along the step `pose` lies by its position and by its turn, each weighed by
        // how many precisions the step moves it; a turn that weighs next to nothing is not read.
        let (moved, turned) = (
            span.length_squared() / (o.precision * o.precision),
            (turn / o.rotation_precision).powi(2),
        );
        let share = if moved + turned > 0.0 {
            turned / (moved + turned)
        } else {
            0.0
        };
        let along_span = if span.length_squared() > 1e-12 {
            (pose.position - self.position).dot(span) / span.length_squared()
        } else {
            0.0
        };
        let along_turn = if share > TURN_SHARE && turn > 1e-6 {
            self.rotation.angle_between(pose.rotation) / turn
        } else {
            along_span
        };
        let t = along_span + share * (along_turn - along_span);
        let on = Point::between(self, to, t.clamp(0.0, 1.0));
        [
            on.position.distance(pose.position),
            on.rotation.angle_between(pose.rotation),
        ]
    }
}

/// What a path's search does next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    /// Step along the path.
    Steps,
    /// Fit the spline through the steps and ask for it to be checked.
    Spline,
    /// Wait for the spline's answer.
    Checking,
    /// Wait for the answer for the start alone, which a motion that reaches no pose past it has no
    /// spline to check with.
    Start,
    Done,
}

/// One path's search, with what it does for the other hands that hold its hand's object (`O`).
struct Follow<'a, O> {
    robot: &'a Robot,
    o: &'a ToolPathOptions,
    world: u32,
    hand: usize,
    n: usize,
    /// The path's poses a step apart, the start's first.
    points: Vec<Point>,
    reach: Reach,
    /// Each step's IK, holding configurations to a tenth of the precisions.
    ik: IkOptions,
    /// With joints held ([`ToolPath::hold`]), the joints that may move: every other one.
    free: Option<Vec<bool>>,
    /// Each joint's range ([`Robot::bounds`]), which the spline's control points keep.
    bounds: Vec<(f32, f32)>,
    /// Configurations along the path (`[k, dof]`), the start's first, the point each reaches, and
    /// whether the spline stops there.
    q: Vec<f32>,
    reached: Vec<Point>,
    pinned: Vec<bool>,
    /// The spline's control points, and for each of its spans the configuration it starts from:
    /// it runs from there to the next.
    control: Vec<f32>,
    spans: Vec<usize>,
    /// Where each span's samples start in the last spline check, then the end's.
    starts: Vec<usize>,
    stop: Option<ToolPathStop>,
    /// Where the last collision that cut the motion back was found: the group of the spline's
    /// check samples (`[k, dof]`, at most `LANES`) that holds the first that collides, as the
    /// check answers in groups. Empty until one is.
    collided: Vec<f32>,
    stage: Stage,
    /// How much of the path the motion covers, once the search is done (`fraction`).
    covered: f32,
    /// Working memory, reused by every query: a configuration being stepped to and one between
    /// two, whether each control point lies past a joint limit, the poses still to reach before
    /// the next point, the pinned configurations, and the fit's solves.
    next: Vec<f32>,
    between: Vec<f32>,
    outside: Vec<bool>,
    pending: Vec<(Point, u32)>,
    pins: Vec<usize>,
    rhs: Vec<f32>,
    scratch: Vec<f32>,
    solved: Vec<f32>,
    others: O,
    /// Whether a pose was reached by the retry within the joints' ranges ([`Follow::walk`]).
    retried: bool,
}

impl<'a, O: Others> Follow<'a, O> {
    fn new(robot: &'a Robot, path: &ToolPath, o: &'a ToolPathOptions, others: O) -> Self {
        let points = points(robot.ee_pose(&path.start, path.hand), &path.waypoints, o);
        Self {
            robot,
            o,
            world: path.world,
            hand: path.hand,
            n: robot.dof(),
            points,
            reach: Reach::new(robot),
            ik: IkOptions {
                iterations: o.iterations,
                position_tolerance: o.precision * TOLERANCE,
                rotation_tolerance: o.rotation_precision * TOLERANCE,
                ..IkOptions::default()
            },
            free: (!path.hold.is_empty())
                .then(|| (0..robot.dof()).map(|j| !path.hold.contains(&j)).collect()),
            bounds: (0..robot.dof()).map(|j| robot.bounds(j)).collect(),
            q: path.start.clone(),
            reached: vec![],
            pinned: vec![],
            control: vec![],
            spans: vec![],
            starts: vec![],
            stop: None,
            collided: Vec::with_capacity(LANES * robot.dof()),
            stage: Stage::Steps,
            covered: 0.0,
            next: path.start.clone(),
            between: vec![0.0; robot.dof()],
            outside: vec![],
            pending: vec![],
            pins: vec![],
            rhs: vec![],
            scratch: vec![],
            solved: vec![],
            others,
            retried: false,
        }
    }

    /// Ends the search. It keeps what `follow` reads and frees the rest of its memory here, on the
    /// thread that allocated it: freed later by the caller, a batch's buffers all return to one
    /// thread, and glibc frees memory from another thread's arena slowly.
    fn finish(&mut self) {
        self.covered = self.fraction();
        self.stage = Stage::Done;
        (self.points, self.reached, self.pending) = Default::default();
        (
            self.q,
            self.next,
            self.between,
            self.rhs,
            self.scratch,
            self.solved,
        ) = Default::default();
        (
            self.pinned,
            self.outside,
            self.pins,
            self.spans,
            self.starts,
        ) = Default::default();
        self.bounds = vec![];
        self.free = None;
    }

    fn fraction(&self) -> f32 {
        if self.points.len() < 2 && self.stop.is_none() {
            return 1.0;
        }
        self.reached.last().map_or(0.0, |p| p.along)
    }

    /// Steps from the start along every point, halving a step where the joints' motion would take
    /// the hand off the path, until the path ends or a pose cannot be reached.
    fn walk(&mut self) {
        let n = self.n;
        self.reached.push(self.points[0]);
        self.pinned.push(true);
        for p in 1..self.points.len() {
            // Poses still to reach before this point is, the next one last, with how often their
            // step was halved.
            self.pending.clear();
            self.pending.push((self.points[p], 0));
            while let Some(&(to, splits)) = self.pending.last() {
                let k = self.reached.len() - 1;
                // Clamped steps first; where they fail with a step clamped, the pose again from
                // the same configuration, solved within the ranges. A path that has taken that
                // retry solves within them from then on: it has left the clamped steps' motion.
                let reached = if self.retried {
                    self.reaches(k, &to, /* within */ true)
                } else {
                    let clamped = self.reaches(k, &to, /* within */ false);
                    let retried = !clamped
                        && self.reach.clamped()
                        && self.reaches(k, &to, /* within */ true);
                    self.retried = retried;
                    clamped || retried
                };
                if !reached {
                    self.stop = Some(ToolPathStop::Unreachable { at: to.pose() });
                    return;
                }
                let from = self.reached[k];
                let at = &self.q[k * n..(k + 1) * n];
                for ((b, a), z) in self.between.iter_mut().zip(at).zip(&self.next) {
                    *b = 0.5 * (a + z);
                }
                let halfway = Point::between(&from, &to, 0.5);
                let [position, rotation] =
                    self.reach
                        .error(self.robot, self.hand, &halfway.target(), &self.between);
                let on_path = position <= self.o.precision
                    && rotation <= self.o.rotation_precision
                    && self.others.kept(
                        self.robot,
                        &mut self.reach,
                        self.hand,
                        &self.between,
                        self.o,
                    );
                if on_path {
                    self.pending.pop();
                    self.q.extend_from_slice(&self.next);
                    self.reached.push(to);
                    self.pinned.push(false);
                } else if splits == MAX_SPLITS {
                    self.stop = Some(ToolPathStop::Jump { at: to.pose() });
                    return;
                } else {
                    let top = self.pending.len() - 1;
                    self.pending[top].1 = splits + 1;
                    self.pending.push((halfway, splits + 1));
                }
            }
        }
    }

    /// Steps configuration `k` on to `to` (into `next`), with the other hands that hold the object,
    /// their steps clamped to the joints' ranges or, `within`, solved within them
    /// ([`Reach::reach`]). Whether every hand got there.
    fn reaches(&mut self, k: usize, to: &Point, within: bool) -> bool {
        let n = self.n;
        self.next.copy_from_slice(&self.q[k * n..(k + 1) * n]);
        self.reach.clamped();
        self.reach.reach(
            self.robot,
            self.hand,
            &to.target(),
            &mut self.next,
            &self.ik,
            self.free.as_deref(),
            within,
        ) && self.others.reach(
            self.robot,
            &mut self.reach,
            self.hand,
            &mut self.next,
            &self.ik,
            within,
        )
    }

    /// Keeps the first `k` configurations, the next of which was found to collide.
    fn truncate(&mut self, k: usize) {
        self.stop = Some(ToolPathStop::Collision {
            at: self.reached[k].pose(),
        });
        self.q.truncate(k * self.n);
        self.reached.truncate(k);
        self.pinned.truncate(k);
        if let Some(last) = self.pinned.last_mut() {
            *last = true;
        }
    }

    /// The spline through every configuration (`control`), resting at the pinned ones, held to the
    /// path's precision and the joint limits: a span that strays or leaves them pins the nearer
    /// free configuration it runs between, and the fit is redone.
    fn fit(&mut self) {
        let n = self.n;
        if self.reached.len() == 2 {
            // One step: its middle as a configuration of its own, for a spline of seven points.
            for ((b, x), y) in self
                .between
                .iter_mut()
                .zip(&self.q[..n])
                .zip(&self.q[n..2 * n])
            {
                *b = 0.5 * (x + y);
            }
            let point = Point::between(&self.reached[0], &self.reached[1], 0.5);
            self.q.splice(n..n, self.between.iter().copied());
            self.reached.insert(1, point);
            self.pinned.insert(1, false);
        }
        loop {
            self.interpolate();
            match self.stray() {
                Some(k) => self.pinned[k] = true,
                None => return,
            }
        }
    }

    /// Control points through every configuration: between consecutive pinned ones `a` and `b`,
    /// `[a, a, a, P.., b, b, b]` with `P` solving `P[i-1] + 4 P[i] + P[i+1] = 6 q[i]` over the
    /// configurations between them (`P[-1] = a`, `P[r] = b`), so the spline passes through each.
    fn interpolate(&mut self) {
        let n = self.n;
        self.control.clear();
        self.spans.clear();
        for _ in 0..3 {
            self.control.extend_from_slice(&self.q[..n]);
        }
        self.pins.clear();
        let pinned = (0..self.reached.len()).filter(|&k| self.pinned[k]);
        self.pins.extend(pinned);
        for pair in self.pins.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            let r = b - a - 1;
            self.solved.clear();
            self.solved.resize(r * n, 0.0);
            for j in 0..n {
                self.rhs.clear();
                let between = (a + 1..b).map(|k| 6.0 * self.q[k * n + j]);
                self.rhs.extend(between);
                if r > 0 {
                    self.rhs[0] -= self.q[a * n + j];
                    self.rhs[r - 1] -= self.q[b * n + j];
                }
                solve_one_four_one(&mut self.rhs, &mut self.scratch);
                for (i, x) in self.rhs.iter().enumerate() {
                    self.solved[i * n + j] = *x;
                }
            }
            // A held joint is the same in every configuration; the solve would round it.
            if let Some(free) = &self.free {
                let held = (0..n).filter(|&j| !free[j]);
                for j in held {
                    for i in 0..r {
                        self.solved[i * n + j] = self.q[j];
                    }
                }
            }
            self.control.extend_from_slice(&self.solved);
            for _ in 0..3 {
                self.control.extend_from_slice(&self.q[b * n..(b + 1) * n]);
            }
            // The stretch's `r + 3` spans: two on the way to the first configuration after `a`,
            // one from each configuration after that to the next, two on the way into `b`.
            if r == 0 {
                self.spans.extend([a; 3]);
            } else {
                self.spans.extend([a, a]);
                self.spans.extend(a + 1..b - 1);
                self.spans.extend([b - 1, b - 1]);
            }
        }
    }

    /// The configuration to pin, if some span of the spline strays from the path or has a control
    /// point past a joint limit: the nearer of the two configurations it runs between that is not
    /// pinned yet. A span's curve stays within its control points, so one whose points keep the
    /// limits keeps them along its whole length.
    fn stray(&mut self) -> Option<usize> {
        let n = self.n;
        // Each control point checked once, then each span by its four.
        self.outside.clear();
        let past = |c: &[f32]| {
            c.iter()
                .zip(&self.bounds)
                .any(|(&v, &(lo, hi))| v < lo - LIMIT_SLACK || v > hi + LIMIT_SLACK)
        };
        self.outside.extend(self.control.chunks(n).map(past));
        for (span, &k) in self.spans.iter().enumerate() {
            let outside = self.outside[span..span + 4].contains(&true);
            if outside && let Some(pin) = [k + 1, k].into_iter().find(|&e| !self.pinned[e]) {
                return Some(pin);
            }
            for s in 1..PRECISION_SAMPLES {
                let u = s as f32 / PRECISION_SAMPLES as f32;
                spline::blend(&self.control, n, span, spline::basis(u), &mut self.between);
                let pose = self.reach.pose(self.robot, self.hand, &self.between);
                let [position, rotation] =
                    self.reached[k].deviation(&self.reached[k + 1], &pose, self.o);
                if position <= self.o.precision
                    && rotation <= self.o.rotation_precision
                    && self.others.kept(
                        self.robot,
                        &mut self.reach,
                        self.hand,
                        &self.between,
                        self.o,
                    )
                {
                    continue;
                }
                let ends = if u <= 0.5 { [k, k + 1] } else { [k + 1, k] };
                if let Some(pin) = ends.into_iter().find(|&e| !self.pinned[e]) {
                    return Some(pin);
                }
            }
        }
        None
    }
}

/// Solves `x[i-1] + 4 x[i] + x[i+1] = d[i]` (`x[-1] = x[r] = 0`) for `x` in place of `d`, by
/// Thomas's algorithm; `scratch` is working memory. The system is diagonally dominant, so this is
/// stable.
fn solve_one_four_one(d: &mut [f32], scratch: &mut Vec<f32>) {
    let r = d.len();
    scratch.clear();
    scratch.resize(r, 0.0);
    // Forward: each row's multiplier on the next unknown, and its right-hand side, after
    // elimination.
    let mut c = 0.0;
    for i in 0..r {
        let m = 4.0 - c;
        c = 1.0 / m;
        scratch[i] = c;
        d[i] = (d[i] - if i > 0 { d[i - 1] } else { 0.0 }) / m;
    }
    for i in (0..r.saturating_sub(1)).rev() {
        d[i] -= scratch[i] * d[i + 1];
    }
}

/// The path's poses a step apart, from `start` through each waypoint. A path that does not move the
/// hand is its start alone.
#[inline(always)]
fn points(start: Pose, waypoints: &[Pose], o: &ToolPathOptions) -> Vec<Point> {
    let poses: Vec<Pose> = std::iter::once(start)
        .chain(waypoints.iter().copied())
        .collect();
    let steps = |a: &Pose, b: &Pose| {
        let turn = a.rotation.angle_between(b.rotation) / o.rotation_step;
        (a.position.distance(b.position) / o.step).max(turn)
    };
    let total: f32 = poses.windows(2).map(|w| steps(&w[0], &w[1])).sum();
    let mut points = vec![Point::at(start, 0.0)];
    if total == 0.0 {
        return points;
    }
    let mut along = 0.0;
    for pair in poses.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        let length = steps(&a, &b);
        if length == 0.0 {
            continue;
        }
        let from = Point::at(a, along / total);
        along += length;
        let to = Point::at(b, along / total);
        let count = length.ceil() as usize;
        points.extend((1..=count).map(|i| Point::between(&from, &to, i as f32 / count as f32)));
    }
    points
}

impl<O: Others> Search for Follow<'_, O> {
    fn request(&mut self, buffer: &mut Vec<f32>) -> Option<EdgeQuery> {
        if self.stage == Stage::Steps {
            if self.points.len() > 1 {
                self.walk();
            }
            // The motion rests wherever it ends, short of the path's end too.
            if let Some(last) = self.pinned.last_mut() {
                *last = true;
            }
            self.stage = Stage::Spline;
        }
        if self.stage != Stage::Spline {
            return None;
        }
        if self.reached.len() < 2 {
            self.control.clear();
            // A start the spline's check has not found colliding is checked as its samples are.
            if !matches!(self.stop, Some(ToolPathStop::Collision { .. })) {
                let mut samples = edges::reuse(buffer);
                samples.extend_from_slice(&self.q[..self.n]);
                self.stage = Stage::Start;
                return Some(EdgeQuery {
                    world: self.world,
                    edges: samples,
                    wanted: None,
                    spacing: 0.0,
                    keep: None,
                    region: None,
                });
            }
            self.finish();
            return None;
        }
        self.fit();
        let mut samples = edges::reuse(buffer);
        spline::checked(
            &self.control,
            self.n,
            CHECK_SAMPLES,
            self.o.resolution,
            &mut samples,
            &mut self.starts,
        );
        self.stage = Stage::Checking;
        Some(EdgeQuery {
            world: self.world,
            edges: samples,
            wanted: None,
            spacing: 0.0,
            keep: None,
            region: None,
        })
    }

    fn answer(&mut self, answer: usize) {
        if self.stage == Stage::Start {
            if answer == 0 {
                self.collided.clear();
                self.collided.extend_from_slice(&self.q[..self.n]);
                self.stop = Some(ToolPathStop::Collision {
                    at: self.points[0].pose(),
                });
            }
            self.finish();
            return;
        }
        let samples = *self.starts.last().expect("a spline has an end sample") + 1;
        if answer >= samples {
            self.finish();
            return;
        }
        // The span of a sample, and where along it the sample lies.
        let last = self.spans.len() - 1;
        let at = |sample: usize| {
            let span = self
                .starts
                .partition_point(|&s| s <= sample)
                .saturating_sub(1)
                .min(last);
            let (first, next) = (self.starts[span], self.starts[span + 1]);
            (span, (sample - first) as f32 / (next - first) as f32)
        };
        let n = self.n;
        self.collided.clear();
        for sample in answer..(answer + LANES).min(samples) {
            let (span, along) = at(sample);
            let row = self.collided.len();
            self.collided.resize(row + n, 0.0);
            let weights = spline::basis(along);
            spline::blend(&self.control, n, span, weights, &mut self.collided[row..]);
        }
        // The configurations before the span of the first sample that may collide.
        self.truncate(self.spans[at(answer).0] + 1);
        self.stage = Stage::Spline;
    }
}

/// What a path's search does for the other hands that hold its hand's object ([`Held::also`]):
/// nothing for a path whose hand holds alone or holds nothing (`()`), and [`Partners`] for the
/// rest. Each kind is compiled into a search of its own, so a path of one hand is followed by the
/// code that follows it without this.
trait Others: Send {
    /// Steps `q`, which has hand `hand` where its path does, on to where each other hand keeps
    /// its grasp, `within` the joints' ranges as [`Reach::reach`] takes it. Whether each got
    /// there.
    fn reach(
        &self,
        robot: &Robot,
        reach: &mut Reach,
        hand: usize,
        q: &mut [f32],
        ik: &IkOptions,
        within: bool,
    ) -> bool;

    /// Whether each other hand keeps its grasp at `q`, within the path's precisions.
    fn kept(
        &self,
        robot: &Robot,
        reach: &mut Reach,
        hand: usize,
        q: &[f32],
        o: &ToolPathOptions,
    ) -> bool;
}

impl Others for () {
    #[inline(always)]
    fn reach(
        &self,
        _: &Robot,
        _: &mut Reach,
        _: usize,
        _: &mut [f32],
        _: &IkOptions,
        _: bool,
    ) -> bool {
        true
    }

    #[inline(always)]
    fn kept(&self, _: &Robot, _: &mut Reach, _: usize, _: &[f32], _: &ToolPathOptions) -> bool {
        true
    }
}

/// The other hands that hold the object a path's hand holds.
struct Partners(Vec<Partner>);

/// One of them: its place in the path's hand's frame, as the start has it, and the joints it
/// keeps it on, those of its own chain that neither the path's hand nor a hand before it moves
/// and that the path does not hold.
struct Partner {
    hand: usize,
    place: Pose,
    moving: Vec<bool>,
}

impl Partners {
    fn of(robot: &Robot, path: &ToolPath) -> Self {
        let held = path.holding.as_ref();
        let holding = held.into_iter().flat_map(|held| held.partners(path.hand));
        let mut taken = robot.hand_joints(path.hand);
        taken.extend_from_slice(&path.hold);
        // Each keeps the place the start has it at, which is its grasp to what a pin allows
        // (`check`, or the IK that solved both hands there): held to its grasp as given, a start
        // a millimeter off would stray past the path's precision before its first step.
        let from = robot.ee_pose(&path.start, path.hand).inverse();
        let mut partners = vec![];
        for (hand, _) in holding {
            let place = from.mul_pose(robot.ee_pose(&path.start, hand));
            let own = robot.hand_joints(hand);
            let moving = (0..robot.dof())
                .map(|j| own.contains(&j) && !taken.contains(&j))
                .collect();
            taken.extend(own);
            partners.push(Partner {
                hand,
                place,
                moving,
            });
        }
        Self(partners)
    }

    /// Where `partner` keeps its grasp with hand `hand` where `q` has it.
    fn target(
        robot: &Robot,
        reach: &mut Reach,
        hand: usize,
        partner: &Partner,
        q: &[f32],
    ) -> (Vec3, Mat3) {
        let there = reach.pose(robot, hand, q).mul_pose(partner.place);
        (there.position, Mat3::from_quat(there.rotation))
    }
}

impl Others for Partners {
    fn reach(
        &self,
        robot: &Robot,
        reach: &mut Reach,
        hand: usize,
        q: &mut [f32],
        ik: &IkOptions,
        within: bool,
    ) -> bool {
        self.0.iter().all(|partner| {
            let target = Self::target(robot, reach, hand, partner, q);
            reach.reach(
                robot,
                partner.hand,
                &target,
                q,
                ik,
                Some(&partner.moving),
                within,
            )
        })
    }

    fn kept(
        &self,
        robot: &Robot,
        reach: &mut Reach,
        hand: usize,
        q: &[f32],
        o: &ToolPathOptions,
    ) -> bool {
        self.0.iter().all(|partner| {
            let target = Self::target(robot, reach, hand, partner, q);
            let [position, rotation] = reach.error(robot, partner.hand, &target, q);
            position <= o.precision && rotation <= o.rotation_precision
        })
    }
}
