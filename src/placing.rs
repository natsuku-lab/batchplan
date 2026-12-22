//! Planned paths as trajectories: each timed as [`Trajectory::time`] times it or, where that is
//! quicker and stays as clear, on a spline whose control points lie along it where the motion
//! passes them at even times.
//!
//! A path's own control points are spread by distance, so its time map has to bend to slow for
//! the ends and corners, smoothly enough to keep the jerk limits. With its points spread by time
//! no map is needed: the spline's differences are its velocity, acceleration and jerk, each a
//! convex combination of those of its control points, and [`interior::solve`] finds the shortest
//! knot interval that keeps them within the limits. Control points on the path make a curve that
//! cuts its corners a little, so it is checked against the world as the planner checks a spline.

use std::sync::Arc;
use std::time::Instant;

use crate::constraint::Region;
use crate::device::{Device, Worlds};
use crate::edges::{self, Deferred, EdgeQuery, Keep, Search};
use crate::error::Result;
use crate::interior::{self, Block, Motion, REACH, Slope};
use crate::robot::Robot;
use crate::timing::{self, Timing, Trajectory};
use crate::trajopt::{Goal, PlanProblem, PlanResult, PlanSettings, SPLINE_MARGIN};
use crate::{held, spline, together, topp};

/// How much longer the knot interval is than the shortest, which leaves the motion room to brake:
/// of the stops asked for in the first 56% of 327 Panda plans of the benchmark's problems 4.5% were
/// refused, against 1.4% on the trajectories [`Trajectory::time`] gives, 33.5% at 1.002 and 0.9% at
/// 1.05, whose motions took 1.7% longer.
const ROOM: f32 = 1.03;
/// Knot intervals as a share of the time the limits take a joint to reach its acceleration: from
/// 0.4 to 0.7 the motions of 327 Panda plans and 200 of two UR5es took the same time within 0.7%,
/// and more points take longer to place.
const JERK_PHASE: f32 = 0.6;
/// The fewest and most control points: a planned spline's own by default, and four times as many,
/// for robots whose jerk limits hardly bind.
const POINTS: [usize; 2] = [24, 96];
/// The solver's steps before it gives up. Half the plans take 11, 95% at most 30, and those of two
/// UR5es came out 5.0% quicker with 100, 4.0% with 40.
const STEPS: usize = 100;
/// Samples of each span of a path its length is measured at.
const SAMPLES: usize = 8;

/// Gives every valid path of `result` a trajectory: the quicker of what times it already (arms
/// with clocks of their own, or [`Trajectory::time`]) and one placed for time, where that stays as
/// clear. Without one where no timing keeps the robot's limits.
pub(crate) fn time_plans(
    device: &Device,
    worlds: &Worlds,
    problems: &[PlanProblem],
    result: &mut PlanResult,
    o: &PlanSettings,
    deadline: Option<Instant>,
) -> Result<()> {
    let items: Vec<usize> = (0..result.paths.len())
        .filter(|&item| result.valid[item] && !result.paths[item].is_empty())
        .collect();
    let problem = |item: usize| &problems[item / result.seeds];
    let holds: Vec<_> = items.iter().map(|&i| &problem(i).holding[..]).collect();
    let mut trajectories = std::mem::take(&mut result.timed);
    trajectories.resize_with(result.paths.len(), || None);
    let groups = held::by_hold(device, worlds, &holds, |on, group| {
        let mut placings: Vec<_> = group
            .iter()
            .map(|&k| {
                let item = items[k];
                let (path, given) = (&result.paths[item], trajectories[item].as_ref());
                let build =
                    move || Placing::new(on.robot(), problem(item), path, given, o, deadline);
                Deferred::new(None, build)
            })
            .collect();
        let mut searches: Vec<&mut dyn Search> =
            placings.iter_mut().map(|p| p as &mut dyn Search).collect();
        on.search(worlds, &mut searches, deadline)?;
        // Those the deadline cut off are timed here, on every thread.
        on.in_turns(&mut placings, |_, placing| {
            Ok(placing.built().certified(on, worlds))
        })
    })?;
    for (group, timed) in groups {
        for (k, timed) in group.into_iter().zip(timed) {
            trajectories[items[k]] = timed;
        }
    }
    result.timed = trajectories;
    Ok(())
}

/// A path being timed: a trajectory placed along it is taken where it is as clear as the path.
struct Placing<'a> {
    problem: &'a PlanProblem,
    path: &'a [f32],
    o: &'a PlanSettings,
    timed: Option<Trajectory>,
    /// The quicker trajectory under check, at the clearance `keeps[round]`; once it is `taken` as
    /// `timed`, the one it replaced.
    placed: Option<Trajectory>,
    taken: bool,
    /// Whether what timed the path already was certified clear between samples too, as motions on
    /// arms' clocks of their own are.
    replaces_certified: bool,
    keeps: Vec<Arc<Keep>>,
    round: usize,
    /// Whether the path itself is under check, at a clearance `placed` does not keep.
    itself: bool,
    /// How many states are under check, and where each span's start among them.
    states: usize,
    spans: Vec<usize>,
    region: Option<Arc<Region>>,
    held: Option<Arc<[bool]>>,
}

impl<'a> Placing<'a> {
    fn new(
        robot: &Robot,
        problem: &'a PlanProblem,
        path: &'a [f32],
        given: Option<&Trajectory>,
        o: &'a PlanSettings,
        deadline: Option<Instant>,
    ) -> Self {
        let n = robot.dof();
        let timing = Timing {
            start: problem.start_motion.clone(),
            ..Timing::default()
        };
        let timed = given
            .cloned()
            .or_else(|| Trajectory::time(robot, path, &timing).ok());
        // Motions that start or pass on moving, or stop where they are told to, keep their timing.
        let from_rest = problem.start_motion.is_none()
            && problem.ongoing.is_none()
            && !matches!(problem.goal, Goal::Stops(_));
        let in_time = deadline.is_none_or(|deadline| Instant::now() < deadline);
        let placed = timed
            .as_ref()
            .filter(|_| from_rest && in_time)
            .and_then(|timed| place(robot, path, timed));
        // What the planner's splines keep from the world and between links, most first.
        let ends = vec![path[..n].to_vec(), path[path.len() - n..].to_vec()];
        let most = o.shortcut.clearance;
        let keeps = [
            (most, SPLINE_MARGIN),
            (most.min(SPLINE_MARGIN), SPLINE_MARGIN),
            (most, 0.0),
            (most.min(SPLINE_MARGIN), 0.0),
        ];
        let keep = |(clearance, apart)| Keep {
            clearance,
            apart,
            ramp: o.shortcut.clearance_ramp,
            ends: ends.clone(),
        };
        let pins = held::pinned(&problem.holding, &problem.constraints);
        Self {
            problem,
            path,
            o,
            timed,
            placed,
            taken: false,
            replaces_certified: given.is_some(),
            keeps: keeps.into_iter().map(keep).map(Arc::new).collect(),
            round: 0,
            itself: false,
            states: 0,
            spans: vec![],
            region: (!pins.is_empty()).then(|| Arc::new(Region::new(robot, &pins))),
            held: problem.held_joints(n),
        }
    }

    /// Its trajectory. One placed where samples alone do not show it clear has to be certified
    /// between them: in the place of a certified one, or checked without a margin from the world or
    /// between links.
    fn certified(&mut self, on: &Device, worlds: &Worlds) -> Option<Trajectory> {
        let margins = |k: &Arc<Keep>| k.clearance.min(k.apart) >= SPLINE_MARGIN;
        let apart = self.keeps.get(self.round).is_some_and(margins);
        let sampled = !self.taken || (apart && !self.replaces_certified);
        let certified = |t: &Trajectory| {
            let world = self.problem.world;
            together::certified(on, worlds, world, t, self.region.as_deref())
        };
        if !sampled && !self.timed.as_ref().is_some_and(certified) {
            self.timed = self.placed.take();
        }
        self.timed.take()
    }
}

impl Search for Placing<'_> {
    fn request(&mut self, buffer: &mut Vec<f32>) -> Option<EdgeQuery> {
        let placed = self.placed.as_ref().filter(|_| !self.taken)?;
        let keep = self.keeps.get(self.round)?.clone();
        let spline = match self.itself {
            true => self.path,
            false => &placed.control_points,
        };
        let mut states = edges::reuse(buffer);
        spline::checked(
            spline,
            placed.dof,
            self.o.validate_substeps.max(1),
            self.o.shortcut.resolution,
            &mut states,
            &mut self.spans,
        );
        self.states = states.len() / placed.dof;
        Some(EdgeQuery {
            keep: Some(keep),
            region: self.region.clone(),
            held: self.held.clone(),
            ..EdgeQuery::states(self.problem.world.0, states)
        })
    }

    fn answer(&mut self, answer: usize) {
        let clear = answer == self.states;
        match (self.itself, clear) {
            (false, true) => {
                std::mem::swap(&mut self.timed, &mut self.placed);
                self.taken = true;
            }
            (false, false) => self.itself = true,
            // It would give up clearance the path has.
            (true, true) => self.placed = None,
            (true, false) => (self.itself, self.round) = (false, self.round + 1),
        }
    }
}

/// `path` on control points placed for time, from rest to rest; `None` where that is no quicker
/// than `timed`, which times it already.
fn place(robot: &Robot, path: &[f32], timed: &Trajectory) -> Option<Trajectory> {
    let n = robot.dof();
    let line = Line::new(path, n);
    if line.at.len() < 2 {
        return None;
    }
    let duration = timed.duration();
    let phases = robot.max_acceleration().iter().zip(robot.max_jerk());
    let phase = phases.map(|(a, j)| a / j).fold(f32::INFINITY, f32::min);
    let [fewest, most] = POINTS;
    let points = ((duration / (JERK_PHASE * phase)).ceil() as usize).clamp(fewest, most);
    let spans = (points - 3) as f32;
    // Where the motion is at even times now, or, where arms run on clocks of their own, where one
    // that gathers speed and loses it once would be.
    let one_clock = timed.remaining.is_none();
    let free = (3..points - 3).map(|k| {
        let u = (k - 1) as f32 / spans;
        match one_clock {
            true => line.along(f64::from(timed.map_at(u * duration).0)),
            false => line.length() * f64::from(u * u * (3.0 - 2.0 * u)),
        }
    });
    let per_limit = |limits: &[f32]| limits.iter().map(|&l| 1.0 / f64::from(l)).collect();
    let mut placed = Placed {
        line: &line,
        points,
        per_limit: [
            per_limit(robot.max_velocity()),
            per_limit(robot.max_acceleration()),
            per_limit(robot.max_jerk()),
        ],
        at: vec![0.0; points * n],
        slope: vec![0.0; points * n],
    };
    let (_, free) = interior::solve(
        &mut placed,
        f64::from(duration / spans),
        free.collect(),
        STEPS,
    )?;
    let mut cp = Vec::with_capacity(points * n);
    cp.extend((0..3).flat_map(|_| &path[..n]));
    let (mut position, mut slope) = (vec![0.0; n], vec![0.0; n]);
    for &l in &free {
        line.point(l, &mut position, &mut slope);
        cp.extend(position.iter().map(|&q| q as f32));
    }
    cp.extend((0..3).flat_map(|_| &path[path.len() - n..]));
    // Joints the path holds still stay where it has them, to the bit.
    for j in (0..n).filter(|&j| path.chunks(n).all(|point| point[j] == path[j])) {
        cp.iter_mut().skip(j).step_by(n).for_each(|q| *q = path[j]);
    }
    // The differences of its control points bound the whole motion.
    let knot = ROOM * timing::uniform_knot(robot, &cp);
    if knot * spans >= duration {
        return None;
    }
    let map = timing::linear(points - 3);
    let torques = topp::Torques::new(robot, &cp, None);
    let keeps = torques.is_none()
        || topp::within_limits(
            robot,
            &cp,
            torques.as_ref(),
            knot,
            &map,
            0.0,
            /* margin */ false,
        );
    keeps.then_some(Trajectory {
        remaining: None,
        dof: n,
        control_points: cp,
        knot_interval: knot,
        time_points: map,
    })
}

/// A path by the distance along it (joint-space), through samples of its spline.
struct Line {
    n: usize,
    /// Each sample's joints and how they change with distance there: along the chord between its
    /// neighbours.
    q: Vec<f64>,
    slope: Vec<f64>,
    /// How far along each sample lies, and at which place along the spline (in spans).
    at: Vec<f64>,
    s: Vec<f64>,
}

impl Line {
    fn new(path: &[f32], n: usize) -> Self {
        let spans = path.len() / n - 3;
        let mut q: Vec<f64> = path[..n].iter().map(|&q| f64::from(q)).collect();
        let (mut at, mut s) = (vec![0.0], vec![0.0]);
        let mut next = vec![0.0f32; n];
        for sample in 1..=spans * SAMPLES {
            let (span, step) = ((sample - 1) / SAMPLES, (sample - 1) % SAMPLES + 1);
            let weights = spline::basis(step as f32 / SAMPLES as f32);
            spline::blend(path, n, span, weights, &mut next);
            let last = &q[q.len() - n..];
            let gaps = next.iter().zip(last).map(|(a, b)| f64::from(*a) - b);
            let moved = gaps.map(|d| d * d).sum::<f64>().sqrt();
            // Samples too near to tell a direction by in f32, as where the path stops, are left
            // out.
            if moved > 1e-5 {
                at.push(at[at.len() - 1] + moved);
                s.push(sample as f64 / SAMPLES as f64);
                q.extend(next.iter().map(|&q| f64::from(q)));
            }
        }
        let last = at.len() - 1;
        let slope = (0..at.len() * n).map(|x| {
            let (i, j) = (x / n, x % n);
            let (a, b) = (i.saturating_sub(1), (i + 1).min(last));
            (q[b * n + j] - q[a * n + j]) / (at[b] - at[a])
        });
        let slope = if last == 0 { vec![] } else { slope.collect() };
        Self { n, q, slope, at, s }
    }

    fn length(&self) -> f64 {
        self.at[self.at.len() - 1]
    }

    /// The distance along it at `s` spans of its spline.
    fn along(&self, s: f64) -> f64 {
        let (i, u) = between(&self.s, s);
        self.at[i] + u * (self.at[i + 1] - self.at[i])
    }

    /// The joints at `l` along it and their slope there: cubic between samples.
    fn point(&self, l: f64, position: &mut [f64], slope: &mut [f64]) {
        let n = self.n;
        let (i, u) = between(&self.at, l);
        let width = self.at[i + 1] - self.at[i];
        let (u2, u3) = (u * u, u * u * u);
        let value = [
            2.0 * u3 - 3.0 * u2 + 1.0,
            (u3 - 2.0 * u2 + u) * width,
            3.0 * u2 - 2.0 * u3,
            (u3 - u2) * width,
        ];
        let change = [
            (6.0 * u2 - 6.0 * u) / width,
            3.0 * u2 - 4.0 * u + 1.0,
            (6.0 * u - 6.0 * u2) / width,
            3.0 * u2 - 2.0 * u,
        ];
        let (a, b) = (i * n, (i + 1) * n);
        for j in 0..n {
            let c = [
                self.q[a + j],
                self.slope[a + j],
                self.q[b + j],
                self.slope[b + j],
            ];
            let blend = |w: [f64; 4]| w[0] * c[0] + w[1] * c[1] + w[2] * c[2] + w[3] * c[3];
            position[j] = blend(value);
            slope[j] = blend(change);
        }
    }
}

/// The interval of the rising `at`, at least two, that holds `x`, and how far through it `x` is.
fn between(at: &[f64], x: f64) -> (usize, f64) {
    let i = at.partition_point(|&a| a <= x).clamp(1, at.len() - 1) - 1;
    (i, ((x - at[i]) / (at[i + 1] - at[i])).clamp(0.0, 1.0))
}

/// Control points on a line, three at each of its ends and the rest free: the unknowns are how far
/// along it those lie. The rows are the shares of the limits their differences take, which are the
/// motion's velocity, acceleration and jerk, and the steps between them, which never go back.
struct Placed<'a> {
    line: &'a Line,
    points: usize,
    /// One over each joint's velocity, acceleration and jerk limits.
    per_limit: [Vec<f64>; 3],
    /// Every point's joints and their slope along the line, written at each step.
    at: Vec<f64>,
    slope: Vec<f64>,
}

/// The first, second and third differences of points `i..i + 4`.
const DIFFERENCES: [&[f64]; 3] = [&[-1.0, 1.0], &[1.0, -2.0, 1.0], &[-1.0, 3.0, -3.0, 1.0]];

impl Placed<'_> {
    /// The orders of difference from point `i` on that a free point has a part in.
    fn orders(&self, i: usize) -> std::ops::Range<usize> {
        2usize.saturating_sub(i)..3.min(self.points - 1 - i)
    }

    /// Where a difference from point `i` on starts, and a step from it to the next.
    fn windows(&self) -> [std::ops::Range<usize>; 2] {
        [0..self.points - 3, 2..self.points - 3]
    }

    fn free(&self) -> std::ops::Range<usize> {
        3..self.points - 3
    }
}

impl Motion for Placed<'_> {
    fn blocks(&self) -> Vec<Block> {
        let [differences, steps] = self.windows();
        let block = |i: usize, rows: usize| Block {
            unknown: i.saturating_sub(3),
            rows,
        };
        let differences = differences.map(|i| block(i, self.orders(i).len() * self.line.n));
        differences.chain(steps.map(|i| block(i, 1))).collect()
    }

    fn rows(&mut self, knot: f64, unknowns: &[f64], values: &mut [f64], slopes: &mut [Slope]) {
        let n = self.line.n;
        let line = self.line;
        let along = |k: usize| match k.checked_sub(3) {
            None => 0.0,
            Some(i) => unknowns.get(i).copied().unwrap_or_else(|| line.length()),
        };
        let points = self.at.chunks_mut(n).zip(self.slope.chunks_mut(n));
        for (k, (position, slope)) in points.enumerate() {
            line.point(along(k), position, slope);
        }
        let (c, d) = (&self.at, &self.slope);
        let free = self.free();
        let [differences, steps] = self.windows();
        let mut row = 0;
        for i in differences {
            let first = i.saturating_sub(3);
            for order in self.orders(i) {
                let weights = DIFFERENCES[order];
                let by_knot = -(order as f64 + 1.0) / knot;
                let scale = knot.powi(-(order as i32 + 1));
                for (j, per_limit) in self.per_limit[order].iter().enumerate() {
                    let per = per_limit * scale;
                    let mut value = 0.0;
                    let mut slope = [0.0; REACH + 1];
                    for (k, w) in (i..).zip(weights) {
                        value += w * c[k * n + j];
                        if free.contains(&k) {
                            slope[k - 3 - first] = w * d[k * n + j] * per;
                        }
                    }
                    values[row] = value * per;
                    slope[REACH] = values[row] * by_knot;
                    slopes[row] = slope;
                    row += 1;
                }
            }
        }
        // Each step is between nothing and the whole line.
        let half = 0.5 * self.line.length();
        for i in steps {
            let first = i.saturating_sub(3);
            values[row] = (along(i + 1) - along(i)) / half - 1.0;
            slopes[row] = [0.0; REACH + 1];
            for (k, by) in [(i, -1.0 / half), (i + 1, 1.0 / half)] {
                if free.contains(&k) {
                    slopes[row][k - 3 - first] = by;
                }
            }
            row += 1;
        }
    }
}
