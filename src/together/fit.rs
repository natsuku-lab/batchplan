//! Fit rest-to-rest paths on a common knot grid, trying departures in priority order.

use std::time::Instant;

use super::sweep;
use crate::error::{Result, ensure_input, input};
use crate::{Contact, Device, Held, Robot, Trajectory, WorldId, Worlds, spline, timing, topp};

/// A rest-to-rest motion, released after a dwell at its starting configuration.
#[derive(Clone, Debug)]
pub(crate) struct PathStep {
    /// Full-robot cubic B-spline control points, as returned by [`crate::plan`].
    pub path: Vec<f32>,
    /// Minimum seconds at rest before this motion, counted from the preceding arrival.
    pub dwell: f32,
}

/// Independent routes to execute from one start, earlier routes taking priority at conflicts.
#[derive(Clone, Debug)]
pub(crate) struct Together {
    /// The uploaded scene.
    pub world: WorldId,
    /// One sequence of steps per participant. Different participants move disjoint joints.
    pub paths: Vec<Vec<PathStep>>,
    /// Objects carried throughout the motion.
    pub holding: Vec<Held>,
    /// A schedule of many steps a participant: each curved step keeps its own time-optimal law
    /// (one [`Trajectory::time`] a step), and at each instant the participant with the most time
    /// left departs first.
    pub schedule: bool,
}

impl Together {
    /// One step per participant, with no initial dwells, in the first world.
    #[must_use]
    pub(super) fn new(paths: Vec<Vec<f32>>) -> Self {
        Self {
            world: WorldId(0),
            paths: paths
                .into_iter()
                .map(|path| vec![PathStep { path, dwell: 0.0 }])
                .collect(),
            holding: vec![],
            schedule: false,
        }
    }
}

/// A coordinated trajectory and the event times on its clock.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Coordinated {
    /// The whole robot's checked, timed path.
    pub trajectory: Trajectory,
    /// Seconds at which each participant departs for each step.
    #[cfg(test)]
    pub starts: Vec<Vec<f32>>,
    /// Seconds at which each participant arrives from each step.
    #[cfg(test)]
    pub finishes: Vec<Vec<f32>>,
}

/// A collision encountered trying to fit fixed paths in time.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Conflict {
    /// The parts that meet at the sampled configuration.
    pub contacts: Vec<Contact>,
    /// Per participant, the completed step count plus the fraction through its current step.
    pub at: Vec<f32>,
    /// Seconds on the fitted trajectory's clock.
    pub time: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Rejected {
    Collision(Conflict),
    Uncertified,
}

impl std::fmt::Display for Conflict {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "paths conflict at {:?}{}",
            self.at,
            crate::device::Nearest(&self.contacts)
        )
    }
}

/// Fits each problem's disjoint paths in time, returning its trajectory or a collision.
/// An earlier route has priority when two moves cannot depart together. Each route keeps the
/// geometry of its splines and waits at rest between steps. A conflict reports where the fitting
/// failed; another priority or a different path may succeed.
#[cfg(test)]
pub(crate) fn together(
    device: &Device,
    worlds: &Worlds,
    problems: &[Together],
) -> Result<Vec<Result<Coordinated, Rejected>>> {
    use crate::held;

    device.check_worlds(worlds)?;
    for (i, p) in problems.iter().enumerate() {
        worlds.check(p.world, format_args!("coordination problem {i}"))?;
        held::check_holding(device.robot(), worlds, &p.holding, || {
            format!("coordination problem {i}")
        })?;
    }
    let holds: Vec<_> = problems.iter().map(|p| p.holding.as_slice()).collect();
    let groups = held::by_hold(device, worlds, &holds, |on, items| {
        let mut jobs = items
            .iter()
            .map(|&i| Job::new(on.robot(), &problems[i]))
            .collect::<Result<Vec<_>>>()?;
        solve(on, worlds, &mut jobs, None)
    })?;
    let mut ordered = vec![None; problems.len()];
    for (items, answers) in groups {
        for (i, answer) in items.into_iter().zip(answers) {
            ordered[i] = Some(answer);
        }
    }
    Ok(ordered
        .into_iter()
        .map(|a| a.expect("each problem belongs to one holding group"))
        .collect())
}

struct Leg {
    points: Vec<f32>,
    spans: usize,
    dwell: usize,
}
struct Track {
    joints: Vec<usize>,
    legs: Vec<Leg>,
}
pub(super) struct Job<'a> {
    problem: &'a Together,
    start: Vec<f32>,
    tracks: Vec<Track>,
    knot: f32,
    // Departures of accepted steps, in knots. The first trial releases every step immediately.
    starts: Vec<Vec<usize>>,
    direct: bool,
    serial: bool,
    now: usize,
    next: usize,
    groups: Vec<Vec<usize>>,
    proposed: Vec<usize>,
    pub(super) incumbent: f32,
}

impl<'a> Job<'a> {
    pub(super) fn new(robot: &Robot, problem: &'a Together) -> Result<Self> {
        let n = robot.dof();
        ensure_input!(
            !problem.paths.is_empty(),
            "coordination needs at least one path"
        );
        let mut start = None;
        let mut owned = vec![false; n];
        let mut moving = Vec::new();
        let mut step_rates: Vec<Vec<f32>> = Vec::with_capacity(problem.paths.len());
        let mut largest = 0.0f32;
        let mut max_dwell = 0.0f32;
        for (i, route) in problem.paths.iter().enumerate() {
            ensure_input!(!route.is_empty(), "coordination path {i} has no steps");
            let mut previous = None;
            let mut active = vec![false; n];
            let mut rates = Vec::with_capacity(route.len());
            for (k, step) in route.iter().enumerate() {
                let cp = &step.path;
                timing::check_path(cp, n)?;
                let first = &cp[..n];
                let end = &cp[cp.len() - n..];
                ensure_input!(
                    step.dwell.is_finite() && step.dwell >= 0.0,
                    "path {i} step {k} has invalid dwell {}",
                    step.dwell
                );
                ensure_input!(
                    cp[..3 * n].chunks_exact(n).all(|q| q == first)
                        && cp[cp.len() - 3 * n..].chunks_exact(n).all(|q| q == end),
                    "path {i} step {k} must start and end at rest"
                );
                let initial = *start.get_or_insert(first);
                ensure_input!(
                    previous.unwrap_or(initial) == first,
                    "path {i} step {k} does not start at the common start or its previous endpoint"
                );
                for q in cp.chunks_exact(n) {
                    for (j, a) in active.iter_mut().enumerate() {
                        *a |= q[j] != initial[j];
                    }
                }
                previous = Some(end);
                let rate = timing::uniform_knot(robot, cp);
                rates.push(rate);
                largest = largest.max(rate);
                max_dwell = max_dwell.max(step.dwell);
            }
            step_rates.push(rates);
            let joints = active
                .into_iter()
                .enumerate()
                .filter_map(|(j, moves)| moves.then_some(j))
                .collect::<Vec<_>>();
            for &j in &joints {
                ensure_input!(
                    !owned[j],
                    "path {i} shares moving joint {} with an earlier path",
                    robot.joint_names()[j]
                );
                owned[j] = true;
            }
            moving.push(joints);
        }
        // Eight subdivisions of the slowest span leave room to stagger two equal moves before
        // either finishes. Pure waits use their longest dwell to set the grid.
        let knot = if largest > 0.0 {
            (largest / 8.0).min(0.01)
        } else {
            max_dwell / 8.0
        };
        let mut tracks = Vec::new();
        let mut starts = Vec::new();
        for ((route, joints), rates) in problem.paths.iter().zip(moving).zip(step_rates) {
            let mut legs = Vec::new();
            let mut ticks = Vec::new();
            let mut finish = 0usize;
            for (step, rate) in route.iter().zip(rates) {
                let coarse_spans = step.path.len() / n - 3;
                let ratio = if knot > 0.0 { rate / knot } else { 0.0 };
                ensure_input!(
                    ratio.is_finite()
                        && ratio.ceil().max(1.0) * (coarse_spans as f32) < (1 << 23) as f32,
                    "path is too long for a finite spline time map"
                );
                let (points, spans) = if step.path.chunks_exact(n).all(|q| q == &step.path[..n]) {
                    let points = joints
                        .iter()
                        .map(|&j| step.path[j])
                        .collect::<Vec<_>>()
                        .repeat(3);
                    (points, 0)
                } else {
                    straight(robot, &step.path, &joints, knot)
                        .or_else(|| {
                            problem
                                .schedule
                                .then(|| timed(robot, &step.path, &joints, knot))
                                .flatten()
                        })
                        .unwrap_or_else(|| {
                            subdivide(&step.path, n, &joints, ratio.ceil().max(1.0) as usize)
                        })
                };
                let dwell = if step.dwell == 0.0 {
                    0
                } else {
                    (step.dwell / knot).ceil() as usize
                };
                finish = finish
                    .checked_add(dwell)
                    .ok_or_else(|| input!("dwell {} s exceeds the time grid", step.dwell))?;
                ticks.push(finish);
                finish = finish
                    .checked_add(spans)
                    .ok_or_else(|| input!("path duration exceeds the time grid"))?;
                ensure_input!(
                    finish < 1 << 23 && (finish as f32 * knot * 200.0) < 1e8,
                    "path duration exceeds the trajectory sampling range"
                );
                legs.push(Leg {
                    points,
                    spans,
                    dwell,
                });
            }
            tracks.push(Track { legs, joints });
            starts.push(ticks);
        }
        let mut groups: Vec<Vec<usize>> = (0..tracks.len()).map(|i| vec![i]).collect();
        for held in &problem.holding {
            if held.also.is_empty() {
                continue;
            }
            let joints: Vec<_> = std::iter::once(held.hand)
                .chain(held.also.iter().map(|g| g.hand))
                .flat_map(|h| robot.hand_joints(h))
                .collect();
            let mut merged = Vec::new();
            groups.retain(|g| {
                if g.iter()
                    .any(|&i| tracks[i].joints.iter().any(|j| joints.contains(j)))
                {
                    merged.extend_from_slice(g);
                    false
                } else {
                    true
                }
            });
            if !merged.is_empty() {
                groups.push(merged);
            }
        }
        groups.sort_by_key(|g| g[0]);
        Ok(Self {
            problem,
            start: start
                .expect("the validated first route has a step")
                .to_vec(),
            tracks,
            knot,
            starts,
            direct: true,
            serial: false,
            now: 0,
            next: 0,
            groups,
            proposed: Vec::new(),
            incumbent: f32::INFINITY,
        })
    }

    fn finish(&self, i: usize) -> usize {
        let starts = &self.starts[i];
        starts
            .last()
            .map_or(0, |&s| s + self.tracks[i].legs[starts.len() - 1].spans)
    }

    fn done(&self) -> bool {
        self.starts
            .iter()
            .zip(&self.tracks)
            .all(|(s, t)| s.len() == t.legs.len())
    }

    // Fit the next available move against the accepted timeline. With no arm in flight there
    // is nothing to gain by waiting except reaching the next dwell's release.
    fn propose(&mut self) -> bool {
        if self.direct {
            return true;
        }
        loop {
            if self.next == 0 && self.problem.schedule {
                let (tracks, starts) = (&self.tracks, &self.starts);
                self.groups.sort_by_cached_key(|group| {
                    let left = group.iter().map(|&i| {
                        let legs = &tracks[i].legs[starts[i].len()..];
                        // A ready hand has already served the dwell before its next leg.
                        legs.iter().map(|leg| leg.spans + leg.dwell).sum::<usize>()
                            - legs.first().map_or(0, |leg| leg.dwell)
                    });
                    (std::cmp::Reverse(left.max()), group[0])
                });
            }
            for g in self.next..self.groups.len() {
                let group = &self.groups[g];
                if group.iter().all(|&i| {
                    self.tracks[i]
                        .legs
                        .get(self.starts[i].len())
                        .is_some_and(|leg| self.finish(i) + leg.dwell <= self.now)
                }) {
                    self.proposed.clone_from(group);
                    for &i in group {
                        self.starts[i].push(self.now);
                    }
                    self.next = g + 1;
                    return true;
                }
            }
            let mut next = None;
            for (i, track) in self.tracks.iter().enumerate() {
                let finish = self.finish(i);
                if finish > self.now {
                    // Every intervening grid tick is a distinct relative placement. Once the
                    // latest accepted motion ends, further delay changes no pose.
                    next = Some(self.now + 1);
                }
                if let Some(leg) = track.legs.get(self.starts[i].len()) {
                    let ready = finish + leg.dwell;
                    if ready > self.now {
                        next = Some(next.map_or(ready, |t: usize| t.min(ready)));
                    }
                }
            }
            let Some(next) = next else {
                return false;
            };
            self.now = next;
            self.next = 0;
        }
    }

    fn compose(&self, from: usize) -> Trajectory {
        let n = self.start.len();
        let spans = (0..self.tracks.len())
            .map(|i| self.finish(i))
            .max()
            .unwrap_or(0)
            .max(from + 4);
        let mut points = self.start.repeat(spans - from + 3);
        for (starts, track) in self.starts.iter().zip(&self.tracks) {
            let width = track.joints.len();
            if width == 0 {
                continue;
            }
            for (k, (&begin, leg)) in starts.iter().zip(&track.legs).enumerate() {
                // Three coincident control points on either side of a stop make the splice exact.
                let until = starts.get(k + 1).copied().unwrap_or(spans) + 3;
                for t in begin.max(from)..until {
                    let base = (t - begin).min(leg.spans + 2) * width;
                    for (c, &j) in track.joints.iter().enumerate() {
                        points[(t - from) * n + j] = leg.points[base + c];
                    }
                }
            }
        }
        Trajectory {
            remaining: None,
            dof: n,
            control_points: points,
            knot_interval: self.knot,
            time_points: timing::linear(spans - from),
        }
    }

    fn progress(&self, t: f32) -> Vec<f32> {
        self.starts
            .iter()
            .zip(&self.tracks)
            .map(|(starts, track)| {
                starts
                    .iter()
                    .zip(&track.legs)
                    .map(|(&s, leg)| {
                        if leg.spans == 0 {
                            f32::from(t >= s as f32)
                        } else {
                            ((t - s as f32) / leg.spans as f32).clamp(0.0, 1.0)
                        }
                    })
                    .sum()
            })
            .collect()
    }

    fn joint_ranges(&self) -> Vec<(f64, f64)> {
        let mut ranges: Vec<(f64, f64)> = self
            .start
            .iter()
            .map(|&v| {
                let v = f64::from(v);
                (v, v)
            })
            .collect();
        for track in &self.tracks {
            let width = track.joints.len();
            if width == 0 {
                continue;
            }
            for leg in &track.legs {
                for row in leg.points.chunks_exact(width) {
                    for (&j, &v) in track.joints.iter().zip(row) {
                        let v = f64::from(v);
                        ranges[j].0 = ranges[j].0.min(v);
                        ranges[j].1 = ranges[j].1.max(v);
                    }
                }
            }
        }
        ranges
    }

    fn answer(&self, trajectory: Trajectory) -> Coordinated {
        #[cfg(test)]
        let h = trajectory.knot_interval;
        #[cfg(test)]
        let starts = self
            .starts
            .iter()
            .map(|row| row.iter().map(|&s| s as f32 * h).collect())
            .collect();
        #[cfg(test)]
        let finishes = self
            .starts
            .iter()
            .zip(&self.tracks)
            .map(|(row, track)| {
                row.iter()
                    .zip(&track.legs)
                    .map(|(&s, leg)| (s + leg.spans) as f32 * h)
                    .collect()
            })
            .collect();
        Coordinated {
            trajectory,
            #[cfg(test)]
            starts,
            #[cfg(test)]
            finishes,
        }
    }
}

// On a uniform cubic grid, the control point at an interior knot is q - q'' h²/6.
// Inserting equal subdivisions this way preserves the original curve, including its stops.
fn subdivide(cp: &[f32], n: usize, joints: &[usize], factor: usize) -> (Vec<f32>, usize) {
    let spans = cp.len() / n - 3;
    let count = spans * factor;
    let mut out = Vec::with_capacity((count + 3) * joints.len());
    for k in 0..count + 3 {
        if k < 3 || k >= count {
            let base = if k < 3 { 0 } else { cp.len() - n };
            out.extend(joints.iter().map(|&j| cp[base + j]));
            continue;
        }
        let t = k - 1;
        let span = t / factor;
        let u = (t % factor) as f32 / factor as f32;
        let pos = spline::basis(u);
        let acc = spline::basis_d2(u);
        for &j in joints {
            let base = cp[span * n + j];
            let offset = (1..4)
                .map(|i| {
                    (cp[(span + i) * n + j] - base)
                        * (pos[i] - acc[i] / (6 * factor * factor) as f32)
                })
                .sum::<f32>();
            out.push(base + offset);
        }
    }
    (out, count)
}

/// Times of the jerk ramp, constant acceleration and cruise of a unit rest-to-rest move.
fn phases(v: f64, a: f64, j: f64) -> [f64; 3] {
    let transition = a * a / j;
    let peak = if 2.0 * transition * a / j >= 1.0 {
        (0.5 * j.sqrt()).powf(2.0 / 3.0)
    } else {
        2.0 * a / ((transition * transition + 4.0 * a).sqrt() + transition)
    };
    let peak = peak.min(v);
    let ramp = (peak / j).sqrt().min(a / j);
    let steady = (peak / a - ramp).max(0.0);
    let cruise = (1.0 / peak - 2.0 * ramp - steady).max(0.0);
    [ramp, steady, cruise]
}

/// If every arm needs the entire synchronized duration even when its joints run alone at
/// their limits, no arm can arrive any earlier on a representable clock.
pub(super) fn all_at_minimum(robot: &Robot, paths: &[Vec<PathStep>], duration: f32) -> bool {
    let n = robot.dof();
    paths.iter().all(|steps| {
        let path = &steps[0].path;
        let (start, end) = (&path[..n], &path[path.len() - n..]);
        (0..n).any(|i| {
            let distance = (f64::from(end[i]) - f64::from(start[i])).abs();
            if distance == 0. {
                return false;
            }
            let [r, s, c] = phases(
                f64::from(robot.max_velocity()[i]) / distance,
                f64::from(robot.max_acceleration()[i]) / distance,
                f64::from(robot.max_jerk()[i]) / distance,
            );
            let lower = 4. * r + 2. * s + c;
            lower * (1. - 32. * f64::EPSILON) > f64::from(duration.next_down())
        })
    })
}

// A monotone straight path has one scalar progress coordinate. Its limits are the tightest
// projected joint limits. Round the seven S-curve phases up to whole knots, then scale the
// jerk so the final displacement is exactly one. Third control-point differences are jerk
// times h³, so three discrete integrations produce an ordinary uniform cubic spline.
fn straight(robot: &Robot, cp: &[f32], joints: &[usize], h: f32) -> Option<(Vec<f32>, usize)> {
    let n = robot.dof();
    let first = &cp[..n];
    let last = &cp[cp.len() - n..];
    let delta = |j: usize| f64::from(last[j]) - f64::from(first[j]);
    let &axis = joints
        .iter()
        .max_by(|&&a, &&b| delta(a).abs().total_cmp(&delta(b).abs()))?;
    if delta(axis) == 0.0 {
        return None;
    }
    let mut before = 0.0;
    for q in cp.chunks_exact(n) {
        let u = (f64::from(q[axis]) - f64::from(first[axis])) / delta(axis);
        if u < before
            || u > 1.0
            || joints.iter().any(|&j| {
                let expected = f64::from(first[j]) + u * delta(j);
                (expected - f64::from(q[j])).abs()
                    > 4.0 * f64::from(f32::EPSILON) * (1.0 + expected.abs())
            })
        {
            return None;
        }
        before = u;
    }
    let limit = |limits: &[f32]| {
        joints
            .iter()
            .map(|&j| f64::from(limits[j]) / delta(j).abs())
            .fold(f64::INFINITY, f64::min)
    };
    let (v, a, j) = (
        limit(robot.max_velocity()),
        limit(robot.max_acceleration()),
        limit(robot.max_jerk()),
    );
    let [ramp, steady, cruise] = phases(v, a, j);
    let ticks = |t: f64| (t / f64::from(h)).ceil() as usize;
    let (r, s, c) = (ticks(ramp).max(1), ticks(steady), ticks(cruise));
    let mut phase = vec![0.0; 3];
    let (mut acceleration, mut velocity, mut position) = (0.0, 0.0, 0.0);
    for (count, jerk) in [
        (r, 1.0),
        (s, 0.0),
        (r, -1.0),
        (c, 0.0),
        (r, -1.0),
        (s, 0.0),
        (r, 1.0),
    ] {
        for _ in 0..count {
            acceleration += jerk;
            velocity += acceleration;
            position += velocity;
            phase.push(position);
        }
    }
    let spans = phase.len() - 3;
    let points = phase
        .into_iter()
        .flat_map(|p| {
            joints.iter().map(move |&j| {
                if p == position {
                    last[j]
                } else {
                    (f64::from(first[j]) + p / position * delta(j)) as f32
                }
            })
        })
        .collect();
    Some((points, spans))
}

// A curved step keeps its own time-optimal law: sample it at the grid's knots and place the
// control point of each interior knot at q - q'' h²/6, the step starting and ending at rest. The
// sampled curve is refitted, so its rates are checked again, and more spans slow it where one
// passes a limit.
fn timed(robot: &Robot, cp: &[f32], joints: &[usize], h: f32) -> Option<(Vec<f32>, usize)> {
    let n = robot.dof();
    let law = Trajectory::time(robot, cp, &crate::Timing::default()).ok()?;
    let duration = law.duration();
    if duration.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return None;
    }
    let ends = |row: &[f32]| joints.iter().map(|&j| row[j]).collect::<Vec<_>>();
    let (first, last) = (ends(&cp[..n]), ends(&cp[cp.len() - n..]));
    let mut state = crate::JointState::new(n);
    let mut spans = ((duration / h).ceil() as usize).max(4);
    // Each round slows the step by the ratio its worst rate passed its limit; the rates fall
    // with at least the first power of that ratio, so the second round already holds them.
    for _ in 0..4 {
        let scale = duration / (spans as f32 * h);
        let mut points = first.repeat(3);
        let mut full = cp[..n].repeat(spans + 3);
        for k in 2..spans - 1 {
            law.at(k as f32 * h * scale, &mut state);
            for &j in joints {
                let q = state.position[j] - state.acceleration[j] * (scale * h).powi(2) / 6.0;
                full[(k + 1) * n + j] = q;
                points.push(q);
            }
        }
        for row in full.chunks_exact_mut(n).skip(spans) {
            for (&j, &q) in joints.iter().zip(&last) {
                row[j] = q;
            }
        }
        points.extend(last.repeat(3));
        let needed = timing::uniform_knot(robot, &full);
        if needed <= h {
            return Some((points, spans));
        }
        spans = ((spans as f32 * needed / h).ceil() as usize).max(spans + 1);
    }
    None
}

pub(super) fn solve(
    device: &Device,
    worlds: &Worlds,
    jobs: &mut [Job<'_>],
    deadline: Option<Instant>,
) -> Result<Vec<Result<Coordinated, Rejected>>> {
    if let [job] = jobs {
        return Ok(vec![fit_job(device, worlds, job, deadline)]);
    }
    device.in_turns(jobs, |_, job| Ok(fit_job(device, worlds, job, deadline)))
}

fn fit_job(
    device: &Device,
    worlds: &Worlds,
    job: &mut Job<'_>,
    deadline: Option<Instant>,
) -> Result<Coordinated, Rejected> {
    let robot = device.robot();
    let pins = crate::held::pinned(&job.problem.holding, &[]);
    let region = (!pins.is_empty()).then(|| crate::constraint::Region::new(robot, &pins));
    let ranges = job.joint_ranges();
    let mut checker =
        sweep::Sweep::new(device, worlds, job.problem.world, &ranges, region.as_ref())
            .ok_or(Rejected::Uncertified)?;
    let mut last_witness: Option<(Vec<usize>, f32, usize, sweep::WitnessPair)> = None;
    loop {
        if !job.direct && deadline.is_some_and(|d| Instant::now() >= d) {
            return Err(Rejected::Uncertified);
        }
        if !job.propose() {
            // Partial commitments can deadlock even when each entire route can run with the
            // others parked. Check that ordering once before reporting a conflict.
            let mut finish = 0usize;
            for (row, track) in job.starts.iter_mut().zip(&job.tracks) {
                row.clear();
                for leg in &track.legs {
                    let begin = finish.saturating_add(leg.dwell);
                    row.push(begin);
                    finish = begin.saturating_add(leg.spans);
                }
            }
            if finish >= 1 << 23 || finish as f32 * job.knot * 200. >= 1e8 {
                return Err(Rejected::Uncertified);
            }
            job.serial = true;
            last_witness = None;
        }
        let too_late = job.tracks.iter().enumerate().any(|(i, track)| {
            let rest = &track.legs[job.starts[i].len()..];
            let mut end = job.finish(i);
            for leg in rest {
                end = (end + leg.dwell).max(job.now) + leg.spans;
            }
            end as f32 * job.knot > job.incumbent
        });
        if too_late {
            return Err(Rejected::Uncertified);
        }
        // A departure only changes the spline from this knot on. A complete schedule always
        // gets a fresh certificate on its own clock, including any stretch for the joint limits.
        let from = if job.problem.schedule && !job.done() {
            job.now
        } else {
            0
        };
        let offset = from as f32 * job.knot;
        let mut curve = job.compose(from);
        // Recompute the interval on the assembled curve: subdivision rounds in f32, and
        // several moving joints can load a torque-limited link together.
        if job.done() {
            let h = timing::uniform_knot(robot, &curve.control_points);
            curve.knot_interval = curve.knot_interval.max(h);
            match topp::Torques::held(robot, &curve.control_points, None) {
                Ok(Some(load)) => {
                    curve.knot_interval = curve.knot_interval.max(load.uniform_knot())
                }
                Ok(None) => {}
                Err(_) => {
                    return Err(Rejected::Uncertified);
                }
            }
        }

        if !job.direct
            && !job.serial
            && job.tracks.len() > 1
            && let Some((ref group, at, old_now, pair)) = last_witness
            && *group == job.proposed
        {
            let dt = job.now.saturating_sub(old_now) as f32 * curve.knot_interval;
            let local = |time: f32| (time - offset).clamp(0.0, curve.duration());
            if checker.witness_collides(&curve, local(at), pair)
                || checker.witness_collides(&curve, local(at + dt), pair)
            {
                for &j in &job.proposed {
                    job.starts[j].pop();
                }
                continue;
            }
        }
        let swept = checker.check(&curve);
        let (why, immutable) = match swept {
            Ok(()) if job.done() => {
                return curve
                    .check(robot, None)
                    .map(|()| job.answer(curve))
                    .map_err(|_| Rejected::Uncertified);
            }
            Ok(()) => {
                last_witness = None;
                continue;
            }
            Err(sweep::Failure::Collision { time, contacts }) => {
                let time = time + offset;
                if !job.direct
                    && !job.serial
                    && let Some(wp) = checker.last_witness()
                {
                    last_witness = Some((job.proposed.clone(), time, job.now, wp));
                }
                let immutable = job.direct && (time == 0. || time == curve.duration());
                let at = job.progress(if curve.knot_interval > 0. {
                    time / curve.knot_interval
                } else {
                    0.
                });
                (
                    Rejected::Collision(Conflict { contacts, at, time }),
                    immutable,
                )
            }
            Err(sweep::Failure::Uncertified | sweep::Failure::Precision { .. }) => {
                last_witness = None;
                (Rejected::Uncertified, false)
            }
        };
        if job.serial || immutable || job.tracks.len() == 1 {
            return Err(why);
        }
        if job.direct {
            job.direct = false;
            last_witness = None;
            for starts in &mut job.starts {
                starts.clear();
            }
        } else {
            for &j in &job.proposed {
                job.starts[j].pop();
            }
        }
    }
}
