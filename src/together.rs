//! Coordinating independent joint paths of one robot in a shared world.

mod ongoing;
mod sweep;
pub(crate) use ongoing::{check_ongoing, continue_plans};
#[cfg(test)]
mod tests;

use std::time::Instant;

use crate::error::{Result, ensure_input, input};
use crate::{
    Contact, Device, Held, Robot, Trajectory, WorldId, Worlds, held, spline, timing, topp,
};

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
}

impl Together {
    /// One step per participant, with no initial dwells, in the first world.
    #[must_use]
    fn new(paths: Vec<Vec<f32>>) -> Self {
        Self {
            world: WorldId(0),
            paths: paths
                .into_iter()
                .map(|path| vec![PathStep { path, dwell: 0.0 }])
                .collect(),
            holding: vec![],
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
struct Job<'a> {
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
    incumbent: f32,
}

impl<'a> Job<'a> {
    fn new(robot: &Robot, problem: &'a Together) -> Result<Self> {
        let n = robot.dof();
        ensure_input!(
            !problem.paths.is_empty(),
            "coordination needs at least one path"
        );
        let mut start = None;
        let mut owned = vec![false; n];
        let mut moving = Vec::new();
        let mut largest = 0.0f32;
        let mut max_dwell = 0.0f32;
        for (i, route) in problem.paths.iter().enumerate() {
            ensure_input!(!route.is_empty(), "coordination path {i} has no steps");
            let mut previous = None;
            let mut active = vec![false; n];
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
                largest = largest.max(timing::uniform_knot(robot, cp));
                max_dwell = max_dwell.max(step.dwell);
            }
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
        for (route, joints) in problem.paths.iter().zip(moving) {
            let mut legs = Vec::new();
            let mut ticks = Vec::new();
            let mut finish = 0usize;
            for step in route {
                let rate = timing::uniform_knot(robot, &step.path);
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
                    straight(robot, &step.path, &joints, knot).unwrap_or_else(|| {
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

    fn compose(&self) -> Trajectory {
        let n = self.start.len();
        let spans = (0..self.tracks.len())
            .map(|i| self.finish(i))
            .max()
            .unwrap_or(0)
            .max(4);
        let mut points = self.start.repeat(spans + 3);
        for (starts, track) in self.starts.iter().zip(&self.tracks) {
            let width = track.joints.len();
            if width == 0 {
                continue;
            }
            for (k, (&begin, leg)) in starts.iter().zip(&track.legs).enumerate() {
                // Three coincident control points on either side of a stop make the splice exact.
                let until = starts.get(k + 1).copied().unwrap_or(spans) + 3;
                for t in begin..until {
                    let base = (t - begin).min(leg.spans + 2) * width;
                    for (c, &j) in track.joints.iter().enumerate() {
                        points[t * n + j] = leg.points[base + c];
                    }
                }
            }
        }
        Trajectory {
            remaining: None,
            dof: n,
            control_points: points,
            knot_interval: self.knot,
            time_points: timing::linear(spans),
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

struct Trial {
    job: usize,
    curve: Trajectory,
    samples: std::ops::Range<usize>,
    first_span: usize,
    knots: Vec<usize>,
}

fn solve(
    device: &Device,
    worlds: &Worlds,
    jobs: &mut [Job<'_>],
    deadline: Option<Instant>,
) -> Result<Vec<Result<Coordinated, Rejected>>> {
    let robot = device.robot();
    let n = robot.dof();
    let mut answers = vec![None; jobs.len()];
    loop {
        let mut trials = Vec::new();
        let mut states = Vec::new();
        let mut ids = Vec::new();
        for (i, job) in jobs.iter_mut().enumerate() {
            if answers[i].is_some() {
                continue;
            }
            if !job.direct && deadline.is_some_and(|d| Instant::now() >= d) {
                answers[i] = Some(Err(Rejected::Uncertified));
                continue;
            }
            if !job.propose() {
                // Partial commitments can deadlock even when each entire route can run with the
                // others parked. Check that ordering once before reporting a conflict.
                let mut finish = 0usize;
                for (row, track) in job.starts.iter_mut().zip(&job.tracks) {
                    row.clear();
                    for leg in &track.legs {
                        let begin = finish
                            .checked_add(leg.dwell)
                            .ok_or_else(|| input!("schedule exceeds the time grid"))?;
                        row.push(begin);
                        finish = begin
                            .checked_add(leg.spans)
                            .ok_or_else(|| input!("schedule exceeds the time grid"))?;
                    }
                }
                ensure_input!(
                    finish < 1 << 23 && finish as f32 * job.knot * 200.0 < 1e8,
                    "serial schedule exceeds the trajectory sampling range"
                );
                job.serial = true;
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
                answers[i] = Some(Err(Rejected::Uncertified));
                continue;
            }
            let mut curve = job.compose();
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
                        answers[i] = Some(Err(Rejected::Uncertified));
                        continue;
                    }
                }
            }
            let mut knots = Vec::new();
            let lo = ids.len();
            let spans = curve.time_points.len() - 3;
            let first_span = if job.direct || job.done() { 0 } else { job.now };
            spline::checked_spans(
                &curve.control_points,
                n,
                first_span..spans,
                (curve.knot_interval * 200.0).ceil().max(1.0) as usize,
                0.02,
                &mut states,
                &mut knots,
            );
            if first_span == 0 {
                states[lo * n..(lo + 1) * n].copy_from_slice(&job.start);
            }
            knots.push(states.len() / n);
            states.extend_from_slice(&curve.control_points[curve.control_points.len() - n..]);
            ids.resize(states.len() / n, job.problem.world);
            trials.push(Trial {
                job: i,
                curve,
                samples: lo..ids.len(),
                first_span,
                knots,
            });
        }
        if trials.is_empty() {
            break;
        }
        let gaps = device.clearance(worlds, &ids, &states, &[])?;
        for Trial {
            job: i,
            curve,
            samples,
            first_span,
            knots,
        } in trials
        {
            let job = &mut jobs[i];
            // The two endpoints are immutable only on the complete, simultaneous first trial.
            let endpoints = [samples.start, samples.end - 1];
            let order = endpoints.into_iter().filter(|_| job.direct).chain(samples);
            let mut bad = None;
            let mut rejected = None;
            for k in order {
                let gap = &gaps[k];
                if gap.world.min(gap.self_collision) <= 1e-5 {
                    let contacts = device
                        .contacts(worlds, &ids[k..=k], &states[k * n..(k + 1) * n], 0.0, &[])?
                        .remove(0);
                    if !contacts.is_empty() {
                        bad = Some((k, contacts));
                        break;
                    }
                }
                let q = &states[k * n..(k + 1) * n];
                if job
                    .problem
                    .holding
                    .iter()
                    .any(|h| h.off_its_grasps(robot, q).is_some())
                {
                    rejected = Some((Rejected::Uncertified, false));
                    break;
                }
            }
            if let Some((k, contacts)) = bad {
                let span = knots.partition_point(|&first| first <= k) - 1;
                let u = knots.get(span + 1).map_or(0.0, |&end| {
                    (k - knots[span]) as f32 / (end - knots[span]) as f32
                });
                let conflict = Conflict {
                    contacts,
                    at: job.progress((span + first_span) as f32 + u),
                };
                rejected = Some((
                    Rejected::Collision(conflict),
                    job.direct && endpoints.contains(&k),
                ));
            } else if rejected.is_none() {
                match sweep::certify(device, worlds, job.problem.world, &curve) {
                    Ok(()) => {}
                    Err(sweep::Failure::Collision { time, contacts }) => {
                        let immutable = job.direct && (time == 0. || time == curve.duration());
                        let at = job.progress(if curve.knot_interval > 0. {
                            time / curve.knot_interval
                        } else {
                            0.
                        });
                        rejected =
                            Some((Rejected::Collision(Conflict { contacts, at }), immutable));
                    }
                    Err(sweep::Failure::Uncertified) => {
                        rejected = Some((Rejected::Uncertified, false))
                    }
                }
            }
            if let Some((why, immutable)) = rejected {
                if job.serial || immutable || job.tracks.len() == 1 {
                    answers[i] = Some(Err(why));
                } else if job.direct {
                    job.direct = false;
                    for starts in &mut job.starts {
                        starts.clear();
                    }
                } else {
                    for &j in &job.proposed {
                        job.starts[j].pop();
                    }
                }
            } else if job.done() {
                answers[i] = Some(if curve.check(robot, None).is_ok() {
                    Ok(job.answer(curve))
                } else {
                    Err(Rejected::Uncertified)
                });
            }
        }
    }
    Ok(answers
        .into_iter()
        .map(|a| a.expect("each finished search has an answer"))
        .collect())
}

/// The order search caches disjoint chains for three or more hands; two independently timed
/// tools need the same ownership test without enabling that search on a two-hand robot.
fn arms(robot: &Robot) -> Option<std::borrow::Cow<'_, [Vec<usize>]>> {
    if let Some(chains) = &robot.independent_arms {
        Some(std::borrow::Cow::Borrowed(chains))
    } else if robot.hands() == 2 && !robot.hands_share_joints() {
        Some(std::borrow::Cow::Owned(
            (0..2).map(|i| robot.hand_joints(crate::Hand(i))).collect(),
        ))
    } else {
        None
    }
}

pub(crate) fn time_plans(
    device: &Device,
    worlds: &Worlds,
    problems: &[crate::PlanProblem],
    result: &mut crate::PlanResult,
    deadline: Option<Instant>,
) -> Result<()> {
    let robot = device.robot();
    if robot.hands() < 2 {
        return Ok(());
    }
    let Some(chains) = arms(robot) else {
        return Ok(());
    };
    let n = robot.dof();
    let mut requests = Vec::new();
    let mut indexes = Vec::new();
    for (i, p) in problems.iter().enumerate() {
        if p.start_motion.is_some() || !p.constraints.is_empty() {
            continue;
        }
        if matches!(&p.goal,crate::Goal::Poses(g) if g.iter().flatten().count()<2) {
            continue;
        }
        let mut chains = chains.clone();
        for h in p.holding.iter().filter(|h| !h.also.is_empty()) {
            let tied: Vec<_> = std::iter::once(h.hand)
                .chain(h.also.iter().map(|g| g.hand))
                .flat_map(|h| robot.hand_joints(h))
                .collect();
            let mut chain = Vec::new();
            let groups = chains.to_mut();
            for g in groups.iter_mut() {
                if g.iter().any(|j| tied.contains(j)) {
                    chain.append(g);
                }
            }
            groups.retain(|g| !g.is_empty());
            groups.push(chain);
        }
        if chains.len() < 2 {
            continue;
        }
        for ix in i * result.seeds..(i + 1) * result.seeds {
            if !result.valid[ix] {
                continue;
            }
            let cp = &result.paths[ix];
            let first = &cp[..n];
            let last = &cp[cp.len() - n..];
            let active: Vec<_> = chains
                .iter()
                .filter(|chain| chain.iter().any(|&j| first[j] != last[j]))
                .collect();
            if active.len() < 2 {
                continue;
            }
            let mut covered = vec![false; n];
            let mut paths = Vec::new();
            for chain in active {
                let mut projected = first.repeat(cp.len() / n);
                for &j in chain {
                    covered[j] = true;
                    for (a, b) in projected.chunks_mut(n).zip(cp.chunks(n)) {
                        a[j] = b[j];
                    }
                }
                paths.push(projected);
            }
            if cp.chunks_exact(n).any(|q| {
                q.iter()
                    .enumerate()
                    .any(|(j, &v)| !covered[j] && v != first[j])
            }) {
                continue;
            }
            requests.push(Together {
                world: p.world,
                holding: p.holding.clone(),
                ..Together::new(paths)
            });
            indexes.push(ix);
        }
    }
    if requests.is_empty() {
        return Ok(());
    }
    result.timed.resize_with(result.paths.len(), || None);
    let holds: Vec<_> = requests.iter().map(|p| p.holding.as_slice()).collect();
    let groups = held::by_hold(device, worlds, &holds, |on, items| {
        let mut jobs = items
            .iter()
            .map(|&k| Job::new(on.robot(), &requests[k]))
            .collect::<Result<Vec<_>>>()?;
        let original: Vec<_> = items
            .iter()
            .map(|&k| {
                Trajectory::time(
                    on.robot(),
                    &result.paths[indexes[k]],
                    &crate::Timing::default(),
                )
            })
            .collect();
        for (job, previous) in jobs.iter_mut().zip(&original) {
            if let Ok(t) = previous {
                job.incumbent = t.duration();
            }
        }
        let answers = solve(on, worlds, &mut jobs, deadline)?;
        Ok(items
            .iter()
            .zip(answers)
            .zip(original)
            .map(|((&k, answer), original)| {
                let ix = indexes[k];
                let chosen = match (answer, original) {
                    (Ok(c), Ok(t)) if c.trajectory.duration() <= t.duration() => Ok(c.trajectory),
                    (_, Ok(t)) => sweep::certify(on, worlds, requests[k].world, &t).map(|()| t),
                    (Ok(c), Err(_)) => Ok(c.trajectory),
                    (Err(_), Err(_)) => Err(sweep::Failure::Uncertified),
                };
                (ix, chosen)
            })
            .collect::<Vec<_>>())
    })?;
    for (_, group) in groups {
        for (ix, answer) in group {
            match answer {
                Ok(t) => {
                    if let Ok(samples) = t.sample(200.) {
                        result.length[ix] = crate::shortcut::length(&samples.positions, n);
                    }
                    result.timed[ix] = Some(t);
                }
                Err(_) if problems[ix / result.seeds].ongoing.is_some() => {}
                Err(why) => {
                    result.valid[ix] = false;
                    let i = ix / result.seeds;
                    result.failures[i] = Some(ongoing::failure(robot, &problems[i], why));
                }
            }
        }
    }
    Ok(())
}
