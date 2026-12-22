//! Retain the original clock on a subset of joints while a new path drives the others.

use std::sync::Arc;

use super::{JointState, RANGE_SLACK, TimeMap, Trajectory, runs_forward};
use crate::error::{Result, ensure_input};
use crate::{Robot, spline};

/// The least time (s) between a brake's knots: ten times what [`super::clocks::Clocks`] takes for
/// one knot, so the check samples every span of every brake.
pub(super) const SHORTEST_KNOT: f32 = 1e-6;

/// One step of the way from a trajectory's clock back into a source's.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub(crate) enum Step {
    /// So many seconds later, or earlier where negative, but never before zero.
    Shift(f32),
    /// Slowed to rest by [`Trajectory::stop`].
    Brake(Arc<Brake>),
}

/// A clock that runs on until `after`, then slows to rest: from there its time is a time map from
/// seconds to seconds, whose last three points are equal.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub(crate) struct Brake {
    pub(crate) after: f32,
    pub(crate) knot: f32,
    pub(crate) points: Vec<f32>,
}

impl Brake {
    pub(super) fn map(&self) -> TimeMap<'_> {
        TimeMap {
            knot: self.knot,
            points: &self.points,
        }
    }

    /// When it comes to rest.
    pub(super) fn duration(&self) -> f32 {
        self.after + self.map().duration()
    }

    /// Where it is at `t`, with its first and second derivatives.
    fn at(&self, t: f32) -> (f32, f32, f32) {
        if t < self.after {
            return (t, 1., 0.);
        }
        if t >= self.duration() {
            return (self.map().at(f32::INFINITY).0, 0., 0.);
        }
        self.map().at(t - self.after)
    }

    #[cfg(feature = "plan")]
    /// Bounds on where it is over [lo, hi].
    fn range(&self, lo: f32, hi: f32) -> [f32; 2] {
        let least = if lo < self.after { lo } else { f32::INFINITY };
        let most = if hi < self.after { hi } else { 0. };
        if hi < self.after {
            return [least, most];
        }
        let map = self
            .map()
            .range((lo - self.after).next_down(), (hi - self.after).next_up());
        let [low, high] = match map {
            Some((low, high)) => [
                (low.max(0.) as f32).next_down().max(0.),
                (high.max(0.) as f32).next_up(),
            ],
            None => [self.at(lo).0, self.at(hi).0],
        };
        [least.min(low), most.max(high)]
    }

    /// When it gets to `value`: infinity where it stops short of it.
    fn inverse(&self, value: f64) -> f64 {
        let after = f64::from(self.after);
        match value < after {
            true => value,
            false => after + self.map().inverse(value),
        }
    }
}

impl Step {
    /// Where it takes `t`.
    fn at(&self, t: f32) -> f32 {
        match self {
            Self::Shift(by) => (t + by).max(0.),
            Self::Brake(brake) => brake.at(t).0.max(0.),
        }
    }
}

/// One still-moving native trajectory retained for a disjoint subset of joints.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub(crate) struct RetainedTrack {
    /// Native trajectory (`source.remaining.is_none()`).
    pub(crate) source: Arc<Trajectory>,
    /// The way from the owning trajectory's clock back into `source`'s native clock, in order,
    /// preserving the exact order of floating-point additions across handoffs. At most one trailing
    /// negative shift records a departure delay on `source`'s own joints.
    pub(crate) steps: Vec<Step>,
    /// Joints driven by `source`. Disjoint across all tracks and `parked`.
    pub(crate) joints: Vec<usize>,
}

impl RetainedTrack {
    /// When it comes to rest: at its source's end, or where a brake on the way there has stopped.
    pub(crate) fn duration(&self) -> f32 {
        if self.rests(0.) {
            return 0.;
        }
        if !self.rests(f32::MAX) {
            return f32::INFINITY;
        }
        // Invert the step chain in f64 for an exact starting guess, then verify on the actual f32
        // clock; fall back to bit-level binary search on non-negative f32s for edge cases.
        let end = f64::from(self.source.native_duration());
        let mut guess = self.inverse(self.steps.len(), end);
        for (k, step) in self.steps.iter().enumerate() {
            if let Step::Brake(brake) = step {
                guess = guess.min(self.inverse(k, f64::from(brake.duration())));
            }
        }
        let dt = (guess as f32).max(0.);
        if dt.is_finite() {
            if self.rests(dt) {
                if dt == 0. || !self.rests(dt.next_down()) {
                    return dt;
                }
            } else if dt < f32::MAX && self.rests(dt.next_up()) {
                return dt.next_up();
            }
        }
        let mut lo = 0.0f32.to_bits();
        let mut hi = f32::MAX.to_bits();
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.rests(f32::from_bits(mid)) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        f32::from_bits(lo)
    }

    #[inline]
    pub(super) fn time(&self, t: f32) -> f32 {
        self.unclamped_time(t)
            .clamp(0., self.source.native_duration())
    }

    fn unclamped_time(&self, t: f32) -> f32 {
        self.steps.iter().fold(t.max(0.), |t, step| step.at(t))
    }

    /// Whether it is at rest for good at `t`.
    fn rests(&self, t: f32) -> bool {
        let mut t = t.max(0.);
        for step in &self.steps {
            if let Step::Brake(brake) = step
                && t >= brake.duration()
            {
                return true;
            }
            t = step.at(t);
        }
        t >= self.source.native_duration()
    }

    /// The source's clock at `t`, and how fast it runs, with how fast that changes: 1 and 0 but
    /// where a brake slows it.
    fn clock(&self, t: f32) -> [f32; 3] {
        let mut clock = [t.max(0.), 1., 0.];
        for step in &self.steps {
            let [at, rate, bend] = clock;
            clock = match step {
                Step::Shift(_) => [step.at(at), rate, bend],
                Step::Brake(brake) => {
                    let (at, first, second) = brake.at(at);
                    let bend = second * rate * rate + first * bend;
                    [at.max(0.), first * rate, bend]
                }
            };
        }
        clock[0] = clock[0].clamp(0., self.source.native_duration());
        clock
    }

    #[cfg(feature = "plan")]
    /// The source's clock over [lo, hi]: from no later than its least there to no sooner than its
    /// greatest. A shift is monotone in f32; a brake's own rounding is not.
    pub(super) fn range(&self, lo: f32, hi: f32) -> [f32; 2] {
        let ends =
            self.steps
                .iter()
                .fold([lo, hi].map(|t| t.max(0.)), |[lo, hi], step| match step {
                    Step::Shift(_) => [step.at(lo), step.at(hi)],
                    Step::Brake(brake) => brake.range(lo, hi),
                });
        ends.map(|t| t.min(self.source.native_duration()))
    }

    /// When the first `through` steps lead to `target`: infinity where a brake stops short of it.
    fn inverse(&self, through: usize, target: f64) -> f64 {
        let back = |need: f64, step: &Step| match step {
            Step::Shift(by) => (need - f64::from(*by)).max(0.),
            Step::Brake(brake) => brake.inverse(need),
        };
        self.steps[..through].iter().rev().fold(target, back)
    }

    /// The knots of its brakes and of its source's time map, on the owning trajectory's clock.
    fn knots(&self) -> impl Iterator<Item = f64> + '_ {
        let brakes = self.steps.iter().enumerate().filter_map(|(k, step)| {
            let Step::Brake(brake) = step else {
                return None;
            };
            Some((k, brake.after, brake.map()))
        });
        let maps = brakes.chain([(self.steps.len(), 0., self.source.time_map())]);
        maps.flat_map(move |(through, after, map)| {
            (0..=map.spans())
                .map(move |k| self.inverse(through, f64::from(after + k as f32 * map.knot)))
        })
    }

    fn waits_at_start(&self) -> bool {
        let mut u = 0.0f32;
        for step in &self.steps {
            if let Step::Shift(by) = step
                && u + by < 0.
            {
                return true;
            }
            u = step.at(u);
        }
        false
    }

    /// Where its joints are at the start of the owning trajectory's clock, for one that rests there.
    fn park(&self, parked: &mut Vec<(usize, f32)>) {
        let mut position = vec![0.; self.source.dof];
        self.source
            .native_position_into(self.time(0.), &mut position);
        parked.extend(self.joints.iter().map(|&j| (j, position[j])));
    }
}

/// Flat depth-1 set of retained clocks and parked joints attached to a trajectory.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub(crate) struct Remaining {
    /// Still-moving native tracks retained from earlier clocks.
    pub(crate) tracks: Vec<RetainedTrack>,
    /// Held joints whose retained track already ended at or before `t = 0`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) parked: Vec<(usize, f32)>,
    /// Departure delay of the owning trajectory's own (non-retained) joints.
    pub(crate) delay: f32,
}

impl Remaining {
    #[cfg(all(test, feature = "plan"))]
    pub(crate) fn single(source: Arc<Trajectory>, joints: Vec<usize>, delay: f32) -> Self {
        Self {
            tracks: vec![RetainedTrack {
                source,
                steps: Vec::new(),
                joints,
            }],
            parked: Vec::new(),
            delay,
        }
    }

    /// Slows every clock.
    pub(super) fn brake(&mut self, brake: Brake) {
        let brake = Arc::new(brake);
        for track in &mut self.tracks {
            track.steps.insert(0, Step::Brake(Arc::clone(&brake)));
        }
    }

    /// Whether a brake slows any of its clocks.
    pub(super) fn slowed(&self) -> bool {
        let mut steps = self.tracks.iter().flat_map(|track| &track.steps);
        steps.any(|step| matches!(step, Step::Brake(_)))
    }

    pub(crate) fn duration(&self) -> f32 {
        self.tracks
            .iter()
            .map(RetainedTrack::duration)
            .fold(0.0f32, f32::max)
    }

    /// Flattens `source` shifted by `elapsed` on `hold` into `target.remaining`, dropping any
    /// retained track that has already come to rest by `t = 0`.
    pub(crate) fn attach(
        target: &mut Trajectory,
        source: &Trajectory,
        elapsed: f32,
        hold: &[usize],
    ) {
        let mut tracks = Vec::new();
        let mut parked = Vec::new();
        let mut delay = 0.;
        if let Some(existing) = target.remaining.take() {
            delay = existing.delay;
            for mut track in existing.tracks {
                track.joints.retain(|j| !hold.contains(j));
                if !track.joints.is_empty() {
                    tracks.push(track);
                }
            }
            for (j, pos) in existing.parked {
                if !hold.contains(&j) {
                    parked.push((j, pos));
                }
            }
        }
        // A track that rests from the start on is parked where it does.
        let mut keep = |track: RetainedTrack| match track.rests(0.) {
            true => track.park(&mut parked),
            false => tracks.push(track),
        };
        let mut resting = vec![];
        if let Some(sr) = &source.remaining {
            let mut per_track: Vec<Vec<usize>> = vec![Vec::new(); sr.tracks.len()];
            let mut own_joints = Vec::new();
            for &j in hold {
                if let Some(&(_, pos)) = sr.parked.iter().find(|&&(k, _)| k == j) {
                    resting.push((j, pos));
                } else if let Some(ti) = sr.tracks.iter().position(|tr| tr.joints.contains(&j)) {
                    per_track[ti].push(j);
                } else {
                    own_joints.push(j);
                }
            }
            for (tr, joints) in sr.tracks.iter().zip(per_track) {
                if joints.is_empty() {
                    continue;
                }
                let mut steps = Vec::with_capacity(tr.steps.len() + usize::from(elapsed != 0.));
                if elapsed != 0. {
                    steps.push(Step::Shift(elapsed));
                }
                steps.extend_from_slice(&tr.steps);
                keep(RetainedTrack {
                    source: Arc::clone(&tr.source),
                    steps,
                    joints,
                });
            }
            if !own_joints.is_empty() {
                let mut steps = Vec::with_capacity(2);
                if elapsed != 0. {
                    steps.push(Step::Shift(elapsed));
                }
                if sr.delay != 0. {
                    steps.push(Step::Shift(-sr.delay));
                }
                keep(RetainedTrack {
                    source: Arc::new(source.clone_native()),
                    steps,
                    joints: own_joints,
                });
            }
        } else if !hold.is_empty() {
            let steps = if elapsed != 0. {
                vec![Step::Shift(elapsed)]
            } else {
                Vec::new()
            };
            keep(RetainedTrack {
                source: Arc::new(source.clone_native()),
                steps,
                joints: hold.to_vec(),
            });
        }
        parked.append(&mut resting);
        target.remaining = Some(Box::new(Self {
            tracks,
            parked,
            delay,
        }));
    }

    #[cfg(feature = "plan")]
    /// Flattens `previous` (at `elapsed = 0`) on `owned` joints into `target.remaining`.
    pub(crate) fn merge_prior(target: &mut Trajectory, mut previous: Trajectory, owned: &[usize]) {
        let mut tracks = Vec::new();
        let mut parked = Vec::new();
        let mut own_joints = Vec::new();
        let mut keep = |track: RetainedTrack| match track.rests(0.) {
            true => track.park(&mut parked),
            false => tracks.push(track),
        };
        let mut resting = vec![];
        if let Some(prev_rem) = previous.remaining.take() {
            let mut per_track: Vec<Vec<usize>> = vec![Vec::new(); prev_rem.tracks.len()];
            for &j in owned {
                if let Some(&(_, pos)) = prev_rem.parked.iter().find(|&&(k, _)| k == j) {
                    resting.push((j, pos));
                } else if let Some(ti) =
                    prev_rem.tracks.iter().position(|tr| tr.joints.contains(&j))
                {
                    per_track[ti].push(j);
                } else {
                    own_joints.push(j);
                }
            }
            for (tr, joints) in prev_rem.tracks.into_iter().zip(per_track) {
                if joints.is_empty() {
                    continue;
                }
                keep(RetainedTrack { joints, ..tr });
            }
            if !own_joints.is_empty() {
                let steps = if prev_rem.delay != 0. {
                    vec![Step::Shift(-prev_rem.delay)]
                } else {
                    Vec::new()
                };
                keep(RetainedTrack {
                    source: Arc::new(previous),
                    steps,
                    joints: own_joints,
                });
            }
        } else if !owned.is_empty() {
            keep(RetainedTrack {
                source: Arc::new(previous),
                steps: Vec::new(),
                joints: owned.to_vec(),
            });
        }
        parked.append(&mut resting);
        target.remaining = Some(Box::new(Self {
            tracks,
            parked,
            delay: 0.,
        }));
    }

    pub(super) fn validate(&self, robot: &Robot, check_sources: bool) -> Result<()> {
        let dof = robot.dof();
        ensure_input!(
            self.delay.is_finite() && self.delay >= 0.,
            "invalid ongoing time"
        );
        let mut seen = vec![false; dof];
        for track in &self.tracks {
            ensure_input!(
                track.source.remaining.is_none(),
                "nested ongoing trajectory track"
            );
            ensure_input!(
                track.joints.iter().all(|&j| j < dof),
                "ongoing joint outside robot"
            );
            for &j in &track.joints {
                ensure_input!(!seen[j], "duplicate ongoing joint {j}");
                seen[j] = true;
            }
            for (k, step) in track.steps.iter().enumerate() {
                let valid = match step {
                    Step::Shift(by) => by.is_finite() && (*by >= 0. || k + 1 == track.steps.len()),
                    Step::Brake(brake) => {
                        let (points, last) = (&brake.points, brake.points.len().saturating_sub(3));
                        brake.after >= 0.
                            && brake.knot >= SHORTEST_KNOT
                            && points.len() >= 4
                            && points.iter().all(|p| p.is_finite())
                            && points[last..].iter().all(|&p| p == points[last])
                            && runs_forward(points)
                            && (brake.map().at(0.).0 - brake.after).abs()
                                <= 1e-5 * (1. + brake.after)
                            && brake.duration().is_finite()
                    }
                };
                ensure_input!(valid, "invalid ongoing time");
            }
            if check_sources {
                track.source.check_recording(robot)?;
            }
            ensure_input!(
                track.unclamped_time(0.) <= track.source.native_duration(),
                "ongoing time exceeds the trajectory"
            );
            if track.waits_at_start() {
                let cp = &track.source.control_points;
                ensure_input!(
                    (0..3).all(|i| cp[i * dof..(i + 1) * dof] == cp[..dof]),
                    "delayed ongoing track must start at rest"
                );
            }
            ensure_input!(
                track.duration().is_finite(),
                "overlapping motion exceeds the clock range"
            );
        }
        for &(j, pos) in &self.parked {
            ensure_input!(j < dof, "ongoing joint outside robot");
            ensure_input!(!seen[j], "duplicate ongoing joint {j}");
            seen[j] = true;
            ensure_input!(pos.is_finite(), "parked ongoing joint must be finite");
            let [lo, hi] = robot.bounds(j);
            ensure_input!(
                pos >= lo - RANGE_SLACK && pos <= hi + RANGE_SLACK,
                "parked ongoing joint {j} leaves its range [{lo}, {hi}]"
            );
        }
        Ok(())
    }
}

impl Trajectory {
    fn clone_native(&self) -> Self {
        Self {
            dof: self.dof,
            control_points: self.control_points.clone(),
            knot_interval: self.knot_interval,
            time_points: self.time_points.clone(),
            remaining: None,
        }
    }

    // Merge the time-map knots on the common clock. Sampling each resulting interval keeps
    // the rate of the fastest active clock without oversampling a long wait.
    pub(crate) fn clock_knots(&self) -> Vec<f32> {
        let end = self.duration();
        let mut knots = vec![0., end];
        let delay = self.remaining.as_ref().map_or(0., |r| r.delay);
        for k in 0..=self.time_points.len() - 3 {
            let t = (f64::from(delay) + f64::from(k as f32 * self.knot_interval)) as f32;
            if t > 0. && t < end {
                knots.push(t);
            }
        }
        if let Some(r) = &self.remaining {
            let all = r.tracks.iter().flat_map(RetainedTrack::knots);
            knots.extend(all.map(|t| t as f32).filter(|&t| t > 0. && t < end));
        }
        knots.sort_unstable_by(f32::total_cmp);
        knots.dedup();
        knots
    }

    /// Evaluates only `position` at `t` into `out` (length `self.dof`), bit-identical to
    /// `Trajectory::at(t)`'s position without computing velocity or acceleration.
    pub(crate) fn position_into(&self, t: f32, out: &mut [f32]) {
        if let Some(r) = &self.remaining {
            self.native_position_into((t - r.delay).max(0.), out);
            for track in &r.tracks {
                track
                    .source
                    .native_joints_position_into(track.time(t), &track.joints, out);
            }
            for &(j, pos) in &r.parked {
                out[j] = pos;
            }
        } else {
            self.native_position_into(t, out);
        }
    }

    pub(super) fn native_position_into(&self, t: f32, out: &mut [f32]) {
        let n = self.dof;
        let (h, maps) = (self.knot_interval, self.time_points.len() - 3);
        let x = if h <= 0.0 || t <= 0.0 {
            0.0
        } else if t >= self.native_duration() {
            maps as f32
        } else {
            (t / h).min(maps as f32)
        };
        let m = (x as usize).min(maps - 1);
        let u = x - m as f32;
        let tp = &self.time_points;
        let w = spline::basis(u);
        let s = (0..4).map(|i| w[i] * tp[m + i]).sum::<f32>();
        let spans = self.spans();
        let s = s.clamp(0.0, spans as f32);
        let span = (s as usize).min(spans - 1);
        let v = s - span as f32;
        let cp = &self.control_points;
        spline::blend(cp, n, span, spline::basis(v), out);
        for (j, p) in out.iter_mut().enumerate().take(n) {
            let c = |i: usize| cp[(span + i) * n + j];
            let lo = c(0).min(c(1)).min(c(2).min(c(3)));
            let hi = c(0).max(c(1)).max(c(2).max(c(3)));
            if lo <= hi {
                *p = p.clamp(lo, hi);
            }
        }
        let end = if (h <= 0.0 || t <= 0.0) && s <= 1e-3 {
            Some(0)
        } else if t >= self.native_duration() && s >= spans as f32 - 1e-3 {
            Some(cp.len() / n - 3)
        } else {
            None
        };
        if let Some(e) = end
            && (e..e + 3).all(|i| cp[i * n..(i + 1) * n] == cp[e * n..(e + 1) * n])
        {
            out[..n].copy_from_slice(&cp[e * n..(e + 1) * n]);
        }
    }

    fn native_joints_position_into(&self, t: f32, joints: &[usize], out: &mut [f32]) {
        let n = self.dof;
        let (h, maps) = (self.knot_interval, self.time_points.len() - 3);
        let x = if h <= 0.0 || t <= 0.0 {
            0.0
        } else if t >= self.native_duration() {
            maps as f32
        } else {
            (t / h).min(maps as f32)
        };
        let m = (x as usize).min(maps - 1);
        let u = x - m as f32;
        let tp = &self.time_points;
        let wm = spline::basis(u);
        let s = (0..4).map(|i| wm[i] * tp[m + i]).sum::<f32>();
        let spans = self.spans();
        let s = s.clamp(0.0, spans as f32);
        let span = (s as usize).min(spans - 1);
        let v = s - span as f32;
        let cp = &self.control_points;
        let end = if (h <= 0.0 || t <= 0.0) && s <= 1e-3 {
            Some(0)
        } else if t >= self.native_duration() && s >= spans as f32 - 1e-3 {
            Some(spans)
        } else {
            None
        };
        if let Some(k) = end {
            let offset = k * n;
            let first = &cp[offset..offset + n];
            if cp[offset..offset + 3 * n]
                .chunks_exact(n)
                .all(|row| row == first)
            {
                for &j in joints {
                    out[j] = first[j];
                }
                return;
            }
        }
        let w0 = spline::basis(v);
        for &j in joints {
            let point = |i: usize| cp[(span + i) * n + j];
            let p0 = point(0);
            let p1 = point(1);
            let p2 = point(2);
            let p3 = point(3);
            let pos = w0[0] * p0 + w0[1] * p1 + w0[2] * p2 + w0[3] * p3;
            let lo = p0.min(p1).min(p2.min(p3));
            let hi = p0.max(p1).max(p2.max(p3));
            out[j] = if lo <= hi { pos.clamp(lo, hi) } else { pos };
        }
    }

    /// The state of `joints` at `t` of this trajectory's own clock, which itself runs at `rate` and
    /// changes that by `bend`.
    fn native_joints_at_into(
        &self,
        [t, rate, bend]: [f32; 3],
        joints: &[usize],
        out: &mut JointState,
    ) {
        let n = self.dof;
        let (s, sd, sdd) = self.map_at(t);
        let spans = self.spans();
        let s = s.clamp(0., spans as f32);
        let span = (s as usize).min(spans - 1);
        let u = s - span as f32;
        let cp = &self.control_points;
        let w0 = spline::basis(u);
        let start = t <= 0. || self.knot_interval <= 0.;
        let end = if start && s <= 1e-3 {
            Some(0)
        } else if t >= self.native_duration() && s >= spans as f32 - 1e-3 {
            Some(spans)
        } else {
            None
        };
        let exact_end = end.and_then(|k| {
            let offset = k * n;
            let first = &cp[offset..offset + n];
            cp[offset..offset + 3 * n]
                .chunks_exact(n)
                .all(|row| row == first)
                .then_some(first)
        });
        let rates = spline::Rates::at(u);
        for &j in joints {
            let p0 = cp[span * n + j];
            let p1 = cp[(span + 1) * n + j];
            let p2 = cp[(span + 2) * n + j];
            let p3 = cp[(span + 3) * n + j];
            let pos = if let Some(first) = exact_end {
                first[j]
            } else {
                let raw = w0[0] * p0 + w0[1] * p1 + w0[2] * p2 + w0[3] * p3;
                let lo = p0.min(p1).min(p2.min(p3));
                let hi = p0.max(p1).max(p2.max(p3));
                if lo <= hi { raw.clamp(lo, hi) } else { raw }
            };
            let [v, a] = rates.of([p0, p1, p2, p3]);
            out.position[j] = pos;
            let (velocity, acceleration) = (v * sd, a * sd * sd + v * sdd);
            out.velocity[j] = velocity * rate;
            out.acceleration[j] = acceleration * rate * rate + velocity * bend;
        }
    }

    pub(super) fn write_remaining(&self, t: f32, out: &mut JointState) {
        let r = self.remaining.as_ref().expect("a retained trajectory");
        self.at_native((t - r.delay).max(0.), out);
        for track in &r.tracks {
            track
                .source
                .native_joints_at_into(track.clock(t), &track.joints, out);
        }
        for &(j, pos) in &r.parked {
            out.position[j] = pos;
            out.velocity[j] = 0.;
            out.acceleration[j] = 0.;
        }
    }
}
