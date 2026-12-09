//! Retain the original clock on a subset of joints while a new path drives the others.

use std::sync::Arc;

use super::{JointState, RANGE_SLACK, Trajectory};
use crate::error::{Result, ensure_input};
use crate::{Robot, spline};

/// One still-moving native trajectory retained for a disjoint subset of joints.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub(crate) struct RetainedTrack {
    /// Native trajectory (`source.remaining.is_none()`).
    pub(crate) source: Arc<Trajectory>,
    /// Clock shifts applied in order from the owning trajectory's clock back into `source`'s
    /// native clock (`u = (u + step).max(0.)`), preserving the exact order of floating-point
    /// additions across handoffs. Non-negative elapsed offsets come first; at most one trailing
    /// negative step records a departure delay on `source`'s own joints.
    pub(crate) steps: Vec<f32>,
    /// Joints driven by `source`. Disjoint across all tracks and `parked`.
    pub(crate) joints: Vec<usize>,
}

fn eval_steps(steps: &[f32], t: f32) -> f32 {
    let mut u = if t <= 0. { 0. } else { t };
    for &step in steps {
        u = (u + step).max(0.);
    }
    u
}

impl RetainedTrack {
    pub(crate) fn duration(&self) -> f32 {
        let end = self.source.native_duration();
        if self.time(0.) >= end {
            return 0.;
        }
        if self.time(f32::MAX) < end {
            return f32::INFINITY;
        }
        // Invert the step chain in f64 for an exact starting guess, then verify on the actual f32
        // clock; fall back to bit-level binary search on non-negative f32s for edge cases.
        let dt = (self.inverse_time(end) as f32).max(0.);
        if dt.is_finite() {
            if self.time(dt) >= end {
                if dt == 0. || self.time(dt.next_down()) < end {
                    return dt;
                }
            } else if dt < f32::MAX && self.time(dt.next_up()) >= end {
                return dt.next_up();
            }
        }
        let mut lo = 0.0f32.to_bits();
        let mut hi = f32::MAX.to_bits();
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.time(f32::from_bits(mid)) >= end {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        f32::from_bits(lo)
    }

    #[inline]
    pub(super) fn time(&self, t: f32) -> f32 {
        eval_steps(&self.steps, t).clamp(0., self.source.native_duration())
    }

    fn unclamped_time(&self, t: f32) -> f32 {
        eval_steps(&self.steps, t)
    }

    fn inverse_time(&self, target: f32) -> f64 {
        let mut need = f64::from(target);
        for &step in self.steps.iter().rev() {
            need = (need - f64::from(step)).max(0.);
        }
        need
    }

    fn waits_at_start(&self) -> bool {
        let mut u = 0.0f32;
        for &step in &self.steps {
            let next = u + step;
            if next < 0. {
                return true;
            }
            u = next;
        }
        false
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

    pub(crate) fn duration(&self) -> f32 {
        self.tracks
            .iter()
            .map(RetainedTrack::duration)
            .fold(0.0f32, f32::max)
    }

    #[cfg(feature = "plan")]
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
        if let Some(sr) = &source.remaining {
            let mut per_track: Vec<Vec<usize>> = vec![Vec::new(); sr.tracks.len()];
            let mut own_joints = Vec::new();
            for &j in hold {
                if let Some(&(_, pos)) = sr.parked.iter().find(|&&(k, _)| k == j) {
                    parked.push((j, pos));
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
                    steps.push(elapsed);
                }
                steps.extend_from_slice(&tr.steps);
                if eval_steps(&steps, 0.) >= tr.source.native_duration() {
                    for j in joints {
                        parked.push((j, tr.source.native_end_joint(j)));
                    }
                } else {
                    tracks.push(RetainedTrack {
                        source: Arc::clone(&tr.source),
                        steps,
                        joints,
                    });
                }
            }
            if !own_joints.is_empty() {
                let mut steps = Vec::with_capacity(2);
                if elapsed != 0. {
                    steps.push(elapsed);
                }
                if sr.delay != 0. {
                    steps.push(-sr.delay);
                }
                if eval_steps(&steps, 0.) >= source.native_duration() {
                    for j in own_joints {
                        parked.push((j, source.native_end_joint(j)));
                    }
                } else {
                    tracks.push(RetainedTrack {
                        source: Arc::new(source.clone_native()),
                        steps,
                        joints: own_joints,
                    });
                }
            }
        } else if !hold.is_empty() {
            if elapsed >= source.native_duration() {
                for &j in hold {
                    parked.push((j, source.native_end_joint(j)));
                }
            } else {
                let steps = if elapsed != 0. {
                    vec![elapsed]
                } else {
                    Vec::new()
                };
                tracks.push(RetainedTrack {
                    source: Arc::new(source.clone_native()),
                    steps,
                    joints: hold.to_vec(),
                });
            }
        }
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
        if let Some(prev_rem) = previous.remaining.take() {
            let mut per_track: Vec<Vec<usize>> = vec![Vec::new(); prev_rem.tracks.len()];
            for &j in owned {
                if let Some(&(_, pos)) = prev_rem.parked.iter().find(|&&(k, _)| k == j) {
                    parked.push((j, pos));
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
                if tr.unclamped_time(0.) >= tr.source.native_duration() {
                    for j in joints {
                        parked.push((j, tr.source.native_end_joint(j)));
                    }
                } else {
                    tracks.push(RetainedTrack {
                        source: tr.source,
                        steps: tr.steps,
                        joints,
                    });
                }
            }
            if !own_joints.is_empty() {
                let steps = if prev_rem.delay != 0. {
                    vec![-prev_rem.delay]
                } else {
                    Vec::new()
                };
                if eval_steps(&steps, 0.) >= previous.native_duration() {
                    for j in own_joints {
                        parked.push((j, previous.native_end_joint(j)));
                    }
                } else {
                    tracks.push(RetainedTrack {
                        source: Arc::new(previous),
                        steps,
                        joints: own_joints,
                    });
                }
            }
        } else if !owned.is_empty() {
            if previous.native_duration() <= 0. {
                for &j in owned {
                    parked.push((j, previous.native_end_joint(j)));
                }
            } else {
                tracks.push(RetainedTrack {
                    source: Arc::new(previous),
                    steps: Vec::new(),
                    joints: owned.to_vec(),
                });
            }
        }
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
            for (k, &step) in track.steps.iter().enumerate() {
                ensure_input!(step.is_finite(), "invalid ongoing time");
                ensure_input!(
                    step >= 0. || k + 1 == track.steps.len(),
                    "invalid ongoing time"
                );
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
    #[cfg(feature = "plan")]
    fn clone_native(&self) -> Self {
        Self {
            dof: self.dof,
            control_points: self.control_points.clone(),
            knot_interval: self.knot_interval,
            time_points: self.time_points.clone(),
            remaining: None,
        }
    }

    #[cfg(feature = "plan")]
    fn native_end_joint(&self, j: usize) -> f32 {
        let mut pos = vec![0.; self.dof];
        self.native_position_into(self.native_duration(), &mut pos);
        pos[j]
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
            for track in &r.tracks {
                let src = &track.source;
                for k in 0..=src.time_points.len() - 3 {
                    let t = track.inverse_time(k as f32 * src.knot_interval) as f32;
                    if t > 0. && t < end {
                        knots.push(t);
                    }
                }
            }
        }
        knots.sort_unstable_by(f32::total_cmp);
        knots.dedup();
        knots
    }

    #[cfg(feature = "plan")]
    pub(crate) fn sampled_length(&self) -> f32 {
        let end = self.duration();
        if end <= 0. {
            return 0.;
        }
        let mut previous = vec![0.; self.dof];
        let mut current = vec![0.; self.dof];
        self.position_into(0., &mut previous);
        let mut length = 0.;
        if self.remaining.is_none() {
            let steps = (end / 0.025).ceil().clamp(8., 256.) as usize;
            let inv = end / steps as f32;
            for k in 1..=steps {
                let t = if k == steps { end } else { k as f32 * inv };
                self.position_into(t, &mut current);
                length += crate::rrt::distance(&previous, &current);
                std::mem::swap(&mut previous, &mut current);
            }
            return length;
        }
        for interval in self.clock_knots().windows(2) {
            let dt = interval[1] - interval[0];
            let sub = ((dt / 0.04).ceil() as usize).clamp(1, 8);
            for k in 1..=sub {
                let t = if k == sub {
                    interval[1]
                } else {
                    interval[0] + dt * (k as f32 / sub as f32)
                };
                self.position_into(t, &mut current);
                length += crate::rrt::distance(&previous, &current);
                std::mem::swap(&mut previous, &mut current);
            }
        }
        length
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

    fn native_joints_at_into(&self, t: f32, joints: &[usize], out: &mut JointState) {
        let n = self.dof;
        let (s, sd, sdd) = self.map_at(t);
        let spans = self.spans();
        let s = s.clamp(0., spans as f32);
        let span = (s as usize).min(spans - 1);
        let u = s - span as f32;
        let cp = &self.control_points;
        let w0 = spline::basis(u);
        let w1 = spline::basis_d1(u);
        let w2 = spline::basis_d2(u);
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
            let v = w1[0] * p0 + w1[1] * p1 + w1[2] * p2 + w1[3] * p3;
            let a = w2[0] * p0 + w2[1] * p1 + w2[2] * p2 + w2[3] * p3;
            out.position[j] = pos;
            out.velocity[j] = v * sd;
            out.acceleration[j] = a * sd * sd + v * sdd;
        }
    }

    pub(super) fn write_remaining(&self, t: f32, out: &mut JointState) {
        let r = self.remaining.as_ref().expect("a retained trajectory");
        self.at_native((t - r.delay).max(0.), out);
        for track in &r.tracks {
            track
                .source
                .native_joints_at_into(track.time(t), &track.joints, out);
        }
        for &(j, pos) in &r.parked {
            out.position[j] = pos;
            out.velocity[j] = 0.;
            out.acceleration[j] = 0.;
        }
    }
}
