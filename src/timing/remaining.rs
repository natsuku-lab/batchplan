//! Retain the original clock on a subset of joints while a new path drives the others.

use std::sync::Arc;

use super::{JointState, Trajectory};
use crate::error::{Result, ensure_input};
use crate::{Robot, spline};

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub(crate) struct Remaining {
    pub(crate) source: Arc<Trajectory>,
    pub(crate) elapsed: f32,
    pub(crate) joints: Vec<usize>,
    pub(crate) delay: f32,
}

impl Remaining {
    pub(crate) fn duration(&self) -> f32 {
        let end = self.source.duration();
        let dt = end - self.elapsed;
        if self.elapsed + dt < end {
            dt.next_up()
        } else {
            dt
        }
    }

    pub(super) fn time(&self, t: f32) -> f32 {
        (t.max(0.) + self.elapsed).min(self.source.duration())
    }
    pub(super) fn validate(&self, robot: &Robot) -> Result<()> {
        ensure_input!(
            self.joints.iter().all(|&j| j < robot.dof()),
            "ongoing joint outside robot"
        );
        ensure_input!(
            self.elapsed.is_finite()
                && self.elapsed >= 0.
                && self.delay.is_finite()
                && self.delay >= 0.,
            "invalid ongoing time"
        );
        self.source.check_recording(robot)?;
        ensure_input!(
            self.elapsed <= self.source.duration(),
            "ongoing time exceeds the trajectory"
        );
        Ok(())
    }
}

impl Trajectory {
    // Merge the time-map knots on the common clock. Sampling each resulting interval keeps
    // the rate of the fastest active clock without oversampling a long wait.
    pub(crate) fn clock_knots(&self) -> Vec<f32> {
        let end = self.duration();
        let mut knots = vec![0., end];
        let mut source = self;
        let mut origin = 0_f64;
        loop {
            let delay = source.remaining.as_ref().map_or(0., |r| r.delay);
            for k in 0..=source.time_points.len() - 3 {
                let t =
                    (origin + f64::from(delay) + f64::from(k as f32 * source.knot_interval)) as f32;
                if t > 0. && t < end {
                    knots.push(t);
                }
            }
            let Some(r) = &source.remaining else {
                break;
            };
            origin -= f64::from(r.elapsed);
            source = &r.source;
        }
        knots.sort_unstable_by(f32::total_cmp);
        knots.dedup();
        knots
    }

    #[cfg(feature = "plan")]
    pub(crate) fn sampled_length(&self) -> f32 {
        let mut state = JointState::new(self.dof);
        let mut previous = self.start();
        let mut length = 0.;
        for interval in self.clock_knots().windows(2) {
            for k in 1..=8 {
                self.at(
                    interval[0] + (interval[1] - interval[0]) * (k as f32 / 8.),
                    &mut state,
                );
                length += crate::rrt::distance(&previous, &state.position);
                std::mem::swap(&mut previous, &mut state.position);
            }
        }
        length
    }

    // The scalar counterpart of at_native, evaluated only on overwritten joints. The same
    // blending order preserves even a source with a nonlinear time map and an off-knot offset.
    fn joint_at(&self, j: usize, t: f32) -> [f32; 3] {
        let t = if let Some(r) = &self.remaining {
            if r.joints.contains(&j) {
                return r.source.joint_at(j, r.time(t));
            }
            (t - r.delay).max(0.)
        } else {
            t
        };
        let (s, sd, sdd) = self.map_at(t);
        let spans = self.spans();
        let s = s.clamp(0., spans as f32);
        let span = (s as usize).min(spans - 1);
        let u = s - span as f32;
        let point = |i: usize| self.control_points[(span + i) * self.dof + j];
        let blend = |weights: [f32; 4]| (0..4).map(|i| weights[i] * point(i)).sum::<f32>();
        let mut pos = blend(spline::basis(u)).clamp(
            point(0).min(point(1)).min(point(2)).min(point(3)),
            point(0).max(point(1)).max(point(2)).max(point(3)),
        );
        let start = t <= 0. || self.knot_interval <= 0.;
        let end = if start && s <= 1e-3 {
            Some(0)
        } else if t >= self.native_duration() && s >= spans as f32 - 1e-3 {
            Some(spans)
        } else {
            None
        };
        if let Some(k) = end {
            let offset = k * self.dof;
            let first = &self.control_points[offset..offset + self.dof];
            if self.control_points[offset..offset + 3 * self.dof]
                .chunks_exact(self.dof)
                .all(|row| row == first)
            {
                pos = first[j];
            }
        }
        let v = blend(spline::basis_d1(u));
        [pos, v * sd, blend(spline::basis_d2(u)) * sd * sd + v * sdd]
    }

    pub(super) fn write_remaining(&self, t: f32, out: &mut JointState) {
        let r = self.remaining.as_ref().expect("a retained trajectory");
        self.at_native((t - r.delay).max(0.), out);
        let time = r.time(t);
        for &j in &r.joints {
            let [p, v, a] = r.source.joint_at(j, time);
            out.position[j] = p;
            out.velocity[j] = v;
            out.acceleration[j] = a;
        }
    }
}
