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

    pub(super) fn sample_interval(&self) -> f32 {
        let own = if self.knot_interval > 0. {
            self.knot_interval
        } else {
            f32::INFINITY
        };
        self.remaining
            .as_ref()
            .map_or(own, |r| own.min(r.source.sample_interval()))
    }
}
