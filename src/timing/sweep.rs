//! Bounds on joint displacement over the composed trajectory.

use super::Trajectory;

impl Trajectory {
    pub(crate) fn joint_ranges(&self, out: &mut [(f64, f64)]) {
        for q in self.control_points.chunks_exact(self.dof) {
            for (range, &v) in out.iter_mut().zip(q) {
                range.0 = range.0.min(f64::from(v));
                range.1 = range.1.max(f64::from(v));
            }
        }
        if let Some(r) = &self.remaining {
            let mut held = vec![(f64::INFINITY, f64::NEG_INFINITY); self.dof];
            r.source.joint_ranges(&mut held);
            for &j in &r.joints {
                out[j] = held[j];
            }
        }
    }

    /// Range of the path parameter on a time interval. On each time-map span its derivative
    /// is a quadratic Bezier curve inside the hull of three first differences. This encloses
    /// reversals too, including those within the tolerance of a deserialized time map.
    fn parameter_range(&self, lo: f32, hi: f32) -> Option<(f64, f64)> {
        if hi <= 0. || lo >= self.native_duration() || self.knot_interval == 0. {
            return None;
        }
        let maps = self.time_points.len() - 3;
        let x = |t: f32| {
            if t >= self.native_duration() {
                maps as f64
            } else {
                f64::from((t / self.knot_interval).clamp(0., maps as f32))
            }
        };
        let (a, b) = (x(lo), x(hi));
        let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
        for k in (a as usize).min(maps - 1)..=(b as usize).min(maps - 1) {
            let l = (a - k as f64).max(0.);
            let r = (b - k as f64).min(1.);
            let p = |i: usize| f64::from(self.time_points[k + i]);
            let u = 0.5 * (l + r);
            let v = 1. - u;
            let value = (v * v * v * p(0)
                + (3. * u * u * u - 6. * u * u + 4.) * p(1)
                + (-3. * u * u * u + 3. * u * u + 3. * u + 1.) * p(2)
                + u * u * u * p(3))
                / 6.;
            let derivative = (0.5 * (p(2) - p(0)).abs())
                .max((p(2) - p(1)).abs())
                .max(0.5 * (p(3) - p(1)).abs());
            // Basis evaluation and four f32 products and sums on a unit span.
            let rounding =
                32. * f64::from(f32::EPSILON) * (0..4).map(|i| p(i).abs()).fold(0., f64::max);
            let radius = 0.5 * (r - l) * derivative + rounding;
            low = low.min(value - radius);
            high = high.max(value + radius);
        }
        Some((low.max(0.), high.min(self.spans() as f64)))
    }

    pub(crate) fn travel_bounds(&self, lo: f32, hi: f32, out: &mut [f64]) {
        let delay = self.remaining.as_ref().map_or(0., |r| r.delay);
        if let Some((a, b)) = self.parameter_range(lo - delay, hi - delay) {
            for span in (a as usize).min(self.spans() - 1)..=(b as usize).min(self.spans() - 1) {
                let width = (b.min(span as f64 + 1.) - a.max(span as f64)).max(0.);
                for (j, v) in out.iter_mut().enumerate() {
                    let p = |k: usize| f64::from(self.control_points[(span + k) * self.dof + j]);
                    let derivative = (0.5 * (p(2) - p(0)).abs())
                        .max((p(2) - p(1)).abs())
                        .max(0.5 * (p(3) - p(1)).abs());
                    if derivative > 0. {
                        *v += width * derivative
                            + 32.
                                * f64::from(f32::EPSILON)
                                * (0..4).map(|i| p(i).abs()).fold(0., f64::max);
                    }
                }
            }
        }
        if let Some(r) = &self.remaining {
            let mut held = vec![0.; self.dof];
            r.source.travel_bounds(r.time(lo), r.time(hi), &mut held);
            for &j in &r.joints {
                out[j] = held[j];
            }
        }
    }
}
