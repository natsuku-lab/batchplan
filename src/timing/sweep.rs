//! Bounds on joint displacement over the composed trajectory.

use super::Trajectory;

/// On [l, r] the quadratic derivative of a cubic is inside the convex hull of its three
/// restricted Bezier controls. Restricting matters near a rest where two differences vanish.
fn derivative_bound(p: [f64; 4], l: f64, r: f64) -> f64 {
    let a = (p[2] - p[0]) * 0.5;
    let b = p[2] - p[1];
    let c = (p[3] - p[1]) * 0.5;
    let d = |u: f64| (1. - u) * ((1. - u) * a + u * b) + u * ((1. - u) * b + u * c);
    let first = d(l);
    let middle = first + (r - l) * ((1. - l) * (b - a) + l * (c - b));
    first.abs().max(middle.abs()).max(d(r).abs())
}

impl Trajectory {
    pub(crate) fn joint_ranges(&self, out: &mut [(f64, f64)]) {
        for q in self.control_points.chunks_exact(self.dof) {
            for (range, &v) in out.iter_mut().zip(q) {
                range.0 = range.0.min(f64::from(v));
                range.1 = range.1.max(f64::from(v));
            }
        }
        if let Some(r) = &self.remaining {
            for track in &r.tracks {
                for &j in &track.joints {
                    out[j] = (f64::INFINITY, f64::NEG_INFINITY);
                }
                for q in track.source.control_points.chunks_exact(track.source.dof) {
                    for &j in &track.joints {
                        let v = f64::from(q[j]);
                        out[j].0 = out[j].0.min(v);
                        out[j].1 = out[j].1.max(v);
                    }
                }
            }
            for &(j, pos) in &r.parked {
                let v = f64::from(pos);
                out[j] = (v, v);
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
            let derivative = derivative_bound([p(0), p(1), p(2), p(3)], l, r);
            // Basis evaluation and four f32 products and sums on a unit span.
            let rounding =
                32. * f64::from(f32::EPSILON) * (0..4).map(|i| p(i).abs()).fold(0., f64::max);
            let radius = 0.5 * (r - l) * derivative + rounding;
            low = low.min(value - radius);
            high = high.max(value + radius);
        }
        Some((low.max(0.), high.min(self.spans() as f64)))
    }

    fn native_travel_bounds_all(&self, lo: f32, hi: f32, out: &mut [f64]) {
        if let Some((a, b)) = self.parameter_range(lo, hi) {
            let spans = self.spans();
            for span in (a as usize).min(spans - 1)..=(b as usize).min(spans - 1) {
                let l = (a - span as f64).clamp(0., 1.);
                let r = (b - span as f64).clamp(0., 1.);
                for (j, v) in out.iter_mut().enumerate() {
                    let p = std::array::from_fn(|k| {
                        f64::from(self.control_points[(span + k) * self.dof + j])
                    });
                    let low = p.into_iter().fold(f64::INFINITY, f64::min);
                    let high = p.into_iter().fold(f64::NEG_INFINITY, f64::max);
                    if high > low {
                        let round = 32. * f64::from(f32::EPSILON) * low.abs().max(high.abs());
                        // at() clamps the rounded blend to this control hull.
                        *v += ((r - l) * derivative_bound(p, l, r) + round).min(high - low);
                    }
                }
            }
        }
    }

    fn native_travel_bounds_joints(&self, lo: f32, hi: f32, joints: &[usize], out: &mut [f64]) {
        for &j in joints {
            out[j] = 0.;
        }
        if let Some((a, b)) = self.parameter_range(lo, hi) {
            let spans = self.spans();
            for span in (a as usize).min(spans - 1)..=(b as usize).min(spans - 1) {
                let l = (a - span as f64).clamp(0., 1.);
                let r = (b - span as f64).clamp(0., 1.);
                for &j in joints {
                    let p = std::array::from_fn(|k| {
                        f64::from(self.control_points[(span + k) * self.dof + j])
                    });
                    let low = p.into_iter().fold(f64::INFINITY, f64::min);
                    let high = p.into_iter().fold(f64::NEG_INFINITY, f64::max);
                    if high > low {
                        let round = 32. * f64::from(f32::EPSILON) * low.abs().max(high.abs());
                        out[j] += ((r - l) * derivative_bound(p, l, r) + round).min(high - low);
                    }
                }
            }
        }
    }

    /// Upper bound on `|q_j(t) - q_j(mid)|` for every `t` in `[lo, hi]`, computed as
    /// `max(travel(lo, mid), travel(mid, hi))` without heap allocations.
    pub(crate) fn travel_from_mid(
        &self,
        lo: f32,
        mid: f32,
        hi: f32,
        out: &mut [f64],
        scratch: &mut [f64],
    ) {
        out.fill(0.);
        scratch.fill(0.);
        self.travel_bounds(lo, mid, out);
        self.travel_bounds(mid, hi, scratch);
        for (a, &b) in out.iter_mut().zip(scratch.iter()) {
            *a = a.max(b);
        }
    }

    pub(crate) fn travel_bounds(&self, lo: f32, hi: f32, out: &mut [f64]) {
        let delay = self.remaining.as_ref().map_or(0., |r| r.delay);
        self.native_travel_bounds_all(lo - delay, hi - delay, out);
        if let Some(r) = &self.remaining {
            let lo_pos = lo.max(0.);
            let hi_pos = hi.max(0.);
            for track in &r.tracks {
                // IEEE-754 addition is monotone, so [lo_pos + shift, hi_pos + shift] encloses
                // track.time(t) for every t in [lo, hi].
                track.source.native_travel_bounds_joints(
                    lo_pos + track.shift,
                    hi_pos + track.shift,
                    &track.joints,
                    out,
                );
            }
            for &(j, _) in &r.parked {
                out[j] = 0.;
            }
        }
    }
}
