#![cfg_attr(
    not(feature = "plan"),
    expect(
        dead_code,
        reason = "path sampling and splitting helpers are used under `plan`"
    )
)]
//! Uniform cubic B-splines, the shape of every planned path. Span `k` of a spline blends control
//! points `k..k + 4`; a path's first three and last three control points are equal, so it starts
//! and ends at rest. `basis` in kernels.wgsl mirrors `basis`.

/// Weights of the four control points of a span for the position at `u` in [0, 1].
#[inline]
pub(crate) fn basis(u: f32) -> [f32; 4] {
    let (u2, u3, v) = (u * u, u * u * u, 1.0 - u);
    [
        v * v * v / 6.0,
        (3.0 * u3 - 6.0 * u2 + 4.0) / 6.0,
        (-3.0 * u3 + 3.0 * u2 + 3.0 * u + 1.0) / 6.0,
        u3 / 6.0,
    ]
}

/// Weights for the first derivative with respect to `u`.
#[inline]
pub(crate) fn basis_d1(u: f32) -> [f32; 4] {
    let v = 1.0 - u;
    [
        -0.5 * v * v,
        0.5 * (3.0 * u * u - 4.0 * u),
        0.5 * (-3.0 * u * u + 2.0 * u + 1.0),
        0.5 * u * u,
    ]
}

/// Weights for the second derivative with respect to `u`.
#[inline]
pub(crate) fn basis_d2(u: f32) -> [f32; 4] {
    [1.0 - u, 3.0 * u - 2.0, 1.0 - 3.0 * u, u]
}

/// The first two derivatives with respect to `u` at one place of a span, from the differences
/// between its points, which are exact in f32 where the points lie close: from [`basis_d1`] and
/// [`basis_d2`] on the points themselves, the rounding of points of 1 rad 10 ms apart is 1e-3
/// rad/s².
#[derive(Clone, Copy)]
pub(crate) struct Rates {
    first: [f32; 3],
    second: [f32; 2],
}

impl Rates {
    #[inline]
    pub(crate) fn at(u: f32) -> Self {
        let v = 1.0 - u;
        Self {
            first: [0.5 * v * v, 0.5 + u * v, 0.5 * u * u],
            second: [v, u],
        }
    }

    /// Those of the span of points `p`.
    #[inline]
    pub(crate) fn of(self, p: [f32; 4]) -> [f32; 2] {
        let d = [p[1] - p[0], p[2] - p[1], p[3] - p[2]];
        [
            self.first[0] * d[0] + self.first[1] * d[1] + self.first[2] * d[2],
            self.second[0] * (d[1] - d[0]) + self.second[1] * (d[2] - d[1]),
        ]
    }
}

/// Weights for the third derivative, constant along a span.
pub(crate) const BASIS_D3: [f32; 4] = [-1.0, 3.0, -3.0, 1.0];

/// Where along span `s` (of `per_span`) collision is sampled during optimization.
#[inline]
pub(crate) fn sample_u(s: usize, per_span: usize) -> f32 {
    (s as f32 + 0.5) / per_span as f32
}

/// `Σ weights[i] * cp[span + i]` into `out`, for control points `cp` (`[points, dof]`).
#[inline]
pub(crate) fn blend(cp: &[f32], dof: usize, span: usize, weights: [f32; 4], out: &mut [f32]) {
    for (j, o) in out.iter_mut().enumerate().take(dof) {
        *o = (0..4).map(|i| weights[i] * cp[(span + i) * dof + j]).sum();
    }
}

/// Each joint's position, velocity and acceleration at `u` of the span `cp` starts with, which goes
/// by at `rate` and changes that by `bend`. The spline lies between the least and greatest of the
/// four points it blends, which rounding can leave: past a joint limit the points touch. Points
/// that are all NaN leave the position NaN. The outputs are arguments of their own, which tells the
/// compiler that they do not overlap: as slices of one struct's vectors, sixteen codegen units
/// left the loop scalar, and 14 joints took 1.9 times as long on an M4 Pro.
pub(crate) fn state(
    cp: &[f32],
    u: f32,
    [rate, bend]: [f32; 2],
    position: &mut [f32],
    velocity: &mut [f32],
    acceleration: &mut [f32],
) {
    let n = position.len();
    let (basis, rates) = (basis(u), Rates::at(u));
    let rows = [0, 1, 2, 3].map(|i| &cp[i * n..][..n]);
    let (velocity, acceleration) = (&mut velocity[..n], &mut acceleration[..n]);
    for j in 0..n {
        let p = rows.map(|row| row[j]);
        let at = basis[0] * p[0] + basis[1] * p[1] + basis[2] * p[2] + basis[3] * p[3];
        let lo = p[0].min(p[1]).min(p[2].min(p[3]));
        let hi = p[0].max(p[1]).max(p[2].max(p[3]));
        position[j] = if lo <= hi { at.clamp(lo, hi) } else { at };
        let [first, second] = rates.of(p);
        velocity[j] = first * rate;
        acceleration[j] = second * rate * rate + first * bend;
    }
}

/// The spline at `per_span` evenly spaced points of every span plus its exact end, written into
/// `out`, which holds `[(points - 3) * per_span + 1, dof]`.
#[cfg(test)]
pub(crate) fn dense(cp: &[f32], dof: usize, per_span: usize, out: &mut [f32]) {
    let spans = cp.len() / dof - 3;
    for span in 0..spans {
        for s in 0..per_span {
            let row = (span * per_span + s) * dof;
            blend(
                cp,
                dof,
                span,
                basis(s as f32 / per_span as f32),
                &mut out[row..row + dof],
            );
        }
    }
    out[spans * per_span * dof..].copy_from_slice(&cp[cp.len() - dof..]);
}

/// The spline sampled for a collision check: every span at `per_span` evenly spaced points, or at
/// more where it moves farther, so neighbouring samples lie at most `spacing` apart (joint-space
/// distance), as edges are checked; then its exact end. `starts` gets the index of each span's
/// first sample, then the end's.
pub(crate) fn checked(
    cp: &[f32],
    dof: usize,
    per_span: usize,
    spacing: f32,
    out: &mut Vec<f32>,
    starts: &mut Vec<usize>,
) {
    out.clear();
    starts.clear();
    checked_spans(
        cp,
        dof,
        0..cp.len() / dof - 3,
        per_span,
        spacing,
        out,
        starts,
    );
    starts.push(out.len() / dof);
    out.extend_from_slice(&cp[cp.len() - dof..]);
}

/// The moving sections of a spline. Four equal control points make a constant span whose first
/// three points end one section and whose last three start the next. A dwell contributes exactly
/// zero length, however many knots it occupies.
pub(crate) fn moving_sections(cp: &[f32], dof: usize) -> impl Iterator<Item = &[f32]> {
    let spans = cp.len() / dof - 3;
    let rests =
        (0..spans).filter(move |&s| cp[s * dof..(s + 3) * dof] == cp[(s + 1) * dof..(s + 4) * dof]);
    let mut start = 0;
    rests.chain(std::iter::once(spans)).filter_map(move |end| {
        let from = start;
        start = end + 1;
        (from < end).then(|| &cp[from * dof..(end + 3) * dof])
    })
}

/// Spans `spans` of the spline sampled as [`checked`] samples them, appended to `out`, with each
/// span's first sample's index appended to `starts`. The end of the last is left out.
pub(crate) fn checked_spans(
    cp: &[f32],
    dof: usize,
    spans: std::ops::Range<usize>,
    per_span: usize,
    spacing: f32,
    out: &mut Vec<f32>,
    starts: &mut Vec<usize>,
) {
    let gap = |a: usize, b: usize| {
        (0..dof)
            .map(|j| (cp[b * dof + j] - cp[a * dof + j]).powi(2))
            .sum::<f32>()
            .sqrt()
    };
    for span in spans {
        // A span moves at most three times its Bezier control polygon's longest edge per unit of
        // its parameter: |P2 - P0| / 2, |P2 - P1| or |P3 - P1| / 2.
        let speed = (0.5 * gap(span, span + 2))
            .max(gap(span + 1, span + 2))
            .max(0.5 * gap(span + 1, span + 3));
        let count = per_span.max((speed / spacing).ceil() as usize);
        starts.push(out.len() / dof);
        for s in 0..count {
            let row = out.len();
            out.resize(row + dof, 0.0);
            blend(
                cp,
                dof,
                span,
                basis(s as f32 / count as f32),
                &mut out[row..],
            );
        }
    }
}

/// The same spline on twice as many spans, each span split at its middle (Lane and Riesenfeld's
/// subdivision): `[points, dof]` control points become `2 * points - 3`, the curve unchanged.
/// Equal neighbours stay bit-exact, so a path's ends stay at rest.
pub(crate) fn split(cp: &[f32], dof: usize) -> Vec<f32> {
    let points = cp.len() / dof;
    let p = |i: usize, j: usize| cp[i * dof + j];
    let mut out = Vec::with_capacity((2 * points - 3) * dof);
    for i in 0..points - 1 {
        if i > 0 {
            out.extend(
                (0..dof).map(|j| p(i, j) + (p(i - 1, j) - 2.0 * p(i, j) + p(i + 1, j)) / 8.0),
            );
        }
        out.extend((0..dof).map(|j| p(i, j) + (p(i + 1, j) - p(i, j)) / 2.0));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Splitting keeps the curve: span `k` of the split spline at `u` is the original's span
    /// `k / 2` at `(k % 2 + u) / 2`, and the ends stay at rest, bit-exact.
    #[test]
    fn splitting_keeps_the_curve() {
        let dof = 3;
        let mut cp: Vec<f32> = [0.2, -0.4, 1.0].repeat(3);
        cp.extend([0.5, 0.1, 0.8, 1.4, 0.3, -0.2, 0.9, 1.2, 0.4]);
        cp.extend([1.5, -0.6, 0.7].repeat(3));
        let split = split(&cp, dof);
        assert_eq!(split.len() / dof, 2 * cp.len() / dof - 3);
        assert_eq!(&split[..3 * dof], &cp[..3 * dof], "starts at rest");
        assert_eq!(
            &split[split.len() - 3 * dof..],
            &cp[cp.len() - 3 * dof..],
            "ends at rest"
        );
        let (mut a, mut b) = ([0.0; 3], [0.0; 3]);
        for k in 0..split.len() / dof - 3 {
            for u in [0.0, 0.25, 0.5, 0.75] {
                blend(&split, dof, k, basis(u), &mut a);
                blend(&cp, dof, k / 2, basis(((k % 2) as f32 + u) / 2.0), &mut b);
                for j in 0..dof {
                    assert!(
                        (a[j] - b[j]).abs() < 1e-6,
                        "span {k} at {u}: {a:?} vs {b:?}"
                    );
                }
            }
        }
    }

    /// Checked samples lie no farther apart than the spacing where spans are long, keep `per_span`
    /// where they are short, start each span where `starts` says, and end at the spline's end.
    #[test]
    fn checked_samples_are_spaced_as_edges_are() {
        let dof = 2;
        // Spans from 1 cm to 3 rad long, with sharp turns between them.
        let cp: Vec<f32> = [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.01, 0.0, 3.0, 0.0, 3.0, 2.0, 0.5, 2.5, 0.5, 2.5, 0.5,
            2.5,
        ]
        .to_vec();
        let (per_span, spacing) = (8, 1.0 / 32.0);
        let (mut out, mut starts) = (vec![], vec![]);
        checked(&cp, dof, per_span, spacing, &mut out, &mut starts);
        let samples: Vec<&[f32]> = out.chunks(dof).collect();
        let spans = cp.len() / dof - 3;
        assert_eq!(starts.len(), spans + 1);
        assert_eq!(*samples.last().unwrap(), &cp[cp.len() - dof..]);
        let gap = |a: &[f32], b: &[f32]| ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt();
        let widest = samples
            .windows(2)
            .map(|w| gap(w[0], w[1]))
            .fold(0.0, f32::max);
        assert!(widest <= spacing * 1.0001, "samples {widest} apart");
        for span in 0..spans {
            let count = starts[span + 1] - starts[span];
            assert!(count >= per_span, "span {span} has {count} samples");
            let mut at = [0.0; 2];
            blend(&cp, dof, span, basis(0.0), &mut at);
            assert!(
                gap(samples[starts[span]], &at) < 1e-6,
                "span {span} starts elsewhere"
            );
        }
        // Short spans keep the fixed count: the first span moves 1 cm.
        assert_eq!(starts[1] - starts[0], per_span);
    }
}
