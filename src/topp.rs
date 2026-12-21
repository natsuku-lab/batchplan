//! Time-optimal timing of a planned path (TOPP-RA, Pham & Pham 2018) under per-joint velocity and
//! acceleration limits, then smoothed so jerk stays bounded too.
//!
//! The path is a uniform cubic B-spline `P(s)` with `s` in spans. On a grid of stages along `s`,
//! the state is `x = ṡ²` and the control `u = s̈`, constant between stages, so
//! `x[i + 1] = x[i] + 2 Δ u[i]`. Joint velocity `P′ ṡ` and acceleration `P′ s̈ + P″ ṡ²` are linear
//! in `(u, x)`: velocity limits cap `x`, acceleration limits are two half-planes per joint. A
//! backward pass finds each stage's controllable interval of `x` (what the later stages can still
//! brake from); a forward pass then takes the largest `u` that stays in them. Each stage's interval
//! is exact: for fixed `x` the feasible `u` lie between the largest of some lines in `x` and the
//! smallest of others, so the feasible `x` are where every such pair is ordered.
//!
//! The resulting `s(t)` has steps in `s̈`, so unbounded jerk. The time map that replaces it is a
//! uniform cubic B-spline `σ(t)` whose control points are `s` at their Greville points, which
//! smooths it while keeping it monotone. Where the smoothed map overshoots a limit, the profile is
//! solved again going slower there; the map is then stretched in time just enough that velocity,
//! acceleration and jerk, sampled densely, keep their limits.

// The inlining attributes here that give no number of their own (`slow_around`, `held`, both
// `derivatives` and `Unlimited`'s) were measured together: left to the compiler, the `timing`
// example's paths took 2% to 6% longer each on an M3 Max, at one codegen unit and at sixteen;
// unmeasured on x86.

use glam::Vec3;

use crate::dynamics::{Carried, Dynamics};
use crate::error::{self, Error};
use crate::robot::{Fk, JointKind, Robot};
use crate::spline::{self, BASIS_D3};
use crate::timing::{HandSpeed, Near};

/// TOPP grid stages per path span.
const STAGES_PER_SPAN: usize = 12;
/// Samples of a hand's rates per path span: a multiple of the stages, so every stage has one.
const HAND_SAMPLES_PER_SPAN: usize = 4 * STAGES_PER_SPAN;
/// Samples per time-map span when stretching and checking a time map.
pub(crate) const CHECK_SAMPLES: usize = 64;
/// A smoothing candidate: its stretch, where it overshoots (path position, factor on x) and its
/// number of map spans.
type Candidate = (f32, Vec<(f32, f32)>, usize);

/// Extra stretch beyond what the samples need, for the curve between them (sampling 4x denser
/// finds acceleration 0.13% over without it).
const STRETCH_MARGIN: f32 = 1.003;
/// Rounds of slowing the profile where the smoothed map overshoots.
const REFINEMENTS: usize = 3;
/// Rounds of stretching a given start's map at most, each by what the last one still needed.
const RESTRETCHES: usize = 4;
/// Path spans over which a given start's limits ease from the full ones to those that leave the
/// stretch's margin, and its speeds come down as far as elsewhere: its motion is not ours to
/// choose, may use the full limits, and cannot change at once.
const START_RAMP: f32 = 2.0;
/// Time-map span lengths tried, in multiples of the longest time a joint's jerk limit takes to
/// change its acceleration by its acceleration limit.
const SWING: [f64; 5] = [0.5, 0.7, 1.0, 1.4, 2.0];
/// The stretch every map sized by the path must need before maps sized by the limits are tried,
/// and before they also choose where the profile slows. Below the second they only compete to be
/// the result; past it, the rounds slow different stages. Either way the result is sooner on
/// average, but not for every path: candidates are compared at a quarter of the checking density.
const SWUNG_AFTER: f32 = 1.1;
const STEERED_AFTER: f32 = 1.3;

/// How fast capped hands move along a path per unit of `s`, each at its capped frame
/// ([`HandSpeed::tool_offset`]), sampled densely, and the speeds they must keep under: meters and
/// radians, per unit of `s` and per second. A hand's speed is its rate times ṡ, so its caps are
/// velocity limits on `s` alone. A sample's rate is the largest of the caps that hold there
/// ([`HandSpeed::near`]), zero where none does.
pub(crate) struct HandRates {
    rates: Vec<[f32; 2]>,
    /// Per stage of the timing, the largest rate of the caps that hold near a point at any
    /// sample up to the stages either side: zero where none does, and empty for one cap along
    /// the whole path.
    stages: Vec<[f32; 2]>,
    limits: [f32; 2],
}

impl HandRates {
    pub(crate) fn new(robot: &Robot, cp: &[f32], caps: &[HandSpeed]) -> Self {
        let samples = (cp.len() / robot.dof() - 3) * HAND_SAMPLES_PER_SPAN + 1;
        let mut rates = Vec::with_capacity(samples);
        // One cap along the whole path, as a tool path's is: the capped frame's rates under it.
        // The hand's own frame keeps off the shift a tool's takes: shifted by a zero arm, one cap
        // timed 1.0% slower at sixteen codegen units (median of five alternated rounds, Panda
        // paths on an Apple M3 Max; no change at one).
        if let [whole @ HandSpeed { near: None, .. }] = caps {
            match whole.tool_offset {
                None => along(robot, cp, |fk, dq| {
                    rates.push(robot.hand_velocity(fk, whole.hand.0, dq).map(Vec3::length));
                }),
                Some(tool) => along(robot, cp, |fk, dq| {
                    rates.push(capped_frame(robot, fk, whole.hand.0, tool.position, dq).1);
                }),
            }
            return Self {
                rates,
                stages: vec![],
                limits: whole.caps(),
            };
        }
        // The tightest cap of each kind is the limit, and a looser cap's rates count for less
        // by as much; a kind a cap leaves uncapped counts for nothing.
        let tightest =
            |of: fn(&HandSpeed) -> f32| caps.iter().map(of).fold(f32::INFINITY, f32::min);
        let limits = [tightest(|cap| cap.caps()[0]), tightest(|cap| cap.caps()[1])];
        let share = |limit: f32, tightest: f32| match limit.is_finite() {
            true => tightest / limit,
            false => 0.0,
        };
        let counts = |cap: &HandSpeed| {
            [
                share(cap.caps()[0], limits[0]),
                share(cap.caps()[1], limits[1]),
            ]
        };
        // The caps of a hand's own frame apart from those of a tool's, which alone pay for the
        // shift to it: shifting all, three caps per sample timed 2.4% slower and two hands' caps
        // 1.5% (median of five alternated rounds, Panda paths on an Apple M3 Max, one codegen
        // unit; 2.0% and 0.9% at sixteen).
        let (mut own, mut tools) = (vec![], vec![]);
        for cap in caps {
            match cap.tool_offset {
                None => own.push((cap, counts(cap))),
                Some(tool) => tools.push((cap, counts(cap), tool.position)),
            }
        }
        // The rates of the caps that hold near a point, apart: zero where the frame is away.
        let mut near = Vec::with_capacity(samples);
        along(robot, cp, |fk, dq| {
            let (mut throughout, mut within) = ([0.0f32; 2], [0.0f32; 2]);
            let mut keep = |cap: &HandSpeed, counts: [f32; 2], at: Vec3, rate: [f32; 2]| {
                let most = match cap.near {
                    None => &mut throughout,
                    // The frame may enter the ball before the next sample: within its travel
                    // between two of them counts as within.
                    Some(Near { point, radius }) => {
                        let reach = radius + rate[0] / HAND_SAMPLES_PER_SPAN as f32;
                        if at.distance(point) > reach {
                            return;
                        }
                        &mut within
                    }
                };
                *most = [
                    most[0].max(rate[0] * counts[0]),
                    most[1].max(rate[1] * counts[1]),
                ];
            };
            for &(cap, counts) in &own {
                let rate = robot.hand_velocity(fk, cap.hand.0, dq).map(Vec3::length);
                keep(cap, counts, fk.pos[robot.ee_links[cap.hand.0]], rate);
            }
            for &(cap, counts, offset) in &tools {
                let (at, rate) = capped_frame(robot, fk, cap.hand.0, offset, dq);
                keep(cap, counts, at, rate);
            }
            rates.push(throughout);
            near.push(within);
        });
        // A sample between two stages is checked against what holds either side of it, and the
        // timing's ṡ² runs straight from one stage to the next: so that it can keep under a
        // cap that begins or ends between two stages, a stage slows for what holds anywhere up
        // to the stages either side of it.
        const PER_STAGE: usize = HAND_SAMPLES_PER_SPAN / STAGES_PER_SPAN;
        let stages = (0..near.len()).step_by(PER_STAGE).map(|at| {
            let around = &near[at.saturating_sub(PER_STAGE)..(at + PER_STAGE + 1).min(near.len())];
            let most = |i: usize| around.iter().map(|within| within[i]).fold(0.0, f32::max);
            [most(0), most(1)]
        });
        let stages = stages.collect();
        for (rate, within) in rates.iter_mut().zip(&near) {
            *rate = [rate[0].max(within[0]), rate[1].max(within[1])];
        }
        Self {
            rates,
            stages,
            limits,
        }
    }

    /// The larger of the rates sampled either side of `s`, for position and for rotation.
    fn at(&self, s: f32) -> [f32; 2] {
        let k = s.max(0.0) * HAND_SAMPLES_PER_SPAN as f32;
        let last = self.rates.len() - 1;
        let (below, above) = (
            (k.floor() as usize).min(last),
            (k.ceil() as usize).min(last),
        );
        std::array::from_fn(|i| self.rates[below][i].max(self.rates[above][i]))
    }

    /// Lowers each stage's cap on x to what the caps that hold near a point allow anywhere up to
    /// the stages either side of it. Apart from the stages' own bounds, which every path builds.
    #[inline(never)]
    fn slow_around(&self, stages: &mut [Bounds]) {
        for (stage, around) in stages.iter_mut().zip(&self.stages) {
            for (rate, limit) in around.iter().zip(self.limits) {
                if *rate > 1e-9 {
                    stage.cap = stage.cap.min((f64::from(limit) / f64::from(*rate)).powi(2));
                }
            }
        }
    }

    /// The smallest knot interval at which uniform timing keeps the hand under its caps.
    pub(crate) fn uniform_knot(&self) -> f32 {
        let mut h = 0.0f32;
        for rates in &self.rates {
            for (rate, limit) in rates.iter().zip(self.limits) {
                h = h.max(rate / limit);
            }
        }
        h * STRETCH_MARGIN
    }
}

/// Where the frame `offset` from hand `hand`'s IK frame (in that frame) stands at the
/// configuration `fk` holds, with the joints moving at `dq`, and how fast it moves and turns:
/// meters and radians per unit of what `dq` is per. It turns as the hand does, and moves at the
/// hand's velocity plus the hand's angular velocity crossed with the arm from the hand's frame.
fn capped_frame(robot: &Robot, fk: &Fk, hand: usize, offset: Vec3, dq: &[f32]) -> (Vec3, [f32; 2]) {
    let ee = robot.ee_links[hand];
    let arm = fk.rot[ee] * offset;
    let [linear, angular] = robot.hand_velocity(fk, hand, dq);
    let speeds = [(linear + angular.cross(arm)).length(), angular.length()];
    (fk.pos[ee] + arm, speeds)
}

/// Calls `each` at every sample of a hand's rates along `cp`, in order, with the kinematics there
/// and the joints' rates per unit of `s`.
fn along(robot: &Robot, cp: &[f32], mut each: impl FnMut(&Fk, &[f32])) {
    let n = robot.dof();
    let spans = cp.len() / n - 3;
    let mut fk = Fk::new(robot.links.len());
    let (mut q, mut dq) = (vec![0.0f32; n], vec![0.0f32; n]);
    for k in 0..=spans * HAND_SAMPLES_PER_SPAN {
        let s = k as f32 / HAND_SAMPLES_PER_SPAN as f32;
        let span = (s as usize).min(spans - 1);
        let u = s - span as f32;
        spline::blend(cp, n, span, spline::basis(u), &mut q);
        spline::blend(cp, n, span, spline::basis_d1(u), &mut dq);
        robot.fk_into(&q, &mut fk);
        each(&fk, &dq);
    }
}

/// A time map for `cp`: seconds per span and control points, or `None` when the path does not
/// move or cannot be timed. With `start_speed`, the map starts at that ṡ (spans per second) with
/// no s̈, to continue a motion already under way, and is not stretched as a whole (that would
/// change the start). The start is held to the full limits, easing over `START_RAMP` path spans
/// to those that leave the stretch's margin; where no candidate fits, the nearest is stretched
/// with its start set again (`restretched`); and the refinement ends, rather than failing, where
/// lowered speeds leave the start's out of reach. Candidates are turned down at a quarter of the
/// checking density first; where that finds no map, the path is timed again with every candidate
/// measured at the full density, which steers the refinement to maps the coarse measure misses.
/// Without `thorough`, that second pass is left out. With `hand`, the hand's speed keeps under its
/// caps as the joints keep their limits; with `torque`, the joints keep their torque limits too.
pub(crate) fn time_map(
    robot: &Robot,
    cp: &[f32],
    start_speed: Option<f64>,
    hand: Option<&HandRates>,
    torque: Option<&Torques>,
    thorough: bool,
) -> Option<(f32, Vec<f32>)> {
    match torque {
        None => time_map_by(robot, cp, start_speed, hand, Unlimited, thorough),
        Some(torque) => time_map_by(robot, cp, start_speed, hand, torque, thorough),
    }
}

/// [`time_map`], compiled for one kind of torque limits.
fn time_map_by<T: TorqueLimits>(
    robot: &Robot,
    cp: &[f32],
    start_speed: Option<f64>,
    hand: Option<&HandRates>,
    torque: T,
    thorough: bool,
) -> Option<(f32, Vec<f32>)> {
    timed_map(robot, cp, start_speed, hand, torque, /* full */ false).or_else(|| {
        start_speed
            .filter(|_| thorough)
            .and_then(|_| timed_map(robot, cp, start_speed, hand, torque, /* full */ true))
    })
}

/// [`time_map`], with `full` measuring each of a given start's candidates at the full checking
/// density rather than at a quarter of it first.
fn timed_map<T: TorqueLimits>(
    robot: &Robot,
    cp: &[f32],
    start_speed: Option<f64>,
    hand: Option<&HandRates>,
    torque: T,
    full: bool,
) -> Option<(f32, Vec<f32>)> {
    let n = robot.dof();
    let swing = (0..n)
        .map(|j| f64::from(robot.max_acceleration()[j] / robot.max_jerk()[j]))
        .fold(0.0, f64::max);
    // Without torques or hand speed caps, stationary joints have identically zero derivatives and
    // cannot constrain the time map. Compacting onto the moving joints preserves the exact result.
    if !T::KEPT && hand.is_none() {
        let points = cp.len() / n;
        let active: Vec<usize> = (0..n)
            .filter(|&j| (1..points).any(|p| cp[p * n + j] != cp[j]))
            .collect();
        if active.is_empty() {
            return None;
        }
        if active.len() < n {
            let m = active.len();
            let mut compact_cp = Vec::with_capacity(points * m);
            for p in 0..points {
                let row = &cp[p * n..];
                for &j in &active {
                    compact_cp.push(row[j]);
                }
            }
            let vmax: Vec<f32> = active.iter().map(|&j| robot.max_velocity()[j]).collect();
            let amax: Vec<f32> = active
                .iter()
                .map(|&j| robot.max_acceleration()[j])
                .collect();
            let jmax: Vec<f32> = active.iter().map(|&j| robot.max_jerk()[j]).collect();
            return timed_map_core(
                [&vmax, &amax, &jmax],
                &compact_cp,
                swing,
                start_speed,
                None,
                torque,
                full,
            );
        }
    }
    timed_map_core(
        [
            robot.max_velocity(),
            robot.max_acceleration(),
            robot.max_jerk(),
        ],
        cp,
        swing,
        start_speed,
        hand,
        torque,
        full,
    )
}

fn timed_map_core<T: TorqueLimits>(
    joint_limits: [&[f32]; 3],
    cp: &[f32],
    swing: f64,
    start_speed: Option<f64>,
    hand: Option<&HandRates>,
    torque: T,
    full: bool,
) -> Option<(f32, Vec<f32>)> {
    let n = joint_limits[0].len();
    let spans = cp.len() / n - 3;
    let (stages, step) = (spans * STAGES_PER_SPAN, 1.0 / STAGES_PER_SPAN as f64);
    // The path's first and second derivatives at each stage, `[stages + 1, n]`. Generic over the
    // basis, so each table evaluates it inline rather than through a pointer per stage.
    #[inline(never)]
    fn derivatives(
        cp: &[f32],
        n: usize,
        stages: usize,
        weights: impl Fn(f32) -> [f32; 4],
    ) -> Vec<f64> {
        let (spans, step) = (cp.len() / n - 3, 1.0 / STAGES_PER_SPAN as f64);
        let mut table = Vec::with_capacity((stages + 1) * n);
        let mut out = vec![0.0f32; n];
        for i in 0..=stages {
            let s = i as f64 * step;
            let span = (s as usize).min(spans - 1);
            spline::blend(cp, n, span, weights((s - span as f64) as f32), &mut out);
            table.extend(out.iter().map(|&v| f64::from(v)));
        }
        table
    }
    let first = derivatives(cp, n, stages, spline::basis_d1);
    let second = derivatives(cp, n, stages, spline::basis_d2);
    // The path's third derivative is constant along each span; the stage takes the larger of the
    // spans it touches.
    let mut third = Vec::with_capacity((stages + 1) * n);
    for i in 0..=stages {
        let s = i as f64 * step;
        let spans_here = [
            (s as usize).min(spans - 1),
            (s.ceil() as usize).saturating_sub(1).min(spans - 1),
        ];
        for j in 0..n {
            let largest = spans_here
                .iter()
                .map(|&k| {
                    (0..4)
                        .map(|w| f64::from(BASIS_D3[w]) * f64::from(cp[(k + w) * n + j]))
                        .sum::<f64>()
                        .abs()
                })
                .fold(0.0, f64::max);
            third.push(largest);
        }
    }
    let vmax: Vec<f64> = joint_limits[0].iter().map(|&v| f64::from(v)).collect();
    let amax: Vec<f64> = joint_limits[1].iter().map(|&a| f64::from(a)).collect();
    let jmax: Vec<f64> = joint_limits[2].iter().map(|&j| f64::from(j)).collect();

    // Each stage's bounds on u for state x, as lines u = slope x + offset, and the largest x the
    // velocity and jerk limits and the joints that do not move allow. The stages inside a span
    // share its third derivative, so each joint's jerk cap is worked out once for them: the last
    // third derivative it was worked out for, and that cap.
    let mut jerk_caps = vec![(f64::NAN, f64::INFINITY); n];
    let mut stage_bounds: Vec<Bounds> = (0..=stages)
        .map(|i| {
            let mut b = Bounds {
                lower: Vec::with_capacity(n),
                upper: Vec::with_capacity(n),
                cap: f64::INFINITY,
                own: None,
            };
            for j in 0..n {
                let (vmax, amax, jmax) = (vmax[j], amax[j], jmax[j]);
                let at = i * n + j;
                // Jerk's speed term, the path's third derivative times ṡ³, caps ṡ like velocity
                // does.
                if third[at] > 1e-9 {
                    let (of, cap) = &mut jerk_caps[j];
                    if *of != third[at] {
                        (*of, *cap) = (third[at], (jmax / third[at]).powf(2.0 / 3.0));
                    }
                    b.cap = b.cap.min(*cap);
                }
                let (a, d, c) = (first[at], second[at], amax);
                if a.abs() > 1e-9 {
                    b.cap = b.cap.min((vmax / a).powi(2));
                    // -c <= a u + d x <= c
                    let (lo, hi) = (((-d / a), (-c / a)), ((-d / a), (c / a)));
                    if a > 0.0 {
                        b.lower.push(lo);
                        b.upper.push(hi);
                    } else {
                        b.lower.push(hi);
                        b.upper.push(lo);
                    }
                } else if d.abs() > 1e-9 {
                    b.cap = b.cap.min(c / d.abs());
                }
            }
            if let Some(hand) = hand {
                let rates = hand.at((i as f64 * step) as f32);
                for (rate, limit) in rates.into_iter().zip(hand.limits) {
                    if rate > 1e-9 {
                        b.cap = b.cap.min((f64::from(limit) / f64::from(rate)).powi(2));
                    }
                }
            }
            let mut own = (f64::NEG_INFINITY, f64::INFINITY);
            let ordered = b
                .lower
                .iter()
                .all(|&l| b.upper.iter().all(|&u| narrow(l, u, &mut own)));
            b.own = ordered.then_some(own);
            b
        })
        .collect();
    if let Some(hand) = hand {
        hand.slow_around(&mut stage_bounds);
    }
    torque.restrict(&mut stage_bounds);
    // The next stage's interval as a lower and an upper line: next.0 <= x + 2 step u <= next.1.
    let next_lines = |next: (f64, f64)| {
        (
            (-1.0 / (2.0 * step), next.0 / (2.0 * step)),
            (-1.0 / (2.0 * step), next.1 / (2.0 * step)),
        )
    };
    // The x in [0, cap] for which some u lies between every lower and upper bound: the stage's own,
    // and the next stage's interval's when there is one.
    let feasible = |b: &Bounds, next: Option<(f64, f64)>, cap: f64| -> Option<(f64, f64)> {
        let (own_lo, own_hi) = b.own?;
        let mut x = (own_lo.max(0.0), own_hi.min(cap));
        if let Some(next) = next {
            let (lower, upper) = next_lines(next);
            let ordered = b.lower.iter().all(|&l| narrow(l, upper, &mut x))
                && b.upper.iter().all(|&u| narrow(lower, u, &mut x))
                && narrow(lower, upper, &mut x);
            if !ordered {
                return None;
            }
        }
        let (lo, hi) = x;
        (lo <= hi + 1e-12).then_some((lo, hi.max(lo)))
    };

    // The time-optimal profile with x at most `lowered` at each stage: each stage's time and x. A
    // planned path's three equal control points at each end make it rest there whatever ṡ is, so
    // the profile may start and end at any speed its caps allow.
    let profile = |lowered: &[f64]| -> Option<(Vec<f64>, Vec<f64>)> {
        // Backward: controllable intervals, from anything within the caps at the end.
        let mut controllable = vec![(0.0f64, 0.0f64); stages + 1];
        let last = &stage_bounds[stages];
        controllable[stages] = feasible(last, None, last.cap.min(lowered[stages]))?;
        for i in (0..stages).rev() {
            let b = &stage_bounds[i];
            controllable[i] = feasible(b, Some(controllable[i + 1]), b.cap.min(lowered[i]))?;
        }
        // Forward: from the given start or the fastest one, the largest u each stage allows, except
        // that a given start keeps s̈ as near 0 as it can.
        let mut x = vec![0.0f64; stages + 1];
        x[0] = match start_speed {
            Some(speed) => {
                let x0 = speed * speed;
                let (lo, hi) = controllable[0];
                (x0 >= lo * (1.0 - 1e-9) && x0 <= hi * (1.0 + 1e-9)).then_some(x0)?
            }
            None => controllable[0].1,
        };
        for i in 0..stages {
            let b = &stage_bounds[i];
            let (next_lower, next_upper) = next_lines(controllable[i + 1]);
            let line = |&(slope, offset): &(f64, f64)| slope * x[i] + offset;
            let u_lo = b.lower.iter().map(line).fold(line(&next_lower), f64::max);
            let u_hi = b.upper.iter().map(line).fold(line(&next_upper), f64::min);
            let u = if i == 0 && start_speed.is_some() {
                0.0f64.clamp(u_lo.min(u_hi), u_hi)
            } else {
                u_hi
            };
            x[i + 1] = (x[i] + 2.0 * step * u)
                .clamp(controllable[i + 1].0, controllable[i + 1].1)
                .max(0.0);
        }
        // Time at each stage; s̈ is constant between stages.
        let mut t = vec![0.0f64; stages + 1];
        for i in 0..stages {
            let speeds = x[i].sqrt() + x[i + 1].sqrt();
            if speeds <= 0.0 {
                return None;
            }
            t[i + 1] = t[i] + 2.0 * step / speeds;
        }
        (t[stages].is_finite() && t[stages] > 0.0).then_some((t, x))
    };

    // Where the smoothed map overshoots a limit, the stages around it may go no faster than the
    // profile did there, less what that limit needs (x is speed squared: velocity needs 1/r²,
    // acceleration 1/r, jerk r^(-2/3)), and the profile is solved again; whatever overshoot remains
    // is taken out by stretching. Lowering the stages' caps instead would change nothing where the
    // profile runs under them, as it does braking into a path's end.
    let mut lowered = vec![f64::INFINITY; stages + 1];
    let mut best: Option<(f32, Vec<f32>)> = None;
    // A given start's candidate needing the least stretch, for `restretched`: that stretch
    // (measured at the density that turned it down: the full one where it passed at a quarter or
    // with `full`), its knot and its points. `restretched` measures again at the full density.
    let mut nearest: Option<(f32, f32, Vec<f32>)> = None;
    let rounds = if start_speed.is_some() {
        2 * REFINEMENTS
    } else {
        REFINEMENTS
    };
    for _ in 0..rounds {
        // Lowered speeds can leave a given start's no longer controllable: the rounds then stop,
        // keeping what the earlier ones found.
        let Some((t, x)) = profile(&lowered) else {
            if start_speed.is_some() {
                break;
            }
            return None;
        };
        let total = t[stages];
        // s at time `time`, between stages at constant s̈.
        let s_at = |time: f64| {
            let time = time.clamp(0.0, total);
            let i = t
                .partition_point(|&ti| ti <= time)
                .saturating_sub(1)
                .min(stages - 1);
            let (dt, sd) = (time - t[i], x[i].sqrt());
            let u = (x[i + 1] - x[i]) / (2.0 * step);
            (i as f64 * step + sd * dt + 0.5 * u * dt * dt).min((i + 1) as f64 * step)
        };
        // The candidate needing the least stretch: that stretch, its overshoots and its span count.
        let mut round: Option<Candidate> = None;
        // Map spans to try: half, one and two per path span; then, where all of those need
        // stretching by more than `SWUNG_AFTER`, spans lasting from half to twice the time the
        // jerk limit takes to change acceleration by its limit, coarser than any of them, steering
        // the rounds only past `STEERED_AFTER`. A map much finer than that follows the profile's
        // steps in s̈ too closely to keep jerk, so without them a path split into more spans would
        // time slower.
        let coarsest = ((spans as f64 * 0.5) as usize).max(4);
        let mut counts: Vec<usize> = [0.5, 1.0, 2.0]
            .map(|per_span| ((spans as f64 * per_span) as usize).max(4))
            .into();
        counts.dedup();
        let swung: Vec<usize> = SWING
            .map(|c| ((total / (c * swing)).ceil() as usize).max(4))
            .into_iter()
            .filter(|&m| m < coarsest)
            .collect();
        let (per_path, mut tried, mut stretched, mut steers) =
            (counts.len(), 0, f32::INFINITY, true);
        while tried < counts.len() {
            let m = counts[tried];
            tried += 1;
            let tau = total / m as f64;
            // Schoenberg's approximation of s(t): s at the control points' Greville points, the
            // first and last reflected so the map starts at 0 and ends at the path's end exactly.
            let mut points: Vec<f32> = (0..m + 3)
                .map(|k| s_at((k as f64 - 1.0) * tau) as f32)
                .collect();
            points[0] = -4.0 * points[1] - points[2];
            points[m + 2] = 6.0 * spans as f32 - 4.0 * points[m + 1] - points[m];
            // A given start: σ(0) = 0, σ̇(0) = that speed, σ̈(0) = 0.
            if let Some(speed) = start_speed {
                let lead = (tau * speed) as f32;
                points[..3].copy_from_slice(&[-lead, 0.0, lead]);
            }
            // Candidates are compared and located at a quarter of the checking density; the winner
            // is stretched at the full density below. A given start cannot be stretched: its
            // candidates are held to limits that leave the margin, and one that keeps them at the
            // quarter density is measured again at the full one, whose samples include those, so
            // none is kept unchecked and most are turned down at a quarter of the cost. With
            // `full`, each is measured at the full density from the first.
            let target = match start_speed {
                None => 1.0,
                Some(_) => 1.0 / (STRETCH_MARGIN * STRETCH_MARGIN),
            };
            // Candidates share the profile, so one needing more stretch than the round's best takes
            // longer, and its assessment can stop there (with room for the duration's rounding).
            let beaten = round
                .as_ref()
                .map_or(f32::INFINITY, |(r, ..)| r * (1.0 + 1e-4));
            let measured = |samples: usize| {
                assess(
                    joint_limits,
                    cp,
                    hand,
                    torque,
                    tau as f32,
                    &points,
                    samples,
                    target,
                    start_speed.map(|_| (0.0, 3)),
                    beaten,
                )
            };
            let screened = if full {
                CHECK_SAMPLES
            } else {
                CHECK_SAMPLES / 4
            };
            let mut assessed = measured(screened);
            if start_speed.is_some() && screened < CHECK_SAMPLES && assessed.0 <= 1.0 {
                assessed = measured(CHECK_SAMPLES);
            }
            let (stretch, overshoots) = assessed;
            let knot = tau as f32 * stretch;
            let duration = |knot: f32, points: &[f32]| knot * (points.len() - 3) as f32;
            let usable = start_speed.is_none() || stretch <= 1.0;
            if usable
                && best
                    .as_ref()
                    .is_none_or(|(b, p)| duration(knot, &points) < duration(*b, p))
            {
                best = Some((knot, points));
            } else if !usable && nearest.as_ref().is_none_or(|(r, ..)| stretch < *r) {
                nearest = Some((stretch, tau as f32, points));
            }
            if steers && round.as_ref().is_none_or(|(r, ..)| stretch < *r) {
                round = Some((stretch, overshoots, m));
            }
            stretched = stretched.min(stretch);
            if tried == per_path && stretched > SWUNG_AFTER {
                counts.extend(&swung);
                steers = stretched > STEERED_AFTER;
            }
        }
        let (stretch, overshoots, m) = round?;
        if stretch <= 1.0 {
            break;
        }
        // Half a map span either side, in stages at the profile's average pace: wider, and the
        // slowing costs more time than the stretch it saves.
        let reach = (STAGES_PER_SPAN * spans).div_ceil(2 * m) as isize;
        let mut factor = vec![1.0f64; stages + 1];
        for (s, f) in overshoots {
            let center = (f64::from(s) / step).round() as isize;
            for i in (center - reach).max(0)..=(center + reach).min(stages as isize) {
                factor[i as usize] = factor[i as usize].min(f64::from(f));
            }
        }
        // A given start's speed stays, and the speeds after it come down only as it can slow to
        // them: by nothing at the start, easing to all of it over `START_RAMP` path spans.
        if start_speed.is_some() {
            for (i, f) in factor.iter_mut().enumerate() {
                let along = (i as f64 * step / f64::from(START_RAMP)).min(1.0);
                *f = 1.0 - (1.0 - *f) * along;
            }
        }
        for ((cap, f), x) in lowered.iter_mut().zip(factor).zip(&x) {
            if f < 1.0 {
                *cap = cap.min(x * f);
            }
        }
    }
    let (knot, points) = match (best, start_speed) {
        (Some(best), _) => best,
        (None, Some(speed)) => return restretched(joint_limits, cp, hand, torque, speed, nearest?),
        (None, None) => return None,
    };
    match start_speed {
        None => {
            let (stretch, _) = assess(
                joint_limits,
                cp,
                hand,
                torque,
                knot,
                &points,
                CHECK_SAMPLES,
                1.0,
                /* eased from */ None,
                f32::INFINITY,
            );
            Some((knot * stretch * STRETCH_MARGIN, points))
        }
        // Only candidates that needed no stretch at full density are kept.
        Some(_) => Some((knot, points)),
    }
}

/// A given start's time map stretched as far as its limits need, which stretching it as it is
/// cannot do: that would slow its start too. Its first three points are set again for the start
/// speed at the longer knot interval, so it starts with that speed and no change of pace, and the
/// rest runs slower. `nearest` is the candidate needing the least stretch: that stretch, its knot
/// interval and its points. `None` if the start's points would overtake the map's next, or a
/// stretch leaves more to take out than the one before it did: it is not converging.
fn restretched<T: TorqueLimits>(
    joint_limits: [&[f32]; 3],
    cp: &[f32],
    hand: Option<&HandRates>,
    torque: T,
    speed: f64,
    nearest: (f32, f32, Vec<f32>),
) -> Option<(f32, Vec<f32>)> {
    let (mut stretch, tau, mut points) = nearest;
    let target = 1.0 / (STRETCH_MARGIN * STRETCH_MARGIN);
    let mut last = f32::INFINITY;
    for _ in 0..RESTRETCHES {
        let knot = tau * stretch * STRETCH_MARGIN;
        let lead = (f64::from(knot) * speed) as f32;
        if lead >= points[3] {
            return None;
        }
        points[..3].copy_from_slice(&[-lead, 0.0, lead]);
        let (needed, _) = assess(
            joint_limits,
            cp,
            hand,
            torque,
            knot,
            &points,
            CHECK_SAMPLES,
            target,
            /* eased from */ Some((0.0, 3)),
            f32::INFINITY,
        );
        if needed <= 1.0 {
            return Some((knot, points));
        }
        if needed > last {
            return None;
        }
        last = needed;
        stretch *= needed;
    }
    None
}

/// A TOPP stage's acceleration bounds on u as lines u = slope x + offset, its cap on x, and the x
/// for which its own lines are ordered (`None` if none).
struct Bounds {
    lower: Vec<(f64, f64)>,
    upper: Vec<(f64, f64)>,
    cap: f64,
    own: Option<(f64, f64)>,
}

/// Narrows the interval `x` to where `lower` (slope, offset) lies at or below `upper`; false if
/// they are parallel and `lower` is above.
fn narrow(lower: (f64, f64), upper: (f64, f64), x: &mut (f64, f64)) -> bool {
    let (k, r) = (lower.0 - upper.0, upper.1 - lower.1);
    if k > 1e-12 {
        x.1 = x.1.min(r / k);
    } else if k < -1e-12 {
        x.0 = x.0.max(r / k);
    } else if r < -1e-12 {
        return false;
    }
    true
}

/// The time map's B-spline weights at `u` of a span and their first and second derivatives, for
/// [`derivatives`]: the same in every span, so samples at the same `u` share them.
pub(crate) fn map_weights(u: f32) -> [[f32; 4]; 3] {
    [spline::basis(u), spline::basis_d1(u), spline::basis_d2(u)]
}

/// Precomputed [`map_weights`] at the `CHECK_SAMPLES + 1` even checking points of a span.
pub(crate) fn check_weights() -> &'static [[[f32; 4]; 3]; CHECK_SAMPLES + 1] {
    static WEIGHTS: std::sync::LazyLock<[[[f32; 4]; 3]; CHECK_SAMPLES + 1]> =
        std::sync::LazyLock::new(|| {
            std::array::from_fn(|sample| map_weights(sample as f32 / CHECK_SAMPLES as f32))
        });
    &WEIGHTS
}

/// Precomputed [`map_weights`] at the `CHECK_SAMPLES / 4 + 1` coarse screening points of a span.
fn screen_weights() -> &'static [[[f32; 4]; 3]; CHECK_SAMPLES / 4 + 1] {
    static WEIGHTS: std::sync::LazyLock<[[[f32; 4]; 3]; CHECK_SAMPLES / 4 + 1]> =
        std::sync::LazyLock::new(|| {
            std::array::from_fn(|sample| map_weights(sample as f32 / (CHECK_SAMPLES / 4) as f32))
        });
    &WEIGHTS
}

/// [`derivatives`] evaluated only on `joints`.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors derivatives with an active-joint slice"
)]
pub(crate) fn derivatives_joints(
    cp: &[f32],
    n: usize,
    knot: f32,
    points: &[f32],
    m: usize,
    weights: &[[f32; 4]; 3],
    joints: &[usize],
    out: &mut [f32],
) -> f32 {
    let spans = cp.len() / n - 3;
    let at = |w: [f32; 4]| (0..4).map(|i| w[i] * points[m + i]).sum::<f32>();
    let (s, sd, sdd, sddd) = (
        at(weights[0]),
        at(weights[1]) / knot,
        at(weights[2]) / (knot * knot),
        at(BASIS_D3) / (knot * knot * knot),
    );
    let span = (s.max(0.0) as usize).min(spans - 1);
    let (w1, w2) = (
        spline::basis_d1(s - span as f32),
        spline::basis_d2(s - span as f32),
    );
    let rows = &cp[span * n..(span + 4) * n];
    let (c0, rest) = rows.split_at(n);
    let (c1, rest) = rest.split_at(n);
    let (c2, c3) = rest.split_at(n);
    let (velocity, rest) = out.split_at_mut(n);
    let (acceleration, jerk) = rest.split_at_mut(n);
    let w3 = BASIS_D3;
    for &j in joints {
        let p1 = w1[0] * c0[j] + w1[1] * c1[j] + w1[2] * c2[j] + w1[3] * c3[j];
        let p2 = w2[0] * c0[j] + w2[1] * c1[j] + w2[2] * c2[j] + w2[3] * c3[j];
        let p3 = w3[0] * c0[j] + w3[1] * c1[j] + w3[2] * c2[j] + w3[3] * c3[j];
        velocity[j] = p1 * sd;
        acceleration[j] = p2 * sd * sd + p1 * sdd;
        jerk[j] = p3 * sd * sd * sd + 3.0 * p2 * sd * sdd + p1 * sddd;
    }
    s
}

/// The path's joint velocities, accelerations and jerks where the time map is at the `u` of span
/// `m` that `weights` were worked out for ([`map_weights`]), written to `out` in that order
/// (`[3, n]`), and the path position there.
#[inline(always)]
pub(crate) fn derivatives(
    cp: &[f32],
    n: usize,
    knot: f32,
    points: &[f32],
    m: usize,
    weights: &[[f32; 4]; 3],
    out: &mut [f32],
) -> f32 {
    let spans = cp.len() / n - 3;
    let at = |w: [f32; 4]| (0..4).map(|i| w[i] * points[m + i]).sum::<f32>();
    let (s, sd, sdd, sddd) = (
        at(weights[0]),
        at(weights[1]) / knot,
        at(weights[2]) / (knot * knot),
        at(BASIS_D3) / (knot * knot * knot),
    );
    let span = (s.max(0.0) as usize).min(spans - 1);
    let (w1, w2) = (
        spline::basis_d1(s - span as f32),
        spline::basis_d2(s - span as f32),
    );
    // Index loops over the joints, each control point's row contiguous, so they vectorize.
    let rows = &cp[span * n..(span + 4) * n];
    let (c0, rest) = rows.split_at(n);
    let (c1, rest) = rest.split_at(n);
    let (c2, c3) = rest.split_at(n);
    let (velocity, rest) = out.split_at_mut(n);
    let (acceleration, jerk) = rest.split_at_mut(n);
    let w3 = BASIS_D3;
    for j in 0..n {
        let p1 = w1[0] * c0[j] + w1[1] * c1[j] + w1[2] * c2[j] + w1[3] * c3[j];
        let p2 = w2[0] * c0[j] + w2[1] * c1[j] + w2[2] * c2[j] + w2[3] * c3[j];
        let p3 = w3[0] * c0[j] + w3[1] * c1[j] + w3[2] * c2[j] + w3[3] * c3[j];
        velocity[j] = p1 * sd;
        acceleration[j] = p2 * sd * sd + p1 * sdd;
        jerk[j] = p3 * sd * sd * sd + 3.0 * p2 * sd * sdd + p1 * sddd;
    }
    s
}

/// What `assess` multiplies the least ratio that matters by to rule out every joint of an order
/// without dividing: ratios below it stay below that ratio through the roundings of either way of
/// working them out (a few units of 2^-24).
const SHY: f32 = 1.0 - 1e-6;

/// Whether the time map `points` at `knot` seconds per span, which starts in a given motion at
/// path position `from`, keeps every joint's velocity, acceleration and jerk within its limits,
/// less the margin a map that cannot stretch leaves where `margin` asks for it. The velocity it
/// starts with is not the map's to choose: its limit is the full one there, easing to what the rest
/// of the map keeps to over `START_RAMP` path spans.
pub(crate) fn within_limits(
    robot: &Robot,
    cp: &[f32],
    torque: Option<&Torques>,
    knot: f32,
    points: &[f32],
    from: f32,
    margin: bool,
) -> bool {
    match torque {
        None => within_limits_by(robot, cp, Unlimited, knot, points, from, margin),
        Some(torque) => within_limits_by(robot, cp, torque, knot, points, from, margin),
    }
}

/// [`within_limits`], compiled for one kind of torque limits.
fn within_limits_by<T: TorqueLimits>(
    robot: &Robot,
    cp: &[f32],
    torque: T,
    knot: f32,
    points: &[f32],
    from: f32,
    margin: bool,
) -> bool {
    assess(
        [
            robot.max_velocity(),
            robot.max_acceleration(),
            robot.max_jerk(),
        ],
        cp,
        None,
        torque,
        knot,
        points,
        CHECK_SAMPLES,
        if margin {
            1.0 / (STRETCH_MARGIN * STRETCH_MARGIN)
        } else {
            1.0
        },
        // The velocity alone: the map sets the stop's acceleration and jerk from its start on.
        Some((from, 1)),
        // Past the limits at all, it does not fit: no need to find by how much.
        1.0,
    )
    .0 <= 1.0
}

/// How much longer the time map must take for every joint's sampled velocity, acceleration and jerk
/// to keep its limits, and the hand's speed its caps (velocity scales with 1/k, acceleration 1/k²,
/// jerk 1/k³; at least 1), and where it overshoots: each such sample's path position and the factor
/// on x that limit needs there. The limits are `target` of the robot's; with `eased`, the path
/// position of a given start and how many of velocity, acceleration and jerk it eases, those ease
/// from the full limits there to `target` over `START_RAMP` path spans, and a hand's caps with
/// them. With `torque`, each joint's torque keeps its limit, which a motion stretched by `k` in
/// time needs `1/k²` of beyond gravity's, eased with acceleration.
/// Once the stretch passes `beaten`, it returns what it has found.
#[expect(
    clippy::too_many_arguments,
    reason = "private, with four callers that each set the sampling apart"
)]
fn assess<T: TorqueLimits>(
    limits: [&[f32]; 3],
    cp: &[f32],
    hand: Option<&HandRates>,
    torque: T,
    knot: f32,
    points: &[f32],
    samples: usize,
    target: f32,
    eased: Option<(f32, usize)>,
    beaten: f32,
) -> (f32, Vec<(f32, f32)>) {
    let n = limits[0].len();
    // Each order's limits, one after another as `derivatives` writes them (`[3, n]`).
    let targets: Vec<f32> = limits
        .iter()
        .flat_map(|limit| limit.iter().map(|l| l * target))
        .collect();
    let mut out = vec![0.0f32; 3 * n];
    let (mut k, mut overshoots) = (1.0f32, vec![]);
    // A ratio's root raises k only if the ratio exceeds k to the root's power. Below these powers,
    // shaded down past rounding, the root is not taken.
    let floors = |k: f32| [k, k * k, k * k * k].map(|power| power * (1.0 - 1e-4));
    let mut floor = floors(k);
    // A given start's map is not stretched past what its samples need, so at the full density
    // it is also measured either side of where it crosses the path's knots: acceleration has
    // corners there and jerk jumps, which the even samples read up to 0.35% and 12% under.
    let corners = eased.is_some() && samples == CHECK_SAMPLES;
    let evenly: &[[[f32; 4]; 3]] = if samples == CHECK_SAMPLES {
        check_weights()
    } else {
        debug_assert_eq!(
            samples,
            CHECK_SAMPLES / 4,
            "excess_scale only uses full or quarter check density"
        );
        screen_weights()
    };
    for m in 0..points.len() - 3 {
        let along = |u: f32| {
            let w = spline::basis(u);
            (0..4).map(|i| w[i] * points[m + i]).sum::<f32>()
        };
        let crossed = if corners {
            along(0.0).ceil() as i32..along(1.0).floor() as i32 + 1
        } else {
            0..0
        };
        // Just before and after the map reaches each path knot in this span, by bisection: it
        // only rises.
        let crossings = crossed.flat_map(|path_knot| {
            let (mut before, mut after) = (0.0f32, 1.0f32);
            for _ in 0..24 {
                let middle = 0.5 * (before + after);
                if along(middle) < path_knot as f32 {
                    before = middle;
                } else {
                    after = middle;
                }
            }
            [before, after].map(map_weights)
        });
        for weights in evenly.iter().copied().chain(crossings) {
            let s = derivatives(cp, n, knot, points, m, &weights, &mut out);
            let map = |w: [f32; 4]| (0..4).map(|i| w[i] * points[m + i]).sum::<f32>();
            // How much more than `target` the limits are here: from the full ones at a given
            // start to none after the ramp.
            let (relief, eased_orders) = eased.map_or((1.0, 0), |(from, orders)| {
                let along = ((s - from) / START_RAMP).clamp(0.0, 1.0);
                ((target + (1.0 - target) * (1.0 - along)) / target, orders)
            });
            let mut factor = 1.0f32;
            if let Some(hand) = hand {
                let speed = map(weights[1]).abs() / knot;
                let rates = hand.at(s);
                for (rate, limit) in rates.into_iter().zip(hand.limits) {
                    let ratio = rate * speed / (limit * target * relief);
                    if ratio > k {
                        k = ratio;
                        floor = floors(k);
                    }
                    if ratio > 1.0 {
                        factor = factor.min(ratio.powi(-2));
                    }
                }
            }
            // The largest ratio of each order over the joints: a larger ratio has the larger root
            // and the smaller factor, so only an order's largest can set k or the factor. Where
            // every joint keeps under `SHY` of the floor and of 1 by multiplying, no ratio reaches
            // either (the margin covers the roundings), so none is divided out.
            let mut most = [0.0f32; 3];
            for order in 0..3 {
                let relief = if order < eased_orders { relief } else { 1.0 };
                let (d, limit) = (&out[order * n..][..n], &targets[order * n..][..n]);
                let under = floor[order].min(1.0) * SHY;
                let mut over = false;
                for j in 0..n {
                    over |= d[j].abs() > under * (limit[j] * relief);
                }
                if over {
                    for j in 0..n {
                        most[order] = most[order].max(d[j].abs() / (limit[j] * relief));
                    }
                }
            }
            for (order, ratio) in most.into_iter().enumerate() {
                if ratio > floor[order] {
                    let root = ratio.powf(1.0 / (order + 1) as f32);
                    if root > k {
                        k = root;
                        floor = floors(k);
                    }
                }
                if ratio > 1.0 {
                    factor = factor.min(ratio.powf(-2.0 / (order + 1) as f32));
                }
            }
            if T::KEPT {
                let (sd, sdd) = (map(weights[1]) / knot, map(weights[2]) / (knot * knot));
                let relief = if eased_orders > 1 { relief } else { 1.0 };
                let ratio = torque.share(s, sd, sdd, target * relief, floor[1].min(1.0) * SHY);
                if ratio > floor[1] {
                    let root = ratio.sqrt();
                    if root > k {
                        k = root;
                        floor = floors(k);
                    }
                }
                if ratio > 1.0 {
                    factor = factor.min(1.0 / ratio);
                }
            }
            if factor < 1.0 {
                overshoots.push((s, factor * 0.98));
            }
        }
        if k > beaten {
            break;
        }
    }
    (k, overshoots)
}

/// What a timing keeps of the joints' torques: nothing ([`Unlimited`]), or their limits
/// ([`Torques`]). Timing is generic over it, so one without torque limits is compiled without
/// their checks.
// One copy, measured: a torque pass after `assess` times stops 30% slower (M4 Pro), as it no longer
// drops a candidate once torques beat it; an `Option` in `assess` slows timing off 1.5-3% (Ryzen).
trait TorqueLimits: Copy {
    /// Whether it keeps any.
    const KEPT: bool;

    /// Adds each stage's torque limits to its bounds ([`Torques::lines`]).
    fn restrict(self, stages: &mut [Bounds]);

    /// The share of the room past gravity's torque the motion at `s` (ṡ = `sd`, s̈ = `sdd`)
    /// takes of the limits scaled by `scale` ([`Torques::ratio`]), or 0 where it can take no more
    /// than `under`.
    fn share(self, s: f32, sd: f32, sdd: f32, scale: f32, under: f32) -> f32;
}

/// No torque limits.
#[derive(Clone, Copy)]
struct Unlimited;

impl TorqueLimits for Unlimited {
    const KEPT: bool = false;

    #[inline(always)]
    fn restrict(self, _: &mut [Bounds]) {}

    #[inline(always)]
    fn share(self, _: f32, _: f32, _: f32, _: f32, _: f32) -> f32 {
        0.0
    }
}

impl TorqueLimits for &Torques {
    const KEPT: bool = true;

    fn restrict(self, stages: &mut [Bounds]) {
        for (i, b) in stages.iter_mut().enumerate() {
            let (lower, upper) = (b.lower.len(), b.upper.len());
            let floor = self.lines(i, b);
            // The stage's own lines were narrowed as it was built: what is left are the pairs a
            // torque line is in.
            let own = b.own.and_then(|(least, most)| {
                let mut own = (least.max(floor), most);
                let ordered = b.lower[lower..]
                    .iter()
                    .all(|&l| b.upper.iter().all(|&u| narrow(l, u, &mut own)))
                    && b.lower[..lower]
                        .iter()
                        .all(|&l| b.upper[upper..].iter().all(|&u| narrow(l, u, &mut own)));
                ordered.then_some(own)
            });
            b.own = own;
        }
    }

    fn share(self, s: f32, sd: f32, sdd: f32, scale: f32, under: f32) -> f32 {
        match self.clear(s, sd, sdd, scale, under) {
            true => 0.0,
            false => self.ratio(s, sd, sdd, scale),
        }
    }
}

/// The torque each joint needs along a path as `τ = A s̈ + B ṡ² + G`, from the robot's inverse
/// dynamics at every stage ([`Dynamics::coefficients`]), and the joints' torque limits. Between
/// stages the coefficients are interpolated by the cubic through the four stages of the span
/// nearest the point: they are smooth within a path span, and bend where the path's third
/// derivative jumps, at its knots, which are stages.
pub(crate) struct Torques {
    /// Per stage: `A`, `B` and `G` of every joint, `[stages + 1, 3, n]`.
    table: Vec<f32>,
    lower: Vec<f32>,
    upper: Vec<f32>,
    n: usize,
    spans: usize,
    /// Per span, bounds `[α, β]` on what any motion there takes of the room its limits leave:
    /// `ratio(s, ṡ, s̈, scale) <= (α |s̈| + β ṡ²) / scale` anywhere along the span, so most
    /// samples are ruled out without interpolating.
    bounds: Vec<[f32; 2]>,
}

/// How far a cubic through four evenly spaced values may stray past the largest of them, between
/// the first and the last: its Lebesgue constant.
const LEBESGUE: f32 = 1.632;

impl Torques {
    /// The torques along `cp` carrying `carried`; `None` where the robot keeps no torque limits.
    pub(crate) fn new(robot: &Robot, cp: &[f32], carried: Option<&Carried>) -> Option<Self> {
        let owned;
        let dynamics = match carried {
            None => robot.cached_dynamics.as_deref()?,
            Some(c) => {
                owned = Dynamics::new(robot, Some(c))?;
                &owned
            }
        };
        let n = robot.dof();
        let spans = cp.len() / n - 3;
        let stages = spans * STAGES_PER_SPAN;
        let mut ws = dynamics.workspace(robot);
        let mut table = vec![0.0f32; (stages + 1) * 3 * n];
        let (mut q, mut first, mut second) = (vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]);
        for (i, row) in table.chunks_exact_mut(3 * n).enumerate() {
            let s = i as f64 / STAGES_PER_SPAN as f64;
            let span = (s as usize).min(spans - 1);
            let u = (s - span as f64) as f32;
            spline::blend(cp, n, span, spline::basis(u), &mut q);
            spline::blend(cp, n, span, spline::basis_d1(u), &mut first);
            spline::blend(cp, n, span, spline::basis_d2(u), &mut second);
            dynamics.coefficients(robot, &q, &first, &second, &mut ws, row);
        }
        let limits = robot.torque_limits();
        let (lower, upper): (Vec<f32>, Vec<f32>) = limits.iter().map(|l| (l[0], l[1])).unzip();
        let bounds = (0..spans)
            .map(|span| {
                let rows =
                    &table[span * STAGES_PER_SPAN * 3 * n..][..(STAGES_PER_SPAN + 1) * 3 * n];
                let mut bound = [0.0f32; 2];
                for j in 0..n {
                    let column = |k: usize| rows.chunks_exact(3 * n).map(move |row| row[k * n + j]);
                    let largest = |k: usize| column(k).fold(0.0f32, |m, v| m.max(v.abs()));
                    let (least, most) = column(2)
                        .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), g| {
                            (lo.min(g), hi.max(g))
                        });
                    // Gravity's torque between stages, as far as interpolation can carry it.
                    let stray = (LEBESGUE - 1.0) * (most - least);
                    let room = (upper[j] - most - stray).min(least - stray - lower[j]);
                    for (b, k) in bound.iter_mut().zip([0, 1]) {
                        let share = match room > 0.0 {
                            true => LEBESGUE * largest(k) / room,
                            false => f32::INFINITY,
                        };
                        *b = b.max(share);
                    }
                }
                bound
            })
            .collect();
        Some(Self {
            table,
            lower,
            upper,
            n,
            spans,
            bounds,
        })
    }

    /// Whether no joint's torque at `s` (ṡ = `sd`, s̈ = `sdd`) can take more than `under` of
    /// the room its limits (scaled by `scale`) leave: then [`Torques::ratio`] is below it.
    fn clear(&self, s: f32, sd: f32, sdd: f32, scale: f32, under: f32) -> bool {
        let span = (s.max(0.0) as usize).min(self.spans - 1);
        let [alpha, beta] = self.bounds[span];
        alpha * sdd.abs() + beta * sd * sd <= under * scale
    }

    /// [`Torques::new`], refused with an `Error::Unsafe` where gravity alone needs more torque than
    /// a joint has at a stage ([`Torques::hold_against_gravity`]). Kept out of line: a timing
    /// without torque limits only asks.
    #[inline(never)]
    pub(crate) fn held(
        robot: &Robot,
        cp: &[f32],
        carried: Option<&Carried>,
    ) -> error::Result<Option<Self>> {
        let torques = Self::new(robot, cp, carried);
        if let Some(torques) = &torques {
            torques.hold_against_gravity(robot)?;
        }
        Ok(torques)
    }

    /// An `Error::Unsafe` where gravity alone needs more torque than a joint has at a stage: no
    /// timing holds the path there, and no stop could.
    fn hold_against_gravity(&self, robot: &Robot) -> error::Result<()> {
        let n = self.n;
        for (i, row) in self.table.chunks_exact(3 * n).enumerate() {
            for j in 0..n {
                let g = row[2 * n + j];
                if !(g >= self.lower[j] && g <= self.upper[j]) {
                    let slides = robot.links.iter().any(
                        |link| matches!(link.joint, JointKind::Prismatic { dof, .. } if dof == j),
                    );
                    return Err(Error::Unsafe(format!(
                        "joint '{}' needs {g} {} against gravity {} spans along the path, past \
                         its limits [{}, {}]: no timing holds it there",
                        robot.joint_names()[j],
                        if slides { "N" } else { "N m" },
                        i as f32 / STAGES_PER_SPAN as f32,
                        self.lower[j],
                        self.upper[j]
                    )));
                }
            }
        }
        Ok(())
    }

    /// Adds stage `i`'s torque limits to its bounds: per joint, `lower - G <= A u + B x <= upper -
    /// G`, two lines where `A` is not zero, else bounds on x. Returns the least x they allow (they
    /// may need speed where gravity pulls past a limit that motion relieves).
    fn lines(&self, i: usize, b: &mut Bounds) -> f64 {
        let n = self.n;
        let row = &self.table[i * 3 * n..(i + 1) * 3 * n];
        let mut floor = f64::NEG_INFINITY;
        for j in 0..n {
            let (a, d, g) = (
                f64::from(row[j]),
                f64::from(row[n + j]),
                f64::from(row[2 * n + j]),
            );
            let (lo, hi) = (f64::from(self.lower[j]) - g, f64::from(self.upper[j]) - g);
            if a.abs() > 1e-9 {
                let line = |bound: f64| (-d / a, bound / a);
                let (below, above) = if a > 0.0 { (lo, hi) } else { (hi, lo) };
                if below.is_finite() {
                    b.lower.push(line(below));
                }
                if above.is_finite() {
                    b.upper.push(line(above));
                }
            } else if d.abs() > 1e-9 {
                let (cap, least) = if d > 0.0 {
                    (hi / d, lo / d)
                } else {
                    (lo / d, hi / d)
                };
                b.cap = b.cap.min(cap);
                floor = floor.max(least);
            }
        }
        floor
    }

    /// The first of the four stages interpolated at `s` and their weights.
    fn near(&self, s: f32) -> (usize, [f32; 4]) {
        let span = (s.max(0.0) as usize).min(self.spans - 1);
        let t = ((s - span as f32) * STAGES_PER_SPAN as f32).clamp(0.0, STAGES_PER_SPAN as f32);
        let base = (t as usize).saturating_sub(1).min(STAGES_PER_SPAN - 3);
        let x = t - base as f32;
        let weights = [
            -(x - 1.0) * (x - 2.0) * (x - 3.0) / 6.0,
            x * (x - 2.0) * (x - 3.0) / 2.0,
            -x * (x - 1.0) * (x - 3.0) / 2.0,
            x * (x - 1.0) * (x - 2.0) / 6.0,
        ];
        (span * STAGES_PER_SPAN + base, weights)
    }

    /// The largest share, over the joints, of what a joint's limit leaves beyond gravity's torque
    /// (scaled by `scale`) that the motion at `s` (ṡ = `sd`, s̈ = `sdd`) takes: 1 at a limit. A motion that scales by `1/k` in time takes `1/k²` of it.
    fn ratio(&self, s: f32, sd: f32, sdd: f32, scale: f32) -> f32 {
        let n = self.n;
        let (first, w) = self.near(s);
        let rows = &self.table[first * 3 * n..(first + 4) * 3 * n];
        let x = sd * sd;
        let mut most = 0.0f32;
        for j in 0..n {
            let at = |k: usize| {
                let v = |m: usize| rows[m * 3 * n + k * n + j];
                w[0] * v(0) + w[1] * v(1) + w[2] * v(2) + w[3] * v(3)
            };
            let (a, b, g) = (at(0), at(1), at(2));
            let motion = a * sdd + b * x;
            if motion == 0.0 {
                continue;
            }
            let room = scale
                * if motion > 0.0 {
                    self.upper[j] - g
                } else {
                    g - self.lower[j]
                };
            most = most.max(if room > 0.0 {
                motion.abs() / room
            } else {
                f32::INFINITY
            });
        }
        most
    }

    /// The smallest knot interval at which uniform timing (ṡ = 1/h, s̈ = 0) keeps the torques,
    /// sampled as densely as time maps are checked.
    pub(crate) fn uniform_knot(&self) -> f32 {
        let mut most = 0.0f32;
        for k in 0..=self.spans * CHECK_SAMPLES {
            let s = k as f32 / CHECK_SAMPLES as f32;
            if !self.clear(s, 1.0, 0.0, 1.0, most) {
                most = most.max(self.ratio(s, 1.0, 0.0, 1.0));
            }
        }
        most.sqrt() * STRETCH_MARGIN
    }
}

#[cfg(all(test, feature = "plan"))]
mod tests {
    use crate::device::Device;
    use crate::timing::{Timing, Trajectory};
    use crate::trajopt::{PlanOptions, PlanProblem};
    use crate::world::World;
    use crate::{fixtures, spline};

    /// A path split into more spans is the same curve, so it takes about as long: the time map is
    /// sized by the limits as well as by the path's spans.
    #[test]
    fn a_split_path_takes_as_long() {
        let robot = fixtures::panda();
        let n = robot.dof();
        let device = Device::cpu(&robot).unwrap();
        let worlds = device.upload(&[World::default()]).unwrap();
        let goals = [
            [0.6, -0.8, 0.2, -2.2, 0.1, 1.7, 0.5],
            [-0.5, -0.5, -0.3, -1.8, 0.4, 1.9, 1.2],
            [0.2, -1.0, 0.5, -2.6, -0.3, 1.4, 0.3],
        ];
        let problems: Vec<PlanProblem> = goals
            .iter()
            .map(|goal| PlanProblem::new(robot.default_q().to_vec(), goal.to_vec()))
            .collect();
        let plans = crate::plan(&device, &worlds, &problems, &PlanOptions::default()).unwrap();
        for (index, planned) in plans.iter().enumerate() {
            let planned = planned.unwrap_or_else(|why| panic!("motion {index} plans: {why}"));
            let whole = Trajectory::time(&robot, planned.path, &Timing::default())
                .unwrap()
                .duration();
            let mut path = planned.path.to_vec();
            for splits in 1..=2 {
                path = spline::split(&path, n);
                let split = Trajectory::time(&robot, &path, &Timing::default())
                    .unwrap()
                    .duration();
                assert!(
                    split < 1.03 * whole,
                    "motion {index}, split {splits} times: {split} s, {whole} s whole"
                );
            }
        }
    }
}
