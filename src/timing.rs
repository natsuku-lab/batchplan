//! Executable trajectories: planned B-spline paths timed so that position, velocity, acceleration
//! and jerk stay within the robot's limits.
//!
//! A trajectory is the planned path `P(s)`, a uniform cubic B-spline over `s` in spans, and a time
//! map `s = σ(t)`, a uniform cubic B-spline over time. Two timings are computed and the faster
//! kept:
//! - Uniform: `σ(t) = t / h`. On the path, velocity is a quadratic B-spline over the control-point
//!   differences, acceleration a linear one over the second differences, and jerk is constant per
//!   span, so `h` chosen from those differences bounds the whole curve exactly.
//! - Time-optimal (TOPP-RA, Pham & Pham 2018): the fastest velocity- and acceleration-limited
//!   timing of the same path, smoothed and stretched until velocity, acceleration and jerk, sampled
//!   densely along it, keep their limits.

mod clocks;
mod remaining;
#[cfg(feature = "plan")]
mod sweep;
use glam::Vec3;
use rayon::prelude::*;
pub(crate) use remaining::Remaining;
use serde::{Deserialize, Serialize};

use crate::device::Device;
use crate::dynamics::{Carried, Dynamics};
use crate::error::{Error, Result, ensure_input, input};
use crate::held::Held;
use crate::robot::Robot;
use crate::spline::{self, BASIS_D3};
use crate::stop;
use crate::topp::{self, CHECK_SAMPLES};
use crate::types::{Hand, JointTrajectory, Pose, StartMotion};

/// Times each of `paths` as [`Trajectory::time`] times one, each with its own of `timings` (one
/// per path, or none to time every path as [`Timing::default`] does), on the device's threads: the
/// paths a call planned, timed in one call. Each path's own trajectory or error, in the paths'
/// order.
pub fn time(
    device: &Device,
    paths: &[&[f32]],
    timings: &[Timing],
) -> Result<Vec<Result<Trajectory>>> {
    ensure_input!(
        timings.is_empty() || timings.len() == paths.len(),
        "{} timings for {} paths",
        timings.len(),
        paths.len()
    );
    let robot = device.robot();
    let given = Timing::default();
    let one = |i: usize| Trajectory::time(robot, paths[i], timings.get(i).unwrap_or(&given));
    // One path is not worth handing over.
    if paths.len() < 2 {
        return Ok((0..paths.len()).map(one).collect());
    }
    Ok(device.install(|| (0..paths.len()).into_par_iter().map(one).collect()))
}

/// How [`Trajectory::time`] times a path, beside the robot's velocity, acceleration and jerk
/// limits.
#[derive(Clone, Debug)]
pub struct Timing {
    /// Slows the motion, in (0, 1]: every joint keeps within its velocity limit times this, its
    /// acceleration limit times its square and its jerk limit times its cube, as MoveIt's scaling
    /// factors slow a motion, while the hands keep under `hand_speeds` as given: 1, as fast as the
    /// limits allow.
    pub speed_scale: f32,
    /// Caps on its hands' speeds, along the whole path, as a tool moved along one
    /// ([`crate::follow`]) may need, or only near a point ([`HandSpeed::near`]), as a motion
    /// joined into the move to a grasp needs to arrive slowly. Where several hold at once, the
    /// hand keeps under each. [`Trajectory::check`] checks the joints' limits only. None where
    /// empty.
    pub hand_speeds: Vec<HandSpeed>,
    /// How the robot is already moving where the path starts, as a path planned from a moving
    /// start ([`crate::PlanProblem::start_motion`]) encodes it in its first three control points:
    /// the trajectory starts with exactly that velocity and acceleration, and is an
    /// [`Error::Unsafe`] where no timing of the path from that motion keeps the limits, as where
    /// it cannot brake in time. It is timed at full speed, with no caps on its hands. `None`: at
    /// rest.
    pub start: Option<StartMotion>,
    /// What it holds: where the robot keeps torque limits
    /// ([`RobotOptions::torque`](crate::RobotOptions::torque)), it is timed carrying the object's
    /// [`Held::payload`]. Give the robot without it: one with the object attached
    /// ([`Held::attachment`]) carries its mass already, and an object with a payload in that hand
    /// is an `Error::Input`. `None`: nothing.
    pub holding: Option<Held>,
}

impl Default for Timing {
    fn default() -> Self {
        Self {
            speed_scale: 1.0,
            hand_speeds: vec![],
            start: None,
            holding: None,
        }
    }
}

/// Joint position, velocity and acceleration at one instant.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct JointState {
    /// Per joint, radians (meters for prismatic joints).
    pub position: Vec<f32>,
    /// Per joint, per second.
    pub velocity: Vec<f32>,
    /// Per joint, per second squared.
    pub acceleration: Vec<f32>,
}

impl JointState {
    /// Zeros for `dof` joints, to fill with [`Trajectory::at`].
    #[must_use]
    pub fn new(dof: usize) -> Self {
        Self {
            position: vec![0.0; dof],
            velocity: vec![0.0; dof],
            acceleration: vec![0.0; dof],
        }
    }
}

/// Caps on how fast a hand moves, on top of the joints' limits, for [`Timing::hand_speeds`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HandSpeed {
    /// The hand.
    pub hand: Hand,
    /// The largest speed of the capped frame ([`HandSpeed::tool_offset`]), meters per second:
    /// `None`, uncapped.
    pub linear: Option<f32>,
    /// The largest rate at which it turns, radians per second: `None`, uncapped.
    pub angular: Option<f32>,
    /// Where the caps hold: while the capped frame is this near a point, as on the last
    /// centimeters to a grasp, with the rest of the path as fast as the joints allow. `None`
    /// caps the whole path.
    pub near: Option<Near>,
    /// The capped frame, fixed in the hand's IK frame, as
    /// [`ToolPath::tool_offset`](crate::ToolPath) and [`Held::offset_in_hand`] give it: a held
    /// tool's tip, which moves faster than the hand where the hand turns. Its position alone
    /// counts, as it turns with the hand. `None`: the hand's IK frame.
    pub tool_offset: Option<Pose>,
}

impl HandSpeed {
    /// Its caps, linear then angular, infinite where there is none.
    pub(crate) fn caps(&self) -> [f32; 2] {
        [self.linear, self.angular].map(|cap| cap.unwrap_or(f32::INFINITY))
    }
}

/// The part of a path a [`HandSpeed`] holds on: where its capped frame
/// ([`HandSpeed::tool_offset`]) is within `radius` of `point`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Near {
    /// The point, in the robot's frame.
    pub point: Vec3,
    /// How far from it the caps reach, meters.
    pub radius: f32,
}

/// A rest-to-rest joint trajectory: a path whose first three and last three control points are
/// equal, and the time map that runs along it. A trajectory from a moving start
/// ([`Timing::start`]) starts with the motion its first control points encode; a controlled
/// stop ([`Trajectory::stop`]) starts partway along its path and comes to rest before its end, its
/// time map's last three points equal. Plain data, so it can be sent to another process;
/// [`Trajectory::check`] verifies one before it runs.
///
/// Joints can run on clocks of their own: in a plan of several arms or around an
/// [ongoing](crate::PlanProblem::ongoing) motion, and in a stop that goes on for a moment before it
/// brakes. The fields then hold the motion of the other joints alone: read such a trajectory with
/// [`Trajectory::at`] or [`Trajectory::sample`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Trajectory {
    /// Joints per configuration.
    pub dof: usize,
    /// The path, `[points, dof]`: a uniform cubic B-spline over `s` from 0 to `points - 3` spans.
    pub control_points: Vec<f32>,
    /// Seconds per span of the time map.
    pub knot_interval: f32,
    /// The time map's control points: a uniform cubic B-spline in `s`, from 0 at the start to the
    /// path's span count at the end (or from and to where a stop starts and ends).
    pub time_points: Vec<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) remaining: Option<Box<Remaining>>,
}

/// A time map: a uniform cubic B-spline of `points`, `knot` seconds apart, held at its two ends.
#[derive(Clone, Copy)]
pub(crate) struct TimeMap<'a> {
    pub(crate) knot: f32,
    pub(crate) points: &'a [f32],
}

impl TimeMap<'_> {
    pub(crate) fn spans(&self) -> usize {
        self.points.len() - 3
    }

    pub(crate) fn duration(&self) -> f32 {
        self.spans() as f32 * self.knot
    }

    /// Where it is at `t`, with its first and second derivatives per second.
    pub(crate) fn at(&self, t: f32) -> (f32, f32, f32) {
        let (h, maps) = (self.knot, self.spans());
        // t / h at t = duration() can round to just under the last span's end.
        let x = if h <= 0.0 || t <= 0.0 {
            0.0
        } else if t >= self.duration() {
            maps as f32
        } else {
            (t / h).min(maps as f32)
        };
        let m = (x as usize).min(maps - 1);
        let u = x - m as f32;
        let (s, points) = (spline::basis(u), [0, 1, 2, 3].map(|i| self.points[m + i]));
        let s = s.iter().zip(&points).map(|(w, p)| w * p).sum::<f32>();
        if h > 0.0 {
            let [sd, sdd] = spline::Rates::at(u).of(points);
            (s, sd / h, sdd / (h * h))
        } else {
            (s, 0.0, 0.0)
        }
    }
}

/// The values of `d`-th differences of control points: (width, weights).
const DIFFERENCES: [(usize, &[f32]); 3] =
    [(2, &[-1.0, 1.0]), (3, &[1.0, -2.0, 1.0]), (4, &BASIS_D3)];

impl Trajectory {
    /// Times a planned path (`[points, dof]` control points, at least 7) as fast as the robot's
    /// velocity, acceleration and jerk limits allow, and the hands' caps, then slows it as
    /// `timing` says ([`Timing`]): the trajectory a controller runs.
    ///
    /// Where the robot keeps torque limits ([`RobotOptions::torque`](crate::RobotOptions::torque)),
    /// every joint's torque keeps its limit too, and an `Error::Unsafe` names the joint and where
    /// along the path gravity alone needs more torque than it has.
    pub fn time(robot: &Robot, control_points: &[f32], timing: &Timing) -> Result<Self> {
        let carried = match &timing.holding {
            Some(held) => held.carried(robot)?,
            None => None,
        };
        let Some(motion) = &timing.start else {
            let (scale, caps) = (timing.speed_scale, &timing.hand_speeds);
            return Self::capped(robot, control_points, scale, caps, carried.as_ref());
        };
        ensure_input!(
            timing.speed_scale == 1.0 && timing.hand_speeds.is_empty(),
            "a path from a moving start is timed at full speed without hand speed caps, got a \
             speed scale of {} and {} caps",
            timing.speed_scale,
            timing.hand_speeds.len()
        );
        Self::moving_by(
            robot,
            control_points,
            motion,
            /* thorough */ true,
            carried.as_ref(),
        )
    }

    /// The path timed within the hands' `speeds` carrying `carried`, then slowed by `speed_scale`,
    /// the hands still under their caps.
    pub(crate) fn capped(
        robot: &Robot,
        control_points: &[f32],
        speed_scale: f32,
        speeds: &[HandSpeed],
        carried: Option<&Carried>,
    ) -> Result<Self> {
        for speed in speeds {
            robot.check_hand(speed.hand, "a hand speed names ")?;
            ensure_input!(
                speed.linear.is_none_or(|cap| cap.is_finite() && cap > 0.0)
                    && speed.angular.is_none_or(|cap| cap.is_finite() && cap > 0.0),
                "hand speed caps must be finite and positive, got {:?} m/s and {:?} rad/s",
                speed.linear,
                speed.angular
            );
            if let Some(Near { point, radius }) = speed.near {
                ensure_input!(
                    point.is_finite() && radius.is_finite() && radius > 0.0,
                    "a hand speed holds near a point within a positive radius, got {point} and {radius} m"
                );
            }
            if let Some(offset) = speed.tool_offset {
                offset.check("a hand speed's tool_offset")?;
            }
        }
        // Timed at full speed under caps raised by 1 / speed_scale, then slowed by speed_scale:
        // the joints keep within their limits so scaled, and the hands under their caps.
        let raised: Vec<HandSpeed>;
        let speeds = if speed_scale == 1.0 || speeds.is_empty() {
            speeds
        } else {
            let raise = |cap: Option<f32>| cap.map(|cap| cap / speed_scale);
            let each = speeds.iter().map(|s| HandSpeed {
                linear: raise(s.linear),
                angular: raise(s.angular),
                ..*s
            });
            raised = each.collect();
            &raised
        };
        Self::timed(robot, control_points, speed_scale, speeds, carried)
    }

    fn timed(
        robot: &Robot,
        control_points: &[f32],
        speed_scale: f32,
        speeds: &[HandSpeed],
        carried: Option<&Carried>,
    ) -> Result<Self> {
        let n = robot.dof();
        ensure_input!(
            speed_scale > 0.0 && speed_scale <= 1.0,
            "speed_scale must be in (0, 1], got {speed_scale}"
        );
        check_path(control_points, n)?;
        let first = &control_points[..3 * n];
        ensure_input!(
            first.chunks(n).all(|p| p == &first[..n]),
            "the path starts moving: time it from its start motion (Timing::start)"
        );
        let rates =
            (!speeds.is_empty()).then(|| topp::HandRates::new(robot, control_points, speeds));
        let mut h = rates
            .as_ref()
            .map_or(0.0, topp::HandRates::uniform_knot)
            .max(uniform_knot(robot, control_points));
        let torques = topp::Torques::held(robot, control_points, carried)?;
        if let Some(torques) = &torques {
            h = h.max(torques.uniform_knot());
        }
        let spans = control_points.len() / n - 3;
        let (mut knot, mut points) = (h, linear(spans));
        if h > 0.0
            && let Some((tau, map)) = topp::time_map(
                robot,
                control_points,
                None,
                rates.as_ref(),
                torques.as_ref(),
                /* thorough */ true,
            )
            && tau * ((map.len() - 3) as f32) < h * spans as f32
        {
            (knot, points) = (tau, map);
        }
        Ok(Self {
            remaining: None,
            dof: n,
            control_points: control_points.to_vec(),
            knot_interval: knot / speed_scale,
            time_points: points,
        })
    }

    /// The path timed from `motion` ([`Timing::start`]) carrying `carried`; without `thorough`, by
    /// the timing's first pass alone.
    pub(crate) fn moving_by(
        robot: &Robot,
        control_points: &[f32],
        motion: &StartMotion,
        thorough: bool,
        carried: Option<&Carried>,
    ) -> Result<Self> {
        let n = robot.dof();
        ensure_input!(
            motion.velocity.len() == n && motion.acceleration.len() == n,
            "a start motion needs {n} velocities and accelerations"
        );
        check_path(control_points, n)?;
        let Some(h0) = start_knot(control_points, n, motion)? else {
            return Self::timed(robot, control_points, 1.0, &[], carried);
        };
        let torques = topp::Torques::held(robot, control_points, carried)?;
        let spans = control_points.len() / n - 3;
        // Uniform timing at exactly h0, when that is no faster than the differences allow.
        let at = |knot_interval: f32, time_points: Vec<f32>| Self {
            remaining: None,
            dof: n,
            control_points: control_points.to_vec(),
            knot_interval,
            time_points,
        };
        let fast = torques.as_ref().map_or(0.0, topp::Torques::uniform_knot);
        let uniform =
            (uniform_knot(robot, control_points).max(fast) <= h0).then(|| at(h0, linear(spans)));
        let optimal = topp::time_map(
            robot,
            control_points,
            Some(1.0 / f64::from(h0)),
            None,
            torques.as_ref(),
            thorough,
        )
        .map(|(knot, map)| at(knot, map));
        [uniform, optimal]
            .into_iter()
            .flatten()
            .min_by(|a, b| a.duration().total_cmp(&b.duration()))
            .ok_or_else(|| {
                Error::Unsafe(
                    "no timing of this path from its start motion keeps the limits".into(),
                )
            })
    }

    fn spans(&self) -> usize {
        self.control_points.len() / self.dof - 3
    }

    /// Seconds from its start to where it comes to rest.
    #[must_use]
    pub fn duration(&self) -> f32 {
        let own = self.native_duration();
        self.remaining
            .as_ref()
            .map_or(own, |r| (own + r.delay).max(r.duration()))
    }

    fn native_duration(&self) -> f32 {
        (self.time_points.len() - 3) as f32 * self.knot_interval
    }

    /// The configuration it starts at: its first control point, or where a stop begins along its
    /// path.
    #[must_use]
    pub fn start(&self) -> Vec<f32> {
        self.position_at(0.0)
    }

    /// The configuration it comes to rest at: its last control point, or where a stop ends, short
    /// of its path's end. The start of the motion that follows.
    #[must_use]
    pub fn end(&self) -> Vec<f32> {
        self.position_at(self.duration())
    }

    fn position_at(&self, t: f32) -> Vec<f32> {
        let mut out = vec![0.0; self.dof];
        self.position_into(t, &mut out);
        out
    }

    /// The state at time `t` (clamped to the trajectory), written into `out` without allocating.
    pub fn at(&self, t: f32, out: &mut JointState) {
        if self.remaining.is_some() {
            self.write_remaining(t, out);
        } else {
            self.at_native(t, out);
        }
    }

    fn at_native(&self, t: f32, out: &mut JointState) {
        let n = self.dof;
        for v in [&mut out.position, &mut out.velocity, &mut out.acceleration] {
            v.resize(n, 0.0);
        }
        let (s, sd, sdd) = self.map_at(t);
        let (h, maps) = (self.knot_interval, self.time_points.len() - 3);
        let x = if h <= 0.0 || t <= 0.0 {
            0.0
        } else if t >= self.native_duration() {
            maps as f32
        } else {
            t / h
        };
        let spans = self.spans();
        let s = s.clamp(0.0, spans as f32);
        let span = (s as usize).min(spans - 1);
        let v = s - span as f32;
        let cp = &self.control_points;
        spline::state(
            &cp[span * n..],
            v,
            [sd, sdd],
            &mut out.position,
            &mut out.velocity,
            &mut out.acceleration,
        );
        // At rest at an end of the path, the position is exactly that end's control point (the
        // blend of three equal points can round off by one unit in the last place). A stop's map
        // ends before the path does, and starts partway along it.
        let end = if x <= 0.0 && s <= 1e-3 {
            Some(0)
        } else if x >= maps as f32 && s >= spans as f32 - 1e-3 {
            Some(cp.len() / n - 3)
        } else {
            None
        };
        if let Some(e) = end
            && (e..e + 3).all(|i| cp[i * n..(i + 1) * n] == cp[e * n..(e + 1) * n])
        {
            out.position.copy_from_slice(&cp[e * n..(e + 1) * n]);
        }
    }

    /// Where the time map is at time `t` (clamped to the trajectory): the path parameter `s`, and
    /// its first and second derivatives per second.
    pub(crate) fn map_at(&self, t: f32) -> (f32, f32, f32) {
        self.time_map().at(t)
    }

    fn time_map(&self) -> TimeMap<'_> {
        TimeMap {
            knot: self.knot_interval,
            points: &self.time_points,
        }
    }

    /// The time map's third derivative at time `t`, constant along each of its spans.
    fn map_jerk(&self, t: f32) -> f32 {
        let (h, maps) = (self.knot_interval, self.time_points.len() - 3);
        if h <= 0.0 {
            return 0.0;
        }
        let m = ((t.max(0.0) / h) as usize).min(maps - 1);
        let third: f32 = (0..4).map(|i| BASIS_D3[i] * self.time_points[m + i]).sum();
        third / (h * h * h)
    }

    /// This trajectory from time `t` on, braking to rest along its path: a controlled stop, on a
    /// path already checked, for when the motion must not go on (an obstacle appeared, a replan
    /// failed). It starts in the state at `t` and comes to rest in about the least time the
    /// velocity, acceleration and jerk limits allow along the path. Where no such stop is found, as
    /// where it would break the robot's torque limits, it brakes at an even rate, or goes on for a
    /// moment before it brakes, as while a motion gathers speed; verify it with
    /// [`Trajectory::check`] from the state at `t`. Joints on clocks of their own, as arms planned
    /// together can be, slow as one, so they pass through the configurations they were checked at.
    /// It keeps the joints' limits; caps on a hand's speed ([`Timing::hand_speeds`]) are not kept.
    /// Errors with [`Error::Unsafe`] if it finds none that ends before the path does, where this
    /// trajectory comes to rest anyway. One that brakes evenly may rest later than that, having
    /// travelled less.
    pub fn stop(&self, robot: &Robot, t: f32) -> Result<Self> {
        self.stop_carrying(robot, t, None, /* evenly */ false)
    }

    /// [`Self::stop`] carrying `carried`, or with `evenly` the stop that brakes at an even rate,
    /// which can take longer and travel less.
    pub(crate) fn stop_carrying(
        &self,
        robot: &Robot,
        t: f32,
        carried: Option<&Carried>,
        evenly: bool,
    ) -> Result<Self> {
        ensure_input!(
            self.dof == robot.dof(),
            "trajectory has {} joints, the robot has {}",
            self.dof,
            robot.dof()
        );
        ensure_input!(!t.is_nan(), "a stop needs the time it starts at, got NaN");
        let t = t.clamp(0.0, self.duration());
        let none = || {
            Error::Unsafe(format!(
                "no stop from {t} s ends before the path does; the trajectory comes to rest there"
            ))
        };
        let stop_on_clocks = |state: &JointState| {
            let owned = carried.and_then(|c| Dynamics::new(robot, Some(c)));
            let dynamics = robot.cached_dynamics.as_deref();
            let dynamics = dynamics.map(|own| owned.as_ref().unwrap_or(own));
            self.brake_clocks(robot, t, state, dynamics)
        };
        if self.remaining.is_some() {
            let mut state = JointState::new(self.dof);
            self.at(t, &mut state);
            if state
                .velocity
                .iter()
                .chain(&state.acceleration)
                .all(|v| v.abs() < 1e-6)
            {
                return Self::timed(robot, &state.position.repeat(7), 1., &[], carried);
            }
            // On clocks of their own there is no even brake.
            let stop = (!evenly).then(|| stop_on_clocks(&state)).flatten();
            return stop.ok_or_else(none);
        }
        let (s0, v0, a0) = self.map_at(t);
        // At rest already (as where a path ends at rest under a uniform map that does not slow):
        // nothing to brake, so the map stands still.
        let mut state = JointState::new(self.dof);
        self.at(t, &mut state);
        let (v0, a0, j0) = if state
            .velocity
            .iter()
            .chain(&state.acceleration)
            .all(|x| x.abs() < 1e-6)
        {
            (0.0, 0.0, 0.0)
        } else {
            (v0, a0, self.map_jerk(t))
        };
        // The path from the span the stop starts in: dropping k control points shifts s by exactly
        // k, and a map near zero keeps its start's derivatives precise in f32.
        let n = self.dof;
        let k = (s0.max(0.0) as usize).min(self.control_points.len() / n - 7);
        let cp = &self.control_points[k * n..];
        let (s0, spans) = (s0 - k as f32, (self.spans() - k) as f32);
        let torques = topp::Torques::new(robot, cp, carried);
        let kept = |knot: f32, map: &[f32], margin: bool| {
            runs_forward(map)
                && topp::within_limits(robot, cp, torques.as_ref(), knot, map, s0, margin)
        };
        let path = stop::Spline {
            dof: n,
            control_points: cp,
        };
        let brake = stop::Brake {
            robot,
            path: &path,
            state: [s0, v0, a0].map(f64::from),
        };
        let time = braking(robot, &state);
        let along = |knot_interval: f32, map: &[f32]| Self {
            remaining: None,
            dof: n,
            control_points: cp.to_vec(),
            knot_interval,
            time_points: map.to_vec(),
        };
        let soonest = || {
            let time = time.min(self.native_duration() - t);
            brake.soonest(f64::from(time), |knot, map| {
                // The knots of a short stop lie too close for f32 points to hold a small
                // acceleration.
                let mut first = JointState::new(n);
                along(knot, map).at(0.0, &mut first);
                same_state(robot, &first, &state) && kept(knot, map, /* margin */ false)
            })
        };
        let moving = v0 > 0.0 && !evenly;
        if moving && let Some((tau, map)) = soonest() {
            return Ok(along(tau, &map));
        }
        // Braking evenly, at once or after a span that carries on with the trajectory's jerk, half
        // of it or none (one where the map has none): from a state near a jerk limit, as while a
        // motion still gathers speed, braking at once breaks it. It is what is left where the
        // solver finds nothing, as where the robot keeps torque limits, of which it knows nothing.
        let later: &[f32] = if j0 == 0.0 {
            &[0.0]
        } else {
            &[j0, 0.5 * j0, 0.0]
        };
        let stop = even_stop([s0, v0, a0], later, spans, |knot, map| {
            kept(knot, map, /* margin */ true)
        });
        let stop = stop.map(|(tau, map)| along(tau, &map));
        // Going on for a little before it brakes, last, as its nine tries take the longest: where
        // braking evenly finds nothing, or nothing that rests before the motion does.
        let rests = self.duration() - t;
        if moving
            && stop.as_ref().is_none_or(|stop| stop.duration() >= rests)
            && let Some(later) = stop_on_clocks(&state)
        {
            return Ok(later);
        }
        stop.ok_or_else(none)
    }

    /// [`Self::stop`] by slowing the clock all of its joints run on, at once or after it has gone
    /// on for a little: `state` is the one at `t`. `None` where it finds no such stop.
    fn brake_clocks(
        &self,
        robot: &Robot,
        t: f32,
        state: &JointState,
        dynamics: Option<&Dynamics>,
    ) -> Option<Self> {
        let n = self.dof;
        // Nothing moves on the stop's own path: every joint keeps the clock it is on.
        let mut rest = Self {
            remaining: None,
            dof: n,
            control_points: state.position.repeat(7),
            knot_interval: 0.0,
            time_points: linear(4),
        };
        Remaining::attach(&mut rest, self, t, &(0..n).collect::<Vec<_>>());
        let path = clocks::Clocks::new(&rest);
        let least = braking(robot, state);
        let mut later = JointState::new(n);
        WAITS.into_iter().find_map(|wait| {
            let after = wait * least;
            rest.at(after, &mut later);
            let time = braking(robot, &later);
            if after + OWN_REST * time >= rest.duration() {
                return None;
            }
            let time = f64::from(time);
            let brake = stop::Brake {
                robot,
                path: &path,
                state: [f64::from(after), 1.0, 0.0],
            };
            let slowed = |knot: f32, map: &[f32]| {
                let mut slowed = rest.clone();
                let brake = remaining::Brake {
                    after,
                    knot,
                    points: map.to_vec(),
                };
                slowed.knot_interval = 0.25 * brake.duration();
                let clocks = slowed.remaining.as_mut().expect("its joints' clocks");
                clocks.brake(brake);
                slowed
            };
            let (knot, map) = brake.soonest(time, |knot, map| {
                let points: Vec<f64> = map.iter().map(|&p| f64::from(p)).collect();
                let shares = brake.shares(f64::from(knot), &points);
                knot >= remaining::SHORTEST_KNOT
                    && shares.iter().flatten().all(|&share| share <= CLOCK_LIMIT)
                    && dynamics.is_none_or(|dynamics| {
                        // Most maps past a torque limit are past it at a few samples.
                        let stop = slowed(knot, map);
                        let mut passes = [CHECK_SAMPLES / 16, CHECK_SAMPLES].into_iter();
                        passes.all(|n| stop.over_torque(robot, dynamics, n).is_none())
                    })
            })?;
            // Going on may come to rest sooner yet.
            Some(slowed(knot, &map)).filter(|stop| stop.duration() < rest.duration())
        })
    }

    /// The trajectory sampled `hz` times per second, from its start to its exact end.
    pub fn sample(&self, hz: f32) -> Result<JointTrajectory> {
        let duration = self.duration();
        ensure_input!(
            hz.is_finite() && hz > 0.0 && (duration * hz) < 1e8,
            "cannot sample a {duration} s trajectory at {hz} Hz"
        );
        let dt = 1.0 / hz;
        let samples = (duration * hz).ceil() as usize + 1;
        let mut state = JointState::new(self.dof);
        let mut out = JointTrajectory {
            dof: self.dof,
            dt,
            duration,
            positions: Vec::with_capacity(samples * self.dof),
            velocities: Vec::with_capacity(samples * self.dof),
            accelerations: Vec::with_capacity(samples * self.dof),
        };
        for k in 0..samples {
            // The last sample lands exactly on the end, whatever the rounding of k * dt.
            self.at(
                if k + 1 == samples {
                    duration
                } else {
                    (k as f32 * dt).min(duration)
                },
                &mut state,
            );
            out.positions.extend_from_slice(&state.position);
            out.velocities.extend_from_slice(&state.velocity);
            out.accelerations.extend_from_slice(&state.acceleration);
        }
        Ok(out)
    }

    /// Verifies the trajectory starts from `from` (at rest for `None`), ends at rest, and stays
    /// finite and within the robot's position, velocity, acceleration and jerk limits: exactly for
    /// uniform timing, at 64 points per time-map span otherwise, and at 9 between any two knots of
    /// the clocks and paths where a stop slows joints on clocks of their own. Where the robot keeps
    /// torque limits ([`RobotOptions::torque`](crate::RobotOptions::torque)), every joint's torque
    /// is checked too, by its inverse dynamics at 64 points per time-map span, carrying what the
    /// robot has attached.
    ///
    /// A trajectory that starts in motion ([`Timing::start`]) is checked `from` the state it starts
    /// in instead of at rest: each position to 1e-4 of (1 + |q|) rad, and each velocity and
    /// acceleration to 1e-4 of its value plus the joint's limit.
    pub fn check(&self, robot: &Robot, from: Option<&JointState>) -> Result<()> {
        self.verify(
            robot, from, /* torque */ true, /* recording */ false,
            /* check_sources */ true,
        )
    }

    /// Each joint's largest torque along the trajectory as a share of its limit on that side,
    /// sampled as [`Trajectory::check`] samples it: 1 at the limit, 0 for a joint without one.
    /// An `Error::Input` where the robot was loaded without torque limits or has other joints.
    pub fn torque_load(&self, robot: &Robot) -> Result<Vec<f32>> {
        let n = robot.dof();
        ensure_input!(
            self.dof == n,
            "trajectory has {} joints, the robot has {n}",
            self.dof
        );
        let dynamics = robot.cached_dynamics.as_deref().ok_or_else(|| {
            input!("the robot was loaded without torque limits: set RobotOptions::torque")
        })?;
        let limits = robot.torque_limits();
        let mut load = vec![0.0f32; n];
        self.torques(robot, dynamics, CHECK_SAMPLES, |torque| {
            for j in 0..n {
                let limit = if torque[j] >= 0.0 {
                    limits[j][1]
                } else {
                    limits[j][0]
                };
                if limit.is_finite() && limit != 0.0 {
                    load[j] = load[j].max(torque[j] / limit);
                }
            }
            true
        });
        Ok(load)
    }

    /// Calls `each` with the joints' torques at `samples` points per time-map span (once where it
    /// does not move), as long as it returns true.
    fn torques(
        &self,
        robot: &Robot,
        dynamics: &Dynamics,
        samples: usize,
        mut each: impl FnMut(&[f32]) -> bool,
    ) {
        let n = self.dof;
        let (cp, tp, h) = (&self.control_points, &self.time_points, self.knot_interval);
        let mut ws = crate::dynamics::InverseWorkspace::default();
        let (mut torque, mut q) = (vec![0.0f32; n], vec![0.0f32; n]);
        if self.remaining.is_some() {
            let mut state = JointState::new(n);
            let mut visit = |t| {
                self.at(t, &mut state);
                dynamics.inverse(
                    robot,
                    &state.position,
                    &state.velocity,
                    &state.acceleration,
                    &mut ws,
                    &mut torque,
                );
                each(&torque)
            };
            if visit(0.) {
                for span in self.clock_knots().windows(2) {
                    for k in 1..=samples {
                        let time = span[0] + (span[1] - span[0]) * (k as f32 / samples as f32);
                        if !visit(time) {
                            return;
                        }
                    }
                }
            }
            return;
        }
        if h <= 0.0 {
            let rest = vec![0.0f32; n];
            dynamics.inverse(robot, &cp[..n], &rest, &rest, &mut ws, &mut torque);
            each(&torque);
            return;
        }
        let spans = cp.len() / n - 3;
        let mut out = vec![0.0f32; 3 * n];
        for m in 0..tp.len() - 3 {
            for sample in 0..=samples {
                let weights = topp::map_weights(sample as f32 / samples as f32);
                let s = topp::derivatives(cp, n, h, tp, m, &weights, &mut out);
                let span = (s.max(0.0) as usize).min(spans - 1);
                spline::blend(cp, n, span, spline::basis(s - span as f32), &mut q);
                let (velocity, rest) = out.split_at(n);
                dynamics.inverse(robot, &q, velocity, &rest[..n], &mut ws, &mut torque);
                if !each(&torque) {
                    return;
                }
            }
        }
    }

    /// The first joint whose torque passes its limits at `samples` points per time-map span, the
    /// torque, and the limits.
    fn over_torque(
        &self,
        robot: &Robot,
        dynamics: &Dynamics,
        samples: usize,
    ) -> Option<(usize, f32, [f32; 2])> {
        let limits = robot.torque_limits();
        let mut over = None;
        self.torques(robot, dynamics, samples, |torque| {
            let past = (0..self.dof).find(|&j| {
                let [lo, hi] = limits[j];
                // False for NaN too.
                !(torque[j] <= hi + 1e-3 * hi.abs() && torque[j] >= lo - 1e-3 * lo.abs())
            });
            over = past.map(|j| (j, torque[j], limits[j]));
            over.is_none()
        });
        over
    }

    /// [`Self::check`] from `start` but for the torques: for a trajectory just timed, which keeps
    /// them.
    #[cfg(feature = "plan")]
    pub(crate) fn check_start(&self, robot: &Robot, start: &JointState) -> Result<()> {
        self.verify(
            robot,
            Some(start),
            /* torque */ false,
            /* recording */ false,
            /* check_sources */ true,
        )
    }

    /// [`Self::check`] after attaching already-validated ongoing tracks (`check_ongoing` verified
    /// every retained source track on entry to `plan`).
    #[cfg(feature = "plan")]
    pub(crate) fn check_attached(&self, robot: &Robot, start: &JointState) -> Result<()> {
        self.verify(
            robot,
            Some(start),
            /* torque */ true,
            /* recording */ false,
            /* check_sources */ false,
        )
    }

    pub(crate) fn check_recording(&self, robot: &Robot) -> Result<()> {
        self.verify(
            robot, None, /* torque */ true, /* recording */ true,
            /* check_sources */ true,
        )
    }

    fn verify(
        &self,
        robot: &Robot,
        start: Option<&JointState>,
        torque: bool,
        recording: bool,
        check_sources: bool,
    ) -> Result<()> {
        let n = robot.dof();
        let cp = &self.control_points;
        ensure_input!(
            self.dof == n,
            "trajectory has {} joints, the robot has {n}",
            self.dof
        );
        ensure_input!(
            cp.len().is_multiple_of(n) && cp.len() / n >= 7,
            "need a whole number of at least 7 control points"
        );
        macro_rules! ensure_safe {
            ($cond:expr, $($message:tt)+) => {
                if !$cond {
                    return Err(Error::Unsafe(format!($($message)+)));
                }
            };
        }
        ensure_safe!(
            cp.iter().all(|v| v.is_finite()),
            "control points must be finite"
        );
        let h = self.knot_interval;
        ensure_safe!(
            h.is_finite() && h >= 0.0,
            "knot interval must be finite and non-negative, got {h}"
        );
        let points = cp.len() / n;
        if h == 0.0 {
            ensure_safe!(
                cp.chunks(n).all(|p| p == &cp[..n]),
                "a trajectory that takes no time must not move"
            );
        }
        let tp = &self.time_points;
        ensure_safe!(
            tp.len() >= 4 && tp.iter().all(|v| v.is_finite()),
            "the time map needs at least 4 finite control points"
        );
        ensure_safe!(runs_forward(tp), "the time map must not run backward");
        ensure_safe!(
            self.native_duration().is_finite(),
            "trajectory duration exceeds the clock range"
        );
        let ends = [
            (tp[0] + 4.0 * tp[1] + tp[2]) / 6.0,
            (tp[tp.len() - 3] + 4.0 * tp[tp.len() - 2] + tp[tp.len() - 1]) / 6.0,
        ];
        let spans = (points - 3) as f32;
        let slack = 1e-4 * spans.max(1.0);
        ensure_safe!(
            ends[0] >= -slack && ends[0] <= ends[1] && ends[1] <= spans + slack,
            "the time map must run forward along the path, from {} to {} of its {spans} spans",
            ends[0],
            ends[1]
        );
        let rests = |end: usize| {
            (end..end + 3).all(|i| cp[i * n..(i + 1) * n] == cp[end * n..(end + 1) * n])
        };
        // At rest at the end: the path ends there, or the time map stops (a controlled stop).
        let stops = tp[tp.len() - 3..].iter().all(|&p| p == tp[tp.len() - 1]);
        let at_path_end = (ends[1] - spans).abs() < slack;
        ensure_safe!(
            stops || (at_path_end && rests(points - 3)),
            "trajectory must end at rest: three equal control points at the path's end, or a time map that stops"
        );
        if let Some(r) = &self.remaining {
            r.validate(robot, check_sources)?;
            ensure_safe!(
                self.duration().is_finite(),
                "overlapping motion exceeds the clock range"
            );
            ensure_safe!(
                r.delay == 0. || rests(0),
                "a moving start cannot wait for departure"
            );
            if start.is_none() && !recording {
                let mut state = JointState::new(n);
                self.at(0., &mut state);
                ensure_safe!(
                    state
                        .velocity
                        .iter()
                        .chain(&state.acceleration)
                        .all(|v| v.abs() <= 1e-5),
                    "ongoing joints start in motion"
                );
            }
            // A source keeps its limits on its own clock, as checked above.
            if r.slowed() {
                clocks::Clocks::new(self).check(robot)?;
            }
        }
        match start {
            None if recording => {}
            None => ensure_safe!(
                ends[0].abs() < slack && rests(0),
                "trajectory must start at rest (three equal control points at the start)"
            ),
            Some(expected) => {
                ensure_input!(
                    [
                        &expected.position,
                        &expected.velocity,
                        &expected.acceleration
                    ]
                    .iter()
                    .all(|v| v.len() == n),
                    "a start state needs {n} positions, velocities and accelerations"
                );
                let mut first = JointState::new(n);
                self.at(0.0, &mut first);
                ensure_safe!(
                    same_state(robot, &first, expected),
                    "trajectory does not start at the given state {expected:?}: it starts at {first:?}"
                );
            }
        }
        let limits = [
            robot.max_velocity(),
            robot.max_acceleration(),
            robot.max_jerk(),
        ];
        let names = ["velocity", "acceleration", "jerk"];
        let uniform = *tp == linear(points - 3);
        if !uniform && h > 0.0 {
            let moving: Vec<usize> = (0..n)
                .filter(|&j| (1..points).any(|p| cp[p * n + j] != cp[j]))
                .collect();
            for (order, &limit) in limits.iter().enumerate() {
                for (j, &value) in limit.iter().enumerate().take(n) {
                    ensure_safe!(
                        value.is_finite() && value >= 0.0,
                        "joint {j} has invalid {} limit {value}",
                        names[order]
                    );
                }
            }
            if !moving.is_empty() {
                let mut out = vec![0.0f32; 3 * n];
                let evenly = topp::check_weights();
                for m in 0..tp.len() - 3 {
                    for weights in evenly {
                        topp::derivatives_joints(cp, n, h, tp, m, weights, &moving, &mut out);
                        for &j in &moving {
                            for order in 0..3 {
                                let (peak, limit) = (out[order * n + j].abs(), limits[order][j]);
                                // False for NaN too.
                                let within = peak <= limit * (1.0 + 1e-3);
                                ensure_safe!(
                                    within,
                                    "joint {j} reaches {} {peak}, over its limit {limit}",
                                    names[order]
                                );
                            }
                        }
                    }
                }
            }
        }
        for j in 0..n {
            let [lo, hi] = robot.bounds(j);
            // The curve's own range, not its control points': a moving start's first control point
            // lies behind the start, where the curve never goes.
            let bounds = lo - RANGE_SLACK..=hi + RANGE_SLACK;
            // Every spline position is a convex combination of its four controls. Only a joint
            // whose hull crosses a limit needs its span extrema solved.
            if !cp.chunks_exact(n).all(|row| bounds.contains(&row[j]))
                && let Some((span, (low, high))) = (0..points - 3)
                    .map(|k| (k, span_range(cp, n, j, k)))
                    .find(|&(_, (low, high))| !(bounds.contains(&low) && bounds.contains(&high)))
            {
                return Err(Error::Unsafe(format!(
                    "joint {j} leaves its range [{lo}, {hi}] in span {span}, reaching [{low}, {high}]"
                )));
            }
            let joint_limits = limits.map(|l| l[j]);
            let orders = DIFFERENCES
                .iter()
                .enumerate()
                .filter(|_| h > 0.0 && uniform);
            for (order, &(width, weights)) in orders {
                let peak = largest_difference(cp, n, j, width, weights) / h.powi(order as i32 + 1);
                let limit = joint_limits[order];
                if peak > limit * (1.0 + 1e-4) {
                    return Err(Error::Unsafe(format!(
                        "joint {j} reaches {} {peak}, over its limit {limit}",
                        names[order]
                    )));
                }
            }
        }
        if let Some(dynamics) = robot.cached_dynamics.as_deref().filter(|_| torque)
            && let Some((j, torque, [lo, hi])) = self.over_torque(robot, dynamics, CHECK_SAMPLES)
        {
            return Err(Error::Unsafe(format!(
                "joint '{}' needs torque {torque}, past its limits [{lo}, {hi}]",
                robot.joint_names()[j]
            )));
        }
        Ok(())
    }
}

/// Errors unless `cp` is a whole, finite path of at least 7 control points of `n` joints.
pub(crate) fn check_path(cp: &[f32], n: usize) -> Result<()> {
    ensure_input!(
        cp.len().is_multiple_of(n) && cp.len() / n >= 7,
        "a path needs a whole number of at least 7 control points of {n} joints"
    );
    ensure_input!(
        cp.iter().all(|v| v.is_finite()),
        "control points must be finite"
    );
    Ok(())
}

/// The smallest knot interval for which uniform timing keeps every joint's velocity, acceleration
/// and jerk limits along the whole of `cp`.
/// Whether the time map `tp` never runs backward: along each span, its rate is a quadratic in u
/// whose least value on [0, 1] is at an end or at its vertex. Its control points may still dip, as
/// a start that is accelerating places them.
fn runs_forward(tp: &[f32]) -> bool {
    tp.windows(4).all(|w| {
        let d = [w[1] - w[0], w[2] - w[1], w[3] - w[2]];
        // Twice the rate: a u² + b u + c.
        let (a, b, c) = (d[0] - 2.0 * d[1] + d[2], 2.0 * (d[1] - d[0]), d[0] + d[1]);
        let tolerance = -1e-6 * d.iter().fold(1.0f32, |m, x| m.max(x.abs()));
        let vertex = (a > 0.0)
            .then(|| -b / (2.0 * a))
            .filter(|u| *u > 0.0 && *u < 1.0);
        c >= tolerance
            && a + b + c >= tolerance
            && vertex.is_none_or(|u| a * u * u + b * u + c >= tolerance)
    })
}

/// Whether `a` is the state `b` to 1e-4 of each joint's limit, as f32 time maps hold a state: a stop
/// rebuilds its start's acceleration from map points a short knot apart, and on the tests' planned
/// reaches came 1.8e-4 rad/s² off against 1e-4 of (1 + |a|).
fn same_state(robot: &Robot, a: &JointState, b: &JointState) -> bool {
    let close = |a: &[f32], b: &[f32], limits: &[f32]| {
        let mut pairs = a.iter().zip(b).zip(limits);
        pairs.all(|((x, y), l)| (x - y).abs() <= 1e-4 * (y.abs() + l))
    };
    close(&a.position, &b.position, &vec![1.0; robot.dof()])
        && close(&a.velocity, &b.velocity, robot.max_velocity())
        && close(&a.acceleration, &b.acceleration, robot.max_acceleration())
}

/// The knot interval and points of the map braking hardest from (s, ṡ, s̈) = `state` with its rate
/// falling evenly ([`stop_map`]), at once or after a span with one of the jerks `later`, of those
/// that end within `spans` and are `kept` within the limits: for each number of spans, knot intervals double until one is, then
/// bisect between it and the last that was not. The one that stops soonest along the path.
fn even_stop(
    [s0, v0, a0]: [f32; 3],
    later: &[f32],
    spans: f32,
    kept: impl Fn(f32, &[f32]) -> bool,
) -> Option<(f32, Vec<f32>)> {
    let mut points = [0.0f32; STOP_MAX_SPANS + 3];
    let mut best: Option<(f32, f32, usize, Option<f32>)> = None;
    let fits = |tau: f32, m: usize, jerk: Option<f32>, map: &mut [f32]| {
        let end = stop_map(s0, v0, a0, jerk, m, tau, map);
        (end, end <= spans + 1e-4 * spans.max(1.0) && kept(tau, map))
    };
    // Maps of two spans have no point to carry a jerk.
    let long = STOP_SPANS.into_iter().filter(|&m| m > 2);
    let maps = long.flat_map(|m| later.iter().map(move |&jerk| (m, Some(jerk))));
    for (m, jerk) in STOP_SPANS.into_iter().map(|m| (m, None)).chain(maps) {
        let map = &mut points[..m + 3];
        let (mut fail, mut tau) = (0.0f32, STOP_FIRST_KNOT);
        let found = loop {
            let (end, ok) = fits(tau, m, jerk, map);
            if ok {
                break true;
            }
            if end > spans || tau > STOP_LAST_KNOT || best.is_some_and(|(e, ..)| end >= e) {
                break false;
            }
            (fail, tau) = (tau, 2.0 * tau);
        };
        if !found {
            continue;
        }
        for _ in 0..STOP_BISECTIONS {
            let middle = if fail > 0.0 {
                (fail * tau).sqrt()
            } else {
                0.5 * tau
            };
            if fits(middle, m, jerk, map).1 {
                tau = middle
            } else {
                fail = middle
            }
        }
        let end = stop_map(s0, v0, a0, jerk, m, tau, map);
        if best.is_none_or(|(e, ..)| end < e) {
            best = Some((end, tau, m, jerk));
        }
    }
    let (_, tau, m, jerk) = best?;
    let map = &mut points[..m + 3];
    stop_map(s0, v0, a0, jerk, m, tau, map);
    Some((tau, map.to_vec()))
}

/// A stop's time map of `m` spans at `tau` seconds each into `map` (`m + 3` points): the first
/// three continue (s, ṡ, s̈), and with `j0` (and more than two spans) the fourth its third
/// derivative too, so its first span carries on as the motion was going; the steps between points,
/// its rate, then fall evenly to zero, and the last three are equal, so it ends at rest. Returns
/// where it stops.
fn stop_map(
    s0: f32,
    v0: f32,
    a0: f32,
    j0: Option<f32>,
    m: usize,
    tau: f32,
    map: &mut [f32],
) -> f32 {
    map[0] = s0 - v0 * tau + a0 * tau * tau / 3.0;
    map[1] = s0 - a0 * tau * tau / 6.0;
    map[2] = s0 + v0 * tau + a0 * tau * tau / 3.0;
    let mut from = 2;
    if let Some(j0) = j0.filter(|_| m > 2) {
        map[3] = j0 * tau * tau * tau + map[0] - 3.0 * map[1] + 3.0 * map[2];
        from = 3;
    }
    let step = map[from] - map[from - 1];
    for k in from..m {
        map[k + 1] = map[k] + step * (m - k) as f32 / (m - from + 1) as f32;
    }
    let end = map[m];
    map[m + 1..].fill(end);
    end
}

/// How long a stop on the joints' own clocks goes on for before it brakes, as shares of the least
/// time any stop takes from where it is asked for, in the order tried.
const WAITS: [f32; 9] = [0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.2, 1.6];
/// Where the motion comes to rest by itself within this many times the least time any stop takes, no
/// stop on its clocks is looked for: of 7,762 goes at one there, on a Panda, two Pandas and another
/// robot of two arms, 225 found one, each to save less than a seventh of the time.
const OWN_REST: f32 = 1.15;
/// The most of a limit such a stop may take: [`Trajectory::check`] takes a thousandth past it.
const CLOCK_LIMIT: f64 = 1.0005;

/// Spans a stop's time map tries: more brake more evenly, closer to a constant deceleration.
const STOP_SPANS: [usize; 5] = [2, 3, 4, 6, 8];
const STOP_MAX_SPANS: usize = 8;
/// Knot intervals a stop tries, from the hardest braking up, in seconds.
const STOP_FIRST_KNOT: f32 = 0.01;
const STOP_LAST_KNOT: f32 = 5.0;
/// Bisections of the knot interval: within 2^-8 of a doubling, about 0.3%.
const STOP_BISECTIONS: usize = 8;

/// How far past a joint's range rounding may carry a curve whose control points lie on it.
const RANGE_SLACK: f32 = 1e-5;

/// The lowest and highest value joint `j` takes along span `k`: at its ends, or where its
/// derivative, a quadratic in u, is zero inside it. NaN anywhere makes both NaN.
fn span_range(cp: &[f32], n: usize, j: usize, k: usize) -> (f32, f32) {
    let p = [0, 1, 2, 3].map(|w| cp[(k + w) * n + j]);
    let at = |u: f32| {
        spline::basis(u)
            .iter()
            .zip(&p)
            .map(|(w, x)| w * x)
            .sum::<f32>()
    };
    // Six times the derivative: a u² + b u + c.
    let (a, b, c) = (
        -3.0 * p[0] + 9.0 * p[1] - 9.0 * p[2] + 3.0 * p[3],
        6.0 * (p[0] - 2.0 * p[1] + p[2]),
        3.0 * (p[2] - p[0]),
    );
    // The ends, and up to two roots inside: a fixed array, since `check` may run in a control loop.
    let (mut candidates, mut count) = ([0.0, 1.0, 0.0, 0.0], 2);
    let mut root = |u: f32| {
        if u > 0.0 && u < 1.0 {
            candidates[count] = u;
            count += 1;
        }
    };
    if a.abs() > 1e-12 {
        let disc = b * b - 4.0 * a * c;
        if disc >= 0.0 {
            root((-b + disc.sqrt()) / (2.0 * a));
            root((-b - disc.sqrt()) / (2.0 * a));
        }
    } else if b.abs() > 1e-12 {
        root(-c / b);
    }
    let (mut low, mut high) = (f32::INFINITY, f32::NEG_INFINITY);
    for &u in &candidates[..count] {
        let x = at(u);
        if x.is_nan() {
            return (f32::NAN, f32::NAN);
        }
        (low, high) = (low.min(x), high.max(x));
    }
    (low, high)
}

pub(crate) fn uniform_knot(robot: &Robot, cp: &[f32]) -> f32 {
    let n = robot.dof();
    let limits = [
        robot.max_velocity(),
        robot.max_acceleration(),
        robot.max_jerk(),
    ];
    let mut h = 0.0f32;
    for (order, &(width, weights)) in DIFFERENCES.iter().enumerate() {
        for (j, &limit) in limits[order].iter().enumerate() {
            let largest = largest_difference(cp, n, j, width, weights);
            h = h.max((largest / limit).powf(1.0 / (order + 1) as f32));
        }
    }
    h
}

/// The knot interval `h0` a path's first three control points continue `motion` at: they are
/// `q0 - v0 h0 + a0 h0²/3`, `q0 - a0 h0²/6`, `q0 + v0 h0 + a0 h0²/3`. `None` for a start at rest.
fn start_knot(cp: &[f32], n: usize, motion: &StartMotion) -> Result<Option<f32>> {
    let (v, a) = (&motion.velocity, &motion.acceleration);
    ensure_input!(
        v.iter().chain(a).all(|x| x.is_finite()),
        "the start motion must be finite"
    );
    let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(p, q)| p * q).sum::<f32>();
    let (p0, p1, p2) = (&cp[..n], &cp[n..2 * n], &cp[2 * n..3 * n]);
    let first: Vec<f32> = (0..n).map(|j| (p2[j] - p0[j]) / 2.0).collect();
    let second: Vec<f32> = (0..n).map(|j| p0[j] - 2.0 * p1[j] + p2[j]).collect();
    let h0 = if dot(v, v) > 1e-12 {
        dot(&first, v) / dot(v, v)
    } else if dot(a, a) > 1e-12 {
        (dot(&second, a) / dot(a, a)).max(0.0).sqrt()
    } else {
        return Ok(None);
    };
    let matches = (0..n).all(|j| {
        (first[j] - v[j] * h0).abs() <= 1e-4 * (1.0 + first[j].abs())
            && (second[j] - a[j] * h0 * h0).abs() <= 1e-4 * (1.0 + second[j].abs())
    });
    ensure_input!(
        h0 > 0.0 && matches,
        "the path's first control points do not continue this start motion"
    );
    Ok(Some(h0))
}

/// The time map of uniform timing over `spans` path spans: `σ(t) = t / h`.
pub(crate) fn linear(spans: usize) -> Vec<f32> {
    (0..spans + 3).map(|k| k as f32 - 1.0).collect()
}

/// Largest `|Σ weights[i] * cp[k + i]|` over every window of joint `j`.
fn largest_difference(cp: &[f32], n: usize, j: usize, width: usize, weights: &[f32]) -> f32 {
    let points = cp.len() / n;
    (0..points + 1 - width)
        .map(|k| {
            weights
                .iter()
                .enumerate()
                .map(|(i, w)| w * cp[(k + i) * n + j])
                .sum::<f32>()
                .abs()
        })
        .fold(0.0, f32::max)
}

/// The least time the joint that takes longest takes to come to rest from `state` by its
/// acceleration and jerk limits: losing the acceleration it gains speed by, then its speed.
fn braking(robot: &Robot, state: &JointState) -> f32 {
    let time = (0..robot.dof()).map(|j| {
        let (most, jerk) = (robot.max_acceleration()[j], robot.max_jerk()[j]);
        let (v, a) = (state.velocity[j], state.acceleration[j]);
        // How fast it gains speed. One that loses it is as far into braking from a greater speed.
        let gaining = if v < 0.0 { -a } else { a };
        let speed = v.abs() + gaining * gaining / (2.0 * jerk);
        let brake = if speed * jerk < most * most {
            2.0 * (speed / jerk).sqrt()
        } else {
            speed / most + most / jerk
        };
        (gaining / jerk + brake).max(a.abs() / jerk)
    });
    time.fold(1e-3, f32::max)
}
