//! The soonest stop along a path: the time map that brakes from a given state to rest in the least
//! time the joints' velocity, acceleration and jerk limits allow, the path left as it is.
//!
//! The map is a uniform cubic B-spline, as a trajectory's is. Its first three points are the state
//! it starts in, its last three where it comes to rest, and [`interior::solve`] shortens its knot
//! interval with the points between free, the limits sampled along it.

use crate::interior::{self, Block, Motion, REACH, Slope};
use crate::robot::Robot;
use crate::spline::BASIS_D3;

/// Spans of the map. Stopping 327 Panda plans of the benchmark's problems every 10 ms, 8 came to
/// rest 1.5% later than 10 on average, and 14 came to rest 1% sooner at 1.8 times the instructions
/// but found no stop in a third more of the states before the last stretch.
pub(crate) const SPANS: usize = 10;
/// Samples of each span the limits are held at as the map is found. What passes between them is
/// measured afterwards ([`Brake::shares`]) and taken off the limits for another go.
const SAMPLES: usize = 3;
/// Rows a sample gives each joint: velocity, acceleration, and jerk by the path's third derivative
/// on either side, which jumps at the path's knots.
const ORDERS: usize = 4;
/// Goes at a map whose limits hold between the samples too, of every joint.
const ROUNDS: usize = 6;
/// The solver's steps before it gives up. Half the stops it finds take 7 or fewer on a Panda, a UR5e
/// and two Pandas, and 97% at most 14, 14 and 30.
const STEPS: usize = 30;
/// The shares of the limits a map is aimed at first and then brought to: the first leaves what the
/// samples usually miss, the second what the solver's own tolerance leaves.
const AIM: [f64; 3] = [0.9985, 0.9965, 0.99];
const BROUGHT: f64 = 0.997;

/// What a stop brakes along: every joint by one parameter `s` from 0, in pieces with a third
/// derivative of their own.
pub(crate) trait Path {
    /// What the joints' derivatives at one place on it have in common.
    type Place;

    /// Where it ends.
    fn end(&self) -> f64;

    /// The piece `s` is on.
    fn piece(&self, s: f64) -> usize;

    /// Where `piece` ends and the next begins.
    fn until(&self, piece: usize) -> f64;

    /// The place at `s`, on `piece` or on what it goes on as past its ends.
    fn place(&self, piece: usize, s: f64) -> Self::Place;

    /// Joint `j`'s first four derivatives by s there.
    fn derivatives(&self, place: &Self::Place, j: usize) -> [f64; 4];
}

/// A path's spline by its own parameter, in spans.
pub(crate) struct Spline<'a> {
    pub(crate) dof: usize,
    pub(crate) control_points: &'a [f32],
}

impl Path for Spline<'_> {
    type Place = (usize, [[f64; 4]; 3]);

    fn end(&self) -> f64 {
        (self.control_points.len() / self.dof - 3) as f64
    }

    fn piece(&self, s: f64) -> usize {
        (s.max(0.0) as usize).min(self.control_points.len() / self.dof - 4)
    }

    fn until(&self, piece: usize) -> f64 {
        (piece + 1) as f64
    }

    fn place(&self, piece: usize, s: f64) -> Self::Place {
        (piece, weights(s - piece as f64))
    }

    fn derivatives(&self, (piece, weights): &Self::Place, j: usize) -> [f64; 4] {
        let mut d = [0.0; 4];
        for i in 0..4 {
            let c = f64::from(self.control_points[(piece + i) * self.dof + j]);
            d[0] += weights[1][i] * c;
            d[1] += weights[2][i] * c;
            d[2] += f64::from(BASIS_D3[i]) * c;
        }
        d
    }
}

/// A stop to find: from (s, ṡ, s̈) = `state` along `path`.
pub(crate) struct Brake<'a, P> {
    pub(crate) robot: &'a Robot,
    pub(crate) path: &'a P,
    pub(crate) state: [f64; 3],
}

impl<P: Path> Brake<'_, P> {
    /// The knot interval and points of the map that stops soonest, and `None` where none is found.
    /// `time` is about how long the stop takes, and `keeps` whether the limits hold all along a map.
    pub(crate) fn soonest(
        &self,
        time: f64,
        keeps: impl Fn(f32, &[f32]) -> bool,
    ) -> Option<(f32, Vec<f32>)> {
        let mut aim = AIM;
        let mut knot = time / SPANS as f64;
        for (aim, own) in aim.iter_mut().zip(self.own()) {
            // Past the state's own share, which is not the stop's to choose, by as little as the
            // solver can tell apart.
            *aim = aim.max(own + 5e-4);
        }
        // Steps that fall evenly to nothing.
        let [_, first, mut at] = self.start(knot);
        let step = at - first;
        let mut free: Vec<f64> = (1..SPANS - 1)
            .map(|k| {
                at += step * (SPANS - 1 - k) as f64 / (SPANS - 1) as f64;
                at.min(self.path.end())
            })
            .collect();
        // Few joints ever come near a limit: it starts with those that come nearest to each at the
        // guess, and one left out that a map found takes past a limit joins them.
        let guess = self.shares(knot, &self.points(knot, &free));
        let mut joints: Vec<usize> = (0..guess.len())
            .filter(|&j| (0..3).any(|order| guess[j][order] >= most(&guess)[order]))
            .collect();
        for _ in 0..ROUNDS {
            let mut aimed = Aimed {
                brake: self,
                aim,
                joints: &joints,
            };
            (knot, free) = interior::solve(&mut aimed, knot, free, STEPS)?;
            let points = self.points(knot, &free);
            let map: Vec<f32> = points
                .iter()
                .map(|&p| (p as f32).min(self.path.end() as f32))
                .collect();
            let rounded: Vec<f64> = map.iter().map(|&p| f64::from(p)).collect();
            let each = self.shares(f64::from(knot as f32), &rounded);
            let shares = most(&each);
            // The jerk in f64: the path's own part of it goes with the cube of the map's rate, and
            // on long splines of many spans f32 has read it 1% low.
            if shares[2] <= 1.0 && keeps(knot as f32, &map) {
                return Some((knot as f32, map));
            }
            if shares.iter().all(|&share| share < BROUGHT) {
                return None;
            }
            let past = |j: &usize| each[*j].iter().any(|&share| share > BROUGHT);
            let joining: Vec<usize> = (0..each.len())
                .filter(|j| !joints.contains(j) && past(j))
                .collect();
            if joining.is_empty() {
                for (aim, share) in aim.iter_mut().zip(shares) {
                    *aim *= (BROUGHT / share).min(1.0);
                }
            }
            joints.extend(joining);
        }
        None
    }

    /// The most of the velocity and acceleration limits any joint takes in the state it starts in.
    fn own(&self) -> [f64; 2] {
        let [s, sd, sdd] = self.state;
        let place = self.path.place(self.path.piece(s), s);
        let mut own = [0.0f64; 2];
        for j in 0..self.robot.dof() {
            let [p1, p2, ..] = self.path.derivatives(&place, j);
            let d = [p1 * sd, p2 * sd * sd + p1 * sdd];
            for ((own, d), limit) in own.iter_mut().zip(d).zip(self.limits(j)) {
                *own = own.max(d.abs() / limit);
            }
        }
        own
    }

    /// The map's first three points at `knot`, which hold the state it starts in.
    fn start(&self, knot: f64) -> [f64; 3] {
        let [s, v, a] = self.state;
        let bend = a * knot * knot;
        [
            s - v * knot + bend / 3.0,
            s - bend / 6.0,
            s + v * knot + bend / 3.0,
        ]
    }

    /// The map's points: the state's, the free ones, the last of them twice more.
    fn points(&self, knot: f64, free: &[f64]) -> Vec<f64> {
        let last = *free.last().expect("a map has free points");
        let start = self.start(knot).into_iter();
        start
            .chain(free.iter().copied())
            .chain([last, last])
            .collect()
    }

    /// The most of each limit (velocity, acceleration, jerk) each joint takes along a map, either
    /// side of the path's knots included, but for the velocity and acceleration it starts with.
    pub(crate) fn shares(&self, knot: f64, points: &[f64]) -> Vec<[f64; 3]> {
        const EVENLY: usize = 16;
        let mut shares = vec![[0.0f64; 3]; self.robot.dof()];
        for (k, c) in points.windows(4).enumerate() {
            let along = |u: f64| dot(&weights(u)[0], c);
            let mut visit = |u: f64, piece: usize| {
                let [s, sd, sdd, sddd] = map_at(c, &weights(u), knot);
                let place = self.path.place(piece, s);
                for (j, shares) in shares.iter_mut().enumerate() {
                    let [p1, p2, p3, _] = self.path.derivatives(&place, j);
                    let d = [
                        p1 * sd,
                        p2 * sd * sd + p1 * sdd,
                        p3 * sd * sd * sd + 3.0 * p2 * sd * sdd + p1 * sddd,
                    ];
                    let limits = self.limits(j);
                    let from = if k == 0 && u == 0.0 { 2 } else { 0 };
                    for order in from..3 {
                        shares[order] = shares[order].max(d[order].abs() / limits[order]);
                    }
                }
            };
            let mut piece = self.path.piece(along(0.0));
            visit(0.0, piece);
            for q in 1..=EVENLY {
                let u = q as f64 / EVENLY as f64;
                let next = self.path.piece(along(u));
                while piece < next {
                    let (mut before, mut after) = ((q - 1) as f64 / EVENLY as f64, u);
                    for _ in 0..24 {
                        let middle = 0.5 * (before + after);
                        if along(middle) < self.path.until(piece) {
                            before = middle;
                        } else {
                            after = middle;
                        }
                    }
                    visit(before, piece);
                    piece += 1;
                    visit(after, piece);
                }
                visit(u, piece);
            }
        }
        shares
    }

    /// Joint `j`'s velocity, acceleration and jerk limits.
    fn limits(&self, j: usize) -> [f64; 3] {
        let robot = self.robot;
        [
            robot.max_velocity()[j],
            robot.max_acceleration()[j],
            robot.max_jerk()[j],
        ]
        .map(f64::from)
    }
}

/// The most of each limit any of the joints takes.
fn most(shares: &[[f64; 3]]) -> [f64; 3] {
    let of = |order: usize| shares.iter().map(|share| share[order]).fold(0.0, f64::max);
    std::array::from_fn(of)
}

/// The uniform cubic B-spline's weights at `u` of a span, and their first two derivatives'.
pub(crate) fn weights(u: f64) -> [[f64; 4]; 3] {
    let (v, u2) = (1.0 - u, u * u);
    [
        [
            v * v * v / 6.0,
            (3.0 * u2 * u - 6.0 * u2 + 4.0) / 6.0,
            (-3.0 * u2 * u + 3.0 * u2 + 3.0 * u + 1.0) / 6.0,
            u2 * u / 6.0,
        ],
        [
            -0.5 * v * v,
            0.5 * (3.0 * u2 - 4.0 * u),
            0.5 * (-3.0 * u2 + 2.0 * u + 1.0),
            0.5 * u2,
        ],
        [v, 3.0 * u - 2.0, 1.0 - 3.0 * u, u],
    ]
}

fn dot(w: &[f64; 4], c: &[f64]) -> f64 {
    w.iter().zip(c).map(|(w, c)| w * c).sum()
}

/// (s, ṡ, s̈, s⃛) of the map span of points `c`, where its weights are `w`.
fn map_at(c: &[f64], w: &[[f64; 4]; 3], knot: f64) -> [f64; 4] {
    [
        dot(&w[0], c),
        dot(&w[1], c) / knot,
        dot(&w[2], c) / (knot * knot),
        dot(&BASIS_D3.map(f64::from), c) / (knot * knot * knot),
    ]
}

/// A [`Brake`] whose `joints` are held to `aim` of the limits. Its unknowns are the map's points past
/// the state's, the last of which is where it rests.
struct Aimed<'a, P> {
    brake: &'a Brake<'a, P>,
    aim: [f64; 3],
    joints: &'a [usize],
}

impl<P: Path> Motion for Aimed<'_, P> {
    fn blocks(&self) -> Vec<Block> {
        let per_span = SAMPLES * ORDERS * self.joints.len();
        // The limits, span by span, then each step between points.
        let limits = (0..SPANS).map(|k| Block {
            unknown: k.saturating_sub(3),
            rows: per_span,
        });
        let steps = (0..SPANS - 2).map(|k| Block {
            unknown: k.saturating_sub(1),
            rows: 1,
        });
        limits.chain(steps).collect()
    }

    fn rows(&mut self, knot: f64, unknowns: &[f64], values: &mut [f64], slopes: &mut [Slope]) {
        let (brake, on) = (self.brake, self.brake.path);
        let points = brake.points(knot, unknowns);
        let [_, v, a] = brake.state;
        // How the state's points move with the knot interval.
        let start = [
            -v + 2.0 * a * knot / 3.0,
            -a * knot / 3.0,
            v + 2.0 * a * knot / 3.0,
        ];
        let last = unknowns.len() - 1;
        // A slope along four consecutive points, from point `k` on, as one along the unknowns.
        let along = |k: usize, d: [f64; 4], by_knot: f64| -> Slope {
            let mut slope = [0.0; REACH + 1];
            slope[REACH] = by_knot;
            for (x, d) in d.into_iter().enumerate() {
                match (k + x).checked_sub(3) {
                    None => slope[REACH] += d * start[k + x],
                    Some(i) => slope[i.min(last) - k.saturating_sub(3)] += d,
                }
            }
            slope
        };
        let third = BASIS_D3.map(f64::from);
        let by = [1.0 / knot, 1.0 / (knot * knot), 1.0 / (knot * knot * knot)];
        let mut row = 0;
        for (k, c) in points.windows(4).enumerate() {
            for q in 0..SAMPLES {
                let w = weights((q as f64 + 0.5) / SAMPLES as f64);
                let [s, sd, sdd, sddd] = map_at(c, &w, knot);
                // The path's pieces either side of the stretch the sample stands for.
                let half = 0.5 * sd * knot / SAMPLES as f64;
                let here = on.piece(s);
                let place = on.place(here, s);
                let sides = [on.piece(s - half), on.piece(s + half)];
                let sides = sides.map(|piece| (piece != here).then(|| on.place(piece, s)));
                let mut put = |row: usize, value: f64, [d0, d1, d2, d3]: [f64; 4], per: f64| {
                    values[row] = value * per;
                    let d = std::array::from_fn(|i| {
                        (d0 * w[0][i]
                            + d1 * w[1][i] * by[0]
                            + d2 * w[2][i] * by[1]
                            + d3 * third[i] * by[2])
                            * per
                    });
                    let by_knot = -(d1 * sd + 2.0 * d2 * sdd + 3.0 * d3 * sddd) * by[0] * per;
                    slopes[row] = along(k, d, by_knot);
                };
                for &j in self.joints {
                    let [p1, p2, p3, p4] = on.derivatives(&place, j);
                    let limits = brake.limits(j);
                    let limit = |order: usize| 1.0 / (limits[order] * self.aim[order]);
                    put(row, p1 * sd, [p2 * sd, p1, 0.0, 0.0], limit(0));
                    put(
                        row + 1,
                        p2 * sd * sd + p1 * sdd,
                        [p3 * sd * sd + p2 * sdd, 2.0 * p2 * sd, p1, 0.0],
                        limit(1),
                    );
                    for (side, place) in sides.iter().enumerate() {
                        let other = place.as_ref().map(|place| on.derivatives(place, j)[2]);
                        let side_p3 = other.unwrap_or(p3);
                        put(
                            row + 2 + side,
                            side_p3 * sd * sd * sd + 3.0 * p2 * sd * sdd + p1 * sddd,
                            [
                                p4 * sd * sd * sd + 3.0 * p3 * sd * sdd + p2 * sddd,
                                3.0 * side_p3 * sd * sd + 3.0 * p2 * sdd,
                                3.0 * p2 * sd,
                                p1,
                            ],
                            limit(2),
                        );
                    }
                    row += ORDERS;
                }
            }
        }
        // It neither runs backward nor past the path's end: each step is between nothing and what
        // was left of the path at the start.
        let left = 0.5 * (on.end() - brake.state[0]).max(f64::MIN_POSITIVE);
        for k in 0..SPANS - 2 {
            values[row] = (points[k + 3] - points[k + 2]) / left - 1.0;
            slopes[row] = [0.0; REACH + 1];
            let i = k.saturating_sub(1);
            if k == 0 {
                slopes[row][REACH] = -start[2] / left;
            } else {
                slopes[row][k - 1 - i] = -1.0 / left;
            }
            slopes[row][k - i] = 1.0 / left;
            row += 1;
        }
    }
}
