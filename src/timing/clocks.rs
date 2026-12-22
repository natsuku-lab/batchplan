//! A trajectory whose joints run on clocks of their own, as one path by the seconds along the
//! clock they share: what [`Trajectory::stop`] brakes along where there is no path parameter in
//! common. Slowing that clock slows every joint together, so the robot goes through the
//! configurations it was checked at.

use super::remaining::Step;
use super::{TimeMap, Trajectory};
use crate::Robot;
use crate::error::{Error, Result};
use crate::stop::{Path, weights};

impl TimeMap<'_> {
    /// When it gets to `value`: zero where it starts past it, infinity where it stops short of it.
    pub(super) fn inverse(&self, value: f64) -> f64 {
        let at = |span: usize, u: f64| {
            let w = weights(u)[0];
            (0..4)
                .map(|i| w[i] * f64::from(self.points[span + i]))
                .sum::<f64>()
        };
        let maps = self.spans();
        if value <= at(0, 0.0) {
            return 0.0;
        }
        // Rounding may leave the last value a hair under the end it stands for.
        let end = at(maps - 1, 1.0);
        if value > end {
            let hair = 4.0 * f64::from(f32::EPSILON) * value.abs().max(1.0);
            return match value <= end + hair {
                true => f64::from(self.duration()),
                false => f64::INFINITY,
            };
        }
        let (mut low, mut high) = (0, maps - 1);
        while low < high {
            let middle = (low + high) / 2;
            if at(middle, 1.0) >= value {
                high = middle;
            } else {
                low = middle + 1;
            }
        }
        let (mut before, mut after) = (0.0, 1.0);
        for _ in 0..40 {
            let u = 0.5 * (before + after);
            if at(low, u) < value {
                before = u;
            } else {
                after = u;
            }
        }
        (low as f64 + after) * f64::from(self.knot)
    }
}

/// One way from the shared clock to the path parameter of the joints it drives.
struct Track<'a> {
    links: Vec<Link<'a>>,
    control_points: &'a [f32],
}

enum Link<'a> {
    Shift(f64),
    /// A time map, and when it begins: until then, as before a brake, the clock runs on.
    Map(f64, TimeMap<'a>),
}

/// The span of a map that has not begun.
const RUNS_ON: usize = usize::MAX;

/// A trajectory by the seconds along its clock.
pub(crate) struct Clocks<'a> {
    dof: usize,
    tracks: Vec<Track<'a>>,
    /// The track that drives each joint, and none for a joint that does not move.
    driven: Vec<Option<usize>>,
    /// Where any joint's jerk jumps, from zero to where the last comes to rest.
    knots: Vec<f64>,
    /// Which span of each map, then of the path, each track is on between two knots: `[pieces,
    /// tracks]`, and none where it waits or has come to rest.
    spans: Vec<Option<Vec<usize>>>,
}

impl<'a> Clocks<'a> {
    pub(crate) fn new(t: &'a Trajectory) -> Self {
        let n = t.dof;
        let mut driven = vec![Some(0); n];
        let own = t.remaining.as_ref().map_or(0.0, |r| r.delay);
        let mut tracks = vec![Track {
            links: vec![Link::Shift(-f64::from(own)), Link::Map(0.0, t.time_map())],
            control_points: &t.control_points,
        }];
        for track in t.remaining.iter().flat_map(|r| &r.tracks) {
            for &j in &track.joints {
                driven[j] = Some(tracks.len());
            }
            let steps = track.steps.iter().map(|step| match step {
                Step::Shift(by) => Link::Shift(f64::from(*by)),
                Step::Brake(brake) => Link::Map(f64::from(brake.after), brake.map()),
            });
            tracks.push(Track {
                links: steps
                    .chain([Link::Map(0.0, track.source.time_map())])
                    .collect(),
                control_points: &track.source.control_points,
            });
        }
        for &(j, _) in t.remaining.iter().flat_map(|r| &r.parked) {
            driven[j] = None;
        }
        let end = f64::from(t.duration());
        let mut knots: Vec<f64> = tracks.iter().flat_map(|track| track.knots(n)).collect();
        knots.retain(|&t| t > 0.0 && t < end);
        knots.extend([0.0, end]);
        knots.sort_unstable_by(f64::total_cmp);
        // Knots of two clocks that fall together but for rounding are one.
        knots.dedup_by(|b, a| *b - *a < 1e-7);
        let spans = knots
            .windows(2)
            .flat_map(|k| {
                tracks
                    .iter()
                    .map(|track| track.spans(0.5 * (k[0] + k[1]), n))
            })
            .collect();
        Self {
            dof: n,
            tracks,
            driven,
            knots,
            spans,
        }
    }

    /// Whether a brake slows the clock joint `j` runs on along `piece`.
    fn slowed(&self, piece: usize, j: usize) -> bool {
        let spans = self.driven[j].and_then(|k| self.spans[piece * self.tracks.len() + k].as_ref());
        // The last two are its source's.
        spans.is_some_and(|spans| spans[..spans.len() - 2].iter().any(|&span| span != RUNS_ON))
    }

    /// Errors where a joint passes a limit on a clock a brake slows, or where its velocity or
    /// acceleration jumps, as where a brake does not take a clock over as it runs. Within the
    /// tolerances of [`Trajectory::check`], which holds each source to the limits on its own clock.
    pub(crate) fn check(&self, robot: &Robot) -> Result<()> {
        /// Samples between knots, both ends included: a joint's jerk is smooth there.
        const EVENLY: usize = 8;
        let limits = [
            ("velocity", robot.max_velocity()),
            ("acceleration", robot.max_acceleration()),
            ("jerk", robot.max_jerk()),
        ];
        let mut last = vec![[0.0; 4]; self.dof];
        for (piece, knots) in self.knots.windows(2).enumerate() {
            for k in 0..=EVENLY {
                let t = knots[0] + (knots[1] - knots[0]) * k as f64 / EVENLY as f64;
                let place = self.place(piece, t);
                for (j, last) in last.iter_mut().enumerate() {
                    let d = self.derivatives(&place, j);
                    let slowed = self.slowed(piece, j);
                    for (order, (name, limit)) in limits.iter().enumerate() {
                        let limit = f64::from(limit[j]);
                        // False for NaN too.
                        let within = d[order].abs() <= limit * (1.0 + 1e-3);
                        if slowed && !within {
                            return Err(Error::Unsafe(format!(
                                "joint {j} reaches {name} {} at {t} s, over its limit {limit}",
                                d[order].abs()
                            )));
                        }
                        let apart = (d[order] - last[order]).abs();
                        let begins = k == 0 && piece > 0 && order < 2;
                        if begins && apart > 1e-4 * (last[order].abs() + limit) {
                            return Err(Error::Unsafe(format!(
                                "joint {j}'s {name} jumps by {apart} at {t} s"
                            )));
                        }
                    }
                    *last = d;
                }
            }
        }
        Ok(())
    }
}

impl Track<'_> {
    /// When a clock along the way, or the path, gets to a knot.
    fn knots(&self, dof: usize) -> Vec<f64> {
        let spans = self.control_points.len() / dof - 3;
        let mut knots: Vec<f64> = (0..=spans).map(|s| s as f64).collect();
        for link in self.links.iter().rev() {
            match link {
                Link::Shift(by) => knots.iter_mut().for_each(|t| *t -= by),
                Link::Map(after, map) => {
                    for value in knots.iter_mut().filter(|value| **value >= *after) {
                        *value = after + map.inverse(*value);
                    }
                    let own = (0..=map.spans()).map(|k| after + f64::from(k as f32 * map.knot));
                    knots.extend(own);
                }
            }
        }
        knots
    }

    /// The span of each map and of the path it is on at `t`.
    fn spans(&self, mut t: f64, dof: usize) -> Option<Vec<usize>> {
        let mut spans = vec![];
        for link in &self.links {
            match link {
                Link::Shift(by) => t += by,
                Link::Map(after, map) => {
                    let x = (t - after) / f64::from(map.knot);
                    if x < 0.0 && *after > 0.0 {
                        spans.push(RUNS_ON);
                        continue;
                    }
                    if !(x > 0.0 && x < map.spans() as f64) {
                        return None;
                    }
                    spans.push(x as usize);
                    t = value(&map.points[x as usize..], &weights(x.fract()));
                }
            }
        }
        let path = self.control_points.len() / dof - 3;
        spans.push((t.max(0.0) as usize).min(path - 1));
        Some(spans)
    }
}

fn value(points: &[f32], w: &[[f64; 4]; 3]) -> f64 {
    (0..4).map(|i| w[0][i] * f64::from(points[i])).sum()
}

/// A span's first three derivatives by its own parameter.
fn slopes(points: [f32; 4], w: &[[f64; 4]; 3]) -> [f64; 3] {
    let p = points.map(f64::from);
    let by = |w: &[f64; 4]| (0..4).map(|i| w[i] * p[i]).sum();
    [by(&w[1]), by(&w[2]), p[3] - p[0] + 3.0 * (p[1] - p[2])]
}

/// The first four derivatives of a cubic, whose first three are `outer`, of what has `inner`.
fn compose(outer: [f64; 3], inner: [f64; 4]) -> [f64; 4] {
    let ([a, b, c], [d, e, f, g]) = (outer, inner);
    [
        a * d,
        b * d * d + a * e,
        c * d * d * d + 3.0 * b * d * e + a * f,
        6.0 * c * d * d * e + b * (3.0 * e * e + 4.0 * d * f) + a * g,
    ]
}

/// Where a track is at one time: the span of its path, the weights there, and how the path's
/// parameter goes with the shared clock.
pub(crate) struct Place {
    span: usize,
    weights: [[f64; 4]; 3],
    clock: [f64; 4],
}

impl Path for Clocks<'_> {
    type Place = Vec<Option<Place>>;

    fn end(&self) -> f64 {
        *self.knots.last().expect("it has two ends")
    }

    fn piece(&self, t: f64) -> usize {
        let after = self.knots.partition_point(|&knot| knot <= t);
        after.clamp(1, self.knots.len() - 1) - 1
    }

    fn until(&self, piece: usize) -> f64 {
        self.knots[piece + 1]
    }

    fn place(&self, piece: usize, t: f64) -> Self::Place {
        let count = self.tracks.len();
        let spans = &self.spans[piece * count..][..count];
        let place = |(track, spans): (&Track<'_>, &Option<Vec<usize>>)| {
            let mut spans = spans.as_ref()?.iter().copied();
            let mut next = || spans.next().expect("a span for each map and the path");
            let (mut t, mut clock) = (t, [1.0, 0.0, 0.0, 0.0]);
            for link in &track.links {
                match link {
                    Link::Shift(by) => t += by,
                    Link::Map(after, map) => {
                        let (span, by) = (next(), 1.0 / f64::from(map.knot));
                        if span == RUNS_ON {
                            continue;
                        }
                        let w = weights((t - after) * by - span as f64);
                        let points = std::array::from_fn(|i| map.points[span + i]);
                        let [a, b, c] = slopes(points, &w);
                        t = value(&points, &w);
                        clock = compose([a * by, b * by * by, c * by * by * by], clock);
                    }
                }
            }
            let span = next();
            Some(Place {
                span,
                weights: weights(t - span as f64),
                clock,
            })
        };
        self.tracks.iter().zip(spans).map(place).collect()
    }

    fn derivatives(&self, place: &Self::Place, j: usize) -> [f64; 4] {
        let Some((track, at)) = self.driven[j].and_then(|k| Some((k, place[k].as_ref()?))) else {
            return [0.0; 4];
        };
        let cp = self.tracks[track].control_points;
        let points = std::array::from_fn(|i| cp[(at.span + i) * self.dof + j]);
        compose(slopes(points, &at.weights), at.clock)
    }
}
