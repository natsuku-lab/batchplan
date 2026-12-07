//! What an ignored pair of links' meshes can do over the joint limits
//! ([`QualifyOptions::pair_meshes`](crate::QualifyOptions::pair_meshes)): proven apart by branch
//! and bound on their distance, found meeting and how deep, or neither.

use std::collections::BinaryHeap;

use glam::{Quat, Vec3};
use parry3d::math::Pose;
use parry3d::query;
use parry3d::shape::{ConvexPolyhedron, TriMesh as ParryMesh, TriMeshFlags};
use rayon::prelude::*;

use crate::description::TriMesh;
use crate::rng::Rng;
use crate::robot::{Fk, JointKind, Robot};
use crate::spheres::{self, Depths, PairMeshes};

/// What the meshes of each pair of links in `pairs` (`geometry`, per link, in its frame) can do
/// within the joint limits, the random choices seeded by `seed`: [`meeting`] proves them apart
/// or finds them touching; where it does neither, [`closest`] searches for contact. A pair found
/// touching anywhere (by the proof, the search, or one of the configurations of the joints between
/// the two links [`touching`] takes) is measured for how deep it goes ([`Probe::deepest`]).
pub(crate) fn measure(
    robot: &Robot,
    geometry: &[Vec<TriMesh>],
    pairs: &[(usize, usize)],
    seed: u64,
) -> Vec<PairMeshes> {
    let bodies: Vec<Option<Body>> = geometry.iter().map(|m| Body::new(m)).collect();
    let solids: Vec<_> = geometry.iter().map(|m| spheres::solids(m)).collect();
    let depths: Vec<Depths> = solids.iter().map(|s| Depths::new(s)).collect();
    let points: Vec<Vec<Vec3>> = geometry.iter().map(|m| surface(m)).collect();
    let probe = Probe {
        robot,
        depths: &depths,
        points: &points,
    };
    (pairs.par_iter())
        .map(|&(a, b)| {
            let mut met = vec![];
            let mut distance = f32::INFINITY;
            match meeting(robot, &bodies, &depths, a, b, PROOF_WORK) {
                Meeting::Never => return PairMeshes::Apart,
                Meeting::Met(q) => met.push(q),
                Meeting::Undecided => match closest(robot, &bodies, a, b, seed) {
                    Closest::Met(q) => met.push(q),
                    Closest::Apart(least) => distance = least,
                },
            }
            met.extend(touching(robot, &bodies, &depths, a, b, seed));
            if met.is_empty() {
                return PairMeshes::Undecided { distance };
            }
            PairMeshes::Meet {
                depth: probe.deepest(a, b, &met),
            }
        })
        .collect()
}

/// Configurations [`touching`] takes for a pair, at most: more than the 100,000 the depths it was
/// checked against were sampled over (the deepest of each pair's contacts among 100,000
/// configurations of the whole robot), so that a contact as rare as one in 10,000 is drawn about
/// thirteen times. A pair whose joints a grid covers more finely in fewer takes the grid instead
/// ([`grid`]).
const SAMPLES: usize = 1 << 17;

/// Of [`touching`]'s contacts, how many [`Probe::deepest`] measures, spread evenly over them.
const MEASURED: usize = 32;

/// How many of the deepest contacts measured [`Probe::deepest`] climbs from.
const CLIMBS: usize = 3;

/// Depth measurements [`Probe::deepest`] makes in its climbs for one pair, at most.
const CLIMB_WORK: usize = 600;

/// Configurations at which the meshes of links `a` and `b` (`bodies`, per link) touch, or one
/// lies inside the other ([`inside`], with `depths`, per link), in order,
/// of those over the joints that move them relative to each other (the others at the default):
/// the [`grid`] of the joints where it has no more than `SAMPLES` points, else `SAMPLES` drawn at
/// random, seeded by `seed` and the pair. Their bounding balls first, then their hulls (less the
/// hulls' slack), then the meshes themselves.
fn touching(
    robot: &Robot,
    bodies: &[Option<Body>],
    depths: &[Depths],
    a: usize,
    b: usize,
    seed: u64,
) -> Vec<Vec<f32>> {
    let seed = seed ^ ((a as u64) << 32 | b as u64);
    let (Some(body_a), Some(body_b)) = (&bodies[a], &bodies[b]) else {
        return vec![];
    };
    let dofs = between(robot, a, b);
    let steps = grid(robot, bodies, a, b, &dofs);
    let count = steps.as_ref().map_or(SAMPLES, |steps| {
        let points = steps.iter().map(|&n| n + 1);
        points.fold(1usize, |all, n| all.saturating_mul(n))
    });
    let (steps, count) = match steps {
        Some(steps) if count <= SAMPLES => (Some(steps), count),
        _ => (None, SAMPLES),
    };
    let draw = |k: usize| {
        let mut q = robot.default_q.clone();
        if let Some(steps) = &steps {
            // Point `k` of the grid, the first joint's index varying fastest.
            let mut rest = k;
            for (&dof, &n) in dofs.iter().zip(steps) {
                let (lo, hi) = turns(robot, dof);
                let at = rest % (n + 1);
                rest /= n + 1;
                let along = if n == 0 { 0.5 } else { at as f64 / n as f64 };
                q[dof] = (lo + (hi - lo) * along) as f32;
            }
            return q;
        }
        let mut rng = Rng::new(seed.wrapping_add((k as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
        for &dof in &dofs {
            let (lo, hi) = turns(robot, dof);
            q[dof] = rng.range(lo as f32, hi as f32);
        }
        q
    };
    let touches = |q: &Vec<f32>| {
        let fk = robot.fk(q);
        let ball =
            |link: usize, body: &Body| (fk.rot[link] * body.ball.0 + fk.pos[link], body.ball.1);
        let ((ca, ra), (cb, rb)) = (ball(a, body_a), ball(b, body_b));
        if f64::from(ca.distance(cb)) > ra + rb {
            return false;
        }
        let pose = |i: usize| Pose::from_parts(fk.pos[i], Quat::from_mat3(&fk.rot[i]));
        let (pa, pb) = (pose(a), pose(b));
        if let (Some((ha, sa)), Some((hb, sb))) = (&body_a.hull, &body_b.hull) {
            let d = query::distance(&pa, ha, &pb, hb).map_or(0.0, |d| f64::from(d.distance));
            if d - sa - sb > 0.0 {
                return false;
            }
        }
        query::distance(&pa, &body_a.mesh, &pb, &body_b.mesh).is_ok_and(|d| d.distance <= 0.0)
            || inside(&fk, (a, body_a), (b, body_b), depths)
    };
    (0..count)
        .into_par_iter()
        .map(draw)
        .filter(touches)
        .collect()
}

/// Per joint of `dofs` (those between links `a` and `b`, as [`between`] lists them), how many
/// equal steps across its range move no point of either link (`bodies`, per link) farther than
/// half of `SPACING`, the depth measure's resolution, while every other joint stays anywhere in
/// its range: the joint's part of [`motion`] over the whole of the ranges, a turn's lever arm from
/// its axis to the farthest of the links it carries times its travel each way (a slide's travel),
/// over a quarter of the spacing: at the whole spacing a step can pass over the deepest the
/// measure resolves, and some pairs read shallower than with `SAMPLES` drawn at random. `None`
/// where that part
/// is unbounded or not the joint's alone: a slide a continuous joint drives, or a continuous joint
/// that drives a follower other than one for one; or where a joint drives a follower on a curve
/// that is not linear, which equal steps move unevenly.
fn grid(
    robot: &Robot,
    bodies: &[Option<Body>],
    a: usize,
    b: usize,
    dofs: &[usize],
) -> Option<Vec<usize>> {
    let (Some(body_a), Some(body_b)) = (&bodies[a], &bodies[b]) else {
        return None;
    };
    let above = |link: usize| std::iter::successors(Some(link), |&l| robot.links[l].parent);
    let common = above(b).find(|&l| above(a).any(|m| m == l))?;
    let below = |link: usize| -> Vec<usize> { above(link).take_while(|&l| l != common).collect() };
    let mut q = robot.default_q.clone();
    for &dof in dofs {
        let (lo, hi) = turns(robot, dof);
        q[dof] = (0.5 * (lo + hi)) as f32;
    }
    let fk = robot.fk(&q);
    let ball = |link: usize, body: &Body| (fk.rot[link] * body.ball.0 + fk.pos[link], body.ball.1);
    let range = |dof: usize| turns(robot, dof);
    // Equal steps of a joint driving a follower on a curve move the follower unevenly.
    let curved = |l: usize| {
        robot.links[l]
            .joint
            .actuation()
            .is_some_and(|(_, c)| !c.is_linear())
    };
    if below(a).into_iter().chain(below(b)).any(curved) {
        return None;
    }
    let mut parts = vec![0.0; dofs.len()];
    for (link, body) in [(a, body_a), (b, body_b)] {
        let moved = motion(robot, ball(link, body), &below(link), (&q, &fk), range)?;
        let narrowed: f64 = moved.terms.iter().map(|&(_, term)| term).sum();
        // A joint whose part no cut narrows moves the link however the others are gridded.
        if moved.total > narrowed * (1.0 + 1e-9) + 1e-12 {
            return None;
        }
        for (dof, term) in moved.terms {
            parts[dofs.binary_search(&dof).ok()?] += term;
        }
    }
    let steps = |part: f64| (4.0 * part / f64::from(SPACING)).ceil();
    Some(
        parts
            .into_iter()
            .map(|part| steps(part).min(usize::MAX as f64) as usize)
            .collect(),
    )
}

/// What [`Probe::deepest`] measures depth with.
struct Probe<'a> {
    robot: &'a Robot,
    /// Per link: how deep points lie inside its geometry.
    depths: &'a [Depths<'a>],
    /// Per link: points over its surface, in its frame ([`surface`]).
    points: &'a [Vec<Vec3>],
}

impl Probe<'_> {
    /// How deep the meshes of links `a` and `b` meet at configuration `q` (meters): the deepest
    /// any of either link's surface points ([`surface`]) lies inside the other.
    fn depth(&self, a: usize, b: usize, q: &[f32]) -> f32 {
        let fk = self.robot.fk(q);
        let into = |from: usize, to: usize| {
            let (rot, pos) = (fk.rot[to].transpose(), fk.pos[to]);
            let inside =
                |&p: &Vec3| self.depths[to].at(rot * (fk.rot[from] * p + fk.pos[from] - pos));
            self.points[from].iter().map(inside).fold(0.0, f32::max)
        };
        into(a, b).max(into(b, a))
    }

    /// The deepest the meshes of links `a` and `b` are found to meet, from the configurations `met`
    /// where they touch: up to `MEASURED` of them measured, spread evenly, then from the `CLIMBS`
    /// deepest a climb over the joints between the two links (a step of 0.1 rad or m each way on
    /// each joint, kept where it goes deeper, halved where none does, down to 2 mrad), within
    /// `CLIMB_WORK` measurements. Evidence: a deeper meeting the climbs do not reach goes unseen.
    fn deepest(&self, a: usize, b: usize, met: &[Vec<f32>]) -> f32 {
        let robot = self.robot;
        let dofs = between(robot, a, b);
        let stride = met.len().div_ceil(MEASURED).max(1);
        let spread: Vec<&Vec<f32>> = met.iter().step_by(stride).collect();
        let mut measured: Vec<(f32, &Vec<f32>)> = spread
            .into_par_iter()
            .map(|q| (self.depth(a, b, q), q))
            .collect();
        measured.sort_by(|x, y| y.0.total_cmp(&x.0));
        let climb = |&(at, start): &(f32, &Vec<f32>)| {
            let (mut q, mut best, mut step) = (start.clone(), at, 0.1f32);
            let mut left = CLIMB_WORK / CLIMBS;
            while step > 0.002 && left >= 2 * dofs.len() {
                left -= 2 * dofs.len();
                let moves: Vec<Vec<f32>> = (dofs.iter())
                    .flat_map(|&dof| [step, -step].map(|s| (dof, s)))
                    .map(|(dof, s)| {
                        let mut next = q.clone();
                        let (lo, hi) = turns(robot, dof);
                        next[dof] = (next[dof] + s).clamp(lo as f32, hi as f32);
                        next
                    })
                    .collect();
                let depths: Vec<f32> = moves.par_iter().map(|m| self.depth(a, b, m)).collect();
                let deeper = (0..moves.len()).filter(|&k| depths[k] > best);
                match deeper.max_by(|&x, &y| depths[x].total_cmp(&depths[y]).then(y.cmp(&x))) {
                    Some(k) => (best, q) = (depths[k], moves[k].clone()),
                    None => step *= 0.5,
                }
            }
            best
        };
        let climbs = measured.par_iter().take(CLIMBS).map(climb);
        climbs.reduce(|| measured.first().map_or(0.0, |m| m.0), f32::max)
    }
}

/// Points over a link's meshes, in its frame, where [`Probe::depth`] measures: every vertex and
/// points across each triangle no more than `SPACING` apart along its longest side, thinned
/// evenly to `POINTS` at most. A contact shallower than the spacing can read as no depth.
fn surface(meshes: &[TriMesh]) -> Vec<Vec3> {
    let mut out = vec![];
    for m in meshes {
        out.extend(&m.vertices);
        for t in &m.triangles {
            let [a, b, c] = t.map(|i| m.vertices[i as usize]);
            let longest = (b - a).length().max((c - a).length()).max((c - b).length());
            let k = (longest / SPACING).ceil().max(1.0) as usize;
            for i in 0..=k {
                for j in 0..=(k - i) {
                    let (u, v) = (i as f32 / k as f32, j as f32 / k as f32);
                    out.push(a + (b - a) * u + (c - a) * v);
                }
            }
        }
    }
    if out.len() > POINTS {
        let stride = out.len() as f64 / POINTS as f64;
        out = (0..POINTS)
            .map(|i| out[(i as f64 * stride) as usize])
            .collect();
    }
    out
}

/// How far apart [`surface`]'s points lie across a triangle (meters), as the fit samples a link's
/// surface.
const SPACING: f32 = 0.003;

/// [`surface`]'s points per link, at most.
const POINTS: usize = 6000;

/// The actuated joints that move links `a` and `b` relative to each other: those below their
/// nearest common ancestor, in order.
fn between(robot: &Robot, a: usize, b: usize) -> Vec<usize> {
    let above = |link: usize| std::iter::successors(Some(link), |&l| robot.links[l].parent);
    let Some(common) = above(b).find(|&l| above(a).any(|m| m == l)) else {
        return vec![];
    };
    let mut dofs: Vec<usize> = (above(a).take_while(|&l| l != common))
        .chain(above(b).take_while(|&l| l != common))
        .filter_map(|l| robot.links[l].joint.actuation().map(|(dof, _)| dof))
        .collect();
    dofs.sort_unstable();
    dofs.dedup();
    dofs
}

/// The values joint `dof` takes, as [`meeting`] spans them: its limits, or for a continuous joint
/// the half turns either side of zero, which reach every angle.
fn turns(robot: &Robot, dof: usize) -> (f64, f64) {
    let [lo, hi] = robot.bounds(dof);
    if lo.is_finite() && hi.is_finite() {
        (f64::from(lo), f64::from(hi))
    } else {
        (-std::f64::consts::PI, std::f64::consts::PI)
    }
}

/// Distance queries [`closest`] makes for one pair, at most, in points visited as for
/// [`PROOF_WORK`].
const SEARCH_WORK: usize = PROOF_WORK;

/// Starts of [`closest`]'s descents: the default configuration and as many less one drawn at
/// random within the limits.
const SEARCH_STARTS: usize = 16;

/// The least distance between the meshes of links `a` and `b` (`bodies`, per link) a search for
/// contact finds, or where it brings them together, the configuration there: descents on their
/// distance over the joints between them, by its gradient (central differences of a thousandth of a
/// radian or a millimeter, a step halved where it does not lower the distance), from
/// `SEARCH_STARTS` configurations seeded by `seed` and the pair, within `SEARCH_WORK` points
/// visited. Evidence, not proof: a contact it misses is missed.
fn closest(robot: &Robot, bodies: &[Option<Body>], a: usize, b: usize, seed: u64) -> Closest {
    let (Some(body_a), Some(body_b)) = (&bodies[a], &bodies[b]) else {
        return Closest::Apart(f32::INFINITY);
    };
    let dofs = between(robot, a, b);
    let cost = body_a.mesh.indices().len() + body_b.mesh.indices().len();
    let mut left = SEARCH_WORK;
    let mut distance = |q: &[f32]| -> Option<f32> {
        left = left.checked_sub(cost)?;
        let fk = robot.fk(q);
        let pose = |i: usize| Pose::from_parts(fk.pos[i], Quat::from_mat3(&fk.rot[i]));
        let d = query::distance(&pose(a), &body_a.mesh, &pose(b), &body_b.mesh);
        Some(d.map_or(0.0, |d| d.distance))
    };
    let clamp = |q: &mut [f32]| {
        for &dof in &dofs {
            let [lo, hi] = robot.bounds(dof);
            q[dof] = q[dof].clamp(lo, hi);
        }
    };
    let mut rng = Rng::new(seed ^ ((a as u64) << 32 | b as u64));
    let mut least = f32::INFINITY;
    'starts: for start in 0..SEARCH_STARTS {
        let mut q = robot.default_q.clone();
        if start > 0 {
            for &dof in &dofs {
                q[dof] = rng.range(robot.lower[dof], robot.upper[dof]);
            }
        }
        let Some(mut at) = distance(&q) else { break };
        let mut step = 0.3f32;
        loop {
            least = least.min(at);
            if at <= 0.0 {
                return Closest::Met(q);
            }
            let mut gradient = vec![0.0f32; q.len()];
            for &dof in &dofs {
                let mut probe = |delta: f32| {
                    let mut moved = q.clone();
                    moved[dof] += delta;
                    clamp(&mut moved);
                    distance(&moved).map(|d| (d, moved[dof]))
                };
                let (Some((up, x_up)), Some((down, x_down))) = (probe(1e-3), probe(-1e-3)) else {
                    break 'starts;
                };
                if x_up > x_down {
                    gradient[dof] = (up - down) / (x_up - x_down);
                }
            }
            let norm = gradient.iter().map(|g| g * g).sum::<f32>().sqrt();
            if norm == 0.0 {
                continue 'starts;
            }
            loop {
                let mut next = q.clone();
                for &dof in &dofs {
                    next[dof] -= step * gradient[dof] / norm;
                }
                clamp(&mut next);
                let Some(there) = distance(&next) else {
                    break 'starts;
                };
                if there < at {
                    (q, at) = (next, there);
                    step *= 1.5;
                    break;
                }
                step *= 0.5;
                if step < 1e-3 {
                    continue 'starts;
                }
            }
        }
    }
    Closest::Apart(least)
}

/// What [`closest`] found of a pair.
enum Closest {
    /// The meshes touch at this configuration.
    Met(Vec<f32>),
    /// They came no nearer than this (meters).
    Apart(f32),
}

/// A link's meshes as one, for parry's queries; `None` where they have no triangles.
fn merged(meshes: &[TriMesh]) -> Option<ParryMesh> {
    let mut vertices = vec![];
    let mut triangles = vec![];
    for m in meshes {
        let base = vertices.len() as u32;
        vertices.extend(&m.vertices);
        triangles.extend(m.triangles.iter().map(|t| t.map(|i| i + base)));
    }
    ParryMesh::with_flags(vertices, triangles, TriMeshFlags::MERGE_DUPLICATE_VERTICES).ok()
}

/// Points [`meeting`]'s distance queries visit for one pair of links, at most. At 2^21 it proves
/// the Menagerie UR5e's one pair that cannot meet (undecided at 2^20), 16 of the fitted Panda's 45
/// non-adjacent pairs (22 at 2^24) and 40 of the 190 of the two-armed robot `test_mujoco.py`
/// builds (50 at 2^24); each doubling about doubles the time pairs that stay undecided take.
const PROOF_WORK: usize = 1 << 21;

/// How far above the true distance, as a share of itself, parry's GJK may stop: it returns once
/// its bounds lie within the square root of ten `f32` epsilons of each other, about 0.11%.
fn gjk_tolerance() -> f64 {
    (10.0 * f64::from(f32::EPSILON)).sqrt()
}

/// Whether, at the configuration `fk` gives, a vertex of link `a`'s mesh lies inside link `b`'s
/// solid or one of `b`'s inside `a`'s (`depths`, per link): where the meshes do not touch, one
/// lies wholly inside the other.
fn inside(
    fk: &Fk,
    (a, body_a): (usize, &Body),
    (b, body_b): (usize, &Body),
    depths: &[Depths],
) -> bool {
    let within = |from: usize, body: &Body, to: usize| {
        let Some(&p) = body.mesh.vertices().first() else {
            return false;
        };
        let world = fk.rot[from] * p + fk.pos[from];
        depths[to].at(fk.rot[to].transpose() * (world - fk.pos[to])) > 0.0
    };
    within(a, body_a, b) || within(b, body_b, a)
}

/// A link's geometry as [`meeting`] measures it, in the link's frame.
struct Body {
    /// Its meshes as one.
    mesh: ParryMesh,
    /// Their convex hull, and how far the farthest vertex lies outside it, which parry's hull can
    /// leave out: their meshes lie within that of the hull. `None` where they are flat.
    hull: Option<(ConvexPolyhedron, f64)>,
    /// A ball around its vertices, centered in their box: center and radius.
    ball: (Vec3, f64),
}

impl Body {
    fn new(meshes: &[TriMesh]) -> Option<Self> {
        let mesh = merged(meshes)?;
        let corners = (mesh.vertices().iter())
            .fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(lo, hi), &v| {
                (lo.min(v), hi.max(v))
            });
        let center = 0.5 * (corners.0 + corners.1);
        let radius = (mesh.vertices().iter())
            .map(|v| f64::from(v.distance(center)))
            .fold(0.0, f64::max);
        let hull = ConvexPolyhedron::from_convex_hull(mesh.vertices()).map(|hull| {
            use parry3d::query::PointQuery;

            let outside = |v: &Vec3| f64::from(hull.distance_to_local_point(*v, /* solid */ true));
            let slack = mesh.vertices().iter().map(outside).fold(0.0, f64::max);
            (hull, slack)
        });
        Some(Self {
            mesh,
            hull,
            ball: (center, radius),
        })
    }
}

/// What [`meeting`] found of a pair of links.
enum Meeting {
    /// Their meshes cannot meet at any joint values within the limits.
    Never,
    /// Their meshes touch at this configuration, within the limits.
    Met(Vec<f32>),
    /// Neither, within the queries allowed.
    Undecided,
}

/// Whether the meshes of links `a` and `b` (`bodies`, per link) can meet within the joint limits,
/// by branch and bound on their distance (Quinlan's free bubbles). A cell is a box of the ranges
/// of the actuated joints that move the two links relative to each other, below their nearest
/// common ancestor. At the cell's center the meshes lie at least `d` apart: their hulls' distance
/// less how far parry's hulls leave a vertex out, and where the hulls meet, the meshes' own, each
/// less the share of itself parry's distances may stop above the true one ([`gjk_tolerance`]);
/// where those touch, or a vertex of either lies inside the other's solid ([`inside`]), the pair
/// has met. Distances are between surfaces, so a link wholly inside another reads apart: the test
/// of a vertex covers it, once per cell, since over the cell neither can get inside the other
/// without crossing its surface, which the bound already rules out. Over the cell no point of a link moves, relative to the
/// ancestor, more than the sum over the joints of its chain of the joint's travel from the center
/// times the farthest any of the link's points can lie from its axis over the cell (one for a
/// slide; [`motion`]), since a turn moves a point no farther than its arc. So where `d` exceeds
/// the two links' sums, and the `f32` rounding of the kinematics (16 ulps of the links' distance
/// from the origin), no configuration of the cell brings them together. Elsewhere the actuated
/// joint with the largest part of the sums, its followers' included, has its range halved, up to
/// `work` points the distance queries visit: a hull query's hulls' points, a mesh query's
/// triangles.
fn meeting(
    robot: &Robot,
    bodies: &[Option<Body>],
    depths: &[Depths],
    a: usize,
    b: usize,
    work: usize,
) -> Meeting {
    let above = |link: usize| std::iter::successors(Some(link), |&l| robot.links[l].parent);
    let Some(common) = above(b).find(|&l| above(a).any(|m| m == l)) else {
        return Meeting::Undecided;
    };
    let (Some(body_a), Some(body_b)) = (&bodies[a], &bodies[b]) else {
        return Meeting::Undecided;
    };
    let below = |link: usize| -> Vec<usize> { above(link).take_while(|&l| l != common).collect() };
    let (chain_a, chain_b) = (below(a), below(b));
    let mut dofs: Vec<usize> = chain_a
        .iter()
        .chain(&chain_b)
        .filter_map(|&l| robot.links[l].joint.actuation().map(|(dof, _)| dof))
        .collect();
    dofs.sort_unstable();
    dofs.dedup();
    // Cells by how near their parent's center brought the links, nearest first: where they
    // meet, a touch is found soonest.
    let mut pending = BinaryHeap::from([Cell {
        apart: 0.0,
        ranges: dofs.iter().map(|&dof| turns(robot, dof)).collect(),
    }]);
    // Work in points visited: a hull query's are its hulls' points, a mesh query's its triangles.
    let points = |body: &Body| body.hull.as_ref().map_or(0, |(h, _)| h.points().len());
    let hull_cost = points(body_a) + points(body_b);
    let mesh_cost = body_a.mesh.indices().len() + body_b.mesh.indices().len();
    let mut left = work;
    while let Some(Cell { ranges, .. }) = pending.pop() {
        let of = |dof: usize| ranges[dofs.binary_search(&dof).expect("the chains' joints")];
        let mut q = robot.default_q.clone();
        for (&dof, &(lo, hi)) in dofs.iter().zip(&ranges) {
            q[dof] = (0.5 * (lo + hi)) as f32;
        }
        let fk = robot.fk(&q);
        let ball = |link: usize, body: &Body| {
            let center = fk.rot[link] * body.ball.0 + fk.pos[link];
            (center, body.ball.1)
        };
        let (ball_a, ball_b) = (ball(a, body_a), ball(b, body_b));
        let (Some(motion_a), Some(motion_b)) = (
            motion(robot, ball_a, &chain_a, (&q, &fk), of),
            motion(robot, ball_b, &chain_b, (&q, &fk), of),
        ) else {
            return Meeting::Undecided;
        };
        let size = f64::from(ball_a.0.length() + ball_b.0.length()) + ball_a.1 + ball_b.1;
        let needed = motion_a.total + motion_b.total + 16.0 * f64::from(f32::EPSILON) * size;
        // Parry's distances stop within this share of themselves above the true one.
        let short = |d: f64| d * (1.0 - gjk_tolerance());
        let pose = |i: usize| Pose::from_parts(fk.pos[i], Quat::from_mat3(&fk.rot[i]));
        let (pa, pb) = (pose(a), pose(b));
        let hulls = match (&body_a.hull, &body_b.hull) {
            (Some((ha, sa)), Some((hb, sb))) if left >= hull_cost => {
                left -= hull_cost;
                let d = query::distance(&pa, ha, &pb, hb).map_or(0.0, |d| f64::from(d.distance));
                short(d) - sa - sb
            }
            _ => 0.0,
        };
        if hulls > needed {
            continue;
        }
        // Only where the hulls meet does a mesh's concavity matter: elsewhere the cut is cheaper.
        if hulls <= 0.0 {
            if left < mesh_cost {
                return Meeting::Undecided;
            }
            left -= mesh_cost;
            let meshes = query::distance(&pa, &body_a.mesh, &pb, &body_b.mesh)
                .map_or(0.0, |d| f64::from(d.distance));
            if meshes <= 0.0 || inside(&fk, (a, body_a), (b, body_b), depths) {
                return Meeting::Met(q);
            }
            if short(meshes) > needed {
                continue;
            }
        }
        let apart = hulls;
        // Each actuated joint's part of the motion, its followers' included.
        let mut parts = vec![0.0; dofs.len()];
        for &(dof, term) in motion_a.terms.iter().chain(&motion_b.terms) {
            parts[dofs.binary_search(&dof).expect("the chains' joints")] += term;
        }
        let widest = (0..dofs.len()).max_by(|&x, &y| parts[x].total_cmp(&parts[y]));
        let Some(i) = widest.filter(|&i| parts[i] > 0.0) else {
            return Meeting::Undecided;
        };
        let (lo, hi) = ranges[i];
        let middle = 0.5 * (lo + hi);
        for half in [(lo, middle), (middle, hi)] {
            let mut cut = ranges.clone();
            cut[i] = half;
            pending.push(Cell { apart, ranges: cut });
        }
    }
    Meeting::Never
}

/// A cell of [`meeting`]'s, and how far apart its parent's center held the links.
struct Cell {
    apart: f64,
    ranges: Vec<(f64, f64)>,
}

impl PartialEq for Cell {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for Cell {}

impl PartialOrd for Cell {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Cell {
    /// The nearer, the greater: the heap pops it first.
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other.apart.total_cmp(&self.apart)
    }
}

/// How far a link's points can move over a cell of [`meeting`], from where they are at its center.
struct Motion {
    /// At most, relative to the frame `chain` hangs from.
    total: f64,
    /// Per joint of the chain whose range a cut narrows: its actuated joint and its part of
    /// `total`.
    terms: Vec<(usize, f64)>,
}

/// The [`Motion`] of a link whose points lie in `ball` (center and radius at the cell's center,
/// in the world) over the cell whose actuated joints span `range(dof)`, from configuration
/// `center` (`fk` there): the links of `chain` from the link up. A turn of joint `j` moves a point
/// by at most its distance from the axis times the turn, and over the cell that distance is at
/// most how far the ball's center lies from the axis at the cell's center, plus the radius, plus
/// how far the joints below `j` move the link. `None` where a slide a continuous joint drives
/// leaves it unbounded.
fn motion(
    robot: &Robot,
    (middle, radius): (Vec3, f64),
    chain: &[usize],
    (center, fk): (&[f32], &Fk),
    range: impl Fn(usize) -> (f64, f64),
) -> Option<Motion> {
    let (mut total, mut terms) = (0.0, vec![]);
    for &k in chain {
        let l = &robot.links[k];
        let Some((dof, curve)) = l.joint.actuation() else {
            continue;
        };
        let ((lo, hi), narrows) = joint_values(robot, k, &range)?;
        let at = f64::from(curve.value(center[dof]));
        let travel = (hi - at).max(at - lo).max(0.0);
        let term = match l.joint {
            JointKind::Prismatic { .. } => travel,
            JointKind::Fixed | JointKind::Revolute { .. } => {
                let (axis, from) = (fk.axis[k], middle - fk.pos[k]);
                let off_axis = f64::from((from - axis * axis.dot(from)).length());
                (off_axis + radius + total) * travel
            }
        };
        total += term;
        if narrows {
            terms.push((dof, term));
        }
    }
    Some(Motion { total, terms })
}

/// The values link `link`'s joint takes while each actuated joint `dof` is within `range(dof)`,
/// and whether cutting that range narrows them: `(0, 0)` for a fixed joint, a whole turn for one
/// a continuous joint drives other than one for one, `None` for a slide a continuous joint
/// drives. A curve that is not linear is bounded by its values at 16 points and its steepest
/// slope between them.
fn joint_values(
    robot: &Robot,
    link: usize,
    range: impl Fn(usize) -> (f64, f64),
) -> Option<((f64, f64), bool)> {
    let (dof, curve, turns) = match robot.links[link].joint {
        JointKind::Fixed => return Some(((0.0, 0.0), false)),
        JointKind::Revolute { dof, curve, .. } => (dof, curve, true),
        JointKind::Prismatic { dof, curve, .. } => (dof, curve, false),
    };
    let one_for_one = curve.is_linear() && curve.0[1].abs() == 1.0;
    if robot.continuous[dof] && !one_for_one {
        let whole = (-std::f64::consts::PI, std::f64::consts::PI);
        return turns.then_some((whole, false));
    }
    let (lo, hi) = range(dof);
    let c = curve.0.map(f64::from);
    let value = |x: f64| c[0] + x * (c[1] + x * (c[2] + x * (c[3] + x * c[4])));
    if curve.is_linear() {
        let (a, b) = (value(lo), value(hi));
        return Some(((a.min(b), a.max(b)), true));
    }
    const POINTS: usize = 16;
    let step = (hi - lo) / POINTS as f64;
    let m = lo.abs().max(hi.abs());
    let steepest =
        c[1].abs() + m * (2.0 * c[2].abs() + m * (3.0 * c[3].abs() + m * 4.0 * c[4].abs()));
    let values = (0..=POINTS).map(|k| value(lo + step * k as f64));
    let (least, most) = values.fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| {
        (a.min(v), b.max(v))
    });
    let slack = 0.5 * step * steepest;
    Some(((least - slack, most + slack), true))
}
