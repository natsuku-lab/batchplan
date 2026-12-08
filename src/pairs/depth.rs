//! Penetration-depth probing for `Robot::qualify` (`pair_meshes`), built on `PairChains`.

use glam::Vec3;
use rayon::prelude::*;

use super::bvh::build_bodies;
use super::prove::{Meeting, PairChains};
use crate::description::TriMesh;
use crate::rng::Rng;
use crate::robot::Robot;
use crate::spheres::{self, Depths, PairMeshes};

/// Branch-and-bound cells `measure` allows per pair when qualifying a robot.
const QUALIFY_CELLS: usize = 64_000;

/// Additional random configurations checked to seed depth climbs when a pair is known to meet.
const DEPTH_SAMPLES: usize = 4096;

/// Of sampled contacts, how many [`Probe::deepest`] measures, spread evenly over them.
const MEASURED: usize = 32;

/// How many of the deepest contacts measured [`Probe::deepest`] climbs from.
const CLIMBS: usize = 3;

/// Depth measurements [`Probe::deepest`] makes in its climbs for one pair, at most.
const CLIMB_WORK: usize = 600;

const SPACING: f32 = 0.003;
const POINTS: usize = 6000;

/// What the meshes of each pair of links in `pairs` (`geometry`, per link, in its frame) can do
/// within the joint limits, the random choices seeded by `seed`: exact proof of separation, or
/// contact found and measured for penetration depth, or neither within the cell budget.
pub(crate) fn measure(
    robot: &Robot,
    geometry: &[Vec<TriMesh>],
    pairs: &[(usize, usize)],
    seed: u64,
) -> Vec<PairMeshes> {
    let mut used = vec![false; robot.links.len()];
    for &(a, b) in pairs {
        used[a] = true;
        used[b] = true;
    }
    let bodies = build_bodies(robot, geometry, &used);
    let solids: Vec<_> = geometry.par_iter().map(|m| spheres::solids(m)).collect();
    let depths: Vec<Depths> = solids.iter().map(|s| Depths::new(s)).collect();
    let points: Vec<Vec<Vec3>> = geometry.par_iter().map(|m| surface(m)).collect();
    let probe = Probe {
        robot,
        depths: &depths,
        points: &points,
    };
    pairs
        .par_iter()
        .map(|&(a, b)| {
            let Some(chains) = PairChains::new(robot, &bodies, a, b) else {
                return PairMeshes::Undecided {
                    distance: f32::INFINITY,
                };
            };
            if chains.root_swept_apart() {
                return PairMeshes::Apart;
            }
            let pair_seed = seed ^ ((a as u64) << 32 | b as u64);
            let mut met = Vec::new();
            if let Some(q) = chains.find_contact(pair_seed) {
                met.push(q);
            } else {
                match chains.prove(QUALIFY_CELLS) {
                    Meeting::Never => return PairMeshes::Apart,
                    Meeting::Met(q) => met.push(q),
                    Meeting::Undecided => {
                        let least = least_distance(&chains, pair_seed);
                        return PairMeshes::Undecided { distance: least };
                    }
                }
            }
            met.extend(sample_contacts(&chains, pair_seed));
            PairMeshes::Meet {
                depth: probe.deepest(&chains, a, b, &met),
            }
        })
        .collect()
}

/// Least distance observed over starts when a pair stays undecided.
fn least_distance(chains: &PairChains, seed: u64) -> f32 {
    let mut least = f64::INFINITY;
    let mut q = chains.robot.default_q.clone();
    chains.for_each_start(seed, 256, &mut q, &mut |q| {
        if let Some(distance) = chains.distance_at(q) {
            least = least.min(distance);
        }
        false
    });
    least as f32
}

/// Samples additional contacts of a known-colliding pair so `Probe::deepest` starts across its
/// contact region.
fn sample_contacts(chains: &PairChains, seed: u64) -> Vec<Vec<f32>> {
    let mut out = Vec::new();
    let mut rng = Rng::new(seed ^ 0x517c_c1b7_2722_0a95);
    for _ in 0..DEPTH_SAMPLES {
        let mut q = chains.robot.default_q.clone();
        for (&dof, &(lo, hi)) in chains.dofs.iter().zip(&chains.root) {
            q[dof] = rng.range(lo as f32, hi as f32);
        }
        if chains.touches_at(&q).1 {
            out.push(q);
            if out.len() >= MEASURED * 4 {
                break;
            }
        }
    }
    out
}

/// What [`Probe::deepest`] measures depth with.
struct Probe<'a> {
    robot: &'a Robot,
    depths: &'a [Depths<'a>],
    points: &'a [Vec<Vec3>],
}

impl Probe<'_> {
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

    fn deepest(&self, chains: &PairChains, a: usize, b: usize, met: &[Vec<f32>]) -> f32 {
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
            while step > 0.002 && left >= 2 * chains.dofs.len() && !chains.dofs.is_empty() {
                left -= 2 * chains.dofs.len();
                let moves: Vec<Vec<f32>> = chains
                    .dofs
                    .iter()
                    .zip(&chains.root)
                    .flat_map(|(&dof, &(lo, hi))| [step, -step].map(move |s| (dof, lo, hi, s)))
                    .map(|(dof, lo, hi, s)| {
                        let mut next = q.clone();
                        next[dof] = (next[dof] + s).clamp(lo as f32, hi as f32);
                        next
                    })
                    .collect();
                let depths: Vec<f32> = moves.par_iter().map(|m| self.depth(a, b, m)).collect();
                let deeper = (0..moves.len()).filter(|&k| depths[k] > best);
                match deeper.max_by(|&x, &y| depths[x].total_cmp(&depths[y]).then(y.cmp(&x))) {
                    Some(k) => {
                        best = depths[k];
                        q.clone_from(&moves[k]);
                    }
                    None => step *= 0.5,
                }
            }
            best
        };
        let climbs = measured.par_iter().take(CLIMBS).map(climb);
        climbs.reduce(|| measured.first().map_or(0.0, |m| m.0), f32::max)
    }
}

/// Points over a link's meshes, in its frame, where [`Probe::depth`] measures.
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
