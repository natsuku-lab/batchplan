//! Collision checking for eight configurations at a time on the CPU, in SIMD lanes
//! (`fearless_simd::f32x8`, on the widest instructions the CPU has, chosen when the program runs):
//! forward kinematics, link-bound gating, and world and self clearance. The math is
//! `cpu::collision`'s without cost or gradient. The CPU device's clearances and edge checks run
//! here. `cpu::collision` stays the line-by-line twin of the GPU kernels, and tests hold the two
//! together.

// What runs inside a dispatched SIMD level is `#[inline(always)]`: each function here generic over
// the level that does not enter it again (`vectorize`), each closure `vectorize` takes, and those
// of `edges.rs` and `rrt/connect.rs` that the searches run at it. Left to the compiler,
// `Device::clearance` of 16,384 configurations among tabletops took 10 to 12 times as long on one
// thread of a Ryzen AI Max+ 395, its helpers compiled without the level dispatched to, and 6% to
// 15% longer on an M3 Max, at one codegen unit and at sixteen. The functions that enter the level
// again (the `*_clustered`, `*_guarded` and `grids_*` passes, `edges::keeps_apart`) are not, each
// for the reason its comment gives.

use fearless_simd::prelude::*;
use fearless_simd::{Level, Simd, f32x8};
use glam::{Mat3, Vec3};

use crate::constraint::Region;
use crate::cpu::{CpuWorld, GridBox, PlacedGrid, Prepared};
use crate::robot::{CLUSTER_SIZE, JointKind, Robot};
use crate::sdf;
use crate::world::FAR;

/// Configurations per call.
pub(crate) const LANES: usize = 8;

type F<S> = f32x8<S>;

/// Eight lanes kept in memory between calls, which may run at different SIMD levels.
#[derive(Clone, Copy)]
#[repr(C, align(32))]
struct Stored([f32; LANES]);

const STORED_ZERO: Stored = Stored([0.0; LANES]);

#[inline(always)]
fn load<S: Simd>(simd: S, v: &Stored) -> F<S> {
    F::simd_from(simd, v.0)
}

#[inline(always)]
fn store<S: Simd>(v: F<S>) -> Stored {
    Stored(v.into())
}

#[derive(Clone, Copy)]
struct V3<S: Simd> {
    x: F<S>,
    y: F<S>,
    z: F<S>,
}

impl<S: Simd> V3<S> {
    #[inline(always)]
    fn splat(simd: S, v: Vec3) -> Self {
        Self {
            x: F::splat(simd, v.x),
            y: F::splat(simd, v.y),
            z: F::splat(simd, v.z),
        }
    }

    #[inline(always)]
    fn load(simd: S, v: &[Stored; 3]) -> Self {
        Self {
            x: load(simd, &v[0]),
            y: load(simd, &v[1]),
            z: load(simd, &v[2]),
        }
    }

    #[inline(always)]
    fn store(self) -> [Stored; 3] {
        [store(self.x), store(self.y), store(self.z)]
    }

    #[inline(always)]
    fn add(self, o: Self) -> Self {
        Self {
            x: self.x + o.x,
            y: self.y + o.y,
            z: self.z + o.z,
        }
    }

    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        Self {
            x: self.x - o.x,
            y: self.y - o.y,
            z: self.z - o.z,
        }
    }

    #[inline(always)]
    fn scale(self, s: F<S>) -> Self {
        Self {
            x: self.x * s,
            y: self.y * s,
            z: self.z * s,
        }
    }

    #[inline(always)]
    fn length_squared(self) -> F<S> {
        self.x * self.x + self.y * self.y + self.z * self.z
    }

    #[inline(always)]
    fn length(self) -> F<S> {
        self.length_squared().sqrt()
    }

    /// `rᵀ * (self - c)` for a constant rotation `r`: the point in a frame placed at `c`.
    #[inline(always)]
    fn into_frame(self, r: &Mat3, c: Vec3) -> Self {
        let d = self.sub(V3::splat(self.x.simd, c));
        Self {
            x: d.dot(r.x_axis),
            y: d.dot(r.y_axis),
            z: d.dot(r.z_axis),
        }
    }

    /// `into_frame` for a frame turned about z only (`Prepared::Cuboid::upright`): the terms with
    /// its zeros dropped, which leaves every coordinate as `into_frame` computes it.
    #[inline(always)]
    fn into_upright_frame(self, r: &Mat3, c: Vec3) -> Self {
        let d = self.sub(V3::splat(self.x.simd, c));
        Self {
            x: d.x * r.x_axis.x + d.y * r.x_axis.y,
            y: d.x * r.y_axis.x + d.y * r.y_axis.y,
            z: d.z,
        }
    }

    /// `self · a` for a constant `a`.
    #[inline(always)]
    fn dot(self, a: Vec3) -> F<S> {
        self.x * a.x + self.y * a.y + self.z * a.z
    }

    #[inline(always)]
    fn dot_lanes(self, o: Self) -> F<S> {
        self.x * o.x + self.y * o.y + self.z * o.z
    }
}

/// A rotation per lane, by columns.
#[derive(Clone, Copy)]
struct M3<S: Simd>([V3<S>; 3]);

impl<S: Simd> M3<S> {
    #[inline(always)]
    fn splat(simd: S, m: Mat3) -> Self {
        Self([
            V3::splat(simd, m.x_axis),
            V3::splat(simd, m.y_axis),
            V3::splat(simd, m.z_axis),
        ])
    }

    #[inline(always)]
    fn load(simd: S, m: &[[Stored; 3]; 3]) -> Self {
        Self([
            V3::load(simd, &m[0]),
            V3::load(simd, &m[1]),
            V3::load(simd, &m[2]),
        ])
    }

    #[inline(always)]
    fn store(self) -> [[Stored; 3]; 3] {
        self.0.map(V3::store)
    }

    /// `self * v` for a constant `v`.
    #[inline(always)]
    fn times(&self, v: Vec3) -> V3<S> {
        let [a, b, c] = self.0;
        let simd = a.x.simd;
        a.scale(F::splat(simd, v.x))
            .add(b.scale(F::splat(simd, v.y)))
            .add(c.scale(F::splat(simd, v.z)))
    }

    #[inline(always)]
    fn times_lanes(&self, v: V3<S>) -> V3<S> {
        let [a, b, c] = self.0;
        a.scale(v.x).add(b.scale(v.y)).add(c.scale(v.z))
    }

    #[inline(always)]
    fn times_matrix(&self, m: Mat3) -> Self {
        Self([
            self.times(m.x_axis),
            self.times(m.y_axis),
            self.times(m.z_axis),
        ])
    }

    #[inline(always)]
    fn times_lanes_matrix(&self, m: &M3<S>) -> Self {
        Self([
            self.times_lanes(m.0[0]),
            self.times_lanes(m.0[1]),
            self.times_lanes(m.0[2]),
        ])
    }
}

/// A link's joint, prepared for lanes.
#[derive(Clone, Debug)]
enum Joint {
    Fixed {
        rot: Mat3,
        trans: Vec3,
    },
    /// A revolute joint about its frame's z axis (`negative`: -z), as most robot descriptions
    /// write them: the rotation relative to the parent is `origin * Rz(angle)`, so the parent's
    /// rotation times `origin` turns in the plane of its first two columns, in 40% fewer operations
    /// than `Revolute`'s.
    RevoluteZ {
        dof: usize,
        curve: [f32; 5],
        trans: Vec3,
        origin: Mat3,
        negative: bool,
    },
    /// The rotation relative to the parent is `fixed + cos(angle) * cos + sin(angle) * sin`:
    /// Rodrigues' formula with the joint origin folded in.
    Revolute {
        dof: usize,
        curve: [f32; 5],
        trans: Vec3,
        fixed: Mat3,
        cos: Mat3,
        sin: Mat3,
    },
    /// `axis` is in the parent's frame (the joint origin applied).
    Prismatic {
        dof: usize,
        curve: [f32; 5],
        rot: Mat3,
        trans: Vec3,
        axis: Vec3,
    },
}

impl Joint {
    fn dof(&self) -> Option<usize> {
        match *self {
            Joint::Fixed { .. } => None,
            Joint::RevoluteZ { dof, .. }
            | Joint::Revolute { dof, .. }
            | Joint::Prismatic { dof, .. } => Some(dof),
        }
    }
}

#[derive(Clone, Debug)]
struct LaneLink {
    parent: Option<usize>,
    joint: Joint,
}

/// A robot prepared for lanes.
#[derive(Clone, Debug)]
pub(crate) struct Lanes {
    dof: usize,
    links: Vec<LaneLink>,
    /// Links checked against the world: each with its spheres `first..first + count` and its
    /// bounding sphere in its frame.
    world_links: Vec<(usize, usize, usize, [f32; 4])>,
    /// Sphere centres in their link's frame, and their radii with and without the self buffer.
    centers: Vec<Vec3>,
    radius: Vec<f32>,
    self_radius: Vec<f32>,
    /// Each link's spheres, `first..end`.
    link_spheres: Vec<(usize, usize)>,
    /// Link pairs checked for self-collision: `(outer, inner, rsum, rsum_sq)` with `inner`'s
    /// bounding sphere no wider than `outer`'s.
    pairs: Vec<(usize, usize, f32, f32)>,
    /// Unique link indices appearing in `pairs`, so self-collision populates their world bounding
    /// sphere centres once before looping over `pairs`.
    pair_links: Vec<usize>,
    /// Spatial sub-clusters per link (`[x, y, z, radius]` in link frame), indexed by
    /// `cluster_ranges`.
    clusters: Vec<[f32; 4]>,
    cluster_ranges: Vec<(usize, usize)>,
    /// Whether any link spans more than one spatial cluster (`> CLUSTER_MIN` spheres).
    has_clusters: bool,
    bounds: Vec<[f32; 4]>,
    /// The widest SIMD instructions the CPU has.
    level: Level,
    /// What `clearance` costs per configuration (`clearance_work`).
    work: usize,
}

/// Per-call lane buffers shared across `clearance`, `keeps_with` and `keeps_held_with`.
struct LaneState {
    q: Vec<Stored>,
    rot: Vec<[[Stored; 3]; 3]>,
    pos: Vec<[Stored; 3]>,
    centers: Vec<[Stored; 3]>,
    /// Whether each link's sphere centres are in `centers` for the configurations loaded.
    placed: Vec<bool>,
    /// Each link's spatial cluster centres, and whether they are placed for the configurations
    /// loaded.
    cluster_centers: Vec<[Stored; 3]>,
    clusters_placed: Vec<bool>,
    /// Whether each spatial cluster's sphere centres (`start..end`) are in `centers` for the
    /// configurations loaded, so overlapping clusters transform only their own spheres rather than
    /// the whole link.
    cluster_spheres_placed: Vec<bool>,
    /// Each link's bounding sphere's centre, and whether it is there for the configurations
    /// loaded.
    bound: Vec<[Stored; 3]>,
    bounded: Vec<bool>,
    #[cfg(test)]
    fk_evals: Vec<usize>,
    #[cfg(test)]
    placements: Vec<usize>,
    #[cfg(test)]
    stationary_world_checks: usize,
    #[cfg(test)]
    stationary_pair_checks: usize,
}

/// Monotone finite margin bounds cached for a stationary held state: no real float can collide
/// with an unknown (`None`) bound.
#[derive(Default)]
struct MarginBounds {
    clear_at: Option<f32>,
    blocked_at: Option<f32>,
}

impl MarginBounds {
    fn reset(&mut self) {
        self.clear_at = None;
        self.blocked_at = None;
    }
}

/// Cached partition and stationary-link checks for consecutive held queries that share their
/// values on a set of joints: stationary transforms, bounds and spheres live in `LaneState` and
/// stay intact across calls while only moving links and active pairs are updated and checked.
#[derive(Default)]
struct HeldCache {
    active: bool,
    held: Vec<bool>,
    held_q: Vec<u32>,
    moving_dofs: Vec<usize>,
    link_moves: Vec<bool>,
    moving_links: Vec<usize>,
    stationary_links: Vec<usize>,
    moving_world_links: Vec<(usize, usize, usize, [f32; 4])>,
    stationary_world_links: Vec<(usize, usize, usize, [f32; 4])>,
    moving_pair_links: Vec<usize>,
    stationary_pair_links: Vec<usize>,
    active_pairs: Vec<(usize, usize, f32, f32)>,
    stationary_pairs: Vec<(usize, usize, f32, f32)>,
    /// World index this cache's stationary-world thresholds apply to (`None` when uncached).
    world_key: Option<usize>,
    /// Largest finite world margin proven clear and smallest proven blocked.
    world_margins: MarginBounds,
    /// Largest finite self-collision `apart` margin proven clear and smallest proven blocked.
    apart_margins: MarginBounds,
}

impl HeldCache {
    fn partition(&mut self, lanes: &Lanes, held: &[bool]) {
        self.held.clear();
        self.held.extend_from_slice(held);
        self.moving_dofs.clear();
        for (j, &h) in held.iter().enumerate() {
            if !h {
                self.moving_dofs.push(j);
            }
        }
        self.link_moves.clear();
        self.link_moves.resize(lanes.links.len(), false);
        self.moving_links.clear();
        self.stationary_links.clear();
        for (i, link) in lanes.links.iter().enumerate() {
            let moves = link.parent.is_some_and(|p| self.link_moves[p])
                || link.joint.dof().is_some_and(|dof| !held[dof]);
            self.link_moves[i] = moves;
            if moves {
                self.moving_links.push(i);
            } else {
                self.stationary_links.push(i);
            }
        }
        self.moving_world_links.clear();
        self.stationary_world_links.clear();
        for &entry in &lanes.world_links {
            if self.link_moves[entry.0] {
                self.moving_world_links.push(entry);
            } else {
                self.stationary_world_links.push(entry);
            }
        }
        self.moving_pair_links.clear();
        self.stationary_pair_links.clear();
        for &link in &lanes.pair_links {
            if self.link_moves[link] {
                self.moving_pair_links.push(link);
            } else {
                self.stationary_pair_links.push(link);
            }
        }
        self.active_pairs.clear();
        self.stationary_pairs.clear();
        for &pair in &lanes.pairs {
            if self.link_moves[pair.0] || self.link_moves[pair.1] {
                self.active_pairs.push(pair);
            } else {
                self.stationary_pairs.push(pair);
            }
        }
    }
}

/// Working memory for one call.
pub(crate) struct LaneScratch {
    state: LaneState,
    held: Option<Box<HeldCache>>,
}

impl LaneScratch {
    /// Clears cached stationary-world thresholds when entering a new slice of prepared worlds.
    pub(crate) fn clear_held_world(&mut self) {
        if let Some(cache) = &mut self.held {
            cache.world_key = None;
            cache.world_margins.reset();
        }
    }

    #[cfg(test)]
    pub(crate) fn reset_counts(&mut self) {
        self.state.fk_evals.fill(0);
        self.state.placements.fill(0);
        self.state.stationary_world_checks = 0;
        self.state.stationary_pair_checks = 0;
    }

    #[cfg(test)]
    pub(crate) fn fk_evals(&self) -> &[usize] {
        &self.state.fk_evals
    }

    #[cfg(test)]
    pub(crate) fn placements(&self) -> &[usize] {
        &self.state.placements
    }

    #[cfg(test)]
    pub(crate) fn stationary_world_checks(&self) -> usize {
        self.state.stationary_world_checks
    }

    #[cfg(test)]
    pub(crate) fn stationary_pair_checks(&self) -> usize {
        self.state.stationary_pair_checks
    }
}

impl Lanes {
    pub(crate) fn new(robot: &Robot) -> Self {
        let links = robot
            .links
            .iter()
            .map(|l| {
                let (o, trans) = (l.origin.rot, l.origin.trans);
                let joint = match l.joint {
                    JointKind::Fixed => Joint::Fixed { rot: o, trans },
                    JointKind::Revolute {
                        dof,
                        axis: a,
                        curve,
                    } if a.x.abs() < 1e-6 && a.y.abs() < 1e-6 && (a.z.abs() - 1.0).abs() < 1e-6 => {
                        Joint::RevoluteZ {
                            dof,
                            curve: curve.0,
                            trans,
                            origin: o,
                            negative: a.z < 0.0,
                        }
                    }
                    JointKind::Revolute {
                        dof,
                        axis: a,
                        curve,
                    } => {
                        let outer = Mat3::from_cols(a * a.x, a * a.y, a * a.z);
                        let cross = Mat3::from_cols(
                            Vec3::new(0.0, a.z, -a.y),
                            Vec3::new(-a.z, 0.0, a.x),
                            Vec3::new(a.y, -a.x, 0.0),
                        );
                        Joint::Revolute {
                            dof,
                            curve: curve.0,
                            trans,
                            fixed: o * outer,
                            cos: o * (Mat3::IDENTITY - outer),
                            sin: o * cross,
                        }
                    }
                    JointKind::Prismatic { dof, axis, curve } => Joint::Prismatic {
                        dof,
                        curve: curve.0,
                        rot: o,
                        trans,
                        axis: o * axis,
                    },
                };
                LaneLink {
                    parent: l.parent,
                    joint,
                }
            })
            .collect();
        let world_links = robot
            .sphere_ranges
            .iter()
            .enumerate()
            .filter(|&(link, &[_, count])| count > 0 && !robot.links[link].chain.is_empty())
            .map(|(link, &[first, count])| {
                let [x, y, z, radius] = robot.link_bounds[link];
                (
                    link,
                    first as usize,
                    (first + count) as usize,
                    [x, y, z, radius.max(POINT)],
                )
            })
            .collect();
        let pairs: Vec<(usize, usize, f32, f32)> = robot
            .self_link_pairs
            .iter()
            .map(|lp| {
                let (a, b) = (lp.a as usize, lp.b as usize);
                let (outer, inner) = if robot.link_bounds[a][3] < robot.link_bounds[b][3] {
                    (b, a)
                } else {
                    (a, b)
                };
                let rsum = robot.link_bounds[outer][3] + robot.link_bounds[inner][3];
                (outer, inner, rsum, rsum * rsum)
            })
            .collect();
        let mut seen_pair_link = vec![false; robot.links.len()];
        for &(a, b, _, _) in &pairs {
            seen_pair_link[a] = true;
            seen_pair_link[b] = true;
        }
        let pair_links: Vec<usize> = seen_pair_link
            .into_iter()
            .enumerate()
            .filter_map(|(i, used)| used.then_some(i))
            .collect();
        let cluster_ranges: Vec<(usize, usize)> = robot
            .cluster_ranges
            .iter()
            .map(|&[first, count]| (first as usize, count as usize))
            .collect();
        let pair_work: usize = robot
            .self_link_pairs
            .iter()
            .map(|lp| {
                let (a, b) = (
                    cluster_ranges[lp.a as usize].1,
                    cluster_ranges[lp.b as usize].1,
                );
                if a > 1 || b > 1 {
                    a * b
                } else {
                    lp.count as usize
                }
            })
            .sum();
        let work = 36 * robot.links.len() + 4 * robot.spheres.len() + pair_work;
        Self {
            dof: robot.dof(),
            links,
            world_links,
            centers: robot.spheres.iter().map(|s| s.center).collect(),
            link_spheres: robot
                .sphere_ranges
                .iter()
                .map(|&[first, count]| (first as usize, (first + count) as usize))
                .collect(),
            radius: robot.spheres.iter().map(|s| s.radius.max(POINT)).collect(),
            self_radius: robot
                .spheres
                .iter()
                .map(|s| s.radius + s.self_buffer)
                .collect(),
            pairs,
            pair_links,
            clusters: robot.link_clusters.clone(),
            cluster_ranges,
            has_clusters: robot.has_clusters,
            bounds: robot.link_bounds.clone(),
            level: Level::new(),
            work,
        }
    }

    pub(crate) fn dof(&self) -> usize {
        self.dof
    }

    /// What `clearance` costs per configuration, in pairs of spheres checked: forward kinematics
    /// takes as long per link as 36 pairs, placing a sphere as 4, and the self check one for each
    /// pair of spheres of the link pairs it checks, or for a pair with a link split into clusters
    /// one for each pair of their clusters, whose bounds keep most of their spheres' pairs
    /// unchecked. Fitted to the calling thread's time per configuration of 13 robots (with
    /// `Robot::attach`'s spheres, and with none), random configurations in an empty world and
    /// among a table's boxes, on an M3 Max and a Ryzen AI Max+ 395: the count holds each robot's
    /// time against the Panda's within 2.4 times, where the spheres alone are off by up to 12.
    /// Where most of a robot's count is pairs of links of up to 64 spheres, which are not split,
    /// it runs over: two Pandas fitted to 512 spheres each count 6 to 8 times their time against
    /// the Panda's and two UR5e arms so fitted 2 to 3 times, so their batches of 9 to 16
    /// configurations go to the pool, where nine take 0.81 to 1.03 of the calling thread's time
    /// and sixteen 0.64 to 0.82. A world's obstacles add work it leaves out: among 24 boxes more
    /// the Panda's time grows 2.6 to 3 times and two arms' or a bare robot's not at all, so there
    /// it is off by up to 4.2.
    pub(crate) fn clearance_work(&self) -> usize {
        self.work
    }

    pub(crate) fn scratch(&self) -> LaneScratch {
        let (links, spheres) = (self.links.len(), self.centers.len());
        let clusters = if self.has_clusters {
            self.clusters.len()
        } else {
            0
        };
        let cluster_links = if self.has_clusters { links } else { 0 };
        let zero = [STORED_ZERO; 3];
        LaneScratch {
            state: LaneState {
                q: vec![STORED_ZERO; self.dof],
                rot: vec![[zero; 3]; links],
                pos: vec![zero; links],
                centers: vec![zero; spheres],
                placed: vec![false; links],
                cluster_centers: vec![zero; clusters],
                clusters_placed: vec![false; cluster_links],
                cluster_spheres_placed: vec![false; clusters],
                bound: vec![zero; links],
                bounded: vec![false; links],
                #[cfg(test)]
                fk_evals: vec![0; links],
                #[cfg(test)]
                placements: vec![0; links],
                #[cfg(test)]
                stationary_world_checks: 0,
                #[cfg(test)]
                stationary_pair_checks: 0,
            },
            held: None,
        }
    }

    /// The widest SIMD instructions the CPU has: callers `dispatch!` on it once, around all their
    /// calls to `clearance` and `keeps`, which must inline into the dispatched code to run fast.
    pub(crate) fn level(&self) -> Level {
        self.level
    }

    /// Link `link`'s bounding sphere's centre, once per load.
    #[inline(always)]
    fn bound_center<S: Simd>(&self, simd: S, link: usize, s: &mut LaneState) -> V3<S> {
        if !s.bounded[link] {
            s.bounded[link] = true;
            let b = self.bounds[link];
            let c = M3::load(simd, &s.rot[link])
                .times(Vec3::new(b[0], b[1], b[2]))
                .add(V3::load(simd, &s.pos[link]));
            s.bound[link] = c.store();
        }
        V3::load(simd, &s.bound[link])
    }

    /// Link `link`'s spatial cluster centres, once per load. Must inline into the caller's
    /// dispatched SIMD level, as `place` and `bound_center` do.
    #[inline(always)]
    fn place_clusters<S: Simd>(&self, simd: S, link: usize, s: &mut LaneState) {
        if s.clusters_placed[link] {
            return;
        }
        s.clusters_placed[link] = true;
        let (rot, pos) = (M3::load(simd, &s.rot[link]), V3::load(simd, &s.pos[link]));
        let (first, count) = self.cluster_ranges[link];
        for i in first..first + count {
            let cl = self.clusters[i];
            s.cluster_centers[i] = rot.times(Vec3::new(cl[0], cl[1], cl[2])).add(pos).store();
        }
    }

    /// One cluster's sphere centres (`start..end`) of `link`, once per load. Must inline into the
    /// caller's dispatched SIMD level, as `place` and `place_clusters` do.
    #[inline(always)]
    fn place_cluster<S: Simd>(
        &self,
        simd: S,
        link: usize,
        (cluster, start, end): (usize, usize, usize),
        s: &mut LaneState,
    ) {
        if s.placed[link] || s.cluster_spheres_placed[cluster] {
            return;
        }
        s.cluster_spheres_placed[cluster] = true;
        #[cfg(test)]
        {
            s.placements[link] += 1;
        }
        let (rot, pos) = (M3::load(simd, &s.rot[link]), V3::load(simd, &s.pos[link]));
        for i in start..end {
            s.centers[i] = rot.times(self.centers[i]).add(pos).store();
        }
    }

    /// Link `link`'s sphere centres, once per load.
    #[inline(always)]
    fn place<S: Simd>(&self, simd: S, link: usize, s: &mut LaneState) {
        if s.placed[link] {
            return;
        }
        s.placed[link] = true;
        #[cfg(test)]
        {
            s.placements[link] += 1;
        }
        let (rot, pos) = (M3::load(simd, &s.rot[link]), V3::load(simd, &s.pos[link]));
        let (first, end) = self.link_spheres[link];
        for i in first..end {
            s.centers[i] = rot.times(self.centers[i]).add(pos).store();
        }
    }

    /// Forward kinematics for link `i` from its parent and `s.q`.
    #[inline(always)]
    fn pose_link<S: Simd>(&self, simd: S, i: usize, s: &mut LaneState) {
        #[cfg(test)]
        {
            s.fk_evals[i] += 1;
        }
        let link = &self.links[i];
        let (rot, pos) = match link.joint {
            Joint::Fixed { rot, trans } => match link.parent {
                None => (M3::splat(simd, rot), V3::splat(simd, trans)),
                Some(p) => {
                    let (pr, pp) = (M3::load(simd, &s.rot[p]), V3::load(simd, &s.pos[p]));
                    (pr.times_matrix(rot), pr.times(trans).add(pp))
                }
            },
            Joint::RevoluteZ {
                dof,
                curve,
                trans,
                origin,
                negative,
            } => {
                let (sn, cs) = sin_cos(horner(&curve, load(simd, &s.q[dof])));
                let sn = if negative { -sn } else { sn };
                let (turned, pos) = match link.parent {
                    None => (M3::splat(simd, origin), V3::splat(simd, trans)),
                    Some(p) => {
                        let (pr, pp) = (M3::load(simd, &s.rot[p]), V3::load(simd, &s.pos[p]));
                        (pr.times_matrix(origin), pr.times(trans).add(pp))
                    }
                };
                let [a, b, c] = turned.0;
                (
                    M3([
                        a.scale(cs).add(b.scale(sn)),
                        b.scale(cs).sub(a.scale(sn)),
                        c,
                    ]),
                    pos,
                )
            }
            Joint::Revolute {
                dof,
                curve,
                trans,
                fixed,
                cos,
                sin,
            } => {
                let (sn, cs) = sin_cos(horner(&curve, load(simd, &s.q[dof])));
                let m = M3([
                    rotation_column(fixed.x_axis, cos.x_axis, sin.x_axis, cs, sn),
                    rotation_column(fixed.y_axis, cos.y_axis, sin.y_axis, cs, sn),
                    rotation_column(fixed.z_axis, cos.z_axis, sin.z_axis, cs, sn),
                ]);
                match link.parent {
                    None => (m, V3::splat(simd, trans)),
                    Some(p) => {
                        let (pr, pp) = (M3::load(simd, &s.rot[p]), V3::load(simd, &s.pos[p]));
                        (pr.times_lanes_matrix(&m), pr.times(trans).add(pp))
                    }
                }
            }
            Joint::Prismatic {
                dof,
                curve,
                rot,
                trans,
                axis,
            } => {
                let local = V3::splat(simd, trans)
                    .add(V3::splat(simd, axis).scale(horner(&curve, load(simd, &s.q[dof]))));
                match link.parent {
                    None => (M3::splat(simd, rot), local),
                    Some(p) => {
                        let (pr, pp) = (M3::load(simd, &s.rot[p]), V3::load(simd, &s.pos[p]));
                        (pr.times_matrix(rot), pr.times_lanes(local).add(pp))
                    }
                }
            }
        };
        s.rot[i] = rot.store();
        s.pos[i] = pos.store();
    }

    /// Loads up to eight configurations (`[k, dof]`) into lanes, repeating the last into unused
    /// lanes, and runs forward kinematics; sphere centres follow per link (`place`).
    #[inline(always)]
    fn pose<S: Simd>(&self, simd: S, q: &[f32], s: &mut LaneScratch) {
        if let Some(cache) = &mut s.held {
            cache.active = false;
        }
        let state = &mut s.state;
        state.placed.fill(false);
        if self.has_clusters {
            state.clusters_placed.fill(false);
            state.cluster_spheres_placed.fill(false);
        }
        state.bounded.fill(false);
        let n = self.dof;
        let k = q.len() / n;
        debug_assert!(
            (1..=LANES).contains(&k) && q.len() == k * n,
            "lanes load 1 to {LANES} whole configurations, not {} values for {n} joints",
            q.len()
        );
        for j in 0..n {
            state.q[j] = Stored(std::array::from_fn(|l| q[l.min(k - 1) * n + j]));
        }
        for i in 0..self.links.len() {
            self.pose_link(simd, i, state);
        }
    }

    /// Prepares `s`'s stationary-link cache for consecutive calls whose configurations all share
    /// `first_q[j]` on every joint with `held[j]` true, in `world_key` (`None` when uncached).
    /// On a cache hit (same held joints and bit-exact values), keeps stationary transforms, bounds
    /// and spheres and resets only world thresholds if the world changed; on a miss, computes
    /// stationary forward kinematics and pair link bounds once.
    #[inline(always)]
    pub(crate) fn prepare_held<S: Simd>(
        &self,
        simd: S,
        world_key: Option<usize>,
        held: &[bool],
        first_q: &[f32],
        s: &mut LaneScratch,
    ) {
        debug_assert_eq!(held.len(), self.dof, "held mask length matches robot dof");
        debug_assert!(
            first_q.len() >= self.dof,
            "first configuration has at least dof values"
        );
        let cache = s.held.get_or_insert_with(Box::default);
        let state = &mut s.state;
        let same_mask = cache.held.as_slice() == held;
        let hit = cache.active
            && same_mask
            && cache
                .held
                .iter()
                .enumerate()
                .all(|(j, &h)| !h || first_q[j].to_bits() == cache.held_q[j]);
        if hit {
            if cache.world_key != world_key {
                cache.world_key = world_key;
                cache.world_margins.reset();
            }
            return;
        }
        if !same_mask {
            cache.partition(self, held);
        }
        cache.held_q.resize(self.dof, 0);
        for (j, &h) in held.iter().enumerate() {
            if h {
                cache.held_q[j] = first_q[j].to_bits();
                state.q[j] = Stored([first_q[j]; LANES]);
            }
        }
        state.placed.fill(false);
        if self.has_clusters {
            state.clusters_placed.fill(false);
            state.cluster_spheres_placed.fill(false);
        }
        state.bounded.fill(false);
        for &i in &cache.stationary_links {
            self.pose_link(simd, i, state);
        }
        for &link in &cache.stationary_pair_links {
            self.bound_center(simd, link, state);
        }
        cache.active = true;
        cache.apart_margins.reset();
        cache.world_key = world_key;
        cache.world_margins.reset();
    }

    /// Loads only moving joints of `q` into `state.q` and runs forward kinematics only for moving
    /// links, leaving stationary transforms, bounds and spheres cached in `state`.
    #[inline(always)]
    fn pose_moving<S: Simd>(&self, simd: S, q: &[f32], state: &mut LaneState, cache: &HeldCache) {
        let n = self.dof;
        let k = q.len() / n;
        debug_assert!(
            (1..=LANES).contains(&k) && q.len() == k * n,
            "lanes load 1 to {LANES} whole configurations, not {} values for {n} joints",
            q.len()
        );
        for &link in &cache.moving_links {
            state.placed[link] = false;
            state.bounded[link] = false;
            if self.has_clusters {
                state.clusters_placed[link] = false;
                let (first, count) = self.cluster_ranges[link];
                for c in first..first + count {
                    state.cluster_spheres_placed[c] = false;
                }
            }
        }
        for &j in &cache.moving_dofs {
            state.q[j] = Stored(std::array::from_fn(|l| q[l.min(k - 1) * n + j]));
        }
        for &i in &cache.moving_links {
            self.pose_link(simd, i, state);
        }
    }

    /// World and self clearance of up to eight configurations (`[k, dof]`, `k = out.len()`), as
    /// `cpu::collision` computes them with no margins.
    #[inline(always)]
    pub(crate) fn clearance<S: Simd>(
        &self,
        simd: S,
        world: &CpuWorld,
        q: &[f32],
        out: &mut [[f32; 2]],
        s: &mut LaneScratch,
    ) {
        self.pose(simd, q, s);
        let s = &mut s.state;
        let zero = F::splat(simd, 0.0);
        let slack = F::splat(simd, 1e-5);
        let far = F::splat(simd, FAR);
        let mut wmin = far;
        if world.primitive_touch.has_guards() {
            wmin = wmin.min(self.primitives_clearance_guarded(simd, world, s));
        } else {
            for &(link, first, end, b) in &self.world_links {
                let bc = self.bound_center(simd, link, s);
                for (j, o) in world.primitives.iter().enumerate() {
                    if world.primitive_touch.contains(j, link) {
                        continue;
                    }
                    let gap = distance(o, bc) - b[3];
                    let near = gap.simd_le(zero);
                    if near.any_true() {
                        self.place(simd, link, s);
                        wmin = wmin
                            .min(near.select(self.spheres_clearance(simd, o, first, end, s), gap));
                    } else {
                        wmin = wmin.min(gap);
                    }
                }
            }
        }
        if !world.grids.is_empty() {
            wmin = wmin.min(self.grids_clearance(simd, world, s));
        }
        let smin = if self.has_clusters {
            self.self_clearance_clustered(simd, s)
        } else {
            for &link in &self.pair_links {
                self.bound_center(simd, link, s);
            }
            let mut smin = far;
            for &(a, b, rsum, _) in &self.pairs {
                let ca = V3::load(simd, &s.bound[a]);
                let cb = V3::load(simd, &s.bound[b]);
                let gap = ca.sub(cb).length() - rsum;
                let near = gap.simd_le(zero);
                if !near.any_true() {
                    smin = smin.min(gap);
                    continue;
                }
                let bb_r = self.bounds[b][3];
                self.place(simd, a, s);
                let (first_a, end_a) = self.link_spheres[a];
                let (first_b, end_b) = self.link_spheres[b];
                let mut placed_b = s.placed[b];
                let mut pair_min = far;
                for i in first_a..end_a {
                    let ci = V3::load(simd, &s.centers[i]);
                    let ri = self.self_radius[i];
                    let s_gap = ci.sub(cb).length() - (ri + bb_r);
                    let cut = smin.min(pair_min) + slack;
                    if !(near & s_gap.simd_le(cut)).any_true() {
                        continue;
                    }
                    if !placed_b {
                        self.place(simd, b, s);
                        placed_b = true;
                    }
                    for j in first_b..end_b {
                        let d = ci.sub(V3::load(simd, &s.centers[j]));
                        pair_min = pair_min.min(d.length() - (ri + self.self_radius[j]));
                    }
                }
                smin = smin.min(near.select(pair_min, gap));
            }
            smin
        };
        let (w, sc): ([f32; LANES], [f32; LANES]) = (wmin.into(), smin.into());
        for (l, c) in out.iter_mut().enumerate() {
            *c = [w[l], sc[l]];
        }
    }

    /// The least clearance from `o` of spheres `first..end`.
    #[inline(always)]
    fn spheres_clearance<S: Simd>(
        &self,
        simd: S,
        o: &Prepared,
        first: usize,
        end: usize,
        s: &LaneState,
    ) -> F<S> {
        let mut least = F::splat(simd, FAR);
        for i in first..end {
            least = least.min(distance(o, V3::load(simd, &s.centers[i])) - self.radius[i]);
        }
        least
    }

    /// Whether all of up to eight configurations (`[k, dof]`) keep `region`'s constraints, if any,
    /// and `margin[lane]` from the world, and are free of self-collision, as `collision_free`
    /// judges their clearance with a zero margin; stops at the first collision. The constraints
    /// come first, a few operations per hand; then links from the tip, where collisions are
    /// likeliest, each first through its bounding sphere.
    #[cfg(test)]
    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "the arguments of `keeps_with`, which it dispatches"
    )]
    pub(crate) fn keeps<S: Simd>(
        &self,
        simd: S,
        world: &CpuWorld,
        q: &[f32],
        margin: [f32; LANES],
        apart: [f32; LANES],
        region: Option<&Region>,
        s: &mut LaneScratch,
    ) -> bool {
        if apart.iter().any(|&a| a > 0.0) {
            self.keeps_with::<S, true>(simd, world, q, margin, apart, region, s)
        } else {
            self.keeps_with::<S, false>(simd, world, q, margin, apart, region, s)
        }
    }

    /// `keeps`, where with `APART` pairs of links must also keep `apart[lane]` between their
    /// spheres, self-collision buffers included.
    // Without `APART` for the checks that keep links no farther apart than touching, a copy kept
    // for speed: with it in every check, apart zero, a tool path's move of 10 cm took 0.2% to 1.3%
    // longer on one thread of a Ryzen AI Max+ 395 and of an M3 Max, at one codegen unit and at
    // sixteen. One body compiled twice: `lanes_match_the_scalar_twin_on_every_robot` and
    // `cpu::tests::clustered_self_collision_matches_all_pairs_reference` hold `keeps` with `apart`
    // zero and above it, each form, to the scalar reference.
    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "inlined into the searches' loops, which hold each of them"
    )]
    pub(crate) fn keeps_with<S: Simd, const APART: bool>(
        &self,
        simd: S,
        world: &CpuWorld,
        q: &[f32],
        margin: [f32; LANES],
        apart: [f32; LANES],
        region: Option<&Region>,
        s: &mut LaneScratch,
    ) -> bool {
        self.pose(simd, q, s);
        self.check_active::<S, APART>(
            simd,
            world,
            &self.world_links,
            &self.pair_links,
            &self.pairs,
            margin,
            apart,
            region,
            &mut s.state,
        )
    }

    /// `keeps_with` after [`Lanes::prepare_held`]: checks stationary links and stationary-only
    /// pairs once per held state (and per finite margin threshold where margins ramp), updates
    /// forward kinematics only for moving links, and runs the same active-link checks on moving
    /// links and pairs with at least one moving link. Non-finite margins fall back to
    /// [`Lanes::keeps_with`].
    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "inlined into the held search loop, matching `keeps_with`"
    )]
    pub(crate) fn keeps_held_with<S: Simd, const APART: bool>(
        &self,
        simd: S,
        world: &CpuWorld,
        q: &[f32],
        margin: [f32; LANES],
        apart: [f32; LANES],
        region: Option<&Region>,
        s: &mut LaneScratch,
    ) -> bool {
        let finite =
            margin.iter().all(|m| m.is_finite()) && (!APART || apart.iter().all(|a| a.is_finite()));
        if !finite {
            return self.keeps_with::<S, APART>(simd, world, q, margin, apart, region, s);
        }
        let cache = s
            .held
            .as_deref_mut()
            .expect("prepare_held must precede keeps_held_with");
        let state = &mut s.state;
        debug_assert!(cache.active, "prepare_held must precede keeps_held_with");
        let has_world = !world.primitives.is_empty() || !world.grids.is_empty();
        if has_world && !cache.stationary_world_links.is_empty() {
            let m_max = margin.into_iter().fold(f32::NEG_INFINITY, f32::max);
            if cache.world_key.is_some()
                && cache.world_margins.blocked_at.is_some_and(|b| m_max >= b)
            {
                return false;
            }
            if cache.world_key.is_none() || cache.world_margins.clear_at.is_none_or(|c| m_max > c) {
                #[cfg(test)]
                {
                    state.stationary_world_checks += 1;
                }
                let clear = self.world_keep(
                    simd,
                    world,
                    &cache.stationary_world_links,
                    F::splat(simd, m_max),
                    state,
                );
                if !clear {
                    if cache.world_key.is_some() {
                        cache.world_margins.blocked_at = Some(
                            cache
                                .world_margins
                                .blocked_at
                                .map_or(m_max, |b| b.min(m_max)),
                        );
                    }
                    return false;
                }
                if cache.world_key.is_some() {
                    cache.world_margins.clear_at =
                        Some(cache.world_margins.clear_at.map_or(m_max, |c| c.max(m_max)));
                }
            }
        }
        if !cache.stationary_pairs.is_empty() {
            let a_max = if APART {
                apart.into_iter().fold(f32::NEG_INFINITY, f32::max)
            } else {
                0.0
            };
            if cache.apart_margins.blocked_at.is_some_and(|b| a_max >= b) {
                return false;
            }
            if cache.apart_margins.clear_at.is_none_or(|c| a_max > c) {
                #[cfg(test)]
                {
                    state.stationary_pair_checks += 1;
                }
                let clear = self.pairs_keep::<S, APART>(
                    simd,
                    &[],
                    &cache.stationary_pairs,
                    F::splat(simd, a_max),
                    state,
                );
                if !clear {
                    cache.apart_margins.blocked_at = Some(
                        cache
                            .apart_margins
                            .blocked_at
                            .map_or(a_max, |b| b.min(a_max)),
                    );
                    return false;
                }
                cache.apart_margins.clear_at =
                    Some(cache.apart_margins.clear_at.map_or(a_max, |c| c.max(a_max)));
            }
        }
        self.pose_moving(simd, q, state, cache);
        self.check_active::<S, APART>(
            simd,
            world,
            &cache.moving_world_links,
            &cache.moving_pair_links,
            &cache.active_pairs,
            margin,
            apart,
            region,
            state,
        )
    }

    /// Region, world and self-collision check sequence shared by whole-robot and held-joint calls.
    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "shared inline hot path for whole-robot and held checks"
    )]
    fn check_active<S: Simd, const APART: bool>(
        &self,
        simd: S,
        world: &CpuWorld,
        world_links: &[(usize, usize, usize, [f32; 4])],
        pair_links: &[usize],
        pairs: &[(usize, usize, f32, f32)],
        margin: [f32; LANES],
        apart: [f32; LANES],
        region: Option<&Region>,
        s: &mut LaneState,
    ) -> bool {
        if let Some(region) = region
            && !inside(simd, region, s)
        {
            return false;
        }
        if !world_links.is_empty() {
            let margin = F::simd_from(simd, margin);
            if !self.world_keep(simd, world, world_links, margin, s) {
                return false;
            }
        }
        if !pairs.is_empty() {
            let apart = F::simd_from(simd, apart);
            if !self.pairs_keep::<S, APART>(simd, pair_links, pairs, apart, s) {
                return false;
            }
        }
        true
    }

    /// World collision check for `links` (checked tip-first) at `margin`.
    #[inline(always)]
    fn world_keep<S: Simd>(
        &self,
        simd: S,
        world: &CpuWorld,
        links: &[(usize, usize, usize, [f32; 4])],
        margin: F<S>,
        s: &mut LaneState,
    ) -> bool {
        if world.primitive_touch.has_guards() {
            if !self.primitives_keep_guarded(simd, world, links, margin, s) {
                return false;
            }
        } else {
            for &(link, first, end, b) in links.iter().rev() {
                let bc = self.bound_center(simd, link, s);
                let reach = margin + b[3];
                let near = world.primitives.iter().zip(&world.bounds).enumerate();
                for (j, (o, bound)) in near {
                    // The sphere around the obstacle out of reach first, which most are: a fraction
                    // of the exact test, which follows. Then whether the link may touch it.
                    let r = reach + bound.radius;
                    if !bc
                        .sub(V3::splat(simd, bound.center))
                        .length_squared()
                        .simd_lt(r * r)
                        .any_true()
                        || world.primitive_touch.contains(j, link)
                    {
                        continue;
                    }
                    // Within the link's bounding sphere's reach of an obstacle, check its spheres.
                    if !within(o, bc, reach).any_true() {
                        continue;
                    }
                    self.place(simd, link, s);
                    for i in first..end {
                        if within(o, V3::load(simd, &s.centers[i]), margin + self.radius[i])
                            .any_true()
                        {
                            return false;
                        }
                    }
                }
            }
        }
        world.grids.is_empty() || self.grids_keep(simd, world, links, margin, s)
    }

    /// Self-collision check for `pairs`, updating bounding centres of `pair_links` first.
    #[inline(always)]
    fn pairs_keep<S: Simd, const APART: bool>(
        &self,
        simd: S,
        pair_links: &[usize],
        pairs: &[(usize, usize, f32, f32)],
        apart: F<S>,
        s: &mut LaneState,
    ) -> bool {
        if self.has_clusters {
            return self.self_keeps_clustered::<S, APART>(simd, pair_links, pairs, apart, s);
        }
        for &link in pair_links {
            self.bound_center(simd, link, s);
        }
        let no_hit = F::splat(simd, 0.0).simd_lt(F::splat(simd, 0.0));
        for &(a, b, reach, reach_sq) in pairs {
            let (ca, cb) = (V3::load(simd, &s.bound[a]), V3::load(simd, &s.bound[b]));
            let gap = ca.sub(cb).length_squared();
            let near = if APART {
                let reach = apart + reach;
                gap.simd_lt(reach * reach)
            } else {
                gap.simd_lt(F::splat(simd, reach_sq))
            };
            if !near.any_true() {
                continue;
            }
            let bb_r = self.bounds[b][3];
            self.place(simd, a, s);
            let (first_a, end_a) = self.link_spheres[a];
            let (first_b, end_b) = self.link_spheres[b];
            let mut b_ready = false;
            for i in first_a..end_a {
                let ci = V3::load(simd, &s.centers[i]);
                let ri = self.self_radius[i];
                // Out of reach of link b's bounding sphere, out of reach of its spheres; a hair
                // wide, so it never rules out what the exact test would not.
                let near = (ri + bb_r) * 1.0001 + 1e-6;
                let gap = ci.sub(cb).length_squared();
                let reached = if APART {
                    let near = apart + near;
                    gap.simd_lt(near * near)
                } else {
                    gap.simd_lt(F::splat(simd, near * near))
                };
                if !reached.any_true() {
                    continue;
                }
                if !b_ready {
                    self.place(simd, b, s);
                    b_ready = true;
                }
                let mut hit = no_hit;
                for j in first_b..end_b {
                    let r = ri + self.self_radius[j];
                    let d = ci.sub(V3::load(simd, &s.centers[j])).length_squared();
                    let one = if APART {
                        let r = apart + r;
                        d.simd_lt(r * r)
                    } else {
                        d.simd_lt(F::splat(simd, r * r))
                    };
                    hit |= one;
                }
                if hit.any_true() {
                    return false;
                }
            }
        }
        true
    }

    /// `clearance`'s self-collision pass for robots where at least one link spans multiple spatial
    /// clusters (`> CLUSTER_MIN` spheres), chosen once on `self.has_clusters`: a robot without
    /// clusters places no cluster bounds and runs its own loop, a twin kept for speed, as
    /// `cpu::self_collision_clustered` says.
    fn self_clearance_clustered<S: Simd>(&self, simd: S, s: &mut LaneState) -> F<S> {
        simd.vectorize(
            #[inline(always)]
            || {
                let zero = F::splat(simd, 0.0);
                let slack = F::splat(simd, 1e-5);
                let far = F::splat(simd, FAR);
                for &link in &self.pair_links {
                    self.bound_center(simd, link, s);
                }
                let mut smin = far;
                for &(a, b, rsum, _) in &self.pairs {
                    let ca = V3::load(simd, &s.bound[a]);
                    let cb = V3::load(simd, &s.bound[b]);
                    let gap = ca.sub(cb).length() - rsum;
                    let near = gap.simd_le(zero);
                    if !near.any_true() {
                        smin = smin.min(gap);
                        continue;
                    }
                    let (ba, bb) = (self.bounds[a], self.bounds[b]);
                    let (first_a, end_a) = self.link_spheres[a];
                    let (first_b, end_b) = self.link_spheres[b];
                    let (ca_base, nca) = self.cluster_ranges[a];
                    let (cb_base, ncb) = self.cluster_ranges[b];
                    let mut pair_min = far;
                    if nca == 1 && ncb == 1 {
                        self.place(simd, a, s);
                        let mut placed_b = s.placed[b];
                        for i in first_a..end_a {
                            let ci = V3::load(simd, &s.centers[i]);
                            let ri = self.self_radius[i];
                            let s_gap = ci.sub(cb).length() - (ri + bb[3]);
                            let cut = smin.min(pair_min) + slack;
                            if !(near & s_gap.simd_le(cut)).any_true() {
                                continue;
                            }
                            if !placed_b {
                                self.place(simd, b, s);
                                placed_b = true;
                            }
                            for j in first_b..end_b {
                                let d = ci.sub(V3::load(simd, &s.centers[j]));
                                pair_min = pair_min.min(d.length() - (ri + self.self_radius[j]));
                            }
                        }
                    } else {
                        if nca > 1 {
                            self.place_clusters(simd, a, s);
                        }
                        if ncb > 1 {
                            self.place_clusters(simd, b, s);
                        }
                        for ca_i in 0..nca {
                            let (ca_c, ca_r) = if nca > 1 {
                                let ca_c = V3::load(simd, &s.cluster_centers[ca_base + ca_i]);
                                let ca_r = self.clusters[ca_base + ca_i][3];
                                let ca_gap = ca_c.sub(cb).length() - (ca_r + bb[3]);
                                let cut = smin.min(pair_min) + slack;
                                if !(near & ca_gap.simd_le(cut)).any_true() {
                                    continue;
                                }
                                (ca_c, ca_r)
                            } else {
                                (ca, ba[3])
                            };
                            let a_start = first_a + ca_i * CLUSTER_SIZE;
                            let a_end = if nca == 1 {
                                end_a
                            } else {
                                (a_start + CLUSTER_SIZE).min(end_a)
                            };
                            for cb_i in 0..ncb {
                                let (cb_c, cb_r) = if ncb > 1 {
                                    let cb_c = V3::load(simd, &s.cluster_centers[cb_base + cb_i]);
                                    let cb_r = self.clusters[cb_base + cb_i][3];
                                    let cb_gap = ca_c.sub(cb_c).length() - (ca_r + cb_r);
                                    let cut = smin.min(pair_min) + slack;
                                    if !(near & cb_gap.simd_le(cut)).any_true() {
                                        continue;
                                    }
                                    (cb_c, cb_r)
                                } else {
                                    (cb, bb[3])
                                };
                                let b_start = first_b + cb_i * CLUSTER_SIZE;
                                let b_end = if ncb == 1 {
                                    end_b
                                } else {
                                    (b_start + CLUSTER_SIZE).min(end_b)
                                };
                                if nca > 1 {
                                    self.place_cluster(
                                        simd,
                                        a,
                                        (ca_base + ca_i, a_start, a_end),
                                        s,
                                    );
                                } else {
                                    self.place(simd, a, s);
                                }
                                if ncb > 1 {
                                    self.place_cluster(
                                        simd,
                                        b,
                                        (cb_base + cb_i, b_start, b_end),
                                        s,
                                    );
                                } else {
                                    self.place(simd, b, s);
                                }
                                for i in a_start..a_end {
                                    let ci = V3::load(simd, &s.centers[i]);
                                    let ri = self.self_radius[i];
                                    let s_gap = ci.sub(cb_c).length() - (ri + cb_r);
                                    let cut = smin.min(pair_min) + slack;
                                    if !(near & s_gap.simd_le(cut)).any_true() {
                                        continue;
                                    }
                                    for j in b_start..b_end {
                                        let d = ci.sub(V3::load(simd, &s.centers[j]));
                                        pair_min =
                                            pair_min.min(d.length() - (ri + self.self_radius[j]));
                                    }
                                }
                            }
                        }
                    }
                    smin = smin.min(near.select(pair_min, gap));
                }
                smin
            },
        )
    }

    /// `keeps_with`'s self-collision pass for robots where at least one link spans multiple
    /// spatial clusters (`> CLUSTER_MIN` spheres). Factored out and gated once on
    /// `self.has_clusters` so single-cluster robots keep their tight inner loop without cluster
    /// branches or registers.
    // That loop is a twin kept for speed, as `self_clearance_clustered`'s is, but unmeasured here:
    // `cpu::self_collision_clustered`'s figure is of IK, which runs no keep check.
    fn self_keeps_clustered<S: Simd, const APART: bool>(
        &self,
        simd: S,
        pair_links: &[usize],
        pairs: &[(usize, usize, f32, f32)],
        apart: F<S>,
        s: &mut LaneState,
    ) -> bool {
        simd.vectorize(
            #[inline(always)]
            || {
                for &link in pair_links {
                    self.bound_center(simd, link, s);
                }
                let no_hit = F::splat(simd, 0.0).simd_lt(F::splat(simd, 0.0));
                for &(a, b, reach, reach_sq) in pairs {
                    let (ca, cb) = (V3::load(simd, &s.bound[a]), V3::load(simd, &s.bound[b]));
                    let gap = ca.sub(cb).length_squared();
                    let near = if APART {
                        let reach = apart + reach;
                        gap.simd_lt(reach * reach)
                    } else {
                        gap.simd_lt(F::splat(simd, reach_sq))
                    };
                    if !near.any_true() {
                        continue;
                    }
                    let (ba, bb) = (self.bounds[a], self.bounds[b]);
                    let (first_a, end_a) = self.link_spheres[a];
                    let (first_b, end_b) = self.link_spheres[b];
                    let (ca_base, nca) = self.cluster_ranges[a];
                    let (cb_base, ncb) = self.cluster_ranges[b];
                    if nca == 1 && ncb == 1 {
                        self.place(simd, a, s);
                        let mut b_ready = false;
                        for i in first_a..end_a {
                            let ci = V3::load(simd, &s.centers[i]);
                            let ri = self.self_radius[i];
                            let near = (ri + bb[3]) * 1.0001 + 1e-6;
                            let gap = ci.sub(cb).length_squared();
                            let reached = if APART {
                                let near = apart + near;
                                gap.simd_lt(near * near)
                            } else {
                                gap.simd_lt(F::splat(simd, near * near))
                            };
                            if !reached.any_true() {
                                continue;
                            }
                            if !b_ready {
                                self.place(simd, b, s);
                                b_ready = true;
                            }
                            let mut hit = no_hit;
                            for j in first_b..end_b {
                                let r = ri + self.self_radius[j];
                                let d = ci.sub(V3::load(simd, &s.centers[j])).length_squared();
                                let one = if APART {
                                    let r = apart + r;
                                    d.simd_lt(r * r)
                                } else {
                                    d.simd_lt(F::splat(simd, r * r))
                                };
                                hit |= one;
                            }
                            if hit.any_true() {
                                return false;
                            }
                        }
                        continue;
                    }
                    if nca > 1 {
                        self.place_clusters(simd, a, s);
                    }
                    if ncb > 1 {
                        self.place_clusters(simd, b, s);
                    }
                    for ca_i in 0..nca {
                        let (ca_c, ca_r) = if nca > 1 {
                            let ca_c = V3::load(simd, &s.cluster_centers[ca_base + ca_i]);
                            let ca_r = self.clusters[ca_base + ca_i][3];
                            let near = (ca_r + bb[3]) * 1.0001 + 1e-6;
                            let gap = ca_c.sub(cb).length_squared();
                            let reached = if APART {
                                let near = apart + near;
                                gap.simd_lt(near * near)
                            } else {
                                gap.simd_lt(F::splat(simd, near * near))
                            };
                            if !reached.any_true() {
                                continue;
                            }
                            (ca_c, ca_r)
                        } else {
                            (ca, ba[3])
                        };
                        let a_start = first_a + ca_i * CLUSTER_SIZE;
                        let a_end = if nca == 1 {
                            end_a
                        } else {
                            (a_start + CLUSTER_SIZE).min(end_a)
                        };
                        for cb_i in 0..ncb {
                            let (cb_c, cb_r) = if ncb > 1 {
                                let cb_c = V3::load(simd, &s.cluster_centers[cb_base + cb_i]);
                                let cb_r = self.clusters[cb_base + cb_i][3];
                                let near = (ca_r + cb_r) * 1.0001 + 1e-6;
                                let gap = ca_c.sub(cb_c).length_squared();
                                let reached = if APART {
                                    let near = apart + near;
                                    gap.simd_lt(near * near)
                                } else {
                                    gap.simd_lt(F::splat(simd, near * near))
                                };
                                if !reached.any_true() {
                                    continue;
                                }
                                (cb_c, cb_r)
                            } else {
                                (cb, bb[3])
                            };
                            let b_start = first_b + cb_i * CLUSTER_SIZE;
                            let b_end = if ncb == 1 {
                                end_b
                            } else {
                                (b_start + CLUSTER_SIZE).min(end_b)
                            };
                            if nca > 1 {
                                self.place_cluster(simd, a, (ca_base + ca_i, a_start, a_end), s);
                            } else {
                                self.place(simd, a, s);
                            }
                            if ncb > 1 {
                                self.place_cluster(simd, b, (cb_base + cb_i, b_start, b_end), s);
                            } else {
                                self.place(simd, b, s);
                            }
                            for i in a_start..a_end {
                                let ci = V3::load(simd, &s.centers[i]);
                                let ri = self.self_radius[i];
                                let near = (ri + cb_r) * 1.0001 + 1e-6;
                                let gap = ci.sub(cb_c).length_squared();
                                let reached = if APART {
                                    let near = apart + near;
                                    gap.simd_lt(near * near)
                                } else {
                                    gap.simd_lt(F::splat(simd, near * near))
                                };
                                if !reached.any_true() {
                                    continue;
                                }
                                let mut hit = no_hit;
                                for j in b_start..b_end {
                                    let r = ri + self.self_radius[j];
                                    let d = ci.sub(V3::load(simd, &s.centers[j])).length_squared();
                                    let one = if APART {
                                        let r = apart + r;
                                        d.simd_lt(r * r)
                                    } else {
                                        d.simd_lt(F::splat(simd, r * r))
                                    };
                                    hit |= one;
                                }
                                if hit.any_true() {
                                    return false;
                                }
                            }
                        }
                    }
                }
                true
            },
        )
    }

    /// `clearance` over primitives when the world carries guarded touches, out of line from
    /// unguarded worlds (mirroring `grids_clearance`): a twin kept for speed, as
    /// `cpu::primitive_run_guarded` says.
    #[inline(never)]
    fn primitives_clearance_guarded<S: Simd>(
        &self,
        simd: S,
        world: &CpuWorld,
        s: &mut LaneState,
    ) -> F<S> {
        simd.vectorize(
            #[inline(always)]
            || {
                let zero = F::splat(simd, 0.0);
                let mut wmin = F::splat(simd, FAR);
                for &(link, first, end, b) in &self.world_links {
                    let bc = self.bound_center(simd, link, s);
                    for (j, o) in world.primitives.iter().enumerate() {
                        if world.primitive_touch.contains(j, link) {
                            continue;
                        }
                        let shift = world.primitive_touch.guard(j, link).unwrap_or(0.0);
                        let gap = distance(o, bc) - (b[3] + shift);
                        let near = gap.simd_le(zero);
                        if near.any_true() {
                            self.place(simd, link, s);
                            wmin = wmin.min(near.select(
                                self.spheres_clearance(simd, o, first, end, s) - shift,
                                gap,
                            ));
                        } else {
                            wmin = wmin.min(gap);
                        }
                    }
                }
                wmin
            },
        )
    }

    /// `keeps_with` over primitives when the world carries guarded touches, out of line from
    /// unguarded worlds (mirroring `grids_keep`): a twin kept for speed, as
    /// `cpu::primitive_run_guarded` says.
    #[inline(never)]
    fn primitives_keep_guarded<S: Simd>(
        &self,
        simd: S,
        world: &CpuWorld,
        links: &[(usize, usize, usize, [f32; 4])],
        margin: F<S>,
        s: &mut LaneState,
    ) -> bool {
        simd.vectorize(
            #[inline(always)]
            || {
                let zero = F::splat(simd, 0.0);
                for &(link, first, end, b) in links.iter().rev() {
                    let bc = self.bound_center(simd, link, s);
                    let near = world.primitives.iter().zip(&world.bounds).enumerate();
                    for (j, (o, bound)) in near {
                        if world.primitive_touch.contains(j, link) {
                            continue;
                        }
                        let guard = world.primitive_touch.guard(j, link);
                        let pair_margin = match guard {
                            None => margin,
                            Some(c) if c <= 0.0 => F::splat(simd, c),
                            Some(c) => margin.max(F::splat(simd, c)),
                        };
                        let pair_reach = pair_margin + b[3];
                        let r = (pair_reach + bound.radius).max(zero);
                        if !bc
                            .sub(V3::splat(simd, bound.center))
                            .length_squared()
                            .simd_lt(r * r)
                            .any_true()
                        {
                            continue;
                        }
                        let negative = guard.is_some_and(|c| c < 0.0);
                        let close = if negative {
                            distance(o, bc).simd_lt(pair_reach)
                        } else {
                            within(o, bc, pair_reach)
                        };
                        if !close.any_true() {
                            continue;
                        }
                        self.place(simd, link, s);
                        for i in first..end {
                            let c = V3::load(simd, &s.centers[i]);
                            let sr = pair_margin + self.radius[i];
                            let hit = if negative {
                                distance(o, c).simd_lt(sr)
                            } else {
                                within(o, c, sr)
                            };
                            if hit.any_true() {
                                return false;
                            }
                        }
                    }
                }
                true
            },
        )
    }

    /// `clearance`'s least world clearance from the world's distance grids. Out of line, entered
    /// at the caller's SIMD level again (`vectorize`), so that the loop over primitives every world
    /// runs carries nothing of a grid's.
    // Inlined, clearances without grids took 0.9% to 1.3% more instructions on an M3 Max at one
    // and sixteen codegen units; on the Ryzen the same within 0.6%.
    #[inline(never)]
    fn grids_clearance<S: Simd>(&self, simd: S, world: &CpuWorld, s: &mut LaneState) -> F<S> {
        if world.grid_touch.has_guards() {
            return self.grids_clearance_guarded(simd, world, s);
        }
        simd.vectorize(
            #[inline(always)]
            || {
                let zero = F::splat(simd, 0.0);
                let mut wmin = F::splat(simd, FAR);
                for &(link, first, end, b) in &self.world_links {
                    let bc = self.bound_center(simd, link, s);
                    for (j, g) in world.grids.iter().enumerate() {
                        if world.grid_touch.contains(j, link) {
                            continue;
                        }
                        let gap = grid_gap(&g.bounds, bc, b[3]);
                        let near = gap.simd_le(zero);
                        wmin = wmin.min(if near.any_true() {
                            self.place(simd, link, s);
                            let mut least = F::splat(simd, FAR);
                            for i in first..end {
                                let p = V3::load(simd, &s.centers[i]);
                                least = least.min(grid_values(g, p) - self.radius[i]);
                            }
                            near.select(least, gap)
                        } else {
                            gap
                        });
                    }
                }
                wmin
            },
        )
    }

    /// `grids_clearance` when the world carries guarded touches: a twin kept for speed, as
    /// `cpu::primitive_run_guarded` says.
    #[inline(never)]
    fn grids_clearance_guarded<S: Simd>(
        &self,
        simd: S,
        world: &CpuWorld,
        s: &mut LaneState,
    ) -> F<S> {
        simd.vectorize(
            #[inline(always)]
            || {
                let zero = F::splat(simd, 0.0);
                let mut wmin = F::splat(simd, FAR);
                for &(link, first, end, b) in &self.world_links {
                    let bc = self.bound_center(simd, link, s);
                    for (j, g) in world.grids.iter().enumerate() {
                        if world.grid_touch.contains(j, link) {
                            continue;
                        }
                        let shift = world.grid_touch.guard(j, link).unwrap_or(0.0);
                        let gap = grid_gap(&g.bounds, bc, b[3]) - shift;
                        let near = gap.simd_le(zero);
                        wmin = wmin.min(if near.any_true() {
                            self.place(simd, link, s);
                            let mut least = F::splat(simd, FAR);
                            for i in first..end {
                                let p = V3::load(simd, &s.centers[i]);
                                least = least.min(grid_values(g, p) - (self.radius[i] + shift));
                            }
                            near.select(least, gap)
                        } else {
                            gap
                        });
                    }
                }
                wmin
            },
        )
    }

    /// Whether every lane keeps `margin` from the world's distance grids, as `keeps` judges the
    /// primitives. Out of line, as `grids_clearance` is.
    // Inlined, searches without grids took 0.8% to 0.9% longer on the Ryzen at one codegen unit and
    // 0.4% to 0.7% more instructions on an M3 Max at one and sixteen.
    #[inline(never)]
    fn grids_keep<S: Simd>(
        &self,
        simd: S,
        world: &CpuWorld,
        links: &[(usize, usize, usize, [f32; 4])],
        margin: F<S>,
        s: &mut LaneState,
    ) -> bool {
        if world.grid_touch.has_guards() {
            return self.grids_keep_guarded(simd, world, links, margin, s);
        }
        simd.vectorize(
            #[inline(always)]
            || {
                for &(link, first, end, b) in links.iter().rev() {
                    let bc = self.bound_center(simd, link, s);
                    let reach = margin + b[3];
                    for (j, g) in world.grids.iter().enumerate() {
                        if world.grid_touch.contains(j, link)
                            || !grid_reached(&g.bounds, bc, reach).any_true()
                        {
                            continue;
                        }
                        self.place(simd, link, s);
                        for i in first..end {
                            let p = V3::load(simd, &s.centers[i]);
                            if grid_values(g, p)
                                .simd_lt(margin + self.radius[i])
                                .any_true()
                            {
                                return false;
                            }
                        }
                    }
                }
                true
            },
        )
    }

    /// `grids_keep` when the world carries guarded touches: a twin kept for speed, as
    /// `cpu::primitive_run_guarded` says.
    #[inline(never)]
    fn grids_keep_guarded<S: Simd>(
        &self,
        simd: S,
        world: &CpuWorld,
        links: &[(usize, usize, usize, [f32; 4])],
        margin: F<S>,
        s: &mut LaneState,
    ) -> bool {
        simd.vectorize(
            #[inline(always)]
            || {
                for &(link, first, end, b) in links.iter().rev() {
                    let bc = self.bound_center(simd, link, s);
                    for (j, g) in world.grids.iter().enumerate() {
                        if world.grid_touch.contains(j, link) {
                            continue;
                        }
                        let guard = world.grid_touch.guard(j, link);
                        let pair_margin = match guard {
                            None => margin,
                            Some(c) if c <= 0.0 => F::splat(simd, c),
                            Some(c) => margin.max(F::splat(simd, c)),
                        };
                        let reached = if guard.is_some_and(|c| c < 0.0) {
                            grid_gap(&g.bounds, bc, b[3]).simd_lt(pair_margin)
                        } else {
                            grid_reached(&g.bounds, bc, pair_margin + b[3])
                        };
                        if !reached.any_true() {
                            continue;
                        }
                        self.place(simd, link, s);
                        for i in first..end {
                            let p = V3::load(simd, &s.centers[i]);
                            if grid_values(g, p)
                                .simd_lt(pair_margin + self.radius[i])
                                .any_true()
                            {
                                return false;
                            }
                        }
                    }
                }
                true
            },
        )
    }
}

/// Whether every lane's hands keep `region`'s bounds, as `Region::contains` tests them: with `R`
/// a hand's rotation and `S` the constraint's in the world (`R0`, or `Rf R0` relative to a hand at
/// `Rf`), the entries of `Sᵀ R` are dot products of their columns.
#[inline(always)]
fn inside<S: Simd>(simd: S, region: &Region, s: &LaneState) -> bool {
    for l in &region.limits {
        let [x, y, z] = M3::load(simd, &s.rot[l.link]).0;
        let p = V3::load(simd, &s.pos[l.link]);
        let r = l.reference;
        let (away, m22, n, d) = match l.frame {
            None => (
                p.sub(V3::splat(simd, l.center)),
                z.dot(r.z_axis),
                x.dot(r.y_axis) - y.dot(r.x_axis),
                x.dot(r.x_axis) + y.dot(r.y_axis),
            ),
            Some(f) => {
                let rf = M3::load(simd, &s.rot[f.link]);
                let center = V3::load(simd, &s.pos[f.link]).add(rf.times(l.center));
                let [sx, sy, sz] = rf.times_matrix(r).0;
                let [ax, ay, az] = rf.0;
                let d = p.sub(center);
                (
                    V3 {
                        x: ax.dot_lanes(d),
                        y: ay.dot_lanes(d),
                        z: az.dot_lanes(d),
                    },
                    z.dot_lanes(sz),
                    x.dot_lanes(sy) - y.dot_lanes(sx),
                    x.dot_lanes(sx) + y.dot_lanes(sy),
                )
            }
        };
        let keeps = away.x.abs().simd_le(F::splat(simd, l.half.x))
            & away.y.abs().simd_le(F::splat(simd, l.half.y))
            & away.z.abs().simd_le(F::splat(simd, l.half.z))
            & m22.simd_ge(F::splat(simd, l.cos_tilt))
            & d.simd_ge((n * n + d * d).sqrt() * l.cos_twist);
        if !keeps.all_true() {
            return false;
        }
    }
    true
}

/// `cpu::grid_gap` in every lane.
#[inline(always)]
fn grid_gap<S: Simd>(grid: &GridBox, p: V3<S>, radius: f32) -> F<S> {
    let zero = F::splat(p.x.simd, 0.0);
    let l = p.into_frame(&grid.rot, grid.mid);
    let outside = V3 {
        x: (l.x.abs() - grid.half.x).max(zero),
        y: (l.y.abs() - grid.half.y).max(zero),
        z: (l.z.abs() - grid.half.z).max(zero),
    };
    outside.length_squared().sqrt() - (radius - grid.sunk)
}

/// The lanes where a sphere of a link's, anywhere within its bounding sphere about `p`, may be
/// nearer a distance grid than its margin, by the grid's box (`cpu::grid_gap`): `r` is the margin
/// and the bounding sphere's radius.
#[inline(always)]
fn grid_reached<S: Simd>(grid: &GridBox, p: V3<S>, r: F<S>) -> fearless_simd::mask32x8<S> {
    let around = Prepared::Cuboid {
        rot: grid.rot,
        center: grid.mid,
        half: grid.half,
        upright: false,
    };
    within(&around, p, r - grid.sunk)
}

/// The radius the lanes give a sphere of none, and a link's bounding sphere of none: [`within`]
/// compares squares, where a point inside an obstacle is no nearer than a radius of zero, so a
/// sphere of zero radius buried in a box read as clear. Its square is still above zero in `f32`,
/// and no other radius is changed by it.
const POINT: f32 = 1e-18;

/// The lanes where `p` is nearer `o` than `r` (positive): its distance (`distance`) below `r`,
/// compared squared where that is exact.
#[inline(always)]
fn within<S: Simd>(o: &Prepared, p: V3<S>, r: F<S>) -> fearless_simd::mask32x8<S> {
    let simd = p.x.simd;
    let zero = F::splat(simd, 0.0);
    match *o {
        Prepared::Cuboid {
            rot,
            center,
            half,
            upright,
            ..
        } => {
            let l = if upright {
                p.into_upright_frame(&rot, center)
            } else {
                p.into_frame(&rot, center)
            };
            let outside = V3 {
                x: (l.x.abs() - half.x).max(zero),
                y: (l.y.abs() - half.y).max(zero),
                z: (l.z.abs() - half.z).max(zero),
            };
            outside.length_squared().simd_lt(r * r)
        }
        Prepared::Sphere { center, radius } => {
            let reach = r + radius;
            p.sub(V3::splat(simd, center))
                .length_squared()
                .simd_lt(reach * reach)
        }
        Prepared::Capsule {
            rot,
            center,
            radius,
            half_length,
        } => {
            let l = p.into_frame(&rot, center);
            let h = F::splat(simd, half_length);
            let z = l.z - l.z.max(-h).min(h);
            let reach = r + radius;
            (l.x * l.x + l.y * l.y + z * z).simd_lt(reach * reach)
        }
        Prepared::Cylinder { .. } => distance(o, p).simd_lt(r),
    }
}

/// `curve`'s value at `x` in every lane (`Curve::value`).
#[inline(always)]
fn horner<S: Simd>(c: &[f32; 5], x: F<S>) -> F<S> {
    let simd = x.simd;
    let (c0, c1, c2, c3, c4) = (
        F::splat(simd, c[0]),
        F::splat(simd, c[1]),
        F::splat(simd, c[2]),
        F::splat(simd, c[3]),
        F::splat(simd, c[4]),
    );
    c0 + x * (c1 + x * (c2 + x * (c3 + x * c4)))
}

/// Column of a revolute joint's rotation (`Joint::Revolute`): `fixed + cos(angle) * cos +
/// sin(angle) * sin`.
#[inline(always)]
fn rotation_column<S: Simd>(fixed: Vec3, cos: Vec3, sin: Vec3, cs: F<S>, sn: F<S>) -> V3<S> {
    let simd = cs.simd;
    V3 {
        x: F::splat(simd, fixed.x) + cs * cos.x + sn * sin.x,
        y: F::splat(simd, fixed.y) + cs * cos.y + sn * sin.y,
        z: F::splat(simd, fixed.z) + cs * cos.z + sn * sin.z,
    }
}

/// Sine and cosine in every lane, for finite angles: Agner Fog's vector class library's
/// polynomials (vectormath_trig.h), as `wide` evaluates them, the quadrant found in floats.
#[inline(always)]
fn sin_cos<S: Simd>(x: F<S>) -> (F<S>, F<S>) {
    const DP1: f32 = 0.78515625 * 2.0;
    const DP2: f32 = 2.418_756_5e-4 * 2.0;
    const DP3: f32 = 3.774_895e-8 * 2.0;
    const SIN: [f32; 3] = [-1.666_665_5e-1, 8.332_161e-3, -1.951_529_6e-4];
    const COS: [f32; 3] = [4.166_664_6e-2, -1.388_731_6e-3, 2.443_315_7e-5];
    let xa = x.abs();
    // The quadrant, and the angle within it.
    let y = (xa * std::f32::consts::FRAC_2_PI).round_ties_even();
    let r = xa - y * DP1;
    let r = r - y * DP2;
    let r = r - y * DP3;
    let r2 = r * r;
    let s = (r2 * SIN[2] + SIN[1]) * r2 + SIN[0];
    let s = s * (r * r2) + r;
    let c = (r2 * COS[2] + COS[1]) * r2 + COS[0];
    let c = c * (r2 * r2) + (r2 * -0.5 + 1.0);
    let quadrant = y - (y * 0.25).floor() * 4.0;
    let odd = quadrant.simd_eq(1.0) | quadrant.simd_eq(3.0);
    let (sin, cos) = (odd.select(c, s), odd.select(s, c));
    let sin_negative = quadrant.simd_ge(2.0) ^ x.simd_lt(0.0);
    let cos_negative = quadrant.simd_eq(1.0) | quadrant.simd_eq(2.0);
    (
        sin_negative.select(-sin, sin),
        cos_negative.select(-cos, cos),
    )
}

/// Signed distance from `o` to `p` in every lane (the distances of `cpu::obstacle_distance`).
#[inline(always)]
fn distance<S: Simd>(o: &Prepared, p: V3<S>) -> F<S> {
    let simd = p.x.simd;
    let zero = F::splat(simd, 0.0);
    match *o {
        Prepared::Cuboid {
            rot,
            center,
            half,
            upright,
            ..
        } => {
            let l = if upright {
                p.into_upright_frame(&rot, center)
            } else {
                p.into_frame(&rot, center)
            };
            let (qx, qy, qz) = (l.x.abs() - half.x, l.y.abs() - half.y, l.z.abs() - half.z);
            let outside = V3 {
                x: qx.max(zero),
                y: qy.max(zero),
                z: qz.max(zero),
            }
            .length();
            outside.simd_gt(zero).select(outside, qx.max(qy).max(qz))
        }
        Prepared::Sphere { center, radius } => p.sub(V3::splat(simd, center)).length() - radius,
        Prepared::Cylinder {
            rot,
            center,
            radius,
            half_height,
        } => {
            let l = p.into_frame(&rot, center);
            let dr = (l.x * l.x + l.y * l.y).sqrt() - radius;
            let dz = l.z.abs() - half_height;
            let corner = (dr * dr + dz * dz).sqrt();
            (dr.simd_gt(zero) & dz.simd_gt(zero)).select(corner, dr.max(dz))
        }
        Prepared::Capsule {
            rot,
            center,
            radius,
            half_length,
        } => {
            let l = p.into_frame(&rot, center);
            let h = F::splat(simd, half_length);
            let z = l.z - l.z.max(-h).min(h);
            (l.x * l.x + l.y * l.y + z * z).sqrt() - radius
        }
    }
}

/// The values of `g` at `p` in every lane: the lookup `world::sdf_distance` makes, without its
/// gradient.
#[inline(always)]
fn grid_values<S: Simd>(g: &PlacedGrid, p: V3<S>) -> F<S> {
    let (x, y, z): ([f32; LANES], [f32; LANES], [f32; LANES]) =
        (p.x.into(), p.y.into(), p.z.into());
    let into = g.rot.transpose();
    F::simd_from(
        p.x.simd,
        std::array::from_fn::<f32, LANES, _>(|l| {
            sdf::grid_value(&g.grid, into * (Vec3::new(x[l], y[l], z[l]) - g.center))
        }),
    )
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use glam::Quat;

    use super::*;
    use crate::device::{CollisionWeights, Device};
    use crate::fixtures;
    use crate::rng::Rng;
    use crate::robot::{AttachedObject, CollisionModel, RobotOptions};
    use crate::sdf::SdfGrid;
    use crate::spheres::SphereOptions;
    use crate::types::{Hand, ObstacleId, Pose, WorldId};
    use crate::world::{self, Obstacle, Shape, Touch, World};

    /// Every obstacle kind around an arm's workspace scaled by `s`, a distance grid of a ball
    /// among them, then the grid of a ball that reaches past its box: its faces' values are
    /// negative, so links wholly outside the box collide with it. Last a solid box as a grid,
    /// zero on its faces, turned by a quaternion as far from a unit one as a world may have, about
    /// a frame whose origin is metres away.
    fn scene(s: f32) -> World {
        let tilt = Quat::from_rotation_x(0.4) * Quat::from_rotation_z(0.3);
        let (dims, voxel, origin) = ([20, 20, 20], 0.02 * s, Vec3::new(0.1, -0.5, 0.1) * s);
        let ball = Vec3::new(0.3, -0.3, 0.3) * s;
        let distances: Vec<f32> = (0..8000)
            .map(|i| {
                let p = origin
                    + Vec3::new((i % 20) as f32, (i / 20 % 20) as f32, (i / 400) as f32) * voxel;
                p.distance(ball) - 0.08 * s
            })
            .collect();
        let grid = Arc::new(SdfGrid::try_new(dims, voxel, origin, &distances).unwrap());
        let reaching: Vec<f32> = (0..1000)
            .map(|i| {
                let at = Vec3::new((i % 10) as f32, (i / 10 % 10) as f32, (i / 100) as f32);
                ((at - 4.5) * voxel).length() - 0.25 * s
            })
            .collect();
        let past_its_box = SdfGrid::try_new([10, 10, 10], voxel, Vec3::ZERO, &reaching).unwrap();
        let solid: Vec<f32> = (0..1000)
            .map(|i| {
                let at = Vec3::new((i % 10) as f32, (i / 10 % 10) as f32, (i / 100) as f32);
                ((at - 4.5).abs().max_element() - 4.5) * voxel
            })
            .collect();
        let far_frame = Vec3::new(2.9, -0.1, -0.1) * s;
        let solid = SdfGrid::try_new([10, 10, 10], voxel, far_frame, &solid).unwrap();
        let v = |x: f32, y: f32, z: f32| Vec3::new(x, y, z) * s;
        World::new(vec![
            Obstacle::new(
                Shape::Cuboid {
                    half_extents: v(0.05, 0.2, 0.1),
                },
                Pose::new(v(0.5, 0.0, 0.3), tilt),
            ),
            // Upright: turned about z only.
            Obstacle::new(
                Shape::Cuboid {
                    half_extents: v(0.15, 0.05, 0.2),
                },
                Pose::new(v(0.1, -0.5, 0.2), Quat::from_rotation_z(0.7)),
            ),
            Obstacle::sphere(v(0.0, 0.5, 0.5), 0.1 * s),
            Obstacle::new(
                Shape::Cylinder {
                    radius: 0.06 * s,
                    half_height: 0.2 * s,
                },
                Pose::new(v(-0.4, 0.0, 0.4), tilt),
            ),
            Obstacle::new(
                Shape::Capsule {
                    radius: 0.05 * s,
                    half_length: 0.15 * s,
                },
                Pose::new(v(0.2, 0.4, 0.1), tilt),
            ),
            Obstacle::new(Shape::Sdf { grid }, Pose::new(Vec3::ZERO, Quat::IDENTITY)),
            Obstacle::new(
                Shape::Sdf {
                    grid: Arc::new(past_its_box),
                },
                Pose::new(v(-0.45, 0.25, 0.55), tilt),
            ),
            Obstacle::new(
                Shape::Sdf {
                    grid: Arc::new(solid),
                },
                Pose::new(v(3.3, -0.45, 0.75), Quat::from_xyzw(0.0, 0.0, 0.99905, 0.0)),
            ),
        ])
    }

    /// The device's clearances (eight at a time, in runs that share a world) against `evaluate`,
    /// the scalar twin of the GPU kernels.
    /// With `arm`, the inputs must collide and miss both ways; otherwise the clearances must
    /// still follow the configuration.
    /// Returns how many of its configurations are in an obstacle, of those `keeps` was held to
    /// without a margin.
    fn lanes_match_the_scalar_twin(robot: &Robot, arm: bool) -> usize {
        let device = Device::cpu(robot).unwrap();
        // The third world lets the tip touch the tilted box and a middle link the grid.
        let checked: Vec<&str> = (0..robot.links.len())
            .filter(|&i| robot.sphere_ranges[i][1] > 0 && !robot.links[i].chain.is_empty())
            .map(|i| robot.links[i].name.as_str())
            .collect();
        let mut touched = scene(1.0);
        let last = Touch::new([checked[checked.len() - 1]]);
        touched[ObstacleId(0)].touch.push(last);
        let middle = Touch::new([checked[checked.len() / 2]]);
        touched[ObstacleId(5)].touch.push(middle);
        let scenes = [scene(1.0), World::default(), touched];
        let worlds = device.upload(&scenes).unwrap();
        let n = robot.dof();
        let mut rng = Rng::new(7);
        let items = 3000;
        let q: Vec<f32> = (0..items)
            .flat_map(|_| {
                (0..n)
                    .map(|j| rng.range(robot.lower[j].max(-3.2), robot.upper[j].min(3.2)))
                    .collect::<Vec<_>>()
            })
            .collect();
        // Runs of three, so runs and chunks of eight cross.
        let item_world: Vec<WorldId> = (0..items).map(|i| WorldId(i / 3 % 3)).collect();
        let clearances = device.clearance(&worlds, &item_world, &q, &[]).unwrap();
        let lanes: Vec<[f32; 2]> = clearances
            .iter()
            .map(|c| [c.world, c.self_collision])
            .collect();
        let scalar = device
            .evaluate(&worlds, &item_world, &q, &CollisionWeights::NONE)
            .unwrap();
        // The baseline SIMD level too (SSE2 on x86-64), one configuration at a time.
        let mut baseline = Lanes::new(robot);
        baseline.level = Level::baseline();
        let prepared = crate::cpu::prepare(robot, &scenes).expect("the scenes are well formed");
        let mut scratch = baseline.scratch();
        let mut out = [[0.0; 2]];
        let lanes_baseline: Vec<[f32; 2]> = (0..items)
            .map(|i| {
                let (world, q) = (&prepared[item_world[i].0], &q[i * n..(i + 1) * n]);
                fearless_simd::dispatch!(baseline.level, simd => {
                    baseline.clearance(simd, world, q, &mut out, &mut scratch)
                });
                out[0]
            })
            .collect();
        // The touches matter: the same configurations clear by more in the third world.
        let world_clearance = |w: usize| {
            device
                .evaluate(
                    &worlds,
                    &vec![WorldId(w); items],
                    &q,
                    &CollisionWeights::NONE,
                )
                .unwrap()
                .world_clearance
        };
        let (plain, touching) = (world_clearance(0), world_clearance(2));
        let freed = plain.iter().zip(&touching).filter(|(a, b)| b > a).count();
        assert!(
            !arm || freed > 10,
            "{}: the touches change only {freed} clearances",
            robot.name()
        );
        let (mut hits, mut misses, mut self_hits) = (0, 0, 0);
        let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
        for i in 0..items {
            let expected = [scalar.world_clearance[i], scalar.self_clearance[i]];
            for k in 0..2 {
                for (level, lanes) in [("best", &lanes), ("baseline", &lanes_baseline)] {
                    let (a, b) = (lanes[i][k], expected[k]);
                    assert!(
                        (a - b).abs() <= 2e-5,
                        "{} ({level}): item {i} clearance {k}: {a} vs {b}",
                        robot.name()
                    );
                }
            }
            hits += usize::from(expected[0] < 0.0);
            misses += usize::from(item_world[i] != WorldId(1) && expected[0] > 0.0);
            self_hits += usize::from(expected[1] < 0.0);
            if item_world[i] != WorldId(1) {
                (lo, hi) = (lo.min(expected[0]), hi.max(expected[0]));
            }
        }
        // `keeps`, at the best level and the baseline, agrees with the clearances away from the
        // boundary: the world kept at a margin, no self-collision, and with `apart`, links kept
        // that far apart, as splines keep them. A wide margin keeps the twin from letting a link's
        // bounding sphere stand in for its spheres, which `keeps` always checks.
        let apart = 0.01;
        let exact = CollisionWeights {
            margin: 10.0,
            self_margin: 10.0,
            ..CollisionWeights::NONE
        };
        let scalar = device.evaluate(&worlds, &item_world, &q, &exact).unwrap();
        // Without a margin too, where a sphere of no radius is nearer nothing than its radius.
        let levels = [Level::new(), Level::baseline()];
        let cases = levels
            .into_iter()
            .flat_map(|level| [(level, 0.01), (level, 0.0)]);
        let mut buried = 0;
        for (level, margin) in cases {
            let mut lanes = Lanes::new(robot);
            lanes.level = level;
            let mut scratch = lanes.scratch();
            let (mut kept, mut not, mut near) = (0, 0, 0);
            for i in 0..items {
                let (w, sc) = (scalar.world_clearance[i], scalar.self_clearance[i]);
                if (w - margin).abs() < 1e-4 || sc.abs() < 1e-4 || (sc - apart).abs() < 1e-4 {
                    continue;
                }
                let (world, q) = (&prepared[item_world[i].0], &q[i * n..(i + 1) * n]);
                let (keeps, apart_kept) = fearless_simd::dispatch!(level, simd => {
                    let margin = [margin; LANES];
                    let (none, both) = ([0.0; LANES], [apart; LANES]);
                    let none = lanes.keeps(simd, world, q, margin, none, None, &mut scratch);
                    let both = lanes.keeps(simd, world, q, margin, both, None, &mut scratch);
                    (none, both)
                });
                assert_eq!(
                    (keeps, apart_kept),
                    (w > margin && sc > 0.0, w > margin && sc > apart),
                    "{}: item {i} keeps {keeps}, apart {apart_kept}: {w}, self {sc}",
                    robot.name()
                );
                if keeps {
                    kept += 1
                } else {
                    not += 1
                }
                near += usize::from(keeps && !apart_kept);
                buried += usize::from(margin == 0.0 && w < 0.0);
            }
            assert!(
                !arm || (kept > 50 && not > 50 && near > 10),
                "{}: {kept} kept, {not} not, {near} only with links that close",
                robot.name()
            );
        }
        let name = robot.name();
        assert!(
            !arm || (hits > 50 && misses > 50 && self_hits > 10),
            "{name}: {hits} hits, {misses} misses, {self_hits} self"
        );
        assert!(
            hi - lo > 1e-3,
            "{name}: world clearances should follow the configuration"
        );
        buried
    }

    /// The box test the searches run before a grid's lookups reaches as far as those lookups
    /// would, under a unit rotation and ones a thousandth off, which are made unit
    /// (`cpu::grid_gap` is held to the same by the devices' tests).
    #[test]
    fn a_grids_box_is_reached_as_far_as_its_lookups_read() {
        let origin = Vec3::new(-0.15, -0.15, -0.05);
        let grid = SdfGrid::try_new([4, 4, 2], 0.1, origin, &[0.0; 32]).expect("a grid");
        let center = Vec3::new(0.3, -0.2, 0.4);
        for norm in [1.0f32, 0.9991, 1.0009] {
            let rot = world::frame(Quat::from_xyzw(0.0, 0.0, norm, 0.0));
            let grid_box = GridBox::of(&grid, rot, center);
            for (away, radius) in [(0.5f32, 0.3f32), (0.25, 0.2), (1.0, 0.9)] {
                // A bounding sphere beside the slab, its nearest point just inside a margin.
                let p = center + Vec3::X * (0.15 + away);
                let read = world::sdf_distance(rot, center, &grid, p - Vec3::X * radius).0;
                let margin = read + 1e-4;
                for level in [Level::new(), Level::baseline()] {
                    let reached = fearless_simd::dispatch!(level, simd => {
                        let reach = F::splat(simd, margin + radius);
                        grid_reached(&grid_box, V3::splat(simd, p), reach).any_true()
                    });
                    assert!(
                        reached,
                        "norm {norm}: {read} from the slab, within {margin}"
                    );
                }
            }
        }
    }

    /// `keeps` with constraints agrees with `Region::contains` on states free of self-collision, at
    /// the best SIMD level and the baseline, on states that keep each bound and states that break
    /// it, in the world and relative to a second hand at the arm's fourth link.
    #[test]
    fn lanes_keep_constraints_as_the_scalar_test_does() {
        use std::f32::consts::PI;

        use crate::constraint::{HandConstraint, Region};

        let options = RobotOptions {
            ee_links: vec!["panda_hand".into(), "panda_link4".into()],
            ..fixtures::panda_options()
        };
        let robot = Robot::load(fixtures::PANDA, &options).unwrap();
        let n = robot.dof();
        let prepared = crate::cpu::prepare(&robot, &[World::default()]).unwrap();
        let mut rng = Rng::new(11);
        let random = |rng: &mut Rng| -> Vec<f32> {
            (0..n)
                .map(|j| rng.range(robot.lower[j], robot.upper[j]))
                .collect()
        };
        let kinds = [
            (false, Vec3::new(0.1, 0.15, 0.12), PI, PI),
            (false, Vec3::INFINITY, 0.3, PI),
            (false, Vec3::INFINITY, PI, 0.4),
            (false, Vec3::splat(0.2), 0.5, 0.6),
            (true, Vec3::new(0.05, 0.08, 0.06), PI, PI),
            (true, Vec3::INFINITY, 0.3, 0.4),
            (true, Vec3::splat(0.1), 0.5, 0.6),
        ];
        for level in [Level::new(), Level::baseline()] {
            let mut lanes = Lanes::new(&robot);
            lanes.level = level;
            let mut scratch = lanes.scratch();
            let mut counts = [[0usize; 2]; 7];
            for _ in 0..4000 {
                let kind = ((rng.uniform() * 7.0) as usize).min(6);
                let (relative, position, tilt, twist) = kinds[kind];
                let q = random(&mut rng);
                // Measured from a pose near the state's, so that it keeps the bounds about as
                // often as it breaks them.
                let near: Vec<f32> = q.iter().map(|v| v + rng.range(-0.5, 0.5)).collect();
                let pose = if relative {
                    robot
                        .ee_pose(&near, Hand(1))
                        .inverse()
                        .mul_pose(robot.ee_pose(&near, Hand(0)))
                } else {
                    robot.ee_pose(&near, Hand(0))
                };
                let c = HandConstraint {
                    relative_to: relative.then_some(Hand(1)),
                    position,
                    tilt,
                    twist,
                    ..HandConstraint::new(Hand(0), pose)
                };
                let region = Region::new(&robot, &[c]);
                // Self-collision fails both.
                let (free, keeps) = fearless_simd::dispatch!(level, simd => {
                    let world = &prepared[0];
                    let none = [0.0; LANES];
                    let free = lanes.keeps(simd, world, &q, none, none, None, &mut scratch);
                    let region = Some(&region);
                    let keeps = lanes.keeps(simd, world, &q, none, none, region, &mut scratch);
                    (free, keeps)
                });
                if !free {
                    continue;
                }
                assert_eq!(
                    keeps,
                    region.contains(&robot.fk(&q)),
                    "kind {kind} at {q:?}"
                );
                counts[kind][usize::from(keeps)] += 1;
            }
            assert!(
                counts.iter().all(|c| c[0] > 20 && c[1] > 20),
                "every kind should keep and break its bounds: {counts:?}"
            );
        }
    }

    #[test]
    fn lanes_match_the_scalar_twin_on_every_robot() {
        let panda = fixtures::panda();
        lanes_match_the_scalar_twin(&panda, /* arm */ true);
        // Its fingers slide on prismatic joints.
        let model = CollisionModel::load("assets/franka/panda_collision.json").unwrap();
        let options = RobotOptions {
            collision_model: Some(model),
            ..Default::default()
        };
        let fingers = Robot::load("assets/franka/franka_panda.urdf", &options).unwrap();
        lanes_match_the_scalar_twin(&fingers, /* arm */ true);
        let held = panda
            .attach(&AttachedObject {
                name: "box".into(),
                link: "panda_hand".into(),
                shapes: vec![Obstacle::cuboid(
                    Vec3::new(0.0, 0.0, 0.15),
                    Vec3::new(0.04, 0.04, 0.06),
                )],
                touch_links: vec!["panda_leftfinger".into(), "panda_rightfinger".into()],
                spheres: SphereOptions::default(),
                inertial: None,
            })
            .unwrap();
        lanes_match_the_scalar_twin(&held, /* arm */ true);
        // Quartic mimic joints closing a loop, and a prismatic-free arm with joints wider than a
        // turn. Its meshes are not in the repository; a sphere at each link's origin and
        // one off it.
        let path = "assets/menagerie/robotiq_2f85/2f85.xml";
        let bare = Robot::load(
            path,
            &RobotOptions {
                collision_model: Some(CollisionModel::default()),
                ..Default::default()
            },
        );
        let spheres = bare
            .unwrap()
            .links
            .iter()
            .map(|l| {
                (
                    l.name.clone(),
                    vec![[0.0, 0.0, 0.0, 0.01], [0.0, 0.02, 0.03, 0.01]],
                )
            })
            .collect();
        let model = CollisionModel {
            spheres,
            ..Default::default()
        };
        let gripper = Robot::load(
            path,
            &RobotOptions {
                collision_model: Some(model),
                ..Default::default()
            },
        )
        .unwrap();
        lanes_match_the_scalar_twin(&gripper, /* arm */ false);
        let ur5e = Robot::load(
            "assets/ur5e/ur_description/urdf/ur5e.urdf",
            &RobotOptions::default(),
        )
        .unwrap();
        lanes_match_the_scalar_twin(&ur5e, /* arm */ true);
        // A high-budget UR5e whose arm links span multiple spatial clusters (> CLUSTER_MIN
        // spheres/link).
        let ur5e_dense = Robot::load(
            "assets/ur5e/ur_description/urdf/ur5e.urdf",
            &RobotOptions {
                spheres: SphereOptions {
                    budget: Some(512),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();
        assert!(
            ur5e_dense.has_clusters,
            "budget 512 on UR5e must put multiple clusters on its links"
        );
        lanes_match_the_scalar_twin(&ur5e_dense, /* arm */ true);
        // Self-collision buffers that narrow every link's spheres as far as a model may: the
        // world's checks still rule a link out by its spheres whole.
        let cached = || CollisionModel::load("assets/franka/panda_collision.json").unwrap();
        let with = |model: CollisionModel| {
            let options = RobotOptions {
                collision_model: Some(model),
                ..fixtures::panda_options()
            };
            Robot::load(fixtures::PANDA, &options).unwrap()
        };
        let mut narrowed = cached();
        for (link, spheres) in &narrowed.spheres {
            let smallest = spheres.iter().map(|s| s[3]).fold(f32::INFINITY, f32::min);
            if smallest.is_finite() {
                let buffer = -0.9 * smallest;
                narrowed.self_collision_buffer.insert(link.clone(), buffer);
            }
        }
        let buried = lanes_match_the_scalar_twin(&with(narrowed), /* arm */ false);
        assert!(buried > 50, "narrowed buffers: {buried} in an obstacle");
        // Spheres of no radius: points, which collide where they are inside an obstacle.
        let mut points = cached();
        for sphere in points.spheres.values_mut().flatten() {
            sphere[3] = 0.0;
        }
        points.self_collision_buffer.clear();
        let buried = lanes_match_the_scalar_twin(&with(points), /* arm */ false);
        assert!(buried > 50, "points: {buried} in an obstacle");
    }

    /// The clearance cutoff's work counts a pair of links of which one is split into clusters by
    /// their pairs of clusters, and every other pair by its pairs of spheres: the Panda's work is
    /// the 1,478 its cutoff is set by, and holding a bar of many spheres adds the bar's link, its
    /// spheres and, against each link it is checked with, its clusters times that link's.
    #[test]
    fn a_link_split_into_clusters_counts_its_pairs_of_clusters() {
        let panda = fixtures::panda();
        assert_eq!(
            Lanes::new(&panda).clearance_work(),
            1478,
            "the Panda's links, spheres and sphere pairs"
        );
        let held = panda
            .attach(&AttachedObject {
                name: "bar".into(),
                link: "panda_hand".into(),
                shapes: vec![Obstacle::cuboid(
                    Vec3::new(0.0, 0.0, 0.18),
                    Vec3::new(0.025, 0.025, 0.08),
                )],
                touch_links: vec![],
                spheres: SphereOptions {
                    tolerance: 0.0045,
                    ..Default::default()
                },
                inertial: None,
            })
            .unwrap();
        // Attached objects are links after every one of the robot's.
        let bar = held.links.len() - 1;
        let clusters = |link: usize| held.cluster_ranges[link][1] as usize;
        assert!(
            clusters(bar) > 1,
            "the bar's spheres are split into clusters"
        );
        let pairs: usize = (held.self_link_pairs.iter())
            .filter(|lp| lp.b as usize == bar)
            .map(|lp| clusters(bar) * clusters(lp.a as usize))
            .sum();
        let spheres = held.sphere_ranges[bar][1] as usize;
        assert_eq!(
            Lanes::new(&held).clearance_work(),
            1478 + 36 + 4 * spheres + pairs,
            "the bar's link, its spheres and its pairs of clusters with the Panda's links"
        );
    }

    #[test]
    fn guarded_clearances_match_scalar_twin() {
        let robot = Robot::load(
            "assets/ur5e/ur_description/urdf/ur5e.urdf",
            &RobotOptions::default(),
        )
        .unwrap();
        let checked: Vec<&str> = (0..robot.links.len())
            .filter(|&i| robot.sphere_ranges[i][1] > 0 && !robot.links[i].chain.is_empty())
            .map(|i| robot.links[i].name.as_str())
            .collect();
        let mut guarded = scene(1.0);
        let guards = [
            (0, checked[checked.len() - 1], -0.025),
            (1, checked[checked.len() - 1], 0.03),
            (5, checked[checked.len() / 2], -0.02),
            (6, checked[checked.len() / 2], 0.025),
        ];
        for (obstacle, link, clearance) in guards {
            let touch = Touch {
                clearance: Some(clearance),
                ..Touch::new([link])
            };
            guarded[ObstacleId(obstacle)].touch.push(touch);
        }
        let device = Device::cpu(&robot).unwrap();
        let worlds = device.upload(std::slice::from_ref(&guarded)).unwrap();
        let n = robot.dof();
        let mut rng = Rng::new(13);
        let items = 512;
        let q: Vec<f32> = (0..items)
            .flat_map(|_| {
                (0..n)
                    .map(|j| rng.range(robot.lower[j].max(-3.2), robot.upper[j].min(3.2)))
                    .collect::<Vec<_>>()
            })
            .collect();
        let item_world = vec![WorldId(0); items];
        let clearances = device.clearance(&worlds, &item_world, &q, &[]).unwrap();
        let lanes: Vec<[f32; 2]> = clearances
            .iter()
            .map(|c| [c.world, c.self_collision])
            .collect();
        let scalar = device
            .evaluate(&worlds, &item_world, &q, &CollisionWeights::NONE)
            .unwrap();
        let exact = CollisionWeights {
            margin: 10.0,
            self_margin: 10.0,
            ..CollisionWeights::NONE
        };
        let scalar_exact = device.evaluate(&worlds, &item_world, &q, &exact).unwrap();
        let prepared = crate::cpu::prepare(&robot, std::slice::from_ref(&guarded)).unwrap();
        let mut lane_checker = Lanes::new(&robot);
        lane_checker.level = Level::new();
        let mut scratch = lane_checker.scratch();
        let (mut kept, mut blocked) = (0, 0);
        // Also test positive margin (like RRT's 15 mm): negative guards bypass it while positive
        // guards take max(margin, c) and unguarded pairs enforce margin.
        let unguarded_world = scene(1.0);
        let unguarded_worlds = device.upload(&[unguarded_world]).unwrap();
        let raw_exact = device
            .evaluate(&unguarded_worlds, &item_world, &q, &exact)
            .unwrap();
        let mut margin_kept = 0;
        let mut margin_blocked = 0;
        for i in 0..items {
            assert!(
                (lanes[i][0] - scalar.world_clearance[i]).abs() <= 2e-5,
                "item {i}: {} vs {}",
                lanes[i][0],
                scalar.world_clearance[i]
            );
            let (w, sc) = (
                scalar_exact.world_clearance[i],
                scalar_exact.self_clearance[i],
            );
            if w.abs() < 1e-4 || sc.abs() < 1e-4 {
                continue;
            }
            let qi = &q[i * n..(i + 1) * n];
            let ok = fearless_simd::dispatch!(lane_checker.level, simd => {
                lane_checker.keeps(simd, &prepared[0], qi, [0.0; LANES], [0.0; LANES], None, &mut scratch)
            });
            assert_eq!(ok, w >= 0.0 && sc >= 0.0, "item {i}: w={w}, sc={sc}");
            if ok {
                kept += 1;
            } else {
                blocked += 1;
            }
            // With margin = 0.015: a state that keeps 0.015 on the unguarded world and >= 0 on the
            // guarded world must pass, and any state with w < 0 or sc < 0 must fail.
            let ok_m = fearless_simd::dispatch!(lane_checker.level, simd => {
                lane_checker.keeps(simd, &prepared[0], qi, [0.015; LANES], [0.0; LANES], None, &mut scratch)
            });
            if w < -1e-4 || sc < -1e-4 {
                assert!(!ok_m, "item {i}: margin check accepted colliding state");
            } else if w > 0.016 && raw_exact.world_clearance[i] > 0.016 && sc > 1e-4 {
                assert!(ok_m, "item {i}: margin check rejected clearly free state");
            }
            if ok_m {
                margin_kept += 1;
            } else {
                margin_blocked += 1;
            }
        }
        assert!(kept > 20 && blocked > 20, "kept={kept}, blocked={blocked}");
        assert!(
            margin_kept > 10 && margin_blocked > 20,
            "margin_kept={margin_kept}, margin_blocked={margin_blocked}"
        );
    }
}
