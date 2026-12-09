//! Clearance certificates for intervals on the executed spline clock.

use std::collections::BTreeMap;
use std::sync::Arc;

use glam::Vec3;

use crate::robot::{CLUSTER_SIZE, Fk, JointKind};
use crate::{
    Contact, Device, ObstacleId, Robot, Trajectory, WorldId, WorldPart, Worlds, cpu, pairs,
};

const FAR: f32 = 1e6;

#[derive(Debug)]
pub(super) enum Failure {
    Collision {
        time: f32,
        contacts: Vec<Contact>,
    },
    Precision {
        time: f32,
        lo: f32,
        below_floor: bool,
        pair: Contact,
    },
    Uncertified,
}

#[derive(Clone, Copy, Debug)]
struct StaticLever {
    link: usize,
    joint: usize,
    is_revolute: bool,
    is_identity: bool,
    /// Worst-case outstretched reach when no prismatic joint lies downstream (`f64::INFINITY`
    /// otherwise, in which case only the exact midpoint-axis lever bound applies).
    static_reach: f64,
}

#[derive(Clone, Debug)]
struct SweepBranch {
    links: Vec<usize>,
    world_links: Vec<usize>,
}

#[derive(Clone, Debug)]
struct BranchPair {
    ba: usize,
    bb: usize,
    pairs: Vec<u32>,
}

/// Static kinematic and branch topology cached lazily on [`Robot`] for swept certification.
#[derive(Debug)]
pub(crate) struct SweepModel {
    levers: Vec<StaticLever>,
    chain_ranges: Vec<(usize, usize)>,
    prefix_offsets: Vec<usize>,
    total_prefix: usize,
    /// Max distance from each link's bounding-sphere center to any of its sphere centers.
    center_radius: Vec<f64>,
    /// Indices into each link's cumulative travel prefix, below the pair's shared ancestor.
    relative: Vec<[usize; 2]>,
    branches: Vec<SweepBranch>,
    branch_pairs: Vec<BranchPair>,
    prismatic_links: Vec<usize>,
    base_scale: f64,
    depth: usize,
}

impl SweepModel {
    fn build(robot: &Robot) -> Self {
        let nl = robot.links.len();
        let mut levers = Vec::new();
        let mut chain_ranges = Vec::with_capacity(nl);
        let mut prefix_offsets = Vec::with_capacity(nl);
        let mut center_radius = vec![0.0_f64; nl];
        let mut total_prefix = 0usize;
        let mut base_scale = 1.0_f64;
        let mut prismatic_links = Vec::new();
        for (k, link) in robot.links.iter().enumerate() {
            if matches!(link.joint, JointKind::Prismatic { .. }) {
                prismatic_links.push(k);
            }
        }
        for (i, &[first, count]) in robot.sphere_ranges.iter().enumerate() {
            let spheres = &robot.spheres[first as usize..(first + count) as usize];
            let start = levers.len();
            prefix_offsets.push(total_prefix);
            if spheres.is_empty() {
                chain_ranges.push((start, start));
                total_prefix += 1;
                continue;
            }
            let b = robot.link_bounds[i];
            let bc = Vec3::new(b[0], b[1], b[2]).as_dvec3();
            center_radius[i] = spheres
                .iter()
                .map(|s| (s.center.as_dvec3() - bc).length())
                .fold(0.0, f64::max);
            let mut reach = spheres
                .iter()
                .map(|s| s.center.as_dvec3().length())
                .fold(0.0, f64::max);
            let mut has_prismatic = false;
            let mut at = Some(i);
            while let Some(k) = at {
                let link = &robot.links[k];
                if let Some((joint, curve)) = link.joint.actuation() {
                    let is_identity = curve == crate::description::Curve::IDENTITY;
                    let is_revolute = match link.joint {
                        JointKind::Revolute { .. } => true,
                        JointKind::Prismatic { .. } => {
                            has_prismatic = true;
                            false
                        }
                        JointKind::Fixed => unreachable!("actuated joint"),
                    };
                    let static_reach = if has_prismatic { f64::INFINITY } else { reach };
                    levers.push(StaticLever {
                        link: k,
                        joint,
                        is_revolute,
                        is_identity,
                        static_reach,
                    });
                }
                reach += link.origin.trans.as_dvec3().length();
                at = link.parent;
            }
            base_scale = base_scale.max(reach);
            let end = levers.len();
            chain_ranges.push((start, end));
            total_prefix += (end - start) + 1;
        }
        let relative = robot
            .self_link_pairs
            .iter()
            .map(|lp| {
                let (as_, ae) = chain_ranges[lp.a as usize];
                let (bs, be) = chain_ranges[lp.b as usize];
                let a = &levers[as_..ae];
                let b = &levers[bs..be];
                let common = a
                    .iter()
                    .rev()
                    .zip(b.iter().rev())
                    .take_while(|(x, y)| x.link == y.link)
                    .count();
                [a.len() - common, b.len() - common]
            })
            .collect();

        // Partition sphere-bearing links into kinematic branches so separated arms certify all
        // their link pairs with one swept AABB test.
        let mut children = vec![vec![]; nl];
        let mut roots = vec![];
        for (i, link) in robot.links.iter().enumerate() {
            match link.parent {
                Some(p) => children[p].push(i),
                None => roots.push(i),
            }
        }
        let has_spheres: Vec<bool> = robot.sphere_ranges.iter().map(|&[_, c]| c > 0).collect();
        let mut sub_count = vec![0usize; nl];
        for i in (0..nl).rev() {
            let mut c = usize::from(has_spheres[i]);
            for &ch in &children[i] {
                c += sub_count[ch];
            }
            sub_count[i] = c;
        }
        let mut raw_branches = vec![];
        for r in roots {
            if sub_count[r] > 0 {
                let mut stem = vec![];
                collect_branches(
                    r,
                    &children,
                    &has_spheres,
                    &sub_count,
                    &mut stem,
                    &mut raw_branches,
                );
            }
        }
        let mut link_branch = vec![usize::MAX; nl];
        let mut branches = Vec::with_capacity(raw_branches.len());
        for (bi, links) in raw_branches.into_iter().enumerate() {
            let mut world_links = Vec::new();
            for &l in &links {
                link_branch[l] = bi;
                if !robot.links[l].chain.is_empty() {
                    world_links.push(l);
                }
            }
            branches.push(SweepBranch { links, world_links });
        }
        let mut grouped: BTreeMap<(usize, usize), Vec<u32>> = BTreeMap::new();
        for (idx, lp) in robot.self_link_pairs.iter().enumerate() {
            let (ba, bb) = (link_branch[lp.a as usize], link_branch[lp.b as usize]);
            let key = (ba.min(bb), ba.max(bb));
            grouped.entry(key).or_default().push(idx as u32);
        }
        let branch_pairs = grouped
            .into_iter()
            .map(|((ba, bb), pairs)| BranchPair { ba, bb, pairs })
            .collect();
        let depth = robot.links.iter().map(|l| l.chain.len()).max().unwrap_or(0);
        Self {
            levers,
            chain_ranges,
            prefix_offsets,
            total_prefix,
            center_radius,
            relative,
            branches,
            branch_pairs,
            prismatic_links,
            base_scale,
            depth,
        }
    }
}

fn collect_branches(
    node: usize,
    children: &[Vec<usize>],
    has_spheres: &[bool],
    sub_count: &[usize],
    stem: &mut Vec<usize>,
    out: &mut Vec<Vec<usize>>,
) {
    if has_spheres[node] {
        stem.push(node);
    }
    let active: Vec<usize> = children[node]
        .iter()
        .copied()
        .filter(|&c| sub_count[c] > 0)
        .collect();
    match active.as_slice() {
        [] => {
            if !stem.is_empty() {
                out.push(std::mem::take(stem));
            }
        }
        [only] => collect_branches(*only, children, has_spheres, sub_count, stem, out),
        many => {
            if !stem.is_empty() {
                out.push(std::mem::take(stem));
            }
            for &c in many {
                let mut branch = vec![];
                collect_branches(c, children, has_spheres, sub_count, &mut branch, out);
            }
        }
    }
}

#[derive(Clone, Copy)]
struct WorldObs {
    obs_id: usize,
    is_grid: bool,
    local_idx: usize,
}

#[derive(Clone, Copy)]
enum UnresolvedKind {
    World { link: usize, obs_id: usize },
    SelfPair { a: usize, b: usize },
}

/// Specific colliding link pair or link-obstacle pair remembered across delay trials so a
/// shifted trial that still penetrates on that pair is rejected in one pair test.
#[derive(Clone, Copy, Debug)]
pub(super) enum WitnessPair {
    World { link: usize, obs_slot: usize },
    SelfPair { a: usize, b: usize },
}

#[derive(Clone, Copy)]
struct IntervalNode {
    lo: f32,
    hi: f32,
    self_start: usize,
    self_end: usize,
    world_start: usize,
    world_end: usize,
}

/// Bounds for the sphere centers on each link, including the device's attached shapes.
pub(super) struct Sweep<'a> {
    robot: &'a Robot,
    model: Arc<SweepModel>,
    scene: &'a cpu::CpuWorld,
    world_obs: Vec<WorldObs>,
    grid_slopes: Vec<(f64, f64)>,
    curve_slopes: Vec<(f64, f64)>,
    pad: f64,
    link_moving: Vec<bool>,
    moving_links: Vec<usize>,
    moving_sphere_links: Vec<usize>,
    branch_moving: Vec<bool>,
    prefix: Vec<f64>,
    travel: Vec<f64>,
    travel_scratch: Vec<f64>,
    pos: Vec<f32>,
    fk: Fk,
    bounds: Vec<Vec3>,
    centers: Vec<Vec3>,
    centers_stamp: Vec<u32>,
    clusters: Vec<Vec3>,
    stamp: u32,
    branch_aabb: Vec<(Vec3, Vec3)>,
    cur_level: Vec<IntervalNode>,
    next_level: Vec<IntervalNode>,
    cur_self: Vec<u32>,
    next_self: Vec<u32>,
    cur_world: Vec<(u32, u32)>,
    next_world: Vec<(u32, u32)>,
    last_t0_pos: Vec<f32>,
    last_end_pos: Vec<f32>,
    stationary_ready: bool,
    end_checked: bool,
    last_hit: Option<WitnessPair>,
    region: Option<&'a crate::constraint::Region>,
}

fn compute_grid_slope(g: &cpu::PlacedGrid) -> (f64, f64) {
    *g.sweep_slope.get_or_init(|| {
        let grid = &g.grid;
        let [nx, ny, nz] = grid.dims.map(|v| v as usize);
        let decoded: Vec<f32> = grid
            .values
            .iter()
            .map(|&b| half::f16::from_bits(b).to_f32())
            .collect();
        let mut magnitude = 0.0_f32;
        for &v in &decoded {
            magnitude = magnitude.max(v.abs());
        }
        let mut max_dx = 0.0_f32;
        let mut max_dy = 0.0_f32;
        let mut max_dz = 0.0_f32;
        let plane = nx * ny;
        for z in 0..nz {
            let z_off = z * plane;
            for y in 0..ny {
                let row = &decoded[z_off + y * nx..z_off + (y + 1) * nx];
                for pair in row.windows(2) {
                    max_dx = max_dx.max((pair[0] - pair[1]).abs());
                }
                if y + 1 < ny {
                    let next_row = &decoded[z_off + (y + 1) * nx..z_off + (y + 2) * nx];
                    for (&a, &b) in row.iter().zip(next_row) {
                        max_dy = max_dy.max((a - b).abs());
                    }
                }
            }
            if z + 1 < nz {
                let cur_plane = &decoded[z_off..z_off + plane];
                let next_plane = &decoded[z_off + plane..z_off + 2 * plane];
                for (&a, &b) in cur_plane.iter().zip(next_plane) {
                    max_dz = max_dz.max((a - b).abs());
                }
            }
        }
        let inv_voxel = 1.0 / f64::from(grid.voxel);
        let dx = f64::from(max_dx) * inv_voxel;
        let dy = f64::from(max_dy) * inv_voxel;
        let dz = f64::from(max_dz) * inv_voxel;
        (
            1. + dx.hypot(dy).hypot(dz),
            32. * f64::from(f32::EPSILON) * f64::from(magnitude),
        )
    })
}

#[inline]
fn aabb_disjoint(a: (Vec3, Vec3), b: (Vec3, Vec3)) -> bool {
    a.1.x < b.0.x
        || b.1.x < a.0.x
        || a.1.y < b.0.y
        || b.1.y < a.0.y
        || a.1.z < b.0.z
        || b.1.z < a.0.z
}

impl<'a> Sweep<'a> {
    pub(super) fn new(
        device: &'a Device,
        worlds: &'a Worlds,
        world: WorldId,
        ranges: &[(f64, f64)],
        region: Option<&'a crate::constraint::Region>,
    ) -> Option<Self> {
        let robot = device.robot();
        let model = Arc::clone(
            robot
                .sweep_model
                .get_or_init(|| Arc::new(SweepModel::build(robot))),
        );
        let nl = robot.links.len();
        let mut scale = model.base_scale;
        let mut prismatic_extra = 0.0_f64;
        for &k in &model.prismatic_links {
            let ((a, b), _) = pairs::joint_values(robot, k, |j| ranges[j])?;
            prismatic_extra += a.abs().max(b.abs());
        }
        scale += prismatic_extra;
        let scene = device.contact_world(worlds, world);
        for (_, o) in worlds[world.0].iter() {
            scale = scale.max(o.pose.position.as_dvec3().length());
        }
        let grid_slopes = scene.grids.iter().map(compute_grid_slope).collect();
        let mut world_obs = Vec::new();
        for run in &scene.runs {
            for j in run.first..run.end {
                world_obs.push(WorldObs {
                    obs_id: run.obstacle + j - run.first,
                    is_grid: run.grids,
                    local_idx: j,
                });
            }
        }
        let mut curve_slopes = vec![(1.0_f64, 0.0_f64); nl];
        for (k, link) in robot.links.iter().enumerate() {
            if let Some((joint, curve)) = link.joint.actuation()
                && curve != crate::description::Curve::IDENTITY
            {
                let x = ranges[joint].0.abs().max(ranges[joint].1.abs());
                let c = curve.0.map(f64::from);
                let slope = ((4. * c[4].abs() * x + 3. * c[3].abs()) * x + 2. * c[2].abs()) * x
                    + c[1].abs();
                // Absolute Horner roundoff at both poses, including cancellation in a polynomial
                // mimic joint.
                let magnitude = c
                    .iter()
                    .rev()
                    .fold(0., |y: f64, &coeff| y * x + coeff.abs());
                let rounding = 16. * f64::from(f32::EPSILON) * magnitude;
                curve_slopes[k] = (slope, rounding);
            }
        }
        let joint_moving: Vec<bool> = ranges.iter().map(|&(lo, hi)| lo != hi).collect();
        let mut link_moving = vec![false; nl];
        for (i, link) in robot.links.iter().enumerate() {
            let parent_moves = link.parent.is_some_and(|p| link_moving[p]);
            let self_moves = link.joint.actuation().is_some_and(|(j, _)| joint_moving[j]);
            link_moving[i] = parent_moves || self_moves;
        }
        let moving_links: Vec<usize> = (0..nl).filter(|&i| link_moving[i]).collect();
        let moving_sphere_links: Vec<usize> = (0..nl)
            .filter(|&i| link_moving[i] && robot.sphere_ranges[i][1] > 0)
            .collect();
        let branch_moving: Vec<bool> = model
            .branches
            .iter()
            .map(|b| b.links.iter().any(|&l| link_moving[l]))
            .collect();
        // Roundoff in the f32 FK and basis at both ends of a moving interval.
        let pad = 32. * f64::from(f32::EPSILON) * scale * (1. + model.depth as f64);
        let branch_count = model.branches.len();
        let prefix = vec![0.0_f64; model.total_prefix];
        Some(Self {
            robot,
            model,
            scene,
            world_obs,
            grid_slopes,
            curve_slopes,
            pad,
            link_moving,
            moving_links,
            moving_sphere_links,
            branch_moving,
            prefix,
            travel: vec![0.; robot.dof()],
            travel_scratch: vec![0.; robot.dof()],
            pos: vec![0.; robot.dof()],
            fk: Fk::new(nl),
            bounds: vec![Vec3::ZERO; nl],
            centers: vec![Vec3::ZERO; robot.spheres.len()],
            centers_stamp: vec![0; nl],
            clusters: vec![Vec3::ZERO; robot.link_clusters.len()],
            stamp: 1,
            branch_aabb: vec![(Vec3::ZERO, Vec3::ZERO); branch_count],
            cur_level: Vec::with_capacity(64),
            next_level: Vec::with_capacity(64),
            cur_self: Vec::with_capacity(256),
            next_self: Vec::with_capacity(256),
            cur_world: Vec::with_capacity(256),
            next_world: Vec::with_capacity(256),
            last_t0_pos: Vec::new(),
            last_end_pos: Vec::new(),
            stationary_ready: false,
            end_checked: false,
            last_hit: None,
            region,
        })
    }

    #[inline]
    fn motion(&self, link: usize) -> f64 {
        let (start, end) = self.model.chain_ranges[link];
        self.prefix[self.model.prefix_offsets[link] + (end - start)]
    }

    #[inline]
    fn next_stamp(&mut self) {
        if self.stamp >= u32::MAX - 2 {
            for g in &mut self.centers_stamp {
                if *g != u32::MAX {
                    *g = 0;
                }
            }
            self.stamp = 1;
        } else {
            self.stamp += 1;
        }
    }

    #[inline]
    fn ensure_spheres(&mut self, link: usize) {
        let cur = self.centers_stamp[link];
        if cur == self.stamp || cur == u32::MAX {
            return;
        }
        self.centers_stamp[link] = if self.link_moving[link] {
            self.stamp
        } else {
            u32::MAX
        };
        let [first, count] = self.robot.sphere_ranges[link].map(|v| v as usize);
        let (rot, pos) = (self.fk.rot[link], self.fk.pos[link]);
        for s in first..first + count {
            self.centers[s] = rot * self.robot.spheres[s].center + pos;
        }
        if self.robot.has_clusters {
            let [cfirst, ccount] = self.robot.cluster_ranges[link].map(|v| v as usize);
            if ccount > 1 {
                for c in cfirst..cfirst + ccount {
                    let cl = self.robot.link_clusters[c];
                    self.clusters[c] = rot * Vec3::new(cl[0], cl[1], cl[2]) + pos;
                }
            }
        }
    }

    fn update_all_bounds(&mut self) {
        for (l, &[_, count]) in self.robot.sphere_ranges.iter().enumerate() {
            if count > 0 {
                let b = self.robot.link_bounds[l];
                self.bounds[l] = self.fk.rot[l] * Vec3::new(b[0], b[1], b[2]) + self.fk.pos[l];
            }
        }
    }

    fn update_moving_bounds(&mut self) {
        for &l in &self.moving_sphere_links {
            let b = self.robot.link_bounds[l];
            self.bounds[l] = self.fk.rot[l] * Vec3::new(b[0], b[1], b[2]) + self.fk.pos[l];
        }
    }

    fn update_branch_aabb(&mut self, branch_idx: usize, swept: bool) {
        let branch = &self.model.branches[branch_idx];
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        let pad = self.pad;
        for &l in &branch.links {
            let c = self.bounds[l];
            let mut r = self.robot.link_bounds[l][3] + 1e-4;
            if swept {
                let m = self.motion(l);
                if m > 0. {
                    r += ((m + pad) as f32).next_up();
                }
            }
            let (l_lo, l_hi) = cpu::outward_aabb(c, r);
            lo = lo.min(l_lo);
            hi = hi.max(l_hi);
        }
        self.branch_aabb[branch_idx] = (lo, hi);
    }

    /// Exact signed distance for `(link, obs)` if `< within`, otherwise `>= within`.
    /// Returns early on penetration (`< 0.0`).
    fn world_pair_distance(&mut self, link: usize, obs: WorldObs, within: f32) -> f32 {
        if self.scene.touch.contains(obs.obs_id, link) {
            return FAR;
        }
        let shift = self.scene.touch.guard(obs.obs_id, link).unwrap_or(0.0);
        let bc = self.bounds[link];
        let radius = cpu::outward_radius(bc, self.robot.link_bounds[link][3]);
        let gate = within.max(0.) * cpu::RADIUS_PAD_SCALE + 1e-5;
        if obs.is_grid {
            let raw = cpu::grid_gap(&self.scene.grids[obs.local_idx].bounds, bc, radius);
            if (shift >= 0.0 || raw > 0.0) && raw - shift > gate {
                return FAR;
            }
        } else {
            let (lo, hi) = self.scene.aabbs[obs.local_idx];
            let gap = (lo - bc).max(bc - hi).max_element() - radius;
            if gap - shift > gate {
                return FAR;
            }
        }
        self.ensure_spheres(link);
        let [first, count] = self.robot.sphere_ranges[link].map(|v| v as usize);
        let mut distance = FAR;
        if obs.is_grid {
            let g = &self.scene.grids[obs.local_idx];
            if self.robot.has_clusters {
                let [cfirst, ccount] = self.robot.cluster_ranges[link].map(|v| v as usize);
                if ccount > 1 {
                    for ci in 0..ccount {
                        let cc = self.clusters[cfirst + ci];
                        let cr = cpu::outward_radius(cc, self.robot.link_clusters[cfirst + ci][3]);
                        let raw = cpu::grid_gap(&g.bounds, cc, cr);
                        if (shift >= 0.0 || raw > 0.0) && raw - shift > gate {
                            continue;
                        }
                        let s0 = first + ci * CLUSTER_SIZE;
                        let s1 = (s0 + CLUSTER_SIZE).min(first + count);
                        for s in s0..s1 {
                            let d = cpu::grid_distance(g, self.centers[s])
                                - self.robot.spheres[s].radius
                                - shift;
                            if d < 0.0 {
                                return d;
                            }
                            distance = distance.min(d);
                        }
                    }
                    return distance;
                }
            }
            for s in first..first + count {
                let d =
                    cpu::grid_distance(g, self.centers[s]) - self.robot.spheres[s].radius - shift;
                if d < 0.0 {
                    return d;
                }
                distance = distance.min(d);
            }
            return distance;
        }
        let prim = &self.scene.primitives[obs.local_idx];
        let (olo, ohi) = self.scene.aabbs[obs.local_idx];
        if self.robot.has_clusters {
            let [cfirst, ccount] = self.robot.cluster_ranges[link].map(|v| v as usize);
            if ccount > 1 {
                for ci in 0..ccount {
                    let cc = self.clusters[cfirst + ci];
                    let cr = cpu::outward_radius(cc, self.robot.link_clusters[cfirst + ci][3]);
                    if (olo - cc).max(cc - ohi).max_element() - cr - shift > gate {
                        continue;
                    }
                    let s0 = first + ci * CLUSTER_SIZE;
                    let s1 = (s0 + CLUSTER_SIZE).min(first + count);
                    for s in s0..s1 {
                        let sp = &self.robot.spheres[s];
                        let p = self.centers[s];
                        if (olo - p).max(p - ohi).max_element()
                            - cpu::outward_radius(p, sp.radius)
                            - shift
                            > gate
                        {
                            continue;
                        }
                        let d = cpu::obstacle_distance(prim, &p).0 - sp.radius - shift;
                        if d < 0.0 {
                            return d;
                        }
                        distance = distance.min(d);
                    }
                }
                return distance;
            }
        }
        for s in first..first + count {
            let sp = &self.robot.spheres[s];
            let p = self.centers[s];
            let d = cpu::obstacle_distance(prim, &p).0 - sp.radius - shift;
            if d < 0.0 {
                return d;
            }
            distance = distance.min(d);
        }
        distance
    }

    /// Exact signed distance for self-collision link pair `(a, b)` if `< within`, otherwise
    /// `>= within`. Returns early on penetration (`< 0.0`).
    fn self_pair_distance(&mut self, a: usize, b: usize, within: f32) -> f32 {
        let gate = within.max(0.) * cpu::RADIUS_PAD_SCALE + 1e-5;
        let ba = self.robot.link_bounds[a];
        let bb = self.robot.link_bounds[b];
        let ca_bound0 = self.bounds[a];
        let cb_bound0 = self.bounds[b];
        let ra_bound0 = cpu::outward_radius(ca_bound0, ba[3]);
        let rb_bound0 = cpu::outward_radius(cb_bound0, bb[3]);
        let reach = ra_bound0 + rb_bound0 + gate;
        if ca_bound0.distance_squared(cb_bound0) > reach * reach {
            return FAR;
        }
        self.ensure_spheres(a);
        self.ensure_spheres(b);
        let [ca_base0, nca0] = self.robot.cluster_ranges[a].map(|v| v as usize);
        let [cb_base0, ncb0] = self.robot.cluster_ranges[b].map(|v| v as usize);
        let mut distance = FAR;
        if !self.robot.has_clusters || (nca0 <= 1 && ncb0 <= 1) {
            let [first_a, count_a] = self.robot.sphere_ranges[a].map(|v| v as usize);
            let [first_b, count_b] = self.robot.sphere_ranges[b].map(|v| v as usize);
            let a_spheres = &self.robot.spheres[first_a..first_a + count_a];
            let a_centers = &self.centers[first_a..first_a + count_a];
            let b_spheres = &self.robot.spheres[first_b..first_b + count_b];
            let b_centers = &self.centers[first_b..first_b + count_b];
            for (sa, &pa) in a_spheres.iter().zip(a_centers) {
                let ra_s = sa.radius + sa.self_buffer;
                let r_b = gate + rb_bound0 + ra_s;
                if pa.distance_squared(cb_bound0) > r_b * r_b {
                    continue;
                }
                for (sb, &pb) in b_spheres.iter().zip(b_centers) {
                    let rb_s = sb.radius + sb.self_buffer;
                    let thresh = gate + ra_s + rb_s;
                    let d2 = pa.distance_squared(pb);
                    if d2 >= thresh * thresh {
                        continue;
                    }
                    let d = d2.sqrt() - ra_s - rb_s;
                    if d < 0.0 {
                        return d;
                    }
                    distance = distance.min(d);
                }
            }
            return distance;
        }
        let swapped = ba[3] < bb[3];
        let (la, lb, ca_base, nca, cb_base, ncb, cb_bound, la_r, lb_r) = if swapped {
            (
                b, a, cb_base0, ncb0, ca_base0, nca0, ca_bound0, rb_bound0, ra_bound0,
            )
        } else {
            (
                a, b, ca_base0, nca0, cb_base0, ncb0, cb_bound0, ra_bound0, rb_bound0,
            )
        };
        let [first_a, count_a] = self.robot.sphere_ranges[la].map(|v| v as usize);
        let [first_b, count_b] = self.robot.sphere_ranges[lb].map(|v| v as usize);
        for ca_i in 0..nca {
            let (ca_c, ca_r) = if nca > 1 {
                let cl_a = self.robot.link_clusters[ca_base + ca_i];
                let cc = self.clusters[ca_base + ca_i];
                let cr = cpu::outward_radius(cc, cl_a[3]);
                let r = gate + cr + lb_r;
                if cc.distance_squared(cb_bound) > r * r {
                    continue;
                }
                (cc, cr)
            } else {
                (self.bounds[la], la_r)
            };
            let a_start = first_a + ca_i * CLUSTER_SIZE;
            let a_end = if nca > 1 {
                (a_start + CLUSTER_SIZE).min(first_a + count_a)
            } else {
                first_a + count_a
            };
            for cb_i in 0..ncb {
                let (cb_c, cb_r) = if ncb > 1 {
                    let cl_b = self.robot.link_clusters[cb_base + cb_i];
                    let cc = self.clusters[cb_base + cb_i];
                    let cr = cpu::outward_radius(cc, cl_b[3]);
                    let r = gate + ca_r + cr;
                    if ca_c.distance_squared(cc) > r * r {
                        continue;
                    }
                    (cc, cr)
                } else {
                    (cb_bound, lb_r)
                };
                let b_start = first_b + cb_i * CLUSTER_SIZE;
                let b_end = if ncb > 1 {
                    (b_start + CLUSTER_SIZE).min(first_b + count_b)
                } else {
                    first_b + count_b
                };
                for sa_idx in a_start..a_end {
                    let sa = &self.robot.spheres[sa_idx];
                    let pa = self.centers[sa_idx];
                    let ra_s = sa.radius + sa.self_buffer;
                    let r_cb = gate + ra_s + cb_r;
                    if pa.distance_squared(cb_c) > r_cb * r_cb {
                        continue;
                    }
                    for sb_idx in b_start..b_end {
                        let sb = &self.robot.spheres[sb_idx];
                        let pb = self.centers[sb_idx];
                        let rb_s = sb.radius + sb.self_buffer;
                        let thresh = gate + ra_s + rb_s;
                        let d2 = pa.distance_squared(pb);
                        if d2 >= thresh * thresh {
                            continue;
                        }
                        let d = d2.sqrt() - ra_s - rb_s;
                        if d < 0.0 {
                            return d;
                        }
                        distance = distance.min(d);
                    }
                }
            }
        }
        distance
    }

    pub(super) fn last_witness(&self) -> Option<WitnessPair> {
        self.last_hit
    }

    /// Evaluates only `witness` at `time` on `curve` without allocations, returning `true` iff
    /// the pair penetrates (`distance < 0.0`).
    pub(super) fn witness_collides(
        &mut self,
        curve: &Trajectory,
        time: f32,
        witness: WitnessPair,
    ) -> bool {
        if !self.stationary_ready {
            return false;
        }
        curve.position_into(time, &mut self.pos);
        self.robot
            .fk_subset(&self.pos, &self.moving_links, &mut self.fk);
        self.next_stamp();
        match witness {
            WitnessPair::World { link, obs_slot } => {
                if self.link_moving[link] {
                    let b = self.robot.link_bounds[link];
                    self.bounds[link] =
                        self.fk.rot[link] * Vec3::new(b[0], b[1], b[2]) + self.fk.pos[link];
                }
                let obs = self.world_obs[obs_slot];
                self.world_pair_distance(link, obs, 0.0) < 0.0
            }
            WitnessPair::SelfPair { a, b } => {
                for l in [a, b] {
                    if self.link_moving[l] {
                        let lb = self.robot.link_bounds[l];
                        self.bounds[l] =
                            self.fk.rot[l] * Vec3::new(lb[0], lb[1], lb[2]) + self.fk.pos[l];
                    }
                }
                self.self_pair_distance(a, b, 0.0) < 0.0
            }
        }
    }

    fn collision_at(&self, time: f32) -> Failure {
        let contacts = cpu::contacts(self.robot, self.scene, &self.fk, 0.);
        Failure::Collision { time, contacts }
    }

    /// Checks a single instant (already posed in `self.fk` and `self.bounds`) for collisions.
    /// When `moving_only` is true, stationary-world and stationary-stationary pairs are skipped
    /// because they were already verified at `t = 0`.
    fn check_instant(&mut self, time: f32, moving_only: bool) -> Result<(), Failure> {
        if self.region.is_some_and(|r| !r.contains(&self.fk)) {
            return Err(Failure::Uncertified);
        }
        self.check_instant_collisions(time, moving_only)
    }

    fn check_instant_collisions(&mut self, time: f32, moving_only: bool) -> Result<(), Failure> {
        let guarded = self.scene.touch.has_guards();
        for bi in 0..self.model.branches.len() {
            if moving_only && !self.branch_moving[bi] {
                continue;
            }
            self.update_branch_aabb(bi, /* swept */ false);
        }
        let n_branches = self.model.branches.len();
        let n_obs = self.world_obs.len();
        for bi in 0..n_branches {
            if moving_only && !self.branch_moving[bi] {
                continue;
            }
            let baabb = self.branch_aabb[bi];
            let world_links_len = self.model.branches[bi].world_links.len();
            if world_links_len == 0 {
                continue;
            }
            for oi in 0..n_obs {
                let obs = self.world_obs[oi];
                if !obs.is_grid && !guarded && aabb_disjoint(baabb, self.scene.aabbs[obs.local_idx])
                {
                    continue;
                }
                for wl_i in 0..world_links_len {
                    let link = self.model.branches[bi].world_links[wl_i];
                    if moving_only && !self.link_moving[link] {
                        continue;
                    }
                    if self.world_pair_distance(link, obs, 0.0) < 0.0 {
                        self.last_hit = Some(WitnessPair::World { link, obs_slot: oi });
                        return Err(self.collision_at(time));
                    }
                }
            }
        }
        let n_bp = self.model.branch_pairs.len();
        for bpi in 0..n_bp {
            let (ba, bb, pairs_len) = {
                let bp = &self.model.branch_pairs[bpi];
                (bp.ba, bp.bb, bp.pairs.len())
            };
            if moving_only && !self.branch_moving[ba] && !self.branch_moving[bb] {
                continue;
            }
            if ba != bb && aabb_disjoint(self.branch_aabb[ba], self.branch_aabb[bb]) {
                continue;
            }
            for pi in 0..pairs_len {
                let index = self.model.branch_pairs[bpi].pairs[pi] as usize;
                let lp = &self.robot.self_link_pairs[index];
                let (a, b) = (lp.a as usize, lp.b as usize);
                if moving_only && !self.link_moving[a] && !self.link_moving[b] {
                    continue;
                }
                if self.self_pair_distance(a, b, 0.0) < 0.0 {
                    self.last_hit = Some(WitnessPair::SelfPair { a, b });
                    return Err(self.collision_at(time));
                }
            }
        }
        Ok(())
    }

    fn probe_instant(&mut self, curve: &Trajectory, at: f32) -> Result<(), Failure> {
        curve.position_into(at, &mut self.pos);
        self.robot
            .fk_subset(&self.pos, &self.moving_links, &mut self.fk);
        self.update_moving_bounds();
        self.next_stamp();
        self.check_instant_collisions(at, /* moving_only */ true)
    }

    #[inline]
    fn world_floor(&self, obs: WorldObs) -> f32 {
        let (slope, rounding) = if obs.is_grid {
            self.grid_slopes[obs.local_idx]
        } else {
            (1., 0.)
        };
        ((self.pad * slope + rounding) as f32).next_up()
    }

    #[inline]
    fn self_floor(&self) -> f32 {
        (self.pad as f32).next_up()
    }

    fn world_limit(&self, link: usize, obs: WorldObs) -> f32 {
        let m = self.motion(link);
        if m == 0. {
            return 0.;
        }
        let (slope, rounding) = if obs.is_grid {
            self.grid_slopes[obs.local_idx]
        } else {
            (1., 0.)
        };
        let bound = (m + self.pad) * slope + rounding;
        (bound as f32).next_up()
    }

    fn self_limit(&self, index: usize, a: usize, b: usize) -> f32 {
        if self.motion(a) + self.motion(b) == 0. {
            return 0.;
        }
        let [i, j] = self.model.relative[index];
        let pa = self.prefix[self.model.prefix_offsets[a] + i];
        let pb = self.prefix[self.model.prefix_offsets[b] + j];
        ((pa + pb + self.pad) as f32).next_up()
    }

    fn compute_prefix(&mut self) -> f64 {
        // Compute per-link displacement prefix sums using the exact midpoint-axis lever arm
        // theorem (rigid-isometry telescoping), clamped to static reach where finite.
        let mut largest = 0.0_f64;
        let axis_pad = 2.0 * self.pad;
        for &link in &self.moving_sphere_links {
            let (c_start, c_end) = self.model.chain_ranges[link];
            let p_off = self.model.prefix_offsets[link];
            let bc_d = self.bounds[link].as_dvec3();
            let c_rad = self.model.center_radius[link];
            let mut sum = 0.0_f64;
            for (k, lever) in self.model.levers[c_start..c_end].iter().enumerate() {
                let q = self.travel[lever.joint];
                if q > 0. {
                    let dq = if lever.is_identity {
                        q
                    } else {
                        let (slope, rounding) = self.curve_slopes[lever.link];
                        q * slope + rounding
                    };
                    sum += if lever.is_revolute {
                        let o = self.fk.pos[lever.link].as_dvec3();
                        let a = self.fk.axis[lever.link].as_dvec3();
                        let r_mid = (bc_d - o).cross(a).length() + c_rad + axis_pad;
                        let r = r_mid.min(lever.static_reach);
                        pairs::revolute_displacement(r, dq)
                    } else {
                        dq
                    };
                }
                self.prefix[p_off + k + 1] = sum;
            }
            largest = largest.max(sum);
        }
        largest
    }

    fn precision_at(
        &self,
        time: f32,
        lo: f32,
        below_floor: bool,
        distance: f32,
        kind: UnresolvedKind,
    ) -> Failure {
        let part = |link: usize| crate::held::part(&self.robot.links[link].name);
        let pair = match kind {
            UnresolvedKind::World { link, obs_id } => Contact::World {
                part: part(link),
                against: WorldPart::Obstacle(ObstacleId(obs_id)),
                distance,
            },
            UnresolvedKind::SelfPair { a, b } => Contact::SelfCollision {
                parts: [part(a), part(b)],
                distance,
            },
        };
        Failure::Precision {
            time,
            lo,
            below_floor,
            pair,
        }
    }

    fn precision_or_uncertified(
        &self,
        time: f32,
        lo: f32,
        nearest: Option<(f32, UnresolvedKind)>,
    ) -> Failure {
        match nearest {
            None => Failure::Uncertified,
            Some((distance, kind)) => {
                self.precision_at(time, lo, /* below_floor */ false, distance, kind)
            }
        }
    }

    /// Breadth-first (level-order) interval certification across `[0, end]`.
    /// Evaluating coarse levels first catches real collisions anywhere on the timeline before
    /// subdividing near-grazes, and exits immediately whenever a moving pair's midpoint distance
    /// is already below the irreducible floating-point floor (`pad`).
    fn check_intervals(&mut self, curve: &Trajectory, end: f32) -> Result<(), Failure> {
        let self_floor = self.self_floor();
        let mid = 0.0_f32.midpoint(end);
        curve.travel_from_mid(0., mid, end, &mut self.travel, &mut self.travel_scratch);
        curve.position_into(mid, &mut self.pos);
        self.robot
            .fk_subset(&self.pos, &self.moving_links, &mut self.fk);
        if self.region.is_some_and(|region| !region.contains(&self.fk)) {
            return Err(Failure::Uncertified);
        }
        self.update_moving_bounds();
        self.next_stamp();
        let largest = self.compute_prefix();
        let check_pins =
            self.region.is_some() && (end > 0.005 || self.travel.iter().any(|&v| v > 0.02));

        self.cur_level.clear();
        self.cur_self.clear();
        self.cur_world.clear();
        let mut nearest: Option<(f32, UnresolvedKind)> = None;
        let mut floor_hit: Option<(f32, UnresolvedKind)> = None;

        // Root interval: use swept per-branch AABBs to certify whole separated arms in one
        // test, and drop stationary-world / stationary-stationary pairs (certified at t = 0).
        let n_branches = self.model.branches.len();
        for bi in 0..n_branches {
            if self.branch_moving[bi] {
                self.update_branch_aabb(bi, /* swept */ true);
            }
        }
        let guarded = self.scene.touch.has_guards();
        let n_obs = self.world_obs.len();
        for bi in 0..n_branches {
            if !self.branch_moving[bi] {
                continue;
            }
            let world_links_len = self.model.branches[bi].world_links.len();
            if world_links_len == 0 {
                continue;
            }
            let baabb = self.branch_aabb[bi];
            for oi in 0..n_obs {
                let obs = self.world_obs[oi];
                if !obs.is_grid && !guarded && aabb_disjoint(baabb, self.scene.aabbs[obs.local_idx])
                {
                    continue;
                }
                let w_floor = self.world_floor(obs);
                for wl_i in 0..world_links_len {
                    let link = self.model.branches[bi].world_links[wl_i];
                    if !self.link_moving[link] {
                        continue;
                    }
                    let within = self.world_limit(link, obs);
                    let dist = self.world_pair_distance(link, obs, within);
                    if dist < 0.0 {
                        self.last_hit = Some(WitnessPair::World { link, obs_slot: oi });
                        return Err(self.collision_at(mid));
                    }
                    if dist < within {
                        self.cur_world.push((link as u32, oi as u32));
                        let kind = UnresolvedKind::World {
                            link,
                            obs_id: obs.obs_id,
                        };
                        if nearest.is_none_or(|(best, _)| dist < best) {
                            nearest = Some((dist, kind));
                        }
                        if within > 0.0
                            && dist < w_floor
                            && floor_hit.is_none_or(|(best, _)| dist < best)
                        {
                            floor_hit = Some((dist, kind));
                        }
                    }
                }
            }
        }
        let n_bp = self.model.branch_pairs.len();
        for bpi in 0..n_bp {
            let (ba, bb, pairs_len) = {
                let bp = &self.model.branch_pairs[bpi];
                (bp.ba, bp.bb, bp.pairs.len())
            };
            if !self.branch_moving[ba] && !self.branch_moving[bb] {
                continue;
            }
            if ba != bb && aabb_disjoint(self.branch_aabb[ba], self.branch_aabb[bb]) {
                continue;
            }
            for pi in 0..pairs_len {
                let pair_u32 = self.model.branch_pairs[bpi].pairs[pi];
                let pair_idx = pair_u32 as usize;
                let lp = &self.robot.self_link_pairs[pair_idx];
                let (a, b) = (lp.a as usize, lp.b as usize);
                if !self.link_moving[a] && !self.link_moving[b] {
                    continue;
                }
                let within = self.self_limit(pair_idx, a, b);
                let dist = self.self_pair_distance(a, b, within);
                if dist < 0.0 {
                    self.last_hit = Some(WitnessPair::SelfPair { a, b });
                    return Err(self.collision_at(mid));
                }
                if dist < within {
                    self.cur_self.push(pair_u32);
                    let kind = UnresolvedKind::SelfPair { a, b };
                    if nearest.is_none_or(|(best, _)| dist < best) {
                        nearest = Some((dist, kind));
                    }
                    if within > 0.0
                        && dist < self_floor
                        && floor_hit.is_none_or(|(best, _)| dist < best)
                    {
                        floor_hit = Some((dist, kind));
                    }
                }
            }
        }

        if nearest.is_none() && !check_pins {
            return Ok(());
        }
        if let Some((dist, kind)) = floor_hit {
            return Err(self.precision_at(mid, 0., /* below_floor */ true, dist, kind));
        }
        if (largest <= self.pad && !check_pins) || mid == 0. || mid == end {
            return Err(self.precision_or_uncertified(mid, 0., nearest));
        }

        let self_end = self.cur_self.len();
        let world_end = self.cur_world.len();
        self.cur_level.push(IntervalNode {
            lo: 0.,
            hi: mid,
            self_start: 0,
            self_end,
            world_start: 0,
            world_end,
        });
        self.cur_level.push(IntervalNode {
            lo: mid,
            hi: end,
            self_start: 0,
            self_end,
            world_start: 0,
            world_end,
        });

        for depth in 1..=32u32 {
            self.next_level.clear();
            self.next_self.clear();
            self.next_world.clear();
            let mut precision: Option<Failure> = None;
            for ni in 0..self.cur_level.len() {
                let node = self.cur_level[ni];
                let mid = node.lo.midpoint(node.hi);
                curve.travel_from_mid(
                    node.lo,
                    mid,
                    node.hi,
                    &mut self.travel,
                    &mut self.travel_scratch,
                );
                curve.position_into(mid, &mut self.pos);
                self.robot
                    .fk_subset(&self.pos, &self.moving_links, &mut self.fk);
                if self.region.is_some_and(|region| !region.contains(&self.fk)) {
                    return Err(Failure::Uncertified);
                }
                self.update_moving_bounds();
                self.next_stamp();
                let largest = if precision.is_none() {
                    self.compute_prefix()
                } else {
                    0.0
                };
                let check_pins = precision.is_none()
                    && self.region.is_some()
                    && (node.hi - node.lo > 0.005 || self.travel.iter().any(|&v| v > 0.02));
                let child_world_start = self.next_world.len();
                let child_self_start = self.next_self.len();
                let mut nearest: Option<(f32, UnresolvedKind)> = None;
                let mut floor_hit: Option<(f32, UnresolvedKind)> = None;

                for idx in node.world_start..node.world_end {
                    let (link_u32, obs_u32) = self.cur_world[idx];
                    let link = link_u32 as usize;
                    let obs = self.world_obs[obs_u32 as usize];
                    let within = if precision.is_none() {
                        self.world_limit(link, obs)
                    } else {
                        0.0
                    };
                    let dist = self.world_pair_distance(link, obs, within);
                    if dist < 0.0 {
                        self.last_hit = Some(WitnessPair::World {
                            link,
                            obs_slot: obs_u32 as usize,
                        });
                        return Err(self.collision_at(mid));
                    }
                    if precision.is_none() && dist < within {
                        self.next_world.push((link_u32, obs_u32));
                        let kind = UnresolvedKind::World {
                            link,
                            obs_id: obs.obs_id,
                        };
                        if nearest.is_none_or(|(best, _)| dist < best) {
                            nearest = Some((dist, kind));
                        }
                        if within > 0.0
                            && dist < self.world_floor(obs)
                            && floor_hit.is_none_or(|(best, _)| dist < best)
                        {
                            floor_hit = Some((dist, kind));
                        }
                    }
                }
                for idx in node.self_start..node.self_end {
                    let pair_u32 = self.cur_self[idx];
                    let pair_idx = pair_u32 as usize;
                    let lp = &self.robot.self_link_pairs[pair_idx];
                    let (a, b) = (lp.a as usize, lp.b as usize);
                    let within = if precision.is_none() {
                        self.self_limit(pair_idx, a, b)
                    } else {
                        0.0
                    };
                    let dist = self.self_pair_distance(a, b, within);
                    if dist < 0.0 {
                        self.last_hit = Some(WitnessPair::SelfPair { a, b });
                        return Err(self.collision_at(mid));
                    }
                    if precision.is_none() && dist < within {
                        self.next_self.push(pair_u32);
                        let kind = UnresolvedKind::SelfPair { a, b };
                        if nearest.is_none_or(|(best, _)| dist < best) {
                            nearest = Some((dist, kind));
                        }
                        if within > 0.0
                            && dist < self_floor
                            && floor_hit.is_none_or(|(best, _)| dist < best)
                        {
                            floor_hit = Some((dist, kind));
                        }
                    }
                }

                if precision.is_none() {
                    if let Some((dist, kind)) = floor_hit {
                        precision =
                            Some(self.precision_at(
                                mid, node.lo, /* below_floor */ true, dist, kind,
                            ));
                    } else if nearest.is_some() || check_pins {
                        if (largest <= self.pad && !check_pins)
                            || mid == node.lo
                            || mid == node.hi
                            || depth == 32
                        {
                            precision = Some(self.precision_or_uncertified(mid, node.lo, nearest));
                        } else {
                            let child_self_end = self.next_self.len();
                            let child_world_end = self.next_world.len();
                            self.next_level.push(IntervalNode {
                                lo: node.lo,
                                hi: mid,
                                self_start: child_self_start,
                                self_end: child_self_end,
                                world_start: child_world_start,
                                world_end: child_world_end,
                            });
                            self.next_level.push(IntervalNode {
                                lo: mid,
                                hi: node.hi,
                                self_start: child_self_start,
                                self_end: child_self_end,
                                world_start: child_world_start,
                                world_end: child_world_end,
                            });
                        }
                    }
                }
            }
            if let Some(err) = precision {
                return Err(err);
            }
            if self.next_level.is_empty() {
                return Ok(());
            }
            std::mem::swap(&mut self.cur_level, &mut self.next_level);
            std::mem::swap(&mut self.cur_self, &mut self.next_self);
            std::mem::swap(&mut self.cur_world, &mut self.next_world);
        }
        Ok(())
    }
}

pub(super) fn certify_region(
    d: &Device,
    w: &Worlds,
    id: WorldId,
    curve: &Trajectory,
    region: Option<&crate::constraint::Region>,
) -> Result<(), Failure> {
    Sweep::for_curve(d, w, id, curve, region)?.check(curve)
}

impl<'a> Sweep<'a> {
    pub(super) fn for_curve(
        d: &'a Device,
        w: &'a Worlds,
        id: WorldId,
        curve: &Trajectory,
        region: Option<&'a crate::constraint::Region>,
    ) -> Result<Self, Failure> {
        let mut ranges = vec![(f64::INFINITY, f64::NEG_INFINITY); curve.dof];
        curve.joint_ranges(&mut ranges);
        Self::new(d, w, id, &ranges, region).ok_or(Failure::Uncertified)
    }

    pub(super) fn check(&mut self, curve: &Trajectory) -> Result<(), Failure> {
        self.last_hit = None;
        // Endpoint t = 0: also initializes stationary links' FK, bounds, and AABBs once.
        curve.position_into(0., &mut self.pos);
        if !self.stationary_ready || self.pos != self.last_t0_pos {
            self.robot.fk_into(&self.pos, &mut self.fk);
            self.update_all_bounds();
            self.centers_stamp.fill(0);
            self.stamp = 1;
            self.check_instant(0., /* moving_only */ false)?;
            self.last_t0_pos.clone_from(&self.pos);
            self.stationary_ready = true;
            self.end_checked = false;
        }
        // Endpoint t = duration: stationary links match t = 0, so only moving links are updated.
        let end = curve.duration();
        curve.position_into(end, &mut self.pos);
        if !self.end_checked || self.pos != self.last_end_pos {
            self.robot
                .fk_subset(&self.pos, &self.moving_links, &mut self.fk);
            self.update_moving_bounds();
            self.next_stamp();
            self.check_instant(end, /* moving_only */ true)?;
            self.last_end_pos.clone_from(&self.pos);
            self.end_checked = true;
        }
        let result = self.check_intervals(curve, end);
        if let Err(Failure::Precision { time, .. }) = &result {
            // A near-tangent interval can reach floating-point resolution. Once that happens no
            // other interval can certify the path. Look for a named contact on the remaining
            // clock, but never accept a path on these probes.
            let time = *time;
            let mut delta = time.next_up() - time;
            while delta.is_finite() && delta <= end {
                for at in [time - delta, time + delta] {
                    if !(0. ..=end).contains(&at) {
                        continue;
                    }
                    if let Err(err @ Failure::Collision { .. }) = self.probe_instant(curve, at) {
                        return Err(err);
                    }
                }
                delta *= 2.;
            }
            for span in curve.clock_knots().windows(2) {
                for k in 0..4 {
                    let at = span[0] + (span[1] - span[0]) * (k as f32 * 0.25);
                    if let Err(err @ Failure::Collision { .. }) = self.probe_instant(curve, at) {
                        return Err(err);
                    }
                }
            }
        }
        result
    }
}
