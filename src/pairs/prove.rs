//! Branch-and-bound separation proofs and chain-local contact search over joint limits.

use std::f64::consts::{FRAC_PI_2, PI};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use glam::{DQuat, DVec3, Mat3, Vec3};
use rayon::prelude::*;

use super::bvh::{
    Body, SurfaceDistance, ball_hull_distance, build_bodies, bvh_distance, hull_distance,
    inside_pair,
};
use crate::description::TriMesh;
use crate::rng::Rng;
use crate::robot::{JointKind, Robot};

/// The values link `link`'s joint takes while each actuated joint `dof` is within `range(dof)`,
/// and whether cutting that range narrows them.
pub(crate) fn joint_values(
    robot: &Robot,
    link: usize,
    range: impl Fn(usize) -> (f64, f64),
) -> Option<((f64, f64), bool)> {
    let Some((dof, curve)) = robot.links[link].joint.actuation() else {
        return Some(((0.0, 0.0), false));
    };
    let (lo, hi) = range(dof);
    // FK evaluates Horner's rule in f32. Monotonicity of rounded sums and products lets each
    // interval enclose those same operations, including a follower's offset and sign.
    let (x, y) = (lo as f32, hi as f32);
    if curve.is_linear() {
        let (a, b) = (curve.value(x), curve.value(y));
        return (a.is_finite() && b.is_finite())
            .then_some(((f64::from(a.min(b)), f64::from(a.max(b))), a != b));
    }
    let [offset, slope, quadratic, cubic, quartic] = curve.0;
    let (mut low, mut high) = (quartic, quartic);
    for c in [cubic, quadratic, slope, offset] {
        let products = [low * x, low * y, high * x, high * y];
        if products.iter().any(|v| !v.is_finite()) {
            return None;
        }
        low = c + products.into_iter().fold(f32::INFINITY, f32::min);
        high = c + products.into_iter().fold(f32::NEG_INFINITY, f32::max);
    }
    (low.is_finite() && high.is_finite()).then_some(((f64::from(low), f64::from(high)), low < high))
}

/// Keep finite driver limits verbatim. An unbounded driver has a joint period only if *all* of
/// its motions below the common ancestor repeat together. Even adding an offset in f32 can lose
/// phase over multiple turns, so only the identity and its exact negation use this reduction.
fn driver_range(
    robot: &Robot,
    dof: usize,
    chain_a: &[usize],
    chain_b: &[usize],
) -> Option<(f64, f64)> {
    let [lo, hi] = robot.bounds(dof);
    if lo.is_finite() && hi.is_finite() {
        return Some((f64::from(lo), f64::from(hi)));
    }
    let periodic = chain_a.iter().chain(chain_b).all(|&k| {
        let joint = robot.links[k].joint;
        joint.actuation().is_none_or(|(d, curve)| {
            d != dof
                || matches!(joint, JointKind::Revolute { .. })
                    && curve.is_linear()
                    && curve.0[0] == 0.0
                    && curve.0[1].abs() == 1.0
        })
    });
    periodic.then_some((-PI, PI))
}

/// The pair-local kinematic chains below the nearest common ancestor of links `a` and `b`.
pub(super) struct PairChains<'a> {
    pub(super) robot: &'a Robot,
    body_a: &'a Body<'a>,
    body_b: &'a Body<'a>,
    chain_a: Vec<usize>,
    chain_b: Vec<usize>,
    pub(super) dofs: Vec<usize>,
    pub(super) root: Vec<(f64, f64)>,
}

/// Prefix swept ball in `common`'s frame with upper-chain chord motion and a slice into `terms`.
#[derive(Clone, Copy)]
struct Prefix {
    center: DVec3,
    radius: f64,
    motion: f64,
    terms_start: usize,
    terms_end: usize,
}

/// Placed frames and joint origins/axes along one side of a pair's chains.
type ChainKin<'a> = (&'a [(Mat3, Vec3)], &'a [(Vec3, Vec3)]);

/// Reusable scratch slices filled by `PairChains::prefixes`.
struct PrefixOut<'a> {
    loc: &'a mut Vec<(DVec3, f64)>,
    out: &'a mut Vec<Prefix>,
    terms: &'a mut Vec<(usize, f64)>,
}

/// Reusable scratch buffers for `PairChains::prove` so each cell does zero heap allocations.
struct ProofScratch {
    fa: Vec<(Mat3, Vec3)>,
    ja: Vec<(Vec3, Vec3)>,
    fb: Vec<(Mat3, Vec3)>,
    jb: Vec<(Vec3, Vec3)>,
    loc: Vec<(DVec3, f64)>,
    pa: Vec<Prefix>,
    pb: Vec<Prefix>,
    terms_a: Vec<(usize, f64)>,
    terms_b: Vec<(usize, f64)>,
    parts: Vec<f64>,
}

impl ProofScratch {
    fn new(na: usize, nb: usize, ndofs: usize) -> Self {
        Self {
            fa: vec![(Mat3::IDENTITY, Vec3::ZERO); na + 1],
            ja: vec![(Vec3::ZERO, Vec3::ZERO); na],
            fb: vec![(Mat3::IDENTITY, Vec3::ZERO); nb + 1],
            jb: vec![(Vec3::ZERO, Vec3::ZERO); nb],
            loc: Vec::with_capacity(na.max(nb) + 1),
            pa: Vec::with_capacity(na + 1),
            pb: Vec::with_capacity(nb + 1),
            terms_a: Vec::with_capacity((na + 1) * (na + 1)),
            terms_b: Vec::with_capacity((nb + 1) * (nb + 1)),
            parts: vec![0.0; ndofs],
        }
    }
}

impl<'a> PairChains<'a> {
    pub(super) fn new(
        robot: &'a Robot,
        bodies: &'a [Option<Body<'a>>],
        a: usize,
        b: usize,
    ) -> Option<Self> {
        let (body_a, body_b) = (bodies[a].as_ref()?, bodies[b].as_ref()?);
        let above = |link: usize| std::iter::successors(Some(link), |&l| robot.links[l].parent);
        let common = above(b).find(|&l| above(a).any(|m| m == l))?;
        let below =
            |link: usize| -> Vec<usize> { above(link).take_while(|&l| l != common).collect() };
        let (chain_a, chain_b) = (below(a), below(b));
        let mut dofs: Vec<usize> = chain_a
            .iter()
            .chain(&chain_b)
            .filter_map(|&l| robot.links[l].joint.actuation().map(|(d, _)| d))
            .collect();
        dofs.sort_unstable();
        dofs.dedup();
        let root = dofs
            .iter()
            .map(|&d| driver_range(robot, d, &chain_a, &chain_b))
            .collect::<Option<_>>()?;
        Some(Self {
            robot,
            body_a,
            body_b,
            chain_a,
            chain_b,
            dofs,
            root,
        })
    }

    fn dof_index(&self, dof: usize) -> usize {
        self.dofs
            .binary_search(&dof)
            .expect("joint belongs to pair chains")
    }

    /// Forward kinematics of `chain` (bottom-up from leaf to common) in `common`'s frame:
    /// writes `frames[s]` (frame above `chain[s-1]`, `frames[0]` is leaf) and `joints[idx]`.
    fn fk_chain(
        &self,
        chain: &[usize],
        q: &[f32],
        frames: &mut [(Mat3, Vec3)],
        joints: &mut [(Vec3, Vec3)],
    ) {
        let m = chain.len();
        frames[m] = (Mat3::IDENTITY, Vec3::ZERO);
        let (mut rot, mut pos) = (Mat3::IDENTITY, Vec3::ZERO);
        for (ir, &k) in chain.iter().rev().enumerate() {
            let idx = m - 1 - ir;
            let l = &self.robot.links[k];
            let jr = rot * l.origin.rot;
            let jp = rot * l.origin.trans + pos;
            let (nr, np, ax) = match l.joint {
                JointKind::Fixed => (jr, jp, Vec3::ZERO),
                JointKind::Revolute { dof, axis, curve } => (
                    jr * Mat3::from_axis_angle(axis, curve.value(q[dof])),
                    jp,
                    jr * axis,
                ),
                JointKind::Prismatic { dof, axis, curve } => {
                    let ax = jr * axis;
                    (jr, jp + ax * curve.value(q[dof]), ax)
                }
            };
            (rot, pos) = (nr, np);
            frames[idx] = (rot, pos);
            joints[idx] = (np, ax);
        }
    }

    /// Leaf pose `(rot, pos)` in `common`'s frame (allocation-free hot path for sampling/descent).
    fn leaf_pose(&self, chain: &[usize], q: &[f32]) -> (Mat3, Vec3) {
        let (mut rot, mut pos) = (Mat3::IDENTITY, Vec3::ZERO);
        for &k in chain.iter().rev() {
            let l = &self.robot.links[k];
            let jr = rot * l.origin.rot;
            let jp = rot * l.origin.trans + pos;
            (rot, pos) = match l.joint {
                JointKind::Fixed => (jr, jp),
                JointKind::Revolute { dof, axis, curve } => {
                    (jr * Mat3::from_axis_angle(axis, curve.value(q[dof])), jp)
                }
                JointKind::Prismatic { dof, axis, curve } => {
                    (jr, jp + (jr * axis) * curve.value(q[dof]))
                }
            };
        }
        (rot, pos)
    }

    /// Bottom-up swept balls at every prefix `0..=chain.len()` in each prefix's local frame.
    fn local_swept_balls(
        &self,
        body: &Body,
        chain: &[usize],
        ranges: &[(f64, f64)],
        out: &mut Vec<(DVec3, f64)>,
    ) -> Option<()> {
        let of = |dof: usize| ranges[self.dof_index(dof)];
        out.clear();
        let (mut c, mut r) = (body.ball.0.as_dvec3(), body.ball.1);
        out.push((c, r));
        for (si, &k) in chain.iter().enumerate() {
            let l = &self.robot.links[k];
            match l.joint {
                JointKind::Fixed => {}
                JointKind::Revolute { axis, .. } => {
                    let ((lo, hi), _) = joint_values(self.robot, k, of)?;
                    let axial = (si == 0).then_some(body.axial_ball).flatten();
                    (c, r) = sweep_revolute((c, r), axis.as_dvec3().normalize(), (lo, hi), axial);
                }
                JointKind::Prismatic { axis, .. } => {
                    let ((lo, hi), _) = joint_values(self.robot, k, of)?;
                    let u = axis.as_dvec3();
                    c += u * (0.5 * (lo + hi));
                    r += 0.5 * (hi - lo).max(0.0) * u.length();
                }
            }
            c = l.origin.rot.as_dmat3() * c + l.origin.trans.as_dvec3();
            out.push((c, r));
        }
        Some(())
    }

    /// Stage 0: O(chain_len) exact swept-ball separation test over the full joint ranges.
    pub(super) fn root_swept_apart(&self) -> bool {
        let mut ba = Vec::with_capacity(self.chain_a.len() + 1);
        let mut bb = Vec::with_capacity(self.chain_b.len() + 1);
        if self
            .local_swept_balls(self.body_a, &self.chain_a, &self.root, &mut ba)
            .is_none()
            || self
                .local_swept_balls(self.body_b, &self.chain_b, &self.root, &mut bb)
                .is_none()
        {
            return false;
        }
        let &(ca, ra) = ba.last().expect("at least leaf ball");
        let &(cb, rb) = bb.last().expect("at least leaf ball");
        let eps = 32.0 * f64::from(f32::EPSILON) * (ca.length() + cb.length() + ra + rb + 1.0);
        ca.distance(cb) - ra - rb > eps
    }

    /// All prefix swept balls in `common`'s frame with upper-chain chord motion bounds.
    fn prefixes(
        &self,
        (body, chain): (&Body, &[usize]),
        (frames, joints): ChainKin<'_>,
        (q, ranges): (&[f32], &[(f64, f64)]),
        buf: PrefixOut<'_>,
    ) -> Option<()> {
        self.local_swept_balls(body, chain, ranges, buf.loc)?;
        let of = |dof: usize| ranges[self.dof_index(dof)];
        let m = chain.len();
        buf.out.clear();
        buf.terms.clear();
        for (s, &(cl, rl)) in buf.loc.iter().enumerate() {
            let (rf, pf) = frames[s];
            let cw = rf.as_dmat3() * cl + pf.as_dvec3();
            let terms_start = buf.terms.len();
            let mut tot = 0.0;
            for idx in s..m {
                let k = chain[idx];
                let l = &self.robot.links[k];
                let Some((dof, curve)) = l.joint.actuation() else {
                    continue;
                };
                let ((lo, hi), narrows) = joint_values(self.robot, k, of)?;
                let at = f64::from(curve.value(q[dof]));
                let travel = (hi - at).max(at - lo).max(0.0);
                let term = match l.joint {
                    JointKind::Prismatic { .. } => travel,
                    JointKind::Fixed | JointKind::Revolute { .. } => {
                        let reach = revolute_reach(
                            idx == 0 && s == 0,
                            body.max_rho_0,
                            cw,
                            rl + tot,
                            joints[idx],
                        );
                        revolute_displacement(reach, travel)
                    }
                };
                tot += term;
                if narrows {
                    buf.terms.push((self.dof_index(dof), term));
                }
            }
            buf.out.push(Prefix {
                center: cw,
                radius: rl,
                motion: tot,
                terms_start,
                terms_end: buf.terms.len(),
            });
        }
        Some(())
    }

    /// Whether links `a` and `b` touch or one lies inside the other at `q` (ball -> hull -> BVH).
    pub(super) fn touches_at(&self, q: &[f32]) -> (f64, bool) {
        let pa = self.leaf_pose(&self.chain_a, q);
        let pb = self.leaf_pose(&self.chain_b, q);
        let ca = pa.0 * self.body_a.ball.0 + pa.1;
        let cb = pb.0 * self.body_b.ball.0 + pb.1;
        let bd = f64::from(ca.distance(cb)) - self.body_a.ball.1 - self.body_b.ball.1;
        if bd > 0.0 {
            return (bd, false);
        }
        let dh = hull_distance(self.body_a, self.body_b, pa, pb);
        if dh > 0.0 {
            return (dh, false);
        }
        let dm = bvh_distance(self.body_a.bvh(), self.body_b.bvh(), pa, pb, 1e-9);
        if dm == SurfaceDistance::Observed(0.0)
            || inside_pair(self.body_a, self.body_b, pa, pb) == Some(true)
        {
            return (0.0, true);
        }
        (
            match dm {
                SurfaceDistance::Observed(d) => d,
                SurfaceDistance::BeyondLimit => 1e-9,
                SurfaceDistance::Unresolved => 0.0,
            },
            false,
        )
    }

    /// Objective distance for contact search: fast convex-hull GJK while separated, exact BVH once
    /// convex hulls touch.
    pub(super) fn search_distance(&self, q: &[f32]) -> (f64, bool) {
        let pa = self.leaf_pose(&self.chain_a, q);
        let pb = self.leaf_pose(&self.chain_b, q);
        let dh = hull_distance(self.body_a, self.body_b, pa, pb);
        if dh > 0.0 {
            return (dh, false);
        }
        self.observed_distance(pa, pb).unwrap_or((0.0, false))
    }

    /// An exhaustive mesh distance for qualification. A hull projection only supplies a lower
    /// bound for two nonconvex links and cannot serve as the reported observation.
    pub(super) fn distance_at(&self, q: &[f32]) -> Option<f64> {
        let pa = self.leaf_pose(&self.chain_a, q);
        let pb = self.leaf_pose(&self.chain_b, q);
        let (distance, hit) = self.observed_distance(pa, pb)?;
        (hit || self.body_a.source_is_surface && self.body_b.source_is_surface).then_some(distance)
    }

    fn observed_distance(&self, pa: (Mat3, Vec3), pb: (Mat3, Vec3)) -> Option<(f64, bool)> {
        let SurfaceDistance::Observed(d) =
            bvh_distance(self.body_a.bvh(), self.body_b.bvh(), pa, pb, f64::INFINITY)
        else {
            return None;
        };
        let hit = d == 0.0 || inside_pair(self.body_a, self.body_b, pa, pb)?;
        Some((if hit { 0.0 } else { d }, hit))
    }

    fn clamp(&self, q: &mut [f32]) {
        for (&dof, &(lo, hi)) in self.dofs.iter().zip(&self.root) {
            q[dof] = q[dof].clamp(lo as f32, hi as f32);
        }
    }

    /// Stage 1: fast chain-local contact finder (corners + limit-aware samples + projected descent
    /// onto `[lo, hi]`), finding both interior and joint-limit-only contacts.
    pub(super) fn find_contact(&self, seed: u64) -> Option<Vec<f32>> {
        const TOP: usize = 4;
        let mut best: Vec<(f64, Vec<f32>)> = Vec::with_capacity(TOP);
        let mut q = self.robot.default_q.clone();
        let mut check = |q: &[f32]| -> bool {
            let (d, hit) = self.touches_at(q);
            if hit {
                return true;
            }
            if best.len() < TOP {
                best.push((d, q.to_vec()));
                if best.len() == TOP {
                    best.sort_by(|x, y| x.0.total_cmp(&y.0));
                }
            } else if d < best[TOP - 1].0 {
                best[TOP - 1].0 = d;
                best[TOP - 1].1.copy_from_slice(q);
                best.sort_by(|x, y| x.0.total_cmp(&y.0));
            }
            false
        };
        if self.for_each_start(seed, 256, &mut q, &mut check) {
            return Some(q);
        }
        best.sort_by(|x, y| x.0.total_cmp(&y.0));
        let tries = if best.first().is_some_and(|b| b.0 > 0.15) {
            1
        } else {
            best.len()
        };
        for (_, start) in best.into_iter().take(tries) {
            if let Some(hit) = self.descend_from(start) {
                return Some(hit);
            }
        }
        None
    }

    /// Visits default, midpoint, box corners, limit-biased samples and `random_count` uniform
    /// chain-local samples in place, stopping early if `visit` returns `true`.
    pub(super) fn for_each_start(
        &self,
        seed: u64,
        random_count: usize,
        q: &mut [f32],
        visit: &mut impl FnMut(&[f32]) -> bool,
    ) -> bool {
        let mut rng = Rng::new(seed);
        q.copy_from_slice(&self.robot.default_q);
        self.clamp(q);
        if visit(q) {
            return true;
        }
        for (&dof, &(lo, hi)) in self.dofs.iter().zip(&self.root) {
            q[dof] = (0.5 * (lo + hi)) as f32;
        }
        if visit(q) {
            return true;
        }
        let corners = if self.dofs.len() <= 4 {
            1usize << self.dofs.len()
        } else {
            16
        };
        for k in 0..corners {
            for (i, (&dof, &(lo, hi))) in self.dofs.iter().zip(&self.root).enumerate() {
                let hi_side = if self.dofs.len() <= 4 {
                    (k >> i) & 1 == 1
                } else {
                    rng.uniform() >= 0.5
                };
                q[dof] = if hi_side { hi as f32 } else { lo as f32 };
            }
            if visit(q) {
                return true;
            }
        }
        let limit_biased = random_count / 4;
        for k in 0..random_count {
            let bias = k < limit_biased;
            for (&dof, &(lo, hi)) in self.dofs.iter().zip(&self.root) {
                q[dof] = if bias && rng.uniform() < 0.25 {
                    if rng.uniform() < 0.5 {
                        lo as f32
                    } else {
                        hi as f32
                    }
                } else {
                    rng.range(lo as f32, hi as f32)
                };
            }
            if visit(q) {
                return true;
            }
        }
        false
    }

    fn descend_from(&self, mut q: Vec<f32>) -> Option<Vec<f32>> {
        let (mut at, hit) = self.search_distance(&q);
        if hit {
            return Some(q);
        }
        let mut step = 0.4f32;
        let mut grad = vec![0.0f64; self.dofs.len()];
        let mut next = q.clone();
        for _ in 0..15 {
            let norm = match self.finite_grad(&q, &mut grad) {
                Ok(n) => n,
                Err(hit_q) => return Some(hit_q),
            };
            if norm == 0.0 {
                break;
            }
            let mut improved = false;
            while step >= 1e-3 {
                next.copy_from_slice(&q);
                for (i, &dof) in self.dofs.iter().enumerate() {
                    next[dof] -= (f64::from(step) * grad[i] / norm) as f32;
                }
                self.clamp(&mut next);
                let (there, hit) = self.search_distance(&next);
                if hit {
                    return Some(next);
                }
                if there < at - 1e-5 {
                    q.copy_from_slice(&next);
                    at = there;
                    step = (step * 1.5).min(0.5);
                    improved = true;
                    break;
                }
                step *= 0.5;
            }
            if !improved {
                break;
            }
        }
        None
    }

    /// Finite-difference gradient of `search_distance`; returns `Err(probe)` immediately if a
    /// probe hits contact.
    fn finite_grad(&self, q: &[f32], grad: &mut [f64]) -> Result<f64, Vec<f32>> {
        let mut sum2 = 0.0;
        let mut probe = q.to_vec();
        for (i, &dof) in self.dofs.iter().enumerate() {
            let (lo, hi) = self.root[i];
            let orig = q[dof];
            let up = (orig + 1e-3).clamp(lo as f32, hi as f32);
            let dn = (orig - 1e-3).clamp(lo as f32, hi as f32);
            if up <= dn {
                grad[i] = 0.0;
                continue;
            }
            probe[dof] = up;
            let (d_up, hit_u) = self.search_distance(&probe);
            if hit_u {
                return Err(probe);
            }
            probe[dof] = dn;
            let (d_dn, hit_d) = self.search_distance(&probe);
            if hit_d {
                return Err(probe);
            }
            probe[dof] = orig;
            let g = (d_up - d_dn) / f64::from(up - dn);
            grad[i] = g;
            sum2 += g * g;
        }
        Ok(sum2.sqrt())
    }

    /// Stage 2: sound DFS branch-and-bound proof using multi-prefix swept balls, asymmetric
    /// swept-ball-vs-hull bounds, convex hulls, and lazy exact triangle BVH.
    pub(super) fn prove(&self, max_cells: usize) -> Meeting {
        match self.prove_dfs(max_cells, usize::MAX) {
            DfsStop::Done(m) => m,
            DfsStop::FanOut { .. } => unreachable!("unbounded seq_limit never fans out"),
        }
    }

    /// Parallel Stage 2 proof for `proven_apart`: runs sequential DFS for up to `128` cells (zero
    /// overhead on easy pairs), then fans remaining sub-boxes across Rayon sharing an atomic cell
    /// budget and early-stop flag so one hard pair never stalls multi-core robot loading.
    pub(super) fn prove_par(&self, max_cells: usize) -> Meeting {
        let seq_limit = if rayon::current_num_threads() > 1 {
            128.min(max_cells)
        } else {
            usize::MAX
        };
        let (stack, cells) = match self.prove_dfs(max_cells, seq_limit) {
            DfsStop::Done(m) => return m,
            DfsStop::FanOut { stack, cells } => (stack, cells),
        };
        let seeds: Vec<&[(f64, f64)]> = stack.chunks_exact(self.dofs.len()).collect();
        let used = AtomicUsize::new(cells);
        let stop = AtomicBool::new(false);
        let all_never = seeds
            .into_par_iter()
            .all(|seed| self.prove_subbox(seed, max_cells, &used, &stop));
        if all_never && !stop.load(Ordering::Relaxed) {
            Meeting::Never
        } else {
            Meeting::Undecided
        }
    }

    fn prove_dfs(&self, max_cells: usize, seq_limit: usize) -> DfsStop {
        let ndof = self.dofs.len();
        let mut stack = Vec::with_capacity(64 * ndof.max(1));
        let mut ranges = self.root.clone();
        stack.extend_from_slice(&self.root);
        let mut depth = 1usize;
        let mut q = self.robot.default_q.clone();
        let mut scratch = ProofScratch::new(self.chain_a.len(), self.chain_b.len(), ndof);
        let mut cells = 0usize;
        let mut snaps_left = 4usize;
        while depth > 0 {
            if cells >= seq_limit && depth >= 2 && ndof > 0 {
                return DfsStop::FanOut { stack, cells };
            }
            depth -= 1;
            let base = depth * ndof;
            ranges.copy_from_slice(&stack[base..base + ndof]);
            stack.truncate(base);
            cells += 1;
            if cells + depth > max_cells {
                return DfsStop::Done(Meeting::Undecided);
            }
            for (&dof, &(lo, hi)) in self.dofs.iter().zip(&ranges) {
                q[dof] = (0.5 * (lo + hi)) as f32;
            }
            let split = match self.eval_cell(&q, &ranges, &mut scratch) {
                CellOutcome::Pruned => continue,
                CellOutcome::Met => return DfsStop::Done(Meeting::Met(q)),
                CellOutcome::Undecided => return DfsStop::Done(Meeting::Undecided),
                CellOutcome::NearSplit(i) if snaps_left > 0 => {
                    snaps_left -= 1;
                    if let Some(hit) = self.descend_from(q.clone()) {
                        return DfsStop::Done(Meeting::Met(hit));
                    }
                    i
                }
                CellOutcome::Split(i) | CellOutcome::NearSplit(i) => i,
            };
            push_split(&mut stack, &ranges, split);
            depth += 2;
        }
        DfsStop::Done(Meeting::Never)
    }

    // Sharing the serial stack loop with these atomic workers cost 0.85% across all-thread
    // loads on an M4 Pro, slower in six of six paired rounds. Both call the same eval_cell.
    fn prove_subbox(
        &self,
        seed: &[(f64, f64)],
        max_cells: usize,
        used: &AtomicUsize,
        stop: &AtomicBool,
    ) -> bool {
        let ndof = self.dofs.len();
        let mut stack = Vec::with_capacity(64 * ndof.max(1));
        let mut ranges = seed.to_vec();
        stack.extend_from_slice(seed);
        let mut depth = 1usize;
        let mut q = self.robot.default_q.clone();
        let mut scratch = ProofScratch::new(self.chain_a.len(), self.chain_b.len(), ndof);
        let mut snaps_left = 2usize;
        while depth > 0 {
            if stop.load(Ordering::Relaxed) {
                return false;
            }
            depth -= 1;
            let base = depth * ndof;
            ranges.copy_from_slice(&stack[base..base + ndof]);
            stack.truncate(base);
            let c = used.fetch_add(1, Ordering::Relaxed) + 1;
            if c + depth > max_cells {
                stop.store(true, Ordering::Relaxed);
                return false;
            }
            for (&dof, &(lo, hi)) in self.dofs.iter().zip(&ranges) {
                q[dof] = (0.5 * (lo + hi)) as f32;
            }
            let split = match self.eval_cell(&q, &ranges, &mut scratch) {
                CellOutcome::Pruned => continue,
                CellOutcome::Met | CellOutcome::Undecided => {
                    stop.store(true, Ordering::Relaxed);
                    return false;
                }
                CellOutcome::NearSplit(i) if snaps_left > 0 => {
                    snaps_left -= 1;
                    if self.descend_from(q.clone()).is_some() {
                        stop.store(true, Ordering::Relaxed);
                        return false;
                    }
                    i
                }
                CellOutcome::Split(i) | CellOutcome::NearSplit(i) => i,
            };
            push_split(&mut stack, &ranges, split);
            depth += 2;
        }
        true
    }

    fn eval_cell(&self, q: &[f32], ranges: &[(f64, f64)], s: &mut ProofScratch) -> CellOutcome {
        self.fk_chain(&self.chain_a, q, &mut s.fa, &mut s.ja);
        self.fk_chain(&self.chain_b, q, &mut s.fb, &mut s.jb);
        let ok_a = self.prefixes(
            (self.body_a, &self.chain_a),
            (&s.fa, &s.ja),
            (q, ranges),
            PrefixOut {
                loc: &mut s.loc,
                out: &mut s.pa,
                terms: &mut s.terms_a,
            },
        );
        let ok_b = self.prefixes(
            (self.body_b, &self.chain_b),
            (&s.fb, &s.jb),
            (q, ranges),
            PrefixOut {
                loc: &mut s.loc,
                out: &mut s.pb,
                terms: &mut s.terms_b,
            },
        );
        if ok_a.is_none() || ok_b.is_none() {
            return CellOutcome::Undecided;
        }
        if ball_pairs_prune(&s.pa, &s.pb) {
            return CellOutcome::Pruned;
        }
        let (pa0, pb0) = (s.pa[0], s.pb[0]);
        let size = pa0.center.length() + pb0.center.length() + pa0.radius + pb0.radius;
        let eps0 = 16.0 * f64::from(f32::EPSILON) * size;
        let motion0 = pa0.motion + pb0.motion;
        let needed = motion0 + eps0;
        let d_hull = hull_distance(self.body_a, self.body_b, s.fa[0], s.fb[0]);
        if d_hull > needed {
            return CellOutcome::Pruned;
        }
        let d_exact = match self.exact_distance(d_hull, needed, s.fa[0], s.fb[0]) {
            Exact::Pruned => return CellOutcome::Pruned,
            Exact::Met => return CellOutcome::Met,
            Exact::Undecided => return CellOutcome::Undecided,
            Exact::Apart(d) => d,
        };
        let gap0 = (d_exact - eps0).max(0.0);
        let Some((best_a, best_b)) = self.best_split_bound(s, d_hull, gap0, motion0) else {
            return CellOutcome::Pruned;
        };
        let chosen = pick_dof(
            &s.terms_a[best_a.0..best_a.1],
            &s.terms_b[best_b.0..best_b.1],
            ranges,
            &mut s.parts,
        )
        .or_else(|| {
            pick_dof(
                &s.terms_a[pa0.terms_start..pa0.terms_end],
                &s.terms_b[pb0.terms_start..pb0.terms_end],
                ranges,
                &mut s.parts,
            )
        });
        match chosen {
            Some(i) if d_exact < 0.005 => CellOutcome::NearSplit(i),
            Some(i) => CellOutcome::Split(i),
            None => CellOutcome::Undecided,
        }
    }

    fn exact_distance(
        &self,
        d_hull: f64,
        needed: f64,
        pose_a: (Mat3, Vec3),
        pose_b: (Mat3, Vec3),
    ) -> Exact {
        if d_hull > 0.0 {
            return Exact::Apart(d_hull);
        }
        let skin = self.body_a.mesh_error + self.body_b.mesh_error;
        // Source triangles witness contact inside a declared convex hull, but their empty
        // space need not be empty in that hull. Only its original-vertex bounds can clear it.
        let use_surfaces =
            needed <= 0.08 && self.body_a.source_is_surface && self.body_b.source_is_surface;
        let limit = if use_surfaces {
            (needed + skin).next_up()
        } else {
            1e-9
        };
        let dm = bvh_distance(self.body_a.bvh(), self.body_b.bvh(), pose_a, pose_b, limit);
        if dm == SurfaceDistance::Observed(0.0) {
            return Exact::Met;
        }
        match inside_pair(self.body_a, self.body_b, pose_a, pose_b) {
            Some(true) => return Exact::Met,
            None => return Exact::Undecided,
            Some(false) => {}
        }
        match dm {
            SurfaceDistance::BeyondLimit if use_surfaces => Exact::Pruned,
            SurfaceDistance::Observed(d) => Exact::Apart((d - skin).max(0.0)),
            SurfaceDistance::BeyondLimit | SurfaceDistance::Unresolved => Exact::Apart(0.0),
        }
    }

    /// Asymmetric swept-ball vs convex-hull checks, gated by `d_hull` (`ball_hull_distance <=
    /// d_hull`). Returns `None` if an asymmetric bound prunes the cell, otherwise the term slices
    /// of the best bound that preserves at least half of `gap0`.
    fn best_split_bound(
        &self,
        s: &ProofScratch,
        d_hull: f64,
        gap0: f64,
        motion0: f64,
    ) -> Option<((usize, usize), (usize, usize))> {
        let (pa0, pb0) = (s.pa[0], s.pb[0]);
        let mut best = SplitChoice {
            ratio: if motion0 > 0.0 { gap0 / motion0 } else { 0.0 },
            a: (pa0.terms_start, pa0.terms_end),
            b: (pb0.terms_start, pb0.terms_end),
        };
        if d_hull <= 0.0 {
            return Some((best.a, best.b));
        }
        let floor = 0.5 * gap0;
        for pa in &s.pa {
            for pb in &s.pb {
                let eps = 32.0
                    * f64::from(f32::EPSILON)
                    * (pa.center.length() + pb.center.length() + pa.radius + pb.radius + 1.0);
                let gap = pa.center.distance(pb.center) - pa.radius - pb.radius - eps;
                best.consider(gap, pa.motion + pb.motion, floor, (*pa, *pb));
            }
        }
        if !try_asymmetric(
            &s.pa[1..],
            pb0,
            (self.body_b, s.fb[0]),
            (d_hull, floor),
            &mut best,
        ) {
            return None;
        }
        let mut swapped = SplitChoice {
            ratio: best.ratio,
            a: best.b,
            b: best.a,
        };
        if !try_asymmetric(
            &s.pb[1..],
            pa0,
            (self.body_a, s.fa[0]),
            (d_hull, floor),
            &mut swapped,
        ) {
            return None;
        }
        Some((swapped.b, swapped.a))
    }
}

enum Exact {
    Undecided,
    Pruned,
    Met,
    Apart(f64),
}

struct SplitChoice {
    ratio: f64,
    a: (usize, usize),
    b: (usize, usize),
}

impl SplitChoice {
    fn consider(&mut self, gap: f64, motion: f64, floor: f64, (pa, pb): (Prefix, Prefix)) {
        let has_terms = pa.terms_start < pa.terms_end || pb.terms_start < pb.terms_end;
        if gap >= floor && gap > 0.0 && motion > 0.0 && has_terms && gap / motion > self.ratio {
            self.ratio = gap / motion;
            self.a = (pa.terms_start, pa.terms_end);
            self.b = (pb.terms_start, pb.terms_end);
        }
    }
}

fn ball_pairs_prune(pa_list: &[Prefix], pb_list: &[Prefix]) -> bool {
    for pa in pa_list {
        for pb in pb_list {
            let eps = 32.0
                * f64::from(f32::EPSILON)
                * (pa.center.length() + pb.center.length() + pa.radius + pb.radius + 1.0);
            if pa.center.distance(pb.center) - pa.radius - pb.radius - eps > pa.motion + pb.motion {
                return true;
            }
        }
    }
    false
}

/// Checks each swept prefix in `swept` against `other_body`'s hull, returning `false` if pruned.
fn try_asymmetric(
    swept: &[Prefix],
    other: Prefix,
    (other_body, other_pose): (&Body, (Mat3, Vec3)),
    (d_hull, floor): (f64, f64),
    best: &mut SplitChoice,
) -> bool {
    let seed_world = (other_pose.0 * other_body.vertex() + other_pose.1).as_dvec3();
    for &p in swept {
        let motion = p.motion + other.motion;
        let upper = d_hull.min(p.center.distance(seed_world) - p.radius + 1e-4);
        if upper <= motion && (upper < floor || upper <= best.ratio * motion) {
            continue;
        }
        let eps = 32.0 * f64::from(f32::EPSILON) * (p.center.length() + p.radius + 1.0);
        let gap = ball_hull_distance(p.center, p.radius, other_body, other_pose) - eps;
        if gap > motion {
            return false;
        }
        best.consider(gap, motion, floor, (p, other));
    }
    true
}

fn sweep_revolute(
    (c, r): (DVec3, f64),
    u: DVec3,
    (lo, hi): (f64, f64),
    axial: Option<(DVec3, f64)>,
) -> (DVec3, f64) {
    let (mid, half) = (0.5 * (lo + hi), 0.5 * (hi - lo).max(0.0));
    if half >= FRAC_PI_2
        && let Some((ca, ra)) = axial
        && ra < r + (c - u * c.dot(u)).length()
    {
        return (ca, ra);
    }
    let c0 = DQuat::from_axis_angle(u, mid) * c;
    let cp = u * c0.dot(u);
    let cc = c0 - cp;
    let rho = cc.length();
    if half >= FRAC_PI_2 {
        (cp, r + rho)
    } else {
        (cp + cc * half.cos(), r + rho * half.sin())
    }
}

fn revolute_reach(
    is_leaf_self: bool,
    max_rho_0: f64,
    cw: DVec3,
    extra: f64,
    (jp, ax): (Vec3, Vec3),
) -> f64 {
    if is_leaf_self {
        return max_rho_0;
    }
    let (from, axd) = (cw - jp.as_dvec3(), ax.as_dvec3());
    (from - axd * axd.dot(from)).length() + extra
}

fn pick_dof(
    ta: &[(usize, f64)],
    tb: &[(usize, f64)],
    ranges: &[(f64, f64)],
    parts: &mut [f64],
) -> Option<usize> {
    parts.fill(0.0);
    for &(di, term) in ta.iter().chain(tb) {
        if ranges[di].1 - ranges[di].0 > 1e-5 {
            parts[di] += term;
        }
    }
    (0..parts.len())
        .max_by(|&x, &y| parts[x].total_cmp(&parts[y]))
        .filter(|&i| parts[i] > 0.0)
}

fn push_split(stack: &mut Vec<(f64, f64)>, ranges: &[(f64, f64)], split: usize) {
    let (lo, hi) = ranges[split];
    let mid = 0.5 * (lo + hi);
    let left_base = stack.len();
    stack.extend_from_slice(ranges);
    stack[left_base + split] = (lo, mid);
    let right_base = stack.len();
    stack.extend_from_slice(ranges);
    stack[right_base + split] = (mid, hi);
}

enum DfsStop {
    Done(Meeting),
    FanOut {
        stack: Vec<(f64, f64)>,
        cells: usize,
    },
}

enum CellOutcome {
    Pruned,
    Met,
    Undecided,
    Split(usize),
    NearSplit(usize),
}

pub(super) enum Meeting {
    Never,
    Met(Vec<f32>),
    Undecided,
}

/// For each pair of links in `pairs`, whether their collision meshes are mathematically proven
/// apart over the joint limits (joint limits included). Any pair that can meet, or that the proof
/// cannot settle within `budget` cells, returns `false` so self-collision keeps checking it.
pub(crate) fn proven_apart(
    robot: &Robot,
    geometry: &[Vec<TriMesh>],
    pairs: &[(usize, usize)],
    budget: usize,
    seed: u64,
) -> Vec<bool> {
    if pairs.is_empty() || budget == 0 {
        return vec![false; pairs.len()];
    }
    let mut used = vec![false; robot.links.len()];
    for &(a, b) in pairs {
        used[a] = true;
        used[b] = true;
    }
    let bodies = build_bodies(robot, geometry, &used);
    pairs
        .par_iter()
        .map(|&(a, b)| {
            let Some(chains) = PairChains::new(robot, &bodies, a, b) else {
                return false;
            };
            if chains.root_swept_apart() {
                return true;
            }
            let pair_seed = seed ^ ((a as u64) << 32 | b as u64);
            if chains.find_contact(pair_seed).is_some() {
                return false;
            }
            let pair_budget = if budget <= 10_000 {
                if chains.dofs.len() >= 5 {
                    budget.min(1_000)
                } else {
                    budget.min(5_000)
                }
            } else {
                budget
            };
            matches!(chains.prove_par(pair_budget), Meeting::Never)
        })
        .collect()
}

/// Maximum chord swept by a point at most `reach` from the joint axis.
pub(crate) fn revolute_displacement(reach: f64, travel: f64) -> f64 {
    2.0 * reach * (0.5 * travel.min(PI)).sin()
}
