//! Collision checking for eight configurations at a time on the CPU, in SIMD lanes
//! (`fearless_simd::f32x8`, on the widest instructions the CPU has, chosen when the program runs):
//! forward kinematics, link-bound gating, and world and self clearance (`clearance`, `keeps`), or
//! the collision cost and its gradient (`cost`), and IK steps on both (`ik`). The CPU device's
//! clearances, edge checks and trajectory optimization run here, and its IK from three seeds of a
//! problem up. The math is that of `cpu::collision` and `cpu::ik_step`, which stay the line-by-line
//! twins of the GPU kernels, and tests hold them together.

// What runs inside a dispatched SIMD level is `#[inline(always)]`: each function here generic over
// the level that does not enter it again (`vectorize`), each closure `vectorize` takes, and those
// of `edges.rs` and `rrt/connect.rs` that the searches run at it. Left to the compiler,
// `Device::clearance` of 16,384 configurations among tabletops took 10 to 12 times as long on one
// thread of a Ryzen AI Max+ 395, its helpers compiled without the level dispatched to, and 6% to
// 15% longer on an M3 Max, at one codegen unit and at sixteen. The functions that enter the level
// again (the clearances' `*_clustered`, `*_guarded` and `grids_*` passes, `edges::keeps_apart`) are
// not, each for the reason its comment gives.

use std::collections::BTreeMap;

use fearless_simd::prelude::*;
use fearless_simd::{Level, Simd, f32x8};
use glam::{Mat3, Vec3};

use crate::constraint::Region;
use crate::cpu::{CpuWorld, GridBox, IK_REST, PIVOT_FLOOR, PlacedGrid, Prepared, rot_log};
use crate::device::CollisionWeights;
use crate::ik::{IkSettings, IkTarget};
use crate::robot::{CLUSTER_SIZE, JointKind, Robot};
use crate::sdf;
use crate::world::{self, FAR};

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
    fn min(self, o: Self) -> Self {
        Self {
            x: self.x.min(o.x),
            y: self.y.min(o.y),
            z: self.z.min(o.z),
        }
    }

    #[inline(always)]
    fn max(self, o: Self) -> Self {
        Self {
            x: self.x.max(o.x),
            y: self.y.max(o.y),
            z: self.z.max(o.z),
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

    #[inline(always)]
    fn cross(self, o: Self) -> Self {
        Self {
            x: self.y * o.z - self.z * o.y,
            y: self.z * o.x - self.x * o.z,
            z: self.x * o.y - self.y * o.x,
        }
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

/// Local link translation classified by exact zero components so axis-aligned DH offsets avoid
/// multiplying and adding zero terms in forward kinematics.
///
/// Finite-input equivalence (with `Joint::FixedIdentity`, `identity_origin`, and `unit_curve`):
/// every robot parameter is validated finite at load and every queried `q` is finite (`sin_cos`
/// requires finite angles). On finite values, dropping exact `0.0` terms and multiplying by exact
/// `1.0` preserves every nonzero bit and can alter only the sign bit of zero (`-0.0` vs `+0.0`).
/// Downstream checks in `Lanes` either return `bool` (`-0.0 == +0.0`), square coordinate
/// differences (`(-0.0) * (-0.0) == +0.0` before `sqrt`), take `abs` (`(-0.0).abs() == +0.0`), or
/// floor grid indices (`(-0.0).floor() as isize == 0`, `(-0.0) - (-0.0) == +0.0`), so no signed
/// zero in `rot` or `pos` can reach a compared or returned result.
#[derive(Clone, Copy, Debug)]
enum Trans {
    Zero,
    X(f32),
    Y(f32),
    Z(f32),
    Vec(Vec3),
}

impl Trans {
    fn from_vec(v: Vec3) -> Self {
        match (v.x == 0.0, v.y == 0.0, v.z == 0.0) {
            (true, true, true) => Self::Zero,
            (false, true, true) => Self::X(v.x),
            (true, false, true) => Self::Y(v.y),
            (true, true, false) => Self::Z(v.z),
            _ => Self::Vec(v),
        }
    }

    #[inline(always)]
    fn as_vec(self) -> Vec3 {
        match self {
            Self::Zero => Vec3::ZERO,
            Self::X(x) => Vec3::new(x, 0.0, 0.0),
            Self::Y(y) => Vec3::new(0.0, y, 0.0),
            Self::Z(z) => Vec3::new(0.0, 0.0, z),
            Self::Vec(v) => v,
        }
    }

    #[inline(always)]
    fn add_rotated<S: Simd>(self, pr: &M3<S>, pp: V3<S>) -> V3<S> {
        let simd = pp.x.simd;
        match self {
            Self::Zero => pp,
            Self::X(x) => pr.0[0].scale(F::splat(simd, x)).add(pp),
            Self::Y(y) => pr.0[1].scale(F::splat(simd, y)).add(pp),
            Self::Z(z) => pr.0[2].scale(F::splat(simd, z)).add(pp),
            Self::Vec(v) => pr.times(v).add(pp),
        }
    }
}

/// A link's joint, prepared for lanes.
#[derive(Clone, Debug)]
enum Joint {
    Fixed {
        rot: Mat3,
        trans: Trans,
    },
    /// Fixed joint whose local rotation is the exact identity matrix (`rot == Mat3::IDENTITY`),
    /// copying the parent's rotation directly without a 3x3 matrix multiply.
    FixedIdentity {
        trans: Trans,
    },
    /// A revolute joint about its frame's z axis (`negative`: -z), as most robot descriptions
    /// write them: the rotation relative to the parent is `origin * Rz(angle)`, so the parent's
    /// rotation times `origin` turns in the plane of its first two columns, in 40% fewer operations
    /// than `Revolute`'s.
    RevoluteZ {
        dof: usize,
        curve: [f32; 5],
        unit_curve: bool,
        trans: Trans,
        origin: Mat3,
        negative: bool,
        identity_origin: bool,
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
            Joint::Fixed { .. } | Joint::FixedIdentity { .. } => None,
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
    /// Link-local bounding sphere centre when this link carries spheres (`None` otherwise), so
    /// hierarchical poses can compute `s.bound[i]` while `(rot, pos)` are still in registers.
    bound_center: Option<Vec3>,
}

/// Maximum collision links grouped into one kinematic leaf chain: smallest non-trivial pair of
/// adjacent links along a chain (a 10-link Panda arm splits into 5 leaves) while keeping
/// intra-leaf work to at most one link pair; larger leaves (3-4 links) widen across elbow bends
/// and raise leaf-pair false passes on 8-arm Reach.
const HIERARCHY_LEAF_MAX: usize = 2;
/// Maximum leaves grouped into one mid-level sub-chain before the branch root: 3 leaves (up to 6
/// links, roughly half an arm) split an 8-to-12-link arm into 2 mid-groups under its branch root
/// (2x2 = 4 mid-pair tests when two branches' root boxes touch vs 5x5 = 25 leaf-pair tests).
const HIERARCHY_MID_LEAVES: usize = 3;
/// Minimum checked self-collision pairs required before building a kinematic bound hierarchy:
/// excludes single-arm robots (28- and 31-pair Panda, 6-DOF arms) so they pay zero AABB cost while
/// activating on two-arm and many-arm robots (156 pairs on two Pandas, 3,388 on eight Pandas).
const HIERARCHY_MIN_PAIRS: usize = 32;
/// Minimum unguarded world primitives before running top-down AABB world pruning ahead of self
/// checks: measured on two-Panda blocked searches (`latency --search`, 1 primitive) where eagerly
/// building branch AABBs ahead of a 1-obstacle world check cost +5.7% on early tip hits, whereas
/// cluttered tabletops (>= 4 primitives) amortize AABB construction across the obstacles.
const HIERARCHY_WORLD_MIN_PRIMITIVES: usize = 4;
use crate::cpu::{OUTWARD_ULP_SCALE, RADIUS_PAD_SCALE};
/// Additive minimum slack (10 um) for padded link bounds and margin separation so near-zero radii
/// or margins still absorb sub-micron rounding.
const RADIUS_PAD_MIN: f32 = 1e-5;
/// Relative and additive slack on `aabb_beyond`'s lower bound (`smin * BEYOND_PAD_SCALE +
/// BEYOND_PAD_MIN`): dominates `f32` rounding in `dx, dy, dz, d2` (`<= 5 * 0.5 ulp`) even at large
/// `smin` up to the `1e6` cap where an additive-only `1e-4` would round away.
const BEYOND_PAD_SCALE: f32 = 1.0001;
const BEYOND_PAD_MIN: f32 = 1e-4;

/// Eight-lane world AABB stored contiguously so min and max share adjacent cache lines.
#[derive(Clone, Copy)]
#[repr(C, align(32))]
struct LaneAabb {
    min: [Stored; 3],
    max: [Stored; 3],
}

impl LaneAabb {
    #[inline(always)]
    fn load<S: Simd>(&self, simd: S) -> (V3<S>, V3<S>) {
        (V3::load(simd, &self.min), V3::load(simd, &self.max))
    }

    #[inline(always)]
    fn from_v3<S: Simd>(lo: V3<S>, hi: V3<S>) -> Self {
        Self {
            min: lo.store(),
            max: hi.store(),
        }
    }
}

const LANE_AABB_ZERO: LaneAabb = LaneAabb {
    min: [STORED_ZERO; 3],
    max: [STORED_ZERO; 3],
};

/// Moving hierarchy groups and link mask passed into `check_hierarchy_world` for held-joint queries.
struct MovingGroups<'a> {
    leaves: &'a [usize],
    mids: &'a [usize],
    supers: &'a [usize],
    link_moves: &'a [bool],
}

/// Scratch AABB buffers allocated only for robots with a kinematic bound hierarchy.
struct HierarchyState {
    leaves: Vec<LaneAabb>,
    mids: Vec<LaneAabb>,
    supers: Vec<LaneAabb>,
}

/// A pair of kinematic leaf groups whose link pairs sit contiguously in `pairs[pair_start..pair_end]`.
#[derive(Clone, Copy, Debug)]
struct LeafPair {
    ga: usize,
    gb: usize,
    check_bound: bool,
    pair_start: usize,
    pair_end: usize,
}

/// A pair of mid-level sub-chain groups whose leaf pairs sit contiguously in
/// `leaf_pairs[leaf_pair_start..leaf_pair_end]`.
#[derive(Clone, Copy, Debug)]
struct MidPair {
    ma: usize,
    mb: usize,
    check_bound: bool,
    leaf_pair_start: usize,
    leaf_pair_end: usize,
}

/// A pair of kinematic branch (super) groups whose mid pairs sit contiguously in
/// `mid_pairs[mid_pair_start..mid_pair_end]`.
#[derive(Clone, Copy, Debug)]
struct SuperPair {
    sa: usize,
    sb: usize,
    check_bound: bool,
    mid_pair_start: usize,
    mid_pair_end: usize,
}

/// Three-level schedule of self-collision pairs grouped by `(SuperPair, MidPair, LeafPair)` with
/// intra-branch, intra-mid and intra-leaf pairs ordered first.
#[derive(Clone, Debug, Default)]
struct PairSchedule {
    super_pairs: Vec<SuperPair>,
    mid_pairs: Vec<MidPair>,
    leaf_pairs: Vec<LeafPair>,
    pairs: Vec<(usize, usize, f32, f32)>,
}

impl PairSchedule {
    /// Filters `self` into `out` keeping either active pairs (`keep_active == true`, at least one
    /// link moving) or stationary-only pairs (`keep_active == false`). For stationary-only pairs,
    /// bound gates are enabled only when both groups are completely stationary (so their cached
    /// bounds are valid before moving links are posed).
    fn filter_into(
        &self,
        link_moves: &[bool],
        leaf_moves: &[bool],
        mid_moves: &[bool],
        super_moves: &[bool],
        keep_active: bool,
        out: &mut PairSchedule,
    ) {
        out.super_pairs.clear();
        out.mid_pairs.clear();
        out.leaf_pairs.clear();
        out.pairs.clear();
        for sp in &self.super_pairs {
            let mp_start = out.mid_pairs.len();
            for mp in &self.mid_pairs[sp.mid_pair_start..sp.mid_pair_end] {
                let lp_start = out.leaf_pairs.len();
                for lp in &self.leaf_pairs[mp.leaf_pair_start..mp.leaf_pair_end] {
                    let p_start = out.pairs.len();
                    for &pair in &self.pairs[lp.pair_start..lp.pair_end] {
                        let active = link_moves[pair.0] || link_moves[pair.1];
                        if active == keep_active {
                            out.pairs.push(pair);
                        }
                    }
                    let p_end = out.pairs.len();
                    if p_end > p_start {
                        let check_bound = lp.ga != lp.gb
                            && (p_end - p_start) >= 2
                            && (keep_active || (!leaf_moves[lp.ga] && !leaf_moves[lp.gb]));
                        out.leaf_pairs.push(LeafPair {
                            ga: lp.ga,
                            gb: lp.gb,
                            check_bound,
                            pair_start: p_start,
                            pair_end: p_end,
                        });
                    }
                }
                let lp_end = out.leaf_pairs.len();
                if lp_end > lp_start {
                    let check_bound = mp.ma != mp.mb
                        && (lp_end - lp_start) >= 2
                        && (keep_active || (!mid_moves[mp.ma] && !mid_moves[mp.mb]));
                    out.mid_pairs.push(MidPair {
                        ma: mp.ma,
                        mb: mp.mb,
                        check_bound,
                        leaf_pair_start: lp_start,
                        leaf_pair_end: lp_end,
                    });
                }
            }
            let mp_end = out.mid_pairs.len();
            if mp_end > mp_start {
                let check_bound = sp.sa != sp.sb
                    && (mp_end - mp_start) >= 2
                    && (keep_active || (!super_moves[sp.sa] && !super_moves[sp.sb]));
                out.super_pairs.push(SuperPair {
                    sa: sp.sa,
                    sb: sp.sb,
                    check_bound,
                    mid_pair_start: mp_start,
                    mid_pair_end: mp_end,
                });
            }
        }
    }
}

/// Three-level kinematic bound hierarchy (`Branch -> Mid -> Leaf`) derived at load from `Robot`'s
/// kinematic tree: branching subtrees (arms, fingers, legs) split into leaves of up to
/// `HIERARCHY_LEAF_MAX` links and mid-chains of up to `HIERARCHY_MID_LEAVES` leaves.
/// Group AABBs are recomputed per configuration from placed link bounding spheres with
/// conservative radius slack so separated groups skip all their link pairs without changing answers.
#[derive(Clone, Debug)]
struct PairHierarchy {
    leaf_links: Vec<usize>,
    leaves: Vec<(usize, usize)>,
    mids: Vec<(usize, usize)>,
    supers: Vec<(usize, usize)>,
    all_supers: Vec<usize>,
    /// World-checked links grouped by leaf (`leaf_world_ranges[g]` indexes into this slice, tip-first).
    leaf_world_links: Vec<(usize, usize, usize, [f32; 4])>,
    leaf_world_ranges: Vec<(usize, usize)>,
    mid_has_world: Vec<bool>,
    super_has_world: Vec<bool>,
    /// Conservative padded link bounding-sphere radius (`r * 1.0001 + 1e-5`), indexed by link.
    r_pad: Vec<f32>,
    schedule: PairSchedule,
}

impl PairHierarchy {
    fn build(
        robot: &Robot,
        pairs: &[(usize, usize, f32, f32)],
        world_links: &[(usize, usize, usize, [f32; 4])],
    ) -> Option<Self> {
        if pairs.len() < HIERARCHY_MIN_PAIRS {
            return None;
        }
        let nl = robot.links.len();
        let mut in_hier = vec![false; nl];
        for &(a, b, _, _) in pairs {
            in_hier[a] = true;
            in_hier[b] = true;
        }
        let mut world_entry = vec![None; nl];
        for &entry in world_links {
            in_hier[entry.0] = true;
            world_entry[entry.0] = Some(entry);
        }
        let mut children = vec![vec![]; nl];
        let mut roots = vec![];
        for (i, link) in robot.links.iter().enumerate() {
            match link.parent {
                Some(p) => children[p].push(i),
                None => roots.push(i),
            }
        }
        let mut sub_count = vec![0usize; nl];
        for i in (0..nl).rev() {
            let mut c = usize::from(in_hier[i]);
            for &ch in &children[i] {
                c += sub_count[ch];
            }
            sub_count[i] = c;
        }
        let mut branches = vec![];
        for r in roots {
            if sub_count[r] > 0 {
                let mut stem = vec![];
                collect_branches(r, &children, &in_hier, &sub_count, &mut stem, &mut branches);
            }
        }
        // Single-chain robots (one branch) stay on the flat pair loop with zero hierarchy cost.
        if branches.len() < 2 {
            return None;
        }

        let mut leaf_links = vec![];
        let mut leaves = vec![];
        let mut mids = vec![];
        let mut supers = vec![];
        let mut link_leaf = vec![usize::MAX; nl];
        let mut leaf_mid = vec![];
        let mut mid_super = vec![];
        let mut leaf_world_links = vec![];
        let mut leaf_world_ranges = vec![];
        let mut mid_has_world = vec![];
        let mut super_has_world = vec![];

        let even_ranges = |total: usize, max_size: usize| -> Vec<(usize, usize)> {
            let n = total.div_ceil(max_size);
            let (base, rem) = (total / n, total % n);
            let mut off = 0;
            (0..n)
                .map(|k| {
                    let len = base + usize::from(k < rem);
                    let r = (off, off + len);
                    off += len;
                    r
                })
                .collect()
        };

        for branch in &branches {
            let (s_idx, mid_start, leaf_start) = (supers.len(), mids.len(), leaves.len());
            for (b_start, b_end) in even_ranges(branch.len(), HIERARCHY_LEAF_MAX) {
                let (g_idx, start, w_start) =
                    (leaves.len(), leaf_links.len(), leaf_world_links.len());
                for &link in &branch[b_start..b_end] {
                    link_leaf[link] = g_idx;
                    leaf_links.push(link);
                }
                leaf_world_links.extend(
                    branch[b_start..b_end]
                        .iter()
                        .rev()
                        .filter_map(|&link| world_entry[link]),
                );
                leaves.push((start, leaf_links.len()));
                leaf_world_ranges.push((w_start, leaf_world_links.len()));
            }
            let mut s_world = false;
            for (m_lo, m_hi) in even_ranges(leaves.len() - leaf_start, HIERARCHY_MID_LEAVES) {
                let (m_idx, l_lo, l_hi) = (mids.len(), leaf_start + m_lo, leaf_start + m_hi);
                leaf_mid.extend(std::iter::repeat_n(m_idx, l_hi - l_lo));
                let m_world = leaf_world_ranges[l_lo..l_hi].iter().any(|&(a, b)| a < b);
                mids.push((l_lo, l_hi));
                mid_super.push(s_idx);
                mid_has_world.push(m_world);
                s_world |= m_world;
            }
            supers.push((mid_start, mids.len()));
            super_has_world.push(s_world);
        }

        // Bucket pairs by `(intra_super, sa, sb, intra_mid, ma, mb, intra_leaf, ga, gb)` so
        // intra-branch, intra-mid and intra-leaf pairs run first, keeping `clearance` bounds tight
        // before inter-branch checks (and `.rev()` in boolean `keeps` checks inter-branch first).
        type BucketKey = (u8, usize, usize, u8, usize, usize, u8, usize, usize);
        let mut buckets: BTreeMap<BucketKey, Vec<(usize, usize, f32, f32)>> = BTreeMap::new();
        for &pair in pairs {
            let (mut ga, mut gb) = (link_leaf[pair.0], link_leaf[pair.1]);
            debug_assert!(
                ga != usize::MAX && gb != usize::MAX,
                "every link in pairs belongs to a hierarchy leaf"
            );
            let (mut ma, mut mb) = (leaf_mid[ga], leaf_mid[gb]);
            let (mut sa, mut sb) = (mid_super[ma], mid_super[mb]);
            if sa > sb || (sa == sb && (ma > mb || (ma == mb && ga > gb))) {
                std::mem::swap(&mut sa, &mut sb);
                std::mem::swap(&mut ma, &mut mb);
                std::mem::swap(&mut ga, &mut gb);
            }
            let key = (
                u8::from(sa != sb),
                sa,
                sb,
                u8::from(ma != mb),
                ma,
                mb,
                u8::from(ga != gb),
                ga,
                gb,
            );
            buckets.entry(key).or_default().push(pair);
        }

        let (mut super_pairs, mut mid_pairs, mut leaf_pairs) = (vec![], vec![], vec![]);
        let mut packed = Vec::with_capacity(pairs.len());
        let (mut cur_super, mut cur_mid): (Option<(usize, usize, usize)>, _) = (None, None);
        for ((_, sa, sb, _, ma, mb, _, ga, gb), mut group_pairs) in buckets {
            let mid_changed = cur_mid.is_some_and(|(a, b, _)| a != ma || b != mb);
            let super_changed = cur_super.is_some_and(|(a, b, _)| a != sa || b != sb);
            if mid_changed || super_changed {
                if let Some((a, b, start)) = cur_mid {
                    let end = leaf_pairs.len();
                    mid_pairs.push(MidPair {
                        ma: a,
                        mb: b,
                        check_bound: a != b && (end - start) >= 2,
                        leaf_pair_start: start,
                        leaf_pair_end: end,
                    });
                }
                cur_mid = Some((ma, mb, leaf_pairs.len()));
            } else if cur_mid.is_none() {
                cur_mid = Some((ma, mb, leaf_pairs.len()));
            }
            if super_changed {
                if let Some((a, b, start)) = cur_super {
                    let end = mid_pairs.len();
                    super_pairs.push(SuperPair {
                        sa: a,
                        sb: b,
                        check_bound: a != b && (end - start) >= 2,
                        mid_pair_start: start,
                        mid_pair_end: end,
                    });
                }
                cur_super = Some((sa, sb, mid_pairs.len()));
            } else if cur_super.is_none() {
                cur_super = Some((sa, sb, mid_pairs.len()));
            }
            let p_start = packed.len();
            packed.append(&mut group_pairs);
            let p_end = packed.len();
            leaf_pairs.push(LeafPair {
                ga,
                gb,
                check_bound: ga != gb && (p_end - p_start) >= 2,
                pair_start: p_start,
                pair_end: p_end,
            });
        }
        if let Some((ma, mb, leaf_pair_start)) = cur_mid {
            let leaf_pair_end = leaf_pairs.len();
            mid_pairs.push(MidPair {
                ma,
                mb,
                check_bound: ma != mb && (leaf_pair_end - leaf_pair_start) >= 2,
                leaf_pair_start,
                leaf_pair_end,
            });
        }
        if let Some((sa, sb, mid_pair_start)) = cur_super {
            let mid_pair_end = mid_pairs.len();
            super_pairs.push(SuperPair {
                sa,
                sb,
                check_bound: sa != sb && (mid_pair_end - mid_pair_start) >= 2,
                mid_pair_start,
                mid_pair_end,
            });
        }
        debug_assert_eq!(
            packed.len(),
            pairs.len(),
            "schedule preserves every input pair"
        );

        let r_pad = robot
            .link_bounds
            .iter()
            .map(|b| b[3] * RADIUS_PAD_SCALE + RADIUS_PAD_MIN)
            .collect();
        let all_supers = (0..supers.len()).collect();
        Some(Self {
            leaf_links,
            leaves,
            mids,
            supers,
            all_supers,
            leaf_world_links,
            leaf_world_ranges,
            mid_has_world,
            super_has_world,
            r_pad,
            schedule: PairSchedule {
                super_pairs,
                mid_pairs,
                leaf_pairs,
                pairs: packed,
            },
        })
    }
}

/// Decomposes the kinematic tree of pair-participating links into top-level kinematic branches
/// (e.g. arms, legs, fingers, and any shared stem above a branch split).
fn collect_branches(
    u: usize,
    children: &[Vec<usize>],
    in_pairs: &[bool],
    sub_count: &[usize],
    stem: &mut Vec<usize>,
    branches: &mut Vec<Vec<usize>>,
) {
    let heavy_count = children[u].iter().filter(|&&c| sub_count[c] >= 2).count();
    if in_pairs[u] {
        stem.push(u);
    }
    if heavy_count >= 2 {
        for &c in &children[u] {
            if sub_count[c] == 1 {
                collect_subtree_links(c, children, in_pairs, sub_count, stem);
            }
        }
        if !stem.is_empty() {
            branches.push(std::mem::take(stem));
        }
        for &c in &children[u] {
            if sub_count[c] >= 2 {
                let mut child_stem = vec![];
                collect_branches(c, children, in_pairs, sub_count, &mut child_stem, branches);
            }
        }
    } else {
        let mut heavy = None;
        for &c in &children[u] {
            if sub_count[c] >= 2 {
                heavy = Some(c);
            } else if sub_count[c] == 1 {
                collect_subtree_links(c, children, in_pairs, sub_count, stem);
            }
        }
        if let Some(c) = heavy {
            collect_branches(c, children, in_pairs, sub_count, stem, branches);
        } else if !stem.is_empty() {
            branches.push(std::mem::take(stem));
        }
    }
}

fn collect_subtree_links(
    u: usize,
    children: &[Vec<usize>],
    in_pairs: &[bool],
    sub_count: &[usize],
    out: &mut Vec<usize>,
) {
    if in_pairs[u] {
        out.push(u);
    }
    for &c in &children[u] {
        if sub_count[c] > 0 {
            collect_subtree_links(c, children, in_pairs, sub_count, out);
        }
    }
}

/// A robot prepared for lanes.
#[derive(Clone, Debug)]
pub(crate) struct Lanes {
    dof: usize,
    links: Vec<LaneLink>,
    /// Links whose ancestor chain has no actuated joints (`chain.is_empty()`): posed, bounded,
    /// and placed once per scratch buffer and kept constant across calls.
    static_links: Vec<usize>,
    /// Per-link static mask (`static_mask[i]` is true iff link `i` is in `static_links`).
    static_mask: Vec<bool>,
    /// Dynamic links that hold collision spheres or are ancestors of links with spheres.
    collision_links: Vec<usize>,
    /// Dynamic links not needed for collision (e.g. tool sites): posed only when a region is active.
    region_only_links: Vec<usize>,
    /// Per-link collision-dependency mask (`collision_mask[i]` is true iff link `i` is needed for
    /// collision checking).
    collision_mask: Vec<bool>,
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
    /// Kinematic bound hierarchy for multi-branch robots; `None` on single-chain robots.
    hierarchy: Option<PairHierarchy>,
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
    /// Per-leaf, per-mid and per-super conservative world AABBs (`None` when `hierarchy` is `None`).
    hierarchy: Option<Box<HierarchyState>>,
    #[cfg(test)]
    fk_evals: Vec<usize>,
    #[cfg(test)]
    placements: Vec<usize>,
    #[cfg(test)]
    stationary_world_checks: usize,
    #[cfg(test)]
    stationary_pair_checks: usize,
    #[cfg(test)]
    link_pair_checks: usize,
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
    moving_collision_links: Vec<usize>,
    moving_region_links: Vec<usize>,
    stationary_dynamic_links: Vec<usize>,
    moving_world_links: Vec<(usize, usize, usize, [f32; 4])>,
    stationary_world_links: Vec<(usize, usize, usize, [f32; 4])>,
    moving_pair_links: Vec<usize>,
    stationary_pair_links: Vec<usize>,
    active_pairs: Vec<(usize, usize, f32, f32)>,
    stationary_pairs: Vec<(usize, usize, f32, f32)>,
    moving_leaves: Vec<usize>,
    stationary_leaves: Vec<usize>,
    moving_mids: Vec<usize>,
    stationary_mids: Vec<usize>,
    moving_supers: Vec<usize>,
    stationary_supers: Vec<usize>,
    leaf_moves: Vec<bool>,
    mid_moves: Vec<bool>,
    super_moves: Vec<bool>,
    active_schedule: PairSchedule,
    stationary_schedule: PairSchedule,
    /// World index this cache's stationary-world thresholds apply to (`None` when uncached).
    world_key: Option<usize>,
    /// Largest finite world margin proven clear and smallest proven blocked.
    world_margins: MarginBounds,
    /// Largest finite self-collision `apart` margin proven clear and smallest proven blocked.
    apart_margins: MarginBounds,
}

impl HeldCache {
    /// Pre-sizes all partition scratch buffers once from `lanes`'s upper bounds so switching held
    /// masks makes zero heap allocations after lazy creation.
    fn for_lanes(lanes: &Lanes) -> Self {
        let (nl, np) = (lanes.links.len(), lanes.pairs.len());
        let (n_leaves, n_mids, n_supers, n_sp, n_mp, n_lp) = match &lanes.hierarchy {
            Some(h) => (
                h.leaves.len(),
                h.mids.len(),
                h.supers.len(),
                h.schedule.super_pairs.len(),
                h.schedule.mid_pairs.len(),
                h.schedule.leaf_pairs.len(),
            ),
            None => (0, 0, 0, 0, 0, 0),
        };
        let schedule = || PairSchedule {
            super_pairs: Vec::with_capacity(n_sp),
            mid_pairs: Vec::with_capacity(n_mp),
            leaf_pairs: Vec::with_capacity(n_lp),
            pairs: Vec::with_capacity(if n_lp > 0 { np } else { 0 }),
        };
        Self {
            active: false,
            held: Vec::with_capacity(lanes.dof),
            held_q: Vec::with_capacity(lanes.dof),
            moving_dofs: Vec::with_capacity(lanes.dof),
            link_moves: Vec::with_capacity(nl),
            moving_collision_links: Vec::with_capacity(nl),
            moving_region_links: Vec::with_capacity(nl),
            stationary_dynamic_links: Vec::with_capacity(nl),
            moving_world_links: Vec::with_capacity(lanes.world_links.len()),
            stationary_world_links: Vec::with_capacity(lanes.world_links.len()),
            moving_pair_links: Vec::with_capacity(lanes.pair_links.len()),
            stationary_pair_links: Vec::with_capacity(lanes.pair_links.len()),
            active_pairs: Vec::with_capacity(np),
            stationary_pairs: Vec::with_capacity(np),
            moving_leaves: Vec::with_capacity(n_leaves),
            stationary_leaves: Vec::with_capacity(n_leaves),
            moving_mids: Vec::with_capacity(n_mids),
            stationary_mids: Vec::with_capacity(n_mids),
            moving_supers: Vec::with_capacity(n_supers),
            stationary_supers: Vec::with_capacity(n_supers),
            leaf_moves: Vec::with_capacity(n_leaves),
            mid_moves: Vec::with_capacity(n_mids),
            super_moves: Vec::with_capacity(n_supers),
            active_schedule: schedule(),
            stationary_schedule: schedule(),
            world_key: None,
            world_margins: MarginBounds::default(),
            apart_margins: MarginBounds::default(),
        }
    }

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
        self.moving_collision_links.clear();
        self.moving_region_links.clear();
        self.stationary_dynamic_links.clear();
        for (i, link) in lanes.links.iter().enumerate() {
            let moves = link.parent.is_some_and(|p| self.link_moves[p])
                || link.joint.dof().is_some_and(|dof| !held[dof]);
            self.link_moves[i] = moves;
            if lanes.static_mask[i] {
                continue;
            }
            if moves {
                if lanes.collision_mask[i] {
                    self.moving_collision_links.push(i);
                } else {
                    self.moving_region_links.push(i);
                }
            } else {
                self.stationary_dynamic_links.push(i);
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
            } else if !lanes.static_mask[link] {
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
        if let Some(hier) = &lanes.hierarchy {
            self.moving_leaves.clear();
            self.stationary_leaves.clear();
            self.leaf_moves.clear();
            self.leaf_moves.resize(hier.leaves.len(), false);
            for (g, &(start, end)) in hier.leaves.iter().enumerate() {
                let moves = hier.leaf_links[start..end]
                    .iter()
                    .any(|&l| self.link_moves[l]);
                self.leaf_moves[g] = moves;
                if moves {
                    self.moving_leaves.push(g);
                } else {
                    self.stationary_leaves.push(g);
                }
            }
            self.moving_mids.clear();
            self.stationary_mids.clear();
            self.mid_moves.clear();
            self.mid_moves.resize(hier.mids.len(), false);
            for (m, &(start, end)) in hier.mids.iter().enumerate() {
                let moves = self.leaf_moves[start..end].iter().any(|&mv| mv);
                self.mid_moves[m] = moves;
                if moves {
                    self.moving_mids.push(m);
                } else {
                    self.stationary_mids.push(m);
                }
            }
            self.moving_supers.clear();
            self.stationary_supers.clear();
            self.super_moves.clear();
            self.super_moves.resize(hier.supers.len(), false);
            for (s, &(start, end)) in hier.supers.iter().enumerate() {
                let moves = self.mid_moves[start..end].iter().any(|&mv| mv);
                self.super_moves[s] = moves;
                if moves {
                    self.moving_supers.push(s);
                } else {
                    self.stationary_supers.push(s);
                }
            }
            hier.schedule.filter_into(
                &self.link_moves,
                &self.leaf_moves,
                &self.mid_moves,
                &self.super_moves,
                /* keep_active */ true,
                &mut self.active_schedule,
            );
            hier.schedule.filter_into(
                &self.link_moves,
                &self.leaf_moves,
                &self.mid_moves,
                &self.super_moves,
                /* keep_active */ false,
                &mut self.stationary_schedule,
            );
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
        self.state.link_pair_checks = 0;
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

    #[cfg(test)]
    pub(crate) fn link_pair_checks(&self) -> usize {
        self.state.link_pair_checks
    }
}

impl Lanes {
    pub(crate) fn new(robot: &Robot) -> Self {
        let links = robot
            .links
            .iter()
            .enumerate()
            .map(|(i, l)| {
                let (o, trans_vec) = (l.origin.rot, l.origin.trans);
                let identity_rot = o == Mat3::IDENTITY;
                let trans = Trans::from_vec(trans_vec);
                let joint = match l.joint {
                    JointKind::Fixed if identity_rot => Joint::FixedIdentity { trans },
                    JointKind::Fixed => Joint::Fixed { rot: o, trans },
                    JointKind::Revolute {
                        dof,
                        axis: a,
                        curve,
                    } if a.x.abs() < 1e-6 && a.y.abs() < 1e-6 && (a.z.abs() - 1.0).abs() < 1e-6 => {
                        Joint::RevoluteZ {
                            dof,
                            curve: curve.0,
                            unit_curve: curve.0 == [0.0, 1.0, 0.0, 0.0, 0.0],
                            trans,
                            origin: o,
                            negative: a.z < 0.0,
                            identity_origin: identity_rot,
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
                            trans: trans_vec,
                            fixed: o * outer,
                            cos: o * (Mat3::IDENTITY - outer),
                            sin: o * cross,
                        }
                    }
                    JointKind::Prismatic { dof, axis, curve } => Joint::Prismatic {
                        dof,
                        curve: curve.0,
                        rot: o,
                        trans: trans_vec,
                        axis: o * axis,
                    },
                };
                let b = robot.link_bounds[i];
                let bound_center =
                    (robot.sphere_ranges[i][1] > 0).then_some(Vec3::new(b[0], b[1], b[2]));
                LaneLink {
                    parent: l.parent,
                    joint,
                    bound_center,
                }
            })
            .collect();
        let nl = robot.links.len();
        let static_mask: Vec<bool> = robot.links.iter().map(|l| l.chain.is_empty()).collect();
        let static_links: Vec<usize> = static_mask
            .iter()
            .enumerate()
            .filter_map(|(i, &is_static)| is_static.then_some(i))
            .collect();
        let mut collision_mask: Vec<bool> = robot
            .sphere_ranges
            .iter()
            .map(|&[_, count]| count > 0)
            .collect();
        for i in (0..nl).rev() {
            if collision_mask[i]
                && let Some(p) = robot.links[i].parent
            {
                collision_mask[p] = true;
            }
        }
        let collision_links: Vec<usize> = (0..nl)
            .filter(|&i| !static_mask[i] && collision_mask[i])
            .collect();
        let region_only_links: Vec<usize> = (0..nl)
            .filter(|&i| !static_mask[i] && !collision_mask[i])
            .collect();
        let world_links: Vec<_> = robot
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
            .filter_map(|(i, used)| (used && !static_mask[i]).then_some(i))
            .collect();
        let hierarchy = PairHierarchy::build(robot, &pairs, &world_links);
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
            static_links,
            static_mask,
            collision_links,
            region_only_links,
            collision_mask,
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
            hierarchy,
            clusters: robot.link_clusters.clone(),
            cluster_ranges,
            has_clusters: robot.has_clusters,
            bounds: robot.link_bounds.clone(),
            level: Level::new(),
            work,
        }
    }

    #[cfg(test)]
    pub(crate) fn has_hierarchy(&self) -> bool {
        self.hierarchy.is_some()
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
        let hierarchy = self.hierarchy.as_ref().map(|h| {
            Box::new(HierarchyState {
                leaves: vec![LANE_AABB_ZERO; h.leaves.len()],
                mids: vec![LANE_AABB_ZERO; h.mids.len()],
                supers: vec![LANE_AABB_ZERO; h.supers.len()],
            })
        });
        let zero = [STORED_ZERO; 3];
        let mut state = LaneState {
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
            hierarchy,
            #[cfg(test)]
            fk_evals: vec![0; links],
            #[cfg(test)]
            placements: vec![0; links],
            #[cfg(test)]
            stationary_world_checks: 0,
            #[cfg(test)]
            stationary_pair_checks: 0,
            #[cfg(test)]
            link_pair_checks: 0,
        };
        // Precompute transforms, bounds, spheres and clusters once for static (`chain.is_empty()`)
        // links at the active SIMD level so per-call FK and placement never revisit them.
        fearless_simd::dispatch!(self.level, simd => {
            self.init_static_links(simd, &mut state);
        });
        #[cfg(test)]
        {
            state.fk_evals.fill(0);
            state.placements.fill(0);
        }
        LaneScratch { state, held: None }
    }

    #[inline(always)]
    fn init_static_links<S: Simd>(&self, simd: S, s: &mut LaneState) {
        self.pose_links::<S, false>(simd, &self.static_links, s);
        for &i in &self.static_links {
            self.bound_center(simd, i, s);
            self.place(simd, i, s);
            if self.has_clusters {
                self.place_clusters(simd, i, s);
            }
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

    /// Forward kinematics for link `i` from its parent and `s.q`. When `BOUND` is true, also
    /// computes `s.bound[i]` while `(rot, pos)` are still in registers so later checks avoid
    /// reloading the link's rotation matrix from memory.
    #[inline(always)]
    fn pose_link<S: Simd, const BOUND: bool>(&self, simd: S, i: usize, s: &mut LaneState) {
        #[cfg(test)]
        {
            s.fk_evals[i] += 1;
        }
        let link = &self.links[i];
        let (rot, pos) = match link.joint {
            Joint::FixedIdentity { trans } => match link.parent {
                None => (
                    M3::splat(simd, Mat3::IDENTITY),
                    V3::splat(simd, trans.as_vec()),
                ),
                Some(p) => {
                    let (pr, pp) = (M3::load(simd, &s.rot[p]), V3::load(simd, &s.pos[p]));
                    (pr, trans.add_rotated(&pr, pp))
                }
            },
            Joint::Fixed { rot, trans } => match link.parent {
                None => (M3::splat(simd, rot), V3::splat(simd, trans.as_vec())),
                Some(p) => {
                    let (pr, pp) = (M3::load(simd, &s.rot[p]), V3::load(simd, &s.pos[p]));
                    (pr.times_matrix(rot), trans.add_rotated(&pr, pp))
                }
            },
            Joint::RevoluteZ {
                dof,
                curve,
                unit_curve,
                trans,
                origin,
                negative,
                identity_origin,
            } => {
                let raw = load(simd, &s.q[dof]);
                let angle = if unit_curve { raw } else { horner(&curve, raw) };
                let (sn, cs) = sin_cos(angle);
                let sn = if negative { -sn } else { sn };
                let (turned, pos) = match link.parent {
                    None => (M3::splat(simd, origin), V3::splat(simd, trans.as_vec())),
                    Some(p) => {
                        let (pr, pp) = (M3::load(simd, &s.rot[p]), V3::load(simd, &s.pos[p]));
                        let turned = if identity_origin {
                            pr
                        } else {
                            pr.times_matrix(origin)
                        };
                        (turned, trans.add_rotated(&pr, pp))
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
                ..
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
        if BOUND && let Some(bc) = link.bound_center {
            s.bound[i] = rot.times(bc).add(pos).store();
        }
    }

    /// Runs [`Lanes::pose_link`] over `links` out of line, re-entering the caller's SIMD level
    /// once per `(S, BOUND)` instead of duplicating the five-variant joint FK loop into every
    /// `pose`, `pose_moving`, `prepare_held` and `init_static_links` call site.
    #[inline(never)]
    fn pose_links<S: Simd, const BOUND: bool>(&self, simd: S, links: &[usize], s: &mut LaneState) {
        if links.is_empty() {
            return;
        }
        simd.vectorize(
            #[inline(always)]
            || {
                for &i in links {
                    self.pose_link::<S, BOUND>(simd, i, s);
                }
            },
        );
    }

    /// Loads up to eight configurations (`[k, dof]`) into lanes, repeating the last into unused
    /// lanes, and runs forward kinematics on dynamic links (`with_region` also poses non-collision
    /// links such as tool sites); sphere centres follow per link (`place`). Without `LOAD`, poses
    /// the configurations already in the lanes, and `q` is unread.
    #[inline(always)]
    fn pose<S: Simd, const LOAD: bool>(
        &self,
        simd: S,
        q: &[f32],
        with_region: bool,
        s: &mut LaneScratch,
    ) {
        if let Some(cache) = &mut s.held {
            cache.active = false;
        }
        let state = &mut s.state;
        state.placed.copy_from_slice(&self.static_mask);
        if self.has_clusters {
            state.clusters_placed.copy_from_slice(&self.static_mask);
            state.cluster_spheres_placed.fill(false);
        }
        if LOAD {
            let n = self.dof;
            let k = q.len() / n;
            debug_assert!(
                (1..=LANES).contains(&k) && q.len() == k * n,
                "lanes load 1 to {LANES} whole configurations, not {} values for {n} joints",
                q.len()
            );
            if k == LANES {
                for j in 0..n {
                    state.q[j] = Stored([
                        q[j],
                        q[n + j],
                        q[2 * n + j],
                        q[3 * n + j],
                        q[4 * n + j],
                        q[5 * n + j],
                        q[6 * n + j],
                        q[7 * n + j],
                    ]);
                }
            } else {
                for j in 0..n {
                    state.q[j] = Stored(std::array::from_fn(|l| q[l.min(k - 1) * n + j]));
                }
            }
        }
        if self.hierarchy.is_some() {
            state.bounded.fill(true);
            self.pose_links::<S, true>(simd, &self.collision_links, state);
        } else {
            state.bounded.copy_from_slice(&self.static_mask);
            self.pose_links::<S, false>(simd, &self.collision_links, state);
        }
        if with_region {
            self.pose_links::<S, false>(simd, &self.region_only_links, state);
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
        let cache = s
            .held
            .get_or_insert_with(|| Box::new(HeldCache::for_lanes(self)));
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
        state.placed.copy_from_slice(&self.static_mask);
        if self.has_clusters {
            state.clusters_placed.copy_from_slice(&self.static_mask);
            state.cluster_spheres_placed.fill(false);
        }
        if let Some(hier) = &self.hierarchy {
            state.bounded.fill(true);
            self.pose_links::<S, true>(simd, &cache.stationary_dynamic_links, state);
            update_hierarchy_bounds_subset(
                simd,
                hier,
                &cache.stationary_leaves,
                &cache.stationary_mids,
                &cache.stationary_supers,
                state,
            );
        } else {
            state.bounded.copy_from_slice(&self.static_mask);
            self.pose_links::<S, false>(simd, &cache.stationary_dynamic_links, state);
            for &link in &cache.stationary_pair_links {
                self.bound_center(simd, link, state);
            }
        }
        cache.active = true;
        cache.apart_margins.reset();
        cache.world_key = world_key;
        cache.world_margins.reset();
    }

    /// Loads only moving joints of `q` into `state.q` and runs forward kinematics only for moving
    /// dynamic links, leaving stationary transforms, bounds and spheres cached in `state`.
    #[inline(always)]
    fn pose_moving<S: Simd>(
        &self,
        simd: S,
        q: &[f32],
        with_region: bool,
        state: &mut LaneState,
        cache: &HeldCache,
    ) {
        let n = self.dof;
        let k = q.len() / n;
        debug_assert!(
            (1..=LANES).contains(&k) && q.len() == k * n,
            "lanes load 1 to {LANES} whole configurations, not {} values for {n} joints",
            q.len()
        );
        for &link in &cache.moving_collision_links {
            state.placed[link] = false;
            if self.hierarchy.is_none() {
                state.bounded[link] = false;
            }
            if self.has_clusters {
                state.clusters_placed[link] = false;
                let (first, count) = self.cluster_ranges[link];
                for c in first..first + count {
                    state.cluster_spheres_placed[c] = false;
                }
            }
        }
        if k == LANES {
            for &j in &cache.moving_dofs {
                state.q[j] = Stored([
                    q[j],
                    q[n + j],
                    q[2 * n + j],
                    q[3 * n + j],
                    q[4 * n + j],
                    q[5 * n + j],
                    q[6 * n + j],
                    q[7 * n + j],
                ]);
            }
        } else {
            for &j in &cache.moving_dofs {
                state.q[j] = Stored(std::array::from_fn(|l| q[l.min(k - 1) * n + j]));
            }
        }
        if self.hierarchy.is_some() {
            self.pose_links::<S, true>(simd, &cache.moving_collision_links, state);
        } else {
            self.pose_links::<S, false>(simd, &cache.moving_collision_links, state);
        }
        if with_region {
            self.pose_links::<S, false>(simd, &cache.moving_region_links, state);
        }
    }

    /// World and self clearance of up to eight configurations ([`Lanes::clearance`]).
    pub(crate) fn clearance_at(
        &self,
        level: Level,
        world: &CpuWorld,
        q: &[f32],
        out: &mut [[f32; 2]],
        s: &mut LaneScratch,
    ) {
        self.clearance_outlined(level, world, Some(q), out, s);
    }

    /// Dispatches [`Lanes::clearance`] once at `level` so `CpuBackend::clearances`, IK and unit
    /// tests share one instantiation per SIMD level.
    #[inline(never)]
    fn clearance_outlined(
        &self,
        level: Level,
        world: &CpuWorld,
        q: Option<&[f32]>,
        out: &mut [[f32; 2]],
        s: &mut LaneScratch,
    ) {
        fearless_simd::dispatch!(level, simd => {
            self.clearance(simd, world, q, out, s)
        });
    }

    /// World and self clearance of up to eight configurations (`[k, dof]`, `k = out.len()`), or
    /// without `q` of those posed, as `cpu::collision` computes them with no margins.
    #[inline(always)]
    fn clearance<S: Simd>(
        &self,
        simd: S,
        world: &CpuWorld,
        q: Option<&[f32]>,
        out: &mut [[f32; 2]],
        s: &mut LaneScratch,
    ) {
        if let Some(q) = q {
            self.pose::<_, true>(simd, q, /* with_region */ false, s);
        }
        let s = &mut s.state;
        let zero = F::splat(simd, 0.0);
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
        let smin = if let Some(hier) = &self.hierarchy {
            self.self_clearance_hierarchy(simd, hier, s)
        } else if self.has_clusters {
            self.self_clearance_clustered(simd, s)
        } else {
            for &link in &self.pair_links {
                self.bound_center(simd, link, s);
            }
            let mut smin = far;
            for &pair in &self.pairs {
                smin = self.link_pair_clearance(simd, pair, smin, s);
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

    /// Dispatches [`Lanes::keeps_with_outlined`] once per `APART` variant at `level` so unit tests
    /// do not re-instantiate `keeps_with` across every test function and SIMD level.
    #[cfg(test)]
    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "test dispatch wrapper for `keeps_with`"
    )]
    pub(crate) fn test_keeps(
        &self,
        level: Level,
        world: &CpuWorld,
        q: &[f32],
        margin: [f32; LANES],
        apart: [f32; LANES],
        region: Option<&Region>,
        s: &mut LaneScratch,
    ) -> bool {
        if apart.iter().any(|&a| a > 0.0) {
            fearless_simd::dispatch!(level, simd => {
                self.keeps_with_outlined::<_, true>(simd, world, q, margin, apart, region, s)
            })
        } else {
            fearless_simd::dispatch!(level, simd => {
                self.keeps_with_outlined::<_, false>(simd, world, q, margin, apart, region, s)
            })
        }
    }

    /// Dispatches [`Lanes::prepare_held`] followed by [`Lanes::keeps_held_with`] once per `APART`
    /// variant at `level` for unit tests.
    #[cfg(test)]
    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "test dispatch wrapper for `prepare_held` + `keeps_held_with`"
    )]
    fn test_keeps_held(
        &self,
        level: Level,
        world_key: Option<usize>,
        held: &[bool],
        world: &CpuWorld,
        q: &[f32],
        margin: [f32; LANES],
        apart: [f32; LANES],
        region: Option<&Region>,
        s: &mut LaneScratch,
    ) -> bool {
        if apart.iter().any(|&a| a > 0.0) {
            fearless_simd::dispatch!(level, simd => {
                self.prepare_held(simd, world_key, held, &q[..self.dof], s);
                self.keeps_held_with::<_, true>(simd, world, q, margin, apart, region, s)
            })
        } else {
            fearless_simd::dispatch!(level, simd => {
                self.prepare_held(simd, world_key, held, &q[..self.dof], s);
                self.keeps_held_with::<_, false>(simd, world, q, margin, apart, region, s)
            })
        }
    }

    /// Out-of-line entry to [`Lanes::keeps_with`] for non-finite `keeps_held_with` fallbacks and
    /// unit tests so `keeps_held_with` does not inline a second full copy of `keeps_with`.
    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "out-of-line SIMD entry matching `keeps_with`"
    )]
    fn keeps_with_outlined<S: Simd, const APART: bool>(
        &self,
        simd: S,
        world: &CpuWorld,
        q: &[f32],
        margin: [f32; LANES],
        apart: [f32; LANES],
        region: Option<&Region>,
        s: &mut LaneScratch,
    ) -> bool {
        simd.vectorize(
            #[inline(always)]
            || self.keeps_with::<S, APART>(simd, world, q, margin, apart, region, s),
        )
    }

    /// Out-of-line entry to [`Lanes::world_keep`] for stationary held-cache misses and non-finite
    /// hierarchical-world fallbacks.
    #[inline(never)]
    fn world_keep_outlined<S: Simd>(
        &self,
        simd: S,
        world: &CpuWorld,
        links: &[(usize, usize, usize, [f32; 4])],
        margin: [f32; LANES],
        s: &mut LaneState,
    ) -> bool {
        simd.vectorize(
            #[inline(always)]
            || self.world_keep(simd, world, links, F::simd_from(simd, margin), s),
        )
    }

    /// Out-of-line entry to [`Lanes::pairs_keep`] for stationary held-cache misses and non-finite
    /// hierarchical-self fallbacks.
    #[inline(never)]
    fn pairs_keep_outlined<S: Simd, const APART: bool>(
        &self,
        simd: S,
        pair_links: &[usize],
        pairs: &[(usize, usize, f32, f32)],
        apart: [f32; LANES],
        s: &mut LaneState,
    ) -> bool {
        simd.vectorize(
            #[inline(always)]
            || self.pairs_keep::<S, APART>(simd, pair_links, pairs, F::simd_from(simd, apart), s),
        )
    }

    /// Whether all of up to eight configurations (`[k, dof]`) keep `region`'s constraints, if any,
    /// and `margin[lane]` from the world, and are free of self-collision; with `APART`, pairs of
    /// links must also keep `apart[lane]` between their spheres, self-collision buffers included.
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
        self.pose::<_, true>(simd, q, region.is_some(), s);
        if let Some(region) = region
            && !inside(simd, region, &s.state)
        {
            return false;
        }
        let state = &mut s.state;
        if let Some(hier) = &self.hierarchy
            && world.primitives.len() >= HIERARCHY_WORLD_MIN_PRIMITIVES
            && !world.primitive_touch.has_guards()
        {
            return self.check_hierarchy_world::<S, APART>(
                simd,
                hier,
                world,
                &self.world_links,
                &hier.all_supers,
                None,
                &hier.schedule,
                margin,
                apart,
                state,
            );
        }
        if !self.world_links.is_empty()
            && !self.world_keep(
                simd,
                world,
                &self.world_links,
                F::simd_from(simd, margin),
                state,
            )
        {
            return false;
        }
        if let Some(hier) = &self.hierarchy {
            if hier.schedule.pairs.is_empty() {
                return true;
            }
            self.update_all_hierarchy_bounds(simd, hier, state);
            return self.schedule_keeps::<S, APART>(simd, &hier.schedule, apart, state);
        }
        self.pairs.is_empty()
            || self.pairs_keep::<S, APART>(
                simd,
                &self.pair_links,
                &self.pairs,
                F::simd_from(simd, apart),
                state,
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
            return self.keeps_with_outlined::<S, APART>(simd, world, q, margin, apart, region, s);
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
                let clear = self.world_keep_outlined(
                    simd,
                    world,
                    &cache.stationary_world_links,
                    [m_max; LANES],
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
                let clear = if self.hierarchy.is_some() {
                    self.schedule_keeps::<S, APART>(
                        simd,
                        &cache.stationary_schedule,
                        [a_max; LANES],
                        state,
                    )
                } else {
                    self.pairs_keep_outlined::<S, APART>(
                        simd,
                        &[],
                        &cache.stationary_pairs,
                        [a_max; LANES],
                        state,
                    )
                };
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
        self.pose_moving(simd, q, region.is_some(), state, cache);
        if let Some(region) = region
            && !inside(simd, region, state)
        {
            return false;
        }
        if let Some(hier) = &self.hierarchy
            && world.primitives.len() >= HIERARCHY_WORLD_MIN_PRIMITIVES
            && !world.primitive_touch.has_guards()
        {
            return self.check_hierarchy_world::<S, APART>(
                simd,
                hier,
                world,
                &cache.moving_world_links,
                &cache.moving_supers,
                Some(MovingGroups {
                    leaves: &cache.moving_leaves,
                    mids: &cache.moving_mids,
                    supers: &cache.moving_supers,
                    link_moves: &cache.link_moves,
                }),
                &cache.active_schedule,
                margin,
                apart,
                state,
            );
        }
        if !cache.moving_world_links.is_empty()
            && !self.world_keep(
                simd,
                world,
                &cache.moving_world_links,
                F::simd_from(simd, margin),
                state,
            )
        {
            return false;
        }
        if let Some(hier) = &self.hierarchy {
            if cache.active_schedule.pairs.is_empty() {
                return true;
            }
            update_hierarchy_bounds_subset(
                simd,
                hier,
                &cache.moving_leaves,
                &cache.moving_mids,
                &cache.moving_supers,
                state,
            );
            return self.schedule_keeps::<S, APART>(simd, &cache.active_schedule, apart, state);
        }
        cache.active_pairs.is_empty()
            || self.pairs_keep::<S, APART>(
                simd,
                &cache.moving_pair_links,
                &cache.active_pairs,
                F::simd_from(simd, apart),
                state,
            )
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
        for &pair in pairs {
            if !self.link_pair_keeps::<S, APART>(simd, pair, apart, s) {
                return false;
            }
        }
        true
    }

    /// Single-link-pair self-collision check (unclustered links).
    #[inline(always)]
    fn link_pair_keeps<S: Simd, const APART: bool>(
        &self,
        simd: S,
        (a, b, reach, reach_sq): (usize, usize, f32, f32),
        apart: F<S>,
        s: &mut LaneState,
    ) -> bool {
        #[cfg(test)]
        {
            s.link_pair_checks += 1;
        }
        let (ca, cb) = (V3::load(simd, &s.bound[a]), V3::load(simd, &s.bound[b]));
        let gap = ca.sub(cb).length_squared();
        let near = if APART {
            let reach = apart + reach;
            gap.simd_lt(reach * reach)
        } else {
            gap.simd_lt(F::splat(simd, reach_sq))
        };
        if !near.any_true() {
            return true;
        }
        let no_hit = F::splat(simd, 0.0).simd_lt(F::splat(simd, 0.0));
        let bb_r = self.bounds[b][3];
        self.place(simd, a, s);
        let (first_a, end_a) = self.link_spheres[a];
        let (first_b, end_b) = self.link_spheres[b];
        let mut b_ready = false;
        for i in first_a..end_a {
            let ci = V3::load(simd, &s.centers[i]);
            let ri = self.self_radius[i];
            // Out of reach of link b's bounding sphere, out of reach of its spheres; a hair wide,
            // so it never rules out what the exact test would not.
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
        true
    }

    /// Single-link-pair self-collision check (clustered links). Unsplit link pairs delegate
    /// directly to [`Lanes::link_pair_keeps`].
    #[inline(always)]
    fn link_pair_keeps_clustered<S: Simd, const APART: bool>(
        &self,
        simd: S,
        pair: (usize, usize, f32, f32),
        apart: F<S>,
        s: &mut LaneState,
    ) -> bool {
        let (a, b, reach, reach_sq) = pair;
        let (ca_base, nca) = self.cluster_ranges[a];
        let (cb_base, ncb) = self.cluster_ranges[b];
        if nca == 1 && ncb == 1 {
            return self.link_pair_keeps::<S, APART>(simd, pair, apart, s);
        }
        #[cfg(test)]
        {
            s.link_pair_checks += 1;
        }
        let (ca, cb) = (V3::load(simd, &s.bound[a]), V3::load(simd, &s.bound[b]));
        let gap = ca.sub(cb).length_squared();
        let near = if APART {
            let reach = apart + reach;
            gap.simd_lt(reach * reach)
        } else {
            gap.simd_lt(F::splat(simd, reach_sq))
        };
        if !near.any_true() {
            return true;
        }
        let no_hit = F::splat(simd, 0.0).simd_lt(F::splat(simd, 0.0));
        let (ba, bb) = (self.bounds[a], self.bounds[b]);
        let (first_a, end_a) = self.link_spheres[a];
        let (first_b, end_b) = self.link_spheres[b];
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
        true
    }

    /// Single-link-pair self-clearance update (unclustered links).
    #[inline(always)]
    fn link_pair_clearance<S: Simd>(
        &self,
        simd: S,
        (a, b, rsum, _): (usize, usize, f32, f32),
        smin: F<S>,
        s: &mut LaneState,
    ) -> F<S> {
        #[cfg(test)]
        {
            s.link_pair_checks += 1;
        }
        let zero = F::splat(simd, 0.0);
        let slack = F::splat(simd, 1e-5);
        let far = F::splat(simd, FAR);
        let ca = V3::load(simd, &s.bound[a]);
        let cb = V3::load(simd, &s.bound[b]);
        let gap = ca.sub(cb).length() - rsum;
        let near = gap.simd_le(zero);
        if !near.any_true() {
            return smin.min(gap);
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
        smin.min(near.select(pair_min, gap))
    }

    /// Single-link-pair self-clearance update (clustered links). Unsplit link pairs delegate
    /// directly to [`Lanes::link_pair_clearance`].
    #[inline(always)]
    fn link_pair_clearance_clustered<S: Simd>(
        &self,
        simd: S,
        pair: (usize, usize, f32, f32),
        smin: F<S>,
        s: &mut LaneState,
    ) -> F<S> {
        let (a, b, rsum, _) = pair;
        let (ca_base, nca) = self.cluster_ranges[a];
        let (cb_base, ncb) = self.cluster_ranges[b];
        if nca == 1 && ncb == 1 {
            return self.link_pair_clearance(simd, pair, smin, s);
        }
        #[cfg(test)]
        {
            s.link_pair_checks += 1;
        }
        let zero = F::splat(simd, 0.0);
        let slack = F::splat(simd, 1e-5);
        let far = F::splat(simd, FAR);
        let ca = V3::load(simd, &s.bound[a]);
        let cb = V3::load(simd, &s.bound[b]);
        let gap = ca.sub(cb).length() - rsum;
        let near = gap.simd_le(zero);
        if !near.any_true() {
            return smin.min(gap);
        }
        let (ba, bb) = (self.bounds[a], self.bounds[b]);
        let (first_a, end_a) = self.link_spheres[a];
        let (first_b, end_b) = self.link_spheres[b];
        let mut pair_min = far;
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
                    let s_gap = ci.sub(cb_c).length() - (ri + cb_r);
                    let cut = smin.min(pair_min) + slack;
                    if !(near & s_gap.simd_le(cut)).any_true() {
                        continue;
                    }
                    for j in b_start..b_end {
                        let d = ci.sub(V3::load(simd, &s.centers[j]));
                        pair_min = pair_min.min(d.length() - (ri + self.self_radius[j]));
                    }
                }
            }
        }
        smin.min(near.select(pair_min, gap))
    }

    /// Orchestrates hierarchical world and self-collision checks in cluttered worlds
    /// (`>= HIERARCHY_WORLD_MIN_PRIMITIVES`), delegating each SIMD phase to its own out-of-line
    /// kernel so world pruning and self schedules are instantiated once per SIMD level rather than
    /// duplicated across every caller and `APART` variant.
    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "shared cluttered-world coordinator for whole-robot and held-joint checks"
    )]
    fn check_hierarchy_world<S: Simd, const APART: bool>(
        &self,
        simd: S,
        hier: &PairHierarchy,
        world: &CpuWorld,
        world_links: &[(usize, usize, usize, [f32; 4])],
        world_supers: &[usize],
        subset: Option<MovingGroups<'_>>,
        schedule: &PairSchedule,
        margin: [f32; LANES],
        apart: [f32; LANES],
        s: &mut LaneState,
    ) -> bool {
        let moving_only = match subset {
            Some(g) => {
                update_hierarchy_bounds_subset(simd, hier, g.leaves, g.mids, g.supers, s);
                Some(g.link_moves)
            }
            None => {
                self.update_all_hierarchy_bounds(simd, hier, s);
                None
            }
        };
        if !world_links.is_empty()
            && !self.world_keep_hierarchy(
                simd,
                hier,
                world,
                world_links,
                world_supers,
                moving_only,
                margin,
                s,
            )
        {
            return false;
        }
        schedule.pairs.is_empty() || self.schedule_keeps::<S, APART>(simd, schedule, apart, s)
    }

    /// Top-down hierarchical world primitive pruning using already-computed group AABBs, out of
    /// line and independent of `APART` so it is instantiated once per SIMD level.
    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "out-of-line SIMD world pruning shared by unheld and held cluttered checks"
    )]
    fn world_keep_hierarchy<S: Simd>(
        &self,
        simd: S,
        hier: &PairHierarchy,
        world: &CpuWorld,
        world_links: &[(usize, usize, usize, [f32; 4])],
        world_supers: &[usize],
        moving_only: Option<&[bool]>,
        margin_arr: [f32; LANES],
        s: &mut LaneState,
    ) -> bool {
        if !margin_arr.iter().all(|m| m.is_finite()) {
            return self.world_keep_outlined(simd, world, world_links, margin_arr, s);
        }
        simd.vectorize(
            #[inline(always)]
            || {
                let margin = F::simd_from(simd, margin_arr);
                let pad = margin.max(F::splat(simd, 0.0)) * RADIUS_PAD_SCALE + RADIUS_PAD_MIN;
                let h = s.hierarchy.take().expect("hierarchy scratch");
                let mut ok = true;
                'arms: for &sg in world_supers.iter().rev() {
                    if !hier.super_has_world[sg] {
                        continue;
                    }
                    let (m_start, m_end) = hier.supers[sg];
                    let s_box = h.supers[sg].load(simd);
                    for (j, (o, &(obs_min, obs_max))) in
                        world.primitives.iter().zip(&world.aabbs).enumerate()
                    {
                        let o_box = (V3::splat(simd, obs_min), V3::splat(simd, obs_max));
                        if aabb_separated::<S, true>(s_box, o_box, pad) {
                            continue;
                        }
                        for m in (m_start..m_end).rev() {
                            if !hier.mid_has_world[m]
                                || (m_end - m_start > 1
                                    && aabb_separated::<S, true>(h.mids[m].load(simd), o_box, pad))
                            {
                                continue;
                            }
                            let (l_start, l_end) = hier.mids[m];
                            for g in (l_start..l_end).rev() {
                                let (w_start, w_end) = hier.leaf_world_ranges[g];
                                if w_start == w_end
                                    || (l_end - l_start > 1
                                        && aabb_separated::<S, true>(
                                            h.leaves[g].load(simd),
                                            o_box,
                                            pad,
                                        ))
                                {
                                    continue;
                                }
                                for &(link, first, end, b) in &hier.leaf_world_links[w_start..w_end]
                                {
                                    if moving_only.is_some_and(|mv| !mv[link])
                                        || world.primitive_touch.contains(j, link)
                                    {
                                        continue;
                                    }
                                    let bc = V3::load(simd, &s.bound[link]);
                                    if !within(o, bc, margin + b[3]).any_true() {
                                        continue;
                                    }
                                    self.place(simd, link, s);
                                    for i in first..end {
                                        if within(
                                            o,
                                            V3::load(simd, &s.centers[i]),
                                            margin + self.radius[i],
                                        )
                                        .any_true()
                                        {
                                            ok = false;
                                            break 'arms;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                s.hierarchy = Some(h);
                ok && (world.grids.is_empty()
                    || self.grids_keep(simd, world, world_links, margin, s))
            },
        )
    }

    /// Fused bottom-up update of all leaf, mid and super eight-lane AABBs from `s.bound` (already
    /// computed in registers during `pose`), folding child AABBs into parent AABBs in registers
    /// with outward-rounded endpoints. Shared out of line across world, self and clearance passes.
    #[inline(never)]
    fn update_all_hierarchy_bounds<S: Simd>(
        &self,
        simd: S,
        hier: &PairHierarchy,
        s: &mut LaneState,
    ) {
        simd.vectorize(
            #[inline(always)]
            || {
                let h_box = s.hierarchy.as_deref_mut().expect("hierarchy scratch");
                for (sg, &(m_start, m_end)) in hier.supers.iter().enumerate() {
                    let mut s_lo = V3::splat(simd, Vec3::ZERO);
                    let mut s_hi = V3::splat(simd, Vec3::ZERO);
                    for m in m_start..m_end {
                        let (l_start, l_end) = hier.mids[m];
                        let mut m_lo = V3::splat(simd, Vec3::ZERO);
                        let mut m_hi = V3::splat(simd, Vec3::ZERO);
                        for g in l_start..l_end {
                            let (start, end) = hier.leaves[g];
                            let l0 = hier.leaf_links[start];
                            let (mut lo, mut hi) = outward_bounds(
                                simd,
                                V3::load(simd, &s.bound[l0]),
                                F::splat(simd, hier.r_pad[l0]),
                            );
                            for &l in &hier.leaf_links[start + 1..end] {
                                let (l_lo, l_hi) = outward_bounds(
                                    simd,
                                    V3::load(simd, &s.bound[l]),
                                    F::splat(simd, hier.r_pad[l]),
                                );
                                lo = lo.min(l_lo);
                                hi = hi.max(l_hi);
                            }
                            h_box.leaves[g] = LaneAabb {
                                min: lo.store(),
                                max: hi.store(),
                            };
                            if g == l_start {
                                m_lo = lo;
                                m_hi = hi;
                            } else {
                                m_lo = m_lo.min(lo);
                                m_hi = m_hi.max(hi);
                            }
                        }
                        h_box.mids[m] = LaneAabb {
                            min: m_lo.store(),
                            max: m_hi.store(),
                        };
                        if m == m_start {
                            s_lo = m_lo;
                            s_hi = m_hi;
                        } else {
                            s_lo = s_lo.min(m_lo);
                            s_hi = s_hi.max(m_hi);
                        }
                    }
                    h_box.supers[sg] = LaneAabb {
                        min: s_lo.store(),
                        max: s_hi.store(),
                    };
                }
            },
        );
    }

    /// Evaluates `schedule` for boolean self-collision, dispatching once to the unclustered or
    /// clustered out-of-line kernel (or flat fallback on non-finite `apart`).
    #[inline(always)]
    fn schedule_keeps<S: Simd, const APART: bool>(
        &self,
        simd: S,
        schedule: &PairSchedule,
        apart: [f32; LANES],
        s: &mut LaneState,
    ) -> bool {
        if APART && !apart.iter().all(|a| a.is_finite()) {
            return self.pairs_keep_outlined::<S, APART>(simd, &[], &schedule.pairs, apart, s);
        }
        if self.has_clusters {
            self.schedule_keeps_clustered::<S, APART>(simd, schedule, apart, s)
        } else {
            self.schedule_keeps_unclustered::<S, APART>(simd, schedule, apart, s)
        }
    }

    /// Out-of-line hierarchical self-collision traversal for unclustered robots, shared across
    /// unheld, held, stationary and cluttered-world callers.
    #[inline(never)]
    fn schedule_keeps_unclustered<S: Simd, const APART: bool>(
        &self,
        simd: S,
        schedule: &PairSchedule,
        apart: [f32; LANES],
        s: &mut LaneState,
    ) -> bool {
        simd.vectorize(
            #[inline(always)]
            || self.schedule_keeps_with::<S, APART, false>(simd, schedule, apart, s),
        )
    }

    /// Out-of-line hierarchical self-collision traversal for clustered robots, kept out of line so
    /// unclustered callers never instantiate `link_pair_keeps_clustered`.
    #[inline(never)]
    fn schedule_keeps_clustered<S: Simd, const APART: bool>(
        &self,
        simd: S,
        schedule: &PairSchedule,
        apart: [f32; LANES],
        s: &mut LaneState,
    ) -> bool {
        simd.vectorize(
            #[inline(always)]
            || self.schedule_keeps_with::<S, APART, true>(simd, schedule, apart, s),
        )
    }

    /// Shared three-level schedule traversal for boolean self-collision, iterating inter-branch
    /// and tip groups first (`.rev()`).
    #[inline(always)]
    fn schedule_keeps_with<S: Simd, const APART: bool, const CLUSTERED: bool>(
        &self,
        simd: S,
        schedule: &PairSchedule,
        apart_arr: [f32; LANES],
        s: &mut LaneState,
    ) -> bool {
        let apart = F::simd_from(simd, apart_arr);
        let zero = F::splat(simd, 0.0);
        let pad = if APART {
            apart.max(zero) * RADIUS_PAD_SCALE + RADIUS_PAD_MIN
        } else {
            zero
        };
        let h = s.hierarchy.take().expect("hierarchy scratch");
        let mut ok = true;
        'outer: for sp in schedule.super_pairs.iter().rev() {
            if sp.check_bound
                && aabb_separated::<S, APART>(
                    h.supers[sp.sa].load(simd),
                    h.supers[sp.sb].load(simd),
                    pad,
                )
            {
                continue;
            }
            for mp in schedule.mid_pairs[sp.mid_pair_start..sp.mid_pair_end]
                .iter()
                .rev()
            {
                if mp.check_bound
                    && aabb_separated::<S, APART>(
                        h.mids[mp.ma].load(simd),
                        h.mids[mp.mb].load(simd),
                        pad,
                    )
                {
                    continue;
                }
                for lp in schedule.leaf_pairs[mp.leaf_pair_start..mp.leaf_pair_end]
                    .iter()
                    .rev()
                {
                    if lp.check_bound
                        && aabb_separated::<S, APART>(
                            h.leaves[lp.ga].load(simd),
                            h.leaves[lp.gb].load(simd),
                            pad,
                        )
                    {
                        continue;
                    }
                    for &pair in &schedule.pairs[lp.pair_start..lp.pair_end] {
                        let clear = if CLUSTERED {
                            self.link_pair_keeps_clustered::<S, APART>(simd, pair, apart, s)
                        } else {
                            self.link_pair_keeps::<S, APART>(simd, pair, apart, s)
                        };
                        if !clear {
                            ok = false;
                            break 'outer;
                        }
                    }
                }
            }
        }
        s.hierarchy = Some(h);
        ok
    }

    /// Hierarchical self-clearance pass for multi-branch robots: intra-branch pairs tighten `smin`
    /// first so separated inter-branch, mid and leaf groups whose AABB lower bound exceeds `smin`
    /// are pruned without altering any lane's exact clearance.
    #[inline(never)]
    fn self_clearance_hierarchy<S: Simd>(
        &self,
        simd: S,
        hier: &PairHierarchy,
        s: &mut LaneState,
    ) -> F<S> {
        self.update_all_hierarchy_bounds(simd, hier, s);
        if self.has_clusters {
            return self.self_clearance_hierarchy_clustered(simd, hier, s);
        }
        simd.vectorize(
            #[inline(always)]
            || self.self_clearance_hierarchy_with::<S, false>(simd, hier, s),
        )
    }

    /// Clustered twin of [`Lanes::self_clearance_hierarchy`], kept out of line so unclustered
    /// clearance stays compact.
    #[inline(never)]
    fn self_clearance_hierarchy_clustered<S: Simd>(
        &self,
        simd: S,
        hier: &PairHierarchy,
        s: &mut LaneState,
    ) -> F<S> {
        simd.vectorize(
            #[inline(always)]
            || self.self_clearance_hierarchy_with::<S, true>(simd, hier, s),
        )
    }

    /// Shared three-level schedule traversal for self-clearance, selecting the clustered or
    /// unclustered leaf check at compile time via `CLUSTERED`.
    #[inline(always)]
    fn self_clearance_hierarchy_with<S: Simd, const CLUSTERED: bool>(
        &self,
        simd: S,
        hier: &PairHierarchy,
        s: &mut LaneState,
    ) -> F<S> {
        let h = s.hierarchy.take().expect("hierarchy scratch");
        let mut smin = F::splat(simd, FAR);
        for sp in &hier.schedule.super_pairs {
            if sp.check_bound
                && aabb_beyond(
                    simd,
                    h.supers[sp.sa].load(simd),
                    h.supers[sp.sb].load(simd),
                    smin,
                )
            {
                continue;
            }
            for mp in &hier.schedule.mid_pairs[sp.mid_pair_start..sp.mid_pair_end] {
                if mp.check_bound
                    && aabb_beyond(
                        simd,
                        h.mids[mp.ma].load(simd),
                        h.mids[mp.mb].load(simd),
                        smin,
                    )
                {
                    continue;
                }
                for lp in &hier.schedule.leaf_pairs[mp.leaf_pair_start..mp.leaf_pair_end] {
                    if lp.check_bound
                        && aabb_beyond(
                            simd,
                            h.leaves[lp.ga].load(simd),
                            h.leaves[lp.gb].load(simd),
                            smin,
                        )
                    {
                        continue;
                    }
                    for &pair in &hier.schedule.pairs[lp.pair_start..lp.pair_end] {
                        smin = if CLUSTERED {
                            self.link_pair_clearance_clustered(simd, pair, smin, s)
                        } else {
                            self.link_pair_clearance(simd, pair, smin, s)
                        };
                    }
                }
            }
        }
        s.hierarchy = Some(h);
        smin
    }

    /// `clearance`'s self-collision pass for robots where at least one link spans multiple spatial
    /// clusters (`> CLUSTER_MIN` spheres), chosen once on `self.has_clusters`: a robot without
    /// clusters places no cluster bounds and runs its own loop, a twin kept for speed, as
    /// `cpu::self_collision_clustered` says.
    #[inline(never)]
    fn self_clearance_clustered<S: Simd>(&self, simd: S, s: &mut LaneState) -> F<S> {
        simd.vectorize(
            #[inline(always)]
            || {
                let far = F::splat(simd, FAR);
                for &link in &self.pair_links {
                    self.bound_center(simd, link, s);
                }
                let mut smin = far;
                for &pair in &self.pairs {
                    smin = self.link_pair_clearance_clustered(simd, pair, smin, s);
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
    #[inline(never)]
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
                for &pair in pairs {
                    if !self.link_pair_keeps_clustered::<S, APART>(simd, pair, apart, s) {
                        return false;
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
                        let raw = grid_gap(&g.bounds, bc, b[3]);
                        let gap = raw - shift;
                        let near = if shift < 0.0 {
                            raw.simd_le(zero) | gap.simd_le(zero)
                        } else {
                            gap.simd_le(zero)
                        };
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
                            grid_gap(&g.bounds, bc, b[3]).simd_le(F::splat(simd, 0.0))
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

/// Outward-rounded eight-lane AABB endpoints `[c - r, c + r]` guaranteed to enclose the exact
/// real interval `[c - r, c + r]` and absorb `rot * bound_center + pos` vs
/// `rot * sphere_center + pos` placement rounding at any finite coordinate scale.
#[inline(always)]
fn outward_bounds<S: Simd>(simd: S, c: V3<S>, r: F<S>) -> (V3<S>, V3<S>) {
    let scale = c.x.abs().max(c.y.abs()).max(c.z.abs()) + r;
    let r_out = r + (scale * F::splat(simd, OUTWARD_ULP_SCALE) + F::splat(simd, f32::MIN_POSITIVE));
    let lo = V3 {
        x: c.x - r_out,
        y: c.y - r_out,
        z: c.z - r_out,
    };
    let hi = V3 {
        x: c.x + r_out,
        y: c.y + r_out,
        z: c.z + r_out,
    };
    (lo, hi)
}

/// Recomputes conservative outward-rounded world AABBs for the requested subset of kinematic leaf,
/// mid and branch (super) groups from their links' already-placed world bounding spheres. Out of
/// line so held setup, sparse self checks and cluttered world checks share one instantiation per
/// SIMD level.
#[inline(never)]
fn update_hierarchy_bounds_subset<S: Simd>(
    simd: S,
    hier: &PairHierarchy,
    leaves: &[usize],
    mids: &[usize],
    supers: &[usize],
    s: &mut LaneState,
) {
    if leaves.is_empty() && mids.is_empty() && supers.is_empty() {
        return;
    }
    simd.vectorize(
        #[inline(always)]
        || {
            let h = s.hierarchy.as_deref_mut().expect("hierarchy scratch");
            for &g in leaves {
                let (start, end) = hier.leaves[g];
                let l0 = hier.leaf_links[start];
                let (mut lo, mut hi) = outward_bounds(
                    simd,
                    V3::load(simd, &s.bound[l0]),
                    F::splat(simd, hier.r_pad[l0]),
                );
                for &l in &hier.leaf_links[start + 1..end] {
                    let (l_lo, l_hi) = outward_bounds(
                        simd,
                        V3::load(simd, &s.bound[l]),
                        F::splat(simd, hier.r_pad[l]),
                    );
                    lo = lo.min(l_lo);
                    hi = hi.max(l_hi);
                }
                h.leaves[g] = LaneAabb::from_v3(lo, hi);
            }
            union_aabbs(simd, &h.leaves, &hier.mids, mids, &mut h.mids);
            union_aabbs(simd, &h.mids, &hier.supers, supers, &mut h.supers);
        },
    );
}

#[inline(always)]
fn union_aabbs<S: Simd>(
    simd: S,
    children: &[LaneAabb],
    ranges: &[(usize, usize)],
    indices: &[usize],
    dst: &mut [LaneAabb],
) {
    for &idx in indices {
        let (start, end) = ranges[idx];
        if end - start <= 1 {
            dst[idx] = children[start];
            continue;
        }
        let (mut lo, mut hi) = children[start].load(simd);
        for c in &children[start + 1..end] {
            let (c_lo, c_hi) = c.load(simd);
            lo = lo.min(c_lo);
            hi = hi.max(c_hi);
        }
        dst[idx] = LaneAabb::from_v3(lo, hi);
    }
}

/// Whether two outward-rounded group AABBs are separated by more than `pad`
/// (`margin.max(0) * RADIUS_PAD_SCALE + RADIUS_PAD_MIN` when `APART`) on every lane (conservative:
/// a `true` answer proves no sphere pair across the two groups can violate `margin`).
///
/// With `APART`, comparing `min_b - max_a > pad` instead of `max_a + pad < min_b` is exact by
/// Sterbenz's lemma whenever endpoints sit close together at large coordinates, while
/// `RADIUS_PAD_SCALE` dominates the `<= 0.5 ulp` rounding of non-Sterbenz subtractions.
#[inline(always)]
fn aabb_separated<S: Simd, const APART: bool>(
    (min_a, max_a): (V3<S>, V3<S>),
    (min_b, max_b): (V3<S>, V3<S>),
    pad: F<S>,
) -> bool {
    if APART {
        ((min_b.x - max_a.x).simd_gt(pad)
            | (min_a.x - max_b.x).simd_gt(pad)
            | (min_b.y - max_a.y).simd_gt(pad)
            | (min_a.y - max_b.y).simd_gt(pad)
            | (min_b.z - max_a.z).simd_gt(pad)
            | (min_a.z - max_b.z).simd_gt(pad))
        .all_true()
    } else {
        (max_a.x.simd_lt(min_b.x)
            | max_b.x.simd_lt(min_a.x)
            | max_a.y.simd_lt(min_b.y)
            | max_b.y.simd_lt(min_a.y)
            | max_a.z.simd_lt(min_b.z)
            | max_b.z.simd_lt(min_a.z))
        .all_true()
    }
}

/// Whether the conservative AABB lower-bound distance between two outward-rounded groups strictly
/// exceeds `max(smin, 0)` on every lane, proving no link pair across the groups can lower `smin`.
#[inline(always)]
fn aabb_beyond<S: Simd>(
    simd: S,
    (min_a, max_a): (V3<S>, V3<S>),
    (min_b, max_b): (V3<S>, V3<S>),
    smin: F<S>,
) -> bool {
    let zero = F::splat(simd, 0.0);
    let dx = (min_a.x - max_b.x).max(min_b.x - max_a.x).max(zero);
    let dy = (min_a.y - max_b.y).max(min_b.y - max_a.y).max(zero);
    let dz = (min_a.z - max_b.z).max(min_b.z - max_a.z).max(zero);
    let d2 = dx * dx + dy * dy + dz * dz;
    let cap = F::splat(simd, 1e6);
    let lim =
        smin.max(zero).min(cap) * F::splat(simd, BEYOND_PAD_SCALE) + F::splat(simd, BEYOND_PAD_MIN);
    (smin.simd_lt(cap) & d2.simd_gt(lim * lim)).all_true()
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

/// Working memory for [`Lanes::cost_at`]: its lanes, each link's collision wrench (force, and
/// moment about the world's origin), a moving link's zero between calls because the pass down the
/// tree zeroes each as it reads it, and the gradient by joint.
pub(crate) struct CostLanes {
    lanes: LaneScratch,
    /// The axis of each link that turns, in its own frame. Here rather than in `Lanes`, whose
    /// searches never read it.
    axes: Vec<Vec3>,
    force: Vec<[Stored; 3]>,
    moment: Vec<[Stored; 3]>,
    gradient: Vec<Stored>,
    /// Room for the indices of the link pairs near each other in some lane.
    near: Vec<usize>,
}

/// The collision cost and its gradient, eight configurations at a time: `cpu::collision`'s without
/// clearances. Every sphere adds to a lane only where that lane's own bounds reach it, so a lane's
/// cost and gradient are the same to the bit whichever configurations fill the others.
impl Lanes {
    /// With `held` joints, whose values every configuration priced with this memory must share, the
    /// links that move with no other joint are posed here, once, and what they alone cost is left
    /// out.
    pub(crate) fn cost_scratch(&self, robot: &Robot, held: &[(usize, f32)]) -> CostLanes {
        let mut lanes = self.scratch();
        if !held.is_empty() {
            let (mut mask, mut q) = (vec![false; self.dof], vec![0.0; self.dof]);
            for &(j, at) in held {
                (mask[j], q[j]) = (true, at);
            }
            fearless_simd::dispatch!(self.level, simd => {
                self.prepare_held(simd, /* world_key */ None, &mask, &q, &mut lanes)
            });
        }
        let zero = [STORED_ZERO; 3];
        CostLanes {
            lanes,
            axes: robot
                .links
                .iter()
                .map(|l| match l.joint {
                    JointKind::Revolute { axis, .. } => axis,
                    JointKind::Fixed | JointKind::Prismatic { .. } => Vec3::ZERO,
                })
                .collect(),
            force: vec![zero; self.links.len()],
            moment: vec![zero; self.links.len()],
            gradient: vec![STORED_ZERO; self.dof],
            near: vec![0; self.pairs.len()],
        }
    }

    /// The collision cost at `w`'s weights and margins (neither margin negative) of up to eight
    /// configurations (`[k, dof]`, `k = cost.len()`), as `cpu::collision` sums it, and with
    /// `GRADIENT` its gradient into `gradient` (`[k, dof]`, unread without). Dispatched once.
    pub(crate) fn cost_at<const GRADIENT: bool>(
        &self,
        world: &CpuWorld,
        w: &CollisionWeights,
        q: &[f32],
        cost: &mut [f32],
        gradient: &mut [f32],
        s: &mut CostLanes,
    ) {
        fearless_simd::dispatch!(self.level, simd => {
            self.cost::<_, GRADIENT>(simd, world, w, q, cost, gradient, s)
        });
    }

    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "`cost_at`'s inputs and the SIMD level it dispatched to"
    )]
    fn cost<S: Simd, const GRADIENT: bool>(
        &self,
        simd: S,
        world: &CpuWorld,
        w: &CollisionWeights,
        q: &[f32],
        cost: &mut [f32],
        gradient: &mut [f32],
        s: &mut CostLanes,
    ) {
        let held = s.lanes.held.take();
        let parts = match &held {
            None => {
                self.pose::<_, true>(simd, q, /* with_region */ false, &mut s.lanes);
                self.parts()
            }
            Some(held) => {
                let state = &mut s.lanes.state;
                self.pose_moving(simd, q, /* with_region */ false, state, held);
                Parts {
                    world_links: &held.moving_world_links,
                    pair_links: &held.moving_pair_links,
                    pairs: &held.active_pairs,
                }
            }
        };
        let sum = self.cost_posed::<S, GRADIENT>(simd, parts, world, w, s);
        s.lanes.held = held;
        let lanes: [f32; LANES] = sum.cost.into();
        cost.copy_from_slice(&lanes[..cost.len()]);
        if !GRADIENT {
            return;
        }
        if !sum.touched {
            gradient.fill(0.0);
            return;
        }
        for (l, row) in gradient.chunks_exact_mut(self.dof).enumerate() {
            for (g, lanes) in row.iter_mut().zip(&s.gradient) {
                *g = lanes.0[l];
            }
        }
    }

    fn parts(&self) -> Parts<'_> {
        Parts {
            world_links: &self.world_links,
            pair_links: &self.pair_links,
            pairs: &self.pairs,
        }
    }

    /// `cost` of `parts` in the configurations posed; with `GRADIENT`, where any lane is `touched`,
    /// the gradient in `s.gradient`.
    #[inline(always)]
    fn cost_posed<S: Simd, const GRADIENT: bool>(
        &self,
        simd: S,
        parts: Parts<'_>,
        world: &CpuWorld,
        w: &CollisionWeights,
        s: &mut CostLanes,
    ) -> Sum<S> {
        debug_assert!(
            w.margin >= 0.0 && w.self_margin >= 0.0,
            "the lanes compare squared distances, which a negative margin has no part in"
        );
        let mut sum = Sum {
            cost: F::splat(simd, 0.0),
            touched: false,
        };
        if world.primitive_touch.has_guards() {
            self.primitives_cost::<S, GRADIENT, true>(simd, parts, world, w, &mut sum, s);
        } else {
            self.primitives_cost::<S, GRADIENT, false>(simd, parts, world, w, &mut sum, s);
        }
        if !world.grids.is_empty() {
            self.grids_cost::<S, GRADIENT>(simd, parts, world, w, &mut sum, s);
        }
        for &link in parts.pair_links {
            self.bound_center(simd, link, &mut s.lanes.state);
        }
        // The near pairs first, then their cost: in one loop, the centres its test reads were
        // spilled for the cost's sake at every pair, near or not.
        let bound = &s.lanes.state.bound[..self.links.len()];
        let indices = &mut s.near[..parts.pairs.len()];
        let mut near = 0;
        for (i, &(a, b, rsum, _)) in parts.pairs.iter().enumerate() {
            let apart = V3::load(simd, &bound[a]).sub(V3::load(simd, &bound[b]));
            let reach = w.self_margin + rsum;
            if apart.length_squared().simd_lt(reach * reach).any_true() {
                indices[near] = i;
                near += 1;
            }
        }
        for i in 0..near {
            let pair = parts.pairs[s.near[i]];
            self.link_pair_cost::<S, GRADIENT>(simd, pair, w, &mut sum, s);
        }
        if GRADIENT && sum.touched {
            self.wrenches_to_joints(simd, s);
        }
        sum
    }

    /// The world's primitives' part of `cost`, with `GUARDED` for worlds whose touches hold some
    /// links to a clearance of their own (`cpu::primitive_run_guarded`).
    #[inline(always)]
    fn primitives_cost<S: Simd, const GRADIENT: bool, const GUARDED: bool>(
        &self,
        simd: S,
        parts: Parts<'_>,
        world: &CpuWorld,
        w: &CollisionWeights,
        sum: &mut Sum<S>,
        s: &mut CostLanes,
    ) {
        let state = &mut s.lanes.state;
        for &(link, first, end, b) in parts.world_links {
            let bc = self.bound_center(simd, link, state);
            let mut wrench = Wrench::zero(simd);
            let mut hit = false;
            for (j, (o, bound)) in world.primitives.iter().zip(&world.bounds).enumerate() {
                if world.primitive_touch.contains(j, link) {
                    continue;
                }
                let (shift, margin) = if GUARDED {
                    guarded_margin(world.primitive_touch.guard(j, link), w.margin)
                } else {
                    (0.0, w.margin)
                };
                let reach = margin + b[3] + shift;
                let r = (reach + bound.radius).max(0.0);
                let around = bc
                    .sub(V3::splat(simd, bound.center))
                    .length_squared()
                    .simd_lt(r * r);
                if !around.any_true() {
                    continue;
                }
                let near = around & nearer::<S, GUARDED>(o, bc, reach);
                if !near.any_true() {
                    continue;
                }
                self.place(simd, link, state);
                for i in first..end {
                    let c = V3::load(simd, &state.centers[i]);
                    let reach = margin + self.radius[i] + shift;
                    let close = near & nearer::<S, GUARDED>(o, c, reach);
                    if !close.any_true() {
                        continue;
                    }
                    hit = true;
                    let (d, g) = distance_and_gradient(o, c);
                    let pen = close.select(F::splat(simd, reach) - d, F::splat(simd, 0.0));
                    sum.add::<GRADIENT>(pen, w.world, c, g, &mut wrench);
                }
            }
            if GRADIENT && hit {
                sum.touched = true;
                wrench.add_to(
                    simd,
                    link,
                    /* negated */ false,
                    &mut s.force,
                    &mut s.moment,
                );
            }
        }
    }

    /// The world's distance grids' part of `cost`: a lane's spheres are looked up one at a time,
    /// where the grid's box is within their margin.
    #[inline(always)]
    fn grids_cost<S: Simd, const GRADIENT: bool>(
        &self,
        simd: S,
        parts: Parts<'_>,
        world: &CpuWorld,
        w: &CollisionWeights,
        sum: &mut Sum<S>,
        s: &mut CostLanes,
    ) {
        let state = &mut s.lanes.state;
        let guards = world.grid_touch.has_guards();
        for &(link, first, end, b) in parts.world_links {
            let bc = self.bound_center(simd, link, state);
            let mut wrench = Wrench::zero(simd);
            let mut hit = false;
            for (j, g) in world.grids.iter().enumerate() {
                if world.grid_touch.contains(j, link) {
                    continue;
                }
                let (shift, margin) = if guards {
                    guarded_margin(world.grid_touch.guard(j, link), w.margin)
                } else {
                    (0.0, w.margin)
                };
                // The gap to the grid's box is no less than zero inside it, where only the
                // values tell how deep a point is: a negative guard cannot be read off it.
                let gate = (margin + shift).max(0.0);
                let near = grid_gap(&g.bounds, bc, b[3]).simd_le(gate);
                if !near.any_true() {
                    continue;
                }
                self.place(simd, link, state);
                for i in first..end {
                    let c = V3::load(simd, &state.centers[i]);
                    let close = near & grid_gap(&g.bounds, c, self.radius[i]).simd_le(gate);
                    if !close.any_true() {
                        continue;
                    }
                    let (d, gradient) = grid_values_and_gradients(g, c, close);
                    let pen = F::splat(simd, margin + self.radius[i] + shift) - d;
                    let close = close & pen.simd_gt(0.0);
                    if !close.any_true() {
                        continue;
                    }
                    hit = true;
                    let pen = close.select(pen, F::splat(simd, 0.0));
                    sum.add::<GRADIENT>(pen, w.world, c, gradient, &mut wrench);
                }
            }
            if GRADIENT && hit {
                sum.touched = true;
                wrench.add_to(
                    simd,
                    link,
                    /* negated */ false,
                    &mut s.force,
                    &mut s.moment,
                );
            }
        }
    }

    /// A link pair's part of `cost`. A sphere pair's two forces are equal and opposite along the
    /// line through both centres, so about one origin their moments are too, and the pair of links
    /// adds one wrench up: `b` takes it, and `a` its negative.
    #[inline(always)]
    fn link_pair_cost<S: Simd, const GRADIENT: bool>(
        &self,
        simd: S,
        (a, b, rsum, _): (usize, usize, f32, f32),
        w: &CollisionWeights,
        sum: &mut Sum<S>,
        s: &mut CostLanes,
    ) {
        let state = &mut s.lanes.state;
        let (ca, cb) = (
            V3::load(simd, &state.bound[a]),
            V3::load(simd, &state.bound[b]),
        );
        let reach = w.self_margin + rsum;
        let near = ca.sub(cb).length_squared().simd_lt(reach * reach);
        let mut wrench = Wrench::zero(simd);
        let mut hit = false;
        // Where the centres coincide, `a`'s sphere is pushed along x from `b`'s if `a` comes first
        // in the robot's order, as `cpu::collision` pushes the first link of a pair.
        let apart = if a < b { 1.0 } else { -1.0 };
        let ((ca_base, nca), (cb_base, ncb)) = (self.cluster_ranges[a], self.cluster_ranges[b]);
        let ((first_a, end_a), (first_b, end_b)) = (self.link_spheres[a], self.link_spheres[b]);
        if nca > 1 {
            self.place_clusters(simd, a, state);
        }
        if ncb > 1 {
            self.place_clusters(simd, b, state);
        }
        for ca_i in 0..nca.max(1) {
            let (near, ca_c, ca_r) = if nca > 1 {
                let (c, r) = (
                    V3::load(simd, &state.cluster_centers[ca_base + ca_i]),
                    self.clusters[ca_base + ca_i][3],
                );
                let reach = w.self_margin + r + self.bounds[b][3];
                let near = near & c.sub(cb).length_squared().simd_lt(reach * reach);
                if !near.any_true() {
                    continue;
                }
                (near, c, r)
            } else {
                (near, ca, self.bounds[a][3])
            };
            let (start_a, stop_a) = cluster(first_a, end_a, nca, ca_i);
            for cb_i in 0..ncb.max(1) {
                let (near, cb_c, cb_r) = if ncb > 1 {
                    let (c, r) = (
                        V3::load(simd, &state.cluster_centers[cb_base + cb_i]),
                        self.clusters[cb_base + cb_i][3],
                    );
                    let reach = w.self_margin + ca_r + r;
                    let near = near & ca_c.sub(c).length_squared().simd_lt(reach * reach);
                    if !near.any_true() {
                        continue;
                    }
                    (near, c, r)
                } else {
                    (near, cb, self.bounds[b][3])
                };
                let (start_b, stop_b) = cluster(first_b, end_b, ncb, cb_i);
                if nca > 1 {
                    self.place_cluster(simd, a, (ca_base + ca_i, start_a, stop_a), state);
                } else {
                    self.place(simd, a, state);
                }
                let mut placed = false;
                for i in start_a..stop_a {
                    let ci = V3::load(simd, &state.centers[i]);
                    let ri = w.self_margin + self.self_radius[i];
                    let reach = (ri + cb_r).max(0.0);
                    let near = near & ci.sub(cb_c).length_squared().simd_lt(reach * reach);
                    if !near.any_true() {
                        continue;
                    }
                    if !placed {
                        placed = true;
                        if ncb > 1 {
                            self.place_cluster(simd, b, (cb_base + cb_i, start_b, stop_b), state);
                        } else {
                            self.place(simd, b, state);
                        }
                    }
                    let mut force = V3::splat(simd, Vec3::ZERO);
                    let mut pushed = false;
                    for j in start_b..stop_b {
                        let reach = (ri + self.self_radius[j]).max(0.0);
                        let d = ci.sub(V3::load(simd, &state.centers[j]));
                        let d2 = d.length_squared();
                        let close = near & d2.simd_lt(reach * reach);
                        if !close.any_true() {
                            continue;
                        }
                        pushed = true;
                        let dist = d2.sqrt();
                        let zero = F::splat(simd, 0.0);
                        let pen = close.select(F::splat(simd, reach) - dist, zero);
                        sum.cost += pen * pen * w.self_collision;
                        if GRADIENT {
                            let apart_at = dist.simd_gt(1e-9);
                            let push = pen * (2.0 * w.self_collision);
                            let per = apart_at.select(push / dist, zero);
                            force = force.add(d.scale(per));
                            force.x += apart_at.select(zero, push * apart);
                        }
                    }
                    if GRADIENT && pushed {
                        hit = true;
                        wrench.force = wrench.force.add(force);
                        wrench.moment = wrench.moment.add(ci.cross(force));
                    }
                }
            }
        }
        if GRADIENT && hit {
            sum.touched = true;
            wrench.add_to(
                simd,
                a,
                /* negated */ true,
                &mut s.force,
                &mut s.moment,
            );
            wrench.add_to(
                simd,
                b,
                /* negated */ false,
                &mut s.force,
                &mut s.moment,
            );
        }
    }

    /// How link `i`'s joint, if it moves, moves the links below it in the configurations posed: the
    /// actuated joint that drives it, whether it slides, and the world axis it slides along or
    /// turns about, times its rate per unit of that joint's motion.
    #[inline(always)]
    fn joint_motion<S: Simd>(
        &self,
        simd: S,
        i: usize,
        axes: &[Vec3],
        state: &LaneState,
    ) -> Option<(usize, bool, V3<S>)> {
        let link = &self.links[i];
        match link.joint {
            Joint::Fixed { .. } | Joint::FixedIdentity { .. } => None,
            Joint::RevoluteZ {
                dof,
                ref curve,
                unit_curve,
                negative,
                ..
            } => {
                let axis = V3::load(simd, &state.rot[i][2]);
                let sign = if negative { -1.0 } else { 1.0 };
                let axis = match (unit_curve, negative) {
                    (true, false) => axis,
                    (true, true) => axis.scale(F::splat(simd, sign)),
                    (false, _) => axis.scale(slope(curve, load(simd, &state.q[dof])) * sign),
                };
                Some((dof, false, axis))
            }
            Joint::Revolute { dof, ref curve, .. } => {
                let axis = M3::load(simd, &state.rot[i]).times(axes[i]);
                Some((
                    dof,
                    false,
                    axis.scale(slope(curve, load(simd, &state.q[dof]))),
                ))
            }
            Joint::Prismatic {
                dof,
                ref curve,
                axis,
                ..
            } => {
                let axis = match link.parent {
                    None => V3::splat(simd, axis),
                    Some(p) => M3::load(simd, &state.rot[p]).times(axis),
                };
                Some((
                    dof,
                    true,
                    axis.scale(slope(curve, load(simd, &state.q[dof]))),
                ))
            }
        }
    }

    /// Each link's wrench to the joints at and above it, leaves first, left zero for the next call.
    #[inline(always)]
    fn wrenches_to_joints<S: Simd>(&self, simd: S, s: &mut CostLanes) {
        s.gradient.fill(STORED_ZERO);
        let state = &s.lanes.state;
        for &i in self.collision_links.iter().rev() {
            let link = &self.links[i];
            let force = V3::load(simd, &s.force[i]);
            let moment = V3::load(simd, &s.moment[i]);
            s.force[i] = [STORED_ZERO; 3];
            s.moment[i] = [STORED_ZERO; 3];
            if let Some((dof, slides, axis)) = self.joint_motion(simd, i, &s.axes, state) {
                let part = if slides {
                    axis.dot_lanes(force)
                } else {
                    axis.dot_lanes(moment.sub(V3::load(simd, &state.pos[i]).cross(force)))
                };
                s.gradient[dof] = store(load(simd, &s.gradient[dof]) + part);
            }
            if let Some(p) = link.parent
                && !self.static_mask[p]
            {
                s.force[p] = V3::load(simd, &s.force[p]).add(force).store();
                s.moment[p] = V3::load(simd, &s.moment[p]).add(moment).store();
            }
        }
    }
}

/// What a cost goes over: the whole robot (`Lanes::parts`), or with joints held what moves.
#[derive(Clone, Copy)]
struct Parts<'a> {
    world_links: &'a [(usize, usize, usize, [f32; 4])],
    pair_links: &'a [usize],
    pairs: &'a [(usize, usize, f32, f32)],
}

/// A call's cost so far, and whether any lane has a force to pass down the tree.
struct Sum<S: Simd> {
    cost: F<S>,
    touched: bool,
}

impl<S: Simd> Sum<S> {
    /// A sphere at `c` pushed `pen` deep (zero in the lanes it is clear in) along `g`, at weight
    /// `weight`.
    #[inline(always)]
    fn add<const GRADIENT: bool>(
        &mut self,
        pen: F<S>,
        weight: f32,
        c: V3<S>,
        g: V3<S>,
        wrench: &mut Wrench<S>,
    ) {
        self.cost += pen * pen * weight;
        if GRADIENT {
            let force = g.scale(pen * (-2.0 * weight));
            wrench.force = wrench.force.add(force);
            wrench.moment = wrench.moment.add(c.cross(force));
        }
    }
}

/// A force and its moment about the world's origin.
struct Wrench<S: Simd> {
    force: V3<S>,
    moment: V3<S>,
}

impl<S: Simd> Wrench<S> {
    #[inline(always)]
    fn zero(simd: S) -> Self {
        let zero = V3::splat(simd, Vec3::ZERO);
        Self {
            force: zero,
            moment: zero,
        }
    }

    #[inline(always)]
    fn add_to(
        &self,
        simd: S,
        link: usize,
        negated: bool,
        force: &mut [[Stored; 3]],
        moment: &mut [[Stored; 3]],
    ) {
        for (sums, part) in [(force, self.force), (moment, self.moment)] {
            let sum = V3::load(simd, &sums[link]);
            sums[link] = if negated {
                sum.sub(part)
            } else {
                sum.add(part)
            }
            .store();
        }
    }
}

/// How far a guard of `guard` shifts a link's clearance from an obstacle, and the margin it then
/// keeps, as `cpu::primitive_run_guarded` takes them.
#[inline(always)]
fn guarded_margin(guard: Option<f32>, margin: f32) -> (f32, f32) {
    match guard {
        None => (0.0, margin),
        Some(c) if c <= 0.0 => (c, 0.0),
        Some(c) => (c, margin),
    }
}

/// Spheres of cluster `i` of a link of `count` clusters and spheres `first..end`.
#[inline(always)]
fn cluster(first: usize, end: usize, count: usize, i: usize) -> (usize, usize) {
    if count > 1 {
        let start = first + i * CLUSTER_SIZE;
        (start, (start + CLUSTER_SIZE).min(end))
    } else {
        (first, end)
    }
}

/// The lanes where `p` is nearer `o` than `r`, which only with `GUARDED` may be below zero.
#[inline(always)]
fn nearer<S: Simd, const GUARDED: bool>(
    o: &Prepared,
    p: V3<S>,
    r: f32,
) -> fearless_simd::mask32x8<S> {
    let reach = F::splat(p.x.simd, r);
    if GUARDED {
        distance(o, p).simd_lt(reach)
    } else {
        within(o, p, reach)
    }
}

/// `curve`'s slope at `x` in every lane (`Curve::value_and_slope`).
#[inline(always)]
fn slope<S: Simd>(c: &[f32; 5], x: F<S>) -> F<S> {
    x * (x * (x * (4.0 * c[4]) + 3.0 * c[3]) + 2.0 * c[2]) + c[1]
}

/// `v / len`, or `otherwise` where `v` has no direction.
#[inline(always)]
fn direction<S: Simd>(v: V3<S>, len: F<S>, otherwise: Vec3) -> V3<S> {
    let simd = len.simd;
    let some = len.simd_gt(1e-9);
    V3 {
        x: some.select(v.x / len, F::splat(simd, otherwise.x)),
        y: some.select(v.y / len, F::splat(simd, otherwise.y)),
        z: some.select(v.z / len, F::splat(simd, otherwise.z)),
    }
}

/// `distance`, and its gradient at `p` (`cpu::obstacle_distance`).
#[inline(always)]
fn distance_and_gradient<S: Simd>(o: &Prepared, p: V3<S>) -> (F<S>, V3<S>) {
    let simd = p.x.simd;
    let (zero, one) = (F::splat(simd, 0.0), F::splat(simd, 1.0));
    match *o {
        Prepared::Cuboid {
            rot,
            center,
            half,
            upright,
        } => {
            let l = if upright {
                p.into_upright_frame(&rot, center)
            } else {
                p.into_frame(&rot, center)
            };
            let (qx, qy, qz) = (l.x.abs() - half.x, l.y.abs() - half.y, l.z.abs() - half.z);
            let v = V3 {
                x: qx.max(zero),
                y: qy.max(zero),
                z: qz.max(zero),
            };
            let len = v.length();
            let outside = len.simd_gt(zero);
            let deepest_x = qx.simd_ge(qy) & qx.simd_ge(qz);
            let deepest_y = qy.simd_ge(qz) & !deepest_x;
            let deepest_z = !(deepest_x | deepest_y);
            // The gradient by the magnitudes of the point's coordinates, then by the coordinates.
            let m = V3 {
                x: outside.select(v.x / len, deepest_x.select(one, zero)),
                y: outside.select(v.y / len, deepest_y.select(one, zero)),
                z: outside.select(v.z / len, deepest_z.select(one, zero)),
            };
            let g = V3 {
                x: l.x.simd_ge(zero).select(m.x, -m.x),
                y: l.y.simd_ge(zero).select(m.y, -m.y),
                z: l.z.simd_ge(zero).select(m.z, -m.z),
            };
            let world = if upright {
                V3 {
                    x: g.x * rot.x_axis.x + g.y * rot.y_axis.x,
                    y: g.x * rot.x_axis.y + g.y * rot.y_axis.y,
                    z: g.z,
                }
            } else {
                out_of_frame(&rot, g)
            };
            (outside.select(len, qx.max(qy).max(qz)), world)
        }
        Prepared::Sphere { center, radius } => {
            let v = p.sub(V3::splat(simd, center));
            let len = v.length();
            (len - radius, direction(v, len, Vec3::Z))
        }
        Prepared::Cylinder {
            rot,
            center,
            radius,
            half_height,
        } => {
            let l = p.into_frame(&rot, center);
            let rho = (l.x * l.x + l.y * l.y).sqrt();
            let radial = direction(V3 { z: zero, ..l }, rho, Vec3::X);
            let axial = l.z.simd_ge(zero).select(one, -one);
            let (dr, dz) = (rho - radius, l.z.abs() - half_height);
            let corner = (dr * dr + dz * dz).sqrt();
            let past_both = dr.simd_gt(zero) & dz.simd_gt(zero);
            let side = dr.simd_ge(dz);
            // How much of the gradient is radial, and how much along the axis.
            let along_r = past_both.select(dr / corner, side.select(one, zero));
            let along_z = past_both.select(dz / corner, side.select(zero, one));
            let g = V3 {
                x: radial.x * along_r,
                y: radial.y * along_r,
                z: axial * along_z,
            };
            (past_both.select(corner, dr.max(dz)), out_of_frame(&rot, g))
        }
        Prepared::Capsule {
            rot,
            center,
            radius,
            half_length,
        } => {
            let l = p.into_frame(&rot, center);
            let h = F::splat(simd, half_length);
            let v = V3 {
                z: l.z - l.z.max(-h).min(h),
                ..l
            };
            let len = v.length();
            (len - radius, out_of_frame(&rot, direction(v, len, Vec3::X)))
        }
    }
}

/// `r * v` for a constant rotation `r`.
#[inline(always)]
fn out_of_frame<S: Simd>(r: &Mat3, v: V3<S>) -> V3<S> {
    V3 {
        x: v.x * r.x_axis.x + v.y * r.y_axis.x + v.z * r.z_axis.x,
        y: v.x * r.x_axis.y + v.y * r.y_axis.y + v.z * r.z_axis.y,
        z: v.x * r.x_axis.z + v.y * r.y_axis.z + v.z * r.z_axis.z,
    }
}

/// The values and gradients of `g` at `p` (`world::sdf_distance`) in the lanes of `at`; zero in
/// the others.
#[inline(always)]
fn grid_values_and_gradients<S: Simd>(
    g: &PlacedGrid,
    p: V3<S>,
    at: fearless_simd::mask32x8<S>,
) -> (F<S>, V3<S>) {
    let (x, y, z): ([f32; LANES], [f32; LANES], [f32; LANES]) =
        (p.x.into(), p.y.into(), p.z.into());
    let at: [i32; LANES] = at.into();
    let mut out = [[0.0f32; LANES]; 4];
    for l in 0..LANES {
        if at[l] != 0 {
            let (d, v) = world::sdf_distance(g.rot, g.center, &g.grid, Vec3::new(x[l], y[l], z[l]));
            (out[0][l], out[1][l], out[2][l], out[3][l]) = (d, v.x, v.y, v.z);
        }
    }
    let simd = p.x.simd;
    let gradient = V3 {
        x: F::simd_from(simd, out[1]),
        y: F::simd_from(simd, out[2]),
        z: F::simd_from(simd, out[3]),
    };
    (F::simd_from(simd, out[0]), gradient)
}

/// Working memory for [`Lanes::ik_at`]: what the push needs, then the step's system, a row for each
/// of a targeted hand's position and rotation errors: its Jacobian (`[rows, dof]`), its damped
/// normal matrix factored (`Lanes::ik_step` says how the hands share it), a right-hand side, the
/// step, and the push's part in the hands' row spaces.
pub(crate) struct IkLanes {
    cost: CostLanes,
    /// Whether the hands' rows make one system (`Robot::hands_share_joints`).
    one_system: bool,
    /// Whether that stacked system solves in primal joint space (`cpu::use_primal_stack`).
    primal: bool,
    jac: Vec<Stored>,
    normal: Vec<Stored>,
    rhs: Vec<Stored>,
    dq: Vec<Stored>,
    push: Vec<Stored>,
}

/// One problem of IK for up to eight of its seeds ([`Lanes::ik_at`]).
#[derive(Clone, Copy)]
pub(crate) struct IkLanesProblem<'a> {
    pub(crate) world: &'a CpuWorld,
    /// Per hand, its frame's target, and `goals` those poses as `cpu::ik_step` takes them.
    pub(crate) targets: &'a [Option<IkTarget>],
    pub(crate) goals: &'a [Option<(Vec3, Mat3)>],
    /// The joints of the targeted hands that are not held.
    pub(crate) moving: &'a [bool],
    pub(crate) steps: u32,
}

/// IK steps, up to eight seeds of a problem at a time: `cpu::ik_step`'s.
impl Lanes {
    pub(crate) fn ik_scratch(&self, robot: &Robot) -> IkLanes {
        let (n, rows) = (self.dof, 6 * robot.hands());
        let one_system = robot.hands_share_joints();
        let primal = crate::cpu::use_primal_stack(robot);
        let system = if one_system { rows } else { 6 };
        IkLanes {
            cost: self.cost_scratch(robot, &[]),
            one_system,
            primal,
            jac: vec![STORED_ZERO; rows * n],
            normal: vec![STORED_ZERO; rows * system],
            rhs: vec![STORED_ZERO; rows],
            dq: vec![STORED_ZERO; n],
            push: vec![STORED_ZERO; n],
        }
    }

    /// Up to `p.steps` steps on each of up to eight seeds of a problem, in place in `q`
    /// (`[k, dof]`, `k = errors.len()`), and each seed's largest position and rotation errors over
    /// the targeted hands where it ends. Dispatched once.
    pub(crate) fn ik_at(
        &self,
        robot: &Robot,
        p: IkLanesProblem<'_>,
        o: &IkSettings,
        q: &mut [f32],
        errors: &mut [[f32; 2]],
        s: &mut IkLanes,
    ) {
        fearless_simd::dispatch!(self.level, simd => self.ik(simd, robot, p, o, q, errors, s));
    }

    /// World and self clearance of up to eight seeds (`q`), or without `q` of those
    /// [`Lanes::ik_at`] stepped last with `s`, where they ended: their last step posed them there.
    pub(crate) fn ik_clearance(
        &self,
        world: &CpuWorld,
        q: Option<&[f32]>,
        out: &mut [[f32; 2]],
        s: &mut IkLanes,
    ) {
        self.clearance_outlined(self.level, world, q, out, &mut s.cost.lanes);
    }

    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "`ik_at`'s inputs and the SIMD level it dispatched to"
    )]
    fn ik<S: Simd>(
        &self,
        simd: S,
        robot: &Robot,
        p: IkLanesProblem<'_>,
        o: &IkSettings,
        q: &mut [f32],
        errors: &mut [[f32; 2]],
        s: &mut IkLanes,
    ) {
        self.pose::<_, true>(simd, q, /* with_region */ true, &mut s.cost.lanes);
        // A seed at rest stays there, so the steps end once every seed is.
        for _ in 0..p.steps {
            if !self.ik_step(simd, robot, p, o, s) {
                break;
            }
            self.pose::<_, false>(simd, &[], /* with_region */ true, &mut s.cost.lanes);
        }
        let state = &s.cost.lanes.state;
        for (l, row) in q.chunks_exact_mut(self.dof).enumerate() {
            for (q, lanes) in row.iter_mut().zip(&state.q) {
                *q = lanes.0[l];
            }
        }
        let zero = F::splat(simd, 0.0);
        let (mut position, mut rotation) = (zero, zero);
        let targets = p.goals.iter().zip(p.targets);
        for (&ee, target) in robot.ee_links.iter().zip(targets) {
            let (Some(goal), Some(IkTarget { tool_position, .. })) = target else {
                continue;
            };
            let (away, _, angle) = pose_error(simd, ee, goal, state);
            let tool = *tool_position;
            let tool_away = V3::splat(simd, goal.1 * tool)
                .sub(M3::load(simd, &state.rot[ee]).times(tool))
                .add(away);
            position = position.max(tool_away.length());
            rotation = rotation.max(angle);
        }
        let (position, rotation): ([f32; LANES], [f32; LANES]) = (position.into(), rotation.into());
        for (l, e) in errors.iter_mut().enumerate() {
            *e = [position[l], rotation[l]];
        }
    }

    /// `cpu::ik_step` from the configurations posed; whether it moved any lane. Hands that share
    /// joints make one system of all their rows, others one of six each.
    #[inline(always)]
    fn ik_step<S: Simd>(
        &self,
        simd: S,
        robot: &Robot,
        p: IkLanesProblem<'_>,
        o: &IkSettings,
        s: &mut IkLanes,
    ) -> bool {
        let n = self.dof;
        let mut rows = 0;
        for (&ee, goal) in robot.ee_links.iter().zip(p.goals) {
            let Some(goal) = goal else { continue };
            let state = &s.cost.lanes.state;
            let (away, turn, _) = pose_error(simd, ee, goal, state);
            let turn = turn.scale(F::splat(simd, o.rotation_weight));
            s.rhs[rows..rows + 3].copy_from_slice(&away.store());
            s.rhs[rows + 3..rows + 6].copy_from_slice(&turn.store());
            let jac = &mut s.jac[rows * n..(rows + 6) * n];
            jac.fill(STORED_ZERO);
            let tip = V3::load(simd, &state.pos[ee]);
            for (i, dof) in robot.chain(ee) {
                if !p.moving[dof] {
                    continue;
                }
                let (_, slides, axis) = self
                    .joint_motion(simd, i, &s.cost.axes, state)
                    .expect("chain links have moving joints");
                let (moves, turns) = if slides {
                    (axis, V3::splat(simd, Vec3::ZERO))
                } else {
                    (
                        axis.cross(tip.sub(V3::load(simd, &state.pos[i]))),
                        axis.scale(F::splat(simd, o.rotation_weight)),
                    )
                };
                let column = [moves.x, moves.y, moves.z, turns.x, turns.y, turns.z];
                for (r, v) in column.into_iter().enumerate() {
                    let entry = &mut jac[r * n + dof];
                    *entry = store(load(simd, entry) + v);
                }
            }
            rows += 6;
        }
        let primal = s.primal;
        let size = if s.one_system { rows } else { 6 };
        s.dq.fill(STORED_ZERO);
        if primal {
            let factor = &mut s.normal[..n * n];
            factor_primal(
                simd,
                &s.jac[..rows * n],
                rows,
                n,
                o.damping * o.damping,
                factor,
            );
            add_transposed(simd, &s.jac[..rows * n], &s.rhs[..rows], &mut s.dq);
            solve_factored(simd, factor, &mut s.dq);
        } else {
            for first in (0..rows).step_by(size.max(1)) {
                let jac = &s.jac[first * n..(first + size) * n];
                let factor = &mut s.normal[first * size..(first + size) * size];
                let rhs = &mut s.rhs[first..first + size];
                factor_normal(simd, jac, n, o.damping * o.damping, factor);
                solve_factored(simd, factor, rhs);
                add_transposed(simd, jac, rhs, &mut s.dq);
            }
        }
        if o.collision_step > 0.0
            && self
                .cost_posed::<S, true>(simd, self.parts(), p.world, &o.collision, &mut s.cost)
                .touched
        {
            if primal {
                for j in 0..n {
                    s.push[j] = if p.moving[j] {
                        s.cost.gradient[j]
                    } else {
                        STORED_ZERO
                    };
                }
                solve_factored(simd, &s.normal[..n * n], &mut s.push);
                let scale = o.collision_step * (o.damping * o.damping);
                for j in 0..n {
                    if p.moving[j] {
                        s.dq[j] = store(load(simd, &s.dq[j]) - load(simd, &s.push[j]) * scale);
                    }
                }
            } else {
                s.push.fill(STORED_ZERO);
                for first in (0..rows).step_by(size.max(1)) {
                    let jac = &s.jac[first * n..(first + size) * n];
                    let factor = &s.normal[first * size..(first + size) * size];
                    let rhs = &mut s.rhs[first..first + size];
                    for (r, row) in rhs.iter_mut().zip(jac.chunks_exact(n)) {
                        *r = store(dot(simd, row, &s.cost.gradient));
                    }
                    solve_factored(simd, factor, rhs);
                    add_transposed(simd, jac, rhs, &mut s.push);
                }
                for j in 0..n {
                    if p.moving[j] {
                        let push = load(simd, &s.cost.gradient[j]) - load(simd, &s.push[j]);
                        s.dq[j] = store(load(simd, &s.dq[j]) - push * o.collision_step);
                    }
                }
            }
        }
        let zero = F::splat(simd, 0.0);
        let mut largest = zero;
        for dq in &s.dq {
            largest = largest.max(load(simd, dq).abs());
        }
        let max_step = F::splat(simd, o.max_step);
        let scale = largest
            .simd_gt(max_step)
            .select(max_step / largest, F::splat(simd, 1.0));
        let q = &mut s.cost.lanes.state.q;
        let mut moved = zero;
        for (j, (q, dq)) in q.iter().zip(&mut s.dq).enumerate() {
            let [lo, hi] = robot.bounds(j);
            let from = load(simd, q);
            let to = (from + load(simd, dq) * scale)
                .max(F::splat(simd, lo))
                .min(F::splat(simd, hi));
            moved = moved.max((to - from).abs());
            *dq = store(to);
        }
        let moves = moved.simd_gt(IK_REST);
        for (q, to) in q.iter_mut().zip(&s.dq) {
            *q = store(moves.select(load(simd, to), load(simd, q)));
        }
        moves.any_true()
    }
}

/// Link `ee`'s pose error from `target` in every lane (`cpu::pose_error`): the way there, the
/// rotation vector there in the world, and its angle.
#[inline(always)]
fn pose_error<S: Simd>(
    simd: S,
    ee: usize,
    &(at, turned): &(Vec3, Mat3),
    state: &LaneState,
) -> (V3<S>, V3<S>, F<S>) {
    let away = V3::splat(simd, at).sub(V3::load(simd, &state.pos[ee]));
    // With `R` the target's rotation times the link's transposed, half its skew part is a sum of
    // cross products of their columns, and its trace one of dot products.
    let from = M3::load(simd, &state.rot[ee]);
    let to = M3::splat(simd, turned);
    let mut skew = V3::splat(simd, Vec3::ZERO);
    let mut trace = F::splat(simd, 0.0);
    for (from, to) in from.0.into_iter().zip(to.0) {
        skew = skew.add(from.cross(to));
        trace += from.dot_lanes(to);
    }
    let v = skew.scale(F::splat(simd, 0.5));
    let cos = ((trace - 1.0) * 0.5)
        .max(F::splat(simd, -1.0))
        .min(F::splat(simd, 1.0));
    let sin = v.length();
    let (s, c): ([f32; LANES], [f32; LANES]) = (sin.into(), cos.into());
    let angle = F::simd_from(simd, std::array::from_fn(|l| s[l].atan2(c[l])));
    let some = sin.simd_gt(1e-6);
    let turn = v.scale(some.select(angle / sin, F::splat(simd, 1.0)));
    let opposite = !some & cos.simd_le(0.0);
    if !opposite.any_true() {
        return (away, turn, angle);
    }
    // Half a turn away in some lane, where the skew part has no direction.
    let opposite: [i32; LANES] = opposite.into();
    let mut turn = turn.store();
    for l in (0..LANES).filter(|&l| opposite[l] != 0) {
        let from = state.rot[ee].map(|c| Vec3::from(c.map(|x| x.0[l])));
        let from = Mat3::from_cols(from[0], from[1], from[2]);
        let (exact, _) = rot_log(turned * from.transpose());
        for (turn, exact) in turn.iter_mut().zip(exact.to_array()) {
            turn.0[l] = exact;
        }
    }
    (away, V3::load(simd, &turn), angle)
}

/// `a · b`.
#[inline(always)]
fn dot<S: Simd>(simd: S, a: &[Stored], b: &[Stored]) -> F<S> {
    let mut sum = F::splat(simd, 0.0);
    for (a, b) in a.iter().zip(b) {
        sum += load(simd, a) * load(simd, b);
    }
    sum
}

/// The Cholesky factor of `Jᵀ J + damped I`, `jac` holding `J`'s `rows` rows of `n`, into `out`'s
/// lower triangle (`n x n`), each pivot as its reciprocal. Inlined into `Lanes::ik_step` so the
/// vector ops keep the enclosing SIMD dispatch target features (as `factor_normal`).
#[inline(always)]
fn factor_primal<S: Simd>(
    simd: S,
    jac: &[Stored],
    rows: usize,
    n: usize,
    damped: f32,
    out: &mut [Stored],
) {
    for i in 0..n {
        for j in 0..=i {
            let mut sum = F::splat(simd, if i == j { damped } else { 0.0 });
            for r in 0..rows {
                sum += load(simd, &jac[r * n + i]) * load(simd, &jac[r * n + j]);
            }
            for k in 0..j {
                sum -= load(simd, &out[i * n + k]) * load(simd, &out[j * n + k]);
            }
            out[i * n + j] = store(if i == j {
                F::splat(simd, 1.0) / sum.max(F::splat(simd, PIVOT_FLOOR)).sqrt()
            } else {
                sum * load(simd, &out[j * n + j])
            });
        }
    }
}

/// The Cholesky factor of `J Jᵀ + damped I`, `jac` holding `J`'s rows of `n`, into `out`'s lower
/// triangle, each pivot as its reciprocal (`cpu::chol_rows`).
#[inline(always)]
fn factor_normal<S: Simd>(simd: S, jac: &[Stored], n: usize, damped: f32, out: &mut [Stored]) {
    let rows = jac.len() / n;
    for i in 0..rows {
        for j in 0..=i {
            let mut sum = dot(simd, &jac[i * n..(i + 1) * n], &jac[j * n..(j + 1) * n]);
            if i == j {
                sum += damped;
            }
            for k in 0..j {
                sum -= load(simd, &out[i * rows + k]) * load(simd, &out[j * rows + k]);
            }
            out[i * rows + j] = store(if i == j {
                F::splat(simd, 1.0) / sum.max(F::splat(simd, PIVOT_FLOOR)).sqrt()
            } else {
                sum * load(simd, &out[j * rows + j])
            });
        }
    }
}

/// `cpu::chol_solve_rows` with `factor_normal`'s factor, in place.
#[inline(always)]
fn solve_factored<S: Simd>(simd: S, factor: &[Stored], b: &mut [Stored]) {
    let rows = b.len();
    for i in 0..rows {
        let mut sum = load(simd, &b[i]);
        for k in 0..i {
            sum -= load(simd, &factor[i * rows + k]) * load(simd, &b[k]);
        }
        b[i] = store(sum * load(simd, &factor[i * rows + i]));
    }
    for i in (0..rows).rev() {
        let mut sum = load(simd, &b[i]);
        for k in i + 1..rows {
            sum -= load(simd, &factor[k * rows + i]) * load(simd, &b[k]);
        }
        b[i] = store(sum * load(simd, &factor[i * rows + i]));
    }
}

/// `out += Jᵀ x`, `jac` holding a row of `J` per entry of `x` (`cpu::add_jt`).
#[inline(always)]
fn add_transposed<S: Simd>(simd: S, jac: &[Stored], x: &[Stored], out: &mut [Stored]) {
    let n = out.len();
    for (j, out) in out.iter_mut().enumerate() {
        let mut sum = load(simd, out);
        for (r, x) in x.iter().enumerate() {
            sum += load(simd, &jac[r * n + j]) * load(simd, x);
        }
        *out = store(sum);
    }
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
                baseline.clearance_at(baseline.level, world, q, &mut out, &mut scratch);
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
        let [world, own] = costs_match_the_scalar_twin(robot, &scenes, &item_world, &q);
        assert!(
            !arm || (world > 100 && own > 50),
            "{}: only {world} costs of the world and {own} of the robot itself",
            robot.name()
        );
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
                let margin_lanes = [margin; LANES];
                let (none, both) = ([0.0; LANES], [apart; LANES]);
                let keeps =
                    lanes.test_keeps(level, world, q, margin_lanes, none, None, &mut scratch);
                let apart_kept =
                    lanes.test_keeps(level, world, q, margin_lanes, both, None, &mut scratch);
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

    /// `cost_at` against `cpu::collision`, at the best level and the baseline: the cost and its
    /// gradient of `q` in `scenes`, up to eight at a time. A configuration's are the same to the
    /// bit alone, and with half the joints held where the first of each eight has them, the others'
    /// gradient is the scalar's, and the cost less than the scalar's by what the links that do not
    /// move cost, the same for all eight.
    /// Returns how many configurations the world pushed, and how many the robot itself.
    fn costs_match_the_scalar_twin(
        robot: &Robot,
        scenes: &[World],
        item_world: &[WorldId],
        q: &[f32],
    ) -> [usize; 2] {
        let device = Device::cpu(robot).unwrap();
        let worlds = device.upload(scenes).unwrap();
        let prepared = crate::cpu::prepare(robot, scenes).expect("the scenes are well formed");
        let w = CollisionWeights {
            world: 100.0,
            self_collision: 100.0,
            margin: 0.02,
            self_margin: 0.01,
        };
        let (n, name) = (robot.dof(), robot.name());
        let largest = |row: &[f32]| row.iter().fold(1.0f32, |m, g| m.max(g.abs()));
        let held: Vec<usize> = (0..n / 2).collect();
        let mut pushed = [0, 0];
        for (at, world) in prepared.iter().enumerate() {
            let items = (0..item_world.len()).filter(|&i| item_world[i] == WorldId(at));
            let items: Vec<f32> = items
                .flat_map(|i| &q[i * n..(i + 1) * n])
                .copied()
                .collect();
            for level in [Level::new(), Level::baseline()] {
                let mut lanes = Lanes::new(robot);
                lanes.level = level;
                let mut s = lanes.cost_scratch(robot, &[]);
                // Of eleven, so eight at a time and three.
                for q in items.chunks(11 * n).flat_map(|q| q.chunks(LANES * n)) {
                    let k = q.len() / n;
                    let of = |q: &[f32]| {
                        device
                            .evaluate(&worlds, &vec![WorldId(at); k], q, &w)
                            .unwrap()
                    };
                    let scalar = of(q);
                    let (mut cost, mut only) = (vec![0.0; k], vec![0.0; k]);
                    let mut gradient = vec![0.0; k * n];
                    lanes.cost_at::<true>(world, &w, q, &mut cost, &mut gradient, &mut s);
                    lanes.cost_at::<false>(world, &w, q, &mut only, &mut [], &mut s);
                    assert_eq!(cost, only, "{name}: the cost without its gradient");
                    let rows = gradient.chunks(n).zip(scalar.gradient.chunks(n));
                    for (i, (row, expected)) in rows.enumerate() {
                        assert!(
                            (cost[i] - scalar.cost[i]).abs() <= 2e-5 * (1.0 + scalar.cost[i]),
                            "{name}: cost {} vs {}",
                            cost[i],
                            scalar.cost[i]
                        );
                        let size = largest(expected);
                        for (a, b) in row.iter().zip(expected) {
                            assert!(
                                (a - b).abs() <= 2e-4 * size,
                                "{name}: gradient {row:?} vs {expected:?}"
                            );
                        }
                        pushed[0] += usize::from(scalar.world_clearance[i] < w.margin);
                        pushed[1] += usize::from(scalar.self_clearance[i] < w.self_margin);
                    }
                    let (mut alone, mut row) = ([0.0], vec![0.0; n]);
                    let last = &q[(k - 1) * n..];
                    lanes.cost_at::<true>(world, &w, last, &mut alone, &mut row, &mut s);
                    assert_eq!(
                        (alone[0], &row[..]),
                        (cost[k - 1], &gradient[(k - 1) * n..]),
                        "{name}: a configuration alone and among others"
                    );
                    let mut q = q.to_vec();
                    for i in 1..k {
                        for &j in &held {
                            q[i * n + j] = q[j];
                        }
                    }
                    let scalar = of(&q);
                    let at: Vec<(usize, f32)> = held.iter().map(|&j| (j, q[j])).collect();
                    let mut s = lanes.cost_scratch(robot, &at);
                    lanes.cost_at::<true>(world, &w, &q, &mut cost, &mut gradient, &mut s);
                    for i in 0..k {
                        let (still, first) = (scalar.cost[i] - cost[i], scalar.cost[0] - cost[0]);
                        assert!(
                            (still - first).abs() <= 1e-4 * (1.0 + scalar.cost[i] + scalar.cost[0]),
                            "{name}: links that do not move cost {still}, then {first}"
                        );
                        let expected = &scalar.gradient[i * n..(i + 1) * n];
                        let size = largest(expected);
                        for j in n / 2..n {
                            assert!(
                                (gradient[i * n + j] - expected[j]).abs() <= 2e-4 * size,
                                "{name}: joint {j}'s gradient with others held"
                            );
                        }
                    }
                }
            }
        }
        pushed
    }

    /// One IK step on three seeds, which go in lanes, against the same on the first alone, which
    /// steps by the scalar kernel: on one hand, two that share joints and two on arms of their own,
    /// among tabletops that push the arm, with joints held, a hand without a target, tools, and a
    /// target half a turn from where the hand is.
    #[test]
    fn an_ik_step_in_lanes_is_the_scalar_twins() {
        use crate::robot::Part;
        use crate::{IkOptions, IkProblem};

        let path = "assets/franka/franka_panda.urdf";
        let shared = RobotOptions {
            ee_links: vec!["panda_hand".into(), "panda_link4".into()],
            ..Default::default()
        };
        let arm = |prefix: &str, y: f32| Part {
            path: path.into(),
            prefix: prefix.into(),
            base: Pose::new(Vec3::Y * y, Quat::IDENTITY),
        };
        let apart = RobotOptions {
            ee_links: vec!["l_ee_link".into(), "r_ee_link".into()],
            ..Default::default()
        };
        let primal_shared = Robot::load(path, &shared).unwrap();
        let dual_shared = crate::common::pandas_on_a_torso();
        assert!(
            crate::cpu::use_primal_stack(&primal_shared),
            "Panda with link4 takes the primal stacked solver"
        );
        assert!(
            dual_shared.hands_share_joints() && !crate::cpu::use_primal_stack(&dual_shared),
            "two Pandas on a torso (>12 DOF) take the dual stacked solver"
        );
        let robots = [
            fixtures::panda(),
            primal_shared,
            dual_shared,
            Robot::assemble(&[arm("l_", 0.25), arm("r_", -0.25)], &apart).unwrap(),
        ];
        let tool = Pose::new(Vec3::new(0.1, -0.2, 0.3), Quat::from_rotation_y(0.7));
        for robot in &robots {
            let (n, hands) = (robot.dof(), robot.hands());
            let device = Device::cpu(robot).unwrap();
            let worlds = device.upload(&[scene(1.0)]).unwrap();
            let mut rng = Rng::new(5);
            let mut random = || -> Vec<f32> {
                (0..n)
                    .map(|j| rng.range(robot.lower[j], robot.upper[j]))
                    .collect()
            };
            let problems: Vec<IkProblem> = (0..96)
                .map(|i| {
                    let (aim, seed) = (random(), random());
                    let half_turn = Quat::from_xyzw(1.0, 0.0, 0.0, 0.0);
                    let at = |h: usize| match i % 4 {
                        1 => robot.ee_pose(&aim, Hand(h)).mul_pose(tool),
                        2 => {
                            let now = robot.ee_pose(&seed, Hand(h));
                            Pose::new(now.position, now.rotation * half_turn)
                        }
                        _ => robot.ee_pose(&aim, Hand(h)),
                    };
                    IkProblem {
                        targets: (0..hands)
                            .map(|h| (h == 0 || i % 4 != 0).then(|| at(h)))
                            .collect(),
                        tool_offsets: if i % 4 == 1 {
                            vec![Some(tool); hands]
                        } else {
                            vec![]
                        },
                        hold: if i % 4 == 3 { vec![0, 2] } else { vec![] },
                        seed: Some(seed),
                        ..IkProblem::new(Pose::IDENTITY)
                    }
                })
                .collect();
            let stepped = |seeds: usize, iterations: u32| {
                let o = IkOptions {
                    seeds,
                    iterations,
                    max_step: 0.3,
                    ..IkOptions::default()
                };
                crate::solve_ik(&device, &worlds, &problems, &o).unwrap()
            };
            for iterations in [0, 1] {
                let (one, lanes) = (stepped(1, iterations), stepped(3, iterations));
                let mut moved = 0.0f32;
                for (i, problem) in problems.iter().enumerate() {
                    let name = format!("{}: problem {i}", robot.name());
                    let (a, b) = (
                        one.seeds(i).next().expect("a seed"),
                        lanes.seeds(i).next().expect("a seed"),
                    );
                    let from = problem.seed.as_ref().expect("given");
                    for ((x, y), from) in a.q.iter().zip(b.q).zip(from) {
                        moved = moved.max((x - from).abs());
                        // Up to 1.1e-4 apart, the most by a target half a turn away.
                        assert!((x - y).abs() <= 5e-4, "{name}: {:?} vs {:?}", a.q, b.q);
                    }
                    let errors = |s: &crate::IkSeed<'_>| [s.position_error, s.rotation_error];
                    for (a, b) in errors(&a).into_iter().zip(errors(&b)) {
                        assert!((a - b).abs() <= 1e-3, "{name}: an error of {a} vs {b}");
                    }
                }
                assert!(iterations == 0 || moved > 0.2, "the step moves the arms");
            }
        }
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
                let world = &prepared[0];
                let none = [0.0; LANES];
                let free = lanes.test_keeps(level, world, &q, none, none, None, &mut scratch);
                let keeps =
                    lanes.test_keeps(level, world, &q, none, none, Some(&region), &mut scratch);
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
        // Two arms, whose costs with one arm's joints held keep its pairs with the other.
        let two = panda_ring(2);
        let mut rng = Rng::new(17);
        let q: Vec<f32> = (0..256 * two.dof())
            .map(|i| i % two.dof())
            .map(|j| rng.range(two.lower[j], two.upper[j]))
            .collect();
        let [_, own] = costs_match_the_scalar_twin(&two, &[scene(1.0)], &vec![WorldId(0); 256], &q);
        assert!(own > 50, "only {own} costs of two arms themselves");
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
        let guard = |world: &mut World, obstacle: usize, link: &str, clearance: f32| {
            let touch = Touch {
                clearance: Some(clearance),
                ..Touch::new([link])
            };
            world[ObstacleId(obstacle)].touch.push(touch);
        };
        for (obstacle, link, clearance) in guards {
            guard(&mut guarded, obstacle, link, clearance);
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
        let [pushed, _] =
            costs_match_the_scalar_twin(&robot, std::slice::from_ref(&guarded), &item_world, &q);
        assert!(pushed > 50, "only {pushed} costs of the guarded world");
        // Guards deeper than the spheres' radii, whose reach is below zero: into a box, and into
        // the grids, where a sphere's gap to the grid's box says nothing of how deep it is.
        let mut deep = scene(1.0);
        guard(&mut deep, 0, checked[checked.len() - 1], -0.1);
        for grid in [5, 6] {
            for link in &checked {
                guard(&mut deep, grid, link, -0.05);
            }
        }
        costs_match_the_scalar_twin(&robot, &[deep], &item_world, &q);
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
            let ok = lane_checker.test_keeps(
                lane_checker.level,
                &prepared[0],
                qi,
                [0.0; LANES],
                [0.0; LANES],
                None,
                &mut scratch,
            );
            assert_eq!(ok, w >= 0.0 && sc >= 0.0, "item {i}: w={w}, sc={sc}");
            if ok {
                kept += 1;
            } else {
                blocked += 1;
            }
            // With margin = 0.015: a state that keeps 0.015 on the unguarded world and >= 0 on the
            // guarded world must pass, and any state with w < 0 or sc < 0 must fail.
            let ok_m = lane_checker.test_keeps(
                lane_checker.level,
                &prepared[0],
                qi,
                [0.015; LANES],
                [0.0; LANES],
                None,
                &mut scratch,
            );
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

    fn panda_ring(count: usize) -> Robot {
        use std::collections::HashMap;
        use std::f32::consts::{PI, TAU};

        use glam::Quat;

        use crate::robot::Part;
        use crate::types::Pose;

        let mut one = fixtures::panda_options();
        one.default_q = [0.0, -1.3, 0.0, -2.5, 0.0, 1.5, 0.8]
            .iter()
            .enumerate()
            .map(|(k, &q)| (format!("panda_joint{}", k + 1), q))
            .collect();
        let parts: Vec<_> = (0..count)
            .map(|arm| {
                let angle = TAU * arm as f32 / count as f32;
                Part {
                    path: fixtures::PANDA.into(),
                    prefix: format!("arm{arm}_"),
                    base: Pose::new(
                        0.55 * Vec3::new(angle.cos(), angle.sin(), 0.0),
                        Quat::from_rotation_z(angle + PI),
                    ),
                }
            })
            .collect();
        let prefixed = |map: &HashMap<String, f32>| {
            parts
                .iter()
                .flat_map(|p| {
                    map.iter()
                        .map(move |(j, v)| (format!("{}{j}", p.prefix), *v))
                })
                .collect()
        };
        let spheres = one.collision_model.as_ref().unwrap();
        let models: Vec<_> = parts.iter().map(|p| (p.prefix.as_str(), spheres)).collect();
        Robot::assemble(
            &parts,
            &RobotOptions {
                ee_links: (0..count).map(|i| format!("arm{i}_ee_link")).collect(),
                default_q: prefixed(&one.default_q),
                lock_joints: prefixed(&one.lock_joints),
                collision_model: Some(CollisionModel::assemble(&models)),
                ..Default::default()
            },
        )
        .unwrap()
    }

    /// A multi-chain robot derives a kinematic bound hierarchy automatically and skips link-pair
    /// checks across separated groups, while a single-chain robot builds no hierarchy.
    #[test]
    fn hierarchy_skips_separated_group_link_pairs() {
        use std::collections::BTreeMap;

        // Single-chain robot: no hierarchy, zero extra work.
        let one_panda = fixtures::panda();
        assert!(
            !Lanes::new(&one_panda).has_hierarchy(),
            "single-arm Panda must not build a bound hierarchy"
        );

        // Multi-finger synthetic hand (palm + 4 three-link fingers): hierarchy derives from
        // kinematic branching without any per-robot flag or arm count special case.
        let mut urdf = String::from(r#"<robot name="hand"><link name="palm"/>"#);
        let mut spheres = BTreeMap::from([("palm".to_string(), vec![[0.0, 0.0, 0.0, 0.03]])]);
        for f in 0..4 {
            let x = (f as f32 - 1.5) * 0.05;
            for seg in 0..3 {
                let name = format!("f{f}_s{seg}");
                let parent = if seg == 0 {
                    "palm".to_string()
                } else {
                    format!("f{f}_s{}", seg - 1)
                };
                let (ox, oz) = if seg == 0 { (x, 0.05) } else { (0.0, 0.04) };
                let _ = std::fmt::Write::write_fmt(
                    &mut urdf,
                    format_args!(
                        r#"<link name="{name}"/><joint name="j_{name}" type="revolute">
                    <parent link="{parent}"/><child link="{name}"/>
                    <origin xyz="{ox} 0 {oz}"/><axis xyz="1 0 0"/>
                    <limit lower="-1.2" upper="1.2" effort="1" velocity="1"/></joint>"#
                    ),
                );
                spheres.insert(name, vec![[0.0, 0.0, 0.02, 0.01]]);
            }
        }
        urdf.push_str("</robot>");
        let hand = Robot::from_urdf(
            &urdf,
            &RobotOptions {
                ee_links: vec!["f0_s2".into()],
                collision_model: Some(CollisionModel {
                    spheres,
                    ..Default::default()
                }),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(
            Lanes::new(&hand).has_hierarchy(),
            "multi-finger hand must derive a kinematic bound hierarchy"
        );

        // Eight-arm Panda ring: separated arms at default_q must skip most of the 3,612 link pairs.
        let eight = panda_ring(8);
        let lanes = Lanes::new(&eight);
        assert!(lanes.has_hierarchy(), "8-arm ring must build a hierarchy");
        let empty = crate::cpu::prepare(&eight, &[World::default()]).unwrap();
        let q = eight.default_q();
        let mut scratch = lanes.scratch();
        scratch.reset_counts();
        let ok = lanes.test_keeps(
            lanes.level(),
            &empty[0],
            q,
            [0.0; LANES],
            [0.0; LANES],
            None,
            &mut scratch,
        );
        assert!(ok, "8-arm default_q must be clear");
        let total = eight.self_link_pairs.len();
        let checked_keeps = scratch.link_pair_checks();
        assert!(
            checked_keeps < total / 4,
            "hierarchy should skip most link pairs on separated 8-arm ring: checked {checked_keeps} of {total}"
        );

        scratch.reset_counts();
        let mut out = [[0.0; 2]; 1];
        lanes.clearance_at(lanes.level(), &empty[0], q, &mut out, &mut scratch);
        let checked_clear = scratch.link_pair_checks();
        assert!(
            checked_clear < total / 2,
            "clearance hierarchy should prune distant group pairs: checked {checked_clear} of {total}"
        );
    }

    /// Group bounds recomputed from placed link bounds are conservative on moving chains: both
    /// `keeps` (apart = 0 and > 0, unheld and held) and `clearance` match the flat reference
    /// identically across random and colliding configurations on clustered and unclustered rigs.
    #[test]
    fn hierarchy_is_conservative_and_matches_flat_on_random_and_touching_configs() {
        use std::f32::consts::PI;

        use glam::Quat;

        use crate::robot::Part;
        use crate::types::{Hand, Pose};

        // 1. Four-arm Panda ring (unclustered, 838 pairs).
        let four = panda_ring(4);
        // 2. Two dense clustered UR5e arms facing each other (clustered, has_clusters = true).
        let ur5e_path = "assets/ur5e/ur_description/urdf/ur5e.urdf";
        let two_ur5e = Robot::assemble(
            &[
                Part {
                    path: ur5e_path.into(),
                    prefix: "left_".into(),
                    base: Pose::new(Vec3::new(-0.45, 0.0, 0.0), Quat::IDENTITY),
                },
                Part {
                    path: ur5e_path.into(),
                    prefix: "right_".into(),
                    base: Pose::new(Vec3::new(0.45, 0.0, 0.0), Quat::from_rotation_z(PI)),
                },
            ],
            &RobotOptions {
                ee_links: vec!["left_tool0".into(), "right_tool0".into()],
                spheres: SphereOptions {
                    budget: Some(512),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();
        assert!(two_ur5e.has_clusters, "dense two-UR5e must be clustered");

        for robot in [four, two_ur5e] {
            let lanes_hier = Lanes::new(&robot);
            assert!(
                lanes_hier.has_hierarchy(),
                "{} must build a hierarchy",
                robot.name()
            );
            let mut lanes_flat = lanes_hier.clone();
            lanes_flat.hierarchy = None;

            let n = robot.dof();
            // Exercise all four primitive kinds (cuboid, sphere, rotated cylinder, rotated capsule)
            // alongside an empty world to prove both world and self AABB pruning match flat.
            let tilted = Quat::from_euler(glam::EulerRot::XYZ, 0.4, -0.5, 0.7);
            let cluttered = World::new(vec![
                Obstacle::new(
                    Shape::Cuboid {
                        half_extents: Vec3::new(0.8, 0.8, 0.04),
                    },
                    Pose::new(Vec3::new(0.0, 0.0, -0.05), Quat::from_rotation_z(0.3)),
                ),
                Obstacle::sphere(Vec3::new(0.15, -0.1, 0.45), 0.12),
                Obstacle::new(
                    Shape::Cylinder {
                        radius: 0.18,
                        half_height: 0.09,
                    },
                    Pose::new(Vec3::new(-0.1, 0.15, 0.2), tilted),
                ),
                Obstacle::new(
                    Shape::Capsule {
                        radius: 0.07,
                        half_length: 0.22,
                    },
                    Pose::new(Vec3::new(0.0, 0.0, 0.7), tilted),
                ),
            ]);
            let worlds = crate::cpu::prepare(&robot, &[World::default(), cluttered]).unwrap();
            let mut rng = Rng::new(77 + n as u64);
            let mut qs: Vec<Vec<f32>> = (0..128)
                .map(|_| {
                    (0..n)
                        .map(|j| rng.range(robot.lower[j].max(-3.0), robot.upper[j].min(3.0)))
                        .collect()
                })
                .collect();
            qs.push(robot.default_q().to_vec());

            let mut s_hier = lanes_hier.scratch();
            let mut s_flat = lanes_flat.scratch();
            let mut clear_count = 0usize;
            let mut hit_count = 0usize;
            for chunk in qs.chunks(LANES) {
                let flat_q: Vec<f32> = chunk.iter().flatten().copied().collect();
                let mut out_h = vec![[0.0; 2]; chunk.len()];
                let mut out_f = vec![[0.0; 2]; chunk.len()];
                lanes_hier.clearance_at(
                    lanes_hier.level(),
                    &worlds[0],
                    &flat_q,
                    &mut out_h,
                    &mut s_hier,
                );
                lanes_flat.clearance_at(
                    lanes_flat.level(),
                    &worlds[0],
                    &flat_q,
                    &mut out_f,
                    &mut s_flat,
                );
                assert_eq!(
                    out_h,
                    out_f,
                    "{}: hierarchical clearance must match flat bit-for-bit",
                    robot.name()
                );
                for (w_idx, world) in worlds.iter().enumerate() {
                    for (margin_val, apart_val) in [(0.0f32, 0.0f32), (0.02, 0.015)] {
                        let margin = [margin_val; LANES];
                        let apart = [apart_val; LANES];
                        let kh = lanes_hier.test_keeps(
                            lanes_hier.level(),
                            world,
                            &flat_q,
                            margin,
                            apart,
                            None,
                            &mut s_hier,
                        );
                        let kf = lanes_flat.test_keeps(
                            lanes_flat.level(),
                            world,
                            &flat_q,
                            margin,
                            apart,
                            None,
                            &mut s_flat,
                        );
                        assert_eq!(
                            kh,
                            kf,
                            "{}: hierarchical keeps(world={w_idx}, margin={margin_val}, apart={apart_val}) diverged from flat",
                            robot.name()
                        );
                    }
                }
                for c in &out_h {
                    if c[1] >= 0.0 {
                        clear_count += 1;
                    } else {
                        hit_count += 1;
                    }
                }
            }
            assert!(
                clear_count > 10 && hit_count > 10,
                "{}: expected both clear ({clear_count}) and colliding ({hit_count}) configs",
                robot.name()
            );

            // Also verify held-joint caching with the hierarchy matches flat on single-arm legs.
            let arm0 = robot.hand_joints(Hand(0));
            let held: Vec<bool> = (0..n).map(|j| !arm0.contains(&j)).collect();
            let base = robot.default_q().to_vec();
            for step in 0..16 {
                let mut batch = vec![];
                for _ in 0..LANES {
                    let mut q = base.clone();
                    for &j in &arm0 {
                        q[j] = rng.range(robot.lower[j].max(-3.0), robot.upper[j].min(3.0));
                    }
                    batch.extend_from_slice(&q);
                }
                let world = &worlds[step % worlds.len()];
                let margin = if step % 2 == 0 {
                    [0.0; LANES]
                } else {
                    [0.015; LANES]
                };
                let apart = if step % 2 == 0 {
                    [0.0; LANES]
                } else {
                    [0.01; LANES]
                };
                let kh = lanes_hier.test_keeps_held(
                    lanes_hier.level(),
                    Some(step % worlds.len()),
                    &held,
                    world,
                    &batch,
                    margin,
                    apart,
                    None,
                    &mut s_hier,
                );
                let kf = lanes_flat.test_keeps(
                    lanes_flat.level(),
                    world,
                    &batch,
                    margin,
                    apart,
                    None,
                    &mut s_flat,
                );
                assert_eq!(
                    kh,
                    kf,
                    "{}: held hierarchical check diverged from flat on step {step}",
                    robot.name()
                );
            }
        }
    }

    /// Two-branch probe robot with an active hierarchy: branch 0 (`probe_a`, 3 prismatic joints)
    /// places a single sphere of `probe_radius` at `(q[0], q[1], q[2])`, branch 1 (`probe_b`, 3
    /// prismatic joints) places a single sphere of `probe_radius` at `(q[3], q[4], q[5])`, and 32
    /// extra links on branch 2 sit far away so `pairs.len() >= HIERARCHY_MIN_PAIRS` without
    /// widening branch 0's or branch 1's AABBs.
    fn probe_hierarchy_robot(probe_radius: f32) -> Robot {
        use std::fmt::Write;
        let mut urdf = String::from(r#"<robot name="probe"><link name="base"/>"#);
        let mut model = CollisionModel::default();
        for prefix in ["a", "b"] {
            let _ = write!(
                urdf,
                r#"
                <link name="{p}_x"/><link name="{p}_y"/><link name="{p}0"/><link name="{p}1"/>
                <joint name="{p}_jx" type="prismatic"><parent link="base"/><child link="{p}_x"/><axis xyz="1 0 0"/><limit lower="-1e7" upper="1e7" velocity="1" effort="1"/></joint>
                <joint name="{p}_jy" type="prismatic"><parent link="{p}_x"/><child link="{p}_y"/><axis xyz="0 1 0"/><limit lower="-1e7" upper="1e7" velocity="1" effort="1"/></joint>
                <joint name="{p}_jz" type="prismatic"><parent link="{p}_y"/><child link="{p}0"/><axis xyz="0 0 1"/><limit lower="-1e7" upper="1e7" velocity="1" effort="1"/></joint>
                <joint name="{p}_j1" type="fixed"><parent link="{p}0"/><child link="{p}1"/><origin xyz="0 0 0"/></joint>
                "#,
                p = prefix
            );
            model
                .spheres
                .insert(format!("{prefix}0"), vec![[0.0, 0.0, 0.0, probe_radius]]);
            model
                .spheres
                .insert(format!("{prefix}1"), vec![[0.0, 0.0, 0.0, probe_radius]]);
            model
                .self_collision_ignore
                .entry(format!("{prefix}0"))
                .or_default()
                .push(format!("{prefix}1"));
        }
        // Branch 2: 16 links far away so hierarchy activates (>= 32 pairs) without touching branches 0/1.
        let mut prev = String::from("base");
        for k in 0..16 {
            let link = format!("pad_{k}");
            let z = if k == 0 { -5000.0 } else { -1.0 };
            let _ = write!(
                urdf,
                r#"
                <link name="{link}"/>
                <joint name="pad_j_{k}" type="fixed"><parent link="{prev}"/><child link="{link}"/><origin xyz="0 0 {z}"/></joint>
                "#
            );
            model
                .spheres
                .insert(link.clone(), vec![[0.0, 0.0, 0.0, 0.01]]);
            prev = link;
        }
        urdf.push_str("</robot>");
        Robot::from_urdf(
            &urdf,
            &RobotOptions {
                ee_links: vec!["a0".into(), "b0".into()],
                collision_model: Some(model),
                ..Default::default()
            },
        )
        .unwrap()
    }

    /// Builds a configuration placing branch 0 (`Hand(0)`) at `a_pos` and branch 1 (`Hand(1)`) at
    /// `b_pos`, mapping joint indices through `hand_joints` so interleaved tree-order DOFs match.
    fn probe_q(robot: &Robot, a_pos: [f32; 3], b_pos: [f32; 3]) -> Vec<f32> {
        let mut q = vec![0.0; robot.dof()];
        for (&j, &v) in robot.hand_joints(Hand(0)).iter().zip(&a_pos) {
            q[j] = v;
        }
        for (&j, &v) in robot.hand_joints(Hand(1)).iter().zip(&b_pos) {
            q[j] = v;
        }
        q
    }

    fn probe_hold_b(robot: &Robot) -> Vec<bool> {
        let b_joints = robot.hand_joints(Hand(1));
        (0..robot.dof()).map(|j| b_joints.contains(&j)).collect()
    }

    #[test]
    fn hierarchy_matches_flat_on_nearly_upright_thin_cylinder_sole_hit() {
        let robot = probe_hierarchy_robot(1e-5);
        let lanes_hier = Lanes::new(&robot);
        assert!(
            lanes_hier.has_hierarchy(),
            "probe robot must activate hierarchy"
        );
        let mut lanes_flat = lanes_hier.clone();
        lanes_flat.hierarchy = None;

        // 4 unguarded primitives so `world_keep_hierarchy` runs; primitive 0 is the reviewer's
        // nearly upright thin cylinder (radius 1 m, half-height 1 mm, tilted 0.0002 rad about Y).
        let world = World::new(vec![
            Obstacle::new(
                Shape::Cylinder {
                    radius: 1.0,
                    half_height: 0.001,
                },
                Pose::new(Vec3::ZERO, Quat::from_rotation_y(0.0002)),
            ),
            Obstacle::sphere(Vec3::new(0.0, 100.0, 0.0), 0.05),
            Obstacle::sphere(Vec3::new(0.0, 101.0, 0.0), 0.05),
            Obstacle::sphere(Vec3::new(0.0, 102.0, 0.0), 0.05),
        ]);
        let prepared = crate::cpu::prepare(&robot, &[world]).unwrap();
        let held = probe_hold_b(&robot);
        let mut s_hier = lanes_hier.scratch();
        let mut s_flat = lanes_flat.scratch();

        // Test every lane as the sole colliding lane with varying ramp margins across lanes.
        for hit_lane in 0..LANES {
            let mut batch = Vec::with_capacity(LANES * robot.dof());
            let mut margin = [0.0f32; LANES];
            for (l, slot) in margin.iter_mut().enumerate() {
                if l == hit_lane {
                    batch.extend_from_slice(&probe_q(
                        &robot,
                        [-0.9, 0.0, 0.00113],
                        [0.0, -50.0, 0.0],
                    ));
                    *slot = 0.0;
                } else {
                    batch.extend_from_slice(&probe_q(&robot, [0.0, 0.0, 10.0], [0.0, -50.0, 0.0]));
                    *slot = 0.001 * (l as f32 + 1.0);
                }
            }
            let apart = [0.0; LANES];
            let kf = lanes_flat.test_keeps(
                lanes_flat.level(),
                &prepared[0],
                &batch,
                margin,
                apart,
                None,
                &mut s_flat,
            );
            let kh = lanes_hier.test_keeps(
                lanes_hier.level(),
                &prepared[0],
                &batch,
                margin,
                apart,
                None,
                &mut s_hier,
            );
            let kh_held = lanes_hier.test_keeps_held(
                lanes_hier.level(),
                Some(0),
                &held,
                &prepared[0],
                &batch,
                margin,
                apart,
                None,
                &mut s_hier,
            );
            assert!(
                !kf,
                "lane {hit_lane}: flat narrow phase must reject point inside cylinder"
            );
            assert_eq!(
                kh, kf,
                "lane {hit_lane}: hierarchy missed sole-hit nearly upright cylinder"
            );
            assert_eq!(
                kh_held, kf,
                "lane {hit_lane}: held hierarchy missed sole-hit nearly upright cylinder"
            );
        }
    }

    #[test]
    fn hierarchy_matches_flat_on_thin_cuboid_with_non_unit_quaternion_sole_hit() {
        let robot = probe_hierarchy_robot(1e-5);
        let lanes_hier = Lanes::new(&robot);
        assert!(
            lanes_hier.has_hierarchy(),
            "probe robot must activate hierarchy"
        );
        let mut lanes_flat = lanes_hier.clone();
        lanes_flat.hierarchy = None;

        let c = 0.5f32 + f32::EPSILON; // exact 0.500_000_12f32
        let q = Quat::from_xyzw(c, c, c, c);
        assert_eq!(
            world::unit(q),
            q,
            "quaternion must stay un-renormalized under world::unit"
        );
        let world = World::new(vec![
            Obstacle::new(
                Shape::Cuboid {
                    half_extents: Vec3::new(1000.0, 0.00005, 0.00005),
                },
                Pose::new(Vec3::ZERO, q),
            ),
            Obstacle::sphere(Vec3::new(0.0, 2000.0, 0.0), 0.05),
            Obstacle::sphere(Vec3::new(0.0, 2001.0, 0.0), 0.05),
            Obstacle::sphere(Vec3::new(0.0, 2002.0, 0.0), 0.05),
        ]);
        let prepared = crate::cpu::prepare(&robot, &[world]).unwrap();
        let held = probe_hold_b(&robot);
        let mut s_hier = lanes_hier.scratch();
        let mut s_flat = lanes_flat.scratch();

        for hit_lane in 0..LANES {
            let mut batch = Vec::with_capacity(LANES * robot.dof());
            let mut margin = [0.0f32; LANES];
            for (l, slot) in margin.iter_mut().enumerate() {
                if l == hit_lane {
                    batch.extend_from_slice(&probe_q(
                        &robot,
                        [0.0, 512.0, 2.0f32.powi(-12)],
                        [0.0, 0.0, -50.0],
                    ));
                    *slot = 0.0;
                } else {
                    batch.extend_from_slice(&probe_q(&robot, [0.0, 0.0, 10.0], [0.0, 0.0, -50.0]));
                    *slot = 0.001 * (l as f32 + 1.0);
                }
            }
            let apart = [0.0; LANES];
            let kf = lanes_flat.test_keeps(
                lanes_flat.level(),
                &prepared[0],
                &batch,
                margin,
                apart,
                None,
                &mut s_flat,
            );
            let kh = lanes_hier.test_keeps(
                lanes_hier.level(),
                &prepared[0],
                &batch,
                margin,
                apart,
                None,
                &mut s_hier,
            );
            let kh_held = lanes_hier.test_keeps_held(
                lanes_hier.level(),
                Some(0),
                &held,
                &prepared[0],
                &batch,
                margin,
                apart,
                None,
                &mut s_hier,
            );
            assert!(
                !kf,
                "lane {hit_lane}: flat narrow phase must reject point inside thin cuboid"
            );
            assert_eq!(
                kh, kf,
                "lane {hit_lane}: hierarchy missed sole-hit thin cuboid"
            );
            assert_eq!(
                kh_held, kf,
                "lane {hit_lane}: held hierarchy missed sole-hit thin cuboid"
            );
        }
    }

    #[test]
    fn hierarchy_rounds_outward_at_large_coordinates_world_self_and_clearance() {
        let robot = probe_hierarchy_robot(0.05);
        let lanes_hier = Lanes::new(&robot);
        assert!(
            lanes_hier.has_hierarchy(),
            "probe robot must activate hierarchy"
        );
        assert!(
            lanes_hier
                .hierarchy
                .as_ref()
                .unwrap()
                .schedule
                .leaf_pairs
                .iter()
                .any(|lp| lp.check_bound),
            "probe robot must exercise active self-collision leaf-pair AABB gates"
        );
        let mut lanes_flat = lanes_hier.clone();
        lanes_flat.hierarchy = None;

        // World case: obstacle sphere at X = 1,200,000 and link sphere at X = 1,200,000.125, both
        // radius 0.05 (clearance 0.025 < margin 0.05), sole-hit lane with varying ramp margins.
        let world_near = World::new(vec![
            Obstacle::sphere(Vec3::new(1_200_000.0, 0.0, 0.0), 0.05),
            Obstacle::sphere(Vec3::new(1_200_000.0, 100.0, 0.0), 0.05),
            Obstacle::sphere(Vec3::new(1_200_000.0, 101.0, 0.0), 0.05),
            Obstacle::sphere(Vec3::new(1_200_000.0, 102.0, 0.0), 0.05),
        ]);
        // Far cluttered world so self `APART` takes the unbaked path (`check_hierarchy_world`).
        let world_far = World::new(vec![
            Obstacle::sphere(Vec3::new(1_200_000.0, 100.0, 0.0), 0.05),
            Obstacle::sphere(Vec3::new(1_200_000.0, 101.0, 0.0), 0.05),
            Obstacle::sphere(Vec3::new(1_200_000.0, 102.0, 0.0), 0.05),
            Obstacle::sphere(Vec3::new(1_200_000.0, 103.0, 0.0), 0.05),
        ]);
        let prepared =
            crate::cpu::prepare(&robot, &[World::default(), world_near, world_far]).unwrap();
        let held = probe_hold_b(&robot);
        let mut s_hier = lanes_hier.scratch();
        let mut s_flat = lanes_flat.scratch();

        let big_x = 1_200_000.0f32;
        let big_x_next = big_x + 0.125;
        for hit_lane in 0..LANES {
            // 1) World sole-hit at large X.
            let mut batch_w = Vec::with_capacity(LANES * robot.dof());
            let mut margin = [0.0f32; LANES];
            for (l, slot) in margin.iter_mut().enumerate() {
                if l == hit_lane {
                    batch_w.extend_from_slice(&probe_q(
                        &robot,
                        [big_x_next, 0.0, 0.0],
                        [big_x, -50.0, 0.0],
                    ));
                    *slot = 0.05;
                } else {
                    batch_w.extend_from_slice(&probe_q(
                        &robot,
                        [big_x, 10.0, 0.0],
                        [big_x, -50.0, 0.0],
                    ));
                    *slot = 0.01 * (l as f32 + 1.0);
                }
            }
            let kf = lanes_flat.test_keeps(
                lanes_flat.level(),
                &prepared[1],
                &batch_w,
                margin,
                [0.0; LANES],
                None,
                &mut s_flat,
            );
            let kh = lanes_hier.test_keeps(
                lanes_hier.level(),
                &prepared[1],
                &batch_w,
                margin,
                [0.0; LANES],
                None,
                &mut s_hier,
            );
            let kh_held = lanes_hier.test_keeps_held(
                lanes_hier.level(),
                Some(1),
                &held,
                &prepared[1],
                &batch_w,
                margin,
                [0.0; LANES],
                None,
                &mut s_hier,
            );
            assert!(
                !kf,
                "lane {hit_lane}: flat must reject large-X world margin breach"
            );
            assert_eq!(
                kh, kf,
                "lane {hit_lane}: hierarchy missed large-X world margin breach"
            );
            assert_eq!(
                kh_held, kf,
                "lane {hit_lane}: held hierarchy missed large-X world margin breach"
            );

            // 2) Self sole-hit at large X: baked (`World::default()`), unbaked (`world_far`), and held.
            let mut batch_s = Vec::with_capacity(LANES * robot.dof());
            let mut apart = [0.0f32; LANES];
            for (l, slot) in apart.iter_mut().enumerate() {
                if l == hit_lane {
                    batch_s.extend_from_slice(&probe_q(
                        &robot,
                        [big_x_next, 0.0, 0.0],
                        [big_x, 0.0, 0.0],
                    ));
                    *slot = 0.05;
                } else {
                    batch_s.extend_from_slice(&probe_q(
                        &robot,
                        [big_x, 10.0, 0.0],
                        [big_x, 0.0, 0.0],
                    ));
                    *slot = 0.01 * (l as f32 + 1.0);
                }
            }
            for (label, w_idx) in [("self-only", 0usize), ("cluttered", 2usize)] {
                let kf_s = lanes_flat.test_keeps(
                    lanes_flat.level(),
                    &prepared[w_idx],
                    &batch_s,
                    [0.0; LANES],
                    apart,
                    None,
                    &mut s_flat,
                );
                let kh_s = lanes_hier.test_keeps(
                    lanes_hier.level(),
                    &prepared[w_idx],
                    &batch_s,
                    [0.0; LANES],
                    apart,
                    None,
                    &mut s_hier,
                );
                let kh_sh = lanes_hier.test_keeps_held(
                    lanes_hier.level(),
                    Some(w_idx),
                    &held,
                    &prepared[w_idx],
                    &batch_s,
                    [0.0; LANES],
                    apart,
                    None,
                    &mut s_hier,
                );
                assert!(
                    !kf_s,
                    "lane {hit_lane} ({label}): flat must reject large-X self apart breach"
                );
                assert_eq!(
                    kh_s, kf_s,
                    "lane {hit_lane} ({label}): hierarchy missed large-X self apart breach"
                );
                assert_eq!(
                    kh_sh, kf_s,
                    "lane {hit_lane} ({label}): held hierarchy missed large-X self apart breach"
                );
            }

            // 3) Clearance (`aabb_beyond`) at large X must match flat bit-for-bit.
            let mut out_f = vec![[0.0; 2]; LANES];
            let mut out_h = vec![[0.0; 2]; LANES];
            lanes_flat.clearance_at(
                lanes_flat.level(),
                &prepared[0],
                &batch_s,
                &mut out_f,
                &mut s_flat,
            );
            lanes_hier.clearance_at(
                lanes_hier.level(),
                &prepared[0],
                &batch_s,
                &mut out_h,
                &mut s_hier,
            );
            assert_eq!(
                out_h, out_f,
                "lane {hit_lane}: hierarchy clearance diverged from flat at large X"
            );
        }
    }

    #[test]
    fn fk_shortcuts_match_general_arithmetic_including_signed_zero() {
        let robot = fixtures::panda();
        let lanes_fast = Lanes::new(&robot);
        // Disable every FK shortcut (`FixedIdentity`, `identity_origin`, `unit_curve`, sparse `Trans`)
        // to compare against un-specialized general arithmetic bit-for-bit.
        let mut lanes_general = lanes_fast.clone();
        for link in &mut lanes_general.links {
            link.joint = match link.joint.clone() {
                Joint::FixedIdentity { trans } => Joint::Fixed {
                    rot: Mat3::IDENTITY,
                    trans: Trans::Vec(trans.as_vec()),
                },
                Joint::Fixed { rot, trans } => Joint::Fixed {
                    rot,
                    trans: Trans::Vec(trans.as_vec()),
                },
                Joint::RevoluteZ {
                    dof,
                    curve,
                    trans,
                    origin,
                    negative,
                    ..
                } => Joint::RevoluteZ {
                    dof,
                    curve,
                    unit_curve: false,
                    trans: Trans::Vec(trans.as_vec()),
                    origin,
                    negative,
                    identity_origin: false,
                },
                other @ (Joint::Revolute { .. } | Joint::Prismatic { .. }) => other,
            };
        }
        let world = scene(1.0);
        let prepared = crate::cpu::prepare(&robot, &[World::default(), world]).unwrap();
        let n = robot.dof();
        let mut rng = Rng::new(99);
        let mut batch = Vec::with_capacity(LANES * n);
        // Include exact +0.0 and -0.0 configurations alongside default and random ones.
        batch.extend(std::iter::repeat_n(-0.0f32, n));
        batch.extend(std::iter::repeat_n(0.0f32, n));
        batch.extend_from_slice(robot.default_q());
        for _ in 3..LANES {
            batch.extend((0..n).map(|j| rng.range(robot.lower[j], robot.upper[j])));
        }
        let mut sf = lanes_fast.scratch();
        let mut sg = lanes_general.scratch();
        for (wi, w) in prepared.iter().enumerate() {
            let (mut out_f, mut out_g) = (vec![[0.0; 2]; LANES], vec![[0.0; 2]; LANES]);
            lanes_fast.clearance_at(lanes_fast.level(), w, &batch, &mut out_f, &mut sf);
            lanes_general.clearance_at(lanes_general.level(), w, &batch, &mut out_g, &mut sg);
            for (l, (a, b)) in out_f.iter().zip(&out_g).enumerate() {
                assert_eq!(
                    [a[0].to_bits(), a[1].to_bits()],
                    [b[0].to_bits(), b[1].to_bits()],
                    "world {wi} lane {l}: FK shortcut clearance bits differed: {a:?} vs {b:?}"
                );
            }
            for margin in [[0.0; LANES], [0.02; LANES]] {
                let kf = lanes_fast.test_keeps(
                    lanes_fast.level(),
                    w,
                    &batch,
                    margin,
                    [0.01; LANES],
                    None,
                    &mut sf,
                );
                let kg = lanes_general.test_keeps(
                    lanes_general.level(),
                    w,
                    &batch,
                    margin,
                    [0.01; LANES],
                    None,
                    &mut sg,
                );
                assert_eq!(kf, kg, "world {wi}: FK shortcut keeps differed");
            }
        }
    }
}
