//! Exact triangle-mesh distance, dual-tree AABB BVH, certified projection gaps and
//! lazy winding-number containment for link-pair reachability and qualification.

use std::borrow::Cow;
use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::{Arc, OnceLock};

use glam::{DMat3, DVec3, Mat3, Quat, Vec3};
use parry3d::math::{Pose, Vector};
use parry3d::query::ClosestPoints;
use parry3d::query::details::closest_points_support_map_support_map;
use parry3d::shape::{Ball, ConvexPolyhedron, SupportMap};
use rayon::prelude::*;

use crate::description::{Geometry, TriMesh};
use crate::robot::{JointKind, Robot};
use crate::spheres;
use crate::winding::Surface;

/// Exact squared distance from `p` to segment `(a, b)`.
fn point_seg_dist2(p: DVec3, a: DVec3, b: DVec3) -> f64 {
    let ab = b - a;
    let len2 = ab.length_squared();
    if len2 == 0.0 {
        return p.distance_squared(a);
    }
    let t = ((p - a).dot(ab) / len2).clamp(0.0, 1.0);
    p.distance_squared(a + ab * t)
}

/// Exact squared distance from `p` to triangle `(a, b, c)` (Ericson, Real-Time Collision
/// Detection).
fn point_tri_dist2(p: DVec3, a: DVec3, b: DVec3, c: DVec3) -> f64 {
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return p.distance_squared(a);
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return p.distance_squared(b);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 && d1 - d3 > 0.0 {
        return p.distance_squared(a + ab * (d1 / (d1 - d3)));
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return p.distance_squared(c);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 && d2 - d6 > 0.0 {
        return p.distance_squared(a + ac * (d2 / (d2 - d6)));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 >= d3 && d5 >= d6 && (d4 - d3) + (d5 - d6) > 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return p.distance_squared(b + (c - b) * w);
    }
    let sum = va + vb + vc;
    if sum <= 8.0 * f64::EPSILON * (va.abs() + vb.abs() + vc.abs()) {
        return point_seg_dist2(p, a, b)
            .min(point_seg_dist2(p, b, c))
            .min(point_seg_dist2(p, c, a));
    }
    let inv = 1.0 / sum;
    p.distance_squared(a + ab * (vb * inv) + ac * (vc * inv))
}

/// Exact squared distance between segments `(p1, q1)` and `(p2, q2)`.
fn seg_seg_dist2(p1: DVec3, q1: DVec3, p2: DVec3, q2: DVec3) -> f64 {
    let (d1, d2, r) = (q1 - p1, q2 - p2, p1 - p2);
    let (a, e, f) = (d1.length_squared(), d2.length_squared(), d2.dot(r));
    let (s, t) = if a == 0.0 && e == 0.0 {
        (0.0, 0.0)
    } else if a == 0.0 {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else if e == 0.0 {
        ((-d1.dot(r) / a).clamp(0.0, 1.0), 0.0)
    } else {
        let (b, c) = (d1.dot(d2), d1.dot(r));
        let denom = a * e - b * b;
        let mut s = if denom > 8.0 * f64::EPSILON * a * e {
            ((b * f - c * e) / denom).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let mut t = (b * s + f) / e;
        if t < 0.0 {
            t = 0.0;
            s = (-c / a).clamp(0.0, 1.0);
        } else if t > 1.0 {
            t = 1.0;
            s = ((b - c) / a).clamp(0.0, 1.0);
        }
        (s, t)
    };
    (p1 + d1 * s).distance_squared(p2 + d2 * t)
}

/// Whether segment `(p, q)` pierces the interior or boundary of triangle `(a, b, c)` across its
/// plane. Coplanar and touching contacts are caught by vertex-triangle and edge-edge distance.
fn seg_pierces_tri(p: DVec3, q: DVec3, [a, b, c]: [DVec3; 3]) -> bool {
    // Adaptive orientation predicates retain the sign even for a nearly coplanar tetrahedron.
    let point = |p: DVec3| robust::Coord3D {
        x: p.x,
        y: p.y,
        z: p.z,
    };
    let [p, q, a, b, c] = [p, q, a, b, c].map(point);
    let (dp, dq) = (robust::orient3d(a, b, c, p), robust::orient3d(a, b, c, q));
    if !((dp < 0.0 && dq > 0.0) || (dp > 0.0 && dq < 0.0)) {
        return false;
    }
    let sides = [(a, b), (b, c), (c, a)].map(|(u, v)| robust::orient3d(p, q, u, v));
    sides.iter().all(|&x| x >= 0.0) || sides.iter().all(|&x| x <= 0.0)
}

/// Exact squared distance between two 3D triangles (`0.0` iff they touch or intersect).
fn tri_tri_dist2(a: [DVec3; 3], b: [DVec3; 3]) -> f64 {
    for i in 0..3 {
        let j = (i + 1) % 3;
        if seg_pierces_tri(a[i], a[j], b) || seg_pierces_tri(b[i], b[j], a) {
            return 0.0;
        }
    }
    let mut best = f64::INFINITY;
    for i in 0..3 {
        best = best
            .min(point_tri_dist2(a[i], b[0], b[1], b[2]))
            .min(point_tri_dist2(b[i], a[0], a[1], a[2]));
        if best == 0.0 {
            return 0.0;
        }
    }
    for i in 0..3 {
        let (a0, a1) = (a[i], a[(i + 1) % 3]);
        for j in 0..3 {
            best = best.min(seg_seg_dist2(a0, a1, b[j], b[(j + 1) % 3]));
            if best == 0.0 {
                return 0.0;
            }
        }
    }
    best
}

#[derive(Clone, Copy)]
struct BvhNode {
    min: Vec3,
    max: Vec3,
    first: u32,
    count: u32,
}

/// Binary AABB BVH over a link's triangles, built lazily only when convex hulls meet.
pub(super) struct ExactBvh {
    nodes: Vec<BvhNode>,
    tris: Vec<[DVec3; 3]>,
}

impl ExactBvh {
    fn from_meshes(meshes: &[TriMesh]) -> Self {
        let mut tris = Vec::new();
        for m in meshes {
            for &[i0, i1, i2] in &m.triangles {
                tris.push([
                    m.vertices[i0 as usize].as_dvec3(),
                    m.vertices[i1 as usize].as_dvec3(),
                    m.vertices[i2 as usize].as_dvec3(),
                ]);
            }
        }
        let mut bvh = Self {
            nodes: Vec::with_capacity(tris.len().saturating_mul(2)),
            tris,
        };
        if !bvh.tris.is_empty() {
            let n = bvh.tris.len();
            bvh.nodes.push(BvhNode {
                min: Vec3::ZERO,
                max: Vec3::ZERO,
                first: 0,
                count: u32::try_from(n).expect("mesh triangle count fits in u32"),
            });
            bvh.build(0, 0, n);
        }
        bvh
    }

    fn build(&mut self, node: usize, start: usize, end: usize) {
        let (mut lo, mut hi) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        for tri in &self.tris[start..end] {
            for v in tri {
                let vf = v.as_vec3();
                lo = lo.min(vf);
                hi = hi.max(vf);
            }
        }
        (self.nodes[node].min, self.nodes[node].max) = (lo, hi);
        let count = end - start;
        if count <= 4 {
            self.nodes[node].first = u32::try_from(start).expect("triangle offset fits in u32");
            self.nodes[node].count = u32::try_from(count).expect("leaf size fits in u32");
            return;
        }
        let ext = hi - lo;
        let axis = if ext.x >= ext.y && ext.x >= ext.z {
            0
        } else if ext.y >= ext.z {
            1
        } else {
            2
        };
        let split = 0.5 * (f64::from(lo[axis]) + f64::from(hi[axis]));
        let mut mid = start;
        for i in start..end {
            let c = (self.tris[i][0][axis] + self.tris[i][1][axis] + self.tris[i][2][axis]) / 3.0;
            if c < split {
                self.tris.swap(i, mid);
                mid += 1;
            }
        }
        if mid == start || mid == end {
            mid = start + count / 2;
        }
        let left = self.nodes.len();
        let blank = BvhNode {
            min: Vec3::ZERO,
            max: Vec3::ZERO,
            first: 0,
            count: 0,
        };
        self.nodes.push(blank);
        self.nodes.push(blank);
        self.nodes[node].first = u32::try_from(left).expect("BVH node index fits in u32");
        self.nodes[node].count = 0;
        self.build(left, start, mid);
        self.build(left + 1, mid, end);
    }
}

#[derive(Clone, Copy)]
struct Placement {
    r: DMat3,
    abs_r: DMat3,
    t: DVec3,
}

impl Placement {
    fn new((rot, pos): (Mat3, Vec3)) -> Self {
        let r = rot.as_dmat3();
        Self {
            r,
            abs_r: r.abs(),
            t: pos.as_dvec3(),
        }
    }

    fn bounds(&self, node: &BvhNode) -> (DVec3, DVec3) {
        let (lo, hi) = (node.min.as_dvec3(), node.max.as_dvec3());
        let c = self.r * ((lo + hi) * 0.5) + self.t;
        let scale = self.abs_r * lo.abs().max(hi.abs()) + self.t.abs();
        let h = self.abs_r * ((hi - lo) * 0.5) + scale * (16.0 * f64::EPSILON);
        (c - h, c + h)
    }
}

struct PlacedPair(Placement, Placement);

impl PlacedPair {
    fn box_lb2(&self, a: &BvhNode, b: &BvhNode) -> f64 {
        let (alo, ahi) = self.0.bounds(a);
        let (blo, bhi) = self.1.bounds(b);
        let gap = (blo - ahi).max(alo - bhi).max(DVec3::ZERO);
        gap.length_squared() * (1.0 - 8.0 * f64::EPSILON)
    }

    fn push_children(
        &self,
        (a, b): (&ExactBvh, &ExactBvh),
        (ia, ib): (u32, u32),
        best_d2: f64,
        stack: &mut Vec<(f64, u32, u32)>,
    ) {
        let (na, nb) = (&a.nodes[ia as usize], &b.nodes[ib as usize]);
        let split_a = if na.count == 0 && nb.count == 0 {
            (na.max - na.min).length_squared() >= (nb.max - nb.min).length_squared()
        } else {
            na.count == 0
        };
        let (p0, p1) = if split_a {
            let l = na.first;
            (
                (self.box_lb2(&a.nodes[l as usize], nb), l, ib),
                (self.box_lb2(&a.nodes[(l + 1) as usize], nb), l + 1, ib),
            )
        } else {
            let l = nb.first;
            (
                (self.box_lb2(na, &b.nodes[l as usize]), ia, l),
                (self.box_lb2(na, &b.nodes[(l + 1) as usize]), ia, l + 1),
            )
        };
        let (near, far) = if p0.0 <= p1.0 { (p0, p1) } else { (p1, p0) };
        if far.0 <= best_d2 {
            stack.push(far);
        }
        if near.0 <= best_d2 {
            stack.push(near);
        }
    }
}

/// A finite cutoff can exclude every leaf without observing any distance. Only a certified
/// separating axis (or enclosing boxes) may exclude triangles in a bounded query.
#[derive(Debug, PartialEq)]
pub(super) enum SurfaceDistance {
    Observed(f64),
    BeyondLimit,
    Unresolved,
}

/// A projection gap is a lower bound even for a nearly degenerate triangle. Face normals,
/// edge cross products and in-plane edge normals cover skew and coplanar triangles. Failure
/// to find a sufficient gap says nothing about intersection.
fn triangle_gap(a: &[DVec3; 3], b: &[DVec3; 3], limit: f64, roundoff: f64) -> bool {
    let edges = |t: &[DVec3; 3]| [t[1] - t[0], t[2] - t[1], t[0] - t[2]];
    let (ea, eb) = (edges(a), edges(b));
    let (na, nb) = (ea[0].cross(ea[1]), eb[0].cross(eb[1]));
    let separates = |axis: DVec3| {
        let interval = |v: &[DVec3; 3]| {
            let [p, q, r] = v.map(|x| x.dot(axis));
            (p.min(q).min(r), p.max(q).max(r))
        };
        let ((al, ah), (bl, bh)) = (interval(a), interval(b));
        let gap = (al - bh).max(bl - ah);
        gap > limit * (axis.length() * (1.0 + 4.0 * f64::EPSILON))
            + roundoff * axis.abs().element_sum()
    };
    separates(na)
        || separates(nb)
        || ea
            .iter()
            .any(|&e| eb.iter().any(|&f| separates(e.cross(f))))
        || ea.iter().any(|&e| separates(na.cross(e)))
        || eb.iter().any(|&e| separates(nb.cross(e)))
}

pub(super) fn bvh_distance(
    a: &ExactBvh,
    b: &ExactBvh,
    pose_a: (Mat3, Vec3),
    pose_b: (Mat3, Vec3),
    limit: f64,
) -> SurfaceDistance {
    if a.nodes.is_empty() || b.nodes.is_empty() {
        return SurfaceDistance::Unresolved;
    }
    let pair = PlacedPair(Placement::new(pose_a), Placement::new(pose_b));
    // Covers rounding the two poses, the vertex projections and their difference even when
    // large opposing terms cancel. All mesh coordinates and pose entries start as f32.
    let extent = |p: Placement, n: &BvhNode| {
        (p.abs_r * n.min.abs().max(n.max.abs()).as_dvec3() + p.t.abs()).max_element()
    };
    let roundoff =
        64.0 * f64::EPSILON * (extent(pair.0, &a.nodes[0]) + extent(pair.1, &b.nodes[0]));
    let cutoff2 = (limit * limit).next_up();
    let mut best = f64::INFINITY;
    let mut unresolved = false;
    let mut stack = vec![(pair.box_lb2(&a.nodes[0], &b.nodes[0]), 0u32, 0u32)];
    while let Some((lb2, ia, ib)) = stack.pop() {
        let prune = cutoff2.min(best);
        if lb2 > prune {
            continue;
        }
        let (na, nb) = (&a.nodes[ia as usize], &b.nodes[ib as usize]);
        if na.count == 0 || nb.count == 0 {
            pair.push_children((a, b), (ia, ib), prune, &mut stack);
            continue;
        }
        let (sa, sb) = (na.first as usize, nb.first as usize);
        for ta in &a.tris[sa..sa + na.count as usize] {
            let va = ta.map(|v| pair.0.r * v + pair.0.t);
            for tb in &b.tris[sb..sb + nb.count as usize] {
                let vb = tb.map(|v| pair.1.r * v + pair.1.t);
                if limit.is_finite() && triangle_gap(&va, &vb, limit, roundoff) {
                    continue;
                }
                let d2 = tri_tri_dist2(va, vb);
                if d2 == 0.0 {
                    return SurfaceDistance::Observed(0.0);
                }
                if d2 <= cutoff2 {
                    best = best.min(d2);
                } else {
                    unresolved = true;
                }
            }
        }
    }
    if best.is_finite() {
        SurfaceDistance::Observed(best.sqrt())
    } else if unresolved {
        SurfaceDistance::Unresolved
    } else {
        SurfaceDistance::BeyondLimit
    }
}

/// GJK proposes a direction. A quickhull may omit original corners.
enum Support {
    Cloud(Vec<Vector>),
    Hull(ConvexPolyhedron),
}

impl SupportMap for Support {
    fn local_support_point(&self, dir: Vector) -> Vector {
        match self {
            Self::Cloud(points) => *points
                .iter()
                .max_by(|a, b| a.dot(dir).total_cmp(&b.dot(dir)))
                .expect("a body's point cloud is nonempty"),
            Self::Hull(hull) => hull.local_support_point(dir),
        }
    }
}

/// Tight bounding ball of `verts`: AABB center refined by 12 subgradient steps, exact max radius.
fn tight_ball(verts: &[Vec3]) -> (Vec3, f64, (Vec3, Vec3)) {
    let (lo, hi) = verts
        .iter()
        .fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(lo, hi), &v| {
            (lo.min(v), hi.max(v))
        });
    let mut center = (0.5 * (lo + hi)).as_dvec3();
    let mut best_c = center;
    let mut best_r = verts
        .iter()
        .map(|v| v.as_dvec3().distance(center))
        .fold(0.0, f64::max);
    for step in 0..12 {
        let mut far = verts[0].as_dvec3();
        let mut dmax = -1.0;
        for v in verts {
            let vd = v.as_dvec3();
            let d = vd.distance(center);
            if d > dmax {
                dmax = d;
                far = vd;
            }
        }
        if dmax < best_r {
            best_r = dmax;
            best_c = center;
        }
        center += (far - center) * (0.5 / (f64::from(step) + 2.0));
    }
    let cf = best_c.as_vec3();
    let radius = verts
        .iter()
        .map(|v| v.as_dvec3().distance(cf.as_dvec3()).next_up())
        .fold(0.0, f64::max);
    (cf, radius, (lo, hi))
}

/// Joint-independent geometry data shared across links with identical meshes (e.g. left/right
/// arms of a two-arm robot), so convex hulls, BVHs and winding solids build once per unique mesh.
struct SharedMesh<'a> {
    meshes: Cow<'a, [TriMesh]>,
    support: Support,
    vertices: Vec<Vec3>,
    ball: (Vec3, f64),
    aabb: (Vec3, Vec3),
    shells: OnceLock<Option<Vec<Shell>>>,
    bvh: OnceLock<ExactBvh>,
}

impl<'a> SharedMesh<'a> {
    fn new(meshes: Cow<'a, [TriMesh]>) -> Option<Self> {
        let verts: Vec<Vec3> = meshes
            .iter()
            .flat_map(|m| m.vertices.iter().copied())
            .collect();
        let has_tris = meshes.iter().any(|m| !m.triangles.is_empty());
        if verts.is_empty() || !has_tris {
            return None;
        }
        let mut vertices = verts;
        vertices.sort_unstable_by(|a, b| {
            a.x.total_cmp(&b.x)
                .then(a.y.total_cmp(&b.y))
                .then(a.z.total_cmp(&b.z))
        });
        vertices.dedup();
        let (center, radius, aabb) = tight_ball(&vertices);
        let support = (vertices.len() > 48)
            .then(|| ConvexPolyhedron::from_convex_hull(&vertices))
            .flatten()
            .map_or_else(|| Support::Cloud(vertices.clone()), Support::Hull);
        Some(Self {
            meshes,
            support,
            vertices,
            ball: (center, radius),
            aabb,
            shells: OnceLock::new(),
            bvh: OnceLock::new(),
        })
    }
}

/// A link's geometry prepared for exact pair queries; triangle BVH and winding solids build lazily.
pub(super) struct Body<'a> {
    shared: Arc<SharedMesh<'a>>,
    pub(super) mesh_error: f64,
    pub(super) source_is_surface: bool,
    pub(super) ball: (Vec3, f64),

    /// Vertex-exact swept ball around the link's own revolute joint axis, and max perpendicular
    /// radius from that axis (avoids overestimating axial roll joints by link length).
    pub(super) axial_ball: Option<(DVec3, f64)>,
    pub(super) max_rho_0: f64,
}

impl<'a> Body<'a> {
    fn from_shared(shared: Arc<SharedMesh<'a>>, joint: JointKind, mesh_error: f64) -> Self {
        let (axial_ball, max_rho_0) = match joint {
            JointKind::Revolute { axis, .. } => {
                let u = axis.as_dvec3().normalize();
                let (mut zlo, mut zhi, mut max_rho) = (f64::INFINITY, f64::NEG_INFINITY, 0.0f64);
                for m in shared.meshes.iter() {
                    for &v in &m.vertices {
                        let vd = v.as_dvec3();
                        let z = vd.dot(u);
                        zlo = zlo.min(z);
                        zhi = zhi.max(z);
                        max_rho = max_rho.max((vd - u * z).length());
                    }
                }
                let zm = 0.5 * (zlo + zhi);
                let mut ra = 0.0f64;
                for m in shared.meshes.iter() {
                    for &v in &m.vertices {
                        let vd = v.as_dvec3();
                        let z = vd.dot(u);
                        ra = ra.max((z - zm).hypot((vd - u * z).length()));
                    }
                }
                (Some((u * zm, ra)), max_rho)
            }
            JointKind::Fixed | JointKind::Prismatic { .. } => (None, shared.ball.1),
        };
        Self {
            mesh_error,
            source_is_surface: true,
            ball: (shared.ball.0, shared.ball.1 + mesh_error),

            shared,
            axial_ball: axial_ball.map(|(c, r)| (c, r + mesh_error)),
            max_rho_0: max_rho_0 + mesh_error,
        }
    }

    pub(super) fn bvh(&self) -> &ExactBvh {
        self.shared
            .bvh
            .get_or_init(|| ExactBvh::from_meshes(&self.shared.meshes))
    }

    pub(super) fn vertex(&self) -> Vec3 {
        self.shared.vertices[0]
    }

    fn shells(&self) -> Option<&[Shell]> {
        self.shared
            .shells
            .get_or_init(|| shells(&self.shared.meshes))
            .as_deref()
    }
}

struct Shell {
    seed: Vec3,
    bounds: (Vec3, Vec3),
    surface: Option<Surface>,
}

fn shells(meshes: &[TriMesh]) -> Option<Vec<Shell>> {
    use parry3d::shape::{TriMesh as IndexedMesh, TriMeshFlags};
    let mut out = Vec::new();
    for m in meshes {
        if m.triangles.is_empty() {
            continue;
        }
        let flags = TriMeshFlags::MERGE_DUPLICATE_VERTICES | TriMeshFlags::CONNECTED_COMPONENTS;
        let indexed =
            IndexedMesh::with_flags(m.vertices.clone(), m.triangles.clone(), flags).ok()?;
        if indexed.indices().len() != m.triangles.len() {
            return None;
        }
        let pieces = indexed.connected_components()?.to_mesh_buffers(&indexed);
        for (vertices, triangles) in pieces {
            let piece = TriMesh {
                vertices,
                triangles,
            };
            let seed = piece.vertices[0];
            let bounds = piece
                .vertices
                .iter()
                .fold((seed, seed), |(lo, hi), &p| (lo.min(p), hi.max(p)));
            let surface = spheres::closed(std::slice::from_ref(&piece))
                .is_ok()
                .then(|| Surface::new(&piece.vertices, &piece.triangles));
            out.push(Shell {
                seed,
                bounds,
                surface,
            });
        }
    }
    Some(out)
}

fn mesh_hash(meshes: &[TriMesh]) -> u64 {
    let mut h = DefaultHasher::new();
    meshes.len().hash(&mut h);
    for m in meshes {
        m.vertices.len().hash(&mut h);
        m.triangles.len().hash(&mut h);
        for v in &m.vertices {
            v.x.to_bits().hash(&mut h);
            v.y.to_bits().hash(&mut h);
            v.z.to_bits().hash(&mut h);
        }
        for t in &m.triangles {
            t.hash(&mut h);
        }
    }
    h.finish()
}

fn meshes_equal(a: &[TriMesh], b: &[TriMesh]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            x.vertices.len() == y.vertices.len()
                && x.triangles == y.triangles
                && x.vertices
                    .iter()
                    .zip(&y.vertices)
                    .all(|(u, v)| u.to_array().map(f32::to_bits) == v.to_array().map(f32::to_bits))
        })
}

/// Builds `Body` for every link marked in `used`, deduplicating identical link meshes so symmetric
/// multi-arm robots construct each unique convex hull and lazy BVH once.
pub(super) fn build_bodies<'a>(
    robot: &Robot,
    geometry: &'a [Vec<TriMesh>],
    used: &[bool],
) -> Vec<Option<Body<'a>>> {
    let mut unique: Vec<Cow<'a, [TriMesh]>> = Vec::new();
    let mut buckets: HashMap<u64, Vec<usize>> = HashMap::new();
    let mut slot: Vec<Option<usize>> = vec![None; geometry.len()];
    for (l, meshes) in geometry.iter().enumerate() {
        if !used[l] || !meshes.iter().any(|m| !m.triangles.is_empty()) {
            continue;
        }
        let Some(source) = robot.links[l].proof_meshes(meshes) else {
            continue;
        };
        let h = mesh_hash(&source);
        let entry = buckets.entry(h).or_default();
        if let Some(&id) = entry.iter().find(|&&id| meshes_equal(&unique[id], &source)) {
            slot[l] = Some(id);
        } else {
            let id = unique.len();
            unique.push(source);
            entry.push(id);
            slot[l] = Some(id);
        }
    }
    let built: Vec<Option<Arc<SharedMesh<'a>>>> = unique
        .into_par_iter()
        .map(|m| SharedMesh::new(m).map(Arc::new))
        .collect();
    slot.into_par_iter()
        .enumerate()
        .map(|(l, id)| {
            let shared = Arc::clone(built[id?].as_ref()?);
            let link = &robot.links[l];
            let mut body = Body::from_shared(shared, link.joint, link.mesh_error());
            body.source_is_surface = !link
                .shapes
                .iter()
                .any(|s| matches!(s.geometry, Geometry::ConvexHull(_)));
            Some(body)
        })
        .collect()
}

/// Upper support of every original vertex along a world axis. For the returned f32 poses and
/// axis, their products in f64 are exact. The remaining dot products and sums have fewer than
/// 16 roundings on any path. Bound their absolute error with the sum of absolute terms, including
/// the translation separately so cancellation cannot hide error.
fn support_upper(body: &Body, (r, t): (Mat3, Vec3), axis: DVec3) -> f64 {
    let r = r.as_dmat3().transpose();
    let local = r * axis;
    let top = body
        .shared
        .vertices
        .iter()
        .map(|v| local.dot(v.as_dvec3()))
        .fold(f64::NEG_INFINITY, f64::max);
    let (lo, hi) = body.shared.aabb;
    let ext = lo.abs().max(hi.abs()).as_dvec3();
    let mag = (r.abs() * axis.abs()).dot(ext) + t.as_dvec3().abs().dot(axis.abs());
    (top + axis.dot(t.as_dvec3()) + 16.0 * f64::EPSILON * mag).next_up()
}

/// Both support values round outwards, the axis length rounds up, and the gap rounds down.
fn projected_gap(top_a: f64, top_b_reversed: f64, axis: DVec3) -> f64 {
    let length = (axis.length() * (1.0 + 4.0 * f64::EPSILON)).next_up();
    if !length.is_finite() || length == 0.0 || !top_a.is_finite() || !top_b_reversed.is_finite() {
        return 0.0;
    }
    ((-top_b_reversed - top_a).next_down() / length)
        .next_down()
        .max(0.0)
}

fn candidate_axis(a: Pose, b: Pose, sa: &Support, sb: &impl SupportMap) -> Option<DVec3> {
    let ClosestPoints::WithinMargin(x, y) =
        closest_points_support_map_support_map(&a.inv_mul(&b), sa, sb, f32::MAX)
    else {
        return None;
    };
    Some((b.transform_point(y) - a.transform_point(x)).as_dvec3())
}

pub(super) fn hull_distance(a: &Body, b: &Body, pa: (Mat3, Vec3), pb: (Mat3, Vec3)) -> f64 {
    let pose = |(r, t): (Mat3, Vec3)| Pose::from_parts(t, Quat::from_mat3(&r));
    let Some(axis) = candidate_axis(pose(pa), pose(pb), &a.shared.support, &b.shared.support)
    else {
        return 0.0;
    };
    projected_gap(
        support_upper(a, pa, axis),
        support_upper(b, pb, -axis),
        axis,
    ) - a.mesh_error
        - b.mesh_error
}

pub(super) fn ball_hull_distance(c: DVec3, r: f64, body: &Body, pose: (Mat3, Vec3)) -> f64 {
    let Some(axis) = candidate_axis(
        Pose::from_parts(pose.1, Quat::from_mat3(&pose.0)),
        Pose::from_translation(c.as_vec3()),
        &body.shared.support,
        &Ball::new(0.0),
    ) else {
        return 0.0;
    };
    let top = (-axis.dot(c) + 8.0 * f64::EPSILON * axis.abs().dot(c.abs())).next_up();
    (projected_gap(support_upper(body, pose, axis), top, axis) - r - body.mesh_error).next_down()
}

pub(super) fn inside_pair(
    body_a: &Body,
    body_b: &Body,
    (ra, pa): (Mat3, Vec3),
    (rb, pb): (Mat3, Vec3),
) -> Option<bool> {
    let test = |from: &Body, to: &Body, rf: Mat3, rt: Mat3, delta: Vec3| {
        let mut result = Some(false);
        for source in from.shells()? {
            let p = rt.transpose() * (rf * source.seed + delta);
            for target in to.shells()? {
                let (lo, hi) = target.bounds;
                if p.cmplt(lo).any() || p.cmpgt(hi).any() {
                    continue;
                }
                match &target.surface {
                    Some(surface) if surface.number(p) != 0 => return Some(true),
                    Some(_) => {}
                    None => result = None,
                }
            }
        }
        result
    };
    let a = test(body_a, body_b, ra, rb, pa - pb);
    if a == Some(true) {
        return a;
    }
    let b = test(body_b, body_a, rb, ra, pb - pa);
    if b == Some(true) { b } else { a.and(b) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::description::Geometry;

    #[test]
    fn a_hull_gap_never_exceeds_the_distance_between_cube_faces() {
        let side = 1.0 / 4096.0;
        let meshes = [Geometry::Box {
            half: Vec3::splat(side * 0.5),
        }
        .mesh()
        .unwrap()];
        let body = Body::from_shared(
            Arc::new(SharedMesh::new(Cow::Borrowed(&meshes)).unwrap()),
            JointKind::Fixed,
            0.0,
        );
        let origin = (Mat3::IDENTITY, Vec3::ZERO);
        for centers in [2.5 * side, side] {
            let translated = (Mat3::IDENTITY, Vec3::X * centers);
            let gap = hull_distance(&body, &body, origin, translated);
            assert!(
                gap <= f64::from(centers - side),
                "axis gap {gap} exceeds the face separation"
            );
        }
    }

    #[test]
    fn containment_checks_every_shell_even_beside_open_geometry() {
        let cube = |half, x| {
            let mut mesh = Geometry::Box {
                half: Vec3::splat(half),
            }
            .mesh()
            .unwrap();
            for v in &mut mesh.vertices {
                v.x += x;
            }
            mesh
        };
        let outside = cube(0.1, 4.0);
        let inside = cube(0.1, 0.0);
        let housing = cube(1.0, 0.0);
        let mut open = cube(0.1, 8.0);
        open.triangles.truncate(1);
        let mut both = outside;
        both.append(inside.clone());
        let placed = (Mat3::IDENTITY, Vec3::ZERO);
        let cases = [
            (vec![both], vec![housing.clone()]),
            (vec![inside], vec![housing, open]),
        ];
        let hits = cases.map(|(a, b)| {
            let body = |m| {
                Body::from_shared(
                    Arc::new(SharedMesh::new(Cow::Borrowed(m)).unwrap()),
                    JointKind::Fixed,
                    0.0,
                )
            };
            inside_pair(&body(&a), &body(&b), placed, placed)
        });
        assert_eq!(
            hits,
            [Some(true), Some(true)],
            "the inner cube lies inside each housing"
        );
    }

    #[test]
    fn crossing_small_triangles_have_zero_distance() {
        for scale in [1e-7, 1e-4, 1.0] {
            let a = [DVec3::ZERO, DVec3::X, DVec3::Y].map(|v| scale * v);
            let b = [
                DVec3::new(0.25, 0.25, -1.0),
                DVec3::new(0.25, 0.25, 1.0),
                DVec3::new(1.5, 1.5, 0.0),
            ]
            .map(|v| scale * v);
            assert_eq!(
                tri_tri_dist2(a, b),
                0.0,
                "the vertical edge pierces the face at every scale"
            );
        }
    }

    #[test]
    fn a_traversal_cutoff_is_never_an_observed_contact() {
        let tri = |z| {
            ExactBvh::from_meshes(&[TriMesh {
                vertices: vec![Vec3::ZERO, Vec3::X, Vec3::Y]
                    .into_iter()
                    .map(|v| v + z * Vec3::Z)
                    .collect(),
                triangles: vec![[0, 1, 2]],
            }])
        };
        let pose = (Mat3::IDENTITY, Vec3::ZERO);
        let gap = bvh_distance(&tri(0.0), &tri(1e-6), pose, pose, 1e-9);
        assert_eq!(
            gap,
            SurfaceDistance::BeyondLimit,
            "the parallel leaves are a micrometre apart"
        );
    }

    #[test]
    fn a_declared_convex_hull_keeps_its_source_extremes() {
        use crate::description::Shape;
        use crate::robot::{RobotOptions, Transform};

        let mut source = Geometry::Box {
            half: Vec3::splat(0.5),
        }
        .mesh()
        .unwrap();
        let radius = 0.5 + 1.0 / 1048576.0;
        let directions = [
            Vec3::X,
            Vec3::Y,
            Vec3::Z,
            Vec3::NEG_X,
            Vec3::NEG_Y,
            Vec3::NEG_Z,
        ];
        source.vertices.extend(directions.map(|d| d * radius));
        let shape = Shape {
            origin: Transform::IDENTITY,
            geometry: Geometry::ConvexHull(Box::new(Geometry::TriMesh(source))),
        };
        let mesh = shape.mesh().unwrap();
        let support = |points: &[Vec3], axis: Vec3| {
            points
                .iter()
                .map(|v| v.dot(axis))
                .fold(f32::NEG_INFINITY, f32::max)
        };
        assert!(
            directions
                .iter()
                .any(|&d| support(&mesh.vertices, d) < radius),
            "the constructed hull must drop a shallow extremum"
        );
        let urdf = r#"<robot name="body"><link name="base"/><link name="tip"/>
          <joint name="turn" type="continuous"><parent link="base"/><child link="tip"/>
            <axis xyz="0 0 1"/><limit effort="1" velocity="1"/></joint></robot>"#;
        let mut robot = Robot::from_urdf(urdf, &RobotOptions::default()).unwrap();
        robot.links[1].shapes = vec![shape];
        let meshes = [vec![], vec![mesh]];
        let bodies = build_bodies(&robot, &meshes, &[false, true]);
        let body = bodies[1].as_ref().unwrap();
        for d in directions {
            assert!(
                support(&body.shared.vertices, d) >= radius,
                "the proof lost the original support along {d}"
            );
        }
    }
}
