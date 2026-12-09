//! CPU reference backend (rayon over items, on a pool it owns). Every function here has a WGSL twin
//! in `kernels.wgsl`; the GPU parity tests compare the two.

#![expect(
    clippy::needless_range_loop,
    reason = "index loops mirror kernels.wgsl line for line, which keeps the two easy to compare"
)]

use std::any::Any;
#[cfg(feature = "plan")]
use std::borrow::Cow;
#[cfg(feature = "plan")]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
#[cfg(feature = "plan")]
use std::time::{Duration, Instant};

use glam::{DMat3, DVec3, Mat3, Vec2, Vec3};
#[cfg(feature = "plan")]
use rayon::Yield;
use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};

#[cfg(feature = "plan")]
use crate::constraint::{CostScratch, Region};
use crate::device::{Backend, CollisionWeights, Contact, Evaluation, WorldPart, Worlds};
#[cfg(feature = "plan")]
use crate::edges::{self, EdgeScratch, Search};
use crate::error::{Error, Result, input};
#[cfg(feature = "plan")]
use crate::ik::{IkBatch, IkSettings, IkTarget};
#[cfg(feature = "plan")]
use crate::lanes::{LANES, LaneScratch, Lanes};
use crate::robot::{CLUSTER_SIZE, Fk, JointKind, Robot};
#[cfg(feature = "plan")]
use crate::rrt::HELPERS;
use crate::sdf::{self, DepthImage, Layout, Occupancy, RobotMask, SdfGrid, Weighing};
#[cfg(feature = "plan")]
use crate::spline;
#[cfg(feature = "plan")]
use crate::trajopt::{LINE_SEARCH, MAX_HISTORY, PlanSettings};
#[cfg(feature = "plan")]
use crate::types::{Hand, JointPaths};
use crate::types::{ObstacleId, Pose, WorldId};
use crate::world::{self, FAR, LinkSets, Shape, World};

/// Up to eight clearances out, their configurations and their worlds.
#[cfg(feature = "plan")]
type Lanes8<'a> = (&'a mut [[f32; 2]], (&'a [f32], &'a [WorldId]));

/// The largest batch of clearances a device of several threads checks on the calling thread rather
/// than the pool's, however little its work (`SMALL_WORK`): `Lanes::clearance_work` leaves the
/// world out, and among many obstacles or a distance grid a robot whose configurations cost little
/// alone costs far more, so a batch the pool's threads checked before stays theirs. Also the
/// batches of IK seeds whose `kept` are chosen on the calling thread.
#[cfg(feature = "plan")]
const SMALL_BATCH: usize = 1024;

/// The work (`Lanes::clearance_work`) from which a batch's clearances are checked on the pool's
/// threads rather than the calling thread: that of 256 of the Panda's configurations, 1,478 each.
/// Handing a batch over costs about the same time whatever the robot, so the cutoff counts work.
/// Over 13 robots in three worlds (empty, a table's boxes, 24 boxes more), 256 is the least power
/// of two of the Panda's configurations for which the pool took at most 0.8 of the calling
/// thread's time on both a Ryzen AI Max+ 395 and an M3 Max: 0.68 and 0.44, where 128 took 0.85
/// and 0.65 (medians of five runs over the worlds). For each robot the first power of two of
/// configurations past this work took less on the pool; where the work runs over is in
/// `Lanes::clearance_work`. A batch of one run of eight has nothing to share.
#[cfg(feature = "plan")]
const SMALL_WORK: usize = 256 * 1478;

/// Batches of configurations `evaluate` checks on the calling thread rather than the pool's. On a
/// device of a thread per core, with the Panda's spheres among three boxes, the calling thread
/// took 1.8, 8.2, 14 and 27 µs for 1, 9, 16 and 32 configurations on the Ryzen, the pool 6.5, 19,
/// 15 and 16 µs; on the M4 Pro the calling thread was faster up to 64 (39 µs against 49), the
/// pool from 128. The smaller of the two; without spheres the calling thread is faster further.
const SMALL_EVALUATION: usize = 16;

pub(crate) struct CpuBackend {
    robot: Robot,
    /// The robot prepared for checking eight configurations at a time.
    #[cfg(feature = "plan")]
    lanes: Arc<Lanes>,
    /// All batched work runs here, never on rayon's global pool.
    pool: Arc<ThreadPool>,
    /// The working memory of a batch `evaluate` checks on the calling thread, kept for the next;
    /// a call that finds it in use makes its own.
    spare: Mutex<Option<Scratch>>,
}

impl CpuBackend {
    /// Whether a batch of `len` clearances is checked on the calling thread rather than the pool's:
    /// where handing it over costs more than checking it here. A pool of one thread checks a
    /// batch one configuration after another, as the calling thread does, after the handoff and
    /// its wake, so its device keeps every batch.
    #[cfg(feature = "plan")]
    fn keeps(&self, len: usize) -> bool {
        self.pool.current_num_threads() == 1
            || len <= LANES
            || (len <= SMALL_BATCH && len * self.lanes.clearance_work() < SMALL_WORK)
    }

    /// World and self clearance of each configuration of `q` in its world of `prepared`
    /// (`Backend::clearance`).
    #[cfg(feature = "plan")]
    fn clearances(&self, prepared: &CpuWorlds, item_world: &[WorldId], q: &[f32]) -> Vec<[f32; 2]> {
        let n = self.robot.dof();
        let level = self.lanes.level();
        let mut out = vec![[0.0; 2]; item_world.len()];
        // Eight configurations at a time, in runs that share a world, each dispatched to the CPU's
        // SIMD level inside the closure: a closure does not take on a dispatched caller's level.
        let chunk = |scratch: &mut LaneScratch, (c, (q, worlds)): Lanes8<'_>| {
            let mut start = 0;
            while start < worlds.len() {
                let w = worlds[start];
                let end = start + worlds[start..].iter().take_while(|&&x| x == w).count();
                let (world, q, c) = (&prepared[w.0], &q[start * n..end * n], &mut c[start..end]);
                self.lanes.clearance_at(level, world, q, c, scratch);
                start = end;
            }
        };
        if self.keeps(item_world.len()) {
            let mut scratch = self.lanes.scratch();
            let chunks = out
                .chunks_mut(LANES)
                .zip(q.chunks(n * LANES).zip(item_world.chunks(LANES)));
            for c in chunks {
                chunk(&mut scratch, c);
            }
        } else {
            let chunks = out
                .par_chunks_mut(LANES)
                .zip(q.par_chunks(n * LANES).zip(item_world.par_chunks(LANES)));
            self.pool
                .install(|| chunks.for_each_init(|| self.lanes.scratch(), chunk));
        }
        out
    }

    /// `threads` workers; 0 means one per core.
    pub(crate) fn new(robot: &Robot, threads: usize) -> Result<Self> {
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("batchplan-cpu-{i}"))
            .build()
            .map_err(|e| Error::Threads(format!("starting the CPU device's threads: {e}")))?;
        Ok(Self {
            robot: robot.clone(),
            #[cfg(feature = "plan")]
            lanes: Arc::new(Lanes::new(robot)),
            pool: Arc::new(pool),
            spare: Mutex::new(None),
        })
    }
}

/// A primitive obstacle with its rotation matrix precomputed. An `upright` box is turned about the
/// world's z axis only, so its z axis is the world's and the SIMD lanes rotate points in the plane
/// alone. Distance grids are kept apart (`PlacedGrid`).
pub(crate) enum Prepared {
    Cuboid {
        rot: Mat3,
        center: Vec3,
        half: Vec3,
        upright: bool,
    },
    Sphere {
        center: Vec3,
        radius: f32,
    },
    Cylinder {
        rot: Mat3,
        center: Vec3,
        radius: f32,
        half_height: f32,
    },
    Capsule {
        rot: Mat3,
        center: Vec3,
        radius: f32,
        half_length: f32,
    },
}

/// A distance grid placed in a world (turned by `rot` about `center`), with its box.
pub(crate) struct PlacedGrid {
    pub(crate) rot: Mat3,
    pub(crate) center: Vec3,
    pub(crate) grid: Arc<SdfGrid>,
    #[cfg(feature = "plan")]
    pub(crate) sweep_slope: std::sync::OnceLock<(f64, f64)>,
    pub(crate) bounds: GridBox,
}

/// The box a distance grid's points fill (`mid`, `half`, turned by `rot`) and what the grid's
/// values outside it are at least, less the distance to the box (`sunk`): what rules a grid out
/// for a link far from it.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct GridBox {
    pub(crate) rot: Mat3,
    pub(crate) mid: Vec3,
    pub(crate) half: Vec3,
    pub(crate) sunk: f32,
}

impl GridBox {
    /// The box of `grid` placed at `center`, turned by `rot`.
    pub(crate) fn of(grid: &SdfGrid, rot: Mat3, center: Vec3) -> Self {
        let half = grid.half_extent();
        Self {
            rot,
            mid: center + rot * (grid.origin + half),
            half,
            sunk: grid.sunk(),
        }
    }
}

impl Prepared {
    /// A sphere around the obstacle, a hair wide, so a test against it never rules out what the
    /// exact test would not.
    fn bounding_sphere(&self) -> BoundingSphere {
        let (center, radius) = match *self {
            Prepared::Cuboid { center, half, .. } => (center, half.length()),
            Prepared::Sphere { center, radius } => (center, radius),
            Prepared::Cylinder {
                center,
                radius,
                half_height,
                ..
            } => (center, Vec2::new(radius, half_height).length()),
            Prepared::Capsule {
                center,
                radius,
                half_length,
                ..
            } => (center, radius + half_length),
        };
        BoundingSphere {
            center,
            radius: radius * 1.0001 + 1e-6,
        }
    }

    /// A conservative world-frame axis-aligned bounding box around the obstacle (`(min, max)`),
    /// bounding the exact `f32` transpose-based membership test (`rot^T * (p - center)`) in `f64`
    /// and rounding endpoints outward to `f32`. Any shape whose transform is too ill-conditioned for
    /// the broad-phase padding factor to bound safely returns `(-inf, +inf)` so it is never pruned.
    fn aabb(&self) -> (Vec3, Vec3) {
        const UNPRUNABLE: (Vec3, Vec3) = (Vec3::NEG_INFINITY, Vec3::INFINITY);
        // `into_frame` evaluates `rot^T * (p - center)` in `f32` (3 multiplies + 2 adds plus the
        // initial subtraction); `32 * f32::EPSILON` generously bounds that rounding error relative
        // to the shape's characteristic size while adding < 4 um on a 1 m obstacle.
        let dot_err = 32.0 * f64::from(f32::EPSILON);
        let (center, ext) = match *self {
            Prepared::Cuboid {
                rot,
                center,
                half,
                upright,
            } => {
                let eff = if upright {
                    Mat3::from_cols(
                        Vec3::new(rot.x_axis.x, rot.x_axis.y, 0.0),
                        Vec3::new(rot.y_axis.x, rot.y_axis.y, 0.0),
                        Vec3::Z,
                    )
                } else {
                    rot
                };
                let Some(inv) = inverse_transpose_f64(eff) else {
                    return UNPRUNABLE;
                };
                let h = half.as_dvec3();
                let slack = dot_err * h.length();
                let axis = |i: usize| {
                    inv.x_axis[i].abs() * h.x
                        + inv.y_axis[i].abs() * h.y
                        + inv.z_axis[i].abs() * h.z
                        + slack
                };
                (center, DVec3::new(axis(0), axis(1), axis(2)))
            }
            Prepared::Sphere { center, radius } => {
                let r = f64::from(radius);
                (center, DVec3::splat(r + 8.0 * f64::from(f32::EPSILON) * r))
            }
            Prepared::Cylinder {
                rot,
                center,
                radius,
                half_height,
            } => {
                let Some(inv) = inverse_transpose_f64(rot) else {
                    return UNPRUNABLE;
                };
                let (r, hh) = (f64::from(radius), f64::from(half_height));
                let slack = dot_err * r.hypot(hh);
                // Uses both radial axes `(inv.x_axis, inv.y_axis)`, matching `world::Obstacle::bounds`,
                // evaluated on `(rot^T)^{-1}` so slight non-orthogonality from `world::unit` is also
                // enclosed without losing digits on nearly upright thin cylinders.
                let axis = |i: usize| {
                    inv.x_axis[i].hypot(inv.y_axis[i]) * r + inv.z_axis[i].abs() * hh + slack
                };
                (center, DVec3::new(axis(0), axis(1), axis(2)))
            }
            Prepared::Capsule {
                rot,
                center,
                radius,
                half_length,
            } => {
                let Some(inv) = inverse_transpose_f64(rot) else {
                    return UNPRUNABLE;
                };
                let (r, hl) = (f64::from(radius), f64::from(half_length));
                let slack = dot_err * (r + hl);
                let axis = |i: usize| {
                    let row = DVec3::new(inv.x_axis[i], inv.y_axis[i], inv.z_axis[i]);
                    inv.z_axis[i].abs() * hl + row.length() * r + slack
                };
                (center, DVec3::new(axis(0), axis(1), axis(2)))
            }
        };
        if !center.is_finite() || !ext.is_finite() {
            return UNPRUNABLE;
        }
        let min = Vec3::new(
            f64_to_f32_down(f64::from(center.x) - ext.x),
            f64_to_f32_down(f64::from(center.y) - ext.y),
            f64_to_f32_down(f64::from(center.z) - ext.z),
        );
        let max = Vec3::new(
            f64_to_f32_up(f64::from(center.x) + ext.x),
            f64_to_f32_up(f64::from(center.y) + ext.y),
            f64_to_f32_up(f64::from(center.z) + ext.z),
        );
        (min, max)
    }
}

/// Exact `f64` inverse of `rot^T` (the linear map `into_frame` applies to `p - center`), returning
/// `None` if `rot^T` is singular or any row of its inverse exceeds `1.00005` in norm (above what
/// the broad-phase `1.0001` margin scale dominates once `f32` dot-product rounding is included).
fn inverse_transpose_f64(rot: Mat3) -> Option<DMat3> {
    let m = DMat3::from_cols(
        rot.x_axis.as_dvec3(),
        rot.y_axis.as_dvec3(),
        rot.z_axis.as_dvec3(),
    )
    .transpose();
    let det = m.determinant();
    if !det.is_finite() || det.abs() <= 0.5 {
        return None;
    }
    let inv = m.inverse();
    for i in 0..3 {
        let row = DVec3::new(inv.x_axis[i], inv.y_axis[i], inv.z_axis[i]);
        let norm = row.length();
        if !norm.is_finite() || norm > 1.00005 {
            return None;
        }
    }
    Some(inv)
}

/// Largest `f32` `<= x` (rounds toward `-inf`; `-inf` on non-finite input).
fn f64_to_f32_down(x: f64) -> f32 {
    if !x.is_finite() {
        return f32::NEG_INFINITY;
    }
    let f = x as f32;
    if !f.is_finite() {
        return if f.is_sign_positive() {
            f32::MAX
        } else {
            f32::NEG_INFINITY
        };
    }
    if f64::from(f) > x { f.next_down() } else { f }
}

/// Smallest `f32` `>= x` (rounds toward `+inf`; `+inf` on non-finite input).
fn f64_to_f32_up(x: f64) -> f32 {
    if !x.is_finite() {
        return f32::INFINITY;
    }
    let f = x as f32;
    if !f.is_finite() {
        return if f.is_sign_negative() {
            f32::MIN
        } else {
            f32::INFINITY
        };
    }
    if f64::from(f) < x { f.next_up() } else { f }
}

/// A sphere around an obstacle (`Prepared::bounding_sphere`).
#[derive(Clone, Copy, Debug)]
#[cfg_attr(
    not(feature = "plan"),
    expect(dead_code, reason = "read by SIMD lanes under `plan`")
)]
pub(crate) struct BoundingSphere {
    pub(crate) center: Vec3,
    pub(crate) radius: f32,
}

/// Consecutive obstacles of a world of one kind: `first..end` of its grids, or of its primitives,
/// the first of them its obstacle `obstacle`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Run {
    pub(crate) grids: bool,
    pub(crate) first: usize,
    pub(crate) end: usize,
    pub(crate) obstacle: usize,
}

/// A world's obstacles, prepared, split by kind once: the primitives, with the sphere around each,
/// which checks (`Lanes::keeps`) test first, and the distance grids. The checks take the
/// primitives in loops in which grids do not appear, and the grids in functions of their own, so
/// that what a grid needs is no part of the code every world runs. Where a check's result depends
/// on the order it takes obstacles in (a sum of costs), it takes them in the world's order, a run
/// of one kind at a time (`runs`). With them, the links that may touch each obstacle, which every
/// check skips: by primitive, by grid and by the world's obstacle.
#[derive(Default)]
pub(crate) struct CpuWorld {
    pub(crate) primitives: Vec<Prepared>,
    #[cfg_attr(
        not(feature = "plan"),
        expect(dead_code, reason = "read by SIMD lanes under `plan`")
    )]
    pub(crate) bounds: Vec<BoundingSphere>,
    pub(crate) aabbs: Vec<(Vec3, Vec3)>,
    pub(crate) grids: Vec<PlacedGrid>,
    pub(crate) runs: Vec<Run>,
    pub(crate) primitive_touch: LinkSets,
    pub(crate) grid_touch: LinkSets,
    pub(crate) touch: LinkSets,
}

/// The obstacles of each world, prepared.
pub(crate) type CpuWorlds = Vec<CpuWorld>;

/// `worlds` for checks of `robot`, whose links their touches name.
pub(crate) fn prepare(robot: &Robot, worlds: &[World]) -> Result<CpuWorlds> {
    let held = world::held_touches(worlds, robot);
    worlds
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let (mut primitives, mut grids) = (vec![], vec![]);
            let (mut primitive_obstacles, mut grid_obstacles) = (vec![], vec![]);
            let mut runs: Vec<Run> = vec![];
            for (id, o) in s.iter() {
                let k = id.0;
                let Pose {
                    position: center,
                    rotation,
                } = o.pose;
                let prepared = match o.shape {
                    Shape::Cuboid { half_extents } => {
                        let rot = world::frame(rotation);
                        let upright =
                            rot.z_axis == Vec3::Z && rot.x_axis.z == 0.0 && rot.y_axis.z == 0.0;
                        Some(Prepared::Cuboid {
                            rot,
                            center,
                            half: half_extents,
                            upright,
                        })
                    }
                    Shape::Sphere { radius } => Some(Prepared::Sphere { center, radius }),
                    Shape::Cylinder {
                        radius,
                        half_height,
                    } => Some(Prepared::Cylinder {
                        rot: world::frame(rotation),
                        center,
                        radius,
                        half_height,
                    }),
                    Shape::Capsule {
                        radius,
                        half_length,
                    } => Some(Prepared::Capsule {
                        rot: world::frame(rotation),
                        center,
                        radius,
                        half_length,
                    }),
                    Shape::Sdf { ref grid } => {
                        let rot = world::frame(rotation);
                        grids.push(PlacedGrid {
                            rot,
                            center,
                            grid: grid.clone(),
                            #[cfg(feature = "plan")]
                            sweep_slope: Default::default(),
                            bounds: GridBox::of(grid, rot, center),
                        });
                        grid_obstacles.push(k);
                        None
                    }
                };
                let is_grid = prepared.is_none();
                if let Some(prepared) = prepared {
                    primitives.push(prepared);
                    primitive_obstacles.push(k);
                }
                let at = if is_grid {
                    grids.len()
                } else {
                    primitives.len()
                };
                // A run holds consecutive ids: one removed from the world ends it.
                match runs.last_mut() {
                    Some(run)
                        if run.grids == is_grid && run.obstacle + run.end - run.first == k =>
                    {
                        run.end = at;
                    }
                    _ => runs.push(Run {
                        grids: is_grid,
                        first: at - 1,
                        end: at,
                        obstacle: k,
                    }),
                }
            }
            let bounds = primitives.iter().map(Prepared::bounding_sphere).collect();
            let aabbs = primitives.iter().map(Prepared::aabb).collect();
            let touch = s
                .touch_sets(robot, &held)
                .map_err(|e| input!("world {i}: {e}"))?;
            Ok(CpuWorld {
                primitives,
                bounds,
                aabbs,
                grids,
                runs,
                primitive_touch: touch.of(&primitive_obstacles),
                grid_touch: touch.of(&grid_obstacles),
                touch,
            })
        })
        .collect()
}

struct CollisionOut {
    cost: f32,
    world_clearance: f32,
    self_clearance: f32,
}

/// A configuration's sphere centres and per-link collision wrenches (force, and moment about the
/// world origin). The wrenches are zero between calls: `collision` zeroes each as it reads it.
struct CollisionBuffers {
    centers: Vec<Vec3>,
    bound_centers: Vec<Vec3>,
    cluster_centers: Vec<Vec3>,
    force: Vec<Vec3>,
    moment: Vec<Vec3>,
}

/// Working memory for one configuration at a time, sized to the robot. The hot loops keep one per
/// thread and reuse it, so they neither allocate nor clear more than the robot needs.
struct Scratch {
    fk: Fk,
    #[cfg(feature = "plan")]
    q: Vec<f32>,
    collision: CollisionBuffers,
    /// IK: a hand's Jacobian (6 x dof, row-major), the step, the collision gradient, its part in
    /// the targeted hands' row spaces, and which joints the targeted hands move.
    #[cfg(feature = "plan")]
    jac: Vec<f32>,
    #[cfg(feature = "plan")]
    dq: Vec<f32>,
    #[cfg(feature = "plan")]
    grad: Vec<f32>,
    #[cfg(feature = "plan")]
    push: Vec<f32>,
    #[cfg(feature = "plan")]
    moving: Vec<bool>,
    /// IK on a robot whose hands share joints (`Robot::hands_share_joints`), else empty.
    #[cfg(feature = "plan")]
    stack: Stack,
    /// IK: whether the item holds joints, which `moving` then leaves out.
    #[cfg(feature = "plan")]
    holding: bool,
    /// Trajectory optimization: the working memory of a constraint's cost.
    #[cfg(feature = "plan")]
    constraint: CostScratch,
}

impl Scratch {
    fn new(robot: &Robot) -> Self {
        let links = robot.links.len();
        #[cfg(feature = "plan")]
        let n = robot.dof();
        #[cfg(feature = "plan")]
        let rows = if robot.hands_share_joints() {
            6 * robot.hands()
        } else {
            0
        };
        Self {
            fk: Fk::new(links),
            #[cfg(feature = "plan")]
            q: vec![0.0; n],
            collision: CollisionBuffers {
                centers: vec![Vec3::ZERO; robot.spheres.len()],
                bound_centers: vec![Vec3::ZERO; links],
                cluster_centers: if robot.has_clusters {
                    vec![Vec3::ZERO; robot.link_clusters.len()]
                } else {
                    Vec::new()
                },
                force: vec![Vec3::ZERO; links],
                moment: vec![Vec3::ZERO; links],
            },
            #[cfg(feature = "plan")]
            jac: vec![0.0; 6 * n],
            #[cfg(feature = "plan")]
            dq: vec![0.0; n],
            #[cfg(feature = "plan")]
            grad: vec![0.0; n],
            #[cfg(feature = "plan")]
            push: vec![0.0; n],
            #[cfg(feature = "plan")]
            moving: vec![false; n],
            #[cfg(feature = "plan")]
            stack: Stack {
                jac: vec![0.0; rows * n],
                normal: vec![0.0; rows * rows],
                rhs: vec![0.0; rows],
            },
            #[cfg(feature = "plan")]
            holding: false,
            #[cfg(feature = "plan")]
            constraint: CostScratch::new(robot),
        }
    }
}

/// The targeted hands' system solved as one (`stack_system`): their Jacobians stacked (6 rows
/// each), their damped normal matrix factored, and a right-hand side.
#[cfg(feature = "plan")]
struct Stack {
    jac: Vec<f32>,
    normal: Vec<f32>,
    rhs: Vec<f32>,
}

/// Signed distance from `o` to `p` and its gradient. Mirrors `obstacle_distance` in kernels.wgsl.
// In line in the loops over primitives, which hold no grid: against the call `collision` made
// before, `evaluate` takes 16% to 23% less time on the Ryzen and 16% to 19% on the M4 Pro, IK 11%
// to 17% and 12% to 14%, trajectory optimization 37% to 40% and 34% to 36%. Out of line, the
// Ryzen lost 75% to 89% wherever the function read the point's y and z in one load from the
// caller's two stores of it, which it cannot forward.
#[inline(always)]
pub(crate) fn obstacle_distance(o: &Prepared, p: &Vec3) -> (f32, Vec3) {
    let p = *p;
    match *o {
        Prepared::Cuboid {
            rot, center, half, ..
        } => world::box_distance(rot, center, half, p),
        Prepared::Sphere { center, radius } => world::sphere_distance(center, radius, p),
        Prepared::Cylinder {
            rot,
            center,
            radius,
            half_height,
        } => world::cylinder_distance(rot, center, radius, half_height, p),
        Prepared::Capsule {
            rot,
            center,
            radius,
            half_length,
        } => world::capsule_distance(rot, center, radius, half_length, p),
    }
}

/// Multiplicative radius and margin slack (`1 + 1e-4`): dominates `world::unit`'s non-orthogonality
/// (`<= 1e-6`), `into_frame` `f32` dot-product rounding (`<= 32 * f32::EPSILON`), and non-Sterbenz
/// subtraction rounding (`<= 0.5 * f32::EPSILON`) across all finite ranges.
pub(crate) const RADIUS_PAD_SCALE: f32 = 1.0001;
/// Outward-rounding ULP scale (`4 * f32::EPSILON`): inflating `r` by
/// `(max(|c.x|, |c.y|, |c.z|) + r) * OUTWARD_ULP_SCALE + MIN_POSITIVE` moves every finite `f32`
/// endpoint `c ± r_out` outward by at least 2.8 ULPs, covering both `0.5 ulp` from `c ± r`
/// rounding and up to `1.0 ulp` drift between `rot * bound_center + pos` and
/// `rot * sphere_center + pos` at any coordinate scale.
pub(crate) const OUTWARD_ULP_SCALE: f32 = 4.0 * f32::EPSILON;

/// Inflates a placed bounding sphere radius `r` at world center `c` so `[c - r_out, c + r_out]`
/// and sphere-sphere / sphere-box distance tests absorb placement and endpoint rounding at any
/// finite coordinate scale.
#[inline(always)]
pub(crate) fn outward_radius(c: Vec3, r: f32) -> f32 {
    let scale = c.x.abs().max(c.y.abs()).max(c.z.abs()) + r;
    r + (scale * OUTWARD_ULP_SCALE + f32::MIN_POSITIVE)
}

/// Outward-rounded scalar AABB `[c - r_out, c + r_out]` matching `lanes::outward_bounds`.
#[cfg(feature = "plan")]
#[inline(always)]
pub(crate) fn outward_aabb(c: Vec3, r: f32) -> (Vec3, Vec3) {
    let ext = Vec3::splat(outward_radius(c, r));
    (c - ext, c + ext)
}

/// At least how far a distance grid is from every point within `radius` of `p`, where that is
/// positive: the distance of `p` from the grid's box less `radius`, and less what the grid's
/// values outside the box may lie below the distance to it. A grid's values are interpolated, so
/// its own distance from `p` bounds nothing. Mirrors `grid_gap` in the kernels of worlds with
/// grids.
pub(crate) fn grid_gap(grid: &GridBox, p: Vec3, radius: f32) -> f32 {
    world::box_distance(grid.rot, grid.mid, grid.half, p)
        .0
        .max(0.0)
        - radius
        + grid.sunk
}

/// Signed distance from `p` to a placed distance grid.
#[cfg(feature = "plan")]
#[inline]
pub(crate) fn grid_distance(g: &PlacedGrid, p: Vec3) -> f32 {
    sdf::grid_value(&g.grid, g.rot.transpose() * (p - g.center))
}

/// Sphere `$s`'s part, at distance `$dist` from an obstacle along `$g`, of `collision`'s world
/// clearance `$wmin`, its cost `$cost` and link `$link`'s wrench: written where `collision` takes
/// the primitives and where `grid_run` takes the grids, so that each is the code it was.
macro_rules! world_sphere {
    (
        $robot:ident,
        $w:ident,
        $sc:ident,
        $s:ident,
        $link:ident,
        $dist:expr,
        $g:expr,
        $cost:ident,
        $wmin:ident,
        $touched:ident,
        $force:ident,
        $moment:ident
    ) => {{
        let d = $dist - $robot.spheres[$s].radius;
        $wmin = $wmin.min(d);
        let pen = $w.margin - d;
        if pen > 0.0 {
            $cost += $w.world * pen * pen;
            if GRADIENT {
                let f = -2.0 * $w.world * pen * $g;
                $force[$link] += f;
                $moment[$link] += $sc[$s].cross(f);
                $touched = true;
            }
        }
    }};
    (
        guarded,
        $robot:ident,
        $w:ident,
        $shift:expr,
        $margin:expr,
        $sc:ident,
        $s:ident,
        $link:ident,
        $dist:expr,
        $g:expr,
        $cost:ident,
        $wmin:ident,
        $touched:ident,
        $force:ident,
        $moment:ident
    ) => {{
        let d = $dist - $robot.spheres[$s].radius - $shift;
        $wmin = $wmin.min(d);
        let pen = $margin - d;
        if pen > 0.0 {
            $cost += $w.world * pen * pen;
            if GRADIENT {
                let f = -2.0 * $w.world * pen * $g;
                $force[$link] += f;
                $moment[$link] += $sc[$s].cross(f);
                $touched = true;
            }
        }
    }};
}

/// Collision cost of the configuration behind `fk`; adds d(cost)/dq into `grad`.
/// Without `GRADIENT` only the cost and clearances are computed, as the WGSL `gradient` flag does.
/// Without `CLEARANCE` callers must not read the self clearance it returns: sphere pairs that
/// cannot add to the cost are skipped, and on a robot with a split link none of them lowers it.
// Inlined into every caller: once the cost-only form had two callers, LLVM stopped inlining it into
// the line search, which cost 5% of CPU planning.
#[inline(always)]
fn collision<const GRADIENT: bool, const CLEARANCE: bool>(
    robot: &Robot,
    world: &CpuWorld,
    fk: &Fk,
    w: &CollisionWeights,
    grad: &mut [f32],
    buffers: &mut CollisionBuffers,
) -> CollisionOut {
    let (rot, pos) = (&fk.rot[..], &fk.pos[..]);
    let CollisionBuffers {
        centers: sc,
        bound_centers: bc_all,
        cluster_centers: cc_all,
        force,
        moment,
    } = buffers;
    for (c, sp) in sc.iter_mut().zip(&robot.spheres) {
        *c = rot[sp.link] * sp.center + pos[sp.link];
    }
    for (link, &[_, count]) in robot.sphere_ranges.iter().enumerate() {
        if count > 0 {
            let b = robot.link_bounds[link];
            bc_all[link] = rot[link] * Vec3::new(b[0], b[1], b[2]) + pos[link];
        }
    }
    let sc = &sc[..];
    let bc_all = &bc_all[..];
    let mut touched = false;
    let (mut cost, mut wmin, mut smin) = (0.0f32, FAR, FAR);
    // An obstacle farther from a link's bounding sphere than the margin cannot add cost through the
    // link's spheres; the gap bounds their clearance from below, a distance grid's by its box
    // (`grid_gap`). Links no joint moves are not checked against the world: they touch it the
    // same way in every configuration, as a mounted robot's base rests on its table. Links may
    // touch the obstacles the world lets them.
    let world_gate = w.margin.max(0.0);
    let guarded = world.primitive_touch.has_guards();
    for (link, &[first, count]) in robot.sphere_ranges.iter().enumerate() {
        if count == 0 || robot.links[link].chain.is_empty() {
            continue;
        }
        let b = robot.link_bounds[link];
        let bc = bc_all[link];
        // The world's obstacles in their order, a run of one kind at a time, so that the cost sums
        // in that order.
        for run in &world.runs {
            if run.grids {
                (cost, wmin, touched) = grid_run::<GRADIENT>(
                    robot,
                    world,
                    run,
                    (link, bc, b[3]),
                    sc,
                    w,
                    (cost, wmin, touched),
                    (force.as_mut_slice(), moment.as_mut_slice()),
                );
                continue;
            }
            if guarded {
                (cost, wmin, touched) = primitive_run_guarded::<GRADIENT>(
                    robot,
                    world,
                    run,
                    (link, bc, b[3]),
                    sc,
                    w,
                    (cost, wmin, touched),
                    (force.as_mut_slice(), moment.as_mut_slice()),
                );
                continue;
            }
            for j in run.first..run.end {
                if world.primitive_touch.contains(j, link) {
                    continue;
                }
                let o = &world.primitives[j];
                let gap = obstacle_distance(o, &bc).0 - b[3];
                if gap > world_gate {
                    wmin = wmin.min(gap);
                    continue;
                }
                for s in first as usize..(first + count) as usize {
                    let (dist, g) = obstacle_distance(o, &sc[s]);
                    world_sphere!(
                        robot, w, sc, s, link, dist, g, cost, wmin, touched, force, moment
                    );
                }
            }
        }
    }
    // Likewise for link pairs whose bounding spheres are farther apart than the self margin.
    if robot.has_clusters {
        for (link, &[base, count]) in robot.cluster_ranges.iter().enumerate() {
            if count > 1 {
                let (base, count) = (base as usize, count as usize);
                let (r, p) = (rot[link], pos[link]);
                for (dst, &cl) in cc_all[base..base + count]
                    .iter_mut()
                    .zip(&robot.link_clusters[base..base + count])
                {
                    *dst = r * Vec3::new(cl[0], cl[1], cl[2]) + p;
                }
            }
        }
        (cost, smin, touched) = self_collision_clustered::<GRADIENT, CLEARANCE>(
            robot,
            w,
            (bc_all, &cc_all[..]),
            sc,
            (cost, smin, touched),
            (force, moment),
        );
    } else {
        let gate = w.self_margin.max(0.0);
        let slack_gate = gate + 1e-5;
        let need_cost = w.self_collision != 0.0;
        for lp in &robot.self_link_pairs {
            let (la, lb) = (lp.a as usize, lp.b as usize);
            let (ba, bb) = (robot.link_bounds[la], robot.link_bounds[lb]);
            let (ca_bound, cb_bound) = (bc_all[la], bc_all[lb]);
            let bsum = ba[3] + bb[3];
            if CLEARANCE {
                let gap = (ca_bound - cb_bound).length() - bsum;
                if gap > gate {
                    smin = smin.min(gap);
                    continue;
                }
            } else {
                let reach = gate + bsum;
                if (ca_bound - cb_bound).length_squared() > reach * reach {
                    continue;
                }
            }
            // Walk the two links' sphere ranges directly, rejecting outer spheres against link b's
            // bound and inner sphere pairs by squared distance against `cut` (when `CLEARANCE`) or
            // `self_margin` (when not).
            let [first_a, count_a] = robot.sphere_ranges[la].map(|v| v as usize);
            let [first_b, count_b] = robot.sphere_ranges[lb].map(|v| v as usize);
            let a_side = &robot.spheres[first_a..first_a + count_a];
            let (b_side, b_centers) = (
                &robot.spheres[first_b..first_b + count_b],
                &sc[first_b..first_b + count_b],
            );
            let mut cut = if CLEARANCE {
                if need_cost {
                    slack_gate.max(smin + 1e-5)
                } else {
                    smin + 1e-5
                }
            } else {
                slack_gate
            };
            for (sa, &pa) in a_side.iter().zip(&sc[first_a..first_a + count_a]) {
                let ra_s = sa.radius + sa.self_buffer;
                let reach = cut + bb[3] + ra_s;
                if reach > 0.0 && (pa - cb_bound).length_squared() > reach * reach {
                    continue;
                }
                for (sb, &pb) in b_side.iter().zip(b_centers) {
                    let rb_s = sb.radius + sb.self_buffer;
                    let diff = pa - pb;
                    let d2 = diff.length_squared();
                    if CLEARANCE {
                        let thresh = cut + ra_s + rb_s;
                        if thresh > 0.0 && d2 >= thresh * thresh {
                            continue;
                        }
                    } else {
                        let thresh = w.self_margin + ra_s + rb_s + 1e-5;
                        if thresh <= 0.0 || d2 >= thresh * thresh {
                            continue;
                        }
                    }
                    let dist = d2.sqrt();
                    let d = dist - ra_s - rb_s;
                    if CLEARANCE && d < smin {
                        smin = d;
                        cut = if need_cost {
                            slack_gate.max(smin + 1e-5)
                        } else {
                            smin + 1e-5
                        };
                    }
                    if !CLEARANCE || need_cost {
                        let pen = w.self_margin - d;
                        if pen > 0.0 && GRADIENT {
                            let u = if dist > 1e-9 { diff / dist } else { Vec3::X };
                            let g = 2.0 * w.self_collision * pen * u;
                            force[la] -= g;
                            moment[la] -= pa.cross(g);
                            force[lb] += g;
                            moment[lb] += pb.cross(g);
                            touched = true;
                        }
                        if pen > 0.0 {
                            cost += w.self_collision * pen * pen;
                        }
                    }
                }
            }
        }
    }
    if !GRADIENT || !touched {
        return CollisionOut {
            cost,
            world_clearance: wmin,
            self_clearance: smin,
        };
    }
    // Each link's wrench reaches the joints at and above it, leaves first, and is left zero for
    // the next call.
    for i in (0..robot.links.len()).rev() {
        let link = &robot.links[i];
        let (f, m) = (force[i], moment[i]);
        (force[i], moment[i]) = (Vec3::ZERO, Vec3::ZERO);
        match link.joint {
            JointKind::Revolute { dof, curve, .. } => {
                grad[dof] += fk.rate(i, &curve) * fk.axis[i].dot(m - pos[i].cross(f));
            }
            JointKind::Prismatic { dof, curve, .. } => {
                grad[dof] += fk.rate(i, &curve) * fk.axis[i].dot(f)
            }
            JointKind::Fixed => {}
        }
        if let Some(p) = link.parent {
            force[p] += f;
            moment[p] += m;
        }
    }
    CollisionOut {
        cost,
        world_clearance: wmin,
        self_clearance: smin,
    }
}

/// `collision`'s self-collision pass for robots where at least one link spans multiple spatial
/// clusters (`> CLUSTER_MIN` spheres). It takes and returns `(cost, smin, touched)` by value, as
/// `primitive_run_guarded` does, and `collision` branches to it once, outside the link-pair loop:
/// a branch per link pair, the plain loop gone, took 1% to 6% of two Pandas' CPU IK at 100 and
/// 1,000 targets on a Ryzen AI Max+ 395, on one thread and on all, at one codegen unit and at
/// sixteen, and none on an M3 Max; `clustered_self_collision_matches_all_pairs_reference` holds the
/// plain loop and this to one reference. Sphere pairs lower `smin` only with
/// `CLEARANCE`: the callers without it (the IK step, trajopt's gradient and cost) never read the
/// self clearance, and out of line the compiler cannot drop that update for them as it does where
/// `collision` is inlined. Without `CLEARANCE`, a pair of unsplit links is walked as its two links'
/// sphere ranges, with no lookup or bounds check per pair, not through its entries of
/// `Robot::self_pairs`. The two are the same pairs in the same order because
/// `Robot::set_collision_model` lists a checked link pair's sphere pairs as every sphere of its
/// first link with every sphere of its second, one sphere of the first at a time, none left out;
/// `a_link_pairs_sphere_pairs_come_one_sphere_of_its_first_link_at_a_time` fails if it stops.
fn self_collision_clustered<const GRADIENT: bool, const CLEARANCE: bool>(
    robot: &Robot,
    w: &CollisionWeights,
    (bc_all, cc_all): (&[Vec3], &[Vec3]),
    sc: &[Vec3],
    (mut cost, mut smin, mut touched): (f32, f32, bool),
    (force, moment): (&mut [Vec3], &mut [Vec3]),
) -> (f32, f32, bool) {
    let gate = w.self_margin.max(0.0);
    let slack_gate = gate + 1e-5;
    let need_cost = w.self_collision != 0.0;
    for lp in &robot.self_link_pairs {
        let (a_link, b_link) = (lp.a as usize, lp.b as usize);
        let (ba, bb) = (robot.link_bounds[a_link], robot.link_bounds[b_link]);
        let (ca_bound0, cb_bound0) = (bc_all[a_link], bc_all[b_link]);
        let bsum = ba[3] + bb[3];
        if CLEARANCE {
            let gap = (ca_bound0 - cb_bound0).length() - bsum;
            if gap > gate {
                smin = smin.min(gap);
                continue;
            }
        } else {
            let reach = gate + bsum;
            if (ca_bound0 - cb_bound0).length_squared() > reach * reach {
                continue;
            }
        }
        let [ca_base0, nca0] = robot.cluster_ranges[a_link].map(|v| v as usize);
        let [cb_base0, ncb0] = robot.cluster_ranges[b_link].map(|v| v as usize);
        if nca0 == 1 && ncb0 == 1 {
            // Walk the two unsplit links' sphere ranges directly (see the doc), rejecting outer
            // spheres against link b's bound and inner sphere pairs by squared distance.
            let [first_a, count_a] = robot.sphere_ranges[a_link].map(|v| v as usize);
            let [first_b, count_b] = robot.sphere_ranges[b_link].map(|v| v as usize);
            let a_side = &robot.spheres[first_a..first_a + count_a];
            let (b_side, b_centers) = (
                &robot.spheres[first_b..first_b + count_b],
                &sc[first_b..first_b + count_b],
            );
            let mut cut = if CLEARANCE {
                if need_cost {
                    slack_gate.max(smin + 1e-5)
                } else {
                    smin + 1e-5
                }
            } else {
                slack_gate
            };
            for (sa, &pa) in a_side.iter().zip(&sc[first_a..first_a + count_a]) {
                let ra_s = sa.radius + sa.self_buffer;
                let reach = cut + bb[3] + ra_s;
                if reach > 0.0 && (pa - cb_bound0).length_squared() > reach * reach {
                    continue;
                }
                for (sb, &pb) in b_side.iter().zip(b_centers) {
                    let rb_s = sb.radius + sb.self_buffer;
                    let diff = pa - pb;
                    let d2 = diff.length_squared();
                    if CLEARANCE {
                        let thresh = cut + ra_s + rb_s;
                        if thresh > 0.0 && d2 >= thresh * thresh {
                            continue;
                        }
                    } else {
                        let thresh = w.self_margin + ra_s + rb_s + 1e-5;
                        if thresh <= 0.0 || d2 >= thresh * thresh {
                            continue;
                        }
                    }
                    let dist = d2.sqrt();
                    let d = dist - ra_s - rb_s;
                    if CLEARANCE && d < smin {
                        smin = d;
                        cut = if need_cost {
                            slack_gate.max(smin + 1e-5)
                        } else {
                            smin + 1e-5
                        };
                    }
                    if !CLEARANCE || need_cost {
                        let pen = w.self_margin - d;
                        if pen > 0.0 && GRADIENT {
                            let u = if dist > 1e-9 { diff / dist } else { Vec3::X };
                            let g = 2.0 * w.self_collision * pen * u;
                            force[a_link] -= g;
                            moment[a_link] -= pa.cross(g);
                            force[b_link] += g;
                            moment[b_link] += pb.cross(g);
                            touched = true;
                        }
                        if pen > 0.0 {
                            cost += w.self_collision * pen * pen;
                        }
                    }
                }
            }
            continue;
        }
        let swapped = ba[3] < bb[3];
        let (la, lb, ca_base, nca, cb_base, ncb, ca_bound, cb_bound) = if swapped {
            (
                b_link, a_link, cb_base0, ncb0, ca_base0, nca0, cb_bound0, ca_bound0,
            )
        } else {
            (
                a_link, b_link, ca_base0, nca0, cb_base0, ncb0, ca_bound0, cb_bound0,
            )
        };
        let lb_bound = robot.link_bounds[lb];
        let [first_a, count_a] = robot.sphere_ranges[la].map(|v| v as usize);
        let [first_b, count_b] = robot.sphere_ranges[lb].map(|v| v as usize);
        let mut cut = if CLEARANCE {
            if need_cost {
                slack_gate.max(smin + 1e-5)
            } else {
                smin + 1e-5
            }
        } else {
            slack_gate
        };
        // When `CLEARANCE` is true, prune by squared distance past `max(slack_gate, smin + 1e-5)`
        // (or `smin + 1e-5` when `w.self_collision == 0.0`): exact branch-and-bound with zero
        // discontinuity in `smin` across backends. When `CLEARANCE` is false, prune at
        // `slack_gate`.
        for ca_i in 0..nca {
            let (ca_c, ca_r) = if nca > 1 {
                let cl_a = robot.link_clusters[ca_base + ca_i];
                let ca_c = cc_all[ca_base + ca_i];
                let reach = cut + cl_a[3] + lb_bound[3];
                if reach > 0.0 && (ca_c - cb_bound).length_squared() > reach * reach {
                    continue;
                }
                (ca_c, cl_a[3])
            } else {
                (ca_bound, robot.link_bounds[la][3])
            };
            let a_start = first_a + ca_i * CLUSTER_SIZE;
            let a_end = if nca == 1 {
                first_a + count_a
            } else {
                (a_start + CLUSTER_SIZE).min(first_a + count_a)
            };
            for cb_i in 0..ncb {
                let (cb_c, cb_r) = if ncb > 1 {
                    let cl_b = robot.link_clusters[cb_base + cb_i];
                    let cb_c = cc_all[cb_base + cb_i];
                    let reach = cut + ca_r + cl_b[3];
                    if reach > 0.0 && (ca_c - cb_c).length_squared() > reach * reach {
                        continue;
                    }
                    (cb_c, cl_b[3])
                } else {
                    (cb_bound, lb_bound[3])
                };
                let b_start = first_b + cb_i * CLUSTER_SIZE;
                let b_end = if ncb == 1 {
                    first_b + count_b
                } else {
                    (b_start + CLUSTER_SIZE).min(first_b + count_b)
                };
                for a in a_start..a_end {
                    let sa = &robot.spheres[a];
                    let ra_s = sa.radius + sa.self_buffer;
                    let reach = cut + cb_r + ra_s;
                    if reach > 0.0 && (sc[a] - cb_c).length_squared() > reach * reach {
                        continue;
                    }
                    for b in b_start..b_end {
                        let sb = &robot.spheres[b];
                        let rb_s = sb.radius + sb.self_buffer;
                        let diff = sc[a] - sc[b];
                        let d2 = diff.length_squared();
                        if CLEARANCE {
                            let thresh = cut + ra_s + rb_s;
                            if thresh > 0.0 && d2 >= thresh * thresh {
                                continue;
                            }
                        } else {
                            let thresh = w.self_margin + ra_s + rb_s + 1e-5;
                            if thresh <= 0.0 || d2 >= thresh * thresh {
                                continue;
                            }
                        }
                        let dist = d2.sqrt();
                        let d = if swapped {
                            dist - rb_s - ra_s
                        } else {
                            dist - ra_s - rb_s
                        };
                        if CLEARANCE && d < smin {
                            smin = d;
                            cut = if need_cost {
                                slack_gate.max(smin + 1e-5)
                            } else {
                                smin + 1e-5
                            };
                        }
                        if !CLEARANCE || need_cost {
                            let pen = w.self_margin - d;
                            if pen > 0.0 && GRADIENT {
                                let u = if dist > 1e-9 {
                                    diff / dist
                                } else if swapped {
                                    -Vec3::X
                                } else {
                                    Vec3::X
                                };
                                let g = 2.0 * w.self_collision * pen * u;
                                force[la] -= g;
                                moment[la] -= sc[a].cross(g);
                                force[lb] += g;
                                moment[lb] += sc[b].cross(g);
                                touched = true;
                            }
                            if pen > 0.0 {
                                cost += w.self_collision * pen * pen;
                            }
                        }
                    }
                }
            }
        }
    }
    (cost, smin, touched)
}

/// `collision`'s loop over primitive obstacles for worlds with guarded clearances: out of line so
/// unguarded worlds run the loop over primitives without extra branches or registers.
// The guarded checks (this, `grid_run_guarded` and the lanes' `*_guarded`) are twins of the
// unguarded ones, kept for speed: with them in their place for every world, the `latency`
// example's IK with the push among tabletops and a distance grid took 2% to 4% longer on the CPU
// of a Ryzen AI Max+ 395 and of an M3 Max, at one codegen unit and at sixteen, and the lanes'
// clearances of 16,384 configurations among the tabletops alone 1.8% to 4.1% on one thread of the
// Ryzen, at one codegen unit and at sixteen.
// `a_guard_no_check_reads_leaves_every_result_as_it_was` holds the two to the bit.
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "what `collision`'s loop over obstacles holds for the guarded run it hands over"
)]
fn primitive_run_guarded<const GRADIENT: bool>(
    robot: &Robot,
    world: &CpuWorld,
    run: &Run,
    (link, bc, radius): (usize, Vec3, f32),
    sc: &[Vec3],
    w: &CollisionWeights,
    (mut cost, mut wmin, mut touched): (f32, f32, bool),
    (force, moment): (&mut [Vec3], &mut [Vec3]),
) -> (f32, f32, bool) {
    let [first, count] = robot.sphere_ranges[link];
    let world_gate = w.margin.max(0.0);
    for j in run.first..run.end {
        if world.primitive_touch.contains(j, link) {
            continue;
        }
        let (shift, pair_margin, pair_gate) = match world.primitive_touch.guard(j, link) {
            None => (0.0, w.margin, world_gate),
            Some(c) if c <= 0.0 => (c, 0.0, 0.0),
            Some(c) => (c, w.margin, world_gate),
        };
        let o = &world.primitives[j];
        let gap = obstacle_distance(o, &bc).0 - radius - shift;
        if gap > pair_gate {
            wmin = wmin.min(gap);
            continue;
        }
        for s in first as usize..(first + count) as usize {
            let (dist, g) = obstacle_distance(o, &sc[s]);
            world_sphere!(
                guarded,
                robot,
                w,
                shift,
                pair_margin,
                sc,
                s,
                link,
                dist,
                g,
                cost,
                wmin,
                touched,
                force,
                moment
            );
        }
    }
    (cost, wmin, touched)
}

/// `collision`'s loop over obstacles for the distance grids of `run`, against `link`'s spheres
/// about `bc` within `radius` of it: the cost, the world clearance and whether a wrench was added,
/// from those so far. A function of its own, so that the loop over primitives every world runs
/// carries nothing of a grid's.
#[expect(
    clippy::too_many_arguments,
    reason = "what `collision`'s loop over obstacles holds for the grids it hands over"
)]
fn grid_run<const GRADIENT: bool>(
    robot: &Robot,
    world: &CpuWorld,
    run: &Run,
    (link, bc, radius): (usize, Vec3, f32),
    sc: &[Vec3],
    w: &CollisionWeights,
    (mut cost, mut wmin, mut touched): (f32, f32, bool),
    (force, moment): (&mut [Vec3], &mut [Vec3]),
) -> (f32, f32, bool) {
    if world.grid_touch.has_guards() {
        return grid_run_guarded::<GRADIENT>(
            robot,
            world,
            run,
            (link, bc, radius),
            sc,
            w,
            (cost, wmin, touched),
            (force, moment),
        );
    }
    let [first, count] = robot.sphere_ranges[link];
    let world_gate = w.margin.max(0.0);
    for j in run.first..run.end {
        if world.grid_touch.contains(j, link) {
            continue;
        }
        let g = &world.grids[j];
        let gap = grid_gap(&g.bounds, bc, radius);
        if gap > world_gate {
            wmin = wmin.min(gap);
            continue;
        }
        for s in first as usize..(first + count) as usize {
            let (dist, gradient) = world::sdf_distance(g.rot, g.center, &g.grid, sc[s]);
            world_sphere!(
                robot, w, sc, s, link, dist, gradient, cost, wmin, touched, force, moment
            );
        }
    }
    (cost, wmin, touched)
}

/// `grid_run` for worlds with guarded grid clearances, out of line from unguarded grid worlds: a
/// twin kept for speed, as `primitive_run_guarded` says.
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "what `grid_run` holds for the guarded grids it hands over"
)]
fn grid_run_guarded<const GRADIENT: bool>(
    robot: &Robot,
    world: &CpuWorld,
    run: &Run,
    (link, bc, radius): (usize, Vec3, f32),
    sc: &[Vec3],
    w: &CollisionWeights,
    (mut cost, mut wmin, mut touched): (f32, f32, bool),
    (force, moment): (&mut [Vec3], &mut [Vec3]),
) -> (f32, f32, bool) {
    let [first, count] = robot.sphere_ranges[link];
    let world_gate = w.margin.max(0.0);
    for j in run.first..run.end {
        if world.grid_touch.contains(j, link) {
            continue;
        }
        let (shift, pair_margin, pair_gate) = match world.grid_touch.guard(j, link) {
            None => (0.0, w.margin, world_gate),
            Some(c) if c <= 0.0 => (c, 0.0, 0.0),
            Some(c) => (c, w.margin, world_gate),
        };
        let g = &world.grids[j];
        let raw = grid_gap(&g.bounds, bc, outward_radius(bc, radius));
        let gap = raw - shift;
        // `grid_gap` clamps distances inside the grid box to zero, so a negative guard (`shift < 0`)
        // cannot trust `raw - shift` unless `raw > 0` proves the sphere lies outside the box.
        if (shift >= 0.0 || raw > 0.0) && gap > pair_gate {
            wmin = wmin.min(gap);
            continue;
        }
        for s in first as usize..(first + count) as usize {
            let (dist, gradient) = world::sdf_distance(g.rot, g.center, &g.grid, sc[s]);
            world_sphere!(
                guarded,
                robot,
                w,
                shift,
                pair_margin,
                sc,
                s,
                link,
                dist,
                gradient,
                cost,
                wmin,
                touched,
                force,
                moment
            );
        }
    }
    (cost, wmin, touched)
}

/// Every link and obstacle, and every pair of links checked against each other, whose spheres
/// come nearer than `within` at the configuration behind `fk` in `world`, nearest first
/// (`Device::contacts`): `collision`'s distances, without its gates, skipping what it skips.
pub(crate) fn contacts(robot: &Robot, world: &CpuWorld, fk: &Fk, within: f32) -> Vec<Contact> {
    let centers: Vec<_> = robot
        .spheres
        .iter()
        .map(|s| fk.rot[s.link] * s.center + fk.pos[s.link])
        .collect();
    let bounds: Vec<_> = robot
        .link_bounds
        .iter()
        .enumerate()
        .map(|(l, b)| fk.rot[l] * Vec3::new(b[0], b[1], b[2]) + fk.pos[l])
        .collect();
    let part = |link: usize| crate::held::part(&robot.links[link].name);
    let mut out = vec![];
    for (link, &[first, count]) in robot.sphere_ranges.iter().enumerate() {
        if count == 0 || robot.links[link].chain.is_empty() {
            continue;
        }
        // In the world's order, so that contacts as near as each other keep it.
        for run in &world.runs {
            for j in run.first..run.end {
                let k = run.obstacle + j - run.first;
                if world.touch.contains(k, link) {
                    continue;
                }
                let shift = world.touch.guard(k, link).unwrap_or(0.0);
                let bc = bounds[link];
                let radius = outward_radius(bc, robot.link_bounds[link][3]);
                let gate = within.max(0.) * RADIUS_PAD_SCALE + 1e-5;
                if run.grids {
                    let raw = grid_gap(&world.grids[j].bounds, bc, radius);
                    if (shift >= 0.0 || raw > 0.0) && raw - shift > gate {
                        continue;
                    }
                } else {
                    let (lo, hi) = world.aabbs[j];
                    let gap = (lo - bc).max(bc - hi).max_element() - radius;
                    if gap - shift > gate {
                        continue;
                    }
                }
                let value = |p: Vec3| match run.grids {
                    true => {
                        let g = &world.grids[j];
                        sdf::grid_value(&g.grid, g.rot.transpose() * (p - g.center))
                    }
                    false => obstacle_distance(&world.primitives[j], &p).0,
                };
                let mut distance = FAR;
                for s in first as usize..(first + count) as usize {
                    distance = distance.min(value(centers[s]) - robot.spheres[s].radius - shift);
                }
                if distance < within {
                    out.push(Contact::World {
                        part: part(link),
                        against: WorldPart::Obstacle(ObstacleId(k)),
                        distance,
                    });
                }
            }
        }
    }
    for lp in &robot.self_link_pairs {
        let (a, b) = (lp.a as usize, lp.b as usize);
        let reach = outward_radius(bounds[a], robot.link_bounds[a][3])
            + outward_radius(bounds[b], robot.link_bounds[b][3])
            + within.max(0.) * RADIUS_PAD_SCALE
            + 1e-5;
        if bounds[a].distance_squared(bounds[b]) > reach * reach {
            continue;
        }
        let mut distance = FAR;
        for &[a, b] in &robot.self_pairs[lp.first as usize..(lp.first + lp.count) as usize] {
            let (sa, sb) = (&robot.spheres[a as usize], &robot.spheres[b as usize]);
            let apart = (centers[a as usize] - centers[b as usize]).length();
            distance =
                distance.min(apart - (sa.radius + sa.self_buffer) - (sb.radius + sb.self_buffer));
        }
        if distance < within {
            out.push(Contact::SelfCollision {
                parts: [part(lp.a as usize), part(lp.b as usize)],
                distance,
            });
        }
    }
    out.sort_by(|a, b| a.distance().total_cmp(&b.distance()));
    out
}

#[cfg(feature = "plan")]
/// Rotation vector (axis * angle) of `r`. Must stay in sync with `rot_log` in kernels.wgsl.
// In line in its callers (`pose_error`, the tool paths' rotation errors): left to the compiler, 64
// moves of 10 cm on one thread took 3% to 5% longer on a Ryzen AI Max+ 395 at one codegen unit and
// none at sixteen, and the `latency` example's IK of 1,000 targets 0% to 2% at one and 2% to 3% at
// sixteen (the median of three rounds); unmeasured on Apple silicon.
#[inline(always)]
pub(crate) fn rot_log(r: Mat3) -> (Vec3, f32) {
    let m = |row: usize, col: usize| r.col(col)[row];
    let cos_t = ((m(0, 0) + m(1, 1) + m(2, 2) - 1.0) * 0.5).clamp(-1.0, 1.0);
    let v = 0.5 * Vec3::new(m(2, 1) - m(1, 2), m(0, 2) - m(2, 0), m(1, 0) - m(0, 1));
    let sv = v.length();
    let theta = sv.atan2(cos_t);
    if sv > 1e-6 {
        return (v * (theta / sv), theta);
    }
    if cos_t > 0.0 {
        return (v, theta);
    }
    // Near pi: the axis is the dominant column of (R + I).
    let k = if m(1, 1) > m(0, 0) {
        if m(2, 2) > m(1, 1) { 2 } else { 1 }
    } else if m(2, 2) > m(0, 0) {
        2
    } else {
        0
    };
    ((r.col(k) + Vec3::AXES[k]).normalize() * theta, theta)
}

#[cfg(feature = "plan")]
/// The least a pivot of [`chol6`] and [`chol_rows`] is taken to be, so a singular system still
/// solves.
const PIVOT_FLOOR: f32 = 1e-12;

#[cfg(feature = "plan")]
/// In-place Cholesky factorization of a 6x6 SPD matrix (row-major, lower triangle used).
// With `chol6_solve`, a twin of `chol_rows` and `chol_solve_rows` for one hand's six rows, kept
// for its fixed size: as those, 400 tool paths from starts near the joints' limits took 3% to 12%
// longer on one thread of a Ryzen AI Max+ 395 and 10% on an M3 Max, at one codegen unit and at
// sixteen. `one_hands_factor_and_solve_are_the_rows_for_six` holds them to the bit.
#[inline]
fn chol6(a: &mut [f32; 36]) {
    for i in 0..6 {
        for j in 0..=i {
            let mut s = a[i * 6 + j];
            for k in 0..j {
                s -= a[i * 6 + k] * a[j * 6 + k];
            }
            a[i * 6 + j] = if i == j {
                s.max(PIVOT_FLOOR).sqrt()
            } else {
                s / a[j * 6 + j]
            };
        }
    }
}

#[cfg(feature = "plan")]
fn chol6_solve(l: &[f32; 36], b: [f32; 6]) -> [f32; 6] {
    let mut y = [0.0; 6];
    for i in 0..6 {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i * 6 + k] * y[k];
        }
        y[i] = s / l[i * 6 + i];
    }
    let mut x = [0.0; 6];
    for i in (0..6).rev() {
        let mut s = y[i];
        for k in i + 1..6 {
            s -= l[k * 6 + i] * x[k];
        }
        x[i] = s / l[i * 6 + i];
    }
    x
}

#[cfg(feature = "plan")]
/// `chol6` for rows `from..to` of a matrix held `stride` to a row (the stacked hands',
/// `stack_system`, and a tool path's rows), its rows before `from` factored already: a row's
/// factor depends on the rows before it alone.
fn chol_rows(a: &mut [f32], stride: usize, from: usize, to: usize) {
    for i in from..to {
        for j in 0..=i {
            let mut s = a[i * stride + j];
            for k in 0..j {
                s -= a[i * stride + k] * a[j * stride + k];
            }
            a[i * stride + j] = if i == j {
                s.max(PIVOT_FLOOR).sqrt()
            } else {
                s / a[j * stride + j]
            };
        }
    }
}

#[cfg(feature = "plan")]
/// `chol6_solve` for the first `b.len()` rows of a factor held `stride` to a row, in place.
fn chol_solve_rows(l: &[f32], stride: usize, b: &mut [f32]) {
    let m = b.len();
    for i in 0..m {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i * stride + k] * b[k];
        }
        b[i] = s / l[i * stride + i];
    }
    for i in (0..m).rev() {
        let mut s = b[i];
        for k in i + 1..m {
            s -= l[k * stride + i] * b[k];
        }
        b[i] = s / l[i * stride + i];
    }
}

#[cfg(feature = "plan")]
/// Pose error of link `ee`: (6-vector [position; rotation_weight * rotation], |position|, angle).
#[inline]
pub(crate) fn pose_error(
    fk: &Fk,
    ee: usize,
    target: &(Vec3, Mat3),
    rotation_weight: f32,
) -> ([f32; 6], f32, f32) {
    let ep = target.0 - fk.pos[ee];
    let (eo, angle) = rot_log(target.1 * fk.rot[ee].transpose());
    let eo = eo * rotation_weight;
    ([ep.x, ep.y, ep.z, eo.x, eo.y, eo.z], ep.length(), angle)
}

#[cfg(feature = "plan")]
/// Hand `h`'s Jacobian into `jac` (6 x dof, row-major) and its damped normal matrix, factored, into
/// `a`; with `moving`, only those joints' columns. Mirrors `hand_system` in kernels.wgsl, which
/// holds the system as 3 x 3 blocks.
#[inline]
fn hand_system(
    robot: &Robot,
    fk: &Fk,
    h: usize,
    o: &IkSettings,
    moving: Option<&[bool]>,
    jac: &mut [f32],
    a: &mut [f32; 36],
) {
    let n = robot.dof();
    hand_jacobian(robot, fk, h, o, moving, jac);
    // Rows as slices of `n`, so the inner loop needs no bounds checks whatever else is inlined.
    for r in 0..6 {
        let row = &jac[r * n..(r + 1) * n];
        for c in 0..=r {
            let other = &jac[c * n..(c + 1) * n];
            let mut s = 0.0;
            for j in 0..n {
                s += row[j] * other[j];
            }
            if r == c {
                s += o.damping * o.damping;
            }
            a[r * 6 + c] = s;
            a[c * 6 + r] = s;
        }
    }
    chol6(a);
}

#[cfg(feature = "plan")]
/// The targeted hands' Jacobians stacked, 6 rows each in hand order, into `s.jac`, and their damped
/// normal matrix, factored, into `s.normal`; with `moving`, only those joints' columns; the number
/// of rows. Mirrors `stack_system` in kernels.wgsl.
fn stack_system(
    robot: &Robot,
    fk: &Fk,
    targets: &[Option<(Vec3, Mat3)>],
    o: &IkSettings,
    moving: Option<&[bool]>,
    jac: &mut [f32],
    s: &mut Stack,
) -> usize {
    let n = robot.dof();
    let (stack, normal) = (&mut s.jac[..], &mut s.normal[..]);
    let mut m = 0;
    for (h, target) in targets.iter().enumerate() {
        if target.is_some() {
            hand_jacobian(robot, fk, h, o, moving, jac);
            stack[m * n..(m + 6) * n].copy_from_slice(&jac[..6 * n]);
            m += 6;
        }
    }
    for r in 0..m {
        let row = &stack[r * n..(r + 1) * n];
        for c in 0..=r {
            let other = &stack[c * n..(c + 1) * n];
            let mut s = 0.0;
            for j in 0..n {
                s += row[j] * other[j];
            }
            if r == c {
                s += o.damping * o.damping;
            }
            normal[r * m + c] = s;
            normal[c * m + r] = s;
        }
    }
    chol_rows(normal, m, 0, m);
    m
}

#[cfg(feature = "plan")]
/// Hand `h`'s Jacobian into `jac` (6 x dof, row-major), the rotation rows scaled by the options'
/// rotation weight; with `moving`, the columns of joints it leaves out (held ones) zero.
#[inline]
fn hand_jacobian(
    robot: &Robot,
    fk: &Fk,
    h: usize,
    o: &IkSettings,
    moving: Option<&[bool]>,
    jac: &mut [f32],
) {
    let (n, ee) = (robot.dof(), robot.ee_links[h]);
    jac.fill(0.0);
    for (i, dof) in robot.chain(ee) {
        let m = fk.rate(
            i,
            &robot.links[i]
                .joint
                .actuation()
                .expect("chain links have moving joints")
                .1,
        );
        let jp = m * fk.dpoint(i, fk.pos[ee]);
        let jo = if fk.slides[i] {
            Vec3::ZERO
        } else {
            m * fk.axis[i] * o.rotation_weight
        };
        for (r, v) in [jp.x, jp.y, jp.z, jo.x, jo.y, jo.z].into_iter().enumerate() {
            jac[r * n + dof] += v;
        }
    }
    if let Some(moving) = moving {
        for j in (0..n).filter(|&j| !moving[j]) {
            for r in 0..6 {
                jac[r * n + j] = 0.0;
            }
        }
    }
}

#[cfg(feature = "plan")]
/// `out += jac^T x`, `jac` holding a row per entry of `x`.
#[inline]
fn add_jt(jac: &[f32], x: &[f32], out: &mut [f32]) {
    let n = out.len();
    for j in 0..n {
        // A local, so the sum stays in a register: through `out[j]` it is a store and a load
        // per row.
        let mut s = out[j];
        for (r, v) in x.iter().enumerate() {
            s += jac[r * n + j] * v;
        }
        out[j] = s;
    }
}

#[cfg(feature = "plan")]
/// The largest joint change, in radians or meters, of an IK step that is not taken: a few times
/// what an `f32` resolves at a joint's range. The GPU's kernels are generated with it.
pub(crate) const IK_REST: f32 = 1e-6;

#[cfg(feature = "plan")]
/// One damped-least-squares IK step toward the targeted hands' poses (`targets`, one per hand),
/// then a collision push in the null space of their Jacobian: with `J` the targeted hands'
/// Jacobians stacked and `A = J J^T + damping^2 I`, the step is `J^T A^-1 e` toward the targets,
/// and the joints `moving` marks take `-collision_step (g - J^T A^-1 J g)`. Hands on separate arms
/// make `A` block-diagonal, so each solves alone, its own 6 x 6 system; hands that share joints (a
/// mobile base, a torso) solve together, or each would move the shared joints for itself in full.
/// Joints no targeted hand moves stay where they are. A step that would move no joint by more than
/// `IK_REST` is not taken: the configuration is at rest, where every later step would find it
/// again. Returns whether it moved. Mirrors `ik_step` in kernels.wgsl, pass for pass.
fn ik_step(
    robot: &Robot,
    world: &CpuWorld,
    targets: &[Option<(Vec3, Mat3)>],
    q: &mut [f32],
    o: &IkSettings,
    s: &mut Scratch,
) -> bool {
    let n = q.len();
    robot.fk_into(q, &mut s.fk);
    let Scratch {
        fk,
        collision: buffers,
        jac,
        dq,
        grad,
        push,
        moving,
        stack,
        holding,
        ..
    } = s;
    let (jac, dq, grad, push, moving) = (
        &mut jac[..],
        &mut dq[..n],
        &mut grad[..n],
        &mut push[..n],
        &moving[..n],
    );
    let mut a = [0.0f32; 36];
    dq.fill(0.0);
    let keep = holding.then_some(moving);
    let stacked = !stack.jac.is_empty();
    let mut rows = 0;
    let mut last = None;
    if stacked {
        rows = stack_system(robot, fk, targets, o, keep, jac, stack);
        let targeted = targets
            .iter()
            .enumerate()
            .filter_map(|(h, t)| Some((h, t.as_ref()?)));
        for ((h, target), e) in targeted.zip(stack.rhs.chunks_mut(6)) {
            e.copy_from_slice(&pose_error(fk, robot.ee_links[h], target, o.rotation_weight).0);
        }
        chol_solve_rows(&stack.normal, rows, &mut stack.rhs[..rows]);
        add_jt(&stack.jac, &stack.rhs[..rows], dq);
    } else {
        for (h, target) in targets.iter().enumerate() {
            let Some(target) = target else { continue };
            let (e, _, _) = pose_error(fk, robot.ee_links[h], target, o.rotation_weight);
            hand_system(robot, fk, h, o, keep, jac, &mut a);
            add_jt(jac, &chol6_solve(&a, e), dq);
            last = Some(h);
        }
    }
    if o.collision_step > 0.0 {
        grad.fill(0.0);
        collision::<true, false>(robot, world, fk, &o.collision, grad, buffers);
        push.fill(0.0);
        if stacked {
            let jg = &mut stack.rhs[..rows];
            for (r, v) in jg.iter_mut().enumerate() {
                *v = 0.0;
                for j in 0..n {
                    *v += stack.jac[r * n + j] * grad[j];
                }
            }
            chol_solve_rows(&stack.normal, rows, jg);
            add_jt(&stack.jac, jg, push);
        } else {
            // The last hand's system is still in `jac` and `a`: its push first, then the others'.
            let targeted = targets.iter().enumerate().filter(|(_, t)| t.is_some());
            let others = targeted.map(|(h, _)| h).filter(|&h| Some(h) != last);
            for (k, h) in last.into_iter().chain(others).enumerate() {
                if k > 0 {
                    hand_system(robot, fk, h, o, keep, jac, &mut a);
                }
                let mut jg = [0.0f32; 6];
                for r in 0..6 {
                    for j in 0..n {
                        jg[r] += jac[r * n + j] * grad[j];
                    }
                }
                add_jt(jac, &chol6_solve(&a, jg), push);
            }
        }
        for j in 0..n {
            if moving[j] {
                dq[j] -= o.collision_step * (grad[j] - push[j]);
            }
        }
    }
    let largest = dq.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let scale = if largest > o.max_step {
        o.max_step / largest
    } else {
        1.0
    };
    let mut moved = 0.0f32;
    for j in 0..n {
        let [lo, hi] = robot.bounds(j);
        let next = (q[j] + dq[j] * scale).clamp(lo, hi);
        moved = moved.max((next - q[j]).abs());
        dq[j] = next;
    }
    if moved > IK_REST {
        q.copy_from_slice(dq);
    }
    moved > IK_REST
}

#[cfg(feature = "plan")]
/// One task-space row for [`Reach::reach_rows`]: linear (`angular = false`) or angular
/// (`angular = true`), projected along unit world vector `direction` at `ee` (with tracked point
/// `point` in world coordinates for linear rows). `residual` is how far the frame lies from its
/// target along it (for a swing past its cone, from the cone's edge) and `band` how far from it
/// the frame may stay, both already scaled by `rotation_weight` when angular: a step's solve
/// moves the frame by `residual` where `band` is zero, to the band's edge where it lies past it,
/// and otherwise not past either edge. A `disk` row and the next, at right angles and each
/// within `band`, bound the frame together within a disk of radius `band` (a swing inside its
/// cone), not each within its own band: a step that would take it out holds it at the edge along
/// the way out.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TaskRow {
    pub(crate) ee: usize,
    pub(crate) point: Vec3,
    pub(crate) direction: Vec3,
    pub(crate) residual: f32,
    pub(crate) band: f32,
    pub(crate) angular: bool,
    pub(crate) disk: bool,
}

#[cfg(feature = "plan")]
/// Damped least squares toward one hand's pose with nothing else in the step: how a tool path
/// (`tool_path`) moves from one configuration to the next. One per path, reused along it.
pub(crate) struct Reach {
    fk: Fk,
    jac: Vec<f32>,
    dq: Vec<f32>,
    /// [`Reach::within`]'s step while [`Reach::hold`] solves it: sized at its first call, so a
    /// reach that meets no limit, and a servo step, allocate nothing for it.
    bounded: Vec<f32>,
    /// Scratch buffers for [`Reach::reach_rows`], sized lazily on first use.
    rows: Vec<TaskRow>,
    rjac: Vec<f32>,
    rnormal: Vec<f32>,
    /// [`Reach::solve_rows`]' factor, kept between the solves of a step.
    rfactor: Vec<f32>,
    rrhs: Vec<f32>,
    rrest: Vec<f32>,
    /// Whether a step of the reaches since [`Reach::clamped`] was last asked was clamped to the
    /// joints' ranges.
    clamped: bool,
}

#[cfg(feature = "plan")]
impl Reach {
    pub(crate) fn new(robot: &Robot) -> Self {
        let n = robot.dof();
        Self {
            fk: Fk::new(robot.links.len()),
            jac: vec![0.0; 6 * n],
            dq: vec![0.0; n],
            bounded: vec![],
            rows: vec![],
            rjac: vec![],
            rnormal: vec![],
            rfactor: vec![],
            rrhs: vec![],
            rrest: vec![],
            clamped: false,
        }
    }

    /// Steps `q` toward hand `hand`'s `target` until it is within `o`'s tolerances or
    /// `o.iterations` steps have run, as `ik_step` does without its collision push, moving only
    /// the joints `moving` marks where it is given. Each step is clamped to the joints' ranges;
    /// `within`, a step that would take a joint past its range is solved within them instead
    /// ([`Reach::within`]): that joint stops at its limit and the others make up what they can of
    /// the hand's motion. Returns whether it got there.
    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "a solve's inputs, the joints it moves and how it keeps their ranges"
    )]
    pub(crate) fn reach(
        &mut self,
        robot: &Robot,
        hand: usize,
        target: &(Vec3, Mat3),
        q: &mut [f32],
        o: &IkSettings,
        moving: Option<&[bool]>,
        within: bool,
    ) -> bool {
        let mut a = [0.0f32; 36];
        for step in 0..=o.iterations {
            robot.fk_into(q, &mut self.fk);
            let (e, position, rotation) =
                pose_error(&self.fk, robot.ee_links[hand], target, o.rotation_weight);
            if o.within(position, rotation) {
                return true;
            }
            if step == o.iterations {
                break;
            }
            hand_system(robot, &self.fk, hand, o, moving, &mut self.jac, &mut a);
            self.dq.fill(0.0);
            add_jt(&self.jac, &chol6_solve(&a, e), &mut self.dq);
            let largest = self.dq.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let mut scale = if largest > o.max_step {
                o.max_step / largest
            } else {
                1.0
            };
            let past = |(j, (&qj, &d)): (usize, (&f32, &f32))| {
                let [lo, hi] = robot.bounds(j);
                let next = qj + d * scale;
                next < lo || next > hi
            };
            if within && q.iter().zip(&self.dq).enumerate().any(past) {
                scale = self.within(robot, hand, q, e, o, scale);
            }
            for (j, qj) in q.iter_mut().enumerate() {
                let [lo, hi] = robot.bounds(j);
                let next = *qj + self.dq[j] * scale;
                *qj = next.clamp(lo, hi);
                self.clamped |= *qj != next;
            }
        }
        false
    }

    /// Joint velocities into `out` that move hand `hand` at `twist` (m/s, then rad/s) from `q`, by
    /// damped least squares as `reach` steps: `J^T y`, with `y = (J J^T + damping^2 I)^-1 twist`
    /// solved in the task space, rows unweighted. `bound` says, of a joint and the velocity asked
    /// of it, the velocity it will have instead where it cannot have that one: a joint so bound
    /// is held at it and the others solved again for what it leaves of the twist
    /// ([`Reach::hold`]), so the free joints' velocities are the least-squares ones beside the
    /// held, not those of a solve that took every joint to follow. A held joint's entry of `out`
    /// stays what was asked of it when it was held, and [`Reach::held`] has what it is held at.
    /// In each of those solves the weakest direction of the hand's motion, as the joints left
    /// free give it, is damped by more than `damping` where they could not follow what the solve
    /// asks along it ([`Reach::ease`]): a joint held at rest solves as one that is not there.
    /// Where `damping` covers that and `bound` holds no joint, the velocities are the plain
    /// solve's as it is.
    #[expect(
        clippy::too_many_arguments,
        reason = "a solve's inputs, its joints' bounds and where it writes"
    )]
    pub(crate) fn velocity(
        &mut self,
        robot: &Robot,
        hand: usize,
        q: &[f32],
        twist: [f32; 6],
        damping: f32,
        mut bound: impl FnMut(usize, f32) -> Option<f32>,
        out: &mut [f32],
    ) {
        let o = IkSettings {
            damping,
            rotation_weight: 1.0,
            ..IkSettings::default()
        };
        let mut a = [0.0f32; 36];
        robot.fk_into(q, &mut self.fk);
        hand_system(robot, &self.fk, hand, &o, None, &mut self.jac, &mut a);
        out.fill(0.0);
        let y = chol6_solve(&a, twist);
        add_jt(&self.jac, &y, out);
        // The solve again with its weakest direction damped further, where it must be.
        self.dq.fill(f32::NAN);
        if let Some(extra) = self.ease(robot, hand, &a, &twist, damping, &y, out) {
            let (_, _, y) = among_free(&self.jac, &self.dq, twist, damping, Some(&extra));
            out.fill(0.0);
            add_jt(&self.jac, &y, out);
        }
        // What each joint is held at: none where it is free.
        let mut held = false;
        for (j, at) in self.dq.iter_mut().enumerate() {
            *at = bound(j, out[j]).unwrap_or(f32::NAN);
            held |= !at.is_nan();
        }
        if held {
            self.hold(
                robot, hand, twist, damping, /* ease */ true, &mut bound, out,
            );
        }
    }

    /// The hand's Jacobian [`Reach::velocity`] last built: 6 rows, the linear velocity's then the
    /// angular's, unweighted, of one column per joint.
    pub(crate) fn jacobian(&self) -> &[f32] {
        &self.jac
    }

    /// Hand `hand`'s pose at `q`.
    #[inline]
    pub(crate) fn pose(&mut self, robot: &Robot, hand: usize, q: &[f32]) -> Pose {
        robot.fk_into(q, &mut self.fk);
        robot.pose_of(&self.fk, robot.ee_links[hand])
    }

    /// The FK from the last pose query or solve, including the final iterate of an unsuccessful
    /// solve.
    pub(crate) fn last_fk(&self) -> &Fk {
        &self.fk
    }

    /// Sets the initial configuration for a series of row solves.
    pub(crate) fn set_fk(&mut self, robot: &Robot, q: &[f32]) {
        robot.fk_into(q, &mut self.fk);
    }

    /// Runs FK at `q` into the reach's scratch buffer and hands it to `f`.
    #[inline]
    pub(crate) fn with_fk<R>(&mut self, robot: &Robot, q: &[f32], f: impl FnOnce(&Fk) -> R) -> R {
        self.set_fk(robot, q);
        f(&self.fk)
    }

    /// Steps `q` toward task-space rows supplied by `build(&fk, &mut rows) -> bool` (returning
    /// `true` once converged), using damped least squares on the active rows and optional
    /// active-set joint-limit projection (`within`). The active rows are those with no band,
    /// those past their bands, and those inside that the step, as `within` bounds it, would take
    /// past an edge, held at it (a disk pair as one row, along the way out): a row left out moves
    /// freely under the step for the others, and a solve that drops it once it is back inside
    /// pushes it out again by turns, zigzagging without converging. Rows join while the step has
    /// a joint for each, and one held that would stay inside without holding leaves again. A step
    /// clamped at the joint limits without `within` can still push one out. With no row given a
    /// band, it is one solve of every row, in the order built. Moving only joints `moving` marks
    /// where given. Start the series with `set_fk(robot, q)`. Every solve leaves FK at its
    /// returned configuration, so the next hand can continue directly from there.
    pub(crate) fn reach_rows(
        &mut self,
        robot: &Robot,
        q: &mut [f32],
        o: &IkSettings,
        moving: Option<&[bool]>,
        within: bool,
        mut build: impl FnMut(&Fk, &mut Vec<TaskRow>) -> bool,
    ) -> bool {
        let n = robot.dof();
        let d2 = o.damping * o.damping;
        for step in 0..=o.iterations {
            self.rows.clear();
            if build(&self.fk, &mut self.rows) {
                return true;
            }
            if step == o.iterations || self.rows.is_empty() {
                break;
            }
            let m = self.rows.len();
            let banded = self.rows.iter().any(|row| row.band > 0.0);
            let lead = if banded { self.lead_rows() } else { m };
            self.rjac.clear();
            self.rjac.resize(m * n, 0.0);
            self.rrhs.clear();
            for (r, row) in self.rows.iter().enumerate() {
                self.rrhs.push(row.residual);
                let out = &mut self.rjac[r * n..(r + 1) * n];
                for (link_i, dof) in robot.chain(row.ee) {
                    if let Some(allowed) = moving
                        && !allowed[dof]
                    {
                        continue;
                    }
                    let rate = self.fk.rate(
                        link_i,
                        &robot.links[link_i]
                            .joint
                            .actuation()
                            .expect("chain links have moving joints")
                            .1,
                    );
                    if row.angular {
                        if !self.fk.slides[link_i] {
                            let jo = rate * self.fk.axis[link_i] * o.rotation_weight;
                            out[dof] += row.direction.dot(jo);
                        }
                    } else {
                        let jp = rate * self.fk.dpoint(link_i, row.point);
                        out[dof] += row.direction.dot(jp);
                    }
                }
            }
            let scale = if banded {
                self.hold_rows(robot, q, o, within, lead)
            } else {
                self.solve_rows(0, m, n, d2);
                self.step_scale(robot, q, m, o, within)
            };
            for (j, qj) in q.iter_mut().enumerate() {
                let [lo, hi] = robot.bounds(j);
                let next = *qj + self.dq[j] * scale;
                *qj = next.clamp(lo, hi);
                self.clamped |= *qj != next;
            }
            robot.fk_into(q, &mut self.fk);
        }
        false
    }

    /// The scale of [`Reach::reach_rows`]' step `dq`, solved for its first `m` rows: within
    /// `max_step`, and with `within`, within the joints' limits.
    fn step_scale(
        &mut self,
        robot: &Robot,
        q: &[f32],
        m: usize,
        o: &IkSettings,
        within: bool,
    ) -> f32 {
        let largest = self.dq.iter().fold(0.0f32, |mx, v| mx.max(v.abs()));
        let scale = if largest > o.max_step {
            o.max_step / largest
        } else {
            1.0
        };
        let beyond = |(j, (&qj, &d)): (usize, (&f32, &f32))| {
            let [lo, hi] = robot.bounds(j);
            let next = qj + d * scale;
            next < lo || next > hi
        };
        if within && q.iter().zip(&self.dq).enumerate().any(beyond) {
            self.within_rows(robot, q, m, o, scale)
        } else {
            scale
        }
    }

    /// Puts first, in their order, the rows a solve with bands starts from: each with no band, and
    /// each past its band. The rest follow in theirs. How many lead. It runs before the rows'
    /// Jacobian is built, so that is built in this order.
    fn lead_rows(&mut self) -> usize {
        let mut lead = 0;
        for r in 0..self.rows.len() {
            let row = self.rows[r];
            if row.band == 0.0 || row.residual.abs() > row.band {
                self.rows[lead..=r].rotate_right(1);
                lead += 1;
            }
        }
        lead
    }

    /// [`Reach::reach_rows`]' step `dq` and its scale where some row has a band. The first
    /// `active` rows are active ([`Reach::lead_rows`]), each past its band to the band's edge.
    /// Rows inside their bands that the step, as `within` bounds it, takes past an edge join,
    /// held at it, while the step has a joint for each row: past that, every row is met only in
    /// least squares, and those past their bands stop short of their edges. A held row whose
    /// multiplier pulls it toward its edge, which the step would keep inside its band, leaves
    /// again. Each solve factors only the rows that joined or moved since the one before.
    fn hold_rows(
        &mut self,
        robot: &Robot,
        q: &[f32],
        o: &IkSettings,
        within: bool,
        mut active: usize,
    ) -> f32 {
        let (m, n) = (self.rows.len(), robot.dof());
        let d2 = o.damping * o.damping;
        for r in 0..active {
            let row = self.rows[r];
            if row.band > 0.0 {
                self.rrhs[r] = row.residual - row.band.copysign(row.residual);
            }
        }
        let free = (0..n).filter(|&j| (0..m).any(|r| self.rjac[r * n + j] != 0.0));
        let free = free.count();
        let past = active;
        let mut released = 0;
        let mut factored = 0;
        loop {
            self.solve_rows(factored, active, n, d2);
            factored = active;
            let scale = self.step_scale(robot, q, active, o, within);
            let mut joined = active;
            let mut r = active;
            while r < m {
                let row = self.rows[r];
                let moved = self.moved(r, n) * scale;
                if row.disk {
                    // A disk the step takes the frame out of turns to the way out: that row
                    // joins, held at the disk's edge, and the one across it stays in its band.
                    let other = self.rows[r + 1];
                    let a = row.residual - moved;
                    let b = other.residual - self.moved(r + 1, n) * scale;
                    let out = a.hypot(b);
                    if out > row.band && joined < free {
                        let (ca, cb) = (a / out, b / out);
                        for j in 0..n {
                            let (ji, jj) = (self.rjac[r * n + j], self.rjac[(r + 1) * n + j]);
                            self.rjac[r * n + j] = ca * ji + cb * jj;
                            self.rjac[(r + 1) * n + j] = ca * jj - cb * ji;
                        }
                        let residual = ca * row.residual + cb * other.residual;
                        self.rows[r] = TaskRow {
                            direction: ca * row.direction + cb * other.direction,
                            residual,
                            disk: false,
                            ..row
                        };
                        self.rows[r + 1] = TaskRow {
                            direction: ca * other.direction - cb * row.direction,
                            residual: ca * other.residual - cb * row.residual,
                            ..other
                        };
                        self.rrhs[r] = residual - row.band;
                        self.move_row(r, joined, n);
                        joined += 1;
                    }
                    r += 2;
                    continue;
                }
                let held = moved.clamp(row.residual - row.band, row.residual + row.band);
                if held != moved && joined < free {
                    self.rrhs[r] = held;
                    self.move_row(r, joined, n);
                    joined += 1;
                }
                r += 1;
            }
            if joined > active {
                active = joined;
                continue;
            }
            // A row held at the top of its range (`rrhs` above its residual) is one the step
            // would carry past it, so its multiplier pulls the motion along it down, and one
            // held at the bottom, up; one that pulls the other way stays in without holding.
            let pull = |r: usize| self.rrest[r] * (self.rrhs[r] - self.rows[r].residual).signum();
            let wrong = (past..active).filter(|&r| pull(r) > 0.0);
            match wrong.max_by(|&a, &b| pull(a).total_cmp(&pull(b))) {
                Some(r) if released < m => {
                    self.move_row(r, active - 1, n);
                    active -= 1;
                    released += 1;
                    factored = r;
                }
                _ => return scale,
            }
        }
    }

    /// The damped least-squares step `dq` for the first `m` rows of [`Reach::reach_rows`]'
    /// Jacobian and right-hand sides, damped by `d2`. The factor of the first `from` rows stands
    /// from the solve before, a row of it to each row built.
    fn solve_rows(&mut self, from: usize, m: usize, n: usize, d2: f32) {
        let stride = self.rows.len();
        self.rfactor.resize(stride * stride, 0.0);
        for r in from..m {
            let row = &self.rjac[r * n..(r + 1) * n];
            for c in 0..=r {
                let other = &self.rjac[c * n..(c + 1) * n];
                let mut s = 0.0;
                for j in 0..n {
                    s += row[j] * other[j];
                }
                if r == c {
                    s += d2;
                }
                self.rfactor[r * stride + c] = s;
            }
        }
        chol_rows(&mut self.rfactor, stride, from, m);
        self.rrest.clear();
        self.rrest.extend_from_slice(&self.rrhs[..m]);
        chol_solve_rows(&self.rfactor, stride, &mut self.rrest);
        self.dq.fill(0.0);
        add_jt(&self.rjac, &self.rrest, &mut self.dq);
    }

    /// How far the step `dq` moves the frame along row `r` of [`Reach::reach_rows`]' solve, of `n`
    /// joints.
    fn moved(&self, r: usize, n: usize) -> f32 {
        let jac = &self.rjac[r * n..(r + 1) * n];
        jac.iter().zip(&self.dq).map(|(a, b)| a * b).sum()
    }

    /// Moves row `from` of [`Reach::reach_rows`]' solve, of `n` joints each, to `to`, and the rows
    /// between by one toward `from`, in their order.
    fn move_row(&mut self, from: usize, to: usize, n: usize) {
        if from > to {
            self.rows[to..=from].rotate_right(1);
            self.rrhs[to..=from].rotate_right(1);
            self.rjac[to * n..(from + 1) * n].rotate_right(n);
        } else if from < to {
            self.rows[from..=to].rotate_left(1);
            self.rrhs[from..=to].rotate_left(1);
            self.rjac[from * n..(to + 1) * n].rotate_left(n);
        }
    }

    /// Active-set joint-limit projection for [`Reach::reach_rows`], analogous to [`Reach::within`].
    fn within_rows(
        &mut self,
        robot: &Robot,
        q: &[f32],
        m: usize,
        o: &IkSettings,
        scale: f32,
    ) -> f32 {
        let n = robot.dof();
        let d2 = o.damping * o.damping;
        self.rnormal.resize(m * m, 0.0);
        let bound = |j: usize, asked: f32| {
            let [lo, hi] = robot.bounds(j);
            let next = q[j] + asked * scale;
            if next > hi {
                Some((hi - q[j]) / scale)
            } else if next < lo {
                Some((lo - q[j]) / scale)
            } else {
                None
            }
        };
        let mut step = std::mem::take(&mut self.bounded);
        step.clear();
        step.extend_from_slice(&self.dq);
        for j in 0..n {
            self.dq[j] = bound(j, step[j]).unwrap_or(f32::NAN);
        }
        let asked =
            |jac: &[f32], j: usize, y: &[f32]| (0..m).map(|r| jac[r * n + j] * y[r]).sum::<f32>();
        for _ in 0..2 * n {
            // Solve for the remaining residual among free joints.
            self.rrest.clear();
            self.rrest.extend_from_slice(&self.rrhs[..m]);
            for j in 0..n {
                if !self.dq[j].is_nan() {
                    let h = self.dq[j];
                    for r in 0..m {
                        self.rrest[r] -= self.rjac[r * n + j] * h;
                    }
                }
            }
            for r in 0..m {
                for c in 0..=r {
                    let mut s = 0.0;
                    for j in 0..n {
                        if self.dq[j].is_nan() {
                            s += self.rjac[r * n + j] * self.rjac[c * n + j];
                        }
                    }
                    if r == c {
                        s += d2;
                    }
                    self.rnormal[r * m + c] = s;
                    self.rnormal[c * m + r] = s;
                }
            }
            chol_rows(&mut self.rnormal, m, 0, m);
            chol_solve_rows(&self.rnormal, m, &mut self.rrest);
            let mut more = false;
            for j in 0..n {
                if self.dq[j].is_nan() {
                    step[j] = asked(&self.rjac, j, &self.rrest);
                    if let Some(at) = bound(j, step[j]) {
                        self.dq[j] = at;
                        more = true;
                    }
                }
            }
            if more {
                continue;
            }
            let mut back: Option<(usize, f32)> = None;
            for j in 0..n {
                if self.dq[j].is_nan() {
                    continue;
                }
                let free = asked(&self.rjac, j, &self.rrest);
                let by = (free - self.dq[j]).abs();
                if bound(j, free) != Some(self.dq[j]) && back.is_none_or(|(_, most)| by > most) {
                    back = Some((j, by));
                }
            }
            match back {
                Some((j, _)) => self.dq[j] = f32::NAN,
                None => break,
            }
        }
        for j in 0..n {
            if self.dq[j].is_nan() {
                self.dq[j] = bound(j, step[j]).unwrap_or(step[j]);
            }
        }
        self.bounded = step;
        let largest = self.dq.iter().fold(0.0f32, |mx, v| mx.max(v.abs()));
        if largest * scale > o.max_step {
            o.max_step / largest
        } else {
            scale
        }
    }

    /// How far hand `hand` is from `target` at `q`: meters, and radians.
    #[inline]
    pub(crate) fn error(
        &mut self,
        robot: &Robot,
        hand: usize,
        target: &(Vec3, Mat3),
        q: &[f32],
    ) -> [f32; 2] {
        robot.fk_into(q, &mut self.fk);
        let (_, position, rotation) = pose_error(&self.fk, robot.ee_links[hand], target, 1.0);
        [position, rotation]
    }
}

/// Collision gradient of the trajectory cost at sample `s` of span `span`, with respect to the
/// configuration there, and with `REGION` the gradient of `region`'s cost if any. Must match
/// `traj_samples` in kernels.wgsl.
#[expect(
    clippy::too_many_arguments,
    reason = "the scalar twin of a kernel, which takes the same inputs"
)]
#[cfg(feature = "plan")]
fn traj_sample_grad<const REGION: bool>(
    robot: &Robot,
    world: &CpuWorld,
    region: Option<&Region>,
    cp: &[f32],
    span: usize,
    s: usize,
    o: &PlanSettings,
    out: &mut [f32],
    scratch: &mut Scratch,
) {
    let n = robot.dof();
    spline::blend(
        cp,
        n,
        span,
        spline::basis(spline::sample_u(s, o.samples_per_span)),
        &mut scratch.q,
    );
    robot.fk_into(&scratch.q, &mut scratch.fk);
    out.fill(0.0);
    collision::<true, false>(
        robot,
        world,
        &scratch.fk,
        &o.collision,
        out,
        &mut scratch.collision,
    );
    if REGION && let Some(region) = region {
        region.cost(robot, &scratch.fk, Some(out), &mut scratch.constraint);
    }
}

#[cfg(feature = "plan")]
/// Gradient of the trajectory cost w.r.t. free control point `t`: the collision gradients of the
/// samples it shapes, each weighted by its basis value there, plus smoothness on the control
/// points. A free point has three pinned ones on either side, so `t - 2` and `t + 2` are points of
/// the path and `t - i` a span of it for each `i < 4`. Must match `traj_grad` in kernels.wgsl.
fn traj_grad(
    cp: &[f32],
    sample_grad: &[f32],
    n: usize,
    t: usize,
    o: &PlanSettings,
    out: &mut [f32],
) {
    let k = o.samples_per_span;
    let q = |i: usize, j: usize| cp[i * n + j];
    out.fill(0.0);
    // Control point t is point i of span t - i.
    for i in 0..4 {
        for s in 0..k {
            let w = spline::basis(spline::sample_u(s, k))[i];
            let g = &sample_grad[((t - i) * k + s) * n..((t - i) * k + s + 1) * n];
            for j in 0..n {
                out[j] += w * g[j];
            }
        }
    }
    for j in 0..n {
        let (qm, q0, qp) = (q(t - 1, j), q(t, j), q(t + 1, j));
        let mut g = 2.0 * o.velocity_weight * (2.0 * q0 - qm - qp);
        g += 2.0 * o.acceleration_weight * -2.0 * (qp - 2.0 * q0 + qm);
        g += 2.0 * o.acceleration_weight * (q0 - 2.0 * qm + q(t - 2, j));
        g += 2.0 * o.acceleration_weight * (q(t + 2, j) - 2.0 * qp + q0);
        out[j] += g;
    }
}

#[cfg(feature = "plan")]
/// Control point `t`, joint `j` of the candidate path `x + alpha d`: free points move and are
/// clamped to the joint range, the three pinned at each end stay. Must match `candidate` in
/// kernels.wgsl.
fn candidate(robot: &Robot, x: &[f32], d: &[f32], alpha: f32, t: usize, j: usize) -> f32 {
    let n = robot.dof();
    let i = t * n + j;
    if t < 3 || t >= x.len() / n - 3 {
        return x[i];
    }
    let [lo, hi] = robot.bounds(j);
    (x[i] + alpha * d[i]).clamp(lo, hi)
}

/// Collision cost at sample `s` of span `span` of the candidate path `x + alpha d`, and with
/// `REGION` `region`'s if any. Must match `traj_costs` in kernels.wgsl.
#[expect(
    clippy::too_many_arguments,
    reason = "the scalar twin of a kernel, which takes the same inputs"
)]
#[cfg(feature = "plan")]
fn traj_cost<const REGION: bool>(
    robot: &Robot,
    world: &CpuWorld,
    region: Option<&Region>,
    x: &[f32],
    d: &[f32],
    alpha: f32,
    span: usize,
    s: usize,
    o: &PlanSettings,
    scratch: &mut Scratch,
) -> f32 {
    let n = robot.dof();
    let w = spline::basis(spline::sample_u(s, o.samples_per_span));
    for j in 0..n {
        let c = |i: usize| candidate(robot, x, d, alpha, span + i, j);
        scratch.q[j] = w[0] * c(0) + w[1] * c(1) + w[2] * c(2) + w[3] * c(3);
    }
    robot.fk_into(&scratch.q, &mut scratch.fk);
    let cost = collision::<false, false>(
        robot,
        world,
        &scratch.fk,
        &o.collision,
        &mut [],
        &mut scratch.collision,
    )
    .cost;
    match region {
        Some(r) if REGION => cost + r.cost(robot, &scratch.fk, None, &mut scratch.constraint),
        _ => cost,
    }
}

#[cfg(feature = "plan")]
/// One path's L-BFGS state, as kernels.wgsl keeps it in `aux`.
struct Lbfgs {
    /// Collision cost per line-search step and sample.
    costs: Vec<f32>,
    grad: Vec<f32>,
    prev_grad: Vec<f32>,
    dir: Vec<f32>,
    /// The last accepted step, waiting for the gradient change it caused.
    pending_step: Vec<f32>,
    /// Ring buffers of `history` steps and gradient changes; `newest` is the latest slot.
    steps: Vec<f32>,
    changes: Vec<f32>,
    cost: f32,
    count: usize,
    newest: usize,
    started: bool,
    pending: bool,
}

#[cfg(feature = "plan")]
impl Lbfgs {
    fn new(points: usize, n: usize, samples: usize, o: &PlanSettings) -> Self {
        let tn = points * n;
        Self {
            costs: vec![0.0; LINE_SEARCH.len() * samples],
            grad: vec![0.0; tn],
            prev_grad: vec![0.0; tn],
            dir: vec![0.0; tn],
            pending_step: vec![0.0; tn],
            steps: vec![0.0; o.history * tn],
            changes: vec![0.0; o.history * tn],
            cost: 0.0,
            count: 0,
            newest: 0,
            started: false,
            pending: false,
        }
    }
}

#[cfg(feature = "plan")]
/// Line search: the trajectory cost of each step along the direction; the cheapest moves the path
/// if it lowers the cost, otherwise the history resets. Must match `traj_search` in kernels.wgsl.
fn traj_search(robot: &Robot, x: &mut [f32], st: &mut Lbfgs, o: &PlanSettings) {
    let n = robot.dof();
    let t_count = x.len() / n;
    let samples = st.costs.len() / LINE_SEARCH.len();
    let mut best = None;
    for (c, &alpha) in LINE_SEARCH.iter().enumerate() {
        let mut total = 0.0;
        for s in 0..samples {
            total += st.costs[c * samples + s];
        }
        for j in 0..n {
            // Each candidate point once, sliding along the path: (before, previous, current).
            let (mut before, mut previous) = (0.0, candidate(robot, x, &st.dir, alpha, 0, j));
            for t in 1..t_count {
                let current = candidate(robot, x, &st.dir, alpha, t, j);
                let v = current - previous;
                total += o.velocity_weight * v * v;
                if t >= 2 {
                    let a = current - 2.0 * previous + before;
                    total += o.acceleration_weight * a * a;
                }
                (before, previous) = (previous, current);
            }
        }
        if (best.is_none() && !st.started) || total < st.cost {
            st.cost = total;
            best = Some(alpha);
        }
    }
    let Some(alpha) = best else {
        st.pending = false;
        st.count = 0;
        return;
    };
    for t in 3..t_count - 3 {
        for j in 0..n {
            let i = t * n + j;
            let moved = candidate(robot, x, &st.dir, alpha, t, j);
            st.pending_step[i] = moved - x[i];
            x[i] = moved;
        }
    }
    st.started = true;
    st.pending = true;
}

#[cfg(feature = "plan")]
/// Records the last step and the gradient change it caused, then the L-BFGS two-loop recursion
/// for the next direction; steepest descent scaled to `initial_step` without history or when
/// the recursion fails to descend. Must match `lbfgs_direction` in kernels.wgsl.
fn lbfgs_direction(st: &mut Lbfgs, n: usize, o: &PlanSettings) {
    let tn = st.grad.len();
    let free = 3 * n..tn - 3 * n;
    let m = o.history;
    if st.pending {
        let mut sy = 0.0;
        for i in free.clone() {
            sy += st.pending_step[i] * (st.grad[i] - st.prev_grad[i]);
        }
        if sy > 1e-10 {
            let slot = if st.count == 0 {
                0
            } else {
                (st.newest + 1) % m
            };
            for i in free.clone() {
                st.steps[slot * tn + i] = st.pending_step[i];
                st.changes[slot * tn + i] = st.grad[i] - st.prev_grad[i];
            }
            st.newest = slot;
            st.count = (st.count + 1).min(m);
        }
        st.pending = false;
    }
    let mut largest = 0.0f32;
    for i in free.clone() {
        st.prev_grad[i] = st.grad[i];
        st.dir[i] = -st.grad[i];
        largest = largest.max(st.grad[i].abs());
    }
    let dot = |a: &[f32], b: &[f32]| free.clone().map(|i| a[i] * b[i]).sum::<f32>();
    let mut alpha = [0.0f32; MAX_HISTORY];
    for a in 0..st.count {
        let slot = (st.newest + m - a) % m;
        let (s, y) = (
            &st.steps[slot * tn..(slot + 1) * tn],
            &st.changes[slot * tn..(slot + 1) * tn],
        );
        alpha[a] = dot(s, &st.dir) / dot(y, s);
        for i in free.clone() {
            st.dir[i] -= alpha[a] * y[i];
        }
    }
    let gamma = if st.count > 0 {
        let slot = st.newest;
        let (s, y) = (
            &st.steps[slot * tn..(slot + 1) * tn],
            &st.changes[slot * tn..(slot + 1) * tn],
        );
        dot(s, y) / dot(y, y)
    } else if largest > 0.0 {
        o.initial_step / largest
    } else {
        0.0
    };
    for i in free.clone() {
        st.dir[i] *= gamma;
    }
    for a in (0..st.count).rev() {
        let slot = (st.newest + m - a) % m;
        let (s, y) = (
            &st.steps[slot * tn..(slot + 1) * tn],
            &st.changes[slot * tn..(slot + 1) * tn],
        );
        let beta = dot(y, &st.dir) / dot(y, s);
        for i in free.clone() {
            st.dir[i] += (alpha[a] - beta) * s[i];
        }
    }
    if largest > 0.0 && dot(&st.dir, &st.grad) >= 0.0 {
        st.count = 0;
        for i in free.clone() {
            st.dir[i] = -st.grad[i] * (o.initial_step / largest);
        }
    }
}

#[cfg(feature = "plan")]
/// `f(scratch, index, chunk)` over `size`-long chunks of `data`: on the pool's threads, each with
/// its own scratch, when `parallel`; otherwise in order with `scratch`.
fn each_chunk<T: Send>(
    parallel: bool,
    robot: &Robot,
    scratch: &mut Scratch,
    data: &mut [T],
    size: usize,
    f: impl Fn(&mut Scratch, usize, &mut [T]) + Sync,
) {
    if parallel {
        data.par_chunks_mut(size)
            .enumerate()
            .for_each_init(|| Scratch::new(robot), |s, (i, chunk)| f(s, i, chunk));
    } else {
        for (i, chunk) in data.chunks_mut(size).enumerate() {
            f(scratch, i, chunk);
        }
    }
}

#[cfg(feature = "plan")]
/// Optimizes one path's control points in place in `world`, holding the three at each end fixed,
/// keeping `region`'s constraints if any, and stops between rounds once `deadline` passes. With
/// `parallel`, its samples are spread over the current pool's threads.
pub(crate) fn optimize_path(
    robot: &Robot,
    world: &CpuWorld,
    region: Option<Arc<Region>>,
    tr: &mut [f32],
    o: &PlanSettings,
    deadline: Option<Instant>,
    parallel: bool,
) {
    let mut optimizer = PathOptimizer::new(robot, tr.len() / robot.dof(), o, region);
    optimizer.run(robot, world, tr, o.iterations, deadline, parallel);
}

#[cfg(feature = "plan")]
/// Precomputed stationary geometry and link-pair schedule for [`PathOptimizer`] when joints are
/// held fixed, so only the moving joints' links, spheres, and incident pairs run per sample.
struct HeldOpt {
    held_joints: Vec<usize>,
    free_joints: Vec<usize>,
    held_mask: Vec<bool>,
    start: Vec<f32>,
    link_moving: Vec<bool>,
    moving_links: Vec<usize>,
    moving_sphere_links: Vec<usize>,
    moving_world_links: Vec<usize>,
    intra_moving_pairs: Vec<(usize, usize)>,
    stationary_groups: Vec<StationaryGroup>,
    stationary_fk: Fk,
    stationary_centers: Vec<Vec3>,
    stationary_bounds: Vec<Vec3>,
    stationary_clusters: Vec<Vec3>,
}

#[cfg(feature = "plan")]
struct StationaryGroup {
    aabb: (Vec3, Vec3),
    /// `(moving_link, stationary_link)` pairs checked when `moving_aabb` overlaps `aabb`.
    pairs: Vec<(usize, usize)>,
}

#[cfg(feature = "plan")]
impl HeldOpt {
    fn new(robot: &Robot, hold: &[usize], start: &[f32]) -> Self {
        let n = robot.dof();
        let nl = robot.links.len();
        let mut held_mask = vec![false; n];
        for &j in hold {
            held_mask[j] = true;
        }
        let held_joints: Vec<usize> = (0..n).filter(|&j| held_mask[j]).collect();
        let free_joints: Vec<usize> = (0..n).filter(|&j| !held_mask[j]).collect();
        let mut link_moving = vec![false; nl];
        for (i, link) in robot.links.iter().enumerate() {
            let parent_moves = link.parent.is_some_and(|p| link_moving[p]);
            let self_moves = link.joint.actuation().is_some_and(|(j, _)| !held_mask[j]);
            link_moving[i] = parent_moves || self_moves;
        }
        let moving_links: Vec<usize> = (0..nl).filter(|&i| link_moving[i]).collect();
        let moving_sphere_links: Vec<usize> = (0..nl)
            .filter(|&i| link_moving[i] && robot.sphere_ranges[i][1] > 0)
            .collect();
        let moving_world_links: Vec<usize> = (0..nl)
            .filter(|&i| {
                link_moving[i] && robot.sphere_ranges[i][1] > 0 && !robot.links[i].chain.is_empty()
            })
            .collect();
        let stationary_fk = robot.fk(start);
        let stationary_centers: Vec<Vec3> = robot
            .spheres
            .iter()
            .map(|sp| stationary_fk.rot[sp.link] * sp.center + stationary_fk.pos[sp.link])
            .collect();
        let stationary_bounds: Vec<Vec3> = robot
            .link_bounds
            .iter()
            .enumerate()
            .map(|(l, b)| {
                if robot.sphere_ranges[l][1] > 0 {
                    stationary_fk.rot[l] * Vec3::new(b[0], b[1], b[2]) + stationary_fk.pos[l]
                } else {
                    Vec3::ZERO
                }
            })
            .collect();
        let mut stationary_clusters = if robot.has_clusters {
            vec![Vec3::ZERO; robot.link_clusters.len()]
        } else {
            Vec::new()
        };
        if robot.has_clusters {
            for (link, &[base, count]) in robot.cluster_ranges.iter().enumerate() {
                if count > 1 {
                    let (base, count) = (base as usize, count as usize);
                    let (r, p) = (stationary_fk.rot[link], stationary_fk.pos[link]);
                    for (dst, &cl) in stationary_clusters[base..base + count]
                        .iter_mut()
                        .zip(&robot.link_clusters[base..base + count])
                    {
                        *dst = r * Vec3::new(cl[0], cl[1], cl[2]) + p;
                    }
                }
            }
        }
        // Group stationary links by their top-most non-root ancestor (typically one group per
        // stationary arm) so separated stationary arms skip all their link pairs in one AABB test.
        let mut root_group = vec![0usize; nl];
        for (i, link) in robot.links.iter().enumerate() {
            root_group[i] = match link.parent {
                None => i,
                Some(p) if robot.links[p].parent.is_none() => i,
                Some(p) => root_group[p],
            };
        }
        let mut intra_moving_pairs = Vec::new();
        let mut by_group: std::collections::BTreeMap<usize, Vec<(usize, usize)>> =
            std::collections::BTreeMap::new();
        for lp in &robot.self_link_pairs {
            let (a, b) = (lp.a as usize, lp.b as usize);
            match (link_moving[a], link_moving[b]) {
                (false, false) => {}
                (true, true) => intra_moving_pairs.push((a, b)),
                (true, false) => by_group.entry(root_group[b]).or_default().push((a, b)),
                (false, true) => by_group.entry(root_group[a]).or_default().push((b, a)),
            }
        }
        let stationary_groups = by_group
            .into_values()
            .map(|pairs| {
                let mut lo = Vec3::splat(f32::INFINITY);
                let mut hi = Vec3::splat(f32::NEG_INFINITY);
                for &(_, s_link) in &pairs {
                    let c = stationary_bounds[s_link];
                    let (l_lo, l_hi) = outward_aabb(c, robot.link_bounds[s_link][3]);
                    lo = lo.min(l_lo);
                    hi = hi.max(l_hi);
                }
                StationaryGroup {
                    aabb: (lo, hi),
                    pairs,
                }
            })
            .collect();
        Self {
            held_joints,
            free_joints,
            held_mask,
            start: start.to_vec(),
            link_moving,
            moving_links,
            moving_sphere_links,
            moving_world_links,
            intra_moving_pairs,
            stationary_groups,
            stationary_fk,
            stationary_centers,
            stationary_bounds,
            stationary_clusters,
        }
    }

    fn init_scratch(&self, robot: &Robot) -> Scratch {
        let mut s = Scratch::new(robot);
        self.seed_scratch(&mut s);
        s
    }

    fn seed_scratch(&self, s: &mut Scratch) {
        s.q.copy_from_slice(&self.start);
        s.fk.clone_from(&self.stationary_fk);
        s.collision
            .centers
            .copy_from_slice(&self.stationary_centers);
        s.collision
            .bound_centers
            .copy_from_slice(&self.stationary_bounds);
        s.collision
            .cluster_centers
            .copy_from_slice(&self.stationary_clusters);
    }
}

#[cfg(feature = "plan")]
#[expect(
    clippy::too_many_arguments,
    reason = "hot held-joint self-collision pair helper"
)]
#[inline]
fn self_pair_held<const GRADIENT: bool>(
    robot: &Robot,
    w: &CollisionWeights,
    (bc_all, cc_all): (&[Vec3], &[Vec3]),
    sc: &[Vec3],
    (la, lb): (usize, usize),
    (move_a, move_b): (bool, bool),
    cost: &mut f32,
    touched: &mut bool,
    (force, moment): (&mut [Vec3], &mut [Vec3]),
) {
    let gate = w.self_margin.max(0.0);
    let slack_gate = gate * RADIUS_PAD_SCALE + 1e-5;
    let (ba, bb) = (robot.link_bounds[la], robot.link_bounds[lb]);
    let (ca_bound0, cb_bound0) = (bc_all[la], bc_all[lb]);
    let (ra_bound, rb_bound) = (
        outward_radius(ca_bound0, ba[3]),
        outward_radius(cb_bound0, bb[3]),
    );
    let reach = slack_gate + ra_bound + rb_bound;
    if (ca_bound0 - cb_bound0).length_squared() > reach * reach {
        return;
    }
    let [ca_base0, nca0] = robot.cluster_ranges[la].map(|v| v as usize);
    let [cb_base0, ncb0] = robot.cluster_ranges[lb].map(|v| v as usize);
    if !robot.has_clusters || (nca0 <= 1 && ncb0 <= 1) {
        let [first_a, count_a] = robot.sphere_ranges[la].map(|v| v as usize);
        let [first_b, count_b] = robot.sphere_ranges[lb].map(|v| v as usize);
        let a_side = &robot.spheres[first_a..first_a + count_a];
        let b_side = &robot.spheres[first_b..first_b + count_b];
        let b_centers = &sc[first_b..first_b + count_b];
        for (sa, &pa) in a_side.iter().zip(&sc[first_a..first_a + count_a]) {
            let ra_s = sa.radius + sa.self_buffer;
            let r = slack_gate + rb_bound + ra_s;
            if r > 0.0 && (pa - cb_bound0).length_squared() > r * r {
                continue;
            }
            for (sb, &pb) in b_side.iter().zip(b_centers) {
                let rb_s = sb.radius + sb.self_buffer;
                let diff = pa - pb;
                let d2 = diff.length_squared();
                let thresh = w.self_margin + ra_s + rb_s + 1e-5;
                if thresh <= 0.0 || d2 >= thresh * thresh {
                    continue;
                }
                let dist = d2.sqrt();
                let pen = w.self_margin - (dist - ra_s - rb_s);
                if pen > 0.0 {
                    *cost += w.self_collision * pen * pen;
                    if GRADIENT {
                        let u = if dist > 1e-9 { diff / dist } else { Vec3::X };
                        let g = 2.0 * w.self_collision * pen * u;
                        if move_a {
                            force[la] -= g;
                            moment[la] -= pa.cross(g);
                            *touched = true;
                        }
                        if move_b {
                            force[lb] += g;
                            moment[lb] += pb.cross(g);
                            *touched = true;
                        }
                    }
                }
            }
        }
        return;
    }
    let [first_a, count_a] = robot.sphere_ranges[la].map(|v| v as usize);
    let [first_b, count_b] = robot.sphere_ranges[lb].map(|v| v as usize);
    for ca_i in 0..nca0 {
        let (ca_c, ca_r) = if nca0 > 1 {
            let cl_a = robot.link_clusters[ca_base0 + ca_i];
            let cc = cc_all[ca_base0 + ca_i];
            let cr = outward_radius(cc, cl_a[3]);
            let r = slack_gate + cr + rb_bound;
            if r > 0.0 && (cc - cb_bound0).length_squared() > r * r {
                continue;
            }
            (cc, cr)
        } else {
            (ca_bound0, ra_bound)
        };
        let a_start = first_a + ca_i * CLUSTER_SIZE;
        let a_end = if nca0 > 1 {
            (a_start + CLUSTER_SIZE).min(first_a + count_a)
        } else {
            first_a + count_a
        };
        for cb_i in 0..ncb0 {
            let (cb_c, cb_r) = if ncb0 > 1 {
                let cl_b = robot.link_clusters[cb_base0 + cb_i];
                let cc = cc_all[cb_base0 + cb_i];
                let cr = outward_radius(cc, cl_b[3]);
                let r = slack_gate + ca_r + cr;
                if r > 0.0 && (ca_c - cc).length_squared() > r * r {
                    continue;
                }
                (cc, cr)
            } else {
                (cb_bound0, rb_bound)
            };
            let b_start = first_b + cb_i * CLUSTER_SIZE;
            let b_end = if ncb0 > 1 {
                (b_start + CLUSTER_SIZE).min(first_b + count_b)
            } else {
                first_b + count_b
            };
            for sa_idx in a_start..a_end {
                let sa = &robot.spheres[sa_idx];
                let pa = sc[sa_idx];
                let ra_s = sa.radius + sa.self_buffer;
                let r = slack_gate + ra_s + cb_r;
                if r > 0.0 && (pa - cb_c).length_squared() > r * r {
                    continue;
                }
                for sb_idx in b_start..b_end {
                    let sb = &robot.spheres[sb_idx];
                    let pb = sc[sb_idx];
                    let rb_s = sb.radius + sb.self_buffer;
                    let diff = pa - pb;
                    let d2 = diff.length_squared();
                    let thresh = w.self_margin + ra_s + rb_s + 1e-5;
                    if thresh <= 0.0 || d2 >= thresh * thresh {
                        continue;
                    }
                    let dist = d2.sqrt();
                    let pen = w.self_margin - (dist - ra_s - rb_s);
                    if pen > 0.0 {
                        *cost += w.self_collision * pen * pen;
                        if GRADIENT {
                            let u = if dist > 1e-9 { diff / dist } else { Vec3::X };
                            let g = 2.0 * w.self_collision * pen * u;
                            if move_a {
                                force[la] -= g;
                                moment[la] -= pa.cross(g);
                                *touched = true;
                            }
                            if move_b {
                                force[lb] += g;
                                moment[lb] += pb.cross(g);
                                *touched = true;
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(feature = "plan")]
/// Collision cost (and optional free-joint gradient) updating only the moving links of `held`.
fn collision_held<const GRADIENT: bool>(
    robot: &Robot,
    world: &CpuWorld,
    held: &HeldOpt,
    fk: &Fk,
    w: &CollisionWeights,
    grad: &mut [f32],
    buffers: &mut CollisionBuffers,
) -> f32 {
    let (rot, pos) = (&fk.rot[..], &fk.pos[..]);
    let CollisionBuffers {
        centers: sc,
        bound_centers: bc_all,
        cluster_centers: cc_all,
        force,
        moment,
    } = buffers;
    let gate = w.self_margin.max(0.0);
    let mut mov_lo = Vec3::splat(f32::INFINITY);
    let mut mov_hi = Vec3::splat(f32::NEG_INFINITY);
    for &link in &held.moving_sphere_links {
        let (r, p) = (rot[link], pos[link]);
        let [first, count] = robot.sphere_ranges[link].map(|v| v as usize);
        for s in first..first + count {
            sc[s] = r * robot.spheres[s].center + p;
        }
        let b = robot.link_bounds[link];
        let bc = r * Vec3::new(b[0], b[1], b[2]) + p;
        bc_all[link] = bc;
        let (l_lo, l_hi) = outward_aabb(bc, b[3] + gate + 1e-4);
        mov_lo = mov_lo.min(l_lo);
        mov_hi = mov_hi.max(l_hi);
        if robot.has_clusters {
            let [base, ccount] = robot.cluster_ranges[link].map(|v| v as usize);
            if ccount > 1 {
                for (dst, &cl) in cc_all[base..base + ccount]
                    .iter_mut()
                    .zip(&robot.link_clusters[base..base + ccount])
                {
                    *dst = r * Vec3::new(cl[0], cl[1], cl[2]) + p;
                }
            }
        }
    }
    let sc = &sc[..];
    let bc_all = &bc_all[..];
    let cc_all = &cc_all[..];
    let mut touched = false;
    let (mut cost, mut wmin) = (0.0f32, FAR);
    let world_gate = w.margin.max(0.0);
    let guarded = world.primitive_touch.has_guards();
    for &link in &held.moving_world_links {
        let [first, count] = robot.sphere_ranges[link];
        let b = robot.link_bounds[link];
        let bc = bc_all[link];
        for run in &world.runs {
            if run.grids {
                (cost, wmin, touched) = grid_run::<GRADIENT>(
                    robot,
                    world,
                    run,
                    (link, bc, b[3]),
                    sc,
                    w,
                    (cost, wmin, touched),
                    (force.as_mut_slice(), moment.as_mut_slice()),
                );
                continue;
            }
            if guarded {
                (cost, wmin, touched) = primitive_run_guarded::<GRADIENT>(
                    robot,
                    world,
                    run,
                    (link, bc, b[3]),
                    sc,
                    w,
                    (cost, wmin, touched),
                    (force.as_mut_slice(), moment.as_mut_slice()),
                );
                continue;
            }
            for j in run.first..run.end {
                if world.primitive_touch.contains(j, link) {
                    continue;
                }
                let o = &world.primitives[j];
                let gap = obstacle_distance(o, &bc).0 - b[3];
                if gap > world_gate {
                    continue;
                }
                for s in first as usize..(first + count) as usize {
                    let (dist, g) = obstacle_distance(o, &sc[s]);
                    world_sphere!(
                        robot, w, sc, s, link, dist, g, cost, wmin, touched, force, moment
                    );
                }
            }
        }
    }
    let _ = wmin;
    for &(la, lb) in &held.intra_moving_pairs {
        self_pair_held::<GRADIENT>(
            robot,
            w,
            (bc_all, cc_all),
            sc,
            (la, lb),
            (/* move_a */ true, /* move_b */ true),
            &mut cost,
            &mut touched,
            (force, moment),
        );
    }
    for group in &held.stationary_groups {
        let (glo, ghi) = group.aabb;
        if mov_hi.x < glo.x
            || ghi.x < mov_lo.x
            || mov_hi.y < glo.y
            || ghi.y < mov_lo.y
            || mov_hi.z < glo.z
            || ghi.z < mov_lo.z
        {
            continue;
        }
        for &(m_link, s_link) in &group.pairs {
            self_pair_held::<GRADIENT>(
                robot,
                w,
                (bc_all, cc_all),
                sc,
                (m_link, s_link),
                (/* move_a */ true, /* move_b */ false),
                &mut cost,
                &mut touched,
                (force, moment),
            );
        }
    }
    if GRADIENT && touched {
        for &i in held.moving_links.iter().rev() {
            let link = &robot.links[i];
            let (f, m) = (force[i], moment[i]);
            (force[i], moment[i]) = (Vec3::ZERO, Vec3::ZERO);
            match link.joint {
                JointKind::Revolute { dof, curve, .. } if !held.held_mask[dof] => {
                    grad[dof] += fk.rate(i, &curve) * fk.axis[i].dot(m - pos[i].cross(f));
                }
                JointKind::Prismatic { dof, curve, .. } if !held.held_mask[dof] => {
                    grad[dof] += fk.rate(i, &curve) * fk.axis[i].dot(f);
                }
                JointKind::Fixed | JointKind::Revolute { .. } | JointKind::Prismatic { .. } => {}
            }
            if let Some(p) = link.parent
                && held.link_moving[p]
            {
                force[p] += f;
                moment[p] += m;
            }
        }
    }
    cost
}

#[cfg(feature = "plan")]
/// One path's trajectory optimization (`optimize_path`), run a few rounds at a time: each `run`
/// goes on where the last stopped, so the rounds take the same steps however they are split.
pub(crate) struct PathOptimizer {
    o: PlanSettings,
    /// The constraints its samples keep, as costs (`Region::inset`).
    region: Option<Arc<Region>>,
    /// When joints are held fixed (`Repair`), caches stationary FK, spheres, and bounds.
    held: Option<Box<HeldOpt>>,
    st: Lbfgs,
    sample_grad: Vec<f32>,
    scratch: Scratch,
    /// The next round; the first only prices the seed, whose direction is still zero.
    round: u32,
    /// Whether the last round moved the path and its next direction is still to find.
    direction_due: bool,
    over: bool,
}

#[cfg(feature = "plan")]
impl PathOptimizer {
    pub(crate) fn new(
        robot: &Robot,
        points: usize,
        o: &PlanSettings,
        region: Option<Arc<Region>>,
    ) -> Self {
        let n = robot.dof();
        let samples = (points - 3) * o.samples_per_span;
        Self {
            o: *o,
            region,
            held: None,
            st: Lbfgs::new(points, n, samples, o),
            sample_grad: vec![0.0; samples * n],
            scratch: Scratch::new(robot),
            round: 0,
            direction_due: false,
            over: false,
        }
    }

    /// [`Self::new`] for a path with `hold` joints fixed at `start`: caches stationary links,
    /// spheres, and bounds across all rounds and keeps held joints fixed during optimization.
    pub(crate) fn new_held(
        robot: &Robot,
        points: usize,
        o: &PlanSettings,
        region: Option<Arc<Region>>,
        hold: &[usize],
        start: &[f32],
    ) -> Self {
        let held = Box::new(HeldOpt::new(robot, hold, start));
        let scratch = held.init_scratch(robot);
        let n = robot.dof();
        let samples = (points - 3) * o.samples_per_span;
        Self {
            o: *o,
            region,
            held: Some(held),
            st: Lbfgs::new(points, n, samples, o),
            sample_grad: vec![0.0; samples * n],
            scratch,
            round: 0,
            direction_due: false,
            over: false,
        }
    }

    /// Whether every round has run, or the optimization stopped early.
    pub(crate) fn finished(&self) -> bool {
        self.over
    }

    /// Runs the rounds up to and including `through` (at most the options' iterations) on `tr`,
    /// the path the earlier rounds left, or until `deadline` passes. With `parallel`, samples are
    /// spread over the current pool's threads.
    pub(crate) fn run(
        &mut self,
        robot: &Robot,
        world: &CpuWorld,
        tr: &mut [f32],
        through: u32,
        deadline: Option<Instant>,
        parallel: bool,
    ) {
        if self.held.is_some() {
            if self.region.is_some() {
                self.rounds_held::<true>(robot, world, tr, through, deadline, parallel);
            } else {
                self.rounds_held::<false>(robot, world, tr, through, deadline, parallel);
            }
            return;
        }
        if self.region.is_some() {
            self.rounds::<true>(robot, world, tr, through, deadline, parallel);
        } else {
            self.rounds::<false>(robot, world, tr, through, deadline, parallel);
        }
    }

    #[inline(never)]
    fn rounds_held<const REGION: bool>(
        &mut self,
        robot: &Robot,
        world: &CpuWorld,
        tr: &mut [f32],
        through: u32,
        deadline: Option<Instant>,
        parallel: bool,
    ) {
        let Self {
            o,
            region,
            held,
            st,
            sample_grad,
            scratch,
            ..
        } = self;
        let held = held.as_deref().expect("held cache present");
        let region = region.as_deref();
        let (n, k) = (robot.dof(), o.samples_per_span);
        let (t_count, samples) = (tr.len() / n, (tr.len() / n - 3) * k);
        // Pin held joints on entry so every sample uses the cached stationary kinematics.
        for row in tr.chunks_exact_mut(n) {
            for &j in &held.held_joints {
                row[j] = held.start[j];
            }
        }
        while !self.over && self.round <= through.min(o.iterations) {
            if self.direction_due {
                let tr_ref = &*tr;
                let eval_grad = |s: &mut Scratch, i: usize, g: &mut [f32]| {
                    let (span, sub) = (i / k, i % k);
                    let w = spline::basis(spline::sample_u(sub, k));
                    for &j in &held.free_joints {
                        s.q[j] = w[0] * tr_ref[span * n + j]
                            + w[1] * tr_ref[(span + 1) * n + j]
                            + w[2] * tr_ref[(span + 2) * n + j]
                            + w[3] * tr_ref[(span + 3) * n + j];
                    }
                    robot.fk_subset(&s.q, &held.moving_links, &mut s.fk);
                    g.fill(0.0);
                    collision_held::<true>(
                        robot,
                        world,
                        held,
                        &s.fk,
                        &o.collision,
                        g,
                        &mut s.collision,
                    );
                    if REGION && let Some(region) = region {
                        region.cost(robot, &s.fk, Some(g), &mut s.constraint);
                        for &j in &held.held_joints {
                            g[j] = 0.0;
                        }
                    }
                };
                if parallel {
                    sample_grad
                        .par_chunks_mut(n)
                        .enumerate()
                        .for_each_init(|| held.init_scratch(robot), |s, (i, g)| eval_grad(s, i, g));
                } else {
                    for (i, g) in sample_grad.chunks_mut(n).enumerate() {
                        eval_grad(scratch, i, g);
                    }
                }
                for t in 3..t_count - 3 {
                    let grad_row = &mut st.grad[t * n..(t + 1) * n];
                    traj_grad(tr, sample_grad, n, t, o, grad_row);
                    for &j in &held.held_joints {
                        grad_row[j] = 0.0;
                    }
                }
                lbfgs_direction(st, n, o);
                self.direction_due = false;
            }
            if deadline.is_some_and(|d| Instant::now() >= d) {
                self.over = true;
                break;
            }
            let tr_ref = &*tr;
            let dir = &st.dir;
            let eval_cost = |s: &mut Scratch, idx: usize, cost: &mut [f32]| {
                let (c, i) = (idx / samples, idx % samples);
                let (span, sub) = (i / k, i % k);
                let alpha = LINE_SEARCH[c];
                let w = spline::basis(spline::sample_u(sub, k));
                for &j in &held.free_joints {
                    let c_at = |m: usize| candidate(robot, tr_ref, dir, alpha, span + m, j);
                    s.q[j] = w[0] * c_at(0) + w[1] * c_at(1) + w[2] * c_at(2) + w[3] * c_at(3);
                }
                robot.fk_subset(&s.q, &held.moving_links, &mut s.fk);
                let val = collision_held::<false>(
                    robot,
                    world,
                    held,
                    &s.fk,
                    &o.collision,
                    &mut [],
                    &mut s.collision,
                );
                cost[0] = match region {
                    Some(r) if REGION => val + r.cost(robot, &s.fk, None, &mut s.constraint),
                    _ => val,
                };
            };
            if parallel {
                st.costs
                    .par_chunks_mut(1)
                    .enumerate()
                    .for_each_init(|| held.init_scratch(robot), |s, (i, c)| eval_cost(s, i, c));
            } else {
                for (i, c) in st.costs.chunks_mut(1).enumerate() {
                    eval_cost(scratch, i, c);
                }
            }
            let steepest = st.count == 0;
            traj_search(robot, tr, st, o);
            if self.round == o.iterations || (steepest && st.started && !st.pending) {
                self.over = true;
            } else {
                self.direction_due = true;
            }
            self.round += 1;
        }
    }

    /// `run`, with the constraints' costs compiled in only with `REGION`: inlined beside the
    /// collision checks, they grow the sample loops of plans that keep none.
    // With `REGION` for every plan, the `latency` example's plans of 16 problems of 4 optimized
    // seeds took 3% to 5% longer on the CPU of a Ryzen AI Max+ 395, and those of 256 from 1% less
    // to 1.5% longer, at one codegen unit and at sixteen; unmeasured on Apple silicon.
    fn rounds<const REGION: bool>(
        &mut self,
        robot: &Robot,
        world: &CpuWorld,
        tr: &mut [f32],
        through: u32,
        deadline: Option<Instant>,
        parallel: bool,
    ) {
        let Self {
            o,
            region,
            st,
            sample_grad,
            scratch,
            ..
        } = self;
        let region = region.as_deref();
        let (n, k) = (robot.dof(), o.samples_per_span);
        let (t_count, samples) = (tr.len() / n, (tr.len() / n - 3) * k);
        while !self.over && self.round <= through.min(o.iterations) {
            if self.direction_due {
                let tr_ref = &*tr;
                each_chunk(parallel, robot, scratch, sample_grad, n, |s, i, g| {
                    traj_sample_grad::<REGION>(robot, world, region, tr_ref, i / k, i % k, o, g, s);
                });
                for t in 3..t_count - 3 {
                    traj_grad(tr, sample_grad, n, t, o, &mut st.grad[t * n..(t + 1) * n]);
                }
                lbfgs_direction(st, n, o);
                self.direction_due = false;
            }
            if deadline.is_some_and(|d| Instant::now() >= d) {
                self.over = true;
                break;
            }
            let tr_ref = &*tr;
            let dir = &st.dir;
            each_chunk(parallel, robot, scratch, &mut st.costs, 1, |s, i, cost| {
                let (c, i) = (i / samples, i % samples);
                cost[0] = traj_cost::<REGION>(
                    robot,
                    world,
                    region,
                    tr_ref,
                    dir,
                    LINE_SEARCH[c],
                    i / k,
                    i % k,
                    o,
                    s,
                );
            });
            let steepest = st.count == 0;
            traj_search(robot, tr, st, o);
            // A failed steepest-descent search leaves nothing to change in later rounds.
            if self.round == o.iterations || (steepest && st.started && !st.pending) {
                self.over = true;
            } else {
                self.direction_due = true;
            }
            self.round += 1;
        }
    }
}

#[cfg(feature = "plan")]
/// How long a thread of a batch with no search to help sleeps before it looks again.
const WAIT: Duration = Duration::from_micros(100);

#[cfg(feature = "plan")]
/// Runs every search to its end, or to `deadline`, on `pool`'s threads: each takes the next search
/// until none is left, as VAMP's batches run, so no thread waits on another's share and each keeps
/// one scratch. Then threads help the searches still running long, checking their edges ahead of
/// them (see `rrt::Ahead`). A search alone runs on the calling thread, outside the pool, so its
/// optimizations do too; once it has run long, it summons helpers into the pool.
pub(crate) fn run_searches(
    pool: &ThreadPool,
    searches: &mut [&mut dyn Search],
    robot: &Robot,
    lanes: &Lanes,
    worlds: &[CpuWorld],
    deadline: Option<Instant>,
) {
    if let [search] = searches {
        let scratch = &mut EdgeScratch::new(lanes);
        let Some(ahead) = search.help() else {
            edges::run(
                &mut **search,
                robot,
                lanes,
                worlds,
                deadline,
                None,
                None,
                scratch,
            );
            return;
        };
        // The search stops once it should summon helpers, and goes on beside them.
        if edges::run(
            &mut **search,
            robot,
            lanes,
            worlds,
            deadline,
            None,
            Some(&|| ahead.summon()),
            scratch,
        ) {
            pool.in_place_scope(|scope| {
                for _ in 0..HELPERS {
                    let ahead = ahead.clone();
                    scope.spawn(move |_| {
                        if let Some(mut helper) = ahead.helper(robot, None) {
                            let scratch = &mut EdgeScratch::new(lanes);
                            edges::run(
                                &mut helper,
                                robot,
                                lanes,
                                worlds,
                                deadline,
                                None,
                                None,
                                scratch,
                            );
                        }
                    });
                }
                edges::run(
                    &mut **search,
                    robot,
                    lanes,
                    worlds,
                    deadline,
                    None,
                    None,
                    scratch,
                );
                ahead.finish();
            });
        }
        return ahead.finish();
    }
    // Optimizations under way, spread over the pool's threads.
    let (next, optimizing) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let helped: Vec<_> = searches.iter().map(|s| s.help()).collect();
    let searches: Vec<Mutex<&mut &mut dyn Search>> = searches.iter_mut().map(Mutex::new).collect();
    pool.broadcast(|context| {
        let mut scratch = EdgeScratch::new(lanes);
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            let Some(search) = searches.get(i) else { break };
            let mut search = search.lock().expect("a search panicked");
            edges::run(
                &mut ***search,
                robot,
                lanes,
                worlds,
                deadline,
                Some(&optimizing),
                None,
                &mut scratch,
            );
            if let Some(ahead) = &helped[i] {
                ahead.finish();
            }
        }
        // Threads spread over the searches running long, each helping one until it is done. While
        // others are still sampling, they may yet run long: threads wait, running the pool's other
        // work first.
        let count = helped.len();
        loop {
            let mut helping = false;
            for k in 0..count {
                let Some(ahead) = &helped[(context.index() + k) % count] else {
                    continue;
                };
                if let Some(mut helper) = ahead.helper(robot, Some(&optimizing)) {
                    edges::run(
                        &mut helper,
                        robot,
                        lanes,
                        worlds,
                        deadline,
                        None,
                        None,
                        &mut scratch,
                    );
                    helping = true;
                }
            }
            if !helping {
                if !helped.iter().flatten().any(|ahead| ahead.sampling()) {
                    break;
                }
                while rayon::yield_now() == Some(Yield::Executed) {}
                std::thread::sleep(WAIT);
            }
        }
    });
}

impl CpuBackend {
    #[cfg(feature = "plan")]
    /// `iterations` IK steps at most on each stepping item of `batch` (frozen problems take no
    /// steps), every item to the end: each item's largest position and rotation errors over its
    /// targeted hands, the position error at the tool where a target gives a tool offset.
    fn ik_steps(
        &self,
        worlds: &Worlds,
        batch: IkBatch<'_>,
        q: &mut [f32],
        iterations: u32,
        o: &IkSettings,
    ) -> Result<Vec<[f32; 2]>> {
        let (n, hands) = (self.robot.dof(), self.robot.hands());
        // Items to a problem, whose targets they share.
        let seeds = (batch.item_world.len() * hands)
            .checked_div(batch.targets.len())
            .unwrap_or(1);
        let prepared: &CpuWorlds = worlds.prepared();
        let hand_joints: Vec<Vec<usize>> = (0..hands)
            .map(|h| self.robot.hand_joints(Hand(h)))
            .collect();
        let errors: Vec<[f32; 2]> = self.pool.install(|| {
            q.par_chunks_mut(n)
                .enumerate()
                .zip(batch.item_world.par_iter())
                .map_init(
                    || (Scratch::new(&self.robot), vec![None; hands]),
                    |(scratch, goals), ((item, qi), &s)| {
                        let problem = item / seeds;
                        let item_targets = &batch.targets[problem * hands..][..hands];
                        let world = &prepared[s.0];
                        // A frozen problem's seeds take no steps.
                        let frozen = batch.frozen.get(problem).copied().unwrap_or(false);
                        let steps = if frozen { 0 } else { iterations };
                        scratch.moving.fill(false);
                        for (h, (goal, target)) in goals.iter_mut().zip(item_targets).enumerate() {
                            *goal = target.map(|t| {
                                let p = t.pose;
                                (p.position, Mat3::from_quat(p.rotation))
                            });
                            if goal.is_some() {
                                for &j in &hand_joints[h] {
                                    scratch.moving[j] = true;
                                }
                            }
                        }
                        let item_held =
                            batch.held.get(item * n..(item + 1) * n).unwrap_or_default();
                        scratch.holding = item_held.contains(&true);
                        for (m, &h) in scratch.moving.iter_mut().zip(item_held) {
                            *m &= !h;
                        }
                        // A seed at rest stays there, so its remaining steps are skipped.
                        for _ in 0..steps {
                            if !ik_step(&self.robot, world, goals, qi, o, scratch) {
                                break;
                            }
                        }
                        self.robot.fk_into(qi, &mut scratch.fk);
                        let mut worst = [0.0f32; 2];
                        let both = goals.iter().zip(item_targets).enumerate();
                        for (h, (goal, target)) in both {
                            if let (Some(goal), Some(target)) = (goal, target) {
                                let ee = self.robot.ee_links[h];
                                let (_, mut pos_err, rot_err) =
                                    pose_error(&scratch.fk, ee, goal, o.rotation_weight);
                                if target.tool_position != Vec3::ZERO {
                                    let off = target.tool_position;
                                    let arm = goal.1 * off - scratch.fk.rot[ee] * off;
                                    pos_err = (goal.0 - scratch.fk.pos[ee] + arm).length();
                                }
                                worst = [worst[0].max(pos_err), worst[1].max(rot_err)];
                            }
                        }
                        worst
                    },
                )
                .collect()
        });
        Ok(errors)
    }
}

impl Backend for CpuBackend {
    fn name(&self) -> String {
        format!("cpu ({} threads)", self.pool.current_num_threads())
    }

    fn pool(&self) -> &ThreadPool {
        &self.pool
    }

    fn robot(&self) -> &Robot {
        &self.robot
    }

    fn upload(&self, worlds: &[World]) -> Result<Box<dyn Any + Send + Sync>> {
        Ok(Box::new(prepare(&self.robot, worlds)?))
    }

    fn with_robot(&self, robot: &Robot) -> Result<Box<dyn Backend>> {
        Ok(Box::new(Self {
            robot: robot.clone(),
            #[cfg(feature = "plan")]
            lanes: Arc::new(Lanes::new(robot)),
            pool: self.pool.clone(),
            spare: Mutex::new(None),
        }))
    }

    fn checked<'w>(&self, worlds: &'w Worlds) -> &'w CpuWorlds {
        worlds.prepared()
    }

    fn build_all(&self) -> Result<()> {
        Ok(())
    }

    fn evaluate(
        &self,
        worlds: &Worlds,
        item_world: &[WorldId],
        q: &[f32],
        w: &CollisionWeights,
    ) -> Result<Evaluation> {
        let n = self.robot.dof();
        let prepared: &CpuWorlds = worlds.prepared();
        let items = item_world.len();
        let mut out = Evaluation {
            world_clearance: vec![0.0; items],
            self_clearance: vec![0.0; items],
            cost: vec![0.0; items],
            gradient: vec![0.0; items * n],
        };
        let one = |scratch: &mut Scratch, qi: &[f32], s: WorldId, g: &mut [f32]| {
            self.robot.fk_into(qi, &mut scratch.fk);
            let world = &prepared[s.0];
            let c = collision::<true, true>(
                &self.robot,
                world,
                &scratch.fk,
                w,
                g,
                &mut scratch.collision,
            );
            (c.world_clearance, c.self_clearance, c.cost)
        };
        if items <= SMALL_EVALUATION {
            // Handing a batch this small to the pool's threads costs more than checking it here.
            let kept = self
                .spare
                .try_lock()
                .ok()
                .and_then(|mut spare| spare.take());
            let mut scratch = kept.unwrap_or_else(|| Scratch::new(&self.robot));
            for i in 0..items {
                let (qi, g) = (&q[i * n..][..n], &mut out.gradient[i * n..][..n]);
                (out.world_clearance[i], out.self_clearance[i], out.cost[i]) =
                    one(&mut scratch, qi, item_world[i], g);
            }
            if let Ok(mut spare) = self.spare.try_lock() {
                *spare = Some(scratch);
            }
            return Ok(out);
        }
        let rows = out
            .world_clearance
            .par_iter_mut()
            .zip(out.self_clearance.par_iter_mut())
            .zip(out.cost.par_iter_mut());
        self.pool.install(|| {
            rows.zip(out.gradient.par_chunks_mut(n))
                .zip(q.par_chunks(n).zip(item_world.par_iter()))
                .for_each_init(
                    || Scratch::new(&self.robot),
                    |scratch, ((((wc, sc), cost), g), (qi, &s))| {
                        (*wc, *sc, *cost) = one(scratch, qi, s, g);
                    },
                )
        });
        Ok(out)
    }

    #[cfg(feature = "plan")]
    fn clearance(
        &self,
        worlds: &Worlds,
        item_world: &[WorldId],
        q: &[f32],
    ) -> Result<Vec<[f32; 2]>> {
        Ok(self.clearances(worlds.prepared(), item_world, q))
    }

    #[cfg(feature = "plan")]
    fn search(&self, worlds: &Worlds, searches: &mut [&mut dyn Search], deadline: Option<Instant>) {
        let prepared: &CpuWorlds = worlds.prepared();
        run_searches(
            &self.pool,
            searches,
            &self.robot,
            &self.lanes,
            prepared,
            deadline,
        );
    }

    #[cfg(feature = "plan")]
    fn ik(
        &self,
        worlds: &Worlds,
        batch: IkBatch<'_>,
        q: &mut [f32],
        o: &IkSettings,
    ) -> Result<Vec<[f32; 4]>> {
        let rows = |errors: Vec<[f32; 2]>, clear: &[[f32; 2]]| -> Vec<[f32; 4]> {
            let items = errors.iter().zip(clear);
            items.map(|(e, c)| [e[0], e[1], c[0], c[1]]).collect()
        };
        let all_frozen = !batch.frozen.is_empty() && batch.frozen.iter().all(|&f| f);
        if !o.screens() || all_frozen {
            let errors = self.ik_steps(worlds, batch, q, o.iterations, o)?;
            return Ok(rows(errors, &self.clearance(worlds, batch.item_world, q)?));
        }
        let n = self.robot.dof();
        // The choice counts collisions where the steps push away from them. Elsewhere whether a
        // seed collides after the screening says little about where it ends, so the seeds stand
        // by their errors alone, and the clearances are found once, at the end.
        let errors = self.ik_steps(worlds, batch, q, o.screening, o)?;
        let mut solved = if o.pushes() {
            rows(errors, &self.clearance(worlds, batch.item_world, q)?)
        } else {
            rows(errors, &vec![[0.0; 2]; batch.item_world.len()])
        };
        let problems = batch.item_world.len() / o.seeds;
        let has_frozen = batch.frozen.contains(&true);
        let active: Vec<usize> = if has_frozen {
            (0..problems).filter(|&p| !batch.frozen[p]).collect()
        } else {
            Vec::new()
        };
        let count = if has_frozen { active.len() } else { problems };
        // Each stepping problem's `kept` seeds that stand first take the remaining steps as a
        // batch of their own; one that ties another goes after it.
        let choose = |(idx, chosen): (usize, &mut [usize])| {
            let p = if has_frozen { active[idx] } else { idx };
            let mut best: Vec<((u8, f32), usize)> = Vec::with_capacity(o.kept);
            let first = p * o.seeds;
            let seeds = solved[first..first + o.seeds].iter().enumerate();
            for (s, seed) in seeds {
                let standing = o.standing(seed);
                let at = best.partition_point(|&((class, error), _)| {
                    class
                        .cmp(&standing.0)
                        .then(error.total_cmp(&standing.1))
                        .is_le()
                });
                if at < o.kept {
                    best.truncate(o.kept - 1);
                    best.insert(at, (standing, first + s));
                }
            }
            for (slot, &(_, item)) in chosen.iter_mut().zip(&best) {
                *slot = item;
            }
        };
        let mut chosen = vec![0; count * o.kept];
        if count * o.seeds < SMALL_BATCH {
            for problem in chosen.chunks_mut(o.kept).enumerate() {
                choose(problem);
            }
        } else {
            self.pool
                .install(|| chosen.par_chunks_mut(o.kept).enumerate().for_each(choose));
        }
        let mut refined: Vec<f32> = Vec::with_capacity(chosen.len() * n);
        let mut refined_held = Vec::with_capacity(if batch.held.is_empty() {
            0
        } else {
            refined.capacity()
        });
        for &item in &chosen {
            refined.extend_from_slice(&q[item * n..(item + 1) * n]);
            if !batch.held.is_empty() {
                refined_held.extend_from_slice(&batch.held[item * n..(item + 1) * n]);
            }
        }
        let refined_world: Vec<WorldId> =
            chosen.iter().map(|&item| batch.item_world[item]).collect();
        let refined_targets: Cow<'_, [Option<IkTarget>]> = if has_frozen {
            let hands = self.robot.hands();
            Cow::Owned(
                active
                    .iter()
                    .flat_map(|&p| &batch.targets[p * hands..(p + 1) * hands])
                    .copied()
                    .collect(),
            )
        } else {
            Cow::Borrowed(batch.targets)
        };
        let refine = IkBatch {
            item_world: &refined_world,
            targets: &refined_targets,
            held: &refined_held,
            frozen: &[],
        };
        let errors = self.ik_steps(worlds, refine, &mut refined, o.iterations - o.screening, o)?;
        let again = if o.pushes() {
            rows(errors, &self.clearance(worlds, &refined_world, &refined)?)
        } else {
            rows(errors, &vec![[0.0; 2]; chosen.len()])
        };
        for ((&item, row), seed) in chosen.iter().zip(again).zip(refined.chunks(n)) {
            q[item * n..(item + 1) * n].copy_from_slice(seed);
            solved[item] = row;
        }
        if !o.pushes() {
            let clear = self.clearance(worlds, batch.item_world, q)?;
            for (row, c) in solved.iter_mut().zip(clear) {
                row[2..].copy_from_slice(&c);
            }
        }
        Ok(solved)
    }

    #[cfg(feature = "plan")]
    fn trajopt(
        &self,
        worlds: &Worlds,
        item_world: &[WorldId],
        item_region: &[Option<Arc<Region>>],
        paths: &mut JointPaths,
        o: &PlanSettings,
        deadline: Option<Instant>,
    ) -> Result<()> {
        let prepared: &CpuWorlds = worlds.prepared();
        if o.iterations == 0 {
            return Ok(());
        }
        // Fewer paths than threads (batch-1 planning): spread each path's samples over threads too.
        let per_sample = item_world.len() < self.pool.current_num_threads();
        let points = paths.points * paths.dof;
        self.pool.install(|| {
            paths
                .positions
                .par_chunks_mut(points)
                .zip(item_world.par_iter())
                .zip(item_region.par_iter())
                .for_each(|((tr, &s), region)| {
                    optimize_path(
                        &self.robot,
                        &prepared[s.0],
                        region.clone(),
                        tr,
                        o,
                        deadline,
                        per_sample,
                    )
                })
        });
        Ok(())
    }

    fn grid_values(&self, grid: &Layout, occupancy: Occupancy) -> Result<Vec<u16>> {
        self.pool.install(|| {
            let seen;
            let occupied = match occupancy {
                Occupancy::Given(occupied) => occupied,
                Occupancy::Seen {
                    image,
                    robot,
                    behind,
                } => {
                    seen = sdf::depth_occupancy(grid, image, robot, behind);
                    &seen
                }
            };
            let squared = sdf::squared_edt(occupied, grid.dims.to_array().map(|d| d as usize));
            sdf::finish(grid, occupied, &squared)
        })
    }

    fn integrate(
        &self,
        grid: &Layout,
        log_odds: &mut [i8],
        image: &DepthImage,
        robot: Option<&RobotMask>,
        weighing: Weighing,
    ) -> Result<()> {
        self.pool
            .install(|| sdf::integrate(grid, log_odds, image, robot, weighing));
        Ok(())
    }
}

#[cfg(feature = "plan")]
/// Rounds of inverse iteration [`Reach::ease`] takes from the solve's answer, which already leans
/// on the hand's weakest direction, toward that direction. Each leaves of the next weakest
/// direction's part the ratio of the two's damped squared singular values, so where the weakest
/// is a quarter of the next or less, as wherever it needs more damping, the answer's lean and
/// two rounds leave a sixty-fourth of it (`weakest_direction_is_found` holds them to it).
const WEAKEST_ROUNDS: usize = 2;

#[cfg(feature = "plan")]
/// The peaks of what a joint direction is asked as it closes in on a singular pose, damped by
/// `d`. With its singular value `s = x d`, its speed is the twist asked of it times
/// `g = s / (s^2 + d^2)`, which peaks at `1 / (2 d)` (the velocity limit's term), and `s` falls
/// at that speed times how fast the direction's own motion changes it. Its acceleration is then
/// `g g'`, which is `x (1 - x^2) / (1 + x^2)^3` over `d^3` and peaks at `ACCELERATION_CLOSING`;
/// its jerk is that one's derivative times `g`, peaking at `JERK_CLOSING` over `d^5`. Where the
/// rest of the motion changes `s`, its acceleration is `g'`, at most 1 over `d^2`, and its jerk
/// `g''`, peaking at `JERK_CROSSING` over `d^3`. `the_peaks_ease_damps_by` recomputes them.
const ACCELERATION_CLOSING: f32 = 0.2174;
#[cfg(feature = "plan")]
const JERK_CLOSING: f32 = 0.2097;
#[cfg(feature = "plan")]
const JERK_CROSSING: f32 = 1.4565;

#[cfg(feature = "plan")]
fn dot6(a: &[f32; 6], b: &[f32; 6]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

#[cfg(feature = "plan")]
/// The unit direction of the hand's motion a solve leans on most, its weakest where that is
/// weaker than the rest: [`WEAKEST_ROUNDS`] of inverse iteration on the solve's `factor` from its
/// answer `y`. `None` for an answer of no length, or none that is a number.
fn weakest(factor: &[f32; 36], y: &[f32; 6]) -> Option<[f32; 6]> {
    let mut u = *y;
    for round in 0..=WEAKEST_ROUNDS {
        let norm = dot6(&u, &u).sqrt();
        if !(norm > 0.0 && norm.is_finite()) {
            return None;
        }
        u = u.map(|x| x / norm);
        if round < WEAKEST_ROUNDS {
            u = chol6_solve(factor, u);
        }
    }
    Some(u)
}

#[cfg(feature = "plan")]
/// The solve among the joints left free, `held` not a number for them, for what the joints held
/// at their velocities leave of `twist`: `(J_F J_F^T + damping^2 I + extra) y = twist - J_H held`,
/// with `extra` that much more along a unit direction ([`Reach::ease`]). Returns the system's
/// factor, what is left of the twist, and `y`: the free joints' velocities are their columns'
/// products with it. Summed as `hand_system` sums, so a joint held at rest leaves the system of
/// the robot without it.
fn among_free(
    jac: &[f32],
    held: &[f32],
    twist: [f32; 6],
    damping: f32,
    extra: Option<&([f32; 6], f32)>,
) -> ([f32; 36], [f32; 6], [f32; 6]) {
    let n = held.len();
    let (mut a, mut rest) = ([0.0f32; 36], twist);
    for r in 0..6 {
        let row = &jac[r * n..(r + 1) * n];
        for c in 0..=r {
            let other = &jac[c * n..(c + 1) * n];
            let mut s = 0.0;
            for j in 0..n {
                if held[j].is_nan() {
                    s += row[j] * other[j];
                }
            }
            if r == c {
                s += damping * damping;
            }
            if let Some((u, more)) = extra {
                s += more * u[r] * u[c];
            }
            a[r * 6 + c] = s;
            a[c * 6 + r] = s;
        }
        for j in 0..n {
            if !held[j].is_nan() {
                rest[r] -= row[j] * held[j];
            }
        }
    }
    chol6(&mut a);
    let y = chol6_solve(&a, rest);
    (a, rest, y)
}

#[cfg(feature = "plan")]
impl Reach {
    /// The weakest direction of the hand's motion as the joints left free give it, and how much
    /// more it must be damped (added to the square of `damping` along it), where those joints
    /// could not follow what a solve among them asks along it; `None` where `damping` covers it.
    /// Near a singular pose that direction's joints are asked the twist along it over its
    /// singular value, a speed that rises and falls faster than they may accelerate, and
    /// tracking it within their limits loses the hand's direction. The damping the direction
    /// needs is the least with which, at any singular value on the way to zero, the speed asked
    /// of its joints is within their velocity limits and changes within their acceleration and
    /// jerk limits, as its own motion and the rest of the robot's change the singular value (the
    /// Jacobian's derivative along each). Given the solve among the free joints (`self.dq` not a
    /// number for them, and what each other joint is held at): its `factor`, the twist `rest` it
    /// solved for, its answer `y` and, in `plain`, the free joints' velocities.
    #[expect(
        clippy::too_many_arguments,
        reason = "the solve's inputs and what it gave"
    )]
    fn ease(
        &self,
        robot: &Robot,
        hand: usize,
        factor: &[f32; 36],
        rest: &[f32; 6],
        damping: f32,
        y: &[f32; 6],
        plain: &[f32],
    ) -> Option<([f32; 6], f32)> {
        let (n, ee) = (robot.dof(), robot.ee_links[hand]);
        let u = weakest(factor, y)?;
        let asked = dot6(&u, rest).abs();
        // Its joint direction among the free joints, `J_F^T u`, whose length is its singular
        // value: each joint's part in the unit direction, by which its limits bound the motion
        // along it.
        let (jac, held) = (&self.jac, &self.dq);
        let along = |j: usize| {
            if held[j].is_nan() {
                (0..6).map(|r| jac[r * n + j] * u[r]).sum::<f32>()
            } else {
                0.0
            }
        };
        let sigma = (0..n).map(|j| along(j) * along(j)).sum::<f32>().sqrt();
        // A direction no free joint moves the hand along asks nothing of them: one whose squared
        // singular value a factor would floor.
        if sigma * sigma <= PIVOT_FLOOR || asked == 0.0 {
            return None;
        }
        let (mut velocity, mut acceleration, mut jerk) = (0.0f32, 0.0f32, 0.0f32);
        let mut own = 0.0;
        for j in (0..n).filter(|&j| held[j].is_nan()) {
            let part = along(j) / sigma;
            own += part * plain[j];
            velocity = velocity.max(part.abs() / robot.max_velocity[j]);
            acceleration = acceleration.max(part.abs() / robot.max_acceleration[j]);
            jerk = jerk.max(part.abs() / robot.max_jerk[j]);
        }
        // How fast its singular value changes: per unit of motion along it (`closing`), and under
        // the rest of the robot's motion (`crossing`). Each is `u . (dJ/dt) v`, the Jacobian's
        // change summed over pairs of joints: the one nearer the base turns the other's column.
        let fk = &self.fk;
        let (mut turned, mut turned_rest) = (Vec3::ZERO, Vec3::ZERO);
        let (mut closing, mut crossing) = ([Vec3::ZERO; 2], [Vec3::ZERO; 2]);
        for (i, dof) in robot.chain(ee) {
            let m = fk.rate(
                i,
                &robot.links[i]
                    .joint
                    .actuation()
                    .expect("chain links have moving joints")
                    .1,
            );
            let slide = m * fk.dpoint(i, fk.pos[ee]);
            let turn = if fk.slides[i] {
                Vec3::ZERO
            } else {
                m * fk.axis[i]
            };
            let part = along(dof) / sigma;
            // A held joint moves as it is held, and has no part in the direction.
            let moves = if held[dof].is_nan() {
                plain[dof]
            } else {
                held[dof]
            };
            let rest = moves - own * part;
            closing[0] += part * (2.0 * turned + part * turn).cross(slide);
            closing[1] += part * turned.cross(turn);
            crossing[0] +=
                part * (turned_rest + rest * turn).cross(slide) + rest * turned.cross(slide);
            crossing[1] += part * turned_rest.cross(turn);
            turned += part * turn;
            turned_rest += rest * turn;
        }
        let (linear, angular) = (Vec3::new(u[0], u[1], u[2]), Vec3::new(u[3], u[4], u[5]));
        let closing = (linear.dot(closing[0]) + angular.dot(closing[1])).abs();
        let crossing = (linear.dot(crossing[0]) + angular.dot(crossing[1])).abs();
        // Each limit's term, as a power of the damping it needs: covered where none exceeds
        // that power of `damping`.
        let by_velocity = 0.5 * asked * velocity;
        let closing_acceleration = ACCELERATION_CLOSING * asked * asked * closing * acceleration;
        let closing_jerk = JERK_CLOSING * asked * asked * asked * closing * closing * jerk;
        let crossing_acceleration = asked * crossing * acceleration;
        let crossing_jerk = JERK_CROSSING * asked * crossing * crossing * jerk;
        let (d2, d3) = (damping * damping, damping * damping * damping);
        let covered = by_velocity <= damping
            && closing_acceleration <= d3
            && closing_jerk <= d3 * d2
            && crossing_acceleration <= d2
            && crossing_jerk <= d3;
        if covered {
            return None;
        }
        let needs = by_velocity
            .max(closing_acceleration.cbrt())
            .max(closing_jerk.powf(0.2))
            .max(crossing_acceleration.sqrt())
            .max(crossing_jerk.cbrt());
        let more = needs * needs - d2;
        let eases = more > 0.0 && more.is_finite();
        if !eases {
            return None;
        }
        Some((u, more))
    }

    /// What [`Reach::velocity`] last held each joint at: not a number for a joint left free.
    pub(crate) fn held(&self) -> &[f32] {
        &self.dq
    }

    /// Whether a step of the reaches since this was last asked was clamped to the joints' ranges,
    /// changing a joint's value.
    pub(crate) fn clamped(&mut self) -> bool {
        std::mem::take(&mut self.clamped)
    }

    /// The least squares of [`Reach::velocity`] and [`Reach::within`] within the joints' bounds,
    /// by an active set: the joints `self.dq` holds a value for are held at it (the others'
    /// entries are not numbers), and the free ones solved for what those leave of `twist`, with
    /// `ease` their weakest direction damped further where it must be ([`Reach::ease`], on that
    /// solve: a notion of velocities, not of a tool path's steps). Each round then holds the free
    /// joints the solve asks past their bounds, or, where it asks none, frees the held joint it
    /// would ask furthest back inside its bounds, until neither is left: in `out` the free
    /// joints' least-squares velocities beside the held, and for each held joint what was asked
    /// of it when it was held. Twice as many rounds as joints bound it.
    #[expect(
        clippy::too_many_arguments,
        reason = "a solve's inputs, how it damps, its joints' bounds and where it writes"
    )]
    fn hold(
        &mut self,
        robot: &Robot,
        hand: usize,
        twist: [f32; 6],
        damping: f32,
        ease: bool,
        bound: &mut impl FnMut(usize, f32) -> Option<f32>,
        out: &mut [f32],
    ) {
        let n = out.len();
        let asked = |jac: &[f32], j: usize, y: &[f32; 6]| {
            (0..6).map(|r| jac[r * n + j] * y[r]).sum::<f32>()
        };
        for _ in 0..2 * n {
            let (factor, rest, mut y) = among_free(&self.jac, &self.dq, twist, damping, None);
            for j in (0..n).filter(|&j| self.dq[j].is_nan()) {
                out[j] = asked(&self.jac, j, &y);
            }
            if ease && let Some(extra) = self.ease(robot, hand, &factor, &rest, damping, &y, out) {
                y = among_free(&self.jac, &self.dq, twist, damping, Some(&extra)).2;
            }
            let mut more = false;
            for j in 0..n {
                if self.dq[j].is_nan() {
                    out[j] = asked(&self.jac, j, &y);
                    if let Some(at) = bound(j, out[j]) {
                        self.dq[j] = at;
                        more = true;
                    }
                }
            }
            if more {
                continue;
            }
            // Free, a joint held at a bound is asked what the free ones' solve asks of its
            // column: back inside its bounds, holding it there is not the least squares.
            let mut back: Option<(usize, f32)> = None;
            for j in 0..n {
                if self.dq[j].is_nan() {
                    continue;
                }
                let free = asked(&self.jac, j, &y);
                let by = (free - self.dq[j]).abs();
                if bound(j, free) != Some(self.dq[j]) && back.is_none_or(|(_, most)| by > most) {
                    back = Some((j, by));
                }
            }
            match back {
                Some((j, _)) => self.dq[j] = f32::NAN,
                None => break,
            }
        }
        // Out of rounds: what is still asked past a bound is held there, the rest as solved.
        for j in 0..n {
            if self.dq[j].is_nan()
                && let Some(at) = bound(j, out[j])
            {
                self.dq[j] = at;
            }
        }
    }

    /// [`Reach::reach`]'s step `self.dq` for hand `hand`, toward the pose error `e`, solved again
    /// within the joints' ranges at `q`, for a step `scale` would take past one: [`Reach::hold`]'s
    /// active set, without the servo's further damping, each joint's step bounded by its range
    /// less where it is, over `scale`, so that the step scaled lands a joint at its limit and the
    /// others solve for what it leaves. The step's scale, returned: `scale`, or less where the
    /// free joints now ask more than `o.max_step` allows, which leaves the held joints short of
    /// their limits.
    fn within(
        &mut self,
        robot: &Robot,
        hand: usize,
        q: &[f32],
        e: [f32; 6],
        o: &IkSettings,
        scale: f32,
    ) -> f32 {
        let mut bound = |j: usize, asked: f32| {
            let [lo, hi] = robot.bounds(j);
            let next = q[j] + asked * scale;
            if next > hi {
                Some((hi - q[j]) / scale)
            } else if next < lo {
                Some((lo - q[j]) / scale)
            } else {
                None
            }
        };
        // The step solved in `step` while `self.dq` holds what each joint is held at.
        let mut step = std::mem::take(&mut self.bounded);
        step.clear();
        step.extend_from_slice(&self.dq);
        for j in 0..step.len() {
            self.dq[j] = bound(j, step[j]).unwrap_or(f32::NAN);
        }
        self.hold(
            robot, hand, e, o.damping, /* ease */ false, &mut bound, &mut step,
        );
        for (d, &solved) in self.dq.iter_mut().zip(&step) {
            if d.is_nan() {
                *d = solved;
            }
        }
        self.bounded = step;
        let largest = self.dq.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        if largest * scale > o.max_step {
            o.max_step / largest
        } else {
            scale
        }
    }
}

#[cfg(test)]
mod tests {
    use glam::{Quat, Vec3};

    use super::*;
    use crate::rng::Rng;
    use crate::robot::{CollisionModel, RobotOptions};
    use crate::world::{Obstacle, World};

    /// One hand's factor and solve (`chol6`, `chol6_solve`), kept apart for their fixed size, are
    /// the rows' (`chol_rows`, `chol_solve_rows`) for six rows, to the bit: on damped normal
    /// matrices from well conditioned to singular, whose pivots meet the floor.
    #[test]
    #[cfg(feature = "plan")]
    fn one_hands_factor_and_solve_are_the_rows_for_six() {
        let mut rng = Rng::new(3);
        let mut floored = 0;
        for k in 0..2000 {
            // A 6 x 7 Jacobian of rank 6, or of less where rows repeat, and a damping.
            let mut jac = [[0.0f32; 7]; 6];
            for row in &mut jac {
                for v in row.iter_mut() {
                    *v = rng.range(-1.0, 1.0);
                }
            }
            for r in 0..k % 4 {
                jac[5 - r] = jac[r];
            }
            let damping = [0.0, 1e-4, 0.05][k % 3];
            let mut a = [0.0f32; 36];
            for r in 0..6 {
                for c in 0..6 {
                    let dot: f32 = (0..7).map(|j| jac[r][j] * jac[c][j]).sum();
                    a[r * 6 + c] = dot + if r == c { damping * damping } else { 0.0 };
                }
            }
            let mut rows = a;
            chol6(&mut a);
            chol_rows(&mut rows, 6, 0, 6);
            assert_eq!(a.map(f32::to_bits), rows.map(f32::to_bits), "factor {k}");
            floored += usize::from((0..6).any(|i| a[i * 6 + i] == PIVOT_FLOOR.sqrt()));
            let b: [f32; 6] = std::array::from_fn(|_| rng.range(-1.0, 1.0));
            let mut solved = b;
            chol_solve_rows(&rows, 6, &mut solved);
            let x = chol6_solve(&a, b);
            assert_eq!(x.map(f32::to_bits), solved.map(f32::to_bits), "solve {k}");
        }
        assert!(
            floored > 100,
            "{floored} singular systems met the pivots' floor"
        );
    }

    /// A unit rotation's frame is its matrix as it stands, to the bit, so that no obstacle of a
    /// world given unit rotations moves in its last places; one off unit is made unit.
    #[test]
    fn a_unit_rotations_frame_is_its_matrix_as_it_stands() {
        let mut rng = Rng::new(2);
        for _ in 0..1000 {
            let axis = Vec3::new(
                rng.range(-1.0, 1.0),
                rng.range(-1.0, 1.0),
                rng.range(0.1, 1.0),
            );
            let unit = Quat::from_axis_angle(axis.normalize(), rng.range(-3.0, 3.0))
                * Quat::from_rotation_z(rng.range(-3.0, 3.0));
            assert_eq!(world::frame(unit), Mat3::from_quat(unit), "{unit}");
            let rigid = world::frame(unit * 1.0009);
            for column in [rigid.x_axis, rigid.y_axis, rigid.z_axis] {
                assert!(
                    (column.length() - 1.0).abs() < 1e-6,
                    "{unit} scaled gives {rigid}"
                );
            }
        }
    }

    /// Where the clearances are not read, a sphere past the margin from another link's bounding
    /// sphere skips its pairs with that link's spheres: the cost and its gradient are the same to
    /// the bit, in and out of self-collision.
    #[test]
    fn sphere_pairs_out_of_reach_add_nothing_to_the_cost_or_its_gradient() {
        let model = CollisionModel::load("assets/franka/panda_collision.json").expect("the model");
        // The model as it is, and with a sphere to a link: a bounding sphere then fits its
        // sphere, so a skip a millimetre early would drop a pair that adds.
        let mut tight = model.clone();
        for spheres in tight.spheres.values_mut() {
            spheres.truncate(1);
        }
        for (model, skips) in [(model, true), (tight, false)] {
            let options = RobotOptions {
                ee_links: vec!["panda_hand".into()],
                collision_model: Some(model),
                ..Default::default()
            };
            let robot =
                Robot::load("assets/franka/franka_panda.urdf", &options).expect("the Panda");
            let world = &prepare(&robot, &[World::default()]).expect("an empty world")[0];
            let w = CollisionWeights {
                self_collision: 1.0,
                self_margin: 0.02,
                ..CollisionWeights::NONE
            };
            let n = robot.dof();
            let mut scratch = Scratch::new(&robot);
            let mut rng = Rng::new(5);
            let (mut colliding, mut skipped) = (0, 0);
            for _ in 0..400 {
                let q: Vec<f32> = (0..n)
                    .map(|j| rng.range(robot.lower()[j], robot.upper()[j]))
                    .collect();
                robot.fk_into(&q, &mut scratch.fk);
                let (mut every, mut near) = (vec![0.0; n], vec![0.0; n]);
                let (fk, buffers) = (&scratch.fk, &mut scratch.collision);
                let all = collision::<true, true>(&robot, world, fk, &w, &mut every, buffers);
                let few = collision::<true, false>(&robot, world, fk, &w, &mut near, buffers);
                assert_eq!(all.cost.to_bits(), few.cost.to_bits(), "at {q:?}");
                let bits = |g: &[f32]| g.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&every), bits(&near), "at {q:?}");
                colliding += usize::from(all.cost > 0.0);
                // The nearest pair of all was skipped where the nearest visited is farther.
                skipped += usize::from(few.self_clearance > all.self_clearance);
            }
            assert!(colliding > 20, "{colliding} of 400 in self-collision");
            assert!(
                !skips || skipped > 20,
                "{skipped} of 400 skip their nearest pair"
            );
        }
    }

    /// The runs `collision` skips, and the ranges `self_collision_clustered` walks in their place:
    /// a link pair's sphere pairs are every sphere of its first link with every sphere of its
    /// second, one sphere of the first at a time, for a robot as loaded and for one holding an
    /// object.
    #[test]
    fn a_link_pairs_sphere_pairs_come_one_sphere_of_its_first_link_at_a_time() {
        let options = RobotOptions {
            ee_links: vec!["panda_hand".into()],
            collision_model: Some(
                CollisionModel::load("assets/franka/panda_collision.json").expect("the model"),
            ),
            ..Default::default()
        };
        let robot = Robot::load("assets/franka/franka_panda.urdf", &options).expect("the Panda");
        let held = crate::AttachedObject {
            name: "bar".into(),
            link: "panda_hand".into(),
            shapes: vec![Obstacle::cuboid(Vec3::Z * 0.2, Vec3::new(0.02, 0.02, 0.1))],
            touch_links: vec![],
            spheres: crate::SphereOptions::default(),
            inertial: None,
        };
        let holding = robot.attach(&held).expect("the bar attaches");
        for robot in [&robot, &holding] {
            assert!(!robot.self_link_pairs.is_empty());
            for lp in &robot.self_link_pairs {
                let [first_a, count_a] = robot.sphere_ranges[lp.a as usize];
                let [first_b, count_b] = robot.sphere_ranges[lp.b as usize];
                assert_eq!(lp.count, count_a * count_b);
                for k in 0..lp.count {
                    let pair = robot.self_pairs[(lp.first + k) as usize];
                    assert_eq!(pair, [first_a + k / count_b, first_b + k % count_b]);
                }
            }
        }
    }

    /// A device of one thread checks every batch of clearances on the calling thread, one past the
    /// cutoff's work too, which a device of two hands to its pool: a pool of one would check it
    /// one configuration after another, as the calling thread does, after the handoff. The bits
    /// are the same either way.
    #[cfg(feature = "plan")]
    #[test]
    fn a_pool_of_one_thread_keeps_every_batch_of_clearances() {
        let options = RobotOptions {
            ee_links: vec!["panda_hand".into()],
            collision_model: Some(
                CollisionModel::load("assets/franka/panda_collision.json").expect("the model"),
            ),
            ..Default::default()
        };
        let robot = Robot::load("assets/franka/franka_panda.urdf", &options).expect("the Panda");
        let one = CpuBackend::new(&robot, 1).expect("a thread");
        let two = CpuBackend::new(&robot, 2).expect("two threads");
        // Past the work of 256 of the Panda's configurations, and past 1,024 configurations.
        let (past, many) = (1024, 4096);
        assert!(
            !two.keeps(past) && !two.keeps(many),
            "two threads hand these over"
        );
        assert!(one.keeps(past) && one.keeps(many), "one thread keeps them");
        let worlds = prepare(&robot, &[World::default()]).expect("an empty world");
        let (n, mut rng) = (robot.dof(), Rng::new(5));
        let q: Vec<f32> = (0..past * n)
            .map(|k| rng.range(robot.lower()[k % n], robot.upper()[k % n]))
            .collect();
        let item_world = vec![WorldId(0); past];
        let bits = |c: Vec<[f32; 2]>| {
            c.into_iter()
                .flatten()
                .map(f32::to_bits)
                .collect::<Vec<_>>()
        };
        assert_eq!(
            bits(one.clearances(&worlds, &item_world, &q)),
            bits(two.clearances(&worlds, &item_world, &q)),
            "the calling thread and the pool check the same code"
        );
    }

    #[cfg(feature = "plan")]
    #[test]
    fn lbfgs_direction_applies_the_bfgs_inverse_hessian() {
        // Three remembered steps in a ring of four, newest in slot 0 after wrapping around; the
        // two-loop recursion must equal -H g with H built by explicit BFGS updates.
        let (n, points) = (2, 10);
        let o = PlanSettings {
            history: 4,
            ..Default::default()
        };
        let mut st = Lbfgs::new(points, n, 1, &o);
        let free: Vec<usize> = (3 * n..(points - 3) * n).collect();
        let mut rng = Rng::new(1);
        let tn = points * n;
        let mut pairs = vec![];
        for (age, slot) in [(0, 2), (1, 3), (2, 0)] {
            let s: Vec<f32> = (0..tn)
                .map(|i| {
                    if free.contains(&i) {
                        rng.range(-1.0, 1.0)
                    } else {
                        0.0
                    }
                })
                .collect();
            // y = A s for a fixed positive diagonal A, so s.y > 0.
            let y: Vec<f32> = s
                .iter()
                .enumerate()
                .map(|(i, v)| v * (1.0 + i as f32 * 0.1))
                .collect();
            st.steps[slot * tn..(slot + 1) * tn].copy_from_slice(&s);
            st.changes[slot * tn..(slot + 1) * tn].copy_from_slice(&y);
            pairs.push((age, s, y));
        }
        (st.count, st.newest) = (3, 0);
        for &i in &free {
            st.grad[i] = rng.range(-1.0, 1.0);
        }
        lbfgs_direction(&mut st, n, &o);
        // H = gamma I, then each pair oldest first: H <- (I - r s y') H (I - r y s') + r s s'.
        let k = free.len();
        let (_, s_new, y_new) = &pairs[2];
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        let pick = |v: &[f32]| free.iter().map(|&i| f64::from(v[i])).collect::<Vec<f64>>();
        let gamma = dot(&pick(s_new), &pick(y_new)) / dot(&pick(y_new), &pick(y_new));
        let mut h: Vec<f64> = (0..k * k)
            .map(|i| if i % (k + 1) == 0 { gamma } else { 0.0 })
            .collect();
        for (_, s, y) in &pairs {
            let (s, y) = (pick(s), pick(y));
            let r = 1.0 / dot(&s, &y);
            let left: Vec<f64> = (0..k * k)
                .map(|i| f64::from(i / k == i % k) - r * s[i / k] * y[i % k])
                .collect();
            let mul = |a: &[f64], b: &[f64]| -> Vec<f64> {
                (0..k * k)
                    .map(|i| (0..k).map(|m| a[i / k * k + m] * b[m * k + i % k]).sum())
                    .collect()
            };
            let right: Vec<f64> = (0..k * k).map(|i| left[i % k * k + i / k]).collect();
            h = mul(&mul(&left, &h), &right);
            for i in 0..k * k {
                h[i] += r * s[i / k] * s[i % k];
            }
        }
        let g = pick(&st.grad);
        for (row, &i) in free.iter().enumerate() {
            let expected = -(0..k).map(|c| h[row * k + c] * g[c]).sum::<f64>();
            assert!(
                (f64::from(st.dir[i]) - expected).abs() < 1e-4 * expected.abs().max(1.0),
                "{} vs {expected}",
                st.dir[i]
            );
        }
    }

    #[cfg(feature = "plan")]
    #[test]
    fn a_failed_line_search_resets_the_history() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/franka");
        let spheres = CollisionModel::load(format!("{dir}/panda_collision.json")).unwrap();
        let options = RobotOptions {
            collision_model: Some(spheres),
            ..Default::default()
        };
        let robot = Robot::load(format!("{dir}/franka_panda.urdf"), &options).unwrap();
        let (n, points) = (robot.dof(), 10);
        let o = PlanSettings {
            control_points: points,
            ..Default::default()
        };
        let mut st = Lbfgs::new(points, n, 1, &o);
        let mut x = vec![0.0; points * n];
        (st.started, st.cost, st.count) = (true, 1.0, 3);
        st.costs.fill(2.0);
        traj_search(&robot, &mut x, &mut st, &o);
        assert_eq!(
            (st.count, st.pending),
            (0, false),
            "a step that raises the cost must not be taken"
        );
        assert!(x.iter().all(|&v| v == 0.0));
        st.costs.fill(0.0);
        st.count = 3;
        traj_search(&robot, &mut x, &mut st, &o);
        assert!(
            st.pending && st.count == 3 && st.cost < 1.0,
            "a cheaper step must be taken"
        );
    }

    /// Repairs run the optimizer a round at a time and check each round's path, so its rounds
    /// split over calls must take the steps of one uninterrupted run.
    #[cfg(feature = "plan")]
    #[test]
    fn split_optimization_rounds_take_the_same_steps() {
        let robot = crate::fixtures::panda();
        let world = World::new(vec![Obstacle::cuboid(
            Vec3::new(0.45, 0.0, 0.45),
            Vec3::new(0.05, 0.05, 0.3),
        )]);
        let prepared = prepare(&robot, &[world]).expect("the box is well formed");
        let n = robot.dof();
        // A repair's ten rounds.
        let o = PlanSettings {
            iterations: 10,
            ..Default::default()
        };
        let (start, goal) = (
            [-1.2, 0.3, 0.0, -1.8, 0.0, 2.0, 0.8],
            [1.2, 0.3, 0.0, -1.8, 0.0, 2.0, 0.8],
        );
        // The straight line from start to goal swings the hand through the box.
        let path: Vec<f32> = (0..o.control_points)
            .flat_map(|t| {
                let a = ((t.max(2) - 2) as f32 / (o.control_points - 5) as f32).min(1.0);
                (0..n).map(move |j| start[j] + a * (goal[j] - start[j]))
            })
            .collect();
        let mut whole = path.clone();
        optimize_path(&robot, &prepared[0], None, &mut whole, &o, None, false);
        assert_ne!(
            whole, path,
            "the path must cross the box, or nothing moves it"
        );
        let mut split = path;
        let mut optimizer = PathOptimizer::new(&robot, o.control_points, &o, None);
        // The optimization may stop early (a failed steepest-descent step), but not before a few
        // rounds have resumed where the last call stopped.
        let mut calls = 0;
        for through in 1..=o.iterations {
            if optimizer.finished() {
                break;
            }
            optimizer.run(&robot, &prepared[0], &mut split, through, None, false);
            calls += 1;
        }
        assert!(
            calls >= 3,
            "only {calls} calls ran before the optimization stopped"
        );
        assert!(optimizer.finished());
        assert_eq!(split, whole);
    }

    /// The constants [`Reach::ease`] damps by are the peaks its derivation names.
    #[cfg(feature = "plan")]
    #[test]
    fn the_peaks_ease_damps_by() {
        let g = |x: f64| x / (1.0 + x * x);
        let f = |x: f64| x * (1.0 - x * x) / (1.0 + x * x).powi(3);
        let (mut acceleration, mut jerk, mut crossing) = (0.0f64, 0.0f64, 0.0f64);
        for k in 1..200_000 {
            let x = f64::from(k) * 1e-4;
            acceleration = acceleration.max(f(x).abs());
            let df = (f(x + 1e-6) - f(x - 1e-6)) / 2e-6;
            jerk = jerk.max((df * g(x)).abs());
            crossing = crossing.max(((g(x + 1e-4) - 2.0 * g(x) + g(x - 1e-4)) / 1e-8).abs());
        }
        assert!((acceleration - f64::from(ACCELERATION_CLOSING)).abs() < 1e-4);
        assert!((jerk - f64::from(JERK_CLOSING)).abs() < 1e-4);
        assert!((crossing - f64::from(JERK_CROSSING)).abs() < 1e-3);
    }

    /// From a solve's answer, [`weakest`] leaves of the other directions' part what
    /// [`WEAKEST_ROUNDS`] says: for systems of known directions whose weakest is a quarter of
    /// the next or less, a sixty-fourth of their part in the twist, relative to the weakest's.
    #[cfg(feature = "plan")]
    #[test]
    fn weakest_direction_is_found() {
        let mut rng = Rng::new(3);
        let dot = |a: &[f32; 6], b: &[f32; 6]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
        let mut worst = 0.0f32;
        for case in 0..200 {
            // Orthonormal directions by Gram-Schmidt, squares rising by 4 or more from the first.
            let mut q = [[0.0f32; 6]; 6];
            for i in 0..6 {
                let mut v: [f32; 6] = std::array::from_fn(|_| rng.range(-1.0, 1.0));
                for prev in &q[..i] {
                    let along = dot(&v, prev);
                    for r in 0..6 {
                        v[r] -= along * prev[r];
                    }
                }
                let norm = dot(&v, &v).sqrt();
                q[i] = v.map(|x| x / norm);
            }
            let first = 10f32.powf(rng.range(-4.0, -1.0));
            let mut squares = [first; 6];
            for i in 1..6 {
                squares[i] = squares[i - 1] * rng.range(4.0, 8.0);
            }
            let mut a = [0.0f32; 36];
            for r in 0..6 {
                for c in 0..6 {
                    a[r * 6 + c] = (0..6).map(|i| squares[i] * q[i][r] * q[i][c]).sum();
                }
            }
            chol6(&mut a);
            let twist: [f32; 6] = std::array::from_fn(|_| rng.range(-0.3, 0.3));
            let u = weakest(&a, &chol6_solve(&a, twist)).expect("an answer");
            let (on, asked) = (dot(&u, &q[0]).abs(), dot(&twist, &q[0]).abs());
            let off = (1.0 - on * on).max(0.0).sqrt();
            let rest = (dot(&twist, &twist) - asked * asked).max(0.0).sqrt();
            // What rounding leaves besides: the factor's, of a system conditioned to 1e7.
            assert!(
                off <= rest / asked / 64.0 + 2e-3,
                "case {case}: {off} off the weakest, the twist {rest} off it and {asked} on"
            );
            worst = worst.max(off * asked / rest);
        }
        assert!(
            worst > 1.0 / 640.0,
            "the bound is within ten times of what the rounds leave: {worst}"
        );
    }

    struct SelfRef {
        cost: f32,
        grad: Vec<f32>,
        smin: f32,
        closest: Option<[u32; 2]>,
        contacts: Vec<Contact>,
        last_cluster_hit: bool,
    }

    /// Exact all-pairs self-collision reference with no bounding-sphere or cluster pruning.
    fn all_pairs_self_reference(
        robot: &Robot,
        fk: &Fk,
        w: &CollisionWeights,
        within: f32,
    ) -> SelfRef {
        let n = robot.dof();
        let sc: Vec<Vec3> = robot
            .spheres
            .iter()
            .map(|s| fk.rot[s.link] * s.center + fk.pos[s.link])
            .collect();
        let in_last_cluster = |s: u32, link: usize| -> bool {
            let nc = robot.cluster_ranges[link][1] as usize;
            nc > 1 && (s as usize - robot.sphere_ranges[link][0] as usize) / CLUSTER_SIZE == nc - 1
        };
        let mut cost = 0.0f32;
        let mut smin = FAR;
        let mut closest = None;
        let mut last_cluster_hit = false;
        let mut force = vec![Vec3::ZERO; robot.links.len()];
        let mut moment = vec![Vec3::ZERO; robot.links.len()];
        let mut out_contacts = Vec::new();
        for lp in &robot.self_link_pairs {
            let (la, lb) = (lp.a as usize, lp.b as usize);
            let mut pair_min = FAR;
            for &[a, b] in &robot.self_pairs[lp.first as usize..(lp.first + lp.count) as usize] {
                let (sa, sb) = (&robot.spheres[a as usize], &robot.spheres[b as usize]);
                let diff = sc[a as usize] - sc[b as usize];
                let dist = diff.length();
                let d = dist - (sa.radius + sa.self_buffer) - (sb.radius + sb.self_buffer);
                if d < smin {
                    smin = d;
                    closest = Some([a, b]);
                }
                pair_min = pair_min.min(d);
                let pen = w.self_margin - d;
                if pen > 0.0 {
                    last_cluster_hit |= in_last_cluster(a, la) || in_last_cluster(b, lb);
                    cost += w.self_collision * pen * pen;
                    let u = if dist > 1e-9 { diff / dist } else { Vec3::X };
                    let g = 2.0 * w.self_collision * pen * u;
                    force[la] -= g;
                    moment[la] -= sc[a as usize].cross(g);
                    force[lb] += g;
                    moment[lb] += sc[b as usize].cross(g);
                }
            }
            if pair_min < within {
                out_contacts.push(Contact::SelfCollision {
                    parts: [
                        crate::held::part(&robot.links[la].name),
                        crate::held::part(&robot.links[lb].name),
                    ],
                    distance: pair_min,
                });
            }
        }
        out_contacts.sort_by(|a, b| a.distance().total_cmp(&b.distance()));
        let mut grad = vec![0.0f32; n];
        for i in (0..robot.links.len()).rev() {
            let link = &robot.links[i];
            let (f, m) = (force[i], moment[i]);
            match link.joint {
                JointKind::Revolute { dof, curve, .. } => {
                    grad[dof] += fk.rate(i, &curve) * fk.axis[i].dot(m - fk.pos[i].cross(f));
                }
                JointKind::Prismatic { dof, curve, .. } => {
                    grad[dof] += fk.rate(i, &curve) * fk.axis[i].dot(f);
                }
                JointKind::Fixed => {}
            }
            if let Some(p) = link.parent {
                force[p] += f;
                moment[p] += m;
            }
        }
        SelfRef {
            cost,
            grad,
            smin,
            closest,
            contacts: out_contacts,
            last_cluster_hit,
        }
    }

    /// Two-level spatial clustering on scalar CPU (`collision`, `contacts`) and SIMD `Lanes`
    /// (`clearance`, `keeps`) matches an exact all-pairs reference on multi-cluster links (> 64
    /// spheres/link) with overlapping cluster bounds, links in contact, a self buffer, a quartic
    /// mimic joint, and a dense held object attached to a clustered link; and so does the plain
    /// self check, its twin for robots without clusters, on the same robots.
    #[test]
    fn clustered_self_collision_matches_all_pairs_reference() {
        use crate::robot::{CLUSTER_MIN, CLUSTER_SIZE, Part};
        use crate::types::Pose;

        let ur5e_path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/ur5e/ur_description/urdf/ur5e.urdf"
        );
        let one = Robot::load(
            ur5e_path,
            &RobotOptions {
                spheres: crate::SphereOptions {
                    budget: Some(512),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .expect("dense UR5e loads");
        let mut two_model = CollisionModel::assemble(&[
            ("left_", one.collision_model()),
            ("right_", one.collision_model()),
        ]);
        // A self buffer on every link, which a cluster's bound must hold as its link's does.
        two_model.self_collision_buffer = two_model
            .spheres
            .keys()
            .map(|link| (link.clone(), 0.01))
            .collect();
        let arm = |prefix: &str, y: f32| Part {
            path: ur5e_path.into(),
            prefix: prefix.into(),
            base: Pose::new(Vec3::new(0.0, y, 0.0), Quat::IDENTITY),
        };
        let two_ur5e = Robot::assemble(
            &[arm("left_", 0.35), arm("right_", -0.35)],
            &RobotOptions {
                ee_links: vec!["left_tool0".into(), "right_tool0".into()],
                collision_model: Some(two_model),
                ..Default::default()
            },
        )
        .expect("dense two-UR5e assembles");

        // Attach a dense (> CLUSTER_MIN spheres) object to a moving link that itself spans
        // multiple clusters, so it sweeps across the workspace and hits other links at varied
        // relative orientations.
        let clustered_link = two_ur5e
            .links
            .iter()
            .enumerate()
            .find(|&(i, l)| !l.chain.is_empty() && two_ur5e.cluster_ranges[i][1] >= 3)
            .expect("two_ur5e has a moving link with >= 3 clusters")
            .1
            .name
            .clone();
        let with_held = two_ur5e
            .attach(&crate::AttachedObject {
                name: "dense_bar".into(),
                link: clustered_link,
                shapes: vec![Obstacle::cuboid(
                    Vec3::new(0.0, 0.06, 0.18),
                    Vec3::new(0.025, 0.025, 0.08),
                )],
                touch_links: vec![],
                spheres: crate::SphereOptions {
                    tolerance: 0.0045,
                    ..Default::default()
                },
                inertial: None,
            })
            .expect("dense bar attaches to clustered link");
        assert!(
            with_held.cluster_ranges.last().expect("attached link")[1] > 1,
            "the held object itself must span multiple clusters"
        );

        // Quartic mimic-joint gripper with 80 spheres (3 clusters of 32/32/16) per link and
        // overlapping cluster bounds.
        let mimic_path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/menagerie/robotiq_2f85/2f85.xml"
        );
        let bare = Robot::load(
            mimic_path,
            &RobotOptions {
                collision_model: Some(CollisionModel::default()),
                ..Default::default()
            },
        )
        .expect("2f85 loads");
        let mut mimic_spheres = std::collections::BTreeMap::new();
        for link in &bare.links {
            let list: Vec<[f32; 4]> = (0..80)
                .map(|k| {
                    let t = k as f32 / 79.0;
                    [
                        0.008 * (t - 0.5),
                        0.014 * (t - 0.5),
                        0.05 * (t - 0.5),
                        0.0015 + 0.0015 * t,
                    ]
                })
                .collect();
            mimic_spheres.insert(link.name.clone(), list);
        }
        let mimic = Robot::load(
            mimic_path,
            &RobotOptions {
                collision_model: Some(CollisionModel {
                    spheres: mimic_spheres,
                    ..Default::default()
                }),
                ..Default::default()
            },
        )
        .expect("clustered 2f85 loads");

        let w = CollisionWeights {
            world: 0.0,
            self_collision: 100.0,
            margin: 0.0,
            self_margin: 0.02,
        };
        let within = 0.05;

        // Each again with its clusters ignored: the self check that robots without them take,
        // a twin of the clustered one kept for their speed, held to the same reference.
        let plain = |robot: &Robot| {
            let mut plain = robot.clone();
            plain.has_clusters = false;
            plain
        };
        let (two_ur5e_plain, with_held_plain, mimic_plain) =
            (plain(&two_ur5e), plain(&with_held), plain(&mimic));
        for (label, robot) in [
            ("two_ur5e", &two_ur5e),
            ("two_ur5e_held", &with_held),
            ("2f85_mimic", &mimic),
            ("two_ur5e_plain", &two_ur5e_plain),
            ("two_ur5e_held_plain", &with_held_plain),
            ("2f85_mimic_plain", &mimic_plain),
        ] {
            assert!(
                robot.has_clusters != label.ends_with("_plain"),
                "{label} must take the self check it is named for"
            );
            let multi_links: Vec<usize> = (0..robot.links.len())
                .filter(|&i| robot.cluster_ranges[i][1] >= 3)
                .collect();
            assert!(
                !multi_links.is_empty(),
                "{label} must have links with >= 3 clusters (> {CLUSTER_MIN} spheres)"
            );
            // Assert overlapping cluster bounds on at least one multi-cluster link.
            let has_overlap = multi_links.iter().any(|&i| {
                let [base, count] = robot.cluster_ranges[i].map(|v| v as usize);
                (0..count).any(|a| {
                    let ca = robot.link_clusters[base + a];
                    (a + 1..count).any(|b| {
                        let cb = robot.link_clusters[base + b];
                        let d = Vec3::new(ca[0] - cb[0], ca[1] - cb[1], ca[2] - cb[2]).length();
                        d < ca[3] + cb[3]
                    })
                })
            });
            assert!(
                has_overlap,
                "{label} must have clusters whose bounds overlap"
            );
            // Each cluster's bound holds its spheres whole, with their self buffers, as every
            // check that rules a cluster out relies on.
            for &link in &multi_links {
                let [first, count] = robot.sphere_ranges[link].map(|v| v as usize);
                let base = robot.cluster_ranges[link][0] as usize;
                let members = robot.spheres[first..first + count].chunks(CLUSTER_SIZE);
                for (k, members) in members.enumerate() {
                    let [x, y, z, radius] = robot.link_clusters[base + k];
                    for s in members {
                        let reach = (s.center - Vec3::new(x, y, z)).length()
                            + s.radius
                            + s.self_buffer.max(0.0);
                        assert!(
                            reach <= radius + 1e-6,
                            "{label}: a sphere of link {link} reaches {reach} from its \
                             cluster's centre, past its radius {radius}"
                        );
                    }
                }
            }

            let world = &prepare(robot, &[World::default()]).expect("empty world")[0];
            let n = robot.dof();
            let items = 256usize;
            let mut rng = Rng::new(41);
            let q_batch: Vec<f32> = (0..items)
                .flat_map(|_| {
                    (0..n)
                        .map(|j| {
                            rng.range(
                                robot.lower()[j].max(-std::f32::consts::PI),
                                robot.upper()[j].min(std::f32::consts::PI),
                            )
                        })
                        .collect::<Vec<_>>()
                })
                .collect();
            let mut scratch = Scratch::new(robot);
            let mut in_contact = 0usize;
            let mut last_cluster_closest = 0usize;
            let mut last_cluster_contact = 0usize;
            let mut ref_smins = Vec::with_capacity(items);
            let mut none_smins = Vec::with_capacity(items);
            let exact_w = CollisionWeights {
                self_margin: 10.0,
                ..CollisionWeights::NONE
            };

            for idx in 0..items {
                let q = &q_batch[idx * n..(idx + 1) * n];
                robot.fk_into(q, &mut scratch.fk);
                let SelfRef {
                    cost: ref_cost,
                    grad: ref_grad,
                    smin: ref_smin,
                    closest: ref_closest,
                    contacts: ref_contacts,
                    last_cluster_hit: ref_last_hit,
                } = all_pairs_self_reference(robot, &scratch.fk, &w, within);
                if ref_last_hit {
                    last_cluster_contact += 1;
                }
                ref_smins.push(ref_smin);

                // Check scalar collision (CLEARANCE=true and CLEARANCE=false), exact clearance
                // (wide self_margin so link bounding spheres never stand in), and zero-margin
                // clearance (the contract `Lanes::clearance` shares).
                let mut g_full = vec![0.0; n];
                let out_full = collision::<true, true>(
                    robot,
                    world,
                    &scratch.fk,
                    &w,
                    &mut g_full,
                    &mut scratch.collision,
                );
                let mut g_fast = vec![0.0; n];
                let out_fast = collision::<true, false>(
                    robot,
                    world,
                    &scratch.fk,
                    &w,
                    &mut g_fast,
                    &mut scratch.collision,
                );
                let mut g_exact = vec![0.0; n];
                let out_exact = collision::<false, true>(
                    robot,
                    world,
                    &scratch.fk,
                    &exact_w,
                    &mut g_exact,
                    &mut scratch.collision,
                );
                let mut g_none = vec![0.0; n];
                let out_none = collision::<false, true>(
                    robot,
                    world,
                    &scratch.fk,
                    &CollisionWeights::NONE,
                    &mut g_none,
                    &mut scratch.collision,
                );
                none_smins.push(out_none.self_clearance);

                assert!(
                    (out_exact.self_clearance - ref_smin).abs() < 2e-5,
                    "{label}[{idx}]: exact clearance {} vs ref {ref_smin}",
                    out_exact.self_clearance
                );
                if ref_smin <= w.self_margin {
                    assert!(
                        (out_full.self_clearance - ref_smin).abs() < 2e-5,
                        "{label}[{idx}]: near-margin clearance {} vs ref {ref_smin}",
                        out_full.self_clearance
                    );
                } else {
                    assert!(
                        out_full.self_clearance > w.self_margin - 2e-5
                            && out_full.self_clearance <= ref_smin + 2e-5,
                        "{label}[{idx}]: far clearance {} vs ref {ref_smin}",
                        out_full.self_clearance
                    );
                }
                if ref_smin <= 0.0 {
                    assert!(
                        (out_none.self_clearance - ref_smin).abs() < 2e-5,
                        "{label}[{idx}]: colliding zero-margin clearance {} vs ref {ref_smin}",
                        out_none.self_clearance
                    );
                } else {
                    assert!(
                        out_none.self_clearance > -2e-5
                            && out_none.self_clearance <= ref_smin + 2e-5,
                        "{label}[{idx}]: clear zero-margin clearance {} vs ref {ref_smin}",
                        out_none.self_clearance
                    );
                }
                let cost_tol = 1e-4 * ref_cost.abs().max(1.0);
                assert!(
                    (out_full.cost - ref_cost).abs() <= cost_tol
                        && (out_fast.cost - ref_cost).abs() <= cost_tol,
                    "{label}[{idx}]: cost {} / {} vs ref {ref_cost}",
                    out_full.cost,
                    out_fast.cost
                );
                let g_norm = ref_grad.iter().map(|v| v * v).sum::<f32>().sqrt().max(1.0);
                for (tag, got) in [("full", &g_full), ("fast", &g_fast)] {
                    let g_err = got
                        .iter()
                        .zip(&ref_grad)
                        .map(|(a, b)| (a - b).powi(2))
                        .sum::<f32>()
                        .sqrt();
                    assert!(
                        g_err <= 1e-3 * g_norm,
                        "{label}[{idx}] ({tag}): grad err {g_err} (norm {g_norm})"
                    );
                }

                // Named contacts match all-pairs reference, and the closest contact matches
                // `self_clearance` and the exact closest sphere pair's links.
                let got_contacts = contacts(robot, world, &scratch.fk, within);
                assert_eq!(
                    got_contacts.len(),
                    ref_contacts.len(),
                    "{label}[{idx}]: contact count mismatch"
                );
                for (a, b) in got_contacts.iter().zip(&ref_contacts) {
                    match (a, b) {
                        (
                            Contact::SelfCollision {
                                parts: la,
                                distance: da,
                            },
                            Contact::SelfCollision {
                                parts: lb,
                                distance: db,
                            },
                        ) => {
                            assert_eq!(la, lb, "{label}[{idx}]: contact links differ");
                            assert!(
                                (da - db).abs() < 1e-5,
                                "{label}[{idx}]: contact dist {da} vs {db}"
                            );
                        }
                        _ => panic!("{label}[{idx}]: unexpected contact kind {a:?} vs {b:?}"),
                    }
                }
                if let Some([sa, sb]) = ref_closest {
                    let (la, lb) = (
                        robot.spheres[sa as usize].link,
                        robot.spheres[sb as usize].link,
                    );
                    if ref_smin < within {
                        let first = &got_contacts[0];
                        assert!(
                            (first.distance() - ref_smin).abs() < 1e-5,
                            "{label}[{idx}]: nearest contact {} vs smin {ref_smin}",
                            first.distance()
                        );
                        // Verify the winning link pair matches (order-preserving from `self_link_pairs`).
                        let expected_links = [
                            crate::held::part(&robot.links[la.min(lb)].name),
                            crate::held::part(&robot.links[la.max(lb)].name),
                        ];
                        let matched = got_contacts.iter().any(|c| match c {
                            Contact::SelfCollision { parts, distance } => {
                                *parts == expected_links && (*distance - ref_smin).abs() < 1e-5
                            }
                            Contact::World { .. } => false,
                        });
                        assert!(
                            matched,
                            "{label}[{idx}]: closest pair {expected_links:?} not at smin {ref_smin}"
                        );
                    }
                    let in_last_cluster = |s: u32, link: usize| -> bool {
                        let nc = robot.cluster_ranges[link][1] as usize;
                        if nc <= 1 {
                            return false;
                        }
                        let offset = s as usize - robot.sphere_ranges[link][0] as usize;
                        offset / CLUSTER_SIZE == nc - 1
                    };
                    if in_last_cluster(sa, la) || in_last_cluster(sb, lb) {
                        last_cluster_closest += 1;
                    }
                }
                if ref_smin < 0.0 {
                    in_contact += 1;
                }
            }
            assert!(
                in_contact >= 10,
                "{label}: only {in_contact} of {items} configs in self-contact"
            );
            assert!(
                label.starts_with("two_ur5e_held") || last_cluster_closest >= 1,
                "{label}: no config had closest pair in a link's last cluster"
            );
            assert!(
                last_cluster_contact >= 5,
                "{label}: only {last_cluster_contact} configs had a colliding pair in a link's last cluster"
            );

            // Check SIMD Lanes across full 8-lane chunks at best and baseline SIMD levels.
            #[cfg(feature = "plan")]
            {
                use fearless_simd::Level;

                use crate::lanes::{LANES, Lanes};

                for level in [Level::new(), Level::baseline()] {
                    let lanes = Lanes::new(robot);
                    let mut lscratch = lanes.scratch();
                    let mut out = vec![[0.0f32; 2]; items];
                    for (chunk_q, chunk_out) in q_batch.chunks(n * LANES).zip(out.chunks_mut(LANES))
                    {
                        lanes.clearance_at(level, world, chunk_q, chunk_out, &mut lscratch);
                    }
                    for (i, (&got, &expected)) in out.iter().zip(&none_smins).enumerate() {
                        assert!(
                            (got[1] - expected).abs() < 2e-5,
                            "{label} lanes[{i}]: {} vs scalar {expected} (ref {})",
                            got[1],
                            ref_smins[i]
                        );
                    }
                    // Also check `keeps` on full 8-lane batches (clear and colliding).
                    let apart = 0.01f32;
                    let mut all_clear_batches = 0usize;
                    let mut colliding_batches = 0usize;
                    for (chunk_q, chunk_ref) in
                        q_batch.chunks(n * LANES).zip(ref_smins.chunks(LANES))
                    {
                        if chunk_ref
                            .iter()
                            .any(|&s| s.abs() < 1e-4 || (s - apart).abs() < 1e-4)
                        {
                            continue;
                        }
                        let z = [0.0; LANES];
                        let a = [apart; LANES];
                        let k0 = lanes.test_keeps(level, world, chunk_q, z, z, None, &mut lscratch);
                        let ka = lanes.test_keeps(level, world, chunk_q, z, a, None, &mut lscratch);
                        let exp0 = chunk_ref.iter().all(|&s| s > 0.0);
                        let expa = chunk_ref.iter().all(|&s| s > apart);
                        assert_eq!((k0, ka), (exp0, expa), "{label}: lanes keeps mismatch");
                        if exp0 {
                            all_clear_batches += 1;
                        } else {
                            colliding_batches += 1;
                        }
                    }
                    assert!(
                        colliding_batches > 0,
                        "{label}: lanes keeps saw no colliding 8-lane batch ({all_clear_batches} clear)"
                    );
                }
            }
        }
    }

    #[cfg(feature = "plan")]
    #[test]
    fn held_optimizer_matches_full_collision_gradient_on_free_joints() {
        use crate::{Hand, Obstacle, Part, Pose, RobotOptions, World};

        let panda_urdf = std::path::PathBuf::from("assets/franka/franka_panda.urdf");
        let mut opts = RobotOptions::default();
        for side in ["l", "r"] {
            opts.ee_links.push(format!("{side}_ee_link"));
            for j in [1, 2] {
                opts.lock_joints
                    .insert(format!("{side}_panda_finger_joint{j}"), 0.04);
            }
        }
        opts.spheres.budget = Some(128);
        let robot = Robot::assemble(
            &[
                Part {
                    path: panda_urdf.clone(),
                    prefix: "l_".into(),
                    base: Pose::new(Vec3::Y * 0.25, glam::Quat::IDENTITY),
                },
                Part {
                    path: panda_urdf,
                    prefix: "r_".into(),
                    base: Pose::new(Vec3::Y * -0.25, glam::Quat::IDENTITY),
                },
            ],
            &opts,
        )
        .unwrap();
        let mut world = World::default();
        world.add(Obstacle::cuboid(
            Vec3::new(0.35, 0.20, 0.50),
            Vec3::splat(0.12),
        ));
        let worlds = prepare(&robot, &[world]).unwrap();
        let cpu_world = &worlds[0];
        let start = robot.default_q().to_vec();
        let hold = robot.hand_joints(Hand(1));
        let free = robot.hand_joints(Hand(0));
        let held = HeldOpt::new(&robot, &hold, &start);
        let mut q = start.clone();
        // Move the free arm toward both the obstacle and the stationary arm so world + self
        // penalties and gradients are active.
        q[free[0]] -= 0.45;
        q[free[1]] += 0.55;
        q[free[3]] += 0.4;
        let w = CollisionWeights {
            world: 10.0,
            self_collision: 10.0,
            margin: 0.25,
            self_margin: 0.25,
        };
        let mut full_scratch = Scratch::new(&robot);
        robot.fk_into(&q, &mut full_scratch.fk);
        let mut full_grad = vec![0.0f32; robot.dof()];
        let full_out = collision::<true, false>(
            &robot,
            cpu_world,
            &full_scratch.fk,
            &w,
            &mut full_grad,
            &mut full_scratch.collision,
        );
        // Reference stationary-only cost (constant across all free-arm poses).
        let mut base_scratch = Scratch::new(&robot);
        robot.fk_into(&start, &mut base_scratch.fk);
        let mut held_scratch = held.init_scratch(&robot);
        held_scratch.q.copy_from_slice(&q);
        robot.fk_subset(&held_scratch.q, &held.moving_links, &mut held_scratch.fk);
        let mut held_grad = vec![0.0f32; robot.dof()];
        let held_cost = collision_held::<true>(
            &robot,
            cpu_world,
            &held,
            &held_scratch.fk,
            &w,
            &mut held_grad,
            &mut held_scratch.collision,
        );
        assert!(held_cost > 0.0, "test pose must activate collision cost");
        assert!(
            free.iter().any(|&j| held_grad[j].abs() > 1e-3),
            "test pose must activate free-joint gradient"
        );
        for &j in &free {
            assert!(
                (held_grad[j] - full_grad[j]).abs() <= 1e-4 * (1.0 + full_grad[j].abs()),
                "free joint {j} gradient mismatch: held={} full={}",
                held_grad[j],
                full_grad[j]
            );
        }
        for &j in &hold {
            assert_eq!(held_grad[j], 0.0, "held joint {j} must have zero gradient");
        }
        // Stationary-only cost difference must stay identical across another free-arm pose.
        let diff1 = full_out.cost - held_cost;
        let mut q2 = q.clone();
        q2[free[0]] += 0.15;
        robot.fk_into(&q2, &mut full_scratch.fk);
        let full2 = collision::<false, false>(
            &robot,
            cpu_world,
            &full_scratch.fk,
            &w,
            &mut [],
            &mut full_scratch.collision,
        )
        .cost;
        held_scratch.q.copy_from_slice(&q2);
        robot.fk_subset(&held_scratch.q, &held.moving_links, &mut held_scratch.fk);
        let held2 = collision_held::<false>(
            &robot,
            cpu_world,
            &held,
            &held_scratch.fk,
            &w,
            &mut [],
            &mut held_scratch.collision,
        );
        let diff2 = full2 - held2;
        assert!(
            (diff1 - diff2).abs() <= 1e-4 * (1.0 + diff1.abs()),
            "stationary offset must be constant: diff1={diff1} diff2={diff2}"
        );
    }
}
