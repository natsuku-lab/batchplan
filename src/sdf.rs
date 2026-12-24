//! Signed distance grids: obstacles of any shape, built from meshes, point clouds or depth images.
//!
//! A grid holds distances at regular points as half floats, and both devices interpolate them the
//! same way (`grid_distance` here and in kernels.wgsl). The builders make grids conservative. Each
//! point holds at most the true signed distance of the geometry (for point clouds and depth
//! images, of the solid voxels as cubes), lowered by half a voxel diagonal: the most trilinear
//! interpolation can overestimate by. A built grid therefore never reads farther from an obstacle
//! than its geometry, and walls thinner than a voxel still block. The price is that obstacles grow,
//! by up to a voxel diagonal for meshes and about three voxels for points and depth images.
//! Inside a mesh of several shells the distance is to the nearest face, one buried in another
//! shell too: there a grid reads solid, and less deep than the solid is.
//!
//! Point clouds, depth images and occupancy maps become grids through an exact distance transform
//! of their solid voxels, which runs on the [`Device`] the builder is given.

// Hot functions here say whether they are inlined, as a build of one codegen unit has it. Those
// that give no number of their own were measured together: left to the compiler, the `perception`
// example's fuses of an image without a mask into maps of 1.8M and 13.4M voxels took 4% to 12%
// longer in sixteen units on an M3 Max and 2% to 3% in one, with the mask of 61 spheres into 13.4M
// voxels 3% to 4% in sixteen, and a grid of the image without a mask 2% to 3% in sixteen;
// unmeasured on x86.

use std::borrow::Cow;
use std::cell::OnceCell;
use std::num::FpCategory;
use std::ops::Range;

use glam::{BVec3, IVec3, Mat3, Quat, UVec3, Vec2, Vec3, Vec4};
use half::f16;
use parry3d::shape::{TriMesh as ParryMesh, TriMeshFlags};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::description::TriMesh;
use crate::device::Device;
use crate::error::{Error, Result, ensure_input, input};
use crate::held::{self, Held};
use crate::robot::Robot;
use crate::types::Pose;
use crate::winding::Crossings;
use crate::world::{self, Distance, Obstacle, Shape};

/// Grids with more points are refused; 2^26 half floats take 128 MiB.
const MAX_POINTS: u64 = 1 << 26;
/// Grids whose diagonal reaches 4,096 voxels are refused.
const MAX_DIAGONAL: f64 = (1 << 24) as f64;

// The distance transform on the GPU (`meet` in grids.wgsl) packs a line's sites and where their
// parabolas meet into 16 bits each, and takes the meeting point from a squared distance plus a
// squared index in 32 signed bits. A diagonal under 2^24 keeps every axis under 4,096 points, so
// indices fit and the sum stays under 2^25. Past 2^29, or with an axis past 65,535, they would not.
const _: () = assert!(
    MAX_DIAGONAL <= (1u64 << 24) as f64,
    "the GPU distance transform packs indices into 16 bits"
);

/// How builders lay out a grid.
#[derive(Clone, Copy, Debug)]
pub struct SdfOptions {
    /// Spacing of the grid points (meters).
    pub voxel: f32,
    /// How far the grid reaches beyond the geometry (meters). Beyond the grid, distances are
    /// extrapolated (see [`SdfGrid`]); keep this at least the collision margin plus the robot's
    /// largest sphere radius.
    pub padding: f32,
}

impl Default for SdfOptions {
    fn default() -> Self {
        Self {
            voxel: 0.01,
            padding: 0.15,
        }
    }
}

/// Pinhole intrinsics of a depth camera, in pixels.
#[derive(Clone, Copy, Debug)]
pub struct Intrinsics {
    /// Focal length along the image's rows.
    pub fx: f32,
    /// Focal length along its columns.
    pub fy: f32,
    /// The principal point's column.
    pub cx: f32,
    /// The principal point's row.
    pub cy: f32,
}

/// What a reading has on one side of it along a line through its pixel
/// ([`DepthImage::filtered`]): a reading of the same surface, or the image's end.
const SAME_SURFACE: u8 = 0;

/// What the depth `beside` is to a reading `z`, where one surface steps at most `most` between
/// the two: [`SAME_SURFACE`], nearer by more than that (1), farther by more (2), or a pixel
/// without a reading (3). A pixel without a reading holds 0, and the image's end holds no
/// number, which is neither nearer nor farther. Without a branch.
#[inline(always)]
fn beside(z: f32, beside: f32, most: f32) -> u8 {
    let (nearer, farther) = (z - beside > most, beside - z > most);
    u8::from(nearer) | (u8::from(farther) << 1) | (3 * u8::from(beside == 0.0))
}

/// What a depth camera's readings are held to before they are used
/// ([`DepthImage::filtered`]): how far apart two neighbouring readings of one surface can lie.
#[derive(Clone, Copy, Debug)]
pub struct DepthFilter {
    /// The camera's noise: a reading at depth `z` has a standard deviation of
    /// `noise[0] + noise[1] * z + noise[2] * z * z` (meters, for `z` in meters). A stereo
    /// camera's grows with the square of the depth, `[0, 0, e / (f * b)]` for a disparity error
    /// of `e` pixels, a focal length of `f` pixels and a baseline of `b` meters; a
    /// time-of-flight camera's has the first two. Zeros for depth without noise.
    pub noise: [f32; 3],
    /// The most a surface is turned from square on to the rays that meet it for its readings
    /// to be taken as one surface's (radians): 80 degrees. Two neighbouring readings of a
    /// surface turned that far lie 5.7 times as far apart in depth as across; past it a depth
    /// camera reads a surface as it reads an edge, each pixel mixing what is near with what is
    /// far. It is that turn at the image's middle: the step is held to this tangent times the
    /// width between two pixels at that depth, which toward the corners of a wide lens is a
    /// surface a few degrees steeper, so there the filter errs toward keeping readings.
    pub steepest: f32,
    /// How many standard deviations of the difference between two readings noise alone is
    /// taken to reach: 4, which one pair in sixteen thousand exceeds.
    pub deviations: f32,
}

/// What [`SdfGrid::from_depth`] assumes about space hidden behind observed surfaces, and
/// [`OccupancyMap::grid`] about space no image has observed.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Occlusion {
    /// Only observed surfaces are obstacles.
    Free,
    /// Everything behind an observed surface, as seen from the camera, is solid, the robot's
    /// shadow included.
    Occupied,
    /// As `Occupied`, except the space only the robot hides, or a shape the mask was given (with
    /// a [`RobotMask`]), which is free; in a map, space no image has hidden behind another
    /// surface either. No camera sees
    /// past the arm, so its shadow, solid, walls in the space it reaches through next. What the
    /// shadow holds is unknown: this trades that for being able to move.
    OccupiedExceptRobotShadow,
    /// Within this distance (meters) behind an observed surface, in depth as seen from the camera,
    /// is solid; past it, the shadow of the robot and of the mask's shapes and pixels without a
    /// reading are free. In a map, space
    /// no image has observed is solid within this distance of an occupied voxel, in any direction
    /// (in front of a surface too, where its pixels had no reading), and the robot's shadow is
    /// free.
    Band(f32),
}

impl Occlusion {
    /// How far behind a surface is solid by the band (`Band`), or 0.
    pub(crate) fn band(self) -> f32 {
        match self {
            Occlusion::Band(distance) => distance,
            Occlusion::Free | Occlusion::Occupied | Occlusion::OccupiedExceptRobotShadow => 0.0,
        }
    }

    /// That a band, if this is one, is finite and not negative.
    fn check(self) -> Result<()> {
        let band = self.band();
        ensure_input!(
            band.is_finite() && band >= 0.0,
            "an occlusion band must be finite and not negative, got {band} m"
        );
        Ok(())
    }
}

/// One depth image: z distances in meters, row by row, `width` pixels per row, with zero, negative
/// or non-finite values for pixels without a reading. `camera` places the camera (x right, y down,
/// z forward, as in OpenCV) in the frame grids and maps are built in.
#[derive(Clone, Copy, Debug)]
pub struct DepthImage<'depth> {
    /// Meters along the camera's z axis, `[height, width]`.
    pub depth: &'depth [f32],
    /// Pixels per row.
    pub width: usize,
    /// The camera's pinhole model.
    pub intrinsics: Intrinsics,
    /// The camera's pose in the frame grids and maps are built in.
    pub camera: Pose,
}

impl DepthImage<'_> {
    fn check(&self) -> Result<()> {
        ensure_input!(
            self.width > 0 && self.depth.len().is_multiple_of(self.width),
            "{} depth values do not form rows of {}",
            self.depth.len(),
            self.width
        );
        let Intrinsics { fx, fy, cx, cy } = self.intrinsics;
        ensure_input!(
            fx > 0.0 && fy > 0.0 && cx.is_finite() && cy.is_finite(),
            "invalid intrinsics {:?}",
            self.intrinsics
        );
        self.camera.check("the camera's pose")?;
        Ok(())
    }

    /// The image with its camera's rotation made unit ([`Pose::rigid`]): one a little off unit
    /// would scale every depth the grid points are compared at.
    pub(crate) fn rigid(&self) -> Self {
        Self {
            camera: self.camera.rigid(),
            ..*self
        }
    }

    fn height(&self) -> usize {
        self.depth.len() / self.width
    }

    /// Pixel `i`'s depth where it has a reading: positive and finite, which a float is when its
    /// bits lie between zero's and infinity's. One comparison, in every caller: asked as
    /// `is_finite() && > 0.0`, the compiler tests the float's class, by a longer way in some
    /// callers than in others.
    #[inline(always)]
    fn reading(&self, i: usize) -> Option<f32> {
        let z = self.depth[i];
        (z.to_bits().wrapping_sub(1) < f32::INFINITY.to_bits() - 1).then_some(z)
    }

    /// The pixel `p` (world frame) projects to, and its depth; `None` behind or beside the camera.
    fn project(&self, p: Vec3) -> Option<(usize, f32)> {
        let Intrinsics { fx, fy, cx, cy } = self.intrinsics;
        let c = self.camera.rotation.inverse() * (p - self.camera.position);
        if c.z <= 0.0 {
            return None;
        }
        let (u, v) = (
            (fx * c.x / c.z + cx + 0.5).floor(),
            (fy * c.y / c.z + cy + 0.5).floor(),
        );
        (u >= 0.0 && v >= 0.0 && u < self.width as f32 && v < self.height() as f32)
            .then(|| (v as usize * self.width + u as usize, c.z))
    }

    /// Pixel `i`'s reading as a world point, unless it is the robot's.
    pub(crate) fn point(&self, i: usize, robot: Option<&RobotMask>) -> Option<Vec3> {
        let Intrinsics { fx, fy, cx, cy } = self.intrinsics;
        let z = self
            .reading(i)
            .filter(|_| !robot.is_some_and(|r| r.on_robot[i]))?;
        let (u, v) = ((i % self.width) as f32, (i / self.width) as f32);
        Some(
            self.camera.rotation * Vec3::new((u - cx) / fx * z, (v - cy) / fy * z, z)
                + self.camera.position,
        )
    }

    /// The image's depths with the readings that lie between two surfaces left out (0, as are
    /// pixels without a reading): those of pixels that mix a near surface with what lies behind
    /// it, which a depth camera gives along every edge and which a grid or a map would hold as
    /// points in mid-air. Filter first: the mask, the points, a surface, a grid and a map then
    /// read an image of the filtered depths.
    ///
    /// A reading lies between where, along a row, a column or a diagonal through its pixel, the
    /// pixel on one side is nearer by more than one surface can step, or has no reading, and
    /// the pixel on the other side is farther by more than that, or has no reading, at least
    /// one of the two a step. What one surface can step between two pixels is the width they
    /// are apart at that depth times the tangent of [`steepest`](DepthFilter::steepest), and
    /// [`deviations`](DepthFilter::deviations) of the noise in the difference of two readings.
    /// So the nearest surface along an edge keeps its readings, an object's outline included,
    /// and so does what lies behind it, but for a reading with a step on one side and no
    /// reading across from it; depth without noise loses those, and what lies between by more
    /// than the slope alone, as a surface seen more edge-on than `steepest`. Readings of that kind
    /// that agree with one another stay, a few pixels along an edge: fusing more than one image
    /// clears those.
    pub fn filtered(&self, o: &DepthFilter) -> Result<Vec<f32>> {
        self.check()?;
        ensure_input!(
            o.noise.iter().all(|c| c.is_finite() && *c >= 0.0),
            "the noise's coefficients must not be negative, got {:?}",
            o.noise
        );
        ensure_input!(
            o.steepest > 0.0 && o.steepest < std::f32::consts::FRAC_PI_2,
            "the steepest surface must be turned between 0 and a quarter turn, got {} rad",
            o.steepest
        );
        ensure_input!(
            o.deviations.is_finite() && o.deviations >= 0.0,
            "the deviations must not be negative, got {}",
            o.deviations
        );
        let Intrinsics { fx, fy, .. } = self.intrinsics;
        let (width, height) = (self.width, self.height());
        // How far a surface turned `steepest` steps from one pixel to the next, per meter of
        // depth: along a row, along a column and along either diagonal.
        let slope = o.steepest.tan();
        let steps = [slope / fx, slope / fy, slope * (1.0 / fx).hypot(1.0 / fy)];
        let [c0, c1, c2] = o.noise;
        // The image with a pixel's margin around it, so both sides of every pixel are read
        // alike: 0 where a pixel has no reading, and past the image's end a depth that is no
        // number, which is neither nearer nor farther than any.
        let wide = width + 2;
        let mut padded = vec![f32::NAN; wide * (height + 2)];
        let rows = padded.chunks_exact_mut(wide).skip(1).take(height);
        for (v, row) in rows.enumerate() {
            for (u, depth) in row[1..=width].iter_mut().enumerate() {
                *depth = self.reading(v * width + u).unwrap_or(0.0);
            }
        }
        let mut depths = vec![0.0; self.depth.len()];
        let rows = depths.chunks_exact_mut(width);
        for (v, row) in rows.enumerate() {
            let above = &padded[v * wide..(v + 1) * wide];
            let level = &padded[(v + 1) * wide..(v + 2) * wide];
            let below = &padded[(v + 2) * wide..(v + 3) * wide];
            for (u, kept) in row.iter_mut().enumerate() {
                let z = level[u + 1];
                let noise = o.deviations * std::f32::consts::SQRT_2 * (c0 + c1 * z + c2 * z * z);
                // Each line through the pixel: what lies on one side of it, on the other, and
                // the most one surface steps to either.
                let lines = [
                    (level[u], level[u + 2], z * steps[0] + noise),
                    (above[u + 1], below[u + 1], z * steps[1] + noise),
                    (above[u], below[u + 2], z * steps[2] + noise),
                    (above[u + 2], below[u], z * steps[2] + noise),
                ];
                // Between: the two sides unlike, and neither the reading's own surface. Every
                // line is judged, without a branch, so that pixels are judged several at once.
                let between = lines.iter().fold(false, |between, &(one, other, most)| {
                    let (one, other) = (beside(z, one, most), beside(z, other, most));
                    between | ((one != other) & (one != SAME_SURFACE) & (other != SAME_SURFACE))
                });
                *kept = if between { 0.0 } else { z };
            }
        }
        Ok(depths)
    }

    /// Each pixel's reading as a point in the frame the camera is posed in, row by row: pixel `i`
    /// is column `i % width` of row `i / width`, its centre at those whole coordinates. `None`
    /// where the pixel has no reading, or its reading is the robot's (`robot`, this image's mask).
    pub fn points(&self, robot: Option<&RobotMask>) -> Result<Vec<Option<Vec3>>> {
        self.check_with(robot)?;
        let image = self.rigid();
        let pixels = 0..self.depth.len();
        Ok(pixels.map(|i| image.point(i, robot)).collect())
    }

    /// What the image says about the point `p` of a grid with `voxel` spacing, with the space the
    /// robot fills free: `inside` says whether `p` is in it ([`RobotMask::inside`]).
    /// `depth_occupancy` and `map_update` in grids.wgsl mirror it. `BAND` compiles in the test for
    /// points within `band` behind a reading (`Seen::Near`); `MASK` keeps the robot's checks out
    /// of images without a mask.
    fn classify<const BAND: bool, const MASK: bool>(
        &self,
        robot: Option<&RobotMask>,
        inside: bool,
        p: Vec3,
        voxel: f32,
        band: f32,
    ) -> Seen {
        let robot = if MASK { robot } else { None };
        let seen = if BAND || !MASK {
            self.sees::<BAND, MASK>(robot, p, voxel, band)
        } else {
            self.sees_without_band(robot, p, voxel)
        };
        match seen {
            Seen::Near | Seen::Hidden | Seen::Shadow | Seen::Unseen if MASK && inside => Seen::Free,
            seen @ (Seen::Unseen
            | Seen::Free
            | Seen::Surface
            | Seen::Near
            | Seen::Hidden
            | Seen::Shadow) => seen,
        }
    }

    /// Masked, non-band projection stays out of line; other classifiers keep their own copies.
    #[inline(never)]
    fn sees_without_band(&self, robot: Option<&RobotMask>, p: Vec3, voxel: f32) -> Seen {
        self.sees::<false, true>(robot, p, voxel, 0.0)
    }

    /// What the image shows of the point `p`. `sees_cam` in grids.wgsl mirrors it.
    #[inline(always)]
    fn sees<const BAND: bool, const MASK: bool>(
        &self,
        robot: Option<&RobotMask>,
        p: Vec3,
        voxel: f32,
        band: f32,
    ) -> Seen {
        let half = 0.5 * voxel;
        let Some((i, z_voxel)) = self.project(p) else {
            return Seen::Unseen;
        };
        let Some(z) = self.reading(i) else {
            return Seen::Unseen;
        };
        if MASK && robot.is_some_and(|r| r.on_robot[i]) {
            // The pixel sees the robot.
            if z_voxel < z - half {
                Seen::Free
            } else {
                Seen::Shadow
            }
        } else if z_voxel < z - half {
            Seen::Free
        } else if z_voxel <= z + half {
            Seen::Surface
        } else if BAND && z_voxel <= z + half + band {
            Seen::Near
        } else {
            Seen::Hidden
        }
    }

    /// Why the image, with this robot mask, cannot be used, if it cannot.
    pub(crate) fn check_with(&self, robot: Option<&RobotMask>) -> Result<()> {
        self.check()?;
        if let Some(r) = robot {
            let n = r.on_robot.len();
            ensure_input!(
                n == self.depth.len(),
                "a robot mask of {n} pixels for an image of {}",
                self.depth.len()
            );
        }
        Ok(())
    }

    /// Which of this image's readings are of `robot` at configuration `q`, or of what it holds:
    /// those whose points lie inside its collision spheres grown by `padding`, or within `padding`
    /// of an object of `holding` where its hand holds it (the fingers as each `Held` locks them),
    /// or of what rides on one (`Held::carries`). Pass it to [`SdfGrid::from_depth`] or
    /// [`OccupancyMap::integrate`]: readings of the robot are then not obstacles, and the space it
    /// fills is free, so it is not an obstacle to itself even where it hides space that counts as
    /// solid. A reading past the robot is the world's, however near the robot its ray went: a
    /// camera the hand carries stands inside or beside the hand's grown spheres and keeps what it
    /// sees. Grids from depth images grow toward collision by about three voxels; pad by more, or
    /// the robot's surface reads as touching the space it hides.
    pub fn robot_mask(
        &self,
        robot: &Robot,
        q: &[f32],
        padding: f32,
        holding: &[Held],
    ) -> Result<RobotMask> {
        self.check()?;
        let camera = self.rigid().camera;
        let to_camera = camera.rotation.inverse();
        check_q(robot, q)?;
        ensure_input!(
            padding.is_finite() && padding >= 0.0,
            "the padding must not be negative, got {padding}"
        );
        held::check_holding_on(robot, holding, "a robot mask")?;
        let mut robot = Cow::Borrowed(robot);
        for held in holding {
            if !held.locked.is_empty() {
                robot = Cow::Owned(robot.relock(&held.locked)?);
            }
        }
        let fk = robot.fk(q);
        let spheres: Vec<Vec4> = robot
            .spheres
            .iter()
            .map(|s| (fk.rot[s.link] * s.center + fk.pos[s.link]).extend(s.radius + padding))
            .collect();
        let held = holding.iter().flat_map(|held| {
            let pose = robot
                .ee_pose(q, held.hand)
                .mul_pose(held.grasp.rigid().inverse());
            held.shapes_at(pose).chain(held.carried_at(pose))
        });
        let mask = RobotMask {
            on_robot: vec![],
            spheres,
            held: held.collect(),
            padding,
            shapes: vec![],
        };
        let Intrinsics { fx, fy, cx, cy } = self.intrinsics;
        let (width, height) = (self.width, self.height());
        // Each ball in the camera's frame.
        let balls: Vec<(Vec3, f32)> = (mask.balls())
            .map(|ball| (to_camera * (ball.truncate() - camera.position), ball.w))
            .collect();
        // The nearest reading bounds the pixels of a ball that reaches to the camera or behind
        // it, as the hand's do for a camera it carries; a camera clear of every ball needs none.
        let nearest = if balls.iter().any(|(center, r)| center.z - r <= 0.0) {
            let rows = self.depth.par_chunks(width);
            rows.map(|row| {
                let readings = row.iter().filter(|z| z.is_finite() && **z > 0.0);
                readings.fold(f32::INFINITY, |least, &z| least.min(z))
            })
            .reduce(|| f32::INFINITY, f32::min)
        } else {
            0.0
        };
        // The pixels whose readings can lie in each ball: the projections of its bounding box's
        // sides at the least and the greatest depth a reading in it has. None where every
        // reading is farther than the ball.
        let balls: Vec<_> = (balls.into_iter().enumerate())
            .filter_map(|(k, (center, r))| {
                let (near, far) = ((center.z - r).max(nearest), center.z + r);
                if far <= near {
                    return None;
                }
                let span = |c: f32, f: f32, k: f32, n: usize| {
                    let ends = [(c - r) / near, (c - r) / far, (c + r) / near, (c + r) / far]
                        .map(|x| f * x + k);
                    let lo = ends
                        .iter()
                        .fold(f32::INFINITY, |m, &e| m.min(e))
                        .floor()
                        .max(0.0);
                    let hi = ends.iter().fold(f32::NEG_INFINITY, |m, &e| m.max(e)).ceil() + 1.0;
                    lo.min(n as f32) as usize..hi.clamp(0.0, n as f32) as usize
                };
                let (us, vs) = (
                    span(center.x, fx, cx, width),
                    span(center.y, fy, cy, height),
                );
                Some((k, center, r, us, vs))
            })
            .collect();
        let mut on_robot = vec![false; self.depth.len()];
        let rows = on_robot.par_chunks_mut(width).enumerate();
        rows.for_each(|(v, row)| mask_row(self, &camera, &mask, &balls, v, row));
        Ok(RobotMask { on_robot, ..mask })
    }
}

/// Which of one depth image's readings are a robot's ([`DepthImage::robot_mask`]).
#[derive(Clone, Debug)]
pub struct RobotMask {
    /// Per pixel, whether its reading is of the robot or of what it holds: its point lies inside
    /// one of the robot's grown spheres, or within the padding of a held object. False where the
    /// pixel has no reading.
    ///
    /// With [`with_shapes`](Self::with_shapes), also whether it is of a shape the caller holds.
    /// A caller may set more still, as the readings of an object it is about to grasp, which a
    /// fitted shape does not cover: a flagged reading is left out of a grid or a map as the
    /// robot's is, the space before it free and what only it hides shadow.
    pub on_robot: Vec<bool>,
    /// The grown spheres in the image's frame: centre and radius.
    spheres: Vec<Vec4>,
    /// What the robot holds, in the image's frame.
    held: Vec<Obstacle>,
    /// How far from a held object a point is its.
    padding: f32,
    /// The shapes the caller holds, in the image's frame ([`with_shapes`](Self::with_shapes)).
    shapes: Vec<Obstacle>,
}

impl RobotMask {
    /// The mask with shapes that stand in the world left out as the robot is: the cell's
    /// fixtures, and objects measured as shapes, which a [`World`](crate::World) holds as
    /// obstacles of their own. `image` is the image the mask was made of; its rows are read on
    /// the device's threads.
    ///
    /// A reading within the margin of a shape is that shape's: no obstacle in a grid or a map,
    /// the space before it free, and what only it hides shadow. The space a shape fills is free
    /// in a grid or a map of the image, and with it every voxel that reaches into the shape,
    /// its middle within half a voxel's diagonal of it, as a part of a map keeps them
    /// ([`OccupancyMap::part`]): in every image, seen or not, as the robot's space is. A
    /// reading farther than the margin from every shape stays a reading like any other and
    /// fills the voxel it falls in, one that reaches into a shape too, where it is kept as long
    /// as images read it. What a shape does not cover, as a handle on a mug measured as a
    /// cylinder, is the map's.
    ///
    /// `margin` is how far from a shape a reading at depth `z` may lie and be the shape's,
    /// `margin[0] + margin[1] * z + margin[2] * z * z` (meters): what the camera's noise reaches
    /// there, as three times a [`DepthFilter::noise`], and what the shapes and the camera's
    /// pose are off by, which no camera's noise covers: with a margin of zero only readings on
    /// or in a shape are its.
    pub fn with_shapes(
        mut self,
        device: &Device,
        image: &DepthImage,
        shapes: &[Obstacle],
        margin: [f32; 3],
    ) -> Result<Self> {
        image.check_with(Some(&self))?;
        ensure_input!(
            margin.iter().all(|m| m.is_finite() && *m >= 0.0),
            "the margin's coefficients must not be negative, got {margin:?}"
        );
        for (k, shape) in shapes.iter().enumerate() {
            shape.check().map_err(|e| input!("shape {k} {e}"))?;
        }
        let image = image.rigid();
        let width = image.width;
        let reach = |z: f32| margin[0] + (margin[1] + margin[2] * z) * z;
        // The nearest depth read, found once if a shape needs it.
        let nearest = OnceCell::new();
        let nearest = || *nearest.get_or_init(|| device.install(|| nearest_reading(&image)));
        let pixels: Vec<_> = (shapes.iter())
            .map(|shape| shape_pixels(&image, shape, margin, &nearest))
            .collect();
        let boxes = shape_boxes(shapes);
        let frames: Vec<Mat3> = (shapes.iter())
            .map(|shape| world::frame(shape.pose.rotation))
            .collect();
        // Whether `p`, a reading that reaches `reach`, is shape `k`'s: in its box grown by the
        // reach, and no farther from it.
        let within = |k: usize, p: Vec3, reach: f32| {
            let (lo, hi, rounding) = boxes[k];
            let past = reach + ROUNDING * reach + rounding;
            p.cmpge(lo - past).all()
                && p.cmple(hi + past).all()
                && turned_distance(&shapes[k], frames[k], p) <= reach
        };
        // The shapes some pixel may read, by their first column.
        let mut order: Vec<usize> = (0..shapes.len())
            .filter(|&k| !pixels[k].rows.is_empty() && !pixels[k].columns.is_empty())
            .collect();
        order.sort_unstable_by_key(|&k| pixels[k].columns.start);
        // The least depth from which a reading may be some shape's at any pixel.
        let deep = pixels.iter().map(|p| p.deep).fold(f32::INFINITY, f32::min);
        device.install(|| {
            let rows = self.on_robot.par_chunks_mut(width).enumerate();
            rows.for_each(|(v, row)| {
                shape_row(v, row, &image, &pixels, &order, deep, &reach, &within);
            });
        });
        self.shapes.extend_from_slice(shapes);
        Ok(self)
    }

    /// The mask with the readings flagged that a camera gives just behind a flagged thing's
    /// outline: a sphere of the robot, an object it holds, or a shape. A reading at depth `z` the
    /// mask does not flag is taken where a flagged reading within `pixels` pixels of it, along
    /// rows, columns and diagonals, is of a thing whose surface there is nearer the camera than
    /// `z - (margin[0] + margin[1] * z + margin[2] * z * z)`, and the reading's own ray, carried on
    /// past it, does not enter that thing. It is then that thing's, as a flagged reading is. A
    /// flagged reading is of a sphere or a held object within the padding, as
    /// [`DepthImage::robot_mask`] tests, or of a shape within `margin`, as
    /// [`with_shapes`](Self::with_shapes) tests; a flag a caller sets on a reading of none of them
    /// takes nothing. `image` is the image the mask was made of.
    ///
    /// `pixels` is the camera's: 1 for a sensor that samples disparity a fraction of a pixel off,
    /// half the window for a stereo block matcher; 0 changes nothing. A reading in front of a
    /// thing, as of what stands on a table given as a shape, is never taken. Called after
    /// [`with_shapes`](Self::with_shapes), it grows the shapes' flags as well as the robot's. The
    /// space the mask frees in a grid or a map is what it was.
    pub fn with_band(
        mut self,
        device: &Device,
        image: &DepthImage,
        margin: [f32; 3],
        pixels: usize,
    ) -> Result<Self> {
        image.check_with(Some(&self))?;
        ensure_input!(
            margin.iter().all(|m| m.is_finite() && *m >= 0.0),
            "the margin's coefficients must not be negative, got {margin:?}"
        );
        let image = image.rigid();
        let (width, height) = (image.width, image.height());
        // A band as wide as the image reaches all of it.
        let pixels = pixels.min(width.max(height));
        let RobotMask {
            on_robot,
            spheres,
            held,
            padding,
            shapes,
        } = &mut self;
        let band = Band::new(
            &image,
            on_robot.clone(),
            spheres,
            held,
            *padding,
            shapes,
            margin,
        );
        device.install(|| {
            let rows = on_robot.par_chunks_mut(width).enumerate();
            let things = band.held.len() + band.shapes.len();
            rows.for_each_init(
                || (vec![f32::INFINITY; width], vec![None; things]),
                |(nearest, ahead), (v, row)| {
                    // The least depth, less as much as its thing may lie nearer, of a flagged
                    // reading within the band along each pixel's column. A flagged pixel without
                    // a reading counts for nothing: one at 0, below it or no number is passed
                    // over, and one at infinity lowers no least.
                    nearest.fill(f32::INFINITY);
                    for w in v.saturating_sub(pixels)..(v + pixels + 1).min(height) {
                        let flags = &band.flags[w * width..][..width];
                        let depths = &image.depth[w * width..][..width];
                        let column = nearest.iter_mut().zip(flags).zip(depths);
                        for ((least, &flag), &z) in column {
                            if flag && z > 0.0 {
                                *least = least.min(z - band.slack(z));
                            }
                        }
                    }
                    // Then the least of those within the band along the row: a reading no thing
                    // can lie nearer than by the margin is kept, and the rest are looked into.
                    for (u, own) in row.iter_mut().enumerate() {
                        if *own {
                            continue;
                        }
                        let Some(z) = image.reading(v * width + u) else {
                            continue;
                        };
                        let around =
                            &nearest[u.saturating_sub(pixels)..(u + pixels + 1).min(width)];
                        let least = around.iter().fold(f32::INFINITY, |least, &d| least.min(d));
                        *own = least < z - band.reach(z)
                            && band.takes(v * width + u, z, pixels, ahead);
                    }
                },
            );
        });
        Ok(self)
    }

    /// A ball around each sphere and each held object, in that order: the sphere itself, and for
    /// an object every point within the padding of it.
    fn balls(&self) -> impl Iterator<Item = Vec4> + '_ {
        let held = self.held.iter().map(|object| {
            let reach = match object.shape {
                Shape::Cuboid { half_extents } => half_extents.length(),
                Shape::Sphere { radius } => radius,
                Shape::Cylinder {
                    radius,
                    half_height,
                } => radius.hypot(half_height),
                Shape::Capsule {
                    radius,
                    half_length,
                } => radius + half_length,
                // No grid is held (`Held::check_on`).
                Shape::Sdf { .. } => 0.0,
            };
            object.pose.position.extend(reach + self.padding)
        });
        self.spheres.iter().copied().chain(held)
    }

    /// Whether `p`, a point of ball `k` of `balls`, is the robot's: every point of a sphere's is,
    /// and of an object's those within the padding of the object.
    fn holds(&self, k: usize, p: Vec3) -> bool {
        (k.checked_sub(self.spheres.len()))
            .is_none_or(|object| self.held[object].distance(p).value < self.padding)
    }

    /// Which points of `grid` are inside the robot, in one of the grown spheres or within the
    /// padding of what it holds, or reach into a shape the caller holds: a bit per point, x
    /// fastest, the first the lowest of the first word ([`set`] reads one). Each ball marks the
    /// points it holds among those of its box, a slab of the grid at a time, so the cost goes
    /// by the balls' volumes and not by the grid's points times the spheres: a robot fitted
    /// with several hundred costs a map's update what one of a few dozen does. A shape but a
    /// grid marks each row of its box in one run ([`shape_run`]), so it costs by the rows its
    /// box spans in the grid, not by their voxels. Both devices read these bits (`robot_word` in
    /// grids.wgsl).
    pub(crate) fn inside(&self, grid: &Layout) -> Vec<u32> {
        if self.shapes.is_empty() {
            self.inside_with::<false>(grid)
        } else {
            self.inside_with::<true>(grid)
        }
    }

    /// [`inside`](Self::inside), with the shapes' part compiled in for `SHAPES` alone: a mask
    /// of the robot only runs the code it ran before masks took shapes.
    fn inside_with<const SHAPES: bool>(&self, grid: &Layout) -> Vec<u32> {
        let [nx, ny, nz] = grid.dims.to_array().map(|d| d as usize);
        let (origin, voxel) = (grid.origin, grid.voxel);
        // The points along one axis within `reach` of `center`, and one more to either side: a
        // point's coordinate is rounded, and so are these.
        let span = |center: f32, reach: f32, origin: f32, n: usize| {
            let lo = ((center - reach - origin) / voxel).floor() - 1.0;
            let hi = ((center + reach - origin) / voxel).ceil() + 1.0;
            lo.max(0.0) as usize..(hi + 1.0).clamp(0.0, n as f32) as usize
        };
        let balls: Vec<Vec4> = self.balls().collect();
        // Each shape's box, and how far from a shape a point still reaches into it: half a
        // voxel's diagonal.
        let boxes: Vec<(Vec3, Vec3)> = if SHAPES {
            self.shapes.iter().map(Obstacle::corners).collect()
        } else {
            vec![]
        };
        let reach = 0.5 * 3f32.sqrt() * voxel;
        // Each slab's bits from its own first point on; none for a slab no ball reaches.
        let slabs: Vec<Vec<u32>> = (0..nz)
            .into_par_iter()
            .map(|z| {
                let height = origin.z + z as f32 * voxel;
                let mut bits = vec![];
                for (k, &ball) in balls.iter().enumerate() {
                    // The disc the slab cuts the ball in, and each row's chord of it.
                    let across = ball.w * ball.w - (height - ball.z).powi(2);
                    if across < 0.0 && (height - ball.z).abs() > ball.w + voxel {
                        continue;
                    }
                    bits.resize((nx * ny).div_ceil(32), 0);
                    let disc = across.max(0.0).sqrt();
                    for y in span(ball.y, disc, origin.y, ny) {
                        let along = across - (origin.y + y as f32 * voxel - ball.y).powi(2);
                        for x in span(ball.x, along.max(0.0).sqrt(), origin.x, nx) {
                            let n = x + nx * y;
                            if set(&bits, n) {
                                continue;
                            }
                            let p = grid.point(n + nx * ny * z);
                            let holds = (p - ball.truncate()).length_squared() < ball.w * ball.w
                                && self.holds(k, p);
                            bits[n / 32] |= u32::from(holds) << (n % 32);
                        }
                    }
                }
                let shapes = self.shapes.iter().zip(&boxes).filter(|_| SHAPES);
                for (shape, &(lo, hi)) in shapes {
                    if height < lo.z - reach || height > hi.z + reach {
                        continue;
                    }
                    let (middle, half) = (0.5 * (lo + hi), 0.5 * (hi - lo) + reach);
                    let rows = span(middle.y, half.y, origin.y, ny);
                    let columns = span(middle.x, half.x, origin.x, nx);
                    if rows.is_empty() || columns.is_empty() {
                        continue;
                    }
                    bits.resize((nx * ny).div_ceil(32), 0);
                    // Every shape but a grid is convex, and so is it grown: what reaches into it
                    // along a row is one run of voxels, found by a few tests.
                    let convex = match shape.shape {
                        Shape::Cuboid { .. }
                        | Shape::Sphere { .. }
                        | Shape::Cylinder { .. }
                        | Shape::Capsule { .. } => true,
                        Shape::Sdf { .. } => false,
                    };
                    let nearest = ((middle.x - origin.x) / voxel).round() as usize;
                    for y in rows {
                        let row = nx * y;
                        if convex {
                            let first = row + nx * ny * z;
                            let run =
                                shape_run(shape, grid, first, columns.clone(), nearest, reach);
                            if let Some(run) = run {
                                fill(&mut bits, row + run.start..row + run.end);
                            }
                            continue;
                        }
                        for x in columns.clone() {
                            let n = x + row;
                            if set(&bits, n) {
                                continue;
                            }
                            let inside = shape.distance(grid.point(n + nx * ny * z)).value <= reach;
                            bits[n / 32] |= u32::from(inside) << (n % 32);
                        }
                    }
                }
                bits
            })
            .collect();
        // Each slab's bits moved to where its points lie among the grid's.
        let mut inside = vec![0; grid.points().div_ceil(32)];
        for (z, bits) in slabs.iter().enumerate() {
            let (word, shift) = (z * nx * ny / 32, z * nx * ny % 32);
            for (k, &bits) in bits.iter().enumerate().filter(|(_, bits)| **bits != 0) {
                inside[word + k] |= bits << shift;
                if shift > 0 && bits >> (32 - shift) != 0 {
                    inside[word + k + 1] |= bits >> (32 - shift);
                }
            }
        }
        inside
    }
}

/// Whether bit `n` of `bits` is set, the first the lowest of the first word.
#[inline(always)]
pub(crate) fn set(bits: &[u32], n: usize) -> bool {
    bits[n / 32] >> (n % 32) & 1 == 1
}

/// The voxels among `columns` of a row of `grid` that reach into a convex `shape`, their distance
/// to it at most `reach`: one run, or none. The row's voxel `x` is point `first + x`; `nearest`
/// is the row's voxel nearest the shape's middle, the first tried.
///
/// The shape grown by `reach` is convex, so along the row its distance falls to its least and
/// then grows. Past a voxel farther than `reach`, it only grows on the side the distance's
/// gradient points along the row, so bisecting toward the other side finds a voxel of the run
/// in as many tests as the row's length has bits, or shows there is none; bisecting from that
/// voxel finds each end. An end is a voxel within `reach`, and the one past it, if among
/// `columns`, one beyond.
fn shape_run(
    shape: &Obstacle,
    grid: &Layout,
    first: usize,
    columns: Range<usize>,
    nearest: usize,
    reach: f32,
) -> Option<Range<usize>> {
    let distance = |x: usize| shape.distance(grid.point(first + x));
    let within = |x: usize| distance(x).value <= reach;
    let (mut lo, mut hi) = (columns.start, columns.end - 1);
    let mut x = nearest.clamp(lo, hi);
    let inside = loop {
        let d = distance(x);
        if d.value <= reach {
            break x;
        }
        if d.gradient.x > 0.0 && x > lo {
            hi = x - 1;
        } else if d.gradient.x < 0.0 && x < hi {
            lo = x + 1;
        } else {
            return None;
        }
        x = lo + (hi - lo) / 2;
    };
    let (mut from, mut to) = (columns.start, inside);
    while from < to {
        let middle = from + (to - from) / 2;
        if within(middle) {
            to = middle;
        } else {
            from = middle + 1;
        }
    }
    let start = from;
    let (mut from, mut to) = (inside, columns.end - 1);
    while from < to {
        let middle = to - (to - from) / 2;
        if within(middle) {
            from = middle;
        } else {
            to = middle - 1;
        }
    }
    Some(start..from + 1)
}

/// How far, relative to the sizes involved, rounding may move a reading's distance from a shape
/// against the bounds [`RobotMask::with_shapes`] takes: 4 √ε, ε a float's spacing at 1. A distance
/// is good to a few times ε at its coordinates, and a box's sides ([`Obstacle::bounds`]) come from
/// square roots of rounded values near zero, good to about √ε times its size.
const ROUNDING: f32 = 4.0 * 3.452_669_8e-4;

/// How near, relative to the size of the coordinates involved, a ray stepped along by a thing's
/// distance must come to the thing to be taken as entering it ([`RobotMask::with_band`]): 4 ε,
/// as a distance is good to a few times ε at its coordinates. A ray that enters comes that near
/// before it would cross the surface, and one that does not gains more than its position
/// rounds away by at each step, so it leaves the thing's box.
const STEP: f32 = 4.0 * f32::EPSILON;

/// The most steps a ray is carried along a thing's box by the thing's distance
/// ([`RobotMask::with_band`]). A ray that meets a face at an angle `a` comes nearer it by a
/// factor of `1 - sin a` a step: from a meter to a [`STEP`] takes 20 steps at 30 degrees, 70 at
/// 10 and 140 at 5, so one that has not arrived after this many meets the face at under about
/// 5 degrees or runs beside it.
const STEPS: usize = 128;

/// The least depth `image` reads: infinity where it reads none.
fn nearest_reading(image: &DepthImage) -> f32 {
    let rows = image.depth.par_chunks(image.width);
    let nearest = rows.map(|row| {
        let readings = row.iter().filter(|z| z.is_finite() && **z > 0.0);
        readings.fold(f32::INFINITY, |near, &z| near.min(z))
    });
    nearest.reduce(|| f32::INFINITY, f32::min)
}

/// The pixels of an image in which a reading may lie within the margin of a shape.
#[derive(Debug, PartialEq)]
struct Pixels {
    /// Those its box, grown by the margin, projects to.
    rows: Range<usize>,
    columns: Range<usize>,
    /// The depth from which a reading at any pixel may: infinity where none is that deep.
    deep: f32,
}

/// The pixels of `image` (made rigid) in which a reading may lie within the margin of `shape`, at
/// most `margin[0] + (margin[1] + margin[2] * z) * z` from it at its depth `z`
/// ([`RobotMask::with_shapes`]). `nearest` gives the least depth the image reads, asked for only
/// where the shape needs it.
///
/// A reading of the shape lies no deeper than the far end of the shape's box and its own reach,
/// which grows with its depth: the least depth `z` with `z = far + reach(z)`. It lies in the box
/// grown by the reach there, in the camera's view and no nearer than the nearest reading, so its
/// pixel is one that part of the grown box projects to: each face of the box is cut to the view
/// and to that depth, and the pixels its corners then project to bound the shape's, grown by a
/// pixel for rounding. A box behind the camera or beside its view has none. Where a margin grows
/// with the square of the depth there is a greater depth with `z = far + reach(z)`, past which
/// the reach outruns the depth again: a reading that deep may be the shape's at any pixel
/// (`deep`). Where there is no such depth at all, every pixel may read the shape.
fn shape_pixels(
    image: &DepthImage,
    shape: &Obstacle,
    margin: [f32; 3],
    nearest: &dyn Fn() -> f32,
) -> Pixels {
    let Intrinsics { fx, fy, cx, cy } = image.intrinsics;
    let (width, height) = (image.width, image.height());
    let to_camera = image.camera.rotation.inverse();
    let (lo, hi) = shape.corners();
    let far = (corners(lo, hi, to_camera, image.camera.position).iter())
        .fold(0f32, |far, c| far.max(c.z));
    let (a, b, c) = (margin[2], 1.0 - margin[1], far + margin[0]);
    let root = (b * b - 4.0 * a * c).sqrt();
    let grown = 2.0 * c / (b + root) - far;
    if !(grown >= 0.0 && grown.is_finite()) {
        return Pixels {
            rows: 0..height,
            columns: 0..width,
            deep: f32::INFINITY,
        };
    }
    // A reading near the greater depth may be the shape's by rounding: it is taken as past it.
    let deep = if a > 0.0 {
        (b + root) / (2.0 * a) * (1.0 - ROUNDING)
    } else {
        f32::INFINITY
    };
    let grown = corners(lo - grown, hi + grown, to_camera, image.camera.position);
    // The view, a pixel past the middles of the outer pixels, as planes `n . p + d >= 0` in the
    // camera's frame; and, where the box reaches the plane the camera stands in, no nearer than
    // the nearest reading.
    let (w, h) = (width as f32, height as f32);
    let sides = [
        Vec4::new(fx, 0.0, cx + 1.0, 0.0),
        Vec4::new(-fx, 0.0, w - cx, 0.0),
        Vec4::new(0.0, fy, cy + 1.0, 0.0),
        Vec4::new(0.0, -fy, h - cy, 0.0),
    ];
    // A box wholly in view projects within its corners, another within those of its faces cut
    // to the view.
    let in_view = |p: &Vec3| p.z > 0.0 && sides.iter().all(|s| s.truncate().dot(*p) + s.w >= 0.0);
    let mut seen = vec![];
    if grown.iter().all(in_view) {
        seen.extend(grown);
    } else {
        let nearest = grown.iter().any(|c| c.z <= 0.0).then(nearest);
        for face in 0..6 {
            // The face's corners in order around it.
            let (axis, end) = (face / 2, face % 2);
            let (next, last) = ((axis + 1) % 3, (axis + 2) % 3);
            let around =
                [(0, 0), (1, 0), (1, 1), (0, 1)].map(|(i, j)| end << axis | i << next | j << last);
            let mut polygon: Vec<Vec3> = around.iter().map(|&c| grown[c]).collect();
            if let Some(nearest) = nearest {
                polygon = clipped(&polygon, Vec4::new(0.0, 0.0, 1.0, -nearest));
            }
            for side in sides {
                polygon = clipped(&polygon, side);
            }
            seen.extend(polygon);
        }
    }
    let (mut from, mut to) = (Vec2::INFINITY, Vec2::NEG_INFINITY);
    for p in seen {
        let at = Vec2::new(fx * p.x / p.z + cx, fy * p.y / p.z + cy);
        (from, to) = (from.min(at), to.max(at));
    }
    let (from, to) = (
        (from.floor() - 1.0).max(Vec2::ZERO).min(Vec2::new(w, h)),
        (to.ceil() + 2.0).min(Vec2::new(w, h)).max(Vec2::ZERO),
    );
    let (from, to) = (from.as_usizevec2(), to.as_usizevec2());
    Pixels {
        rows: from.y..to.y,
        columns: from.x..to.x,
        deep,
    }
}

/// The part of the convex `polygon` on the side of `plane` where `n . p + d >= 0`, its corners in
/// order (Sutherland and Hodgman's clipping); none where it lies wholly on the other side.
fn clipped(polygon: &[Vec3], plane: Vec4) -> Vec<Vec3> {
    let side = |p: Vec3| plane.truncate().dot(p) + plane.w;
    let mut kept = vec![];
    for (k, &p) in polygon.iter().enumerate() {
        let q = polygon[(k + 1) % polygon.len()];
        let (at_p, at_q) = (side(p), side(q));
        if at_p >= 0.0 {
            kept.push(p);
        }
        if (at_p >= 0.0) != (at_q >= 0.0) {
            kept.push(p + (q - p) * (at_p / (at_p - at_q)));
        }
    }
    kept
}

/// `shape`'s distance from `p`, as [`Obstacle::distance`] measures it, with the shape's rotation
/// turned into a matrix (`frame`, [`world::frame`]) once rather than at every point.
#[inline(always)]
fn turned_distance(shape: &Obstacle, frame: Mat3, p: Vec3) -> f32 {
    let center = shape.pose.position;
    match shape.shape {
        Shape::Cuboid { half_extents } => world::box_distance(frame, center, half_extents, p).0,
        Shape::Sphere { radius } => world::sphere_distance(center, radius, p).0,
        Shape::Cylinder {
            radius,
            half_height,
        } => world::cylinder_distance(frame, center, radius, half_height, p).0,
        Shape::Capsule {
            radius,
            half_length,
        } => world::capsule_distance(frame, center, radius, half_length, p).0,
        Shape::Sdf { ref grid } => world::sdf_distance(frame, center, grid, p).0,
    }
}

/// Sets bits `run` of `bits`, as [`set`] reads them, a word at a time.
fn fill(bits: &mut [u32], run: Range<usize>) {
    let (first, last) = (run.start / 32, (run.end - 1) / 32);
    let head = u32::MAX << (run.start % 32);
    let tail = u32::MAX >> (31 - (run.end - 1) % 32);
    if first == last {
        bits[first] |= head & tail;
    } else {
        bits[first] |= head;
        bits[first + 1..last].fill(u32::MAX);
        bits[last] |= tail;
    }
}

/// What a depth image says about a point.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Seen {
    /// Outside the image, or along a pixel without a reading.
    Unseen,
    /// In front of a reading, in front of the robot along a pixel that sees it, or inside the
    /// robot.
    Free,
    /// At a reading, within half a voxel.
    Surface,
    /// Behind a reading, within the band ([`Occlusion::Band`]) past the half voxel.
    Near,
    /// Behind a reading, past the band.
    Hidden,
    /// At or behind the robot, along a pixel that sees it.
    Shadow,
}

/// The points of a grid: `dims` per axis, `voxel` apart, from `origin`, x fastest.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Layout {
    pub(crate) dims: UVec3,
    pub(crate) origin: Vec3,
    pub(crate) voxel: f32,
}

impl Layout {
    pub(crate) fn points(&self) -> usize {
        self.dims.element_product() as usize
    }

    /// The squared diagonal, in voxels: the largest squared distance between two points.
    pub(crate) fn diagonal(&self) -> u32 {
        (self.dims - 1).length_squared()
    }

    fn point(&self, n: usize) -> Vec3 {
        point(self.dims, self.origin, self.voxel, n as u32)
    }

    fn nearest(&self, p: Vec3) -> usize {
        nearest(self.dims, self.origin, self.voxel, p)
    }

    /// The points from the last before `lo` to the first after `hi` along each axis, as the
    /// indices of the first and the last: those that can lie in a box with these corners. None
    /// where the box lies off the grid.
    fn among(&self, lo: Vec3, hi: Vec3) -> Option<(UVec3, UVec3)> {
        let index = |p: Vec3| (p - self.origin) / self.voxel;
        let from = index(lo).floor().max(Vec3::ZERO);
        let to = index(hi).ceil().min((self.dims - 1).as_vec3());
        (from.cmple(to).all()).then(|| (from.as_uvec3(), to.as_uvec3()))
    }

    /// The index of the point `x`, `y`, `z` points along the axes.
    fn index(&self, at: UVec3) -> usize {
        (at.x + self.dims.x * (at.y + self.dims.y * at.z)) as usize
    }

    /// Whether `p` lies within half a voxel of the points.
    fn contains(&self, p: Vec3) -> bool {
        let half = 0.5 * self.voxel;
        p.cmpge(self.origin - half).all()
            && p.cmplt(self.origin + (self.dims - 1).as_vec3() * self.voxel + half)
                .all()
    }
}

/// Where a grid's occupancy comes from.
pub(crate) enum Occupancy<'source> {
    /// One flag per point.
    Given(&'source [bool]),
    /// A depth image, as [`SdfGrid::from_depth`] reads it.
    Seen {
        image: &'source DepthImage<'source>,
        robot: Option<&'source RobotMask>,
        behind: Occlusion,
    },
}

/// The stored value of a point `n` squared voxels from the nearest point of the other kind, for
/// every `n` up to `max`: a free point's in the low half of each word, an occupied point's in the
/// high half. Free points are at least `sqrt(n) - sqrt(3) / 2` voxels from the nearest occupied
/// cube; occupied points at most `sqrt(n) - 1 / 2` deep. Both bounds are then lowered by half a
/// voxel diagonal and rounded down to half floats (see the module documentation).
pub(crate) fn finishing_table(voxel: f32, max: u32) -> Vec<u32> {
    let (half_diagonal, shift) = (3f64.sqrt() / 2.0, voxel * 3f32.sqrt() / 2.0);
    (0..=max)
        .into_par_iter()
        .map(|n| {
            let d = f64::from(n).sqrt();
            let free = at_most(voxel * (d - half_diagonal) as f32 - shift).to_bits();
            let occupied = at_most(voxel * (0.5 - d) as f32 - shift).to_bits();
            u32::from(free) | u32::from(occupied) << 16
        })
        .collect()
}

/// Why a grid whose points are all of one kind, as its first, has no distances.
pub(crate) fn one_kind(first_occupied: bool) -> Error {
    match first_occupied {
        true => input!("every voxel is occupied; increase the padding"),
        false => input!("no voxel is occupied"),
    }
}

/// Each point's stored value from its occupancy and squared distance (`finish` in grids.wgsl).
pub(crate) fn finish(grid: &Layout, occupied: &[bool], squared: &[u32]) -> Result<Vec<u16>> {
    if squared[0] == FAR {
        return Err(one_kind(occupied[0]));
    }
    let table = finishing_table(grid.voxel, grid.diagonal());
    Ok(occupied
        .par_iter()
        .zip(squared)
        .map(|(&o, &n)| (table[n as usize] >> (16 * u32::from(o))) as u16)
        .collect())
}

/// Each point's occupancy as [`SdfGrid::from_depth`] decides it. `depth_occupancy` and
/// `depth_hits` in grids.wgsl mirror it.
pub(crate) fn depth_occupancy(
    grid: &Layout,
    image: &DepthImage,
    robot: Option<&RobotMask>,
    behind: Occlusion,
) -> Vec<bool> {
    // Select the band's and robot mask's checks once, outside the loop over grid points.
    let mut occupied = match (behind, robot.is_some()) {
        (Occlusion::Band(band), true) => classified::<true, true>(grid, image, robot, behind, band),
        (Occlusion::Band(band), false) => {
            classified::<true, false>(grid, image, robot, behind, band)
        }
        (_, true) => classified::<false, true>(grid, image, robot, behind, 0.0),
        (_, false) => classified::<false, false>(grid, image, robot, behind, 0.0),
    };
    // Dense images resolve surfaces finer than voxels project; their points are solid too.
    for n in hits(image, |i| hit(grid, image, robot, i)) {
        occupied[n] = true;
    }
    occupied
}

/// Each point's occupancy by how the image classifies it.
fn classified<const BAND: bool, const MASK: bool>(
    grid: &Layout,
    image: &DepthImage,
    robot: Option<&RobotMask>,
    behind: Occlusion,
    band: f32,
) -> Vec<bool> {
    let inside = robot
        .filter(|_| MASK)
        .map_or_else(Vec::new, |r| r.inside(grid));
    (0..grid.points())
        .into_par_iter()
        .map(|n| {
            let inside = MASK && set(&inside, n);
            match image.classify::<BAND, MASK>(robot, inside, grid.point(n), grid.voxel, band) {
                Seen::Surface | Seen::Near => true,
                Seen::Hidden => !BAND && behind != Occlusion::Free,
                Seen::Shadow => behind == Occlusion::Occupied,
                Seen::Free | Seen::Unseen => false,
            }
        })
        .collect()
}

/// The grid point holding each reading of `image` that `keep` keeps, as [`hit`] and
/// [`hit_inside`] give it.
fn hits(image: &DepthImage, keep: impl Fn(usize) -> Option<usize> + Send + Sync) -> Vec<usize> {
    (0..image.depth.len())
        .into_par_iter()
        .filter_map(keep)
        .collect()
}

/// Fuses one image into a map's log-odds as [`OccupancyMap::integrate`] describes. `depth_hits`
/// and `map_update` in grids.wgsl mirror it, visiting every voxel; here only the voxels a change
/// can reach are visited ([`integrated`]).
pub(crate) fn integrate(
    grid: &Layout,
    log_odds: &mut [i8],
    image: &DepthImage,
    robot: Option<&RobotMask>,
    weighing: Weighing,
) {
    // The voxels holding a reading, a bit each, laid out as `RobotMask::inside` lays its bits.
    let mut hit = vec![0u32; grid.points().div_ceil(32)];
    for n in hits(image, |i| hit_inside(grid, image, robot, i)) {
        hit[n / 32] |= 1 << (n % 32);
    }
    match (robot.is_some(), weighing) {
        (true, Weighing::Evidence) => integrated::<true, false>(grid, log_odds, image, robot, &hit),
        (false, Weighing::Evidence) => {
            integrated::<false, false>(grid, log_odds, image, robot, &hit);
        }
        (true, Weighing::Latest) => integrated::<true, true>(grid, log_odds, image, robot, &hit),
        (false, Weighing::Latest) => integrated::<false, true>(grid, log_odds, image, robot, &hit),
    }
}

/// Updates the map with one image's classification, with masking and the weighing
/// ([`Weighing::Latest`] if `LATEST`) selected before the voxel loop.
///
/// A voxel whose middle does not project into the image is unseen, and changes only if it holds
/// a reading (`hit`; a reading at the image's border can land in a voxel whose middle projects
/// just past it) or, with a mask, lies inside the robot or a shape the mask holds, which is free
/// seen or not. So each row of voxels, x fastest, is updated over the span its middles may
/// project in ([`span`]), and past it only at the voxels those bits name: a fuse's cost follows
/// the view, not the map's size.
fn integrated<const MASK: bool, const LATEST: bool>(
    grid: &Layout,
    log_odds: &mut [i8],
    image: &DepthImage,
    robot: Option<&RobotMask>,
    hit: &[u32],
) {
    let inside = robot
        .filter(|_| MASK)
        .map_or_else(Vec::new, |r| r.inside(grid));
    let flags = [&inside[..], hit];
    let (planes, nx) = (view(image, grid), grid.dims.x as usize);
    let camera = image.camera.position;
    let top = grid.origin + (grid.dims - 1).as_vec3() * grid.voxel;
    let mut corners = (0..8).map(|i| {
        let pick = BVec3::new(i & 1 != 0, i & 2 != 0, i & 4 != 0);
        Vec3::select(pick, top, grid.origin) - camera
    });
    // A map wholly in view is taken in whole rows: never fewer voxels than `span`, the same map.
    let whole = corners.all(|c| planes.iter().all(|p| p.truncate().dot(c) + p.w >= 0.0));
    // Rows go to the threads a few at a time, at most 4,096 voxels' worth, as the view makes
    // their costs uneven: in rayon's own pieces, a few per thread until one is taken from
    // another, a fuse took 5% to 7% longer on the M4 Pro's 14 threads, and pieces of 570 to
    // 18,700 voxels fused alike.
    let rows = (log_odds.par_chunks_mut(nx).enumerate()).with_max_len((4096 / nx).max(1));
    rows.for_each(|(r, row)| {
        let seen = if whole {
            0..nx
        } else {
            span(&planes, camera, grid, r)
        };
        let first = r * nx;
        let start = seen.start;
        for (x, l) in row[seen.clone()].iter_mut().enumerate() {
            update::<MASK, LATEST>(grid, image, robot, flags, first + start + x, l);
        }
        let past = [first..first + seen.start, first + seen.end..first + nx];
        for range in past {
            flagged(hit, &inside, range, |n| {
                update::<MASK, LATEST>(grid, image, robot, flags, n, &mut row[n - first]);
            });
        }
    });
}

/// Voxel `n`'s log-odds `l` after one image, as [`integrated`] takes it: `inside` holds the
/// mask's bits (none without one) and `hit` the voxels holding a reading. Kept in line at both
/// of its calls: out of line, a fuse into a map wholly in view retired 5% more instructions on
/// the M4 Pro.
#[inline(always)]
fn update<const MASK: bool, const LATEST: bool>(
    grid: &Layout,
    image: &DepthImage,
    robot: Option<&RobotMask>,
    [inside, hit]: [&[u32]; 2],
    n: usize,
    l: &mut i8,
) {
    let seen = if MASK {
        image.classify::<false, true>(robot, set(inside, n), grid.point(n), grid.voxel, 0.0)
    } else {
        image.sees::<false, false>(None, grid.point(n), grid.voxel, 0.0)
    };
    // Constants in place: chosen into locals, they compiled the copy that weighs evidence to
    // other instructions.
    let step = match seen {
        _ if set(hit, n) => const { if LATEST { LATEST_HIT } else { HIT } },
        Seen::Surface => const { if LATEST { LATEST_HIT } else { HIT } },
        Seen::Free => const { if LATEST { LATEST_MISS } else { MISS } },
        // Only the robot hides it: noted, until an image observes it or another surface hides it.
        Seen::Shadow => {
            if *l == UNOBSERVED {
                *l = SHADOWED;
            }
            return;
        }
        Seen::Hidden => {
            if *l == UNOBSERVED || *l == SHADOWED {
                *l = OCCLUDED;
            }
            return;
        }
        Seen::Near | Seen::Unseen => return,
    };
    let from = if *l == UNOBSERVED || *l == SHADOWED || *l == OCCLUDED {
        0
    } else {
        *l
    };
    // One image's step from either clamp passes the other, past what a byte holds.
    let to = match LATEST {
        true => from.saturating_add(step),
        false => from + step,
    };
    *l = to.clamp(CLAMP.0, CLAMP.1);
}

/// The five half-spaces a voxel's middle lies in where it projects into `image`
/// ([`DepthImage::project`]), in the frame of `grid`: per plane, its normal (xyz) and how far it
/// is moved out (w), a point `p` lying in it where `normal · (p - camera) + w >= 0`. In the
/// camera's frame, a point `c` projects where `c.z > 0` and its pixel `floor(fx c.x / c.z + cx +
/// 0.5)` lies in `0..width`, likewise rows; multiplied through by `c.z`, each bound is linear in
/// `c`. Each is moved out by its normal's length, or 1 where that is less, times a distance of a
/// ten-thousandth of the largest coordinate among the grid's corners and the camera's position,
/// at least 0.1 mm. A float carries a number to a part in ten million, so the distance is a
/// thousand times what rounding moves a point, in `project` or here, and the bound moves by that
/// times the normal's length. `project` also rounds its pixel, `cx` and 0.5 added to it, by a
/// part in ten million of the normal's length and a pixel, which moves the bound by that times
/// `c.z`: hundreds of times less than the margin, which the floor of 1 keeps where a focal length
/// far under a pixel makes the normal short. The voxels the margin takes in can only be unseen.
fn view(image: &DepthImage, grid: &Layout) -> [Vec4; 5] {
    let Intrinsics { fx, fy, cx, cy } = image.intrinsics;
    let (width, height) = (image.width as f32, image.height() as f32);
    let camera = image.camera;
    let top = grid.origin + (grid.dims - 1).as_vec3() * grid.voxel;
    let largest = [grid.origin, top, camera.position]
        .map(|p| p.abs().max_element())
        .into_iter()
        .fold(0.0, f32::max);
    let distance = (1e-4 * largest).max(1e-4);
    let rotation = camera.rotation;
    [
        moved_out(Vec3::Z, rotation, distance),
        moved_out(Vec3::new(fx, 0.0, cx + 0.5), rotation, distance),
        moved_out(Vec3::new(-fx, 0.0, width - cx - 0.5), rotation, distance),
        moved_out(Vec3::new(0.0, fy, cy + 0.5), rotation, distance),
        moved_out(Vec3::new(0.0, -fy, height - cy - 0.5), rotation, distance),
    ]
}

/// The voxels of row `r` of `grid` (those with `x + dims.x * r` as index, x from 0) whose middles
/// may lie in every half-space of `planes` ([`view`]), as the camera at `camera` sees them, its
/// ends rounded outward: empty where the row misses the view.
fn span(planes: &[Vec4; 5], camera: Vec3, grid: &Layout, r: usize) -> Range<usize> {
    let (nx, ny) = (grid.dims.x, grid.dims.y as usize);
    let (y, z) = ((r % ny) as u32, (r / ny) as u32);
    let first = grid.origin + UVec3::new(0, y, z).as_vec3() * grid.voxel - camera;
    let last = (nx - 1) as f32;
    let (mut from, mut to) = (0.0, last);
    for plane in planes {
        // The plane at the row's voxel x: `at + x * step`, in it where at least 0.
        let (at, step) = (plane.truncate().dot(first) + plane.w, plane.x * grid.voxel);
        if step > 0.0 {
            from = f32::max(from, -at / step);
        } else if step < 0.0 {
            to = f32::min(to, -at / step);
        } else if at < 0.0 {
            return 0..0;
        }
    }
    let (from, to) = (from.floor(), to.ceil());
    if from > to {
        return 0..0;
    }
    from as usize..to as usize + 1
}

/// Calls `visit` with each voxel of `voxels` whose bit is set in `hit` or in `inside` (empty
/// without a mask), in order.
fn flagged(hit: &[u32], inside: &[u32], voxels: Range<usize>, mut visit: impl FnMut(usize)) {
    if voxels.is_empty() {
        return;
    }
    let (first, last) = (voxels.start / 32, (voxels.end - 1) / 32);
    for (word, &hits) in (first..).zip(&hit[first..=last]) {
        // The word's bits from the range's start to its end.
        let (from, to) = (
            voxels.start.max(32 * word) - 32 * word,
            voxels.end.min(32 * word + 32) - 32 * word,
        );
        let within = (u32::MAX << from) & (u32::MAX >> (32 - to));
        let mut bits = (hits | inside.get(word).copied().unwrap_or(0)) & within;
        while bits != 0 {
            visit(32 * word + bits.trailing_zeros() as usize);
            bits &= bits - 1;
        }
    }
}

/// Signed distances (meters, negative inside) on a regular grid in its own frame: `dims` points
/// per axis, `voxel` apart, starting at `origin`, stored as half floats with x varying fastest.
///
/// Between points, distances are interpolated trilinearly. Outside the grid's box, the distance
/// is the value at the nearest point of the box plus the distance to that point. Collision checks
/// stay exact there as long as the box reaches at least `margin + largest sphere radius` beyond
/// every surface it holds ([`SdfOptions::padding`]): both the grid and the true distance then
/// report clearance beyond the margin.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "GridParts")]
pub struct SdfGrid {
    pub(crate) dims: [u32; 3],
    pub(crate) voxel: f32,
    pub(crate) origin: Vec3,
    pub(crate) values: Vec<u16>,
    /// The least value on the faces of the grid's box: a point outside the box is at least this
    /// plus its distance to the box away, which rules the grid out for links far from it.
    #[serde(skip)]
    pub(crate) least_on_faces: f32,
}

/// A grid as serialized, checked like [`SdfGrid::try_new`] before it becomes one.
#[derive(Deserialize)]
struct GridParts {
    dims: [u32; 3],
    voxel: f32,
    origin: Vec3,
    values: Vec<u16>,
}

impl TryFrom<GridParts> for SdfGrid {
    type Error = Error;

    fn try_from(p: GridParts) -> Result<Self> {
        SdfGrid::checked(p.dims, p.voxel, p.origin, p.values)
    }
}

impl SdfGrid {
    /// A grid holding `distances` at `dims` points (`dims[0] * dims[1] * dims[2]` values, x
    /// fastest), rounded to the nearest half float: no conservative offset is applied.
    pub fn try_new(dims: [u32; 3], voxel: f32, origin: Vec3, distances: &[f32]) -> Result<Self> {
        let values = distances
            .iter()
            .map(|&d| flush(f16::from_f32(d)).to_bits())
            .collect();
        Self::checked(dims, voxel, origin, values)
    }

    /// The grid of `values` (half floats, x fastest), if it can be sampled.
    fn checked(dims: [u32; 3], voxel: f32, origin: Vec3, values: Vec<u16>) -> Result<Self> {
        let mut grid = Self {
            dims,
            voxel,
            origin,
            values,
            least_on_faces: 0.0,
        };
        grid.check()?;
        let [nx, ny, nz] = dims;
        let mut least = f32::INFINITY;
        for z in 0..nz {
            for y in 0..ny {
                let row = nx * (y + ny * z);
                let whole = z == 0 || z == nz - 1 || y == 0 || y == ny - 1;
                let step = if whole { 1 } else { nx - 1 };
                for x in (0..nx).step_by(step as usize) {
                    least = least.min(grid.value(row + x));
                }
            }
        }
        grid.least_on_faces = least;
        Ok(grid)
    }

    /// What a value outside the grid's box is at least, less the distance to the box: the least
    /// on its faces where that is negative, and a hair for the rounding of the checks that rely
    /// on it.
    pub(crate) fn sunk(&self) -> f32 {
        self.least_on_faces.min(0.0) - 1e-5
    }

    /// Half the extent of the grid's box, whose centre is `origin` plus this.
    pub(crate) fn half_extent(&self) -> Vec3 {
        (UVec3::from(self.dims) - 1).as_vec3() * (0.5 * self.voxel)
    }

    /// Why this grid cannot be sampled, if it cannot: the rules of [`SdfGrid::try_new`].
    pub(crate) fn check(&self) -> Result<()> {
        let (dims, voxel) = (self.dims, self.voxel);
        ensure_input!(
            dims.iter().all(|&d| d >= 2),
            "a grid needs at least 2 points per axis, got {dims:?}"
        );
        ensure_input!(
            voxel.is_finite() && voxel > 0.0,
            "the voxel size must be positive, got {voxel}"
        );
        ensure_input!(self.origin.is_finite(), "the grid origin must be finite");
        let count = dims.iter().map(|&d| u64::from(d)).product::<u64>();
        ensure_input!(
            count <= MAX_POINTS,
            "{dims:?} is {count} points, more than {MAX_POINTS}; use larger voxels"
        );
        ensure_input!(
            self.values.len() as u64 == count,
            "{dims:?} needs {count} distances, got {}",
            self.values.len()
        );
        let bad = self
            .values
            .iter()
            .map(|&v| f16::from_bits(v))
            .find(|h| !h.is_finite() || subnormal(*h));
        ensure_input!(
            bad.is_none(),
            "distance {bad:?} is not finite or is subnormal"
        );
        Ok(())
    }

    /// The distance field of a closed triangle mesh, in the mesh's frame: of the solid its surface
    /// winds around. A mesh of several closed shells that face the same way is their union where
    /// they overlap, and a shell facing in, inside one facing out, is a cavity; a mesh is the
    /// same solid whichever way it faces as a whole, and a shell that crosses itself is solid
    /// wherever it encloses space. Where two shells that face opposite ways overlap, the overlap
    /// reads free. Distances are to the nearest face, also inside a solid of several shells,
    /// where a face buried in another shell makes the depth read less than it is. Meshes that
    /// are open or not manifold have no inside and are refused.
    pub fn from_mesh(vertices: &[Vec3], triangles: &[[u32; 3]], o: &SdfOptions) -> Result<Self> {
        use parry3d::query::PointQuery;

        ensure_input!(!triangles.is_empty(), "the mesh has no triangles");
        ensure_input!(
            triangles
                .iter()
                .flatten()
                .all(|&i| (i as usize) < vertices.len()),
            "a triangle refers to a vertex past the {} given",
            vertices.len()
        );
        ensure_input!(
            vertices.iter().all(|v| v.is_finite()),
            "mesh vertices must be finite"
        );
        // The side does not depend on which way the mesh faces; the nearest face's point does, in
        // its last bit, so the mesh is turned to face out as a whole.
        let mut mesh = TriMesh {
            vertices: vertices.to_vec(),
            triangles: triangles.to_vec(),
        };
        mesh.orient_outward();
        let flags = TriMeshFlags::HALF_EDGE_TOPOLOGY
            | TriMeshFlags::MERGE_DUPLICATE_VERTICES
            | TriMeshFlags::DELETE_DEGENERATE_TRIANGLES;
        // `with_flags` drops topology errors, so the flags are set separately.
        let mut solid = ParryMesh::new(mesh.vertices, mesh.triangles).map_err(|e| input!("{e}"))?;
        solid
            .set_flags(flags)
            .map_err(|e| input!("the mesh is not a manifold surface: {e}"))?;
        let topology = solid.topology().expect("set_flags computed the topology");
        let open = topology
            .half_edges
            .iter()
            .filter(|h| h.twin == u32::MAX)
            .count();
        ensure_input!(
            open == 0,
            "the mesh is not closed ({open} edges border a single triangle), so it has no inside"
        );
        let (lo, hi) = bounds(vertices);
        let Layout { dims, origin, .. } = layout(lo, hi, o)?;
        // The grid's coordinates along each axis, as `point` computes them.
        let along = |axis: usize| -> Vec<f32> {
            let points = 0..dims[axis];
            points.map(|i| origin[axis] + i as f32 * o.voxel).collect()
        };
        let crossings = Crossings::new(
            vertices,
            triangles,
            &along(1),
            &along(2),
            /* parallel */ true,
        );
        let xs = along(0);
        let mut distances = vec![0.0; dims.element_product() as usize];
        let rows = distances.par_chunks_mut(dims.x as usize).enumerate();
        rows.for_each(|(row, distances)| {
            // The nearest face gives the distance and the winding number the side: the face's
            // own normal says which side only for one shell that does not cross itself.
            let points = (row as u32 * dims.x..).zip(crossings.numbers(row, &xs));
            for (d, (n, winding)) in distances.iter_mut().zip(points) {
                let p = point(dims, origin, o.voxel, n);
                let proj = solid.project_local_point(p, /* solid */ false);
                let nearest = (p - proj.point).length();
                *d = if winding == 0 { nearest } else { -nearest };
            }
        });
        Self::conservative(dims, o.voxel, origin, distances)
    }

    /// A distance grid for the convex hull of `vertices`, as MuJoCo collides meshes: negative
    /// inside the hull, erring toward collision as [`SdfGrid::from_mesh`] does. Refuses non-finite
    /// vertices or points with no 3D convex hull.
    pub fn from_convex_hull(vertices: &[Vec3], o: &SdfOptions) -> Result<Self> {
        ensure_input!(
            vertices.len() >= 4,
            "a convex hull needs at least 4 vertices, got {}",
            vertices.len()
        );
        ensure_input!(
            vertices.iter().all(|v| v.is_finite()),
            "mesh vertices must be finite"
        );
        let (verts, tris) = parry3d::transformation::try_convex_hull(vertices)
            .map_err(|e| input!("no convex hull: {e}"))?;
        let (lo, hi) = bounds(&verts);
        let extent = f64::from((hi - lo).max_element());
        let volume = tris
            .iter()
            .map(|&[a, b, c]| {
                verts[a as usize].as_dvec3().dot(
                    verts[b as usize]
                        .as_dvec3()
                        .cross(verts[c as usize].as_dvec3()),
                )
            })
            .sum::<f64>()
            .abs()
            / 6.0;
        ensure_input!(
            extent > 0.0 && volume > 1e-9 * extent * extent * extent,
            "vertices are degenerate or coplanar (no 3D convex hull)"
        );
        Self::from_mesh(&verts, &tris, o)
    }

    /// The distance field of surface points, such as a point cloud. Voxels holding a point are
    /// solid; the inside of a closed surface reads as free beyond its shell of voxels.
    pub fn from_points(device: &Device, points: &[Vec3], o: &SdfOptions) -> Result<Self> {
        ensure_input!(!points.is_empty(), "no points");
        ensure_input!(
            points.iter().all(|p| p.is_finite()),
            "points must be finite"
        );
        let (lo, hi) = bounds(points);
        let grid = layout(lo, hi, o)?;
        let mut occupied = vec![false; grid.points()];
        for &p in points {
            occupied[grid.nearest(p)] = true;
        }
        Self::from_occupancy(device, &grid, &occupied)
    }

    /// The distance field seen in one depth image. The grid spans the observed points plus the
    /// padding.
    ///
    /// Unobserved space follows one rule: space outside the image and along pixels without a
    /// reading is free, and space behind observed surfaces is what `behind` says. Each voxel is
    /// classified by projecting its center into the image, so coarse sensors such as 8x8
    /// time-of-flight arrays give solid surfaces, not scattered points. With a [`RobotMask`],
    /// the readings it marks as the robot's are not obstacles: space in front of them and the
    /// space the robot fills are free, and space behind them is what `behind` says.
    pub fn from_depth(
        device: &Device,
        image: &DepthImage,
        robot: Option<&RobotMask>,
        behind: Occlusion,
        o: &SdfOptions,
    ) -> Result<Self> {
        image.check_with(robot)?;
        behind.check()?;
        let image = &image.rigid();
        let (lo, hi) = (0..image.depth.len())
            .into_par_iter()
            .filter_map(|i| image.point(i, robot))
            .fold(
                || (Vec3::INFINITY, Vec3::NEG_INFINITY),
                |(lo, hi), p| (lo.min(p), hi.max(p)),
            )
            .reduce(
                || (Vec3::INFINITY, Vec3::NEG_INFINITY),
                |(a, b), (c, d)| (a.min(c), b.max(d)),
            );
        ensure_input!(
            lo.cmple(hi).all(),
            "the depth image has no readings but those the mask leaves out"
        );
        let grid = layout(lo, hi, o)?;
        let values = device.grid_values(
            &grid,
            Occupancy::Seen {
                image,
                robot,
                behind,
            },
        )?;
        Self::from_values(&grid, values)
    }

    /// Grid points along x, y and z.
    #[must_use]
    pub fn dims(&self) -> [u32; 3] {
        self.dims
    }

    /// Meters between neighbouring grid points.
    #[must_use]
    pub fn voxel(&self) -> f32 {
        self.voxel
    }

    /// The grid's first point, its box's lower corner, in its frame.
    #[must_use]
    pub fn lower_corner(&self) -> Vec3 {
        self.origin
    }

    /// The grid's last point, its box's upper corner, in its frame.
    #[must_use]
    pub fn upper_corner(&self) -> Vec3 {
        self.origin + (UVec3::from(self.dims) - 1).as_vec3() * self.voxel
    }

    /// Signed distance at `p` (in the grid's frame), and its gradient.
    #[must_use]
    pub fn distance(&self, p: Vec3) -> Distance {
        let (value, gradient) = grid_distance(self, p);
        Distance { value, gradient }
    }

    #[inline]
    fn value(&self, n: u32) -> f32 {
        f16::from_bits(self.values[n as usize]).to_f32()
    }

    /// Exact distances lowered by half a voxel diagonal (see the module documentation), each
    /// rounded down to a half float so the stored value never exceeds it.
    fn conservative(dims: UVec3, voxel: f32, origin: Vec3, distances: Vec<f32>) -> Result<Self> {
        let shift = voxel * 3f32.sqrt() / 2.0;
        let values = distances
            .iter()
            .map(|&d| at_most(d - shift).to_bits())
            .collect();
        Self::checked(dims.into(), voxel, origin, values)
    }

    /// Signed distances to the occupied voxels as solid cubes, from their centers' distances.
    /// A free point is at least `d - sqrt(3) / 2` voxels from the nearest cube when its center is
    /// `d` away; an occupied point is at most `d - 1 / 2` deep when the nearest free center is `d`
    /// away. Both bounds keep each value at or below the true distance.
    fn from_occupancy(device: &Device, grid: &Layout, occupied: &[bool]) -> Result<Self> {
        Self::from_values(grid, device.grid_values(grid, Occupancy::Given(occupied))?)
    }

    fn from_values(grid: &Layout, values: Vec<u16>) -> Result<Self> {
        Self::checked(grid.dims.into(), grid.voxel, grid.origin, values)
    }
}

fn subnormal(h: f16) -> bool {
    h.classify() == FpCategory::Subnormal
}

/// GPUs may flush subnormal halves to zero; storing them as zero keeps devices equal.
fn flush(h: f16) -> f16 {
    if subnormal(h) { f16::ZERO } else { h }
}

/// The largest half float that is not subnormal and not above `d` (infinite when `d` overflows).
fn at_most(d: f32) -> f16 {
    let mut h = f16::from_f32(d);
    if h.to_f32() > d {
        h = match h.to_bits() {
            0x0000 | 0x8000 => f16::from_bits(0x8001),
            bits if h.is_sign_negative() => f16::from_bits(bits + 1),
            bits => f16::from_bits(bits - 1),
        };
    }
    match subnormal(h) {
        true if h.is_sign_negative() => -f16::MIN_POSITIVE,
        true => f16::ZERO,
        false => h,
    }
}

/// Must stay in sync with `grid_distance` in kernels.wgsl.
// In line: left to the compiler, the `latency` example's CPU IK among tabletops and a distance grid
// took 2% to 2.5% longer on a Ryzen AI Max+ 395 at one codegen unit, where IK without a grid moved
// 1% to 2%, and 0.4% at sixteen; unmeasured on Apple silicon.
#[inline(always)]
pub(crate) fn grid_distance(g: &SdfGrid, p: Vec3) -> (f32, Vec3) {
    let top = (UVec3::from(g.dims) - 1).as_vec3();
    let x = (p - g.origin) / g.voxel;
    let c = x.clamp(Vec3::ZERO, top);
    let i = c.floor().min(top - 1.0);
    let f = c - i;
    let (sy, sz) = (g.dims[0], g.dims[0] * g.dims[1]);
    let n = i.x as u32 + sy * i.y as u32 + sz * i.z as u32;
    let v = |offset: u32| g.value(n + offset);
    let (v000, v100, v010, v110) = (v(0), v(1), v(sy), v(sy + 1));
    let (v001, v101, v011, v111) = (v(sz), v(sz + 1), v(sz + sy), v(sz + sy + 1));
    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let (x00, x10) = (lerp(v000, v100, f.x), lerp(v010, v110, f.x));
    let (x01, x11) = (lerp(v001, v101, f.x), lerp(v011, v111, f.x));
    let (y0, y1) = (lerp(x00, x10, f.y), lerp(x01, x11, f.y));
    let dx = lerp(
        lerp(v100 - v000, v110 - v010, f.y),
        lerp(v101 - v001, v111 - v011, f.y),
        f.z,
    );
    let inside = Vec3::new(dx, lerp(x10 - x00, x11 - x01, f.z), y1 - y0) / g.voxel;
    // Outside the box, the distance grows with the distance to the box along the clamped axes.
    let outside = (x - c) * g.voxel;
    let away = outside.length();
    let grad = Vec3::select(x.cmpne(c), outside / away.max(1e-30), inside);
    (lerp(y0, y1, f.z) + away, grad)
}

/// `grid_distance`'s distance alone, the same to the bit: what a check that takes no gradient
/// looks up, for less work. In line, as `world::sphere_distance` says.
// A twin kept for speed: folded into `grid_distance`, the lanes' clearances of 16,384
// configurations among tabletops and a distance grid took 0.8% to 1.1% longer on one thread of a
// Ryzen AI Max+ 395 at one codegen unit (the best and the lower quartile of six rounds) and 0.3%
// to 0.6% less at sixteen, and were within 0.4% on an M3 Max at both.
// `a_lookup_without_its_gradient_reads_the_same_distance` holds the two to the bit.
#[inline(always)]
pub(crate) fn grid_value(g: &SdfGrid, p: Vec3) -> f32 {
    let top = (UVec3::from(g.dims) - 1).as_vec3();
    let x = (p - g.origin) / g.voxel;
    let c = x.clamp(Vec3::ZERO, top);
    let i = c.floor().min(top - 1.0);
    let f = c - i;
    let (sy, sz) = (g.dims[0], g.dims[0] * g.dims[1]);
    let n = i.x as u32 + sy * i.y as u32 + sz * i.z as u32;
    let v = |offset: u32| g.value(n + offset);
    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let (x00, x10) = (lerp(v(0), v(1), f.x), lerp(v(sy), v(sy + 1), f.x));
    let (x01, x11) = (
        lerp(v(sz), v(sz + 1), f.x),
        lerp(v(sz + sy), v(sz + sy + 1), f.x),
    );
    let (y0, y1) = (lerp(x00, x10, f.y), lerp(x01, x11, f.y));
    lerp(y0, y1, f.z) + ((x - c) * g.voxel).length()
}

fn bounds(points: &[Vec3]) -> (Vec3, Vec3) {
    points
        .iter()
        .fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(lo, hi), &p| {
            (lo.min(p), hi.max(p))
        })
}

/// A grid covering `lo..=hi` plus the padding.
fn layout(lo: Vec3, hi: Vec3, o: &SdfOptions) -> Result<Layout> {
    ensure_input!(
        o.voxel.is_finite() && o.voxel > 0.0,
        "the voxel size must be positive, got {}",
        o.voxel
    );
    ensure_input!(
        o.padding.is_finite() && o.padding >= 0.0,
        "the padding must not be negative, got {}",
        o.padding
    );
    let origin = lo - o.padding;
    let dims = ((hi + o.padding - origin) / o.voxel).ceil().max(Vec3::ONE) + 1.0;
    let points = dims.as_dvec3().element_product();
    ensure_input!(
        points <= MAX_POINTS as f64,
        "a grid of {} m voxels over {} m is too large",
        o.voxel,
        hi - lo
    );
    // Squared distances, in voxels, index the table that finishes each value.
    let diagonal = (dims.as_dvec3() - 1.0).length_squared();
    ensure_input!(
        diagonal < MAX_DIAGONAL,
        "a grid of {} m voxels over {} m is too long",
        o.voxel,
        hi - lo
    );
    Ok(Layout {
        dims: dims.as_uvec3(),
        origin,
        voxel: o.voxel,
    })
}

fn point(dims: UVec3, origin: Vec3, voxel: f32, n: u32) -> Vec3 {
    let (x, y, z) = (n % dims.x, n / dims.x % dims.y, n / (dims.x * dims.y));
    origin + UVec3::new(x, y, z).as_vec3() * voxel
}

fn nearest(dims: UVec3, origin: Vec3, voxel: f32, p: Vec3) -> usize {
    let i = ((p - origin) / voxel)
        .round()
        .max(Vec3::ZERO)
        .as_uvec3()
        .min(dims - 1);
    (i.x + dims.x * (i.y + dims.y * i.z)) as usize
}

/// Squared distance, in voxels, from every voxel to the nearest voxel of the other kind: from
/// each occupied voxel to the nearest free one and from each free voxel to the nearest occupied
/// one. Felzenszwalb and Huttenlocher's separable transform, one axis after another, in exact
/// integers; `layout` keeps every value below 2^24. grids.wgsl mirrors it.
pub(crate) fn squared_edt(occupied: &[bool], [nx, ny, nz]: [usize; 3]) -> Vec<u32> {
    let slab = nx * ny;
    // Per kind of site, the x and y passes, one z slab at a time.
    let planes = [true, false].map(|site| {
        let mut d: Vec<u32> = occupied
            .iter()
            .map(|&o| if o == site { 0 } else { FAR })
            .collect();
        d.par_chunks_mut(slab)
            .for_each_init(Line::default, |line, s| slab_passes(line, s, nx, ny));
        d
    });
    // The z pass, column by column, keeping each voxel's distance to the other kind.
    let mut columns = vec![0; occupied.len()];
    columns
        .par_chunks_mut(nz)
        .enumerate()
        .for_each_init(Line::default, |line, (c, column)| {
            column_pass(line, column, c, slab, occupied, &planes);
        });
    let [mut out, _] = planes;
    out.par_chunks_mut(slab).enumerate().for_each(|(z, s)| {
        for (c, v) in s.iter_mut().enumerate() {
            *v = columns[c * nz + z];
        }
    });
    out
}

/// `squared_edt`'s x and y passes over the z slab `s`. Out of line, as is `column_pass`: inlined
/// into rayon's splitting of the slabs, the passes compiled into a slower shape.
#[inline(never)]
fn slab_passes(line: &mut Line, s: &mut [u32], nx: usize, ny: usize) {
    for row in s.chunks_mut(nx) {
        line.transform(row.iter().copied());
        row.copy_from_slice(&line.out);
    }
    for x in 0..nx {
        line.transform((0..ny).map(|y| s[x + nx * y]));
        for y in 0..ny {
            s[x + nx * y] = line.out[y];
        }
    }
}

/// `squared_edt`'s z pass over column `c`, keeping each voxel's distance to the other kind.
#[inline(never)]
fn column_pass(
    line: &mut Line,
    column: &mut [u32],
    c: usize,
    slab: usize,
    occupied: &[bool],
    planes: &[Vec<u32>; 2],
) {
    let nz = column.len();
    for (site, plane) in [true, false].into_iter().zip(planes) {
        line.transform((0..nz).map(|z| plane[c + slab * z]));
        let other_kind = (0..nz).filter(|&z| occupied[c + slab * z] != site);
        for z in other_kind {
            column[z] = line.out[z];
        }
    }
}

/// No site along the line.
pub(crate) const FAR: u32 = u32::MAX;

/// What the GPU's `finish` stores for every point of a grid of one kind, which has no distances
/// (grids.wgsl): half-float NaNs, which no distance is.
#[cfg(feature = "gpu")]
pub(crate) const ALL_FREE: u16 = 0xfffe;
#[cfg(feature = "gpu")]
pub(crate) const ALL_OCCUPIED: u16 = 0xffff;

/// One-dimensional squared distance transform: the lower envelope of parabolas rooted at the
/// values below `FAR`.
#[derive(Default)]
struct Line {
    f: Vec<u32>,
    roots: Vec<usize>,
    /// The first position at which each root's parabola is at most the previous root's, within
    /// `0..=len`: outside the line, where a root starts does not matter.
    starts: Vec<u32>,
    out: Vec<u32>,
}

impl Line {
    fn transform(&mut self, f: impl Iterator<Item = u32>) {
        self.f.clear();
        self.f.extend(f);
        let (f, roots, starts) = (&self.f, &mut self.roots, &mut self.starts);
        roots.clear();
        starts.clear();
        let sites = (0..f.len()).filter(|&q| f[q] != FAR);
        for q in sites {
            let mut s = 0;
            while let Some(&p) = roots.last() {
                s = meet(p, f[p], q, f[q]).clamp(0, f.len() as i32) as u32;
                if s > *starts.last().expect("one start per root") {
                    break;
                }
                roots.pop();
                starts.pop();
                s = 0;
            }
            roots.push(q);
            starts.push(s);
        }
        self.out.clear();
        if roots.is_empty() {
            self.out.resize(f.len(), FAR);
            return;
        }
        let mut k = 0;
        for x in 0..f.len() {
            while k + 1 < roots.len() && starts[k + 1] <= x as u32 {
                k += 1;
            }
            let d = x.abs_diff(roots[k]) as u32;
            self.out.push(d * d + f[roots[k]]);
        }
    }
}

/// The first position at which the parabola rooted at `q` is at most the one rooted at `p < q`:
/// where they meet, rounded up.
fn meet(p: usize, fp: u32, q: usize, fq: u32) -> i32 {
    let num = (fq + (q * q) as u32) as i32 - (fp + (p * p) as u32) as i32;
    let den = 2 * (q - p) as i32;
    num / den + i32::from(num % den > 0)
}

/// Log-odds in twentieths: a hit adds 0.85, a miss -0.4, clamped to [-2, 3.5], as in OctoMap.
pub(crate) const HIT: i8 = 17;
pub(crate) const MISS: i8 = -8;
pub(crate) const CLAMP: (i8, i8) = (-40, 70);
/// A hit and a miss when one image decides ([`Weighing::Latest`]): from either clamp to the other.
pub(crate) const LATEST_HIT: i8 = CLAMP.1 - CLAMP.0;
pub(crate) const LATEST_MISS: i8 = CLAMP.0 - CLAMP.1;
/// The log-odds of a voxel no image has updated.
pub(crate) const UNOBSERVED: i8 = i8::MIN;
/// The log-odds of a voxel no image has observed, which only a robot mask has hidden.
pub(crate) const SHADOWED: i8 = i8::MIN + 1;
/// The log-odds of a voxel no image has observed, which a surface other than the robot has hidden:
/// never shadow again.
pub(crate) const OCCLUDED: i8 = i8::MIN + 2;
/// The log-odds of a voxel a part of a map leaves out, outside its region
/// ([`OccupancyMap::part`]): no solid in its grids, and not counted.
const APART: i8 = i8::MIN + 3;

/// Every point from `from` to `to` along each axis, both included.
fn points((from, to): (UVec3, UVec3)) -> impl Iterator<Item = UVec3> {
    (from.z..=to.z).flat_map(move |z| {
        (from.y..=to.y).flat_map(move |y| (from.x..=to.x).map(move |x| UVec3::new(x, y, z)))
    })
}

/// How many voxels [`OccupancyMap::occupied`] asks at a time whether any is occupied. Any number
/// gives the same points. Over a map of 1.8 million voxels, one in a hundred of them occupied, 32
/// to 256 take alike on a Ryzen AI Max+ 395 (0.10 to 0.13 ms, against 0.45 ms a voxel at a time),
/// and 8 or 1,024 half as long again.
const STRIDE: usize = 64;

/// Whether log-odds are those of a voxel an image has observed.
fn observed(l: i8) -> bool {
    !matches!(l, UNOBSERVED | SHADOWED | OCCLUDED | APART)
}

/// Occupancy fused from depth images over time, on a fixed grid in the world frame: per voxel, the
/// log-odds that it is occupied, updated as OctoMap updates them (a hit adds 0.85, a miss -0.4,
/// clamped to [-2, 3.5]). Readings that come and go settle: something seen once and then seen
/// through three times is free again. Under [`Weighing::Latest`]
/// ([`with_weighing`](OccupancyMap::with_weighing)) each image decides what it sees instead.
/// Build distance grids from it with [`OccupancyMap::grid`].
///
/// What a camera cannot tell, a caller can: [`free`](OccupancyMap::free) marks space known to
/// be empty, as where an object was before it was carried away, and
/// [`clear`](OccupancyMap::clear) space that is no longer known, as where something was moved.
/// [`part`](OccupancyMap::part) is the map inside one region, for a grid of one object as the
/// cameras saw into it.
#[derive(Clone, Debug)]
pub struct OccupancyMap {
    grid: Layout,
    log_odds: Vec<i8>,
    /// Occupied cells copied from unresolved parents during refinement, one bit per cell
    /// when any are present. Their current-view pixels cannot identify the old material.
    inherited: Vec<u32>,
    /// Whether this is a part of a map, some of its voxels left out: it takes no images.
    part: bool,
    /// How much each image counts.
    weighing: Weighing,
}

/// How much one image counts in a map ([`OccupancyMap::with_weighing`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Weighing {
    /// Each image is evidence, weighed as OctoMap weighs it: a reading adds 0.85 to a voxel's
    /// log-odds and a ray through it takes 0.4, held within [-2, 3.5]. It takes three images to
    /// fill a voxel seen empty often and nine to empty one seen full often: a stream of frames
    /// settles what comes and goes, and one stray reading is outweighed by the looks through it.
    #[default]
    Evidence,
    /// Each image decides what it sees: a voxel it reads a surface in, or that holds one of its
    /// readings, is as surely occupied as a map holds anything, and a voxel its rays pass through
    /// is as surely free. A voxel it does not see keeps what earlier images said, and space no
    /// image has observed is marked as under `Evidence`. With a mask, the space the robot, what
    /// it holds and the mask's shapes fill is as surely free wherever it is, seen or not, as it
    /// is a ray through under `Evidence`. For a caller that looks once every few seconds; one
    /// stray reading is an obstacle until a look sees through it.
    Latest,
}

/// How many of a map's voxels are occupied, free and never observed
/// ([`OccupancyMap::counts`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct MapCounts {
    /// Voxels more likely occupied than not.
    pub occupied: usize,
    /// Voxels observed and not more likely occupied than not.
    pub free: usize,
    /// Voxels no image has observed: outside every image, along pixels without a reading, or
    /// hidden behind a surface or the robot.
    pub unobserved: usize,
}

impl OccupancyMap {
    /// An unobserved map with `voxel` spacing whose points cover `lo..=hi`, weighing images as
    /// evidence ([`Weighing::Evidence`]).
    pub fn try_new(lo: Vec3, hi: Vec3, voxel: f32) -> Result<Self> {
        ensure_input!(
            lo.is_finite() && hi.is_finite() && lo.cmplt(hi).all(),
            "a map needs lo < hi, got {lo} and {hi}"
        );
        let grid = layout(
            lo,
            hi,
            &SdfOptions {
                voxel,
                padding: 0.0,
            },
        )?;
        Ok(Self {
            grid,
            log_odds: vec![UNOBSERVED; grid.points()],
            inherited: vec![],
            part: false,
            weighing: Weighing::Evidence,
        })
    }

    /// The map, weighing the images it takes from now on as `weighing` says. What earlier images
    /// said stays as it is.
    #[must_use]
    pub fn with_weighing(self, weighing: Weighing) -> Self {
        Self { weighing, ..self }
    }

    /// Fuses one depth image on `device`. Each voxel is projected into it: voxels in front of a
    /// reading are misses, voxels at it (within half a voxel) and those holding a reading's point
    /// are hits, and voxels behind readings, outside the image or along pixels without a reading
    /// are not updated. A voxel holding a reading is a hit whatever rays pass through it. How much
    /// a hit and a miss count is the map's [`Weighing`]. With a [`RobotMask`], pixels that see the
    /// robot only clear the space in front of it, and the space the robot fills is a miss
    /// wherever it is.
    pub fn integrate(
        &mut self,
        device: &Device,
        image: &DepthImage,
        robot: Option<&RobotMask>,
    ) -> Result<()> {
        image.check_with(robot)?;
        ensure_input!(
            !self.part,
            "a part of a map takes no images: fuse them into the map and take its part again"
        );
        device.integrate(
            &self.grid,
            &mut self.log_odds,
            &image.rigid(),
            robot,
            self.weighing,
        )
    }

    /// The probability that the voxel holding `p` is occupied; `None` if it was never observed or
    /// lies outside the map, or outside the region of a part of one.
    #[must_use]
    pub fn occupancy(&self, p: Vec3) -> Option<f32> {
        let l = self.log_odds[self.grid.nearest(p)];
        (self.grid.contains(p) && observed(l)).then(|| 1.0 / (1.0 + (-f32::from(l) / 20.0).exp()))
    }

    /// How many voxels are occupied, free and never observed. Of a part, those inside its
    /// region: a region with free voxels was seen into, and one that is all occupied and never
    /// observed was not.
    #[must_use]
    pub fn counts(&self) -> MapCounts {
        let mut counts = MapCounts::default();
        for &l in self.log_odds.iter().filter(|&&l| l != APART) {
            match (observed(l), l > 0) {
                (true, true) => counts.occupied += 1,
                (true, false) => counts.free += 1,
                (false, _) => counts.unobserved += 1,
            }
        }
        counts
    }

    /// The middles of the voxels more likely occupied than not, those [`counts`](Self::counts)
    /// counts as occupied, in the map's frame and in the order of the voxels, x fastest. Of a
    /// part, none it leaves out. Where never-observed space is taken for free
    /// ([`Occlusion::Free`]), none means there is nothing to make a grid of, and otherwise a
    /// part around them is a grid of what is there and no more.
    #[must_use]
    pub fn occupied(&self) -> Vec<Vec3> {
        let occupied = |l: i8| observed(l) && l > 0;
        let mut points = vec![];
        // Most of a map is free or never observed: a stride of voxels is read through one by one
        // only where some voxel of it is occupied, which is asked of them all without a branch.
        for (stride, voxels) in self.log_odds.chunks(STRIDE).enumerate() {
            if !voxels.iter().fold(false, |any, &l| any | occupied(l)) {
                continue;
            }
            for (k, &l) in voxels.iter().enumerate() {
                if occupied(l) {
                    points.push(self.grid.point(stride * STRIDE + k));
                }
            }
        }
        points
    }

    /// The part of the map inside `region`, a shape in the map's frame: a map of its own that
    /// reaches `padding` past the region's bounds, as a grid must reach past the solid it holds
    /// ([`SdfOptions::padding`]), with every voxel that does not reach into the region left out.
    /// A voxel reaches into it where its middle is within half a voxel's diagonal of the region:
    /// a reading on the region's own face lies in such a voxel, on either side of the face. A
    /// left-out voxel is no solid in the part's grid whatever is asked of never-observed space,
    /// and is not counted. So `map.part(&object, padding)?.grid(&device, Occlusion::Occupied)` is
    /// the object as the cameras saw into it, solid where a reading landed or nothing saw past,
    /// with nothing around it. Where the region reaches past the map, it was never observed; past
    /// a part it is taken from, it is left out. A part takes no images.
    ///
    /// The part's points cover the region and the padding, whatever the map covers: a region that
    /// reaches past the map costs by its own size, never observed out there. One whose points
    /// would number more than 2^26 (67 million), or whose diagonal would reach 4,096 voxels, is
    /// an input error, as a grid that large is.
    pub fn part(&self, region: &Obstacle, padding: f32) -> Result<Self> {
        region.check().map_err(|e| input!("the region {e}"))?;
        ensure_input!(
            padding.is_finite() && padding >= 0.0,
            "the padding must not be negative, got {padding}"
        );
        let (lo, hi) = region.corners();
        let voxel = self.grid.voxel;
        // The part's points among the map's, counted from the map's first: possibly before it.
        let first = ((lo - padding - self.grid.origin) / voxel).floor();
        let grid = layout(
            self.grid.origin + first * voxel,
            hi + padding,
            &SdfOptions {
                voxel,
                padding: 0.0,
            },
        )?;
        let (first, dims) = (first.as_ivec3(), self.grid.dims.as_ivec3());
        // A voxel's cube reaches this far from its middle.
        let reach = 0.5 * 3f32.sqrt() * voxel;
        let mut log_odds = vec![APART; grid.points()];
        let mut inherited = vec![];
        for at in (grid.among(lo - reach, hi + reach).into_iter()).flat_map(points) {
            // The same point of the map, at the map's own coordinates, whatever the padding.
            let of_map = first + at.as_ivec3();
            let off = region.distance(self.grid.origin + of_map.as_vec3() * voxel);
            if off.value > reach {
                continue;
            }
            let reached = of_map.cmpge(IVec3::ZERO).all() && of_map.cmplt(dims).all();
            log_odds[grid.index(at)] = match reached {
                true => {
                    let n = self.grid.index(of_map.as_uvec3());
                    if !self.inherited.is_empty() && set(&self.inherited, n) {
                        mark_inherited(&mut inherited, &grid, grid.index(at));
                    }
                    self.log_odds[n]
                }
                // Past a map nothing was observed; past a part of one, the voxel was left out.
                false if self.part => APART,
                false => UNOBSERVED,
            };
        }
        Ok(Self {
            grid,
            log_odds,
            inherited,
            part: true,
            weighing: self.weighing,
        })
    }

    /// Marks the voxels within `margin` of `shape` (in the map's frame) free, as one image
    /// weighed as evidence sees through them, or as they were where cameras saw through them
    /// more: space the caller knows is
    /// empty though no camera has looked, as where an object stood before the robot carried it
    /// away. One reading there afterwards makes a voxel the shape held occupied again. A shape
    /// the world holds as an obstacle of its own is kept out of a map where images are fused
    /// into it ([`RobotMask::with_shapes`]).
    pub fn free(&mut self, shape: &Obstacle, margin: f32) -> Result<()> {
        self.mark(shape, margin, |l| match observed(l) {
            true => l.min(MISS),
            false => MISS,
        })
    }

    /// Marks the voxels within `margin` of `shape` (in the map's frame) never observed: what
    /// was seen there no longer holds, as where a drawer stood before it was pulled and where it
    /// stands now. A grid then takes them as it is told to take never-observed space.
    pub fn clear(&mut self, shape: &Obstacle, margin: f32) -> Result<()> {
        self.mark(shape, margin, |_| UNOBSERVED)
    }

    /// Sets the log-odds of each voxel within `margin` of `shape`, among those of the shape's
    /// bounds, to what `to` makes of it. A part's left-out voxels stay left out.
    fn mark(&mut self, shape: &Obstacle, margin: f32, to: impl Fn(i8) -> i8) -> Result<()> {
        shape.check().map_err(|e| input!("the shape {e}"))?;
        ensure_input!(
            margin.is_finite() && margin >= 0.0,
            "the margin must not be negative, got {margin}"
        );
        let (lo, hi) = shape.corners();
        for at in (self.grid.among(lo - margin, hi + margin).into_iter()).flat_map(points) {
            let n = self.grid.index(at);
            let l = self.log_odds[n];
            if l != APART && shape.distance(self.grid.point(n)).value <= margin {
                self.log_odds[n] = to(l);
                if self.log_odds[n] <= 0 && !self.inherited.is_empty() {
                    self.inherited[n / 32] &= !(1 << (n % 32));
                }
            }
        }
        Ok(())
    }

    /// The distance grid of the map: voxels more likely occupied than not are solid, and voxels
    /// never observed are solid or free as `unknown` says. Errors if nothing is solid.
    pub fn grid(&self, device: &Device, unknown: Occlusion) -> Result<SdfGrid> {
        unknown.check()?;
        let occupied: Vec<bool> = self
            .log_odds
            .par_iter()
            .map(|&l| match l {
                UNOBSERVED | OCCLUDED => matches!(
                    unknown,
                    Occlusion::Occupied | Occlusion::OccupiedExceptRobotShadow
                ),
                SHADOWED => unknown == Occlusion::Occupied,
                APART => false,
                _ => l > 0,
            })
            .collect();
        ensure_input!(
            occupied.iter().any(|&o| o),
            "the map holds nothing occupied"
        );
        let solid = SdfGrid::from_occupancy(device, &self.grid, &occupied)?;
        let Occlusion::Band(band) = unknown else {
            return Ok(solid);
        };
        // A free point stores at most its distance to the nearest occupied cube lowered by half a
        // voxel diagonal, so one within the band of a cube stores at most `reach`: the band comes
        // out no narrower.
        let reach = band - 0.5 * 3f32.sqrt() * self.grid.voxel;
        let banded: Vec<bool> = device.install(|| {
            self.log_odds
                .par_iter()
                .zip(&occupied)
                .zip(&solid.values)
                .map(|((&l, &o), &v)| {
                    o || (l == UNOBSERVED || l == OCCLUDED) && f16::from_bits(v).to_f32() <= reach
                })
                .collect()
        });
        SdfGrid::from_occupancy(device, &self.grid, &banded)
    }
}

// After the module's other impls: one placed before them renumbers each of theirs in its
// functions' symbols, which reorders the crate's one codegen unit and changes how functions
// that have nothing to do with it are compiled.
impl Default for DepthFilter {
    fn default() -> Self {
        Self {
            noise: [0.0; 3],
            steepest: 80f32.to_radians(),
            deviations: 4.0,
        }
    }
}

/// What a band behind a mask's flags reads ([`RobotMask::with_band`]): the image, made rigid,
/// the flags as they were before the band, which each row reads while its own are set, and the
/// things the mask holds.
struct Band<'a> {
    image: DepthImage<'a>,
    flags: Vec<bool>,
    /// The robot's spheres grown by the padding.
    spheres: &'a [Vec4],
    held: &'a [Obstacle],
    shapes: &'a [Obstacle],
    /// The box of each held object and then each shape, grown by what rounding may leave its
    /// bounds short by ([`ROUNDING`]), and the size of its coordinates.
    boxes: Vec<(Vec3, Vec3, f32)>,
    padding: f32,
    margin: [f32; 3],
    /// The camera's axis, along which depths are measured.
    forward: Vec3,
}

impl<'a> Band<'a> {
    fn new(
        image: &DepthImage<'a>,
        flags: Vec<bool>,
        spheres: &'a [Vec4],
        held: &'a [Obstacle],
        padding: f32,
        shapes: &'a [Obstacle],
        margin: [f32; 3],
    ) -> Self {
        let boxes = (held.iter().chain(shapes))
            .map(|thing| {
                let (lo, hi) = thing.corners();
                let scale = (hi - lo).max_element() + lo.abs().max(hi.abs()).max_element();
                (lo - ROUNDING * scale, hi + ROUNDING * scale, scale)
            })
            .collect();
        Self {
            image: *image,
            flags,
            spheres,
            held,
            shapes,
            boxes,
            padding,
            margin,
            forward: image.camera.rotation * Vec3::Z,
        }
    }

    /// How far from a shape a reading at depth `z` may lie and be its, and how much nearer than
    /// the reading a thing must lie for the reading to be behind it.
    fn reach(&self, z: f32) -> f32 {
        self.margin[0] + (self.margin[1] + self.margin[2] * z) * z
    }

    /// How much nearer than a flagged reading at depth `z` the surface of its thing may lie: by
    /// the padding for a sphere or a held object, by the reach for a shape.
    fn slack(&self, z: f32) -> f32 {
        self.reach(z).max(self.padding)
    }

    /// The depth of `p` along the camera's axis.
    fn depth(&self, p: Vec3) -> f32 {
        self.forward.dot(p - self.image.camera.position)
    }

    /// Whether the band takes the reading of pixel `i`, unflagged, at depth `z`: a flagged
    /// reading within `pixels` of it is of a thing whose surface where it reads it is nearer than
    /// `z` by more than the margin's reach at `z`, and the reading's ray, carried on past it, does
    /// not enter the thing. The spheres are tried first, then what the robot holds and the
    /// shapes; `ahead` keeps, for each of those, whether the ray enters it, once found.
    fn takes(&self, i: usize, z: f32, pixels: usize, ahead: &mut [Option<bool>]) -> bool {
        let width = self.image.width;
        let point = self
            .image
            .point(i, None)
            .expect("the band reads a pixel with a reading");
        let ray = (point - self.image.camera.position).normalize();
        let nearer = z - self.reach(z);
        ahead.fill(None);
        let (u, v) = (i % width, i / width);
        let columns = u.saturating_sub(pixels)..(u + pixels + 1).min(width);
        let rows = v.saturating_sub(pixels)..(v + pixels + 1).min(self.image.height());
        let window = rows.flat_map(|w| columns.clone().map(move |x| w * width + x));
        for j in window {
            let Some(flagged) = self.image.reading(j).filter(|_| self.flags[j]) else {
                continue;
            };
            if flagged - self.slack(flagged) >= nearer {
                continue;
            }
            let f = self.image.point(j, None).expect("a reading has a point");
            for ball in self.spheres {
                let (center, grown) = (ball.truncate(), ball.w);
                let off = f - center;
                if off.length_squared() >= grown * grown {
                    continue;
                }
                // The sphere's point nearest the reading's, or the reading's inside it.
                let (radius, length) = (grown - self.padding, off.length());
                let surface = if length > radius {
                    center + off * (radius / length)
                } else {
                    f
                };
                if self.depth(surface) < nearer && !Self::enters_ball(point, ray, center, radius) {
                    return true;
                }
            }
            let things = (self.held.iter().chain(self.shapes)).zip(&self.boxes);
            for (k, (thing, &bounds)) in things.enumerate() {
                let shape = k >= self.held.len();
                let reach = if shape {
                    self.reach(flagged)
                } else {
                    self.padding
                };
                let past = reach + ROUNDING * reach;
                if shape && (f.cmplt(bounds.0 - past).any() || f.cmpgt(bounds.1 + past).any()) {
                    continue;
                }
                let d = thing.distance(f);
                let of = if shape {
                    d.value <= reach
                } else {
                    d.value < reach
                };
                if !of {
                    continue;
                }
                // The thing's point nearest the reading's, or the reading's inside it.
                let surface = if d.value > 0.0 {
                    f - d.value * d.gradient.normalize_or_zero()
                } else {
                    f
                };
                if self.depth(surface) >= nearer {
                    continue;
                }
                let enters =
                    *ahead[k].get_or_insert_with(|| Self::enters(thing, bounds, point, ray));
                if !enters {
                    return true;
                }
            }
        }
        false
    }

    /// Whether `ray`, carried on from `point`, enters the ball of `radius` about `center`.
    fn enters_ball(point: Vec3, ray: Vec3, center: Vec3, radius: f32) -> bool {
        let off = point - center;
        let (b, c) = (off.dot(ray), off.length_squared() - radius * radius);
        c <= 0.0 || (b < 0.0 && b * b >= c)
    }

    /// Whether `ray`, carried on from `point`, enters `thing`, whose box and the size of its
    /// coordinates are `bounds`: stepped along by the thing's distance, from where the ray enters
    /// the box, until it comes within a step ([`STEP`]) of the thing or leaves the box. A ray
    /// still in the box after [`STEPS`] steps runs along the thing's surface, into it at a few
    /// degrees or beside it: it is taken to enter, which keeps the reading.
    fn enters(
        thing: &Obstacle,
        (lo, hi, scale): (Vec3, Vec3, f32),
        point: Vec3,
        ray: Vec3,
    ) -> bool {
        let inverse = ray.recip();
        let (a, b) = ((lo - point) * inverse, (hi - point) * inverse);
        let (mut t, end) = (a.min(b).max_element().max(0.0), a.max(b).min_element());
        let step = STEP * (scale + point.abs().max_element());
        for _ in 0..STEPS {
            if t > end {
                return false;
            }
            let d = thing.distance(point + ray * t).value;
            if d <= step {
                return true;
            }
            t += d;
        }
        true
    }
}

/// How many points [`on_shapes`] takes at a time: a run is one piece of work for the device's
/// threads, and the shapes that none of its points can lie on are left out for the whole of it.
/// Measured, not derived. A program that asks it of pairs of 640×480 images' readings against 17
/// shapes, among its other work, retires the fewest instructions on one thread with runs of 64,
/// 1.0% more with 1,024, 1.6% more with 65,536 and 11% more with every point a run of its own.
/// On an M4 Pro's 14 threads, one image against three shapes (`examples/perception`, twelve
/// alternated rounds) took 11% longer with runs of 64 than of 1,024 from the hand's camera, and
/// showed no difference the timer resolves from the camera over the table.
const RUN: usize = 1024;

/// Which of `shapes` each of `points` lies on: per point, the shape nearest it, as
/// [`Obstacle::distance`] measures, where the point is no farther from that shape's surface than
/// its `reach` (meters), as it never is inside the shape; of shapes as near, the first. None for a
/// point farther than its reach from every shape, for one whose reach is negative or no number,
/// as a caller marks a point it has none for, and for one with a coordinate that is no number.
///
/// It is how a depth camera's readings are held against the shapes a world is known to hold, as a
/// cell's table and walls: a reading's reach is what its camera's noise allows at its depth, and a
/// reading on a shape is the shape's, or of a thing that lies on it. The points are taken a run at
/// a time on the device's threads, each shape's rotation is turned into its matrix once, and a
/// shape is measured only against the runs that come within reach of its box: points that lie
/// together, as the readings of an image's rows do, cost by the shapes near them, not by how many
/// shapes there are.
pub fn on_shapes(
    device: &Device,
    shapes: &[Obstacle],
    points: &[Vec3],
    reach: &[f32],
) -> Result<Vec<Option<OnShape>>> {
    ensure_input!(
        points.len() == reach.len(),
        "{} points with {} reaches: one a point",
        points.len(),
        reach.len()
    );
    for (k, shape) in shapes.iter().enumerate() {
        shape.check().map_err(|e| input!("shape {k} {e}"))?;
    }
    let boxes = shape_boxes(shapes);
    let frames: Vec<Mat3> = (shapes.iter())
        .map(|shape| world::frame(shape.pose.rotation))
        .collect();
    // Whether something between `lo` and `hi` that reaches `reach` may lie on shape `k`: it
    // comes within the reach of the shape's box.
    let near = |k: usize, lo: Vec3, hi: Vec3, reach: f32| {
        let (low, high, rounding) = boxes[k];
        let past = reach + ROUNDING * reach + rounding;
        hi.cmpge(low - past).all() && lo.cmple(high + past).all()
    };
    let mut on = vec![None; points.len()];
    device.install(|| {
        let runs = on.par_chunks_mut(RUN).enumerate();
        runs.for_each_init(Vec::new, |among: &mut Vec<usize>, (run, on)| {
            let points = &points[run * RUN..][..on.len()];
            let reach = &reach[run * RUN..][..on.len()];
            // The box of the run's points that are numbers and have a reach, and the longest of
            // their reaches.
            let (mut lo, mut hi) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
            let mut longest = f32::NEG_INFINITY;
            for (&p, &reach) in points.iter().zip(reach) {
                if reach >= 0.0 && !p.is_nan() {
                    (lo, hi) = (lo.min(p), hi.max(p));
                    longest = longest.max(reach);
                }
            }
            among.clear();
            among.extend((0..shapes.len()).filter(|&k| near(k, lo, hi, longest)));
            if among.is_empty() {
                return;
            }
            for ((&p, &reach), on) in points.iter().zip(reach).zip(on) {
                // Of the shapes the point comes within its reach of; none where the reach is
                // negative or no number.
                let within = among
                    .iter()
                    .filter(|&&k| reach >= 0.0 && near(k, p, p, reach));
                for &k in within {
                    let distance = turned_distance(&shapes[k], frames[k], p);
                    let nearer = |found: &OnShape| distance.total_cmp(&found.distance).is_lt();
                    if distance <= reach && on.as_ref().is_none_or(nearer) {
                        *on = Some(OnShape { shape: k, distance });
                    }
                }
            }
        });
    });
    Ok(on)
}

/// Each shape's box, and how far past it rounding may leave a point within a reach of the shape
/// ([`ROUNDING`]), by its size and where it lies ([`RobotMask::with_shapes`], [`on_shapes`]).
fn shape_boxes(shapes: &[Obstacle]) -> Vec<(Vec3, Vec3, f32)> {
    (shapes.iter())
        .map(|shape| {
            let (lo, hi) = shape.corners();
            let scale = (hi - lo).max_element() + lo.abs().max(hi.abs()).max_element();
            (lo, hi, ROUNDING * scale)
        })
        .collect()
}

// After the module's other impls, as its derives are impls too (see `Default for DepthFilter`).
/// The shape a point lies on ([`on_shapes`]).
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct OnShape {
    /// The shape, by its index among those given.
    pub shape: usize,
    /// How far from the shape's surface the point lies (meters): negative inside it.
    pub distance: f32,
}

/// Why `q` is no configuration of `robot` ([`DepthImage::robot_mask`]), if it is not. Out of line:
/// checked in the mask, every value's check made six of the mask's closures leave it.
#[inline(never)]
fn check_q(robot: &Robot, q: &[f32]) -> Result<()> {
    ensure_input!(
        q.len() == robot.dof() && q.iter().all(|v| v.is_finite()),
        "q needs a finite value for each of the robot's {} joints, got {q:?}",
        robot.dof()
    );
    Ok(())
}

/// Row `v` of the mask [`RobotMask::with_shapes`] sets, `row`: a reading it does not yet flag is
/// flagged where it lies `within` the `reach` at its depth of a shape whose `pixels` hold it, the
/// shapes taken in `order`, and, from the depth `deep` on, of any shape. In line, as a build of
/// one codegen unit has it: out of line, leaving the shapes out took a third longer on the Ryzen.
#[expect(
    clippy::too_many_arguments,
    reason = "the closure of `with_shapes`' rows, named to say where it is compiled"
)]
#[inline(always)]
fn shape_row(
    v: usize,
    row: &mut [bool],
    image: &DepthImage,
    pixels: &[Pixels],
    order: &[usize],
    deep: f32,
    reach: &impl Fn(f32) -> f32,
    within: &impl Fn(usize, Vec3, f32) -> bool,
) {
    let width = image.width;
    let reads = |k: usize| pixels[k].rows.contains(&v);
    let mut next = 0;
    while next < order.len() {
        if !reads(order[next]) {
            next += 1;
            continue;
        }
        // The columns the next shapes the row may read cover without a gap.
        let (first, mut end) = (next, pixels[order[next]].columns.end);
        next += 1;
        while next < order.len() && pixels[order[next]].columns.start <= end {
            if reads(order[next]) {
                end = end.max(pixels[order[next]].columns.end);
            }
            next += 1;
        }
        let these = &order[first..next];
        let start = pixels[order[first]].columns.start;
        for (u, own) in (start..).zip(&mut row[start..end]) {
            if *own {
                continue;
            }
            let i = v * width + u;
            // The reading's point, taken once for every shape that may read it.
            let mut point = None;
            for &k in these {
                if !reads(k) || !pixels[k].columns.contains(&u) {
                    continue;
                }
                let (p, reach) = match point {
                    Some(found) => found,
                    None => {
                        let Some(p) = image.point(i, None) else {
                            break;
                        };
                        *point.insert((p, reach(image.depth[i])))
                    }
                };
                if within(k, p, reach) {
                    *own = true;
                    break;
                }
            }
        }
    }
    if deep == f32::INFINITY {
        return;
    }
    // A reading so deep that a shape's reach has outrun the depth again may be that shape's
    // whatever its pixel. Few rows read that deep: a row's deepest reading is found by the depths'
    // bits, which order as depths above zero do and compare several at a time, where the depths
    // themselves, some of them no number, do not.
    let depths = &image.depth[v * width..][..width];
    let bits = depths.iter().map(|z| z.to_bits() as i32);
    if bits.fold(i32::MIN, i32::max) < deep.to_bits() as i32 {
        return;
    }
    for (u, (own, &z)) in row.iter_mut().zip(depths).enumerate() {
        if *own || z < deep || z.is_nan() {
            continue;
        }
        let Some(p) = image.point(v * width + u, None) else {
            continue;
        };
        let reach = reach(z);
        *own = (0..pixels.len()).any(|k| z >= pixels[k].deep && within(k, p, reach));
    }
}

/// The corners of the box from `lo` to `hi` turned by `to_camera` about `camera`
/// ([`shape_pixels`]): corner `c` at `hi` along the axes of its set bits, x first. In line on x86
/// and out of line elsewhere, as a build of one codegen unit has it.
#[cfg_attr(target_arch = "x86_64", inline(always))]
#[cfg_attr(not(target_arch = "x86_64"), inline(never))]
fn corners(lo: Vec3, hi: Vec3, to_camera: Quat, camera: Vec3) -> [Vec3; 8] {
    let mut corners = [Vec3::ZERO; 8];
    for (c, corner) in corners.iter_mut().enumerate() {
        let at = Vec3::select(BVec3::new(c & 1 > 0, c & 2 > 0, c & 4 > 0), hi, lo);
        *corner = to_camera * (at - camera);
    }
    corners
}

/// The grid point holding reading `i` of `image` if it is off the robot ([`hits`]). In line in
/// the closure that takes each reading, as [`hit_inside`] is.
#[inline(always)]
fn hit(grid: &Layout, image: &DepthImage, robot: Option<&RobotMask>, i: usize) -> Option<usize> {
    image.point(i, robot).map(|p| grid.nearest(p))
}

/// [`hit`] of a reading in the grid's box. In line: with the box's test a closure `hits` was
/// handed, a fuse took 3% to 15% longer on the Ryzen, in one codegen unit and in sixteen.
#[inline(always)]
fn hit_inside(
    grid: &Layout,
    image: &DepthImage,
    robot: Option<&RobotMask>,
    i: usize,
) -> Option<usize> {
    (image.point(i, robot))
        .filter(|&p| grid.contains(p))
        .map(|p| grid.nearest(p))
}

/// Mark an occupied cell whose location is known only at its parent's resolution.
fn mark_inherited(bits: &mut Vec<u32>, grid: &Layout, n: usize) {
    if bits.is_empty() {
        bits.resize(grid.points().div_ceil(32), 0);
    }
    bits[n / 32] |= 1 << (n % 32);
}

/// Whether an unselected pixel (negative depth) meets the voxel's camera-frame box.
fn foreign_surface(image: &DepthImage, depths: &[f32], center: Vec3, extent: Vec3) -> bool {
    let lo = center - extent;
    let hi = center + extent;
    if hi.z <= 0.0 {
        return false;
    }
    let span = |lower: f32, upper: f32, f: f32, c: f32, count: usize| {
        if lo.z <= 0.0 {
            return 0..count;
        }
        let left = lower / if lower < 0.0 { lo.z } else { hi.z };
        let right = upper / if upper < 0.0 { hi.z } else { lo.z };
        // Half a pixel on either side of its centre belongs to the pixel.
        let start = (left * f + c - 0.5).ceil().max(0.0) as usize;
        let end = ((right * f + c + 0.5).floor() + 1.0).max(0.0) as usize;
        start.min(count)..end.min(count)
    };
    let Intrinsics { fx, fy, cx, cy } = image.intrinsics;
    let columns = span(lo.x, hi.x, fx, cx, image.width);
    let rows = span(lo.y, hi.y, fy, cy, image.height());
    for row in rows {
        let at = row * image.width;
        if depths[at + columns.start..at + columns.end]
            .iter()
            .any(|&d| d < 0.0 && -d >= lo.z && -d <= hi.z)
        {
            return true;
        }
    }
    false
}

/// A plane of [`view`] whose normal is `normal` in the camera's frame: turned by `rotation`, and
/// moved out by its length, or 1 where that is less, times `distance`. In line, as a build of one
/// codegen unit has it.
#[inline(always)]
fn moved_out(normal: Vec3, rotation: Quat, distance: f32) -> Vec4 {
    (rotation * normal).extend(normal.length().max(1.0) * distance)
}

/// A ball of [`DepthImage::robot_mask`] in the camera's frame with the pixels whose readings may
/// lie in it: its index among the mask's balls, its center and radius, and the columns and the
/// rows of those pixels.
type BallPixels = (usize, Vec3, f32, Range<usize>, Range<usize>);

/// Row `v` of the pixels [`DepthImage::robot_mask`] marks, `row`: a reading it does not yet mark
/// is the robot's where its point in the frame of `camera` lies in one of `balls` whose pixels
/// hold it, and `mask` holds it there. Out of line: in the loop over the rows, as both builds had
/// it, the mask took 12% to 31% longer on the Ryzen and up to 16% on the M4 Pro.
#[inline(never)]
fn mask_row(
    image: &DepthImage,
    camera: &Pose,
    mask: &RobotMask,
    balls: &[BallPixels],
    v: usize,
    row: &mut [bool],
) {
    let Intrinsics { fx, fy, cx, cy } = image.intrinsics;
    let width = image.width;
    for (k, center, r, us, vs) in balls {
        if !vs.contains(&v) {
            continue;
        }
        for u in us.clone() {
            let Some(z) = image.reading(v * width + u).filter(|_| !row[u]) else {
                continue;
            };
            // The reading in the camera's frame.
            let p = Vec3::new((u as f32 - cx) / fx * z, (v as f32 - cy) / fy * z, z);
            row[u] = (p - *center).length_squared() < r * r
                && mask.holds(*k, camera.rotation * p + camera.position);
        }
    }
}

impl OccupancyMap {
    /// Marks the voxels within `margin` of `shape` occupied, with the weight of one hit
    /// or the voxel's existing evidence where it is stronger. This can carry a collision
    /// obstacle back into a map when the piece it belonged to leaves the world. Subsequent
    /// depth images update those voxels as usual.
    pub fn occupy(&mut self, shape: &Obstacle, margin: f32) -> Result<()> {
        self.mark(shape, margin, |l| l.max(HIT))
    }

    /// A map of an analytic primitive as solid voxels, including every voxel its surface
    /// intersects. The rest of the map, out to the given padding, is free.
    pub fn from_shape(shape: &Obstacle, o: &SdfOptions) -> Result<Self> {
        ensure_input!(
            !matches!(shape.shape, Shape::Sdf { .. }),
            "rasterizing a solid requires an analytic primitive, got a distance grid"
        );
        shape.check().map_err(|e| input!("the shape {e}"))?;
        let (lo, hi) = shape.corners();
        let grid = layout(lo, hi, o)?;
        let reach = 0.5 * 3f32.sqrt() * grid.voxel;
        let log_odds = (0..grid.points())
            .map(|n| {
                if shape.distance(grid.point(n)).value <= reach {
                    HIT
                } else {
                    MISS
                }
            })
            .collect();
        Ok(Self {
            grid,
            log_odds,
            inherited: vec![],
            part: true,
            weighing: Weighing::Latest,
        })
    }

    /// Refines each voxel into `divisions` cubes along each edge, fusing the same views in
    /// the smaller cubes. Voxel centres align with the parent cells' boundaries. Where the
    /// views show nothing, a free parent stays free and an unknown or occupied parent stays
    /// unknown or occupied. An occupied parent with no fresh hit stays occupied throughout:
    /// the current views cannot locate its old material more finely. Observed hits in every
    /// view stay occupied even where another view sees past them. A shadow stays free under
    /// `OccupiedExceptRobotShadow` only while no surface has hidden it. A part's excluded voxels
    /// stay excluded.
    pub fn refined(
        &self,
        device: &Device,
        views: &[(&DepthImage<'_>, Option<&RobotMask>)],
        divisions: u32,
    ) -> Result<Self> {
        ensure_input!(
            divisions > 0,
            "a voxel needs at least one division, got {divisions}"
        );
        let voxel = self.grid.voxel / divisions as f32;
        ensure_input!(
            voxel > 0.0,
            "voxel spacing {} divided by {divisions} is zero",
            self.grid.voxel
        );
        let dims = self.grid.dims.as_u64vec3() * u64::from(divisions);
        ensure_input!(
            dims.cmple(glam::U64Vec3::splat(MAX_POINTS)).all(),
            "refining {:?} voxels into {divisions} per edge is too large",
            self.grid.dims
        );
        let extent = dims.as_vec3() - 1.0;
        ensure_input!(
            extent.as_dvec3().length_squared() < MAX_DIAGONAL
                && dims.element_product() <= MAX_POINTS,
            "a refined grid of {dims:?} voxels is too large"
        );
        let grid = Layout {
            dims: dims.as_uvec3(),
            origin: self.grid.origin - (self.grid.voxel - voxel) * 0.5,
            voxel,
        };
        let mut fine = Self {
            grid,
            log_odds: vec![UNOBSERVED; grid.points()],
            inherited: vec![],
            part: false,
            weighing: Weighing::Evidence,
        };
        let mut current = Self {
            grid: self.grid,
            log_odds: vec![UNOBSERVED; self.grid.points()],
            inherited: vec![],
            part: false,
            weighing: Weighing::Evidence,
        };
        for &(image, mask) in views {
            fine.integrate(device, image, mask)?;
            current.integrate(device, image, mask)?;
        }
        for &(image, mask) in views {
            let image = image.rigid();
            for i in 0..image.depth.len() {
                if let Some(p) = image.point(i, mask) {
                    for map in [&mut current, &mut fine] {
                        if map.grid.contains(p) {
                            map.log_odds[map.grid.nearest(p)] = HIT;
                        }
                    }
                }
            }
        }
        // The small cubes tile their parent's cube exactly, including when divisions is even.
        for (n, value) in fine.log_odds.iter_mut().enumerate() {
            let n = n as u32;
            let at = UVec3::new(
                n % grid.dims.x,
                n / grid.dims.x % grid.dims.y,
                n / (grid.dims.x * grid.dims.y),
            );
            let k = self.grid.index(at / divisions);
            let parent = self.log_odds[k];
            let unresolved = !self.inherited.is_empty() && set(&self.inherited, k);
            let copied = parent == APART
                || (parent > 0 && current.log_odds[k] <= 0)
                || (!observed(*value)
                    && (observed(parent) || *value == UNOBSERVED || parent == OCCLUDED));
            if copied {
                *value = parent;
            }
            if *value > 0 && (copied || (unresolved && parent > 0)) {
                mark_inherited(&mut fine.inherited, &grid, n as usize);
            }
        }
        fine.part = true;
        Ok(fine)
    }

    /// Separates the occupied voxels that contain a reading of `take` and none of `keep`.
    /// Each must also pass `inside`, given its centre and the radius of the ball enclosing the
    /// entire voxel. No unknown, unobserved, or mixed voxel is removed. The separated voxels
    /// retain their original coordinates and occupancy, with free space around them in a part
    /// of the map padded by `padding`. None means there was nothing to separate.
    pub fn take_readings(
        &mut self,
        take: &[Vec3],
        keep: &[Vec3],
        padding: f32,
        inside: impl Fn(Vec3, f32) -> bool,
    ) -> Result<Option<Self>> {
        ensure_input!(
            padding.is_finite() && padding >= 0.0,
            "invalid map padding {padding}"
        );
        let mut marked = vec![false; self.grid.points()];
        for (points, value) in [(take, true), (keep, false)] {
            for &p in points {
                ensure_input!(p.is_finite(), "a reading must be finite, got {p}");
                if self.grid.contains(p) {
                    marked[self.grid.nearest(p)] = value;
                }
            }
        }
        self.take_marked(marked, padding, inside)
    }

    /// Separates occupied cells hit by selected depth pixels. A selected pixel supplies its
    /// endpoint and cells whose centres project to it at the measured depth. A cell stays if
    /// its enclosing box in any camera frame overlaps an unselected pixel at that pixel's depth.
    /// This includes mixed cells at pixel boundaries even when the map was fused on another
    /// device. Unknown cells, occupied children inherited from an unresolved parent, and cells
    /// without a selected hit stay. Supply all views of interest. `selected` takes the view index
    /// and row-major pixel index.
    pub fn take_surfaces(
        &mut self,
        device: &Device,
        views: &[(&DepthImage<'_>, Option<&RobotMask>)],
        selected: impl Fn(usize, usize) -> bool,
        padding: f32,
        inside: impl Fn(Vec3, f32) -> bool,
    ) -> Result<Option<Self>> {
        ensure_input!(
            padding.is_finite() && padding >= 0.0,
            "invalid map padding {padding}"
        );
        let mut votes = vec![0_u8; self.grid.points()];
        for (v, &(image, mask)) in views.iter().enumerate() {
            image.check_with(mask)?;
            let image = image.rigid();
            let mut depths = vec![0.0; image.depth.len()];
            for (pixel, depth) in depths.iter_mut().enumerate() {
                let Some(z) = image.reading(pixel) else {
                    continue;
                };
                if mask.is_some_and(|mask| mask.on_robot[pixel]) {
                    continue;
                }
                let take = selected(v, pixel);
                *depth = if take { z } else { -z };
                if let Some(n) = hit_inside(&self.grid, &image, mask, pixel) {
                    votes[n] |= if take { 1 } else { 2 };
                }
            }
            let to_camera = image.camera.rotation.inverse();
            // The enclosing camera-aligned box of a world-aligned voxel.
            let axes = Mat3::from_quat(to_camera);
            let extent = (axes.x_axis.abs() + axes.y_axis.abs() + axes.z_axis.abs())
                * (0.5 * self.grid.voxel);
            device.install(|| {
                votes.par_iter_mut().enumerate().for_each(|(n, bits)| {
                    if *bits >= 2 || self.log_odds[n] <= 0 {
                        return;
                    }
                    let p = self.grid.point(n);
                    if let Some((i, z)) = image.project(p)
                        && depths[i] > 0.0
                        && z >= depths[i] - 0.5 * self.grid.voxel
                        && z <= depths[i] + 0.5 * self.grid.voxel
                    {
                        *bits |= 1;
                    }
                    let c = to_camera * (p - image.camera.position);
                    // Allow for the grid origin, translation and quaternion products rounding
                    // differently when the source map was cropped or fused on another device.
                    let world = p.abs().max(self.grid.origin.abs()).max_element();
                    let span = MAX_DIAGONAL.sqrt() as f32 * self.grid.voxel;
                    let error = f32::EPSILON * (4.0 * (world + span) + 32.0 * c.length());
                    if foreign_surface(&image, &depths, c, extent + error) {
                        *bits |= 2;
                    }
                });
            });
        }
        let marked = votes
            .into_iter()
            .enumerate()
            .map(|(n, bits)| bits == 1 && (self.inherited.is_empty() || !set(&self.inherited, n)))
            .collect();
        self.take_marked(marked, padding, inside)
    }

    fn take_marked(
        &mut self,
        mut marked: Vec<bool>,
        padding: f32,
        inside: impl Fn(Vec3, f32) -> bool,
    ) -> Result<Option<Self>> {
        let reach = 0.5 * 3f32.sqrt() * self.grid.voxel;
        let mut lower = Vec3::INFINITY;
        let mut upper = Vec3::NEG_INFINITY;
        for (n, marked) in marked.iter_mut().enumerate() {
            if !*marked {
                continue;
            }
            let p = self.grid.point(n);
            *marked = self.log_odds[n] > 0 && inside(p, reach);
            if *marked {
                lower = lower.min(p);
                upper = upper.max(p);
            }
        }
        if !lower.is_finite() {
            return Ok(None);
        }
        let bounds = Obstacle::cuboid((lower + upper) * 0.5, (upper - lower) * 0.5 + reach);
        let mut taken = self.part(&bounds, padding)?;
        taken.log_odds.fill(APART);
        taken.inherited.clear();
        for (n, _) in marked.into_iter().enumerate().filter(|(_, marked)| *marked) {
            let at = taken.grid.nearest(self.grid.point(n));
            taken.log_odds[at] = self.log_odds[n];
            if !self.inherited.is_empty() && set(&self.inherited, n) {
                mark_inherited(&mut taken.inherited, &taken.grid, at);
                self.inherited[n / 32] &= !(1 << (n % 32));
            }
            self.log_odds[n] = MISS;
        }
        Ok(Some(taken))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use glam::{Mat3, Quat, UVec2};

    use super::*;
    use crate::{RobotOptions, fixtures};

    /// The Panda as the examples hold it.
    fn panda() -> Robot {
        let options = RobotOptions {
            default_q: [-1.3, 0.0, -2.5, 0.0, 1.5, 0.8]
                .iter()
                .enumerate()
                .map(|(k, &q)| (format!("panda_joint{}", k + 2), q))
                .collect(),
            ..fixtures::panda_options()
        };
        Robot::load(fixtures::PANDA, &options).unwrap()
    }

    /// A 640x480 depth image of a table at z = 0 with a ball on it, from 1 m above the robot.
    fn table_image() -> (Vec<f32>, Intrinsics, Pose) {
        let camera = Pose::new(
            Vec3::new(0.0, 0.0, 1.0),
            Quat::from_rotation_x(std::f32::consts::PI),
        );
        let k = Intrinsics {
            fx: 525.0,
            fy: 525.0,
            cx: 319.5,
            cy: 239.5,
        };
        let (c, r) = (Vec3::new(0.05, 0.1, 0.1), 0.1);
        let depth = (0..640 * 480)
            .map(|i| {
                let ray = camera.rotation
                    * Vec3::new(
                        ((i % 640) as f32 - k.cx) / k.fx,
                        ((i / 640) as f32 - k.cy) / k.fy,
                        1.0,
                    );
                let (b, cc) = (
                    ray.dot(camera.position - c),
                    (camera.position - c).length_squared() - r * r,
                );
                let disc = b * b - ray.length_squared() * cc;
                let ball = if disc >= 0.0 {
                    (-b - disc.sqrt()) / ray.length_squared()
                } else {
                    f32::INFINITY
                };
                ball.min(-camera.position.z / ray.z)
            })
            .collect();
        (depth, k, camera)
    }

    /// The least value on a grid's faces is the least of its points with a coordinate at either
    /// end: every face, and no point inside. Each face of an uneven grid holds the least in turn.
    #[test]
    fn the_least_on_a_grids_faces_is_found_on_every_face() {
        let dims = [3u32, 4, 5];
        let index = |x: u32, y: u32, z: u32| (x + dims[0] * (y + dims[1] * z)) as usize;
        let faces = [
            (0, 1, 2),
            (2, 2, 1),
            (1, 0, 3),
            (1, 3, 2),
            (1, 2, 0),
            (1, 1, 4),
        ];
        for (x, y, z) in faces {
            let mut distances = vec![0.5; 60];
            // Lower inside, where it must not count, and lowest at one point of one face.
            distances[index(1, 1, 2)] = -0.75;
            distances[index(x, y, z)] = -0.25;
            let grid = SdfGrid::try_new(dims, 0.1, Vec3::ZERO, &distances).unwrap();
            assert_eq!(
                grid.least_on_faces, -0.25,
                "the face through ({x}, {y}, {z})"
            );
        }
        let even = SdfGrid::try_new(dims, 0.1, Vec3::ZERO, &[0.5; 60]).unwrap();
        assert_eq!(even.least_on_faces, 0.5);
    }

    /// The lookup that takes no gradient reads what the one that takes it reads, to the bit:
    /// inside the box, on its faces, edges and corners, and outside it.
    #[test]
    fn a_lookup_without_its_gradient_reads_the_same_distance() {
        let dims = [4u32, 3, 5];
        let mut rng = crate::rng::Rng::new(11);
        let distances: Vec<f32> = (0..60).map(|_| rng.range(-0.2, 0.4)).collect();
        let grid = SdfGrid::try_new(dims, 0.07, Vec3::new(0.1, -0.2, 0.3), &distances).unwrap();
        let (lo, hi) = (grid.origin, grid.origin + 2.0 * grid.half_extent());
        let mut outside = 0;
        for k in 0..4000 {
            let mut p = Vec3::new(
                rng.range(lo.x - 0.05, hi.x + 0.05),
                rng.range(lo.y - 0.05, hi.y + 0.05),
                rng.range(lo.z - 0.05, hi.z + 0.05),
            );
            // Every eighth point on a face, an edge or a corner of the box, at either end.
            if k % 8 == 0 {
                let end = if k & 32 != 0 { hi } else { lo };
                p = Vec3::select(glam::BVec3::new(k & 8 != 0, k & 16 != 0, true), end, p);
            }
            outside += usize::from(p.cmplt(lo).any() || p.cmpgt(hi).any());
            let (with, without) = (grid_distance(&grid, p).0, grid_value(&grid, p));
            assert_eq!(with.to_bits(), without.to_bits(), "at {p}");
        }
        assert!(
            outside > 1500 && outside < 3500,
            "{outside} of 4000 outside"
        );
    }

    /// The points a mask marks ball by ball are those of asking every ball about every point: of
    /// spheres inside the grid, across its faces and outside it, and of a held shape of every
    /// kind, on a grid whose points do not lie on whole centimeters.
    #[test]
    fn the_points_a_mask_marks_inside_are_every_balls() {
        let mut rng = crate::rng::Rng::new(5);
        let grid = Layout {
            dims: UVec3::new(41, 33, 27),
            origin: Vec3::new(-0.2013, 0.0507, 0.3001),
            voxel: 0.0125,
        };
        let top = grid.point(grid.points() - 1);
        let spheres: Vec<Vec4> = (0..60)
            .map(|_| {
                let mut at = |lo: f32, hi: f32| rng.range(lo - 0.08, hi + 0.08);
                Vec3::new(
                    at(grid.origin.x, top.x),
                    at(grid.origin.y, top.y),
                    at(grid.origin.z, top.z),
                )
                .extend(rng.range(0.004, 0.09))
            })
            .collect();
        // One held shape of each kind, turned, each reaching its farthest from its middle
        // inside the grid: a ball too small for one would leave such points unmarked.
        let rotation = Quat::from_rotation_y(0.7) * Quat::from_rotation_z(0.4);
        let held = vec![
            Obstacle::new(
                Shape::Cuboid {
                    half_extents: Vec3::new(0.02, 0.06, 0.03),
                },
                Pose::new(Vec3::new(-0.1, 0.15, 0.4), rotation),
            ),
            Obstacle::sphere(Vec3::new(0.2, 0.15, 0.4), 0.03),
            Obstacle::new(
                Shape::Cylinder {
                    radius: 0.04,
                    half_height: 0.05,
                },
                Pose::new(Vec3::new(-0.1, 0.35, 0.5), rotation),
            ),
            Obstacle::new(
                Shape::Capsule {
                    radius: 0.025,
                    half_length: 0.06,
                },
                Pose::new(Vec3::new(0.2, 0.35, 0.5), rotation),
            ),
        ];
        let mask = RobotMask {
            on_robot: vec![],
            spheres,
            held,
            padding: 0.015,
            shapes: vec![],
        };
        let inside = mask.inside(&grid);
        assert_eq!(inside.len(), grid.points().div_ceil(32));
        let (mut in_spheres, mut in_held) = (0, [0; 4]);
        for n in 0..grid.points() {
            let (p, flag) = (grid.point(n), set(&inside, n));
            let sphere =
                (mask.spheres.iter()).any(|s| (p - s.truncate()).length_squared() < s.w * s.w);
            let object = (mask.held.iter()).position(|o| o.distance(p).value < mask.padding);
            assert_eq!(flag, sphere || object.is_some(), "point {n} at {p}");
            in_spheres += usize::from(sphere);
            if let Some(object) = object.filter(|_| !sphere) {
                in_held[object] += 1;
            }
        }
        assert!(
            in_held.iter().all(|&points| points > 100),
            "{in_held:?} points in each held shape alone"
        );
        let in_held: usize = in_held.iter().sum();
        let outside = grid.points() - in_spheres - in_held;
        assert!(
            in_spheres > 2_000 && outside > 2_000,
            "{in_spheres} points in spheres, {in_held} in held shapes alone, {outside} in neither"
        );
        // Spheres cross every face of the grid, and one lies wholly outside.
        let crossing =
            |axis: usize, end: f32| (mask.spheres.iter()).any(|s| (s[axis] - end).abs() < s.w);
        for axis in 0..3 {
            assert!(crossing(axis, grid.origin[axis]) && crossing(axis, top[axis]));
        }
        let apart = |s: &Vec4| (0..3).any(|a| s[a] + s.w < grid.origin[a] || s[a] - s.w > top[a]);
        assert!(mask.spheres.iter().any(apart), "a sphere outside the grid");
    }

    /// The points a mask marks in its shapes, those within half a voxel's diagonal of one, are
    /// those of testing every point: for boxes, balls, cylinders and capsules turned every way,
    /// from a few voxels across to a few hundred, on maps of 2 mm to 5 cm voxels, inside a map,
    /// across its faces, mostly and wholly outside it, and thin slabs turned 45 degrees that fill
    /// little of their box. A point within 1e-5 m of the reach may go either way, as rounding can
    /// make a row's run of a convex shape ragged at its ends; for a distance grid, which need not
    /// be convex, every point is held to the test.
    #[test]
    fn the_points_a_mask_marks_in_its_shapes_are_every_points() {
        let mut rng = crate::rng::Rng::new(17);
        // Two balls apart along x and a third above them, as a grid: a row can cross it twice.
        let (blobs, blob_voxel) = ([18u32, 10, 12], 0.01);
        let blob = |p: Vec3| {
            let balls = [(0.04, 0.05, 0.05), (0.13, 0.05, 0.05), (0.085, 0.05, 0.09)];
            let distances = balls.map(|(x, y, z)| (p - Vec3::new(x, y, z)).length() - 0.03);
            distances.into_iter().fold(f32::INFINITY, f32::min)
        };
        let samples = (0..blobs.iter().product::<u32>())
            .map(|n| blob(point(UVec3::from(blobs), Vec3::ZERO, blob_voxel, n)))
            .collect::<Vec<_>>();
        let grid_shape =
            Arc::new(SdfGrid::try_new(blobs, blob_voxel, Vec3::ZERO, &samples).unwrap());
        let turn = |rng: &mut crate::rng::Rng| {
            let q = Quat::from_xyzw(rng.normal(), rng.normal(), rng.normal(), rng.normal());
            q.normalize()
        };
        // Rows of a convex shape's box, by what the shape does in them: missed; covered from one
        // end of the map to the other; entered and left inside the map; crossed though the voxel
        // tried first lies outside; crossed in a box fewer than 8 voxels long. And shapes thin
        // in their box, mostly outside the map and wholly outside it, and grids.
        let (mut missed, mut covered, mut within, mut crossed, mut short) = (0, 0, 0, 0, 0);
        let (mut thin, mut mostly_out, mut out, mut grids) = (0, 0, 0, 0);
        let (mut tested, mut close) = (0usize, 0usize);
        for case in 0..400 {
            let voxel = [0.002, 0.005, 0.01, 0.02, 0.05][case % 5];
            let dims = UVec3::new(
                rng.range(16.0, 56.0) as u32,
                rng.range(16.0, 40.0) as u32,
                rng.range(16.0, 40.0) as u32,
            );
            let origin = Vec3::new(rng.normal(), rng.normal(), rng.normal());
            let grid = Layout {
                dims,
                origin,
                voxel,
            };
            let top = grid.point(grid.points() - 1);
            let shapes: Vec<Obstacle> = (0..1 + case % 3)
                .map(|k| {
                    // Across, from 2 voxels to 300.
                    let mut size = || voxel * 2.0 * 150f32.powf(rng.uniform());
                    let (a, b, c) = (size(), size(), size());
                    let rotation = match (case + k) % 7 {
                        0 => Quat::IDENTITY,
                        1 => Quat::from_rotation_z(std::f32::consts::FRAC_PI_4),
                        _ => turn(&mut rng),
                    };
                    let mut shape = match (case + k) % 6 {
                        0 | 4 => Obstacle::new(
                            Shape::Cuboid {
                                half_extents: 0.5 * Vec3::new(a, b, c),
                            },
                            Pose::new(Vec3::ZERO, rotation),
                        ),
                        // A slab a voxel or two thick, turned 45 degrees about z.
                        5 => Obstacle::new(
                            Shape::Cuboid {
                                half_extents: Vec3::new(rng.range(0.3, 1.0) * voxel, b, c),
                            },
                            Pose::new(
                                Vec3::ZERO,
                                Quat::from_rotation_z(std::f32::consts::FRAC_PI_4)
                                    * Quat::from_rotation_x(rng.range(-0.3, 0.3)),
                            ),
                        ),
                        1 => Obstacle::sphere(Vec3::ZERO, 0.5 * a),
                        2 => Obstacle::new(
                            Shape::Cylinder {
                                radius: 0.5 * a,
                                half_height: 0.5 * b,
                            },
                            Pose::new(Vec3::ZERO, rotation),
                        ),
                        _ => Obstacle::new(
                            Shape::Capsule {
                                radius: 0.5 * a,
                                half_length: 0.5 * b,
                            },
                            Pose::new(Vec3::ZERO, rotation),
                        ),
                    };
                    // Every so often a distance grid instead.
                    if (case + k) % 9 == 0 {
                        shape = Obstacle::new(
                            Shape::Sdf {
                                grid: Arc::clone(&grid_shape),
                            },
                            Pose::new(Vec3::ZERO, turn(&mut rng)),
                        );
                    }
                    // Its middle anywhere in the map's box grown by the shape's own; one in
                    // eight well past it.
                    let (lo, hi) = shape.corners();
                    let half = 0.5 * (hi - lo);
                    let mut at = |a: usize| rng.range(origin[a] - half[a], top[a] + half[a]);
                    let mut center = Vec3::new(at(0), at(1), at(2));
                    if (case + k) % 8 == 3 {
                        center.y = top.y + half.y + rng.range(2.0, 10.0) * voxel;
                    }
                    let pose = shape.pose;
                    let middle = 0.5 * (lo + hi);
                    shape.placed(Pose::new(center + pose.position - middle, pose.rotation))
                })
                .collect();
            let mask = RobotMask {
                on_robot: vec![],
                spheres: vec![],
                held: vec![],
                padding: 0.0,
                shapes: shapes.clone(),
            };
            let inside = mask.inside(&grid);
            let reach = 0.5 * 3f32.sqrt() * voxel;
            let [nx, ny, nz] = dims.to_array().map(|d| d as usize);
            let distances: Vec<Vec<f32>> = (shapes.iter())
                .map(|s| {
                    (0..grid.points())
                        .map(|n| s.distance(grid.point(n)).value)
                        .collect()
                })
                .collect();
            for n in 0..grid.points() {
                let near = |d: &[f32], s: &Obstacle| {
                    !matches!(s.shape, Shape::Sdf { .. }) && (d[n] - reach).abs() <= 1e-5
                };
                if (distances.iter().zip(&shapes)).any(|(d, s)| near(d, s)) {
                    close += 1;
                    continue;
                }
                let expected = distances.iter().any(|d| d[n] <= reach);
                assert_eq!(set(&inside, n), expected, "case {case}, point {n}");
                tested += 1;
            }
            // What each shape is, and what it does in the rows the search takes.
            for (shape, d) in shapes.iter().zip(&distances) {
                let (lo, hi) = shape.corners();
                let box_volume = (hi - lo).element_product();
                let volume = match shape.shape {
                    Shape::Cuboid { half_extents } => 8.0 * half_extents.element_product(),
                    Shape::Sphere { .. }
                    | Shape::Cylinder { .. }
                    | Shape::Capsule { .. }
                    | Shape::Sdf { .. } => box_volume,
                };
                thin += usize::from(volume < 0.1 * box_volume);
                let overlap = (hi.min(top) - lo.max(origin))
                    .max(Vec3::ZERO)
                    .element_product();
                out += usize::from(overlap == 0.0);
                mostly_out += usize::from(overlap > 0.0 && overlap < 0.5 * box_volume);
                if matches!(shape.shape, Shape::Sdf { .. }) {
                    grids += 1;
                    continue;
                }
                let (middle, half) = (0.5 * (lo + hi), 0.5 * (hi - lo) + reach);
                let from = ((middle.x - half.x - origin.x) / voxel).floor() - 1.0;
                let to = ((middle.x + half.x - origin.x) / voxel).ceil() + 1.0;
                let columns = from.max(0.0) as usize..(to + 1.0).clamp(0.0, nx as f32) as usize;
                let first = (((middle.x - origin.x) / voxel).round() as usize)
                    .clamp(columns.start, columns.end.max(1) - 1);
                for row in 0..ny * nz {
                    let (y, z) = (row % ny, row / ny);
                    let at = |x: usize| x + nx * (y + ny * z);
                    let (height, side) = (grid.point(at(0)).z, grid.point(at(0)).y);
                    if columns.is_empty()
                        || height < lo.z - reach
                        || height > hi.z + reach
                        || (side - middle.y).abs() > half.y + voxel
                    {
                        continue;
                    }
                    let runs: Vec<usize> = (0..nx).filter(|&x| d[at(x)] <= reach).collect();
                    short += usize::from(columns.len() < 8 && !runs.is_empty());
                    match (runs.first(), runs.last()) {
                        (None, _) | (_, None) => missed += 1,
                        (Some(&a), Some(&b)) => {
                            covered += usize::from(a == 0 && b == nx - 1);
                            within += usize::from(a > 0 && b < nx - 1);
                            crossed += usize::from(d[at(first)] > reach);
                        }
                    }
                }
            }
        }
        let counts = [missed, covered, within, crossed, short];
        assert!(
            counts.iter().all(|&rows| rows > 2_000),
            "rows missed, covered, entered and left, crossed beside the first try, short: \
             {counts:?}"
        );
        let shapes = [thin, mostly_out, out, grids];
        assert!(
            shapes.iter().all(|&shapes| shapes > 50),
            "shapes thin, mostly outside, wholly outside, grids: {shapes:?}"
        );
        assert!(
            close * 1000 < tested,
            "{close} points near the reach of {tested}"
        );
    }

    /// The pixels a mask given a shape tests for it are those whose rays pass through the shape's
    /// box, grown by the margin, no nearer than the nearest reading, to a few pixels: none for a
    /// box behind the camera or beside its view on any side, and the part in view of one that
    /// reaches past the view or behind the camera. Every pixel where the reach outruns the depth,
    /// and where a reading lies past the depth at which it outruns it again.
    #[test]
    fn the_pixels_a_shape_is_tested_in_are_those_its_grown_box_projects_to() {
        let mut rng = crate::rng::Rng::new(23);
        let (width, height) = (160, 120);
        let depth: Vec<f32> = (0..width * height).map(|_| rng.range(0.3, 6.0)).collect();
        let turn = Quat::from_rotation_z(0.4) * Quat::from_rotation_x(-2.0);
        let image = DepthImage {
            depth: &depth,
            width,
            intrinsics: Intrinsics {
                fx: 130.0,
                fy: 120.0,
                cx: 79.5,
                cy: 61.0,
            },
            camera: Pose::new(Vec3::new(0.3, -0.2, 1.1), turn.normalize()),
        }
        .rigid();
        let nearest = nearest_reading(&image);
        let Intrinsics { fx, fy, cx, cy } = image.intrinsics;
        let depths = || nearest;
        let margin = [0.004, 0.0, 0.0];
        // Boxes behind the camera, crossing the plane it stands in, beside its view and in it,
        // and where the box's pixels are those of rays through it, or none where none pass.
        let (mut behind, mut crossing, mut beside, mut seen) = (0, 0, 0, 0);
        for case in 0..600 {
            // One in three about the plane the camera stands in, and up to 8 m long.
            let across = case % 3 == 0;
            let depth = if across {
                rng.normal() * 0.3
            } else {
                rng.range(-2.0, 5.0)
            };
            let at = Vec3::new(rng.range(-4.0, 4.0), rng.range(-3.0, 3.0), depth);
            let long = if across { 4.0 } else { 2.0 };
            let half = Vec3::new(rng.range(0.005, long), rng.range(0.005, 0.3), rng.uniform());
            let shape = Obstacle::new(
                Shape::Cuboid { half_extents: half },
                Pose::new(
                    image.camera.position + image.camera.rotation * at,
                    Quat::from_rotation_z(rng.range(-3.0, 3.0)),
                ),
            );
            let Pixels {
                rows,
                columns,
                deep,
            } = shape_pixels(&image, &shape, margin, &depths);
            assert_eq!(
                deep,
                f32::INFINITY,
                "case {case}: a margin that does not grow"
            );
            let (lo, hi) = shape.corners();
            let (lo, hi) = (lo - margin[0], hi + margin[0]);
            let to_camera = image.camera.rotation.inverse();
            let depths_of = (0..8).map(|c| {
                let corner = Vec3::select(BVec3::new(c & 1 > 0, c & 2 > 0, c & 4 > 0), hi, lo);
                (to_camera * (corner - image.camera.position)).z
            });
            let (near, far) = depths_of.fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), z| {
                (a.min(z), b.max(z))
            });
            // The pixels whose rays pass through a box no nearer than the nearest reading.
            let rays = |lo: Vec3, hi: Vec3| {
                let (mut from, mut to) = (UVec2::MAX, UVec2::ZERO);
                for (u, v) in (0..height).flat_map(|v| (0..width).map(move |u| (u, v))) {
                    let ray = image.camera.rotation
                        * Vec3::new((u as f32 - cx) / fx, (v as f32 - cy) / fy, 1.0);
                    let (a, b) = (
                        (lo - image.camera.position) / ray,
                        (hi - image.camera.position) / ray,
                    );
                    let enter = a.min(b).max_element().max(nearest);
                    if enter <= a.max(b).min_element() {
                        let at = UVec2::new(u as u32, v as u32);
                        (from, to) = (from.min(at), to.max(at + 1));
                    }
                }
                (from, to)
            };
            // Those of the grown box, which the shape's pixels hold, and those of the box grown
            // a pixel and a half more at its far end, past which they reach by at most a few,
            // the padding for rounding: a thin box can lie between pixels' middles.
            let (from, to) = rays(lo, hi);
            let wider = 1.5 * far / fx.min(fy);
            let (around, beyond) = rays(lo - wider, hi + wider);
            let tested = rows.len() * columns.len();
            if far < 0.0 {
                behind += 1;
                assert_eq!(tested, 0, "case {case}: a box behind the camera");
            }
            if around.x >= beyond.x {
                beside += usize::from(far > 0.0);
                assert_eq!(
                    tested, 0,
                    "case {case}: {rows:?} {columns:?} beside the view"
                );
                continue;
            }
            crossing += usize::from(near < 0.0 && far > 0.0 && from.x < to.x);
            seen += 1;
            let (start, end) = (
                UVec2::new(columns.start as u32, rows.start as u32),
                UVec2::new(columns.end as u32, rows.end as u32),
            );
            assert!(
                from.x >= to.x || start.cmple(from).all() && end.cmpge(to).all(),
                "case {case}: {rows:?} {columns:?} hold rays through {from}..{to}"
            );
            assert!(
                (start + 3).cmpge(around).all() && end.cmple(beyond + 3).all(),
                "case {case}: {rows:?} {columns:?} reach past rays through {around}..{beyond}"
            );
        }
        assert!(
            [behind, crossing, beside, seen].iter().all(|&n| n > 50),
            "boxes behind, crossing, beside and seen: {:?}",
            [behind, crossing, beside, seen]
        );
        // For a box half a meter off, whose box reaches 0.54 m deep: every pixel at a reach of
        // 0.6 z², which outruns the depth everywhere; at 0.17 z² and at 0.1 z², the pixels the
        // box grown by 6 cm or less covers, and any pixel from the depth at which the reach
        // outruns the depth again, 5.28 m and 9.43 m.
        let ahead = Obstacle::cuboid(
            image.camera.position + image.camera.rotation * Vec3::new(0.1, 0.0, 0.45),
            Vec3::splat(0.05),
        );
        let every = shape_pixels(&image, &ahead, [0.0, 0.0, 0.6], &depths);
        assert_eq!((every.rows, every.columns), (0..height, 0..width));
        for (square, again) in [(0.17, 5.28), (0.1, 9.43)] {
            let Pixels {
                rows,
                columns,
                deep,
            } = shape_pixels(&image, &ahead, [0.0, 0.0, square], &depths);
            assert!(
                rows.len() < height && columns.len() < width,
                "{square}: {rows:?} {columns:?}"
            );
            assert!((deep - again).abs() < 0.02, "{square}: from {deep} m");
        }
    }

    /// A reading within the margin of a shape is the shape's where rounding leaves the shape's
    /// box short of it. A cylinder 2 m across lies a hair off the x axis: its rim reaches past
    /// its end along x by its radius times that hair, which its box, taken from the square root
    /// of a rounded value, leaves out. A reading 3.97 mm past the rim there lies within a margin
    /// of 4 mm of the cylinder and farther than that from its box.
    #[test]
    fn a_reading_past_a_box_that_rounding_cut_short_is_its_shapes() {
        let device = Device::cpu(&panda()).unwrap();
        let margin = [0.004, 0.0, 0.0];
        let (center, radius, half_height) = (Vec3::new(3.0, 0.0, 0.0), 1.0, 0.5);
        let one = Intrinsics {
            fx: 1.0,
            fy: 1.0,
            cx: 0.0,
            cy: 0.0,
        };
        let (mut short, mut flagged) = (0, 0);
        for step in 1..=30 {
            let tilt = 1e-5 * step as f32;
            let cylinder = Obstacle::new(
                Shape::Cylinder {
                    radius,
                    half_height,
                },
                Pose::new(
                    center,
                    Quat::from_rotation_y(std::f32::consts::FRAC_PI_2 - tilt),
                ),
            );
            // The rim's point farthest along x, and a reading 3.97 mm past it, alone in its
            // image.
            let axis = Vec3::new(tilt.cos(), 0.0, tilt.sin());
            let across = Vec3::new(tilt.sin(), 0.0, -tilt.cos());
            let reading = center + axis * half_height + across * radius + Vec3::X * 0.00397;
            let image = DepthImage {
                depth: &[1.0],
                width: 1,
                intrinsics: one,
                camera: Pose::new(reading - Vec3::Z, Quat::IDENTITY),
            };
            let point = image.point(0, None).expect("the one pixel reads");
            let within = cylinder.distance(point).value <= margin[0];
            let (_, upper) = cylinder.corners();
            short += usize::from(within && point.x > upper.x + margin[0]);
            let mask = RobotMask {
                on_robot: vec![false],
                spheres: vec![],
                held: vec![],
                padding: 0.0,
                shapes: vec![],
            };
            let mask = mask
                .with_shapes(&device, &image, &[cylinder], margin)
                .unwrap();
            assert_eq!(mask.on_robot[0], within, "a tilt of {tilt}");
            flagged += usize::from(within);
        }
        assert!(
            short > 0,
            "none of {flagged} readings within the margin lies past the box and the margin"
        );
    }

    /// Checks each row of `grid` against `image`: its span holds every voxel whose middle
    /// projects into the image, and reaches past the view by no more than the margin `view` moves
    /// each plane out by and a voxel. How many rows are empty, whole and partial, and how many
    /// voxels project.
    fn spans_against(grid: &Layout, image: &DepthImage, case: &str) -> ([usize; 3], usize) {
        let planes = view(image, grid);
        let top = grid.point(grid.points() - 1);
        let (nx, rows) = (grid.dims.x as usize, grid.points() / grid.dims.x as usize);
        // The planes in the camera's frame, and how far the span may reach past them, in
        // doubles.
        let Intrinsics { fx, fy, cx, cy } = image.intrinsics;
        let (width, height) = (image.width as f32, image.height() as f32);
        let sides_in_camera = [
            Vec3::Z,
            Vec3::new(fx, 0.0, cx + 0.5),
            Vec3::new(-fx, 0.0, width - cx - 0.5),
            Vec3::new(0.0, fy, cy + 0.5),
            Vec3::new(0.0, -fy, height - cy - 0.5),
        ]
        .map(|n| n.as_dvec3());
        let largest = [grid.origin, top, image.camera.position]
            .map(|p| p.abs().max_element())
            .into_iter()
            .fold(0.0, f32::max);
        let reach = f64::from((1e-4 * largest).max(1e-4)) * 1.01 + f64::from(grid.voxel);
        let to_camera = image.camera.rotation.as_dquat().inverse();
        let position = image.camera.position.as_dvec3();
        let (mut kinds, mut projected) = ([0; 3], 0);
        for r in 0..rows {
            let seen = span(&planes, image.camera.position, grid, r);
            for x in 0..nx {
                let p = grid.point(r * nx + x);
                if image.project(p).is_some() {
                    assert!(
                        seen.contains(&x),
                        "{case}, row {r}: voxel {x} projects, outside {seen:?}"
                    );
                    projected += 1;
                }
                if seen.contains(&x) {
                    let c = to_camera * (p.as_dvec3() - position);
                    for (side, n) in sides_in_camera.iter().enumerate() {
                        assert!(
                            n.dot(c) >= -n.length().max(1.0) * reach,
                            "{case}, row {r}: voxel {x} of {seen:?} past side {side}"
                        );
                    }
                }
            }
            kinds[match seen.len() {
                0 => 0,
                n if n == nx => 1,
                _ => 2,
            }] += 1;
        }
        (kinds, projected)
    }

    /// A row's span holds every voxel whose middle projects into the image, and reaches past the
    /// view by no more than its margin and a voxel. Of cameras posed at random inside, beside and
    /// outside a small map, looking in, out, along a face and away, with images from one pixel to
    /// 640 by 480 and focal lengths from a fifth of their width to three times it; of cameras on
    /// the map's points turned by quarter turns, whose sides run at 45 degrees through the points
    /// along whole rows, where a point projects or not by rounding alone; of each camera posed
    /// alike about a map 10 km from the origin whose voxels, 0.05 to 0.2 mm, are finer than a
    /// float's spacing there, where only a margin that grows with the coordinates holds what
    /// rounding moves a point; and of a camera whose focal length is far under a pixel, whose
    /// first column takes voxels a fraction of a millimeter past it by rounding alone.
    #[test]
    fn a_rows_span_holds_every_voxel_that_projects_into_the_image() {
        let grid = Layout {
            dims: UVec3::new(21, 17, 13),
            origin: Vec3::new(-0.43, 0.27, -0.11),
            voxel: 0.05,
        };
        let top = grid.point(grid.points() - 1);
        let (mut rng, mut fine) = (crate::rng::Rng::new(19), crate::rng::Rng::new(23));
        let depth = vec![1.0; 640 * 640];
        // A camera at `eye` looking along `forward`, turned `roll` about it.
        let look = |eye: Vec3, forward: Vec3, roll: f32| {
            let forward = forward.normalize();
            let right = forward.any_orthonormal_vector();
            let turn = Quat::from_mat3(&Mat3::from_cols(right, forward.cross(right), forward));
            Pose::new(eye, turn * Quat::from_rotation_z(roll))
        };
        let within = |rng: &mut crate::rng::Rng, grow: f32| {
            let mut at = |a: usize| rng.range(grid.origin[a] - grow, top[a] + grow);
            Vec3::new(at(0), at(1), at(2))
        };
        let (mut kinds, mut projected, mut on_sides, mut far_projected) = ([0; 3], 0, 0, 0);
        for k in 0..480 {
            let (image, sides) = if k % 3 == 0 {
                // On a point of the map's lattice, or one past it, turned by quarter turns, its
                // square image's sides 45 degrees off its axis.
                let at =
                    |rng: &mut crate::rng::Rng, n: u32| (rng.range(-3.0, n as f32 + 3.0)) as i32;
                let point = IVec3::new(
                    at(&mut rng, grid.dims.x),
                    at(&mut rng, grid.dims.y),
                    at(&mut rng, grid.dims.z),
                );
                let eye = grid.origin + point.as_vec3() * grid.voxel;
                let mut turns =
                    || (rng.range(0.0, 4.0) as i32) as f32 * std::f32::consts::FRAC_PI_2;
                let turn = Quat::from_rotation_z(turns())
                    * Quat::from_rotation_y(turns())
                    * Quat::from_rotation_x(turns());
                let side = [2, 8, 64, 640][k / 3 % 4];
                let f = side as f32 / 2.0;
                let image = DepthImage {
                    depth: &depth[..side * side],
                    width: side,
                    intrinsics: Intrinsics {
                        fx: f,
                        fy: f,
                        cx: f - 0.5,
                        cy: f - 0.5,
                    },
                    camera: Pose::new(eye, turn),
                };
                (image, true)
            } else {
                let (width, height) = [(1, 1), (8, 6), (64, 48), (37, 211), (640, 480)][k % 5];
                let middle = within(&mut rng, -0.2);
                let (eye, forward) = match k % 4 {
                    // Inside, looking in or out.
                    0 => (within(&mut rng, 0.0), middle - within(&mut rng, 0.0)),
                    // Beside a face, looking along it.
                    1 => {
                        let mut eye = within(&mut rng, 0.0);
                        let axis = k / 4 % 3;
                        eye[axis] = if k % 2 == 0 {
                            grid.origin[axis]
                        } else {
                            top[axis]
                        };
                        eye[axis] += rng.range(-0.03, 0.03);
                        let mut forward = Vec3::ZERO;
                        forward[(axis + 1 + k / 12 % 2) % 3] = if k % 8 < 4 { 1.0 } else { -1.0 };
                        (eye, forward)
                    }
                    // Outside, looking in or away.
                    2 => {
                        let eye = within(&mut rng, 1.5);
                        let toward = middle - eye;
                        (eye, if k % 8 < 4 { toward } else { -toward })
                    }
                    // Far off, looking in.
                    _ => {
                        let eye = within(&mut rng, 5.0);
                        (eye, middle - eye)
                    }
                };
                let fx = width as f32 * rng.range(0.2, 3.0);
                let image = DepthImage {
                    depth: &depth[..width * height],
                    width,
                    intrinsics: Intrinsics {
                        fx,
                        fy: fx * rng.range(0.5, 2.0),
                        cx: rng.range(-0.5, width as f32 - 0.5),
                        cy: rng.range(-0.5, height as f32 - 0.5),
                    },
                    camera: look(eye, forward, rng.range(0.0, 6.3)),
                };
                (image, false)
            };
            let image = image.rigid();
            let (seen, voxels) = spans_against(&grid, &image, &format!("camera {k}"));
            for (all, one) in kinds.iter_mut().zip(seen) {
                *all += one;
            }
            projected += voxels;
            on_sides += if sides { voxels } else { 0 };
            // The camera posed alike about a map 10 km off, its voxels finer than a float's
            // spacing there.
            let far = Layout {
                origin: Vec3::new(9_000.0, -4_000.0, 1_500.0),
                voxel: fine.range(5e-5, 2e-4),
                ..grid
            };
            let eye = far.origin + (image.camera.position - grid.origin) * (far.voxel / grid.voxel);
            let image = DepthImage {
                camera: Pose::new(eye, image.camera.rotation),
                ..image
            };
            far_projected += spans_against(&far, &image, &format!("camera {k}, 10 km off")).1;
        }
        // A focal length far under a pixel: in the rows at y = 0, the voxels from x = 0.2 m on
        // lie a fraction of a millimeter left of the image, and project into its first column by
        // rounding alone.
        let (lo, hi) = (Vec3::new(0.0, -0.05, -0.05), Vec3::new(1.95, 0.05, 0.05));
        let line = OccupancyMap::try_new(lo, hi, 0.05).unwrap().grid;
        let image = DepthImage {
            depth: &depth[..640 * 480],
            width: 640,
            intrinsics: Intrinsics {
                fx: 1e-4,
                fy: 525.0,
                cx: -0.5,
                cy: 239.5,
            },
            camera: Pose::new(
                Vec3::new(-0.5, -2e-4, 0.0),
                Quat::from_mat3(&Mat3::from_cols(Vec3::NEG_Y, Vec3::NEG_Z, Vec3::X)),
            ),
        }
        .rigid();
        for z in 0..line.dims.z {
            for x in 4..line.dims.x {
                let p = line.point(line.index(UVec3::new(x, 1, z)));
                let column = image.project(p).map(|(i, _)| i % 640);
                assert_eq!(column, Some(0), "the voxel at {p}");
            }
        }
        spans_against(&line, &image, "a focal length of 1e-4");
        let [empty, whole, partial] = kinds;
        assert!(
            empty > 30_000 && whole > 7_000 && partial > 15_000,
            "{empty} rows empty, {whole} whole, {partial} partial"
        );
        assert!(
            projected > 250_000 && on_sides > 60_000 && far_projected > 250_000,
            "{projected} voxels project, {on_sides} for cameras on the lattice, {far_projected} 10 km off"
        );
    }

    /// Classification projects points in floating point, so a point within rounding of a pixel's
    /// edge or of a depth may land either way on different devices; in a dense image, a handful.
    /// Maps show it directly: grids spread each such point over its neighbours' distances.
    #[test]
    fn every_device_classifies_depth_images_alike() {
        let robot = panda();
        let gpu =
            Device::gpu(&robot).or_else(|e| match e.to_string().contains("software renderer") {
                true => Device::gpu_named(&robot, "llvmpipe"),
                false => Err(e),
            });
        let gpu = match gpu {
            Ok(gpu) => gpu,
            Err(e) if std::env::var("BATCHPLAN_REQUIRE_GPU").is_err() => {
                return eprintln!("skipping GPU: {e}");
            }
            Err(e) => panic!("no GPU: {e}"),
        };
        let cpu = Device::cpu(&robot).unwrap();
        let (table, intrinsics, camera) = table_image();
        // The arm's spheres before the table, as a camera that sees the arm reads them.
        let spheres = robot.spheres(robot.default_q());
        let depth: Vec<f32> = (0..table.len())
            .map(|i| {
                let (u, v) = ((i % 640) as f32, (i / 640) as f32);
                let ray = camera.rotation
                    * Vec3::new(
                        (u - intrinsics.cx) / intrinsics.fx,
                        (v - intrinsics.cy) / intrinsics.fy,
                        1.0,
                    );
                let hits = spheres.iter().filter_map(|&[x, y, z, r]| {
                    let from = camera.position - Vec3::new(x, y, z);
                    let (b, c) = (ray.dot(from), from.length_squared() - r * r);
                    let disc = b * b - ray.length_squared() * c;
                    (disc >= 0.0).then(|| (-b - disc.sqrt()) / ray.length_squared())
                });
                hits.fold(table[i], f32::min)
            })
            .collect();
        let image = DepthImage {
            depth: &depth,
            width: 640,
            intrinsics,
            camera,
        };
        let mask = image
            .robot_mask(&robot, robot.default_q(), 0.02, &[])
            .unwrap();
        assert!(
            mask.on_robot.iter().filter(|&&on| on).count() > 10_000,
            "the camera should see the arm"
        );
        let table = DepthImage {
            depth: &table,
            ..image
        };
        let grid = layout(
            Vec3::new(-0.6, -0.6, -0.1),
            Vec3::new(0.6, 0.6, 1.0),
            &SdfOptions {
                voxel: 0.01,
                padding: 0.0,
            },
        )
        .unwrap();
        // The image with the arm masked out, then the table without the arm before it: the
        // log-odds after each.
        let fused = |device: &Device| {
            let mut log_odds = vec![UNOBSERVED; grid.points()];
            device
                .integrate(
                    &grid,
                    &mut log_odds,
                    &image,
                    Some(&mask),
                    Weighing::Evidence,
                )
                .unwrap();
            let masked = log_odds.clone();
            device
                .integrate(&grid, &mut log_odds, &table, None, Weighing::Evidence)
                .unwrap();
            [masked, log_odds]
        };
        let (cpu_fused, gpu_fused) = (fused(&cpu), fused(&gpu));
        let [masked, both] = &cpu_fused;
        let count = |log_odds: &[i8], l: i8| log_odds.iter().filter(|&&x| x == l).count();
        assert!(
            count(masked, SHADOWED) > 1_000,
            "the arm should hide space no image has seen"
        );
        assert!(
            count(masked, OCCLUDED) > 1_000,
            "the table should hide space below it"
        );
        assert!(
            count(both, HIT + HIT) > 2_000,
            "the table should be hit twice"
        );
        assert!(
            count(both, HIT) > 2_000,
            "the arm should hide part of the table the first time"
        );
        assert!(
            count(both, MISS + MISS) > 100_000,
            "the space in front of the table should be cleared twice"
        );
        assert!(
            count(both, OCCLUDED) > count(masked, OCCLUDED),
            "the table should hide space below it that the arm hid"
        );
        for (a, b) in cpu_fused.iter().zip(&gpu_fused) {
            let differ = a.iter().zip(b).filter(|(a, b)| a != b).count();
            eprintln!("{}: {differ} of {} log-odds differ", gpu.name(), a.len());
            assert!(
                differ * 2000 <= a.len(),
                "{differ} of {} log-odds differ",
                a.len()
            );
        }
        // An unaligned map inside the camera frustum straddling the table and arm exercises the
        // padded log-odds upload path, mid-word row and plane wraps (`nx = 15`, `nx * ny = 195`,
        // `points = 2145`, all not divisible by 4), trailing partial word, and reused staging
        // across shrinking readbacks beside the 4-aligned `grid` above.
        assert!(
            grid.points().is_multiple_of(4),
            "aligned map exercises the direct four-aligned upload path"
        );
        let unaligned = Layout {
            dims: UVec3::new(15, 13, 11),
            voxel: 0.03,
            origin: Vec3::new(-0.25, -0.25, -0.05),
        };
        assert!(
            !unaligned.points().is_multiple_of(4),
            "unaligned map exercises padded upload and mid-word row/plane wraps"
        );
        let fuse_unaligned = |device: &Device| {
            let mut log_odds = vec![UNOBSERVED; unaligned.points()];
            device
                .integrate(
                    &unaligned,
                    &mut log_odds,
                    &image,
                    Some(&mask),
                    Weighing::Evidence,
                )
                .unwrap();
            let masked = log_odds.clone();
            device
                .integrate(&unaligned, &mut log_odds, &table, None, Weighing::Evidence)
                .unwrap();
            [masked, log_odds]
        };
        for (a, b) in fuse_unaligned(&cpu).iter().zip(&fuse_unaligned(&gpu)) {
            let differ = a.iter().zip(b).filter(|(a, b)| a != b).count();
            assert!(
                differ * 2000 <= a.len(),
                "unaligned map: {differ} of {} log-odds differ",
                a.len()
            );
            assert_eq!(
                a.last(),
                b.last(),
                "unaligned map: trailing partial word must match CPU"
            );
        }
    }

    #[test]
    fn a_maps_occupied_voxels_are_found_wherever_they_lie_in_a_stride() {
        // 5 x 6 x 7 voxels, not a whole number of strides: occupied at the first voxel, on both
        // sides of where strides meet, alone in a stride, and at the last voxel, in the short
        // stride that ends the map. They come as reading every voxel in turn finds them.
        let mut map = OccupancyMap::try_new(Vec3::ZERO, Vec3::new(0.04, 0.05, 0.06), 0.01).unwrap();
        let voxels = map.log_odds.len();
        assert!(
            voxels > 3 * STRIDE && !voxels.is_multiple_of(STRIDE),
            "{voxels} voxels"
        );
        let last = voxels - 1;
        assert!(
            last / STRIDE == voxels / STRIDE,
            "the last voxel lies in the short stride"
        );
        for n in [0, STRIDE - 1, STRIDE, 2 * STRIDE + 7, last] {
            map.log_odds[n] = 1;
        }
        // Free, and never observed in each of its ways: none of them is occupied.
        map.log_odds[1] = -1;
        for (n, l) in [UNOBSERVED, SHADOWED, OCCLUDED, APART]
            .into_iter()
            .enumerate()
        {
            map.log_odds[STRIDE + 1 + n] = l;
        }
        let each = (0..voxels).filter(|&n| observed(map.log_odds[n]) && map.log_odds[n] > 0);
        let in_turn: Vec<Vec3> = each.map(|n| map.grid.point(n)).collect();
        assert_eq!(in_turn.len(), 5);
        assert_eq!(map.occupied(), in_turn);
    }
}
