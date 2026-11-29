//! Grasps of what was seen ([`grasps_on`]): a parallel gripper's grasps from points on an object's
//! surfaces and the normals out of them ([`Surface`]), whatever its shape.
//!
//! A grasp closes on two patches of surface that face away from each other, no farther apart than
//! the fingers open, with the line between them inside both friction cones: the condition under
//! which two fingers that press with friction hold an object against any push (Nguyen's
//! force closure for two soft fingers). Without a shell both patches must have been seen: a
//! surface with nothing seen behind it gives no grasp, since where its other side lies is a guess.
//! A thin wall, a handle and a box's faces are found alike, with no shape assumed.
//!
//! A wall seen from one side only is closed on where the cameras saw past it
//! ([`SurfaceGraspOptions::shell`]): a ray that reached something farther crossed empty space, so
//! where the line in from a patch meets space every ray around it went past ([`Free`]), within the
//! shell and with nothing of the object seen facing along the line before it, the wall has ended,
//! and its other side lies between. The second contact goes there, the other side taken parallel to
//! the side seen, and a wall is never taken thicker than the gripper grasps. Inside a solid no ray
//! goes, so none is assumed there: a box seen from one side is closed on only across all of it,
//! where the cameras saw past its far side. The space found lies past where the wall ends by what
//! the rays leave unseen, so a shell must be that much thicker than the wall. A wall that leans is
//! closed on level as well, where the level line through the patch is inside its friction cone: the
//! hand then comes straight down across a flared rim, where one closing along the wall's normal
//! leans as the wall does.
//!
//! From each seed point the search goes in along the normal, through every surface that faces the
//! other way within the opening: a cup seen from outside gives its wall, grasped with one finger
//! inside, and its whole width, grasped around it. Patches are a fingertip's size
//! ([`SurfaceGraspOptions::contact`]), each the mean of the points in it, so noise in single points
//! and their normals averages out. Where two patches lean toward each other, as a wedge's faces,
//! the line is the one that splits the angle between their normals.
//!
//! The hand is the robot's own: its collision spheres at each grasp and along the straight way
//! in to it lie clear of every point, the object's and the rest, except that its fingers may be
//! in what they close on. Seeds run in parallel on the device's threads, then pairs; the points
//! the hand is checked against are those near the object, kept cell by cell ([`Near`]), and a
//! check stops at the first point in the way.
//!
//! Fingers that may come in narrower ([`SurfaceGraspOptions::narrow`]) are taken to slide along the
//! closing line, as a parallel gripper's do. A finger's sphere is in a point over one stretch of
//! that slide, so a pass over the points near the slide marks every opening the sphere is in
//! something at, and stops once none is left: a grasp that is refused costs about what the open
//! hand's check does, and one that is found a pass over each finger's whole slide.
//!
//! A grasp comes in at the opening farthest from what is not the object's, the floor included,
//! which a planner lets no finger touch and knows less finely than the points do: with something
//! within the fingers' own travel of the open fingers, the narrowest the hand is clear at. Of
//! openings as far from all that, it takes the one with the most room from the object's other
//! sides, as many steps from the first at which the hand would be in anything farther apart as from
//! the first nearer, the patches at the last; of those, the widest. So a finger inside a bowl
//! stands midway between its walls, and a box with nothing near is grasped open. Where the open
//! hand is clear at no depth, the hand comes in as deep as it is clear narrower.
//!
//! A point to close on ([`SurfaceGraspOptions::close_on`]) adds, after the ordinary grasps,
//! approaches about the contact pairs near it at angles fine enough that the point moves at most
//! 2 mm a step, those whose fingers close on it, and then each grasp that encloses it drawn back
//! 2 mm at a time while `overlap` of the fingers stays on the patches, each checked again as any
//! grasp is.
//!
//! Whether a finger meets the object before its patch ([`SurfaceGraspOptions::first_touch`]) is a
//! sweep of the finger over the object's patches: the means of its readings in cells a patch wide
//! that hold three or more, so that a reading or two off the surface by a stereo camera's noise is
//! none. A part of the object no camera saw, or one seen with fewer readings than that in every
//! such cell, as a wall read sparser than every 3 mm or a lip that cells' sides split, is met
//! unnoticed.

use std::collections::{HashMap, HashSet};
use std::f32::consts::{FRAC_PI_2, PI, SQRT_2, TAU};
use std::ops::Range;

use glam::{Mat3, Quat, UVec3, Vec2, Vec3};
use parry3d::utils::SymmetricEigen3;
use rayon::prelude::*;

use crate::device::Device;
use crate::error::{Result, ensure_input, input};
use crate::gripper::Gripper;
use crate::robot::HandSphere;
use crate::sdf::{DepthImage, RobotMask, SdfGrid};
use crate::types::{Pose, Screw};
use crate::world::Obstacle;

/// Points on the surfaces seen and the normals out of them, in one frame: what [`grasps_on`]
/// finds grasps on.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Surface {
    /// Points on surfaces (meters).
    pub points: Vec<Vec3>,
    /// Per point, the unit normal out of its surface, toward where it was seen from, or zero
    /// where how the surface faces is not known: no finger presses there, and the point is kept
    /// clear of or closed on like the rest. Each must be unit or zero; only the object's are
    /// read.
    pub normals: Vec<Vec3>,
    /// Per point, whether it lies on the object to grasp: grasps close on the object's points
    /// alone, and nothing else may lie between the fingers. Empty: every point does.
    pub object: Vec<bool>,
    /// Per point, where it was seen from (the camera's position): the ray from there to the point
    /// crossed empty space, which tells [`SurfaceGraspOptions::shell`] where a wall seen from one
    /// side has ended. The points seen from exactly one place make one view, of the nearest reading
    /// in each direction; a view needs at least nine readings over the object and what lies around
    /// it, so a cloud from a moving sensor, each point with a place of its own, shows nothing and
    /// gives no grasp of one side. Not finite where it is not known (as `join` leaves it,
    /// infinite); empty: not known for any point.
    pub seen_from: Vec<Vec3>,
}

impl Surface {
    /// What one depth image sees: a point for each reading off the robot, seen from the camera,
    /// and for each that shows the object (`object`, a flag per pixel; empty: every pixel does),
    /// the normal of the plane through the readings within `radius` of it (meters; about a
    /// fingertip's patch, 5 mm), toward the camera. A reading whose neighbors within `radius` are
    /// too few or lie on one line, as along an edge seen end on, has no normal. Two views of one
    /// scene make one surface with [`Surface::join`]. The image's rows are read on the device's
    /// threads, and the points come row by row whatever their number.
    pub fn from_depth(
        device: &Device,
        image: &DepthImage<'_>,
        object: &[bool],
        robot: Option<&RobotMask>,
        radius: f32,
    ) -> Result<Self> {
        image.check_with(robot)?;
        ensure_input!(
            object.is_empty() || object.len() == image.depth.len(),
            "{} object flags for {} pixels",
            object.len(),
            image.depth.len()
        );
        ensure_input!(
            radius > 0.0 && radius.is_finite(),
            "a finite positive radius, got {radius} m"
        );
        let image = &image.rigid();
        let (width, height) = (image.width, image.depth.len() / image.width);
        // One row's readings off the robot, those that show the object with their normals.
        let read = |seen: &[Option<Vec3>], v: usize| {
            let mut row = Surface::default();
            for u in 0..width {
                let i = v * width + u;
                let Some(at) = seen[i] else {
                    continue;
                };
                let shows = object.is_empty() || object[i];
                let mut normal = Vec3::ZERO;
                if shows {
                    // The pixels a patch of `radius` covers at this depth, seen square on.
                    let depth = image.depth[i];
                    let reach =
                        (radius * image.intrinsics.fx.max(image.intrinsics.fy) / depth).ceil();
                    let reach = (reach as usize).clamp(1, WINDOW);
                    let rows = v.saturating_sub(reach)..=(v + reach).min(height - 1);
                    let near = rows.flat_map(|row| {
                        let columns = u.saturating_sub(reach)..=(u + reach).min(width - 1);
                        columns.filter_map(move |column| seen[row * width + column])
                    });
                    let near = near.filter(|p| p.distance_squared(at) <= radius * radius);
                    normal = plane(near, at, image.camera.position).unwrap_or(Vec3::ZERO);
                }
                row.points.push(at);
                row.normals.push(normal);
                if !object.is_empty() {
                    row.object.push(shows);
                }
            }
            row
        };
        let rows: Vec<Surface> = device.install(|| {
            let pixels = (0..image.depth.len()).into_par_iter();
            let seen: Vec<Option<Vec3>> = pixels.map(|i| image.point(i, robot)).collect();
            let rows = (0..height).into_par_iter();
            rows.map(|v| read(&seen, v)).collect()
        });
        let mut surface = Surface::default();
        for row in rows {
            surface.points.extend(row.points);
            surface.normals.extend(row.normals);
            surface.object.extend(row.object);
        }
        surface.seen_from = vec![image.camera.position; surface.points.len()];
        Ok(surface)
    }

    /// The surface `points` lie on, all of them the object's, as seen from `seen_from`: each with
    /// the normal of the plane through the points within `radius` of it (meters), toward
    /// `seen_from`, or none where they are too few or lie on one line. `seen_from` is taken as
    /// where one camera saw every point from, the space between it and each point empty, which
    /// [`SurfaceGraspOptions::shell`] closes on: a cloud fused from several views and given one
    /// place would read as one camera's view, and must be grasped with `shell: None`.
    pub fn from_points(points: &[Vec3], seen_from: Vec3, radius: f32) -> Result<Self> {
        if let Some(k) = points.iter().position(|p| !p.is_finite()) {
            return Err(input!("point {k} is not finite, got {}", points[k]));
        }
        ensure_input!(
            seen_from.is_finite(),
            "where the points were seen from must be finite, got {seen_from}"
        );
        ensure_input!(
            radius > 0.0 && radius.is_finite(),
            "a finite positive radius, got {radius} m"
        );
        let cells = Cells::new(points, radius, |_| true);
        let mut near = vec![];
        let normals = points
            .iter()
            .map(|&at| {
                cells.within(points, at, at, radius, &mut near);
                let near = near.iter().map(|&(_, i)| points[i]);
                plane(near, at, seen_from).unwrap_or(Vec3::ZERO)
            })
            .collect();
        Ok(Surface {
            points: points.to_vec(),
            normals,
            object: vec![],
            seen_from: vec![seen_from; points.len()],
        })
    }

    /// Points over the surfaces of known `shapes`, each with the unit normal out of its shape, as
    /// a simulator or a caller has them: what cameras that saw every side would read. Every point
    /// of a box's, ball's, cylinder's or capsule's surface lies within half of `spacing` (meters)
    /// of one, so that a disk that wide, and so each cell that wide, wholly over a top seen from
    /// above holds one, however the shape is turned: for [`rests_on`](crate::rests_on) and
    /// [`falls_into`](crate::falls_into), [`RestOptions::touching`](crate::RestOptions::touching),
    /// the cells they read the support in. The points lie a step of `spacing` over root two apart,
    /// which puts every point of a square lattice within half of `spacing` of one of its corners.
    /// A distance grid's surface is where its distance is zero, which lies outside what it was
    /// built from by up to half a voxel's diagonal, as a grid errs toward collision; its points
    /// are a lattice that fine moved onto it, and cover it about as closely. A point inside
    /// another of the shapes is left out, so that shapes which overlap, as a bin's walls on its
    /// floor, give the surface of what they make together. Every point is the object's, and where
    /// it was seen from is not known.
    ///
    /// Every point of a shape is sampled, so a floor's slab gives its whole top: pass the shapes
    /// about where the object goes. Shapes that would give more points than the top and bottom of
    /// the widest support `rests_on` reads (four million cells) at two points a cell are an
    /// `Error::Input` naming the largest, as is a `spacing` that is not finite and positive.
    pub fn from_shapes(shapes: &[Obstacle], spacing: f32) -> Result<Self> {
        ensure_input!(
            spacing > 0.0 && spacing.is_finite(),
            "a finite positive spacing, got {spacing} m"
        );
        let step = spacing / SQRT_2;
        let counts: Vec<f64> = shapes.iter().map(|s| estimated(s, step)).collect();
        let total: f64 = counts.iter().sum();
        if let Some(k) = (0..shapes.len()).max_by(|&a, &b| counts[a].total_cmp(&counts[b]))
            && total > MOST_POINTS
        {
            return Err(input!(
                "shape {k} gives about {:.0} points at a spacing of {spacing} m, and the {} shapes \
                 together about {total:.0}, more than {MOST_POINTS}: pass the shapes about where \
                 the object goes, or a wider spacing; got {:?}",
                counts[k],
                shapes.len(),
                shapes[k]
            ));
        }
        let bounds: Vec<_> = shapes.iter().map(Obstacle::bounds).collect();
        let mut surface = Surface::default();
        let mut sampled = vec![];
        for (k, shape) in shapes.iter().enumerate() {
            sampled.clear();
            on_shape(shape, step, &mut sampled);
            for &(point, normal) in &sampled {
                let inside = |j: usize| {
                    let b = &bounds[j];
                    j != k
                        && point.cmpge(b.lower_corner).all()
                        && point.cmple(b.upper_corner).all()
                        && shapes[j].distance(point).value < -ROUNDING
                };
                if (0..shapes.len()).any(inside) {
                    continue;
                }
                surface.points.push(point);
                surface.normals.push(normal);
            }
        }
        Ok(surface)
    }

    /// Adds `other`'s points after this surface's: two views of one scene as one surface. Where
    /// one of the two says which of its points are the object's and the other does not, every
    /// point of the other is; where one says where its points were seen from and the other does
    /// not, the other's are not known (infinite).
    pub fn join(&mut self, other: Surface) {
        if !(self.object.is_empty() && other.object.is_empty()) {
            if self.object.is_empty() {
                self.object = vec![true; self.points.len()];
            }
            if other.object.is_empty() {
                self.object
                    .extend(std::iter::repeat_n(true, other.points.len()));
            } else {
                self.object.extend(&other.object);
            }
        }
        if !(self.seen_from.is_empty() && other.seen_from.is_empty()) {
            if self.seen_from.is_empty() {
                self.seen_from = vec![Vec3::INFINITY; self.points.len()];
            }
            if other.seen_from.is_empty() {
                self.seen_from
                    .extend(std::iter::repeat_n(Vec3::INFINITY, other.points.len()));
            } else {
                self.seen_from.extend(&other.seen_from);
            }
        }
        self.points.extend(other.points);
        self.normals.extend(other.normals);
    }

    /// This surface moved rigidly by `by`: every point, normal and place it was seen from, as a
    /// thing seen where it stood is where a hand has carried it. Each point and place seen from
    /// is placed by `by` and each normal turned by it; the object's flags stay as they are, and a
    /// place seen from that is not known stays unknown. A pose that is not finite with a unit
    /// rotation (`Pose::is_unit`) is an `Error::Input`.
    pub fn moved(&self, by: Pose) -> Result<Self> {
        ensure_input!(
            by.is_unit(),
            "a surface is moved by a finite pose with a unit rotation, got {by:?}"
        );
        let by = by.rigid();
        let place = |p: &Vec3| by.position + by.rotation * *p;
        let seen_from = (self.seen_from.iter())
            .map(|p| match p.is_finite() {
                true => place(p),
                false => *p,
            })
            .collect();
        Ok(Surface {
            points: self.points.iter().map(place).collect(),
            normals: self.normals.iter().map(|n| by.rotation * *n).collect(),
            object: self.object.clone(),
            seen_from,
        })
    }
}

/// The most pixels to either side of a reading its plane is sought among: enough for the
/// readings within 5 mm of one 10 cm from a camera of 600 pixels' focal length.
const WINDOW: usize = 32;

/// The unit normal of the plane nearest the points `near`, toward `toward` from `at`: the
/// direction they spread least along. `None` for fewer than three, for points on one line, whose
/// plane is anyone's guess, and for points that lie near no plane.
fn plane(near: impl Iterator<Item = Vec3>, at: Vec3, toward: Vec3) -> Option<Vec3> {
    let (mut count, mut sum, mut squares) = (0, Vec3::ZERO, Mat3::ZERO);
    for p in near {
        let d = p - at;
        count += 1;
        sum += d;
        squares += Mat3::from_cols(d * d.x, d * d.y, d * d.z);
    }
    if count < 3 {
        return None;
    }
    let mean = sum / count as f32;
    let spread = squares * (1.0 / count as f32)
        - Mat3::from_cols(mean * mean.x, mean * mean.y, mean * mean.z);
    let size = spread.x_axis.x + spread.y_axis.y + spread.z_axis.z;
    if size <= 0.0 {
        return None;
    }
    // Ascending, the plane's normal first, of the spread scaled to a sum of one.
    let eigen = SymmetricEigen3::new(spread * (1.0 / size));
    let [least, middle, _] = eigen.eigenvalues.to_array();
    // On one line, with no spread across it to speak of, or as far off a plane as across it.
    if middle <= 1e-2 || least > 0.5 * middle {
        return None;
    }
    let normal = eigen.eigenvectors.x_axis.try_normalize()?;
    Some(if normal.dot(toward - at) < 0.0 {
        -normal
    } else {
        normal
    })
}

/// A grasp [`grasps_on`] found.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct Grasp {
    /// The hand's IK frame in the surface's frame, as [`SurfaceGraspOptions`] has it: between the
    /// fingertips, its z axis out of the hand and its y axis along the closing direction.
    pub pose: Pose,
    /// Where the fingers press, in the surface's frame: the first on the side the frame's y axis
    /// points from. On the frame's y axis, or ahead of it along its z axis where the hand is
    /// drawn back to stay clear.
    pub contacts: [Vec3; 2],
    /// Whether one of the two contacts was not seen ([`SurfaceGraspOptions::shell`]): it is where
    /// the cameras saw past the wall, so the wall ends at or before it.
    pub one_sided: bool,
    /// How far apart the fingers come in to it (meters): [`Gripper::opening`], or less where
    /// they may come in narrower ([`SurfaceGraspOptions::narrow`]) and that keeps them farther from
    /// what stands around.
    pub opening: f32,
}

impl Grasp {
    /// How far apart the two points it closes on are (meters): what the fingers close to, or
    /// for a [`one_sided`](Self::one_sided) grasp the most they may, the wall being no thicker.
    #[must_use]
    pub fn width(&self) -> f32 {
        (self.contacts[1] - self.contacts[0]).length()
    }

    /// How far it closes across what no camera saw (meters): its [`width`](Self::width) where it
    /// is [`one_sided`](Self::one_sided), 0 where both contacts were seen. As a
    /// [`Hold::cost`](crate::Hold::cost), a pick's plans come those closing on two seen patches
    /// first, then those of the least unseen span.
    #[must_use]
    pub fn unseen_span(&self) -> f32 {
        if self.one_sided { self.width() } else { 0.0 }
    }

    /// Whether a ball in the surface's frame lies wholly in the gap this grasp closes, along
    /// its y axis. The ball's projection must fit inside the silhouette of a finger sphere on
    /// either side, and clear every sphere of the hand at the opening the grasp chose. Pass
    /// the gripper `grasps_on` found it with.
    #[must_use]
    pub fn closes_on(&self, gripper: &Gripper, at: Vec3, radius: f32) -> bool {
        self.closes_on_spheres(gripper.spheres(), gripper.opening(), at, radius)
    }

    /// [`closes_on`](Self::closes_on) for a hand of spheres `hand` whose pads stand
    /// `loaded_opening` apart as loaded.
    fn closes_on_spheres(
        &self,
        hand: &[HandSphere],
        loaded_opening: f32,
        at: Vec3,
        radius: f32,
    ) -> bool {
        if !(at.is_finite()
            && radius.is_finite()
            && radius >= 0.0
            && self.pose.is_unit()
            && self.opening > 0.0
            && loaded_opening.is_finite()
            && self.opening <= loaded_opening)
        {
            return false;
        }
        let pose = self.pose.rigid();
        let p = pose.rotation.conjugate() * (at - pose.position);
        if p.y.abs() + radius > self.opening * 0.5 {
            return false;
        }
        let inward = (loaded_opening - self.opening) * 0.5;
        let (mut left, mut right) = (false, false);
        for sphere in hand {
            let center = sphere.center - Vec3::Y * sphere.side * inward;
            let delta = p - center;
            if delta.length_squared() < (sphere.radius + radius).powi(2) {
                return false;
            }
            let across = Vec2::new(delta.x, delta.z);
            if sphere.radius >= radius
                && across.length_squared() <= (sphere.radius - radius).powi(2)
            {
                left |= sphere.side < 0.0 && delta.y > 0.0;
                right |= sphere.side > 0.0 && delta.y < 0.0;
            }
        }
        left && right
    }
}

/// The fewest points a patch a fingertip presses on holds: fewer say too little of where the
/// surface is and how it faces.
const SUPPORT: usize = 3;

/// The nearest two patches may be (meters): closer, they are one surface's noise, not two sides.
const THINNEST: f32 = 0.0025;

/// How far a hand that is not clear is drawn back at a time (meters).
const BACK: f32 = 0.002;

/// How many openings fingers that may come in narrower ([`SurfaceGraspOptions::narrow`]) are tried
/// at, evenly from as far as they open to closed: few enough that a call's grasps share them, and 5
/// mm apart for a hand that opens 8 cm, a quarter of a fingertip's patch to each finger.
const OPENINGS: i32 = 16;

/// The smallest contact or preshape whose width a measured hand must be able to reach.
pub(crate) fn smallest_gap(capacity: f32) -> f32 {
    let step = capacity / (2 * OPENINGS) as f32;
    THINNEST.min(capacity - 2.0 * last_opening(capacity, THINNEST, step) as f32 * step)
}

fn last_opening(capacity: f32, width: f32, step: f32) -> i32 {
    (((capacity - width) / 2.0 / step + 1e-3) as i32).clamp(0, OPENINGS - 1)
}

/// The openings a hand whose pads stand `gap` apart as loaded and that grasps up to `capacity`
/// comes in at where it may come in narrower, widest first, as [`narrowed`] steps them: `gap`,
/// then 15/16 of `capacity` and each sixteenth of it less, to 1/16.
pub(crate) fn openings(gap: f32, capacity: f32) -> Vec<f32> {
    let step = capacity / (2 * OPENINGS) as f32;
    let at = |k: i32| {
        let origin = if k > 0 { capacity } else { gap };
        origin - 2.0 * k as f32 * step
    };
    (0..OPENINGS).map(at).collect()
}

/// How [`grasps_on`] proposes grasps of what cameras see for a parallel gripper whose IK frame
/// lies between its fingertips, its z axis pointing out of the hand and its y axis along the
/// fingers' closing direction. The gripper gives the widths, the pads' friction and the hand's
/// spheres.
#[derive(Clone, Copy, Debug)]
pub struct SurfaceGraspOptions {
    /// The directions each pair of patches is grasped from around the line between them: 8.
    pub turns: usize,
    /// A height the hand's frame and its open fingers stay above, in the surface's frame
    /// (meters): the top of the table the object stands on, and room to spare. The fingers are
    /// taken at the opening each grasp comes in with, reaching as far past the frame as the
    /// hand's spheres do, so one sits lower where the closing direction is not level; a grasp
    /// that would take them lower is drawn back, and left out where that leaves less than
    /// `overlap` of the fingers on the patches. `None` for no floor.
    pub floor: Option<f32>,
    /// The least of the fingers that stays on the patches they close on where the hand is drawn
    /// back to stay clear (meters): 1 cm.
    pub overlap: f32,
    /// The radius of the patch a fingertip presses on, for grasps of a surface (meters): 5 mm.
    /// A patch is the mean of the points within it, and surfaces nearer each other than this
    /// along a closing line count as one.
    pub contact: f32,
    /// How far the hand comes in straight along its z axis to a grasp of a surface, a way that
    /// must be clear of what was seen (meters): 10 cm, a pick's `approach`.
    pub approach: f32,
    /// The thickest wall seen from one side only that a grasp of a surface may close across
    /// (meters): `Some(f32::INFINITY)`, a wall as thick as the gripper grasps; 1.5 cm suits a
    /// bowl's rim seen from above. `None` closes only on patches seen from both sides, as a cloud
    /// fused from several views and given one place needs
    /// ([`Surface::from_points`](crate::Surface::from_points)). The far contact goes where the
    /// cameras saw past the wall ([`Surface::seen_from`](crate::Surface::seen_from)), so the
    /// grasp's [`width`](Grasp::width) is the most the wall can be and the grasp is
    /// [`one_sided`](Grasp::one_sided). A wall that leans is closed on level as well, where the
    /// gripper's friction allows. These grasps come after those of two patches seen, among the
    /// ordinary grasps and again among those [`close_on`](Self::close_on) adds.
    pub shell: Option<f32>,
    /// Whether the fingers may come in to a grasp of a surface less open than the gripper's
    /// [`opening`](crate::Gripper::opening): false. With it, for a gripper whose jaws slide
    /// ([`Gripper::sliding`](crate::Gripper::sliding); others are an input error), each grasp is
    /// checked at [`Gripper::openings`](crate::Gripper::openings), never with a finger nearer its
    /// patch than 2.5 mm, and given the [`Grasp::opening`](crate::Grasp::opening) that keeps the
    /// fingers farthest from what is not the object's, the floor included. A grasp the open hand
    /// has stays where it is. Lock the fingers there for the pick
    /// ([`Hold::new`](crate::Hold::new)); a call's grasps share at most sixteen openings.
    pub narrow: bool,
    /// A point to grip a surface near, in its frame: `None`, the pairs of patches spread over the
    /// object. With a point, within each of the tiers [`grasps_on`](crate::grasps_on) orders its
    /// grasps by, the pairs whose middles lie nearest it come first, the squarest first of two as
    /// near. It orders the grasps and finds no others.
    pub near: Option<Vec3>,
    /// A point to enclose between the pads in surface grasps. After the ordinary grasps come
    /// intermediate approaches sampled around nearby contact pairs, only those whose fingers close
    /// on this point, and last shallower insertions of point-enclosing grasps, which keep the
    /// contact patches and the required overlap. Ordinary grasps come first, including ones that
    /// miss the point.
    pub close_on: Option<Vec3>,
    /// How far the hand's spheres stay from what they do not close on, on their way in to a grasp
    /// of a surface and at it (meters): 0, a hand is clear that touches nothing. The hand is drawn
    /// back to where it has that room, while `overlap` of its fingers stays on the patches, or its
    /// grasp is left out; fingers that may come in narrower ([`narrow`](Self::narrow)) keep it too.
    /// 2.5 mm suits a world of distance grids a few millimeters fine, which err toward collision.
    pub clearance: f32,
    /// Whether, within each turn of the grasps of two seen sides and again of one, those of a
    /// surface whose fingers close onto their patches before they meet any other part of what was
    /// seen of the object come first, so from above still comes before a turn to either side: true.
    /// A finger that meets a wall leaning over its patch, as a flared bowl's, closes there instead,
    /// a finger's length from the other contact, and the object turns in the hand as it is lifted:
    /// such grasps come after the rest, none left out. `false` keeps each turn's grasps as they
    /// came and saves a sweep of each finger of each grasp over the object's patches.
    pub first_touch: bool,
}

impl SurfaceGraspOptions {
    /// Orders measured grasps by the moment their finger contacts can exert about this turn's
    /// axis, greatest first, with `gripper`'s friction and these options' `contact`
    /// ([`Grasp::moment`]). Equal moments retain the input order. Give the measured screw in
    /// the grasps' frame, or `None` to turn each hand about its own z axis.
    pub fn order_for_turn(&self, gripper: &Gripper, grasps: &mut [Grasp], screw: Option<Screw>) {
        let moment = |g: &Grasp| {
            let axis = screw.unwrap_or_else(|| {
                Screw::about(g.pose.position, g.pose.rigid().rotation * Vec3::Z)
            });
            g.moment(&axis, gripper, self)
        };
        grasps.sort_by(|a, b| moment(b).total_cmp(&moment(a)));
    }
}

/// The cells the points near the hand are kept in (meters): a few to a sphere.
const HAND_CELLS: f32 = 0.01;

/// The fewest of a surface's points a thread is handed at a time: finding the cells of fewer
/// takes less than the tens of microseconds handing them over does.
const HANDED: usize = 4096;

/// The most pairs of patches that are put in an order that spreads them over the object.
const SPREAD: usize = 1024;

/// The most cells they are kept in: past it the cells are larger.
const MOST_CELLS: usize = 1 << 22;

/// How finely the line behind a patch seen from one side is searched for where the cameras saw
/// past the wall (meters).
const BEHIND: f32 = 0.0005;

/// How much wider than the spacing of a view's readings its cells are: wide enough that every
/// cell over a surface seen whole holds one.
const WIDER: f32 = 1.5;

/// How many of a view's readings its spacing is measured at.
const SAMPLES: usize = 4096;

/// The most rings of cells around a ray its nearest is sought over, cells as wide as the rays
/// would be apart spread evenly: past it, a ray lies too far from the rest to tell their spacing.
const RINGS: usize = 8;

/// Grasps on each of `surfaces` for `gripper`, one of the hands of `device`'s robot, its fingers as
/// the gripper's spheres hold them: each pair of patches the hand can close on, no farther apart
/// than the gripper's capacity, is grasped from `turns` directions around its closing line, each
/// both ways round, wherever the hand and its straight way in (`approach`) are clear of every point
/// and over the `floor`, drawn back by up to what leaves `overlap` of the fingers on the patches.
/// Where the fingers may come in narrower ([`SurfaceGraspOptions::narrow`], for a gripper whose
/// jaws slide), a grasp is one the hand is clear at with them at some opening of
/// [`Gripper::openings`], and says which ([`Grasp::opening`]). The widths and the pads' friction
/// are the gripper's, and so are the spheres a grasp is checked with, as the gripper was built:
/// build it from the robot the device runs, after any [`attach`](crate::Robot::attach) or
/// [`relock`](crate::Robot::relock).
///
/// They come in an order whose first few are worth trying first: every pair from above (where its
/// line is not upright), then every pair a turn to either side, and so on round; and within a turn,
/// the pairs that face each other within half a friction cone of square before the rest, spread
/// over the object, each the farthest from those before it, or with a point to grip near
/// ([`SurfaceGraspOptions::near`]) the nearest it first. With a
/// [`shell`](SurfaceGraspOptions::shell), grasps supported by views past a wall follow those with
/// both sides seen. With [`first_touch`](SurfaceGraspOptions::first_touch), within each turn of
/// each of those two lots, the grasps whose fingers close onto their patches before they meet any
/// other part of what was seen of the object come first, the rest after them in the same order, so
/// that from above still comes before a turn to either side: a finger that meets a wall leaning
/// over its patch, or a lip above it, closes there instead, a finger's length from the other
/// contact, and the object turns in the hand. [`SurfaceGraspOptions::close_on`] appends
/// intermediate approaches that enclose the point after all ordinary grasps, again with two seen
/// sides first. Finally it tries shallower insertions of those grasps that enclose the point, in
/// parent grasp order. The surfaces run on the device's threads, and a surface's grasps are the
/// same alone and among others.
pub fn grasps_on(
    device: &Device,
    gripper: &Gripper,
    surfaces: &[Surface],
    o: &SurfaceGraspOptions,
) -> Result<Vec<Vec<Grasp>>> {
    let (hand, hands) = (gripper.hand(), device.robot().hands());
    ensure_input!(hand < hands, "hand {hand} of {hands}");
    ensure_input!(
        o.turns > 0
            && o.contact > 0.0
            && o.contact.is_finite()
            && o.approach >= 0.0
            && o.approach.is_finite()
            && o.overlap > 0.0
            && o.overlap.is_finite(),
        "grasps need a turn, a finite positive contact and overlap, and a finite approach of at least 0, got {}, {} m, {} m and {} m",
        o.turns,
        o.contact,
        o.overlap,
        o.approach
    );
    ensure_input!(
        !o.narrow || gripper.sliding(),
        "narrowing needs jaws that slide (Gripper::sliding), and hand {hand}'s do not as its gripper was calibrated"
    );
    ensure_input!(
        o.clearance >= 0.0 && o.clearance.is_finite(),
        "the hand's clearance must be finite and at least 0, got {} m",
        o.clearance
    );
    if let Some(floor) = o.floor {
        ensure_input!(floor.is_finite(), "the floor must be finite, got {floor}");
    }
    if let Some(shell) = o.shell {
        ensure_input!(
            shell > 0.0,
            "a shell must be a positive thickness, infinite for as thick as the gripper grasps, got {shell} m"
        );
    }
    if let Some(near) = o.near {
        ensure_input!(
            near.is_finite(),
            "the point to grip near must be finite, got {near}"
        );
    }
    if let Some(at) = o.close_on {
        ensure_input!(
            at.is_finite(),
            "the point to close on must be finite, got {at}"
        );
    }
    for (i, s) in surfaces.iter().enumerate() {
        ensure_input!(
            s.normals.len() == s.points.len()
                && (s.object.is_empty() || s.object.len() == s.points.len())
                && (s.seen_from.is_empty() || s.seen_from.len() == s.points.len()),
            "surface {i}: {} points with {} normals, {} object flags and {} places seen from",
            s.points.len(),
            s.normals.len(),
            s.object.len(),
            s.seen_from.len()
        );
        if let Some(k) = s.points.iter().position(|p| !p.is_finite()) {
            return Err(input!(
                "surface {i}: point {k} is not finite, got {}",
                s.points[k]
            ));
        }
        let unit = |n: &Vec3| *n == Vec3::ZERO || (n.length_squared() - 1.0).abs() < 1e-3;
        if let Some(k) = s.normals.iter().position(|n| !unit(n)) {
            return Err(input!(
                "surface {i}: normal {k} must be unit or zero, got {}",
                s.normals[k]
            ));
        }
    }
    // The fingers first: they are the likeliest to be in the way.
    let mut hand = gripper.spheres().to_vec();
    hand.sort_by_key(|sphere| !sphere.finger);
    let (gap, capacity) = (gripper.opening(), gripper.capacity());
    let partial = (capacity < gap && o.narrow).then(|| {
        let inset = (gap - capacity) * 0.5;
        hand.iter()
            .map(|sphere| HandSphere {
                center: sphere.center - Vec3::Y * (sphere.side * inset),
                ..*sphere
            })
            .collect::<Vec<_>>()
    });
    let open = OpenHand {
        spheres: &hand,
        at_capacity: partial.as_deref(),
        gap,
    };
    let options = SearchOptions {
        opening: capacity,
        turns: o.turns,
        floor: o.floor,
        overlap: o.overlap,
        friction: gripper.friction(),
        contact: o.contact,
        approach: o.approach,
        shell: o.shell,
        narrow: o.narrow,
        near: o.near,
        close_on: o.close_on,
        clearance: o.clearance,
        first_touch: o.first_touch,
    };
    let each = || surfaces.par_iter().map(|s| on(s, open, &options)).collect();
    Ok(device.install(each))
}

/// Two patches a hand can close on.
struct Pair {
    /// The middle of the two patches.
    middle: Vec3,
    /// The unit closing line, from the first patch to the second.
    line: Vec3,
    width: f32,
    /// The cosine of the larger angle between the line and a patch's normal.
    square: f32,
    /// Where it comes among the pairs found, the squarest first.
    order: usize,
}

/// The geometry and pad gap at the loaded joint positions.
#[derive(Clone, Copy)]
struct OpenHand<'a> {
    spheres: &'a [HandSphere],
    at_capacity: Option<&'a [HandSphere]>,
    gap: f32,
}

/// What the search reads of the gripper and the options, built once by [`grasps_on`]: each
/// field as [`SurfaceGraspOptions`] has it, and `opening`, the widest pair closed on, the gripper's
/// capacity, and `friction`, its pads'.
#[derive(Clone, Copy)]
struct SearchOptions {
    opening: f32,
    turns: usize,
    floor: Option<f32>,
    overlap: f32,
    friction: f32,
    contact: f32,
    approach: f32,
    shell: Option<f32>,
    narrow: bool,
    near: Option<Vec3>,
    close_on: Option<Vec3>,
    clearance: f32,
    first_touch: bool,
}

/// One surface's grasps for a hand of spheres `hand`.
fn on(s: &Surface, open: OpenHand<'_>, o: &SearchOptions) -> Vec<Grasp> {
    let hand = open.spheres;
    let (pairs, one_sided) = pairs(s, o);
    if pairs.is_empty() && one_sided.is_empty() {
        return vec![];
    }
    // How far the hand reaches past its frame, and how far from it any of it comes, its way in
    // included.
    let reach = hand
        .iter()
        .map(|sphere| sphere.center.z + sphere.radius)
        .fold(0.0, f32::max);
    let mut extent = hand
        .iter()
        .map(|sphere| sphere.center.length() + sphere.radius)
        .fold(0.0, f32::max)
        + o.approach
        + reach
        + o.clearance;
    if o.narrow {
        // What stands around is sought as far out as the fingers could come in.
        extent += open.gap / 2.0;
    }
    let middles = pairs.iter().chain(&one_sided).map(|pair| pair.middle);
    let lower = middles.clone().fold(Vec3::INFINITY, Vec3::min) - extent;
    let upper = middles.fold(Vec3::NEG_INFINITY, Vec3::max) + extent;
    let near = Near::new(s, lower, upper);
    let touch = o
        .first_touch
        .then(|| FirstTouch::new(s, o, hand, lower, upper));
    // Whether the hand at `pose`, open, and the straight way in to it along its z axis, are
    // clear of what was seen and over the floor: each sphere swept back the approach, as GPD
    // takes a hand's fingers to reach back without end, so that a sheet of points between two
    // of a finger's spheres is in the way of the one that passed through it. Its fingers may
    // be in what they close on: the object's points between the two patches, `width` apart
    // along the frame's y axis.
    let clear = |pose: &Pose, width: f32| {
        let (closing, toward) = (pose.rotation * Vec3::Y, pose.rotation * Vec3::Z);
        if let Some(floor) = o.floor {
            let tips = (pose.position + toward * reach).z - closing.z.abs() * open.gap / 2.0;
            if pose.position.z.min(tips) < floor {
                return false;
            }
        }
        hand.iter().all(|sphere| {
            let center = pose.position + pose.rotation * sphere.center;
            let from = center - toward * o.approach;
            !near.any(
                from,
                center,
                sphere.radius + o.clearance,
                |point, object| {
                    let across = (point - pose.position).dot(closing).abs();
                    !(sphere.finger && object && across <= width / 2.0 + THINNEST)
                },
            )
        })
    };
    // A pair's grasps, by turn: from above first, where the line is not upright, then a turn to
    // either side of that, and so on round to from below.
    let full = |pair: &Pair, one_sided: bool, turns: usize| {
        let down = Vec3::NEG_Z.reject_from_normalized(pair.line);
        let first = down
            .try_normalize()
            .unwrap_or_else(|| pair.line.any_orthonormal_vector());
        let by_turn = (0..turns).map(|turn| {
            let mut grasps = Vec::with_capacity(2);
            let side = if turn % 2 == 1 { 1.0 } else { -1.0 };
            let angle = side * turn.div_ceil(2) as f32 * TAU / turns as f32;
            let toward = Quat::from_axis_angle(pair.line, angle) * first;
            for closing in [pair.line, -pair.line] {
                let axes = Mat3::from_cols(closing.cross(toward), closing, toward);
                let rotation = Quat::from_mat3(&axes);
                // As deep as the hand is clear: its frame on the line between the patches, or
                // drawn back while its fingers still overlap them by `overlap`.
                let mut back = 0.0;
                while back == 0.0 || reach - back >= o.overlap {
                    let pose = Pose::new(pair.middle - toward * back, rotation);
                    if clear(&pose, pair.width) {
                        let half = closing * pair.width / 2.0;
                        grasps.push(Grasp {
                            pose,
                            contacts: [pair.middle - half, pair.middle + half],
                            one_sided,
                            opening: open.gap,
                        });
                        break;
                    }
                    back += BACK;
                }
            }
            grasps
        });
        by_turn.collect::<Vec<_>>()
    };
    // Every pair from above, then every pair a turn on: the pairs being spread over the object,
    // so are the first few grasps. Those of walls seen from one side after the rest, alike. The
    // fingers that close onto their patches first come first within a turn, never ahead of a turn
    // before theirs: a hand turned to the side that closes cleanly is no better than one from
    // above.
    let proposals = |pair: &Pair, one_sided: bool, turns: usize| match o.narrow {
        true => narrowly(pair, one_sided, &near, open, reach, o, turns),
        false => full(pair, one_sided, turns),
    };
    let mut grasps = vec![];
    for (lot, one_sided) in [(&pairs, false), (&one_sided, true)] {
        let each: Vec<_> = lot
            .par_iter()
            .map(|p| proposals(p, one_sided, o.turns))
            .collect();
        for turn in 0..o.turns {
            let start = grasps.len();
            let at_turn = each
                .iter()
                .flat_map(|by_turn| by_turn[turn].iter().copied());
            grasps.extend(at_turn);
            if let Some(touch) = &touch {
                touch.order(open, &mut grasps[start..]);
            }
        }
    }
    if let Some(point) = o.close_on {
        let back = (reach - o.overlap).max(0.0);
        let radial_limit = hand
            .iter()
            .filter(|s| s.side != 0.0)
            .map(|s| {
                s.center
                    .x
                    .hypot(s.center.z)
                    .max(s.center.x.hypot(s.center.z - back))
                    + s.radius
            })
            .fold(0.0, f32::max);
        for (lot, one_sided) in [(&pairs, false), (&one_sided, true)] {
            let extras = |pair: &Pair| {
                let delta = point - pair.middle;
                let radial = delta.reject_from_normalized(pair.line).length();
                if delta.dot(pair.line).abs() > open.gap * 0.5 || radial > radial_limit {
                    return Vec::new();
                }
                // Resolve the point's orbit about the contact line to the same spatial
                // increment used for insertion. Dyadic subdivisions retain the coarse angles.
                let mut turns = o.turns;
                while TAU * radial / turns as f32 > BACK {
                    let Some(next) = turns.checked_mul(2) else {
                        break;
                    };
                    turns = next;
                }
                if turns == o.turns {
                    return Vec::new();
                }
                let every = turns / o.turns;
                let by_turn = proposals(pair, one_sided, turns);
                let mut extra = Vec::new();
                for (turn, gs) in by_turn.into_iter().enumerate() {
                    let offset = turn.div_ceil(2);
                    if offset % every != 0 {
                        for g in gs {
                            if g.closes_on_spheres(hand, open.gap, point, 0.0) {
                                extra.push((offset as f64 / turns as f64, turn % 2 == 0, g));
                            }
                        }
                    }
                }
                extra
            };
            let each: Vec<_> = lot.par_iter().map(extras).collect();
            let mut extra: Vec<_> = each.into_iter().flatten().collect();
            extra.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            grasps.extend(extra.into_iter().map(|(_, _, g)| g));
        }
        // The deepest point-clear insertion may put the palm into the collision world.
        // Keep each ranked grasp first, then try shallower insertions on the same patches.
        let fingertip = |side| {
            hand.iter()
                .filter(|s| s.side == side)
                .map(|s| s.center.z + s.radius)
                .fold(f32::NEG_INFINITY, f32::max)
        };
        let finger_reach = fingertip(-1.0).min(fingertip(1.0));
        let shallower = |g: &Grasp| {
            let mut extra = Vec::new();
            if !g.closes_on_spheres(hand, open.gap, point, 0.0) {
                return extra;
            }
            let toward = g.pose.rotation * Vec3::Z;
            let middle = g.contacts[0].midpoint(g.contacts[1]);
            let depth = finger_reach - (middle - g.pose.position).dot(toward);
            let mut back = BACK;
            while depth - back >= o.overlap {
                let pose = Pose::new(g.pose.position - toward * back, g.pose.rotation);
                let opening = if o.narrow {
                    narrowed(&near, open, &pose, g.width(), reach, o, true).map(|(gap, _)| gap)
                } else {
                    clear(&pose, g.width()).then_some(open.gap)
                };
                if let Some(opening) = opening {
                    let next = Grasp {
                        pose,
                        opening,
                        ..*g
                    };
                    if next.closes_on_spheres(hand, open.gap, point, 0.0) {
                        extra.push(next);
                    }
                }
                back += BACK;
            }
            extra
        };
        let depths: Vec<_> = grasps.par_iter().flat_map_iter(shallower).collect();
        grasps.extend(depths);
    }
    grasps
}

/// A pair's grasps by turn, as [`on`] takes them, where the fingers may come in narrower
/// ([`SurfaceGraspOptions::narrow`]): where the open hand is clear, as deep as it is, so that a
/// grasp it has stays where it is; where it is clear at no depth, as deep as the hand is clear at
/// some opening. Each with the opening it comes in with there.
#[inline(never)]
fn narrowly(
    pair: &Pair,
    one_sided: bool,
    near: &Near,
    open: OpenHand<'_>,
    reach: f32,
    o: &SearchOptions,
    turns: usize,
) -> Vec<Vec<Grasp>> {
    let down = Vec3::NEG_Z.reject_from_normalized(pair.line);
    let first = down
        .try_normalize()
        .unwrap_or_else(|| pair.line.any_orthonormal_vector());
    let by_turn = (0..turns).map(|turn| {
        let mut grasps = Vec::with_capacity(2);
        let side = if turn % 2 == 1 { 1.0 } else { -1.0 };
        let angle = side * turn.div_ceil(2) as f32 * TAU / turns as f32;
        let toward = Quat::from_axis_angle(pair.line, angle) * first;
        for closing in [pair.line, -pair.line] {
            let axes = Mat3::from_cols(closing.cross(toward), closing, toward);
            let rotation = Quat::from_mat3(&axes);
            // The deepest the hand is clear at narrower, kept for where the open hand is
            // clear nowhere; past it only the open hand is looked for.
            let mut narrower = None;
            let mut back = 0.0;
            while back == 0.0 || reach - back >= o.overlap {
                let pose = Pose::new(pair.middle - toward * back, rotation);
                let whole = narrower.is_none();
                match narrowed(near, open, &pose, pair.width, reach, o, whole) {
                    Some((opening, /* open */ true)) => {
                        let opening = match whole {
                            true => opening,
                            false => narrowed(near, open, &pose, pair.width, reach, o, true)
                                .map_or(opening, |(opening, _)| opening),
                        };
                        narrower = Some((pose, opening));
                        break;
                    }
                    Some(found) if whole => narrower = Some((pose, found.0)),
                    _ => {}
                }
                back += BACK;
            }
            if let Some((pose, opening)) = narrower {
                let half = closing * pair.width / 2.0;
                grasps.push(Grasp {
                    pose,
                    contacts: [pair.middle - half, pair.middle + half],
                    one_sided,
                    opening,
                });
            }
        }
        grasps
    });
    by_turn.collect()
}

/// The opening the hand comes in with at `pose`, closing on patches `width` apart, where its
/// fingers may come in narrower ([`SurfaceGraspOptions::narrow`]), if it is clear at one: none that
/// brings a finger nearer its patch than a surface's noise ([`THINNEST`]). Each finger's
/// spheres are taken to slide along the closing line, and the opening is the one farthest from
/// any at which they would be in what is not the object's, were they to open as far past open as
/// they close: a planner lets the fingers touch what they grasp and nothing else, and knows what
/// stands around less finely than the points do. Of the openings as far, the one with the most
/// room, as far from the nearest the hand is in anything at farther apart as from the nearest
/// nearer, a surface's noise off the patches at the last; and of those, the widest, so the whole
/// opening with nothing
/// near. With it, whether the open hand is clear there; and unless `whole`, only that is looked
/// for, the opening the whole one. `reach` is how far the hand reaches past its frame.
fn narrowed(
    near: &Near,
    open: OpenHand<'_>,
    pose: &Pose,
    width: f32,
    reach: f32,
    o: &SearchOptions,
    whole: bool,
) -> Option<(f32, bool)> {
    let hand = open.spheres;
    let (closing, toward) = (pose.rotation * Vec3::Y, pose.rotation * Vec3::Z);
    // A finger's way from one opening to the next, and how many take it onto its patch: a
    // rounding short of one more is one more.
    let step = o.opening / (2 * OPENINGS) as f32;
    let gap = |k: i32| {
        let origin = if k > 0 { o.opening } else { open.gap };
        origin - 2.0 * k as f32 * step
    };
    // No nearer its patch than a surface's noise, each finger: one that comes in nearer may be on
    // the patch's wall before it closes, and pushes what it was to grasp.
    let most = match whole {
        true => last_opening(o.opening, width + 2.0 * THINNEST, step),
        false => 0,
    };
    // The openings from `first` to `last`, as bits: one for each count of steps the fingers
    // are moved toward each other, below zero for apart.
    let span = |first: i32, last: i32| {
        if first > last {
            return 0u64;
        }
        ((1u64 << (last - first + 1)) - 1) << (first + OPENINGS)
    };
    // Those the hand is in something at, and in something that is not the object's.
    let (mut taken, mut others) = (0, 0);
    if let Some(floor) = o.floor {
        if pose.position.z < floor {
            return None;
        }
        let tip = (pose.position + toward * reach).z;
        for k in -most..=most {
            if tip - closing.z.abs() * (gap(k) / 2.0) < floor {
                others |= span(k, k);
            }
        }
        taken = others;
    }
    let closed_on = |sphere: &HandSphere, point: Vec3, object: bool| {
        let across = (point - pose.position).dot(closing).abs();
        sphere.finger && object && across <= width / 2.0 + THINNEST
    };
    let swept = |sphere: &HandSphere| {
        let center = pose.position + pose.rotation * sphere.center;
        (center - toward * o.approach, center)
    };
    // What does not move with the fingers, as the hand's own opening is checked.
    for sphere in hand.iter().filter(|sphere| sphere.side == 0.0) {
        let (from, center) = swept(sphere);
        let other = |point, object| !closed_on(sphere, point, object);
        if near.any(from, center, sphere.radius + o.clearance, other) {
            return None;
        }
    }
    // Marks the openings from `first` to `last` at which a finger's sphere is in something,
    // until none is left to mark, and says whether the hand is in something at every one. Of
    // the openings it has, none is left once it is in something at each; of those past open,
    // which only place the nearest thing that is not the object's, once that is at each.
    let mut fingers = |first: i32, last: i32, spheres: &[HandSphere]| {
        let all = span(first, last);
        let marked = |taken: u64, others: u64| match first < 0 {
            true => others & all == all,
            false => taken & all == all,
        };
        for sphere in spheres.iter().filter(|sphere| sphere.side != 0.0) {
            if marked(taken, others) {
                break;
            }
            let (from, center) = swept(sphere);
            let grown = sphere.radius + o.clearance;
            let reached = grown * grown;
            // A finger nears the other against the side it stands on.
            let (least, far) = (first as f32 * step, last as f32 * step);
            let moves = if sphere.side > 0.0 {
                (-far, -least)
            } else {
                (least, far)
            };
            let slides = (closing, moves);
            near.until(from, center, grown, slides, |off, point, object| {
                if closed_on(sphere, point, object) {
                    return false;
                }
                // As the hand's own opening is checked.
                let mut at = 0;
                if first <= 0 && last >= 0 && off.length_squared() <= reached {
                    at = span(0, 0);
                }
                // With the fingers `k` steps nearer the point is `along + side * k * step`
                // along the closing line from the sphere's path, which reaches it within
                // `half` of there.
                let along = off.dot(closing);
                let half = (reached - (off.length_squared() - along * along)).sqrt();
                if !half.is_nan() {
                    let (nearer, farther) = if sphere.side > 0.0 {
                        (-along - half, -along + half)
                    } else {
                        (along - half, along + half)
                    };
                    let nearer = ((nearer / step).ceil() as i32).max(first);
                    let farther = ((farther / step).floor() as i32).min(last);
                    at |= span(nearer, farther);
                }
                taken |= at;
                if !object {
                    others |= at;
                }
                marked(taken, others)
            });
        }
        taken & all == all
    };
    // The openings it has, then what stands around past the widest of them.
    let blocked = match open.at_capacity {
        Some(partial) if most > 0 => {
            // Only the full command goes to the loaded joints.
            let full = fingers(0, 0, hand);
            fingers(1, most, partial) && full
        }
        _ => fingers(0, most, hand),
    };
    if blocked {
        return None;
    }
    fingers(-most, -1, hand);
    let free = |k: i32| taken & span(k, k) == 0;
    // How many openings lie between this one and the nearest at which the hand is in what is
    // not the object's, and in anything.
    let from_others = |k: i32| {
        let theirs = (-most..=most).filter(|&j| others & span(j, j) != 0);
        theirs.map(|j| (j - k).abs()).min().unwrap_or(i32::MAX)
    };
    let room = |k: i32| {
        let apart = (-most..k).rev().find(|&j| !free(j));
        let together = (k + 1..=most).find(|&j| !free(j)).unwrap_or(most + 1);
        apart.map_or(i32::MAX, |j| k - j).min(together - k)
    };
    let clear = (0..=most).filter(|&k| free(k));
    let best = clear.max_by_key(|&k| (from_others(k), room(k), -k))?;
    Some((gap(best), free(0)))
}

/// `pairs`, those that face each other most squarely first, in an order that spreads them:
/// first those within half a friction cone of square, then the rest, each lot starting with its
/// squarest pair and going on with the pair farthest from every one before it. Past
/// [`SPREAD`] pairs of a lot, the rest follow as they came. With a point `near`, each lot's
/// pairs come nearest it first instead.
fn spread(pairs: Vec<Pair>, cone: f32, near: Option<Vec3>) -> Vec<Pair> {
    let well = ((1.0 + cone) / 2.0).sqrt();
    let (square, askew): (Vec<Pair>, Vec<Pair>) = pairs.into_iter().partition(|p| p.square >= well);
    let mut out = Vec::with_capacity(square.len() + askew.len());
    for mut lot in [square, askew] {
        if let Some(point) = near {
            let from = |p: &Pair| p.middle.distance_squared(point);
            lot.sort_by(|a, b| from(a).total_cmp(&from(b)).then(a.order.cmp(&b.order)));
            out.extend(lot);
            continue;
        }
        // How far each pair left is from the nearest one taken, squared.
        let mut from: Vec<f32> = vec![f32::INFINITY; lot.len()];
        let mut next = 0;
        for _ in 0..lot.len().min(SPREAD) {
            let taken = lot.swap_remove(next);
            from.swap_remove(next);
            next = 0;
            for (k, pair) in lot.iter().enumerate() {
                from[k] = from[k].min(pair.middle.distance_squared(taken.middle));
                // The farthest, and of those as far, the squarest and then the first found.
                let better = (from[k], pair.square, lot[next].order).partial_cmp(&(
                    from[next],
                    lot[next].square,
                    pair.order,
                ));
                if better == Some(std::cmp::Ordering::Greater) {
                    next = k;
                }
            }
            out.push(taken);
        }
        lot.sort_by_key(|pair| pair.order);
        out.extend(lot);
    }
    out
}

/// The pairs of patches of the object's surfaces a hand can close on, those that face each other
/// most squarely first; and with a [`shell`](SurfaceGraspOptions::shell), those of walls seen from
/// one side, apart.
fn pairs(s: &Surface, o: &SearchOptions) -> (Vec<Pair>, Vec<Pair>) {
    let object = |i: usize| s.object.is_empty() || s.object[i];
    // The object's points, and what else lies among them: only that can be between two of its
    // patches.
    let its = (0..s.points.len())
        .filter(|&i| object(i))
        .map(|i| s.points[i]);
    let lower = its.clone().fold(Vec3::INFINITY, Vec3::min) - o.contact;
    let upper = its.fold(Vec3::NEG_INFINITY, Vec3::max) + o.contact;
    let among = |i: usize| s.points[i].cmpge(lower).all() && s.points[i].cmple(upper).all();
    let cells = Cells::new(&s.points, o.contact, among);
    // What the cameras saw past, where a wall seen from one side may end within the shell.
    let thickest = o.shell.map_or(0.0, |shell| shell.min(o.opening));
    let free = o.shell.and_then(|_| {
        let behind = Vec3::splat(thickest);
        Some(Free::new(s, lower - behind, upper + behind)).filter(|free| !free.views.is_empty())
    });
    // The cosine of the friction cone's half angle.
    let cone = 1.0 / (1.0 + o.friction * o.friction).sqrt();
    // Where a line from `from` along `toward` crosses the object's surfaces going out of it
    // within the opening, nearest first, and the normal out of each: each run of points that
    // face along the line (`facing`, the least cosine between their normals and it), within a
    // patch's size of it and of each other, is one patch, crossed where the line meets its plane.
    // A surface the line runs along, as a box's side, faces across it and is not crossed.
    let crossed = |from: Vec3, toward: Vec3, facing: f32, near: &mut Vec<(f32, usize)>| {
        cells.within(&s.points, from, from + toward * o.opening, o.contact, near);
        near.retain(|&(t, i)| object(i) && t > 0.0 && s.normals[i].dot(toward) >= facing);
        near.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut crossings = vec![];
        let mut start = 0;
        for end in 1..=near.len() {
            if end == near.len() || near[end].0 - near[end - 1].0 > o.contact {
                if let Some((middle, normal)) = patch(s, &near[start..end]) {
                    let along = (middle - from).dot(normal) / toward.dot(normal);
                    crossings.push((from + toward * along, normal));
                }
                start = end;
            }
        }
        crossings
    };
    // Two patches whose normals are more than two cones apart share no line inside both. Past a
    // sixth of a turn apart they are not sought: nearer a quarter, a surface a line runs along
    // would count as one it crosses.
    let apart = (2.0 * cone * cone - 1.0).max(0.5);
    // Whether anything else lies between patches `width` apart along the line from `first`: it
    // would be between the fingers.
    let between = |first: Vec3, second: Vec3, width: f32, near: &mut Vec<(f32, usize)>| {
        cells.within(&s.points, first, second, o.contact, near);
        let other = |&(t, i): &(f32, usize)| !object(i) && t > o.contact && t < width - o.contact;
        near.iter().any(other)
    };
    // The pair a patch seen from one side makes where a line in from it (`line`, `square` the
    // cosine between it and the patch's normal) meets space the cameras saw past, within the
    // shell's thickness, with nothing of the object seen facing along it on the way: the wall
    // has ended there, its other side taken parallel to this one.
    let unseen_side = |free: &Free, first: Vec3, line: Vec3, square: f32, near: &mut Vec<_>| {
        let steps = ((thickest - THINNEST) / BEHIND).floor().max(-1.0) as i32;
        let width = (0..=steps)
            .map(|k| THINNEST + k as f32 * BEHIND)
            .find(|&behind| free.seen_past(first + line * behind))?;
        let second = first + line * width;
        let seen = crossed(first, line, f32::MIN_POSITIVE, near);
        let before = |&(at, _): &(Vec3, Vec3)| (at - first).dot(line) <= width;
        if seen.iter().any(before) || between(first, second, width, near) {
            return None;
        }
        Some(Pair {
            middle: (first + second) / 2.0,
            line,
            width,
            square,
            order: 0,
        })
    };
    // The pairs a seed's patch makes with those across from it, each with the cells its two
    // patches fall in, and the pair it makes as a wall seen from one side.
    let across = |near: &mut Vec<(f32, usize)>, seed: usize| {
        let mut pairs = vec![];
        let (p, n) = (s.points[seed], s.normals[seed]);
        // The patch around the seed: the object's points there that face as it does.
        cells.within(&s.points, p, p, o.contact, near);
        near.retain(|&(_, i)| object(i) && s.normals[i].dot(n) >= cone);
        let Some((first, out)) = patch(s, near) else {
            return (pairs, [None, None]);
        };
        let inward = -out;
        for (second, facing) in crossed(first, inward, apart, near) {
            // Two patches hold along the line that splits the angle between their normals,
            // which is inside the first's cone, the two being no more than two cones apart.
            // Where it is not the line searched along, as between a wedge's faces, or the line
            // searched along is outside the second's cone, the patch it crosses is the one to
            // close on.
            let split = (inward + facing).normalize();
            let (second, facing) = if split.dot(inward) < 1.0 - 1e-4 || facing.dot(inward) < cone {
                let nearest = |a: &(Vec3, Vec3), b: &(Vec3, Vec3)| {
                    let to = |x: &(Vec3, Vec3)| (x.0 - second).length_squared();
                    to(a).total_cmp(&to(b))
                };
                match crossed(first, split, cone, near)
                    .into_iter()
                    .min_by(nearest)
                {
                    Some(there) => there,
                    None => continue,
                }
            } else {
                (second, facing)
            };
            let width = (second - first).length();
            if !(THINNEST..=o.opening).contains(&width) {
                continue;
            }
            // Inside both cones: the line splits the normals, and every point of the patch it
            // crosses faces within a cone of it.
            let line = (second - first) / width;
            let square = inward.dot(line).min(facing.dot(line));
            if between(first, second, width, near) {
                continue;
            }
            let pair = Pair {
                middle: (first + second) / 2.0,
                line,
                width,
                square,
                order: 0,
            };
            pairs.push((pair, cells.key(first), cells.key(second)));
        }
        // A wall seen from one side is closed on along its normal and, where it leans, level
        // too if that is inside its friction cone: a hand closing level comes in from straight
        // above, as across a flared rim, where one closing along the normal leans as the wall
        // does and puts a finger down beside it.
        let level = Vec3::new(inward.x, inward.y, 0.0).try_normalize();
        let level = level.filter(|level| (cone..1.0 - 1e-4).contains(&level.dot(inward)));
        let alone = free.as_ref().map_or([None, None], |free| {
            let leveled =
                level.and_then(|line| unseen_side(free, first, line, line.dot(inward), near));
            [unseen_side(free, first, inward, 1.0, near), leveled]
        });
        (pairs, alone)
    };
    // One seed per cell: its first point of the object.
    let seeds: Vec<usize> = cells.firsts().filter(|&i| object(i)).collect();
    let each: Vec<_> = seeds
        .par_iter()
        .map_init(Vec::new, |near, &seed| across(near, seed))
        .collect();
    // The same two patches come from seeds on either side: the first to find them keeps them.
    let mut found = HashSet::new();
    let mut pairs = vec![];
    let mut one_sided = vec![];
    for (seen, alone) in each {
        for (pair, a, b) in seen {
            if found.insert((a.min(b), a.max(b))) {
                pairs.push(pair);
            }
        }
        one_sided.extend(alone.into_iter().flatten());
    }
    let in_order = |mut pairs: Vec<Pair>| {
        pairs.sort_by(|a, b| b.square.total_cmp(&a.square));
        for (order, pair) in pairs.iter_mut().enumerate() {
            pair.order = order;
        }
        spread(pairs, cone, o.near)
    };
    (in_order(pairs), in_order(one_sided))
}

/// The patch `near` makes (each a point's index, after how far along a line it lies): its middle
/// and the unit normal out of it, the means of its points'. `None` for fewer points than a patch
/// needs, or normals that cancel.
fn patch(s: &Surface, near: &[(f32, usize)]) -> Option<(Vec3, Vec3)> {
    if near.len() < SUPPORT {
        return None;
    }
    let (mut middle, mut normal) = (Vec3::ZERO, Vec3::ZERO);
    for &(_, i) in near {
        middle += s.points[i];
        normal += s.normals[i];
    }
    Some((middle / near.len() as f32, normal.try_normalize()?))
}

/// Points by the cell of a grid they fall in, to find those near a line.
struct Cells {
    size: f32,
    of: HashMap<[i32; 3], Vec<usize>>,
    /// The cells in the order their first points come.
    order: Vec<[i32; 3]>,
}

impl Cells {
    /// Those of `points` that `keep` accepts, by index.
    fn new(points: &[Vec3], size: f32, keep: impl Fn(usize) -> bool) -> Self {
        let mut cells = Self {
            size,
            of: HashMap::new(),
            order: vec![],
        };
        for (i, &p) in points.iter().enumerate() {
            if !keep(i) {
                continue;
            }
            let key = cells.key(p);
            let cell = cells.of.entry(key).or_default();
            if cell.is_empty() {
                cells.order.push(key);
            }
            cell.push(i);
        }
        cells
    }

    fn key(&self, p: Vec3) -> [i32; 3] {
        (p / self.size).floor().as_ivec3().to_array()
    }

    /// The first point of each cell, in the points' order.
    fn firsts(&self) -> impl Iterator<Item = usize> + '_ {
        self.order.iter().map(|key| self.of[key][0])
    }

    /// Into `out`, the points within `radius` of the segment from `a` to `b`: each one's index,
    /// after how far along the segment from `a` it lies (meters).
    fn within(&self, points: &[Vec3], a: Vec3, b: Vec3, radius: f32, out: &mut Vec<(f32, usize)>) {
        out.clear();
        let length = (b - a).length();
        let along = if length > 0.0 {
            (b - a) / length
        } else {
            Vec3::ZERO
        };
        let lower = self.key(a.min(b) - Vec3::splat(radius));
        let upper = self.key(a.max(b) + Vec3::splat(radius));
        // A cell whose middle lies farther from the segment than the radius and its own half
        // diagonal holds none of them.
        let reach = radius + self.size * 3f32.sqrt() / 2.0;
        for x in lower[0]..=upper[0] {
            for y in lower[1]..=upper[1] {
                for z in lower[2]..=upper[2] {
                    let middle = (Vec3::new(x as f32, y as f32, z as f32) + 0.5) * self.size;
                    let t = (middle - a).dot(along).clamp(0.0, length);
                    if (middle - (a + along * t)).length() > reach {
                        continue;
                    }
                    let Some(cell) = self.of.get(&[x, y, z]) else {
                        continue;
                    };
                    for &i in cell {
                        let t = (points[i] - a).dot(along).clamp(0.0, length);
                        if (points[i] - (a + along * t)).length() <= radius {
                            out.push((t, i));
                        }
                    }
                }
            }
        }
    }
}

/// The points near an object, each cell's of a grid together: to ask whether any lies near a
/// segment, as in the way of a sphere swept along it.
struct Near {
    lower: Vec3,
    size: f32,
    cells: [usize; 3],
    /// Where each cell's points start among `points`, and after the last, where they end.
    starts: Vec<u32>,
    points: Vec<Vec3>,
    /// Per point, whether it is the object's.
    object: Vec<bool>,
}

impl Near {
    /// The points of `s` from `lower` to `upper`.
    fn new(s: &Surface, lower: Vec3, upper: Vec3) -> Self {
        let mut size = HAND_CELLS;
        let cells = loop {
            let cells = ((upper - lower) / size).ceil().max(Vec3::ONE);
            if cells.x * cells.y * cells.z <= MOST_CELLS as f32 {
                break cells.as_usizevec3().to_array();
            }
            size *= 2.0;
        };
        let mut near = Self {
            lower,
            size,
            cells,
            starts: vec![0; cells[0] * cells[1] * cells[2] + 1],
            points: vec![],
            object: vec![],
        };
        // Counted per cell, then placed: each cell's points end up together.
        let within = |p: Vec3| p.cmpge(lower).all() && p.cmplt(upper).all();
        let each = (0..s.points.len())
            .into_par_iter()
            .with_min_len(HANDED)
            .filter(|&i| within(s.points[i]))
            .map(|i| (i as u32, near.cell(s.points[i]) as u32));
        let inside: Vec<(u32, u32)> = each.collect();
        for &(_, cell) in &inside {
            near.starts[cell as usize + 1] += 1;
        }
        for cell in 1..near.starts.len() {
            near.starts[cell] += near.starts[cell - 1];
        }
        let mut next = near.starts.clone();
        near.points = vec![Vec3::ZERO; inside.len()];
        near.object = vec![true; inside.len()];
        for &(i, cell) in &inside {
            let (i, cell) = (i as usize, cell as usize);
            let at = next[cell] as usize;
            next[cell] += 1;
            near.points[at] = s.points[i];
            near.object[at] = s.object.is_empty() || s.object[i];
        }
        near
    }

    /// The cell `p` falls in along each axis, at the nearest where it lies outside them.
    fn along(&self, p: Vec3) -> [usize; 3] {
        let cell = ((p - self.lower) / self.size).floor().max(Vec3::ZERO);
        let last = Vec3::new(
            (self.cells[0] - 1) as f32,
            (self.cells[1] - 1) as f32,
            (self.cells[2] - 1) as f32,
        );
        cell.min(last).as_usizevec3().to_array()
    }

    fn cell(&self, p: Vec3) -> usize {
        let [x, y, z] = self.along(p);
        (z * self.cells[1] + y) * self.cells[0] + x
    }

    /// Whether `hit` holds for a point within `radius` of the segment from `a` to `b`, given the
    /// point and whether it is the object's.
    fn any(&self, a: Vec3, b: Vec3, radius: f32, hit: impl Fn(Vec3, bool) -> bool) -> bool {
        let length = (b - a).length();
        let along = if length > 0.0 {
            (b - a) / length
        } else {
            Vec3::ZERO
        };
        let off = |p: Vec3| {
            let t = (p - a).dot(along).clamp(0.0, length);
            (p - (a + along * t)).length_squared()
        };
        let lower = self.along(a.min(b) - Vec3::splat(radius));
        let upper = self.along(a.max(b) + Vec3::splat(radius));
        // A cell whose middle lies farther from the segment than the radius and its own half
        // diagonal holds none of them.
        let reach = radius + self.size * 3f32.sqrt() / 2.0;
        for z in lower[2]..=upper[2] {
            for y in lower[1]..=upper[1] {
                for x in lower[0]..=upper[0] {
                    let cell = (z * self.cells[1] + y) * self.cells[0] + x;
                    let (start, end) = (self.starts[cell] as usize, self.starts[cell + 1] as usize);
                    if start == end {
                        continue;
                    }
                    let middle =
                        self.lower + (Vec3::new(x as f32, y as f32, z as f32) + 0.5) * self.size;
                    if off(middle) > reach * reach {
                        continue;
                    }
                    for at in start..end {
                        let point = self.points[at];
                        if off(point) <= radius * radius && hit(point, self.object[at]) {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    /// Calls `visit` for each point within `radius` of the segment from `a` to `b` slid along
    /// a unit vector square to it (`slides.0`) by anything between two distances (`slides.1`),
    /// until it says to stop: with where the point lies from the segment where it is, the
    /// point, and whether it is the object's.
    fn until(
        &self,
        a: Vec3,
        b: Vec3,
        radius: f32,
        slides: (Vec3, (f32, f32)),
        mut visit: impl FnMut(Vec3, Vec3, bool) -> bool,
    ) {
        let (across, moves) = slides;
        let length = (b - a).length();
        let along = if length > 0.0 {
            (b - a) / length
        } else {
            Vec3::ZERO
        };
        let from = |p: Vec3| {
            let t = (p - a).dot(along).clamp(0.0, length);
            p - (a + along * t)
        };
        // How far `p` lies from the segment moved to where it comes nearest, squared.
        let off = |p: Vec3| {
            let unmoved = from(p);
            let moved = unmoved.dot(across).clamp(moves.0, moves.1);
            (unmoved - across * moved).length_squared()
        };
        let ends = [moves.0, moves.1].map(|moved| across * moved);
        let ends = [a + ends[0], a + ends[1], b + ends[0], b + ends[1]];
        let lowest = ends.into_iter().fold(Vec3::INFINITY, Vec3::min);
        let highest = ends.into_iter().fold(Vec3::NEG_INFINITY, Vec3::max);
        let lower = self.along(lowest - Vec3::splat(radius));
        let upper = self.along(highest + Vec3::splat(radius));
        let reach = radius + self.size * 3f32.sqrt() / 2.0;
        for z in lower[2]..=upper[2] {
            for y in lower[1]..=upper[1] {
                for x in lower[0]..=upper[0] {
                    let cell = (z * self.cells[1] + y) * self.cells[0] + x;
                    let (start, end) = (self.starts[cell] as usize, self.starts[cell + 1] as usize);
                    if start == end {
                        continue;
                    }
                    let middle =
                        self.lower + (Vec3::new(x as f32, y as f32, z as f32) + 0.5) * self.size;
                    if off(middle) > reach * reach {
                        continue;
                    }
                    for at in start..end {
                        let point = self.points[at];
                        // Unmoved too, as `any` finds it, whatever rounding makes of the move.
                        let unmoved = from(point);
                        let within = off(point) <= radius * radius
                            || unmoved.length_squared() <= radius * radius;
                        if within && visit(unmoved, point, self.object[at]) {
                            return;
                        }
                    }
                }
            }
        }
    }
}

/// The space the cameras saw past near an object: for each place points were seen from, an image
/// of the nearest reading in each direction. A ray that reached a reading crossed empty space on
/// its way, and no ray goes into a solid, so a point in front of every reading around it lies
/// outside whatever was seen: as GPD's shadow of what no camera saw, the other way round.
struct Free {
    views: Vec<View>,
}

/// One place's image: cells over the directions to a box, each holding its nearest reading.
struct View {
    origin: Vec3,
    /// From the surface's frame into the image's: x and y across, z toward the box.
    to_view: Mat3,
    /// The directions the cells start at, as x and y over z.
    lower: Vec2,
    /// A cell's width, as x and y over z.
    cell: f32,
    cells: [usize; 2],
    /// Per cell, the distance from the origin of its nearest reading; infinite without one.
    nearest: Vec<f32>,
}

impl Free {
    /// What the points of `s` with a place they were seen from show of the box from `lower` to
    /// `upper`.
    fn new(s: &Surface, lower: Vec3, upper: Vec3) -> Self {
        let mut free = Self { views: vec![] };
        // No place known, or no object.
        if s.seen_from.len() != s.points.len() || !(lower.is_finite() && upper.is_finite()) {
            return free;
        }
        // The points by where they were seen from, in the order those places first come: one
        // camera's points come together, so each place holds the runs of points that are its.
        let mut index = HashMap::new();
        let mut places: Vec<(Vec3, Vec<Range<usize>>)> = vec![];
        let mut run: Option<([u32; 3], usize)> = None;
        for (i, &from) in s.seen_from.iter().enumerate() {
            let key = from.to_array().map(f32::to_bits);
            if let Some((before, place)) = run
                && before == key
            {
                let runs = &mut places[place].1;
                let last = runs.len() - 1;
                runs[last].end = i + 1;
                continue;
            }
            run = None;
            if !from.is_finite() {
                continue;
            }
            let place = *index.entry(key).or_insert_with(|| {
                places.push((from, vec![]));
                places.len() - 1
            });
            places[place].1.push(i..i + 1);
            run = Some((key, place));
        }
        let views = places.par_iter().filter_map(|(origin, runs)| {
            let seen = runs.iter().flat_map(|run| &s.points[run.clone()]);
            View::new(*origin, seen.copied(), lower, upper)
        });
        free.views = views.collect();
        free
    }

    /// Whether some view shows `p` in front of every reading around it.
    fn seen_past(&self, p: Vec3) -> bool {
        self.views.iter().any(|view| view.seen_past(p))
    }
}

impl View {
    /// The image `seen` gives of the box from `lower` to `upper`, seen from `origin`; `None` where
    /// the box is not all ahead of it or too few readings fall over it.
    fn new(
        origin: Vec3,
        seen: impl Iterator<Item = Vec3>,
        lower: Vec3,
        upper: Vec3,
    ) -> Option<Self> {
        let toward = ((lower + upper) / 2.0 - origin).try_normalize()?;
        let (across, down) = toward.any_orthonormal_pair();
        let to_view = Mat3::from_cols(across, down, toward).transpose();
        let direction = |p: Vec3| {
            let c = to_view * (p - origin);
            (c.z > 0.0).then(|| c.truncate() / c.z)
        };
        let (mut low, mut high) = (Vec2::INFINITY, Vec2::NEG_INFINITY);
        for corner in 0..8 {
            let pick = |bit: usize, a: f32, b: f32| if corner & bit == 0 { a } else { b };
            let at = Vec3::new(
                pick(1, lower.x, upper.x),
                pick(2, lower.y, upper.y),
                pick(4, lower.z, upper.z),
            );
            let at = direction(at)?;
            (low, high) = (low.min(at), high.max(at));
        }
        let over = |d: &Vec2| d.cmpge(low).all() && d.cmple(high).all();
        let readings: Vec<(Vec2, f32)> = seen
            .filter_map(|p| Some((direction(p).filter(over)?, p.distance(origin))))
            .collect();
        let span = high - low;
        let mut cell = WIDER * spacing(&rays(&readings, low, span), low, span)?;
        let cells = loop {
            let cells = (span / cell).ceil().max(Vec2::ONE);
            if cells.x * cells.y <= MOST_CELLS as f32 {
                break [cells.x as usize, cells.y as usize];
            }
            cell *= 2.0;
        };
        let mut view = Self {
            origin,
            to_view,
            lower: low,
            cell,
            cells,
            nearest: vec![f32::INFINITY; cells[0] * cells[1]],
        };
        for (d, range) in readings {
            let at = ((d - low) / cell).floor();
            let x = (at.x as usize).min(cells[0] - 1);
            let y = (at.y as usize).min(cells[1] - 1);
            let nearest = &mut view.nearest[y * cells[0] + x];
            *nearest = nearest.min(range);
        }
        Some(view)
    }

    /// Whether every cell around the one `p` falls in has a reading, each farther than `p` by
    /// more than one surface's noise: the rays around it went on past it.
    fn seen_past(&self, p: Vec3) -> bool {
        let c = self.to_view * (p - self.origin);
        if c.z <= 0.0 {
            return false;
        }
        let at = ((c.truncate() / c.z - self.lower) / self.cell).floor();
        let [width, height] = self.cells.map(|n| n as f32);
        if !(at.x >= 1.0 && at.y >= 1.0 && at.x + 2.0 <= width && at.y + 2.0 <= height) {
            return false;
        }
        let (x, y) = (at.x as usize, at.y as usize);
        let beyond = c.length() + THINNEST;
        (y - 1..=y + 1).all(|row| {
            let cells = &self.nearest[row * self.cells[0] + x - 1..=row * self.cells[0] + x + 1];
            cells
                .iter()
                .all(|&nearest| nearest.is_finite() && nearest > beyond)
        })
    }
}

/// The directions of `readings` (x and y over z, from `low` over `span`), one per ray, in the
/// order they first come: what several looks from one place read along a ray is one direction,
/// to within a cell a 65,536th of the span wide, far finer than any camera's pixels over it and
/// far coarser than rounding.
fn rays(readings: &[(Vec2, f32)], low: Vec2, span: Vec2) -> Vec<Vec2> {
    let fine = span.max_element() / 65536.0;
    if fine.is_nan() || fine <= 0.0 {
        return readings.iter().map(|&(d, _)| d).collect();
    }
    let keys: Vec<[u32; 2]> = readings
        .iter()
        .map(|&(d, _)| {
            // A reading over the span falls in one of 65,537 cells along each axis.
            let at = ((d - low) / fine).floor();
            at.clamp(Vec2::ZERO, Vec2::splat(65536.0))
                .as_uvec2()
                .to_array()
        })
        .collect();
    // The readings by cell, those of one cell in the order they came: counted and placed by x,
    // then by y, each time keeping the order of those that share one.
    let mut by_key: Vec<u32> = (0..readings.len() as u32).collect();
    for axis in 0..2 {
        let cells = keys.iter().map(|key| key[axis] as usize + 1).max();
        let mut starts = vec![0u32; cells.unwrap_or(0) + 1];
        for key in &keys {
            starts[key[axis] as usize + 1] += 1;
        }
        for cell in 1..starts.len() {
            starts[cell] += starts[cell - 1];
        }
        let mut placed = vec![0u32; by_key.len()];
        for &k in &by_key {
            let next = &mut starts[keys[k as usize][axis] as usize];
            placed[*next as usize] = k;
            *next += 1;
        }
        by_key = placed;
    }
    let mut first = vec![false; readings.len()];
    for (at, &k) in by_key.iter().enumerate() {
        first[k as usize] = at == 0 || keys[by_key[at - 1] as usize] != keys[k as usize];
    }
    let firsts = readings.iter().zip(first).filter(|&(_, first)| first);
    firsts.map(|(&(d, _), _)| d).collect()
}

/// How far apart the directions `rays` (x and y over z, from `low` over `span`) lie from their
/// nearest other than one along the same ray: the median over a sample, sought among cells as
/// wide as they would be apart spread evenly over the span. `None` for fewer than nine.
fn spacing(rays: &[Vec2], low: Vec2, span: Vec2) -> Option<f32> {
    let count = rays.len();
    let even = (span.x * span.y / count as f32).sqrt();
    if count < 9 || even.is_nan() || even <= 0.0 {
        return None;
    }
    let [width, height] = (span / even)
        .ceil()
        .max(Vec2::ONE)
        .as_uvec2()
        .to_array()
        .map(|n| n as usize);
    let cell = |d: Vec2| {
        let at = ((d - low) / even).floor().max(Vec2::ZERO).as_uvec2();
        [
            (at.x as usize).min(width - 1),
            (at.y as usize).min(height - 1),
        ]
    };
    // Counted per cell, then placed: each cell's rays together.
    let mut starts = vec![0u32; width * height + 1];
    for &d in rays {
        let [x, y] = cell(d);
        starts[y * width + x + 1] += 1;
    }
    for k in 1..starts.len() {
        starts[k] += starts[k - 1];
    }
    let mut next = starts.clone();
    let mut order = vec![0u32; count];
    for (k, &d) in rays.iter().enumerate() {
        let [x, y] = cell(d);
        order[next[y * width + x] as usize] = k as u32;
        next[y * width + x] += 1;
    }
    // A ray's own rays from several looks that fell across the edge of a cell of `rays`
    // remain: nearer than a hundredth of the even spacing, a direction is the same ray's, and
    // the nearest is sought past those, ring by ring of cells, out to where none nearer can lie.
    let twin = (even * 1e-2).powi(2);
    let nearest = |k: usize| {
        let (d, [x, y]) = (rays[k], cell(rays[k]));
        let along = |row: usize, from: usize, to: usize| {
            let cells = starts[row * width + from] as usize..starts[row * width + to + 1] as usize;
            let apart = order[cells]
                .iter()
                .map(|&j| rays[j as usize].distance_squared(d));
            apart
                .filter(|&apart| apart > twin)
                .fold(f32::INFINITY, f32::min)
        };
        let mut best = f32::INFINITY;
        for ring in 0..=RINGS {
            let (left, right) = (x.saturating_sub(ring), (x + ring).min(width - 1));
            for row in y.saturating_sub(ring)..=(y + ring).min(height - 1) {
                if row.abs_diff(y) == ring {
                    best = best.min(along(row, left, right));
                } else {
                    if x >= ring {
                        best = best.min(along(row, x - ring, x - ring));
                    }
                    if x + ring < width {
                        best = best.min(along(row, x + ring, x + ring));
                    }
                }
            }
            // Past this ring every reading lies at least `ring` cells away.
            if best <= (ring as f32 * even).powi(2) {
                break;
            }
        }
        best.is_finite().then(|| best.sqrt())
    };
    let sample = (0..count).step_by((count / SAMPLES).max(1));
    let mut apart: Vec<f32> = sample.filter_map(nearest).collect();
    if apart.is_empty() {
        return Some(even);
    }
    let middle = apart.len() / 2;
    Some(*apart.select_nth_unstable_by(middle, f32::total_cmp).1)
}

impl Grasp {
    /// The moment about `screw`'s line that the grasp's two fingertips can give what they hold,
    /// for each newton each presses with (meters): what turning it about the line asks of the
    /// grip, to order grips for a [`turn`](crate::turn()) by, the most first. It reads the
    /// gripper's [`friction`](Gripper::friction) and the options' `contact`; the screw's direction
    /// must be unit, as [`Screw::path`] checks, or the moment is no number.
    ///
    /// A force `F` at a contact `c` gives `F · (ŝ × (c − q))` about the line through `q` along
    /// `ŝ`, and each fingertip presses along the closing line `n`. Friction lets it push across
    /// `n` by up to `friction` times its press, which gives `friction · |ŝ × (c − q)|` less its
    /// part along `n`; the press may sit anywhere on its patch, `contact` in radius, which gives
    /// `contact · |n × ŝ|`; and a soft fingertip twists about `n` by up to `2/3 · friction ·
    /// contact` times its press (Murray, Li and Sastry's soft-finger contact, *A Mathematical
    /// Introduction to Robotic Manipulation*, 1994, §5.2.1, with the press even over the patch),
    /// which gives that times `|n · ŝ|`. The two presses cancel while they are equal, but a
    /// parallel gripper's fingers close evenly about its frame, so the hand can put all the
    /// closing force on either finger and push the thing along `n`: up to
    /// `2 |n · (ŝ × (m − q))|` more, `m` the middle between the contacts, and friction's part
    /// changes by what the loaded finger's lever gains over the unloaded one's, more where the
    /// loaded one is the farther. The moment is the most these give together, the way round the
    /// line that gives less. The patch's term puts the press at its edge and the twist's spreads
    /// it evenly: they are separate bounds, exact together where the line is square to `n`, where
    /// the twist gives nothing. A bar 2.5 cm wide gripped across it on its axis gives 2.25 cm at
    /// a friction of 0.5 and the default options, half of it friction; 3 cm along the bar from its
    /// axis, 8.25 cm.
    #[must_use]
    pub fn moment(&self, screw: &Screw, gripper: &Gripper, o: &SurfaceGraspOptions) -> f32 {
        let friction = gripper.friction();
        let along = screw.direction.normalize();
        let [first, second] = self.contacts;
        let closing = (second - first)
            .try_normalize()
            .unwrap_or_else(|| self.pose.rotation * Vec3::Y);
        // How far a push across the closing line at `c` acts from the screw's line.
        let lever = |c: Vec3| {
            let arm = along.cross(c - screw.point);
            (arm - closing * arm.dot(closing)).length()
        };
        let (near, far) = (lever(first), lever(second));
        let twist = 2.0 / 3.0 * friction * o.contact;
        let patches = o.contact * closing.cross(along).length() + twist * closing.dot(along).abs();
        let held = friction * (near + far) + 2.0 * patches;
        let middle = (first + second) / 2.0;
        let pushed = 2.0 * closing.dot(along.cross(middle - screw.point)).abs();
        held + (pushed - friction * (near - far).abs()).abs()
    }
}

/// What the fingers of a hand are swept against for [`SurfaceGraspOptions::first_touch`]: the
/// object's patches, kept to be found in a box over their own bounds, a few cells, and the hand's
/// fingers.
struct FirstTouch {
    patches: Near,
    fingers: Vec<Finger>,
}

impl FirstTouch {
    /// The patches of the object `s` shows: in each cell a patch wide
    /// ([`SurfaceGraspOptions::contact`]) that holds enough of its points for a patch
    /// ([`SUPPORT`]), their mean. What a finger meets is a patch, as what it presses on is: a
    /// reading or two off the surface by a stereo camera's noise make none. Over all the hand may
    /// reach (`lower` to `upper`) where there are none.
    #[inline(never)]
    fn new(s: &Surface, o: &SearchOptions, hand: &[HandSphere], lower: Vec3, upper: Vec3) -> Self {
        let cells = Cells::new(&s.points, o.contact, |i| s.object.is_empty() || s.object[i]);
        let enough = cells.order.iter().map(|key| &cells.of[key]);
        let patches = enough.filter(|cell| cell.len() >= SUPPORT);
        let patches =
            patches.map(|cell| cell.iter().map(|&i| s.points[i]).sum::<Vec3>() / cell.len() as f32);
        let points: Vec<Vec3> = patches.collect();
        let low = points.iter().copied().fold(Vec3::INFINITY, Vec3::min);
        let high = points.iter().copied().fold(Vec3::NEG_INFINITY, Vec3::max) + HAND_CELLS;
        let patches = Surface {
            normals: vec![Vec3::ZERO; points.len()],
            points,
            object: vec![],
            seen_from: vec![],
        };
        let fingers = [-1.0, 1.0]
            .iter()
            .filter_map(|&side| Finger::of(hand, side));
        Self {
            patches: match low.cmple(high).all() {
                true => Near::new(&patches, low, high),
                false => Near::new(&patches, lower, upper),
            },
            fingers: fingers.collect(),
        }
    }

    /// `grasps`, those whose fingers close onto their patches first ([`closes_onto`]) ahead of
    /// the rest, each in the order they came.
    #[inline(never)]
    fn order(&self, open: OpenHand<'_>, grasps: &mut [Grasp]) {
        let onto: Vec<bool> = grasps
            .par_iter()
            .map(|g| {
                closes_onto(
                    &self.patches,
                    open,
                    &self.fingers,
                    &g.pose,
                    g.width(),
                    g.opening,
                )
            })
            .collect();
        let lot = grasps.to_vec();
        let first = lot.iter().zip(&onto).filter(|&(_, &onto)| onto);
        let rest = lot.iter().zip(&onto).filter(|&(_, &onto)| !onto);
        for (slot, (g, _)) in grasps.iter_mut().zip(first.chain(rest)) {
            *slot = *g;
        }
    }
}

/// One finger of a hand: its side ([`HandSphere::side`]), its spheres, and the box around them
/// in the hand's frame, each sphere grown by twice [`ROUNDING`]: what it sweeps as it closes is
/// that box drawn out along the closing line, a slab far thinner than a ball around the finger.
struct Finger {
    side: f32,
    spheres: Vec<HandSphere>,
    lower: Vec3,
    upper: Vec3,
}

impl Finger {
    /// The finger of `hand` on `side`. None where no sphere stands on that side, as a hand's
    /// fixed jaw.
    fn of(hand: &[HandSphere], side: f32) -> Option<Self> {
        let spheres: Vec<HandSphere> = hand.iter().filter(|s| s.side == side).copied().collect();
        let grown = |s: &HandSphere| Vec3::splat(s.radius + 2.0 * ROUNDING);
        let lower = spheres
            .iter()
            .map(|s| s.center - grown(s))
            .reduce(Vec3::min)?;
        let upper = spheres
            .iter()
            .map(|s| s.center + grown(s))
            .reduce(Vec3::max)?;
        Some(Self {
            side,
            spheres,
            lower,
            upper,
        })
    }
}

/// How far a patch may lie from a sphere's surface, by the hand's frame, and still be put to
/// the sphere as the world has it (meters): far over what turning a point within a meter rounds
/// to, far under any surface's size.
const ROUNDING: f32 = 1e-5;

/// Whether each finger of a hand at `pose`, its fingers `opening` apart, closes onto the patches
/// `width` apart before it meets any other part of the object: each finger's spheres slid along
/// the closing line from there to where the finger stands at its patch meet none of the object's
/// `patches` ([`FirstTouch::new`]) farther from the middle than the patches and a surface's noise
/// ([`THINNEST`]). These are what a finger meets first, as GPD's antipodal test takes the
/// outermost points along the closing axis. A part of the object that stands out past a patch,
/// as a wall leaning over it, is what the finger closes on instead: closing level across a
/// leaning wall, the finger on the side it leans over meets it a finger's length from the other,
/// and the object turns in the hand until the wall lies flat on the fingers. Only the patches
/// in the box a finger's spheres sweep are put to them, each in the hand's frame, where a sphere
/// slides along one axis; one within [`ROUNDING`] of a sphere's surface is put to it as the world
/// has it.
fn closes_onto(
    patches: &Near,
    open: OpenHand<'_>,
    fingers: &[Finger],
    pose: &Pose,
    width: f32,
    opening: f32,
) -> bool {
    let closing = pose.rotation * Vec3::Y;
    let (across, toward) = (pose.rotation * Vec3::X, pose.rotation * Vec3::Z);
    let outside = width / 2.0 + THINNEST;
    let (from, to) = ((open.gap - opening) / 2.0, (open.gap - width) / 2.0);
    fingers.iter().all(|finger| {
        let at = |center: Vec3, gap: f32| {
            let slid = closing * (finger.side * (open.gap - gap) / 2.0);
            pose.position + pose.rotation * center - slid
        };
        // As the world has it: the segment a sphere's middle slides along, and the patch's
        // distance from it.
        let in_world = |sphere: &HandSphere, patch: Vec3| {
            let (a, b) = (at(sphere.center, opening), at(sphere.center, width));
            let t = (patch - a).dot(b - a) / (b - a).length_squared().max(f32::MIN_POSITIVE);
            patch.distance(a + (b - a) * t.clamp(0.0, 1.0)) <= sphere.radius
        };
        let (slid_from, slid_to) = (finger.side * from, finger.side * to);
        let (least, most) = (slid_from.min(slid_to), slid_from.max(slid_to));
        let mut lower = finger.lower - Vec3::Y * most;
        let mut upper = finger.upper - Vec3::Y * least;
        // None within the patches' band counts: the box starts past it where it reaches no
        // farther across it.
        if lower.y >= -outside {
            lower.y = lower.y.max(outside);
        }
        if upper.y <= outside {
            upper.y = upper.y.min(-outside);
        }
        if lower.y > upper.y {
            return true;
        }
        let meets = |patch: Vec3| {
            let off = patch - pose.position;
            let y = off.dot(closing);
            if y.abs() <= outside || y < lower.y || y > upper.y {
                return false;
            }
            let (x, z) = (off.dot(across), off.dot(toward));
            if x < lower.x || x > upper.x || z < lower.z || z > upper.z {
                return false;
            }
            finger.spheres.iter().any(|sphere| {
                let c = sphere.center;
                let dy = y - y.clamp(c.y - most, c.y - least);
                let gap = (x - c.x).powi(2) + dy * dy + (z - c.z).powi(2);
                if gap > (sphere.radius + ROUNDING).powi(2) {
                    return false;
                }
                let inside = (sphere.radius - ROUNDING).max(0.0);
                gap <= inside * inside || in_world(sphere, patch)
            })
        };
        let axes = [across, closing, toward];
        !in_box(patches, pose.position, axes, (lower, upper), meets)
    })
}

/// Whether `hit` holds for any of `near`'s points in the box from `bounds.0` to `bounds.1` along
/// `axes` from `origin`: the points of every cell the box reaches into, as a cell lies past it
/// along one of its axes by no more than the cell's own half width along it.
fn in_box(
    near: &Near,
    origin: Vec3,
    axes: [Vec3; 3],
    bounds: (Vec3, Vec3),
    hit: impl Fn(Vec3) -> bool,
) -> bool {
    let (middle, half) = ((bounds.0 + bounds.1) / 2.0, (bounds.1 - bounds.0) / 2.0);
    let center = origin + axes[0] * middle.x + axes[1] * middle.y + axes[2] * middle.z;
    let extent = axes[0].abs() * half.x + axes[1].abs() * half.y + axes[2].abs() * half.z;
    let (lower, upper) = (near.along(center - extent), near.along(center + extent));
    let cell = Vec3::splat(near.size / 2.0);
    let reach = half + Vec3::from(axes.map(|axis| axis.abs().dot(cell)));
    for z in lower[2]..=upper[2] {
        for y in lower[1]..=upper[1] {
            for x in lower[0]..=upper[0] {
                let at = (z * near.cells[1] + y) * near.cells[0] + x;
                let (start, end) = (near.starts[at] as usize, near.starts[at + 1] as usize);
                if start == end {
                    continue;
                }
                let middle =
                    near.lower + (Vec3::new(x as f32, y as f32, z as f32) + 0.5) * near.size;
                let off = middle - center;
                let along = Vec3::from(axes.map(|axis| off.dot(axis)));
                if along.abs().cmpgt(reach).any() {
                    continue;
                }
                if near.points[start..end].iter().any(|&point| hit(point)) {
                    return true;
                }
            }
        }
    }
    false
}

impl Default for SurfaceGraspOptions {
    fn default() -> Self {
        Self {
            turns: 8,
            floor: None,
            overlap: 0.01,
            contact: 0.005,
            approach: 0.1,
            shell: Some(f32::INFINITY),
            narrow: false,
            near: None,
            close_on: None,
            clearance: 0.0,
            first_touch: true,
        }
    }
}

/// The most points [`Surface::from_shapes`] makes: the top and bottom of a support of the most
/// cells `rests_on` reads, at the two points a cell its step puts on a face.
const MOST_POINTS: f64 = 4.0 * crate::rest::MOST_CELLS as f64;

/// About how many points [`on_shape`] puts on `shape` at `step`: its area over a step squared,
/// and for a grid, as many as its lattice puts in the band about the zero in each cell the zero
/// passes through.
fn estimated(shape: &Obstacle, step: f32) -> f64 {
    let (pi, step) = (std::f64::consts::PI, f64::from(step));
    match *shape {
        Obstacle::Cuboid { half_extents, .. } => {
            let h = half_extents.as_dvec3();
            8.0 * (h.x * h.y + h.y * h.z + h.z * h.x) / (step * step)
        }
        Obstacle::Sphere { radius, .. } => 4.0 * pi * f64::from(radius).powi(2) / (step * step),
        Obstacle::Cylinder {
            radius,
            half_height,
            ..
        } => {
            let r = f64::from(radius);
            2.0 * pi * r * (2.0 * f64::from(half_height) + r) / (step * step)
        }
        Obstacle::Capsule {
            radius,
            half_length,
            ..
        } => {
            let r = f64::from(radius);
            4.0 * pi * r * (f64::from(half_length) + r) / (step * step)
        }
        Obstacle::Sdf { ref grid, .. } => {
            let per_cell = f64::from(lattice_step(grid, step as f32).0);
            crossed(grid).count() as f64 * 3f64.sqrt() * per_cell * per_cell
        }
    }
}

/// Points over `shape`'s surface, no farther apart than `spacing` along it, each with the unit
/// normal out of the shape, in the shape's world frame.
fn on_shape(shape: &Obstacle, spacing: f32, out: &mut Vec<(Vec3, Vec3)>) {
    let pose = shape.pose();
    let mut push = |p: Vec3, n: Vec3| {
        out.push((pose.position + pose.rotation * p, pose.rotation * n));
    };
    match *shape {
        Obstacle::Cuboid { half_extents, .. } => {
            for (k, sign) in (0..3).flat_map(|k| [(k, -1.0), (k, 1.0)]) {
                let (u, v) = ((k + 1) % 3, (k + 2) % 3);
                let mut normal = Vec3::ZERO;
                normal[k] = sign;
                for a in evenly(-half_extents[u], half_extents[u], spacing) {
                    for b in evenly(-half_extents[v], half_extents[v], spacing) {
                        let mut p = normal * half_extents[k];
                        (p[u], p[v]) = (a, b);
                        push(p, normal);
                    }
                }
            }
        }
        Obstacle::Sphere { radius, .. } => zone(radius, 0.0, 0.0..PI, spacing, &mut push),
        Obstacle::Cylinder {
            radius,
            half_height,
            ..
        } => {
            side(radius, half_height, spacing, &mut push);
            for z in [-half_height, half_height] {
                for rho in evenly(0.0, radius, spacing) {
                    for d in circle(rho, spacing) {
                        push((d * rho).extend(z), Vec3::Z * z.signum());
                    }
                }
            }
        }
        Obstacle::Capsule {
            radius,
            half_length,
            ..
        } => {
            side(radius, half_length, spacing, &mut push);
            zone(radius, half_length, 0.0..FRAC_PI_2, spacing, &mut push);
            zone(radius, -half_length, FRAC_PI_2..PI, spacing, &mut push);
        }
        Obstacle::Sdf { ref grid, .. } => on_grid(grid, spacing, &mut push),
    }
}

/// Points where `grid`'s distance is zero, no farther apart than `spacing`, each with the unit
/// normal out of it, in the grid's frame: a lattice that fine over each cell the zero passes
/// through, its points within half a step's diagonal of it moved onto it along the gradient.
fn on_grid(grid: &SdfGrid, spacing: f32, push: &mut impl FnMut(Vec3, Vec3)) {
    let (per_cell, step) = lattice_step(grid, spacing);
    let band = step * 3f32.sqrt() / 2.0;
    let lattice: Vec<Vec3> = cube(per_cell).map(|c| (c.as_vec3() + 0.5) * step).collect();
    for low in crossed(grid) {
        for &offset in &lattice {
            let mut p = low + offset;
            if grid.distance(p).value.abs() > band {
                continue;
            }
            // Newton's steps onto the zero of the cell's interpolation.
            for _ in 0..4 {
                let d = grid.distance(p);
                let length = d.gradient.length_squared();
                if length == 0.0 {
                    break;
                }
                p -= d.gradient * (d.value / length);
            }
            let d = grid.distance(p);
            if d.value.abs() <= ROUNDING {
                push(p, d.gradient.normalize_or_zero());
            }
        }
    }
}

/// How many steps a lattice no coarser than `spacing` takes across each of `grid`'s cells, and
/// how long they are.
fn lattice_step(grid: &SdfGrid, spacing: f32) -> (u32, f32) {
    let per_cell = (grid.voxel / spacing).ceil().max(1.0) as u32;
    (per_cell, grid.voxel / per_cell as f32)
}

/// The `n` points of a cube `n` to a side, x fastest.
fn cube(n: u32) -> impl Iterator<Item = UVec3> {
    (0..n.pow(3)).map(move |c| UVec3::new(c % n, c / n % n, c / n / n))
}

/// The lower corners of the cells of `grid` its zero passes through: those with a corner at or
/// under zero and one at or over it.
fn crossed(grid: &SdfGrid) -> impl Iterator<Item = Vec3> + '_ {
    let corners: Vec<Vec3> = cube(2).map(|c| c.as_vec3() * grid.voxel).collect();
    let [nx, ny, nz] = grid.dims.map(|n| n.saturating_sub(1));
    let cells =
        (0..nz).flat_map(move |k| (0..ny).flat_map(move |j| (0..nx).map(move |i| (i, j, k))));
    let lows = cells.map(|(i, j, k)| grid.origin + UVec3::new(i, j, k).as_vec3() * grid.voxel);
    lows.filter(move |&low| {
        let values = corners.iter().map(|&c| grid.distance(low + c).value);
        let (least, most) = values.fold((f32::INFINITY, f32::NEG_INFINITY), |(l, m), v| {
            (l.min(v), m.max(v))
        });
        least <= 0.0 && most >= 0.0
    })
}

/// From `low` to `high`, both included, in even steps no longer than `spacing`.
fn evenly(low: f32, high: f32, spacing: f32) -> impl Iterator<Item = f32> {
    let steps = ((high - low) / spacing).ceil() as usize;
    (0..=steps).map(move |k| match steps {
        0 => low,
        _ => low + (high - low) * k as f32 / steps as f32,
    })
}

/// Directions round a circle of `radius`, their points on it no farther apart than `spacing`:
/// one at a radius of zero.
fn circle(radius: f32, spacing: f32) -> impl Iterator<Item = Vec2> {
    let count = ((TAU * radius / spacing).ceil() as usize).max(1);
    (0..count).map(move |j| Vec2::from_angle(TAU * j as f32 / count as f32))
}

/// The side of a cylinder along z of `radius`, from `-half` to `half`.
fn side(radius: f32, half: f32, spacing: f32, push: &mut impl FnMut(Vec3, Vec3)) {
    for z in evenly(-half, half, spacing) {
        for d in circle(radius, spacing) {
            push((d * radius).extend(z), d.extend(0.0));
        }
    }
}

/// The band of a sphere of `radius` about `(0, 0, z)` between the angles `polar` from its +z
/// axis.
fn zone(radius: f32, z: f32, polar: Range<f32>, spacing: f32, push: &mut impl FnMut(Vec3, Vec3)) {
    for angle in evenly(polar.start, polar.end, spacing / radius) {
        let (sin, cos) = angle.sin_cos();
        for d in circle(radius * sin, spacing) {
            let normal = (d * sin).extend(cos);
            push(normal * radius + Vec3::Z * z, normal);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::robot::{Robot, RobotOptions};
    use crate::sdf::Intrinsics;

    #[test]
    fn a_view_shows_nothing_inside_a_solid_as_seen_past() {
        let robot = Robot::load("assets/franka/franka_panda.urdf", &RobotOptions::default());
        let device = Device::cpu(&robot.unwrap()).unwrap();
        // A slab 10 cm thick over x < edge seen from 50 cm straight above, the floor past its
        // edge: across the edge, at a twentieth of a pixel's steps and edges set across a pixel.
        let k = Intrinsics {
            fx: 300.0,
            fy: 300.0,
            cx: 160.0,
            cy: 120.0,
        };
        let down = Mat3::from_cols(Vec3::X, Vec3::NEG_Y, Vec3::NEG_Z);
        let camera = Pose::new(Vec3::Z * 0.5, Quat::from_mat3(&down));
        let (mut inside, mut past) = (0, 0);
        for shift in 0..12 {
            let edge = 0.0007 + shift as f32 * 0.0001;
            let depth: Vec<f32> = (0..320 * 240)
                .map(|i| {
                    let x = 0.4 * ((i % 320) as f32 - k.cx) / k.fx;
                    if x < edge { 0.4 } else { 0.5 }
                })
                .collect();
            let image = DepthImage {
                depth: &depth,
                width: 320,
                intrinsics: k,
                camera,
            };
            let seen = Surface::from_depth(&device, &image, &[], None, 0.005).unwrap();
            let free = Free::new(
                &seen,
                Vec3::new(-0.03, -0.03, 0.0),
                Vec3::new(0.03, 0.03, 0.12),
            );
            assert_eq!(free.views.len(), 1);
            for step in 0..120 {
                let x = edge - 0.006 + step as f32 * 0.00005;
                for y in [-0.0101, 0.0, 0.0037] {
                    // Inside the slab, under its top, nothing is seen past.
                    if x < edge {
                        inside += 1;
                        let under = Vec3::new(x, y, 0.099);
                        assert!(!free.seen_past(under), "{under} in the slab, edge {edge}");
                    }
                    // Nor within one surface's noise in front of its top.
                    let over = Vec3::new(x.min(edge - 0.004), y, 0.101);
                    assert!(!free.seen_past(over), "{over} on the slab");
                }
            }
            // In front of it and past its edge, the rays went on.
            for p in [
                Vec3::new(-0.01, 0.0, 0.11),
                Vec3::new(edge + 0.006, 0.0, 0.05),
            ] {
                assert!(free.seen_past(p), "{p}");
                past += 1;
            }
        }
        assert!(inside > 1000 && past == 24);
    }

    #[test]
    fn a_place_whose_points_come_in_runs_apart_is_one_view_of_them_all() {
        // A floor read from two places. Each place's view is the same whether its points come
        // together or in runs with the other's between them, or with points of no known place,
        // which lie over the floor where they would be the nearest reading.
        let floor = |shift: f32| {
            let cells = (0..40 * 40).map(move |k| ((k % 40) as f32, (k / 40) as f32));
            cells.map(move |(x, y)| Vec3::new(x * 0.0025 - 0.05 + shift, y * 0.0025 - 0.05, 0.0))
        };
        let (first, second) = (Vec3::new(0.0, 0.0, 0.5), Vec3::new(0.3, 0.0, 0.5));
        let (a, b): (Vec<_>, Vec<_>) = (floor(0.0).collect(), floor(0.001).collect());
        let unknown = [Vec3::new(0.0, 0.0, 0.04); 5];
        let surface = |runs: &[(&[Vec3], Vec3)]| {
            let mut s = Surface::default();
            for &(points, from) in runs {
                s.points.extend(points);
                s.seen_from.extend(vec![from; points.len()]);
            }
            s.normals = vec![Vec3::Z; s.points.len()];
            s
        };
        let together = surface(&[(&a, first), (&b, second)]);
        let apart = surface(&[
            (&a[..400], first),
            (&unknown, Vec3::INFINITY),
            (&a[400..700], first),
            (&b[..300], second),
            (&a[700..], first),
            (&unknown, Vec3::NAN),
            (&b[300..], second),
        ]);
        let (lower, upper) = (Vec3::new(-0.03, -0.03, 0.0), Vec3::new(0.03, 0.03, 0.05));
        let [together, apart] = [together, apart].map(|s| Free::new(&s, lower, upper));
        assert_eq!(together.views.len(), 2);
        assert_eq!(apart.views.len(), 2);
        for (one, other) in together.views.iter().zip(&apart.views) {
            let read = one.nearest.iter().filter(|range| range.is_finite());
            assert!(read.count() > 100, "{:?} cells", one.cells);
            assert_eq!(one.origin, other.origin);
            assert_eq!((one.cells, one.cell), (other.cells, other.cell));
            assert_eq!(one.nearest, other.nearest);
        }
    }
}
