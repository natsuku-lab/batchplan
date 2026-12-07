//! An outer bound on a serial chain's reachable hand poses, including the tool orientation.

use glam::{DMat3, DVec3, Vec3};

use crate::robot::{JointKind, Link, Transform};
use crate::{IkOptions, Pose};

/// A necessary condition for a hand to reach a pose. Built from the loaded chain by
/// [`crate::Robot::hand_reach`]. A pose inside the bound still needs ordinary IK.
#[derive(Clone, Debug)]
pub struct HandReach {
    shoulder: DVec3,
    arm: f64,
    /// The last joint's axis and the centre of the preceding joint's circle, in tool coordinates.
    axis: DVec3,
    center: DVec3,
    radius: f64,
    /// The relative error of the chain's f32 transforms, and the length it scales (see `of`).
    relative: f64,
    scale: f64,
}

impl HandReach {
    pub(crate) fn of<'a>(links: impl Iterator<Item = &'a Link>) -> Option<Self> {
        let mut joints = Vec::new();
        let mut frame = Transform::IDENTITY;
        let mut scale = 0.0;
        let mut count = 0;
        for link in links {
            let rotation = link.origin.rot.as_dmat3();
            if !link.origin.trans.is_finite()
                || !rotation.is_finite()
                || rotation.determinant() <= 0.0
                || !(rotation.transpose() * rotation)
                    .abs_diff_eq(DMat3::IDENTITY, 8.0 * f64::from(f32::EPSILON))
            {
                return None;
            }
            frame = frame.mul(&link.origin);
            count += 1;
            scale += link.origin.trans.as_dvec3().length();
            match link.joint {
                JointKind::Fixed => {}
                JointKind::Revolute { axis, .. } => {
                    // Some descriptions give a zero axis. Their FK is not a rotation about
                    // a line and cannot justify this certificate.
                    if !axis.is_finite() || (axis.length_squared() - 1.0).abs() > 8.0 * f32::EPSILON
                    {
                        return None;
                    }
                    joints.push((frame, axis.as_dvec3().normalize()));
                    frame = Transform::IDENTITY;
                }
                JointKind::Prismatic { .. } => return None,
            }
        }
        let (&(last, axis), arm_joints) = joints.split_last()?;
        let shoulder = arm_joints.first()?.0.trans.as_dvec3();

        // Bound the distance from the first joint to the penultimate joint. For each prefix,
        // either add the last link's length, or bound the last two links together over the
        // intervening joint's full circle, whichever gives the smaller upper bound.
        let mut arm = 0.0;
        let mut previous = 0.0;
        for i in 1..arm_joints.len() {
            let offset = arm_joints[i].0.trans.as_dvec3();
            let mut next = arm + offset.length();
            if i >= 2 {
                let (joint, axis) = arm_joints[i - 1];
                let incoming = joint.rot.as_dmat3().transpose() * joint.trans.as_dvec3();
                let along = (incoming + offset).dot(axis);
                let across = incoming.cross(axis).length() + offset.cross(axis).length();
                next = next.min(previous + along.hypot(across));
            }
            previous = arm;
            arm = next;
        }
        // Looking back from the tool, the penultimate joint lies on a circle as the last
        // revolute joint turns. This includes every point allowed by its actual joint limits.
        let offset = last.rot.as_dmat3().transpose() * last.trans.as_dvec3();
        let back = frame.rot.as_dmat3().transpose();
        let center = back * (-frame.trans.as_dvec3() - axis * offset.dot(axis));
        let radius = offset.cross(axis).length();
        // Bound compounded transform error even on long chains. When the product-error
        // estimate itself ceases to be finite, leave the ordinary solver in charge.
        let error = 64.0 * f64::from(f32::EPSILON) * f64::from(count);
        if error >= 1.0 {
            return None;
        }
        Some(Self {
            shoulder,
            arm,
            axis: (back * axis).normalize(),
            center,
            radius,
            // The loaded transforms and the solver's FK use f32. Grow by the accumulated
            // relative error of their matrix products at the scale of this particular chain.
            relative: error / (1.0 - error),
            scale: 1.0 + scale,
        })
    }

    /// True only when even the closest point of the wrist circle lies beyond the arm's
    /// maximum reach, allowing both of IK's pose tolerances. An unusable pose or tolerance
    /// supplies no bound. For a tool's pose, see [`HandReach::excludes_at`].
    #[must_use]
    pub fn excludes(&self, target: Pose, options: &IkOptions) -> bool {
        self.excludes_at(target, Vec3::ZERO, options)
    }

    /// [`HandReach::excludes`] where IK meets its tolerances at `tool`, a point in the hand's IK
    /// frame, as it does at a tool offset's position (`IkProblem::tool_offsets`): `target` is the
    /// IK frame's pose, for a tool's pose `tool_pose.mul_pose(offset.inverse())`. A hand turned
    /// within the rotation tolerance about the tool swings the wrist by the turn times its
    /// distance from the tool, not from the IK frame. `solve_ik` screens a problem with a tool so.
    #[must_use]
    pub fn excludes_at(&self, target: Pose, tool: Vec3, options: &IkOptions) -> bool {
        let (position, rotation) = (options.position_tolerance, options.rotation_tolerance);
        self.excludes_within(target, tool, position, rotation)
    }

    /// [`HandReach::excludes_at`] for IK's `position` and `rotation` tolerances.
    pub(crate) fn excludes_within(
        &self,
        target: Pose,
        tool: Vec3,
        position_tolerance: f32,
        rotation_tolerance: f32,
    ) -> bool {
        // IK accepts slightly nonunit rotations and uses their unnormalized matrix. Only
        // apply the circle argument to rigid targets up to ordinary quaternion roundoff.
        if !target.is_unit()
            || (target.rotation.length_squared() - 1.0).abs() > 8.0 * f32::EPSILON
            || !tool.is_finite()
            || !(position_tolerance > 0.0 && rotation_tolerance > 0.0)
        {
            return false;
        }
        let turn = target.rotation.as_dquat().normalize();
        let to = (target.position.as_dvec3() - self.shoulder) + turn * self.center;
        let axis = turn * self.axis;
        let nearest = to.dot(axis).hypot(to.cross(axis).length() - self.radius);
        // A rotation through angle a moves a point by at most a times its distance from the
        // rotation centre, where IK measures the position error (the tool), and never more than
        // twice that distance. IK measures its position error in f32, short by up to a few f32
        // epsilons of the error, which is the tolerance where it counts: far past `roundoff` once
        // the tolerance is hundreds of metres. Eight cover the CPU's `length` (under two) and what
        // WGSL allows the kernels' (under six). It measures its rotation error by `atan2`, which
        // GPU drivers approximate (RADV: to 1e-4 rad and 2e-5 of the angle), so a GPU may take a
        // hand turned by any angle a those leave within it: a <= (tolerance + 1e-4) / (1 - 2e-5).
        let short = 1.0 + 8.0 * f64::from(f32::EPSILON);
        let position = f64::from(position_tolerance) * short;
        let rotation = (f64::from(rotation_tolerance) + 1e-4) / (1.0 - 2e-5);
        let rotation = rotation.min(2.0);
        // The wrist circle turns about the tool, which lengthens the chain by its offset.
        let tool = tool.as_dvec3();
        let lever = (self.center - tool).length() + self.radius;
        let roundoff = self.relative * (self.scale + tool.length());
        let slack = position + rotation * lever + roundoff;
        nearest > self.arm + slack
    }
}
