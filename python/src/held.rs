//! Objects a hand holds, objects attached to a robot, and where hands must stay along a path.

use std::collections::HashMap;

use batchplan::glam::Vec3;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::error::OrRaise;
use crate::field::{ArrayLike, Deferred, In, Items, tuple_field, value_class};
use crate::robot::Robot;
use crate::world::{Obstacle, Pose};

value_class! {
    /// Another hand's hold of an object a hand holds (`Held.also`).
    Grip(batchplan::Grip) {
        /// The hand.
        hand: batchplan::Hand,
        /// Its IK frame in the object's frame: the grasp it holds the object by.
        grasp: batchplan::Pose,
    }
    methods {
        #[new]
        fn new(hand: usize, grasp: &Pose) -> Self {
            Self(batchplan::Grip {
                hand: batchplan::Hand(hand),
                grasp: grasp.0,
            })
        }
    }
}

tuple_field!(batchplan::Grip);

/// An additional hand's grasp, either specified or measured at the current configuration.
#[derive(FromPyObject)]
pub(crate) enum OtherGrip {
    Given(Py<Grip>),
    Measure(usize),
}

value_class! {
    /// An object a hand holds, or several hands together: a pick's `TaskPlan.effect`, and what
    /// `PlanProblem.holding`, `IkProblem.holding` and `ToolPath.holding` take.
    Held(batchplan::Held) {
        /// The hand holding it: with several, the one whose frame the object is fixed to.
        hand: batchplan::Hand,
        /// Its shape in the held object's frame (centered at the origin or offset in the body's
        /// frame; its local pose is preserved when placed, like `parts`).
        object: batchplan::Obstacle,
        /// The hand's IK frame in the object's frame: the grasp that holds it.
        grasp: batchplan::Pose,
        /// Other hands that hold it too, each by its grasp, as two hands carry a tray: none,
        /// `hand` holds it alone. The object may touch the links of each, and every call that
        /// holds it keeps each hand at its grasp: a pose given for one of them places the others,
        /// and every state of a path is checked to.
        also: Vec<batchplan::Grip>,
        /// Other parts of the robot that may touch it (`RobotPart`, or a link's name), beside the
        /// links of the hands that hold it: a hand that has let go of it and has still to back
        /// off, or one that works on what another holds (`Robot.hand_links`), or what another
        /// hand holds (`RobotPart.Held`) where the two meet. Empty: none.
        touch_links: Vec<batchplan::RobotPart>,
        /// Joints the robot was loaded with locked, at the values they keep while it holds the
        /// object, as `Robot.relock` takes them: the fingers where they closed on it. Empty: as
        /// loaded.
        locked: HashMap<String, f32>,
        /// How spheres cover it: they hold all of it and reach no more than `tolerance` (5 mm)
        /// past it, however many spheres that takes, which `budget` does not cap. A smaller
        /// tolerance fits closer, with more.
        spheres: batchplan::SphereOptions,
        /// Its other shapes, where it is several (a cap of a disk and a ring of walls), each
        /// placed in the object's frame: they are the object as `object` is, and what is set on it
        /// may touch them. `Pick.parts` gives a pick's. Empty: `object` alone.
        parts: Vec<batchplan::Obstacle>,
        /// What rides on the object, set on or into it: each a shape placed in the object's
        /// frame. Every call that holds the object checks them as part of it. A place onto what
        /// another hand holds gives that hold with its object added (`Placed.onto`). Empty:
        /// nothing.
        carries: Vec<batchplan::Obstacle>,
        /// Its mass in its own frame, with what it carries (`Inertial`), for a robot that keeps
        /// torque limits (`RobotOptions.torque`): every motion that holds it is timed, stopped and
        /// checked carrying it. `None`: it weighs nothing, and the arm keeps its own limits only.
        /// Hands that hold it together cannot carry a mass.
        payload: Option<batchplan::Inertial>,
    }
    methods {
        #[new]
        #[pyo3(signature = (hand, object, grasp, **changes))]
        fn new(
            hand: usize,
            object: &Obstacle,
            grasp: &Pose,
            changes: Option<&Bound<'_, PyDict>>,
        ) -> PyResult<Self> {
            let held = batchplan::Held {
                parts: vec![],
                carries: vec![],
                touch_links: vec![],
                also: vec![],
                locked: Default::default(),
                spheres: Default::default(),
                hand: batchplan::Hand(hand),
                object: object.0.clone(),
                grasp: grasp.0,
                payload: None,
            };
            Ok(Self(Self::changed(held, changes)?))
        }

        /// The object as `robot` holds it, for `Robot.attach`: fixed to the hand's IK frame as a
        /// link contacts name `RobotPart.Held(hand)`, and free to touch the links
        /// (`Robot.hand_links`) of every hand that holds it and its `touch_links`.
        fn attachment(&self, robot: &Robot) -> PyResult<AttachedObject> {
            self.0.attachment(&robot.0).or_raise().map(AttachedObject)
        }

        /// Where the held object's frame stands in the world when `robot` is at `q`.
        fn object_pose(&self, robot: &Robot, q: ArrayLike<'_, '_>) -> PyResult<Pose> {
            let q = &q.0;
            let q = crate::field::floats_of(q, robot.0.dof(), "a configuration")?;
            if self.0.hand.0 >= robot.0.hands() {
                return Err(crate::error::InputError::new_err(format!(
                    "held.hand names hand {} of {}",
                    self.0.hand.0,
                    robot.0.hands()
                )));
            }
            Ok(Pose(self.0.object_pose(&robot.0, &q)))
        }

        /// The held object's frame in `hand`'s IK frame (`grasp.inverse()`): pass as a
        /// `tool_offset` to target the held object's frame directly.
        fn object_offset(&self) -> Pose {
            Pose(self.0.object_offset())
        }

        /// A frame given in the held object's frame (such as a mug's spout, a plate's centre or a
        /// brush's tip) expressed in `hand`'s IK frame.
        fn offset_in_hand(&self, in_object: &Pose) -> Pose {
            Pose(self.0.offset_in_hand(in_object.0))
        }

        /// Builds a `Held` directly from a live MuJoCo body (after `mj_forward`), preserving its
        /// body-frame origin, all colliding geoms (primary shape as `object` and remaining geoms
        /// as `parts`, with mesh geoms wrapped as tight geom-local cuboids), and the live `grasp`
        /// computed from `robot.ee_pose(q, hand)`. Give other hands in `also` by index to measure
        /// their grasps at the same `q`, or as `Grip` to specify their grasps. Extra keyword
        /// arguments (`touch_links`, `locked`, `spheres`, `carries`, `payload`, `grasp`) override
        /// defaults.
        #[staticmethod]
        #[pyo3(signature = (
            model,
            data,
            body_name,
            robot,
            hand,
            q,
            *,
            include_subtree = true,
            exclude = None,
            **changes
        ))]
        #[expect(
            clippy::too_many_arguments,
            reason = "Python static constructor matching MuJoCo model/data + robot/hand/q + kwargs"
        )]
        fn from_mujoco_body(
            model: &Bound<'_, PyAny>,
            data: &Bound<'_, PyAny>,
            body_name: &str,
            robot: &Robot,
            hand: usize,
            q: ArrayLike<'_, '_>,
            include_subtree: bool,
            exclude: Option<Deferred<'_, '_, In<Vec<String>>>>,
            changes: Option<&Bound<'_, PyDict>>,
        ) -> PyResult<Self> {
            let q = &q.0;
            let q = crate::field::floats_of(q, robot.0.dof(), "a configuration")?;
            robot.check_hand(hand)?;
            let (body_pose, mut shapes) = crate::world::mujoco_body_shapes(
                model,
                data,
                body_name,
                include_subtree,
                exclude,
            )?;
            let inverse = body_pose.inverse();
            let grasp = |index| inverse.mul_pose(robot.0.ee_pose(&q, batchplan::Hand(index)));
            let object = shapes.remove(0);
            let mut held = batchplan::Held {
                hand: batchplan::Hand(hand),
                object,
                parts: shapes,
                grasp: grasp(hand),
                also: vec![],
                touch_links: vec![],
                locked: Default::default(),
                spheres: Default::default(),
                carries: vec![],
                payload: None,
            };
            for (key, value) in changes.into_iter().flatten() {
                let key: String = key.extract()?;
                if key != "also" {
                    Self::set_field(&mut held, &key, &value)?;
                    continue;
                }
                let Items(others) = value.extract::<Items<OtherGrip>>()?;
                for other in others {
                    held.also.push(match other {
                        OtherGrip::Given(grip) => grip.get().0,
                        OtherGrip::Measure(index) => {
                            robot.check_hand(index)?;
                            batchplan::Grip {
                                hand: batchplan::Hand(index),
                                grasp: grasp(index),
                            }
                        }
                    });
                }
            }
            Ok(Self(held))
        }

        /// The pose of `hand`'s IK frame that places the held object's frame at `object_pose`.
        fn hand_pose(&self, object_pose: &Pose) -> Pose {
            Pose(self.0.hand_pose(object_pose.0))
        }
    }
}

value_class! {
    /// An object fixed to one of a robot's links, for `Robot.attach`: checked as part of the
    /// robot, and never with `link` or `touch_links` (such as the fingers holding it).
    AttachedObject(batchplan::AttachedObject) {
        /// The object's frame name, which must not name a link of the robot.
        name: String,
        /// The link holding it.
        link: String,
        /// The object's shapes, placed in `link`'s frame. Distance grids are not supported.
        shapes: Vec<batchplan::Obstacle>,
        /// Other links it may touch.
        touch_links: Vec<String>,
        /// How spheres cover the shapes: they hold all of them and reach no more than `tolerance`
        /// past them, however many spheres that takes, which `budget` does not cap. A single shape
        /// is fitted in its own frame, so where it sits on `link` does not change its spheres.
        spheres: batchplan::SphereOptions,
        /// Its mass in `link`'s frame (`Inertial`), which a robot that keeps torque limits
        /// carries. `None`: it weighs nothing.
        inertial: Option<batchplan::Inertial>,
    }
    methods {
        #[new]
        #[pyo3(signature = (name, link, shapes, **changes))]
        fn new(
            name: String,
            link: String,
            shapes: In<Vec<batchplan::Obstacle>>,
            changes: Option<&Bound<'_, PyDict>>,
        ) -> PyResult<Self> {
            let object = batchplan::AttachedObject {
                name,
                link,
                shapes: shapes.0,
                touch_links: Vec::new(),
                spheres: batchplan::SphereOptions::default(),
                inertial: None,
            };
            Ok(Self(Self::changed(object, changes)?))
        }
    }
}

value_class! {
    /// Where hand `hand` may be at every point of a path: its origin within `position` of
    /// `pose.position` along each axis, its z axis within `tilt` of `pose`'s z axis, and turned
    /// about that axis within `twist` of `pose`'s turn, all in the world or, with `relative_to`, in
    /// another hand's frame. A new one leaves all three free; set the ones that matter: a tray
    /// carried upright is `HandConstraint(0, pose, tilt=0.17)`.
    HandConstraint(batchplan::HandConstraint) {
        /// The hand (`RobotOptions.ee_links`).
        hand: batchplan::Hand,
        /// The hand whose frame `pose` and the bounds are in, moving with it; `None` for the
        /// world.
        relative_to: Option<batchplan::Hand>,
        /// The pose the bounds are measured from.
        pose: batchplan::Pose,
        /// How far the hand's origin may be from `pose.position` along each axis of the world, or
        /// of the hand it is relative to (meters): a box. Infinity leaves an axis free.
        position: Vec3,
        /// How far the hand's z axis may tilt from `pose`'s z axis (radians): a cone. π or more
        /// leaves it free.
        tilt: f32,
        /// How far the hand may turn about its z axis from `pose`'s turn, once its tilt is taken
        /// out (radians). π or more leaves it free. A bounded twist needs a tilt bound of at most
        /// π/2.
        twist: f32,
    }
    methods {
        /// Hand `hand` measured from `pose` in the world, with every bound free but those given.
        #[new]
        #[pyo3(signature = (hand, pose, **changes))]
        fn new(hand: usize, pose: &Pose, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
            Ok(Self(Self::changed(
                batchplan::HandConstraint::new(batchplan::Hand(hand), pose.0),
                changes,
            )?))
        }
    }
}

tuple_field!(batchplan::HandConstraint, batchplan::Pose);

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Held>()?;
    m.add_class::<Grip>()?;
    m.add_class::<AttachedObject>()?;
    m.add_class::<HandConstraint>()?;
    Ok(())
}
