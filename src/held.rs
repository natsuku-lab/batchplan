#![cfg_attr(
    not(feature = "plan"),
    expect(
        dead_code,
        reason = "multi-hand hold planning helpers are used under `plan`"
    )
)]
//! Hands holding objects ([`Held`]), for every call that solves, plans or follows with them: each
//! object fitted with spheres once, a device holding them on the same hardware, and a call's items
//! grouped by what they hold, a batch for each. Hands that hold one object together
//! ([`Held::also`]) keep their places on it: the constraints that say so ([`pinned`]) and the
//! poses that follow from one hand's ([`Held::place_hands`]) are made here, for each such call.

use std::borrow::Cow;
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, PoisonError};

use glam::{Mat3, Vec3};

use crate::constraint::{self, HandConstraint};
use crate::device::{Device, Kept, RobotPart, Worlds};
use crate::dynamics::{Carried, Inertial};
use crate::error::{Result, ensure_input, input};
use crate::robot::{self, AttachedObject, Fk, Robot};
use crate::spheres::SphereOptions;
use crate::types::{Hand, Pose};
use crate::world::{Obstacle, Shape};

/// An object a hand holds, or several hands together.
#[derive(Clone, Debug, PartialEq)]
pub struct Held {
    /// The hand holding it: with several, the one whose frame the object is fixed to.
    pub hand: Hand,
    /// Its shape in the held object's frame (centered at the origin or offset in the body's frame;
    /// its local pose is preserved when placed, like [`Held::parts`]). Must not be a distance grid.
    pub object: Obstacle,
    /// Its other shapes, where it is several, as a cap of a disk and a ring of walls: each placed
    /// in the object's frame. They are the object as `object` is: what may touch it may touch
    /// them, they touch it and one another freely, a place sets them down where it lets go, and
    /// what is set on the object (a place onto it, [`Place::onto`](crate::Place::onto)) may
    /// touch them as it may `object`. Each is covered by spheres of its own, by `spheres`, fitted
    /// in its own frame. A [`Pick`](crate::Pick)'s `parts` give a pick's. Rests and falls
    /// ([`rests_on`](crate::rests_on), [`falls_into`](crate::falls_into)) are found for `object`
    /// alone: a place stops a release at which a part sinks into a support deeper than the
    /// spheres reach past it ([`SphereOptions::tolerance`]). Empty: `object` alone.
    pub parts: Vec<Obstacle>,
    /// The hand's IK frame in the object's frame: the grasp that holds it.
    pub grasp: Pose,
    /// Other hands that hold it too, each by its grasp, as two hands carry a tray: none, `hand`
    /// holds it alone. The object is rigid between the hands that hold it. It may touch the links
    /// of each ([`Robot::hand_links`]), and every call that holds it keeps each hand at its grasp:
    /// a pose given for one of them places the others ([`IkProblem::targets`](crate::IkProblem),
    /// [`Goal::Poses`](crate::Goal)), a configuration given (a start, a goal) must have them
    /// there, and every state of a path is checked to, as under a [`HandConstraint`] that pins
    /// each to its place in `hand`'s frame. A hand that lets go leaves this list; the object stays
    /// fixed to `hand`.
    pub also: Vec<Grip>,
    /// Other parts of the robot that may touch it, beside the links of the hands that hold it:
    /// the links of a hand that has let go of it and has still to back off, or of one that works
    /// on what another holds ([`Robot::hand_links`]), an arm it rests against, or what another
    /// hand holds ([`RobotPart::Held`]) where the two meet, as a cap its pen. Contact between them
    /// and the object is no collision in any call that holds it; they are not kept anywhere.
    /// Empty: none.
    pub touch_links: Vec<RobotPart>,
    /// Joints the robot was loaded with locked (`RobotOptions::lock_joints`), at the values they
    /// keep while it holds the object, as [`Robot::relock`] takes them: the fingers where they
    /// closed on it. Every call that holds it checks the robot so; joints not named keep their
    /// values. A joint that carries a hand (a torso) is refused: some steps solve on the robot as
    /// loaded. To attach the object yourself, relock first, then attach [`Held::attachment`].
    /// Empty: as loaded.
    pub locked: HashMap<String, f32>,
    /// How spheres cover it: they hold all of it, no point of its surface outside them but for
    /// rounding, and reach no more than `tolerance` (5 mm by default) past it, however many
    /// spheres that takes, which `budget` does not cap. A gap narrower than what its spheres reach
    /// past it reads as a contact: a smaller tolerance fits closer, with more spheres. Its own
    /// `max_overhang` holds them, whatever the robot was loaded with, and then leaves some of it
    /// outside them, but for a box, a cylinder or a capsule, which their tiles hold whole within
    /// the smaller of the two unless that is zero, which no tiles keep.
    pub spheres: SphereOptions,
    /// What rides on the object, set on or into it: each a shape placed in the object's frame.
    /// Every call that holds the object checks them as part of it, as shapes of its link: what
    /// may touch the object may touch them, and they touch it and one another freely. Each is
    /// covered by spheres of its own, by `spheres`, fitted in its own frame. A place onto what
    /// another hand holds gives that hold with its object added ([`Placed::onto`]), and a place
    /// of this one sets them down with it ([`Placed::carried`]). Empty: nothing.
    ///
    /// [`Placed::onto`]: crate::Placed::onto
    /// [`Placed::carried`]: crate::Placed::carried
    pub carries: Vec<Obstacle>,
    /// Its mass in its own frame, with what it carries, for a robot that keeps torque limits
    /// ([`RobotOptions::torque`](crate::RobotOptions::torque)): every motion that holds it is
    /// timed, stopped and checked carrying it. [`Inertial::solid`] spreads a mass through
    /// `object`. `None`: it weighs nothing, and the arm keeps its own limits only. Hands that hold
    /// it together ([`Held::also`]) cannot carry a mass: how its weight is shared between the arms
    /// is not determined.
    pub payload: Option<Inertial>,
}

impl Held {
    /// Where the held object's frame stands in the world when `robot` is at `q`.
    #[must_use]
    pub fn object_pose(&self, robot: &Robot, q: &[f32]) -> Pose {
        robot.ee_pose(q, self.hand).mul_pose(self.object_offset())
    }

    /// The held object's frame in `self.hand`'s IK frame (`grasp.inverse()`): pass as a
    /// `tool_offset` to target the held object's frame directly.
    #[must_use]
    pub fn object_offset(&self) -> Pose {
        self.grasp.rigid().inverse()
    }

    /// A frame given in the held object's frame (such as a mug's spout, a plate's centre or a
    /// brush's tip) expressed in `self.hand`'s IK frame: pass as a `tool_offset` to target that
    /// feature directly.
    #[must_use]
    pub fn offset_in_hand(&self, in_object: Pose) -> Pose {
        self.object_offset().mul_pose(in_object)
    }

    /// The pose of `self.hand`'s IK frame that places the held object's frame at `object_pose`.
    #[must_use]
    pub fn hand_pose(&self, object_pose: Pose) -> Pose {
        object_pose.mul_pose(self.grasp.rigid())
    }

    /// The object as `robot` holds it, for [`Robot::attach`]: fixed to the hand's IK frame as a
    /// link that contacts name [`RobotPart::Held`], its shapes the object, its parts
    /// ([`Held::parts`]) and then what it carries ([`Held::carries`]), and free to touch the links
    /// ([`Robot::hand_links`]) of every hand that holds it and its [`Held::touch_links`]. Attached
    /// so, several shapes are fitted with spheres together; the calls that hold it fit each shape
    /// on its own.
    pub fn attachment(&self, robot: &Robot) -> Result<AttachedObject> {
        let hands = self.hands().map(|(hand, _)| hand);
        robot.check_hand(self.hand, "held.hand names ")?;
        for (k, grip) in self.also.iter().enumerate() {
            robot.check_hand(grip.hand, format_args!("held.also[{k}] names "))?;
        }
        let in_hand = self.grasp.rigid().inverse();
        let mut shapes: Vec<Obstacle> = self.shapes_at(in_hand).collect();
        shapes.extend(self.carried_at(in_hand));
        Ok(AttachedObject {
            name: held_link(self.hand),
            link: robot.links[robot.ee_links[self.hand.0]].name.clone(),
            shapes,
            touch_links: hands
                .flat_map(|hand| robot.hand_links(hand))
                .map(String::from)
                .chain(self.touch_links.iter().map(link_of))
                .collect(),
            spheres: self.spheres,
            inertial: self.payload.map(|payload| in_frame(&payload, in_hand)),
        })
    }

    /// What `robot` carries holding it, for timing: its payload in its hand's IK link's frame;
    /// `None` where it has none, or the robot keeps no torque limits. An `Error::Input` where
    /// hands hold it together and it has a mass to share between them.
    pub(crate) fn carried(&self, robot: &Robot) -> Result<Option<Carried>> {
        let Some(payload) = self.payload.filter(|_| robot.dynamics.gravity.is_some()) else {
            return Ok(None);
        };
        ensure_input!(
            self.also.is_empty(),
            "hands {} hold an object of {} kg together, and how its weight is shared between the \
             arms is not determined: torque limits are kept for an object one hand holds",
            self.hands()
                .map(|(hand, _)| hand.0.to_string())
                .collect::<Vec<_>>()
                .join(" and "),
            payload.mass
        );
        robot.check_hand(self.hand, "the payload's held.hand names ")?;
        // A robot that has it attached carries its mass already.
        ensure_input!(
            !holds(robot, self.hand),
            "hand {} holds an object of {} kg, and the robot has it attached already: its mass \
             would count twice; time on the robot without it",
            self.hand.0,
            payload.mass
        );
        Ok(Some(Carried {
            link: robot.ee_links[self.hand.0],
            inertial: in_frame(&payload, self.grasp.rigid().inverse()),
        }))
    }

    /// What it carries ([`Held::carries`]), in order, with the object's frame at `pose`, bare
    /// ([`Obstacle::bare`]).
    pub(crate) fn carried_at(&self, pose: Pose) -> impl Iterator<Item = Obstacle> + '_ {
        self.carries
            .iter()
            .map(move |rider| rider.transformed(pose).bare())
    }

    /// The object and its parts ([`Held::parts`]), in order, with its frame at `pose`, bare
    /// ([`Obstacle::bare`]).
    pub(crate) fn shapes_at(&self, pose: Pose) -> impl Iterator<Item = Obstacle> + '_ {
        let shapes = std::iter::once(&self.object).chain(&self.parts);
        shapes.map(move |shape| shape.transformed(pose).bare())
    }

    /// Every hand that holds it with its grasp, `hand` first.
    pub(crate) fn hands(&self) -> impl Iterator<Item = (Hand, Pose)> + Clone + '_ {
        let also = self.also.iter().map(|grip| (grip.hand, grip.grasp));
        std::iter::once((self.hand, self.grasp)).chain(also)
    }

    /// The other hands that hold it with hand `hand`, each with its place in that hand's frame,
    /// as their grasps put them: none where `hand` does not hold it, or holds it alone.
    pub(crate) fn partners(&self, hand: Hand) -> impl Iterator<Item = (Hand, Pose)> + '_ {
        let own = self.hands().find(|&(holder, _)| holder == hand);
        own.into_iter().flat_map(move |(_, grasp)| {
            let to_object = grasp.rigid().inverse();
            let others = self.hands().filter(move |&(other, _)| other != hand);
            others.map(move |(other, grasp)| (other, to_object.mul_pose(grasp.rigid())))
        })
    }

    /// Where each other hand that holds it stays in `hand`'s frame, pinned at its grasp.
    fn pins(&self) -> impl Iterator<Item = HandConstraint> + '_ {
        self.partners(self.hand)
            .map(|(hand, place)| HandConstraint {
                relative_to: Some(self.hand),
                position: Vec3::ZERO,
                tilt: 0.0,
                twist: 0.0,
                ..HandConstraint::new(hand, place)
            })
    }

    /// An `Error::Input` where hands hold it together and hand `hand`, which is none of them,
    /// would follow a path on joints that move one of them, but for those the path holds
    /// (`hold`): it would pull them off their grasps. For `what`.
    pub(crate) fn check_moved_by(
        &self,
        robot: &Robot,
        hand: Hand,
        hold: &[usize],
        what: &str,
    ) -> Result<()> {
        if self.also.is_empty() || self.hands().any(|(holder, _)| holder == hand) {
            return Ok(());
        }
        let moved = robot.hand_joints(hand);
        let moves = |holder: Hand| {
            let own = robot.hand_joints(holder);
            own.iter().any(|j| moved.contains(j) && !hold.contains(j))
        };
        if let Some((holder, _)) = self.hands().find(|&(holder, _)| moves(holder)) {
            return Err(input!(
                "{what}: hand {} follows a path on joints that move hand {}, which \
                 holds an object with another hand: follow with one of the hands that hold it, \
                 or hold those joints",
                hand.0,
                holder.0
            ));
        }
        Ok(())
    }

    /// An `Error::Input` where more hands than one hold it, for `what`, which moves one hand's.
    pub(crate) fn check_one_hand(&self, what: &str) -> Result<()> {
        ensure_input!(
            self.also.is_empty(),
            "{what}: hands {} and {} hold the object together, and this call moves what one hand \
             holds",
            self.hand.0,
            self.also.first().map_or(self.hand, |grip| grip.hand).0
        );
        Ok(())
    }

    /// Why `q` does not hold it, if it does not: which of the other hands is off its grasp where
    /// `hand` is at its own, and by how much. None for one hand's hold.
    pub(crate) fn off_its_grasps(&self, robot: &Robot, q: &[f32]) -> Option<String> {
        self.pins().find_map(|pin| {
            let off = constraint::breach(robot, &[pin], q)?;
            Some(format!(
                "hand {} is not at its grasp of the object hand {} holds: {off}",
                pin.hand.0, self.hand.0
            ))
        })
    }

    /// Places the hands that hold it in `targets` (a pose or none per hand of `robot`), for
    /// `what`: from the first of them given a pose, which stays as given, the others are where
    /// their grasps put them. An `Error::Input` where one given a pose of its own breaks its pin
    /// ([`Held::also`]), as a configuration with the hands there would; nothing where none has a
    /// pose, or one hand holds it. The hold is one `robot` can take ([`Held::check_on`]).
    pub(crate) fn place_hands(
        &self,
        robot: &Robot,
        targets: &mut [Option<Pose>],
        what: &str,
    ) -> Result<()> {
        if self.also.is_empty() {
            return Ok(());
        }
        let given = self.hands().find_map(|(hand, grasp)| {
            let target = targets.get(hand.0).copied().flatten()?;
            Some((hand, target.rigid().mul_pose(grasp.rigid().inverse())))
        });
        let Some((first, object)) = given else {
            return Ok(());
        };
        // The hands as given, and those not given where their grasps put them.
        let mut fk = Fk::new(robot.links.len());
        for (hand, grasp) in self.hands() {
            let given = targets.get(hand.0).copied().flatten();
            let at = given.map_or_else(|| object.mul_pose(grasp.rigid()), Pose::rigid);
            let link = robot.ee_links[hand.0];
            (fk.pos[link], fk.rot[link]) = (at.position, Mat3::from_quat(at.rotation));
        }
        let off = self.pins().find_map(|pin| {
            let off = constraint::breach_at(robot, &[pin], &fk)?;
            Some((pin.hand.0, off))
        });
        if let Some((hand, off)) = off {
            return Err(input!(
                "{what}: the pose given hand {hand} is off its grasp of the object hand {} holds \
                 ({off}): give one of the hands that hold it a pose, or poses that keep their \
                 grasps",
                self.hand.0
            ));
        }
        for (hand, grasp) in self.hands().filter(|&(hand, _)| hand != first) {
            if let Some(target) = targets.get_mut(hand.0) {
                *target = Some(object.mul_pose(grasp.rigid()));
            }
        }
        Ok(())
    }

    /// Checks the task's object before the other objects in `holding` become links of the robot.
    pub(crate) fn check_for_task(
        &self,
        robot: &Robot,
        worlds: &Worlds,
        holding: &[Held],
        what: &str,
    ) -> Result<()> {
        let others: Vec<Hand> = holding.iter().map(|h| h.hand).collect();
        self.check_on(robot, &others, what)?;
        if let Some((hand, _)) = self.hands().find(|(hand, _)| others.contains(hand)) {
            return Err(input!(
                "{what}: {hand} holds an object in the task's `holding` already"
            ));
        }
        check_order(
            robot.links.len() + holding.len(),
            worlds,
            std::slice::from_ref(self),
            what,
        )
    }

    /// Whether `robot`, which must not hold one in that hand already, can hold it, whatever the
    /// worlds, its `touch_links` naming links of the robot or of `others`, the objects held with
    /// it: an `Error::Input` naming `what` holds it where not.
    fn check_on(&self, robot: &Robot, others: &[Hand], what: &str) -> Result<()> {
        robot.check_hand(
            self.hand,
            format_args!("{what}: the held object's hand names "),
        )?;
        ensure_input!(
            !holds(robot, self.hand),
            "{what}: hand {} holds an object, and the robot already holds one there, as a task's \
             `holding` or a robot it is attached to does: work with another hand, or with the \
             device that holds nothing there",
            self.hand.0
        );
        for (k, grip) in self.also.iter().enumerate() {
            robot.check_hand(
                grip.hand,
                format_args!("{what}: the held object's also[{k}].hand names "),
            )?;
            ensure_input!(
                grip.hand != self.hand
                    && self.also[..k].iter().all(|other| other.hand != grip.hand),
                "{what}: hand {} holds the object too, which must be another of the robot's {} \
                 hands than hand {}, named once",
                grip.hand.0,
                robot.hands(),
                self.hand.0
            );
            grip.grasp.check(format_args!(
                "{what}: {}'s grasp of the held object",
                grip.hand
            ))?;
            ensure_input!(
                !holds(robot, grip.hand),
                "{what}: hand {} holds the object too, and the robot already holds one there, as \
                 a task's `holding` or a robot it is attached to does: work with another hand, or \
                 with the device that holds nothing there",
                grip.hand.0
            );
        }
        for part in &self.touch_links {
            check_part(robot, part, format_args!("{what}: touch_links"))?;
        }
        let unknown = |part: &&RobotPart| match part {
            RobotPart::Link(name) => robot.links.iter().all(|l| l.name != *name),
            RobotPart::Held(hand) => !holds(robot, *hand) && !others.contains(hand),
        };
        if let Some(unknown) = self.touch_links.iter().find(unknown) {
            return Err(match unknown {
                RobotPart::Link(name) => {
                    input!(
                        "{what}: the held object may touch '{name}', which is no link of the robot"
                    )
                }
                RobotPart::Held(hand) => input!(
                    "{what}: the held object may touch what {hand} holds, which neither the robot \
                     nor what it holds with it holds: hold that too"
                ),
            });
        }
        check_locked(robot, &self.locked, what)?;
        self.spheres
            .check()
            .map_err(|e| input!("{what}: the held object's spheres: {e}"))?;
        ensure_input!(
            !matches!(self.object.shape, Shape::Sdf { .. }),
            "{what}: the held object is a distance grid, which cannot be held"
        );
        // In the object's frame, preserving any local offset.
        self.object
            .check()
            .map_err(|e| input!("{what}: the held object: {e}, got {:?}", self.object))?;
        for (k, part) in self.parts.iter().enumerate() {
            ensure_input!(
                !matches!(part.shape, Shape::Sdf { .. }),
                "{what}: the held object's part {k} is a distance grid, which cannot be held"
            );
            part.check()
                .map_err(|e| input!("{what}: the held object's part {k}: {e}, got {part:?}"))?;
        }
        for (k, rider) in self.carries.iter().enumerate() {
            ensure_input!(
                !matches!(rider.shape, Shape::Sdf { .. }),
                "{what}: what the held object carries, shape {k}, is a distance grid, which cannot \
                 be held"
            );
            rider.check().map_err(|e| {
                input!("{what}: what the held object carries, shape {k}: {e}, got {rider:?}")
            })?;
        }
        self.grasp.check(format_args!("{what}: the held grasp"))?;
        if let Some(fault) = self.payload.as_ref().and_then(Inertial::fault) {
            return Err(input!("{what}: the held object's payload has {fault}"));
        }
        self.carried(robot).map_err(|e| input!("{what}: {e}"))?;
        Ok(())
    }

    /// `robot` holding the object as [`Held::attachment`] attaches it, with `spheres` fitted to
    /// the object in its own frame and placed by the grasp, as attaching it would place them, and
    /// `riders`, per part and then per shape it carries, that shape's spheres in its own frame,
    /// placed where it stands.
    fn holding(
        &self,
        robot: &Robot,
        spheres: &[[f32; 4]],
        riders: &[&[[f32; 4]]],
    ) -> Result<Robot> {
        let in_hand = self.grasp.rigid().inverse();
        let mut placed = robot::placed_spheres(spheres, in_hand.mul_pose(self.object.pose.rigid()));
        let others = self.parts.iter().chain(&self.carries);
        for (rider, spheres) in others.zip(riders) {
            let at = in_hand.mul_pose(rider.pose.rigid());
            placed.extend(robot::placed_spheres(spheres, at));
        }
        if self.locked.is_empty() {
            return robot.attach_with(&self.attachment(robot)?, || Ok(placed));
        }
        let relocked = robot.relock(&self.locked)?;
        relocked.attach_with(&self.attachment(&relocked)?, || Ok(placed))
    }
}

/// That `locked` (a task's or a hold's `locked`) names joints `robot` was loaded with locked and
/// can take per task, at values it can: none carries a hand, whose IK, plans and constraints the
/// call solves on the robot as loaded. An `Error::Input` naming `what` holds them where not.
pub(crate) fn check_locked(robot: &Robot, locked: &HashMap<String, f32>, what: &str) -> Result<()> {
    if locked.is_empty() {
        return Ok(());
    }
    if let Some((joint, hand)) = locked
        .keys()
        .find_map(|j| robot.hand_carried_by(j).map(|h| (j, h)))
    {
        return Err(input!(
            "{what}: locked joint '{joint}' carries hand {hand}; only joints off the hands' \
             chains, as fingers, take other values per task or hold"
        ));
    }
    robot
        .relock(locked)
        .map(|_| ())
        .map_err(|e| input!("{what}: its locked joints: {e}"))
}

/// `inertial`, given in a frame, in the frame where that one is at `pose`.
fn in_frame(inertial: &Inertial, pose: Pose) -> Inertial {
    inertial.moved(&robot::Transform {
        rot: Mat3::from_quat(pose.rotation),
        trans: pose.position,
    })
}

/// What the name of the link an object held by hand `n` is attached as starts with: the one place
/// that name is spelled. Callers name that link [`RobotPart::Held`].
const HELD_LINK: &str = "held by hand ";

/// The name of the link an object held by `hand` is attached as.
pub(crate) fn held_link(hand: Hand) -> String {
    format!("{HELD_LINK}{}", hand.0)
}

/// The part of the robot its link `name` is: what a hand holds where it is that link
/// ([`held_link`]), else the link.
pub(crate) fn part(name: &str) -> RobotPart {
    let hand = name.strip_prefix(HELD_LINK).and_then(|n| n.parse().ok());
    match hand.map(Hand).filter(|&hand| held_link(hand) == name) {
        Some(hand) => RobotPart::Held(hand),
        None => RobotPart::Link(name.to_owned()),
    }
}

/// Checks a touch argument's hand index or link spelling. A held link has one spelling,
/// [`RobotPart::Held`], even on a robot with the object already attached.
pub(crate) fn check_part(
    robot: &Robot,
    part: &RobotPart,
    what: impl std::fmt::Display,
) -> Result<()> {
    match part {
        RobotPart::Held(hand) => robot.check_hand(*hand, format_args!("{what} names ")),
        RobotPart::Link(name) => {
            if let RobotPart::Held(hand) = self::part(name) {
                return Err(input!(
                    "{what}: the link {name:?} is what {hand} holds: name it `RobotPart::Held(Hand({}))`",
                    hand.0
                ));
            }
            Ok(())
        }
    }
}

/// The name of the link `part` is on a robot that has it.
pub(crate) fn link_of(part: &RobotPart) -> String {
    match part {
        RobotPart::Link(name) => name.clone(),
        RobotPart::Held(hand) => held_link(*hand),
    }
}

/// Whether hand `hand` of `robot` holds an object: one a device holds, as a task's `holding` gives
/// it.
pub(crate) fn holds(robot: &Robot, hand: Hand) -> bool {
    let link = held_link(hand);
    robot.links.iter().any(|l| l.name == link)
}

/// Whether the hand will be occupied after attaching the task's other objects.
pub(crate) fn occupied(robot: &Robot, holding: &[Held], hand: Hand) -> bool {
    holds(robot, hand) || holding.iter().any(|held| held.hand == hand)
}

/// Whether `robot`, holding nothing in the hands that hold them, can hold each of `holding` at
/// once in `worlds`: an `Error::Input` naming `what()` where not. `what` is named only where
/// something is held, so that a batch that holds nothing makes no name for each item.
pub(crate) fn check_holding(
    robot: &Robot,
    worlds: &Worlds,
    holding: &[Held],
    what: impl Fn() -> String,
) -> Result<()> {
    if holding.is_empty() {
        return Ok(());
    }
    let what = what();
    check_holding_on(robot, holding, &what)?;
    check_order(robot.links.len(), worlds, holding, &what)
}

/// Whether `robot`, holding nothing in the hands that hold them, can hold each of `holding` at
/// once, whatever the worlds: each a hold it can take, no hand in two, any free to name another
/// ([`RobotPart::Held`] of its hand), not itself, in its `touch_links`. An `Error::Input` naming
/// `what` where not.
pub(crate) fn check_holding_on(robot: &Robot, holding: &[Held], what: &str) -> Result<()> {
    for (k, held) in holding.iter().enumerate() {
        let what = match holding.len() {
            1 => Cow::Borrowed(what),
            _ => Cow::Owned(format!("{what}, held object {k}")),
        };
        let others = holding.iter().enumerate().filter(|&(j, _)| j != k);
        let others: Vec<Hand> = others.map(|(_, other)| other.hand).collect();
        held.check_on(robot, &others, &what)?;
        let earlier = |hand: Hand| {
            let mut before = holding[..k].iter();
            before.position(|other| other.hands().any(|(holder, _)| holder == hand))
        };
        if let Some((hand, other)) = held
            .hands()
            .find_map(|(hand, _)| Some((hand, earlier(hand)?)))
        {
            return Err(input!(
                "{what}: hand {} holds held object {other} too, and a hand holds one object",
                hand.0
            ));
        }
    }
    Ok(())
}

/// The positions in `holding` in the order a robot attaches them to serve `worlds`: first those
/// whose links the worlds number after the robot's own (what hands come to hold, which their
/// touches let touch obstacles, `Touch::held`), in that order, then the rest in theirs. An
/// `Error::Input` naming `what` where the links would not line up ([`check_order`]).
fn attach_order(
    robot: &Robot,
    worlds: &Worlds,
    holding: &[Held],
    what: &str,
) -> Result<Vec<usize>> {
    check_order(robot.links.len(), worlds, holding, what)?;
    let numbered = (robot.links.len()..).map_while(|link| worlds.link_name(link));
    let mut order: Vec<usize> = numbered
        .filter_map(|link| holding_as(holding, &part(link)))
        .collect();
    let rest: Vec<usize> = (0..holding.len()).filter(|k| !order.contains(k)).collect();
    order.extend(rest);
    Ok(order)
}

/// That `holding` can be attached in an order `worlds` take ([`attach_order`]): an `Error::Input`
/// naming `what` where the worlds number a link that `holding` lacks before one it has, or one at
/// all where it holds an object they do not number, which is attached after those they do.
fn check_order(first_link: usize, worlds: &Worlds, holding: &[Held], what: &str) -> Result<()> {
    let refused = |hand: Hand, lacking: &RobotPart| {
        input!(
            "{what}: holds an object in {hand}, and these worlds let {lacking} touch obstacles \
             before it (`Touch::held`), which it does not hold: hold that too, or upload worlds \
             that do not name it"
        )
    };
    let numbered = || (first_link..).map_while(|link| worlds.link_name(link).map(part));
    let (mut lacking, mut named) = (None, 0);
    for link in numbered() {
        match holding_as(holding, &link) {
            Some(k) => {
                if let Some(lacking) = &lacking {
                    return Err(refused(holding[k].hand, lacking));
                }
                named += 1;
            }
            None => lacking = lacking.or(Some(link)),
        }
    }
    if let Some(lacking) = lacking
        && named < holding.len()
    {
        let listed = |held: &Held| numbered().any(|link| link == RobotPart::Held(held.hand));
        let unnamed = holding
            .iter()
            .find(|&held| !listed(held))
            .expect("fewer named than held leaves one unnamed");
        return Err(refused(unnamed.hand, &lacking));
    }
    Ok(())
}

/// The position in `holding` of the object that is part `link` of the robot holding it.
fn holding_as(holding: &[Held], link: &RobotPart) -> Option<usize> {
    holding
        .iter()
        .position(|held| *link == RobotPart::Held(held.hand))
}

/// Runs `run` on each group of items that hold alike (`holds`: per item, what it holds), with the
/// items' indices in order: on `device` for those holding nothing, and on a device holding the
/// objects for the rest, every object fitted once and attached in the order `worlds` take
/// ([`attach_order`]). Groups run on the device's threads, as many at a time as it has
/// (`Device::in_turns`); a call with one group runs it on the calling thread, and one with no
/// items runs `run` once on `device` with none.
pub(crate) fn by_hold<R: Send>(
    device: &Device,
    worlds: &Worlds,
    holds: &[&[Held]],
    run: impl Fn(&Device, &[usize]) -> Result<R> + Sync,
) -> Result<Vec<(Vec<usize>, R)>> {
    // Group 0 holds nothing; group k + 1 holds `distinct[k]`.
    let mut distinct: Vec<&[Held]> = vec![];
    let mut groups: Vec<Vec<usize>> = vec![vec![]];
    for (i, &hold) in holds.iter().enumerate() {
        let group = match hold {
            [] => 0,
            held => match distinct.iter().position(|&d| d == held) {
                Some(k) => k + 1,
                None => {
                    distinct.push(held);
                    groups.push(vec![]);
                    distinct.len()
                }
            },
        };
        groups[group].push(i);
    }
    let holders = sets_holders(device, worlds, &distinct)?;
    let on = |group: usize| match group {
        0 => device,
        k => &holders[k - 1],
    };
    let mut groups: Vec<(usize, Vec<usize>)> = groups
        .into_iter()
        .enumerate()
        .filter(|(_, items)| !items.is_empty())
        .collect();
    if groups.len() <= 1 {
        let (group, items) = groups.pop().unwrap_or_default();
        let result = run(on(group), &items)?;
        return Ok(vec![(items, result)]);
    }
    let results = device.in_turns(&mut groups, |_, (group, items)| run(on(*group), items))?;
    let groups = groups.into_iter().map(|(_, items)| items);
    Ok(groups.zip(results).collect())
}

/// `items` of `all`, in order: `all` itself where they are every one.
pub(crate) fn subset<'a, T: Clone>(all: &'a [T], items: &[usize]) -> Cow<'a, [T]> {
    if items.len() == all.len() {
        Cow::Borrowed(all)
    } else {
        Cow::Owned(items.iter().map(|&i| all[i].clone()).collect())
    }
}

/// A device for `robot` holding each of `helds`, built in parallel, its spheres as [`Fitted`]
/// fits them.
pub(crate) fn holders(device: &Device, robot: &Robot, helds: &[&Held]) -> Result<Vec<Device>> {
    if helds.is_empty() {
        return Ok(vec![]);
    }
    let fitted = Fitted::new(device, robot, helds)?;
    let mut helds = helds.to_vec();
    device.in_turns(&mut helds, |k, held| fitted.holder(device, robot, k, held))
}

/// A device for `device`'s robot holding each set of `sets`, each set attached in the order
/// `worlds` take ([`attach_order`]): the one the device keeps for the set ([`Holders`]), or one
/// built, in parallel, its spheres as [`Fitted`] fits them, and kept.
pub(crate) fn sets_holders(
    device: &Device,
    worlds: &Worlds,
    sets: &[&[Held]],
) -> Result<Vec<Device>> {
    if sets.is_empty() {
        return Ok(vec![]);
    }
    let robot = device.robot();
    let holders = device.holders();
    let mut orders = Vec::with_capacity(sets.len());
    let mut found = Vec::with_capacity(sets.len());
    for &set in sets {
        let order = attach_order(robot, worlds, set, "the call")?;
        let kept = holders.get(device.instance(), set, &order);
        found.push(kept.map(|kept| device.again(&kept)));
        orders.push(order);
    }
    let missing: Vec<usize> = (0..sets.len()).filter(|&s| found[s].is_none()).collect();
    if missing.is_empty() {
        return Ok(found.into_iter().flatten().collect());
    }
    holders.room(missing.len());
    let helds: Vec<&Held> = missing.iter().flat_map(|&s| sets[s].iter()).collect();
    let fitted = Fitted::new(device, robot, &helds)?;
    // Each set to build with where its objects start among those fitted.
    let mut first = 0;
    let mut starts = Vec::with_capacity(missing.len());
    for &s in &missing {
        starts.push((first, s));
        first += sets[s].len();
    }
    let build = |&(first, s): &(usize, usize)| {
        device.with_robot(&fitted.hold_all(robot, &orders[s], first, sets[s])?)
    };
    // One set is built on the calling thread, as `by_hold` runs one group: handed to the device's
    // threads, a plan holding a new object took 0.046 ms on an x86 CPU against 0.032 ms built
    // here.
    let built = match &starts[..] {
        [one] => vec![build(one)?],
        _ => device.in_turns(&mut starts, |_, start| build(start))?,
    };
    for (s, holder) in missing.into_iter().zip(built) {
        holders.keep(device.instance(), sets[s], &orders[s], holder.kept());
        found[s] = Some(holder);
    }
    let found = found
        .into_iter()
        .map(|d| d.expect("every set has its device"));
    Ok(found.collect())
}

/// How many objects' spheres [`Fits`] keeps: those of the latest held.
const KEPT: usize = 64;

/// How many sets of holds [`Holders`] keeps devices for: those of the latest held. A call keeps one
/// for each set its problems hold. Sixteen is chosen against the sets a program with two hands
/// alternates between, an object in either hand or one in each (three for each pair of objects it
/// works with), with room for a few pairs at once; a caller that holds a new object every call (one
/// measured each time) adds one a call and the oldest goes. A set kept holds its robot and what the
/// backend built for it: for the repository's two Pandas holding a bar (230 spheres), 189 KB on a
/// Ryzen AI Max+ 395's CPU threads (170 KB of it the robot), and 192 KB with 15.8 KB of GPU buffers
/// on its Radeon 8060S, where robots of one shape share the kernels the device keeps: about 3 MB
/// for sixteen.
const HOLDERS_KEPT: usize = 16;

/// Devices for robots holding sets of objects, kept by the devices that share hardware, so that a
/// call holding a set again makes no robot and no device for it: what a caller that kept a device
/// holding the set would have saved. Kept by the device whose robot took the holds, the holds in
/// the order attached; holds alike but for names and touches, which no robot takes, share one. The
/// least recently used goes first past [`HOLDERS_KEPT`].
#[derive(Default)]
pub(crate) struct Holders(Mutex<VecDeque<Holder>>);

/// A set of holds a device was made for: the instance of the device whose robot took them, the
/// holds in the order attached, and the device.
struct Holder {
    of: u64,
    holds: Vec<Held>,
    device: Kept,
}

impl Holders {
    /// The device kept for the robot of device `of` holding `set` attached in `order`, now the most
    /// recently used.
    fn get(&self, of: u64, set: &[Held], order: &[usize]) -> Option<Kept> {
        // A panic elsewhere cannot leave the list half changed: each change is one call on it.
        let mut kept = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let k = kept.iter().position(|h| h.made_for(of, set, order))?;
        let holder = kept.remove(k).expect("a position in the list");
        let device = holder.device.clone();
        kept.push_back(holder);
        Some(device)
    }

    /// Lets `n` more be kept without passing [`HOLDERS_KEPT`]: drops the least recently used
    /// first, before what is kept in their place is built, which then reuses what they held.
    /// Dropped after, a plan holding a new object took 0.039 ms on an x86 CPU against 0.035 ms
    /// for a device made for it and dropped; dropped before, 0.034 against 0.033 (bests).
    fn room(&self, n: usize) {
        let mut kept = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let over = (kept.len() + n)
            .saturating_sub(HOLDERS_KEPT)
            .min(kept.len());
        let gone: Vec<Holder> = kept.drain(..over).collect();
        drop(kept);
        drop(gone);
    }

    /// Keeps `device`, made for the robot of device `of` holding `set` attached in `order`.
    fn keep(&self, of: u64, set: &[Held], order: &[usize], device: Kept) {
        let holds = order.iter().map(|&k| set[k].clone()).collect();
        let mut kept = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        // Another call may have made one for the set meanwhile: the latest stands for both.
        if let Some(k) = kept.iter().position(|h| h.made_for(of, set, order)) {
            kept.remove(k);
        }
        if kept.len() == HOLDERS_KEPT {
            kept.pop_front();
        }
        kept.push_back(Holder { of, holds, device });
    }
}

impl Holder {
    /// Whether it was made for the robot of device `of` holding `set` attached in `order`.
    fn made_for(&self, of: u64, set: &[Held], order: &[usize]) -> bool {
        self.of == of
            && self.holds.len() == order.len()
            && (order.iter().zip(&self.holds)).all(|(&k, held)| held.makes_alike(&set[k]))
    }
}

impl Held {
    /// Whether a robot holding it is the one holding `other`: they differ in nothing but the names
    /// and touches of what they hold.
    fn makes_alike(&self, other: &Held) -> bool {
        let Held {
            hand,
            object,
            parts,
            grasp,
            also,
            touch_links,
            locked,
            spheres,
            carries,
            payload,
        } = self;
        let solid = |a: &Obstacle, b: &Obstacle| a.shape == b.shape && a.pose == b.pose;
        let solids = |a: &[Obstacle], b: &[Obstacle]| {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| solid(a, b))
        };
        *hand == other.hand
            && *grasp == other.grasp
            && solid(object, &other.object)
            && solids(parts, &other.parts)
            && solids(carries, &other.carries)
            && *also == other.also
            && *touch_links == other.touch_links
            && *locked == other.locked
            && *spheres == other.spheres
            && *payload == other.payload
    }
}

/// Spheres fitted to held objects, in their own frames, kept by the devices that share hardware:
/// fitting a cylinder or a capsule takes milliseconds, and every call holding it would fit it
/// again. The least recently used goes first past [`KEPT`]. Calls that fit one object alike at
/// once, as two groups of one call do, wait for the first: it is fitted once.
#[derive(Default)]
pub(crate) struct Fits(Mutex<VecDeque<Fit>>);

/// An object's shape, the options it was fitted by and its spheres, once fitted.
type Fit = (Shape, SphereOptions, Slot);

/// Where one object's spheres are kept, held while they are fitted.
type Slot = Arc<Mutex<Option<Arc<[[f32; 4]]>>>>;

impl Fits {
    /// The slot kept for `object` fitted by `options`, now the most recently used: a new, empty
    /// one where there is none.
    fn slot(&self, object: &Shape, options: &SphereOptions) -> Slot {
        // A panic elsewhere cannot leave the list half changed: each change is one call on it.
        let mut kept = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let fit = match kept
            .iter()
            .position(|(o, f, _)| o == object && f == options)
        {
            Some(k) => kept.remove(k).expect("a position in the list"),
            None => {
                if kept.len() == KEPT {
                    kept.pop_front();
                }
                (object.clone(), *options, Slot::default())
            }
        };
        let slot = fit.2.clone();
        kept.push_back(fit);
        slot
    }

    /// The spheres kept for `object` fitted by `options`, now the most recently used.
    #[cfg(test)]
    fn get(&self, object: &Shape, options: &SphereOptions) -> Option<Arc<[[f32; 4]]>> {
        let kept = self.0.lock().expect("no test panics holding the list");
        let known = kept.iter().any(|(o, f, _)| o == object && f == options);
        drop(kept);
        let slot = known.then(|| self.slot(object, options))?;
        slot.lock().expect("no fit panicked").clone()
    }

    /// Keeps `spheres` for `object` fitted by `options`.
    #[cfg(test)]
    fn keep(&self, object: Shape, options: SphereOptions, spheres: Arc<[[f32; 4]]>) {
        let slot = self.slot(&object, &options);
        *slot.lock().expect("no fit panicked") = Some(spheres);
    }

    /// `object`'s spheres in its own frame, fitted by `options`: as kept, or fitted and kept.
    pub(crate) fn spheres(
        &self,
        object: &Shape,
        options: &SphereOptions,
    ) -> Result<Arc<[[f32; 4]]>> {
        let slot = self.slot(object, options);
        // A fit that panicked left its slot empty, as it found it: the next call fits again.
        let mut kept = slot.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(spheres) = &*kept {
            return Ok(spheres.clone());
        }
        let own = Obstacle::new(object.clone(), Pose::IDENTITY);
        let fitted: Arc<[[f32; 4]]> =
            robot::object_spheres(std::slice::from_ref(&own), options)?.into();
        *kept = Some(fitted.clone());
        Ok(fitted)
    }
}

/// Held objects' spheres: each object, each of its parts and each shape one carries, fitted once,
/// in its own frame, to be placed by each grasp of it where attaching each would fit them again.
pub(crate) struct Fitted {
    /// Per object, its spheres.
    spheres: Vec<Arc<[[f32; 4]]>>,
    /// Per held object, which of them it has.
    object_of: Vec<usize>,
    /// Per held object of several shapes or that carries others, its index among the held and
    /// which of them each part and then each shape it carries has, in their order; none for the
    /// rest.
    riders_of: Vec<(usize, Vec<usize>)>,
}

/// Where `object`, fitted by `options`, is among `objects`: added where it is not.
fn fitted_as(
    objects: &mut Vec<(Shape, SphereOptions)>,
    object: &Shape,
    options: SphereOptions,
) -> usize {
    let fitted_so = |(o, f): &(Shape, SphereOptions)| o == object && *f == options;
    match objects.iter().position(fitted_so) {
        Some(k) => k,
        None => {
            objects.push((object.clone(), options));
            objects.len() - 1
        }
    }
}

impl Fitted {
    /// Each object among `helds`, each of its parts and each shape one carries, as the device keeps
    /// it ([`Fits`]), or fitted once, in parallel.
    pub(crate) fn new(device: &Device, robot: &Robot, helds: &[&Held]) -> Result<Self> {
        // Each object's shape in its own frame, as `Held::attachment` places it, with the options
        // it fits by: one object held with two sets of options is fitted twice.
        let mut objects: Vec<(Shape, SphereOptions)> = vec![];
        let mut object_of = Vec::with_capacity(helds.len());
        let mut riders_of = vec![];
        for (k, held) in helds.iter().enumerate() {
            let options = held.attachment(robot)?.spheres;
            object_of.push(fitted_as(&mut objects, &held.object.shape, options));
            if !(held.parts.is_empty() && held.carries.is_empty()) {
                let others = held.parts.iter().chain(&held.carries);
                let riders = others.map(|rider| fitted_as(&mut objects, &rider.shape, options));
                riders_of.push((k, riders.collect()));
            }
        }
        let fits = device.fits();
        let spheres = device.in_turns(&mut objects, |_, (object, options)| {
            fits.spheres(object, options)
        })?;
        Ok(Self {
            spheres,
            object_of,
            riders_of,
        })
    }

    /// A device for `robot` holding `held`, the `k`th of the held objects fitted.
    pub(crate) fn holder(
        &self,
        device: &Device,
        robot: &Robot,
        k: usize,
        held: &Held,
    ) -> Result<Device> {
        device.with_robot(&self.hold(robot, k, held)?)
    }

    /// `robot` holding each of `set`, the held objects fitted from the `first`th on, attached in
    /// `order` ([`attach_order`]), each free to touch those attached before it that it names or
    /// that name it in their `touch_links`: two held objects meet where either names the other.
    fn hold_all(
        &self,
        robot: &Robot,
        order: &[usize],
        first: usize,
        set: &[Held],
    ) -> Result<Robot> {
        if let [held] = set {
            return self.hold(robot, first, held);
        }
        let mut holding = Cow::Borrowed(robot);
        for (n, &k) in order.iter().enumerate() {
            let this = RobotPart::Held(set[k].hand);
            let later: Vec<RobotPart> = (order[n + 1..].iter())
                .map(|&j| RobotPart::Held(set[j].hand))
                .collect();
            let mut held = set[k].clone();
            held.touch_links.retain(|part| !later.contains(part));
            for &j in &order[..n] {
                let earlier = RobotPart::Held(set[j].hand);
                if set[j].touch_links.contains(&this) && !held.touch_links.contains(&earlier) {
                    held.touch_links.push(earlier);
                }
            }
            holding = Cow::Owned(self.hold(&holding, first + k, &held)?);
        }
        Ok(holding.into_owned())
    }

    /// `robot` holding `held`, the `k`th of the held objects fitted.
    fn hold(&self, robot: &Robot, k: usize, held: &Held) -> Result<Robot> {
        let riders = self.riders_of.iter().find(|(of, _)| *of == k);
        let riders = riders.map_or(&[][..], |(_, riders)| &riders[..]);
        let riders: Vec<&[[f32; 4]]> = riders.iter().map(|&r| &self.spheres[r][..]).collect();
        let spheres = &self.spheres[self.object_of[k]];
        held.holding(robot, spheres, &riders)
    }
}

/// Runs `run` on each group of a call's tasks that hold alike (`holding`, per task), as
/// [`by_hold`] runs them, with the tasks' indices in the call to name them by, and gives each task
/// its answer, in order. An `Error::Input` naming the task where an object it holds is held by two
/// hands, whose grasps a task keeps no hand at, or where the robot cannot hold them.
pub(crate) fn by_task_hold<R: Send>(
    device: &Device,
    worlds: &Worlds,
    holding: &[&[Held]],
    run: impl Fn(&Device, &[usize]) -> Result<Vec<R>> + Sync,
) -> Result<Vec<R>> {
    device.check_worlds(worlds)?;
    for (i, &held) in holding.iter().enumerate() {
        if held.is_empty() {
            continue;
        }
        let what = format!("task {i}'s holding");
        check_holding_on(device.robot(), held, &what)?;
        // A task attaches its own object after these: worlds that number it before one of them,
        // as they number hands in order, cannot serve the task.
        if let Err(why) = check_order(device.robot().links.len(), worlds, held, &what) {
            return Err(input!(
                "{why}; a task's own object is attached after them: let it touch what it rests \
                 on by the task's `support`"
            ));
        }
        if let Some(held) = held.iter().find(|held| !held.also.is_empty()) {
            return Err(input!(
                "{what}: hands {} and {} hold an object together, and a task keeps no hand but its \
                 own at a grasp",
                held.hand.0,
                held.also[0].hand.0
            ));
        }
    }
    let mut parts = by_hold(device, worlds, holding, run)?;
    if let [(tasks, _)] = &parts[..]
        && tasks.len() == holding.len()
    {
        return Ok(parts.remove(0).1);
    }
    let mut answers: Vec<Option<R>> = holding.iter().map(|_| None).collect();
    for (tasks, part) in parts {
        for (i, answer) in tasks.into_iter().zip(part) {
            answers[i] = Some(answer);
        }
    }
    let answers = answers.into_iter();
    Ok(answers
        .map(|a| a.expect("`by_hold` puts every task in a group"))
        .collect())
}

/// What `robot` carries holding `holding`, for timing: the payload of the one object that has a
/// mass ([`Held::carried`]), or none. An `Error::Input` where more than one has: a motion is timed
/// carrying one.
pub(crate) fn carried(robot: &Robot, holding: &[Held]) -> Result<Option<Carried>> {
    let mut carried = None;
    for held in holding {
        let Some(mass) = held.carried(robot)? else {
            continue;
        };
        ensure_input!(
            carried.is_none(),
            "two held objects have a mass, and a motion is timed carrying one: give one of them \
             its `payload`"
        );
        carried = Some(mass);
    }
    Ok(carried)
}

/// `constraints` with, where more hands than one hold an object of `holding`, the pins that keep
/// each at its grasp ([`Held::also`]), but for those `constraints` state already.
pub(crate) fn pinned<'a>(
    holding: &[Held],
    constraints: &'a [HandConstraint],
) -> Cow<'a, [HandConstraint]> {
    let pins = holding.iter().flat_map(Held::pins);
    let mut pins = pins.filter(|pin| !constraints.contains(pin)).peekable();
    if pins.peek().is_none() {
        return Cow::Borrowed(constraints);
    }
    Cow::Owned(constraints.iter().copied().chain(pins).collect())
}

/// Another hand's hold of an object a hand holds ([`Held::also`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grip {
    /// The hand.
    pub hand: Hand,
    /// Its IK frame in the object's frame: the grasp it holds the object by.
    pub grasp: Pose,
}

#[cfg(test)]
mod tests {

    use glam::{Quat, Vec3};

    use super::*;
    use crate::fixtures;
    use crate::robot::RobotOptions;
    use crate::types::ObstacleId;

    fn panda() -> Robot {
        let options = RobotOptions {
            ee_links: vec!["ee_link".into()],
            ..fixtures::panda_options()
        };
        Robot::load(fixtures::PANDA, &options).unwrap()
    }

    /// What a hand comes to hold is the link after the robot's own: with 64 of its own, the
    /// first of a touch set's second word, which a world that names it makes room for.
    #[test]
    fn a_held_objects_touch_fits_past_a_robot_of_64_links() {
        let mut robot = panda();
        let base = robot.links[0].name.clone();
        for k in robot.links.len()..64 {
            let ball = AttachedObject {
                name: format!("ball {k}"),
                link: base.clone(),
                shapes: vec![Obstacle::sphere(Vec3::new(0.0, 0.0, -1.0), 0.01)],
                touch_links: vec![],
                spheres: SphereOptions::default(),
                inertial: None,
            };
            robot = robot.attach(&ball).expect("a ball attaches");
        }
        assert_eq!(robot.links.len(), 64);
        let slab = Obstacle::cuboid(Vec3::new(0.5, 0.0, 0.2), Vec3::splat(0.1));
        let mut world = crate::World::new(vec![slab.clone(), slab]);
        world[ObstacleId(0)].touch.push(crate::Touch::held(Hand(0)));
        let held = crate::world::held_touches(std::slice::from_ref(&world), &robot);
        let sets = world.touch_sets(&robot, &held).expect("the touch resolves");
        assert!(
            sets.contains(0, 64),
            "what the hand holds may touch the first slab"
        );
        let others = (0..64).any(|link| sets.contains(0, link) || sets.contains(1, link));
        assert!(
            !others && !sets.contains(1, 64),
            "and nothing else may touch either"
        );
    }

    fn can() -> Held {
        Held {
            parts: vec![],
            carries: vec![],
            touch_links: vec![],
            also: vec![],
            locked: Default::default(),
            spheres: Default::default(),
            hand: Hand(0),
            object: Obstacle::cylinder(Vec3::ZERO, 0.03, 0.06),
            grasp: Pose::IDENTITY,
            payload: None,
        }
    }

    #[cfg(feature = "plan")]
    #[test]
    fn an_idle_place_checks_the_other_holding_hand() {
        let robot = panda();
        let device = Device::cpu(&robot).unwrap();
        let worlds = device.upload(&[crate::World::default()]).unwrap();
        let mut held = can();
        held.also.push(Grip {
            hand: Hand(4),
            grasp: Pose::IDENTITY,
        });
        let task = crate::Place {
            idle: Some(robot.default_q().to_vec()),
            ..crate::Place::new(robot.default_q(), held, [Pose::IDENTITY])
        };
        let error = crate::place(&device, &worlds, &[task], &Default::default()).unwrap_err();
        assert!(
            matches!(error, crate::Error::Input(ref s) if s.contains("also[0]") && s.contains("hand 4 of 1")),
            "{error}"
        );
    }

    #[cfg(feature = "plan")]
    #[test]
    fn invalid_tasks_leave_the_holder_cache_empty() {
        let robot = crate::common::two_pandas().unwrap();
        let device = Device::cpu(&robot).unwrap();
        let held = can();
        let world = crate::World::new(vec![held.object.clone()]);
        let worlds = device.upload(&[world]).unwrap();
        let good = crate::Pick {
            hand: Hand(1),
            holding: vec![held],
            ..crate::Pick::new(robot.default_q(), ObstacleId(0), [Pose::IDENTITY])
        };
        let mut bad_pose = good.clone();
        bad_pose.grasps[0].pose.position.x = f32::NAN;
        for bad in [
            crate::Pick {
                world: crate::WorldId(7),
                ..good.clone()
            },
            crate::Pick {
                hand: Hand(7),
                ..good.clone()
            },
            bad_pose,
        ] {
            let error = crate::pick(&device, &worlds, &[good.clone(), bad], &Default::default())
                .unwrap_err();
            assert!(
                matches!(error, crate::Error::Input(ref s) if s.contains("task 1")),
                "{error}"
            );
            assert!(
                device
                    .holders()
                    .get(device.instance(), &good.holding, &[0])
                    .is_none(),
                "an invalid batch built the holder for its first task"
            );
        }
    }

    /// Devices on one GPU or thread pool fit a held object once and keep it, the least recently
    /// used going first.
    #[test]
    fn devices_on_one_hardware_fit_a_held_object_once() {
        let robot = panda();
        let device = Device::cpu(&robot).unwrap();
        let can = can();
        let first = Fitted::new(&device, &robot, &[&can]).unwrap();
        let holder = holders(&device, &robot, &[&can]).unwrap().remove(0);
        let again = Fitted::new(&holder, &robot, &[&can]).unwrap();
        assert!(Arc::ptr_eq(&first.spheres[0], &again.spheres[0]));
        // Used again just before it would go, it stays; left unused, it goes.
        let options = can.attachment(&robot).unwrap().spheres;
        let ball = |k: usize| Shape::Sphere {
            radius: 0.01 + 1e-3 * k as f32,
        };
        let fits = device.fits();
        for k in 0..KEPT - 1 {
            fits.keep(ball(k), options, Arc::from(vec![]));
        }
        assert!(fits.get(&can.object.shape, &options).is_some());
        fits.keep(ball(KEPT), options, Arc::from(vec![]));
        assert!(fits.get(&can.object.shape, &options).is_some());
        assert!(fits.get(&ball(0), &options).is_none());
        for k in 0..KEPT {
            fits.keep(ball(KEPT + 1 + k), options, Arc::from(vec![]));
        }
        assert!(fits.get(&can.object.shape, &options).is_none());
    }

    /// Pick and place hold each object as attaching [`Held::attachment`] holds it, collision model
    /// and all: a cylinder and a capsule, each at two grasps whose rotations are not their own
    /// inverses, fitted once each.
    #[test]
    fn holders_hold_an_object_as_attaching_it_does() {
        let robot = panda();
        let device = Device::cpu(&robot).unwrap();
        let objects = [
            Obstacle::cylinder(Vec3::ZERO, 0.03, 0.06),
            Obstacle::capsule(Vec3::ZERO, 0.025, 0.04),
        ];
        let grasps = [
            Pose::new(
                Vec3::new(0.01, -0.02, 0.03),
                Quat::from_rotation_x(1.1) * Quat::from_rotation_y(0.4),
            ),
            Pose::new(
                Vec3::new(0.0, 0.01, -0.02),
                Quat::from_rotation_z(2.0) * Quat::from_rotation_x(0.7),
            ),
        ];
        let helds: Vec<Held> = objects
            .iter()
            .flat_map(|object| {
                grasps.map(|grasp| Held {
                    parts: vec![],
                    carries: vec![],
                    touch_links: vec![],
                    also: vec![],
                    locked: Default::default(),
                    spheres: Default::default(),
                    hand: Hand(0),
                    object: object.clone(),
                    grasp,
                    payload: None,
                })
            })
            .collect();
        let held_refs: Vec<&Held> = helds.iter().collect();
        let holding = holders(&device, &robot, &held_refs).unwrap();
        for (held, holder) in helds.iter().zip(&holding) {
            let attached = robot.attach(&held.attachment(&robot).unwrap()).unwrap();
            assert!(
                holder.robot().collision_model() == attached.collision_model(),
                "{held:?}"
            );
        }
    }

    /// A grasp whose rotation is a thousandth off unit holds the object where the unit one
    /// does, attached to the robot and placed for a problem that holds it.
    #[test]
    fn a_grasp_not_quite_unit_holds_the_object_where_the_unit_one_does() {
        let robot = panda();
        let turn = Quat::from_rotation_y(1.6) * Quat::from_rotation_x(0.4);
        let own = [[0.0, 0.0, 0.03, 0.03], [0.0, 0.0, -0.03, 0.03]];
        let spheres = |rotation: Quat| {
            let held = Held {
                parts: vec![],
                carries: vec![],
                touch_links: vec![],
                also: vec![],
                locked: Default::default(),
                spheres: Default::default(),
                hand: Hand(0),
                object: Obstacle::cuboid(Vec3::ZERO, Vec3::new(0.02, 0.02, 0.05)),
                grasp: Pose::new(Vec3::new(0.0, 0.0, 0.28), rotation),
                payload: None,
            };
            let attached = robot.attach(&held.attachment(&robot).unwrap()).unwrap();
            let holding = held.holding(&robot, &own, &[]).unwrap();
            [attached, holding].map(|r| r.collision_model().spheres[&held_link(Hand(0))].clone())
        };
        let unit = spheres(turn);
        for norm in [0.9991f32, 1.0009] {
            for (unit, scaled) in unit.iter().zip(spheres(turn * norm)) {
                assert!(unit[0][..3].iter().any(|x| x.abs() > 0.2), "{unit:?}");
                assert_eq!(unit.len(), scaled.len());
                for (u, s) in unit.iter().zip(&scaled) {
                    let apart = u.iter().zip(s).map(|(a, b)| (a - b).abs());
                    assert!(
                        apart.fold(0.0, f32::max) < 2e-5,
                        "norm {norm}: {u:?} became {s:?}"
                    );
                }
            }
        }
    }

    /// Calls that fit one object alike at once, as two groups of one call do, fit it once: each
    /// gets the same spheres, which the first fitted and the others waited for.
    #[test]
    fn an_object_fitted_at_once_alike_is_fitted_once() {
        let fits = Fits::default();
        let bowl = Shape::Cylinder {
            radius: 0.056,
            half_height: 0.025,
        };
        let options = SphereOptions::default();
        let fitted: Vec<Arc<[[f32; 4]]>> = std::thread::scope(|scope| {
            let fitting: Vec<_> = (0..4)
                .map(|_| scope.spawn(|| fits.spheres(&bowl, &options).unwrap()))
                .collect();
            let joined = fitting.into_iter().map(|h| h.join().expect("a fit"));
            joined.collect()
        });
        assert!(fitted.windows(2).all(|w| Arc::ptr_eq(&w[0], &w[1])));
    }
}
