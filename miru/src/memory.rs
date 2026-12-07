//! One look through batchplan and miru together ([`observe`]), and what carries from one look to
//! the next ([`Memory`]).
//!
//! Each thing has one memory: a shape, or batchplan's map of what the cameras read
//! ([`OccupancyMap`]), never both. [`observe`] is a look: each camera's depth filtered, the robot
//! and what its hands hold masked, [`look`](crate::look()) after the memory's scene, and what no
//! shape holds fused into the map.

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError, Weak};

use batchplan::{
    Bounds, DepthFilter, DepthImage, Device, Hand, Held, IkOptions, Intrinsics, Obstacle,
    Occlusion, OccupancyMap, Pose, Robot, RobotMask, SdfOptions, Surface, SurfaceGraspOptions,
    Weighing, World,
};
use glam::Vec3;

use crate::error::{Result, ensure_input, input};
use crate::look::{self, Look, LookOptions, Noise, View};
use crate::scene::{Label, Object, Scene, Shape, Support};
use crate::segment::Windows;
use crate::threads;
use crate::view::SIGMAS;

/// One depth camera's frame, and what is known of the camera: facts, so there is no default.
#[derive(Clone, Copy, Debug)]
pub struct Camera<'a> {
    /// The depth as the camera read it, not filtered ([`observe`] filters it), its pinhole and
    /// where the camera stood when it took the frame, in the robot's frame.
    pub image: DepthImage<'a>,
    /// Its colour, as [`View::color`].
    pub color: &'a [u8],
    /// How exact its depth is, from its datasheet, as [`View::noise`]: what the filter, the look
    /// and the margin of the shapes hold its readings to. All zeros is refused: a camera stated
    /// without noise has its flat surfaces filtered away and gives the shapes no margin.
    pub noise: Noise,
    /// How many pixels beside a jump in depth the camera reads toward the other surface, which
    /// its depth method sets ([`RobotMask::with_band`]): none for exact depth, one for a sensor
    /// that samples each pixel's disparity a fraction of a pixel off, half its window for a
    /// stereo block matcher.
    pub band: usize,
    /// What its pose and the known shapes are off by (meters), which no noise covers: 0 where
    /// both are exact.
    pub off_by: f32,
    /// Per pixel, the number of the thing a mask model says it shows, as [`View::masks`].
    pub masks: &'a [u32],
}

/// Where the robot stood when the frames were taken.
#[derive(Clone, Copy, Debug)]
pub struct Stance<'a> {
    /// Its joints, in the order of the device's robot's `joint_names()`.
    pub q: &'a [f32],
    /// Its locked joints as they were read, as `Robot::relock` takes them: the fingers where they
    /// stood. Empty: as the robot was loaded.
    pub locked: &'a HashMap<String, f32>,
    /// How far past the robot's collision spheres a reading of it may lie and still be the
    /// robot's (meters): what the spheres are off the links' surfaces by, a fact of the robot's
    /// model.
    pub padding: f32,
}

/// How a [`Memory`] keeps what the cameras read.
#[derive(Clone, Copy, Debug)]
pub struct MemoryOptions {
    /// How much each look counts in the map: batchplan's default, `Weighing::Evidence`, or
    /// `Weighing::Latest` for a caller that looks now and then and acts on each look (batchplan's
    /// `docs/perception.md`, "Fused maps").
    pub weighing: Weighing,
    /// The lower corner of a box that bounds the map, in the robot's frame (meters). The map holds
    /// what lies within the robot's reach and within these corners, so a corner bounds the sides
    /// it names and the reach the rest, and a cell's workspace as both corners lets a robot whose
    /// base travels keep a map at all. A reading outside the box is no reading: put a corner past
    /// a surface that matters by more than its readings lie off it (three of the camera's
    /// deviations), as under the floor a robot stands on, which halves its map. Readings outside
    /// are in no look and no map, so what only they show is in no world; the known shapes are
    /// obstacles wherever they lie. Unbounded by default.
    pub lower_corner: Vec3,
    /// Its upper corner.
    pub upper_corner: Vec3,
}

impl Default for MemoryOptions {
    fn default() -> Self {
        Self {
            weighing: Weighing::default(),
            lower_corner: Vec3::NEG_INFINITY,
            upper_corner: Vec3::INFINITY,
        }
    }
}

/// What the robot did, said once, to the memory that holds the thing ([`Memory::after`]).
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
#[expect(
    clippy::large_enum_variant,
    reason = "a pick's hold is kept unboxed for the callers that name it: acts are made a few at a \
              time, so their size costs nothing"
)]
#[expect(
    missing_docs,
    reason = "each act's doc says what its fields are: an object's id, a hand's hold, a pose and a \
              distance in the robot's frame (meters)"
)]
pub enum Act {
    /// A hand took object `id` and holds it as `held`. It leaves the objects, and so does what
    /// stands on it, in turn; the hand holds it, and each look's mask leaves it out. Where it was
    /// not solid the map held it: the room it took up is free there, as far as a voxel reaches,
    /// and so is that of each thing that was not solid and left with it.
    ///
    /// What stood on it leaves with it and is forgotten, but where it rode on it in a hand
    /// ([`Under::Held`]) and the object was let go in the same [`Memory::after`], as a hold said
    /// otherwise is: then each thing that rode on it at that let-go and stands on it still rides
    /// on it again, under its id, in that order, and `held.carries` must be the let-go's hold's,
    /// bit for bit, less those taken off since, as the hold a library call gave is. Any other
    /// `held.carries`, as one that names riders of an object no let-go in these acts set down, is
    /// refused. A rider ([`Memory::riders`]) can be picked: it leaves what carries it, whose hold
    /// no longer names it.
    ///
    /// An id no object has and that is not under [`Memory::next_id`], as a hold a restart brings
    /// back, is held all the same, and `next_id` rises past it; a let-go of it makes its object of
    /// `Held::object`, a box or a cylinder. What such a hold carries rides on it, each under the
    /// next id in turn, an object of its shape, a box or a cylinder, at a finite pose with a unit
    /// rotation, or the pick is refused. An id under `next_id` that no object has is refused,
    /// and so is `u32::MAX`, which no id may rise past.
    ///
    /// A hold by more hands than one (`Held::also`) is every one of those hands': none may hold a
    /// thing already, [`Memory::held`] gives it for each, and a let-go or a loss of the object
    /// empties them all. To say a held thing is held otherwise (another hand closed on it, one
    /// let go, it changed hands), let it go where it is and pick it as it is held then, in one
    /// [`Memory::after`]. A hold the memory never saw as an object, of a shape other than a box
    /// or a cylinder, has no let-go, and so cannot be told held otherwise: it can only be lost.
    ///
    /// A thing of several shapes that a look gave as an object each, as a pot and its two
    /// handles, is picked as one. `id` is the object the hold's frame is in (a pick's
    /// `Pick::object`, whose shape `held.object` is), and `parts` are the ids of the objects its
    /// other shapes are (a pick's `Pick::parts`, by [`Planned::of`]), each named once. `parts`
    /// and `Held::parts` name the same parts, so they are as long as each other, which is
    /// checked; their order is not read, for a let-go sets each part down by the memory's own
    /// shape of it, and the hold's shapes are read only as batchplan's mask and attachment read
    /// them, as one thing. An object the world gives as several obstacles, as a solid box open at
    /// the top, is a part by one shape of the hold, as its room is, or cannot be one.
    ///
    /// The parts are taken as named, whatever each stands on: a look reads a handle as standing
    /// on the pot's body or on the table by what its camera shows under it, and `id` may itself
    /// stand on a part. They leave the objects with `id`, and so does what stands on any of
    /// them, in turn, which is forgotten. The hold keeps each part as the object it was, where it
    /// stood in the object's frame as the memory's shapes had them, and a let-go sets them down
    /// with it under their ids ([`Act::LetGo`]). Each look's mask leaves them out with it. No
    /// hand holds a part by itself: [`Memory::held`] gives the hold under `id`, and a pick, a
    /// let-go or a loss of a part's id is refused, naming `id`. Refused as well: `parts` and
    /// `Held::parts` of different lengths, naming both; a part that is `id`, that is named twice
    /// or that is not among the objects; an `id` that is not among the objects, as what rides or
    /// a hold a restart brings back; and a hold that carries (`Held::carries`), for nothing
    /// rides on a hold of several shapes ([`Under::Held`]). Empty: a thing of one shape.
    Picked {
        id: u32,
        parts: Vec<u32>,
        held: Held,
    },
    /// The hand that holds object `id` set it down, its frame (its shape's middle, turned as the
    /// shape was) at `at`: where a place plan's held object lies when it is let go. It is among
    /// the objects again with its id, its shape placed there, unseen, and the next look answers
    /// one of three for it:
    /// - seen there: it is among the memory's objects, and some label of the look's scene names
    ///   it;
    /// - its place not seen: it is among the memory's objects, and no label names it;
    /// - its place seen and empty: it is not among the memory's objects.
    ///
    /// It stands `on` what the caller set it down on, as its place plan's support: a known shape
    /// or another object ([`Under`]), so that a push or a pick of that carries it along, until the
    /// next look measures it afresh; on nothing where `on` is none. A known shape past those the
    /// memory knows, an id no object has and its own id are refused.
    ///
    /// Set on what another hand holds ([`Under::Held`]), it rides on that instead: `at` is not
    /// read, and the hold carries it as that variant says. Each look masks it with what carries it
    /// and answers the same three for it ([`Kept::riding`]): seen there, its place not seen, its
    /// place seen and empty. A look only reports, and it rides on through every answer; a rider
    /// read gone is lost when the caller says so ([`Act::Lost`] of its id), and a look that sees
    /// the thing elsewhere finds it under a new id.
    ///
    /// Its parts ([`Act::Picked`]) are set down with it: each among the objects again under its
    /// id, its shape where `at` and its place in the object's frame put it, standing on the
    /// object and unseen, so that a push or a pick of the object's id carries them along until a
    /// look answers for each. For a hold a pick of batchplan's gave, set down by a place of its,
    /// they are where the plan's `TaskPlan::carried` has the parts.
    ///
    /// What rode on it ([`Memory::riders`]) is set down with it: each among the objects again
    /// under its id, its shape where `at` and its place in the object's frame
    /// (`Held::carries`) put it, the place a place plan's `TaskPlan::carried` gives, standing on
    /// it and unseen.
    ///
    /// Where it is not solid the map holds it, and the room it takes up where it lies is never
    /// seen, as a push leaves it, until a look reads it there; so for each thing that rode on it.
    LetGo {
        id: u32,
        at: Pose,
        on: Option<Under>,
    },
    /// The hand that holds object `id` lost it where nothing knows: it dropped, slipped, or was
    /// let go in the air. It is in no hand and among no objects, and the next look finds it under
    /// whatever id it gives. Its parts ([`Act::Picked`]) and what rode on it are lost with it. A
    /// rider's id ([`Memory::riders`]) is the rider lost alone, as for one a look read gone
    /// ([`Riding::Gone`]): in that same [`Memory::after`], with no look between, what carried it
    /// no longer names it, so [`Memory::held`] gives that hand's hold without it in `carries` and
    /// [`Memory::riders`] does not list it, and a plan made from that hold does not carry it.
    Lost { id: u32 },
    /// Object `id` and what stands on it, in turn, were pushed by `by`: their shapes move with
    /// them, unseen, and the next look keeps their ids where it finds them there. Where one was
    /// not solid the map held it: the room it took up is never seen, where it stood and where it
    /// stands.
    Pushed { id: u32, by: Vec3 },
}

/// What carries from one look to the next: the objects and the ids given, what each hand holds,
/// and the map of what the cameras read that no shape holds. A value: a look gives a new one
/// ([`observe`]), as do acts ([`Memory::after`]).
#[derive(Clone, Debug)]
pub struct Memory {
    /// The shapes the world is known to hold, as [`Look::known`].
    pub(crate) known: Arc<[Obstacle]>,
    /// Additional collision cells attributable only to known, stationary fixtures.
    fixture_parts: Vec<(usize, Obstacle)>,
    /// The objects and the next id, without labels: what the next look takes as `previous`.
    scene: Scene,
    /// Per hand of the robot, the hold whose thing is fixed to it (`Held::hand`). A hand in
    /// another hold's `Held::also` has none of its own and holds through that one
    /// ([`Memory::holder`]).
    hands: Vec<Option<Holding>>,
    /// The map, shared by the memories made from it until a look fuses another.
    pub(crate) map: Arc<Map>,
    /// What the acts since the map was fused tell it, in order.
    marks: Vec<Mark>,
    /// The corners of the box the map holds, which are the look's too: the robot's reach from its
    /// frame within the corners the options gave.
    pub(crate) corners: [Vec3; 2],
    /// Whether an act followed the look that supplied the depth.
    acted: bool,
    /// How far past an object's room its part of the map reaches (meters), as far as a grid must
    /// be exact: the collision margin and the robot's largest sphere.
    pub(crate) padding: f32,
}

/// A hold, by one hand or by several (`Held::also`), and the object it was when it was taken:
/// none for a hold the memory never saw as an object. With the objects its other shapes were
/// ([`Act::Picked`]'s `parts`), in the order given, each with its shape's frame in the object's
/// as they stood, and with what rides on it, each the object it was let go as, in the order of
/// `held.carries`.
#[derive(Clone, Debug)]
struct Holding {
    id: u32,
    held: Held,
    object: Option<Object>,
    parts: Vec<(Object, Pose)>,
    riders: Vec<Object>,
}

/// What an act tells the map, kept until a look fuses it: the voxels within a voxel's reach of
/// `shape` are free (`OccupancyMap::free`), or never seen (`OccupancyMap::clear`).
#[derive(Clone, Debug, PartialEq)]
struct Mark {
    shape: Obstacle,
    free: bool,
}

impl Mark {
    /// Tells `map`, of `voxel`.
    fn on(&self, map: &mut OccupancyMap, voxel: f32) -> Result<()> {
        let reach = voxel_reach(voxel);
        match self.free {
            true => map.free(&self.shape, reach),
            false => map.clear(&self.shape, reach),
        }
    }
}

/// The map of what the cameras read, its voxel, and the parts of it made for the rooms objects
/// take up, kept for every memory that shares the map.
#[derive(Debug)]
pub(crate) struct Map {
    pub(crate) fused: OccupancyMap,
    pub(crate) voxel: f32,
    /// The middles of its occupied voxels, found once, when first asked for.
    occupied: OnceLock<Vec<Vec3>>,
    regions: Mutex<Vec<Region>>,
    /// The grids of what it holds that nothing explains, made so far.
    unexplained: Mutex<Vec<Unexplained>>,
}

impl Map {
    fn new(fused: OccupancyMap, voxel: f32) -> Map {
        Map {
            fused,
            voxel,
            occupied: OnceLock::new(),
            regions: Mutex::default(),
            unexplained: Mutex::default(),
        }
    }

    /// The middles of its occupied voxels (`OccupancyMap::occupied`): the map is read for them
    /// once, however many worlds are made of it.
    fn occupied(&self) -> &[Vec3] {
        self.occupied.get_or_init(|| self.fused.occupied())
    }

    /// The parts made so far. A part is whole once pushed, so one a panicking thread left is
    /// whole too.
    fn regions(&self) -> MutexGuard<'_, Vec<Region>> {
        self.regions.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The grids of what nothing explains made so far, whole as the parts are.
    fn unexplained(&self) -> MutexGuard<'_, Vec<Unexplained>> {
        self.unexplained
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }
}

/// The map's part in the room an object takes up, after the marks a memory had, gridded.
#[derive(Debug)]
struct Region {
    cover: Obstacle,
    marks: Vec<Mark>,
    grid: Option<Obstacle>,
}

/// What the map holds outside the rooms objects take up, after the marks a memory had, gridded.
#[derive(Debug)]
struct Unexplained {
    covers: Vec<Obstacle>,
    marks: Vec<Mark>,
    grid: Option<Obstacle>,
}

impl Memory {
    /// Nothing seen yet, in a cell whose fixtures are `known` (as [`Look::known`]), with a map of
    /// everything as far as the device's robot reaches from its frame (`Robot::reach`), within the
    /// options' corners, in voxels of batchplan's default size (`SdfOptions::default().voxel`).
    /// Corners that are no numbers or leave no room within the reach, and a box a map of that
    /// voxel size cannot hold, as the whole reach of a robot whose base travels, are an
    /// `Error::Input`: the options' corners bound such a robot's map.
    pub fn try_new(device: &Device, known: Vec<Obstacle>, o: &MemoryOptions) -> Result<Memory> {
        let robot = device.robot();
        let reach = robot.reach();
        let voxel = SdfOptions::default().voxel;
        ensure_input!(
            !o.lower_corner.is_nan() && !o.upper_corner.is_nan(),
            "the map's corners must be numbers, got {} and {}",
            o.lower_corner,
            o.upper_corner
        );
        let lower = o.lower_corner.max(Vec3::splat(-reach));
        let upper = o.upper_corner.min(Vec3::splat(reach));
        ensure_input!(
            lower.cmplt(upper).all(),
            "the map's corners {} and {} leave no room within the robot's reach of {reach} m",
            o.lower_corner,
            o.upper_corner
        );
        let fused = OccupancyMap::try_new(lower, upper, voxel).map_err(|refused| {
            input!(
                "{refused}: the memory's map holds the robot's reach of {reach} m within \
                 MemoryOptions' corners, so give corners that bound it"
            )
        })?;
        let fused = fused.with_weighing(o.weighing);
        // A grid is exact where its box reaches past every surface by the collision margin and
        // the robot's largest sphere (batchplan's `docs/perception.md`, "Padding").
        let spheres = robot.spheres(robot.default_q());
        let largest = spheres.iter().map(|sphere| sphere[3]).fold(0.0, f32::max);
        Ok(Memory {
            known: known.into(),
            fixture_parts: vec![],
            scene: Scene::default(),
            hands: vec![None; robot.hands()],
            map: Arc::new(Map::new(fused, voxel)),
            marks: vec![],
            corners: [lower, upper],
            acted: false,
            padding: IkOptions::default().collision.margin + largest,
        })
    }

    /// The objects as the last look left them, in its order: an object's `on` indexes these.
    #[must_use]
    pub fn objects(&self) -> &[Object] {
        &self.scene.objects
    }

    /// The least id no object has had: the one the next new object takes.
    #[must_use]
    pub fn next_id(&self) -> u32 {
        self.scene.next_id
    }

    /// What hand `hand` holds, alone or with other hands (`Held::also`), with the id it had as an
    /// object, for a thing of several shapes the object its frame is in ([`Act::Picked`]); none
    /// where it holds nothing.
    #[must_use]
    pub fn held(&self, hand: Hand) -> Option<(u32, &Held)> {
        let holding = self.holder(hand)?;
        Some((holding.id, &holding.held))
    }

    /// The ids of what rides on what hand `hand` holds, in the order of its `Held::carries`: each
    /// set on it by a let-go onto that hold ([`Under::Held`]). A rider is in no hand and among no
    /// objects while it rides, and comes back among the objects under its id when what carries it
    /// is set down ([`Act::LetGo`]), and leaves when it is picked or lost ([`Act::Picked`],
    /// [`Act::Lost`]); a look reads whether it is still there ([`Kept::riding`]) and changes none
    /// of this. For a caller to tell that an id rides, as to refuse a pick of it it does not plan.
    /// Empty where the hand holds nothing or nothing rides on it.
    #[must_use]
    pub fn riders(&self, hand: Hand) -> Vec<u32> {
        let holding = self.holder(hand);
        let riders = holding.into_iter().flat_map(|holding| &holding.riders);
        riders.map(|rider| rider.id).collect()
    }

    /// The hold hand `hand` has a part in: kept under the hand its thing is fixed to.
    fn holder(&self, hand: Hand) -> Option<&Holding> {
        let at = self.holder_at(hand)?;
        self.hands[at].as_ref()
    }

    /// Where among `hands` the hold hand `hand` has a part in is kept.
    fn holder_at(&self, hand: Hand) -> Option<usize> {
        let holds = |holding: &Option<Holding>| {
            holding.as_ref().is_some_and(|holding| {
                let also = &holding.held.also;
                holding.held.hand == hand || also.iter().any(|grip| grip.hand == hand)
            })
        };
        self.hands.iter().position(holds)
    }

    /// The memory after `acts`, in order ([`Act`]): the objects and the hands at once, the map's
    /// share when the map is next read, by [`Memory::world`] or the next look. The map is not
    /// copied: memories after different acts share it, and the parts made of it for the rooms
    /// objects take up. An id no object has (but a pick's of a hold the memory never saw, as
    /// [`Act::Picked`] says), a let-go or a loss of what no hand holds, a pick into a hand that
    /// holds something already or that the robot has not, a pose or a distance that is no number,
    /// a pick whose hold carries what the memory does not know rides on the object, or whose parts
    /// are not the objects its hold's other shapes are ([`Act::Picked`]), a pick, a let-go or a
    /// loss of a part of what a hand holds, and a let-go onto a hold that does not follow from the
    /// memory's, or with a hold of several shapes on either side ([`Under::Held`]), are an
    /// `Error::Input` naming the act.
    pub fn after(&self, acts: &[Act]) -> Result<Memory> {
        let mut memory = self.clone();
        memory.acted |= !acts.is_empty();
        let mut set_down = SetDown::new();
        for (k, act) in acts.iter().enumerate() {
            memory.act(k, act, &mut set_down)?;
        }
        Ok(memory)
    }

    /// The memory after act `k`, `act`. `set_down` holds what carried others among the objects
    /// let go so far in these acts: a pick of one in them carries those again.
    fn act(&mut self, k: usize, act: &Act, set_down: &mut SetDown) -> Result<()> {
        match act {
            Act::Picked { id, parts, held } => {
                ensure_input!(
                    held.parts.len() == parts.len(),
                    "act {k} picks object {id} by a hold with {} other shapes (`Held::parts`) and \
                     names {} objects as its parts: the two name the same parts, so they are \
                     as long as each other",
                    held.parts.len(),
                    parts.len()
                );
                ensure_input!(
                    parts.is_empty() || held.carries.is_empty(),
                    "act {k} picks object {id} with the parts {parts:?} by a hold that carries {} \
                     things (`Held::carries`): nothing rides on a hold of several shapes",
                    held.carries.len()
                );
                for (p, part) in parts.iter().enumerate() {
                    ensure_input!(
                        part != id && !parts[..p].contains(part),
                        "act {k} picks object {id} with the parts {parts:?}: each part is \
                         another object than object {id}, named once"
                    );
                }
                let named = std::iter::once(id).chain(parts);
                for named in named {
                    if let Some(whole) = self.whole_of(*named) {
                        return Err(input!(
                            "act {k} picks object {named}, a part of object {whole}, which a hand \
                             holds as one thing: name object {whole}"
                        ));
                    }
                }
                let hand = held.hand.0;
                let also = held.also.iter().map(|grip| grip.hand.0);
                let hands: Vec<usize> = std::iter::once(hand).chain(also).collect();
                for (h, &hand) in hands.iter().enumerate() {
                    ensure_input!(
                        hand < self.hands.len(),
                        "act {k} picks object {id} into hand {hand}, of the robot's {}",
                        self.hands.len()
                    );
                    ensure_input!(
                        !hands[..h].contains(&hand),
                        "act {k} picks object {id} into hand {hand} twice: a hold names each hand \
                         that holds once"
                    );
                    if let Some(holding) = self.holder(Hand(hand)) {
                        return Err(input!(
                            "act {k} picks object {id} into hand {hand}, which holds object {} \
                             already",
                            holding.id
                        ));
                    }
                }
                let index = self
                    .scene
                    .objects
                    .iter()
                    .position(|object| object.id == *id);
                // What rode on it when it was let go in these acts, as a hold said otherwise.
                let had = set_down.iter().position(|(was, _)| was == id);
                let had = had.map(|at| set_down.swap_remove(at).1).unwrap_or_default();
                // What rides on it from now on, and where the hold must say each rides.
                let (mut riders, mut carried) = (vec![], vec![]);
                // Its parts, each where it stood in the object's frame.
                let mut kept = Vec::with_capacity(parts.len());
                let object = match index {
                    Some(index) => {
                        let object = self.scene.objects[index].clone();
                        let mut gone = self.standing(index);
                        for part in parts {
                            gone.extend(self.standing(self.index(k, *part)?));
                        }
                        let taken = self.take(&gone);
                        for taken in &taken {
                            if !taken.solid {
                                let shape = taken.shape.obstacle();
                                self.marks.push(Mark { shape, free: true });
                            }
                        }
                        let to_object = object.shape.pose().inverse();
                        for part in parts {
                            let was = taken.iter().find(|taken| taken.id == *part);
                            let was = was.expect("a part is a root of what was taken");
                            kept.push((was.clone(), to_object.mul_pose(was.shape.pose())));
                        }
                        // Those that stand on it still, as they rode: on a thing of one shape.
                        let rode = had.into_iter().filter(|_| parts.is_empty());
                        for (rider, rode) in rode {
                            if let Some(again) = taken.iter().find(|taken| taken.id == rider) {
                                riders.push(again.clone());
                                carried.push(rode);
                            }
                        }
                        Some(object)
                    }
                    None => {
                        ensure_input!(
                            parts.is_empty(),
                            "act {k} picks object {id} with the parts {parts:?}, and object {id} \
                             is not among the objects: what rides and a hold a restart brings \
                             back are picked as one shape"
                        );
                        // A rider picked off what carries it.
                        match self.unride(*id) {
                            Some(rider) => Some(rider),
                            None => {
                                self.restarted(k, *id)?;
                                riders = self.restarted_riders(k, *id, held)?;
                                carried.clone_from(&held.carries);
                                None
                            }
                        }
                    }
                };
                ensure_input!(
                    held.carries == carried,
                    "act {k} picks object {id} carrying {} things (`carries`), where the memory \
                     knows {} that ride on it: those that rode on it when these acts let it go, \
                     less those taken off since, each where it rode, in order: {carried:?}",
                    held.carries.len(),
                    riders.len()
                );
                let held = held.clone();
                self.hands[hand] = Some(Holding {
                    id: *id,
                    held,
                    object,
                    parts: kept,
                    riders,
                });
            }
            Act::LetGo { id, at, on } => {
                let support = match on {
                    None => None,
                    Some(Under::Held(held)) => return self.ride(k, *id, held),
                    &Some(Under::Known(shape)) => {
                        ensure_input!(
                            shape < self.known.len(),
                            "act {k} lets go of object {id} on known shape {shape}, of the {} \
                             the memory knows",
                            self.known.len()
                        );
                        Some(Support::Known(shape))
                    }
                    &Some(Under::Object(under)) => {
                        ensure_input!(
                            under != *id,
                            "act {k} lets go of object {id} on object {under}, itself"
                        );
                        Some(Support::Object(self.index(k, under)?))
                    }
                };
                ensure_input!(
                    at.is_unit(),
                    "act {k} lets go of object {id} at {at:?}, which is no finite pose with a \
                     unit rotation"
                );
                let mut holding = self.release(k, *id)?;
                let parts = std::mem::take(&mut holding.parts);
                let riders = std::mem::take(&mut holding.riders);
                let carries = std::mem::take(&mut holding.held.carries);
                let object = Self::object_of(k, holding)?;
                let under = self.scene.objects.len();
                self.lay(Object {
                    shape: object.shape.placed(*at),
                    on: support,
                    ..object
                });
                for (part, place) in parts {
                    self.lay(Object {
                        shape: part.shape.placed(at.mul_pose(place)),
                        on: Some(Support::Object(under)),
                        ..part
                    });
                }
                if !riders.is_empty() {
                    let rode = riders
                        .iter()
                        .map(|rider| rider.id)
                        .zip(carries.iter().cloned());
                    set_down.push((*id, rode.collect()));
                }
                for (rider, carried) in riders.into_iter().zip(carries) {
                    self.lay(Object {
                        shape: rider.shape.placed(at.mul_pose(carried.pose)),
                        on: Some(Support::Object(under)),
                        ..rider
                    });
                }
            }
            Act::Lost { id } => {
                if self.unride(*id).is_none() {
                    self.release(k, *id)?;
                }
            }
            Act::Pushed { id, by } => {
                ensure_input!(
                    by.is_finite(),
                    "act {k} pushes object {id} by {by}, which is no distance"
                );
                let index = self.index(k, *id)?;
                for moved in self.standing(index) {
                    let object = &mut self.scene.objects[moved];
                    let pose = object.shape.pose();
                    let shape = object
                        .shape
                        .placed(Pose::new(pose.position + *by, pose.rotation));
                    if !object.solid {
                        for was in [object.shape.obstacle(), shape.obstacle()] {
                            self.marks.push(Mark {
                                shape: was,
                                free: false,
                            });
                        }
                    }
                    object.shape = shape;
                }
            }
        }
        Ok(())
    }

    /// Takes `id`, which no object has, for act `k`'s pick, as a hold a restart brings back: an id
    /// at or past `next_id`, which the memory never gave, and the ids it gives next follow it.
    fn restarted(&mut self, k: usize, id: u32) -> Result<()> {
        let next = id.checked_add(1).filter(|_| id >= self.scene.next_id);
        let Some(next) = next else {
            return Err(input!(
                "act {k} picks object {id}, which the memory does not hold and which is under its \
                 next id, {}, or the last a `u32` has",
                self.scene.next_id
            ));
        };
        self.scene.next_id = next;
        Ok(())
    }

    /// What rides on what a restart brings back as `held`, the pick of object `id` for act `k`:
    /// each of its `carries` under the next id, an object of its shape, a box or a cylinder.
    fn restarted_riders(&mut self, k: usize, id: u32, held: &Held) -> Result<Vec<Object>> {
        let mut riders = vec![];
        for (r, carried) in held.carries.iter().enumerate() {
            let at = carried.pose;
            ensure_input!(
                at.is_unit(),
                "act {k} picks object {id} carrying shape {r} at {at:?}, which is no finite pose \
                 with a unit rotation"
            );
            let rider = self.scene.next_id;
            let Some(next) = rider.checked_add(1) else {
                return Err(input!(
                    "act {k} picks object {id} carrying shape {r}, for which no id is left past \
                     {rider}, the last a `u32` has"
                ));
            };
            self.scene.next_id = next;
            riders.push(Self::made_of(k, rider, carried)?);
        }
        Ok(riders)
    }

    /// Puts `object`, let go where its shape says, among the objects: the map held a thing that is
    /// not solid where it lies now as what was there.
    fn lay(&mut self, object: Object) {
        if !object.solid {
            let shape = object.shape.obstacle();
            self.marks.push(Mark { shape, free: false });
        }
        self.scene.objects.push(object);
    }

    /// Lets go of object `id`, for act `k`, on what hand `held.hand` holds, which holds it as
    /// `held` from now on ([`Under::Held`]).
    fn ride(&mut self, k: usize, id: u32, held: &Held) -> Result<()> {
        let hand = held.hand.0;
        let Some(at) = self.holder_at(held.hand) else {
            return Err(input!(
                "act {k} lets go of object {id} on what hand {hand} holds, which holds nothing"
            ));
        };
        let carrier = self.hands[at].as_ref().expect("a hand found holding");
        ensure_input!(
            carrier.id != id,
            "act {k} lets go of object {id} on what hand {hand} holds, which is object {id} itself"
        );
        ensure_input!(
            carrier.held.parts.is_empty(),
            "act {k} lets go of object {id} on what hand {hand} holds, object {}, a hold of {} \
             shapes (`Held::parts`): nothing rides on a hold of several shapes",
            carrier.id,
            carrier.held.parts.len() + 1
        );
        let kept = &carrier.held;
        let differs = [
            ("hand", held.hand == kept.hand),
            ("object", held.object == kept.object),
            ("parts", held.parts == kept.parts),
            ("grasp", held.grasp == kept.grasp),
            ("also", held.also == kept.also),
            ("touch_links", held.touch_links == kept.touch_links),
            ("locked", held.locked == kept.locked),
            ("spheres", held.spheres == kept.spheres),
            ("payload", held.payload == kept.payload),
        ];
        if let Some((field, _)) = differs.iter().find(|(_, same)| !same) {
            return Err(input!(
                "act {k} lets go of object {id} on what hand {hand} holds, by a hold whose \
                 `{field}` differs from the memory's hold of object {}: only `carries` may",
                carrier.id
            ));
        }
        let n = kept.carries.len();
        if let Some(rides) = held.carries.get(n) {
            let at = rides.pose;
            ensure_input!(
                at.is_unit(),
                "act {k} lets go of object {id} on what hand {hand} holds, by a hold that carries \
                 it at {at:?}, which is no finite pose with a unit rotation"
            );
        }
        ensure_input!(
            held.carries.len() == n + 1 && held.carries[..n] == kept.carries[..],
            "act {k} lets go of object {id} on what hand {hand} holds, by a hold carrying {} \
             things: it carries what the memory's hold of object {} carries, {n}, and then the \
             object let go",
            held.carries.len(),
            carrier.id
        );
        let holding = self.release(k, id)?;
        ensure_input!(
            holding.riders.is_empty(),
            "act {k} lets go of object {id}, which carries {} others, on what hand {hand} holds",
            holding.riders.len()
        );
        ensure_input!(
            holding.parts.is_empty(),
            "act {k} lets go of object {id}, a hold of {} shapes (`Held::parts`), on what hand \
             {hand} holds: a thing of several shapes rides on no hold",
            holding.held.parts.len() + 1
        );
        let rider = Self::object_of(k, holding)?;
        let carrier = self.hands[at].as_mut().expect("the carrier holds on");
        carrier.riders.push(rider);
        carrier.held = held.clone();
        Ok(())
    }

    /// Takes the rider `id` off what carries it, which no longer names it: the object it was let
    /// go as. None where nothing rides as `id`.
    fn unride(&mut self, id: u32) -> Option<Object> {
        for holding in self.hands.iter_mut().flatten() {
            if let Some(at) = holding.riders.iter().position(|rider| rider.id == id) {
                holding.held.carries.remove(at);
                return Some(holding.riders.remove(at));
            }
        }
        None
    }

    /// Where object `id` is among the objects, for act `k`.
    fn index(&self, k: usize, id: u32) -> Result<usize> {
        let index = self.scene.objects.iter().position(|object| object.id == id);
        index.ok_or_else(|| input!("act {k} names object {id}, which the memory does not hold"))
    }

    /// What the hand that holds `id` holds, which no hand holds after this, for act `k`.
    fn release(&mut self, k: usize, id: u32) -> Result<Holding> {
        let holds = |holding: &Option<Holding>| holding.as_ref().is_some_and(|h| h.id == id);
        let hand = self.hands.iter().position(holds);
        let holding = hand.and_then(|hand| self.hands[hand].take());
        holding.ok_or_else(|| match self.whole_of(id) {
            Some(whole) => input!(
                "act {k} lets go of object {id}, a part of object {whole}, which a hand holds as \
                 one thing: name object {whole}"
            ),
            None => input!("act {k} lets go of object {id}, which no hand holds"),
        })
    }

    /// The id of the object a hand holds that object `id` is a part of ([`Act::Picked`]), where
    /// it is one.
    fn whole_of(&self, id: u32) -> Option<u32> {
        let is_part = |holding: &&Holding| holding.parts.iter().any(|(part, _)| part.id == id);
        let whole = self.hands.iter().flatten().find(is_part);
        whole.map(|holding| holding.id)
    }

    /// The object `holding` took, for act `k`, which lets go of it; for a hold the memory never saw
    /// as an object, one made of its `Held::object`, solid, a box or a cylinder.
    fn object_of(k: usize, holding: Holding) -> Result<Object> {
        match holding.object {
            Some(object) => Ok(object),
            None => Self::made_of(k, holding.id, &holding.held.object),
        }
    }

    /// Object `id`, which the memory never saw, made of `held`, for act `k`: solid, a box or a
    /// cylinder.
    fn made_of(k: usize, id: u32, held: &Obstacle) -> Result<Object> {
        let (center, rotation) = (held.pose.position, held.pose.rotation);
        #[expect(
            clippy::wildcard_enum_match_arm,
            reason = "`Shape` is non-exhaustive: a match on it outside its crate needs a wildcard"
        )]
        let shape = match held.shape {
            batchplan::Shape::Cuboid { half_extents } => Shape::Cuboid {
                center,
                half_extents,
                rotation,
            },
            batchplan::Shape::Cylinder {
                radius,
                half_height,
            } => Shape::Cylinder {
                center,
                rotation,
                radius,
                half_height,
            },
            ref other => {
                return Err(input!(
                    "act {k}: object {id}, which the memory never saw, is held as a shape that is \
                     no box or cylinder, so no object can be made of it: {other:?}"
                ));
            }
        };
        Ok(Object {
            id,
            shape,
            solid: true,
            color: None,
            on: None,
        })
    }

    /// Object `index` and the objects that stand on it, in turn, in their order.
    pub(crate) fn standing(&self, index: usize) -> Vec<usize> {
        let mut standing = vec![index];
        // Each round takes in what stands on one taken in before, until none does.
        let mut grew = true;
        while grew {
            grew = false;
            for (k, object) in self.scene.objects.iter().enumerate() {
                let on =
                    matches!(object.on, Some(Support::Object(under)) if standing.contains(&under));
                if on && !standing.contains(&k) {
                    standing.push(k);
                    grew = true;
                }
            }
        }
        standing.sort_unstable();
        standing
    }

    /// Takes the objects `gone` out of the objects, what the rest stand on numbered as they are
    /// left; the objects taken, in their order.
    fn take(&mut self, gone: &[usize]) -> Vec<Object> {
        let mut now = vec![None; self.scene.objects.len()];
        let (mut kept, mut taken) = (vec![], vec![]);
        let objects = std::mem::take(&mut self.scene.objects)
            .into_iter()
            .enumerate();
        for (k, object) in objects {
            match gone.contains(&k) {
                true => taken.push(object),
                false => {
                    now[k] = Some(kept.len());
                    kept.push(object);
                }
            }
        }
        for object in &mut kept {
            if let Some(Support::Object(under)) = object.on {
                object.on = now[under].map(Support::Object);
            }
        }
        self.scene.objects = kept;
        taken
    }

    /// The world to plan `step` against on `device`, every obstacle named in [`Planned::of`]:
    ///
    /// 1. The known shapes, in their order, so that what was found to touch them still does.
    /// 2. Each object, in the order of [`Memory::objects`]: one that is `solid` its solids
    ///    ([`Shape::solids`](crate::Shape::solids)); one that is not the room it takes up, its
    ///    shape's box or cylinder, unless the step goes into it: it is named in `into`, or that
    ///    room holds some of the robot's spheres at a configuration of `at`, or of the hand's
    ///    placed by a pose of `reach` (`Robot::hand_spheres`), the robot holding what the
    ///    memory's hands hold: each hold's fingers relocked where it locks them and its thing
    ///    attached (`Held::attachment`), so that a thing carried into a room takes the step into
    ///    it. Then it is its part of the map as the cameras saw into it, never-seen space solid
    ///    (`OccupancyMap::part`, gridded `Occlusion::Occupied`), or the room it takes up where
    ///    nothing in that part is solid.
    /// 3. What the map holds outside every room an object takes up, as one grid with never-seen
    ///    space free, where it holds anything there.
    ///
    /// A part reaches past its object's room by the collision margin of batchplan's
    /// `IkOptions::default()` and the robot's largest sphere: as far as a grid must be exact
    /// (batchplan's `docs/perception.md`, "Padding"). An id in `into` that no object has, a
    /// configuration of `at` that is not one of the robot's, and a pose of `reach` of a hand the
    /// robot has not or that is no number are an `Error::Input`.
    pub fn world(&self, device: &Device, step: &Step<'_>) -> Result<Planned> {
        let robot = device.robot();
        for id in step.into {
            ensure_input!(
                self.scene.objects.iter().any(|object| object.id == *id),
                "the step goes into object {id}, which the memory does not hold"
            );
        }
        for (k, q) in step.at.iter().enumerate() {
            ensure_input!(
                q.len() == robot.dof() && q.iter().all(|value| value.is_finite()),
                "configuration {k} of the step needs a finite value for each of the robot's {} \
                 joints, got {q:?}",
                robot.dof()
            );
        }
        for (k, (hand, pose)) in step.reach.iter().enumerate() {
            ensure_input!(
                hand.0 < robot.hands() && pose.is_unit(),
                "pose {k} of the step needs one of the robot's {} hands and a finite pose with a \
                 unit rotation, got hand {} at {pose:?}",
                robot.hands(),
                hand.0
            );
        }
        // The robot's spheres where the step takes it, holding what the hands hold.
        let holding = match step.at.is_empty() && step.reach.is_empty() {
            true => Cow::Borrowed(robot),
            false => device.install(|| self.holding(robot))?,
        };
        let mut spheres: Vec<[f32; 4]> =
            (step.at.iter()).flat_map(|q| holding.spheres(q)).collect();
        for &(hand, pose) in step.reach {
            let placed = (holding.hand_spheres(hand).into_iter()).map(|sphere| {
                let center = pose.position + pose.rotation * sphere.center;
                [center.x, center.y, center.z, sphere.radius]
            });
            spheres.extend(placed);
        }
        let mut obstacles = self.known.to_vec();
        let mut of: Vec<Of> = (0..self.known.len()).map(Of::Known).collect();
        for (fixture, part) in &self.fixture_parts {
            of.push(Of::Known(*fixture));
            obstacles.push(part.clone());
        }
        let mut covers = vec![];
        for object in &self.scene.objects {
            if object.solid {
                let solids = object.shape.solids();
                of.extend(std::iter::repeat_n(Of::Object(object.id), solids.len()));
                obstacles.extend(solids);
                continue;
            }
            let cover = object.shape.obstacle();
            let holds =
                |&[x, y, z, radius]: &[f32; 4]| cover.distance(Vec3::new(x, y, z)).value < radius;
            let into = step.into.contains(&object.id) || spheres.iter().any(holds);
            let region = match into {
                true => self.region(device, &cover)?,
                false => None,
            };
            match region {
                Some(region) => {
                    obstacles.push(region);
                    of.push(Of::Region(object.id));
                }
                None => {
                    obstacles.push(cover.clone());
                    of.push(Of::Object(object.id));
                }
            }
            covers.push(cover);
        }
        if let Some(rest) = self.unexplained(device, &covers)? {
            obstacles.push(rest);
            of.push(Of::Unexplained);
        }
        Ok(Planned {
            world: World::new(obstacles),
            of,
        })
    }

    /// `robot` holding what the memory's hands hold: each hold's fingers relocked where it locks
    /// them and its thing attached to its hand.
    fn holding<'a>(&self, robot: &'a Robot) -> Result<Cow<'a, Robot>> {
        let mut holding = Cow::Borrowed(robot);
        let holds = self.hands.iter().flatten().map(|holding| &holding.held);
        for held in holds {
            if !held.locked.is_empty() {
                holding = Cow::Owned(holding.relock(&held.locked)?);
            }
            let attachment = held.attachment(&holding)?;
            holding = Cow::Owned(holding.attach(&attachment)?);
        }
        Ok(holding)
    }

    pub(crate) fn room_map(&self, cover: &Obstacle) -> Result<OccupancyMap> {
        let mut part = self.map.fused.part(cover, self.padding)?;
        for mark in &self.marks {
            mark.on(&mut part, self.map.voxel)?;
        }
        Ok(part)
    }

    /// The map in `cover` as the cameras saw into it, gridded with never-seen space solid: solid
    /// where a reading landed or nothing saw past, free where a camera saw in. None where nothing
    /// in it is solid.
    ///
    /// Made once for a room and the acts since the map was fused: memories that share the map and
    /// have had the same acts since, whatever their hands hold, share it.
    fn region(&self, device: &Device, cover: &Obstacle) -> Result<Option<Obstacle>> {
        let made = |region: &&Region| region.cover == *cover && region.marks == self.marks;
        if let Some(region) = self.map.regions().iter().find(made) {
            return Ok(region.grid.clone());
        }
        let part = self.room_map(cover)?;
        let counts = part.counts();
        let grid = match counts.occupied + counts.unobserved {
            0 => None,
            _ => Some(Obstacle::from_grid(part.grid(device, Occlusion::Occupied)?)),
        };
        self.map.regions().push(Region {
            cover: cover.clone(),
            marks: self.marks.clone(),
            grid: grid.clone(),
        });
        Ok(grid)
    }

    /// What the map holds outside every one of `covers`, gridded with never-seen space free, as
    /// the space around a scene is (batchplan's `docs/perception.md`, "One memory for each
    /// thing"): the part of the map over the occupied voxels that reach into no cover, each cover
    /// freed in it as far as a voxel reaches into it. None where no occupied voxel lies outside
    /// them.
    ///
    /// Made once for the rooms and the acts since the map was fused: memories that share the map
    /// and have had the same acts since, whatever their hands hold, share it, and a world made
    /// again of the same memory reads nothing of the map.
    fn unexplained(&self, device: &Device, covers: &[Obstacle]) -> Result<Option<Obstacle>> {
        let made = |made: &&Unexplained| made.covers == covers && made.marks == self.marks;
        if let Some(made) = self.map.unexplained().iter().find(made) {
            return Ok(made.grid.clone());
        }
        let grid = self.unexplained_grid(device, covers)?;
        self.map.unexplained().push(Unexplained {
            covers: covers.to_vec(),
            marks: self.marks.clone(),
            grid: grid.clone(),
        });
        Ok(grid)
    }

    /// [`Memory::unexplained`], made.
    fn unexplained_grid(&self, device: &Device, covers: &[Obstacle]) -> Result<Option<Obstacle>> {
        let reach = voxel_reach(self.map.voxel);
        // An act's mark leaves nothing occupied within a voxel's reach of its shape either.
        let marked = self.marks.iter().map(|mark| &mark.shape);
        let shapes: Vec<&Obstacle> = covers.iter().chain(marked).collect();
        let outside = |p: &Vec3| shapes.iter().all(|shape| shape.distance(*p).value > reach);
        let points: Vec<Vec3> = self
            .map
            .occupied()
            .iter()
            .copied()
            .filter(outside)
            .collect();
        let Some(&first) = points.first() else {
            return Ok(None);
        };
        let (lower, upper) = (points.iter()).fold((first, first), |(lower, upper), p| {
            (lower.min(*p), upper.max(*p))
        });
        let bounds = Obstacle::cuboid(0.5 * (lower + upper), 0.5 * (upper - lower) + reach);
        let mut part = self.map.fused.part(&bounds, self.padding)?;
        for mark in &self.marks {
            mark.on(&mut part, self.map.voxel)?;
        }
        for cover in covers {
            part.free(cover, reach)?;
        }
        Ok(Some(Obstacle::from_grid(
            part.grid(device, Occlusion::Free)?,
        )))
    }
}

/// Where a step of a plan goes among the objects: a thing that is not solid is the room it takes
/// up unless the step goes into it ([`Memory::world`]). A step that goes nowhere is the default.
#[derive(Clone, Copy, Debug, Default)]
pub struct Step<'a> {
    /// Objects the step acts inside, by id: a place into a container, the owner of a handle a
    /// pull draws.
    pub into: &'a [u32],
    /// Configurations the step starts from or passes, each in the order of the device's robot's
    /// `joint_names()`.
    pub at: &'a [&'a [f32]],
    /// Poses a hand goes to: the hand, and where its IK frame is.
    pub reach: &'a [(Hand, Pose)],
}

/// The world to plan a step against ([`Memory::world`]), and what each of its obstacles is.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Planned {
    /// The obstacles, with no touches: which links may touch which obstacle is the caller's to
    /// say, by `of`.
    pub world: World,
    /// Per obstacle of `world`, by its id (`of[id.0]`), what it stands for. An id the world has
    /// taken out keeps what it stood for.
    pub of: Vec<Of>,
}

/// What an obstacle of a [`Planned`] world stands for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Of {
    /// A known shape, by its index among the memory's. Additional obstacles may carry readings
    /// attributable only to the same fixture during a split or after the pick.
    Known(usize),
    /// An object by ID: a solid of its shape, its room, or, in a gripped world, its measured
    /// material outside the contact part.
    Object(u32),
    /// An object's room as the cameras saw into it. In a gripped world this may also be a
    /// residual of a solid shape or material whose ownership is uncertain. Only the indices
    /// in the gripped result identify what may be touched or vacated.
    Region(u32),
    /// Observed material in the chosen grasp's closing region, by object id.
    Gripped(u32),
    /// What the map holds that no shape and no object's room explains.
    Unexplained,
}

/// What a look gives: the memory after it, and what it keeps of its views.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Observed {
    /// The memory the next look and act start from.
    pub memory: Memory,
    /// The look's views and scene, for as long as the caller keeps them.
    pub kept: Kept,
}

/// What one look keeps for later: its scene, whose labels name its objects, each camera's
/// filtered depth and the robot's mask, as the look read them, and what the hands held, with the
/// readings the mask gave each hold and what the look read of what rode on each.
#[derive(Clone, Debug)]
pub struct Kept {
    /// Identifies the map fused at this look without extending its lifetime.
    pub(crate) map: Weak<Map>,
    scene: Scene,
    /// Indices of freshly fitted bodies standing on the observed floor of their support.
    pub(crate) floors: Vec<usize>,
    views: Vec<KeptView>,
    /// Per hold of the memory the look was made with, in the order of its hands.
    held: Vec<HeldAt>,
    /// Per thing that rode on a hold of that memory, in the same order, its id and what the look
    /// read of it ([`Kept::riding`]).
    riding: Vec<(u32, Riding)>,
}

/// A hold as a look saw it: the object's id, the ids of its parts ([`Act::Picked`]) and of what
/// rode on it, each hand of the hold (the one the object is fixed to first) with where its IK
/// frame was at the look's stance, and per view, by pixel, the readings of the object and what
/// rode on it ([`held_at`]).
#[derive(Clone, Debug)]
struct HeldAt {
    id: u32,
    parts: Vec<u32>,
    riders: Vec<u32>,
    hands: Vec<(Hand, Pose)>,
    readings: Vec<Vec<u32>>,
}

/// One camera's depth as a look read it.
#[derive(Clone, Debug)]
struct KeptView {
    noise: Noise,
    depth: Vec<f32>,
    width: usize,
    intrinsics: Intrinsics,
    camera: Pose,
    robot: RobotMask,
}

impl KeptView {
    fn image(&self) -> DepthImage<'_> {
        DepthImage {
            depth: &self.depth,
            width: self.width,
            intrinsics: self.intrinsics,
            camera: self.camera,
        }
    }
}

impl Kept {
    /// The look's scene: its objects as the look made them, before any act, and per camera, per
    /// pixel, what the pixel shows. A label's object is an index into these objects, not into a
    /// later memory's.
    #[must_use]
    pub fn scene(&self) -> &Scene {
        &self.scene
    }

    /// The distinct labels at a point in the look's frame, in camera order. Each camera
    /// contributes the label of the pixel the point projects to if its filtered depth agrees
    /// along the optical axis within three deviations of its noise plus its calibration allowance.
    /// A nearer occluder, a missing reading or a camera looking elsewhere supplies no label.
    /// Empty means no supporting reading. Multiple labels mean the views disagree. A valid
    /// unassigned reading contributes [`Label::Nothing`]. Object indices refer to [`Self::scene`].
    pub fn labels_at(&self, point: Vec3) -> Result<Vec<Label>> {
        ensure_input!(point.is_finite(), "look point must be finite, got {point}");
        let mut found = Vec::new();
        for (view, labels) in self.views.iter().zip(&self.scene.labels) {
            let camera = view.camera;
            let local = camera.rotation.normalize().conjugate() * (point - camera.position);
            let height = view.depth.len() / view.width;
            let Some(i) = crate::view::pixel_at(local, view.intrinsics, view.width, height) else {
                continue;
            };
            let z = view.depth[i];
            let Some(sigma) = view.noise.at_reading(z) else {
                continue;
            };
            let tolerance = SIGMAS * sigma;
            if tolerance.is_finite()
                && (local.z - z).abs() <= tolerance
                && !found.contains(&labels[i])
            {
                found.push(labels[i]);
            }
        }
        Ok(found)
    }

    /// Camera `camera`'s depth as the look read it: filtered, with the camera's pinhole and pose.
    /// None past the look's cameras.
    #[must_use]
    pub fn image(&self, camera: usize) -> Option<DepthImage<'_>> {
        self.views.get(camera).map(KeptView::image)
    }

    /// Which of camera `camera`'s readings are the robot's or what its hands hold: the mask the
    /// look was given, at the stance's padding. None past the look's cameras.
    #[must_use]
    pub fn robot(&self, camera: usize) -> Option<&RobotMask> {
        self.views.get(camera).map(|view| &view.robot)
    }

    /// Object `id`'s readings over the look's views as one surface, for its grasps and rests
    /// (`grasps_on`, `rests_on`): each camera's filtered depth, a point for each reading off the
    /// robot, those the look's labels give the object flagged as its, each with the normal of a
    /// fingertip's patch about it (`SurfaceGraspOptions::default().contact`), the views joined
    /// (`Surface::from_depth`, `Surface::join`). On `device`'s threads. None where no label of the
    /// look names the object: an id the look has not, or one it kept unseen.
    pub fn surface(&self, device: &Device, id: u32) -> Result<Option<Surface>> {
        self.surface_of(device, &[id])
    }

    /// The readings of the objects `ids` over the look's views as one surface, as
    /// [`Kept::surface`] gives one object's: the readings the look's labels give any of them
    /// flagged as the object's together. For the grasps of a thing the look gave as several
    /// objects that is picked as one ([`Act::Picked`]'s `parts`), as a pot's body and its
    /// handles: a grasp of the surface closes on the readings of any of them, and none of them is
    /// in another's way. One call, not a surface of each joined: joined, every reading is there
    /// once for each id and flagged in one copy alone. None where no label of the look names any
    /// of them; an id the look has not, or one it kept unseen, adds nothing.
    pub fn surface_of(&self, device: &Device, ids: &[u32]) -> Result<Option<Surface>> {
        let objects = self.scene.objects.iter();
        let wanted: Vec<bool> = objects.map(|object| ids.contains(&object.id)).collect();
        let named = |label: &Label| matches!(label, Label::Object(object) if wanted[*object]);
        if !self.scene.labels.iter().flatten().any(named) {
            return Ok(None);
        }
        let radius = SurfaceGraspOptions::default().contact;
        let mut joined: Option<Surface> = None;
        for (view, labels) in self.views.iter().zip(&self.scene.labels) {
            let flags: Vec<bool> = labels.iter().map(named).collect();
            let image = view.image();
            let surface = Surface::from_depth(device, &image, &flags, Some(&view.robot), radius)?;
            match &mut joined {
                Some(joined) => joined.join(surface),
                None => joined = Some(surface),
            }
        }
        Ok(joined)
    }

    /// Every reading within `reach` of `at`, seen from above, over the look's views as one
    /// surface, none of it flagged: all of it is the support, whatever objects the look made of
    /// it. For a place into what stands at a point: a look gives a thing in pieces where a crease
    /// runs between them, as a drawer pulled out of its cabinet, and then no one object's
    /// readings ([`Kept::surface`]) hold the hollow. `falls_into` with the point as the problem's
    /// `near` finds it in this surface, the falls nearest the point first, each costing how far
    /// from the point it is.
    ///
    /// The reach takes in the whole rim of what is to hold the object: past the surface nothing
    /// was seen, and a hollow open there holds nothing in. A fall's cost rules out only what lies
    /// farther off than the container reaches: a neighbouring hollow nearer than its far side is
    /// offered too, and the first fall is a neighbour's where the container holds the object
    /// nowhere. Not for a rest on a thing: with nothing flagged, nothing is kept clear of, and
    /// what stands beside the place is a place to rest on; `rests_on` takes an object's own
    /// surface.
    ///
    /// Each camera's filtered depth, a point for each reading in reach off the robot and what
    /// its hands hold, each with the normal of a fingertip's patch about it
    /// (`SurfaceGraspOptions::default().contact`), the views joined. On `device`'s threads. None
    /// where the look has no views; a point or a reach that is no number, or a reach that is not
    /// positive, is an `Error::Input`.
    pub fn surface_about(&self, device: &Device, at: Vec3, reach: f32) -> Result<Option<Surface>> {
        ensure_input!(
            at.is_finite() && reach.is_finite() && reach > 0.0,
            "the readings about a point within a positive reach, got {at} and {reach}"
        );
        let radius = SurfaceGraspOptions::default().contact;
        let mut joined: Option<Surface> = None;
        for view in &self.views {
            let image = view.image();
            // The readings in reach flagged, so that only they are given a normal, then kept.
            let near = |point: &Option<Vec3>| {
                point.is_some_and(|point| (point - at).truncate().length() <= reach)
            };
            let in_reach: Vec<bool> = image.points(Some(&view.robot))?.iter().map(near).collect();
            let mut surface =
                Surface::from_depth(device, &image, &in_reach, Some(&view.robot), radius)?;
            let kept = std::mem::take(&mut surface.object);
            let mut keep = kept.iter().copied();
            surface.points.retain(|_| keep.next().unwrap_or(false));
            let mut keep = kept.iter().copied();
            surface.normals.retain(|_| keep.next().unwrap_or(false));
            let mut keep = kept.iter().copied();
            surface.seen_from.retain(|_| keep.next().unwrap_or(false));
            match &mut joined {
                Some(joined) => joined.join(surface),
                None => joined = Some(surface),
            }
        }
        Ok(joined)
    }

    /// Object `id`'s readings at this look as the surface of what `held` holds with the robot at
    /// `q`, for `rests_on` and `falls_into` on what a hand holds as [`Kept::surface`] gives them
    /// for what stands: every point the object's (`Surface::object` empty), in the world's frame,
    /// each with the normal of a fingertip's patch about it
    /// (`SurfaceGraspOptions::default().contact`) and where it was seen from, all moved rigidly to
    /// where the hold has the object with the robot at `q` (`Surface::moved`). `q` is read only
    /// through the pose of `held.hand`'s IK frame there (`Robot::ee_pose`): configurations that
    /// put that hand in one place give one surface, so one serves every start whose holding arm
    /// is the same.
    ///
    /// - **Seen standing**, a label of the look naming it: the readings [`Kept::surface`] flags as
    ///   its, moved from where it stood to where the hold has it,
    ///   `ee_pose(q, held.hand) * held.grasp⁻¹ * stood⁻¹`. `stood` is the pose of the room the
    ///   object's shape takes up, its box or cylinder: the frame a pick of it holds its
    ///   `Held::object` in, whether [`Memory::world`] gives it as that room, as its one solid, or
    ///   as the solids of a box open at the top ([`Observed::grip_worlds`]'s picks, and
    ///   batchplan's of the obstacle).
    /// - **Seen in a hand**, the memory the look was made with holding it in `held.hand`, alone or
    ///   with others (`Held::also`): the readings the look's mask gave that hold rather than the
    ///   robot's links, the object's and those of what rides on it (`Held::carries`), moved with
    ///   the hand from where it was at the look to where it is at `q`. `held.grasp` is not read:
    ///   the readings are where the thing was in the hand, slipped or not, as far as the mask's
    ///   padding (`Stance::padding`) reaches from where the look's hold had it. A reading farther
    ///   off was the look's to make an object of. Of those within it, a reading that two holds'
    ///   paddings both reach is neither's, and one that lies within three of the camera's
    ///   deviations ([`Noise`]) of a known shape or of a solid of one of the look's objects, and
    ///   farther than that from the hold's own shapes where the look's hold had them, is what the
    ///   thing was near, as a support it was lifted off, and not the thing's.
    ///
    /// None where the look has no reading of it either way: an id the look has not, one it kept
    /// unseen, or a held thing no camera read. On `device`'s threads, whose robot is the one the
    /// look was made on. An `Error::Input` names what was given for a hand the robot has not, a
    /// `q` of the wrong length or not finite, a grasp that is not finite with a unit rotation, an
    /// object the look saw in other hands than `held.hand`, an object that rode on what a hand
    /// held at the look, whose readings are part of that thing's surface, and a hold of several
    /// shapes (`Held::parts`), given or seen at the look, by its object's id or a part's: a look
    /// gives no surface of one.
    pub fn surface_held(
        &self,
        device: &Device,
        id: u32,
        held: &Held,
        q: &[f32],
    ) -> Result<Option<Surface>> {
        let robot = device.robot();
        ensure_input!(
            held.hand.0 < robot.hands(),
            "the hold of object {id} is by hand {}, of the robot's {}",
            held.hand.0,
            robot.hands()
        );
        ensure_input!(
            q.len() == robot.dof() && q.iter().all(|value| value.is_finite()),
            "the configuration that holds object {id} needs a finite value for each of the \
             robot's {} joints, got {q:?}",
            robot.dof()
        );
        let hand = robot.ee_pose(q, held.hand);
        ensure_input!(
            held.parts.is_empty(),
            "the hold of object {id} is of {} shapes (`Held::parts`), and a look gives no surface \
             of a hold of several shapes",
            held.parts.len() + 1
        );
        let of_several =
            |seen: &&HeldAt| seen.parts.contains(&id) || (seen.id == id && !seen.parts.is_empty());
        if let Some(whole) = self.held.iter().find(of_several) {
            return Err(input!(
                "the look saw object {id} in a hand as object {} and its parts {:?}, one thing of \
                 several shapes (`Held::parts`), and a look gives no surface of one",
                whole.id,
                whole.parts
            ));
        }
        if let Some(carrier) = self.held.iter().find(|seen| seen.riders.contains(&id)) {
            return Err(input!(
                "object {id} rides on object {}: its readings are part of object {}'s surface",
                carrier.id,
                carrier.id
            ));
        }
        if let Some(seen) = self.held.iter().find(|seen| seen.id == id) {
            let Some(&(_, then)) = seen.hands.iter().find(|(at, _)| *at == held.hand) else {
                let hands: Vec<usize> = seen.hands.iter().map(|(at, _)| at.0).collect();
                return Err(input!(
                    "the look saw object {id} in hands {hands:?}, and the hold names hand {}",
                    held.hand.0
                ));
            };
            let Some(surface) = self.readings_of(device, &seen.readings)? else {
                return Ok(None);
            };
            return surface.moved(hand.mul_pose(then.inverse())).map(Some);
        }
        let Some(object) = self.scene.objects.iter().find(|object| object.id == id) else {
            return Ok(None);
        };
        let stood = object.shape.obstacle().pose;
        ensure_input!(
            held.grasp.is_unit(),
            "the hold of object {id} grasps it at {:?}, which is no finite pose with a unit \
             rotation",
            held.grasp
        );
        let Some(surface) = self.surface(device, id)? else {
            return Ok(None);
        };
        let by = hand
            .mul_pose(held.grasp.inverse())
            .mul_pose(stood.inverse());
        object_alone(surface).moved(by).map(Some)
    }

    /// The readings `readings` names in each view, by pixel, as one surface of them alone, each
    /// with the normal of a fingertip's patch about it among the readings off the rest of the
    /// view's mask. None where they name none.
    fn readings_of(&self, device: &Device, readings: &[Vec<u32>]) -> Result<Option<Surface>> {
        if readings.iter().all(Vec::is_empty) {
            return Ok(None);
        }
        let radius = SurfaceGraspOptions::default().contact;
        let mut joined: Option<Surface> = None;
        for (view, pixels) in self.views.iter().zip(readings) {
            let mut flags = vec![false; view.depth.len()];
            let mut mask = view.robot.clone();
            for &i in pixels {
                flags[i as usize] = true;
                mask.on_robot[i as usize] = false;
            }
            let surface = Surface::from_depth(device, &view.image(), &flags, Some(&mask), radius)?;
            match &mut joined {
                Some(joined) => joined.join(surface),
                None => joined = Some(surface),
            }
        }
        Ok(joined.map(object_alone))
    }
}

/// `surface`'s points that are the object's, with their normals and where each was seen from:
/// every point the object's.
fn object_alone(surface: Surface) -> Surface {
    let Surface {
        points,
        normals,
        object,
        seen_from,
    } = surface;
    let keep = |values: Vec<Vec3>| -> Vec<Vec3> {
        let values = values.into_iter().enumerate();
        let kept = values.filter(|(k, _)| object.get(*k).copied().unwrap_or(true));
        kept.map(|(_, value)| value).collect()
    };
    Surface {
        points: keep(points),
        normals: keep(normals),
        seen_from: keep(seen_from),
        object: vec![],
    }
}

/// Per hold of `holds`, what [`Kept::surface_held`] reads of it: the hands that held it at stance
/// `at` of `robot`, with where each one's IK frame was, the ids of what rode on it, and per view
/// the readings the view's mask (`masks`, of `images`, made with every hold) gave the hold rather
/// than the robot's links: those a mask with that hold alone flags and one with none does not,
/// the robot in both with its fingers where every hold locks them, as in the masks. A reading two
/// holds' masks both flag lies within the padding of each, and is neither's.
fn held_at(
    device: &Device,
    robot: &Robot,
    at: &Stance<'_>,
    holds: &[&Holding],
    images: &[DepthImage<'_>],
    masks: &[RobotMask],
) -> Result<Vec<HeldAt>> {
    if holds.is_empty() {
        return Ok(vec![]);
    }
    let mut links = Cow::Borrowed(robot);
    for holding in holds {
        if !holding.held.locked.is_empty() {
            links = Cow::Owned(links.relock(&holding.held.locked)?);
        }
    }
    device.install(|| {
        let bare: Vec<RobotMask> = (images.iter())
            .map(|image| image.robot_mask(&links, at.q, at.padding, &[]))
            .collect::<Result<_>>()?;
        let mut held = Vec::with_capacity(holds.len());
        for holding in holds {
            let mut readings = Vec::with_capacity(images.len());
            for ((image, mask), bare) in images.iter().zip(masks).zip(&bare) {
                // With one hold, the mask made with every hold is that hold's.
                let alone = match holds.len() {
                    1 => Cow::Borrowed(mask),
                    _ => Cow::Owned(image.robot_mask(
                        &links,
                        at.q,
                        at.padding,
                        std::slice::from_ref(&holding.held),
                    )?),
                };
                let flags = (alone.on_robot.iter()).zip(&bare.on_robot).enumerate();
                let its = flags.filter(|(_, (with, without))| **with && !**without);
                readings.push(its.map(|(i, _)| i as u32).collect());
            }
            let held_by = holding.held.also.iter().map(|grip| grip.hand);
            let hands = std::iter::once(holding.held.hand).chain(held_by);
            held.push(HeldAt {
                id: holding.id,
                parts: holding.parts.iter().map(|(part, _)| part.id).collect(),
                riders: holding.riders.iter().map(|rider| rider.id).collect(),
                hands: hands
                    .map(|hand| (hand, robot.ee_pose(at.q, hand)))
                    .collect(),
                readings,
            });
        }
        if held.len() > 1 {
            for (view, image) in images.iter().enumerate() {
                let mut holds = vec![0u8; image.depth.len()];
                for at in &held {
                    for &i in &at.readings[view] {
                        holds[i as usize] = holds[i as usize].saturating_add(1);
                    }
                }
                for at in &mut held {
                    at.readings[view].retain(|&i| holds[i as usize] == 1);
                }
            }
        }
        Ok(held)
    })
}

/// `held`, of `holds`, with the readings of each view of `images` (their `points`, a camera
/// stating `noises`) that are what the thing was near left out: those within [`SIGMAS`] deviations of the camera's
/// noise at their depth of one of `shapes` (the known shapes and the look's objects' solids) and
/// farther than that from every shape of the hold where the look's hold had it, its object and
/// what rides on it. A reading the noise says nothing of at its depth is kept.
fn set_apart(
    held: &mut [HeldAt],
    holds: &[&Holding],
    shapes: &[Obstacle],
    images: &[DepthImage<'_>],
    points: &[Vec<Option<Vec3>>],
    noises: &[Noise],
) {
    let views = images.iter().zip(points).zip(noises).enumerate();
    for (view, ((image, points), noise)) in views {
        for (at, holding) in held.iter_mut().zip(holds) {
            let pose = at.hands[0].1.mul_pose(holding.held.grasp.inverse());
            let carried = holding.held.carries.iter();
            let own: Vec<Obstacle> = std::iter::once(holding.held.object.placed(pose))
                .chain(carried.map(|rider| rider.placed(pose.mul_pose(rider.pose))))
                .collect();
            let nearest = |of: &[Obstacle], p: Vec3| {
                (of.iter()).fold(f32::INFINITY, |least, shape| {
                    least.min(shape.distance(p).value)
                })
            };
            at.readings[view].retain(|&i| {
                let i = i as usize;
                let (Some(p), Some(sigma)) = (points[i], noise.at_reading(image.depth[i])) else {
                    return true;
                };
                let reach = SIGMAS * sigma;
                nearest(shapes, p) > reach || nearest(&own, p) <= reach
            });
        }
    }
}

/// One look, after `memory`, through batchplan and [`look`](crate::look()), camera by camera:
///
/// 1. The depth is filtered at the camera's noise (`DepthImage::filtered`, batchplan's
///    `DepthFilter` otherwise).
/// 2. The robot is masked at `at`, its locked joints relocked and holding what the memory's hands
///    hold (`DepthImage::robot_mask`, at the stance's padding): the view's `robot`. Where the hands
///    hold anything, the readings it gives each hold rather than the robot's links are kept for
///    [`Kept::surface_held`], with where each hand of the hold was: those it flags that a mask of
///    the robot holding nothing does not, and with more holds than one, of those a mask with that
///    hold alone flags and no other's does; after the look, those that lie near a known shape or a
///    solid of its objects and not near the hold's own shapes are left out (`Kept::surface_held`).
///    Each view's readings are held against what rides on each hold where the hold has it
///    ([`Kept::riding`]); the memory after the look keeps every rider, whatever the look read.
/// 3. [`look`](crate::look()) is given the views, the memory's known shapes and objects, and the
///    corners of the map. A camera's noise is raised there by what it is off by, a third of it
///    for each of the three deviations a reading may lie from a shape and be on it, as
///    [`Noise`] says to.
/// 4. What became a shape this look, an object that is `solid` and was no solid object of the
///    memory's, is freed in the map first, as far as a reading of it may lie from it, so that what
///    earlier looks read of it is not held twice (`OccupancyMap::free`). The shapes are the known
///    ones and the solids of each object that is `solid`, and the readings within three of the
///    camera's deviations and what it is off by of one, the robot's and what lies within the
///    camera's band behind any of them are left out of the map (`RobotMask::with_shapes` and
///    `with_band`); the rest is fused (`OccupancyMap::integrate`).
///    The map's mask is padded past what a grid of it grows toward collision, 2√3 of its voxels,
///    where that is more than the stance's padding.
///
/// It runs on `device`'s threads, and reads the device's robot: its joints and its spheres. The
/// look's corners are the memory's map's. With no cameras it is a look that sees nothing: the
/// memory as it was, every rider unseen. A camera stated with no noise, or one that is negative or
/// no number, is an `Error::Input`, as are stances and frames batchplan's calls refuse.
pub fn observe(
    device: &Device,
    cameras: &[Camera<'_>],
    at: &Stance<'_>,
    memory: &Memory,
) -> Result<Observed> {
    for (index, camera) in cameras.iter().enumerate() {
        check(index, camera)?;
    }
    let robot = device.robot();
    ensure_input!(
        at.q.len() == robot.dof(),
        "the stance has {} joint values, the robot {} joints",
        at.q.len(),
        robot.dof()
    );
    ensure_input!(
        at.q.iter().all(|value| value.is_finite()),
        "the stance's joints must be numbers, got {:?}",
        at.q
    );
    ensure_input!(
        at.padding.is_finite() && at.padding >= 0.0,
        "the stance's padding must be finite and not negative, got {}",
        at.padding
    );
    let robot = match at.locked.is_empty() {
        true => Cow::Borrowed(robot),
        false => Cow::Owned(robot.relock(at.locked)?),
    };
    if cameras.is_empty() {
        let riders = memory
            .hands
            .iter()
            .flatten()
            .flat_map(|holding| &holding.riders);
        let kept = Kept {
            map: Arc::downgrade(&memory.map),
            scene: memory.scene.clone(),
            floors: vec![],
            views: vec![],
            held: vec![],
            riding: riders.map(|rider| (rider.id, Riding::Unseen)).collect(),
        };
        return Ok(Observed {
            memory: memory.clone(),
            kept,
        });
    }
    let holding: Vec<Held> = (memory.hands.iter().flatten())
        .map(|holding| holding.held.clone())
        .collect();

    let filtered: Vec<Vec<f32>> = (cameras.iter())
        .map(|camera| {
            let filter = DepthFilter {
                noise: coefficients(camera.noise),
                ..Default::default()
            };
            camera.image.filtered(&filter)
        })
        .collect::<Result<_>>()?;
    let images: Vec<DepthImage> = (cameras.iter().zip(&filtered))
        .map(|(camera, depth)| DepthImage {
            depth,
            ..camera.image
        })
        .collect();
    let masks: Vec<RobotMask> = device.install(|| {
        (images.iter())
            .map(|image| image.robot_mask(&robot, at.q, at.padding, &holding))
            .collect::<Result<_>>()
    })?;
    let holds: Vec<&Holding> = memory.hands.iter().flatten().collect();
    let mut held = held_at(device, &robot, at, &holds, &images, &masks)?;
    let noises: Vec<Noise> = cameras.iter().map(raised).collect();
    // Each reading's point, where a hold's readings are read: its riders' and `set_apart`'s.
    let points: Vec<Vec<Option<Vec3>>> = match holds.is_empty() {
        true => vec![],
        false => (images.iter())
            .map(|image| image.points(None))
            .collect::<Result<_>>()?,
    };
    let riding: Vec<(u32, Riding)> = device.install(|| {
        let threads = rayon::current_num_threads();
        let each = held.iter().zip(&holds);
        let read = each.map(|(seen, holding)| {
            read_riders(holding, seen.hands[0].1, &images, &points, &noises, threads)
        });
        read.flatten().collect()
    });
    let views: Vec<View> = (cameras.iter().zip(&images).zip(&masks))
        .map(|((camera, image), mask)| View {
            image: *image,
            color: camera.color,
            noise: raised(camera),
            robot: &mask.on_robot,
            masks: camera.masks,
        })
        .collect();
    let [lower_corner, upper_corner] = memory.corners;
    let options = LookOptions {
        lower_corner,
        upper_corner,
    };
    let look = Look {
        views: &views,
        known: &memory.known,
    };
    let mut floors = Vec::new();
    let scene = look::with_floors(device, &look, &memory.scene, &options, Some(&mut floors))?;

    let near: Vec<Obstacle> = (memory.known.iter().cloned())
        .chain(
            scene
                .objects
                .iter()
                .flat_map(|object| object.shape.solids()),
        )
        .collect();
    set_apart(&mut held, &holds, &near, &images, &points, &noises);

    let shapes: Vec<Obstacle> = (memory.known.iter().cloned())
        .chain(
            (scene.objects.iter())
                .filter(|object| object.solid)
                .flat_map(|object| object.shape.solids()),
        )
        .collect();
    let voxel = memory.map.voxel;
    let padding = map_padding(voxel);
    let mut fused = memory.map.fused.clone();
    for mark in &memory.marks {
        mark.on(&mut fused, voxel)?;
    }
    // What becomes a shape is read no more from this look on, but what earlier looks filled around
    // it stays until seen through: it is freed before the fuse, as far as a reading of it may lie
    // from it, its margin at its depth from each camera, and a voxel's reach past that, so that it
    // takes the voxels its readings fell in (batchplan's `docs/perception.md`, "A thing passes from
    // one memory to the other").
    let was_shape = |id: u32| (memory.scene.objects.iter()).any(|o| o.id == id && o.solid);
    let became: Vec<&Object> = (scene.objects.iter())
        .filter(|object| object.solid && !was_shape(object.id))
        .collect();
    for object in became {
        let middle = object.shape.pose().position;
        let reach = (cameras.iter())
            .map(|camera| {
                let pose = camera.image.camera;
                let depth = (pose.rotation.inverse() * (middle - pose.position))
                    .z
                    .max(0.0);
                let margin = coefficients(raised(camera)).map(|coefficient| SIGMAS * coefficient);
                margin[0] + (margin[1] + margin[2] * depth) * depth
            })
            .fold(0.0, f32::max);
        for solid in object.shape.solids() {
            fused.free(&solid, reach + voxel_reach(voxel))?;
        }
    }
    for ((camera, image), mask) in cameras.iter().zip(&images).zip(&masks) {
        // One mask where the stance's padding reaches past the map's.
        let mask = match padding > at.padding {
            true => device.install(|| image.robot_mask(&robot, at.q, padding, &holding))?,
            false => mask.clone(),
        };
        let margin = coefficients(raised(camera)).map(|coefficient| SIGMAS * coefficient);
        let mask = (mask.with_shapes(device, image, &shapes, margin)?).with_band(
            device,
            image,
            margin,
            camera.band,
        )?;
        fused.integrate(device, image, Some(&mask))?;
    }

    let views = (filtered.into_iter().zip(cameras).zip(masks))
        .map(|((depth, camera), robot)| KeptView {
            noise: raised(camera),
            depth,
            width: camera.image.width,
            intrinsics: camera.image.intrinsics,
            camera: camera.image.camera,
            robot,
        })
        .collect();
    let memory = Memory {
        scene: Scene {
            objects: scene.objects.clone(),
            labels: vec![],
            next_id: scene.next_id,
        },
        map: Arc::new(Map::new(fused, voxel)),
        acted: false,
        marks: vec![],
        ..memory.clone()
    };
    let map = Arc::downgrade(&memory.map);
    Ok(Observed {
        memory,
        kept: Kept {
            scene,
            floors,
            views,
            map,
            held,
            riding,
        },
    })
}

/// Whether camera `index` is stated as a camera is: its noise and what it is off by.
fn check(index: usize, camera: &Camera<'_>) -> Result<()> {
    let noise = coefficients(camera.noise);
    ensure_input!(
        noise.iter().all(|c| c.is_finite() && *c >= 0.0) && noise.iter().any(|c| *c > 0.0),
        "camera {index}: its noise must be finite, not negative and not all zeros, got {:?}",
        camera.noise
    );
    ensure_input!(
        camera.off_by.is_finite() && camera.off_by >= 0.0,
        "camera {index}: what it is off by must be finite and not negative, got {}",
        camera.off_by
    );
    Ok(())
}

/// A noise's coefficients, as batchplan takes them: the constant, the linear and the quadratic.
fn coefficients(noise: Noise) -> [f32; 3] {
    [noise.constant, noise.linear, noise.quadratic]
}

/// A camera's noise raised by what it is off by: a third of it for each of the three deviations
/// ([`SIGMAS`]) a reading may lie from a shape and be on it, so that the look holds its readings
/// to the shapes as far as the map's mask does.
fn raised(camera: &Camera<'_>) -> Noise {
    Noise {
        constant: camera.noise.constant + camera.off_by / SIGMAS,
        ..camera.noise
    }
}

/// How far past the robot's spheres a reading fused into a map of `voxel` is the robot's
/// (meters): past what a grid of the map grows toward collision, so that the robot's surface
/// never meets the space it hides (batchplan's `docs/perception.md`, "Masking the robot").
///
/// A grid made of a map grows by at most 2√3 voxels past a reading, as batchplan's `sdf.rs` builds
/// it. A free point of the grid stores at most its distance from the middle of the nearest
/// occupied voxel less √3 voxels: less half a voxel's diagonal for the voxel's cube, and half a
/// diagonal again so that interpolation never reads farther than the geometry
/// (`finishing_table`). At a point farther than √3 voxels from every occupied middle the eight
/// points of its cell are free, for they lie within √3 voxels of it, and trilinear interpolation
/// reads there at most √3/2 voxels less than the distance at the point: the mean distance of the
/// eight from it, distance being 1-Lipschitz. So the solid lies within 3√3/2 voxels of an occupied
/// voxel's middle, and that middle within √3/2 of the reading that filled the voxel, where a
/// pixel's footprint is no wider than a voxel: out to 3 m through the tests' pinhole of 300
/// pixels, while a coarse array, as an 8x8 time-of-flight sensor's, is wider and grows a grid
/// farther. For 1 cm voxels, 3.46 cm.
fn map_padding(voxel: f32) -> f32 {
    2.0 * 3f32.sqrt() * voxel
}

/// How far a voxel's cube reaches from its middle, half its diagonal (meters): a voxel whose
/// middle lies that near a shape reaches into it, as `OccupancyMap::part` and
/// `RobotMask::with_shapes` take it.
pub(crate) fn voxel_reach(voxel: f32) -> f32 {
    0.5 * 3f32.sqrt() * voxel
}

/// Per object let go in one [`Memory::after`] that carried others, its id, and each of theirs with
/// where it rode (`Held::carries`), in order.
type SetDown = Vec<(u32, Vec<(u32, Obstacle)>)>;

/// What a thing let go was set down on ([`Act::LetGo`]): a known shape, by its index among those
/// [`Memory::try_new`] was given, an object, by its id, or what a hand holds.
#[derive(Clone, Debug, PartialEq)]
pub enum Under {
    /// A known shape, by its index among the memory's.
    Known(usize),
    /// An object, by its id.
    Object(u32),
    /// What hand `held.hand` holds, which holds it as `held` from now on: a place plan's
    /// `TaskPlan::held` after a place onto it (`Place::onto`). The thing let go rides on it
    /// ([`Memory::riders`]): in no hand and among no objects, and [`Memory::held`] gives `held`
    /// for that hand, as given. Each look's mask leaves it out with what carries it, and says what
    /// the look read of it ([`Kept::riding`]); a look changes nothing of it, and one read gone is
    /// taken off by a loss of its id ([`Act::Lost`]), after which a look that sees the thing
    /// elsewhere finds it as a new object under a new id. A let-go of what carries it sets it down
    /// with that ([`Act::LetGo`]), a loss loses it with that ([`Act::Lost`]), and a hold of that
    /// said otherwise, a let-go and a pick in one [`Memory::after`], carries it again
    /// ([`Act::Picked`]); no other act names it, but a pick or a loss of the rider itself, which
    /// takes it off.
    ///
    /// The hold must be the memory's own with the thing added: a plan made before the pick ran
    /// was given the pick's planned hold as its `onto`, and the memory has that hold as it was
    /// told it once the hand closed, its fingers (`Held::locked`) where they read. Give then the
    /// memory's hold with the plan's `carries`:
    /// `Held { carries: plan_held.carries.clone(), ..memory_held.clone() }`.
    ///
    /// Refused, naming what was given: a hand that holds nothing, the hand that holds the thing
    /// let go, a hold that differs from the memory's in more than `carries` (it names the field),
    /// a `carries` that is not the memory's with the thing let go added last, at a finite pose
    /// with a unit rotation, a thing let go that carries others itself, and a hold of several
    /// shapes ([`Act::Picked`]'s `parts`) on either side: nothing rides on one, and one rides on
    /// nothing.
    Held(Box<Held>),
}

impl Memory {
    /// Transfers one object's attributable material out of its measured room, preserving the
    /// collision evidence left there in the fused map for plans after the lift.
    pub(crate) fn after_grip(
        &self,
        index: usize,
        held: &Held,
        shape: &Obstacle,
        retained: &[Obstacle],
        fixtures: &[(usize, Obstacle)],
    ) -> Result<Self> {
        let id = self.scene.objects[index].id;
        let mut next = self.after(&[Act::Picked {
            id,
            parts: vec![],
            held: held.clone(),
        }])?;
        for part in fixtures {
            if !next.fixture_parts.contains(part) {
                next.fixture_parts.push(part.clone());
            }
        }
        let solid = self.scene.objects[index].solid;
        if !solid || !retained.is_empty() {
            let voxel = self.map.voxel;
            let reach = voxel_reach(voxel);
            let mut fused = self.map.fused.clone();
            if !solid {
                fused.free(shape, reach)?;
            }
            for kept in retained {
                fused.occupy(kept, reach)?;
            }
            next.map = Arc::new(Map::new(fused, voxel));
            next.marks.clear();
        }
        Ok(next)
    }

    pub(crate) fn hands(&self) -> usize {
        self.hands.len()
    }

    pub(crate) fn current(&self, source: &Weak<Map>) -> bool {
        source.ptr_eq(&Arc::downgrade(&self.map)) && !self.acted
    }
}

impl Kept {
    /// Whether these views belong to this memory's latest look and no act has followed it.
    #[must_use]
    pub fn is_current(&self, memory: &Memory) -> bool {
        memory.current(&self.map)
    }

    pub(crate) fn bar_resolution(&self, target: Label) -> Option<f32> {
        let mut widths = vec![];
        for (v, labels) in self.views.iter().zip(&self.scene.labels) {
            let focal = v.intrinsics.fx.min(v.intrinsics.fy);
            for (i, label) in labels.iter().enumerate() {
                let z = v.depth[i];
                if *label == target
                    && !v.robot.on_robot[i]
                    && let Some(sigma) = v.noise.at_reading(z)
                {
                    widths.push(sigma.max(z / focal));
                }
            }
        }
        if widths.is_empty() {
            return None;
        }
        let middle = widths.len() / 2;
        Some(*widths.select_nth_unstable_by(middle, f32::total_cmp).1)
    }

    pub(crate) fn views(&self) -> impl Iterator<Item = (DepthImage<'_>, &RobotMask, &[Label])> {
        self.views
            .iter()
            .zip(&self.scene.labels)
            .map(|(view, labels)| (view.image(), &view.robot, labels.as_slice()))
    }
}

/// What a look read of a thing that rides on what a hand holds ([`Kept::riding`]): the memory's
/// three answers for a thing let go ([`Act::LetGo`]), seen there, its place not seen and its place
/// seen and empty, carried to a thing that rides, which each look's mask leaves out with what
/// carries it. A look only reports: the memory after it has every rider the memory before it had.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Riding {
    /// The views read it in its place, where the hold has it.
    There,
    /// No view could read its place: outside every image, behind something nearer, or in too few
    /// readings to tell from noise.
    Unseen,
    /// The views read through its place on a window of rays and read nothing in it that a look
    /// would take for a thing: fewer than a window of readings. A thing smaller than a camera can
    /// read a window of at that range is not told from none. It still rides in the memory after
    /// the look; to have the memory lose it, say so with [`Act::Lost`] of its id, which in that
    /// same [`Memory::after`] takes it off what carries it ([`Memory::held`] gives the hold without
    /// it, [`Memory::riders`] does not list it) and leaves it in no hand and among no objects, its
    /// id not given again. A look that sees the thing elsewhere, the same look or a later one,
    /// finds it as a new object under a new id ([`Memory::next_id`]).
    Gone,
}

impl Kept {
    /// What this look read of rider `id`: a thing that rode on what a hand holds
    /// ([`Memory::riders`]) in the memory the look was made with. It is answered from the look
    /// alone, so it can be asked of the look taken right after a hand moved away, before any act.
    /// None strictly for an id that rode on nothing when the look was taken; every rider of that
    /// memory has an answer, a look with no cameras answering [`Riding::Unseen`].
    ///
    /// Each view's readings are held against the rider's shape where the hold had it at the look:
    /// the carrier where the IK frame of the hand it is fixed to was, times the grasp's inverse,
    /// times the rider's place on it (`Held::carries`). Along each reading's ray, the place is
    /// where the ray is inside the shape, from where it goes in to where it comes out. A reading
    /// lies within its allowance where it lies within three of its camera's deviations ([`Noise`])
    /// at its depth, and readings are counted in windows, the measure a look takes a thing by:
    /// each is the share of the window a plane is taken over at its depth, and fewer than a
    /// window's worth cannot be told from noise.
    ///
    /// - **There** where the readings in its place, from where their rays go in, less the
    ///   allowance, to where they come out, plus it, and farther than the allowance from the
    ///   carrier and from each other thing that rides on it, fill a window over the look's views:
    ///   on its near side, or inside its shape, where only something in the place can be read.
    /// - **Gone**, failing that, where a window of readings lies where their rays left the place:
    ///   past where a ray comes out by more than the allowance, or where it comes out onto the
    ///   carrier or another rider, within the allowance, when the place is longer along that ray
    ///   than twice the allowance. Then fewer than a window, what a look takes for a thing, lies in
    ///   the place, and a window of rays read through it: its place seen and empty by the measure
    ///   the memory's rule for a thing let go takes.
    /// - **Unseen** otherwise: no ray reached its place, being outside every image or stopped
    ///   nearer, or too few did.
    ///
    /// A place no longer along a ray than twice the allowance, as a thin thing's, decides nothing
    /// by the carrier read where the ray comes out of it: a thing as thin could lie there. A rider
    /// slipped on its carrier is there while a window of its readings still lies in its place,
    /// though the rest of it reads empty, as is a thing smaller than the shape the memory has for
    /// it; one slipped by its own size, none of its readings in its place, is gone. The limit: a
    /// thing so much smaller than its shape that the camera reads less than a window of it at that
    /// range reads gone while it is there. A rider no thicker than the allowance is never read
    /// there, its readings within that of its carrier. The search along each ray takes the shape
    /// as convex, as every shape a hold can carry is: a box, a sphere, a cylinder or a capsule
    /// (batchplan's mask refuses a distance grid carried).
    #[must_use]
    pub fn riding(&self, id: u32) -> Option<Riding> {
        let read = self.riding.iter().find(|(rider, _)| *rider == id);
        read.map(|&(_, read)| read)
    }
}

/// What the look read of each thing that rides on `holding` ([`Kept::riding`]), the IK frame of
/// the hand its thing is fixed to at `hand`, over `images` and their `points`, each camera stating
/// `noises`: in the order of its riders. Each image's rows are read on up to `threads` threads.
fn read_riders(
    holding: &Holding,
    hand: Pose,
    images: &[DepthImage<'_>],
    points: &[Vec<Option<Vec3>>],
    noises: &[Noise],
    threads: usize,
) -> Vec<(u32, Riding)> {
    let pose = hand.mul_pose(holding.held.grasp.inverse());
    let carried = holding.held.carries.iter();
    let shapes: Vec<Obstacle> = std::iter::once(holding.held.object.placed(pose))
        .chain(carried.map(|rider| rider.placed(pose.mul_pose(rider.pose))))
        .collect();
    let mut read = Vec::with_capacity(holding.riders.len());
    for (r, rider) in holding.riders.iter().enumerate() {
        let shape = &shapes[r + 1];
        // The carrier and the other riders: a reading on one of them as well is either's.
        let others: Vec<&Obstacle> = (shapes.iter().enumerate())
            .filter(|&(k, _)| k != r + 1)
            .map(|(_, other)| other)
            .collect();
        let mut seen = [0.0; 2];
        let views = images.iter().zip(points).zip(noises);
        for ((image, points), noise) in views {
            let [there, gone] = seen_in(shape, &others, image, points, *noise, threads);
            seen = [seen[0] + there, seen[1] + gone];
        }
        let answer = match seen {
            [there, _] if there >= 1.0 => Riding::There,
            [_, gone] if gone >= 1.0 => Riding::Gone,
            _ => Riding::Unseen,
        };
        read.push((rider.id, answer));
    }
    read
}

/// How many windows of `image`'s readings (`points`), its camera stating `noise`, lie in the place
/// of `shape`, and on none of `others`, and how many lie past it ([`Kept::riding`]).
/// Row by row, on up to `threads` threads, the rows' counts added in their order.
fn seen_in(
    shape: &Obstacle,
    others: &[&Obstacle],
    image: &DepthImage<'_>,
    points: &[Option<Vec3>],
    noise: Noise,
    threads: usize,
) -> [f32; 2] {
    let (width, height) = (image.width, image.depth.len() / image.width);
    let focal = image.intrinsics.fx.max(image.intrinsics.fy);
    let windows = Windows::of(width, height);
    let eye = image.camera.position;
    let bounds = shape.bounds();
    // What reading `i` adds to `seen`.
    let read = |i: usize, seen: &mut [f32; 2]| {
        let z = image.depth[i];
        let (Some(p), Some(sigma)) = (points[i], noise.at_reading(z)) else {
            return;
        };
        let reach = SIGMAS * sigma;
        // Its ray, a step of one along it a step of one in depth. What lies past the reading by
        // more than its allowance the reading says nothing of.
        let toward = (p - eye) / z;
        let Some(range) = through_box(eye, toward, bounds, z + reach) else {
            return;
        };
        let Some((first, last)) = inside(shape, eye, toward, range) else {
            return;
        };
        let share = windows.share(sigma, z / focal);
        let on_others = others.iter().any(|other| other.distance(p).value <= reach);
        // Where the ray comes out onto what carries it, past more of the place than the noise
        // could put two readings of one surface apart.
        let onto = on_others && (z - last).abs() <= reach && last - first > 2.0 * reach;
        if z > last + reach || onto {
            seen[1] += share;
        } else if !on_others {
            seen[0] += share;
        }
    };
    let rows = threads::each(threads, height, |row| {
        let mut seen = [0.0; 2];
        for i in row * width..(row + 1) * width {
            read(i, &mut seen);
        }
        seen
    });
    let mut seen = [0.0; 2];
    for row in rows {
        seen = [seen[0] + row[0], seen[1] + row[1]];
    }
    seen
}

/// Where the ray `eye + t * toward` is within `bounds`, for `t` from 0 to `end`: its least and
/// greatest `t`, none where it misses them there.
fn through_box(eye: Vec3, toward: Vec3, bounds: Bounds, end: f32) -> Option<(f32, f32)> {
    let across = toward.recip();
    let lower = (bounds.lower_corner - eye) * across;
    let upper = (bounds.upper_corner - eye) * across;
    let near = lower.min(upper).max_element().max(0.0);
    let far = lower.max(upper).min_element().min(end);
    (near < far).then_some((near, far))
}

/// How many halvings take an interval to a float's resolution of its length: a float's digits.
const HALVINGS: u32 = f32::MANTISSA_DIGITS;

/// How many cuts to two thirds do as much: the least `n` with `1.5^n >= 2^24`.
const THIRDS: u32 = 42;

/// Where the ray `eye + t * toward` is inside `shape`, for `t` within `range`: where it goes in
/// and where it comes out, none where it is outside the shape all along. A convex shape's signed
/// distance is convex along a line, so cuts to two thirds close in on the ray's deepest point,
/// then halvings on each side of it find where the surface is, each to a float's resolution of
/// the range.
fn inside(shape: &Obstacle, eye: Vec3, toward: Vec3, range: (f32, f32)) -> Option<(f32, f32)> {
    let (near, far) = range;
    let depth = |t: f32| shape.distance(eye + t * toward).value;
    let (mut lo, mut hi) = range;
    for _ in 0..THIRDS {
        let (a, b) = (lo + (hi - lo) / 3.0, hi - (hi - lo) / 3.0);
        match depth(a) < depth(b) {
            true => hi = b,
            false => lo = a,
        }
    }
    let deepest = 0.5 * (lo + hi);
    if depth(deepest) >= 0.0 {
        return None;
    }
    let surface = |mut outside: f32, mut inside: f32| {
        if depth(outside) < 0.0 {
            return outside;
        }
        for _ in 0..HALVINGS {
            let middle = 0.5 * (outside + inside);
            match depth(middle) < 0.0 {
                true => inside = middle,
                false => outside = middle,
            }
        }
        inside
    };
    Some((surface(near, deepest), surface(far, deepest)))
}
