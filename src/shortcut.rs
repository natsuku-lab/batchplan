//! Shortening and smoothing waypoint paths, as VAMP simplifies them. A path whose ends see each
//! other becomes that edge. Otherwise each pass shortcuts (from every waypoint in turn, to the
//! farthest later one it sees directly, dropping the waypoints between) and then smooths (each
//! edge split at its middle, and every original waypoint moved a quarter of the way toward its
//! neighbours' midpoints where both new edges are free), until a pass changes nothing. With
//! `straighten`, between the first pass's shortcuts and its smoothing, each joint in turn is
//! straightened where that shortens the path: it changes at one rate along the whole path while the
//! others keep their values, as HPP's partial shortcut makes it, which removes a joint's swing out
//! and back that shortcuts between whole configurations keep. None lengthens a path or moves its
//! ends, and every new edge is checked. Under tight constraints, such as a hand pinned in another's
//! frame, straight shortcuts mostly leave them, so from each waypoint whose straight shortcuts stop
//! short of the end it also walks toward farther waypoints, the end first, as the search's
//! extensions walk (CBiRRT's projected walk), keeping a walk that arrives shorter.
//!
//! Each path is its own search (see `edges`), so results do not depend on the batch or device.

use std::sync::Arc;

use crate::constraint::{Projector, Region};
use crate::edges::{self, EdgeQuery, Keep, Search, Wanted};
use crate::lanes::LANES;
use crate::rrt;

/// How [`plan`](crate::plan) shortens and smooths the path its search finds: passes of shortcuts
/// between waypoints that see each other and of smoothing, and with `straighten`, each joint
/// straightened in turn. None lengthens the path or moves its ends, and every new edge is checked.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ShortcutOptions {
    /// Spacing of collision checks along new edges (joint-space distance), at least 1e-4.
    pub(crate) resolution: f32,
    /// Passes of shortcutting and smoothing at most; they stop early once a pass changes nothing.
    pub(crate) passes: usize,
    /// Smoothing moves a waypoint, and straightening a joint shortens the path, only by at least
    /// this much (joint-space distance); infinity turns both off.
    pub(crate) min_change: f32,
    /// Straighten each joint in turn after the first pass's shortcuts, to change at one rate along
    /// the whole path where that is shorter, which removes a swing out and back that shortcuts
    /// between whole configurations keep: about 1% shorter paths on the Panda benchmark, and
    /// 13-18% on pick-and-place carries.
    pub(crate) straighten: bool,
    /// Clearance new edges keep from the world (meters), so the path does not pull taut against
    /// obstacles. It shrinks to zero within `clearance_ramp` (joint-space distance) of the path's
    /// ends, which may touch the world.
    pub(crate) clearance: f32,
    /// Joint-space distance from the path's ends over which the clearance ramps up.
    pub(crate) clearance_ramp: f32,
}

impl Default for ShortcutOptions {
    fn default() -> Self {
        Self {
            resolution: 1.0 / 32.0,
            passes: 3,
            min_change: 0.1,
            clearance: 0.01,
            clearance_ramp: 0.5,
            straighten: true,
        }
    }
}

enum Step {
    /// Checking the edge between the ends.
    Straight,
    /// Checking shortcuts from waypoint `i`, the farthest first.
    Shortcut(usize),
    /// A constrained path: checking a projected walk (`Simplify::steps`) from waypoint `from`
    /// toward waypoint `to`, after the straight shortcuts from `from` reached `straight` at most.
    Walk {
        from: usize,
        to: usize,
        straight: usize,
    },
    /// Checking joint `j` straightened (`Simplify::line`), from joint `j` on: first at the
    /// waypoints it moves and the middle of every edge, a batch of configurations that rules
    /// out most joints before their edges are checked.
    Joint(usize),
    /// Checking the edges of the path with joint `j` straightened.
    JointEdges(usize),
    /// Checking waypoint `v` (of the split path) moved to `Simplify::to`.
    Smooth(usize),
    Done,
}

/// One path's simplification.
pub(crate) struct Simplify<'call> {
    world: usize,
    n: usize,
    path: Vec<f32>,
    o: ShortcutOptions,
    pass: usize,
    changed: bool,
    step: Step,
    /// The path after the first pass's shortcuts and straightened joints.
    shortcut: Option<Vec<f32>>,
    keep: Option<Arc<Keep>>,
    /// The constraints every new edge keeps, and the projection that puts a smoothed waypoint back
    /// inside them.
    region: Option<Arc<Region>>,
    projector: Option<Projector<'call>>,
    /// Per joint, whether every waypoint holds the start's value; `None` when none are held.
    held: Option<Arc<[bool]>>,
    /// Where smoothing would move the waypoint under check.
    to: Vec<f32>,
    /// A constrained path's walks: their hops (one pass of the lanes at `resolution`), the hops of
    /// the walk under check, and its working configuration.
    hop: f32,
    steps: Vec<f32>,
    walking: Vec<f32>,
    /// The joint under check at each waypoint, straightened.
    line: Vec<f32>,
}

impl<'call> Simplify<'call> {
    pub(crate) fn new(
        world: usize,
        n: usize,
        path: Vec<f32>,
        o: &ShortcutOptions,
        projector: Option<Projector<'call>>,
        held: Option<Arc<[bool]>>,
    ) -> Self {
        let ends = vec![path[..n].to_vec(), path[path.len() - n..].to_vec()];
        let keep = (o.clearance > 0.0).then(|| {
            Arc::new(Keep {
                clearance: o.clearance,
                apart: 0.0,
                ramp: o.clearance_ramp,
                ends,
            })
        });
        let (to, line) = (vec![0.0; n], Vec::with_capacity(path.len() / n));
        Self {
            world,
            n,
            path,
            o: *o,
            pass: 0,
            changed: false,
            step: Step::Straight,
            shortcut: None,
            keep,
            region: projector.as_ref().map(Projector::bounds),
            projector,
            held,
            to,
            hop: LANES as f32 * o.resolution,
            steps: vec![],
            walking: Vec::with_capacity(2 * n),
            line,
        }
    }

    /// The simplified path, the path as the first pass's shortcuts left it, and the projection
    /// into the path's constraints, if any, for the spline fit.
    pub(crate) fn into_paths(self) -> (Vec<f32>, Vec<f32>, Option<Projector<'call>>) {
        let shortcut = self.shortcut.unwrap_or_else(|| self.path.clone());
        (self.path, shortcut, self.projector)
    }

    fn waypoint(&self, i: usize) -> &[f32] {
        &self.path[i * self.n..(i + 1) * self.n]
    }

    fn count(&self) -> usize {
        self.path.len() / self.n
    }

    fn query(&self, edges: Vec<f32>, wanted: Wanted) -> Option<EdgeQuery> {
        Some(EdgeQuery {
            world: self.world,
            edges,
            wanted: Some(wanted),
            spacing: self.o.resolution,
            keep: self.keep.clone(),
            region: self.region.clone(),
            held: self.held.clone(),
        })
    }

    /// Splits every edge at its middle; the original waypoints land at even indices.
    fn split(&mut self) {
        let n = self.n;
        let mut out = Vec::with_capacity(2 * self.path.len());
        for (a, b) in self.path.chunks(n).zip(self.path.chunks(n).skip(1)) {
            out.extend_from_slice(a);
            out.extend(a.iter().zip(b).map(|(x, y)| 0.5 * (x + y)));
        }
        out.extend_from_slice(&self.path[self.path.len() - n..]);
        self.path = out;
    }

    /// Fills `line` with joint `j` changing at one rate along the path's length, from its value at
    /// the start to its value at the goal; whether that shortens the path by at least `min_change`.
    fn straighten(&mut self, j: usize) -> bool {
        let (n, last) = (self.n, self.count() - 1);
        let path = &self.path;
        let total = length(path, n);
        let (from, to) = (path[j], path[last * n + j]);
        self.line.clear();
        self.line.push(from);
        let (mut along, mut after) = (0.0, 0.0);
        for (k, (a, b)) in path.chunks(n).zip(path.chunks(n).skip(1)).enumerate() {
            along += rrt::distance(a, b);
            let x = if k + 1 == last {
                to
            } else {
                from + (to - from) * along / total
            };
            let y = self.line[k];
            let moved: f32 = (0..n)
                .map(|i| {
                    if i == j {
                        (x - y) * (x - y)
                    } else {
                        (b[i] - a[i]) * (b[i] - a[i])
                    }
                })
                .sum();
            after += moved.sqrt();
            self.line.push(x);
        }
        total - after >= self.o.min_change
    }

    /// Shortcuts waypoint `from` straight to waypoint `to`, dropping those between, and goes on to
    /// the next waypoint's shortcuts.
    fn shortcut_to(&mut self, from: usize, to: usize) {
        if to > from + 1 {
            self.path.drain((from + 1) * self.n..to * self.n);
            self.changed = true;
        }
        self.step = Step::Shortcut(from + 1);
    }

    /// Ends a pass's shortcuts and straightened joints: smoothing next, if it is on, else the next
    /// pass.
    fn smooth(&mut self) {
        if self.shortcut.is_none() {
            self.shortcut = Some(self.path.clone());
        }
        if self.o.min_change.is_finite() {
            self.split();
            self.step = Step::Smooth(0);
        } else {
            self.next_pass();
        }
    }

    /// Ends a pass: another one if this one changed the path and passes remain.
    fn next_pass(&mut self) {
        self.pass += 1;
        self.step = if self.changed && self.pass < self.o.passes {
            Step::Shortcut(0)
        } else {
            Step::Done
        };
        self.changed = false;
    }
}

impl Search for Simplify<'_> {
    fn request(&mut self, buffer: &mut Vec<f32>) -> Option<EdgeQuery> {
        let n = self.n;
        loop {
            match &self.step {
                Step::Straight => {
                    if self.count() <= 2 {
                        self.step = Step::Done;
                        continue;
                    }
                    let mut edges = edges::reuse(buffer);
                    edges.extend_from_slice(self.waypoint(0));
                    edges.extend_from_slice(self.waypoint(self.count() - 1));
                    return self.query(edges, Wanted::Prefix);
                }
                &Step::Shortcut(i) => {
                    let last = self.count() - 1;
                    if i + 2 > last {
                        if self.pass == 0 && self.o.straighten {
                            self.step = Step::Joint(0);
                        } else {
                            self.smooth();
                        }
                        continue;
                    }
                    let mut edges = edges::reuse(buffer);
                    for j in (i + 2..=last).rev() {
                        edges.extend_from_slice(self.waypoint(i));
                        edges.extend_from_slice(self.waypoint(j));
                    }
                    return self.query(edges, Wanted::FirstValid);
                }
                &Step::Joint(j) => {
                    let Some(j) = (j..n).find(|&j| self.straighten(j)) else {
                        self.smooth();
                        continue;
                    };
                    // The moved waypoints, then the middle of every edge.
                    let mut moved = edges::reuse(buffer);
                    let last = self.count() - 1;
                    for w in 1..last {
                        let at = moved.len();
                        moved.extend_from_slice(self.waypoint(w));
                        moved[at + j] = self.line[w];
                    }
                    for w in 0..last {
                        let at = moved.len();
                        moved.extend(
                            self.waypoint(w)
                                .iter()
                                .zip(self.waypoint(w + 1))
                                .map(|(x, y)| 0.5 * (x + y)),
                        );
                        moved[at + j] = 0.5 * (self.line[w] + self.line[w + 1]);
                    }
                    self.step = Step::Joint(j);
                    return Some(EdgeQuery {
                        keep: self.keep.clone(),
                        region: self.region.clone(),
                        held: self.held.clone(),
                        ..EdgeQuery::states(self.world, moved)
                    });
                }
                &Step::Walk { from, to, straight } => {
                    if to <= straight.max(from + 1) {
                        self.shortcut_to(from, straight);
                        continue;
                    }
                    let projector = self.projector.as_mut().expect("walks are constrained");
                    let section = length(&self.path[from * n..(to + 1) * n], n);
                    let (start, end) = (
                        &self.path[from * n..(from + 1) * n],
                        &self.path[to * n..(to + 1) * n],
                    );
                    let shorter = section - self.o.min_change;
                    // No walk is shorter than the straight distance between its ends.
                    if shorter <= rrt::distance(start, end) {
                        self.step = Step::Walk {
                            from,
                            to: from + (to - from) / 2,
                            straight,
                        };
                        continue;
                    }
                    let walk = rrt::walk(
                        projector,
                        (self.hop, true),
                        shorter,
                        start,
                        end,
                        &mut self.walking,
                        &mut self.steps,
                    );
                    let walked = rrt::distance(start, &self.steps[..n.min(self.steps.len())])
                        + length(&self.steps, n);
                    // A walk no projection bent is the straight edge the shortcuts just refuted.
                    if !walk.reached || !walk.bent || walked > shorter {
                        self.step = Step::Walk {
                            from,
                            to: from + (to - from) / 2,
                            straight,
                        };
                        continue;
                    }
                    let mut edges = edges::reuse(buffer);
                    edges.extend_from_slice(self.waypoint(from));
                    rrt::connect_edges(&self.steps, n, &mut edges);
                    self.step = Step::Walk { from, to, straight };
                    return self.query(edges, Wanted::Prefix);
                }
                &Step::JointEdges(j) => {
                    let mut edges = edges::reuse(buffer);
                    for k in 0..self.count() - 1 {
                        for w in [k, k + 1] {
                            let at = edges.len();
                            edges.extend_from_slice(self.waypoint(w));
                            edges[at + j] = self.line[w];
                        }
                    }
                    return self.query(edges, Wanted::Prefix);
                }
                &Step::Smooth(v) => {
                    // The next original interior waypoint that would move far enough.
                    let mut v = v + 2;
                    let found = loop {
                        if v + 1 >= self.count() {
                            break false;
                        }
                        let p = &self.path;
                        let (before, at, after) = (
                            &p[(v - 1) * n..v * n],
                            &p[v * n..(v + 1) * n],
                            &p[(v + 1) * n..(v + 2) * n],
                        );
                        for (j, to) in self.to.iter_mut().enumerate() {
                            *to = 0.25 * before[j] + 0.5 * at[j] + 0.25 * after[j];
                        }
                        // Averaging leaves the constraints where they curve: back inside first.
                        let inside = self
                            .projector
                            .as_mut()
                            .is_none_or(|p| p.project(&mut self.to));
                        if inside
                            && rrt::distance(&self.to, &self.path[v * n..(v + 1) * n])
                                >= self.o.min_change
                        {
                            break true;
                        }
                        v += 2;
                    };
                    if !found {
                        self.next_pass();
                        continue;
                    }
                    let mut edges = edges::reuse(buffer);
                    edges.extend_from_slice(self.waypoint(v - 1));
                    edges.extend_from_slice(&self.to);
                    edges.extend_from_slice(&self.to);
                    edges.extend_from_slice(self.waypoint(v + 1));
                    self.step = Step::Smooth(v);
                    return self.query(edges, Wanted::Prefix);
                }
                Step::Done => return None,
            }
        }
    }

    fn answer(&mut self, answer: usize) {
        let n = self.n;
        match std::mem::replace(&mut self.step, Step::Done) {
            Step::Straight => {
                if answer == 1 {
                    let end = self.path.len() - n;
                    self.path.drain(n..end);
                } else {
                    self.step = Step::Shortcut(0);
                }
            }
            Step::Shortcut(i) => {
                let last = self.count() - 1;
                // Answer k is the edge to waypoint last - k; the first valid one is the farthest.
                let straight = if answer <= last - i - 2 {
                    last - answer
                } else {
                    i + 1
                };
                // Wider bounds leave straight shortcuts room enough (see `Projector::tight`).
                if self.projector.as_ref().is_some_and(Projector::tight) && straight < last {
                    self.step = Step::Walk {
                        from: i,
                        to: last,
                        straight,
                    };
                } else {
                    self.shortcut_to(i, straight);
                }
            }
            Step::Walk { from, to, straight } => {
                let hops = self.steps.len() / n;
                if answer == hops {
                    // The walk's last hop is waypoint `to`; the others replace those between.
                    let between = self.steps[..(hops - 1) * n].iter().copied();
                    self.path.splice((from + 1) * n..to * n, between);
                    self.changed = true;
                    self.step = Step::Shortcut(from + hops);
                } else {
                    self.step = Step::Walk {
                        from,
                        to: from + (to - from) / 2,
                        straight,
                    };
                }
            }
            Step::Joint(j) => {
                let checked = 2 * self.count() - 3;
                self.step = if answer == checked {
                    Step::JointEdges(j)
                } else {
                    Step::Joint(j + 1)
                };
            }
            Step::JointEdges(j) => {
                let last = self.count() - 1;
                if answer == last {
                    for w in 1..last {
                        self.path[w * n + j] = self.line[w];
                    }
                    self.changed = true;
                }
                self.step = Step::Joint(j + 1);
            }
            Step::Smooth(v) => {
                if answer == 2 {
                    self.path[v * n..(v + 1) * n].copy_from_slice(&self.to);
                    self.changed = true;
                }
                self.step = Step::Smooth(v);
            }
            Step::Done => unreachable!("answers follow requests"),
        }
    }
}

pub(crate) fn length(path: &[f32], n: usize) -> f32 {
    path.chunks(n)
        .zip(path.chunks(n).skip(1))
        .map(|(a, b)| rrt::distance(a, b))
        .sum()
}

/// The point `along` the path (by joint-space distance), into `out`.
pub(crate) fn locate(path: &[f32], n: usize, along: f32, out: &mut [f32]) {
    let mut walked = 0.0;
    let edges = path.len() / n - 1;
    for e in 0..edges {
        let (a, b) = (&path[e * n..(e + 1) * n], &path[(e + 1) * n..(e + 2) * n]);
        let d = rrt::distance(a, b);
        if walked + d >= along || e + 1 == edges {
            let t = if d > 0.0 {
                ((along - walked) / d).clamp(0.0, 1.0)
            } else {
                0.0
            };
            for ((o, x), y) in out.iter_mut().zip(a).zip(b) {
                *o = x + (y - x) * t;
            }
            return;
        }
        walked += d;
    }
    unreachable!("paths have at least one edge")
}

#[cfg(test)]
mod tests {
    use glam::{Quat, Vec3};

    use super::*;
    use crate::device::{CollisionWeights, Device, Worlds};
    use crate::edges::Deferred;
    use crate::rng::Rng;
    use crate::robot::{Robot, RobotOptions};
    use crate::rrt::{RrtOptions, RrtProblem};
    use crate::trajopt::{PlanOptions, PlanProblem};
    use crate::types::{Hand, Pose, WorldId};
    use crate::world::{Obstacle, Shape, World};

    fn ur5e() -> Robot {
        let ur5e = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/ur5e/ur_description/urdf/ur5e.urdf"
        );
        Robot::load(ur5e, &RobotOptions::default()).unwrap()
    }

    /// Shortens and smooths each path (`[k, dof]` waypoints in world `world[i]`) in place, on
    /// `device`'s threads as `plan` runs it.
    fn shortcut(
        device: &Device,
        worlds: &Worlds,
        world: &[usize],
        paths: &mut [Vec<f32>],
        o: &ShortcutOptions,
    ) {
        let n = device.robot().dof();
        let mut searches: Vec<_> = paths
            .iter_mut()
            .zip(world)
            .map(|(path, &world)| {
                let path = std::mem::take(path);
                Deferred::new(None, move || Simplify::new(world, n, path, o, None, None))
            })
            .collect();
        let mut running: Vec<&mut dyn Search> =
            searches.iter_mut().map(|s| s as &mut dyn Search).collect();
        device.search(worlds, &mut running, None).unwrap();
        for (path, s) in paths.iter_mut().zip(searches) {
            *path = s.into_inner().into_paths().0;
        }
    }

    /// Every edge of every path sampled at `resolution` on the CPU: the worst clearance.
    fn worst_clearance(
        cpu: &Device,
        worlds: &Worlds,
        paths: &[(usize, &[f32])],
        resolution: f32,
    ) -> f32 {
        let n = cpu.robot().dof();
        let (mut q, mut item_world) = (vec![], vec![]);
        for &(world, path) in paths {
            for (a, b) in path.chunks(n).zip(path.chunks(n).skip(1)) {
                let count = (rrt::distance(a, b) / resolution).ceil().max(1.0) as usize;
                for k in 0..=count {
                    let t = k as f32 / count as f32;
                    q.extend(a.iter().zip(b).map(|(x, y)| x + (y - x) * t));
                    item_world.push(WorldId(world));
                }
            }
        }
        let e = cpu
            .evaluate(worlds, &item_world, &q, &CollisionWeights::NONE)
            .unwrap();
        e.world_clearance
            .iter()
            .chain(&e.self_clearance)
            .fold(f32::INFINITY, |m, &v| m.min(v))
    }

    /// The UR5e's far reaches: from its default pose to goals over 4 rad away with its upper arm
    /// raised, collision-free, in four worlds of a table under it and three posts within its reach.
    fn far_reaches(robot: &Robot, cpu: &Device, count: usize) -> (Worlds, Vec<RrtProblem>) {
        let mut rng = Rng::new(14);
        let free = |world: &World, q: &[f32]| {
            let worlds = cpu.upload(std::slice::from_ref(world)).unwrap();
            let e = cpu.evaluate(&worlds, &[WorldId(0)], q, &CollisionWeights::NONE);
            e.unwrap().collision_free(0)
        };
        let table = Obstacle::cuboid(Vec3::new(0.0, 0.0, -0.06), Vec3::new(2.0, 2.0, 0.04));
        let table = World::new(vec![table]);
        assert!(free(&table, robot.default_q()), "the table is clear");
        let mut scene = vec![];
        while scene.len() < 4 {
            let mut world = table.clone();
            while world.iter().count() < 4 {
                let (angle, radius) = (rng.range(-3.1, 3.1), rng.range(0.35, 0.7));
                let mut posted = world.clone();
                posted.add(Obstacle::new(
                    Shape::Cuboid {
                        half_extents: Vec3::new(0.05, 0.05, 0.25),
                    },
                    Pose::new(
                        Vec3::new(radius * angle.cos(), radius * angle.sin(), 0.23),
                        Quat::from_rotation_z(rng.range(0.0, 3.1)),
                    ),
                ));
                if free(&posted, robot.default_q()) {
                    world = posted;
                }
            }
            scene.push(world);
        }
        let worlds = cpu.upload(&scene).unwrap();
        let mut problems = vec![];
        while problems.len() < count {
            let world = problems.len() % 4;
            let mut goal: Vec<f32> = (0..robot.dof())
                .map(|j| rng.range(robot.lower()[j], robot.upper()[j]))
                .collect();
            goal[1] = rng.range(-3.0, -0.1);
            let e = cpu.evaluate(&worlds, &[WorldId(world)], &goal, &CollisionWeights::NONE);
            if rrt::distance(&goal, robot.default_q()) > 4.0 && e.unwrap().collision_free(0) {
                problems.push(RrtProblem {
                    world,
                    start: robot.default_q().to_vec(),
                    goals: vec![goal],
                    hold: vec![],
                    constraints: vec![],
                });
            }
        }
        (worlds, problems)
    }

    /// The search's paths go from the start to the goal, clear under a check four times denser
    /// than its own, with edges no longer than its range but on a straight or bent line;
    /// shortcutting them never lengthens one or moves its ends, its new edges pass the same check,
    /// and it brings them near the straight lines; and `plan`, whose search keeps a clearance
    /// first, plans every problem this search reaches.
    #[test]
    fn searched_paths_keep_clear_shorten_and_are_planned() {
        let robot = ur5e();
        let cpu = Device::cpu(&robot).unwrap();
        let n = robot.dof();
        let (worlds, problems) = far_reaches(&robot, &cpu, 12);
        let o = RrtOptions::default();
        let found = rrt::connect(&cpu, &worlds, &problems, &o);
        let (mut reached, mut world, mut raw) = (vec![], vec![], vec![]);
        for (i, (p, path)) in problems.iter().zip(found).enumerate() {
            let Some(path) = path else { continue };
            assert!(
                path[..n] == p.start[..] && path[path.len() - n..] == p.goals[0][..],
                "wrong ends"
            );
            let edges = path.chunks(n).zip(path.chunks(n).skip(1));
            let longest = edges.map(|(a, b)| rrt::distance(a, b)).fold(0.0, f32::max);
            // Only a straight line from start to goal, or one bent through a via point or two, may
            // have edges longer than the range.
            assert!(
                path.len() <= 4 * n || longest <= o.range * 1.0001,
                "an edge of {longest}"
            );
            reached.push(i);
            world.push(p.world);
            raw.push(path);
        }
        assert!(raw.len() >= 10, "found only {} of 12 paths", raw.len());
        let searched: Vec<(usize, &[f32])> = world
            .iter()
            .copied()
            .zip(raw.iter().map(|p| &p[..]))
            .collect();
        let worst = worst_clearance(&cpu, &worlds, &searched, o.resolution / 4.0);
        assert!(worst > -1e-3, "a searched edge penetrates by {worst}");

        let o = ShortcutOptions::default();
        let mut short = raw.clone();
        shortcut(&cpu, &worlds, &world, &mut short, &o);
        let (mut before, mut after) = (0.0, 0.0);
        for (a, b) in raw.iter().zip(&short) {
            assert!(
                length(b, n) <= length(a, n),
                "shortcutting lengthened a path: {} > {}",
                length(b, n),
                length(a, n)
            );
            assert!(
                a[..n] == b[..n] && a[a.len() - n..] == b[b.len() - n..],
                "shortcutting moved an end"
            );
            (before, after) = (before + length(a, n), after + length(b, n));
        }
        let straight: f32 = raw
            .iter()
            .map(|p| rrt::distance(&p[..n], &p[p.len() - n..]))
            .sum();
        // Straight lines from start to goal bound the length from below.
        assert!(
            after < before && after < 1.1 * straight,
            "shortcutting barely helped: {before} -> {after}, {straight} straight"
        );
        let shortened: Vec<(usize, &[f32])> = world
            .iter()
            .copied()
            .zip(short.iter().map(|p| &p[..]))
            .collect();
        let worst = worst_clearance(&cpu, &worlds, &shortened, o.resolution / 4.0);
        assert!(worst > -1e-3, "a shortcut penetrates by {worst}");

        let planning: Vec<PlanProblem> = problems
            .iter()
            .map(|p| PlanProblem {
                world: WorldId(p.world),
                ..PlanProblem::new(p.start.clone(), p.goals[0].clone())
            })
            .collect();
        let planned = crate::plan(&cpu, &worlds, &planning, &PlanOptions::default()).unwrap();
        for i in reached {
            assert!(
                planned.at(i).is_ok(),
                "problem {i} is searched and not planned: {:?}",
                planned.at(i)
            );
        }
    }

    /// Shortcuts between whole configurations keep a joint that swings out and back on a detour;
    /// straightening each joint in turn removes it.
    #[test]
    fn shortcutting_straightens_a_joint_that_swings_back() {
        let robot = ur5e();
        let cpu = Device::cpu(&robot).unwrap();
        let n = robot.dof();
        let start = robot.default_q().to_vec();
        let mut goal = start.clone();
        goal[0] += 2.0;
        goal[2] -= 0.8;
        // A small ball where the hand passes halfway along the straight line, and a detour over it
        // on which the wrist turns 1.5 rad out and back.
        let middle: Vec<f32> = start
            .iter()
            .zip(&goal)
            .map(|(a, b)| 0.5 * (a + b))
            .collect();
        let ball = Obstacle::sphere(robot.ee_pose(&middle, Hand(0)).position, 0.02);
        let worlds = cpu.upload(&[World::new(vec![ball])]).unwrap();
        let mut over = middle.clone();
        over[1] -= 0.4;
        over[n - 1] += 1.5;
        let detour = [start, over, goal].concat();
        let o = ShortcutOptions {
            straighten: true,
            ..Default::default()
        };
        let blocked = cpu
            .evaluate(&worlds, &[WorldId(0)], &middle, &CollisionWeights::NONE)
            .unwrap();
        assert!(!blocked.collision_free(0), "the straight line must collide");
        assert!(
            worst_clearance(&cpu, &worlds, &[(0, &detour)], o.resolution / 4.0) > o.clearance,
            "the detour must be clear"
        );
        let mut paths = vec![detour];
        shortcut(&cpu, &worlds, &[0], &mut paths, &o);
        let wrist: f32 = paths[0]
            .chunks(n)
            .zip(paths[0].chunks(n).skip(1))
            .map(|(a, b)| (b[n - 1] - a[n - 1]).abs())
            .sum();
        // None; 0.84 rad without straightening, smoothing alone.
        assert!(
            wrist < 0.1,
            "the wrist turns {wrist} rad, for none from start to goal"
        );
        assert!(
            worst_clearance(&cpu, &worlds, &[(0, &paths[0])], o.resolution / 4.0) > -1e-3,
            "the shortcut path collides"
        );
    }

    /// Smoothing a path where a held joint holds a subnormal (`f32::from_bits(1)`) across three
    /// waypoints must preserve the exact weighted-average arithmetic (rounding to 0.0) so smoothed
    /// waypoints stay bit-identical to an unheld run.
    #[test]
    fn smooth_with_held_subnormal_matches_unheld_bits() {
        let robot = ur5e();
        let cpu = Device::cpu(&robot).unwrap();
        let n = robot.dof();
        let sub = f32::from_bits(1);

        // Two-segment bent path where joint 0 moves enough for smoothing to accept `to`, while
        // held joint 5 carries `f32::from_bits(1)` at every waypoint. Place a small obstacle
        // blocking the direct w0 -> w2 shortcut so Simplify reaches Step::Smooth with w1 intact.
        let mut w0 = vec![0.0; n];
        let mut w1 = vec![0.0; n];
        let mut w2 = vec![0.0; n];
        w0[1] = -1.2;
        w1[1] = -0.2;
        w2[1] = -1.2;
        w0[0] = -0.8;
        w1[0] = 0.0;
        w2[0] = 0.8;
        w0[5] = sub;
        w1[5] = sub;
        w2[5] = sub;

        let mid_straight: Vec<f32> = w0.iter().zip(&w2).map(|(a, b)| 0.5 * (a + b)).collect();
        let tip = robot.ee_pose(&mid_straight, Hand(0)).position;
        let worlds = cpu
            .upload(&[World::new(vec![Obstacle::sphere(tip, 0.03)])])
            .unwrap();
        let path = [w0, w1, w2].concat();
        let o = ShortcutOptions {
            passes: 1,
            clearance: 0.0,
            straighten: false,
            ..Default::default()
        };

        let run_one = |held: Option<Arc<[bool]>>| {
            let mut s = Simplify::new(0, n, path.clone(), &o, None, held);
            cpu.search(&worlds, &mut [&mut s as &mut dyn Search], None)
                .unwrap();
            s.into_paths().0
        };
        let mask: Arc<[bool]> = Arc::from((0..n).map(|j| j == 5).collect::<Vec<_>>());
        let unheld = run_one(None);
        let held = run_one(Some(mask));
        assert!(
            unheld.len() >= 3 * n,
            "obstacle should keep the interior waypoint so Step::Smooth runs"
        );
        assert!(
            unheld.chunks(n).skip(1).any(|w| w[5].to_bits() == 0),
            "unheld smooth must round the subnormal average to 0.0"
        );
        let held_bits: Vec<u32> = held.iter().map(|v| v.to_bits()).collect();
        let unheld_bits: Vec<u32> = unheld.iter().map(|v| v.to_bits()).collect();
        assert_eq!(
            held_bits, unheld_bits,
            "held Simplify must match unheld Simplify bit-for-bit on subnormal held joints"
        );
    }
}
