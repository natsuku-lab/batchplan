//! Who stops where, and in which order: a search over the stops `plan` takes ([`Goal::Stops`]).
//!
//! Every leg an arm could take is planned once. Whether a leg of one arm meets a leg or a resting
//! pose of another is looked up in tables filled once for each pair of arms, so a schedule is
//! scored without calling the planner. A step aside can use one of the arm's tack poses without
//! welding there. Each chain submits its best order to `plan`, and the shortest certified
//! schedule is kept.
//!
//! The proposal mix, temperature schedule and tie-break weights below were used together for
//! the 30 released welding episodes in `docs/benchmarks.md`.
//!
//! Built on the library's public calls only, and on nothing else of the example.

use std::time::Instant;

use anyhow::{Context, Result, ensure};
use batchplan::rng::Rng;
use batchplan::{Device, Goal, Hand, PlanOptions, PlanProblem, Stop, Trajectory, WorldId, Worlds};

/// The 30-episode weld comparison uses 10 Hz tables and continuous final certification.
const TICK: f32 = 0.1;
/// A sampled arrival can round up by one grid interval. Compare the neighboring rows too.
const SLACK: usize = 1;
/// Prefer up to 1 mm of clearance. In an eight-arm weld a pose 0.066 mm from an obstacle
/// prevented certification. Where every pose is closer, use the one with the most room.
const CLEAR: f32 = 0.001;
/// The 30-episode run cooled from 20 ticks to 0.4. A one-tick increase in score is accepted
/// about 8% of the time at the final temperature.
const HEAT: f64 = 20.0;
/// The weld fixtures finish in under 200 ticks. Their annealing scores put deadlocks above
/// that range and missing routes above deadlocks, charging 1,000 ticks per unfinished leg.
const DEADLOCK: f64 = 1e7;

/// A robot's device and the world it works in.
#[derive(Clone, Copy)]
pub struct Scene<'a> {
    pub device: &'a Device,
    pub worlds: &'a Worlds,
    pub world: WorldId,
}

/// What a search runs on.
pub struct Cell<'a> {
    /// Every arm in the scene: legs are planned here and the schedule is certified.
    pub all: Scene<'a>,
    /// Each arm by itself in the scene, for a leg that another arm's start is in the way of.
    pub alone: Vec<Scene<'a>>,
    /// Each two arms that can reach one another, by themselves in any world: the first's index
    /// is the lower. Arms no pair names are never checked against one another here, only by
    /// `plan` in the end.
    pub pairs: Vec<((usize, usize), Scene<'a>)>,
}

/// A place one of the arms must stop at.
pub struct Target {
    /// For each arm, the joint values with which it reaches the target: none where it cannot.
    pub poses: Vec<Vec<Vec<f32>>>,
    /// Seconds the arm rests there.
    pub dwell: f32,
}

/// How long to search.
pub struct Effort {
    /// Whether each arm ends where it started.
    pub home: bool,
    /// Moves tried on the arms' own times, before any arm is in another's way.
    pub moves: usize,
    /// Schedules simulated by each chain.
    pub schedules: usize,
    /// Chains annealed side by side, each on a thread from its own seed.
    pub chains: usize,
    /// The best simulated schedules handed to `plan`, which keeps the shortest it certifies.
    pub certified: usize,
    pub seed: u64,
}

/// The schedule a search found.
pub struct Found {
    /// Each arm's stops for [`Goal::Stops`], every one with its leg.
    pub stops: Vec<Vec<Stop>>,
    /// The targets each arm takes, in its order.
    pub order: Vec<Vec<usize>>,
    /// The whole schedule, as `plan` certified it.
    pub trajectory: Trajectory,
    /// Seconds the tables gave the schedule.
    pub simulated: f32,
    /// Legs planned, and those of them planned for the arm alone.
    pub legs: (usize, usize),
    /// Schedules `plan` certified of those it was handed.
    pub certified: (usize, usize),
    /// Seconds planning the legs, filling the tables, annealing and certifying took.
    pub seconds: [f64; 4],
}

/// The same pose can be a weld on one visit and a zero-dwell wait on another.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Visit {
    Park(usize),
    Tack(usize),
}

impl Visit {
    fn node(self) -> usize {
        match self {
            Self::Park(node) | Self::Tack(node) => node,
        }
    }

    fn dwell(self, arm: &Arm) -> usize {
        match self {
            Self::Park(_) => 0,
            Self::Tack(node) => arm.dwell[node],
        }
    }
}

struct Leg {
    /// Location of the low-to-high samples in the arm's table, including both ends.
    first: usize,
    ticks: usize,
    /// The path `plan` returned, in the arm's joints.
    path: Vec<f32>,
}

struct Arm {
    /// The arm's joints in the whole robot.
    joints: Vec<usize>,
    /// Where the arm rests: its start, then its pose at each target it reaches.
    nodes: Vec<Vec<f32>>,
    /// Each node's target (none for the start) and ticks of dwell, and each target's node.
    target: Vec<usize>,
    dwell: Vec<usize>,
    node: Vec<Option<usize>>,
    rows: Vec<f32>,
    legs: Vec<Leg>,
    /// The leg between two nodes, the lower first: `leg[i * nodes + j]`.
    leg: Vec<Option<usize>>,
}

impl Arm {
    fn leg(&self, i: usize, j: usize) -> Option<usize> {
        self.leg[i.min(j) * self.nodes.len() + i.max(j)]
    }

    fn ticks(&self, i: usize, j: usize) -> Option<usize> {
        let leg = &self.legs[self.leg(i, j)?];
        Some(leg.ticks)
    }

    fn row(&self, from: usize, to: usize, tick: usize) -> usize {
        let leg = &self.legs[self.leg(from, to).expect("a simulated leg")];
        leg.first + if from < to { tick } else { leg.ticks - tick }
    }
}

/// Collision for every pair of sampled configurations. Resting nodes are the first rows.
struct Pair {
    width: usize,
    hits: Vec<bool>,
}

struct Tables {
    arms: Vec<Arm>,
    pairs: Vec<Option<Pair>>,
}

/// One leg of a simulated schedule: the ticks it starts and ends at, and its nodes.
struct Run {
    start: usize,
    end: usize,
    from: usize,
    to: usize,
}

enum Leave {
    Now,
    Later,
    /// Not before this arm moves again: it rests in the way with nothing more simulated.
    After(usize),
}

struct Simulated {
    /// The makespan in ticks, and a hundredth of every arm's end to prefer arms done early.
    cost: f64,
    ticks: usize,
    /// At a deadlock, each arm resting in another's way and where in its sequence it rests.
    stuck: Vec<(usize, usize)>,
}

impl Pair {
    fn collides(&self, a: usize, row: usize, b: usize, col: usize) -> bool {
        self.hits[if a < b {
            row * self.width + col
        } else {
            col * self.width + row
        }]
    }
}

impl Tables {
    fn pair(&self, a: usize, b: usize) -> Option<&Pair> {
        self.pairs[a.min(b) * self.arms.len() + a.max(b)].as_ref()
    }

    /// A move and its arrival must clear everything already accepted, including a longer
    /// motion whose end comes after the new arrival.
    fn leave(&self, runs: &[Vec<Run>], a: usize, i: usize, j: usize, start: usize) -> Leave {
        let arm = &self.arms[a];
        let ticks = arm.ticks(i, j).expect("a simulated leg");
        for (b, other) in runs.iter().enumerate() {
            let Some(pair) = self.pair(a, b) else {
                continue;
            };
            let end = other.last().map_or(0, |r| r.end);
            for k in (0..=ticks.max(end.saturating_sub(start))).rev() {
                let row = arm.row(i, j, k.min(ticks));
                let now = start + k;
                for t in now.saturating_sub(SLACK)..=now + SLACK {
                    let run = other.iter().rev().find(|r| r.start <= t);
                    let col = run.map_or(0, |r| {
                        if t >= r.end {
                            r.to
                        } else {
                            self.arms[b].row(r.from, r.to, t - r.start)
                        }
                    });
                    if pair.collides(a, row, b, col) {
                        return if t >= end {
                            Leave::After(b)
                        } else {
                            Leave::Later
                        };
                    }
                }
            }
        }
        Leave::Now
    }

    /// A sequence with the way home at its end, where the arms end at their starts.
    fn whole(sequence: &[Visit], home: bool) -> Vec<Visit> {
        let mut whole = sequence.to_vec();
        if home && whole.last().is_some_and(|v| v.node() != 0) {
            whole.push(Visit::Park(0));
        }
        whole
    }

    /// The ticks each arm's sequence takes by itself, or the cost of sequences with legs nobody
    /// could plan: above every deadlock's, and less with each leg fewer.
    fn travel(&self, sequences: &[Vec<Visit>]) -> Result<Vec<usize>, f64> {
        let mut travel = Vec::with_capacity(sequences.len());
        let mut missing = 0.0;
        for (arm, sequence) in self.arms.iter().zip(sequences) {
            let mut at = 0;
            let mut ticks = 0;
            for &visit in sequence {
                let node = visit.node();
                match arm.ticks(at, node) {
                    Some(leg) => ticks += leg + visit.dwell(arm),
                    None => missing += 1.0,
                }
                at = node;
            }
            travel.push(ticks);
        }
        if missing > 0.0 {
            return Err(2.0 * DEADLOCK + 1000.0 * missing);
        }
        Ok(travel)
    }

    /// Drops the legs another arm is in the way of wherever it rests, as one planned for the arm
    /// alone can be that crosses the other's base, and the nodes left without a leg.
    fn prune(&mut self) {
        for a in 0..self.arms.len() {
            let nodes = self.arms[a].nodes.len();
            for i in 0..nodes {
                for j in i + 1..nodes {
                    let Some(ticks) = self.arms[a].ticks(i, j) else {
                        continue;
                    };
                    let blocked = |b: usize| {
                        let Some(pair) = self.pair(a, b) else {
                            return false;
                        };
                        (0..self.arms[b].nodes.len()).all(|n| {
                            (0..=ticks).any(|k| {
                                let row = self.arms[a].row(i, j, k);
                                pair.collides(a, row, b, n)
                            })
                        })
                    };
                    if (0..self.arms.len()).any(blocked) {
                        self.arms[a].leg[i * nodes + j] = None;
                    }
                }
            }
            let arm = &mut self.arms[a];
            for node in 1..nodes {
                if (0..nodes).all(|other| arm.leg(node, other).is_none()) {
                    arm.node[arm.target[node]] = None;
                }
            }
        }
    }

    /// The cost with no arm in another's way: the least any schedule of these sequences takes.
    fn unhindered(&self, sequences: &[Vec<Visit>], home: bool) -> f64 {
        let whole: Vec<_> = sequences.iter().map(|s| Self::whole(s, home)).collect();
        self.travel(&whole)
            .map_or_else(|cost| cost, |travel| cost(&travel))
    }

    /// The schedule as `plan` times stops: each arm rests at a node for its dwell and leaves at
    /// the first tick its next leg meets nothing simulated so far, the arm with the most time
    /// left first.
    fn simulate(&self, sequences: &[Vec<Visit>], home: bool) -> Simulated {
        let arms = self.arms.len();
        let whole: Vec<_> = sequences.iter().map(|s| Self::whole(s, home)).collect();
        let dead = |cost, stuck| Simulated {
            cost,
            ticks: 0,
            stuck,
        };
        let mut left = match self.travel(&whole) {
            Ok(travel) => travel,
            Err(cost) => return dead(cost, vec![]),
        };
        let mut ready = vec![0; arms];
        let mut waits: Vec<Option<(usize, usize)>> = vec![None; arms];
        let mut runs: Vec<Vec<Run>> = (0..arms).map(|_| Vec::new()).collect();
        let mut legs: usize = whole.iter().map(Vec::len).sum();
        let mut now = 0;
        while legs > 0 {
            let mut order: Vec<_> = (0..arms)
                .filter(|&a| runs[a].len() < whole[a].len() && ready[a] <= now)
                .collect();
            order.sort_by_key(|&a| std::cmp::Reverse(left[a]));
            let mut moved = false;
            for a in order {
                // Still behind an arm that has not moved since: nothing to ask again.
                if waits[a].is_some_and(|(b, legs)| runs[b].len() == legs) {
                    continue;
                }
                let from = runs[a].last().map_or(0, |run| run.to);
                let visit = whole[a][runs[a].len()];
                let to = visit.node();
                let leave = self.leave(&runs, a, from, to, now);
                waits[a] = match leave {
                    Leave::After(b) => Some((b, runs[b].len())),
                    Leave::Now | Leave::Later => None,
                };
                if matches!(leave, Leave::Now) {
                    let ticks = self.arms[a].ticks(from, to).expect("a simulated leg");
                    let rest = ticks + visit.dwell(&self.arms[a]);
                    runs[a].push(Run {
                        start: now,
                        end: now + ticks,
                        from,
                        to,
                    });
                    left[a] -= rest;
                    ready[a] = now + rest;
                    legs -= 1;
                    moved = true;
                }
            }
            if !moved && ready.iter().all(|&tick| tick <= now) {
                // Every arm rests and none may leave: each waits for one that never moves.
                let mut stuck = Vec::new();
                for (b, _) in waits.iter().flatten() {
                    if !runs[*b].is_empty() && !stuck.contains(&(*b, runs[*b].len())) {
                        stuck.push((*b, runs[*b].len()));
                    }
                }
                #[expect(clippy::cast_precision_loss, reason = "a few hundred legs at most")]
                return dead(DEADLOCK + 1000.0 * legs as f64, stuck);
            }
            now += 1;
        }
        Simulated {
            cost: cost(&ready),
            ticks: ready.iter().copied().max().unwrap_or(0),
            stuck: vec![],
        }
    }

    /// One change to the sequences: a stop moved within its arm's or to another arm that reaches
    /// its target, a run of stops reversed, or a zero-dwell visit to step out of another arm's way
    /// added or taken out.
    fn change(
        &self,
        sequences: &mut [Vec<Visit>],
        rng: &mut Rng,
        aside: f32,
        stuck: &[(usize, usize)],
    ) {
        let below = |rng: &mut Rng, n: usize| {
            usize::try_from(rng.next_u64() % n as u64).expect("below a usize")
        };
        let fits = |sequence: &[Visit], at: usize| {
            at > 0
                && matches!(sequence[at - 1], Visit::Tack(_))
                && !matches!(sequence.get(at), Some(Visit::Park(_)))
        };
        // Compare travel to the wait and on to the next tack, or just to the wait at the end
        // of a sequence. Simulation includes the return when the cell requires it.
        let park = |a: usize, at: usize, rng: &mut Rng| {
            let arm = &self.arms[a];
            let from = sequences[a][at - 1].node();
            let next = sequences[a].get(at).map(|v| v.node());
            let via = |node| {
                Some(arm.ticks(from, node)? + next.map_or(Some(0), |to| arm.ticks(node, to))?)
            };
            let node = below(rng, arm.nodes.len());
            if via(node).is_some_and(|ticks| via(0).is_none_or(|home| ticks < home)) {
                Visit::Park(node)
            } else {
                Visit::Park(0)
            }
        };
        // Half the time after a deadlock, an arm that rested in another's way steps aside.
        if !stuck.is_empty() && rng.uniform() < 0.5 {
            let (arm, at) = stuck[below(rng, stuck.len())];
            if at <= sequences[arm].len() && fits(&sequences[arm], at) {
                let wait = park(arm, at, rng);
                sequences[arm].insert(at, wait);
                return;
            }
        }
        loop {
            let a = below(rng, sequences.len());
            let stops = sequences[a].len();
            if stops == 0 {
                continue;
            }
            if rng.uniform() < aside {
                let at = 1 + below(rng, stops);
                if fits(&sequences[a], at) {
                    let wait = park(a, at, rng);
                    sequences[a].insert(at, wait);
                    return;
                }
                continue;
            }
            if rng.uniform() < 0.2 && stops > 2 {
                let first = below(rng, stops - 1);
                let last = first + 1 + below(rng, stops - first - 1);
                sequences[a][first..=last].reverse();
                return;
            }
            let at = below(rng, stops);
            let Visit::Tack(node) = sequences[a].remove(at) else {
                return;
            };
            let target = self.arms[a].target[node];
            let b = if rng.uniform() < 0.5 {
                a
            } else {
                let reach: Vec<_> = (0..sequences.len())
                    .filter(|&b| self.arms[b].node[target].is_some())
                    .collect();
                reach[below(rng, reach.len())]
            };
            let to = below(rng, sequences[b].len() + 1);
            let node = self.arms[b].node[target].expect("an arm that reaches the target");
            sequences[b].insert(to, Visit::Tack(node));
            return;
        }
    }
}

/// The makespan in ticks, and a hundredth of every arm's end.
fn cost(ends: &[usize]) -> f64 {
    let makespan = ends.iter().copied().max().unwrap_or(0);
    let all: usize = ends.iter().sum();
    #[expect(
        clippy::cast_precision_loss,
        reason = "ticks of a schedule, a few thousand"
    )]
    let cost = makespan as f64 + 0.01 * all as f64;
    cost
}

/// The temperature a fraction of the way through an annealing.
fn heat(fraction: f64) -> f64 {
    HEAT * 0.02_f64.powf(fraction)
}

/// Whether annealing takes a change from one cost to another at a temperature.
fn taken(rng: &mut Rng, from: f64, to: f64, heat: f64) -> bool {
    to < from || f64::from(rng.uniform()) < ((from - to) / heat).exp()
}

fn largest(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
}

/// The joint values with which each arm reaches each target: `poses[target][arm]`.
type Poses = Vec<Vec<Vec<Vec<f32>>>>;

/// Each arm's nodes: its start, then one pose for each target it reaches.
fn nodes(cell: &Cell, start: &[f32], targets: &[Target], poses: &Poses) -> Result<Vec<Arm>> {
    let robot = cell.all.device.robot();
    let mut arms = Vec::with_capacity(robot.hands());
    for (a, &alone) in cell.alone.iter().enumerate() {
        let joints = robot.hand_joints(Hand(a));
        let own: Vec<f32> = joints.iter().map(|&j| start[j]).collect();
        let mut arm = Arm {
            joints,
            nodes: vec![own],
            target: vec![usize::MAX],
            dwell: vec![0],
            node: vec![None; targets.len()],
            rows: vec![],
            legs: vec![],
            leg: vec![],
        };
        let mut kept_poses = Vec::with_capacity(targets.len());
        for (t, target) in targets.iter().enumerate() {
            let all = &poses[t][a];
            if all.is_empty() {
                kept_poses.push(vec![]);
                continue;
            }
            ensure!(
                all.iter()
                    .all(|q| q.len() == arm.joints.len() && q.iter().all(|v| v.is_finite())),
                "target {t} needs finite poses for the joints of arm {a}"
            );
            let flat: Vec<f32> = all.iter().flatten().copied().collect();
            let worlds = vec![alone.world; all.len()];
            let gaps = alone.device.clearance(alone.worlds, &worlds, &flat, &[])?;
            let gaps: Vec<_> = gaps
                .iter()
                .map(|g| g.world.min(g.self_collision).min(CLEAR))
                .collect();
            let best = gaps.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let kept: Vec<_> = all
                .iter()
                .zip(gaps)
                .filter_map(|(q, g)| (g == best).then_some(q))
                .collect();
            // The pose nearest the start first.
            let first = kept
                .iter()
                .min_by(|x, y| largest(x, &arm.nodes[0]).total_cmp(&largest(y, &arm.nodes[0])))
                .expect("a target the arm reaches");
            arm.node[t] = Some(arm.nodes.len());
            arm.nodes.push((*first).clone());
            arm.target.push(t);
            // Whole ticks, a dwell of whole ticks being itself whatever its last bit.
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "a dwell is checked finite and not negative"
            )]
            arm.dwell.push((target.dwell / TICK).ceil() as usize);
            kept_poses.push(kept);
        }
        // Two coordinate-descent passes over the poses in the 30-episode weld comparison.
        for _ in 0..2 {
            for i in 1..arm.nodes.len() {
                let far = |q: &Vec<f32>| -> f32 {
                    let others = (0..arm.nodes.len()).filter(|&o| o != i);
                    others.map(|o| largest(q, &arm.nodes[o])).sum()
                };
                let best = kept_poses[arm.target[i]]
                    .iter()
                    .min_by(|x, y| far(x).total_cmp(&far(y)))
                    .expect("a target the arm reaches");
                arm.nodes[i].clone_from(best);
            }
        }
        arms.push(arm);
    }
    for t in 0..targets.len() {
        ensure!(
            arms.iter().any(|arm| arm.node[t].is_some()),
            "no arm reaches target {t}"
        );
    }
    Ok(arms)
}

fn fixed(scene: Scene, start: &[f32], joints: &[usize], from: &[f32], to: &[f32]) -> PlanProblem {
    let whole = |values: &[f32]| {
        let mut q = start.to_vec();
        for (&j, &v) in joints.iter().zip(values) {
            q[j] = v;
        }
        q
    };
    PlanProblem {
        world: scene.world,
        hold: (0..start.len()).filter(|j| !joints.contains(j)).collect(),
        ..PlanProblem::new(whole(from), whole(to))
    }
}

/// Keeps, of the poses of targets whose one pose an arm could not leave or reach past the others,
/// those with a path from the start among the other arms at theirs.
fn within_reach(
    cell: &Cell,
    start: &[f32],
    lost: &[usize],
    poses: &mut Poses,
    options: &PlanOptions,
) -> Result<()> {
    let all = cell.all;
    let robot = all.device.robot();
    let mut problems = Vec::new();
    for &t in lost {
        for (a, own) in poses[t].iter().enumerate() {
            let joints = robot.hand_joints(Hand(a));
            let from: Vec<_> = joints.iter().map(|&j| start[j]).collect();
            problems.extend(
                own.iter()
                    .map(|pose| fixed(all, start, &joints, &from, pose)),
            );
        }
    }
    let planned = batchplan::plan(all.device, all.worlds, &problems, options)?;
    let mut answers = planned.iter();
    for &t in lost {
        for own in &mut poses[t] {
            own.retain(|_| answers.next().is_some_and(|answer| answer.is_ok()));
        }
        ensure!(
            poses[t].iter().any(|own| !own.is_empty()),
            "no arm reaches target {t} past the other arms"
        );
    }
    Ok(())
}

/// Plans every leg once, each arm between each two of its nodes: with the other arms at their
/// starts where such a path exists, so that few legs wait for an arm to leave, and for the arm
/// alone where another's start is in the way, which the schedule then has leave first. Returns
/// how many legs it planned, and how many of them alone.
fn legs(
    cell: &Cell,
    start: &[f32],
    arms: &mut [Arm],
    options: &PlanOptions,
) -> Result<(usize, usize)> {
    let all = cell.all;
    let n = all.device.robot().dof();
    let mut edges = Vec::new();
    let mut problems = Vec::new();
    for arm in arms.iter() {
        let pairs: Vec<_> = (0..arm.nodes.len())
            .flat_map(|i| (i + 1..arm.nodes.len()).map(move |j| (i, j)))
            .collect();
        problems.extend(
            pairs
                .iter()
                .map(|&(i, j)| fixed(all, start, &arm.joints, &arm.nodes[i], &arm.nodes[j])),
        );
        edges.push(pairs);
    }
    let planned = batchplan::plan(all.device, all.worlds, &problems, options)?;
    let mut answers = planned.iter();
    let (mut count, mut lone) = (0, 0);
    for ((arm, edges), alone) in arms.iter_mut().zip(edges).zip(&cell.alone) {
        let mut paths: Vec<_> = answers
            .by_ref()
            .take(edges.len())
            .map(|answer| {
                answer.ok().map(|plan| {
                    plan.path
                        .chunks_exact(n)
                        .flat_map(|q| arm.joints.iter().map(|&j| q[j]))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        let missing: Vec<_> = paths
            .iter()
            .enumerate()
            .filter_map(|(k, p)| p.is_none().then_some(k))
            .collect();
        let problems: Vec<_> = missing
            .iter()
            .map(|&k| {
                let (i, j) = edges[k];
                PlanProblem {
                    world: alone.world,
                    ..PlanProblem::new(&arm.nodes[i][..], &arm.nodes[j][..])
                }
            })
            .collect();
        let fallback = batchplan::plan(alone.device, alone.worlds, &problems, options)?;
        for (&k, answer) in missing.iter().zip(fallback.iter()) {
            paths[k] = answer.ok().map(|p| p.path.to_vec());
        }
        let mut requests = Vec::new();
        let mut routed = Vec::new();
        for (k, ((i, j), path)) in edges.into_iter().zip(paths).enumerate() {
            let Some(path) = path else { continue };
            // Joint goals may take another turn. Route that stop to its exact turn before
            // reusing the leg in either direction.
            let exact = path.ends_with(&arm.nodes[j]);
            let stop = Stop {
                joints: arm.nodes[j].clone(),
                dwell: 0.0,
                path: exact.then(|| path.clone()),
            };
            requests.push(PlanProblem {
                world: alone.world,
                ..PlanProblem::new(&arm.nodes[i][..], Goal::Stops(vec![vec![stop]]))
            });
            routed.push((
                i,
                j,
                exact.then_some(path),
                !exact || missing.binary_search(&k).is_ok(),
            ));
        }
        let timed = batchplan::plan(alone.device, alone.worlds, &requests, options)?;
        arm.rows = arm.nodes.concat();
        arm.leg = vec![None; arm.nodes.len().pow(2)];
        for ((i, j, path, solo), answer) in routed.into_iter().zip(timed.iter()) {
            let Some(t) = answer.ok().and_then(|p| p.trajectory) else {
                continue;
            };
            let path = path.unwrap_or_else(|| t.control_points.clone());
            let rows = t.sample(1.0 / TICK)?.positions;
            let first = arm.rows.len() / arm.joints.len();
            let ticks = rows.len() / arm.joints.len() - 1;
            arm.rows.extend(rows);
            arm.leg[i * arm.nodes.len() + j] = Some(arm.legs.len());
            arm.legs.push(Leg { first, ticks, path });
            count += 1;
            lone += usize::from(solo);
        }
    }
    Ok((count, lone))
}

/// Fills the tables of every pair of arms: each leg of one against each node and each leg of the
/// other, tick by tick, a million configurations of the two a call.
fn tables(cell: &Cell, arms: Vec<Arm>) -> Result<Tables> {
    let mut pairs: Vec<_> = (0..arms.len().pow(2)).map(|_| None).collect();
    for &((a, b), two) in &cell.pairs {
        ensure!(a < b && b < arms.len(), "a pair of arms {a} and {b}");
        let robot = two.device.robot();
        ensure!(
            robot.hands() == 2,
            "the pair {a} and {b} must have two hands"
        );
        let (ja, jb) = (robot.hand_joints(Hand(0)), robot.hand_joints(Hand(1)));
        ensure!(
            ja.len() == arms[a].joints.len() && jb.len() == arms[b].joints.len(),
            "the joints of pair {a} and {b} must match the arms"
        );
        let width = arms[b].rows.len() / jb.len();
        let count = arms[a].rows.len() / ja.len() * width;
        let mut hits = Vec::with_capacity(count);
        // Up to 56 MB of joint values for two seven-joint arms. One row per call spent
        // 7.7 s building the eight-arm tables on the Ryzen AI Max+ 395.
        for first in (0..count).step_by(1_000_000) {
            let size = (count - first).min(1_000_000);
            let mut q = robot.default_q().repeat(size);
            for (i, row) in q.chunks_exact_mut(robot.dof()).enumerate() {
                let x = (first + i) / width * ja.len();
                let y = (first + i) % width * jb.len();
                for (&j, &v) in ja
                    .iter()
                    .zip(&arms[a].rows[x..])
                    .chain(jb.iter().zip(&arms[b].rows[y..]))
                {
                    row[j] = v;
                }
            }
            let gaps = two
                .device
                .clearance(two.worlds, &vec![two.world; size], &q, &[])?;
            hits.extend(gaps.iter().map(|g| g.self_collision < 0.0));
        }
        pairs[a * arms.len() + b] = Some(Pair { width, hits });
    }
    Ok(Tables { arms, pairs })
}

/// A chain optimizes travel alone first, then each independent restart accounts for collisions.
fn walk(
    tables: &Tables,
    mut now: Vec<Vec<Visit>>,
    steps: usize,
    home: bool,
    seed: u64,
    simulate: bool,
) -> (f64, Vec<Vec<Visit>>) {
    let score = |s: &[Vec<Visit>]| {
        if simulate {
            let run = tables.simulate(s, home);
            (run.cost, run.stuck)
        } else {
            (tables.unhindered(s, home), vec![])
        }
    };
    let (mut cost, mut stuck) = score(&now);
    let mut best = (cost, now.clone());
    let mut rng = Rng::new(seed);
    // Five percent step-aside proposals in the 30-episode weld comparison.
    let aside = if simulate { 0.05 } else { 0.0 };
    for step in 0..steps {
        #[expect(clippy::cast_precision_loss, reason = "a share of the trial moves")]
        let heat = heat(step as f64 / steps as f64);
        let mut next = now.clone();
        tables.change(&mut next, &mut rng, aside, &stuck);
        let (to, waits) = score(&next);
        if taken(&mut rng, cost, to, heat) {
            (now, cost, stuck) = (next, to, waits);
            if cost < best.0 {
                best = (cost, now.clone());
            }
        }
    }
    best
}

/// Keep each chain's best candidate so one chain's near-identical schedules cannot fill the batch.
fn anneal(tables: &Tables, from: &[Vec<Visit>], effort: &Effort) -> Vec<(f64, Vec<Vec<Visit>>)> {
    let chain = |seed| {
        walk(
            tables,
            from.to_vec(),
            effort.schedules,
            effort.home,
            seed,
            /* simulate */ true,
        )
    };
    // Each chain's seed, the chains of one search apart and those of the next seed elsewhere.
    let seed = |k: usize| (effort.seed.wrapping_add(k as u64)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    std::thread::scope(|scope| {
        #[expect(
            clippy::needless_collect,
            reason = "every chain starts before one is waited for"
        )]
        let chains: Vec<_> = (0..effort.chains)
            .map(|k| scope.spawn(move || chain(seed(k))))
            .collect();
        let found = chains
            .into_iter()
            .map(|chain| chain.join().expect("a chain that ran"));
        found.collect()
    })
}

/// A schedule as stops for `plan`, each with its leg.
fn stops(
    tables: &Tables,
    targets: &[Target],
    sequences: &[Vec<Visit>],
    home: bool,
) -> Vec<Vec<Stop>> {
    let route = |(arm, sequence): (&Arm, &Vec<Visit>)| {
        let mut at = 0;
        let stop = |&visit: &Visit| {
            let node = visit.node();
            let leg = &arm.legs[arm.leg(at, node).expect("a simulated leg")];
            let rows = leg.path.chunks_exact(arm.joints.len());
            let path: Vec<f32> = if at < node {
                leg.path.clone()
            } else {
                rows.rev().flatten().copied().collect()
            };
            at = node;
            Stop {
                joints: arm.nodes[node].clone(),
                dwell: match visit {
                    Visit::Park(_) => 0.0,
                    Visit::Tack(node) => targets[arm.target[node]].dwell,
                },
                path: Some(path),
            }
        };
        Tables::whole(sequence, home).iter().map(stop).collect()
    };
    tables.arms.iter().zip(sequences).map(route).collect()
}

/// Searches who stops at which target, and in which order, from `start` (the whole robot, at
/// rest), and returns the shortest schedule `plan` certified.
pub fn search(
    cell: &Cell,
    start: &[f32],
    targets: &[Target],
    options: &PlanOptions,
    effort: &Effort,
) -> Result<Found> {
    ensure!(!targets.is_empty(), "no targets");
    ensure!(
        effort.chains > 0 && effort.certified > 0,
        "the search needs a chain and a candidate to certify"
    );
    let robot = cell.all.device.robot();
    ensure!(
        cell.alone.len() == robot.hands() && start.len() == robot.dof(),
        "the start and arm scenes must match the assembled robot"
    );
    for (t, target) in targets.iter().enumerate() {
        ensure!(
            target.poses.len() == robot.hands() && target.dwell.is_finite() && target.dwell >= 0.0,
            "target {t} needs poses per arm and a finite nonnegative dwell"
        );
    }
    let mut seconds = [0.0; 4];
    let mut poses: Poses = targets.iter().map(|t| t.poses.clone()).collect();
    let mut again = false;
    let (tables, planned) = loop {
        let clock = Instant::now();
        let mut arms = nodes(cell, start, targets, &poses)?;
        let planned = legs(cell, start, &mut arms, options)?;
        seconds[0] += clock.elapsed().as_secs_f64();
        let clock = Instant::now();
        let mut tables = tables(cell, arms)?;
        tables.prune();
        seconds[1] += clock.elapsed().as_secs_f64();
        let reached = |t: &usize| tables.arms.iter().any(|arm| arm.node[*t].is_some());
        let lost: Vec<usize> = (0..targets.len()).filter(|t| !reached(t)).collect();
        if lost.is_empty() {
            break (tables, planned);
        }
        ensure!(
            !again,
            "no arm reaches target {} past the other arms",
            lost[0]
        );
        again = true;
        within_reach(cell, start, &lost, &mut poses, options)?;
    };

    // From each target at the arm with the fewest so far: first on the arms' own times, which a
    // lookup answers, then on simulated schedules.
    let clock = Instant::now();
    let mut now: Vec<Vec<Visit>> = vec![vec![]; tables.arms.len()];
    for t in 0..targets.len() {
        let reach = (0..now.len()).filter(|&a| tables.arms[a].node[t].is_some());
        let a = reach
            .min_by_key(|&a| now[a].len())
            .expect("an arm that reaches the target");
        now[a].push(Visit::Tack(
            tables.arms[a].node[t].expect("an arm that reaches the target"),
        ));
    }
    let best = walk(
        &tables,
        now,
        effort.moves,
        effort.home,
        effort.seed,
        /* simulate */ false,
    );
    let mut found = anneal(&tables, &best.1, effort);
    found.retain(|(cost, _)| *cost < DEADLOCK);
    found.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    found.dedup_by(|a, b| a.1 == b.1);
    found.truncate(effort.certified);
    seconds[2] = clock.elapsed().as_secs_f64();
    ensure!(
        !found.is_empty(),
        "every schedule simulated ends with arms in one another's way"
    );

    let clock = Instant::now();
    let all = cell.all;
    let routes: Vec<_> = found
        .iter()
        .map(|(_, s)| stops(&tables, targets, s, effort.home))
        .collect();
    let problem = |stops: &Vec<Vec<Stop>>| PlanProblem {
        world: all.world,
        ..PlanProblem::new(start, Goal::Stops(stops.clone()))
    };
    let problems: Vec<_> = routes.iter().map(problem).collect();
    let certified = batchplan::plan(all.device, all.worlds, &problems, options)?;
    seconds[3] = clock.elapsed().as_secs_f64();
    let timed = |k: usize| certified.at(k).ok().and_then(|planned| planned.trajectory);
    let shortest = (0..found.len())
        .filter_map(|k| Some((k, timed(k)?)))
        .min_by(|a, b| a.1.duration().total_cmp(&b.1.duration()));
    let count = (0..found.len()).filter(|&k| timed(k).is_some()).count();
    let (k, trajectory) = shortest.with_context(|| {
        let why = certified
            .at(0)
            .err()
            .map(ToString::to_string)
            .unwrap_or_default();
        format!("plan certified none of {} schedules: {why}", found.len())
    })?;
    let order = |(arm, sequence): (&Arm, &Vec<Visit>)| -> Vec<usize> {
        sequence
            .iter()
            .filter_map(|visit| match *visit {
                Visit::Park(_) => None,
                Visit::Tack(node) => Some(arm.target[node]),
            })
            .collect()
    };
    #[expect(
        clippy::cast_precision_loss,
        reason = "ticks of a schedule, a few thousand"
    )]
    let simulated = tables.simulate(&found[k].1, effort.home).ticks as f32 * TICK;
    Ok(Found {
        order: tables.arms.iter().zip(&found[k].1).map(order).collect(),
        stops: routes.into_iter().nth(k).expect("the schedule chosen"),
        trajectory: trajectory.clone(),
        simulated,
        legs: planned,
        certified: (count, found.len()),
        seconds,
    })
}
