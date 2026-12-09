//! Who stops where, and in which order: a search over the stops `plan` takes ([`Goal::Stops`]).
//!
//! Every leg an arm could take is planned once. Whether a leg of one arm meets a leg or a resting
//! pose of another is looked up in tables filled once for each pair of arms, so a schedule is
//! simulated in well under a millisecond and annealing tries tens of thousands. The best few go
//! to `plan`, which times and certifies them, and the shortest is kept.
//!
//! Built on the library's public calls only, and on nothing else of the example.

use std::time::Instant;

use anyhow::{Context, Result, ensure};
use batchplan::rng::Rng;
use batchplan::{
    Device, Goal, Hand, PlanOptions, PlanProblem, Stop, Timing, Trajectory, WorldId, Worlds,
};

/// Seconds between the instants a schedule is simulated at: a leg of an arm's reach takes half a
/// second to two, five to twenty of them.
const TICK: f32 = 0.1;
/// Ticks either way another arm is taken to be off its simulated timing: `plan` times each leg on
/// its own clock, a tick finer than the tables.
const SLACK: usize = 1;
/// A pose with something nearer than this is passed over where the target has another: `plan`
/// checks a schedule continuously, and cannot certify an arm resting closer than that resolves.
const CLEAR: f32 = 0.001;
/// Annealing starts at this many ticks of temperature and ends at a fiftieth of it: a move that
/// costs two seconds is taken about one time in three at first, and none that costs a tick at the
/// end.
const HEAT: f64 = 20.0;
/// The cost of a schedule that deadlocks, above any that finishes, and of one with a leg nobody
/// could plan, above that.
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

struct Leg {
    /// The arm's joints at each tick from the lower node to the higher, the last row the end.
    rows: Vec<f32>,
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
        Some(leg.rows.len() / self.joints.len() - 1)
    }
}

/// What two arms do to one another: for the leg or the node of each, where its answers start in
/// `hits`, one for each tick of the first's leg and, within it, of the second's.
struct Pair {
    legs: Vec<usize>,
    /// A leg of the first against a node of the second, and of the second against the first's.
    resting: [Vec<usize>; 2],
    hits: Vec<bool>,
}

struct Tables {
    arms: Vec<Arm>,
    /// The pair of two arms, the lower first, where they can reach one another.
    pair: Vec<Option<usize>>,
    pairs: Vec<Pair>,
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

impl Tables {
    /// Whether arm `a`'s leg from `i` to `j`, `k` ticks in, meets arm `b` at its node `n`.
    fn meets_resting(
        &self,
        a: usize,
        (i, j, k): (usize, usize, usize),
        b: usize,
        n: usize,
    ) -> bool {
        let (arms, lower) = (self.arms.len(), a.min(b));
        let Some(pair) = self.pair[lower * arms + a.max(b)] else {
            return false;
        };
        let pair = &self.pairs[pair];
        let (arm, leg) = (
            &self.arms[a],
            self.arms[a].leg(i, j).expect("a simulated leg"),
        );
        let ticks = arm.legs[leg].rows.len() / arm.joints.len();
        let at = pair.resting[usize::from(a != lower)][leg * self.arms[b].nodes.len() + n];
        pair.hits[at + if i < j { k } else { ticks - 1 - k }]
    }

    /// Whether arm `a`'s leg, `k` ticks in, meets arm `b`'s, `k2` ticks in.
    fn meets_moving(
        &self,
        a: usize,
        (i, j, k): (usize, usize, usize),
        b: usize,
        (i2, j2, k2): (usize, usize, usize),
    ) -> bool {
        if a > b {
            return self.meets_moving(b, (i2, j2, k2), a, (i, j, k));
        }
        let Some(pair) = self.pair[a * self.arms.len() + b] else {
            return false;
        };
        let pair = &self.pairs[pair];
        let (first, second) = (&self.arms[a], &self.arms[b]);
        let (la, lb) = (
            first.leg(i, j).expect("a simulated leg"),
            second.leg(i2, j2).expect("a simulated leg"),
        );
        let ma = first.legs[la].rows.len() / first.joints.len();
        let mb = second.legs[lb].rows.len() / second.joints.len();
        let x = if i < j { k } else { ma - 1 - k };
        let y = if i2 < j2 { k2 } else { mb - 1 - k2 };
        pair.hits[pair.legs[la * second.legs.len() + lb] + x * mb + y]
    }

    /// Whether arm `a` may leave node `i` for `j` at tick `start`, given what is simulated so far.
    fn leave(&self, runs: &[Vec<Run>], a: usize, i: usize, j: usize, start: usize) -> Leave {
        let ticks = self.arms[a].ticks(i, j).expect("a simulated leg");
        for (b, other) in runs.iter().enumerate() {
            if b == a {
                continue;
            }
            for k in (0..=ticks).rev() {
                for late in 0..=2 * SLACK {
                    let Some(tick) = (start + k + late).checked_sub(SLACK) else {
                        continue;
                    };
                    let mut node = 0;
                    let mut moving = None;
                    for run in other {
                        if tick < run.start {
                            break;
                        }
                        if tick < run.end {
                            moving = Some((run.from, run.to, tick - run.start));
                            break;
                        }
                        node = run.to;
                    }
                    match moving {
                        Some(leg) if self.meets_moving(a, (i, j, k), b, leg) => {
                            return Leave::Later;
                        }
                        None if self.meets_resting(a, (i, j, k), b, node) => {
                            let done = other.last().is_none_or(|run| tick >= run.end);
                            return if done { Leave::After(b) } else { Leave::Later };
                        }
                        Some(_) | None => {}
                    }
                }
            }
        }
        Leave::Now
    }

    /// A sequence with the way home at its end, where the arms end at their starts.
    fn whole(sequence: &[usize], home: bool) -> Vec<usize> {
        let mut whole = sequence.to_vec();
        if home && whole.last().is_some_and(|&node| node != 0) {
            whole.push(0);
        }
        whole
    }

    /// The ticks each arm's sequence takes by itself, or the cost of sequences with legs nobody
    /// could plan: above every deadlock's, and less with each leg fewer.
    fn travel(&self, sequences: &[Vec<usize>]) -> Result<Vec<usize>, f64> {
        let mut travel = Vec::with_capacity(sequences.len());
        let mut missing = 0.0;
        for (arm, sequence) in self.arms.iter().zip(sequences) {
            let mut at = 0;
            let mut ticks = 0;
            for &node in sequence {
                match arm.ticks(at, node) {
                    Some(leg) => ticks += leg + arm.dwell[node],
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
                        let meets = |n| (0..=ticks).any(|k| self.meets_resting(a, (i, j, k), b, n));
                        b != a && (0..self.arms[b].nodes.len()).all(meets)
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
    fn unhindered(&self, sequences: &[Vec<usize>], home: bool) -> f64 {
        let whole: Vec<_> = sequences.iter().map(|s| Self::whole(s, home)).collect();
        self.travel(&whole)
            .map_or_else(|cost| cost, |travel| cost(&travel))
    }

    /// The schedule as `plan` times stops: each arm rests at a node for its dwell and leaves at
    /// the first tick its next leg meets nothing simulated so far, the arm with the most time
    /// left first.
    fn simulate(&self, sequences: &[Vec<usize>], home: bool) -> Simulated {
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
        let mut done = vec![0; arms];
        let mut at = vec![0; arms];
        let mut ready = vec![0; arms];
        let mut waits: Vec<Option<(usize, usize)>> = vec![None; arms];
        let mut runs: Vec<Vec<Run>> = (0..arms).map(|_| Vec::new()).collect();
        let mut legs: usize = whole.iter().map(Vec::len).sum();
        let mut now = 0;
        while legs > 0 {
            let mut order: Vec<_> = (0..arms)
                .filter(|&a| done[a] < whole[a].len() && ready[a] <= now)
                .collect();
            order.sort_by_key(|&a| std::cmp::Reverse(left[a]));
            let mut moved = false;
            for a in order {
                // Still behind an arm that has not moved since: nothing to ask again.
                if waits[a].is_some_and(|(b, legs)| runs[b].len() == legs) {
                    continue;
                }
                let (from, to) = (at[a], whole[a][done[a]]);
                let leave = self.leave(&runs, a, from, to, now);
                waits[a] = match leave {
                    Leave::After(b) => Some((b, runs[b].len())),
                    Leave::Now | Leave::Later => None,
                };
                if matches!(leave, Leave::Now) {
                    let ticks = self.arms[a].ticks(from, to).expect("a simulated leg");
                    let rest = ticks + self.arms[a].dwell[to];
                    runs[a].push(Run {
                        start: now,
                        end: now + ticks,
                        from,
                        to,
                    });
                    at[a] = to;
                    done[a] += 1;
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
                    if done[*b] > 0 && !stuck.contains(&(*b, done[*b])) {
                        stuck.push((*b, done[*b]));
                    }
                }
                if std::env::var_os("TRACE_DEADLOCK").is_some() {
                    // TRACE
                    eprintln!("deadlock at tick {now}, {legs} legs left"); // TRACE
                    for a in 0..arms {
                        // TRACE
                        let next = whole[a].get(done[a]); // TRACE
                        let why = next.map(|&to| match self.leave(&runs, a, at[a], to, now) {
                            Leave::Now => "free".to_string(),
                            Leave::Later => "later".to_string(),
                            Leave::After(b) => format!("after arm {b} at its node {}", at[b]),
                        }); // TRACE
                        eprintln!(
                            " arm {a} at node {}, {} of {} done, wants {next:?}: {why:?}; nodes {}",
                            at[a],
                            done[a],
                            whole[a].len(),
                            self.arms[a].nodes.len()
                        ); // TRACE
                        if let Some(&to) = next {
                            let ticks = self.arms[a].ticks(at[a], to).unwrap();
                            for b in 0..arms {
                                if b != a {
                                    let nodes = self.arms[b].nodes.len(); // TRACE
                                    let clear: Vec<usize> = (0..nodes)
                                        .filter(|&n| {
                                            (0..=ticks).all(|k| {
                                                !self.meets_resting(a, (at[a], to, k), b, n)
                                            })
                                        })
                                        .collect(); // TRACE
                                    if clear.len() < nodes {
                                        eprintln!(
                                            "   its leg is clear of arm {b} resting at {clear:?} of {nodes} nodes"
                                        );
                                    }
                                }
                            }
                        } // TRACE
                    } // TRACE
                } // TRACE
                #[expect(clippy::cast_precision_loss, reason = "a few hundred legs at most")]
                return dead(DEADLOCK + 1000.0 * legs as f64, stuck);
            }
            now += 1;
        }
        let ends: Vec<usize> = runs
            .iter()
            .zip(&self.arms)
            .map(|(runs, arm)| runs.last().map_or(0, |run| run.end + arm.dwell[run.to]))
            .collect();
        Simulated {
            cost: cost(&ends),
            ticks: ends.iter().copied().max().unwrap_or(0),
            stuck: vec![],
        }
    }

    /// One change to the sequences: a stop moved within its arm's or to another arm that reaches
    /// its target, a run of stops reversed, or a step aside (the arm goes to its start between two
    /// stops and rests there, out of another's way) added or taken out.
    fn change(
        &self,
        sequences: &mut [Vec<usize>],
        rng: &mut Rng,
        aside: f32,
        stuck: &[(usize, usize)],
    ) {
        let below = |rng: &mut Rng, n: usize| {
            usize::try_from(rng.next_u64() % n as u64).expect("below a usize")
        };
        let fits = |sequence: &[usize], at: usize| {
            at > 0 && sequence[at - 1] != 0 && sequence.get(at).is_none_or(|&node| node != 0)
        };
        // Half the time after a deadlock, an arm that rested in another's way steps aside.
        if !stuck.is_empty() && rng.uniform() < 0.5 {
            let (arm, at) = stuck[below(rng, stuck.len())];
            if at <= sequences[arm].len() && fits(&sequences[arm], at) {
                sequences[arm].insert(at, 0);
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
                    sequences[a].insert(at, 0);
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
            let node = sequences[a].remove(at);
            if node == 0 {
                return;
            }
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
            sequences[b].insert(to, node);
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
    for a in 0..robot.hands() {
        let joints = robot.hand_joints(Hand(a));
        let own: Vec<f32> = joints.iter().map(|&j| start[j]).collect();
        let alone = cell.alone[a];
        let mut arm = Arm {
            joints,
            nodes: vec![own],
            target: vec![usize::MAX],
            dwell: vec![0],
            node: vec![None; targets.len()],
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
            let flat: Vec<f32> = all.iter().flatten().copied().collect();
            let worlds = vec![alone.world; all.len()];
            let near = alone
                .device
                .contacts(alone.worlds, &worlds, &flat, CLEAR, &[])?;
            let clear: Vec<&Vec<f32>> = all
                .iter()
                .zip(&near)
                .filter(|(_, c)| c.is_empty())
                .map(|(q, _)| q)
                .collect();
            let kept = if clear.is_empty() {
                all.iter().collect()
            } else {
                clear
            };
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
            arm.dwell
                .push((target.dwell / TICK - 1e-3).ceil().max(0.0) as usize);
            kept_poses.push(kept);
        }
        // Then, twice over, each target's pose nearest on average to the arm's other nodes.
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
    for (t, target) in targets.iter().enumerate() {
        ensure!(
            target.dwell.is_finite() && target.dwell >= 0.0,
            "target {t}: dwell {}",
            target.dwell
        );
        ensure!(
            arms.iter().any(|arm| arm.node[t].is_some()),
            "no arm reaches target {t}"
        );
    }
    Ok(arms)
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
            for pose in own {
                let mut goal = start.to_vec();
                for (&j, &v) in joints.iter().zip(pose) {
                    goal[j] = v;
                }
                problems.push(PlanProblem {
                    world: all.world,
                    hold: (0..robot.dof()).filter(|j| !joints.contains(j)).collect(),
                    ..PlanProblem::new(start, goal)
                });
            }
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
    let mut problems = Vec::new();
    let mut index = Vec::new();
    for (a, arm) in arms.iter().enumerate() {
        let whole = |node: &[f32]| {
            let mut q = start.to_vec();
            for (&j, &v) in arm.joints.iter().zip(node) {
                q[j] = v;
            }
            q
        };
        for i in 0..arm.nodes.len() {
            for j in i + 1..arm.nodes.len() {
                problems.push(PlanProblem {
                    world: all.world,
                    hold: (0..n).filter(|j| !arm.joints.contains(j)).collect(),
                    ..PlanProblem::new(whole(&arm.nodes[i]), whole(&arm.nodes[j]))
                });
                index.push((a, i, j));
            }
        }
    }
    let planned = batchplan::plan(all.device, all.worlds, &problems, options)?;
    let mut paths: Vec<Option<Vec<f32>>> = Vec::with_capacity(index.len());
    for (&(a, _, _), answer) in index.iter().zip(planned.iter()) {
        let own = |path: &[f32]| -> Vec<f32> {
            let rows = path.chunks_exact(n);
            rows.flat_map(|q| arms[a].joints.iter().map(|&j| q[j]))
                .collect()
        };
        paths.push(answer.ok().map(|planned| own(planned.path)));
    }
    let mut lone = 0;
    for (a, arm) in arms.iter().enumerate() {
        let missing: Vec<usize> = (0..index.len())
            .filter(|&k| index[k].0 == a && paths[k].is_none())
            .collect();
        if missing.is_empty() {
            continue;
        }
        let alone = cell.alone[a];
        let problem = |&k: &usize| {
            let (from, to) = (&arm.nodes[index[k].1], &arm.nodes[index[k].2]);
            PlanProblem {
                world: alone.world,
                ..PlanProblem::new(&from[..], &to[..])
            }
        };
        let problems: Vec<_> = missing.iter().map(problem).collect();
        let planned = batchplan::plan(alone.device, alone.worlds, &problems, options)?;
        for (&k, answer) in missing.iter().zip(planned.iter()) {
            if let Ok(planned) = answer {
                paths[k] = Some(planned.path.to_vec());
                lone += 1;
            }
        }
    }
    for arm in arms.iter_mut() {
        arm.leg = vec![None; arm.nodes.len() * arm.nodes.len()];
    }
    let mut count = 0;
    for (&(a, i, j), path) in index.iter().zip(paths) {
        let Some(path) = path else { continue };
        let Ok(timed) = Trajectory::time(cell.alone[a].device.robot(), &path, &Timing::default())
        else {
            continue;
        };
        let arm = &mut arms[a];
        let mut rows = timed.sample(1.0 / TICK)?.positions;
        rows.extend_from_slice(&arm.nodes[j]);
        arm.leg[i * arm.nodes.len() + j] = Some(arm.legs.len());
        arm.legs.push(Leg { rows, path });
        count += 1;
    }
    Ok((count, lone))
}

/// Fills the tables of every pair of arms: each leg of one against each node and each leg of the
/// other, tick by tick, a million configurations of the two a call.
fn tables(cell: &Cell, arms: Vec<Arm>) -> Result<Tables> {
    let mut pair = vec![None; arms.len() * arms.len()];
    let mut pairs = Vec::with_capacity(cell.pairs.len());
    for &((a, b), two) in &cell.pairs {
        ensure!(a < b && b < arms.len(), "a pair of arms {a} and {b}");
        let robot = two.device.robot();
        let n = robot.dof();
        let joints = [robot.hand_joints(Hand(0)), robot.hand_joints(Hand(1))];
        let (first, second) = (&arms[a], &arms[b]);
        let (da, db) = (first.joints.len(), second.joints.len());
        let mut q: Vec<f32> = Vec::new();
        let mut hits = Vec::new();
        let flush = |q: &mut Vec<f32>, hits: &mut Vec<bool>| -> Result<()> {
            let worlds = vec![two.world; q.len() / n];
            let gaps = two.device.clearance(two.worlds, &worlds, q, &[])?;
            hits.extend(gaps.iter().map(|gap| gap.self_collision < 0.0));
            q.clear();
            Ok(())
        };
        let put = |q: &mut Vec<f32>, hits: &mut Vec<bool>, qa: &[f32], qb: &[f32]| -> Result<()> {
            let at = q.len();
            q.extend_from_slice(robot.default_q());
            for (&j, &v) in joints[0].iter().zip(qa).chain(joints[1].iter().zip(qb)) {
                q[at + j] = v;
            }
            if q.len() >= 1_000_000 * n {
                flush(q, hits)?;
            }
            Ok(())
        };
        let mut starts = 0;
        let mut resting = [Vec::new(), Vec::new()];
        for leg in &first.legs {
            for node in &second.nodes {
                resting[0].push(starts);
                for qa in leg.rows.chunks_exact(da) {
                    put(&mut q, &mut hits, qa, node)?;
                }
                starts += leg.rows.len() / da;
            }
        }
        for leg in &second.legs {
            for node in &first.nodes {
                resting[1].push(starts);
                for qb in leg.rows.chunks_exact(db) {
                    put(&mut q, &mut hits, node, qb)?;
                }
                starts += leg.rows.len() / db;
            }
        }
        let mut legs = Vec::with_capacity(first.legs.len() * second.legs.len());
        for one in &first.legs {
            for other in &second.legs {
                legs.push(starts);
                for qa in one.rows.chunks_exact(da) {
                    for qb in other.rows.chunks_exact(db) {
                        put(&mut q, &mut hits, qa, qb)?;
                    }
                }
                starts += (one.rows.len() / da) * (other.rows.len() / db);
            }
        }
        flush(&mut q, &mut hits)?;
        pair[a * arms.len() + b] = Some(pairs.len());
        pairs.push(Pair {
            legs,
            resting,
            hits,
        });
    }
    Ok(Tables { arms, pair, pairs })
}

/// Anneals the sequences on simulated schedules, from the same start on each chain. Returns each
/// chain's improvements, with their costs.
fn anneal(tables: &Tables, from: &[Vec<usize>], effort: &Effort) -> Vec<(f64, Vec<Vec<usize>>)> {
    /// The share of changes that try a step aside, and the improvements a chain keeps: its last
    /// dozen, of which `plan` is handed the best.
    const ASIDE: f32 = 0.05;
    const KEPT: usize = 12;
    let chain = |seed: u64| {
        let mut rng = Rng::new(seed);
        let mut now = from.to_vec();
        let first = tables.simulate(&now, effort.home);
        let (mut cost, mut stuck) = (first.cost, first.stuck);
        let mut best = cost;
        let mut kept = vec![(cost, now.clone())];
        for step in 0..effort.schedules {
            #[expect(clippy::cast_precision_loss, reason = "a share of the schedules")]
            let heat = heat(step as f64 / effort.schedules as f64);
            let mut next = now.clone();
            tables.change(&mut next, &mut rng, ASIDE, &stuck);
            let simulated = tables.simulate(&next, effort.home);
            if taken(&mut rng, cost, simulated.cost, heat) {
                (now, cost, stuck) = (next, simulated.cost, simulated.stuck);
                if cost < best {
                    best = cost;
                    kept.push((cost, now.clone()));
                    if kept.len() > KEPT {
                        kept.remove(0);
                    }
                }
            }
        }
        kept
    };
    // Each chain's seed, the chains of one search apart and those of the next seed elsewhere.
    let seed = |k: usize| (effort.seed.wrapping_add(k as u64)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    std::thread::scope(|scope| {
        #[expect(
            clippy::needless_collect,
            reason = "every chain starts before one is waited for"
        )]
        let chains: Vec<_> = (0..effort.chains.max(1))
            .map(|k| scope.spawn(move || chain(seed(k))))
            .collect();
        let found = chains
            .into_iter()
            .flat_map(|chain| chain.join().expect("a chain that ran"));
        found.collect()
    })
}

/// A schedule as stops for `plan`, each with its leg.
fn stops(
    tables: &Tables,
    targets: &[Target],
    sequences: &[Vec<usize>],
    home: bool,
) -> Vec<Vec<Stop>> {
    let route = |(arm, sequence): (&Arm, &Vec<usize>)| {
        let mut at = 0;
        let stop = |&node: &usize| {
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
                dwell: if node == 0 {
                    0.0
                } else {
                    targets[arm.target[node]].dwell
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
    let mut seconds = [0.0; 4];
    let clock = Instant::now();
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
    let mut now: Vec<Vec<usize>> = vec![vec![]; tables.arms.len()];
    for t in 0..targets.len() {
        let reach = (0..now.len()).filter(|&a| tables.arms[a].node[t].is_some());
        let a = reach
            .min_by_key(|&a| now[a].len())
            .expect("an arm that reaches the target");
        now[a].push(tables.arms[a].node[t].expect("an arm that reaches the target"));
    }
    let mut rng = Rng::new(effort.seed);
    let mut cost = tables.unhindered(&now, effort.home);
    let mut best = (cost, now.clone());
    for step in 0..effort.moves {
        #[expect(clippy::cast_precision_loss, reason = "a share of the moves")]
        let heat = heat(step as f64 / effort.moves as f64);
        let mut next = now.clone();
        tables.change(&mut next, &mut rng, 0.0, &[]);
        let to = tables.unhindered(&next, effort.home);
        if taken(&mut rng, cost, to, heat) {
            (now, cost) = (next, to);
            if cost < best.0 {
                best = (cost, now.clone());
            }
        }
    }
    let mut found = anneal(&tables, &best.1, effort);
    if std::env::var_os("TRACE_DEADLOCK").is_some() {
        // TRACE
        let least = found
            .iter()
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .expect("one"); // TRACE
        eprintln!("least cost {}: {:?}", least.0, least.1); // TRACE
        tables.simulate(&least.1, effort.home); // TRACE
    } // TRACE
    found.retain(|(cost, _)| *cost < DEADLOCK);
    found.sort_by(|a, b| a.0.total_cmp(&b.0));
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
    let order = |(arm, sequence): (&Arm, &Vec<usize>)| -> Vec<usize> {
        let stops = sequence.iter().filter(|&&node| node != 0);
        stops.map(|&node| arm.target[node]).collect()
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
