//! Sampling-based searches (RRT-Connect, simplification, validating a spline) ask one question of
//! the world: whether straight joint-space edges, or given configurations, are collision-free. An
//! edge is checked at `R·n` evenly spaced
//! states, `t = m / (R·n)` for `m = 1..=R·n` (the start excluded, the end included), with
//! `R = LANES` and `n` the fewest passes that keep them `spacing` apart. They are visited as VAMP's
//! rake does, `R` states spread over the edge at a time, each pass stepping back, and the first
//! collision ends the check. Searches are sequential, so each runs to its end on one thread of the
//! CPU, with the robot's SIMD collision checks (`lanes`), on either device; threads with no search
//! left to start may check a long one's next edges before it asks (`rrt::Ahead`). A search can also
//! ask for a path to be optimized, on that thread, before it checks it.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use fearless_simd::{Simd, dispatch};

use crate::constraint::Region;
use crate::cpu::{CpuWorld, PathOptimizer};
use crate::lanes::{LANES, LaneScratch, Lanes};
use crate::robot::Robot;
use crate::rrt::{self, Ahead};

/// What a query asks of its edges, checked in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Wanted {
    /// How many edges, from the first, are valid.
    Prefix,
    /// The index of the first valid edge.
    FirstValid,
    /// The first edge blocked by the robot itself, ignoring world obstacles.
    RobotPrefix,
}

/// Edges `[k, 2, dof]` (each its start then its end) in one world, checked `spacing` apart, or
/// configurations `[k, dof]` (`wanted` is `None`), whose answer is how many from the first are
/// collision-free, counted in groups of `LANES` (`k` when all are). With `keep`, edges and
/// configurations must also keep a clearance from the world, configurations one between links too
/// where it has one, and with `region`, its constraints.
#[derive(Clone, Debug)]
pub(crate) struct EdgeQuery {
    pub(crate) world: usize,
    pub(crate) edges: Vec<f32>,
    pub(crate) wanted: Option<Wanted>,
    pub(crate) spacing: f32,
    pub(crate) keep: Option<Arc<Keep>>,
    pub(crate) region: Option<Arc<Region>>,
    /// Per joint, whether every configuration in `edges` shares the same value (`[dof]`); `None`
    /// when no joint is held.
    pub(crate) held: Option<Arc<[bool]>>,
}

/// A clearance from the world that states keep, and one between the robot's links, each shrinking
/// to zero toward a path's ends: a state `d` from the nearest end (joint-space distance) keeps
/// `clearance * min(1, d / ramp)`. Paths start and end where they must, often in contact, such as
/// at a grasp. The clearance between links is kept by queries of states (`wanted` `None`), as a
/// spline's are; the searches' and shortcuts' keep none.
#[derive(Clone, Debug)]
pub(crate) struct Keep {
    pub(crate) clearance: f32,
    pub(crate) apart: f32,
    pub(crate) ramp: f32,
    pub(crate) ends: Vec<Vec<f32>>,
}

impl Keep {
    pub(crate) fn margin(&self, q: &[f32]) -> f32 {
        self.clearance * self.share(q)
    }

    /// The clearance between links `q` keeps.
    pub(crate) fn apart_margin(&self, q: &[f32]) -> f32 {
        self.apart * self.share(q)
    }

    /// Both world and inter-link clearances `q` keeps, sharing one distance evaluation.
    pub(crate) fn margins(&self, q: &[f32]) -> (f32, f32) {
        let s = self.share(q);
        (self.clearance * s, self.apart * s)
    }

    /// How much of the clearances `q` keeps, by how far it is from the nearest end.
    fn share(&self, q: &[f32]) -> f32 {
        let nearest = self
            .ends
            .iter()
            .map(|end| rrt::distance(q, end))
            .fold(f32::INFINITY, f32::min);
        (nearest / self.ramp).min(1.0)
    }

    /// Whether every state of the edge from `a` to `b` is beyond the ramp from every end, so keeps
    /// the full clearance: no end comes within the ramp of the segment, with room for rounding.
    fn beyond_ramp(&self, a: &[f32], b: &[f32]) -> bool {
        let span: f32 = a.iter().zip(b).map(|(x, y)| (y - x) * (y - x)).sum();
        self.ends.iter().all(|end| {
            let along: f32 = a
                .iter()
                .zip(b)
                .zip(end)
                .map(|((x, y), e)| (e - x) * (y - x))
                .sum();
            let t = if span > 0.0 {
                (along / span).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let gap: f32 = a
                .iter()
                .zip(b)
                .zip(end)
                .map(|((x, y), e)| (x + (y - x) * t - e).powi(2))
                .sum();
            gap.sqrt() >= self.ramp * 1.001
        })
    }
}

impl EdgeQuery {
    /// Configurations checked as supplied, in order, up to the first colliding group.
    pub(crate) fn states(world: usize, samples: Vec<f32>) -> Self {
        Self {
            world,
            edges: samples,
            wanted: None,
            spacing: 0.0,
            keep: None,
            region: None,
            held: None,
        }
    }

    pub(crate) fn count(&self, n: usize) -> usize {
        self.edges.len() / (2 * n)
    }

    pub(crate) fn edge(&self, i: usize, n: usize) -> (&[f32], &[f32]) {
        let e = &self.edges[2 * i * n..2 * (i + 1) * n];
        e.split_at(n)
    }
}

/// A search that needs edges checked: RRT-Connect or simplification of one problem.
pub(crate) trait Search: Send {
    /// The edges to check next, written into `buffer`'s allocation (see `reuse`), which the driver
    /// hands back once they are answered; `None` once the search is over, or wants a path
    /// optimized.
    fn request(&mut self, buffer: &mut Vec<f32>) -> Option<EdgeQuery>;
    /// The answer to the last request.
    fn answer(&mut self, answer: usize);
    /// A path to optimize in place before the next request, asked when `request` has none.
    fn optimize(&mut self) -> Option<Optimize<'_>> {
        None
    }
    /// What the search shares with threads that would help it along (see `rrt::Ahead`), asked
    /// before it runs.
    fn help(&self) -> Option<Arc<Ahead>> {
        None
    }
}

/// A search built by the thread that runs it, at its first request. Searches grow memory as they
/// run (trees, paths, buffers); built on the calling thread, that memory belongs to the caller's
/// allocator arena, and every thread of a batch growing or freeing it waits for that arena's lock.
/// With glibc's malloc, 32 threads planned a batch of easy reaches six times slower than this way.
/// `help` is given up front, since the driver asks for it before any search runs.
pub(crate) struct Deferred<S, F> {
    build: Option<F>,
    search: Option<S>,
    help: Option<Arc<Ahead>>,
}

impl<S: Search, F: FnOnce() -> S + Send> Deferred<S, F> {
    pub(crate) fn new(help: Option<Arc<Ahead>>, build: F) -> Self {
        Self {
            build: Some(build),
            search: None,
            help,
        }
    }

    /// The search, built here if no thread ran it (its deadline passed first).
    pub(crate) fn into_inner(mut self) -> S {
        self.built();
        self.search.expect("built above")
    }

    /// The search, built by whichever thread first asks for it.
    pub(crate) fn built(&mut self) -> &mut S {
        let build = &mut self.build;
        self.search
            .get_or_insert_with(|| build.take().expect("a search is built once")())
    }
}

impl<S: Search, F: FnOnce() -> S + Send> Search for Deferred<S, F> {
    fn request(&mut self, buffer: &mut Vec<f32>) -> Option<EdgeQuery> {
        self.built().request(buffer)
    }

    fn answer(&mut self, answer: usize) {
        self.built().answer(answer);
    }

    fn optimize(&mut self) -> Option<Optimize<'_>> {
        self.built().optimize()
    }

    fn help(&self) -> Option<Arc<Ahead>> {
        self.help.clone()
    }
}

/// More rounds of a path's trajectory optimization in `world`: `optimizer`'s rounds through
/// `through`, on the B-spline control points `path` its earlier rounds left.
pub(crate) struct Optimize<'path> {
    pub(crate) world: usize,
    pub(crate) path: &'path mut [f32],
    pub(crate) optimizer: &'path mut PathOptimizer,
    pub(crate) through: u32,
}

/// `buffer`'s allocation, emptied, for a query's edges: searches fill it instead of allocating
/// one per query, which, across every thread of a batch, the allocator would serialize.
pub(crate) fn reuse(buffer: &mut Vec<f32>) -> Vec<f32> {
    let mut edges = std::mem::take(buffer);
    edges.clear();
    edges
}

/// Working memory for checking edges on one thread.
pub(crate) struct EdgeScratch {
    lanes: LaneScratch,
    states: Vec<f32>,
    /// The edges of the searches this thread runs, one query after another.
    buffer: Vec<f32>,
}

impl EdgeScratch {
    pub(crate) fn new(lanes: &Lanes) -> Self {
        Self {
            lanes: lanes.scratch(),
            states: vec![0.0; LANES * lanes.dof()],
            buffer: vec![],
        }
    }
}

/// Queries between the driver's calls to `pause`.
const POLL: usize = 64;

/// Runs `search` to its end, or to `deadline`, checking its edges in `worlds` and optimizing the
/// paths it asks to on this thread. With `spread`, an optimization also hands its samples to the
/// current pool's idle threads, counted in `spread` while it runs so that threads helping other
/// searches take its samples first (see `rrt::Ahead::helper`). `pause`, if given, is asked every
/// `POLL` queries whether to return early, between queries; true if it did, and a later call goes
/// on with the search (where a search alone stops to summon help, see `cpu::run_searches`).
#[expect(
    clippy::too_many_arguments,
    reason = "the driver lends its state to each search, apart, so they borrow separately"
)]
pub(crate) fn run(
    search: &mut dyn Search,
    robot: &Robot,
    lanes: &Lanes,
    worlds: &[CpuWorld],
    deadline: Option<Instant>,
    spread: Option<&AtomicUsize>,
    pause: Option<&dyn Fn() -> bool>,
    scratch: &mut EdgeScratch,
) -> bool {
    // One dispatch for the whole search, so the checks inline at the CPU's SIMD level.
    dispatch!(lanes.level(), simd => {
        run_at(simd, search, robot, lanes, worlds, deadline, spread, pause, scratch)
    })
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "the driver lends its state to each search, apart, so they borrow separately"
)]
fn run_at<S: Simd>(
    simd: S,
    search: &mut dyn Search,
    robot: &Robot,
    lanes: &Lanes,
    worlds: &[CpuWorld],
    deadline: Option<Instant>,
    spread: Option<&AtomicUsize>,
    pause: Option<&dyn Fn() -> bool>,
    scratch: &mut EdgeScratch,
) -> bool {
    scratch.lanes.clear_held_world();
    let mut asked = 0usize;
    while deadline.is_none_or(|d| Instant::now() < d) {
        asked += 1;
        if pause.is_some_and(|pause| asked.is_multiple_of(POLL) && pause()) {
            return true;
        }
        let Some(query) = search.request(&mut scratch.buffer) else {
            let Some(o) = search.optimize() else {
                return false;
            };
            if let Some(optimizing) = spread {
                optimizing.fetch_add(1, Ordering::Relaxed);
            }
            o.optimizer.run(
                robot,
                lanes,
                &worlds[o.world],
                o.path,
                o.through,
                deadline,
                spread.is_some(),
            );
            if let Some(optimizing) = spread {
                optimizing.fetch_sub(1, Ordering::Relaxed);
            }
            continue;
        };
        let world = &worlds[query.world];
        let answer = answered(simd, lanes, world, &query, scratch);
        search.answer(answer);
        scratch.buffer = query.edges;
    }
    false
}

/// The answer to `query` in its world.
#[inline(always)]
fn answered<S: Simd>(
    simd: S,
    lanes: &Lanes,
    world: &CpuWorld,
    query: &EdgeQuery,
    scratch: &mut EdgeScratch,
) -> usize {
    if let Some(held) = query.held.as_deref()
        && let Some(answer) = answered_held(simd, lanes, world, query, held, scratch)
    {
        return answer;
    }
    answered_with::<S, false>(simd, lanes, world, query, scratch)
}

/// [`answered`] for a query holding `held` joints constant: kept out of line so the unheld search
/// loop keeps its code size. Eligibility is decided from the actual configurations in `query.edges`
/// (returning `None` to fall back to whole-robot checking whenever any marked joint differs in bits
/// or is non-finite / negative zero on an interpolated edge).
#[inline(never)]
fn answered_held<S: Simd>(
    simd: S,
    lanes: &Lanes,
    world: &CpuWorld,
    query: &EdgeQuery,
    held: &[bool],
    scratch: &mut EdgeScratch,
) -> Option<usize> {
    let n = lanes.dof();
    if query.edges.len() < n {
        return Some(0);
    }
    if held.len() != n || !query.edges.len().is_multiple_of(n) {
        return None;
    }
    let first = &query.edges[..n];
    let neg_zero = (-0.0f32).to_bits();
    let eligible = held.iter().enumerate().all(|(j, &h)| {
        !h || (first[j].is_finite() && (query.wanted.is_none() || first[j].to_bits() != neg_zero))
    }) && query.edges.chunks_exact(n).skip(1).all(|cfg| {
        held.iter()
            .enumerate()
            .all(|(j, &h)| !h || cfg[j].to_bits() == first[j].to_bits())
    });
    if !eligible {
        return None;
    }
    let world_key = (query.wanted != Some(Wanted::RobotPrefix)).then_some(query.world);
    Some(simd.vectorize(
        #[inline(always)]
        || {
            lanes.prepare_held(simd, world_key, held, first, &mut scratch.lanes);
            answered_with::<S, true>(simd, lanes, world, query, scratch)
        },
    ))
}

/// The answer to `query` in its world; with `HELD`, stationary links are cached in `scratch.lanes`.
#[inline(always)]
fn answered_with<S: Simd, const HELD: bool>(
    simd: S,
    lanes: &Lanes,
    world: &CpuWorld,
    query: &EdgeQuery,
    scratch: &mut EdgeScratch,
) -> usize {
    let n = lanes.dof();
    // Loops rather than closures: a closure is a function of its own, without the dispatched
    // SIMD level, and the checks inside it would not inline.
    match query.wanted {
        // Edges in order, stopping at the answer: the first invalid one for a prefix, the
        // first valid one otherwise; the count when none stops the scan.
        Some(wanted) => {
            let empty;
            let world = if wanted == Wanted::RobotPrefix {
                empty = CpuWorld::default();
                &empty
            } else {
                world
            };
            let count = query.count(n);
            let mut answer = count;
            for i in 0..count {
                let free =
                    edge_free::<S, HELD>(simd, lanes, world, query.edge(i, n), query, scratch);
                if free == (wanted == Wanted::FirstValid) {
                    answer = i;
                    break;
                }
            }
            answer
        }
        None => {
            let mut answer = query.edges.len() / n;
            // Links kept apart out of line (`keeps_apart`), so the checks that keep none are as
            // they were.
            let apart = query.keep.as_ref().is_some_and(|keep| keep.apart > 0.0);
            for (group, q) in query.edges.chunks(LANES * n).enumerate() {
                let region = query.region.as_deref();
                let s = &mut scratch.lanes;
                let keeps = match &query.keep {
                    Some(keep) if apart => {
                        keeps_apart::<S, HELD>(simd, lanes, world, q, keep, region, s)
                    }
                    keep => {
                        let mut margin = [0.0; LANES];
                        if let Some(keep) = keep {
                            for (m, c) in margin.iter_mut().zip(q.chunks(n)) {
                                *m = keep.margin(c);
                            }
                        }
                        let none = [0.0; LANES];
                        if HELD {
                            lanes.keeps_held_with::<S, false>(
                                simd, world, q, margin, none, region, s,
                            )
                        } else {
                            lanes.keeps_with::<S, false>(simd, world, q, margin, none, region, s)
                        }
                    }
                };
                if !keeps {
                    answer = group * LANES;
                    break;
                }
            }
            answer
        }
    }
}

/// Whether the edge from `a` to `b` is collision-free at its states `query.spacing` apart, and
/// keeps the query's clearance and constraints.
#[inline(always)]
fn edge_free<S: Simd, const HELD: bool>(
    simd: S,
    lanes: &Lanes,
    world: &CpuWorld,
    (a, b): (&[f32], &[f32]),
    query: &EdgeQuery,
    s: &mut EdgeScratch,
) -> bool {
    let n = lanes.dof();
    let passes = passes(a, b, query.spacing);
    let total = LANES * passes;
    // Away from the path's ends, every state keeps the full clearance.
    let full = query
        .keep
        .as_ref()
        .filter(|k| k.beyond_ramp(a, b))
        .map(|k| k.clearance);
    for p in 0..passes {
        let mut margin = [full.unwrap_or(0.0); LANES];
        for (l, out) in s.states.chunks_mut(n).enumerate() {
            state(a, b, (l + 1) * passes - p, total, out);
            if let (Some(keep), None) = (&query.keep, full) {
                margin[l] = keep.margin(out);
            }
        }
        let region = query.region.as_deref();
        let (states, apart) = (&s.states, [0.0; LANES]);
        let kept = if HELD {
            lanes.keeps_held_with::<S, false>(
                simd,
                world,
                states,
                margin,
                apart,
                region,
                &mut s.lanes,
            )
        } else {
            lanes.keeps_with::<S, false>(simd, world, states, margin, apart, region, &mut s.lanes)
        };
        if !kept {
            return false;
        }
    }
    true
}

/// The passes an edge from `a` to `b` takes: `LANES` states each.
pub(crate) fn passes(a: &[f32], b: &[f32], spacing: f32) -> usize {
    ((rrt::distance(a, b) / (LANES as f32 * spacing)).ceil() as usize).max(1)
}

/// State `m` of `total` along the edge from `a` to `b`, into `out`.
#[inline]
pub(crate) fn state(a: &[f32], b: &[f32], m: usize, total: usize, out: &mut [f32]) {
    let t = m as f32 / total as f32;
    for ((o, x), y) in out.iter_mut().zip(a).zip(b) {
        *o = x + (y - x) * t;
    }
}

/// `Lanes::keeps_with` keeping `keep`'s clearance between links too, as a spline's states do: out
/// of the searches' loop, which it would grow by half inlined there, and entered at the search's
/// SIMD level again (`vectorize`), so it runs at that level.
// Inlined, the `latency` example's CPU plans of 16 problems took 1% to 3.4% longer on a Ryzen AI
// Max+ 395 at sixteen codegen units, and its other plans, and all at one codegen unit, from 1.4%
// less to 1.6% longer, on a loaded machine; unmeasured on Apple silicon.
#[inline(never)]
fn keeps_apart<S: Simd, const HELD: bool>(
    simd: S,
    lanes: &Lanes,
    world: &CpuWorld,
    q: &[f32],
    keep: &Keep,
    region: Option<&Region>,
    s: &mut LaneScratch,
) -> bool {
    simd.vectorize(
        #[inline(always)]
        || {
            let mut margin = [0.0; LANES];
            let mut apart = [0.0; LANES];
            for ((m, a), c) in margin.iter_mut().zip(&mut apart).zip(q.chunks(lanes.dof())) {
                (*m, *a) = keep.margins(c);
            }
            if HELD {
                lanes.keeps_held_with::<S, true>(simd, world, q, margin, apart, region, s)
            } else {
                lanes.keeps_with::<S, true>(simd, world, q, margin, apart, region, s)
            }
        },
    )
}

#[cfg(test)]
mod tests {
    use glam::{Quat, Vec3};

    use super::*;
    use crate::device::{self, Device};
    use crate::fixtures;
    use crate::rng::Rng;
    use crate::robot::Robot;
    use crate::types::{Pose, WorldId};
    use crate::world::{Obstacle, Shape, World};

    fn devices(robot: &Robot) -> Vec<Device> {
        let mut out = vec![Device::cpu(robot).unwrap()];
        let gpu =
            Device::gpu(robot).or_else(|e| match e.to_string().contains("software renderer") {
                true => Device::gpu_named(robot, "llvmpipe"),
                false => Err(e),
            });
        match gpu {
            Ok(gpu) => out.push(gpu),
            Err(e) if std::env::var("BATCHPLAN_REQUIRE_GPU").is_err() => {
                eprintln!("skipping GPU: {e}")
            }
            Err(e) => panic!("no GPU: {e}"),
        }
        out
    }

    struct Asker {
        queries: Vec<EdgeQuery>,
        answers: Vec<usize>,
    }

    impl Search for Asker {
        fn request(&mut self, _: &mut Vec<f32>) -> Option<EdgeQuery> {
            self.queries.get(self.answers.len()).cloned()
        }

        fn answer(&mut self, answer: usize) {
            self.answers.push(answer);
        }
    }

    /// Answers on every device match a check of every state, and each other.
    #[test]
    fn every_device_answers_edge_queries_alike() {
        let robot = fixtures::panda();
        let n = robot.dof();
        let world = World::new(vec![
            Obstacle::cuboid(Vec3::new(0.5, 0.0, 0.4), Vec3::new(0.05, 0.3, 0.2)),
            Obstacle::sphere(Vec3::new(0.0, 0.5, 0.5), 0.15),
            Obstacle::new(
                Shape::Capsule {
                    radius: 0.06,
                    half_length: 0.2,
                },
                Pose::new(Vec3::new(-0.3, -0.3, 0.6), Quat::from_rotation_x(1.0)),
            ),
        ]);
        let spacing = 0.03;
        let mut rng = Rng::new(9);
        let mut random = || -> Vec<f32> {
            (0..n)
                .map(|j| rng.range(robot.lower[j], robot.upper[j]))
                .collect()
        };
        let queries: Vec<EdgeQuery> = (0..400)
            .map(|i| {
                let k = 1 + i % 4;
                let edges: Vec<f32> = (0..k).flat_map(|_| [random(), random()].concat()).collect();
                let wanted = [Wanted::Prefix, Wanted::FirstValid, Wanted::RobotPrefix][i % 3];
                EdgeQuery {
                    world: i % 2,
                    edges,
                    wanted: Some(wanted),
                    spacing,
                    keep: None,
                    region: None,
                    held: None,
                }
            })
            .collect();
        let mut answers = vec![];
        for device in devices(&robot) {
            let worlds = device.upload(&[world.clone(), World::default()]).unwrap();
            // Four searches asking their queries in turn, run at once.
            let mut askers: Vec<Asker> = queries
                .chunks(100)
                .map(|q| Asker {
                    queries: q.to_vec(),
                    answers: vec![],
                })
                .collect();
            let mut searches: Vec<&mut dyn Search> =
                askers.iter_mut().map(|a| a as &mut dyn Search).collect();
            device.search(&worlds, &mut searches, None).unwrap();
            let got: Vec<usize> = askers.into_iter().flat_map(|a| a.answers).collect();
            // Every state of every edge, checked one by one.
            let (mut valid_edges, mut invalid_edges) = (0, 0);
            for (query, &answer) in queries.iter().zip(&got) {
                let world = if query.wanted == Some(Wanted::RobotPrefix) {
                    1
                } else {
                    query.world
                };
                let valid: Vec<bool> = (0..query.count(n))
                    .map(|i| {
                        let (a, b) = query.edge(i, n);
                        let total = LANES * passes(a, b, spacing);
                        let mut q = vec![0.0; total * n];
                        for (m, out) in q.chunks_mut(n).enumerate() {
                            state(a, b, m + 1, total, out);
                        }
                        let clear = device
                            .clearance(&worlds, &vec![WorldId(world); total], &q, &[])
                            .unwrap();
                        clear
                            .into_iter()
                            .all(|c| device::collision_free([c.world, c.self_collision]))
                    })
                    .collect();
                valid_edges += valid.iter().filter(|&&v| v).count();
                invalid_edges += valid.iter().filter(|&&v| !v).count();
                let expected = match query.wanted.unwrap() {
                    Wanted::Prefix | Wanted::RobotPrefix => {
                        valid.iter().take_while(|&&v| v).count()
                    }
                    Wanted::FirstValid => valid.iter().position(|&v| v).unwrap_or(valid.len()),
                };
                assert_eq!(answer, expected, "{}: {query:?}", device.name());
            }
            assert!(
                valid_edges > 50 && invalid_edges > 50,
                "{valid_edges} valid and {invalid_edges} invalid edges"
            );
            answers.push(got);
        }
        if let [cpu, gpu] = &answers[..] {
            assert_eq!(cpu, gpu, "the devices answer differently");
        }
    }

    /// An edge that passes within the clearance of an obstacle fails to keep it, unless the
    /// clearance has ramped down near the path's ends; without a clearance it is free.
    #[test]
    fn edges_keep_their_clearance_away_from_the_ends() {
        let robot = fixtures::panda();
        let q = robot.default_q().to_vec();
        let hand = robot.link_pose(&q, "panda_hand").unwrap().position;
        // A ball 8 mm from the hand's spheres, measured on the device.
        let ball = |gap: f32| {
            World::new(vec![Obstacle::sphere(
                hand + Vec3::new(0.0, 0.0, 0.2 + gap),
                0.1,
            )])
        };
        let cpu = Device::cpu(&robot).unwrap();
        let probe = cpu.upload(&[ball(0.0)]).unwrap();
        let touching = cpu.clearance(&probe, &[WorldId(0)], &q, &[]).unwrap()[0].world;
        let world = ball(0.008 - touching);
        let near: Vec<f32> = q.iter().map(|v| v + 1e-3).collect();
        let far: Vec<f32> = q.iter().map(|v| v + 2.0).collect();
        let keep = |ends: Vec<Vec<f32>>| {
            Some(Arc::new(Keep {
                clearance: 0.01,
                apart: 0.0,
                ramp: 0.5,
                ends,
            }))
        };
        let query = |keep| EdgeQuery {
            world: 0,
            edges: [&q[..], &near].concat(),
            wanted: Some(Wanted::Prefix),
            spacing: 0.01,
            keep,
            region: None,
            held: None,
        };
        let queries = vec![
            query(None),
            query(keep(vec![far.clone()])),
            query(keep(vec![q.clone(), far])),
        ];
        for device in devices(&robot) {
            let worlds = device.upload(std::slice::from_ref(&world)).unwrap();
            let clear = device.clearance(&worlds, &[WorldId(0)], &q, &[]).unwrap()[0].world;
            assert!(
                clear > 0.005 && clear < 0.01,
                "{}: the edge should pass 5-10 mm from the ball, not {clear}",
                device.name()
            );
            let mut asker = Asker {
                queries: queries.clone(),
                answers: vec![],
            };
            device
                .search(&worlds, &mut [&mut asker as &mut dyn Search], None)
                .unwrap();
            assert_eq!(
                asker.answers,
                [1, 0, 1],
                "{}: free, too close, near an end",
                device.name()
            );
        }
    }

    fn panda_ring(count: usize) -> Robot {
        use std::collections::HashMap;
        use std::f32::consts::{PI, TAU};

        use crate::robot::{CollisionModel, Part, RobotOptions};

        let one = fixtures::panda_options();
        let parts: Vec<_> = (0..count)
            .map(|arm| {
                let angle = TAU * arm as f32 / count as f32;
                Part {
                    path: fixtures::PANDA.into(),
                    prefix: format!("arm{arm}_"),
                    base: Pose::new(
                        0.55 * Vec3::new(angle.cos(), angle.sin(), 0.0),
                        Quat::from_rotation_z(angle + PI),
                    ),
                }
            })
            .collect();
        let prefixed = |map: &HashMap<String, f32>| {
            parts
                .iter()
                .flat_map(|p| {
                    map.iter()
                        .map(move |(j, v)| (format!("{}{j}", p.prefix), *v))
                })
                .collect()
        };
        let spheres = one
            .collision_model
            .as_ref()
            .expect("panda_options loads spheres");
        let models: Vec<_> = parts.iter().map(|p| (p.prefix.as_str(), spheres)).collect();
        let ready: HashMap<String, f32> = [0.0, -1.3, 0.0, -2.5, 0.0, 1.5, 0.8]
            .iter()
            .enumerate()
            .map(|(k, &q)| (format!("panda_joint{}", k + 1), q))
            .collect();
        let options = RobotOptions {
            ee_links: (0..count).map(|arm| format!("arm{arm}_ee_link")).collect(),
            default_q: prefixed(&ready),
            lock_joints: prefixed(&one.lock_joints),
            collision_model: Some(CollisionModel::assemble(&models)),
            ..Default::default()
        };
        Robot::assemble(&parts, &options).expect("assembled Panda ring")
    }

    fn two_ur5e_clustered() -> Robot {
        use crate::robot::{Part, RobotOptions};
        use crate::spheres::SphereOptions;

        let ur5e = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/ur5e/ur_description/urdf/ur5e.urdf"
        );
        let parts = [
            Part {
                path: ur5e.into(),
                prefix: "left_".into(),
                base: Pose::new(Vec3::new(0.0, 0.45, 0.0), Quat::IDENTITY),
            },
            Part {
                path: ur5e.into(),
                prefix: "right_".into(),
                base: Pose::new(Vec3::new(0.0, -0.45, 0.0), Quat::IDENTITY),
            },
        ];
        let options = RobotOptions {
            ee_links: vec!["left_tool0".into(), "right_tool0".into()],
            spheres: SphereOptions {
                budget: Some(512),
                ..Default::default()
            },
            ..Default::default()
        };
        let robot = Robot::assemble(&parts, &options).expect("assembled dense two-UR5e");
        assert!(
            robot.has_clusters,
            "budget 512 on two UR5e must split links into spatial clusters"
        );
        robot
    }

    /// Stationary links determined solely by held joints are evaluated for forward kinematics once
    /// and placed at most once across all passes and consecutive queries sharing those held values,
    /// and re-evaluated once a held joint changes.
    #[test]
    fn held_links_are_placed_at_most_once_across_passes_and_queries() {
        use crate::types::Hand;

        let robot = panda_ring(3);
        let lanes = Lanes::new(&robot);
        let arm0 = robot.hand_joints(Hand(0));
        let held_mask: Arc<[bool]> = Arc::from(
            (0..robot.dof())
                .map(|j| !arm0.contains(&j))
                .collect::<Vec<_>>(),
        );
        let start = robot.default_q().to_vec();
        let mut mid = start.clone();
        mid[arm0[0]] += 0.6;
        let mut end = mid.clone();
        end[arm0[0]] += 0.6;
        // Put a ball close to stationary arm 1's hand so its bounding sphere is entered (triggering
        // `place` on a stationary link) without colliding.
        let arm1_hand = robot.link_pose(&start, "arm1_panda_hand").unwrap().position;
        let cpu = Device::cpu(&robot).unwrap();
        let probe_ball = |gap: f32| {
            World::new(vec![Obstacle::sphere(
                arm1_hand + Vec3::new(0.0, 0.0, 0.2 + gap),
                0.1,
            )])
        };
        let probe = cpu.upload(&[probe_ball(0.0)]).unwrap();
        let touching = cpu.clearance(&probe, &[WorldId(0)], &start, &[]).unwrap()[0].world;
        let world = probe_ball(0.015 - touching);
        let prepared = crate::cpu::prepare(&robot, &[world]).unwrap();

        let q1 = EdgeQuery {
            world: 0,
            edges: [&start[..], &mid].concat(),
            wanted: Some(Wanted::Prefix),
            spacing: 0.02,
            keep: None,
            region: None,
            held: Some(held_mask.clone()),
        };
        let q2 = EdgeQuery {
            world: 0,
            edges: [&mid[..], &end].concat(),
            wanted: Some(Wanted::Prefix),
            spacing: 0.02,
            keep: None,
            region: None,
            held: Some(held_mask.clone()),
        };
        assert!(
            passes(&start, &mid, 0.02) >= 3 && passes(&mid, &end, 0.02) >= 3,
            "each edge must span several lane passes"
        );

        let mut scratch = EdgeScratch::new(&lanes);
        scratch.lanes.reset_counts();
        let mut asker = Asker {
            queries: vec![q1, q2],
            answers: vec![],
        };
        run(
            &mut asker,
            &robot,
            &lanes,
            &prepared,
            None,
            None,
            None,
            &mut scratch,
        );
        assert_eq!(asker.answers, [1, 1], "both edges must be collision-free");

        let static_links: Vec<usize> = (0..robot.links.len())
            .filter(|&i| robot.links[i].chain.is_empty())
            .collect();
        let stationary_links: Vec<usize> = (0..robot.links.len())
            .filter(|&i| {
                !robot.links[i].chain.is_empty() && robot.chain(i).all(|(_, dof)| held_mask[dof])
            })
            .collect();
        let mut collision_link = vec![false; robot.links.len()];
        for i in (0..robot.links.len()).rev() {
            if robot.sphere_ranges[i][1] > 0 {
                collision_link[i] = true;
            }
            if collision_link[i]
                && let Some(p) = robot.links[i].parent
            {
                collision_link[p] = true;
            }
        }
        let moving_collision_links: Vec<usize> = (0..robot.links.len())
            .filter(|&i| {
                !robot.links[i].chain.is_empty()
                    && !stationary_links.contains(&i)
                    && collision_link[i]
            })
            .collect();
        let moving_region_only_links: Vec<usize> = (0..robot.links.len())
            .filter(|&i| {
                !robot.links[i].chain.is_empty()
                    && !stationary_links.contains(&i)
                    && !collision_link[i]
            })
            .collect();
        let fk = scratch.lanes.fk_evals();
        let placed = scratch.lanes.placements();
        for &link in &static_links {
            assert_eq!(
                fk[link], 0,
                "static link {} should be precomputed once in scratch, got {} FK evals",
                robot.links[link].name, fk[link]
            );
        }
        for &link in &stationary_links {
            assert_eq!(
                fk[link], 1,
                "stationary link {} had FK evaluated {} times across two multi-pass queries",
                robot.links[link].name, fk[link]
            );
            assert!(
                placed[link] <= 1,
                "stationary link {} was placed {} times across two multi-pass queries",
                robot.links[link].name,
                placed[link]
            );
        }
        assert!(
            stationary_links.iter().any(|&link| placed[link] == 1),
            "at least one stationary link must have had its spheres placed once by the nearby ball"
        );
        for &link in &moving_collision_links {
            assert!(
                fk[link] >= 6,
                "moving collision link {} should run FK on every pass, got {}",
                robot.links[link].name,
                fk[link]
            );
        }
        for &link in &moving_region_only_links {
            assert_eq!(
                fk[link], 0,
                "unconstrained query should skip dead-end link {}, got {} FK evals",
                robot.links[link].name, fk[link]
            );
        }

        // Changing one held joint invalidates the cache and recomputes stationary links once more.
        let arm1 = robot.hand_joints(Hand(1));
        let mut shifted = start;
        shifted[arm1[0]] += 0.1;
        let mut shifted_end = shifted.clone();
        shifted_end[arm0[0]] += 0.2;
        let mut asker2 = Asker {
            queries: vec![EdgeQuery {
                world: 0,
                edges: [&shifted[..], &shifted_end].concat(),
                wanted: Some(Wanted::Prefix),
                spacing: 0.02,
                keep: None,
                region: None,
                held: Some(held_mask),
            }],
            answers: vec![],
        };
        run(
            &mut asker2,
            &robot,
            &lanes,
            &prepared,
            None,
            None,
            None,
            &mut scratch,
        );
        for &link in &stationary_links {
            assert_eq!(
                scratch.lanes.fk_evals()[link],
                2,
                "stationary link {} must recompute once when a held joint moves",
                robot.links[link].name
            );
        }
    }

    /// Stationary-against-stationary pairs and stationary links against the world (including
    /// ramped clearance and inter-link margins) are still checked once, so colliding held arms are
    /// refused.
    #[test]
    fn held_stationary_collisions_and_margin_ramps_are_still_checked_once() {
        use crate::trajopt::{PlanFailure, PlanOptions, PlanProblem};
        use crate::types::Hand;

        let robot = panda_ring(3);
        let cpu = Device::cpu(&robot).unwrap();
        let arm0 = robot.hand_joints(Hand(0));
        let hold_others: Vec<usize> = (0..robot.dof()).filter(|j| !arm0.contains(j)).collect();
        let held_mask: Arc<[bool]> = Arc::from(
            (0..robot.dof())
                .map(|j| !arm0.contains(&j))
                .collect::<Vec<_>>(),
        );

        // Find a configuration where stationary arms 1 and 2 collide with each other while arm 0
        // stays withdrawn and clear.
        let empty = cpu.upload(&[World::default()]).unwrap();
        let mut rng = Rng::new(42);
        let mut q_self = None;
        for _ in 0..4000 {
            let mut q = robot.default_q().to_vec();
            for h in [Hand(1), Hand(2)] {
                for j in robot.hand_joints(h) {
                    q[j] = rng.range(robot.lower[j], robot.upper[j]);
                }
            }
            let c = cpu.clearance(&empty, &[WorldId(0)], &q, &[]).unwrap()[0];
            if c.self_collision < -0.01 {
                q_self = Some(q);
                break;
            }
        }
        let q_self = q_self.expect("arms 1 and 2 can reach each other on the 0.55 m ring");
        let mut q_self_goal = q_self.clone();
        q_self_goal[arm0[0]] += 0.2;
        let query_self = |held| EdgeQuery {
            world: 0,
            edges: [&q_self[..], &q_self_goal].concat(),
            wanted: Some(Wanted::Prefix),
            spacing: 0.02,
            keep: None,
            region: None,
            held,
        };
        let mut ask_held = Asker {
            queries: vec![query_self(Some(held_mask.clone()))],
            answers: vec![],
        };
        let mut ask_full = Asker {
            queries: vec![query_self(None)],
            answers: vec![],
        };
        cpu.search(
            &empty,
            &mut [
                &mut ask_held as &mut dyn Search,
                &mut ask_full as &mut dyn Search,
            ],
            None,
        )
        .unwrap();
        assert_eq!(
            ask_held.answers,
            [0],
            "stationary arms colliding with each other must be refused"
        );
        assert_eq!(ask_held.answers, ask_full.answers, "held matches unheld");
        let problem = PlanProblem {
            hold: hold_others,
            ..PlanProblem::new(q_self, q_self_goal)
        };
        let planned = crate::plan(&cpu, &empty, &[problem], &PlanOptions::default()).unwrap();
        assert!(
            matches!(planned.at(0), Err(PlanFailure::StartCollides { .. })),
            "plan must refuse a start whose stationary arms collide, got {:?}",
            planned.at(0)
        );

        // A stationary arm 5 mm from a world ball passes at margin 0 and near the ramp end, then
        // fails once the moving arm moves far enough for `Keep`'s margin to ramp above 5 mm.
        let q_ok = robot.default_q().to_vec();
        let arm1_hand = robot.link_pose(&q_ok, "arm1_panda_hand").unwrap().position;
        let ball = |gap: f32| {
            World::new(vec![Obstacle::sphere(
                arm1_hand + Vec3::new(0.0, 0.0, 0.25 + gap),
                0.1,
            )])
        };
        let mut gap = 0.0;
        for _ in 0..4 {
            let probe = cpu.upload(&[ball(gap)]).unwrap();
            let c = cpu.clearance(&probe, &[WorldId(0)], &q_ok, &[]).unwrap()[0].world;
            gap += 0.005 - c;
        }
        let worlds = cpu.upload(&[ball(gap)]).unwrap();
        let clear = cpu.clearance(&worlds, &[WorldId(0)], &q_ok, &[]).unwrap()[0].world;
        assert!(
            clear > 0.003 && clear < 0.007,
            "stationary arm 1 should be ~5 mm from the ball, got {clear}"
        );
        let mut q_near = q_ok.clone();
        q_near[arm0[0]] += 0.02;
        let mut q_far = q_ok.clone();
        q_far[arm0[0]] += 1.0;
        let keep = Some(Arc::new(Keep {
            clearance: 0.015,
            apart: 0.0,
            ramp: 0.5,
            ends: vec![q_ok.clone()],
        }));
        let ramp_queries = |held: Option<Arc<[bool]>>| {
            vec![
                EdgeQuery {
                    world: 0,
                    edges: [&q_ok[..], &q_far].concat(),
                    wanted: Some(Wanted::Prefix),
                    spacing: 0.02,
                    keep: None,
                    region: None,
                    held: held.clone(),
                },
                EdgeQuery {
                    world: 0,
                    edges: [&q_ok[..], &q_near].concat(),
                    wanted: Some(Wanted::Prefix),
                    spacing: 0.02,
                    keep: keep.clone(),
                    region: None,
                    held: held.clone(),
                },
                EdgeQuery {
                    world: 0,
                    edges: [&q_ok[..], &q_far].concat(),
                    wanted: Some(Wanted::Prefix),
                    spacing: 0.02,
                    keep: keep.clone(),
                    region: None,
                    held,
                },
            ]
        };
        let mut ask_held = Asker {
            queries: ramp_queries(Some(held_mask.clone())),
            answers: vec![],
        };
        let mut ask_full = Asker {
            queries: ramp_queries(None),
            answers: vec![],
        };
        cpu.search(
            &worlds,
            &mut [
                &mut ask_held as &mut dyn Search,
                &mut ask_full as &mut dyn Search,
            ],
            None,
        )
        .unwrap();
        assert_eq!(
            ask_held.answers,
            [1, 1, 0],
            "stationary link must pass at 0 and 0.6 mm margin and fail once margin ramps to 15 mm"
        );
        assert_eq!(ask_held.answers, ask_full.answers, "held matches unheld");

        // Stationary pair separated by 1–6 mm: free at apart=0, refused once apart ramps to 20 mm.
        let mut q_close = None;
        for _ in 0..4000 {
            let mut q = robot.default_q().to_vec();
            for h in [Hand(1), Hand(2)] {
                for j in robot.hand_joints(h) {
                    q[j] = rng.range(robot.lower[j], robot.upper[j]);
                }
            }
            let c = cpu.clearance(&empty, &[WorldId(0)], &q, &[]).unwrap()[0];
            if c.self_collision > 0.001 && c.self_collision < 0.008 {
                q_close = Some(q);
                break;
            }
        }
        let q_close = q_close.expect("arms 1 and 2 can rest within 1–8 mm of each other");
        let mut q_close_far = q_close.clone();
        q_close_far[arm0[0]] += 1.0;
        let apart_keep = Some(Arc::new(Keep {
            clearance: 0.0,
            apart: 0.02,
            ramp: 0.5,
            ends: vec![q_close.clone()],
        }));
        let apart_queries = |held: Option<Arc<[bool]>>| {
            vec![
                EdgeQuery {
                    keep: None,
                    held: held.clone(),
                    ..EdgeQuery::states(0, q_close.clone())
                },
                EdgeQuery {
                    keep: apart_keep.clone(),
                    held,
                    ..EdgeQuery::states(0, [&q_close[..], &q_close_far].concat())
                },
            ]
        };
        let mut ask_held = Asker {
            queries: apart_queries(Some(held_mask)),
            answers: vec![],
        };
        let mut ask_full = Asker {
            queries: apart_queries(None),
            answers: vec![],
        };
        cpu.search(
            &empty,
            &mut [
                &mut ask_held as &mut dyn Search,
                &mut ask_full as &mut dyn Search,
            ],
            None,
        )
        .unwrap();
        assert_eq!(
            ask_held.answers,
            [1, 0],
            "stationary pair must fail once `apart` exceeds its clearance"
        );
        assert_eq!(ask_held.answers, ask_full.answers, "held matches unheld");
    }

    /// On random held legs and state queries across unclustered and clustered multi-arm robots,
    /// with primitives, distance grids, guarded touches, clearances, inter-link margins and hand
    /// constraints, the held check matches the whole-robot check identically on every query.
    #[test]
    fn held_queries_match_whole_robot_check_on_random_legs() {
        use crate::constraint::{HandConstraint, Region};
        use crate::sdf::SdfGrid;
        use crate::types::{Hand, ObstacleId};
        use crate::world::Touch;

        let side = 12;
        let voxel = 0.05;
        let origin = Vec3::new(-0.3, -0.3, 0.1);
        let distances: Vec<f32> = (0..side * side * side)
            .map(|i| {
                let p = origin
                    + Vec3::new(
                        (i % side) as f32,
                        (i / side % side) as f32,
                        (i / (side * side)) as f32,
                    ) * voxel;
                p.distance(Vec3::new(0.0, 0.0, 0.4)) - 0.12
            })
            .collect();
        let grid =
            Arc::new(SdfGrid::try_new([side as u32; 3], voxel, origin, &distances).expect("grid"));
        let base_world = World::new(vec![
            Obstacle::cuboid(Vec3::new(0.0, 0.0, 0.05), Vec3::new(0.25, 0.25, 0.05)),
            Obstacle::sphere(Vec3::new(0.15, -0.1, 0.45), 0.12),
            Obstacle::new(
                Shape::Capsule {
                    radius: 0.05,
                    half_length: 0.18,
                },
                Pose::new(Vec3::new(-0.2, 0.15, 0.45), Quat::from_rotation_x(0.8)),
            ),
            Obstacle::new(Shape::Sdf { grid }, Pose::new(Vec3::ZERO, Quat::IDENTITY)),
        ]);

        for robot in [panda_ring(4), two_ur5e_clustered()] {
            let n = robot.dof();
            let hands = robot.hands();
            let arm_joints: Vec<Vec<usize>> =
                (0..hands).map(|h| robot.hand_joints(Hand(h))).collect();
            let mut guarded = base_world.clone();
            let link_a = robot.ee_link(Hand(0)).to_owned();
            let link_b = robot.ee_link(Hand(1)).to_owned();
            guarded[ObstacleId(0)].touch.push(Touch {
                clearance: Some(-0.02),
                ..Touch::new([link_a.as_str()])
            });
            guarded[ObstacleId(1)].touch.push(Touch {
                clearance: Some(0.025),
                ..Touch::new([link_b.as_str()])
            });
            guarded[ObstacleId(3)].touch.push(Touch {
                clearance: Some(0.02),
                ..Touch::new([link_a.as_str()])
            });
            let scenes = [base_world.clone(), guarded, World::default()];
            let mut rng = Rng::new(101 + hands as u64);
            let rand_q = |rng: &mut Rng| -> Vec<f32> {
                (0..n)
                    .map(|j| rng.range(robot.lower[j].max(-3.0), robot.upper[j].min(3.0)))
                    .collect()
            };
            let mut queries_held = vec![];
            let mut queries_full = vec![];
            let mut base = rand_q(&mut rng);
            for i in 0..160 {
                // Keep the same base and held arm for bursts of 4 queries to exercise cache hits,
                // then switch arms and base values to exercise invalidation.
                if i % 4 == 0 {
                    base = rand_q(&mut rng);
                }
                let moving_arm = (i / 4) % hands;
                let held_vec: Vec<bool> = (0..n)
                    .map(|j| !arm_joints[moving_arm].contains(&j))
                    .collect();
                let held_mask: Arc<[bool]> = Arc::from(held_vec.as_slice());
                let mut variant = || {
                    let mut q = base.clone();
                    for &j in &arm_joints[moving_arm] {
                        q[j] = rng.range(robot.lower[j].max(-3.0), robot.upper[j].min(3.0));
                    }
                    q
                };
                let world = i % 3;
                let keep = match i % 5 {
                    0 => None,
                    1 | 2 => Some(Arc::new(Keep {
                        clearance: 0.015,
                        apart: 0.0,
                        ramp: 0.5,
                        ends: vec![base.clone()],
                    })),
                    _ => Some(Arc::new(Keep {
                        clearance: 0.01,
                        apart: 0.005,
                        ramp: 0.5,
                        ends: vec![base.clone()],
                    })),
                };
                let region = (i % 7 == 0).then(|| {
                    let pose = robot.ee_pose(&base, Hand(moving_arm));
                    let c = HandConstraint {
                        position: Vec3::splat(0.35),
                        tilt: 0.8,
                        twist: 1.0,
                        ..HandConstraint::new(Hand(moving_arm), pose)
                    };
                    Arc::new(Region::new(&robot, &[c]))
                });
                let (wanted, mut edges) = if i % 4 == 3 {
                    let count = 3 + i % 10;
                    let edges: Vec<f32> = (0..count).flat_map(|_| variant()).collect();
                    (None, edges)
                } else {
                    let k = 1 + i % 3;
                    let edges: Vec<f32> = (0..k)
                        .flat_map(|_| [variant(), variant()].concat())
                        .collect();
                    let w = [Wanted::Prefix, Wanted::FirstValid, Wanted::RobotPrefix][i % 3];
                    (Some(w), edges)
                };
                // Periodically perturb a marked-held joint in one configuration (as continuous
                // wrapping or subnormal rounding can) to verify eligibility falls back cleanly.
                if i % 11 == 0
                    && edges.len() >= 2 * n
                    && let Some(j_held) = held_vec.iter().position(|&h| h)
                {
                    edges[n + j_held] = 0.0;
                }
                let q = EdgeQuery {
                    world,
                    edges,
                    wanted,
                    spacing: 0.08,
                    keep,
                    region,
                    held: Some(held_mask),
                };
                queries_full.push(EdgeQuery {
                    held: None,
                    ..q.clone()
                });
                queries_held.push(q);
            }

            let device = Device::cpu(&robot).unwrap();
            let worlds = device.upload(&scenes).unwrap();
            let mut ask_held = Asker {
                queries: queries_held,
                answers: vec![],
            };
            let mut ask_full = Asker {
                queries: queries_full,
                answers: vec![],
            };
            device
                .search(
                    &worlds,
                    &mut [
                        &mut ask_held as &mut dyn Search,
                        &mut ask_full as &mut dyn Search,
                    ],
                    None,
                )
                .unwrap();
            assert_eq!(
                ask_held.answers,
                ask_full.answers,
                "{}: held answers diverged from whole-robot check",
                robot.name()
            );
            let nonzero = ask_held.answers.iter().filter(|&&a| a > 0).count();
            let zero = ask_held.answers.iter().filter(|&&a| a == 0).count();
            assert!(
                nonzero > 20 && zero > 20,
                "{}: expected both free and blocked queries, got {nonzero} nonzero / {zero} zero",
                robot.name()
            );
        }
    }

    /// A held angle of 2^-24 rad clears the obstacle, but rounding it to zero hits it. The edge
    /// checker must reject that changed endpoint even when its joint is marked held.
    #[test]
    fn held_wrapped_continuous_joint_cannot_miss_collision() {
        use std::collections::BTreeMap;

        use crate::robot::{CollisionModel, RobotOptions};
        use crate::rrt::{RrtOptions, RrtProblem, connect};

        let urdf = r#"<robot name="continuous_lever">
            <link name="base"/>
            <link name="mover"/>
            <link name="lever"/>
            <joint name="j0" type="revolute">
                <parent link="base"/><child link="mover"/>
                <axis xyz="0 0 1"/><limit lower="-1" upper="1" effort="1" velocity="1"/>
            </joint>
            <joint name="j1" type="continuous">
                <parent link="base"/><child link="lever"/>
                <axis xyz="0 0 1"/><limit effort="1" velocity="1"/>
            </joint>
        </robot>"#;
        let model = CollisionModel {
            spheres: BTreeMap::from([
                ("mover".into(), vec![[0.0, 0.0, 2.0, 0.01]]),
                ("lever".into(), vec![[1.0, 0.0, 0.0, 0.01]]),
            ]),
            ..Default::default()
        };
        let robot = Robot::from_urdf(
            urdf,
            &RobotOptions {
                ee_links: vec!["mover".into()],
                collision_model: Some(model),
                ..Default::default()
            },
        )
        .unwrap();

        let q = 2.0f32.powi(-24);
        let start = vec![0.0, q];
        let goal = vec![0.5, q];
        // The edge produced when turn normalization used to round the held angle down to zero.
        let wrapped = [goal[0], 0.0];

        let obstacle = Obstacle::sphere(Vec3::new(1.0, -0.02 + 3.0e-8, 0.0), 0.01);
        let world = World::new(vec![obstacle]);
        let cpu = Device::cpu(&robot).unwrap();
        let worlds = cpu.upload(&[world]).unwrap();
        let c_start = cpu.clearance(&worlds, &[WorldId(0)], &start, &[]).unwrap()[0];
        let c_goal = cpu.clearance(&worlds, &[WorldId(0)], &goal, &[]).unwrap()[0];
        let c_wrapped = cpu
            .clearance(&worlds, &[WorldId(0)], &wrapped, &[])
            .unwrap()[0];
        assert!(
            c_start.world > 0.0 && c_goal.world > 0.0,
            "start ({}) and goal ({}) must be clear at q = 2^-24",
            c_start.world,
            c_goal.world
        );
        assert!(
            c_wrapped.world < 0.0,
            "wrapped endpoint must penetrate at j1 = 0, got {}",
            c_wrapped.world
        );

        // Direct EdgeQuery with differing generated value on marked-held joint 1.
        let held_mask: Arc<[bool]> = Arc::from([false, true].as_slice());
        let edge = [&start[..], &wrapped].concat();
        let make_query = |held| EdgeQuery {
            world: 0,
            edges: edge.clone(),
            wanted: Some(Wanted::Prefix),
            spacing: 0.05,
            keep: None,
            region: None,
            held,
        };
        let mut ask_held = Asker {
            queries: vec![make_query(Some(held_mask))],
            answers: vec![],
        };
        let mut ask_full = Asker {
            queries: vec![make_query(None)],
            answers: vec![],
        };
        cpu.search(
            &worlds,
            &mut [
                &mut ask_held as &mut dyn Search,
                &mut ask_full as &mut dyn Search,
            ],
            None,
        )
        .unwrap();
        assert_eq!(ask_full.answers, [0], "whole-robot check must reject edge");
        assert_eq!(
            ask_held.answers, ask_full.answers,
            "cached check must not miss endpoint collision when a marked joint wraps"
        );

        // End-to-end RRT-Connect holding joint 1 (where Stage::Straight calls turn_toward).
        let problem = RrtProblem {
            world: 0,
            start,
            goals: vec![goal],
            hold: vec![1],
            constraints: vec![],
        };
        let o = RrtOptions {
            max_iterations: 64,
            ..Default::default()
        };
        let found = connect(&cpu, &worlds, &[problem], &o);
        let path = found[0]
            .as_ref()
            .expect("the edge at the held angle is free");
        for cfg in path.chunks(robot.dof()) {
            assert_eq!(cfg[1], q, "the generated path keeps the exact held angle");
            let c = cpu.clearance(&worlds, &[WorldId(0)], cfg, &[]).unwrap()[0];
            assert!(
                c.world >= 0.0,
                "returned path must not pass through colliding wrapped state {cfg:?} (clearance {})",
                c.world
            );
        }
    }

    /// A non-finite derived margin (e.g. `PlanOptions { clearance: f32::MAX }` overflowing
    /// `1.5 * clearance` to `f32::INFINITY`) must never collide with an internal blocked sentinel
    /// and falsely reject a clear edge where every link may touch the obstacle.
    #[test]
    fn held_infinite_ramp_margin_is_not_falsely_rejected() {
        use crate::Touch;
        use crate::trajopt::{PlanOptions, PlanProblem};
        use crate::types::Hand;

        let robot = panda_ring(2);
        let all_links: Vec<&str> = robot.links.iter().map(|l| l.name.as_str()).collect();
        let mut obstacle = Obstacle::sphere(Vec3::new(0.0, 0.0, 0.5), 0.15);
        obstacle.touch.push(Touch::new(all_links));
        let world = World::new(vec![obstacle]);
        let cpu = Device::cpu(&robot).unwrap();
        let worlds = cpu.upload(&[world]).unwrap();

        let arm0 = robot.hand_joints(Hand(0));
        let hold_arm1: Vec<usize> = (0..robot.dof()).filter(|j| !arm0.contains(j)).collect();
        let held_mask: Arc<[bool]> = Arc::from(
            (0..robot.dof())
                .map(|j| !arm0.contains(&j))
                .collect::<Vec<_>>(),
        );
        let start = robot.default_q().to_vec();
        let mut goal = start.clone();
        goal[arm0[0]] += 0.2;

        let keep = Some(Arc::new(Keep {
            clearance: f32::INFINITY,
            apart: 0.0,
            ramp: 0.5,
            ends: vec![start.clone()],
        }));
        let make_query = |held| EdgeQuery {
            world: 0,
            edges: [&start[..], &goal].concat(),
            wanted: Some(Wanted::Prefix),
            spacing: 0.05,
            keep: keep.clone(),
            region: None,
            held,
        };
        let mut ask_held = Asker {
            queries: vec![make_query(Some(held_mask))],
            answers: vec![],
        };
        let mut ask_full = Asker {
            queries: vec![make_query(None)],
            answers: vec![],
        };
        cpu.search(
            &worlds,
            &mut [
                &mut ask_held as &mut dyn Search,
                &mut ask_full as &mut dyn Search,
            ],
            None,
        )
        .unwrap();
        assert_eq!(ask_full.answers, [1], "whole-robot check must accept edge");
        assert_eq!(
            ask_held.answers, ask_full.answers,
            "held check must not falsely reject an infinite margin"
        );

        let problem = PlanProblem {
            hold: hold_arm1,
            ..PlanProblem::new(start, goal)
        };
        let options = PlanOptions {
            clearance: f32::MAX,
            ..Default::default()
        };
        let result = crate::plan(&cpu, &worlds, &[problem], &options).unwrap();
        assert!(
            result.at(0).is_ok(),
            "plan with clearance = f32::MAX must succeed when every link may touch the obstacle, got {:?}",
            result.at(0)
        );
    }

    /// Across repeated equal-margin queries holding the same joints, stationary world and
    /// stationary-pair checks run once, rechecking only when a margin rises above what was proved.
    #[test]
    fn held_stationary_checks_run_once_across_repeated_equal_margin_queries() {
        use crate::types::Hand;

        let robot = panda_ring(3);
        let lanes = Lanes::new(&robot);
        let arm0 = robot.hand_joints(Hand(0));
        let held_mask: Arc<[bool]> = Arc::from(
            (0..robot.dof())
                .map(|j| !arm0.contains(&j))
                .collect::<Vec<_>>(),
        );
        let start = robot.default_q().to_vec();
        let arm1_hand = robot.link_pose(&start, "arm1_panda_hand").unwrap().position;
        let world = World::new(vec![Obstacle::sphere(
            arm1_hand + Vec3::new(0.0, 0.0, 0.35),
            0.08,
        )]);
        let prepared = crate::cpu::prepare(&robot, &[world]).unwrap();

        let mut queries = vec![];
        for step in 0..4 {
            let mut goal = start.clone();
            goal[arm0[0]] += 0.1 + 0.05 * step as f32;
            queries.push(EdgeQuery {
                world: 0,
                edges: [&start[..], &goal].concat(),
                wanted: Some(Wanted::Prefix),
                spacing: 0.02,
                keep: None,
                region: None,
                held: Some(held_mask.clone()),
            });
        }
        let mut scratch = EdgeScratch::new(&lanes);
        scratch.lanes.reset_counts();
        let mut asker = Asker {
            queries,
            answers: vec![],
        };
        run(
            &mut asker,
            &robot,
            &lanes,
            &prepared,
            None,
            None,
            None,
            &mut scratch,
        );
        assert_eq!(asker.answers, [1, 1, 1, 1]);
        assert_eq!(
            scratch.lanes.stationary_world_checks(),
            1,
            "four equal-margin queries must check stationary links against the world once"
        );
        assert_eq!(
            scratch.lanes.stationary_pair_checks(),
            1,
            "four equal-margin queries must check stationary-only pairs once"
        );

        // Two more queries with a larger finite clearance ramp recheck world once (not twice) and
        // still do not recheck stationary pairs (apart stays 0). Note `run` clears cached world
        // thresholds at entry, so pass the repeated equal-margin queries in one `run`.
        let mut far = start.clone();
        far[arm0[0]] += 1.0;
        let keep_w = Some(Arc::new(Keep {
            clearance: 0.004,
            apart: 0.0,
            ramp: 0.5,
            ends: vec![start.clone()],
        }));
        let keep_a = Some(Arc::new(Keep {
            clearance: 0.004,
            apart: 0.002,
            ramp: 0.5,
            ends: vec![start.clone()],
        }));
        let mut scratch2 = EdgeScratch::new(&lanes);
        scratch2.lanes.reset_counts();
        let mut asker2 = Asker {
            queries: vec![
                EdgeQuery {
                    world: 0,
                    edges: [&start[..], &far].concat(),
                    wanted: Some(Wanted::Prefix),
                    spacing: 0.05,
                    keep: None,
                    region: None,
                    held: Some(held_mask.clone()),
                },
                EdgeQuery {
                    world: 0,
                    edges: [&start[..], &far].concat(),
                    wanted: Some(Wanted::Prefix),
                    spacing: 0.05,
                    keep: keep_w.clone(),
                    region: None,
                    held: Some(held_mask.clone()),
                },
                EdgeQuery {
                    world: 0,
                    edges: [&start[..], &far].concat(),
                    wanted: Some(Wanted::Prefix),
                    spacing: 0.05,
                    keep: keep_w,
                    region: None,
                    held: Some(held_mask.clone()),
                },
                EdgeQuery {
                    world: 0,
                    edges: [&start[..], &far].concat(),
                    wanted: None,
                    spacing: 0.05,
                    keep: keep_a.clone(),
                    region: None,
                    held: Some(held_mask.clone()),
                },
                EdgeQuery {
                    world: 0,
                    edges: [&start[..], &far].concat(),
                    wanted: None,
                    spacing: 0.05,
                    keep: keep_a,
                    region: None,
                    held: Some(held_mask),
                },
            ],
            answers: vec![],
        };
        run(
            &mut asker2,
            &robot,
            &lanes,
            &prepared,
            None,
            None,
            None,
            &mut scratch2,
        );
        assert_eq!(asker2.answers, [1, 1, 1, 2, 2]);
        assert_eq!(
            scratch2.lanes.stationary_world_checks(),
            2,
            "stationary world must check at margin 0 and once at margin 0.004, not on repeats"
        );
        assert_eq!(
            scratch2.lanes.stationary_pair_checks(),
            2,
            "stationary pairs must check at apart 0 and once at apart 0.002, not on repeats"
        );
    }
}
