//! A search over the order in which disjoint arms move. Each edge is itself a single-arm
//! RRT-Connect search on the assembled robot, holding the other joints at the parent node.

use std::collections::BTreeSet;
use std::sync::Arc;

use super::ahead::Ahead;
use super::connect::{Connect, RrtOptions, RrtProblem, Sampling};
use crate::edges::{self, EdgeQuery, Keep, Search, Wanted};
use crate::robot::Robot;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Position {
    Start,
    Parked,
    Goal,
}

struct Node {
    positions: Vec<Position>,
    next: usize,
    path_len: usize,
    sampled_tube: bool,
}

#[derive(Clone, Copy)]
enum Probe {
    Interference,
    Opening,
}

pub(crate) struct Priority<'a> {
    robot: &'a Robot,
    world: usize,
    arms: Vec<Vec<usize>>,
    holds: Vec<Vec<usize>>,
    goal: Vec<f32>,
    options: RrtOptions,
    keep: Option<Arc<Keep>>,
    leg_samples: usize,
    remaining: usize,
    probe: Option<(Probe, usize)>,
    /// When the robot-only interference probe tested every candidate move and all cleared.
    interference_clear: Option<usize>,
    probe_truncated: bool,
    sampling: Sampling,
    visited: BTreeSet<Vec<Position>>,
    stack: Vec<Node>,
    leg: Option<Box<Connect<'a>>>,
    destination: Vec<Position>,
    path: Vec<f32>,
}

impl<'a> Priority<'a> {
    pub(crate) fn new(robot: &'a Robot, search: &Connect<'_>, seed: u64) -> Option<Box<Self>> {
        if search.free_goals.len() != 1 {
            return None;
        }
        let chains = robot.independent_arms.as_deref()?;
        let mut options = RrtOptions {
            rng_seed: seed,
            range: search.range,
            resolution: search.resolution,
            max_iterations: search.max_iterations - search.iterations,
            ..RrtOptions::default()
        };
        let goal = &search.line_goal;
        let moving = chains
            .iter()
            .filter(|arm| arm.iter().any(|&j| search.start[j] != goal[j]));
        if options.max_iterations < 2
            || moving.clone().nth(2).is_none()
            || (0..goal.len())
                .any(|j| search.start[j] != goal[j] && !chains.iter().any(|arm| arm.contains(&j)))
        {
            return None;
        }
        let arms: Vec<Vec<usize>> = moving
            .map(|arm| {
                arm.iter()
                    .copied()
                    .filter(|&j| !search.is_held(j))
                    .collect()
            })
            .collect();
        let positions = vec![Position::Start; arms.len()];
        let leg_samples = options.max_iterations.div_ceil(arms.len());
        // On the 50 Reach queries per rig, successful orders spent at most 282/500 draws with
        // clearance and 3288/10000 without it. Reserving a third preserves both and leaves a
        // coupled tree search when no arm can move first.
        options.max_iterations -= options.max_iterations.div_ceil(3);
        Some(Box::new(Self {
            robot,
            world: search.world,
            holds: vec![],
            arms,
            goal: goal.clone(),
            remaining: options.max_iterations,
            probe: Some((Probe::Interference, 0)),
            interference_clear: None,
            probe_truncated: false,
            leg_samples,
            sampling: search.sampling,
            options,
            keep: search.keep.clone(),
            visited: BTreeSet::from([positions.clone()]),
            stack: vec![Node {
                positions,
                next: 0,
                path_len: goal.len(),
                sampled_tube: false,
            }],
            leg: None,
            destination: vec![],
            path: search.start.clone(),
        }))
    }

    /// Consider each arm's goal first, then a withdrawal to its default posture. Each transition
    /// advances one arm (start to parked or goal, parked to goal), so the graph has no cycles.
    fn next_leg(&mut self) -> Option<Box<Connect<'a>>> {
        let n = self.robot.dof();
        if self.holds.is_empty() {
            self.holds = self
                .arms
                .iter()
                .map(|arm| (0..n).filter(|j| !arm.contains(j)).collect())
                .collect();
        }
        let count = self.arms.len();
        loop {
            let parent = self.stack.last_mut()?;
            if parent.next == 2 * count {
                self.stack.pop();
                continue;
            }
            self.path.truncate(parent.path_len);
            let arm = parent.next % count;
            let park = parent.next >= count;
            parent.next += 1;
            let position = parent.positions[arm];
            if position == Position::Goal || (park && position == Position::Parked) {
                continue;
            }
            self.destination.clone_from(&parent.positions);
            self.destination[arm] = if park {
                Position::Parked
            } else {
                Position::Goal
            };
            if self.visited.contains(&self.destination) {
                continue;
            }
            let start = self.path[self.path.len() - n..].to_vec();
            let mut goal = start.clone();
            let toward = if park {
                self.robot.default_q()
            } else {
                &self.goal
            };
            for &j in &self.arms[arm] {
                goal[j] = toward[j];
            }
            if start == goal {
                continue;
            }
            let problem = RrtProblem {
                world: self.world,
                start,
                goals: vec![goal],
                hold: self.holds[arm].clone(),
                constraints: vec![],
            };
            let options = RrtOptions {
                max_iterations: self.remaining.min(self.leg_samples),
                ..self.options
            };
            let mut leg = Connect::new(
                self.robot,
                &problem,
                &options,
                self.sampling,
                Arc::new(Ahead::default()),
            );
            leg.keep.clone_from(&self.keep);
            return Some(Box::new(leg));
        }
    }

    /// Ordering moves can avoid an interference along the coupled line or one of the
    /// single-arm moves. Where the robot clears all of them by itself, changing the order
    /// cannot clear their world obstacles. Otherwise look for an opening in the actual world.
    fn probe(&mut self, probe: Probe, buffer: &mut Vec<f32>) -> EdgeQuery {
        let mut edges = edges::reuse(buffer);
        let start = &self.path[..self.robot.dof()];
        let mut count = 0;
        if matches!(probe, Probe::Interference) {
            edges.extend_from_slice(start);
            edges.extend_from_slice(&self.goal);
            count += 1;
        }
        self.probe_truncated = false;
        for toward in [&self.goal[..], self.robot.default_q()] {
            for arm in &self.arms {
                if arm.iter().any(|&j| start[j] != toward[j]) {
                    if count < self.remaining {
                        edges.extend_from_slice(start);
                        let offset = edges.len();
                        edges.extend_from_slice(start);
                        for &j in arm {
                            edges[offset + j] = toward[j];
                        }
                        count += 1;
                    } else {
                        self.probe_truncated = true;
                    }
                }
            }
        }
        self.probe = Some((probe, count));
        EdgeQuery {
            world: self.world,
            edges,
            spacing: self.options.resolution,
            // The robot-only interference probe checks an empty world, so world clearance is
            // unused.
            keep: match probe {
                Probe::Interference => None,
                Probe::Opening => self.keep.clone(),
            },
            region: None,
            wanted: Some(match probe {
                Probe::Interference => Wanted::RobotPrefix,
                Probe::Opening => Wanted::FirstValid,
            }),
            held: None,
        }
    }

    pub(crate) fn request(&mut self, buffer: &mut Vec<f32>) -> Option<EdgeQuery> {
        if let Some((probe, _)) = self.probe {
            if self.remaining > 0 {
                return Some(self.probe(probe, buffer));
            }
            return None;
        }
        loop {
            if self.leg.is_none() {
                if self.remaining == 0 {
                    return None;
                }
                self.leg = Some(self.next_leg()?);
            }
            let leg = self.leg.as_mut().expect("a leg is running");
            if let Some(query) = leg.request(buffer) {
                return Some(query);
            }
            // A rejected mixed endpoint still spends a draw from the order search's budget.
            self.remaining = self.remaining.saturating_sub(leg.iterations.max(1));
            let sampled_tube = leg.sampled_tube();
            let path = leg.path.take();
            self.leg = None;
            if let Some(path) = path {
                self.path.extend_from_slice(&path[self.robot.dof()..]);
                self.visited.insert(self.destination.clone());
                self.stack.push(Node {
                    positions: self.destination.clone(),
                    next: 0,
                    path_len: self.path.len(),
                    sampled_tube: sampled_tube || self.sampled_tube(),
                });
                if self.destination.iter().all(|&v| v == Position::Goal) {
                    return None;
                }
            }
        }
    }

    pub(crate) fn answer(&mut self, answer: usize) {
        if let Some((probe, count)) = self.probe.take() {
            self.remaining -= (answer + 1).min(count);
            if answer == count {
                if matches!(probe, Probe::Interference) && !self.probe_truncated {
                    self.interference_clear = Some(count);
                }
                self.stack.clear();
            } else if matches!(probe, Probe::Interference) {
                self.probe = Some((Probe::Opening, 0));
            }
            return;
        }
        self.leg
            .as_mut()
            .expect("an edge query came from a leg")
            .answer(answer);
    }

    pub(crate) fn spent(&self) -> usize {
        self.options.max_iterations - self.remaining
    }

    pub(crate) fn interference_clear(&self) -> Option<usize> {
        self.interference_clear
    }

    pub(crate) fn sampled_tube(&self) -> bool {
        self.stack.last().is_some_and(|node| node.sampled_tube)
    }

    pub(crate) fn take_path(&mut self) -> Option<Vec<f32>> {
        self.stack
            .last()
            .filter(|node| node.positions.iter().all(|&v| v == Position::Goal))
            .map(|_| std::mem::take(&mut self.path))
    }
}
