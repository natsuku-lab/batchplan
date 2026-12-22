//! The shortest knot interval at which a motion keeps its limits: a primal-dual interior-point
//! method for problems where every row (a joint's velocity, acceleration or jerk somewhere along
//! the motion, as a share of its limit) depends on the interval and on at most four consecutive
//! unknowns, as a cubic B-spline's do. The linear system of each step is then a band three wide
//! with one border for the interval, factored in time linear in the unknowns.
//!
//! Slacks start off the rows' values, so the first guess need not keep the limits. The rows are
//! linearized at each step (Gauss-Newton), so an answer is a local optimum of the caller's rows,
//! which sample the motion: the caller checks what it makes of it.

/// The unknowns one row depends on, beside the knot interval.
pub(crate) const REACH: usize = 4;

/// A row's slope along each of its [`REACH`] unknowns, then along the knot interval.
pub(crate) type Slope = [f64; REACH + 1];

/// Consecutive rows that depend on the same unknowns.
pub(crate) struct Block {
    /// The first of the unknowns.
    pub(crate) unknown: usize,
    /// How many rows.
    pub(crate) rows: usize,
}

/// What [`solve`] shortens.
pub(crate) trait Motion {
    /// Its rows, block by block.
    fn blocks(&self) -> Vec<Block>;

    /// Every row's value and slope at `knot` and `unknowns`: each value is kept within [-1, 1].
    /// The slope along an unknown past the last is zero.
    fn rows(&self, knot: f64, unknowns: &[f64], values: &mut [f64], slopes: &mut [Slope]);
}

/// Where a step stops short of a bound, as a share of the way there.
const SHORT: f64 = 0.95;
/// How far each step lowers the mean product of slack and multiplier.
const CENTERING: f64 = 0.15;
/// The least slack a row starts with.
const FIRST_SLACK: f64 = 0.05;
/// The share of the knot interval one step may change: the rows go with its inverse cube.
const LONGEST_STEP: f64 = 0.4;
/// The duality gap (relative to the knot interval, whose logarithm is minimized) and the overshoot
/// of the rows an answer is good to.
const GAP: f64 = 5e-3;
const OVERSHOOT: f64 = 2e-3;
/// Steps before it gives up. Of the stops it finds (`stop.rs`), half take 7 or fewer on a Panda, a
/// UR5e and two Pandas, and 97% at most 14, 14 and 30.
const STEPS: usize = 30;

/// The shortest knot interval at which `motion` keeps its rows within [-1, 1], with the unknowns
/// it does so at, from a first guess at both. `None` where it finds none.
pub(crate) fn solve(
    motion: &impl Motion,
    mut knot: f64,
    mut unknowns: Vec<f64>,
) -> Option<(f64, Vec<f64>)> {
    let blocks = motion.blocks();
    let n = unknowns.len();
    let count = blocks.iter().map(|b| b.rows).sum::<usize>();
    let (mut values, mut slopes) = (vec![0.0; count], vec![[0.0; REACH + 1]; count]);
    motion.rows(knot, &unknowns, &mut values, &mut slopes);
    // Each row's two sides, value <= 1 and value >= -1: slacks, multipliers.
    let bounds = (2 * count) as f64;
    let mut slack: Vec<[f64; 2]> = values
        .iter()
        .map(|v| [1.0 - v, 1.0 + v].map(|s| s.max(FIRST_SLACK)))
        .collect();
    let mut dual: Vec<[f64; 2]> = slack
        .iter()
        .map(|s| s.map(|s| 1.0 / (bounds * s)))
        .collect();
    // How far a step takes each slack and multiplier.
    let mut steps = vec![([0.0; 2], [0.0; 2]); count];
    let mut system = Bordered::new(n);
    for _ in 0..STEPS {
        let gap: f64 = slack
            .iter()
            .zip(&dual)
            .map(|(s, l)| s[0] * l[0] + s[1] * l[1])
            .sum();
        let off = values
            .iter()
            .zip(&slack)
            .map(|(v, s)| (v - 1.0 + s[0]).max(-v - 1.0 + s[1]))
            .fold(0.0, f64::max);
        if gap < GAP && off < OVERSHOOT {
            return Some((knot, unknowns));
        }
        let target = CENTERING * gap / bounds;
        system.clear();
        // The objective, the interval's logarithm.
        system.corner += 1.0 / (knot * knot);
        system.border_rhs -= 1.0 / knot;
        let mut row = 0;
        for block in &blocks {
            let mut normal = [[0.0; REACH + 1]; REACH + 1];
            let mut rhs = [0.0; REACH + 1];
            for r in row..row + block.rows {
                let (v, s, l, slope) = (values[r], slack[r], dual[r], &slopes[r]);
                let push = (target + l[1] * (s[1] - 1.0 - v)) / s[1]
                    - (target + l[0] * (s[0] - 1.0 + v)) / s[0];
                let weight = l[0] / s[0] + l[1] / s[1];
                for x in 0..=REACH {
                    rhs[x] += push * slope[x];
                    let w = weight * slope[x];
                    for y in 0..=REACH {
                        normal[x][y] += w * slope[y];
                    }
                }
            }
            system.add(block.unknown, &normal, &rhs);
            row += block.rows;
        }
        let longer = system.solve()?;
        let step = &system.rhs;
        // How far each slack and multiplier goes, and how much of the way none passes zero.
        let (mut primal, mut other) = (1.0f64, 1.0f64);
        if longer.abs() > LONGEST_STEP * knot {
            primal = LONGEST_STEP * knot / longer.abs();
        }
        let mut row = 0;
        for block in &blocks {
            let along = |x: usize| step.get(block.unknown + x).copied().unwrap_or(0.0);
            let d: [f64; REACH] = std::array::from_fn(along);
            for r in row..row + block.rows {
                let (v, s, l, slope) = (values[r], slack[r], dual[r], &slopes[r]);
                let moved =
                    (0..REACH).map(|x| slope[x] * d[x]).sum::<f64>() + slope[REACH] * longer;
                let ds = [1.0 - v - s[0] - moved, 1.0 + v - s[1] + moved];
                let mut dl = [0.0; 2];
                for i in 0..2 {
                    dl[i] = (target - l[i] * (s[i] + ds[i])) / s[i];
                    if ds[i] < 0.0 {
                        primal = primal.min(-SHORT * s[i] / ds[i]);
                    }
                    if dl[i] < 0.0 {
                        other = other.min(-SHORT * l[i] / dl[i]);
                    }
                }
                steps[r] = (ds, dl);
            }
            row += block.rows;
        }
        for ((s, l), (ds, dl)) in slack.iter_mut().zip(&mut dual).zip(&steps) {
            for i in 0..2 {
                s[i] += primal * ds[i];
                l[i] += other * dl[i];
            }
        }
        knot += primal * longer;
        for (z, d) in unknowns.iter_mut().zip(step) {
            *z += primal * d;
        }
        if !knot.is_finite() || knot <= 0.0 {
            return None;
        }
        motion.rows(knot, &unknowns, &mut values, &mut slopes);
    }
    None
}

/// A symmetric positive definite system of the unknowns, each coupled to the next three, bordered
/// by one row for the knot interval.
struct Bordered {
    /// Each unknown's row from its diagonal on.
    band: Vec<[f64; REACH]>,
    border: Vec<f64>,
    corner: f64,
    rhs: Vec<f64>,
    border_rhs: f64,
}

impl Bordered {
    fn new(n: usize) -> Self {
        Self {
            band: vec![[0.0; REACH]; n],
            border: vec![0.0; n],
            corner: 0.0,
            rhs: vec![0.0; n],
            border_rhs: 0.0,
        }
    }

    fn clear(&mut self) {
        self.band.fill([0.0; REACH]);
        self.border.fill(0.0);
        self.rhs.fill(0.0);
        (self.corner, self.border_rhs) = (0.0, 0.0);
    }

    /// Adds a block's normal matrix and right-hand side, its first unknown `first`.
    fn add(
        &mut self,
        first: usize,
        normal: &[[f64; REACH + 1]; REACH + 1],
        rhs: &[f64; REACH + 1],
    ) {
        for x in 0..REACH.min(self.band.len() - first) {
            for (at, value) in self.band[first + x].iter_mut().zip(&normal[x][x..REACH]) {
                *at += value;
            }
            self.border[first + x] += normal[x][REACH];
            self.rhs[first + x] += rhs[x];
        }
        self.corner += normal[REACH][REACH];
        self.border_rhs += rhs[REACH];
    }

    /// Solves it in place: `rhs` becomes the unknowns' step, and the interval's is returned.
    /// `None` where the system is not positive definite.
    fn solve(&mut self) -> Option<f64> {
        let n = self.band.len();
        let band = &mut self.band;
        // L D Lᵀ: D on the diagonal, each row of Lᵀ after it.
        for i in 0..n {
            // Rounding leaves a flat direction (a motion already at rest) barely negative.
            let mut d = band[i][0] * (1.0 + 1e-8) + 1e-9;
            for k in 1..REACH.min(i + 1) {
                d -= band[i - k][k] * band[i - k][k] * band[i - k][0];
            }
            if d.is_nan() || d <= 0.0 {
                return None;
            }
            for y in 1..REACH {
                let mut off = band[i][y];
                for k in 1..REACH.min(i + 1) {
                    if y + k < REACH {
                        off -= band[i - k][k] * band[i - k][y + k] * band[i - k][0];
                    }
                }
                band[i][y] = off / d;
            }
            band[i][0] = d;
        }
        let solve = |x: &mut [f64]| {
            for i in 0..n {
                for k in 1..REACH.min(i + 1) {
                    x[i] -= band[i - k][k] * x[i - k];
                }
            }
            for (x, row) in x.iter_mut().zip(band.iter()) {
                *x /= row[0];
            }
            for i in (0..n).rev() {
                for k in 1..REACH.min(n - i) {
                    x[i] -= band[i][k] * x[i + k];
                }
            }
        };
        let mut lean = self.border.clone();
        solve(&mut lean);
        solve(&mut self.rhs);
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        let corner = self.corner - dot(&self.border, &lean);
        if corner.is_nan() || corner <= 0.0 {
            return None;
        }
        let last = (self.border_rhs - dot(&self.border, &self.rhs)) / corner;
        for (x, l) in self.rhs.iter_mut().zip(&lean) {
            *x -= l * last;
        }
        Some(last)
    }
}
