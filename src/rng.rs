//! Small deterministic RNG (SplitMix64) so seeds are identical across backends.

/// SplitMix64: a small generator whose numbers depend only on its seed.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    /// A generator starting from `seed`.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// A generator for one problem: `seed` mixed with the bits of `values`, the problem's own
    /// numbers. A problem draws alike wherever it is in a batch, and problems whose numbers differ
    /// draw independently.
    #[cfg(feature = "plan")]
    pub(crate) fn for_problem(seed: u64, values: impl IntoIterator<Item = f32>) -> Self {
        let mut mixed = Self(seed);
        for v in values {
            mixed.0 ^= u64::from(v.to_bits());
            mixed.0 = mixed.next_u64();
        }
        mixed
    }

    /// The next 64 random bits.
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    pub fn uniform(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Uniform in [`lo`, `hi`).
    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.uniform()
    }

    /// Standard normal (Box-Muller).
    pub fn normal(&mut self) -> f32 {
        let u1 = self.uniform().max(1e-7);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}
