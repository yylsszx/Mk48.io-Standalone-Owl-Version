// SPDX-License-Identifier: AGPL-3.0-or-later

//! A tiny deterministic RNG (xorshift64*) + gaussian sampling.
//!
//! Implemented locally so the `rl` crate has zero dependencies beyond serde, and so that
//! bot behaviour is exactly reproducible across native and wasm builds.

/// Small, fast, seedable PRNG.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        // Avoid the zero fixpoint and degenerate low-entropy seeds.
        let state = seed ^ 0x9E3779B97F4A7C15;
        let mut rng = Self {
            state: if state == 0 { 0x9E3779B97F4A7C15 } else { state },
        };
        // Warm up.
        for _ in 0..4 {
            rng.next_u64();
        }
        rng
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }

    /// Uniform f32 in [0, 1).
    pub fn next_f32(&mut self) -> f32 {
        // 24 bits of mantissa precision is plenty.
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Uniform f32 in [-1, 1).
    pub fn next_signed_f32(&mut self) -> f32 {
        self.next_f32() * 2.0 - 1.0
    }

    /// Standard normal distribution (Box-Muller).
    pub fn next_gaussian(&mut self) -> f32 {
        // u1 in (0, 1] to avoid log(0).
        let u1 = (self.next_f32() as f64).max(1e-12);
        let u2 = self.next_f32() as f64;
        ((u1.ln() * -2.0).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
    }

    /// Returns Some(index) sampled from softmax-free weighted choice; None if all weights <= 0.
    pub fn choose_weighted(&mut self, weights: &[f32]) -> Option<usize> {
        let total: f32 = weights.iter().copied().filter(|w| *w > 0.0).sum();
        if total <= 0.0 {
            return None;
        }
        let mut threshold = self.next_f32() * total;
        for (i, w) in weights.iter().enumerate() {
            if *w <= 0.0 {
                continue;
            }
            threshold -= *w;
            if threshold <= 0.0 {
                return Some(i);
            }
        }
        weights.len().checked_sub(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rng_deterministic() {
        let mut a = Rng::new(42);
        let mut b = Rng::new(42);
        for _ in 0..100 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
    }

    #[test]
    fn gaussian_sane() {
        let mut rng = Rng::new(7);
        let mut mean = 0.0;
        let mut count = 0;
        for _ in 0..10000 {
            mean += rng.next_gaussian() as f64;
            count += 1;
        }
        mean /= count as f64;
        assert!(mean.abs() < 0.1, "mean drifted: {}", mean);
    }
}
