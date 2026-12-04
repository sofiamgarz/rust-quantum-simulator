//! A small, fast, seedable random number generator (SplitMix64).
//!
//! Measurement outcomes are random, so the simulator needs random numbers. The
//! usual choice is the `rand` crate; this 20-line generator is enough here and
//! keeps the project free of dependencies we do not need. It is *not*
//! cryptographically secure, which does not matter for simulation.
//!
//! Reference: Steele, Lea and Flood, "Fast splittable pseudorandom number
//! generators", OOPSLA 2014.

use std::time::{SystemTime, UNIX_EPOCH};

/// The generator's whole state is one 64-bit integer.
#[derive(Clone, Debug)]
pub struct SplitMix64 {
    state: u64, // private: only code in this module can touch it
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        SplitMix64 { state: seed }
    }

    /// Seeded from the clock, for when no seed is given.
    pub fn from_time() -> Self {
        // `duration_since` returns a `Result`; `unwrap_or_default` turns an
        // error (a clock set before 1970) into a zero duration instead of crashing.
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        SplitMix64::new(nanos as u64)
    }

    /// The next 64 random bits.
    pub fn next_u64(&mut self) -> u64 {
        // `wrapping_add` and `wrapping_mul` overflow on purpose. Plain `+` would
        // panic on overflow in debug builds: Rust makes you say what you mean.
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1): the top 53 bits fill a double's mantissa.
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    pub fn next_bool(&mut self) -> bool {
        self.next_u64() >> 63 == 1
    }

    /// Uniform integer in 0..n.
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_f64() * n as f64) as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_seed_same_numbers() {
        let mut a = SplitMix64::new(42);
        let mut b = SplitMix64::new(42);
        for _ in 0..100 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
    }

    #[test]
    fn uniform_mean() {
        let mut r = SplitMix64::new(1);
        let n = 100_000;
        // Iterator chain: `(0..n).map(...).sum()` replaces a manual loop.
        let mean: f64 = (0..n).map(|_| r.next_f64()).sum::<f64>() / n as f64;
        assert!((mean - 0.5).abs() < 0.01);
    }
}
