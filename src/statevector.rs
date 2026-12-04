//! The state-vector simulator: store all 2^n amplitudes, apply gates exactly.
//!
//! Memory doubles with every qubit (16 bytes per amplitude: 24 qubits = 256 MiB,
//! 30 qubits = 16 GiB), but any circuit can be simulated. This is the method
//! behind Qiskit Aer's `statevector`.
//!
//! **Qubit order.** Like Qiskit, qubit q is bit q of the basis-state index
//! (little-endian), so in |q2 q1 q0> qubit 0 is the rightmost bit.
//!
//! **How a gate is applied.** A gate on qubit q only mixes pairs of amplitudes
//! whose indices differ in bit q: (i, i + 2^q) for every i with bit q = 0.
//! Grouped into blocks of 2^(q+1) entries, the first half of each block holds
//! the "bit q = 0" amplitudes and the second half their partners. So we cut
//! the vector into blocks, split each block in two halves, and walk both halves
//! together. No index arithmetic, no bounds checks in the hot loop.
//!
//! **Parallelism.** Blocks never overlap, so different threads can process
//! different blocks at the same time. `rayon` does that with `par_chunks_mut`,
//! and the borrow checker *proves* at compile time that no two threads touch
//! the same amplitude. This is Rust's "fearless concurrency".

use crate::complex::Complex;
use crate::gates::{Gate, Matrix2};
use crate::rng::SplitMix64;
use rayon::prelude::*; // brings `par_chunks_mut`, `par_iter_mut`, ... into scope

/// Below this many qubits, threads cost more than they save. Measured on an
/// 8-core laptop (see the README): at 14 and 16 qubits 8 threads were *slower*
/// than 1, from 18 qubits on they win.
pub const PARALLEL_THRESHOLD: usize = 18;

/// Refuse to allocate more than 2^MAX_QUBITS amplitudes (32 GiB at 31 qubits).
pub const MAX_QUBITS: usize = 30;

/// `Clone` lets tests copy a state; there is no `Copy`, because copying 2^n
/// amplitudes should never happen silently.
#[derive(Clone, Debug)]
pub struct StateVector {
    n: usize,
    amps: Vec<Complex>, // a `Vec` owns heap memory and frees it when dropped
}

impl StateVector {
    /// |00...0>
    pub fn new(n: usize) -> Self {
        assert!(
            n <= MAX_QUBITS,
            "{n} qubits would need {} GiB",
            (16u64 << n) >> 30
        );
        let mut amps = vec![Complex::ZERO; 1 << n]; // `1 << n` is 2^n
        amps[0] = Complex::ONE;
        StateVector { n, amps }
    }

    /// Build a state from given amplitudes (they must be normalised).
    pub fn from_amplitudes(amps: Vec<Complex>) -> Self {
        let n = amps.len().trailing_zeros() as usize;
        assert_eq!(1 << n, amps.len(), "length must be a power of two");
        StateVector { n, amps }
    }

    pub fn num_qubits(&self) -> usize {
        self.n
    }

    /// A read-only view of the amplitudes. Returning `&[Complex]` (a borrowed
    /// slice) lets callers look without copying and without being able to modify.
    pub fn amplitudes(&self) -> &[Complex] {
        &self.amps
    }

    fn parallel(&self) -> bool {
        self.n >= PARALLEL_THRESHOLD
    }

    /// Call `f(index_of_bit0_partner, &mut a0, &mut a1)` for every pair of
    /// amplitudes that differ only in bit `target`.
    ///
    /// The generic parameter `F` is any closure with that signature. The bounds
    /// `Fn + Sync + Send` say it can be called many times, from several threads.
    /// The compiler generates a specialised copy of this function for each
    /// closure, so there is no function-pointer overhead.
    fn for_each_pair<F>(&mut self, target: usize, f: F)
    where
        F: Fn(usize, &mut Complex, &mut Complex) + Sync + Send,
    {
        let stride = 1 << target;
        let block = 2 * stride;
        let blocks = self.amps.len() / block;
        // `split_at_mut` turns one `&mut [T]` into two non-overlapping `&mut [T]`s.
        // Two mutable borrows of the same slice would be rejected by the compiler;
        // splitting it first proves to the compiler that they cannot overlap.
        let kernel = |(b, chunk): (usize, &mut [Complex])| {
            let (lo, hi) = chunk.split_at_mut(stride);
            for (i, (a0, a1)) in lo.iter_mut().zip(hi.iter_mut()).enumerate() {
                f(b * block + i, a0, a1);
            }
        };
        if !self.parallel() {
            self.amps.chunks_mut(block).enumerate().for_each(kernel);
        } else if blocks >= rayon::current_num_threads() {
            // many blocks: one task per block
            self.amps.par_chunks_mut(block).enumerate().for_each(kernel);
        } else {
            // few, huge blocks (a gate on one of the top qubits): parallelise inside each block
            for (b, chunk) in self.amps.chunks_mut(block).enumerate() {
                let (lo, hi) = chunk.split_at_mut(stride);
                lo.par_iter_mut()
                    .zip(hi.par_iter_mut())
                    .enumerate()
                    .for_each(|(i, (a0, a1))| f(b * block + i, a0, a1));
            }
        }
    }

    /// Apply a 2x2 unitary `m` to qubit `q`.
    pub fn apply_matrix(&mut self, m: &Matrix2, q: usize) {
        assert!(q < self.n, "qubit {q} out of range");
        let m = *m; // copy the 64-byte matrix into the closure
        self.for_each_pair(q, move |_, a0, a1| {
            // `*a0` reads through the mutable reference; `*a0 = ...` writes.
            let (x, y) = (*a0, *a1);
            *a0 = m[0][0] * x + m[0][1] * y;
            *a1 = m[1][0] * x + m[1][1] * y;
        });
    }

    pub fn apply_gate(&mut self, gate: &Gate, q: usize) {
        self.apply_matrix(&gate.matrix(), q);
    }

    /// Apply `m` to `target` only where `control` is 1.
    pub fn apply_controlled(&mut self, m: &Matrix2, control: usize, target: usize) {
        assert!(control != target && control < self.n && target < self.n);
        let m = *m;
        self.for_each_pair(target, move |i, a0, a1| {
            if (i >> control) & 1 == 1 {
                let (x, y) = (*a0, *a1);
                *a0 = m[0][0] * x + m[0][1] * y;
                *a1 = m[1][0] * x + m[1][1] * y;
            }
        });
    }

    pub fn cx(&mut self, control: usize, target: usize) {
        assert!(control != target && control < self.n && target < self.n);
        self.for_each_pair(target, move |i, a0, a1| {
            if (i >> control) & 1 == 1 {
                std::mem::swap(a0, a1); // X just swaps the pair
            }
        });
    }

    /// Multiply every amplitude whose index has all `mask` bits set by `phase`.
    /// CZ and controlled-phase are diagonal, so no pairs are needed.
    fn phase_where_all_set(&mut self, mask: usize, phase: Complex) {
        let f = |(i, a): (usize, &mut Complex)| {
            if i & mask == mask {
                *a = *a * phase;
            }
        };
        if self.parallel() {
            self.amps.par_iter_mut().enumerate().for_each(f);
        } else {
            self.amps.iter_mut().enumerate().for_each(f);
        }
    }

    pub fn cz(&mut self, a: usize, b: usize) {
        assert!(a != b && a < self.n && b < self.n);
        self.phase_where_all_set((1 << a) | (1 << b), -Complex::ONE);
    }

    /// Controlled phase: |11> picks up e^(i lambda). Symmetric in its two qubits.
    pub fn cphase(&mut self, a: usize, b: usize, lambda: f64) {
        assert!(a != b && a < self.n && b < self.n);
        self.phase_where_all_set((1 << a) | (1 << b), Complex::phase(lambda));
    }

    pub fn swap(&mut self, a: usize, b: usize) {
        self.cx(a, b);
        self.cx(b, a);
        self.cx(a, b);
    }

    /// |amplitude|^2 for every basis state.
    pub fn probabilities(&self) -> Vec<f64> {
        self.amps.iter().map(|a| a.norm_sqr()).collect()
    }

    pub fn norm_sqr(&self) -> f64 {
        self.amps.iter().map(|a| a.norm_sqr()).sum()
    }

    /// P(qubit q reads 1)
    pub fn probability_one(&self, q: usize) -> f64 {
        self.amps
            .iter()
            .enumerate()
            .filter(|(i, _)| (i >> q) & 1 == 1)
            .map(|(_, a)| a.norm_sqr())
            .sum()
    }

    /// Measure qubit q: pick the outcome with Born-rule probability, then
    /// collapse the state (zero the other half, renormalise).
    pub fn measure(&mut self, q: usize, rng: &mut SplitMix64) -> bool {
        let p1 = self.probability_one(q);
        let outcome = rng.next_f64() < p1;
        let keep_norm = if outcome { p1 } else { 1.0 - p1 };
        let scale = 1.0 / keep_norm.sqrt();
        for (i, a) in self.amps.iter_mut().enumerate() {
            if ((i >> q) & 1 == 1) == outcome {
                *a = a.scale(scale);
            } else {
                *a = Complex::ZERO;
            }
        }
        outcome
    }

    /// Draw `shots` basis-state indices without changing the state.
    /// Cumulative probabilities + binary search: O(2^n + shots * n).
    pub fn sample(&self, shots: usize, rng: &mut SplitMix64) -> Vec<usize> {
        let mut cumulative = Vec::with_capacity(self.amps.len());
        let mut total = 0.0;
        for a in &self.amps {
            total += a.norm_sqr();
            cumulative.push(total);
        }
        (0..shots)
            .map(|_| {
                let r = rng.next_f64() * total;
                // first index whose cumulative probability exceeds r
                cumulative
                    .partition_point(|&c| c <= r)
                    .min(self.amps.len() - 1)
            })
            .collect()
    }

    /// <self|other>
    pub fn inner(&self, other: &StateVector) -> Complex {
        let mut s = Complex::ZERO;
        for (a, b) in self.amps.iter().zip(other.amps.iter()) {
            s += a.conj() * *b;
        }
        s
    }

    /// |<self|other>|^2: 1 when the states are equal up to a global phase.
    pub fn fidelity(&self, other: &StateVector) -> f64 {
        self.inner(other).norm_sqr()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::FRAC_1_SQRT_2;

    #[test]
    fn bell_state() {
        let mut s = StateVector::new(2);
        s.apply_gate(&Gate::H, 0);
        s.cx(0, 1);
        let a = s.amplitudes();
        assert!(a[0].approx_eq(Complex::new(FRAC_1_SQRT_2, 0.0), 1e-12)); // |00>
        assert!(a[3].approx_eq(Complex::new(FRAC_1_SQRT_2, 0.0), 1e-12)); // |11>
        assert!(a[1].approx_eq(Complex::ZERO, 1e-12) && a[2].approx_eq(Complex::ZERO, 1e-12));
    }

    #[test]
    fn little_endian_order() {
        let mut s = StateVector::new(3);
        s.apply_gate(&Gate::X, 1); // |010> = index 2
        assert_eq!(s.amplitudes()[2], Complex::ONE);
    }

    #[test]
    fn controlled_matches_cx() {
        let mut a = StateVector::new(3);
        let mut b = StateVector::new(3);
        for s in [&mut a, &mut b] {
            s.apply_gate(&Gate::H, 0);
            s.apply_gate(&Gate::Ry(0.7), 2);
        }
        a.cx(0, 2);
        b.apply_controlled(&Gate::X.matrix(), 0, 2);
        assert!((a.fidelity(&b) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn swap_moves_an_excitation() {
        let mut s = StateVector::new(3);
        s.apply_gate(&Gate::X, 0);
        s.swap(0, 2);
        assert_eq!(s.amplitudes()[4], Complex::ONE);
    }

    /// Run the same 4-qubit circuit inside a 15-qubit register (which takes the
    /// multi-threaded paths) and on its own (single-threaded), then compare.
    fn small_circuit(s: &mut StateVector, qubits: [usize; 4]) {
        for (k, &q) in qubits.iter().enumerate() {
            s.apply_gate(&Gate::Ry(0.3 + 0.4 * k as f64), q);
            s.apply_gate(&Gate::Rz(0.2 * k as f64), q);
        }
        s.cx(qubits[0], qubits[1]);
        s.cx(qubits[3], qubits[2]);
        s.apply_controlled(&Gate::H.matrix(), qubits[1], qubits[3]);
        s.cphase(qubits[0], qubits[3], 0.9);
        s.cz(qubits[2], qubits[1]);
    }

    #[test]
    fn parallel_paths_match_serial() {
        let mut small = StateVector::new(4);
        small_circuit(&mut small, [0, 1, 2, 3]);
        let n = PARALLEL_THRESHOLD + 1;
        // bottom qubits: many small blocks, one rayon task per block
        // top qubits: few huge blocks, parallel inside each block
        for offset in [0, n - 4] {
            let mut big = StateVector::new(n);
            small_circuit(&mut big, [offset, offset + 1, offset + 2, offset + 3]);
            for k in 0..16 {
                let a = big.amplitudes()[k << offset];
                assert!(
                    a.approx_eq(small.amplitudes()[k], 1e-12),
                    "offset {offset}, k {k}"
                );
            }
            assert!((big.norm_sqr() - 1.0).abs() < 1e-10);
        }
    }

    #[test]
    fn measurement_collapses() {
        let mut rng = SplitMix64::new(7);
        let mut s = StateVector::new(2);
        s.apply_gate(&Gate::H, 0);
        s.cx(0, 1);
        let first = s.measure(0, &mut rng);
        // after measuring one half of a Bell pair, the other half always agrees
        assert_eq!(s.measure(1, &mut rng), first);
        assert!((s.norm_sqr() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn sampling_frequencies() {
        let mut rng = SplitMix64::new(3);
        let mut s = StateVector::new(1);
        s.apply_gate(&Gate::Ry(2.0 * (0.3f64).sqrt().asin()), 0); // P(1) = 0.3
        let ones = s
            .sample(20_000, &mut rng)
            .iter()
            .filter(|&&i| i == 1)
            .count();
        assert!((ones as f64 / 20_000.0 - 0.3).abs() < 0.015);
    }
}
