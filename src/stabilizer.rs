//! The stabilizer simulator: thousands of qubits, as long as the circuit is Clifford.
//!
//! **The idea (Gottesman-Knill).** Circuits built only from H, S and CNOT
//! (Clifford circuits), starting from |0...0>, can be simulated efficiently on
//! a classical computer. Instead of 2^n amplitudes we track n *stabilizers*:
//! Pauli operators P with P|psi> = |psi>. |0> is stabilized by Z, |+> by X, and
//! the Bell state (|00> + |11>)/sqrt(2) by X X and Z Z. A Clifford gate U maps
//! each stabilizer P to U P U^dagger, which is again a Pauli operator, so the
//! description stays n Pauli strings of length n: O(n^2) bits, not 2^n.
//!
//! **The data structure** is the CHP tableau of Aaronson and Gottesman,
//! "Improved simulation of stabilizer circuits", Phys. Rev. A 70, 052328 (2004).
//! It has 2n + 1 rows, each a Pauli string written as two bit vectors x and z
//! (X = (1,0), Z = (0,1), Y = (1,1), I = (0,0)) plus a sign bit r:
//!
//! * rows 0..n are the destabilizers (they make measurement fast),
//! * rows n..2n are the stabilizers,
//! * row 2n is scratch space.
//!
//! Each gate is a few bit operations per row. Measuring is O(n^2) in the worst
//! case. The bits are packed 64 to a `u64`, so one machine instruction
//! processes 64 qubits.

use crate::gates::CliffordOp;
use crate::rng::SplitMix64;

#[derive(Clone, Debug)]
pub struct Tableau {
    n: usize,
    words: usize, // u64 words per row = ceil(n / 64)
    x: Vec<u64>,  // row-major: row i occupies x[i * words .. (i + 1) * words]
    z: Vec<u64>,
    r: Vec<u8>, // sign bit per row: 0 means +, 1 means -
}

impl Tableau {
    /// The tableau of |0...0>: destabilizer i = X_i, stabilizer i = Z_i.
    pub fn new(n: usize) -> Self {
        let words = n.div_ceil(64);
        let rows = 2 * n + 1;
        let mut t = Tableau {
            n,
            words,
            x: vec![0; rows * words],
            z: vec![0; rows * words],
            r: vec![0; rows],
        };
        for i in 0..n {
            t.set_x(i, i, true);
            t.set_z(n + i, i, true);
        }
        t
    }

    pub fn num_qubits(&self) -> usize {
        self.n
    }

    // --- bit access ------------------------------------------------------------------------
    // `#[inline]` hints that these tiny functions should be pasted into their callers.

    #[inline]
    fn idx(&self, row: usize, q: usize) -> (usize, u64) {
        (row * self.words + q / 64, 1u64 << (q % 64))
    }

    #[inline]
    fn get_x(&self, row: usize, q: usize) -> bool {
        let (i, bit) = self.idx(row, q);
        self.x[i] & bit != 0
    }

    #[inline]
    fn get_z(&self, row: usize, q: usize) -> bool {
        let (i, bit) = self.idx(row, q);
        self.z[i] & bit != 0
    }

    fn set_x(&mut self, row: usize, q: usize, v: bool) {
        let (i, bit) = self.idx(row, q);
        if v {
            self.x[i] |= bit
        } else {
            self.x[i] &= !bit
        }
    }

    fn set_z(&mut self, row: usize, q: usize, v: bool) {
        let (i, bit) = self.idx(row, q);
        if v {
            self.z[i] |= bit
        } else {
            self.z[i] &= !bit
        }
    }

    // --- gates (Aaronson-Gottesman, section III) ------------------------------------------
    // Each gate updates every row; `0..2 * self.n` skips the scratch row.

    /// Hadamard swaps X and Z; Y = iXZ picks up a minus sign.
    pub fn h(&mut self, a: usize) {
        for i in 0..2 * self.n {
            let (xa, za) = (self.get_x(i, a), self.get_z(i, a));
            self.r[i] ^= (xa && za) as u8;
            self.set_x(i, a, za);
            self.set_z(i, a, xa);
        }
    }

    /// Phase gate: X -> Y, Y -> -X, Z -> Z.
    pub fn s(&mut self, a: usize) {
        for i in 0..2 * self.n {
            let (xa, za) = (self.get_x(i, a), self.get_z(i, a));
            self.r[i] ^= (xa && za) as u8;
            self.set_z(i, a, za ^ xa);
        }
    }

    /// Paulis only flip signs: X anticommutes with Z and Y, and so on.
    pub fn x(&mut self, a: usize) {
        for i in 0..2 * self.n {
            self.r[i] ^= self.get_z(i, a) as u8;
        }
    }

    pub fn z(&mut self, a: usize) {
        for i in 0..2 * self.n {
            self.r[i] ^= self.get_x(i, a) as u8;
        }
    }

    pub fn y(&mut self, a: usize) {
        for i in 0..2 * self.n {
            self.r[i] ^= (self.get_x(i, a) ^ self.get_z(i, a)) as u8;
        }
    }

    /// CNOT: X on the control spreads to the target, Z on the target spreads back.
    pub fn cx(&mut self, a: usize, b: usize) {
        assert!(a != b);
        for i in 0..2 * self.n {
            let (xa, za, xb, zb) = (
                self.get_x(i, a),
                self.get_z(i, a),
                self.get_x(i, b),
                self.get_z(i, b),
            );
            self.r[i] ^= (xa && zb && !(xb ^ za)) as u8;
            self.set_x(i, b, xb ^ xa);
            self.set_z(i, a, za ^ zb);
        }
    }

    pub fn cz(&mut self, a: usize, b: usize) {
        self.h(b);
        self.cx(a, b);
        self.h(b);
    }

    pub fn swap(&mut self, a: usize, b: usize) {
        self.cx(a, b);
        self.cx(b, a);
        self.cx(a, b);
    }

    pub fn apply(&mut self, op: CliffordOp, a: usize) {
        match op {
            CliffordOp::H => self.h(a),
            CliffordOp::S => self.s(a),
            CliffordOp::X => self.x(a),
            CliffordOp::Y => self.y(a),
            CliffordOp::Z => self.z(a),
        }
    }

    // --- measurement ------------------------------------------------------------------------

    /// Multiply row h by row i (as Pauli operators), tracking the sign.
    ///
    /// The sign of a product of Paulis comes from powers of i: XY = iZ, YX = -iZ,
    /// and so on. Summed over qubits, the exponent is always even here, so the
    /// result is + or -. The per-qubit exponents (the paper's function g) are
    /// counted 64 qubits at a time with bit masks and `count_ones` (popcount).
    fn rowsum(&mut self, h: usize, i: usize) {
        let w = self.words;
        let mut exponent: i64 = 2 * self.r[h] as i64 + 2 * self.r[i] as i64;
        for k in 0..w {
            let (x1, z1) = (self.x[i * w + k], self.z[i * w + k]);
            let (x2, z2) = (self.x[h * w + k], self.z[h * w + k]);
            // g(x1,z1,x2,z2) is +1, -1 or 0 per qubit:
            //   Y (x1=z1=1): z2 - x2      X (x1=1,z1=0): z2 (2 x2 - 1)      Z (x1=0,z1=1): x2 (1 - 2 z2)
            let plus = (x1 & z1 & z2 & !x2) | (x1 & !z1 & z2 & x2) | (!x1 & z1 & x2 & !z2);
            let minus = (x1 & z1 & x2 & !z2) | (x1 & !z1 & z2 & !x2) | (!x1 & z1 & x2 & z2);
            exponent += plus.count_ones() as i64 - minus.count_ones() as i64;
            self.x[h * w + k] = x2 ^ x1;
            self.z[h * w + k] = z2 ^ z1;
        }
        // rem_euclid keeps the result in 0..4 even for negative numbers
        debug_assert!(exponent.rem_euclid(2) == 0, "odd phase in rowsum");
        self.r[h] = (exponent.rem_euclid(4) == 2) as u8;
    }

    fn copy_row(&mut self, dst: usize, src: usize) {
        let w = self.words;
        // `copy_within` copies a range inside the same Vec: no second borrow needed.
        self.x.copy_within(src * w..(src + 1) * w, dst * w);
        self.z.copy_within(src * w..(src + 1) * w, dst * w);
        self.r[dst] = self.r[src];
    }

    fn clear_row(&mut self, row: usize) {
        let w = self.words;
        self.x[row * w..(row + 1) * w].fill(0);
        self.z[row * w..(row + 1) * w].fill(0);
        self.r[row] = 0;
    }

    /// Is the outcome of measuring qubit a random (50/50)? True exactly when
    /// some stabilizer has an X or Y on qubit a, i.e. anticommutes with Z_a.
    pub fn is_random(&self, a: usize) -> bool {
        (self.n..2 * self.n).any(|p| self.get_x(p, a))
    }

    /// Measure qubit a in the Z basis, updating the state (collapse).
    pub fn measure(&mut self, a: usize, rng: &mut SplitMix64) -> bool {
        let n = self.n;
        // `find` returns an Option: the first stabilizer row with an X on qubit a, if any.
        if let Some(p) = (n..2 * n).find(|&p| self.get_x(p, a)) {
            // Random outcome. Make every other row commute with Z_a by multiplying
            // in row p, then replace row p by +-Z_a. Row p - n (p's destabilizer)
            // is skipped: it anticommutes with row p, so the product would have an
            // imaginary phase, and it is overwritten with row p just below anyway.
            for i in 0..2 * n {
                if i != p && i != p - n && self.get_x(i, a) {
                    self.rowsum(i, p);
                }
            }
            self.copy_row(p - n, p);
            self.clear_row(p);
            self.set_z(p, a, true);
            let outcome = rng.next_bool();
            self.r[p] = outcome as u8;
            outcome
        } else {
            // Deterministic outcome: Z_a is (+-) a product of stabilizers. Build that
            // product in the scratch row; its sign is the answer.
            let scratch = 2 * n;
            self.clear_row(scratch);
            for i in 0..n {
                if self.get_x(i, a) {
                    self.rowsum(scratch, i + n);
                }
            }
            self.r[scratch] == 1
        }
    }

    /// The stabilizer generators as strings like "+XZI" (qubit 0 first), for debugging.
    pub fn stabilizers(&self) -> Vec<String> {
        (self.n..2 * self.n)
            .map(|row| {
                let sign = if self.r[row] == 1 { '-' } else { '+' };
                let paulis: String = (0..self.n)
                    .map(|q| match (self.get_x(row, q), self.get_z(row, q)) {
                        (false, false) => 'I',
                        (true, false) => 'X',
                        (false, true) => 'Z',
                        (true, true) => 'Y',
                    })
                    .collect();
                format!("{sign}{paulis}")
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn initial_state_measures_zero() {
        let mut t = Tableau::new(3);
        let mut rng = SplitMix64::new(0);
        assert_eq!(t.stabilizers(), vec!["+ZII", "+IZI", "+IIZ"]);
        for q in 0..3 {
            assert!(!t.is_random(q));
            assert!(!t.measure(q, &mut rng));
        }
    }

    #[test]
    fn x_flips() {
        let mut t = Tableau::new(1);
        t.x(0);
        assert!(t.measure(0, &mut SplitMix64::new(0)));
        assert_eq!(t.stabilizers(), vec!["-Z"]);
    }

    #[test]
    fn bell_pair_stabilizers_and_correlations() {
        let mut t = Tableau::new(2);
        t.h(0);
        t.cx(0, 1);
        assert_eq!(t.stabilizers(), vec!["+XX", "+ZZ"]);
        let mut rng = SplitMix64::new(5);
        for _ in 0..50 {
            let mut copy = t.clone();
            assert!(copy.is_random(0));
            let a = copy.measure(0, &mut rng);
            assert!(!copy.is_random(1)); // the partner is now determined
            assert_eq!(copy.measure(1, &mut rng), a);
        }
    }

    #[test]
    fn hadamard_twice_is_identity() {
        let mut t = Tableau::new(1);
        t.h(0);
        t.h(0);
        assert_eq!(t.stabilizers(), vec!["+Z"]);
    }

    #[test]
    fn s_squared_is_z() {
        // |+> has stabilizer X; Z|+> = |-> has stabilizer -X; S S = Z
        let mut t = Tableau::new(1);
        t.h(0);
        t.s(0);
        t.s(0);
        assert_eq!(t.stabilizers(), vec!["-X"]);
    }

    #[test]
    fn large_ghz_state() {
        // 1,000 qubits: impossible for a state vector, instant here
        let n = 1000;
        let mut t = Tableau::new(n);
        t.h(0);
        for q in 0..n - 1 {
            t.cx(q, q + 1);
        }
        let mut rng = SplitMix64::new(9);
        let first = t.measure(0, &mut rng);
        for q in 1..n {
            assert_eq!(t.measure(q, &mut rng), first);
        }
    }
}
