//! Single-qubit gates as 2x2 unitary matrices.
//!
//! The `Gate` enum is a good first look at Rust enums: unlike C enums, each
//! variant can carry data (`Rz(f64)` carries its angle), and `match` forces
//! you to handle every variant. Forget one and the program does not compile.

use crate::complex::Complex;
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, FRAC_PI_4, PI};

/// A 2x2 complex matrix, as an array of rows. Arrays have a fixed size known
/// at compile time and live on the stack: no heap allocation per gate.
pub type Matrix2 = [[Complex; 2]; 2];

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Gate {
    H,
    X,
    Y,
    Z,
    S,
    Sdg,
    T,
    Tdg,
    /// sqrt(X)
    SX,
    Rx(f64),
    Ry(f64),
    Rz(f64),
    /// diag(1, e^(i lambda)), called `p` or `u1` in OpenQASM
    Phase(f64),
    /// The general single-qubit gate U(theta, phi, lambda)
    U(f64, f64, f64),
}

// A shorter name for building matrices below.
const fn c(re: f64, im: f64) -> Complex {
    Complex::new(re, im)
}

impl Gate {
    /// The unitary matrix of the gate (OpenQASM / Qiskit conventions).
    pub fn matrix(&self) -> Matrix2 {
        let o = Complex::ZERO;
        let one = Complex::ONE;
        // `match` on `*self` (a copy of the enum) and bind the data inside each variant.
        match *self {
            Gate::H => [
                [c(FRAC_1_SQRT_2, 0.0), c(FRAC_1_SQRT_2, 0.0)],
                [c(FRAC_1_SQRT_2, 0.0), c(-FRAC_1_SQRT_2, 0.0)],
            ],
            Gate::X => [[o, one], [one, o]],
            Gate::Y => [[o, -Complex::I], [Complex::I, o]],
            Gate::Z => [[one, o], [o, -one]],
            Gate::S => [[one, o], [o, Complex::I]],
            Gate::Sdg => [[one, o], [o, -Complex::I]],
            Gate::T => [[one, o], [o, Complex::phase(FRAC_PI_4)]],
            Gate::Tdg => [[one, o], [o, Complex::phase(-FRAC_PI_4)]],
            Gate::SX => [[c(0.5, 0.5), c(0.5, -0.5)], [c(0.5, -0.5), c(0.5, 0.5)]],
            Gate::Rx(t) => {
                let (cos, sin) = ((t / 2.0).cos(), (t / 2.0).sin());
                [[c(cos, 0.0), c(0.0, -sin)], [c(0.0, -sin), c(cos, 0.0)]]
            }
            Gate::Ry(t) => {
                let (cos, sin) = ((t / 2.0).cos(), (t / 2.0).sin());
                [[c(cos, 0.0), c(-sin, 0.0)], [c(sin, 0.0), c(cos, 0.0)]]
            }
            Gate::Rz(t) => [[Complex::phase(-t / 2.0), o], [o, Complex::phase(t / 2.0)]],
            Gate::Phase(l) => [[one, o], [o, Complex::phase(l)]],
            Gate::U(theta, phi, lambda) => {
                let (cos, sin) = ((theta / 2.0).cos(), (theta / 2.0).sin());
                [
                    [c(cos, 0.0), -Complex::phase(lambda).scale(sin)],
                    [
                        Complex::phase(phi).scale(sin),
                        Complex::phase(phi + lambda).scale(cos),
                    ],
                ]
            }
        }
    }

    /// Lower-case OpenQASM name.
    pub fn name(&self) -> &'static str {
        // `&'static str` is a string slice that lives for the whole program
        // (string literals are baked into the binary).
        match self {
            Gate::H => "h",
            Gate::X => "x",
            Gate::Y => "y",
            Gate::Z => "z",
            Gate::S => "s",
            Gate::Sdg => "sdg",
            Gate::T => "t",
            Gate::Tdg => "tdg",
            Gate::SX => "sx",
            Gate::Rx(_) => "rx", // `_` ignores the angle
            Gate::Ry(_) => "ry",
            Gate::Rz(_) => "rz",
            Gate::Phase(_) => "p",
            Gate::U(..) => "u", // `..` ignores all fields
        }
    }

    /// The gate as a sequence of the stabilizer simulator's native Clifford
    /// gates (H, S, X, Y, Z), equal up to a global phase, or `None` if the
    /// gate is not a Clifford gate (T, or a rotation by an angle that is not a
    /// multiple of pi/2). Global phases are invisible in measurements.
    pub fn as_clifford(&self) -> Option<Vec<CliffordOp>> {
        use CliffordOp::*; // bring the variants into scope: `H` instead of `CliffordOp::H`
        Some(match *self {
            Gate::H => vec![H],
            Gate::X => vec![X],
            Gate::Y => vec![Y],
            Gate::Z => vec![Z],
            Gate::S => vec![S],
            Gate::Sdg => vec![S, S, S],
            Gate::SX => vec![H, S, H], // sqrt(X) = H S H exactly
            Gate::T | Gate::Tdg => return None,
            // Rz(k pi/2) and P(k pi/2) are S^k up to a global phase
            Gate::Rz(t) | Gate::Phase(t) => vec![S; quarter_turns(t)?],
            // Rx(pi/2) is sqrt(X) up to a phase, so Rx(k pi/2) = (H S H)^k
            Gate::Rx(t) => [H, S, H].repeat(quarter_turns(t)?),
            // Ry(pi/2) = H Z: apply Z, then H
            Gate::Ry(t) => [Z, H].repeat(quarter_turns(t)?),
            // U(theta, phi, lambda) = Rz(phi) Ry(theta) Rz(lambda) up to a phase.
            // The `?` operator returns `None` early if any angle is not Clifford.
            Gate::U(theta, phi, lambda) => {
                let mut ops = Gate::Rz(lambda).as_clifford()?;
                ops.extend(Gate::Ry(theta).as_clifford()?);
                ops.extend(Gate::Rz(phi).as_clifford()?);
                ops
            }
        })
    }
}

/// The gates the stabilizer tableau implements directly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CliffordOp {
    H,
    S,
    X,
    Y,
    Z,
}

/// theta as a number of quarter turns (0..4) if it is a multiple of pi/2.
/// Returns an `Option`: `Some(k)` or `None`, never a magic value like -1.
fn quarter_turns(theta: f64) -> Option<usize> {
    let k = theta / FRAC_PI_2;
    let rounded = k.round();
    if (k - rounded).abs() < 1e-9 {
        Some(rounded.rem_euclid(4.0) as usize) // rem_euclid: -1 mod 4 = 3, not -1
    } else {
        None
    }
}

/// Matrix product a * b (apply b first, then a).
pub fn matmul(a: &Matrix2, b: &Matrix2) -> Matrix2 {
    let mut out = [[Complex::ZERO; 2]; 2];
    for i in 0..2 {
        for j in 0..2 {
            for k in 0..2 {
                out[i][j] += a[i][k] * b[k][j];
            }
        }
    }
    out
}

/// True if a = e^(i phi) b for some global phase phi.
pub fn equal_up_to_phase(a: &Matrix2, b: &Matrix2, tol: f64) -> bool {
    // Find the phase from the largest entry of b, then compare entry by entry.
    let (mut bi, mut bj) = (0, 0);
    for i in 0..2 {
        for j in 0..2 {
            if b[i][j].norm_sqr() > b[bi][bj].norm_sqr() {
                (bi, bj) = (i, j);
            }
        }
    }
    let ratio = a[bi][bj] * b[bi][bj].conj().scale(1.0 / b[bi][bj].norm_sqr());
    (0..2).all(|i| (0..2).all(|j| a[i][j].approx_eq(ratio * b[i][j], tol)))
}

/// Used in tests and documentation: every gate should be unitary.
pub fn is_unitary(m: &Matrix2) -> bool {
    let dagger = [
        [m[0][0].conj(), m[1][0].conj()],
        [m[0][1].conj(), m[1][1].conj()],
    ];
    let p = matmul(&dagger, m);
    p[0][0].approx_eq(Complex::ONE, 1e-12)
        && p[1][1].approx_eq(Complex::ONE, 1e-12)
        && p[0][1].approx_eq(Complex::ZERO, 1e-12)
        && p[1][0].approx_eq(Complex::ZERO, 1e-12)
}

/// pi, re-exported for the QASM parser.
pub const PI_CONST: f64 = PI;

#[cfg(test)]
mod tests {
    use super::*;

    fn all_gates() -> Vec<Gate> {
        vec![
            Gate::H,
            Gate::X,
            Gate::Y,
            Gate::Z,
            Gate::S,
            Gate::Sdg,
            Gate::T,
            Gate::Tdg,
            Gate::SX,
            Gate::Rx(0.3),
            Gate::Ry(-1.1),
            Gate::Rz(2.0),
            Gate::Phase(0.7),
            Gate::U(0.1, 0.2, 0.3),
        ]
    }

    #[test]
    fn every_gate_is_unitary() {
        for g in all_gates() {
            assert!(is_unitary(&g.matrix()), "{:?} is not unitary", g);
        }
    }

    #[test]
    fn identities() {
        let m = |g: Gate| g.matrix();
        assert!(equal_up_to_phase(
            &matmul(&m(Gate::S), &m(Gate::S)),
            &m(Gate::Z),
            1e-12
        ));
        assert!(equal_up_to_phase(
            &matmul(&m(Gate::T), &m(Gate::T)),
            &m(Gate::S),
            1e-12
        ));
        assert!(equal_up_to_phase(
            &matmul(&m(Gate::SX), &m(Gate::SX)),
            &m(Gate::X),
            1e-12
        ));
        assert!(equal_up_to_phase(
            &m(Gate::U(PI, 0.0, PI)),
            &m(Gate::X),
            1e-12
        ));
        assert!(equal_up_to_phase(
            &m(Gate::Rz(0.4)),
            &m(Gate::Phase(0.4)),
            1e-12
        ));
    }

    /// Multiply out a Clifford decomposition and compare it with the gate's matrix.
    fn clifford_matrix(ops: &[CliffordOp]) -> Matrix2 {
        let mut out = [[Complex::ONE, Complex::ZERO], [Complex::ZERO, Complex::ONE]];
        for op in ops {
            let g = match op {
                CliffordOp::H => Gate::H,
                CliffordOp::S => Gate::S,
                CliffordOp::X => Gate::X,
                CliffordOp::Y => Gate::Y,
                CliffordOp::Z => Gate::Z,
            };
            out = matmul(&g.matrix(), &out); // later gates multiply from the left
        }
        out
    }

    #[test]
    fn clifford_decompositions_are_correct() {
        let q = FRAC_PI_2;
        let gates = [
            Gate::Sdg,
            Gate::SX,
            Gate::Rz(q),
            Gate::Rz(-q),
            Gate::Rz(3.0 * q),
            Gate::Rx(q),
            Gate::Rx(2.0 * q),
            Gate::Ry(q),
            Gate::Ry(-q),
            Gate::Phase(2.0 * q),
            Gate::U(q, 0.0, PI),
            Gate::U(PI, q, -q),
        ];
        for g in gates {
            let ops = g.as_clifford().expect("should be Clifford");
            assert!(
                equal_up_to_phase(&clifford_matrix(&ops), &g.matrix(), 1e-12),
                "{:?}",
                g
            );
        }
        assert!(Gate::T.as_clifford().is_none());
        assert!(Gate::Rz(0.3).as_clifford().is_none());
    }
}
