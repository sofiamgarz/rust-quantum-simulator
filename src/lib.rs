//! # qsim: a quantum circuit simulator in Rust
//!
//! Two simulators behind one circuit type:
//!
//! * [`statevector`]: exact simulation of any circuit, up to about 30 qubits;
//! * [`stabilizer`]: the Aaronson-Gottesman tableau, for Clifford circuits on thousands of qubits.
//!
//! Circuits are built in code ([`circuit::Circuit`]) or read from OpenQASM 2.0 ([`qasm::parse`]).
//!
//! ```
//! use qsim::circuit::{run_statevector, Circuit};
//! use qsim::rng::SplitMix64;
//!
//! let mut bell = Circuit::new(2, 2);
//! bell.h(0).cx(0, 1).measure_all();
//! let counts = run_statevector(&bell, 1000, &mut SplitMix64::new(42));
//! assert!(counts.keys().all(|k| k == "00" || k == "11"));
//! ```
//!
//! `lib.rs` is the root of the library: each `pub mod` line below makes the
//! file `src/<name>.rs` part of the crate and visible to users of the library.

pub mod circuit;
pub mod complex;
pub mod gates;
pub mod qasm;
pub mod rng;
pub mod stabilizer;
pub mod statevector;
