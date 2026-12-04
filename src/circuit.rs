//! Circuits, and running them on either simulator.

use crate::gates::Gate;
use crate::rng::SplitMix64;
use crate::stabilizer::Tableau;
use crate::statevector::StateVector;
use std::collections::BTreeMap;

/// One step of a circuit. Each variant carries exactly the data it needs,
/// and the compiler checks that every `match` handles every kind of step.
#[derive(Clone, Debug, PartialEq)]
pub enum Instruction {
    Single { gate: Gate, qubit: usize },
    CX { control: usize, target: usize },
    CZ { a: usize, b: usize },
    Swap { a: usize, b: usize },
    CPhase { a: usize, b: usize, lambda: f64 },
    Measure { qubit: usize, clbit: usize },
    Barrier,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Circuit {
    pub num_qubits: usize,
    pub num_clbits: usize,
    pub instructions: Vec<Instruction>,
}

/// Measurement results, e.g. {"00": 507, "11": 493}. A `BTreeMap` keeps the
/// keys sorted, so the output is the same on every run.
pub type Counts = BTreeMap<String, usize>;

impl Circuit {
    pub fn new(num_qubits: usize, num_clbits: usize) -> Self {
        Circuit {
            num_qubits,
            num_clbits,
            instructions: Vec::new(),
        }
    }

    // Builder methods return `&mut Self` so calls can be chained:
    // `c.h(0).cx(0, 1).measure_all();`

    pub fn gate(&mut self, gate: Gate, qubit: usize) -> &mut Self {
        self.instructions.push(Instruction::Single { gate, qubit });
        self
    }

    pub fn h(&mut self, q: usize) -> &mut Self {
        self.gate(Gate::H, q)
    }

    pub fn cx(&mut self, control: usize, target: usize) -> &mut Self {
        self.instructions.push(Instruction::CX { control, target });
        self
    }

    pub fn cz(&mut self, a: usize, b: usize) -> &mut Self {
        self.instructions.push(Instruction::CZ { a, b });
        self
    }

    pub fn cphase(&mut self, a: usize, b: usize, lambda: f64) -> &mut Self {
        self.instructions.push(Instruction::CPhase { a, b, lambda });
        self
    }

    pub fn swap(&mut self, a: usize, b: usize) -> &mut Self {
        self.instructions.push(Instruction::Swap { a, b });
        self
    }

    pub fn measure(&mut self, qubit: usize, clbit: usize) -> &mut Self {
        self.instructions
            .push(Instruction::Measure { qubit, clbit });
        self
    }

    /// Measure qubit i into classical bit i, adding classical bits if needed.
    pub fn measure_all(&mut self) -> &mut Self {
        self.num_clbits = self.num_clbits.max(self.num_qubits);
        for q in 0..self.num_qubits {
            self.measure(q, q);
        }
        self
    }

    /// The quantum Fourier transform on qubits 0..n (Nielsen and Chuang, section 5.1).
    pub fn qft(n: usize) -> Circuit {
        let mut c = Circuit::new(n, 0);
        for j in (0..n).rev() {
            c.h(j);
            for k in (0..j).rev() {
                c.cphase(k, j, std::f64::consts::PI / (1u64 << (j - k)) as f64);
            }
        }
        for q in 0..n / 2 {
            c.swap(q, n - 1 - q);
        }
        c
    }

    /// True if no gate acts on a qubit after it has been measured. Then we can
    /// simulate once and sample all shots from the final state.
    pub fn measurements_are_terminal(&self) -> bool {
        let mut measured = vec![false; self.num_qubits];
        for inst in &self.instructions {
            let touched: Vec<usize> = match inst {
                Instruction::Measure { qubit, .. } => {
                    measured[*qubit] = true;
                    continue; // skip the check below for the measurement itself
                }
                Instruction::Single { qubit, .. } => vec![*qubit],
                Instruction::CX { control, target } => vec![*control, *target],
                Instruction::CZ { a, b }
                | Instruction::Swap { a, b }
                | Instruction::CPhase { a, b, .. } => vec![*a, *b],
                Instruction::Barrier => vec![],
            };
            if touched.iter().any(|&q| measured[q]) {
                return false;
            }
        }
        true
    }

    /// True if every gate is Clifford, so the stabilizer simulator can run it.
    pub fn is_clifford(&self) -> bool {
        self.instructions.iter().all(|inst| match inst {
            Instruction::Single { gate, .. } => gate.as_clifford().is_some(),
            Instruction::CPhase { lambda, .. } => {
                // CP(pi) = CZ is Clifford; other angles are not
                (lambda.abs() - std::f64::consts::PI).abs() < 1e-9 || lambda.abs() < 1e-9
            }
            _ => true,
        })
    }

    pub fn gate_count(&self) -> usize {
        self.instructions
            .iter()
            .filter(|i| !matches!(i, Instruction::Measure { .. } | Instruction::Barrier))
            .count()
    }
}

/// Turn the classical register into a bitstring, highest bit first (Qiskit's order).
fn bitstring(clbits: &[bool]) -> String {
    clbits
        .iter()
        .rev()
        .map(|&b| if b { '1' } else { '0' })
        .collect()
}

/// Apply every unitary instruction to a state vector (measurements are skipped).
pub fn apply_unitaries(circuit: &Circuit, state: &mut StateVector) {
    for inst in &circuit.instructions {
        apply_one(inst, state);
    }
}

fn apply_one(inst: &Instruction, state: &mut StateVector) {
    match inst {
        Instruction::Single { gate, qubit } => state.apply_gate(gate, *qubit),
        Instruction::CX { control, target } => state.cx(*control, *target),
        Instruction::CZ { a, b } => state.cz(*a, *b),
        Instruction::Swap { a, b } => state.swap(*a, *b),
        Instruction::CPhase { a, b, lambda } => state.cphase(*a, *b, *lambda),
        Instruction::Measure { .. } | Instruction::Barrier => {}
    }
}

/// The state just before measurement.
pub fn final_state(circuit: &Circuit) -> StateVector {
    let mut s = StateVector::new(circuit.num_qubits);
    apply_unitaries(circuit, &mut s);
    s
}

/// Run on the state-vector simulator and return measurement counts.
pub fn run_statevector(circuit: &Circuit, shots: usize, rng: &mut SplitMix64) -> Counts {
    let mut counts = Counts::new();
    let measures: Vec<(usize, usize)> = circuit
        .instructions
        .iter()
        .filter_map(|i| match i {
            Instruction::Measure { qubit, clbit } => Some((*qubit, *clbit)),
            _ => None,
        })
        .collect();
    if circuit.measurements_are_terminal() {
        // Fast path: simulate once, then sample.
        let state = final_state(circuit);
        for index in state.sample(shots, rng) {
            let mut clbits = vec![false; circuit.num_clbits];
            for &(q, c) in &measures {
                clbits[c] = (index >> q) & 1 == 1;
            }
            *counts.entry(bitstring(&clbits)).or_insert(0) += 1;
        }
    } else {
        // Mid-circuit measurements: every shot is its own simulation.
        for _ in 0..shots {
            let mut state = StateVector::new(circuit.num_qubits);
            let mut clbits = vec![false; circuit.num_clbits];
            for inst in &circuit.instructions {
                if let Instruction::Measure { qubit, clbit } = inst {
                    clbits[*clbit] = state.measure(*qubit, rng);
                } else {
                    apply_one(inst, &mut state);
                }
            }
            *counts.entry(bitstring(&clbits)).or_insert(0) += 1;
        }
    }
    counts
}

/// Apply every unitary instruction to a tableau, or explain why it is impossible.
/// `Result<(), String>`: either success with no value, or an error message.
fn apply_clifford(inst: &Instruction, t: &mut Tableau) -> Result<(), String> {
    match inst {
        Instruction::Single { gate, qubit } => {
            // `ok_or_else` turns `None` into an `Err`, and `?` returns it early.
            let ops = gate
                .as_clifford()
                .ok_or_else(|| format!("{} is not a Clifford gate", gate.name()))?;
            for op in ops {
                t.apply(op, *qubit);
            }
        }
        Instruction::CX { control, target } => t.cx(*control, *target),
        Instruction::CZ { a, b } => t.cz(*a, *b),
        Instruction::Swap { a, b } => t.swap(*a, *b),
        Instruction::CPhase { a, b, lambda } => {
            if lambda.abs() < 1e-9 {
                // CP(0) is the identity
            } else if (lambda.abs() - std::f64::consts::PI).abs() < 1e-9 {
                t.cz(*a, *b);
            } else {
                return Err(format!("cp({lambda}) is not a Clifford gate"));
            }
        }
        Instruction::Measure { .. } | Instruction::Barrier => {}
    }
    Ok(())
}

/// Run on the stabilizer simulator. Fails if the circuit is not Clifford.
pub fn run_stabilizer(
    circuit: &Circuit,
    shots: usize,
    rng: &mut SplitMix64,
) -> Result<Counts, String> {
    let mut counts = Counts::new();
    if circuit.measurements_are_terminal() {
        let mut t = Tableau::new(circuit.num_qubits);
        for inst in &circuit.instructions {
            apply_clifford(inst, &mut t)?;
        }
        for _ in 0..shots {
            let mut copy = t.clone(); // measuring changes the tableau
            let mut clbits = vec![false; circuit.num_clbits];
            for inst in &circuit.instructions {
                if let Instruction::Measure { qubit, clbit } = inst {
                    clbits[*clbit] = copy.measure(*qubit, rng);
                }
            }
            *counts.entry(bitstring(&clbits)).or_insert(0) += 1;
        }
    } else {
        for _ in 0..shots {
            let mut t = Tableau::new(circuit.num_qubits);
            let mut clbits = vec![false; circuit.num_clbits];
            for inst in &circuit.instructions {
                if let Instruction::Measure { qubit, clbit } = inst {
                    clbits[*clbit] = t.measure(*qubit, rng);
                } else {
                    apply_clifford(inst, &mut t)?;
                }
            }
            *counts.entry(bitstring(&clbits)).or_insert(0) += 1;
        }
    }
    Ok(counts)
}

/// A random Clifford circuit (H, S, CX), used by the tests and benchmarks.
pub fn random_clifford(n: usize, gates: usize, rng: &mut SplitMix64) -> Circuit {
    let mut c = Circuit::new(n, 0);
    for _ in 0..gates {
        match rng.below(3) {
            0 => {
                c.h(rng.below(n));
            }
            1 => {
                c.gate(Gate::S, rng.below(n));
            }
            _ if n > 1 => {
                let a = rng.below(n);
                let b = (a + 1 + rng.below(n - 1)) % n; // any qubit except a
                c.cx(a, b);
            }
            _ => {}
        }
    }
    c
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bell_counts() {
        let mut c = Circuit::new(2, 2);
        c.h(0).cx(0, 1).measure_all();
        let mut rng = SplitMix64::new(1);
        let counts = run_statevector(&c, 2000, &mut rng);
        assert_eq!(counts.keys().cloned().collect::<Vec<_>>(), vec!["00", "11"]);
        let stab = run_stabilizer(&c, 2000, &mut rng).unwrap();
        assert_eq!(stab.keys().cloned().collect::<Vec<_>>(), vec!["00", "11"]);
    }

    #[test]
    fn bit_order_matches_qiskit() {
        let mut c = Circuit::new(3, 3);
        c.gate(Gate::X, 0).measure_all(); // qubit 0 set -> "001"
        let counts = run_statevector(&c, 10, &mut SplitMix64::new(0));
        assert_eq!(counts.get("001"), Some(&10));
    }

    #[test]
    fn mid_circuit_measurement() {
        // measure, then flip: the second reading is always the opposite of the first
        let mut c = Circuit::new(1, 2);
        c.h(0).measure(0, 0).gate(Gate::X, 0).measure(0, 1);
        assert!(!c.measurements_are_terminal());
        let mut rng = SplitMix64::new(2);
        for counts in [
            run_statevector(&c, 500, &mut rng),
            run_stabilizer(&c, 500, &mut rng).unwrap(),
        ] {
            assert!(counts.keys().all(|k| k == "01" || k == "10"), "{counts:?}");
        }
    }

    #[test]
    fn non_clifford_is_rejected() {
        let mut c = Circuit::new(1, 1);
        c.gate(Gate::T, 0).measure_all();
        assert!(!c.is_clifford());
        assert!(run_stabilizer(&c, 1, &mut SplitMix64::new(0)).is_err());
    }
}
