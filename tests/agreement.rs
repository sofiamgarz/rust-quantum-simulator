//! Integration tests: they use the library from outside, like any other user would.
//! Each file in `tests/` is compiled as its own program against the public API.

use qsim::circuit::{Circuit, final_state, random_clifford, run_stabilizer};
use qsim::complex::Complex;
use qsim::qasm;
use qsim::rng::SplitMix64;
use qsim::stabilizer::Tableau;
use std::f64::consts::PI;

#[test]
fn qft_matches_its_formula() {
    // QFT|x> = (1/sqrt N) sum_y e^(2 pi i x y / N) |y>
    let n = 5;
    let big_n = 1usize << n;
    for x in [0usize, 1, 6, 19] {
        let mut c = Circuit::new(n, 0);
        for q in 0..n {
            if (x >> q) & 1 == 1 {
                c.gate(qsim::gates::Gate::X, q);
            }
        }
        c.instructions.extend(Circuit::qft(n).instructions);
        let psi = final_state(&c);
        for (y, amp) in psi.amplitudes().iter().enumerate() {
            let expected = Complex::phase(2.0 * PI * (x * y) as f64 / big_n as f64)
                .scale(1.0 / (big_n as f64).sqrt());
            assert!(
                amp.approx_eq(expected, 1e-10),
                "x={x} y={y}: {amp} vs {expected}"
            );
        }
    }
}

#[test]
fn stabilizer_agrees_with_statevector_on_random_clifford_circuits() {
    let mut rng = SplitMix64::new(2024);
    for trial in 0..200 {
        let n = 1 + rng.below(7);
        let circuit = random_clifford(n, 5 + rng.below(40), &mut rng);
        let psi = final_state(&circuit);
        let mut tableau = Tableau::new(n);
        for inst in &circuit.instructions {
            match inst {
                qsim::circuit::Instruction::Single { gate, qubit } => {
                    for op in gate.as_clifford().unwrap() {
                        tableau.apply(op, *qubit);
                    }
                }
                qsim::circuit::Instruction::CX { control, target } => tableau.cx(*control, *target),
                _ => unreachable!(),
            }
        }
        // 1. single-qubit marginals: a stabilizer state gives P(1) = 0, 1/2 or 1
        for q in 0..n {
            let p1 = psi.probability_one(q);
            if tableau.is_random(q) {
                assert!((p1 - 0.5).abs() < 1e-9, "trial {trial}: qubit {q} p1={p1}");
            } else {
                let outcome = tableau.clone().measure(q, &mut rng);
                assert!(
                    (p1 - if outcome { 1.0 } else { 0.0 }).abs() < 1e-9,
                    "trial {trial}: qubit {q}"
                );
            }
        }
        // 2. full outcomes: the stabilizer samples must land on the state vector's support,
        //    and every support point must be equally likely (a property of stabilizer states)
        let probs = psi.probabilities();
        let support: Vec<usize> = (0..probs.len()).filter(|&i| probs[i] > 1e-9).collect();
        assert!(
            support
                .iter()
                .all(|&i| (probs[i] - 1.0 / support.len() as f64).abs() < 1e-9)
        );
        let mut measured = circuit.clone();
        measured.measure_all();
        let counts = run_stabilizer(&measured, 200, &mut rng).unwrap();
        for key in counts.keys() {
            let index = usize::from_str_radix(key, 2).unwrap();
            assert!(
                probs[index] > 1e-9,
                "trial {trial}: stabilizer produced impossible {key}"
            );
        }
    }
}

#[test]
fn example_files_parse_and_run() {
    for (file, expected) in [
        ("examples/bell.qasm", vec!["00", "11"]),
        ("examples/ghz.qasm", vec!["00000", "11111"]),
    ] {
        let src = std::fs::read_to_string(file).unwrap();
        let c = qasm::parse(&src).unwrap();
        let mut rng = SplitMix64::new(1);
        let sv = qsim::circuit::run_statevector(&c, 500, &mut rng);
        let st = run_stabilizer(&c, 500, &mut rng).unwrap();
        assert_eq!(sv.keys().cloned().collect::<Vec<_>>(), expected);
        assert_eq!(st.keys().cloned().collect::<Vec<_>>(), expected);
    }
}
