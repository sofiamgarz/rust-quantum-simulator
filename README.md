# rust-quantum-simulator

**A quantum circuit simulator in Rust, written from scratch: an exact state-vector engine for any circuit up to ~30 qubits, a stabilizer (CHP tableau) engine for Clifford circuits on thousands of qubits, and an OpenQASM 2.0 parser, all checked against Qiskit.**

| | |
|---|---|
| **Correct** | 85 circuits checked against Qiskit's `Statevector`, worst infidelity **5.8 × 10<sup>−15</sup>**. 200 random Clifford circuits checked stabilizer vs state vector inside the test suite, plus 30 more against exact distributions, with 0 impossible outcomes. |
| **Fast** | On 24-qubit circuits, faster than Qiskit Aer on one thread (6.0 s vs 7.6 s, and 3.2 s vs 5.3 s on the QFT). With all 8 cores, faster on the QFT (1.0 s vs 1.3 s) and slower on a layered circuit (2.4 s vs 1.9 s). A 2,000-qubit Clifford circuit with 20,000 gates simulates and measures in 0.31 s. |
| **Small** | About 2,500 lines of Rust including comments and tests, one dependency (`rayon`, for threads). No unsafe code. |
| **Teaching** | Every file is commented for someone new to Rust, and [docs/LEARNING_RUST.md](docs/LEARNING_RUST.md) walks through the code in order, with 10 exercises. |

```bash
cargo build --release
./target/release/qsim run examples/bell.qasm --shots 1000
# {"backend": "statevector", "qubits": 2, "gates": 2, "shots": 1000, "seconds": 0.000012, "counts": {"00": 497, "11": 503}}

./target/release/qsim run examples/ghz.qasm --backend stabilizer --shots 1000
./target/release/qsim state my_circuit.qasm --out amplitudes.bin     # numpy: np.fromfile(..., np.complex128)
```

Or use it as a library:

```rust
use qsim::circuit::{run_statevector, Circuit};
use qsim::rng::SplitMix64;

let mut bell = Circuit::new(2, 2);
bell.h(0).cx(0, 1).measure_all();
let counts = run_statevector(&bell, 1000, &mut SplitMix64::new(42));   // {"00": ~500, "11": ~500}
```

---

## Two ways to simulate a quantum computer

```mermaid
flowchart LR
    Q[OpenQASM 2.0 file] --> P[qasm.rs<br/>lexer + recursive-descent parser]
    B[Rust code<br/>Circuit builder] --> C
    P --> C[circuit.rs<br/>Circuit = Vec of Instruction]
    C -->|any gates| SV[statevector.rs<br/>2^n complex amplitudes<br/>multithreaded with rayon]
    C -->|Clifford gates only| ST[stabilizer.rs<br/>CHP tableau, 2n Pauli rows<br/>bit-packed in u64]
    SV --> R[counts / final state]
    ST --> R
```

**State vector.** Store all 2<sup>n</sup> complex amplitudes and multiply by each gate. Exact for any circuit, but memory doubles with every qubit: 24 qubits take 256 MiB, 30 take 16 GiB, and 50 would take 18 petabytes.

**Stabilizer tableau.** The Gottesman–Knill theorem says circuits made only of H, S and CNOT gates (Clifford circuits) can be simulated efficiently. Instead of amplitudes, the simulator tracks the n Pauli operators that leave the state unchanged. The Bell state, for example, is fully described by "XX" and "ZZ". Each gate rewrites these Pauli strings with a few bit operations, following the CHP algorithm of Aaronson and Gottesman (2004), with bits packed 64 qubits per machine word. Clifford circuits are not universal, but they are exactly what quantum error-correction codes are built from, which is why stabilizer simulators exist.

![Memory](docs/figures/memory.svg)

## Checked against Qiskit

`compare/compare_aer.py` writes each circuit as OpenQASM, runs it through both simulators and compares the results:

| Check | Circuits | Result |
|---|---|---|
| Final state vs `qiskit.quantum_info.Statevector` | 70 random circuits (1–14 qubits, up to 332 gates, transpiled to the parser's 17-gate set) + 15 QFTs (2–16 qubits) | worst 1 − fidelity = 5.8 × 10<sup>−15</sup> |
| Stabilizer samples vs the exact distribution | 30 random Clifford circuits (1–10 qubits), 4,000 shots each | 0 impossible outcomes; distances to the exact distribution match the sampling noise expected for 4,000 shots |
| Stabilizer vs state vector (`cargo test`) | 200 random Clifford circuits | every single-qubit marginal and every sampled outcome agree |
| Teleportation (`examples/teleport.qasm`) | | P(Bob reads 1) = 0.274 over 100,000 shots, against sin²(0.55) = 0.272 |

The test suite has 34 tests (`cargo test`). CI also runs the Qiskit comparison on every push.

## Speed

Same circuits, same machine (8-core Apple-silicon laptop, `results/machine.txt`). The times measure simulation only: qsim's own timer excludes parsing and output, and Aer's `time_taken` covers the experiment. Each time is the best of 3.

![State-vector speed](docs/figures/speed_statevector.svg)

| 24 qubits | qsim, 1 thread | qsim, 8 threads | Aer, 1 thread | Aer, all threads |
|---|---|---|---|---|
| 10 layers of RY + CX (355 gates) | 5.96 s | 2.35 s | 7.59 s | **1.91 s** |
| Quantum Fourier transform (294 gates) | 3.18 s | **1.03 s** | 5.28 s | 1.34 s |

This needs context, because Aer is a mature, heavily optimised C++ simulator:
- At this size both programs are limited by **memory bandwidth**, not arithmetic. Each gate streams 256 MiB through the CPU, so simple, cache-friendly loops are already close to the limit.
- Aer's **gate fusion** merges consecutive gates into larger matrices to stream the state less often. It matters: with fusion off, Aer takes 9.5 s on the layered circuit on one thread, slower than qsim. qsim has no fusion yet; adding it is exercise 10 in the learning guide.
- Aer copies the final state back into Python. I measured this separately (run with measurement only, no saved state): it costs under 1 s at 24 qubits and does not change the picture.
- These numbers come from one ARM laptop. On other hardware, for example an x86 server, the comparison may look different.
- Aer scales better with threads: its multithreaded run is 4.0× faster than its single-threaded one on the layered circuit, against 2.5× for qsim. In qsim, threads cost more than they save on small states (in an earlier run that used them from 14 qubits, 8 threads were slower than 1 at 14 and 16 qubits), so it only uses them from 18 qubits up.

![Stabilizer speed](docs/figures/speed_stabilizer.svg)

For Clifford circuits, the tableau handles 2,000 qubits and 20,000 gates in 0.31 s, where Aer's stabilizer method takes 0.75 s. Up to 500 qubits both take milliseconds or less and neither is consistently ahead (Aer is faster at 200); from 1,000 qubits up, qsim is.

## Code tour

```
src/
  complex.rs      complex numbers and operator overloading (traits)
  rng.rs          SplitMix64 random numbers (seedable, no dependency)
  gates.rs        the Gate enum, 2x2 matrices, Clifford decompositions
  statevector.rs  amplitudes, gates via split_at_mut, rayon threads, measurement
  stabilizer.rs   the CHP tableau: bit-packed Pauli rows, rowsum, measurement
  circuit.rs      Instruction / Circuit, running on either engine, QFT, random Clifford circuits
  qasm.rs         OpenQASM 2.0 lexer and recursive-descent parser, errors with line numbers
  main.rs         the qsim command line
tests/agreement.rs   QFT vs formula, stabilizer vs state vector, example files
compare/             Qiskit / Aer comparison and the charts
docs/LEARNING_RUST.md
```

Three details are worth reading in the code:
- **Applying a gate without index arithmetic.** A gate on qubit q pairs amplitudes 2<sup>q</sup> apart. `chunks_mut` cuts the vector into blocks and `split_at_mut` splits each block into its two halves, so the inner loop simply walks two slices together. The same code becomes multithreaded by changing `chunks_mut` to rayon's `par_chunks_mut`. The borrow checker proves that no two threads write the same amplitude.
- **The sign of a product of Pauli strings** (`rowsum` in `stabilizer.rs`) is computed 64 qubits at a time with bit masks and `count_ones` (a single popcount instruction).
- **A bug caught by an assertion.** Following the published measurement algorithm literally multiplies one row by its own anticommuting partner, which produces an imaginary phase. The paper ignores it because that row is overwritten immediately afterwards. A `debug_assert!` caught it the first time the random-circuit test ran, and the fix is to skip that row.

## Limitations

- **OpenQASM 2.0 subset.** There are no custom `gate` definitions, no `if` and no `reset`; Qiskit's exporter avoids them after transpiling to standard gates. Mid-circuit measurement is supported.
- **No noise models** and no gate fusion yet. Both are natural next steps.
- **The stabilizer engine accepts Clifford gates only:** H, S, S†, X, Y, Z, √X, CX, CZ, SWAP, and rotations by multiples of π/2. A T gate is rejected with a clear error.
- **Benchmarks come from one machine** (see above).

## References

- S. Aaronson, D. Gottesman, *Improved simulation of stabilizer circuits*, Phys. Rev. A 70, 052328 (2004). arXiv:quant-ph/0406196.
- D. Gottesman, *The Heisenberg representation of quantum computers*, arXiv:quant-ph/9807006 (1998).
- M. A. Nielsen, I. L. Chuang, *Quantum Computation and Quantum Information*, Cambridge University Press (2010), section 5.1 (the QFT) and chapter 10 (stabilizer codes).
- A. W. Cross, L. S. Bishop, J. A. Smolin, J. M. Gambetta, *Open Quantum Assembly Language*, arXiv:1707.03429 (2017).
- G. L. Steele, D. Lea, C. H. Flood, *Fast splittable pseudorandom number generators*, OOPSLA 2014.

Related: [post-quantum-lab](https://github.com/sofiamgarz/post-quantum-lab), [qkd-lab](https://github.com/sofiamgarz/qkd-lab), [quantum-option-pricing](https://github.com/sofiamgarz/quantum-option-pricing), [quantum-ml-benchmark](https://github.com/sofiamgarz/quantum-ml-benchmark).

MIT licence.
