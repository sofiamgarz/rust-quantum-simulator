"""Check qsim against Qiskit, and time it against Qiskit Aer.

Run from the repository root after `cargo build --release`:

    python compare/compare_aer.py            # everything: about 10 minutes
    python compare/compare_aer.py --quick    # correctness only

Every circuit is written as OpenQASM 2.0 and given to both simulators, so they
run exactly the same gates. Timings are simulation only: qsim reports its own
time excluding parsing and file output, and Aer reports `time_taken` for the
experiment. Each timing is the best of three runs.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit, qasm2, transpile
from qiskit.circuit.library import QFTGate
from qiskit.circuit.random import random_circuit
from qiskit.quantum_info import Statevector, random_clifford
from qiskit_aer import AerSimulator

ROOT = Path(__file__).resolve().parent.parent
QSIM = ROOT / "target" / "release" / "qsim"
RESULTS = ROOT / "results"
BASIS = [
    "h",
    "x",
    "y",
    "z",
    "s",
    "sdg",
    "t",
    "tdg",
    "sx",
    "rx",
    "ry",
    "rz",
    "p",
    "cx",
    "cz",
    "swap",
    "cp",
]
CLIFFORD_BASIS = ["h", "s", "sdg", "x", "y", "z", "cx", "cz", "swap"]


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", path.relative_to(ROOT))


def qsim(args: list[str]) -> dict:
    out = subprocess.run([str(QSIM), *args], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def qsim_state(
    qc: QuantumCircuit, tmp: Path, threads: int | None = None
) -> tuple[np.ndarray, float]:
    src, amps = tmp / "c.qasm", tmp / "amps.bin"
    src.write_text(qasm2.dumps(qc))
    extra = ["--threads", str(threads)] if threads else []
    info = qsim(["state", str(src), "--out", str(amps), *extra])
    return np.fromfile(amps, dtype=np.complex128), info["seconds"]


# --- correctness ------------------------------------------------------------------------------


def check_statevectors(tmp: Path) -> list[dict]:
    """Random circuits using every supported gate, and the QFT, against Qiskit Statevector."""
    rows = []
    for n in range(1, 15):
        for seed in range(5):
            qc = random_circuit(n, 8, max_operands=2, seed=1000 * n + seed)
            qc = transpile(
                qc, basis_gates=BASIS, optimization_level=0, seed_transpiler=seed
            )
            ours, _ = qsim_state(qc, tmp)
            ref = Statevector(qc).data
            rows.append(
                {
                    "circuit": "random",
                    "qubits": n,
                    "seed": seed,
                    "gates": sum(qc.count_ops().values()),
                    "infidelity": max(0.0, 1 - abs(np.vdot(ref, ours)) ** 2),
                }
            )
    for n in range(2, 17):
        qc = QuantumCircuit(n)
        qc.append(QFTGate(n), range(n))
        qc = transpile(qc, basis_gates=["h", "cp", "swap"])
        ours, _ = qsim_state(qc, tmp)
        ref = Statevector(qc).data
        rows.append(
            {
                "circuit": "qft",
                "qubits": n,
                "seed": 0,
                "gates": sum(qc.count_ops().values()),
                "infidelity": max(0.0, 1 - abs(np.vdot(ref, ours)) ** 2),
            }
        )
    worst = max(r["infidelity"] for r in rows)
    print(f"state vectors: {len(rows)} circuits, worst infidelity {worst:.1e}")
    return rows


def check_stabilizer(tmp: Path, shots: int = 4000) -> list[dict]:
    """Random Clifford circuits: qsim's stabilizer samples vs the exact distribution."""
    rows = []
    rng = np.random.default_rng(7)
    for n in range(1, 11):
        for seed in range(3):
            qc = random_clifford(n, seed=100 * n + seed).to_circuit()
            qc = transpile(
                qc, basis_gates=CLIFFORD_BASIS, optimization_level=1, seed_transpiler=0
            )
            exact = Statevector(qc).probabilities_dict()
            qc.measure_all()
            src = tmp / "c.qasm"
            src.write_text(qasm2.dumps(qc))
            info = qsim(
                [
                    "run",
                    str(src),
                    "--backend",
                    "stabilizer",
                    "--shots",
                    str(shots),
                    "--seed",
                    str(int(rng.integers(1 << 31))),
                ]
            )
            counts = info["counts"]
            outside = sum(v for k, v in counts.items() if exact.get(k, 0) < 1e-9)
            keys = set(exact) | set(counts)
            tvd = 0.5 * sum(
                abs(counts.get(k, 0) / shots - exact.get(k, 0)) for k in keys
            )
            support = sum(1 for p in exact.values() if p > 1e-9)
            # TVD of an honest sample from a uniform distribution on `support` outcomes
            expected = np.mean(
                [
                    0.5
                    * np.abs(
                        rng.multinomial(shots, [1 / support] * support) / shots
                        - 1 / support
                    ).sum()
                    for _ in range(200)
                ]
            )
            rows.append(
                {
                    "qubits": n,
                    "seed": seed,
                    "support": support,
                    "impossible_outcomes": outside,
                    "tvd": tvd,
                    "tvd_expected_from_sampling": expected,
                }
            )
    print(
        f"stabilizer: {len(rows)} circuits, impossible outcomes "
        f"{sum(r['impossible_outcomes'] for r in rows)}"
    )
    return rows


# --- speed ------------------------------------------------------------------------------------


def layered_circuit(n: int, layers: int = 10, seed: int = 0) -> QuantumCircuit:
    """Brickwork of random RY rotations and CX gates: a typical variational circuit."""
    rng = np.random.default_rng(seed)
    qc = QuantumCircuit(n)
    for layer in range(layers):
        for q in range(n):
            qc.ry(float(rng.uniform(0, 2 * np.pi)), q)
        for q in range(layer % 2, n - 1, 2):
            qc.cx(q, q + 1)
    return qc


def time_aer(qc: QuantumCircuit, **options) -> float:
    sim = AerSimulator(**options)
    best = np.inf
    for _ in range(3):
        result = sim.run(qc, shots=1).result()
        best = min(best, result.results[0].time_taken)
    return best


def speed_statevector(tmp: Path) -> list[dict]:
    rows = []
    cores = os.cpu_count()
    for n in range(10, 25, 2):
        for name, qc in (("layered", layered_circuit(n)), ("qft", _qft(n))):
            ours = {
                t: min(qsim_state(qc, tmp, t)[1] for _ in range(3)) for t in (1, cores)
            }
            saved = qc.copy()
            saved.save_statevector()
            aer = {
                "aer_1_thread": time_aer(
                    saved, method="statevector", max_parallel_threads=1
                ),
                "aer_all_threads": time_aer(saved, method="statevector"),
                "aer_no_fusion_1_thread": time_aer(
                    saved,
                    method="statevector",
                    max_parallel_threads=1,
                    fusion_enable=False,
                ),
            }
            rows.append(
                {
                    "circuit": name,
                    "qubits": n,
                    "gates": sum(qc.count_ops().values()),
                    "qsim_1_thread": ours[1],
                    "qsim_all_threads": ours[cores],
                    **aer,
                }
            )
            print(
                f"statevector {name:8s} n={n}: qsim {ours[1]:.4f}s / {ours[cores]:.4f}s, "
                f"aer {aer['aer_1_thread']:.4f}s / {aer['aer_all_threads']:.4f}s"
            )
    return rows


def _qft(n: int) -> QuantumCircuit:
    qc = QuantumCircuit(n)
    qc.append(QFTGate(n), range(n))
    return transpile(qc, basis_gates=["h", "cp", "swap"])


def random_clifford_gates(n: int, gates: int, seed: int) -> QuantumCircuit:
    rng = np.random.default_rng(seed)
    qc = QuantumCircuit(n)
    for _ in range(gates):
        kind = rng.integers(3)
        if kind == 0:
            qc.h(int(rng.integers(n)))
        elif kind == 1:
            qc.s(int(rng.integers(n)))
        else:
            a, b = rng.choice(n, 2, replace=False)
            qc.cx(int(a), int(b))
    qc.measure_all()
    return qc


def speed_stabilizer(tmp: Path) -> list[dict]:
    rows = []
    for n in (50, 100, 200, 500, 1000, 2000):
        qc = random_clifford_gates(n, 10 * n, seed=n)
        src = tmp / "c.qasm"
        src.write_text(qasm2.dumps(qc))
        ours = min(
            qsim(
                [
                    "run",
                    str(src),
                    "--backend",
                    "stabilizer",
                    "--shots",
                    "1",
                    "--seed",
                    "1",
                ]
            )["seconds"]
            for _ in range(3)
        )
        aer = time_aer(qc, method="stabilizer", max_parallel_threads=1)
        rows.append({"qubits": n, "gates": 10 * n, "qsim": ours, "aer_1_thread": aer})
        print(f"stabilizer n={n}: qsim {ours:.4f}s, aer {aer:.4f}s")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="correctness only")
    args = ap.parse_args()
    if not QSIM.exists():
        raise SystemExit("build first: cargo build --release")
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        write_csv(check_statevectors(tmp), RESULTS / "correctness_statevector.csv")
        write_csv(check_stabilizer(tmp), RESULTS / "correctness_stabilizer.csv")
        if not args.quick:
            write_csv(speed_statevector(tmp), RESULTS / "speed_statevector.csv")
            write_csv(speed_stabilizer(tmp), RESULTS / "speed_stabilizer.csv")
            import qiskit
            import qiskit_aer

            (RESULTS / "machine.txt").write_text(
                f"{platform.platform()}\n{platform.processor() or platform.machine()}, "
                f"{os.cpu_count()} cores\nqiskit {qiskit.__version__}, qiskit-aer "
                f"{qiskit_aer.__version__}\n{
                    subprocess.run(
                        ['rustc', '--version'], capture_output=True, text=True
                    ).stdout
                }"
            )


if __name__ == "__main__":
    main()
