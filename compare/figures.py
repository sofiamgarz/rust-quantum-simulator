"""Charts for the README, drawn from results/*.csv (run compare_aer.py first)."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS, OUT = ROOT / "results", ROOT / "docs" / "figures"
INK, BLUE, ORANGE, GREY, PURPLE = "#1f2933", "#2f6fdf", "#e8833a", "#9aa5b1", "#7b5ea7"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": GREY,
        "axes.grid": True,
        "grid.color": "#e4e7eb",
        "legend.frameon": False,
        "svg.fonttype": "none",
    }
)


def rows(name: str) -> list[dict]:
    with (RESULTS / name).open() as f:
        return [
            {k: (float(v) if k != "circuit" else v) for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.svg", format="svg", metadata={"Date": None})
    plt.close(fig)
    print("wrote", (OUT / f"{name}.svg").relative_to(ROOT))


def statevector_speed() -> None:
    data = rows("speed_statevector.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    titles = {
        "layered": "10 layers of RY + CX (variational-style)",
        "qft": "Quantum Fourier transform",
    }
    series = (
        ("qsim_1_thread", "qsim, 1 thread", ORANGE, "-"),
        ("qsim_all_threads", "qsim, 8 threads", ORANGE, "--"),
        ("aer_1_thread", "Qiskit Aer, 1 thread", BLUE, "-"),
        ("aer_all_threads", "Qiskit Aer, all threads", BLUE, "--"),
        ("aer_no_fusion_1_thread", "Qiskit Aer, 1 thread, gate fusion off", GREY, ":"),
    )
    for ax, circuit in zip(axes, ("layered", "qft"), strict=True):
        pts = [r for r in data if r["circuit"] == circuit]
        for key, label, colour, ls in series:
            ax.plot(
                [r["qubits"] for r in pts],
                [r[key] for r in pts],
                ls,
                marker="o",
                ms=4,
                color=colour,
                label=label,
            )
        ax.set_yscale("log")
        ax.set(xlabel="qubits", title=titles[circuit])
    axes[0].set_ylabel("simulation time (s, best of 3)")
    axes[0].legend(fontsize=8)
    save(fig, "speed_statevector")


def stabilizer_speed() -> None:
    data = rows("speed_stabilizer.csv")
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(
        [r["qubits"] for r in data],
        [r["qsim"] for r in data],
        "o-",
        color=ORANGE,
        label="qsim",
    )
    ax.plot(
        [r["qubits"] for r in data],
        [r["aer_1_thread"] for r in data],
        "o-",
        color=BLUE,
        label="Qiskit Aer (stabilizer), 1 thread",
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set(
        xlabel="qubits (random Clifford circuit with 10 gates per qubit, then measure all)",
        ylabel="time (s)",
        title="Stabilizer simulation: 2,000 qubits in under a second",
    )
    ax.legend()
    save(fig, "speed_stabilizer")


def memory_wall() -> None:
    """Why the state vector stops at ~30 qubits and the tableau does not."""
    import numpy as np

    n = np.arange(1, 51)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(n, 16.0 * 2.0**n, color=ORANGE, lw=2, label="state vector: 16 bytes x 2^n")
    ax.plot(
        n,
        (2 * n + 1) * 2 * np.ceil(n / 64) * 8 + (2 * n + 1),
        color=PURPLE,
        lw=2,
        label="stabilizer tableau: about n^2 / 2 bytes",
    )
    for label, size in (("16 GB laptop", 16e9), ("1 TB server", 1e12)):
        ax.axhline(size, color=GREY, ls=":", lw=1)
        ax.text(1.5, size * 1.6, label, fontsize=8, color=INK)
    ax.set_yscale("log")
    ax.set(xlabel="qubits", ylabel="memory (bytes)", title="The memory wall")
    ax.legend(loc=(0.45, 0.28))
    save(fig, "memory")


if __name__ == "__main__":
    statevector_speed()
    stabilizer_speed()
    memory_wall()
