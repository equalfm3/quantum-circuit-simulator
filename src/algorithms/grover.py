"""Grover's quantum search algorithm.

Searches an unstructured database of N = 2^n items for marked items in
O(√N) queries. Builds the oracle for marked items, constructs the
diffusion operator, computes the optimal iteration count, and runs
the algorithm with measurement.
"""

import argparse
import numpy as np
from numpy.typing import NDArray

from ..state.statevector import StateVector
from ..gates import single_qubit as sq
from ..gates import gate_utils as gu
from ..measurement.born_rule import measure_counts


def build_oracle(
    marked_items: list[int], num_qubits: int
) -> NDArray[np.complex128]:
    """Build the Grover oracle that flips the sign of marked states.

    O_f|x⟩ = (-1)^f(x)|x⟩ where f(x) = 1 for marked items.

    Args:
        marked_items: List of marked basis state indices.
        num_qubits: Number of qubits.

    Returns:
        2^n x 2^n diagonal oracle matrix.
    """
    dim = 2 ** num_qubits
    oracle = np.eye(dim, dtype=np.complex128)
    for item in marked_items:
        if item < 0 or item >= dim:
            raise ValueError(f"Marked item {item} out of range [0, {dim}).")
        oracle[item, item] = -1.0
    return oracle


def build_diffusion(num_qubits: int) -> NDArray[np.complex128]:
    """Build the Grover diffusion operator D = 2|ψ₀⟩⟨ψ₀| - I.

    |ψ₀⟩ is the uniform superposition state H^⊗n|0⟩^⊗n.

    Args:
        num_qubits: Number of qubits.

    Returns:
        2^n x 2^n diffusion operator matrix.
    """
    dim = 2 ** num_qubits
    psi0 = np.ones(dim, dtype=np.complex128) / np.sqrt(dim)
    return 2.0 * np.outer(psi0, psi0.conj()) - np.eye(dim, dtype=np.complex128)


def optimal_iterations(num_qubits: int, num_marked: int = 1) -> int:
    """Compute the optimal number of Grover iterations.

    k* = floor(π/4 · √(N/M)) where N = 2^n and M is the number of
    marked items.

    Args:
        num_qubits: Number of qubits (N = 2^n).
        num_marked: Number of marked items.

    Returns:
        Optimal iteration count.
    """
    n_total = 2 ** num_qubits
    if num_marked >= n_total:
        return 0
    return max(1, int(np.floor(np.pi / 4 * np.sqrt(n_total / num_marked))))


def run_grover(
    num_qubits: int,
    marked_items: list[int],
    iterations: int | None = None,
    shots: int = 1000,
) -> dict[str, int]:
    """Run Grover's search algorithm.

    Args:
        num_qubits: Number of qubits.
        marked_items: List of marked basis state indices to search for.
        iterations: Number of Grover iterations (None for optimal).
        shots: Number of measurement shots.

    Returns:
        Dictionary mapping binary outcome strings to counts.
    """
    opt_iter = optimal_iterations(num_qubits, len(marked_items))
    if iterations is None:
        iterations = opt_iter
    elif iterations != opt_iter:
        print(
            f"Warning: Using {iterations} iterations, "
            f"optimal is {opt_iter} for {len(marked_items)} marked items."
        )

    sv = StateVector(num_qubits)
    for i in range(num_qubits):
        sv.apply_single_qubit_gate(sq.hadamard(), i)

    oracle = build_oracle(marked_items, num_qubits)
    diffusion = build_diffusion(num_qubits)

    for _ in range(iterations):
        sv.apply_gate(oracle)
        sv.apply_gate(diffusion)

    return measure_counts(sv.amplitudes, num_qubits, shots)


def success_probability(num_qubits: int, num_marked: int, iterations: int) -> float:
    """Compute the theoretical success probability after k iterations.

    P(success) = sin²((2k+1)θ) where sin(θ) = √(M/N).

    Args:
        num_qubits: Number of qubits.
        num_marked: Number of marked items.
        iterations: Number of Grover iterations.

    Returns:
        Probability of measuring a marked item.
    """
    n_total = 2 ** num_qubits
    theta = np.arcsin(np.sqrt(num_marked / n_total))
    return float(np.sin((2 * iterations + 1) * theta) ** 2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Grover's search algorithm")
    parser.add_argument("--qubits", type=int, default=4, help="Number of qubits")
    parser.add_argument("--marked", type=int, nargs="+", default=[7], help="Marked items")
    parser.add_argument("--iterations", type=int, default=None, help="Grover iterations")
    parser.add_argument("--shots", type=int, default=1000, help="Measurement shots")
    args = parser.parse_args()

    n = args.qubits
    marked = args.marked
    opt = optimal_iterations(n, len(marked))
    iters = args.iterations if args.iterations else opt

    print(f"Grover's Search: {n} qubits, N={2**n}, marked={marked}")
    print(f"Optimal iterations: {opt}")
    print(f"Theoretical success probability: {success_probability(n, len(marked), iters):.4f}")

    counts = run_grover(n, marked, iters, args.shots)
    print(f"\nResults ({args.shots} shots):")
    for label in sorted(counts, key=counts.get, reverse=True)[:10]:
        marker = " ← marked" if int(label, 2) in marked else ""
        print(f"  |{label}⟩: {counts[label]}{marker}")
