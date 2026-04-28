"""Probabilistic measurement via the Born rule.

Samples from the |α_i|² probability distribution. Supports measuring
all qubits or a subset with partial collapse and renormalization.
"""

import argparse
import numpy as np
from numpy.typing import NDArray


def measure_all(amplitudes: NDArray[np.complex128], shots: int = 1) -> list[int]:
    """Measure all qubits, sampling from the Born rule distribution.

    Args:
        amplitudes: State vector amplitudes.
        shots: Number of measurement samples.

    Returns:
        List of measurement outcomes (integer basis state indices).
    """
    probs = np.abs(amplitudes) ** 2
    probs = probs / probs.sum()
    return list(np.random.choice(len(amplitudes), size=shots, p=probs))


def measure_counts(
    amplitudes: NDArray[np.complex128], num_qubits: int, shots: int = 1000
) -> dict[str, int]:
    """Measure all qubits and return a histogram of outcomes.

    Args:
        amplitudes: State vector amplitudes.
        num_qubits: Number of qubits (for binary string formatting).
        shots: Number of measurement samples.

    Returns:
        Dictionary mapping binary outcome strings to counts.
    """
    outcomes = measure_all(amplitudes, shots)
    counts: dict[str, int] = {}
    for outcome in outcomes:
        label = format(outcome, f"0{num_qubits}b")
        counts[label] = counts.get(label, 0) + 1
    return counts


def measure_qubit(
    amplitudes: NDArray[np.complex128], qubit: int, num_qubits: int
) -> tuple[int, NDArray[np.complex128]]:
    """Measure a single qubit, collapsing the state.

    Computes the marginal probability of the qubit being |0⟩ or |1⟩,
    samples an outcome, and returns the collapsed, renormalized state.

    Args:
        amplitudes: State vector amplitudes.
        qubit: Index of the qubit to measure (0-indexed from MSB).
        num_qubits: Total number of qubits.

    Returns:
        Tuple of (outcome, collapsed_amplitudes) where outcome is 0 or 1.
    """
    dim = len(amplitudes)
    qubit_mask = 1 << (num_qubits - 1 - qubit)

    prob_zero = 0.0
    for i in range(dim):
        if not (i & qubit_mask):
            prob_zero += abs(amplitudes[i]) ** 2

    outcome = 0 if np.random.random() < prob_zero else 1
    prob_outcome = prob_zero if outcome == 0 else (1.0 - prob_zero)

    collapsed = np.zeros_like(amplitudes)
    for i in range(dim):
        bit_val = 1 if (i & qubit_mask) else 0
        if bit_val == outcome:
            collapsed[i] = amplitudes[i]

    if prob_outcome > 0:
        collapsed /= np.sqrt(prob_outcome)
    return outcome, collapsed


def measure_subset(
    amplitudes: NDArray[np.complex128], qubits: list[int], num_qubits: int
) -> tuple[list[int], NDArray[np.complex128]]:
    """Measure a subset of qubits sequentially with partial collapse.

    Each qubit is measured in order, collapsing the state before the
    next measurement.

    Args:
        amplitudes: State vector amplitudes.
        qubits: List of qubit indices to measure.
        num_qubits: Total number of qubits.

    Returns:
        Tuple of (outcomes, collapsed_amplitudes) where outcomes is a list
        of 0/1 values for each measured qubit.
    """
    current = amplitudes.copy()
    outcomes = []
    for q in qubits:
        outcome, current = measure_qubit(current, q, num_qubits)
        outcomes.append(outcome)
    return outcomes, current


def get_probabilities(amplitudes: NDArray[np.complex128]) -> NDArray[np.float64]:
    """Compute Born rule probabilities from state vector amplitudes.

    Args:
        amplitudes: State vector amplitudes.

    Returns:
        Probability array where p_i = |α_i|².
    """
    return np.abs(amplitudes) ** 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Born rule measurement demo")
    parser.add_argument("--qubits", type=int, default=2, help="Number of qubits")
    parser.add_argument("--shots", type=int, default=1000, help="Number of shots")
    args = parser.parse_args()

    from ..state.statevector import parse_circuit

    sv = parse_circuit("H(0), CNOT(0,1)", args.qubits)
    print(f"State: {sv}")
    print(f"\nFull measurement ({args.shots} shots):")
    counts = measure_counts(sv.amplitudes, args.qubits, args.shots)
    for label in sorted(counts, key=counts.get, reverse=True):
        print(f"  |{label}⟩: {counts[label]}")

    print(f"\nPartial measurement (qubit 0):")
    outcome, collapsed = measure_qubit(sv.amplitudes.copy(), 0, args.qubits)
    print(f"  Outcome: {outcome}")
    print(f"  Collapsed probabilities: {get_probabilities(collapsed).round(4)}")
