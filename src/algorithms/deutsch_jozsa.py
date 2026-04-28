"""Deutsch-Jozsa algorithm.

Determines whether a Boolean function f: {0,1}^n → {0,1} is constant
(same output for all inputs) or balanced (outputs 0 for exactly half)
using a single quantum query. Classically requires up to 2^(n-1)+1 queries.
"""

import argparse
import numpy as np
from numpy.typing import NDArray

from ..state.statevector import StateVector
from ..gates import single_qubit as sq
from ..gates import gate_utils as gu
from ..measurement.born_rule import measure_all


def build_constant_oracle(
    num_qubits: int, value: int = 0
) -> NDArray[np.complex128]:
    """Build an oracle for a constant function.

    f(x) = value for all x. The oracle applies a phase of (-1)^value
    to the ancilla qubit.

    Args:
        num_qubits: Number of input qubits (total circuit has n+1 qubits).
        value: Constant output value (0 or 1).

    Returns:
        2^(n+1) x 2^(n+1) oracle matrix.
    """
    total = num_qubits + 1
    dim = 2 ** total
    oracle = np.eye(dim, dtype=np.complex128)
    if value == 1:
        x_gate = gu.expand_gate(sq.pauli_x(), num_qubits, total)
        oracle = x_gate
    return oracle


def build_balanced_oracle(
    num_qubits: int, pattern: int | None = None
) -> NDArray[np.complex128]:
    """Build an oracle for a balanced function.

    f(x) = x · s (mod 2) for a random or specified bit pattern s.
    The oracle applies CNOT from each input qubit where s has a 1 bit
    to the ancilla qubit.

    Args:
        num_qubits: Number of input qubits.
        pattern: Bit pattern for the balanced function. If None, uses
                 a random non-zero pattern.

    Returns:
        2^(n+1) x 2^(n+1) oracle matrix.
    """
    total = num_qubits + 1
    if pattern is None:
        pattern = np.random.randint(1, 2 ** num_qubits)

    dim = 2 ** total
    oracle = np.eye(dim, dtype=np.complex128)
    ancilla = num_qubits

    for i in range(num_qubits):
        if pattern & (1 << (num_qubits - 1 - i)):
            cnot = gu.controlled_gate(sq.pauli_x(), i, ancilla, total)
            oracle = cnot @ oracle
    return oracle


def run_deutsch_jozsa(
    num_qubits: int, oracle_type: str = "balanced", pattern: int | None = None
) -> tuple[str, list[int]]:
    """Run the Deutsch-Jozsa algorithm.

    Prepares input qubits in |0⟩ and ancilla in |1⟩, applies H to all,
    applies the oracle, applies H to input qubits, and measures.

    Args:
        num_qubits: Number of input qubits.
        oracle_type: "constant" or "balanced".
        pattern: Bit pattern for balanced oracle (optional).

    Returns:
        Tuple of (result, measurements) where result is "constant" or
        "balanced" and measurements is the list of input qubit outcomes.
    """
    total = num_qubits + 1
    sv = StateVector(total)

    sv.apply_single_qubit_gate(sq.pauli_x(), num_qubits)

    for i in range(total):
        sv.apply_single_qubit_gate(sq.hadamard(), i)

    if oracle_type == "constant":
        value = np.random.choice([0, 1]) if pattern is None else pattern
        oracle = build_constant_oracle(num_qubits, value)
    elif oracle_type == "balanced":
        oracle = build_balanced_oracle(num_qubits, pattern)
    else:
        raise ValueError(f"Unknown oracle type: {oracle_type}")

    sv.apply_gate(oracle)

    for i in range(num_qubits):
        sv.apply_single_qubit_gate(sq.hadamard(), i)

    outcomes = measure_all(sv.amplitudes, shots=1)
    outcome = outcomes[0]
    bits = format(outcome, f"0{total}b")
    input_bits = [int(b) for b in bits[:num_qubits]]

    result = "constant" if all(b == 0 for b in input_bits) else "balanced"
    return result, input_bits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Deutsch-Jozsa algorithm")
    parser.add_argument("--qubits", type=int, default=3, help="Number of input qubits")
    parser.add_argument("--oracle", type=str, default="balanced",
                        choices=["constant", "balanced"], help="Oracle type")
    parser.add_argument("--trials", type=int, default=10, help="Number of trials")
    args = parser.parse_args()

    print(f"Deutsch-Jozsa Algorithm: {args.qubits} input qubits, oracle={args.oracle}")
    print(f"Classical queries needed: up to {2**(args.qubits-1) + 1}")
    print(f"Quantum queries needed: 1\n")

    results = {"constant": 0, "balanced": 0}
    for trial in range(args.trials):
        result, bits = run_deutsch_jozsa(args.qubits, args.oracle)
        results[result] += 1
        print(f"  Trial {trial+1}: measured {bits} → {result}")

    print(f"\nSummary: {results}")
    expected = args.oracle
    accuracy = results[expected] / args.trials
    print(f"Accuracy: {accuracy:.1%} (expected: {expected})")
