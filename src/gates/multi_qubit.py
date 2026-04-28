"""Multi-qubit quantum gates.

Implements CNOT, CZ, SWAP, Toffoli (CCNOT), and Fredkin (CSWAP) gates.
Each gate is constructed from single-qubit gates using controlled gate
construction from gate_utils.
"""

import argparse
import numpy as np
from numpy.typing import NDArray

from . import single_qubit as sq
from . import gate_utils as gu


def cnot(control: int, target: int, num_qubits: int) -> NDArray[np.complex128]:
    """Controlled-NOT (CNOT) gate.

    Flips the target qubit when the control qubit is |1⟩.

    Args:
        control: Index of the control qubit.
        target: Index of the target qubit.
        num_qubits: Total number of qubits.

    Returns:
        2^n x 2^n CNOT gate matrix.
    """
    return gu.controlled_gate(sq.pauli_x(), control, target, num_qubits)


def cz(control: int, target: int, num_qubits: int) -> NDArray[np.complex128]:
    """Controlled-Z (CZ) gate.

    Applies a phase flip to the target when the control is |1⟩.

    Args:
        control: Index of the control qubit.
        target: Index of the target qubit.
        num_qubits: Total number of qubits.

    Returns:
        2^n x 2^n CZ gate matrix.
    """
    return gu.controlled_gate(sq.pauli_z(), control, target, num_qubits)


def swap(qubit_a: int, qubit_b: int, num_qubits: int) -> NDArray[np.complex128]:
    """SWAP gate: exchanges the states of two qubits.

    Implemented as three CNOTs: CNOT(a,b) @ CNOT(b,a) @ CNOT(a,b).

    Args:
        qubit_a: First qubit index.
        qubit_b: Second qubit index.
        num_qubits: Total number of qubits.

    Returns:
        2^n x 2^n SWAP gate matrix.
    """
    c1 = cnot(qubit_a, qubit_b, num_qubits)
    c2 = cnot(qubit_b, qubit_a, num_qubits)
    c3 = cnot(qubit_a, qubit_b, num_qubits)
    return c3 @ c2 @ c1


def toffoli(
    control1: int, control2: int, target: int, num_qubits: int
) -> NDArray[np.complex128]:
    """Toffoli (CCNOT) gate: flips target when both controls are |1⟩.

    Args:
        control1: First control qubit index.
        control2: Second control qubit index.
        target: Target qubit index.
        num_qubits: Total number of qubits.

    Returns:
        2^n x 2^n Toffoli gate matrix.
    """
    return gu.multi_controlled_gate(
        sq.pauli_x(), [control1, control2], target, num_qubits
    )


def fredkin(
    control: int, target1: int, target2: int, num_qubits: int
) -> NDArray[np.complex128]:
    """Fredkin (CSWAP) gate: swaps two target qubits when control is |1⟩.

    Implemented using Toffoli and CNOT gates.

    Args:
        control: Control qubit index.
        target1: First target qubit index.
        target2: Second target qubit index.
        num_qubits: Total number of qubits.

    Returns:
        2^n x 2^n Fredkin gate matrix.
    """
    c1 = cnot(target2, target1, num_qubits)
    toff = toffoli(control, target1, target2, num_qubits)
    c2 = cnot(target2, target1, num_qubits)
    return c2 @ toff @ c1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Display multi-qubit gate matrices")
    parser.add_argument("--gate", default="CNOT", help="Gate name (CNOT, CZ, SWAP, Toffoli, Fredkin)")
    parser.add_argument("--num-qubits", type=int, default=2, help="Number of qubits")
    args = parser.parse_args()

    n = args.num_qubits
    gate_name = args.gate.upper()

    if gate_name == "CNOT":
        matrix = cnot(0, 1, max(n, 2))
    elif gate_name == "CZ":
        matrix = cz(0, 1, max(n, 2))
    elif gate_name == "SWAP":
        matrix = swap(0, 1, max(n, 2))
    elif gate_name == "TOFFOLI":
        matrix = toffoli(0, 1, 2, max(n, 3))
    elif gate_name == "FREDKIN":
        matrix = fredkin(0, 1, 2, max(n, 3))
    else:
        raise ValueError(f"Unknown gate: {args.gate}")

    print(f"{args.gate} gate ({n} qubits):")
    print(matrix.real.round(3))
    print(f"\nUnitary check: {np.allclose(matrix.conj().T @ matrix, np.eye(matrix.shape[0]))}")
