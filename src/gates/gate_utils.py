"""Utility functions for quantum gate operations.

Provides tensor product expansion to embed single-qubit gates into n-qubit
Hilbert spaces, gate composition, and controlled gate construction using
bitmask indexing.
"""

import argparse
import numpy as np
from numpy.typing import NDArray


def tensor_product(a: NDArray[np.complex128], b: NDArray[np.complex128]) -> NDArray[np.complex128]:
    """Compute the Kronecker (tensor) product of two matrices.

    Args:
        a: First matrix.
        b: Second matrix.

    Returns:
        Kronecker product A ⊗ B.
    """
    return np.kron(a, b)


def expand_gate(
    gate: NDArray[np.complex128], target: int, num_qubits: int
) -> NDArray[np.complex128]:
    """Expand a single-qubit gate into the full n-qubit Hilbert space.

    Constructs I ⊗ ... ⊗ gate ⊗ ... ⊗ I where gate acts on the target qubit.

    Args:
        gate: 2x2 single-qubit gate matrix.
        target: Index of the target qubit (0-indexed from MSB).
        num_qubits: Total number of qubits in the system.

    Returns:
        2^n x 2^n matrix acting on the full state space.

    Raises:
        ValueError: If target is out of range.
    """
    if target < 0 or target >= num_qubits:
        raise ValueError(f"Target qubit {target} out of range for {num_qubits}-qubit system.")
    result = np.array([[1]], dtype=np.complex128)
    for i in range(num_qubits):
        if i == target:
            result = np.kron(result, gate)
        else:
            result = np.kron(result, np.eye(2, dtype=np.complex128))
    return result


def compose_gates(*gates: NDArray[np.complex128]) -> NDArray[np.complex128]:
    """Compose multiple gates by matrix multiplication (right to left).

    Gates are applied in the order given: compose(A, B, C) = C @ B @ A,
    meaning A is applied first.

    Args:
        *gates: Gate matrices to compose, in application order.

    Returns:
        Composed gate matrix.
    """
    result = gates[0]
    for g in gates[1:]:
        result = g @ result
    return result


def controlled_gate(
    gate: NDArray[np.complex128],
    control: int,
    target: int,
    num_qubits: int,
) -> NDArray[np.complex128]:
    """Construct a controlled-U gate using bitmask indexing.

    Applies gate to the target qubit only when the control qubit is |1⟩.
    Uses direct index manipulation on the full unitary matrix.

    Args:
        gate: 2x2 single-qubit gate to control.
        control: Index of the control qubit.
        target: Index of the target qubit.
        num_qubits: Total number of qubits.

    Returns:
        2^n x 2^n controlled gate matrix.

    Raises:
        ValueError: If control equals target or indices are out of range.
    """
    if control == target:
        raise ValueError("Control and target qubits must be different.")
    dim = 2 ** num_qubits
    result = np.eye(dim, dtype=np.complex128)
    control_mask = 1 << (num_qubits - 1 - control)
    target_mask = 1 << (num_qubits - 1 - target)

    for i in range(dim):
        if not (i & control_mask):
            continue
        if i & target_mask:
            continue
        j = i | target_mask
        result[i, i] = gate[0, 0]
        result[i, j] = gate[0, 1]
        result[j, i] = gate[1, 0]
        result[j, j] = gate[1, 1]
    return result


def multi_controlled_gate(
    gate: NDArray[np.complex128],
    controls: list[int],
    target: int,
    num_qubits: int,
) -> NDArray[np.complex128]:
    """Construct a multi-controlled gate using bitmask indexing.

    Applies gate to target only when ALL control qubits are |1⟩.

    Args:
        gate: 2x2 single-qubit gate to control.
        controls: List of control qubit indices.
        target: Index of the target qubit.
        num_qubits: Total number of qubits.

    Returns:
        2^n x 2^n multi-controlled gate matrix.
    """
    dim = 2 ** num_qubits
    result = np.eye(dim, dtype=np.complex128)
    control_masks = [1 << (num_qubits - 1 - c) for c in controls]
    target_mask = 1 << (num_qubits - 1 - target)

    for i in range(dim):
        if not all(i & cm for cm in control_masks):
            continue
        if i & target_mask:
            continue
        j = i | target_mask
        result[i, i] = gate[0, 0]
        result[i, j] = gate[0, 1]
        result[j, i] = gate[1, 0]
        result[j, j] = gate[1, 1]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gate utility demonstrations")
    parser.add_argument("--num-qubits", type=int, default=2, help="Number of qubits")
    args = parser.parse_args()

    from . import single_qubit as sq

    h = sq.hadamard()
    x = sq.pauli_x()

    print(f"Hadamard expanded to qubit 0 of {args.num_qubits}-qubit system:")
    print(expand_gate(h, 0, args.num_qubits).real.round(3))

    print(f"\nCNOT (control=0, target=1) for {args.num_qubits} qubits:")
    cnot = controlled_gate(x, 0, 1, args.num_qubits)
    print(cnot.real.round(3))
