"""Expectation value computation for quantum observables.

Computes ⟨ψ|O|ψ⟩ for Pauli observables and arbitrary Hermitian operators.
Supports single-qubit Pauli expectations and multi-qubit tensor product
observables.
"""

import argparse
import numpy as np
from numpy.typing import NDArray

from ..gates import single_qubit as sq
from ..gates import gate_utils as gu


PAULI_MATRICES: dict[str, NDArray[np.complex128]] = {
    "I": np.eye(2, dtype=np.complex128),
    "X": sq.pauli_x(),
    "Y": sq.pauli_y(),
    "Z": sq.pauli_z(),
}


def expectation_value(
    amplitudes: NDArray[np.complex128], operator: NDArray[np.complex128]
) -> float:
    """Compute the expectation value ⟨ψ|O|ψ⟩.

    Args:
        amplitudes: State vector amplitudes.
        operator: Hermitian operator matrix (same dimension as state).

    Returns:
        Real expectation value.
    """
    result = amplitudes.conj() @ operator @ amplitudes
    return float(np.real(result))


def pauli_expectation(
    amplitudes: NDArray[np.complex128], pauli: str, qubit: int, num_qubits: int
) -> float:
    """Compute expectation value of a single Pauli operator on one qubit.

    Args:
        amplitudes: State vector amplitudes.
        pauli: Pauli operator name ("X", "Y", "Z", or "I").
        qubit: Target qubit index.
        num_qubits: Total number of qubits.

    Returns:
        Expectation value ⟨ψ|σ_qubit|ψ⟩.

    Raises:
        ValueError: If pauli is not a valid Pauli name.
    """
    if pauli not in PAULI_MATRICES:
        raise ValueError(f"Unknown Pauli operator: {pauli}. Use I, X, Y, or Z.")
    op = gu.expand_gate(PAULI_MATRICES[pauli], qubit, num_qubits)
    return expectation_value(amplitudes, op)


def tensor_product_expectation(
    amplitudes: NDArray[np.complex128], pauli_string: str
) -> float:
    """Compute expectation value of a tensor product of Pauli operators.

    The pauli_string specifies one Pauli per qubit, e.g., "ZZI" means
    Z⊗Z⊗I for a 3-qubit system.

    Args:
        amplitudes: State vector amplitudes.
        pauli_string: String of Pauli operators (I, X, Y, Z), one per qubit.

    Returns:
        Expectation value ⟨ψ|P₁⊗P₂⊗...⊗Pₙ|ψ⟩.

    Raises:
        ValueError: If string length doesn't match qubit count.
    """
    num_qubits = len(pauli_string)
    expected_dim = 2 ** num_qubits
    if len(amplitudes) != expected_dim:
        raise ValueError(
            f"Pauli string length {num_qubits} doesn't match "
            f"state dimension {len(amplitudes)}."
        )

    operator = np.array([[1]], dtype=np.complex128)
    for char in pauli_string:
        if char not in PAULI_MATRICES:
            raise ValueError(f"Unknown Pauli operator: {char}")
        operator = np.kron(operator, PAULI_MATRICES[char])

    return expectation_value(amplitudes, operator)


def variance(
    amplitudes: NDArray[np.complex128], operator: NDArray[np.complex128]
) -> float:
    """Compute the variance Var(O) = ⟨O²⟩ - ⟨O⟩².

    Args:
        amplitudes: State vector amplitudes.
        operator: Hermitian operator matrix.

    Returns:
        Variance of the observable.
    """
    exp_o = expectation_value(amplitudes, operator)
    exp_o2 = expectation_value(amplitudes, operator @ operator)
    return float(exp_o2 - exp_o ** 2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Expectation value computation")
    parser.add_argument("--qubits", type=int, default=2, help="Number of qubits")
    parser.add_argument("--observable", type=str, default="ZZ", help="Pauli string observable")
    args = parser.parse_args()

    from ..state.statevector import parse_circuit

    sv = parse_circuit("H(0), CNOT(0,1)", args.qubits)
    print(f"State: {sv}")

    exp_val = tensor_product_expectation(sv.amplitudes, args.observable)
    print(f"\n⟨{args.observable}⟩ = {exp_val:.4f}")

    for i in range(args.qubits):
        for p in ["X", "Y", "Z"]:
            val = pauli_expectation(sv.amplitudes, p, i, args.qubits)
            print(f"⟨σ_{p}(qubit {i})⟩ = {val:.4f}")
