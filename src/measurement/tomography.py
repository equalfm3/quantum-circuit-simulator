"""Quantum state tomography.

Reconstructs a single-qubit density matrix from measurement statistics
in the X, Y, and Z bases. Uses the Bloch vector representation
ρ = (I + r·σ)/2 where r is estimated from Pauli expectation values.
"""

import argparse
import numpy as np
from numpy.typing import NDArray

from ..gates import single_qubit as sq


def estimate_pauli_expectation(
    amplitudes: NDArray[np.complex128], basis: str, shots: int = 10000
) -> float:
    """Estimate a Pauli expectation value by simulated measurement.

    Rotates the state into the measurement basis, then samples outcomes
    and computes the expectation from the statistics.

    Args:
        amplitudes: Single-qubit state vector (length 2).
        basis: Measurement basis ("X", "Y", or "Z").
        shots: Number of measurement samples.

    Returns:
        Estimated expectation value in [-1, 1].
    """
    rotated = amplitudes.copy()
    if basis == "X":
        rotated = sq.hadamard() @ rotated
    elif basis == "Y":
        s_dag = sq.s_gate().conj().T
        rotated = sq.hadamard() @ s_dag @ rotated

    probs = np.abs(rotated) ** 2
    probs = probs / probs.sum()
    outcomes = np.random.choice([0, 1], size=shots, p=probs)
    return float(1.0 - 2.0 * np.mean(outcomes))


def tomography_single_qubit(
    amplitudes: NDArray[np.complex128], shots: int = 10000
) -> NDArray[np.complex128]:
    """Reconstruct a single-qubit density matrix from measurement statistics.

    Measures in X, Y, Z bases to estimate the Bloch vector, then
    constructs ρ = (I + r_x σ_x + r_y σ_y + r_z σ_z) / 2.

    Args:
        amplitudes: Single-qubit state vector (length 2).
        shots: Number of measurement shots per basis.

    Returns:
        Reconstructed 2x2 density matrix.
    """
    rx = estimate_pauli_expectation(amplitudes, "X", shots)
    ry = estimate_pauli_expectation(amplitudes, "Y", shots)
    rz = estimate_pauli_expectation(amplitudes, "Z", shots)

    sigma_x = sq.pauli_x()
    sigma_y = sq.pauli_y()
    sigma_z = sq.pauli_z()
    identity = np.eye(2, dtype=np.complex128)

    rho = (identity + rx * sigma_x + ry * sigma_y + rz * sigma_z) / 2.0
    return rho


def fidelity(rho: NDArray[np.complex128], sigma: NDArray[np.complex128]) -> float:
    """Compute the fidelity between two density matrices.

    For a pure state σ = |ψ⟩⟨ψ|, F(ρ, σ) = ⟨ψ|ρ|ψ⟩.

    Args:
        rho: First density matrix.
        sigma: Second density matrix.

    Returns:
        Fidelity value in [0, 1].
    """
    from scipy import linalg

    sqrt_rho = linalg.sqrtm(rho)
    product = sqrt_rho @ sigma @ sqrt_rho
    eigenvalues = np.real(linalg.eigvalsh(product))
    eigenvalues = np.maximum(eigenvalues, 0)
    return float(np.sum(np.sqrt(eigenvalues)) ** 2)


def tomography_multi_qubit(
    amplitudes: NDArray[np.complex128], num_qubits: int, shots: int = 10000
) -> NDArray[np.complex128]:
    """Reconstruct a multi-qubit density matrix from Pauli measurements.

    Measures all tensor products of {I, X, Y, Z} and reconstructs
    ρ = (1/2^n) Σ_P ⟨P⟩ P.

    Args:
        amplitudes: State vector amplitudes.
        num_qubits: Number of qubits.
        shots: Measurement shots per Pauli string.

    Returns:
        Reconstructed density matrix.
    """
    from ..measurement.expectation import tensor_product_expectation

    dim = 2 ** num_qubits
    rho = np.zeros((dim, dim), dtype=np.complex128)
    paulis = ["I", "X", "Y", "Z"]
    pauli_mats = {
        "I": np.eye(2, dtype=np.complex128),
        "X": sq.pauli_x(),
        "Y": sq.pauli_y(),
        "Z": sq.pauli_z(),
    }

    def generate_strings(n: int) -> list[str]:
        """Generate all Pauli strings of length n."""
        if n == 0:
            return [""]
        shorter = generate_strings(n - 1)
        return [p + s for p in paulis for s in shorter]

    for pauli_str in generate_strings(num_qubits):
        exp_val = tensor_product_expectation(amplitudes, pauli_str)
        operator = np.array([[1]], dtype=np.complex128)
        for char in pauli_str:
            operator = np.kron(operator, pauli_mats[char])
        rho += exp_val * operator

    rho /= dim
    return rho


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Quantum state tomography")
    parser.add_argument("--shots", type=int, default=50000, help="Shots per basis")
    args = parser.parse_args()

    psi = sq.hadamard() @ np.array([1, 0], dtype=np.complex128)
    print(f"True state: |+⟩ = H|0⟩")
    print(f"Amplitudes: {psi}")

    true_rho = np.outer(psi, psi.conj())
    print(f"\nTrue density matrix:\n{true_rho.round(4)}")

    reconstructed = tomography_single_qubit(psi, args.shots)
    print(f"\nReconstructed density matrix ({args.shots} shots per basis):")
    print(reconstructed.round(4))

    f = fidelity(reconstructed, true_rho)
    print(f"\nFidelity: {f:.4f}")
