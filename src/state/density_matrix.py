"""Density matrix representation for quantum states.

Supports both pure states (ρ = |ψ⟩⟨ψ|) and mixed states. Provides
partial trace, purity calculation, and von Neumann entropy.
"""

import argparse
import numpy as np
from numpy.typing import NDArray
from scipy import linalg


class DensityMatrix:
    """Density matrix representation of a quantum state.

    Attributes:
        num_qubits: Number of qubits in the system.
        matrix: 2^n x 2^n density matrix.
    """

    def __init__(self, num_qubits: int) -> None:
        """Initialize density matrix to |0...0⟩⟨0...0|.

        Args:
            num_qubits: Number of qubits (must be >= 1).
        """
        dim = 2 ** num_qubits
        self.num_qubits = num_qubits
        self.matrix: NDArray[np.complex128] = np.zeros((dim, dim), dtype=np.complex128)
        self.matrix[0, 0] = 1.0

    @classmethod
    def from_statevector(cls, amplitudes: NDArray[np.complex128]) -> "DensityMatrix":
        """Create density matrix from a pure state vector: ρ = |ψ⟩⟨ψ|.

        Args:
            amplitudes: State vector amplitudes.

        Returns:
            DensityMatrix for the pure state.
        """
        n = len(amplitudes)
        num_qubits = int(np.log2(n))
        dm = cls(num_qubits)
        psi = amplitudes.reshape(-1, 1)
        dm.matrix = psi @ psi.conj().T
        return dm

    @classmethod
    def from_matrix(cls, matrix: NDArray[np.complex128]) -> "DensityMatrix":
        """Create density matrix from an explicit matrix.

        Args:
            matrix: Square density matrix (dimension must be power of 2).

        Returns:
            DensityMatrix wrapping the given matrix.
        """
        dim = matrix.shape[0]
        num_qubits = int(np.log2(dim))
        dm = cls(num_qubits)
        dm.matrix = np.array(matrix, dtype=np.complex128)
        return dm

    def apply_gate(self, gate: NDArray[np.complex128]) -> None:
        """Apply a unitary gate: ρ' = U ρ U†.

        Args:
            gate: Unitary gate matrix.
        """
        self.matrix = gate @ self.matrix @ gate.conj().T

    def purity(self) -> float:
        """Compute the purity Tr(ρ²).

        Returns:
            Purity value in [1/d, 1]. Pure states have purity 1.
        """
        return np.real(np.trace(self.matrix @ self.matrix))

    def von_neumann_entropy(self) -> float:
        """Compute the von Neumann entropy S(ρ) = -Tr(ρ log₂ ρ).

        Returns:
            Entropy in bits. Pure states have entropy 0.
        """
        eigenvalues = np.real(linalg.eigvalsh(self.matrix))
        eigenvalues = eigenvalues[eigenvalues > 1e-15]
        return float(-np.sum(eigenvalues * np.log2(eigenvalues)))

    def partial_trace(self, keep_qubits: list[int]) -> "DensityMatrix":
        """Compute the partial trace, tracing out all qubits not in keep_qubits.

        Args:
            keep_qubits: List of qubit indices to keep (0-indexed).

        Returns:
            Reduced density matrix for the kept qubits.
        """
        n = self.num_qubits
        dims = [2] * n
        rho = self.matrix.reshape(dims + dims)

        trace_qubits = sorted(set(range(n)) - set(keep_qubits), reverse=True)
        for q in trace_qubits:
            rho = np.trace(rho, axis1=q, axis2=q + rho.ndim // 2)

        kept_dim = 2 ** len(keep_qubits)
        reduced = rho.reshape(kept_dim, kept_dim)
        return DensityMatrix.from_matrix(reduced)

    def is_valid(self) -> bool:
        """Check if the density matrix is valid (Hermitian, positive, trace 1).

        Returns:
            True if the matrix satisfies all density matrix properties.
        """
        hermitian = np.allclose(self.matrix, self.matrix.conj().T)
        trace_one = np.isclose(np.trace(self.matrix), 1.0)
        eigenvalues = np.real(linalg.eigvalsh(self.matrix))
        positive = np.all(eigenvalues >= -1e-10)
        return bool(hermitian and trace_one and positive)

    def __repr__(self) -> str:
        """String representation of the density matrix."""
        return f"DensityMatrix(qubits={self.num_qubits}, purity={self.purity():.4f})"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Density matrix operations")
    parser.add_argument("--qubits", type=int, default=2, help="Number of qubits")
    args = parser.parse_args()

    from ..gates import single_qubit as sq
    from ..gates import gate_utils as gu
    from ..gates import multi_qubit as mqg

    n = args.qubits
    psi = np.zeros(2 ** n, dtype=np.complex128)
    psi[0] = 1.0

    h_full = gu.expand_gate(sq.hadamard(), 0, n)
    psi = h_full @ psi
    if n >= 2:
        cnot_full = mqg.cnot(0, 1, n)
        psi = cnot_full @ psi

    dm = DensityMatrix.from_statevector(psi)
    print(f"Bell state density matrix: {dm}")
    print(f"Valid: {dm.is_valid()}")
    print(f"Purity: {dm.purity():.4f}")
    print(f"Von Neumann entropy: {dm.von_neumann_entropy():.4f} bits")

    if n >= 2:
        reduced = dm.partial_trace([0])
        print(f"\nReduced state (qubit 0): {reduced}")
        print(f"Reduced purity: {reduced.purity():.4f}")
        print(f"Reduced entropy: {reduced.von_neumann_entropy():.4f} bits")
