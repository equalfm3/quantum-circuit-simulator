"""Quantum Fourier Transform (QFT).

Builds the QFT circuit using Hadamard and controlled-Rk rotation gates.
Includes the inverse QFT and demonstrates the transform on example states.
"""

import argparse
import numpy as np
from numpy.typing import NDArray

from ..state.statevector import StateVector
from ..gates import single_qubit as sq
from ..gates import gate_utils as gu
from ..measurement.born_rule import measure_counts


def controlled_rk(k: int, control: int, target: int, num_qubits: int) -> NDArray[np.complex128]:
    """Build a controlled-Rk rotation gate.

    Rk applies a phase of e^(2πi/2^k) to |1⟩. The controlled version
    applies this only when the control qubit is |1⟩.

    Args:
        k: Rotation parameter (phase = 2π/2^k).
        control: Control qubit index.
        target: Target qubit index.
        num_qubits: Total number of qubits.

    Returns:
        2^n x 2^n controlled-Rk gate matrix.
    """
    phase = np.exp(2j * np.pi / (2 ** k))
    rk = np.array([[1, 0], [0, phase]], dtype=np.complex128)
    return gu.controlled_gate(rk, control, target, num_qubits)


def build_qft_matrix(num_qubits: int) -> NDArray[np.complex128]:
    """Build the full QFT unitary matrix by composing gates.

    The QFT circuit applies Hadamard and controlled-Rk gates in sequence,
    followed by qubit reversal (SWAP gates).

    Args:
        num_qubits: Number of qubits.

    Returns:
        2^n x 2^n QFT unitary matrix.
    """
    dim = 2 ** num_qubits
    circuit = np.eye(dim, dtype=np.complex128)

    for i in range(num_qubits):
        h = gu.expand_gate(sq.hadamard(), i, num_qubits)
        circuit = h @ circuit
        for j in range(i + 1, num_qubits):
            k = j - i + 1
            crk = controlled_rk(k, j, i, num_qubits)
            circuit = crk @ circuit

    for i in range(num_qubits // 2):
        j = num_qubits - 1 - i
        from ..gates import multi_qubit as mq
        swap_gate = mq.swap(i, j, num_qubits)
        circuit = swap_gate @ circuit

    return circuit


def build_inverse_qft_matrix(num_qubits: int) -> NDArray[np.complex128]:
    """Build the inverse QFT matrix (QFT†).

    The inverse QFT is simply the conjugate transpose of the QFT.

    Args:
        num_qubits: Number of qubits.

    Returns:
        2^n x 2^n inverse QFT unitary matrix.
    """
    return build_qft_matrix(num_qubits).conj().T


def apply_qft(sv: StateVector) -> StateVector:
    """Apply the QFT to a state vector.

    Args:
        sv: Input state vector.

    Returns:
        New state vector after QFT.
    """
    qft = build_qft_matrix(sv.num_qubits)
    result = StateVector(sv.num_qubits)
    result.amplitudes = qft @ sv.amplitudes
    return result


def apply_inverse_qft(sv: StateVector) -> StateVector:
    """Apply the inverse QFT to a state vector.

    Args:
        sv: Input state vector.

    Returns:
        New state vector after inverse QFT.
    """
    iqft = build_inverse_qft_matrix(sv.num_qubits)
    result = StateVector(sv.num_qubits)
    result.amplitudes = iqft @ sv.amplitudes
    return result


def classical_dft(amplitudes: NDArray[np.complex128]) -> NDArray[np.complex128]:
    """Compute the classical DFT for comparison with QFT.

    Args:
        amplitudes: Input vector.

    Returns:
        DFT of the input, normalized to match QFT convention.
    """
    n = len(amplitudes)
    result = np.fft.fft(amplitudes) / np.sqrt(n)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Quantum Fourier Transform")
    parser.add_argument("--qubits", type=int, default=3, help="Number of qubits")
    parser.add_argument("--input-state", type=int, default=None,
                        help="Input basis state index (default: superposition)")
    parser.add_argument("--shots", type=int, default=1000, help="Measurement shots")
    args = parser.parse_args()

    n = args.qubits
    sv = StateVector(n)

    if args.input_state is not None:
        sv.amplitudes = np.zeros(2 ** n, dtype=np.complex128)
        sv.amplitudes[args.input_state] = 1.0
        print(f"Input: |{format(args.input_state, f'0{n}b')}⟩")
    else:
        for i in range(n):
            sv.apply_single_qubit_gate(sq.hadamard(), i)
        print("Input: uniform superposition (H⊗n|0⟩)")

    print(f"Input amplitudes: {sv.amplitudes.round(4)}")

    result = apply_qft(sv)
    print(f"\nAfter QFT:")
    print(f"Amplitudes: {result.amplitudes.round(4)}")

    recovered = apply_inverse_qft(result)
    print(f"\nAfter inverse QFT (should recover input):")
    print(f"Amplitudes: {recovered.amplitudes.round(4)}")

    fidelity = abs(np.dot(sv.amplitudes.conj(), recovered.amplitudes)) ** 2
    print(f"Recovery fidelity: {fidelity:.6f}")

    counts = measure_counts(result.amplitudes, n, args.shots)
    print(f"\nQFT output measurement ({args.shots} shots):")
    for label in sorted(counts, key=counts.get, reverse=True):
        print(f"  |{label}⟩: {counts[label]}")
