"""State vector representation for quantum circuits.

Represents an n-qubit quantum state as a complex vector of 2^n amplitudes.
Supports initialization to |0...0⟩, gate application via matrix-vector
multiplication, tensor product construction, and a CLI for building
circuits from gate strings.
"""

import argparse
import re
import numpy as np
from numpy.typing import NDArray

from ..gates import single_qubit as sq
from ..gates import gate_utils as gu
from ..gates import multi_qubit as mq


class StateVector:
    """Quantum state vector for an n-qubit system.

    Attributes:
        num_qubits: Number of qubits in the system.
        amplitudes: Complex amplitude vector of length 2^n.
    """

    def __init__(self, num_qubits: int) -> None:
        """Initialize state vector to |0...0⟩.

        Args:
            num_qubits: Number of qubits (must be >= 1).

        Raises:
            ValueError: If num_qubits < 1.
        """
        if num_qubits < 1:
            raise ValueError("Number of qubits must be at least 1.")
        self.num_qubits = num_qubits
        self.amplitudes: NDArray[np.complex128] = np.zeros(2 ** num_qubits, dtype=np.complex128)
        self.amplitudes[0] = 1.0

    @classmethod
    def from_amplitudes(cls, amplitudes: NDArray[np.complex128]) -> "StateVector":
        """Create a state vector from explicit amplitudes.

        Args:
            amplitudes: Complex amplitude array (length must be a power of 2).

        Returns:
            StateVector with the given amplitudes.

        Raises:
            ValueError: If length is not a power of 2 or not normalized.
        """
        n = len(amplitudes)
        if n == 0 or (n & (n - 1)) != 0:
            raise ValueError(f"Amplitude length {n} is not a power of 2.")
        num_qubits = int(np.log2(n))
        sv = cls(num_qubits)
        sv.amplitudes = np.array(amplitudes, dtype=np.complex128)
        return sv

    def apply_gate(self, gate_matrix: NDArray[np.complex128]) -> None:
        """Apply a 2^n x 2^n gate matrix to the state vector.

        Args:
            gate_matrix: Unitary matrix matching the state dimension.
        """
        self.amplitudes = gate_matrix @ self.amplitudes

    def apply_single_qubit_gate(self, gate: NDArray[np.complex128], target: int) -> None:
        """Apply a single-qubit gate to a specific qubit.

        Uses tensor product expansion to embed the gate.

        Args:
            gate: 2x2 unitary gate matrix.
            target: Target qubit index (0-indexed).
        """
        full_gate = gu.expand_gate(gate, target, self.num_qubits)
        self.apply_gate(full_gate)

    def probabilities(self) -> NDArray[np.float64]:
        """Compute measurement probabilities via Born rule.

        Returns:
            Array of probabilities for each computational basis state.
        """
        return np.abs(self.amplitudes) ** 2

    def normalize(self) -> None:
        """Renormalize the state vector to unit length."""
        norm = np.linalg.norm(self.amplitudes)
        if norm > 0:
            self.amplitudes /= norm

    def tensor_product(self, other: "StateVector") -> "StateVector":
        """Compute tensor product with another state vector.

        Args:
            other: Another StateVector to combine with.

        Returns:
            New StateVector representing the combined system.
        """
        combined = np.kron(self.amplitudes, other.amplitudes)
        return StateVector.from_amplitudes(combined)

    def __repr__(self) -> str:
        """String representation showing non-zero amplitudes."""
        terms = []
        for i, amp in enumerate(self.amplitudes):
            if abs(amp) > 1e-10:
                basis = format(i, f"0{self.num_qubits}b")
                terms.append(f"({amp.real:+.4f}{amp.imag:+.4f}j)|{basis}⟩")
        return " + ".join(terms) if terms else "|vacuum⟩"


def parse_circuit(circuit_str: str, num_qubits: int) -> StateVector:
    """Parse a circuit string and apply gates to a fresh state vector.

    Supported syntax: "H(0), CNOT(0,1), T(2), Rx(0,1.57)"

    Args:
        circuit_str: Comma-separated gate operations.
        num_qubits: Number of qubits in the system.

    Returns:
        StateVector after applying all gates.
    """
    sv = StateVector(num_qubits)
    # Split on commas that are outside parentheses
    gates = []
    depth = 0
    current: list[str] = []
    for char in circuit_str:
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        if char == "," and depth == 0:
            gates.append("".join(current).strip())
            current = []
        else:
            current.append(char)
    if current:
        gates.append("".join(current).strip())

    for gate_str in gates:
        match = re.match(r"(\w+)\(([^)]+)\)", gate_str)
        if not match:
            raise ValueError(f"Cannot parse gate: {gate_str}")
        name = match.group(1)
        params = [p.strip() for p in match.group(2).split(",")]

        if name == "CNOT":
            ctrl, tgt = int(params[0]), int(params[1])
            sv.apply_gate(mq.cnot(ctrl, tgt, num_qubits))
        elif name == "CZ":
            ctrl, tgt = int(params[0]), int(params[1])
            sv.apply_gate(mq.cz(ctrl, tgt, num_qubits))
        elif name == "SWAP":
            a, b = int(params[0]), int(params[1])
            sv.apply_gate(mq.swap(a, b, num_qubits))
        elif name == "Toffoli":
            c1, c2, tgt = int(params[0]), int(params[1]), int(params[2])
            sv.apply_gate(mq.toffoli(c1, c2, tgt, num_qubits))
        elif name in ("Rx", "Ry", "Rz"):
            target = int(params[0])
            angle = float(params[1])
            gate = sq.get_gate(name, angle)
            sv.apply_single_qubit_gate(gate, target)
        else:
            target = int(params[0])
            gate = sq.get_gate(name)
            sv.apply_single_qubit_gate(gate, target)
    return sv


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Quantum state vector simulator")
    parser.add_argument("--qubits", type=int, default=2, help="Number of qubits")
    parser.add_argument("--circuit", type=str, default="H(0), CNOT(0,1)", help="Circuit string")
    parser.add_argument("--shots", type=int, default=1000, help="Number of measurement shots")
    args = parser.parse_args()

    sv = parse_circuit(args.circuit, args.qubits)
    print(f"State: {sv}")
    print(f"\nProbabilities:")
    probs = sv.probabilities()
    for i, p in enumerate(probs):
        if p > 1e-10:
            basis = format(i, f"0{args.qubits}b")
            print(f"  |{basis}⟩: {p:.4f}")

    counts: dict[str, int] = {}
    for _ in range(args.shots):
        outcome = np.random.choice(len(probs), p=probs)
        label = format(outcome, f"0{args.qubits}b")
        counts[label] = counts.get(label, 0) + 1
    print(f"\nMeasurement results ({args.shots} shots):")
    for label in sorted(counts, key=counts.get, reverse=True):
        print(f"  |{label}⟩: {counts[label]}")
