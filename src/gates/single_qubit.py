"""Standard single-qubit quantum gates.

Each gate is a 2x2 unitary matrix acting on a single qubit. Gates include
the Hadamard (H), Pauli gates (X, Y, Z), phase gates (S, T), and
parameterized rotation gates (Rx, Ry, Rz).
"""

import argparse
import numpy as np
from numpy.typing import NDArray


def hadamard() -> NDArray[np.complex128]:
    """Hadamard gate: creates equal superposition from basis states.

    Returns:
        2x2 unitary matrix for H gate.
    """
    return np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2)


def pauli_x() -> NDArray[np.complex128]:
    """Pauli-X (NOT) gate: bit flip.

    Returns:
        2x2 unitary matrix for X gate.
    """
    return np.array([[0, 1], [1, 0]], dtype=np.complex128)


def pauli_y() -> NDArray[np.complex128]:
    """Pauli-Y gate: bit and phase flip.

    Returns:
        2x2 unitary matrix for Y gate.
    """
    return np.array([[0, -1j], [1j, 0]], dtype=np.complex128)


def pauli_z() -> NDArray[np.complex128]:
    """Pauli-Z gate: phase flip.

    Returns:
        2x2 unitary matrix for Z gate.
    """
    return np.array([[1, 0], [0, -1]], dtype=np.complex128)


def s_gate() -> NDArray[np.complex128]:
    """S (phase) gate: quarter-turn around Z axis.

    Returns:
        2x2 unitary matrix for S gate.
    """
    return np.array([[1, 0], [0, 1j]], dtype=np.complex128)


def t_gate() -> NDArray[np.complex128]:
    """T (pi/8) gate: eighth-turn around Z axis.

    Returns:
        2x2 unitary matrix for T gate.
    """
    return np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=np.complex128)


def rx(theta: float) -> NDArray[np.complex128]:
    """Rotation around X axis by angle theta.

    Args:
        theta: Rotation angle in radians.

    Returns:
        2x2 unitary matrix for Rx(theta).
    """
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=np.complex128)


def ry(theta: float) -> NDArray[np.complex128]:
    """Rotation around Y axis by angle theta.

    Args:
        theta: Rotation angle in radians.

    Returns:
        2x2 unitary matrix for Ry(theta).
    """
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=np.complex128)


def rz(theta: float) -> NDArray[np.complex128]:
    """Rotation around Z axis by angle theta.

    Args:
        theta: Rotation angle in radians.

    Returns:
        2x2 unitary matrix for Rz(theta).
    """
    return np.array(
        [[np.exp(-1j * theta / 2), 0], [0, np.exp(1j * theta / 2)]],
        dtype=np.complex128,
    )


GATE_MAP: dict[str, object] = {
    "H": hadamard,
    "X": pauli_x,
    "Y": pauli_y,
    "Z": pauli_z,
    "S": s_gate,
    "T": t_gate,
}


def get_gate(name: str, param: float | None = None) -> NDArray[np.complex128]:
    """Look up a single-qubit gate by name.

    Args:
        name: Gate name (H, X, Y, Z, S, T, Rx, Ry, Rz).
        param: Rotation angle for parameterized gates.

    Returns:
        2x2 unitary matrix for the requested gate.

    Raises:
        ValueError: If gate name is unknown or param missing for rotation gates.
    """
    if name in GATE_MAP:
        return GATE_MAP[name]()
    rotation_map = {"Rx": rx, "Ry": ry, "Rz": rz}
    if name in rotation_map:
        if param is None:
            raise ValueError(f"Gate {name} requires a rotation angle parameter.")
        return rotation_map[name](param)
    raise ValueError(f"Unknown single-qubit gate: {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Display single-qubit gate matrices")
    parser.add_argument("--gate", default="H", help="Gate name (H, X, Y, Z, S, T, Rx, Ry, Rz)")
    parser.add_argument("--theta", type=float, default=None, help="Rotation angle for Rx/Ry/Rz")
    args = parser.parse_args()

    matrix = get_gate(args.gate, args.theta)
    print(f"{args.gate} gate:")
    print(matrix)
    print(f"\nUnitary check (U†U ≈ I): {np.allclose(matrix.conj().T @ matrix, np.eye(2))}")
