"""Bloch sphere visualization for single-qubit states.

Converts a single-qubit state vector to Bloch sphere coordinates (θ, φ)
and renders a 3D visualization using matplotlib.
"""

import argparse
import numpy as np
from numpy.typing import NDArray
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


def state_to_bloch(amplitudes: NDArray[np.complex128]) -> tuple[float, float, float]:
    """Convert a single-qubit state vector to Bloch sphere coordinates.

    For |ψ⟩ = cos(θ/2)|0⟩ + e^(iφ)sin(θ/2)|1⟩, the Bloch vector is
    (sin θ cos φ, sin θ sin φ, cos θ).

    Args:
        amplitudes: 2-element complex state vector [α, β].

    Returns:
        Tuple (x, y, z) on the Bloch sphere.

    Raises:
        ValueError: If amplitudes length is not 2.
    """
    if len(amplitudes) != 2:
        raise ValueError("Bloch sphere requires a single-qubit (2-element) state vector.")

    alpha, beta = amplitudes[0], amplitudes[1]
    r = np.abs(alpha)
    theta = 2 * np.arccos(np.clip(r, 0, 1))

    if np.abs(beta) < 1e-15:
        phi = 0.0
    else:
        global_phase = np.angle(alpha) if np.abs(alpha) > 1e-15 else 0.0
        phi = float(np.angle(beta) - global_phase)

    x = float(np.sin(theta) * np.cos(phi))
    y = float(np.sin(theta) * np.sin(phi))
    z = float(np.cos(theta))
    return x, y, z


def bloch_from_density_matrix(rho: NDArray[np.complex128]) -> tuple[float, float, float]:
    """Extract Bloch vector from a single-qubit density matrix.

    For ρ = (I + r·σ)/2, the Bloch vector is r = (Tr(ρσx), Tr(ρσy), Tr(ρσz)).

    Args:
        rho: 2x2 density matrix.

    Returns:
        Tuple (x, y, z) Bloch vector components.
    """
    sigma_x = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    sigma_y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    sigma_z = np.array([[1, 0], [0, -1]], dtype=np.complex128)

    x = float(np.real(np.trace(rho @ sigma_x)))
    y = float(np.real(np.trace(rho @ sigma_y)))
    z = float(np.real(np.trace(rho @ sigma_z)))
    return x, y, z


def plot_bloch_sphere(
    points: list[tuple[float, float, float]],
    labels: list[str] | None = None,
    output_path: str = "bloch.png",
) -> None:
    """Render one or more states on the Bloch sphere.

    Args:
        points: List of (x, y, z) Bloch coordinates.
        labels: Optional labels for each point.
        output_path: File path to save the figure.
    """
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="3d")

    u = np.linspace(0, 2 * np.pi, 50)
    v = np.linspace(0, np.pi, 50)
    xs = np.outer(np.cos(u), np.sin(v))
    ys = np.outer(np.sin(u), np.sin(v))
    zs = np.outer(np.ones_like(u), np.cos(v))
    ax.plot_surface(xs, ys, zs, alpha=0.08, color="cyan")

    ax.plot([-1.2, 1.2], [0, 0], [0, 0], "k-", alpha=0.3, linewidth=0.5)
    ax.plot([0, 0], [-1.2, 1.2], [0, 0], "k-", alpha=0.3, linewidth=0.5)
    ax.plot([0, 0], [0, 0], [-1.2, 1.2], "k-", alpha=0.3, linewidth=0.5)

    ax.text(1.3, 0, 0, "X", fontsize=12)
    ax.text(0, 1.3, 0, "Y", fontsize=12)
    ax.text(0, 0, 1.3, "|0⟩", fontsize=12)
    ax.text(0, 0, -1.3, "|1⟩", fontsize=12)

    colors = plt.cm.Set1(np.linspace(0, 1, max(len(points), 1)))
    for i, (x, y, z) in enumerate(points):
        color = colors[i % len(colors)]
        ax.quiver(0, 0, 0, x, y, z, arrow_length_ratio=0.1, color=color, linewidth=2)
        ax.scatter([x], [y], [z], color=color, s=60, zorder=5)
        if labels and i < len(labels):
            ax.text(x * 1.15, y * 1.15, z * 1.15, labels[i], fontsize=10)

    ax.set_xlim([-1.3, 1.3])
    ax.set_ylim([-1.3, 1.3])
    ax.set_zlim([-1.3, 1.3])
    ax.set_box_aspect([1, 1, 1])
    ax.set_title("Bloch Sphere", fontsize=14)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Bloch sphere saved to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bloch sphere visualization")
    parser.add_argument("--state", type=str, default="H(0)", help="Gate sequence to apply")
    parser.add_argument("--output", type=str, default="bloch.png", help="Output image path")
    args = parser.parse_args()

    from ..gates import single_qubit as sq

    psi = np.array([1, 0], dtype=np.complex128)
    gates = [g.strip() for g in args.state.split(",")]
    import re
    for g in gates:
        match = re.match(r"(\w+)\((\d+)(?:,\s*([\d.]+))?\)", g)
        if match:
            name = match.group(1)
            param = float(match.group(3)) if match.group(3) else None
            matrix = sq.get_gate(name, param)
            psi = matrix @ psi

    coords = state_to_bloch(psi)
    print(f"Bloch coordinates: x={coords[0]:.4f}, y={coords[1]:.4f}, z={coords[2]:.4f}")
    plot_bloch_sphere([coords], [args.state], args.output)
