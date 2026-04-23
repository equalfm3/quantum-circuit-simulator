# Quantum Circuit Simulator

A from-scratch quantum circuit simulator that represents qubit states as complex state vectors and applies quantum gates as unitary matrix operations. Implements standard gates (Hadamard, CNOT, T, Rz), measurement via the Born rule, and complete quantum algorithms including Grover's search and Deutsch-Jozsa. Simulates quantum computation on a classical machine to build intuition for quantum algorithms.

## Theory & Background

### What Makes Quantum Computing Different

A classical bit is either 0 or 1. A quantum bit (qubit) can be in a **superposition** of both states simultaneously. This isn't just uncertainty about which state it's in — the qubit genuinely exists in a combination of $|0\rangle$ and $|1\rangle$ until measured. The state of a single qubit is:

```math
|\psi\rangle = \alpha|0\rangle + \beta|1\rangle
```

where $\alpha, \beta \in \mathbb{C}$ are complex amplitudes satisfying $|\alpha|^2 + |\beta|^2 = 1$. When measured, the qubit collapses to $|0\rangle$ with probability $|\alpha|^2$ or $|1\rangle$ with probability $|\beta|^2$. The measurement is irreversible — the superposition is destroyed.

The power of quantum computing comes from **entanglement** and **interference**. With $n$ qubits, the state vector has $2^n$ amplitudes — an exponential space that a classical computer must track explicitly. Quantum algorithms manipulate these amplitudes so that correct answers interfere constructively (amplitudes add up) and wrong answers interfere destructively (amplitudes cancel out).

This simulator represents the full $2^n$-dimensional state vector and applies gates as matrix operations. For $n$ qubits, the state is:

```math
|\Psi\rangle = \sum_{i=0}^{2^n - 1} \alpha_i |i\rangle \in \mathbb{C}^{2^n}
```

where $|i\rangle$ is the computational basis state corresponding to the binary representation of $i$. The normalization constraint is $\sum_i |\alpha_i|^2 = 1$.

### Quantum Gates

Quantum gates are unitary matrices — they preserve the norm of the state vector (and thus the total probability). A gate $U$ transforms the state as $|\Psi'\rangle = U|\Psi\rangle$.

**Single-qubit gates** are $2 \times 2$ unitary matrices:

The **Hadamard gate** $H$ creates equal superposition from a basis state:

```math
H = \frac{1}{\sqrt{2}} \begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix}, \quad H|0\rangle = \frac{|0\rangle + |1\rangle}{\sqrt{2}}, \quad H|1\rangle = \frac{|0\rangle - |1\rangle}{\sqrt{2}}
```

The **T gate** adds a phase of $\pi/4$ to the $|1\rangle$ component:

```math
T = \begin{pmatrix} 1 & 0 \\ 0 & e^{i\pi/4} \end{pmatrix}
```

The **Rz gate** rotates around the Z-axis by angle $\theta$:

```math
R_z(\theta) = \begin{pmatrix} e^{-i\theta/2} & 0 \\ 0 & e^{i\theta/2} \end{pmatrix}
```

**Multi-qubit gates** operate on two or more qubits. The **CNOT** (controlled-NOT) gate flips the target qubit if and only if the control qubit is $|1\rangle$:

```math
\text{CNOT} = \begin{pmatrix} 1 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 \\ 0 & 0 & 0 & 1 \\ 0 & 0 & 1 & 0 \end{pmatrix}
```

CNOT is the fundamental entangling gate. Applying $H$ to the first qubit followed by CNOT creates a Bell state — the maximally entangled two-qubit state:

```math
\text{CNOT}(H \otimes I)|00\rangle = \frac{|00\rangle + |11\rangle}{\sqrt{2}}
```

To apply a single-qubit gate $U$ to qubit $j$ in an $n$-qubit system, we construct the full $2^n \times 2^n$ operator using the tensor (Kronecker) product:

```math
U_j = I^{\otimes j} \otimes U \otimes I^{\otimes (n-j-1)}
```

### Quantum Circuit Architecture

```mermaid
flowchart TD
    subgraph "State Representation"
        SV["State Vector |Ψ⟩ ∈ ℂ^(2^n)"]
        Init["Initialize to |00...0⟩"]
    end

    subgraph "Gate Layer"
        H["Hadamard (H)"]
        CNOT["CNOT"]
        T["T Gate"]
        Rz["Rz(θ)"]
        Custom["Custom Unitary"]
    end

    subgraph "Circuit Execution"
        Build["Build Gate Sequence"]
        Kron["Tensor Product Expansion"]
        Apply["Matrix-Vector Multiply"]
    end

    subgraph "Measurement"
        Born["Born Rule Sampling"]
        Expect["Expectation Values"]
        Tomo["State Tomography"]
    end

    Init --> SV
    SV --> Build
    H --> Build
    CNOT --> Build
    T --> Build
    Rz --> Build
    Custom --> Build
    Build --> Kron --> Apply --> SV
    SV --> Born
    SV --> Expect
    SV --> Tomo

    style SV fill:#e74c3c,color:#fff
    style Apply fill:#3498db,color:#fff
    style Born fill:#2ecc71,color:#fff
```

### Grover's Algorithm

Grover's algorithm searches an unstructured database of $N = 2^n$ items for a marked item in $O(\sqrt{N})$ queries — a quadratic speedup over classical linear search. It works by repeatedly amplifying the amplitude of the marked state.

The algorithm starts with uniform superposition over all $N$ states:

```math
|\psi_0\rangle = H^{\otimes n}|0\rangle^{\otimes n} = \frac{1}{\sqrt{N}} \sum_{x=0}^{N-1} |x\rangle
```

Each **Grover iteration** applies two operations:

1. **Oracle** $O_f$: Flips the sign of the marked state $|w\rangle$:

```math
O_f|x\rangle = (-1)^{f(x)}|x\rangle, \quad f(x) = \begin{cases} 1 & \text{if } x = w \\ 0 & \text{otherwise} \end{cases}
```

2. **Diffusion operator** $D$: Reflects about the mean amplitude (amplification):

```math
D = 2|\psi_0\rangle\langle\psi_0| - I
```

After $k$ iterations, the amplitude of the marked state is:

```math
\alpha_w^{(k)} = \sin\left((2k + 1)\theta\right), \quad \text{where } \sin\theta = \frac{1}{\sqrt{N}}
```

The optimal number of iterations is $k^* = \lfloor \frac{\pi}{4}\sqrt{N} \rfloor$, at which point $|\alpha_w|^2 \approx 1$ and measurement yields the marked item with high probability.

### Grover's Algorithm Execution

```mermaid
sequenceDiagram
    participant Q as Qubit Register (n qubits)
    participant O as Oracle O_f
    participant D as Diffusion Operator
    participant M as Measurement

    Q->>Q: Initialize |0⟩^⊗n
    Q->>Q: Apply H^⊗n (uniform superposition)

    loop √N iterations
        Q->>O: Apply oracle (flip marked state)
        O->>Q: Phase kickback on |w⟩
        Q->>D: Apply diffusion (reflect about mean)
        D->>Q: Amplitude of |w⟩ increases
    end

    Q->>M: Measure all qubits
    M->>M: Collapse to |w⟩ with probability ≈ 1
    M-->>Q: Classical result: w
```

### Deutsch-Jozsa Algorithm

The Deutsch-Jozsa algorithm determines whether a Boolean function $f: \{0,1\}^n \to \{0,1\}$ is **constant** (same output for all inputs) or **balanced** (outputs 0 for exactly half the inputs and 1 for the other half) — using only a single query to $f$. Classically, this requires up to $2^{n-1} + 1$ queries in the worst case.

The circuit prepares the input register in superposition and the output qubit in the $|-\rangle$ state, applies the oracle, and measures:

```math
|0\rangle^{\otimes n}|1\rangle \xrightarrow{H^{\otimes(n+1)}} \frac{1}{\sqrt{2^n}} \sum_{x} |x\rangle \cdot \frac{|0\rangle - |1\rangle}{\sqrt{2}} \xrightarrow{U_f} \frac{1}{\sqrt{2^n}} \sum_{x} (-1)^{f(x)} |x\rangle \cdot |-\rangle
```

After applying $H^{\otimes n}$ to the input register and measuring, the result is $|0\rangle^{\otimes n}$ if and only if $f$ is constant. The probability of measuring all zeros is:

```math
p(0^n) = \left|\frac{1}{2^n} \sum_{x=0}^{2^n-1} (-1)^{f(x)}\right|^2 = \begin{cases} 1 & \text{if } f \text{ is constant} \\ 0 & \text{if } f \text{ is balanced} \end{cases}
```

### Qubit Lifecycle

```mermaid
stateDiagram-v2
    [*] --> Ground: Initialize |0⟩
    Ground --> Superposition: Apply Hadamard
    Superposition --> Entangled: Apply CNOT with another qubit
    Superposition --> Rotated: Apply Rz(θ) or T gate
    Rotated --> Superposition: Apply inverse rotation
    Rotated --> Entangled: Apply CNOT

    Entangled --> Measured: Measure qubit
    Superposition --> Measured: Measure qubit
    Rotated --> Measured: Measure qubit
    Ground --> Measured: Measure qubit

    Measured --> Classical0: Outcome |0⟩
    Measured --> Classical1: Outcome |1⟩
    Classical0 --> [*]
    Classical1 --> [*]

    note right of Entangled: Cannot describe qubit independently
    note right of Measured: Wavefunction collapse (irreversible)
```

### Simulation Complexity

```mermaid
gantt
    title Quantum Simulation Cost vs Qubit Count
    dateFormat X
    axisFormat %s

    section 4 Qubits (16 amplitudes)
        State vector: 16 complex numbers    :0, 1
        Gate apply: 16×16 matrix multiply   :1, 2
        Measurement: sample from 16 probs   :2, 3

    section 8 Qubits (256 amplitudes)
        State vector: 256 complex numbers   :3, 5
        Gate apply: 256×256 multiply        :5, 8
        Measurement: sample from 256 probs  :8, 9

    section 16 Qubits (65,536 amplitudes)
        State vector: 65K complex numbers   :9, 13
        Gate apply: 65K×65K multiply        :13, 19
        Measurement: sample from 65K probs  :19, 20

    section 20+ Qubits
        Memory: 2^20 = 1M+ amplitudes      :20, 25
        Practical limit of simulation       :25, 30
```

### Tradeoffs and Alternatives

| Aspect | This Implementation | Alternative | Tradeoff |
|--------|-------------------|-------------|----------|
| **State representation** | Full state vector ($2^n$ amplitudes) | Density matrix ($2^n \times 2^n$) | State vector is memory-efficient for pure states; density matrices handle mixed states and decoherence but use $O(4^n)$ memory |
| **Gate application** | Kronecker product + matrix-vector multiply | Direct index manipulation | Kronecker product is conceptually clear; direct index manipulation avoids constructing the full $2^n \times 2^n$ matrix and is $O(2^n)$ per gate instead of $O(4^n)$ |
| **Simulation method** | Schrödinger (state vector) | Feynman (path integral), tensor network | Schrödinger is exact and straightforward; Feynman trades memory for time; tensor networks can simulate certain circuits with polynomial resources |
| **Measurement** | Born rule sampling (probabilistic) | Exact amplitude extraction | Sampling mimics real quantum hardware; exact extraction is useful for debugging but doesn't exist on real devices |
| **Scalability** | Up to ~25 qubits on a laptop | GPU-accelerated (cuQuantum), distributed | CPU simulation is limited by $2^n$ memory; GPU acceleration extends to ~30-35 qubits; distributed simulation can reach 40+ but communication overhead is significant |

### Key References

- Nielsen & Chuang, "Quantum Computation and Quantum Information" (2000) — [Cambridge](https://doi.org/10.1017/CBO9780511976667)
- Grover, "A Fast Quantum Mechanical Algorithm for Database Search" (1996) — [arXiv](https://arxiv.org/abs/quant-ph/9605043)
- Deutsch & Jozsa, "Rapid Solution of Problems by Quantum Computation" (1992) — [Proc. Royal Society](https://doi.org/10.1098/rspa.1992.0167)
- Shor, "Polynomial-Time Algorithms for Prime Factorization and Discrete Logarithms on a Quantum Computer" (1997) — [arXiv](https://arxiv.org/abs/quant-ph/9508027)
- Aaronson & Gottesman, "Improved Simulation of Stabilizer Circuits" (2004) — [arXiv](https://arxiv.org/abs/quant-ph/0406196)

## Real-World Applications

Quantum circuit simulation is the bridge between quantum theory and practical quantum computing. By simulating quantum circuits on classical hardware, researchers and engineers can design, test, and debug quantum algorithms before running them on expensive and error-prone quantum hardware — accelerating the path to quantum advantage.

| Industry | Use Case | Impact |
|----------|----------|--------|
| **Quantum computing education** | Interactive simulation of quantum circuits for university courses and online learning platforms, visualizing superposition, entanglement, and measurement | Makes quantum computing accessible to thousands of students who don't have access to real quantum hardware |
| **Algorithm prototyping** | Testing and debugging quantum algorithms (variational circuits, error correction codes) before deploying to cloud quantum processors | Reduces expensive quantum hardware time by 90%, catching bugs in circuit design before they consume real QPU minutes |
| **Cryptography research** | Simulating Shor's algorithm on small instances to study quantum threats to RSA and ECC, and testing post-quantum cryptographic schemes | Helps security teams assess quantum risk timelines and validate that post-quantum algorithms resist known quantum attacks |
| **Chemistry simulation** | Simulating molecular Hamiltonians using variational quantum eigensolver (VQE) circuits to predict molecular properties | Enables pharmaceutical and materials science teams to prototype quantum chemistry workflows that could eventually outperform classical methods |
| **Optimization** | Testing quantum approximate optimization algorithm (QAOA) circuits for combinatorial problems before running on quantum hardware | Allows operations research teams to evaluate whether quantum approaches offer advantages for their specific problem instances |

## Project Structure

```
quantum-circuit-simulator/
├── src/
│   ├── __init__.py
│   ├── state/
│   │   ├── __init__.py
│   │   ├── statevector.py         # State vector representation and initialization
│   │   ├── density_matrix.py      # Density matrix for mixed states
│   │   └── bloch.py               # Bloch sphere visualization for single qubits
│   ├── gates/
│   │   ├── __init__.py
│   │   ├── single_qubit.py        # H, X, Y, Z, S, T, Rx, Ry, Rz gates
│   │   ├── multi_qubit.py         # CNOT, CZ, SWAP, Toffoli, Fredkin gates
│   │   └── gate_utils.py          # Tensor product expansion and gate composition
│   ├── measurement/
│   │   ├── __init__.py
│   │   ├── born_rule.py           # Probabilistic measurement via Born rule
│   │   ├── expectation.py         # Expectation values of observables
│   │   └── tomography.py          # State tomography from measurement statistics
│   └── algorithms/
│       ├── __init__.py
│       ├── grover.py              # Grover's search algorithm
│       ├── deutsch_jozsa.py       # Deutsch-Jozsa algorithm
│       └── qft.py                 # Quantum Fourier Transform
├── requirements.txt
├── .gitignore
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt

# Create a Bell state and measure it
python -m src.state.statevector --qubits 2 --circuit "H(0), CNOT(0,1)" --shots 1000

# Run Grover's search for a marked item
python -m src.algorithms.grover --qubits 4 --marked 7 --shots 1000

# Run Deutsch-Jozsa on a balanced oracle
python -m src.algorithms.deutsch_jozsa --qubits 3 --oracle balanced

# Visualize a qubit on the Bloch sphere
python -m src.state.bloch --state "H(0), T(0)" --output bloch.png
```

## Implementation Details

### What makes this non-trivial

- **Efficient gate application without full Kronecker products**: Naively constructing the $2^n \times 2^n$ gate matrix via Kronecker products is $O(4^n)$ in memory. The implementation applies single-qubit gates by reshaping the state vector into a tensor and contracting along the target qubit axis, reducing the cost to $O(2^n)$ — the same as a single matrix-vector multiply but without materializing the full operator.
- **Controlled gate generalization**: Any single-qubit gate $U$ can be made into a controlled gate $C\text{-}U$ with arbitrary control and target qubits. The implementation uses bitmask indexing to identify the state vector entries where the control qubit is $|1\rangle$ and applies $U$ only to those entries, handling multi-controlled gates (Toffoli, etc.) by AND-ing multiple control masks.
- **Measurement with partial collapse**: Measuring a subset of qubits collapses only those qubits while preserving the superposition of the remaining qubits. The implementation correctly renormalizes the post-measurement state by computing the marginal probability of the measured outcome and dividing the relevant amplitudes by its square root.
- **Grover's optimal iteration count**: The number of Grover iterations must be tuned to the number of marked items $M$ and the total search space $N$. Too many iterations *decrease* the success probability (the amplitude oscillates past the maximum). The implementation computes the optimal count $k^* = \lfloor \frac{\pi}{4}\sqrt{N/M} \rfloor$ and warns when the user requests a different number.
