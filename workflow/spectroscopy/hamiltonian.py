"""Build and diagonalize the harmonic, cubic, and quartic system Hamiltonian."""

from collections import Counter
from itertools import product
from math import factorial, prod
from typing import Optional

import numpy as np
import qutip as qt


def project_operator(op_full: qt.Qobj, target_indices: list[int]) -> qt.Qobj:
    """Extracts a sub-matrix from a full QuTiP operator based on target indices."""
    dense_mat = op_full.full()
    sub_mat = dense_mat[np.ix_(target_indices, target_indices)]
    return qt.Qobj(sub_mat)


def build_system_fock_projected(omega_sys: np.ndarray, n_basis: int, target_states: list[tuple[int, ...]],
                                cubic_sys: Optional[np.ndarray] = None,
                                zero_tol: float = 0.0, *, quartic_terms=None) -> tuple[qt.Qobj, qt.Qobj, list[qt.Qobj], list[int]]:
    """Builds the Hamiltonian in a truncated Fock space and projects to target states."""
    omega_sys = np.asarray(omega_sys, dtype=np.float64)
    n_modes = omega_sys.size

    # 1. Create full Fock space operators
    a_ops = []
    for i in range(n_modes):
        ops = [qt.qeye(n_basis) for _ in range(n_modes)]
        ops[i] = qt.destroy(n_basis)
        a_ops.append(qt.tensor(*ops))

    # Dimensionless position operators q = (a + a^dag) / sqrt(2)
    q_ops_full = [(a + a.dag()) / np.sqrt(2.0) for a in a_ops]

    # 2. Build full Hamiltonian (Harmonic + Cubic)
    H_full = 0.0 * a_ops[0]
    for i in range(n_modes):
        H_full += omega_sys[i] * (a_ops[i].dag() * a_ops[i] + 0.5)

    if cubic_sys is not None:
        cubic_sys = np.asarray(cubic_sys, dtype=np.float64)
        for idxs in np.ndindex(cubic_sys.shape):
            coeff = float(cubic_sys[idxs])
            if abs(coeff) > zero_tol:
                op = coeff / 6.0
                for mode_idx in idxs:
                    op = op * q_ops_full[mode_idx]
                H_full += op

    if quartic_terms is not None:
        for indices, derivative in quartic_terms.items():
            # 1/4! times the number of permutations of this multiset.
            coefficient = derivative / prod(factorial(n) for n in Counter(indices).values())
            term = coefficient
            for mode in indices:
                term = term * q_ops_full[mode]
            H_full += term

    # 3. Determine QuTiP indices for the target states
    target_indices = [
        int(np.ravel_multi_index(state, (n_basis,) * n_modes)) for state in target_states
    ]
    # 4. Project H_full to the defined subspace
    H_sub = project_operator(H_full, target_indices)
    return H_full, H_sub, q_ops_full, target_indices


def diagonalize_system(harmonic, cubic, basis, quartic=None):
    # Pad coordinate operators before truncating the completed polynomial.
    retained = list(product(range(basis), repeat=len(harmonic)))
    _, h, coords, indices = build_system_fock_projected(
        harmonic, basis + 2, retained, cubic, quartic_terms=quartic,
    )
    energies, vectors = np.linalg.eigh(h.full())
    return energies - energies[0], vectors, retained, coords, indices


def match_excited_states(vectors, retained, states):
    weights = np.abs(vectors[[retained.index(state) for state in states], 1:]) ** 2
    matches = np.argmax(weights, axis=1)
    if len(set(matches)) != len(matches):
        raise ValueError("Ambiguous anharmonic state assignments")
    return matches + 1, weights[np.arange(len(matches)), matches]
