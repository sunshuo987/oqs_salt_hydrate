"""Compare three-mode force-field diagonalizations with ORCA VPT2 fundamentals."""

from collections import defaultdict

import numpy as np

from .orca_parser import (
    SEMI_QUARTIC_HEADER, get_freq_and_cubic, read_field, read_vpt2_fundamentals,
)
from .hamiltonian import diagonalize_system, match_excited_states

MODE_NAMES = ("bend", "OD", "OH")
FUNDAMENTALS = ((1, 0, 0), (0, 1, 0), (0, 0, 1))


def unique_quartic_terms(field):
    """Collapse equivalent permutations of ORCA's Phi[i,j,k,k]."""
    terms = defaultdict(list)
    for i, j, k in np.ndindex(field.shape):
        indices = tuple(sorted((i, j, k, k)))
        terms[indices].append(field[i, j, k])
    for indices, values in terms.items():
        if not np.allclose(values, values[0], atol=1e-6, rtol=1e-8):
            raise ValueError(f"Inconsistent quartic derivative permutations for {indices}")
    return {indices: float(np.mean(values)) for indices, values in terms.items()}

def fundamental_gaps(harmonic, cubic, basis, quartic=None):
    energies, vectors, retained, _, _ = diagonalize_system(harmonic, cubic, basis, quartic)
    matches, weights = match_excited_states(vectors, retained, FUNDAMENTALS)
    return energies[matches], weights

def read_system_quartic(base, mode_count, modes):
    field = read_field(base.with_suffix(".vpt2"), mode_count, SEMI_QUARTIC_HEADER)
    return unique_quartic_terms(field[np.ix_(modes, modes, modes)])
