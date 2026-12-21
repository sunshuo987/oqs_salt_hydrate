"""Transform the embedded-cluster vibrational force field between isotope masses.

The reference ORCA calculations used 2.00141 u for D. The analysis uses
2.014102 u. Optimized geometries and Cartesian Hessians at the reference
and displaced structures are independent of nuclear mass. We reconstruct
normal modes, frequencies and anharmonic force constants from these Hessians.

ORCA displaced each retained mode k by +/-0.05 dimensionless units along its
own (old-mass) normal mode. The finite differences therefore give the full
Cartesian Hessian derivative along each old displaced direction. Each new
normal mode is expanded in those directions by least squares; the residual
outside their span is recorded. Cubic derivatives are reconstructed within
that span. Semidiagonal quartic constants omit cross terms between different
displaced directions, which can enter at first order in the mode mixing.

Before correcting, every force field is rebuilt with the original mass and
compared with ORCA's own constants and fundamentals.

Run from the repository root:

    .venv/bin/python -m workflow.reproduce
"""

from itertools import permutations

import numpy as np

from ..config import DATA, D_MASS, HAMILTONIANS, MATERIALS, native_cluster_directory
from .orca import read_xyz
from .orca_parser import get_freq_and_cubic
from .levels import fundamental_gaps, read_system_quartic
from .force_field import force_matrix, hessian, mode_indices, read_field, reweight_oh
from .expanded_modes import diagonalize
from .geometry import tagged_water_indices, unit

ORCA_D_MASS = 2.00141
STEP = 0.05  # ORCA displacement in dimensionless normal coordinates
HARTREE_CM = 219474.6313705
AMU_ME = 1822.888486209
AU_TO_CM = 5140.48714  # sqrt(Hartree / (bohr^2 amu)) in cm^-1
RETAINED = 5  # highest-frequency modes kept in the rebuilt force field


def displaced_modes(folder):
    """Full-mode indices that ORCA displaced, inferred from the file numbers."""
    numbers = sorted(int(path.stem.split("_D")[1]) for path in folder.glob("vpt2_D*.hess"))
    modes = sorted({(number - 1) // 2 + 6 for number in numbers})
    expected = [2 * (mode - 6) + offset for mode in modes for offset in (1, 2)]
    if numbers != expected:
        raise ValueError(f"Incomplete displaced Hessian pairs in {folder}")
    return modes


def dimensionless_displacements(mass_weighted, masses, frequencies):
    """Cartesian displacement (bohr) per unit dimensionless coordinate."""
    scale = np.repeat(np.sqrt(masses), 3)
    length = np.sqrt(HARTREE_CM / (AMU_ME * frequencies))
    return mass_weighted / scale[:, None] * length[None, :]


def internal_characters(mass_weighted, xyz, masses, oxygen, deuterium):
    """Squared overlap of each mode with the tagged bend, O-D and O-H coordinates."""
    scale = np.repeat(np.sqrt(masses), 3)
    a, b = xyz[0] - xyz[oxygen], xyz[deuterium] - xyz[oxygen]
    ua, ub = unit(a), unit(b)
    bend = np.zeros_like(xyz)
    bend[0] = (ub - (ua @ ub) * ua) / np.linalg.norm(a)
    bend[deuterium] = (ua - (ua @ ub) * ub) / np.linalg.norm(b)
    bend[oxygen] = -bend[0] - bend[deuterium]
    od = np.zeros_like(xyz)
    od[deuterium], od[oxygen] = ub, -ub
    oh = np.zeros_like(xyz)
    oh[0], oh[oxygen] = ua, -ua
    return np.array([np.abs(unit(g.ravel() / scale) @ mass_weighted) ** 2
                     for g in (bend, od, oh)])


def orient_derivatives(old, first):
    """Make each displaced-mode derivative consistent with a symmetric third derivative.

    In some runs (the vacuum HDO bend) the stored +/- Hessian pair is ordered
    opposite to the mode vector in vpt2.hess. The third derivative must be
    symmetric, so the sign of each derivative relative to the highest mode
    follows from comparing T(u_i, u_m, d_l) with T(u_i, u_l, d_m).
    """
    raw = np.einsum("ai,kab,bj->ijk", old, first, old) * HARTREE_CM
    signs = np.ones(raw.shape[0])
    oriented_modes = [raw.shape[0] - 1]
    for mode in range(raw.shape[0] - 2, -1, -1):
        # Compare with the already oriented mode it couples to most strongly.
        overlaps = [signs[partner] * (raw[:, partner, mode] @ raw[:, mode, partner])
                    for partner in oriented_modes]
        strongest = int(np.argmax(np.abs(overlaps)))
        signs[mode] = -1.0 if overlaps[strongest] < 0 else 1.0
        oriented_modes.append(mode)
    oriented = first * signs[:, None, None]
    raw = raw * signs[None, None, :]
    asymmetry = float(np.max(np.abs(raw - raw.transpose(0, 2, 1))) / np.max(np.abs(raw)))
    return oriented, [int(index) for index in np.flatnonzero(signs < 0)], asymmetry


def rebuild_force_field(folder, d_mass, geometry=None):
    """Rebuild the high-frequency force field of one ORCA VPT2 run at a given D mass."""
    frequencies, vectors, xyz, masses = hessian(folder / "vpt2.hess")
    reference = force_matrix(folder / "vpt2.hess")
    displaced = displaced_modes(folder)

    # Directions ORCA actually displaced along (old masses, ORCA's own modes).
    weighted = vectors[:, displaced] * np.repeat(np.sqrt(masses), 3)[:, None]
    weighted /= np.linalg.norm(weighted, axis=0)
    old = dimensionless_displacements(weighted, masses, frequencies[displaced])

    first, second = [], []
    for mode in displaced:
        number = 2 * (mode - 6) + 1
        plus = force_matrix(folder / f"vpt2_D{number:03d}.hess")
        minus = force_matrix(folder / f"vpt2_D{number + 1:03d}.hess")
        first.append((plus - minus) / (2 * STEP))
        second.append((plus + minus - 2 * reference) / STEP**2)
    first, second = np.array(first), np.array(second)
    first, signs_fixed, asymmetry = orient_derivatives(old, first)

    new_masses = np.where(np.isclose(masses, ORCA_D_MASS, atol=1e-5), d_mass, masses)
    inverse = 1 / np.repeat(np.sqrt(new_masses), 3)
    eigenvalues, modes = np.linalg.eigh(reference * inverse[:, None] * inverse[None, :])
    all_frequencies = np.sign(eigenvalues) * np.sqrt(np.abs(eigenvalues)) * AU_TO_CM
    count = min(RETAINED, len(displaced))
    top = np.arange(len(all_frequencies) - count, len(all_frequencies))
    harmonic = all_frequencies[top]
    new = dimensionless_displacements(modes[:, top], new_masses, harmonic)

    expansion, *_ = np.linalg.lstsq(old, new, rcond=None)
    signs = np.sign(expansion[np.abs(expansion).argmax(axis=0), np.arange(count)])
    new, expansion, modes[:, top] = new * signs, expansion * signs, modes[:, top] * signs
    sqrt_mass = np.repeat(np.sqrt(new_masses), 3)
    residual = np.linalg.norm(sqrt_mass[:, None] * (new - old @ expansion), axis=0)
    residual /= np.linalg.norm(sqrt_mass[:, None] * new, axis=0)
    normalized = np.abs(expansion) / np.abs(expansion).max(axis=0)
    mixing = float(np.max(np.sort(normalized, axis=0)[-2])) if len(displaced) > 1 else 0.0

    derivative = np.einsum("kl,kab->lab", expansion, first)
    curvature = np.einsum("kl,kab->lab", expansion**2, second)
    raw = np.einsum("ai,lab,bj->ijl", new, derivative, new) * HARTREE_CM
    cubic = sum(raw.transpose(order) for order in permutations(range(3))) / 6
    semi = np.einsum("ai,lab,bj->ijl", new, curvature, new) * HARTREE_CM
    collected = {}
    for i, j, l in np.ndindex(semi.shape):
        collected.setdefault(tuple(sorted((i, j, l, l))), []).append(semi[i, j, l])
    quartic = {key: float(np.mean(values)) for key, values in collected.items()}

    selected = None
    characters = None
    if geometry is not None:
        oxygen, deuterium = tagged_water_indices(read_xyz(geometry))
        characters = internal_characters(modes, xyz, new_masses, oxygen, deuterium)
        best = characters.argmax(axis=1)
        if not set(best) <= set(top):
            raise ValueError(f"A tagged HDO mode lies outside the retained modes in {folder}")
        selected = [int(np.flatnonzero(top == index)[0]) for index in best]
    return dict(harmonic=harmonic, cubic=cubic, quartic=quartic, masses=new_masses,
                selected=selected, characters=characters,
                out_of_span=float(residual.max()), mixing=mixing,
                displaced_modes=len(displaced),
                reoriented_displacements=[displaced[i] for i in signs_fixed],
                relative_derivative_asymmetry=asymmetry)


def subfield(rebuilt, positions):
    """Three- (or n-) mode force field in the order of the given positions."""
    lookup = {old: new for new, old in enumerate(positions)}
    quartic = {
        tuple(sorted(lookup[index] for index in key)): value
        for key, value in rebuilt["quartic"].items() if set(key) <= set(positions)
    }
    return (rebuilt["harmonic"][positions],
            rebuilt["cubic"][np.ix_(positions, positions, positions)], quartic)


def compare_fields(rebuilt, native):
    """Largest differences between a rebuilt and an ORCA field (cm^-1)."""
    harmonic, cubic, quartic = rebuilt
    return dict(
        harmonic_cm=float(np.max(np.abs(harmonic - native[0]))),
        cubic_cm=float(np.max(np.abs(cubic - native[1]))),
        quartic_cm=float(max(abs(quartic[key] - value) for key, value in native[2].items())),
        fundamentals_cm=float(np.max(np.abs(
            fundamental_gaps(*rebuilt[:2], 8, rebuilt[2])[0]
            - fundamental_gaps(*native[:2], 8, native[2])[0]))),
    )


def cluster_spectroscopy(candidate, salt, d_mass=D_MASS):
    """Rebuild and characterize one hydrate Hamiltonian."""
    directory = native_cluster_directory(candidate, salt)
    folder = directory / "vpt2"
    geometry = directory / "opt.xyz"
    _, native = read_field(candidate, salt)

    regression = rebuild_force_field(folder, ORCA_D_MASS, geometry)
    regression_field = subfield(regression, regression["selected"])
    errors = compare_fields(regression_field, native)
    if errors["fundamentals_cm"] > 0.05:
        raise RuntimeError(f"Rebuilt force field does not reproduce ORCA for {candidate} {salt}: {errors}")

    rebuilt = rebuild_force_field(folder, d_mass, geometry)
    field = subfield(rebuilt, rebuilt["selected"])
    gaps, weights = fundamental_gaps(*field[:2], 8, field[2])
    characters = rebuilt["characters"]
    record = dict(
        candidate=candidate, salt=salt, modes=rebuilt["selected"],
        harmonic_cm=float(field[0][-1]), fundamental_cm=float(gaps[-1]),
        anharmonic_shift_cm=float(gaps[-1] - field[0][-1]), oh_weight=float(weights[-1]),
        fundamentals_cm=gaps.tolist(), harmonic_selected_cm=field[0].tolist(),
        primary_mode_character=characters.max(axis=1).tolist(),
        secondary_mode_character=np.sort(characters, axis=1)[:, -2].tolist(),
        original_mass_fundamentals_cm=fundamental_gaps(*native[:2], 8, native[2])[0].tolist(),
        regression_against_orca=errors,
        out_of_span_fraction=rebuilt["out_of_span"],
        largest_mode_mixing_coefficient=rebuilt["mixing"],
        deuterium_mass_u=d_mass,
    )
    if (directory / "freq.hess").exists():
        expected = reweight_oh(directory / "freq.hess", rebuilt["masses"])
        record["frame_error_cm"] = record["harmonic_cm"] - expected
    record["basis_8_to_12_error_cm"] = float(
        fundamental_gaps(*field[:2], 12, field[2])[0][-1] - gaps[-1])
    everything = list(range(len(rebuilt["harmonic"])))
    full = subfield(rebuilt, everything)
    targets = [[int(mode == target) for mode in everything] for target in rebuilt["selected"]]
    five = np.array(diagonalize(*full, 10, targets)["energies_cm"])
    three = np.array(diagonalize(*field, 10, [[1, 0, 0], [0, 1, 0], [0, 0, 1]])["energies_cm"])
    record["three_to_five_mode_shift_cm"] = (five - three).tolist()

    atoms = read_xyz(geometry)
    oxygen, deuterium = tagged_water_indices(atoms)
    oh = atoms[0][1] - atoms[oxygen][1]
    od = atoms[deuterium][1] - atoms[oxygen][1]
    record["oh_bond_angstrom"] = float(np.linalg.norm(oh))
    record["h_halide_distance_angstrom"] = float(min(
        np.linalg.norm(position - atoms[0][1]) for symbol, position in atoms if symbol == salt))
    record["hod_angle_deg"] = float(np.degrees(np.arccos(np.clip(unit(oh) @ unit(od), -1, 1))))
    return record, field


def vacuum_spectroscopy(d_mass=D_MASS):
    """Reconstruct all four Table I levels and the optimized gas geometry."""
    from .hamiltonian import diagonalize_system, match_excited_states
    comparisons, diagnostics = {}, {}
    for method in ("pbe0", "diffuse"):
        folder = DATA / "vacuum/comparisons" / method
        regression = rebuild_force_field(folder, ORCA_D_MASS)
        rebuilt = rebuild_force_field(folder, d_mass)
        base = folder / "vpt2"
        harmonic, cubic = get_freq_and_cubic(base)
        quartic = read_system_quartic(base, len(harmonic), list(range(len(harmonic))))
        original = float(fundamental_gaps(harmonic, cubic, 10, quartic)[0][-1])
        everything = list(range(len(rebuilt["harmonic"])))
        check = float(fundamental_gaps(*subfield(regression, everything)[:2], 10,
                                       subfield(regression, everything)[2])[0][-1])
        if abs(check - original) > 0.05:
            raise RuntimeError(f"Rebuilt vacuum {method} gives {check}, ORCA field {original}")
        field = subfield(rebuilt, everything)
        energies, vectors, retained, _, _ = diagonalize_system(*field[:2], 10, field[2])
        matches, _ = match_excited_states(vectors, retained,
                                          [(1, 0, 0), (0, 1, 0), (2, 0, 0), (0, 0, 1)])
        oxygen, hydrogen, deuterium = [p for _, p in read_xyz(folder / "opt.xyz")]
        oh, od = hydrogen - oxygen, deuterium - oxygen
        comparisons[method] = dict(
            oh_bond_angstrom=float(np.linalg.norm(oh)),
            hod_angle_deg=float(np.degrees(np.arccos(unit(oh) @ unit(od)))),
            levels_cm_1=dict(zip(("bend", "OD", "bend_overtone", "OH"), energies[matches].tolist())),
        )
        diagnostics[method] = dict(
            original_mass_cm=original, regression_cm=check,
            out_of_span_fraction=rebuilt["out_of_span"],
            largest_mode_mixing_coefficient=rebuilt["mixing"])
    return comparisons, diagnostics
