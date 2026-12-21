"""Rebuild mode-count-conserving D-mass projected DOS on a fixed frequency grid."""

import argparse
import json
from pathlib import Path

import numpy as np
from phonopy import load
from phonopy.interface.calculator import get_calculator_physical_units

from ..config import DATA, D_MASS, MATERIALS, dense_pdos_path, metadata_path
from ..bath import THZ_TO_CM

STRUCTURES = {
    salt: (DATA / salt / "pdos/outputs/phonopy.yaml", DATA / salt / "pdos/qe/FORCE_SETS")
    for salt in MATERIALS
}


def dense_projections(metadata, force_sets, salt, mesh_size, step):
    phonon = load(metadata, calculator="qe", primitive_matrix="P",
                  force_sets_filename=force_sets, symmetrize_fc=False)
    np.testing.assert_allclose(phonon.unit_conversion_factor,
                               get_calculator_physical_units("qe").factor, rtol=1e-7)
    symbols = np.array(phonon.primitive.symbols)
    masses = phonon.masses.copy()
    masses[symbols == "H"] = D_MASS
    phonon.masses = masses
    phonon.run_mesh((mesh_size,) * 3, with_eigenvectors=True, is_mesh_symmetry=False)
    mesh = phonon.mesh
    frequencies = mesh.frequencies * THZ_TO_CM
    eigenvectors = mesh.eigenvectors
    origin = (np.floor(frequencies.min() / step) - 2) * step
    grid = np.arange(origin, (np.ceil(frequencies.max() / step) + 3) * step, step)
    histogram = np.zeros((len(grid), 4))
    weights = mesh.weights / mesh.weights.sum()
    coordinate_symbols = np.repeat(symbols, 3)
    elements = ("H", "O", "Na", salt)

    # Deposit each mode's weight between the neighboring grid points. This
    # preserves its oscillator count and first frequency moment even for flat
    # optical branches narrower than the sampling grid.
    for start in range(0, len(frequencies), 128):
        batch = slice(start, start + 128)
        coordinate_weights = abs(eigenvectors[batch]) ** 2
        bins = (frequencies[batch] - origin) / step
        lower = np.floor(bins).astype(int)
        fraction = bins - lower
        for column, element in enumerate(elements):
            weight = (coordinate_weights[:, coordinate_symbols == element, :].sum(axis=1)
                      * weights[batch, None])
            histogram[:, column] += np.bincount(
                lower.ravel(), (weight * (1 - fraction)).ravel(), minlength=len(grid))
            histogram[:, column] += np.bincount(
                (lower + 1).ravel(), (weight * fraction).ravel(), minlength=len(grid))

    expected = np.array([np.count_nonzero(symbols == element) * 3 for element in elements])
    np.testing.assert_allclose(histogram.sum(axis=0), expected, rtol=2e-10)
    diagnostics = {
        "phonopy_metadata": metadata_path(metadata),
        "force_sets": metadata_path(force_sets),
        "expected_projection_areas": expected.tolist(),
        "integrated_projection_areas": histogram.sum(axis=0).tolist(),
        "minimum_frequency_cm-1": float(frequencies.min()),
        "maximum_frequency_cm-1": float(frequencies.max()),
        "negative_mode_count_below_minus_1_cm-1": int(np.count_nonzero(frequencies < -1)),
        "mesh_mode_count": int(frequencies.size),
    }
    data = np.column_stack((grid / THZ_TO_CM, histogram * THZ_TO_CM / step))
    return data, diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional separate output directory")
    parser.add_argument("--mesh", type=int, default=20)
    parser.add_argument("--pitch", type=float, default=1.0, help="Frequency grid pitch in cm^-1")
    args = parser.parse_args()
    if args.mesh <= 0 or not np.isfinite(args.pitch) or args.pitch <= 0:
        parser.error("Mesh and grid pitch must be positive")
    destination = args.output.resolve() if args.output else None
    if destination is not None:
        destination.mkdir(parents=True, exist_ok=True)
    elif args.pitch != 1.0:
        parser.error("Nonstandard frequency pitches require --output")
    diagnostics = {}
    for salt, (metadata, forces) in STRUCTURES.items():
        print(f"{salt}: {args.mesh}³ mesh", flush=True)
        data, diagnostic = dense_projections(metadata, forces, salt, args.mesh, args.pitch)
        path = (destination / f"{salt}-projections.dat" if destination is not None
                else dense_pdos_path(salt, args.mesh))
        np.savetxt(path, data,
                   header=f"frequency_THz D O Na {salt} states per THz; "
                          f"{args.mesh}^3 mesh; {args.pitch:g} cm^-1 linear bins")
        diagnostics[salt] = dict(diagnostic, pdos_path=path.name)
        if destination is None:
            path.with_suffix(".json").write_text(json.dumps({
                "mesh": [args.mesh] * 3, "D_mass_u": D_MASS,
                "grid_step_cm-1": args.pitch, **diagnostic,
            }, indent=2) + "\n")
        print(salt, diagnostic["integrated_projection_areas"],
              "minimum frequency", diagnostic["minimum_frequency_cm-1"], flush=True)

    if destination is not None:
        (destination / "mesh-diagnostics.json").write_text(json.dumps({
            "mesh": [args.mesh] * 3,
            "D_mass_u": D_MASS,
            "grid_step_cm-1": args.pitch,
            "structures": diagnostics,
        }, indent=2) + "\n")


if __name__ == "__main__":
    main()
