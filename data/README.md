# Input inventory

This directory contains the reference structures, calculated force data and experimental traces.
Cl, Br and I are sodium halide dihydrates. Each salt has the same layout.

| Path below a salt | Contents and role |
| --- | --- |
| relaxation/ | Final variable-cell input and log, plus the historical SCF coordinate record. Use pdos/inputs/unitcell.in for the consistent relaxed geometry, especially for NaI. |
| pdos/inputs/ | QE cell, supercell and phonon displacements |
| pdos/qe/ | Original QE force inputs, outputs, displacements and FORCE_SETS |
| pdos/outputs/ | Phonopy metadata, 20³ and 24³ projected densities and integration diagnostics |
| three-ion-pair/pbe0_three_pairs/ | PBE0-D3BJ/def2-TZVP QM geometry, charges, optimization, harmonic and displaced Hessian inputs and outputs |
| three-ion-pair/b3lyp_d3bj_three_pairs/ | B3LYP-D3BJ/def2-TZVPPD counterpart |

The reference PDOS columns are frequency in THz, D, O, Na and halide
weights per THz. Use the mesh24 data for the main results. The mesh20 files
test convergence. The geometry file uses the elemental symbol H for both
isotopes. The phonon builder applies D masses to every water hydrogen.

The vacuum/comparisons/pbe0 and diffuse directories contain the two matching
gas-phase HDO calculations. The spectrum and curve inputs for Figures 1, 4
and 5 are in artwork/ and [experiments/](experiments/README.md). Local QE
pseudopotentials in pseudo/ are not required for reproduction from saved forces.

Paths in JSON records are relative to the repository root. The `source`
and `selection_source` fields of cluster metadata identify the original
preparation runs. Those directories are unnecessary for reconstruction.
The embedding script uses the relaxed cells and the supplied ORCA inputs.

See the [workflow instructions](../README.md) for calculation order and commands.
