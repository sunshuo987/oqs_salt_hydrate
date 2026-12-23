# Anion-dependent O–H vibrational relaxation in alkali-halide hydrate crystals

This repository calculates O–H vibrational frequencies and relaxation times
for HDO in sodium chloride, bromide and iodide dihydrates. The analysis
combines embedded-cluster vibrational Hamiltonians with crystal phonon spectra
at 200 K. It compares two models that allow processes involving up to three
or four phonons and tests a two-phonon cascade.
For each functional and basis set, the cascade fit uses one multiplier for all
five terms, fitted independently to the NaCl and NaBr lifetimes at 20 cm⁻¹ broadening.

[Input inventory](data/README.md) · [Experimental data](data/experiments/README.md) · [Numerical tables](results/tables/) · [Workflow](workflow/) · [Tests](tests/)

## Reproduce the computational results

Run from the repository root with Python 3.14. The stored Cartesian Hessians,
phonon densities and experimental exports are sufficient. No electronic
structure software, TeX installation or manuscript files are required.

~~~sh
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
export MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m workflow.reproduce
.venv/bin/python -m unittest discover -s tests -v
~~~

The calculation takes several minutes and replaces generated files under
`results/`. It writes numerical records by method, seven CSV tables under
`results/tables/`, and nine figures under `results/figures/`. Dense population
and spectral traces and the rendered figures are generated locally.
The tests check the rate equations, detailed balance, numerical benchmarks,
input paths and agreement of the CSV tables with the numerical records.
The spectral trace test skips when run before the first full calculation.

To keep the reference results unchanged, use a separate output directory
after installing the dependencies and setting the environment variables above.

~~~sh
out="$(mktemp -d)"
.venv/bin/python -m workflow.reproduce --output "$out"
HYDRATE_MANUSCRIPT_RESULTS="$out/results" .venv/bin/python -m unittest discover -s tests -v
echo "$out/results"
~~~

## Rebuild individual outputs

The CSV exporter reads the JSON files included in the repository. Plotting
requires the spectral and cascade traces from a full run. Both commands
accept `--output "$out"` when working with an isolated calculation.

~~~sh
.venv/bin/python -m workflow.tables
.venv/bin/python -m workflow.plotting
~~~

The optional `--pdf` flag on `workflow.reproduce` is for authors with local
`manuscript/main.tex`, `supplement.tex` and `ref.bib` files and a TeX installation
with latexmk, pdfLaTeX, BibTeX, REVTeX 4.2 and orcidlink. It additionally checks
the typeset tables, copies the figures to `manuscript/figs/` and builds both PDFs.

## Project layout

| Directory | Contents |
| --- | --- |
| [data/](data/README.md) | Input geometries, periodic forces, Hessians, artwork and experimental exports |
| [workflow/](workflow/) | Calculation driver, configuration, phonon bath, dynamics, calibration and table export |
| [workflow/spectroscopy/](workflow/spectroscopy/) | ORCA parsing, isotope transformation, anharmonic Hamiltonian and basis checks |
| [workflow/plotting/](workflow/plotting/) | Structure, spectrum and dynamics figures |
| [workflow/upstream/](workflow/upstream/) | Optional preparation of periodic forces, projected densities of states and embedding |
| [results/](results/) | Reference numerical JSON and CSV tables |
| [tests/](tests/) | Numerical and data consistency checks |

## Figure map

Figure names have a two-digit number and a short description. S marks the supplement.

| File in results/figures | Reproduction source |
| --- | --- |
| fig01_water_overview.jpeg | Supplied water schematic copied from data/artwork |
| fig02_oscillator_sites.pdf | oscillator_sites.py matches the tagged O–H and halide sites to the relaxed cell for both methods. The detail uses the PBE0 structure. |
| fig03_embedded_clusters.pdf | clusters.py draws the optimized PBE0 clusters |
| fig04_infrared_absorption.pdf | Supplied FTIR figure copied from data/artwork |
| fig05_excited_state_absorption.pdf | experimental_comparison.py plots the [measurement and fit exports](data/experiments/README.md) |
| fig06_phonon_spectra.pdf | figures.py uses the PBE0 reference spectra and transition gaps in width_20/spectral_gaps |
| figS01_hydrogen_sites.pdf | all_sites.py compares the four inequivalent O–H contacts in each relaxed crystal |
| figS02_cascade_flow.pdf | cascade_flow.py draws the dominant downward transitions from the PBE0 NaCl levels and cascade rates |
| figS03_two_phonon_cascade.pdf | figures.py plots the PBE0 cascade populations at the reference width |

Figures 1 and 4 are preserved as supplied. The workflow does not reconstruct
the schematic or extract experimental spectra from the FTIR artwork.

## Numerical results and tables

For each method, results.json contains spectroscopy, fit parameters, energy
levels, rates, validation diagnostics and the bath band decomposition. Method
directories are pbe0_three_pairs and b3lyp_d3bj_three_pairs. The reference
calculation uses the 24³ D+O bath at 200 K with 20 cm⁻¹ Gaussian broadening.
The calculations also check the 20³ mesh and widths of 10 and 30 cm⁻¹.

Each of the three coordinates couples to phonon orders 2, 3 and 4.
For each electronic-structure method, a single multiplier scales all nine
channels across the three salts. The six-channel model omits order 4 and
refits the multiplier. Both fits minimize the sum of squared deviations from
the measured NaCl and NaBr lifetimes of 5.1 and 5.7 ps. These are independent
calibration inputs obtained from the experimental analysis. See the
[measurement sources and processing notes](data/experiments/README.md).

Earlier exploratory calculations considered an expected NaI lifetime range
during model selection. The reference fits use only the NaCl and NaBr
lifetimes and impose no ordering constraint on NaI. The NaI estimate
assumes that the fitted multiplier transfers across salts.

For NaI we selected H7 after comparing candidate sites with the measured
O–H band. The lifetime prediction is conditional on this site assignment.
The absorption frequency alone does not uniquely identify the oscillator.

The numerical fit uses secular population dynamics. The workflow compares
the populations with the QuTiP Bloch–Redfield solver. Trace files contain
time in ps followed by the ground, bend, O–D, bend overtone and O–H populations.
The analysis fits separate exponentials with free amplitudes and offsets
to O–H decay and ground-state recovery over 0–60 ps.

| CSV in results/tables | Data source |
| --- | --- |
| table01_spectroscopy.csv | results.json, vacuum.json, experimental band positions and the cited approximate gas-phase reference |
| table02_lifetimes.csv | Reference fit and refit_shared_multiplier in four_phonon_ablation/results.json |
| tableS01_populations.csv | Both main models and cascade.json at width 20 |
| tableS02_calibration.csv | Extrema over the nine calibration pairs in sensitivity.json |
| tableS03_couplings.csv | Nine-channel and restricted four-channel fits |
| tableS04_projections.csv | Alternative bath projections and normalization windows from sensitivity.json |
| tableS05_local_bath.csv | local_bath.json from the common-bath, common-Hamiltonian and observed-band controls |

Tabulated energies follow the reported rounding convention. Full-precision
values are available in the JSON files. The [exporter](workflow/tables.py)
documents the intermediate rounding used in Table I.

## Optional upstream calculations

The following steps explain how the inputs were prepared. They can be skipped
when using the stored inputs. Install Phonopy for these
periodic calculations.

~~~sh
.venv/bin/python -m pip install phonopy==4.11.0
~~~

For new Quantum ESPRESSO (QE) jobs, provide the pseudopotentials named in
the input files. Place them in `data/pseudo/` or specify `--pseudo-dir` for
the force driver, including when using `--prepare-only`. For Slurm, activate
the Python and MPI environments, export `QE_BIN` (the directory containing
`pw.x`) and `PSEUDO_DIR`, then submit from the repository root. Supply any
site-specific partition or account options to `sbatch`.

### 1. Relax the periodic cells

The final variable-cell QE input and output for each salt are stored under
`data/<salt>/relaxation/{inputs,outputs}/`.

| Salt | Final relaxation files |
| --- | --- |
| NaCl | `NaH4ClO2_vc_relax_tight.{in,out}` |
| NaBr | `NaH4BrO2_vc_relax_3.{in,out}` |
| NaI | `NaH4IO2_vc_relax_tight.{in,out}` |

To repeat a relaxation, copy its input to a scratch directory, set
`pseudo_dir` and `outdir` for your QE installation, and run
`pw.x -in INPUT.in > OUTPUT.out` with your local MPI launcher. The relaxations
use PBE-D3 and 80/640 Ry wavefunction and density cutoffs. The embedding and site plot read the relaxed coordinates from
`data/<salt>/pdos/inputs/unitcell.in`.

### 2. Compute periodic forces and build the PDOS

Phonopy generates finite displacements in a 2×2×2 supercell. QE computes
the forces using PBE with 50/400 Ry cutoffs. The saved displacement
geometries, QE input/output pairs, and `FORCE_SETS` are under
`data/<salt>/pdos/`.

- **NaCl and NaI.** Use `workflow.upstream.qe.run_forces` with the final
  relaxation log. The example below prepares the NaCl inputs. With a
  configured QE and MPI installation, remove `--prepare-only` to calculate
  the forces, or use the [Slurm launchers](workflow/upstream/qe/).
  For NaI use `--salt I` and its final relaxation log.
- **NaBr.** Rerun the numbered files in
  [`data/Br/pdos/qe/inputs/`](data/Br/pdos/qe/inputs/) in scratch after
  setting their pseudopotential and scratch paths. Pass the resulting logs
  to Phonopy in displacement order. The second example collects the
  forces from the original logs and works without QE.

~~~sh
.venv/bin/python -m workflow.upstream.qe.run_forces \
  --salt Cl --relaxation data/Cl/relaxation/outputs/NaH4ClO2_vc_relax_tight.out \
  --output /tmp/hydrate-qe-cl --prepare-only
~~~

~~~sh
(
  set -eu
  repo="$PWD"
  scratch="$(mktemp -d)"
  cp "$repo/data/Br/pdos/inputs/phonopy_disp.yaml" "$scratch/"
  cd "$scratch" || exit
  "$repo/.venv/bin/phonopy-init" --qe -f "$repo"/data/Br/pdos/qe/outputs/supercell-*.out
  cmp FORCE_SETS "$repo/data/Br/pdos/qe/FORCE_SETS"
)
~~~

To rebuild the reference PDOS for all three salts using the stored
`FORCE_SETS` and `phonopy.yaml`, install Phonopy 4.11.0 and run from the
repository root.

~~~sh
.venv/bin/python -m pip install phonopy==4.11.0
.venv/bin/python -m workflow.upstream.rebuild_pdos --mesh 24 --output /tmp/hydrate-pdos-24
.venv/bin/python -m workflow.upstream.rebuild_pdos --mesh 20 --output /tmp/hydrate-pdos-20
~~~

Phonopy uses deuterium at every host hydrogen site. The script bins the
element-projected mode weights on a 1 cm⁻¹ grid while conserving the
integrated mode counts. The reference calculation uses the 24³ mesh and checks sampling
with the 20³ mesh. Each output table has frequency in THz followed by the
D, O, Na, and halide projections. The reference bath uses D + O. For a fresh
force calculation, the same [PDOS builder](workflow/upstream/rebuild_pdos.py)
exposes `dense_projections(metadata, force_sets, salt, mesh_size, step)` for
a matching Phonopy YAML and force file.

### 3. Select the QM region and build the embedding

1. Read the relaxed cell with periodic images and identify the two water
   molecules. The tagged oxygen is atom 29 for Cl, 31 for Br, and 15 for I
   in the respective `unitcell.in` coordinate blocks (one-based indexing).
   For NaI, use H7 as the proton on O15 and deuterate H9. The neighboring
   water is O16 translated by the lattice vectors **a** + **b**. For NaCl
   and NaBr use the nearest water.
   Unwrap each water across the cell boundaries. Label the tagged water
   HDO and the other D₂O.
2. Select the three halides closest to the tagged H and the three Na ions
   closest to the tagged O. Rank the two ion species independently using
   their periodic images. Together with the waters these six ions form
   the neutral 12-atom QM region.
3. Build the external point charges within 24 Å of the tagged O. Use
   +1 e for Na, −1 e for the halide, and SPC/E charges of −0.8476 e and
   +0.4238 e for water O and H/D. Include each water by its oxygen distance
   and exclude the two QM waters and all six promoted ions. Keep the
   nominal charges through 16 Å. Between 16 and 24 Å multiply them by
   `t²(3 − 2t)` with `t = (24 Å − r) / 8 Å`, applying the oxygen weight
   to the whole water. Remove any remaining net charge by proportionally
   reducing the outer-shell ions of the excess sign.
4. Check that the charge array is neutral and contains no duplicate sites
   or sites occupied by QM atoms. The original boundary check compared the
   O–H projected field with a periodic Ewald calculation. The selected ion coordinates are in `metadata.json` in each three-ion-pair
   calculation directory.

Reconstruct the initial 12-atom clusters and external charges from the
relaxed cells in a scratch directory. The script checks the heavy atoms and
all external charges against both electronic-structure methods. Its cluster.xyz gives
the periodic starting sites. Reference hydrogen geometries were optimized
separately. Use the reference ORCA input files to reproduce the actual job settings.

~~~sh
.venv/bin/python -m workflow.upstream.embedding --output "$(mktemp -d)/embedding"
~~~

The tagged sites in Fig. 2 are O29–H9···Cl21, O31–H6···Br22 and O15–H7···I12.
The numbers are one-based atom indices in the relaxed input files.

### 4. Optimize the cluster and obtain the force field

For the reference calculations, use the method-specific ORCA 6.1.1
inputs under `data/<salt>/three-ion-pair/` as templates. The selector
writes the initial geometry and charge array. The reference directories
also preserve the later starting geometries and method settings. Run each
input with the full path to your ORCA executable in a scratch directory,
for example `/path/to/orca opt.in > opt.out`.

1. Run the constrained optimization (see `opt.in`) with both oxygens and
   all six ions fixed and the four hydrogen nuclei free to move. Run the
   harmonic frequency calculation (see `freq.in`) on the resulting geometry
   with the same external charges. When starting from a fresh optimization,
   use its `opt.xyz` coordinates in the frequency input.
2. For the native VPT2 calculation, apply the same rigid transformation to
   the cluster and point charges when preparing the ORCA principal-axis
   frame. The reference files `vpt2/vpt2.in`, `vpt2/selected_orca.pc`, and
   `vpt2/frame.json` show the frame used by each job.
3. Keep the reference and displaced Cartesian Hessians, native force field
   and ORCA output logs. The [isotope transformation](workflow/spectroscopy/isotopic_transformation.py)
   reconstructs the vibrational force field from these Hessians. It first
   validates the reference calculation at the original ORCA D mass of
   2.00141 u against the native force constants and frequencies. The analysis
   uses 2.014102 u for D. The semidiagonal quartic transformation neglects
   mixed derivatives between different displacement directions. The JSON
   records report mode mixing, projection residuals and validation errors.
4. The resulting three-mode Hamiltonian uses eight basis functions per mode
   for the crystals and ten in vacuum. The solver retains five states for
   population dynamics. Return to the top-level reproduction command to
   regenerate the analysis from a complete set of matching inputs.
