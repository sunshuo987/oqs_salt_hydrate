"""Compute NaCl or NaI dihydrate phonons from a converged QE relaxation."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
from phonopy import Phonopy
from phonopy.file_IO import write_FORCE_SETS
from phonopy.interface.qe import parse_set_of_forces
from phonopy.physical_units import get_physical_units
from phonopy.structure.atoms import PhonopyAtoms

from ...config import DATA, D_MASS, ROOT, RUNS, metadata_path

RELAXATION = DATA / "I/relaxation/outputs/NaH4IO2_vc_relax_tight.out"
COMMON_PSEUDOS = {
    "Na": "na_pbe_v1.5.uspp.F.UPF",
    "H": "H.pbe-rrkjus_psl.1.0.0.UPF",
    "O": "O.pbe-n-kjpaw_psl.0.1.UPF",
}
HALIDE_PSEUDOS = {"Cl": "cl_pbe_v1.4.uspp.F.UPF", "I": "I.pbe-n-kjpaw_psl.0.2.UPF"}
RANKS = 8
MESH = (20, 20, 20)
DISPLACEMENT_BOHR = 0.02


def relaxed_cell(relaxation=RELAXATION, salt="I"):
    log = relaxation.read_text()
    before, marker, final = log.rpartition("Begin final coordinates")
    final, end_marker, after = final.partition("End final coordinates")
    if not (marker and end_marker and "bfgs converged" in before and "JOB DONE." in after):
        raise ValueError(f"{relaxation}: expected final coordinates from a completed BFGS relaxation")
    lattice, atoms = final.split("ATOMIC_POSITIONS (angstrom)")
    cell = np.loadtxt(lattice.split("CELL_PARAMETERS (angstrom)", 1)[1].splitlines())
    rows = [line.split() for line in atoms.strip().splitlines()]
    expected_atoms = {"Cl": 32, "I": 16}[salt]
    if len(rows) != expected_atoms or {row[0] for row in rows} != {*COMMON_PSEUDOS, salt}:
        raise ValueError(f"{relaxation}: unexpected Na{salt} dihydrate structure")
    bohr = get_physical_units().Bohr
    return PhonopyAtoms(
        symbols=[row[0] for row in rows],
        cell=cell / bohr,
        positions=np.array([row[1:4] for row in rows], dtype=float) / bohr,
    )


def qe_input(cell, scratch, prefix, pseudos, pseudo_dir):
    species = "\n".join(
        f"{symbol} {cell.masses[cell.symbols.index(symbol)]:.8f} {filename}"
        for symbol, filename in pseudos.items()
    )
    lattice = "\n".join(" ".join(f"{value:.15f}" for value in row) for row in cell.cell)
    positions = "\n".join(
        f"{symbol} " + " ".join(f"{value:.15f}" for value in row)
        for symbol, row in zip(cell.symbols, cell.scaled_positions % 1, strict=True)
    )
    return f"""&CONTROL
 calculation = 'scf', prefix = '{prefix}', outdir = '{scratch}',
 pseudo_dir = '{pseudo_dir}', tprnfor = .true., disk_io = 'none'
/
&SYSTEM
 ibrav = 0, nat = {len(cell)}, ntyp = 4, ecutwfc = 50, ecutrho = 400,
 occupations = 'fixed', nosym = .true.
/
&ELECTRONS
 conv_thr = 1.0d-8, mixing_beta = 0.3, diagonalization = 'cg'
/
ATOMIC_SPECIES
{species}
CELL_PARAMETERS bohr
{lattice}
ATOMIC_POSITIONS crystal
{positions}
K_POINTS gamma
"""


def prepare_force(cell, name, output, pseudos, pseudo_dir):
    input_path = output / f"{name}.in"
    contents = qe_input(cell, output / "scratch", name, pseudos, pseudo_dir)
    if input_path.exists():
        if input_path.read_text() != contents:
            raise ValueError(f"Existing input differs for {name}; choose a new output directory")
    else:
        if input_path.with_suffix(".out").exists():
            raise ValueError(f"{input_path}: cannot verify the input for the existing force log")
        input_path.write_text(contents)
    return input_path


def run_force(cell, input_path, launch, env):
    log_path = input_path.with_suffix(".out")

    def completed_forces():
        if not log_path.exists():
            return None
        log = log_path.read_text()
        if "JOB DONE." not in log or "convergence has been achieved" not in log:
            return None
        forces = parse_set_of_forces(len(cell), [log_path], verbose=False)
        return forces[0] if len(forces) and np.isfinite(forces[0]).all() else None

    forces = completed_forces()
    if forces is None:
        command = [*launch, "-ndiag", "1", "-in", input_path.name]
        print(f"Starting {input_path.stem}", flush=True)
        with log_path.open("w") as log:
            subprocess.run(
                command, cwd=input_path.parent, env=env, stdout=log, stderr=subprocess.STDOUT, check=True,
            )
        forces = completed_forces()
        if forces is None:
            raise RuntimeError(f"QE force calculation incomplete: {log_path}")
    print(f"{input_path.stem}: max |F| = {np.linalg.norm(forces, axis=1).max():.6g} Ry/bohr", flush=True)
    return forces


def write_dos(phonon, output, salt):
    phonon.run_mesh(MESH, with_eigenvectors=True, is_mesh_symmetry=False)
    mesh = phonon.get_mesh_dict()
    phonon.run_total_dos()
    phonon.write_total_dos(filename=str(output / "total_dos.dat"))
    phonon.run_projected_dos()
    phonon.write_projected_dos(filename=str(output / "projected_dos.dat"))
    dos = phonon.projected_dos
    atoms = np.array(phonon.primitive.symbols)
    grouped = [dos.projected_dos[atoms == symbol].sum(axis=0) for symbol in ("H", "O", "Na", salt)]
    np.savetxt(output / f"Na{salt}-projections.dat", np.column_stack([dos.frequency_points, *grouped]),
               header=f"THz D O Na {salt} | Relaxed cell; full D mass; 20x20x20")
    gamma = phonon.get_frequencies([0, 0, 0])
    print(f"Lowest mesh frequency: {mesh['frequencies'].min():.6f} THz", flush=True)
    return {
        "minimum_mesh_frequency_THz": float(mesh["frequencies"].min()),
        "imaginary_mesh_modes_below_minus_0p1_THz": int(np.count_nonzero(mesh["frequencies"] < -0.1)),
        "gamma_frequencies_THz": gamma.tolist(),
    }


def compute(output, qe_root, *, salt="I", relaxation=RELAXATION, pseudo_dir=DATA / "pseudo",
            launcher="mpirun", pw=None, ranks=RANKS, prepare_only=False):
    output.mkdir(parents=True, exist_ok=True)
    (output / "scratch").mkdir(exist_ok=True)
    pseudos = {**COMMON_PSEUDOS, salt: HALIDE_PSEUDOS[salt]}
    for filename in pseudos.values():
        if not (pseudo_dir / filename).is_file():
            raise FileNotFoundError(pseudo_dir / filename)
    env = {
        **os.environ,
        **dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"), "1"),
    }
    cell = relaxed_cell(relaxation, salt)
    phonon = Phonopy(cell, supercell_matrix=[2, 2, 2], primitive_matrix="P", calculator="qe")
    phonon.generate_displacements(distance=DISPLACEMENT_BOHR, is_plusminus=True)
    displacements = phonon.supercells_with_displacements
    phonon.save(filename=str(output / "phonopy_disp.yaml"))
    print(f"{phonon.symmetry.dataset.international}, {len(displacements)} displacements, {ranks} MPI ranks", flush=True)
    supercells = [phonon.supercell, *displacements]
    inputs = [
        prepare_force(displaced, f"supercell-{index:03}", output, pseudos, pseudo_dir)
        for index, displaced in enumerate(supercells)
    ]
    if prepare_only:
        return
    if launcher == "srun":
        executable = shutil.which(pw or "pw.x", path=env["PATH"])
        if executable is None:
            raise FileNotFoundError(pw or "pw.x")
        launch = ["srun", "--ntasks", str(ranks), executable]
    else:
        env["PATH"] = f"{qe_root / 'bin'}:{env['PATH']}"
        launch = [
            str(qe_root / "bin/mpirun"), "--prefix", str(qe_root), "--map-by", "core",
            "--bind-to", "none", "-np", str(ranks), pw or str(qe_root / "bin/pw.x"),
        ]
    reference = run_force(supercells[0], inputs[0], launch, env)
    forces = [
        run_force(displaced, input_path, launch, env) - reference
        for displaced, input_path in zip(displacements, inputs[1:], strict=True)
    ]
    phonon.forces = forces
    write_FORCE_SETS(phonon.dataset, filename=output / "FORCE_SETS")
    phonon.produce_force_constants()
    phonon.symmetrize_force_constants()
    masses = np.array(phonon.masses)
    masses[np.array(phonon.unitcell.symbols) == "H"] = D_MASS
    phonon.masses = masses
    phonon.save(filename=str(output / "phonopy-d.yaml"), settings={"force_constants": True})
    report = {
        "geometry": metadata_path(relaxation),
        "mpi_ranks": ranks,
        "qe_diagonalization_ranks": 1,
        "qe_eigensolver": "cg",
        "supercell": [2, 2, 2],
        "displacements": len(displacements),
        "displacement_bohr": DISPLACEMENT_BOHR,
        "cutoffs_Ry": [50, 400],
        "k_points": "Gamma",
        "deuterium_mass_amu": D_MASS,
        "mesh": MESH,
        **write_dos(phonon, output, salt),
    }
    (output / "result.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salt", choices=HALIDE_PSEUDOS, default="I")
    parser.add_argument("--relaxation", type=Path, help="Converged QE relaxation output")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--qe-root", type=Path, default=ROOT / ".local/qe")
    parser.add_argument("--pseudo-dir", type=Path, default=DATA / "pseudo")
    parser.add_argument("--launcher", choices=("mpirun", "srun"), default="mpirun")
    parser.add_argument("--pw", help="Path or command name for pw.x")
    parser.add_argument("--ranks", type=int, default=RANKS)
    parser.add_argument("--prepare-only", action="store_true", help="Write QE inputs without running forces")
    args = parser.parse_args()
    if args.ranks < 1:
        parser.error("--ranks must be positive")
    relaxation = args.relaxation or (RELAXATION if args.salt == "I" else
                                    DATA / "Cl/relaxation/outputs/NaH4ClO2_vc_relax_tight.out")
    output = args.output or RUNS / f"na{args.salt.lower()}-relaxed-geometry"
    compute(output.resolve(), args.qe_root.resolve(), salt=args.salt,
            relaxation=relaxation.resolve(), pseudo_dir=args.pseudo_dir.resolve(),
            launcher=args.launcher, pw=args.pw, ranks=args.ranks, prepare_only=args.prepare_only)


if __name__ == "__main__":
    main()
