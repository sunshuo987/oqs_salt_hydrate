#!/bin/bash
#SBATCH --job-name=NaCl-relaxed-pdos
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --time=02:59:59
#SBATCH --get-user-env
#SBATCH --output=%x-%j.log

set -euo pipefail

# Submit from the repository root. Override paths with sbatch --export=ALL,...
cd "${SLURM_SUBMIT_DIR:?Submit with sbatch from the repository root}"

# Load the site-specific MPI, QE and Python environments before submitting.
qe_bin="${QE_BIN:?Set QE_BIN to the directory containing pw.x}"
pseudo_dir="${PSEUDO_DIR:?Set PSEUDO_DIR to the QE pseudopotential directory}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

exec python -u -m workflow.upstream.qe.run_forces \
    --salt Cl \
    --relaxation data/Cl/relaxation/outputs/NaH4ClO2_vc_relax_tight.out \
    --output "${PDOS_OUTPUT:-data/Cl/pdos/relaxed}" \
    --pseudo-dir "$pseudo_dir" --pw "$qe_bin/pw.x" \
    --launcher srun --ranks "$SLURM_NTASKS"
