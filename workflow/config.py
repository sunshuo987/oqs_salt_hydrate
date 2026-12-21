"""Input locations and numerical settings for manuscript reproduction."""

from pathlib import Path
from math import pi

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RUNS = ROOT / "workflow" / "runs"
D_MASS = 2.014102
CM_TO_RAD_PER_PS = 2.0 * pi * 2.99792458e-2
KB_CM_PER_K = 0.69503476
HAMILTONIANS = ("pbe0_three_pairs", "b3lyp_d3bj_three_pairs")
MANUSCRIPT_TARGETS = {"Cl": 5.1, "Br": 5.7}
EXPERIMENTAL_OH_CM_1 = {"Cl": 3426, "Br": 3430, "I": 3452}
MANUSCRIPT_LIFETIME_HALF_WIDTH_PS = 1.0
MANUSCRIPT_PROJECTION = "D+O"
MANUSCRIPT_REFERENCE_WIDTH = 20
MANUSCRIPT_MESH = 24


MATERIALS = ("Cl", "Br", "I")
TEMPERATURE = 200.0
ORDERS = (1, 2, 3, 4)
LOW_FREQUENCY_NORMALIZATION_WINDOW = (0.0, 700.0)
SPECTRAL_STEP_CM = 1.0
MANUSCRIPT_WIDTHS = (10, MANUSCRIPT_REFERENCE_WIDTH, 30)
CHECK_MESH = 20


def native_cluster_directory(candidate, salt):
    return DATA / salt / "three-ion-pair" / candidate


def dense_pdos_path(salt, mesh):
    return DATA / salt / "pdos/outputs" / f"Na{salt}-projections-mesh{mesh}.dat"


def metadata_path(path):
    """Use repository-relative provenance, or a filename for external inputs."""
    source = Path(path).resolve()
    return source.relative_to(ROOT).as_posix() if source.is_relative_to(ROOT) else source.name
