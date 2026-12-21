"""Read an archived ORCA geometry."""

from pathlib import Path

import numpy as np


def read_xyz(path: Path):
    lines = path.read_text().splitlines()
    atoms = [(fields[0], np.asarray(fields[1:4], dtype=float)) for fields in map(str.split, lines[2:])]
    if len(atoms) != int(lines[0]) or not all(np.isfinite(coords).all() for _, coords in atoms):
        raise ValueError(f"Invalid optimized geometry in {path}")
    return atoms
