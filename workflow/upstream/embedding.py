"""Reconstruct the twelve QM sites and neutral tapered point charges from QE cells."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from ..config import DATA, HAMILTONIANS, MATERIALS, native_cluster_directory

# One-based indices from unitcell.in. The second water crosses a cell boundary.
# Each row specifies the tagged H, tagged O, neighbouring O and its translation.
SITES = {"Cl": (9, 29, 30, (-1, 0, -1)), "Br": (6, 31, 29, (-1, 0, -1)),
         "I": (3, 13, 14, (0, -1, 0))}


def crystal(salt):
    text = (DATA / salt / "pdos/inputs/unitcell.in").read_text()
    cell = np.loadtxt(text.split("CELL_PARAMETERS (angstrom)")[1].strip().splitlines()[:3])
    rows = text.split("ATOMIC_POSITIONS (angstrom)")[1].strip().splitlines()
    atoms = np.loadtxt(rows[:16 if salt == "I" else 32], dtype=str)
    return cell, atoms[:, 0], atoms[:, 1:4].astype(float)


def taper(distance):
    t = np.clip((24 - distance) / 8, 0, 1)
    return t * t * (3 - 2*t)


def reconstruct(salt):
    cell, symbols, xyz = crystal(salt)
    inverse = np.linalg.inv(cell)
    h, o, neighbour, translation = SITES[salt]
    origin = xyz[o-1]
    qm_oxygens = {o-1: origin, neighbour-1: xyz[neighbour-1] + translation @ cell}
    reach = np.ceil((24 + np.linalg.norm(xyz-origin, axis=1).max())
                    * np.linalg.norm(inverse, axis=0)).astype(int)
    shifts = np.array(list(product(*(range(-n, n+1) for n in reach)))) @ cell
    waters, qm = [], dict(qm_oxygens)
    hydrogens = np.flatnonzero(symbols == "H")
    for oxygen in np.flatnonzero(symbols == "O"):
        delta = (xyz[hydrogens]-xyz[oxygen]) @ inverse
        relative = (delta-delta.round()) @ cell
        select = np.linalg.norm(relative, axis=1) < 1.2
        if select.sum() != 2:
            raise ValueError(f"Water assignment failed at O{oxygen+1}")
        if oxygen in qm_oxygens:
            qm.update(zip(hydrogens[select], qm[oxygen]+relative[select], strict=True))
        centers = xyz[oxygen]+shifts
        keep = np.linalg.norm(centers-origin, axis=1) <= 24
        for atom in qm_oxygens.values():
            keep &= np.linalg.norm(centers-atom, axis=1) > 1e-5
        centers = centers[keep]
        positions = centers[:, None, :] + np.vstack((np.zeros(3), relative[select]))
        charges = taper(np.linalg.norm(centers-origin, axis=1))[:, None] * [-.8476,.4238,.4238]
        waters.append(np.column_stack((charges.ravel(), positions.reshape(-1, 3))))
    assert len(qm) == 6 and min(qm) == h-1
    mask = np.isin(symbols, ["Na", salt])
    ions = (xyz[mask] + shifts[:, None, :]).reshape(-1, 3)
    distance = np.linalg.norm(ions-origin, axis=1)
    keep = distance <= 24
    ions, distance = ions[keep], distance[keep]
    signs = np.tile(np.where(symbols[mask] == "Na", 1., -1.), len(shifts))[keep]
    charge = signs * taper(distance)
    excess = charge.sum()
    outer = (distance > 16) & (charge*excess > 0)
    if excess:
        charge[outer] *= 1 - excess / charge[outer].sum()
    selected = []
    for sign, center in ((-1, qm[h-1]), (1, origin)):
        subset = np.flatnonzero(signs == sign)
        selected.append(subset[np.argsort(np.linalg.norm(ions[subset]-center, axis=1))[:3]])
    promoted = np.array(selected).T.ravel()
    cluster = np.vstack([*(qm[i] for i in sorted(qm)), ions[promoted]])
    external = np.delete(np.column_stack((charge, ions)), promoted, axis=0)
    pc = np.vstack([external, *waters])
    if abs(pc[:, 0].sum()) > 1e-7 or cKDTree(pc[:, 1:]).query(cluster)[0].min() < 1e-5:
        raise ValueError("Invalid charge balance or QM overlap")
    return cluster, pc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for salt in MATERIALS:
        xyz, pc = reconstruct(salt)
        for method in HAMILTONIANS:
            source = native_cluster_directory(method, salt)
            saved = np.loadtxt(source / "selected_orca.pc", skiprows=1)
            dist, idx = cKDTree(pc[:, 1:]).query(saved[:, 1:])
            if len(np.unique(idx)) != len(pc) or len(saved) != len(pc):
                raise ValueError("Point-charge sites differ")
            np.testing.assert_allclose(pc[idx], saved, rtol=0, atol=1e-7)
            optimized = np.loadtxt(source / "opt.xyz", skiprows=2, usecols=(1, 2, 3))
            np.testing.assert_allclose(xyz[4:], optimized[4:], rtol=0, atol=1e-5)
        dest = args.output / salt
        dest.mkdir(exist_ok=True, parents=True)
        np.savetxt(dest / "selected_orca.pc", pc, header=str(len(pc)), comments="", fmt="%.10f")
        with (dest / "cluster.xyz").open("w") as stream:
            print(12, f"Na{salt} initial geometry, first H is the tagged proton", sep="\n", file=stream)
            for atom, position in zip(["H"]*4 + ["O"]*2 + [salt, "Na"]*3, xyz, strict=True):
                print(atom, *position, file=stream)
        print(f"Na{salt}: {len(pc)} external sites verified against both ORCA inputs")


if __name__ == "__main__":
    main()
