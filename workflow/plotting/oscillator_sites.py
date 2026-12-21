"""Locate the embedded O–H···X sites in the relaxed periodic cells for Fig. 2."""
import numpy as np
from matplotlib.figure import Figure
from matplotlib import patheffects as pe
from scipy.spatial.transform import Rotation

from ..config import DATA, ROOT, MATERIALS, HAMILTONIANS, native_cluster_directory
from ..spectroscopy.geometry import tagged_water_indices, unit
from ..spectroscopy.orca import read_xyz
from .clusters import sphere, atom_legend
from itertools import product

CORNERS = np.array(list(product([0, 1], repeat=3)))
from .palette import COLORS

HALO = [pe.withStroke(linewidth=3, foreground="white")]


def site(salt):
    source = (DATA / salt / "pdos/inputs/unitcell.in").read_text()
    cell = np.loadtxt(source.split("CELL_PARAMETERS (angstrom)")[1].strip().splitlines()[:3])
    rows = source.split("ATOMIC_POSITIONS (angstrom)")[1].strip().splitlines()
    atoms = np.loadtxt(rows[:16 if salt == "I" else 32], dtype=str)
    elements = atoms[:, 0].tolist()
    xyz = atoms[:, 1:4].astype(float)
    inverse = np.linalg.inv(cell)
    sites = []
    for method in HAMILTONIANS:
        cluster = read_xyz(native_cluster_directory(method, salt) / "opt.xyz")
        o, d = tagged_water_indices(cluster)
        positions = np.array([p for _, p in cluster])
        x = min((i for i, (s, _) in enumerate(cluster) if s == salt),
                key=lambda i: np.linalg.norm(positions[i] - positions[0]))
        local = positions[[o, 0, x, d]]
        diff = (xyz[None, :, :] - local[:, None, :]) @ inverse
        errors = np.linalg.norm((diff - diff.round()) @ cell, axis=2)
        ids = errors.argmin(axis=1)
        if errors.min(axis=1).max() > .12 or [elements[i] for i in ids] != ["O", "H", salt, "H"]:
            raise ValueError(f"Unmatched cluster in Na{salt}")
        sites.append((ids, local))
    ids, local = sites[0]
    np.testing.assert_array_equal(ids, sites[1][0])
    # Shift the displayed cell boundary in NaI to keep the contact intact.
    shift = np.array([0., .5, .5]) if salt == "I" else np.zeros(3)
    coords = ((xyz @ inverse + shift) % 1) @ cell
    np.testing.assert_allclose(coords[ids] - coords[ids[0]], local - local[0], atol=.12)
    return cell, elements, coords, ids, local


def ball(ax, sprites, symbol, point, radius, z, alpha=1):
    x, y = point[:2]
    ax.imshow(sprites[symbol], extent=(x-radius, x+radius, y-radius, y+radius),
              zorder=z, interpolation="bilinear", alpha=alpha)


def draw(path):
    fig = Figure(figsize=(9, 5.35))
    axes = fig.subplots(2, 3, height_ratios=[3, 1.65])
    fig.subplots_adjust(left=.01, right=.99, top=.92, bottom=.10, hspace=.06, wspace=.02)
    sprites = {s: sphere(c) for s, c in COLORS.items()}
    for j, salt in enumerate(MATERIALS):
        cell, elements, coords, ids, local = site(salt)
        ax, detail = axes[:, j]
        rot = Rotation.from_euler("xy", [-12, -60] if salt != "I" else [-16, -56],
                                  degrees=True).as_matrix().T
        corners = CORNERS @ cell @ rot
        points = coords @ rot
        for i, start in enumerate(corners):
            for bit in (1, 2, 4):
                if not i & bit:
                    ax.plot(*np.array([start, corners[i | bit]])[:, :2].T, color="#89939e", lw=.85)
        for label, p in zip("abc", cell @ rot):
            ax.annotate("", p[:2], (0, 0), arrowprops=dict(arrowstyle="-|>", color="#445364", lw=1))
            ax.text(*(p[:2]*1.12), label, ha="center", va="center", fontstyle="italic",
                    zorder=7, path_effects=HALO)
        for i in points[:, 2].argsort():
            if i not in ids[:3]:
                ball(ax, sprites, elements[i], points[i], .3 if elements[i]=="H" else .45, 3, .38)
        for panel, p in [(ax, points[ids]), (detail, None)]:
            if p is None:
                right = unit(local[2]-local[0])
                up = unit(np.cross(np.cross(right, local[3]-local[0]), right))
                p = (local-local[0]) @ np.stack([right, up], axis=1)
                panel.plot(*p[[0,3]].T, color="#55616b", lw=2)
                ball(panel, sprites, "D", p[3], .24, 5)
                panel.text(*p[3], "D", ha="center", va="center", fontsize=9, zorder=6)
            panel.plot(*p[[0,1],:2].T, color="black", lw=2.2, zorder=4, path_effects=HALO)
            panel.plot(*p[[1,2],:2].T, color="black", lw=1.3, ls=(0,(3,2)), zorder=4, path_effects=HALO)
            for k, s in enumerate(["O","H",salt]):
                r = ([.5,.32,.45] if panel is ax else [.34,.24,.31])[k]
                ball(panel, sprites, s, p[k], r, 5+k)
                if panel is detail:
                    panel.text(p[k,0], -.63, f"{s}{ids[k]+1}", ha="center", va="center", fontsize=11)
            panel.axis("off")
        low, high = corners[:,:2].min(axis=0), corners[:,:2].max(axis=0)
        center = (low+high)/2
        half = max(high-low)/2+1.15
        ax.set(xlim=center[0]+np.array([-half,half]), ylim=center[1]+np.array([-half,half]))
        ax.set_title(f"Na{salt}·2H₂O", fontsize=13, weight="bold", color="black")
        detail.set(xlim=(-1,4.35), ylim=(-.92,1.58))
    atom_legend(fig, COLORS)
    fig.savefig(path, dpi=350, facecolor="white")


if __name__ == "__main__":
    folder = ROOT / "results/figures"
    folder.mkdir(parents=True, exist_ok=True)
    draw(folder / "fig02_oscillator_sites.pdf")
