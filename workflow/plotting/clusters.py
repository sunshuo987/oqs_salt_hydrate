"""Orthographic, shaded sphere views of the optimized Figure 3 clusters."""

import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from ..config import MATERIALS, native_cluster_directory
from ..spectroscopy.geometry import tagged_water_indices, unit
from ..spectroscopy.orca import read_xyz

from .palette import COLORS, CLUSTER_RADII as RADII



def project(atoms, angle=None):
    """Orient O–H up and rotate about it by angle in degrees or avoid overlaps."""
    xyz = np.array([position for _, position in atoms])
    oxygen, deuterium = tagged_water_indices(atoms)
    xyz -= xyz[oxygen].copy()
    up = unit(xyz[0])
    right = unit(xyz[deuterium] - up * (up @ xyz[deuterium]))
    front = np.cross(right, up)
    if angle is None:
        # Keep the tagged D on the right and maximize projected clearance.
        angles = np.deg2rad(np.linspace(-90, 90, 721))
        axes = np.outer(np.cos(angles), right) + np.outer(np.sin(angles), front)
        i, j = np.triu_indices(len(atoms), 1)
        delta = xyz[i] - xyz[j]
        radii = np.array([RADII[s] for s, _ in atoms])
        separation = np.hypot(delta @ axes.T, (delta @ up)[:, None])
        clearance = separation / (radii[i] + radii[j])[:, None]
        right = axes[np.argmax(clearance.min(axis=0))]
    else:
        theta = np.deg2rad(angle)
        right = np.cos(theta) * right + np.sin(theta) * front
    return xyz @ np.column_stack((right, up, np.cross(right, up)))


def sphere(color):
    """Shade a unit sphere with a soft light from above and left."""
    y, x = np.mgrid[1:-1:240j, -1:1:240j]
    z = np.sqrt(np.maximum(0., 1 - x*x - y*y))
    light = np.clip(-.32*x + .42*y + .85*z, 0, 1)
    shade = (.36 + .67*light) * (.68 + .32*z)
    rgb = shade[..., None] * to_rgb(color) + .23 * light[..., None]**18
    return np.dstack((rgb.clip(0, 1), z > 0))


def oriented_cluster(atoms, salt, angle=None):
    symbols = ["D" if s == "H" and i else s for i, (s, _) in enumerate(atoms)]
    q = project(atoms, angle)
    halide = min((i for i, s in enumerate(symbols) if s == salt),
                 key=lambda i: np.linalg.norm(q[i] - q[0]))
    return symbols, q, halide


def plot_clusters(destination, paths=None, *, angles=None, colors=None, preview=None):
    """Render the three salts on a common length scale and optionally save a PNG."""
    if paths is None:
        paths = {s: native_cluster_directory("pbe0_three_pairs", s) / "opt.xyz"
                 for s in MATERIALS}
    palette = COLORS | (colors or {})
    sprites = {s: sphere(c) for s, c in palette.items()}
    fig = Figure(figsize=(9, 3.65))
    axes = fig.subplots(1, 3)
    fig.subplots_adjust(left=.01, right=.99, top=.90, bottom=.12, wspace=.02)
    span = 0
    for ax, salt in zip(axes, MATERIALS, strict=True):
        atoms = read_xyz(paths[salt])
        symbols, q, halide = oriented_cluster(atoms, salt, (angles or {}).get(salt))
        ax.plot(*q[[0, halide], :2].T, color="#66606a", ls=(0, (3, 3)), lw=1.1)
        radii = np.array([RADII[s] for s in symbols])[:, None]
        low = (q[:, :2] - radii).min(axis=0)
        high = (q[:, :2] + radii).max(axis=0)
        span = max(span, max(high - low))
        for i in q[:, 2].argsort():
            x, y = q[i, :2]
            r = RADII[symbols[i]]
            ax.imshow(sprites[symbols[i]], extent=(x-r, x+r, y-r, y+r),
                      zorder=3, interpolation="bilinear")
        ax.set_title(f"Na{salt}", fontsize=12, color="black", weight="bold")
        ax.axis("off")
        ax.set_xlim(low[0], high[0])
        ax.set_ylim(low[1], high[1])
    half = .52 * span
    for ax in axes:
        x, y = np.mean(ax.get_xlim()), np.mean(ax.get_ylim())
        ax.set(xlim=(x-half, x+half), ylim=(y-half, y+half))
    atom_legend(fig, palette)
    fig.savefig(destination, dpi=450, facecolor="white")
    if preview is not None:
        fig.savefig(preview, dpi=160, facecolor="white")
    return fig


def atom_legend(fig, palette):
    handles = [Line2D([], [], marker="o", ls="", ms=9, mfc=c, mec="#777777",
                      mew=.55, label=s) for s, c in palette.items()]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               handlelength=1, handletextpad=.4, columnspacing=1.8, fontsize=11)
