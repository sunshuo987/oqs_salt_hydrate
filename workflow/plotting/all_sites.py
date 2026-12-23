"""Compare four symmetry-inequivalent O–H contacts per hydrate in Figure S1."""
from itertools import product

import numpy as np
import spglib
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from ..config import MATERIALS
from ..spectroscopy.geometry import unit
from .clusters import sphere
from .oscillator_sites import ball, site
from .palette import COLORS


def contacts(salt):
    """Use one representative per water type, starting with the modeled H."""
    cell, elements, xyz, selected, _ = site(salt)
    numbers = [elements.index(s) + 1 for s in elements]
    symmetry = spglib.get_symmetry_dataset(
        (cell, xyz @ np.linalg.inv(cell), numbers), symprec=0.005)
    eq = symmetry.equivalent_atoms
    shifts = np.array(list(product(range(-2, 3), repeat=3))) @ cell

    def nearest(point, element):
        return sorted((np.linalg.norm(v - point), i, v)
                      for i, s in enumerate(elements) if s == element
                      for v in xyz[i] + shifts)

    waters = [selected[0]] + [i for i in np.unique(eq)
                              if elements[i] == 'O' and i != eq[selected[0]]]
    rows = []
    for o in waters:
        hydrogens = nearest(xyz[o], 'H')[:2]
        hydrogens.sort(key=lambda t: (t[1] != selected[1], t[1]))
        for j, (oh, h, v) in enumerate(hydrogens):
            if oh > 1.1:
                raise ValueError(f'Check water at O{o+1} in Na{salt}')
            hx, x, w = nearest(v, salt)[0]
            _, other, partner = hydrogens[1-j]
            angle = np.degrees(np.arccos(unit(xyz[o]-v) @ unit(w-v)))
            rows.append(([o, h, x, other], np.array([xyz[o], v, w, partner]), (oh, hx, angle)))
    np.testing.assert_array_equal(rows[0][0], selected)
    if len(rows) != 4 or len({eq[ids[1]] for ids, _, _ in rows}) != 4:
        raise ValueError(f'Expected four distinct H sites in Na{salt}')
    return rows


def draw(path):
    fig = Figure(figsize=(11, 6.65))
    sprites = {s: sphere(c) for s, c in COLORS.items()}
    ink = '#172c42'

    def label(x, y, string, size=13, bold=True):
        fig.text(x, y, string, ha='center', va='center', fontsize=size,
                 weight='bold' if bold else 'normal', color='black' if bold else ink)

    for x, title in [(.225, 'Selected site'), (.445, 'Same water'), (.775, 'Other inequivalent water')]:
        label(x, .957, title)
    for i, salt in enumerate(MATERIALS):
        y = .775 - i*.303
        label(.063, y, 'Na'+salt, 16)
        fig.add_artist(Line2D([.014, .99], [y+.125]*2, color='#bccbd6', lw=.9))
        for j, (ids, points, (oh, hx, angle)) in enumerate(contacts(salt)):
            x = .225 + j*.22
            ax = fig.add_axes([x-.106, y-.048, .212, .163], aspect='equal',
                              xlim=(-.96, 4.23), ylim=(-.78, 1.43))
            ax.axis('off')
            o, h, halide, partner = points
            u = unit(halide-o)
            v = unit(partner-o-u*((partner-o)@u))
            z = (points-o) @ np.column_stack((u, v))
            ax.plot(*z[[1, 0, 3]].T, color=ink, lw=2.4)
            ax.plot(*z[[1, 2]].T, color=ink, ls=(0, (3, 2)), lw=1.5)
            for k, element in enumerate(['O', 'H', salt, 'H']):
                ball(ax, sprites, element, z[k], [.345, .235, .32, .235][k], 6)
            label(x, y-.065, f'O{ids[0]+1}–H{ids[1]+1}···{salt}{ids[2]+1}')
            label(x, y-.115, f'{oh:.3f}  /  {hx:.3f}  /  {angle:.1f}°', 11.5, False)
    fig.savefig(path, dpi=350, facecolor='white')
