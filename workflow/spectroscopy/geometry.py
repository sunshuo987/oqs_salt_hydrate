"""Geometry helpers for the tagged HDO molecule."""
import numpy as np


def tagged_water_indices(atoms):
    xyz = np.array([position for _, position in atoms])
    oxygen = min((i for i, (s, _) in enumerate(atoms) if s == 'O'),
                 key=lambda i: np.linalg.norm(xyz[i] - xyz[0]))
    deuterium = min(range(1, 4), key=lambda i: np.linalg.norm(xyz[i] - xyz[oxygen]))
    return oxygen, deuterium

def unit(vector):
    return vector / np.linalg.norm(vector)
