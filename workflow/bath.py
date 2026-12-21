"""Thermal one- and multiphonon spectra derived from a harmonic crystal DOS."""

from collections import Counter
from itertools import combinations_with_replacement
from math import factorial, prod

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import fftconvolve

from .config import CM_TO_RAD_PER_PS, KB_CM_PER_K, SPECTRAL_STEP_CM, TEMPERATURE


THZ_TO_CM = 33.3564095198152


def dos_area(frequency, density, window=None):
    """Integrate the projected DOS on the positive band or a specified window."""
    low, high = (0.0, frequency[-1]) if window is None else window
    if not np.isfinite([low, high]).all() or not 0 <= low < high:
        raise ValueError("DOS normalization window must have finite, increasing nonnegative bounds")
    interior = frequency[(frequency > low) & (frequency < high)]
    grid = np.r_[low, interior, high]
    samples = np.interp(grid, frequency, density, left=0, right=0)
    area = np.trapezoid(samples, grid)
    if not np.isfinite(area) or area <= 0:
        raise ValueError("DOS normalization requires positive finite area")
    return area


def crystal_spectra(data, temperature, cutoff=None, *, orders=(1, 2), broadening_cm=10.0,
                    normalize=True, normalization_window_cm=None, grid_step_cm=2.0):
    """Return positive-frequency emission spectra, completed by detailed balance."""
    frequency = data[:, 0] * THZ_TO_CM
    step = float(grid_step_cm)
    if not np.isfinite(step) or step <= 0:
        raise ValueError("Spectral grid step must be positive and finite")
    stop = frequency[-1] if cutoff is None else min(cutoff, frequency[-1])
    positive = np.arange(step, stop + step, step)
    density = np.interp(positive, frequency, data[:, 1], left=0, right=0)
    if normalize:
        density /= dos_area(frequency, data[:, 1], normalization_window_cm)
    else:
        # Convert the archived states per THz to states per cm^-1.
        density /= THZ_TO_CM
    thermal_energy = KB_CM_PER_K * temperature
    occupation = 1 / np.expm1(positive / thermal_energy)
    emit = density * (1 + occupation)
    absorb = emit * np.exp(-positive / thermal_energy)
    # Symmetric smoothing in frequency, with thermal balance imposed afterward.
    signed = np.r_[absorb[::-1], 0.0, emit]
    weights_by_order = {1: signed}
    for order in range(2, max(orders) + 1):
        weights_by_order[order] = fftconvolve(weights_by_order[order - 1], signed, mode="full") * step

    def make_spectrum(weights):
        weights = np.maximum(gaussian_filter1d(weights, sigma=broadening_cm / step), 0.0)
        nonnegative = weights[len(weights) // 2:]
        grid = np.arange(len(nonnegative)) * step

        def spectrum(w):
            nu = w / CM_TO_RAD_PER_PS
            value = np.interp(abs(nu), grid, nonnegative, right=0)
            return float(value * np.exp(min(nu, 0) / thermal_energy))

        return spectrum

    return tuple(make_spectrum(weights_by_order[order]) for order in orders)


def projected_dos(data, projection):
    if projection == "total":
        density = data[:, 1:].sum(axis=1)
    elif projection == "D+O":
        density = data[:, 1] + data[:, 2]
    else:
        density = data[:, {"D": 1, "O": 2}[projection]]
    return np.column_stack((data[:, 0], density))


def phonon_band_breakdown(data, spectra, gap, *, width, projection, window=None):
    """Resolve the OH-gap triplet/quartet weight into phonon frequency bands."""
    step = SPECTRAL_STEP_CM
    data = projected_dos(data, projection)
    frequency = data[:, 0] * THZ_TO_CM
    area = dos_area(frequency, data[:, 1], window)
    positive = np.arange(step, frequency[-1] + step, step)
    density = np.interp(positive, frequency, data[:, 1], left=0, right=0) / area
    thermal_energy = TEMPERATURE * KB_CM_PER_K
    emission = density / (-np.expm1(-positive / thermal_energy))
    absorption = emission * np.exp(-positive / thermal_energy)
    signed = np.r_[absorption[::-1], 0.0, emission]
    emission_only = np.r_[np.zeros(len(emission) + 1), emission]
    signed_frequency = np.r_[positive[::-1], 0.0, positive]
    # The PDOS has three well-separated bands, with gaps at these boundaries.
    bands = {
        "lattice/libration": signed * (signed_frequency < 700),
        "DOD bend": signed * ((signed_frequency >= 700) & (signed_frequency < 1800)),
        "OD stretch": signed * (signed_frequency >= 1800),
    }

    def convolved_weight(components):
        weights = components[0]
        for component in components[1:]:
            weights = fftconvolve(weights, component, mode="full") * step
        weights = gaussian_filter1d(weights, width / step)
        nonnegative = weights[len(weights) // 2:]
        return max(0., float(np.interp(gap, np.arange(len(nonnegative)) * step, nonnegative)))

    breakdown = {}
    for order in (3, 4):
        weights = {}
        for combination in combinations_with_replacement(bands, order):
            degeneracy = factorial(order) / prod(factorial(n) for n in Counter(combination).values())
            weights[" + ".join(combination)] = degeneracy * convolved_weight(
                [bands[band] for band in combination])
        total = spectra[order - 1](gap * CM_TO_RAD_PER_PS)
        np.testing.assert_allclose(sum(weights.values()), total, rtol=1e-7, atol=1e-12)
        breakdown[str(order)] = {
            "band_fractions": {key: value / total for key, value in
                               sorted(weights.items(), key=lambda item: -item[1])},
            "emission_only_fraction": convolved_weight([emission_only] * order) / total,
        }
    return breakdown
