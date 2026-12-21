"""Two-phonon cascade used in the manuscript supplement."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from math import prod

import numpy as np
import qutip as qt
from scipy.optimize import curve_fit, least_squares

from .config import CM_TO_RAD_PER_PS, MANUSCRIPT_TARGETS
from .spectroscopy.hamiltonian import diagonalize_system, match_excited_states
from .dynamics import FIT_TIME_PS

STATES = ("ground", "bend", "OD", "bend_overtone", "OH")
LINEAR = ((0,), (1,), (2,))
MIXED = ((2, 0), (2, 1), (2, 0, 0))
HARMONIC_LABELS = [(1, 0, 0), (0, 1, 0), (2, 0, 0), (0, 0, 1)]
GROUND, OH = 0, len(STATES) - 1


@dataclass(frozen=True)
class Channel:
    operator: np.ndarray
    spectrum: Callable[[float], float]
    rates: np.ndarray

    def scaled(self, multiplier):
        def spectrum(w):
            return multiplier * self.spectrum(w)

        return replace(self, spectrum=spectrum, rates=multiplier * self.rates)


def case_channels(case):
    harmonic, cubic, quartic = case.forcefield
    energies, vectors, retained, coords, indices = diagonalize_system(
        harmonic, cubic, 8, quartic
    )
    matched, _ = match_excited_states(vectors, retained, HARMONIC_LABELS)
    selected = np.r_[0, matched]
    vectors = vectors[:, selected]
    gaps = CM_TO_RAD_PER_PS * (energies[selected][None, :] - energies[selected][:, None])
    np.testing.assert_allclose(energies[selected], case.energies, atol=1e-8)
    projected = {}
    for modes in (*LINEAR, *MIXED):
        operator = prod(coords[index] for index in modes).full()[np.ix_(indices, indices)]
        projected[modes] = vectors.conj().T @ operator @ vectors

    def channel(modes, order, *, lower_only=False):
        operator = projected[modes].copy()
        if lower_only:
            operator[OH, :] = operator[:, OH] = 0
        spectrum = case.spectra[order - 1]
        rates = np.abs(operator) ** 2 * np.vectorize(spectrum)(gaps)
        np.fill_diagonal(rates, 0)
        return Channel(operator, spectrum, rates)

    return channel


def total_rates(channels):
    return sum(channel.rates for channel in channels)


def population_trace(rates, equilibrium):
    generator = rates - np.diag(rates.sum(axis=0))
    root = np.sqrt(equilibrium)
    symmetric = generator * root[None, :] / root[:, None]
    np.testing.assert_allclose(symmetric, symmetric.T, atol=1e-9, rtol=1e-8)
    values, vectors = np.linalg.eigh(symmetric)
    weights = vectors[OH] / root[OH]
    return (root[:, None] * (vectors @ (weights[:, None] * np.exp(values[:, None] * FIT_TIME_PS)))).T


def oh_lifetime(population):
    def decay(t, amplitude, tau, offset):
        return amplitude * np.exp(-t / tau) + offset

    fitted, _ = curve_fit(decay, FIT_TIME_PS, population[:, OH], p0=(1, 5, 0),
                          bounds=([0, 1e-9, -np.inf], np.inf), maxfev=10000)
    return float(fitted[1])


def validate_qutip(case, channels, trace):
    projectors = [qt.ket2dm(qt.basis(len(STATES), i)) for i in range(len(STATES))]
    result = qt.brmesolve(
        qt.Qobj(np.diag(case.energies * CM_TO_RAD_PER_PS)),
        projectors[OH], FIT_TIME_PS,
        [(qt.Qobj(channel.operator), channel.spectrum) for channel in channels],
        e_ops=projectors, sec_cutoff=0.1,
        options={"method": "adams", "nsteps": 500000, "rtol": 1e-8, "atol": 1e-10},
    )
    error = float(np.max(np.abs(np.asarray(result.expect).T - trace)))
    if error > 3e-7:
        raise RuntimeError(f"QuTiP and population rate equation differ by {error:g}")
    return error


def metrics(case, channels):
    rates = total_rates(channels)
    equilibrium = case.equilibrium
    flux = rates * equilibrium[None, :]
    np.testing.assert_allclose(flux, flux.T, atol=1e-12, rtol=1e-7)
    population = population_trace(rates, equilibrium)
    np.testing.assert_allclose(population.sum(axis=1), 1, atol=1e-8)
    if np.min(population) < -1e-8:
        raise RuntimeError("Rate propagation returned a negative population")
    intermediate = population[:, 1:OH]
    peak_indices = intermediate.argmax(axis=0)
    oh_outgoing = rates[:, OH]
    return FIT_TIME_PS, population, {
        "oh_t1_ps": oh_lifetime(population),
        "ground_half_recovery_ps": (
            float(np.interp(0.5 * equilibrium[GROUND], population[:, GROUND], FIT_TIME_PS))
            if population[-1, GROUND] >= 0.5 * equilibrium[GROUND] else None
        ),
        "ground_population_at_60_ps": float(population[-1, GROUND]),
        "peak_combined_intermediate_fraction": float(intermediate.sum(axis=1).max()),
        "intermediate_peaks": {
            name: {"fraction": float(population[index, i]), "time_ps": float(FIT_TIME_PS[index])}
            for i, (name, index) in enumerate(zip(STATES[1:OH], peak_indices, strict=True), start=1)
        },
        "initial_oh_branch_fractions": dict(zip(
            STATES[:OH], (oh_outgoing[:OH] / oh_outgoing.sum()).tolist(), strict=True
        )),
        "qutip_max_absolute_population_error": validate_qutip(case, channels, population),
        "transition_rates_ps_1_target_by_source": rates.tolist(),
    }


def fit_alternative(cases, fixed, active, *, targets=MANUSCRIPT_TARGETS):
    fixed_rates = {salt: total_rates(channels) for salt, channels in fixed.items()}
    active_rates = {salt: total_rates(channels) for salt, channels in active.items()}

    def residual(log_weight):
        weight = np.exp(log_weight[0])
        return [
            oh_lifetime(population_trace(
                fixed_rates[salt] + weight * active_rates[salt], cases[salt].equilibrium
            )) - target
            for salt, target in targets.items()
        ]

    guess = 1 / (targets["Cl"] * active_rates["Cl"][:, OH].sum())
    fit = least_squares(residual, np.log([guess]),
                        bounds=(np.log(guess) - 3, np.log(guess) + 3))
    if not fit.success:
        raise RuntimeError(fit.message)
    return float(np.exp(fit.x[0]))


def fit_cascade(cases, multiplier, *, targets=MANUSCRIPT_TARGETS):
    setup = {salt: case_channels(case) for salt, case in cases.items()}
    for salt, channel in setup.items():
        baseline = [channel((i,), order).scaled(multiplier)
                    for i, order in cases[salt].channels]
        np.testing.assert_allclose(total_rates(baseline),
                                   multiplier * cases[salt].rates.sum(axis=0), atol=1e-12)

    fixed = {salt: [channel(modes, 2, lower_only=True).scaled(multiplier)
                    for modes in LINEAR[:2]] for salt, channel in setup.items()}
    active = {salt: [channel(modes, 2) for modes in MIXED] for salt, channel in setup.items()}
    weight = fit_alternative(cases, fixed, active, targets=targets)
    return weight, {
        salt: fixed[salt] + [channel.scaled(weight) for channel in active[salt]]
        for salt in cases
    }
