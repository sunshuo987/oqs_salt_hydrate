"""Project local vibrational states and propagate their populations."""

from dataclasses import dataclass
from math import prod
from pathlib import Path
from typing import Callable

import numpy as np
import qutip as qt
from scipy.optimize import curve_fit

from .bath import crystal_spectra, projected_dos
from .config import (
    CM_TO_RAD_PER_PS, KB_CM_PER_K, ORDERS, SPECTRAL_STEP_CM, TEMPERATURE, metadata_path,
)
from .spectroscopy.hamiltonian import diagonalize_system, match_excited_states

BACKGROUND_LAMBDA_CM = 22.0
BACKGROUND_GAMMA_CM = 50.0


def beta_from_temperature_ps(T: float) -> float:
    return 1.0 / (T * KB_CM_PER_K * CM_TO_RAD_PER_PS)


def bose_occupation(omega: np.ndarray, beta: float) -> np.ndarray:
    omega = np.asarray(omega, dtype=np.float64)
    x = beta * omega
    out = np.empty_like(x)
    small = x < 1.0e-6
    xs = x[small]
    if xs.size > 0:
        out[small] = 1.0 / xs - 0.5 + xs / 12.0 - xs**3 / 720.0
    out[~small] = 1.0 / np.expm1(x[~small])
    return out


def drude_lorentz_gamma(lam: float, gamma_c: float, beta: float) -> Callable[[float], float]:
    def J(w_abs: float) -> float:
        return 0.0 if w_abs <= 0.0 else 2.0 * lam * gamma_c * w_abs / (w_abs**2 + gamma_c**2)
    def gamma(w: float) -> float:
        if lam == 0.0: return 0.0
        w = float(w)
        if abs(w) < 1.0e-14: return float(np.pi * 2.0 * lam / (beta * gamma_c))
        w_abs = abs(w)
        n = float(bose_occupation(np.array([w_abs], dtype=np.float64), beta)[0])
        return float(np.pi * J(w_abs) * (n + 1.0 if w > 0.0 else n))
    return gamma

def solve(harmonic, cubic, modes, quartic, spectra, operators, *,
          basis=8, temperature=200.0, duration=60.0, restore_background=False):
    """Propagate the five anharmonic eigenstates used in the manuscript."""
    states = [(1, 0, 0), (0, 1, 0), (2, 0, 0), (0, 0, 1)]
    energies, vectors, retained, coords, indices = diagonalize_system(
        harmonic[list(modes)] * CM_TO_RAD_PER_PS,
        cubic[np.ix_(modes, modes, modes)] * CM_TO_RAD_PER_PS,
        basis, {key: value * CM_TO_RAD_PER_PS for key, value in quartic.items()},
    )
    matches, _ = match_excited_states(vectors, retained, states)
    selected = np.r_[0, matches]
    level_energies = energies[selected]
    transform = vectors[:, selected]

    def project(operator):
        block = operator.full()[np.ix_(indices, indices)]
        return qt.Qobj(transform.conj().T @ block @ transform)

    dos_channels = [
        (project(prod(coords[mode] for mode in indices)), spectrum)
        for indices, spectrum in zip(operators, spectra, strict=True)
    ]
    background_channels = []
    if restore_background:
        beta = beta_from_temperature_ps(temperature)
        background = drude_lorentz_gamma(
            BACKGROUND_LAMBDA_CM * CM_TO_RAD_PER_PS,
            BACKGROUND_GAMMA_CM * CM_TO_RAD_PER_PS, beta,
        )
        background_channels = [(project(coord), background) for coord in coords]

    initial = len(states)
    projectors = [qt.ket2dm(qt.basis(len(selected), i)) for i in range(len(selected))]
    time = np.linspace(0, duration, int(np.ceil(duration / 0.002)) + 1)
    result = qt.brmesolve(
        qt.Qobj(np.diag(level_energies)), projectors[initial], time,
        dos_channels + background_channels, e_ops=projectors, sec_cutoff=0.1,
        options={"nsteps": 500000, "method": "adams", "rtol": 1e-7, "atol": 1e-9},
    )
    populations = np.asarray(result.expect).T

    def decay(t, amplitude, tau, offset):
        return amplitude * np.exp(-t / tau) + offset

    fit, _ = curve_fit(
        decay, time, populations[:, initial], p0=[1, 1, 0],
        bounds=([0, 1e-9, -np.inf], np.inf), maxfev=10000,
    )

    def rate(channels, target, gap):
        return float(sum(abs(op[target, initial])**2 * spectrum(gap)
                         for op, spectrum in channels))

    rates = {}
    for target, name in enumerate(("ground", "bend", "OD", "bend_overtone")):
        gap = level_energies[initial] - level_energies[target]
        rates[name] = {
            "gap_cm-1": float(gap / CM_TO_RAD_PER_PS),
            "crystal_dos_ps-1": rate(dos_channels, target, gap),
            "background_ps-1": rate(background_channels, target, gap),
        }
    return float(fit[1]), time, populations, rates


COORDINATES = ("bend", "OD", "OH")  # normal-coordinate indices in the force field
PHONON_ORDERS = (2, 3, 4)
# Each pair is an independent bath channel, with one common fitted scale.
ALL_CHANNELS = tuple((i, m) for m in PHONON_ORDERS for i in range(len(COORDINATES)))
RESTRICTED_CHANNELS = ((0, 2), (1, 2), (2, 3), (2, 4))
FIT_TIME_PS = np.linspace(0, 60, 1201)
STATES = ("ground", "bend", "OD", "bend_overtone", "OH")


@dataclass(frozen=True)
class BathCase:
    pdos_path: Path
    vpt2_directory: Path
    data: np.ndarray
    forcefield: tuple[np.ndarray, np.ndarray, dict[tuple[int, ...], float]]
    spectra: tuple[Callable[[float], float], ...]
    channels: tuple[tuple[int, int], ...]
    energies: np.ndarray
    equilibrium: np.ndarray
    rates: np.ndarray


def population_model(forcefield):
    """Project the bath operators onto the solver's five eigenstates."""
    harmonic, cubic, quartic = forcefield
    levels, vectors, retained, coordinates, indices = diagonalize_system(
        harmonic, cubic, 8, quartic,
    )
    excited, _ = match_excited_states(vectors, retained, [(1, 0, 0), (0, 1, 0), (2, 0, 0), (0, 0, 1)])
    selected = np.r_[0, excited]
    vectors = vectors[:, selected]
    gaps = (levels[selected][None, :] - levels[selected][:, None]) * CM_TO_RAD_PER_PS
    strengths = []
    for coordinate in coordinates:
        full = coordinate.full()[np.ix_(indices, indices)]
        strengths.append(abs(vectors.conj().T @ full @ vectors) ** 2)
    return gaps, np.array(strengths)


def build_case(pdos_path, vpt2_directory, forcefield, *, width, projection,
               normalization_window=None, channels=ALL_CHANNELS):
    """Construct the bath and transition matrices for one explicit set of inputs."""
    data = np.loadtxt(pdos_path)
    spectra = crystal_spectra(
        projected_dos(data, projection), TEMPERATURE, orders=ORDERS,
        broadening_cm=width, normalization_window_cm=normalization_window,
        grid_step_cm=SPECTRAL_STEP_CM,
    )
    gaps, strengths = population_model(forcefield)
    # Uncorrelated baths add squared matrix elements, without cross terms.
    rates = np.array([
        np.vectorize(spectra[m - 1])(gaps)
        * strengths[[i for i, order in channels if order == m]].sum(axis=0)
        for m in PHONON_ORDERS
    ])
    for index in range(len(STATES)):
        rates[:, index, index] = 0
    energies = gaps[0] / CM_TO_RAD_PER_PS
    equilibrium = np.exp(-energies / (TEMPERATURE * KB_CM_PER_K))
    equilibrium /= equilibrium.sum()
    return BathCase(
        pdos_path=pdos_path, vpt2_directory=vpt2_directory, data=data, forcefield=forcefield,
        spectra=spectra, channels=channels, energies=energies, equilibrium=equilibrium, rates=rates,
    )


def rate_matrix(case, parameters):
    return np.einsum("p,pij->ij", parameters, case.rates)


def population_trace(case, parameters, time):
    rates = rate_matrix(case, parameters)
    generator = rates - np.diag(rates.sum(axis=0))
    values, vectors = np.linalg.eig(generator)
    initial = np.eye(len(STATES))[:, -1]
    coefficients = np.linalg.solve(vectors, initial)
    return (vectors @ (coefficients[:, None] * np.exp(values[:, None] * time))).real.T


def lifetime_metrics(time, population, equilibrium):
    """Fit both populations independently, with and without endpoint constraints."""
    result = {}
    for index, prefix in ((0, "ground"), (-1, "oh")):
        y = population[:, index]

        def free(t, amplitude, tau, offset):
            return amplitude * np.exp(-t / tau) + offset

        free_fit, _ = curve_fit(free, time, y, p0=(y[0] - y[-1], 6, y[-1]),
                                bounds=([-1.5, 0.01, -0.2], [1.5, 100, 1.2]))

        def fixed(t, tau):
            return equilibrium[index] + (y[0] - equilibrium[index]) * np.exp(-t / tau)

        fixed_fit, _ = curve_fit(fixed, time, y, p0=(5,), bounds=(0.01, 100))
        result.update({
            f"{prefix}_t1_ps": float(free_fit[1]),
            f"{prefix}_fit_amplitude": float(free_fit[0]),
            f"{prefix}_fit_offset": float(free_fit[2]),
            f"{prefix}_t1_fixed_endpoints_ps": float(fixed_fit[0]),
            f"{prefix}_fixed_fit_max_error": float(np.max(abs(fixed(time, *fixed_fit) - y))),
        })
    result["ground_fraction_at_60_ps"] = float(population[-1, 0])
    result["peak_intermediate_fraction"] = float(np.max(population[:, 1:4].sum(axis=1)))
    result["max_population_difference_from_complement"] = float(
        np.max(abs(population[:, 0] - (1 - population[:, -1])))
    )
    return result


def full_solver(case, parameters):
    """Verify with the original QuTiP Bloch–Redfield solver."""
    harmonic, cubic, quartic = case.forcefield

    def channel(order, weight):
        spectrum = case.spectra[order - 1]
        # QuTiP recognizes the single argument named w as angular frequency.
        return lambda w: weight * spectrum(w)

    weights = dict(zip(PHONON_ORDERS, parameters, strict=True))
    active = [(i, m) for i, m in case.channels if weights[m] != 0]
    channels = [channel(m, weights[m]) for i, m in active]
    operators = [(i,) for i, m in active]
    t1, time, population, exit_rates = solve(
        harmonic, cubic, (0, 1, 2), quartic, channels, operators,
        temperature=TEMPERATURE,
    )
    np.testing.assert_allclose(population.sum(axis=1), 1, atol=1e-7)
    np.testing.assert_allclose(population, population_trace(case, parameters, time), atol=3e-7)
    metrics = lifetime_metrics(time, population, case.equilibrium)
    np.testing.assert_allclose(t1, metrics["oh_t1_ps"], atol=1e-5)
    rates = rate_matrix(case, parameters)
    flux = rates * case.equilibrium[None, :]
    np.testing.assert_allclose(flux, flux.T, atol=1e-12, rtol=1e-7)
    metrics.update(
        levels_cm_1=dict(zip(STATES, case.energies.tolist(), strict=True)),
        initial_oh_exit_rates=exit_rates,
        direct_ground_branch_fraction=float(rates[0, -1] / rates[:, -1].sum()),
        direct_ground_rates_ps_1=dict(zip(
            ("two", "three", "four"),
            (parameters * case.rates[:, 0, -1]).tolist(), strict=True)),
        transition_rates_ps_1=rates.tolist(),
        maximum_exit_rate_ps_1=float(rates.sum(axis=0).max()),
        equilibrium_ground_fraction=float(case.equilibrium[0]),
        pdos_path=metadata_path(case.pdos_path),
        vpt2_directory=metadata_path(case.vpt2_directory),
    )
    return time, population, metrics
