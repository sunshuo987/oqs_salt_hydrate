"""Calibration and sensitivity calculations for the manuscript."""

from itertools import product

import numpy as np
from scipy.optimize import least_squares

from . import dynamics as model
from .cascade import fit_cascade, oh_lifetime, population_trace, total_rates
from .config import (
    MANUSCRIPT_LIFETIME_HALF_WIDTH_PS, MANUSCRIPT_PROJECTION, MANUSCRIPT_TARGETS,
    LOW_FREQUENCY_NORMALIZATION_WINDOW,
)
from .dynamics import FIT_TIME_PS


def fit_shared_multiplier(cases, *, include_four=True, targets=MANUSCRIPT_TARGETS):
    """Fit the NaCl and NaBr lifetime centers with one positive scale."""
    active_orders = np.array([1.0, 1.0, float(include_four)])

    def residuals(log_multiplier):
        weights = np.exp(log_multiplier[0]) * active_orders
        errors = []
        for salt, target in targets.items():
            case = cases[salt]
            population = model.population_trace(case, weights, FIT_TIME_PS)
            metrics = model.lifetime_metrics(FIT_TIME_PS, population, case.equilibrium)
            errors.append(metrics["oh_t1_ps"] - target)
        return errors

    fit = least_squares(residuals, np.log([80.0]), bounds=(np.log(0.01), np.log(1e6)))
    if not fit.success:
        raise RuntimeError(f"Shared multiplier fit failed: {fit.message}")
    multiplier = float(np.exp(fit.x[0]))
    return multiplier, multiplier * active_orders, fit.fun.tolist()


def ground_half_recovery(time, population, equilibrium):
    """Interpolate the first crossing of half the equilibrium ground population."""
    threshold = equilibrium[0] / 2
    crossing = np.flatnonzero(population[:, 0] >= threshold)
    if not crossing.size:
        return None
    j = crossing[0]
    return float(np.interp(threshold, population[max(0, j - 1):j + 1, 0],
                           time[max(0, j - 1):j + 1]))


def evaluate_sensitivity(cases, width):
    projection_results = {}
    normalizations = {
        "full positive band": None,
        "0–700 cm⁻¹": LOW_FREQUENCY_NORMALIZATION_WINDOW,
    }
    for projection, normalization in product(("D", "O", MANUSCRIPT_PROJECTION, "total"), normalizations):
        window = normalizations[normalization]
        if projection == MANUSCRIPT_PROJECTION and window is None:
            trial = cases
        else:
            trial = {
                salt: model.build_case(
                    case.pdos_path, case.vpt2_directory, case.forcefield,
                    width=width, projection=projection, normalization_window=window,
                )
                for salt, case in cases.items()
            }
        scale, weights, residuals = fit_shared_multiplier(trial)
        iodide = trial["I"]
        populations = model.population_trace(iodide, weights, FIT_TIME_PS)
        rates = weights * iodide.rates[:, 0, -1]
        projection_results.setdefault(projection, {})[normalization] = dict(
            multiplier=scale,
            residuals_ps=dict(zip(MANUSCRIPT_TARGETS, residuals, strict=True)),
            iodide_t1_ps=oh_lifetime(populations),
            iodide_direct_channel_fractions=dict(zip(("two", "three", "four"),
                                                     (rates / rates.sum()).tolist(), strict=True)),
            iodide_peak_intermediate_fraction=float(populations[:, 1:-1].sum(axis=1).max()),
        )

    calibration_results = []
    half_width = MANUSCRIPT_LIFETIME_HALF_WIDTH_PS
    for offsets in product((-half_width, 0, half_width), repeat=len(MANUSCRIPT_TARGETS)):
        targets = {salt: round(center + offset, 8)
                   for (salt, center), offset in zip(MANUSCRIPT_TARGETS.items(), offsets, strict=True)}
        iodide = cases["I"]
        lifetimes = {}
        for name, include_four in (("reference", True), ("refit_without_four", False)):
            scale, weights, _ = fit_shared_multiplier(cases, include_four=include_four, targets=targets)
            if include_four:
                reference_multiplier = scale
            lifetimes[name] = oh_lifetime(model.population_trace(iodide, weights, FIT_TIME_PS))
        _, channels = fit_cascade(cases, reference_multiplier, targets=targets)
        cascade = population_trace(total_rates(channels["I"]), iodide.equilibrium)
        lifetimes["two_phonon_cascade"] = oh_lifetime(cascade)
        calibration_results.append(dict(targets_ps=targets, iodide_t1_ps=lifetimes))
    return dict(projections=projection_results, calibration=calibration_results)
