"""Supplement Table 5. Refit each control with the same two calibration targets."""
from dataclasses import replace
import numpy as np
from . import dynamics as d
from .analysis import fit_shared_multiplier
from .config import MATERIALS, TEMPERATURE, KB_CM_PER_K, CM_TO_RAD_PER_PS, EXPERIMENTAL_OH_CM_1


def scenario(local, bath, oh_band=None):
    levels = local.energies.copy()
    if oh_band is not None:
        levels[-1] = oh_band
    eq = np.exp(-levels / (TEMPERATURE * KB_CM_PER_K))
    _, strengths = d.population_model(local.forcefield)
    gaps = (levels[None, :] - levels[:, None]) * CM_TO_RAD_PER_PS
    rates = np.array([
        np.vectorize(bath.spectra[m - 1])(gaps) * strengths.sum(axis=0)
        for m in d.PHONON_ORDERS
    ])
    for matrix in rates:
        np.fill_diagonal(matrix, 0)
        np.testing.assert_allclose(matrix * eq, (matrix * eq).T, atol=1e-14)
    return replace(local, rates=rates, equilibrium=eq / eq.sum(), energies=levels,
                   spectra=bath.spectra, data=bath.data, pdos_path=bath.pdos_path)


def compare(cases):
    results = {}
    for test in ("baseline", "observed OH", "Cl bath", "Cl local"):
        trials = {}
        for s in MATERIALS:
            trials[s] = scenario(
                cases["Cl" if test == "Cl local" else s],
                cases["Cl" if test == "Cl bath" else s],
                EXPERIMENTAL_OH_CM_1[s] if test == "observed OH" else None,
            )
            if test == "baseline":
                np.testing.assert_allclose(trials[s].rates, cases[s].rates, atol=1e-14)
        for four in (True, False):
            scale, weights, _ = fit_shared_multiplier(trials, include_four=four)
            times = []
            for case in trials.values():
                pops = d.population_trace(case, weights, d.FIT_TIME_PS)
                metrics = d.lifetime_metrics(d.FIT_TIME_PS, pops, case.equilibrium)
                times.append(metrics["oh_t1_ps"])
            results.setdefault(test, {})[4 if four else 3] = dict(
                multiplier=scale, oh_t1_ps=dict(zip(MATERIALS, times, strict=True)))
    return results
