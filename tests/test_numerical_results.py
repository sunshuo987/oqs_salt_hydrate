"""Regression checks for numerical results and exported data."""

import json
import os
from pathlib import Path
import unittest

import numpy as np

from workflow import dynamics
from workflow.config import (
    CM_TO_RAD_PER_PS, EXPERIMENTAL_OH_CM_1, KB_CM_PER_K, MANUSCRIPT_MESH, MANUSCRIPT_PROJECTION,
    MANUSCRIPT_REFERENCE_WIDTH, MANUSCRIPT_TARGETS, ROOT, TEMPERATURE, dense_pdos_path,
)

RESULTS = Path(os.environ.get("HYDRATE_MANUSCRIPT_RESULTS", ROOT / "results"))
SALTS = ("Cl", "Br", "I")
EXPECTED = {
    "pbe0_three_pairs": ((5.20, 5.61, 6.68), (4.82, 5.93, 9.21), (4.93, 5.84, 7.01)),
    "b3lyp_d3bj_three_pairs": ((5.23, 5.58, 6.60), (4.74, 5.98, 10.74), (5.14, 5.67, 9.52)),
}


def read_result(relative_path):
    return json.loads((RESULTS / relative_path).read_text())


def reference_fit(rows, case=None):
    return next(row for row in rows
                if row["width"] == MANUSCRIPT_REFERENCE_WIDTH
                and (case is None or row["case"] == case))


class NumericalResults(unittest.TestCase):
    def test_nai_h7_assignment(self):
        from workflow.upstream.embedding import SITES, reconstruct
        from workflow.spectroscopy.force_field import hessian
        from workflow.config import native_cluster_directory

        self.assertEqual(SITES["I"], (7, 15, 16, (1, 1, 0)))
        cluster, _ = reconstruct("I")
        for method in EXPECTED:
            folder = native_cluster_directory(method, "I")
            xyz = np.loadtxt(folder / "opt.xyz", skiprows=2, usecols=(1, 2, 3))
            np.testing.assert_allclose(xyz[4:], cluster[4:], atol=1e-5)
            np.testing.assert_allclose(xyz[:4], cluster[:4], atol=0.12)
            masses = hessian(folder / "vpt2/vpt2.hess")[3]
            self.assertLess(masses[0], 1.1)
            self.assertTrue(np.all(masses[1:4] > 1.9))
            result = read_result(f"{method}/results.json")
            self.assertAlmostEqual(result["spectroscopy"]["I"]["oh_bond_angstrom"],
                                   np.linalg.norm(xyz[0] - xyz[4]))

    def test_each_coordinate_sees_each_spectrum(self):
        # In a harmonic system each fundamental probes just its own coordinate,
        # with |<0|q|1>|^2 = 1/2. Choose gaps with weight in all three spectra.
        frequencies = np.array([320., 530., 880.])
        field = (frequencies, np.zeros((3, 3, 3)), {})
        args = (dense_pdos_path("Cl", MANUSCRIPT_MESH), None, field)
        settings = dict(width=MANUSCRIPT_REFERENCE_WIDTH, projection=MANUSCRIPT_PROJECTION)
        full = dynamics.build_case(*args, **settings)
        restricted = dynamics.build_case(*args, **settings, channels=dynamics.RESTRICTED_CHANNELS)
        expected = np.array([[0.5 * spectrum(nu * CM_TO_RAD_PER_PS) for nu in frequencies]
                             for spectrum in full.spectra[1:]])
        self.assertTrue(np.all(expected > 0))
        fundamentals = [1, 2, 4]  # bend, OD, OH
        np.testing.assert_allclose(full.rates[:, 0, fundamentals], expected)
        np.testing.assert_allclose(restricted.rates[:, 0, fundamentals],
                                   expected * [[1, 1, 0], [0, 0, 1], [0, 0, 1]])

    def test_cascade_uses_one_multiplier(self):
        from workflow.cascade import case_channels, fit_cascade

        field = (np.array([320., 530., 880.]), np.zeros((3, 3, 3)), {})
        case = dynamics.build_case(dense_pdos_path("Cl", MANUSCRIPT_MESH), None, field,
                                   width=MANUSCRIPT_REFERENCE_WIDTH, projection=MANUSCRIPT_PROJECTION)
        factor, fitted = fit_cascade({"Cl": case}, targets={"Cl": MANUSCRIPT_TARGETS["Cl"]})
        channel = case_channels(case)
        modes = [(0,), (1,), (2, 0), (2, 1), (2, 0, 0)]
        for i, (indices, term) in enumerate(zip(modes, fitted["Cl"], strict=True)):
            raw = channel(indices, 2, lower_only=i < 2)
            self.assertGreater(raw.rates.sum(), 0)
            np.testing.assert_allclose(term.rates, factor * raw.rates)

    def test_coupling_sensitivity(self):
        for method, previous in zip(EXPECTED, ((5.20, 5.61, 6.67), (5.22, 5.58, 6.62)), strict=True):
            with self.subTest(method=method):
                full = reference_fit(read_result(f"{method}/results.json")["fits"])
                restricted = read_result(f"{method}/sensitivity.json")["restricted_couplings"]
                self.assertEqual(tuple(round(restricted["materials"][s]["oh_t1_ps"], 2)
                                       for s in SALTS), previous)
                for fit, count in ((full, 9), (restricted, 4)):
                    self.assertEqual(len(fit["channels"]), count)
                    self.assertEqual(len(set(fit["parameters"])), 1)
                    for entry in fit["materials"].values():
                        self.assertEqual(entry["qutip_validation"], "passed")
                        self.assertAlmostEqual(sum(entry["direct_ground_rates_ps_1"].values()),
                                               entry["initial_oh_exit_rates"]["ground"]["crystal_dos_ps-1"])

    def test_reference_ablation_and_cascade(self):
        self.assertEqual(MANUSCRIPT_TARGETS, {"Cl": 5.1, "Br": 5.7})
        for method, expected in EXPECTED.items():
            with self.subTest(method=method):
                result = read_result(f"{method}/results.json")
                self.assertEqual(result["targets_ps"], MANUSCRIPT_TARGETS)
                self.assertEqual(result["dos_normalization"], "full positive band")
                full = reference_fit(result["fits"])["materials"]
                ablations = read_result(f"{method}/four_phonon_ablation/results.json")
                for fit in ablations:
                    self.assertEqual(len(fit["channels"]), 6)
                    self.assertEqual({pair["order"] for pair in fit["channels"]}, {2, 3})
                    self.assertEqual(fit["parameters"][-1], 0)
                ablation = reference_fit(ablations, "refit_shared_multiplier")["materials"]
                cascade = read_result(f"{method}/cascade.json")[str(MANUSCRIPT_REFERENCE_WIDTH)]["salts"]
                for entries, values in zip((full, ablation, cascade), expected, strict=True):
                    self.assertEqual(tuple(round(entries[s]["oh_t1_ps"], 2) for s in SALTS), values)
                    for salt in SALTS:
                        entry = entries[salt]
                        energy = np.array(list(full[salt]["levels_cm_1"].values()))
                        equilibrium = np.exp(-energy / (KB_CM_PER_K * TEMPERATURE))
                        rates = np.array(entry.get("transition_rates_ps_1",
                                                   entry.get("transition_rates_ps_1_target_by_source")))
                        flux = rates * equilibrium[np.newaxis, :]
                        np.testing.assert_allclose(flux, flux.T, atol=1e-12, rtol=1e-7)
                half_times = [fit["I"]["ground_half_recovery_ps"]
                              for fit in (full, ablation, cascade)]
                expected_half = {"pbe0_three_pairs": (4.71, 6.44, 15.83),
                                 "b3lyp_d3bj_three_pairs": (4.67, 7.53, 19.98)}
                np.testing.assert_allclose(half_times, expected_half[method], atol=0.005)

    def test_sensitivity_includes_each_projected_dos(self):
        for method in EXPECTED:
            with self.subTest(method=method):
                analysis = read_result(f"{method}/sensitivity.json")
                self.assertEqual(set(analysis["projections"]), {"D", "O", "D+O", "total"})
                for windows in analysis["projections"].values():
                    self.assertEqual(set(windows), {"0–700 cm⁻¹", "full positive band"})
                    for scenario in windows.values():
                        self.assertAlmostEqual(sum(scenario["iodide_direct_channel_fractions"].values()), 1)
                self.assertNotEqual(analysis["projections"]["D+O"], analysis["projections"]["O"])
                water = analysis["projections"]["D+O"]
                self.assertEqual(round(water["full positive band"]["iodide_t1_ps"], 2), EXPECTED[method][0][2])
                self.assertLess(water["full positive band"]["iodide_direct_channel_fractions"]["four"],
                                water["0–700 cm⁻¹"]["iodide_direct_channel_fractions"]["four"])
                self.assertEqual(len(analysis["calibration"]), 9)
                central = next(row for row in analysis["calibration"]
                               if row["targets_ps"] == MANUSCRIPT_TARGETS)
                self.assertAlmostEqual(central["iodide_t1_ps"]["reference"],
                                       EXPECTED[method][0][2], delta=0.005)

    def test_experimental_absorption_comparison(self):
        benchmarks = {"Cl": 3426, "Br": 3430, "I": 3452}
        self.assertEqual(EXPERIMENTAL_OH_CM_1, benchmarks)
        for method, expected_rmse in zip(EXPECTED, (8.68, 25.02), strict=True):
            with self.subTest(method=method):
                result = read_result(f"{method}/results.json")
                self.assertEqual(result["experimental_oh_cm_1"], benchmarks)
                errors = [result["spectroscopy"][salt]["fundamental_cm"] - benchmarks[salt]
                          for salt in SALTS]
                np.testing.assert_allclose(list(result["oh_frequency_errors_cm_1"].values()), errors)
                self.assertAlmostEqual(result["rmse_all_salts_cm"], np.sqrt(np.mean(np.square(errors))))
                self.assertEqual(round(result["rmse_all_salts_cm"], 2), expected_rmse)

    def test_csv_exports(self):
        from workflow.tables import export_tables
        export_tables(RESULTS, check_only=True)

    def test_portable_input_paths(self):
        for method in EXPECTED:
            for fit in read_result(f"{method}/results.json")["fits"]:
                for entry in fit["materials"].values():
                    for key in ("pdos_path", "vpt2_directory"):
                        path = Path(entry[key])
                        self.assertFalse(path.is_absolute())
                        self.assertTrue((ROOT / path).exists(), path)

    def test_replot_spectral_columns(self):
        from workflow.plotting.figures import read_spectral_data
        folder = RESULTS / next(iter(EXPECTED)) / f"width_{MANUSCRIPT_REFERENCE_WIDTH}" / "spectral_gaps"
        if not folder.exists():
            self.skipTest("Generate the spectral traces with workflow.reproduce first")
        grid, curves, _ = read_spectral_data(folder)
        for salt in SALTS:
            data = np.loadtxt(folder / f"Na{salt}-spectra.csv", delimiter=",", skiprows=1)
            np.testing.assert_array_equal(grid, data[:, 0])
            np.testing.assert_array_equal(curves[salt][0], data[:, 6])
            np.testing.assert_array_equal(curves[salt][1:], data[:, -3:].T)

    def test_local_bath_controls(self):
        for method in EXPECTED:
            control = read_result(f"{method}/local_bath.json")
            for order, expected in zip(("4", "3"), EXPECTED[method][:2]):
                self.assertEqual(tuple(round(control["baseline"][order]["oh_t1_ps"][s], 2)
                                       for s in SALTS), expected)
                for case in control.values():
                    times = case[order]["oh_t1_ps"]
                    self.assertGreater(times["I"], max(times["Cl"], times["Br"]))


if __name__ == "__main__":
    unittest.main()
