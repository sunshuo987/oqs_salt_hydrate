"""Compute spectra, relaxation dynamics, figures and tables from stored inputs."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import dynamics as model
from .local_bath import compare
from .analysis import evaluate_sensitivity, fit_shared_multiplier, ground_half_recovery
from .bath import phonon_band_breakdown
from .cascade import fit_cascade, metrics as cascade_metrics
from .config import (
    CHECK_MESH, EXPERIMENTAL_OH_CM_1, HAMILTONIANS, MANUSCRIPT_MESH, MANUSCRIPT_PROJECTION,
    MANUSCRIPT_REFERENCE_WIDTH, MANUSCRIPT_TARGETS, MANUSCRIPT_WIDTHS, MATERIALS,
    ROOT, dense_pdos_path, native_cluster_directory,
)
from .plotting.cascade_flow import plot_flow
from .plotting.figures import plot_cascade, render_figures
from .spectroscopy.isotopic_transformation import (
    cluster_spectroscopy, vacuum_spectroscopy,
)

REFERENCE_WIDTH = MANUSCRIPT_REFERENCE_WIDTH
DEFAULT_OUTPUT = ROOT


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + '\n')


def save_traces(path, traces):
    path.mkdir(parents=True, exist_ok=True)
    for salt, (time, population, _) in traces.items():
        np.savetxt(path / f"Na{salt}-populations.csv", np.column_stack((time, population)),
                   delimiter=",", header="time_ps," + ",".join(model.STATES), comments="")


def evaluate(cases, held_cases, parameters, width, name, destination):
    traces = {salt: model.full_solver(case, parameters) for salt, case in cases.items()}
    materials = {salt: trace[2] for salt, trace in traces.items()}
    for salt, (time, population, metrics) in traces.items():
        metrics["qutip_validation"] = "passed"
        metrics["ground_half_recovery_ps"] = ground_half_recovery(
            time, population, cases[salt].equilibrium)
    for salt, case in held_cases.items():
        materials[salt]["mesh20_oh_t1_ps"] = model.full_solver(case, parameters)[2]["oh_t1_ps"]
    if destination:
        save_traces(destination, traces)
    weights = dict(zip(model.PHONON_ORDERS, parameters, strict=True))
    channels = [dict(coordinate=model.COORDINATES[i], order=m)
                for i, m in next(iter(cases.values())).channels if weights[m] != 0]
    record = dict(width=width, case=name, parameters=parameters.tolist(),
                  channels=channels, materials=materials)
    return record


def build_cases(candidate, fields, mesh, width, *, channels=model.ALL_CHANNELS):
    return {
        salt: model.build_case(
            dense_pdos_path(salt, mesh), native_cluster_directory(candidate, salt) / "vpt2",
            field, width=width, projection=MANUSCRIPT_PROJECTION, channels=channels,
        )
        for salt, field in fields.items()
    }


def reproduce(destination, figure_dir):
    """Write the manuscript and supplement numerical results and figures."""
    figure_dir.mkdir(parents=True, exist_ok=True)
    vacuum, diagnostics = vacuum_spectroscopy()
    save_json(destination / "vacuum.json", vacuum)
    save_json(destination / "vacuum_diagnostics.json", diagnostics)
    for candidate in HAMILTONIANS:
        folder = destination / candidate
        records, fields = {}, {}
        for salt in MATERIALS:
            records[salt], fields[salt] = cluster_spectroscopy(candidate, salt)
        errors = {salt: records[salt]["fundamental_cm"] - target
                  for salt, target in EXPERIMENTAL_OH_CM_1.items()}
        calibration_errors = [errors[salt] for salt in MANUSCRIPT_TARGETS]
        result = dict(
            model=candidate, targets_ps=MANUSCRIPT_TARGETS, spectroscopy=records,
            dos_normalization="full positive band",
            rmse_cm=float(np.sqrt(np.mean(np.square(calibration_errors)))),
            experimental_oh_cm_1=EXPERIMENTAL_OH_CM_1, oh_frequency_errors_cm_1=errors,
            rmse_all_salts_cm=float(np.sqrt(np.mean(np.square(list(errors.values()))))),
            fits=[],
        )
        ablations = []
        cascade = {}
        for width in MANUSCRIPT_WIDTHS:
            cases = build_cases(candidate, fields, MANUSCRIPT_MESH, width)
            held_cases = build_cases(candidate, fields, CHECK_MESH, width)
            multiplier, parameters, _ = fit_shared_multiplier(cases)
            _, refitted, _ = fit_shared_multiplier(cases, include_four=False)
            width_dir = folder / f"width_{width}"
            ablation_dir = folder / "four_phonon_ablation" / f"width_{width}"
            reference_width = width == REFERENCE_WIDTH
            full = evaluate(
                cases, held_cases, parameters, width, "full",
                width_dir if reference_width else None,
            )
            result["fits"].append(full)
            for label, weights in (("fixed_shared_multiplier", np.r_[parameters[:2], 0]),
                                   ("refit_shared_multiplier", refitted)):
                record = evaluate(
                    cases, held_cases, weights, width, label,
                    ablation_dir / label if reference_width else None,
                )
                ablations.append(record)
            if reference_width:
                reference_cases, reference_multiplier = cases, multiplier
                result["phonon_band_breakdown"] = {
                    salt: phonon_band_breakdown(
                        case.data, case.spectra, case.energies[-1], width=width,
                        projection=MANUSCRIPT_PROJECTION,
                    )
                    for salt, case in cases.items()
                }
                save_json(folder / "local_bath.json", compare(cases))
                sensitivity = evaluate_sensitivity(cases, width)
                restricted = build_cases(candidate, fields, MANUSCRIPT_MESH, width,
                                         channels=model.RESTRICTED_CHANNELS)
                _, restricted_weights, _ = fit_shared_multiplier(restricted)
                sensitivity["restricted_couplings"] = evaluate(
                    restricted, {}, restricted_weights, width, "restricted_couplings", None,
                )
                save_json(folder / "sensitivity.json", sensitivity)
                if candidate == HAMILTONIANS[0]:
                    render_figures(figure_dir, cases, parameters, width_dir)
            print(f"{candidate}: width {width:g} complete", flush=True)

        cases_12 = build_cases(candidate, fields, MANUSCRIPT_MESH, 12)
        multiplier_12, _, _ = fit_shared_multiplier(cases_12)
        for width, cases, multiplier in (
            (12, cases_12, multiplier_12),
            (REFERENCE_WIDTH, reference_cases, reference_multiplier),
        ):
            weight, channels = fit_cascade(cases, multiplier)
            traces = {salt: cascade_metrics(case, channels[salt]) for salt, case in cases.items()}
            cascade[width] = dict(fitted_scale=weight,
                                  salts={salt: trace[2] for salt, trace in traces.items()})
            if width == REFERENCE_WIDTH and candidate == HAMILTONIANS[0]:
                cascade_dir = folder / "cascade_width_20"
                cascade_dir.mkdir(exist_ok=True)
                plot = plot_cascade(traces, cascade_dir)
                plot.savefig(figure_dir / "figS02_two_phonon_cascade.pdf")
        save_json(folder / "results.json", result)
        save_json(folder / "four_phonon_ablation/results.json", ablations)
        save_json(folder / "cascade.json", cascade)
    plot_flow(destination, figure_dir / "figS01_cascade_flow.pdf")


def build_pdf(paper):
    """Keep auxiliary TeX files out of the manuscript directory."""
    with TemporaryDirectory() as build:
        for stem in ("main", "supplement"):
            subprocess.run(["latexmk", "-pdf", "-halt-on-error", "-interaction=nonstopmode",
                            f"-outdir={build}", stem + ".tex"], cwd=paper, check=True)
            shutil.copyfile(Path(build) / (stem + ".pdf"), paper / (stem + ".pdf"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="Project root or a separate directory for an isolated reproduction")
    parser.add_argument("--pdf", action="store_true", help="Compile both papers with latexmk")
    args = parser.parse_args()
    root = args.output.resolve()
    paper = root / "manuscript"
    if args.pdf:
        sources = [ROOT / "manuscript" / name for name in ("main.tex", "supplement.tex", "ref.bib")]
        missing = [source.name for source in sources if not source.is_file()]
        if missing:
            parser.error("--pdf requires local manuscript files: " + ", ".join(missing))
    if args.pdf and root != ROOT:
        paper.mkdir(parents=True, exist_ok=True)
        for source in sources:
            shutil.copyfile(source, paper / source.name)
    results = root / "results"
    reproduce(results, results / "figures")
    from .tables import export_tables
    export_tables(results, paper if args.pdf else None)
    if args.pdf:
        shutil.copytree(results / "figures", paper / "figs", dirs_exist_ok=True)
        build_pdf(paper)


if __name__ == "__main__":
    main()
