"""Export seven CSV tables from the numerical results."""
import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
import re

from .config import (
    EXPERIMENTAL_OH_CM_1, HAMILTONIANS, MANUSCRIPT_LIFETIME_HALF_WIDTH_PS,
    MANUSCRIPT_REFERENCE_WIDTH, MANUSCRIPT_TARGETS, MATERIALS, ROOT,
)

WIDTH = MANUSCRIPT_REFERENCE_WIDTH
SALTS = ["Na" + salt for salt in MATERIALS]
METHODS = ("PBE0", "B3LYP")
# Number of trailing columns compared with each LaTeX data row.
TABLES = {
    "01_spectroscopy": ("tab:vpt2-result", 4, ["method", "quantity", *SALTS, "vacuum"]),
    "02_lifetimes": ("tab:multiphonon-lifetimes", 3, ["method", "orders", "quantity", *SALTS]),
    "S01_populations": ("tab:models", 3, ["method", "model", "salt", "OH_ps", "half_ps", "peak_pct"]),
    "S02_calibration": ("tab:calibration", 3, ["method", "reference_ps", "no_four_ps", "cascade_ps"]),
    "S03_couplings": ("tab:couplings", 4, ["method", "channels", "C", *SALTS]),
    "S04_projections": ("tab:projections", 6, ["method", "projection", "normalization",
        "Cl_residual_ps", "Br_residual_ps", "I_ps", "three_pct", "four_pct", "peak_pct"]),
    "S05_local_bath": ("tab:local-bath", 4, ["control", "PBE0_234_ps", "PBE0_23_ps",
                                            "B3LYP_234_ps", "B3LYP_23_ps"]),
}


def energy(value):
    # Table I was rounded from the previous one-decimal version.
    return str(Decimal(f"{value:.1f}").quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def residual(x):
    return "0.0" if round(x, 1) == 0 else f"{x:+.1f}"


def rows_for_tables(results):
    def read(path):
        return json.loads((results / path).read_text())

    vacuum = read("vacuum.json")
    rows = {name: [] for name in TABLES}
    levels, lifetimes, populations, calibration, couplings, projections, local = rows.values()
    levels.append(["Experiment", "OH_cm-1", *map(str, EXPERIMENTAL_OH_CM_1.values()), "~3707"])
    error = MANUSCRIPT_LIFETIME_HALF_WIDTH_PS
    lifetimes.append(["Experiment", "-", "OH_ps",
                      *(f"{v:.1f}±{error:g}" for v in MANUSCRIPT_TARGETS.values()), "---"])
    comparisons = []
    for folder, method, gas in zip(HAMILTONIANS, METHODS, ("pbe0", "diffuse"), strict=True):
        base = Path(folder)
        result = read(base / "results.json")
        full = next(f for f in result["fits"] if f["width"] == WIDTH)
        reduced = next(f for f in read(base / "four_phonon_ablation/results.json")
                       if f["width"] == WIDTH and f["case"] == "refit_shared_multiplier")
        cascade = read(base / "cascade.json")[str(WIDTH)]["salts"]
        sensitivity = read(base / "sensitivity.json")
        comparisons.append(read(base / "local_bath.json"))
        geom = [result["spectroscopy"][s] for s in MATERIALS] + [vacuum[gas]]
        for key, digits in (("oh_bond_angstrom", 3), ("hod_angle_deg", 1)):
            levels.append([method, key, *(f"{v[key]:.{digits}f}" for v in geom)])
        states = [full["materials"][s] for s in MATERIALS] + [vacuum[gas]]
        for key in ("OH", "bend_overtone", "OD", "bend"):
            levels.append([method, key + "_cm-1", *(energy(v["levels_cm_1"][key]) for v in states)])
        for order, fit in (("2,3,4", full), ("2,3", reduced)):
            for key in ("oh_t1_ps", "ground_t1_ps"):
                lifetimes.append([method, order, key, *(f"{fit['materials'][s][key]:.1f}" for s in MATERIALS)])
        for label, model in (("reference", full["materials"]), ("no_four", reduced["materials"]),
                             ("cascade", cascade)):
            for salt in MATERIALS:
                v = model[salt]
                peak = v["peak_combined_intermediate_fraction" if label == "cascade" else "peak_intermediate_fraction"]
                populations.append([method, label, "Na" + salt, f"{v['oh_t1_ps']:.1f}",
                                    f"{v['ground_half_recovery_ps']:.1f}", f"{100 * peak:.2f}"])
        bounds = [method]
        for name in ("reference", "refit_without_four", "two_phonon_cascade"):
            values = [v["iodide_t1_ps"][name] for v in sensitivity["calibration"]]
            bounds.append(f"{min(values):.1f}--{max(values):.1f}")
        calibration.append(bounds)
        for fit in (full, sensitivity["restricted_couplings"]):
            couplings.append([method, len(fit["channels"]), f"{fit['parameters'][0]:.2f}",
                              *(f"{fit['materials'][s]['oh_t1_ps']:.1f}" for s in MATERIALS)])
        for projection in ("D", "O", "D+O", "total"):
            for window, v in sensitivity["projections"][projection].items():
                frac = v["iodide_direct_channel_fractions"]
                projections.append([method, projection, window,
                    *(residual(v["residuals_ps"][s]) for s in ("Cl", "Br")),
                    f"{v['iodide_t1_ps']:.1f}", f"{100*frac['three']:.1f}",
                    f"{100*frac['four']:.1f}", f"{100*v['iodide_peak_intermediate_fraction']:.2f}"])
    for name in ("baseline", "Cl bath", "Cl local", "observed OH"):
        local.append([name, *(f"{m[name][order]['oh_t1_ps']['I']:.1f}"
                              for m in comparisons for order in ("4", "3"))])
    return rows


def export_tables(results, paper=None, *, check_only=False):
    """Write or verify CSVs. Optionally compare to local typeset tables."""
    folder = results / "tables"
    if not check_only:
        folder.mkdir(exist_ok=True)
    for name, rows in rows_for_tables(results).items():
        label, count, header = TABLES[name]
        if paper is not None:
            source = paper / ("supplement.tex" if name.startswith("S") else "main.tex")
            body = source.read_text().split(r"\label{" + label + "}")[1].split(r"\bottomrule")[0]
            printed = []
            for line in body.splitlines():
                if "&" not in line or r"\\" not in line:
                    continue
                cells = [v.strip().replace("$", "").replace(r"\pm", "±").replace(r"\sim", "~")
                         for v in line.split(r"\\")[0].split("&")]
                if len(cells) >= count and re.fullmatch(r"[+-]?\d+(\.\d+)?(±\d+|--\d+\.\d+)?", cells[-count]):
                    printed.append(cells[-count:])
            expected = [row[-count:] for row in rows]
            if printed != expected:
                raise ValueError(f"{label} differs from calculation. Printed {printed}, computed {expected}")
        path = folder / f"table{name}.csv"
        if check_only:
            with path.open(newline="") as stream:
                if list(csv.reader(stream)) != [header, *[list(map(str, r)) for r in rows]]:
                    raise ValueError(f"Stale table export {path}")
        else:
            with path.open("w", newline="") as stream:
                csv.writer(stream, lineterminator="\n").writerows([header, *rows])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    export_tables(args.output / "results")
