"""Export numerical figure data and render the manuscript and supplement plots."""

import csv
from itertools import combinations
import shutil

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.lines import Line2D
from matplotlib import pyplot as plt

from .. import dynamics as model
from ..bath import THZ_TO_CM, dos_area
from ..config import (
    CM_TO_RAD_PER_PS, KB_CM_PER_K, DATA, ORDERS, TEMPERATURE,
)
from ..dynamics import STATES
from .clusters import plot_clusters
from .all_sites import draw as plot_all_sites
from .oscillator_sites import draw as plot_sites
from .experimental_comparison import plot as plot_esa
from .palette import HALIDES


def plot_cascade(traces, destination):
    """Show all retained state populations on one axis per salt."""
    labels = ("Ground", "Bend-like", "O–D-like", "Bend overtone-like", "O–H-like")
    colors = ("#0072B2", "#008060", "#AA4499", "#6677AA", "#C04B00")
    figure = Figure(figsize=(3.7 * len(traces), 3.85), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, len(traces), sharey=True, squeeze=False)[0]
    for axis, (salt, (time, population, metrics)) in zip(axes, traces.items(), strict=True):
        for values, label, color in zip(population.T, labels, colors, strict=True):
            axis.plot(time, 100 * values, label=label, color=color, linewidth=1.6)
        axis.set(xlabel="Time (ps)", xlim=(time[0], time[-1]))
        panel = {"Cl": "a", "Br": "b", "I": "c"}[salt]
        axis.text(.09, .95, f"({panel})  Na{salt}", transform=axis.transAxes,
                  va="top", fontsize=13, weight="bold", color="black")
        axis.text(.09, .84, f"$T_1$ = {metrics['oh_t1_ps']:.1f} ps", transform=axis.transAxes,
                  va="top", fontsize=12, color="black")
        axis.grid(axis="y", alpha=0.2)
        if destination is not None:
            np.savetxt(destination / f"Na{salt}-populations.csv", np.column_stack((time, population)),
                       delimiter=",", header="time_ps," + ",".join(STATES), comments="")
    axes[0].set_ylim(0, 100)
    axes[0].set_yticks(range(0, 101, 20))
    axes[0].set_ylabel("Population (%)")
    handles, legend_labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, legend_labels, loc="outside lower center", ncols=5, frameon=False)
    return figure


def write_spectral_data(destination, cases, parameters):
    destination.mkdir(parents=True, exist_ok=True)
    scales = np.r_[1., parameters]
    x = np.arange(0., 11001.)
    omega = x * CM_TO_RAD_PER_PS
    plotted = {}
    rows = []
    for salt, case in cases.items():
        energies = case.energies
        rates = model.rate_matrix(case, parameters)
        spectra = np.array([[spectrum(w) for w in omega] for spectrum in case.spectra])
        scaled = spectra * scales[:, None]
        plotted[salt] = scaled
        raw = case.data
        raw_x = raw[:, 0] * THZ_TO_CM
        area = dos_area(raw_x, raw[:, 1] + raw[:, 2])
        d, o = [np.interp(x, raw_x, raw[:, k] / area, left=0., right=0.) for k in (1, 2)]
        total = raw[:, 1:].sum(axis=1)
        total = np.interp(x, raw_x, total / dos_area(raw_x, total), left=0, right=0)
        j1 = spectra[0] * (-np.expm1(-x / (TEMPERATURE * KB_CM_PER_K)))
        for a, b in combinations(range(len(energies)), 2):
            lower, upper = sorted((a, b), key=lambda index: energies[index])
            gap = float(energies[upper] - energies[lower])
            values = np.array([spectrum(gap * CM_TO_RAD_PER_PS) for spectrum in case.spectra])
            weighted = values * scales
            row = {
                "salt": salt, "upper_state": STATES[upper], "lower_state": STATES[lower],
                "gap_cm-1": gap,
            }
            row.update({f"S{n}_unscaled": float(value) for n, value in zip(ORDERS, values, strict=True)})
            row.update({f"C{n}S{n}_ps-1": float(weighted[n - 1]) for n in ORDERS[1:]})
            row.update({
                f"order_{n}_transition_rate_ps-1": float(parameters[n - 2] * case.rates[n - 2, lower, upper])
                for n in ORDERS[1:]
            })
            row["total_transition_rate_ps-1"] = float(rates[lower, upper])
            rows.append(row)
        np.savetxt(
            destination / f"Na{salt}-spectra.csv",
            np.column_stack((x, d, o, d + o, total, j1, spectra.T, scaled[1:].T)),
            delimiter=",", comments="",
            header=("wavenumber_cm-1,D_DOS,O_DOS,DplusO_DOS,total_DOS_separately_normalized,"
                    "J1_bose_corrected,S1,S2,S3,S4,C2S2_ps-1,C3S3_ps-1,C4S4_ps-1"),
        )
    with (destination / "all-transition-gap-intensities.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    return x, plotted, rows


def read_spectral_data(folder):
    """Read the exact numerical columns plotted in Fig. 6."""
    with (folder / "all-transition-gap-intensities.csv").open() as stream:
        rows = [{k: v if k in ("salt", "upper_state", "lower_state") else float(v)
                 for k, v in row.items()} for row in csv.DictReader(stream)]
    data = {}
    for salt in HALIDES:
        with (folder / f"Na{salt}-spectra.csv").open() as stream:
            header = next(csv.reader(stream))
            fields = ["wavenumber_cm-1", "S1", "C2S2_ps-1", "C3S3_ps-1", "C4S4_ps-1"]
            grid, *curves = np.loadtxt(stream, delimiter=",", usecols=[header.index(f) for f in fields]).T
        if data:
            np.testing.assert_array_equal(grid, x)
        x = grid
        data[salt] = np.asarray(curves)
    return x, data, rows


def render_figures(figdir, cases, parameters, full_dir):
    """Build the six figures cited in main.tex, preserving supplied artwork."""
    figdir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(DATA / "artwork/water_overview.jpeg", figdir / "fig01_water_overview.jpeg")
    plot_sites(figdir / "fig02_oscillator_sites.pdf")
    plot_all_sites(figdir / "figS03_hydrogen_sites.pdf")
    plot_clusters(figdir / "fig03_embedded_clusters.pdf")
    shutil.copyfile(DATA / "artwork/infrared_absorption.pdf", figdir / "fig04_infrared_absorption.pdf")
    fig = plot_esa()
    fig.savefig(figdir / "fig05_excited_state_absorption.pdf", dpi=300)
    plt.close(fig)
    if cases is None:
        x, data, rows = read_spectral_data(full_dir / "spectral_gaps")
    else:
        x, data, rows = write_spectral_data(full_dir / "spectral_gaps", cases, parameters)
    plot_spectral_density(figdir / "fig06_phonon_spectra.pdf", x, data, rows)


def plot_spectral_density(destination, x, data, rows):
    marks = {"ground": "o", "bend": "s", "OD": "D", "bend_overtone": "^"}
    fig = Figure(figsize=(8.4, 6.5), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2).flat
    for j, ax in enumerate(axes):
        field = "S1_unscaled" if j == 0 else f"C{j + 1}S{j + 1}_ps-1"
        for salt, spectra in data.items():
            ax.plot(x, spectra[j], color=HALIDES[salt], lw=1.4, label=f"Na{salt}")
            for row in rows:
                if row["salt"] == salt and row["upper_state"] == "OH":
                    ax.scatter(row["gap_cm-1"], row[field], s=23, marker=marks[row["lower_state"]],
                               color=HALIDES[salt], edgecolor="white", lw=.35, zorder=4, clip_on=False)
        ax.set(xlim=(0, (3700, 6000, 8000, 10500)[j]), ylim=(0, None),
               title=f"({chr(97 + j)}) {j + 1}-phonon spectrum", xlabel="Energy transfer (cm⁻¹)",
               ylabel="Unscaled spectrum (cm)" if j == 0 else "Scaled spectrum (ps⁻¹)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(False, which="both")
        if j == 0:
            ax.legend(loc="upper right", frameon=False, fontsize=12, handlelength=1.6, handletextpad=.5)
    handles = [
        Line2D([], [], marker=mark, markersize=8, ls="", color="#555555", label=f"OH → {state.replace('_', ' ')}")
        for state, mark in marks.items()
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, fontsize=12,
               handlelength=1, handletextpad=.45, columnspacing=1.35, frameon=False)
    fig.savefig(destination, facecolor="white")
