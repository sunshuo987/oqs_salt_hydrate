"""Compare the exported NaCl and NaBr excited-state absorption."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np

from .palette import HALIDES

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "experiments"


def plot():
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.65), sharey=True)
    fig.subplots_adjust(left=.105, right=.978, top=.955, bottom=.185, wspace=0)
    for label, ax, ion in zip("ab", axes, ("Cl", "Br")):
        stem = f"Na{ion}_esa"
        t, y, error = np.loadtxt(DATA / f"{stem}_exp.dat").T
        tf, fit = np.loadtxt(DATA / f"{stem}_fit.dat").T
        scale = abs(fit.min())
        ax.errorbar(t, y/scale, error/scale, fmt="o", ms=3.4, mfc="white",
                    color=HALIDES[ion], mew=.8, elinewidth=.65, capsize=1.5)
        ax.plot(tf, fit/scale, color="#17191c", lw=1.35, zorder=4)
        ax.text(.65, .34, f"Na{ion} · HDO + D$_2$O", transform=ax.transAxes,
                ha="center", va="center", fontsize=12)
        ax.text(.95, .075, f"({label})", transform=ax.transAxes, ha="right", fontsize=11)
        ax.set(xlim=(-3, 30), ylim=(-1.18, .21), xticks=range(0, 30, 5))
        ax.xaxis.set_minor_locator(MultipleLocator(1))
        ax.yaxis.set_minor_locator(MultipleLocator(.1))
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.tick_params(which="major", length=4, pad=5)
    fig.text(.5415, .04, "Delay time (ps)", ha="center", fontsize=11)
    axes[0].set_ylabel("Normalized transmission change")
    return fig
