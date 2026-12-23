"""Replot from saved spectra, cascade traces and original figure inputs."""
import argparse
import json
from pathlib import Path

import numpy as np

from ..config import HAMILTONIANS, MANUSCRIPT_REFERENCE_WIDTH, MATERIALS, ROOT
from .cascade_flow import plot_flow
from .figures import plot_cascade, render_figures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    root = parser.parse_args().output
    figures = root / "results/figures"
    folder = root / "results" / HAMILTONIANS[0]
    width = MANUSCRIPT_REFERENCE_WIDTH
    render_figures(figures, None, None, folder / f"width_{width}")
    plot_flow(root / "results", figures / "figS02_cascade_flow.pdf")
    metrics = json.loads((folder / "cascade.json").read_text())[str(width)]["salts"]
    traces = {}
    for s in MATERIALS:
        path = folder / f"cascade_width_{width}" / f"Na{s}-populations.csv"
        values = np.loadtxt(path, delimiter=",", skiprows=1)
        traces[s] = values[:, 0], values[:, 1:], metrics[s]
    plot_cascade(traces, None).savefig(figures / "figS03_two_phonon_cascade.pdf")


if __name__ == "__main__":
    main()
