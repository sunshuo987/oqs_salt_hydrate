"""Draw the main downward cascade pathways from the calculated NaCl rates."""
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch

from ..cascade import STATES
from ..config import HAMILTONIANS, MANUSCRIPT_REFERENCE_WIDTH, ROOT

COLORS = dict(zip(STATES, ("#0072B2", "#008060", "#AA4499", "#6677AA", "#C04B00"), strict=True))


def plot_flow(results, destination):
    folder = Path(results) / HAMILTONIANS[0]
    width = MANUSCRIPT_REFERENCE_WIDTH
    ref = next(x for x in json.loads((folder / "results.json").read_text())["fits"]
               if x["width"] == width)
    energy = ref["materials"]["Cl"]["levels_cm_1"]
    case = json.loads((folder / "cascade.json").read_text())[str(width)]["salts"]["Cl"]
    rates = np.asarray(case["transition_rates_ps_1_target_by_source"])
    fractions = rates[:, 1:] / rates[:, 1:].sum(axis=0)
    # Every depicted step carries at least 10% of the outgoing rate of its source.
    edges = {(STATES[j+1], STATES[i]) for i, j in zip(*np.where(fractions >= .10))
             if energy[STATES[i]] < energy[STATES[j+1]]}
    routes = {
        ("OH", "bend_overtone"): (4.0, 2.45, 2.1, 3300),
        ("OH", "OD"): (6.0, 7.55, 7.9, 3300),
        ("bend_overtone", "bend"): (2.45, 2.45, 3.42, 2070),
        ("bend", "ground"): (2.45, 4.0, 2.31, 710),
        ("OD", "ground"): (7.55, 6.0, 7.55, 1220),
    }
    if edges != routes.keys():
        raise ValueError(f"Check the cascade drawing against the dominant paths: {edges}")
    fig = Figure(figsize=(7, 3.35))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0.8, 9.2), ylim=(-350, 3840))
    ax.axis("off")
    ink = "#182331"
    labels = {"OH": "O–H stretch", "OD": "O–D stretch", "bend": "HDO bend",
              "bend_overtone": "HDO bend overtone", "ground": "Ground state"}
    for state, x in zip(STATES, (5, 2.45, 7.55, 2.45, 5), strict=True):
        y = energy[state]
        ax.plot([x-1.42, x+1.42], [y, y], color=COLORS[state], lw=3, solid_capstyle="round")
        ax.text(x, y + (-185 if state == "ground" else 161), labels[state],
                ha="center", va="center", fontsize=12, weight="bold", color=COLORS[state])
    for (a, b), (x1, x2, tx, ty) in routes.items():
        y1, y2 = energy[a], energy[b]
        ax.add_patch(FancyArrowPatch((x1, y1-56), (x2, y2 + (52 if b == "ground" else 305)),
                                   arrowstyle="-|>", mutation_scale=15, color=ink, lw=1.6))
        label = f"{y1-y2:.0f} cm⁻¹"
        ax.text(tx, ty, label, fontsize=11, ha="center", va="center", color=ink)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination)


if __name__ == "__main__":
    plot_flow(ROOT / "results", ROOT / "results/figures/figS02_cascade_flow.pdf")
