"""Reproduce the coordinate map without a network connection or tiled basemap."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def geography():
    data = json.loads(Path(__file__).with_name("region.json").read_text())
    lat, lon = np.array(data["coord"]).T
    volumes = np.sum(data["plan"], axis=0)
    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    ax.set_aspect(1 / np.cos(np.radians(49)))
    ax.set(xlim=(-0.4, 3.8), ylim=(47.65, 50.8), xlabel="Longitude (°E)", ylabel="Latitude (°N)")
    ax.set_axisbelow(True)
    ax.grid(color="#e1e9ed")
    ax.spines[:].set_visible(False)
    ax.scatter(lon[:-1], lat[:-1], s=18 + 2 * volumes, c="#126b79", alpha=.78,
               edgecolor="white", label="Supplier · size increases with planned units", zorder=3)
    ax.scatter(lon[-1], lat[-1], s=105, marker="s", color="#182e50", zorder=4, label="Depot")
    for path, color, style, text in [
        ([-1, 2, 4], "#cf591f", "-", "2 hours · both tonight"),
        ([-1, 25, 27], "#705293", "--", "10 hours · second stop tomorrow"),
    ]:
        ax.plot(lon[path], lat[path], style, lw=2, color=color, label=text)
    for i, dx, dy in [(-1, -8, -14), (2, -8, -20), (4, 0, 12), (25, 13, -12), (27, -14, -10)]:
        ax.annotate(data["codes"][i], (lon[i], lat[i]), (dx, dy), textcoords="offset points",
                    ha="right" if dx < 0 else "left", color="#182e50", fontsize=9)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    return fig


if __name__ == "__main__":
    target = Path(__file__).resolve().parents[2] / "docs/case_studies/renault/network.png"
    geography().savefig(target, dpi=175)
