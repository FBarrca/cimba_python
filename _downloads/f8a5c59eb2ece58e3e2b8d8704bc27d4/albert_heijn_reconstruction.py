"""Generate two synthetic 207-store panels consistent with Table 1, p. 819."""

import argparse
import csv
from pathlib import Path

import numpy as np

from tutorial.albert_heijn_paper import CAPACITY, MEANS, MINIMA, PEAKS, STORES

DAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat")
OUTPUT = Path(__file__).with_name("albert_heijn_synthetic.csv")


def profile(low, mean, high):
    """Fit bounded power quantiles. Return integer hundredths of a container."""
    target = round(100 * mean) * STORES
    if not 100 * (low * (STORES - 1) + high) < target < 100 * (high * (STORES - 1) + low):
        raise ValueError("Mean must lie inside the attainable range for these endpoints")
    ranks = np.linspace(0, 1, STORES)
    left, right = 0.0, 1.0
    while (low + (high - low) * ranks**right).mean() > mean:
        right *= 2
    for _ in range(60):
        power = (left + right) / 2
        if (low + (high - low) * ranks**power).mean() > mean:
            left = power
        else:
            right = power
    exact = 100 * (low + (high - low) * ranks**right)
    units = np.floor(exact).astype(int)
    # Largest remainders preserve the total without changing either endpoint.
    order = np.argsort((units - exact)[1:-1], kind="stable") + 1
    units[order[:target - units.sum()]] += 1
    return units


def panels(seed=207):
    """Arrays indexed by paper problem, trading day and synthetic store."""
    rng = np.random.default_rng(seed)
    size = rng.normal(size=STORES)
    persistent = np.empty((*MEANS.shape, STORES), dtype=int)
    shuffled = np.empty_like(persistent)
    for p, d in np.ndindex(MEANS.shape):
        values = profile(MINIMA[p, d], MEANS[p, d], PEAKS[p, d])
        rank = np.argsort(size + rng.normal(scale=0.35, size=STORES))
        persistent[p, d, rank] = values
        shuffled[p, d] = rng.permutation(values)
    return {"persistent": persistent, "shuffled": shuffled}


def pair_overflows(week):
    """Pair Monday's smallest and largest. Keep the middle store on its own."""
    order = week[0].argsort(kind="stable")
    pairs = STORES // 2
    loads = week[:, order[:pairs]] + week[:, order[::-1][:pairs]]
    return int(np.count_nonzero(loads[1:] > 100 * CAPACITY))


def export(path, scenarios):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["synthetic_scenario", "problem", "synthetic_store", *DAYS])
        for name, panel in scenarios.items():
            for problem, week in enumerate(panel, start=1):
                for i, row in enumerate(week.T, start=1):
                    writer.writerow([name, problem, f"S{i:03d}", *(f"{v/100:.2f}" for v in row)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="Write both synthetic panels to CSV")
    args = parser.parse_args()
    scenarios = panels()
    for name, panel in scenarios.items():
        print(name, "Stores above capacity on at least one day:",
              (panel > 100 * CAPACITY).any(axis=1).sum(axis=1).tolist())
        print(name, "Tuesday–Saturday pair overflows:", [pair_overflows(w) for w in panel])
    if args.export:
        export(args.export, scenarios)


if __name__ == "__main__":
    main()
