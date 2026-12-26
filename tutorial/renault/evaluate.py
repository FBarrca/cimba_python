"""Tune complete dispatch policies, freeze them, then compare on new paths.

Run from the repository root with python -m tutorial.renault.evaluate.
"""
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

import cimba as cb
from .data import SHARE
from .model import Network, WINDOW

TUNE_SEED, TEST_SEED = 737, 41803
NAMES = ("baseline", "CFA", "DLA", "combined", "sampled")
MODES = (0, 1, 2, 3, 5)  # mode 4 is the service chapter's priority rule
SAMPLED_BUFFERS = (0.0, 1.5, 3.0, 6.0)
FUTURES = (10, 30)
BUFFERS = (0.25, 0.75, 1.5, 3.0, 6.0, 12.0)
HORIZONS = (3, 6)
# Multipliers on the depot's releases. Nominal is the regional share that
# matches the instance-wide release-to-demand ratio; the others cut it.
SUPPLY = {"nominal": SHARE, "intermediate": 0.85 * SHARE, "stress": 0.7 * SHARE}
METRICS = ("total", "transport", "shortage", "depot_excess", "supplier_excess",
           "fill", "trucks", "stops", "substitutes", "requested", "opening_short")


class Policy(NamedTuple):
    mode: int
    buffer: float
    horizon: int
    futures: int = 1  # imagined futures; only the sampled family uses it


def name(policy):
    return NAMES[MODES.index(policy.mode)]


# A horizon of one is a placeholder for policies without lookahead.
GRID = tuple(
    Policy(mode, buffer, horizon)
    for mode in range(4)
    for horizon in (HORIZONS if mode in (2, 3) else (1,))
    for buffer in (BUFFERS if mode in (1, 3) else (0.0,))
) + tuple(
    Policy(5, buffer, horizon, futures)
    for horizon in HORIZONS
    for buffer in SAMPLED_BUFFERS
    for futures in FUTURES
)


def tune(replications=24, *, workers=None):
    """Enumerate the menu on common random numbers, minimizing whole-path cost."""
    model = Network()
    model.mode = mode = cb.decision(0, 5)
    model.buffer = buffer = cb.decision(0., max(BUFFERS))
    model.horizon = horizon = cb.decision(1, max(HORIZONS))
    model.futures = futures = cb.decision(1, max(FUTURES))
    search = cb.Optimization(model, minimize=lambda r: r[model].total,
                             replications=replications, seed=TUNE_SEED, window=WINDOW)
    candidates = [{mode: p.mode, buffer: p.buffer, horizon: p.horizon, futures: p.futures}
                  for p in GRID]
    scores = search.evaluate(candidates, workers=workers, on_failure="raise")
    means = {p: score.estimate.mean for p, score in zip(GRID, scores)}
    # Within each family, ties favor a shorter lookahead, a smaller buffer,
    # then fewer futures.
    frozen = tuple(min((p for p in GRID if p.mode == i),
                       key=lambda p: (means[p], p.horizon, p.buffer, p.futures))
                   for i in MODES)
    grid = [dict(policy=name(p), buffer=p.buffer, horizon=p.horizon, futures=p.futures,
                 total=cost) for p, cost in means.items()]
    return frozen, grid


def compare(frozen, replications=96, *, supply=SHARE, workers=None):
    """Cross the frozen policies with the same held-out trajectories."""
    model = Network()
    model.mode, model.buffer, model.horizon, model.futures = cb.sweeps(*zip(*frozen))
    model.supply = supply
    experiment = cb.Experiment(model, replications=replications, window=WINDOW,
                               seed=TEST_SEED, seeding="common")
    outputs = experiment.run(workers=workers, on_failure="raise")[model]
    if not np.all(outputs.requested.values == outputs.requested.values[0]):
        raise ValueError("Unmatched demand paths")
    if not np.isfinite(outputs.total.values).all():
        raise ValueError("Incomplete trajectory")
    return outputs


def summarize(frozen, outputs):
    """Compute pointwise mean intervals and simultaneous contrasts vs baseline."""
    if tuple(p.mode for p in frozen) != MODES:
        raise ValueError("Expected one policy per family, baseline first")
    rows = {name(p): dict(buffer=p.buffer, horizon=p.horizon, futures=p.futures)
            for p in frozen}
    for metric in METRICS:
        samples = getattr(outputs, metric)
        if not np.isfinite(samples.values).all():
            raise ValueError(f"Missing observation in {metric}")
        means = samples.mean()
        for i, row in enumerate(rows.values()):
            row[metric] = float(means[i])

    # One family of four comparisons per metric per supply scenario.
    for metric in ("total", "fill"):
        samples = getattr(outputs, metric)
        low, high = samples.summary().confidence_interval()
        for i, row in enumerate(rows.values()):
            change = samples.compare(a=0, b=i)
            row[metric + "_ci"] = [float(low[i]), float(high[i])]
            row[metric + "_delta"] = change.difference
            row[metric + "_delta_ci"] = list(change.confidence_interval(1 - .05 / (len(rows) - 1)))
            row[metric + "_paths"] = samples[i].tolist()
    return rows


def study(*, tuning=24, held_out=96, workers=None):
    """Reproduce the two-stage experiment, reusing test shocks for both stress cases."""
    if min(tuning, held_out) < 2:
        raise ValueError("Use at least two paths per stage for interval estimation")
    frozen, grid = tune(tuning, workers=workers)
    report = dict(tuning_seed=TUNE_SEED, test_seed=TEST_SEED, tuning_paths=tuning,
                  test_paths=held_out, supply=SUPPLY.copy(), grid=grid)
    for name, supply in SUPPLY.items():
        outputs = compare(frozen, held_out, supply=supply, workers=workers)
        report[name] = summarize(frozen, outputs)
    return report


def main():
    report = study()
    path = Path(__file__).with_name("results.json")
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {path}")
    for name in SUPPLY:
        for policy, row in report[name].items():
            print(f"{name:8} {policy:9} cost {row['total']:,.1f}  fill {row['fill']:.2%}")


if __name__ == "__main__":
    main()
