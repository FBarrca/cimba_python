"""Audit policy selection, path pairing and the published estimates."""
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import t

import cimba as cb
from tutorial.renault import evaluate
from tutorial.renault.data import N, T
from tutorial.renault.model import Network, WINDOW


def test_search_selects_minimum_full_trajectory_cost_per_family():
    frozen, grid = evaluate.tune(4, workers=2)
    assert len(grid) == 37
    # Reproduce every optimization objective via a separate simulation sweep.
    model = Network()
    model.mode, model.buffer, model.horizon, model.futures = cb.sweeps(*zip(*evaluate.GRID))
    runs = cb.Experiment(model, replications=4, window=WINDOW, seed=evaluate.TUNE_SEED)
    trials = runs.run(workers=1, on_failure="raise")[model]
    totals = trials.transport + trials.shortage + trials.depot_excess + trials.supplier_excess
    np.testing.assert_array_equal(totals.mean(axis=1), [r["total"] for r in grid])
    for name, policy in zip(evaluate.NAMES, frozen):
        rows = [r for r in grid if r["policy"] == name]
        best = min(rows, key=lambda r: (r["total"], r["horizon"], r["buffer"], r["futures"]))
        assert policy[1:] == (best["buffer"], best["horizon"], best["futures"])


def test_nominal_and_stress_share_shocks_but_search_does_not():
    frozen, _ = evaluate.tune(3)
    model = Network()
    search = cb.Experiment(model, replications=3, window=WINDOW, seed=evaluate.TUNE_SEED)
    tuning = search.run(on_failure="raise")[model]
    nominal = evaluate.compare(frozen, 3, workers=2)
    stress = evaluate.compare(frozen, 3, supply=evaluate.SUPPLY["stress"], workers=1)
    for r in range(3):
        path = nominal.shock.prefix(0, r)
        assert path.size == N * T
        assert not np.array_equal(path, tuning.shock.prefix(0, r))
        for outputs in (nominal, stress):
            for i in range(len(frozen)):
                np.testing.assert_array_equal(outputs.shock.prefix(i, r), path)
    for outputs in (nominal, stress):
        np.testing.assert_allclose(outputs.fill, 1 - outputs.substitutes / outputs.requested)


def test_published_path_samples_reproduce_estimates_and_adjusted_contrasts():
    report = json.loads(Path(evaluate.__file__).with_name("results.json").read_text())
    frozen, grid = evaluate.tune(report["tuning_paths"])
    assert report["grid"] == grid
    assert (report["tuning_seed"], report["test_seed"]) == (evaluate.TUNE_SEED, evaluate.TEST_SEED)
    n = report["test_paths"]
    for scenario, supply in evaluate.SUPPLY.items():
        rows = report[scenario]
        outputs = evaluate.compare(frozen, n, supply=supply)
        for i, name in enumerate(evaluate.NAMES):
            row = rows[name]
            assert (row["buffer"], row["horizon"], row["futures"]) == frozen[i][1:]
            for metric in evaluate.METRICS:
                assert row[metric] == pytest.approx(getattr(outputs, metric)[i].mean())
            for metric in ("total", "fill"):
                path = np.array(row[metric + "_paths"])
                np.testing.assert_allclose(path, getattr(outputs, metric)[i])
                delta = path - rows["baseline"][metric + "_paths"]
                assert row[metric + "_delta"] == pytest.approx(delta.mean())
                margin = t.ppf(1 - .05 / (2 * (len(evaluate.NAMES) - 1)), n - 1) * delta.std(ddof=1) / np.sqrt(n)
                np.testing.assert_allclose(row[metric + "_delta_ci"],
                                           [delta.mean() - margin, delta.mean() + margin])
