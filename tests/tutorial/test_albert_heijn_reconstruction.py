"""Reconcile both synthetic panels with every published daily summary."""

import csv

import numpy as np

from tutorial.albert_heijn_paper import CAPACITY, MEANS, MINIMA, PEAKS, STORES
from tutorial.albert_heijn_reconstruction import OUTPUT, export, panels


def test_table_one_and_identical_daily_distributions():
    for seed in (207, 42):
        data = panels(seed)
        for panel in data.values():
            assert panel.shape == (3, 6, STORES)
            np.testing.assert_array_equal(panel.max(axis=2), 100 * PEAKS)
            np.testing.assert_array_equal(panel.min(axis=2), 100 * MINIMA)
            np.testing.assert_array_equal(panel.sum(axis=2), STORES * np.rint(MEANS * 100))
        np.testing.assert_array_equal(np.sort(data["persistent"]), np.sort(data["shuffled"]))
        assert not np.array_equal(data["persistent"], data["shuffled"])


def test_published_download_and_weekly_decision(tmp_path):
    data = panels()
    path = tmp_path / "synthetic.csv"
    export(path, data)
    assert path.read_text() == OUTPUT.read_text()
    with path.open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 2 * 3 * STORES
    assert len({tuple(row.values())[:3] for row in rows}) == len(rows)
    for panel, expected in zip(data.values(), ([72, 71, 66], [135, 129, 136])):
        np.testing.assert_array_equal((panel > CAPACITY * 100).any(axis=1).sum(axis=1), expected)
