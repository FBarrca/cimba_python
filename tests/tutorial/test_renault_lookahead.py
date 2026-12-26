"""Verify that the rollout prices decisions on a copy of the regional network."""

import numpy as np
import pytest

from tutorial.renault import DAYS, FLOWS, INITIAL, N, SHORT, manifest
from tutorial.renault_lookahead import choose, score, study


@pytest.fixture(scope="module")
def results():
    return study()


def test_projection_matches_one_day_replay_without_sunk_costs(results):
    stock = np.array(INITIAL)
    plan = FLOWS[0].ravel()
    stock[0] += FLOWS[0, 0, 0]
    opening = np.maximum(0, FLOWS[0, 1:, 0] - stock[1:]) @ SHORT[1:]
    stock[1:] = np.maximum(0, stock[1:] - FLOWS[0, 1:, 0])
    before = stock.copy()
    load = np.zeros(N, dtype=int)
    manifest(0, stock, plan, 1, 0, load)
    first = load.copy()
    assert opening + score(0, stock, load, plan) == results["One day"].cost[0, 0]
    np.testing.assert_array_equal(stock, before)
    np.testing.assert_array_equal(load, first)


def test_empty_depot_and_end_of_plan():
    stock = np.zeros(N, dtype=int)
    load = np.ones(N, dtype=int)
    choose(0, stock, FLOWS[0].ravel(), 5, load)
    assert not load[1:].any()
    stock[0] = 100
    load[1:] = 1
    choose(DAYS - 1, stock, FLOWS[0].ravel(), 5, load)
    assert not load[1:].any()


def test_only_future_requirements_enter_the_score():
    stock = np.zeros(N, dtype=int)
    stock[0] = FLOWS[2, 0, 0]
    plan = FLOWS[0].copy()
    load = np.zeros(N, dtype=int)
    choose(0, stock, plan.ravel(), 5, load)
    cost = score(0, stock, load, plan.ravel())
    # Morning consumption and releases are already reflected in observed inventory.
    plan[:, 0] += 500
    assert cost == score(0, stock, load, plan.ravel())


def test_first_manifest_and_full_replay(results):
    stock = np.zeros(N, dtype=int)
    stock[0] = FLOWS[0, 0, 0]
    plan = FLOWS[0].ravel()
    load = np.zeros(N, dtype=int)
    choose(0, stock, plan, 5, load)
    assert load.sum() == 150
    assert score(0, stock, load, plan) == 34243
    rollout = results["Rollout"]
    assert rollout.cost.values.ravel().tolist() == [26798, 95134, 112759]
    assert rollout.substitutes.values.ravel().tolist() == [53, 130, 132]
    assert rollout.excess[2, 0] == 30 * 2170
