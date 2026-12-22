import numpy as np
import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("skl2onnx")

import cimba as cb  # noqa: E402
from tutorial.bottling import DEMAND  # noqa: E402
from tutorial.bottling_forecast import fit  # noqa: E402
from tutorial.bottling_lookahead import (  # noqa: E402
    AHEAD, N, OPTIONS, SIZES, SPREAD, decode, imagine, rule, simulate)
from tutorial.bottling_value import (  # noqa: E402
    FUTURES, learn, learned, option_costs, random_states, scoreboard, visited_states)


def test_every_option_is_a_different_run():
    assert decode(0) == (-1, 1.0)
    runs = {decode(option) for option in range(1, OPTIONS)}
    assert runs == {(drink, size) for drink in range(N) for size in SIZES}


def test_training_costs_are_the_planners_costs():
    states = random_states(np.random.default_rng(1), 20)
    costs = option_costs(states, np.zeros((FUTURES, AHEAD, N)))
    demand = np.array(DEMAND)
    for state, row in zip(states, costs):
        future = np.full(N * (AHEAD + 1), np.exp(-SPREAD**2 / 2))
        future[:N] *= state[N:2 * N]
        expected = [imagine(state[:N] * demand, demand, future, int(state[2 * N:].argmax()),
                            *decode(option), 4.5, 9.5, 21.0) for option in range(OPTIONS)]
        np.testing.assert_allclose(row, expected)


def test_a_small_training_run_beats_the_rule():
    *_, (count, model) = learn(rounds=1, n=3000)
    assert count == 6000
    visited = visited_states(model, np.random.default_rng(2), 500, seed=3)
    assert (visited[:, :N] >= 0).all()
    np.testing.assert_array_equal(visited[:, 2 * N:].sum(axis=1), 1)
    assert set(visited[:, 2 * N:].argmax(axis=1)) == set(range(N))

    costs = [simulate(policy, fit(), 300).cost.values[0]
             for policy in (rule("No forecast"), learned(model))]
    assert cb.Samples(np.stack(costs)).compare(a=0, b=1).confidence_interval(0.95)[1] < 0


def test_the_simple_steps_save_the_most():
    costs = scoreboard(next(iter(learn(rounds=0, n=500)))[1])
    assert round(costs["Plan tuned on averages"]) == 23046
    assert round(costs["Plan tuned on real weeks"]) == 14518
    assert round(costs["Rule"]) == 12360
    assert round(costs["Rule and forecast"]) == 12186
    assert round(costs["Plan with safety stock"]) == 12096
