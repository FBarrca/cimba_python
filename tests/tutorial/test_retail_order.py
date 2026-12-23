import numpy as np
import pytest
from scipy.integrate import quad

from tutorial import retail_order as single


def test_newsvendor_matches_independent_quadrature():
    best = single.target(short=4)
    assert best == pytest.approx(130.89, abs=.005)
    for level in (0, 100, best):
        left = quad(lambda d: (level - d) * single.DEMAND.pdf(d), 0, level)[0]
        lost = quad(lambda d: (d - level) * single.DEMAND.pdf(d), level, np.inf)[0]
        assert single.expected_cost(level, 4) == pytest.approx(left + 4 * lost)
    ratio = single.expected_cost(100, 4) / single.expected_cost(best, 4)
    assert ratio == pytest.approx(1.2135, abs=.00005)


def test_minimum_changes_the_basket_and_zero_is_always_allowed():
    assert single.purchase(minimum=0)[1:] == (120, 0)
    cost, a, b = single.purchase()
    assert (a, b) == (132, 24)
    assert cost == pytest.approx(127.74, abs=.005)
    assert single.purchase(minimum=600)[1:] == (0, 0)
    assert single.purchase(fee=500)[1:] == (0, 0)
