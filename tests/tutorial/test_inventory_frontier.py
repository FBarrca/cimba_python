from types import SimpleNamespace

import numpy as np
import pytest

import cimba as cb

pytest.importorskip("pyomo")
pytest.importorskip("highsbox")

from tutorial import inventory_benchmark as inv  # noqa: E402
from tutorial import inventory_frontier as frontier  # noqa: E402


def test_select_with_and_without_a_service_requirement():
    rules, plans = ["lean", "full"], ["small", "large"]
    training = SimpleNamespace(
        cost=cb.Samples([[10, 4], [8, 8], [5, 6], [7, 7]]),
        fill=cb.Samples([[.94, .96], [.96, 1.0], [.92, .91], [.97, .97]]),
    )
    assert inv.winners(rules, plans, training) == ("lean", "small")
    assert inv.winners(rules, plans, training, .98) == ("full", None)
    assert inv.winners(rules, plans, training, 1.0) == (None, None)


def test_prices_change_decisions_on_shared_test_paths(capsys):
    results = [frontier.at_price(p, training=2, testing=4, workers=2) for p in (3, 36)]
    cheap, dear = results
    assert cheap.settings[0].minimum < dear.settings[0].minimum
    assert cheap.settings[2].buffer < dear.settings[2].buffer
    assert cheap.trials.mean_stock.mean()[3] < dear.trials.mean_stock.mean()[3]
    for r in results:
        assert np.all(r.trials.unit_penalty.values == r.price)
        for field in ("error", "delay"):
            for year in range(4):
                path = getattr(cheap.trials, field).prefix(0, year)
                for i in range(len(r.settings)):
                    np.testing.assert_array_equal(getattr(r.trials, field).prefix(i, year), path)
        for i, j in r.constrained.items():
            if j is not None:
                delta = r.trials.cost.compare(a=i, b=j)
                assert delta.count == 4
                assert delta.difference == pytest.approx(
                    (r.trials.cost.values[j] - r.trials.cost.values[i]).mean())

    frontier.report(results)
    assert "Extra cost/year" in capsys.readouterr().out


def test_target_is_selected_before_seeing_the_test_years(monkeypatch, capsys):
    cheap, full = inv.MinMax(2.0, 4.0), inv.MinMax(3.0, 4.0)
    buffered = inv.Rolling(30)
    training = SimpleNamespace(
        cost=cb.Samples([[80, 80], [90, 90], [70, 70]]),
        fill=cb.Samples([[.96, .96], [.99, .99], [.93, .93]]),
    )
    monkeypatch.setattr(inv, "training_grid", lambda *args: ([cheap, full], [buffered], training))

    def test_years(*settings, replications, seed, workers, price):
        assert seed not in (11, 99)
        assert replications == 2 and price == 6
        assert settings[0] is cheap and settings[4] is full
        # Reverse the service ranking in testing. The training choices must stand.
        return SimpleNamespace(
            cost=cb.Samples([[80, 90]] * 4 + [[94, 100]]),
            fill=cb.Samples([[1.0, 1.0]] * 4 + [[.94, .96]]),
            mean_stock=cb.Samples([[20, 20]] * 4 + [[30, 30]]),
        )

    monkeypatch.setattr(inv, "compare", test_years)
    r = frontier.at_price(6, testing=2)
    assert r.constrained == {0: 4, 2: None}
    frontier.report([r])
    output = capsys.readouterr().out
    assert "0/2" in output and "+12.0" in output
    assert "No setting reached" in output


def test_plot_only_the_cost_winners(tmp_path):
    pytest.importorskip("matplotlib")
    trials = SimpleNamespace(
        mean_stock=cb.Samples([[20, 22], [15, 17], [30, 32], [40, 42], [60, 62]]),
        fill=cb.Samples([[.88, .89], [.81, .82], [.94, .95], [.95, .96], [.99, 1.0]]),
    )
    result = frontier.Result(9, .98, [], {0: 4, 2: None}, trials)
    path = tmp_path / "frontier.svg"
    frontier.plot([result], path)
    svg = path.read_text(encoding="utf-8")
    assert all(name in svg for name in inv.NAMES)
    assert "98% target" in svg and "95% intervals" in svg


def test_invalid_target():
    with pytest.raises(ValueError, match="fill target"):
        frontier.at_price(9, target=98)
