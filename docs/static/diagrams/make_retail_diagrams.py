"""Rebuild with uv run --extra highs python -m docs.static.diagrams.make_retail_diagrams."""

import numpy as np

import cimba as cb
from docs.static.diagrams.make_forecast_diagrams import (
    BLUE, INK, MUTED, ORANGE, TEAL, curve, dot, label, line, save)
from tutorial import retail_order as single, retail_replay as case
from tutorial.retail_history import OLD, fit_mean, history
from tutorial.retail_policy import tune


def cost_curve():
    def x(stock):
        return 58 + 4.5 * (stock - 60)

    def y(cost):
        return 264 - 1.8 * (cost - 60)

    chart = [label(8, 20, "Expected cost of one order (€)", style="heading")]
    for cost in range(60, 181, 30):
        chart += [label(46, y(cost), cost, MUTED, "end"), line(58, y(cost), 600, y(cost))]
    for q in range(60, 181, 20):
        chart.append(label(x(q), 286, q, MUTED, "middle"))
    chart.append(label(325, 320, "Units available to sell", INK, "middle"))
    stock = np.arange(60, 181)
    chart.append(curve(x(stock), y(single.expected_cost(stock, 4)), BLUE))
    levels = [80, 100, 120, 131, 140, 160]
    estimated = single.compare(levels).cost.mean()
    chart.extend(dot(x(q), y(c), BLUE, 5) for q, c in zip(levels, estimated))
    for q, name, color in [(100, "Forecast", ORANGE), (131, "Simulated", TEAL)]:
        cost = estimated[levels.index(q)]
        chart += [line(x(q), y(cost) - 48, x(q), y(cost), color, 1.5),
                  dot(x(q), y(cost), color, 6),
                  label(x(q), y(cost) - 84, f"{name} {q:.0f}", color, "middle", "name"),
                  label(x(q), y(cost) - 61, f"€{cost:.2f}", color, "middle")]
    save("retail_cost", 343, "One order under unequal costs",
         "A shortage costs four times as much as a leftover. Cost falls beyond 100 units "
         "and reaches its minimum near 131 units.", chart)


def missing_sales():
    train, test = history()
    mean = fit_mean(train["sold"], train["stock"])
    best, _ = tune(mean)
    rules = [OLD, best]
    naive = case.saving(case.replay(test, rules, cb.inputs.trace(test["sold"])))
    scenarios = [("Sales only", naive)] + [
        (f"Mean {mu:.2f}", case.saving(run)) for mu, run in case.stress(test, rules, mean)]

    def x(value):
        return 380 + .19 * value

    chart = [label(8, 20, "Saving in the replay year (€)", style="heading"),
             label(256, 58, "Old rule wins", ORANGE, "middle", "name"),
             label(509, 58, "New rule wins", TEAL, "middle", "name")]
    for value in range(-1000, 1001, 500):
        chart += [line(x(value), 76, x(value), 317, MUTED if value == 0 else "#dce3e9"),
                  label(x(value), 339, f"{value:,}", MUTED, "middle")]
    for i, (name, savings) in enumerate(scenarios):
        y = 104 + 64 * i
        lo, hi = np.quantile(savings, [.05, .95])
        avg = savings.mean()
        color = TEAL if i == 2 else BLUE if i else ORANGE
        chart += [label(8, y, name, INK, style="name" if i == 2 else ""),
                  line(x(lo), y, x(hi), y, color, 4), dot(x(avg), y, color, 7),
                  label(x(avg), y - 21, f"{avg:+,.0f}", color, "middle", "name")]
    save("retail_replay", 365, "How missing sales affect a buying decision",
         "The old rule wins when demand is capped at past sales. The new rule wins on "
         "average under the fitted demand model. Bars show the middle 90% of replays.", chart)


if __name__ == "__main__":
    cost_curve()
    missing_sales()
