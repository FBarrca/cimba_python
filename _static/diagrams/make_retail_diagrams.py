"""Rebuild with uv run --extra highs python -m docs.static.diagrams.make_retail_diagrams."""

import numpy as np

import cimba as cb
from docs.static.diagrams.make_forecast_diagrams import (
    BLUE, INK, MUTED, ORANGE, TEAL, dot, label, line, save)
from tutorial import retail


def missing_sales():
    train, test = retail.history()
    mean = retail.fit_mean(train["sold"], train["stock"])
    best, _ = retail.tune(mean)
    rules = [retail.OLD, best]
    naive = retail.saving(retail.replay(test, rules, cb.inputs.trace(test["sold"])))
    scenarios = [("Sales only", naive)] + [
        (f"Mean {mu:.2f}", retail.saving(run)) for mu, run in retail.stress(test, rules, mean)]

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


def replay_accuracy():
    train, _ = retail.history()
    proposed, _ = retail.tune(retail.fit_mean(train["sold"], train["stock"]))
    sales, reconstructed, known = retail.repeat_replays([retail.OLD, proposed]).T

    def x(saving):
        return 105 + (saving + 500) * .244

    def y(estimate):
        return 100 + (1500 - estimate) * .123

    chart = [label(8, 20, "Estimated annual saving (€)", style="heading"),
             dot(25, 61, ORANGE, 6), label(41, 61, "Sales only", ORANGE),
             dot(210, 61, TEAL, 6), label(226, 61, "Reconstructed", TEAL),
             line(432, 61, 481, 61, MUTED, 1.8, "5 4"),
             label(490, 61, "Exact", MUTED)]
    for value in range(-1500, 1501, 500):
        chart += [line(x(-500), y(value), x(1500), y(value)),
                  label(91, y(value), f"{value:,}", MUTED, "end")]
    for value in range(-500, 1501, 500):
        chart += [line(x(value), y(1500), x(value), y(-1750)),
                  label(x(value), 524, f"{value:,}", MUTED, "middle")]
    chart += [line(x(0), y(1500), x(0), y(-1750), MUTED),
              line(x(-500), y(0), x(1500), y(0), MUTED),
              line(x(-500), y(-500), x(1500), y(1500), MUTED, 1.8, "5 4")]
    for estimate, color in [(sales, ORANGE), (reconstructed, TEAL)]:
        chart += [dot(x(actual), y(predicted), color, 4.5)
                  for actual, predicted in zip(known, estimate)]
    chart.append(label(342, 560, "Saving with all requests known (€)", INK, "middle"))
    save("retail_validation", 586, "How well do two replays estimate savings?",
         "Each of 100 synthetic test years appears twice. Sales alone always suggest "
         "a loss. Reconstruction gets the sign right in 89 years, including four "
         "of the thirteen years in which ordering earlier actually cost more.", chart)


if __name__ == "__main__":
    missing_sales()
    replay_accuracy()
