"""Rebuild the concept figures of the tutorial.

Run ``uv run python -m docs.static.diagrams.make_concept_diagrams`` from the
repository root.
"""

from math import cos, pi, sin

import numpy as np

import cimba as cb
from docs.static.diagrams.make_forecast_diagrams import (
    BLUE, GRID, INK, MUTED, ORANGE, curve, dot, label, line, save)
from tutorial.forecasting import HISTORY, WEEKS, DemandForecast, Warehouse
from tutorial.plan_or_policy import policy

SOFT, SOFT_ORANGE = "#e8f0fa", "#fbeae3"


def box(x, y, w, h, fill=SOFT, stroke=BLUE):
    return (f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="8" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>')


def head(x, y, angle, color=MUTED):
    """An arrow head with its tip at (x, y), pointing along ``angle``."""
    corners = [(x, y)] + [(x - 11 * cos(angle + s), y - 11 * sin(angle + s)) for s in (-0.42, 0.42)]
    return f'<polygon points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in corners)}" fill="{color}"/>'


def decision_loop():
    steps = [(220, 20, "1. Look", "What do we know now?", "27 cases left, Tuesday", SOFT, BLUE),
             (430, 140, "2. Decide", "What do we do?", "Bring a pallet forward", SOFT, BLUE),
             (220, 260, "3. Learn", "What happens?", "34 orders arrive",
              SOFT_ORANGE, ORANGE),
             (10, 140, "4. Change", "Where are we now?", "23 cases left", SOFT, BLUE)]
    plot = []
    for x, y, name, question, example, fill, stroke in steps:
        plot += [box(x, y, 200, 88, fill, stroke),
                 label(x + 100, y + 20, name, INK, "middle", "name"),
                 label(x + 100, y + 43, question, INK, "middle"),
                 label(x + 100, y + 67, example, MUTED, "middle")]
    for (x1, y1, x2, y2) in ((424, 72, 512, 134), (512, 234, 424, 300),
                             (216, 300, 128, 234), (128, 134, 216, 72)):
        angle = np.arctan2(y2 - y1, x2 - x1)
        plot += [line(x1, y1, x2 - 6 * cos(angle), y2 - 6 * sin(angle), MUTED, 2),
                 head(x2, y2, angle)]
    plot += [label(320, 175, "Add up the costs", INK, "middle", "name"),
             label(320, 198, "and go round again", MUTED, "middle")]
    save("decision_loop", 366, "The loop of a sequential decision",
         "Look at the state, decide, learn new information, and the state changes. Then the "
         "loop starts again.", plot)


def expedited_days(orders, threshold=40):
    """The day the rule brings each week's pallet forward: 0, 1 or None."""
    stock, chosen = 100, []
    for week in orders.reshape(-1, 7).astype(int):
        early = None
        for day, wanted in enumerate(week):
            if early is not None and day == early + 1:
                stock += 30
            if day == 3:
                stock += 210 + (30 if early is None else 0)
            stock = max(0, stock - wanted)
            if day < 2 and early is None and stock < threshold:
                early = day
        chosen.append(early)
    return chosen


def plan_or_policy(months=8):
    results = policy(replications=200)
    plot = []
    for left, title in ((92, "Best plan"), (374, "Policy")):
        plot.append(label(left + 118, 24, title, INK, "middle", "heading"))
        for week in range(4):
            plot.append(label(left + 32 + 58 * week, 54, f"Wk {week + 1}", MUTED, "middle"))
    for month in range(months):
        y = 84 + 34 * month
        chosen = expedited_days(results.demand.prefix(0, month))
        assert sum(day is not None for day in chosen) == results.expedited.values[0, month]
        plot.append(label(8, y, f"Month {month + 1}", INK))
        for left, days in ((92, (None, None, None, 1)), (374, chosen)):
            for week, day in enumerate(days):
                x = left + 5 + 58 * week
                paid = day is not None
                plot.append(box(x, y - 13, 54, 26, BLUE if paid else "#f4f6f8",
                                BLUE if paid else GRID))
                plot.append(label(x + 27, y, ("Mon", "Tue")[day] if paid else "–",
                                  "white" if paid else MUTED, "middle"))
    save("plan_or_policy", 84 + 34 * months, "The best plan and the policy in eight months",
         "The plan expedites on Tuesday of week 4 in every month. The policy expedites in "
         "different weeks, depending on the stock.", plot)


def rollout():
    """Two options, a few futures each, and the average that decides."""
    rng = np.random.default_rng(4)
    plot = [label(8, 24, "Imagine many futures for each option", INK, style="heading"),
            box(8, 150, 112, 60), label(64, 170, "The plant", INK, "middle", "name"),
            label(64, 191, "right now", MUTED, "middle")]
    for y, name, color, soft, cost in (
            (102, "Make Lemon", BLUE, SOFT, "Average cost: low"),
            (258, "Wait", ORANGE, SOFT_ORANGE, "Average cost: high")):
        angle = np.arctan2(y - 180, 48)
        plot += [line(120, 180, 162, y - 7 * sin(angle), MUTED, 2), head(168, y, angle),
                 box(170, y - 22, 116, 44, soft, color), label(228, y, name, INK, "middle", "name")]
        for _ in range(9):
            steps = np.r_[0, np.cumsum(rng.normal(0, 7.5, 14))]
            path = np.clip(y + steps, y - 58, y + 58)
            plot.append(curve(296 + np.arange(15) * 12, path, color, 1.4))
        plot += [label(478, y - 10, cost, INK, style="name"),
                 label(478, y + 12, "over all futures", MUTED)]
    plot += [label(382, 342, "the next three weeks", MUTED, "middle"),
             label(478, 180, "Take the lower one", BLUE, style="name")]
    save("rollout", 362, "A look-ahead with many futures",
         "From the current state, each option is followed through several imagined futures. "
         "The option with the lowest average cost is chosen.", plot)


def tuning_threshold():
    """The monthly cost for every threshold, with the ones we had tried by hand."""
    levels = np.arange(0, 101, 5)
    warehouse = Warehouse()
    warehouse.demand = cb.inputs.generated(DemandForecast(HISTORY))
    warehouse.threshold = cb.sweep(*levels.tolist())
    study = cb.Experiment(warehouse, window=cb.Window(duration=7 * WEEKS),
                          replications=100_000, seed=42)
    mean = study.run(on_failure="raise")[warehouse].cost.mean()

    def x(threshold):
        return 62 + np.asarray(threshold) * 5.5

    def y(euros):
        return 290 - (np.asarray(euros) - 800) * 1.2

    plot = [label(8, 24, "Mean cost per month (euros)", style="heading")]
    for tick in range(800, 1001, 50):
        plot += [line(x(0), y(tick), x(100), y(tick)), label(52, y(tick), f"{tick:,}", MUTED, "end")]
    for tick in range(0, 101, 20):
        plot.append(label(x(tick), 314, tick, MUTED, "middle"))
    plot += [label(x(50), 342, "Bring a pallet forward below this many cases", MUTED, "middle"),
             curve(x(levels), y(mean), BLUE)]
    for tried, dx, dy in ((0, 14, -4), (40, 12, 16), (60, 6, 22)):
        cost = mean[tried // 5]
        plot += [dot(x(tried), y(cost), MUTED, 6), label(x(tried) + dx, y(cost) + dy, f"Tried: {tried}", INK)]
    plot += [dot(x(30), y(mean[6]), ORANGE, 7),
             label(x(30), y(mean[6]) + 24, "Best: 30", INK, "middle", "name")]
    save("tuning_threshold", 358, "Monthly cost for every expediting threshold",
         "The cost falls until a threshold of 30 cases and rises after it.", plot)


if __name__ == "__main__":
    tuning_threshold()
    decision_loop()
    plan_or_policy()
    rollout()
