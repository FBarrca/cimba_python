"""Rebuild the figures for the bottling chapters.

Run ``uv run --extra sklearn python -m docs.static.diagrams.make_decision_diagrams``
from the repository root.
"""

import numpy as np

import cimba as cb
from docs.static.diagrams.make_forecast_diagrams import (
    GRID, INK, MUTED, curve, dot, label, line, ribbon, save)
from tutorial.bottling import (
    SCENARIOS, WINDOW, FixedSequence, Plant, bind, simulate)
from tutorial.bottling_forecast import study
from tutorial.bottling_policies import MostUrgent

BLUE, ORANGE = "#2a78d6", "#bd4717"
BLUE_BAND, ORANGE_BAND = "#d5e5f8", "#f6dccf"


def lemon_stock(scenario, replications):
    plant = bind(Plant(FixedSequence()), *SCENARIOS[scenario])
    lemon = plant.drinks[1]
    lemon.stock = cb.FractionalContainer()
    lemon.stock.capture()
    results = simulate(plant, replications)
    costs = results[plant].cost.values[0]
    r = np.abs(costs - np.median(costs)).argmin()
    times, level = results[lemon].stock.trial(0, r)
    # Twice a day is plenty for the width of the figure.
    days = np.arange(WINDOW.warmup, WINDOW.warmup + WINDOW.duration, 0.5)
    print(scenario, "median replication", r, costs[r].round())
    return days - days[0], level[np.searchsorted(times, days, side="right") - 1]


def plan_and_reality():
    traces = [("Everything average", INK, "In the plan"),
              ("+ demand shifts", BLUE, "Simulated")]
    drawn = [(lemon_stock(name, 1 if k == 0 else 500), color, text)
             for k, (name, color, text) in enumerate(traces)]
    plot = [label(8, 24, "Pallets of Lemon in stock", style="heading")]
    for k, ((days, level), color, text) in enumerate(drawn):
        base = 210 + 185 * k

        def x(day):
            return 58 + np.asarray(day) * 6.8

        def y(pallets):
            return base - np.asarray(pallets) * 0.5

        plot.append(label(58, base - 140, text, INK, style="name"))
        for tick in (0, 100, 200):
            plot.extend([line(x(0), y(tick), x(84), y(tick), MUTED if tick == 0 else GRID),
                         label(46, y(tick), tick, MUTED, "end")])
        plot.append(curve(x(days), y(level), color, 2))
        print(text, "days empty", (level < 1).mean().round(3), "max", level.max())
    for week in range(0, 13, 2):
        plot.append(label(58 + week * 7 * 6.8, 420, week, MUTED, "middle"))
    plot.append(label(343, 446, "Week", MUTED, "middle"))
    save("bottling_stock", 462, "Lemon stock in the plan and in a simulated quarter",
         "In the plan stock falls and refills in a regular pattern and never runs out. "
         "In the simulated quarter it runs out several times.", plot)


def start_levels():
    levels = np.arange(1.5, 14.01, 0.5)
    curves = []
    for policy, target in ((FixedSequence(), 12.0), (MostUrgent(), 9.5)):
        policy.start, policy.target = cb.sweep(*levels), target
        plant = bind(Plant(policy))
        cost = simulate(plant, 1000)[plant].cost
        curves.append((cost.mean(), *cost.summary().confidence_interval(0.95)))

    def x(days):
        return 62 + (np.asarray(days) - 1.5) * 44

    def y(euros):
        return 350 - (np.asarray(euros) - 8000) * 0.0232

    top = 20000
    plot = [label(8, 24, "Mean cost per week (euros)", style="heading")]
    for tick in range(8000, top + 1, 2000):
        plot.extend([line(x(1.5), y(tick), x(14), y(tick)),
                     label(52, y(tick), f"{tick:,}", MUTED, "end")])
    for tick in range(2, 15, 2):
        plot.append(label(x(tick), 375, tick, MUTED, "middle"))
    plot.append(label(x(7.75), 402, "Start a run below this many days of cover", MUTED, "middle"))
    for (mean, low, high), color, band, name in zip(
            curves, (ORANGE, BLUE), (ORANGE_BAND, BLUE_BAND), ("Fixed sequence", "Most urgent")):
        seen = mean < top
        plot.extend([ribbon(x(levels[seen]), y(high[seen]), y(low[seen]), band),
                     curve(x(levels[seen]), y(mean[seen]), color, 2.5)])
        best = mean.argmin()
        plot.extend([dot(x(levels[best]), y(mean[best]), color, 6),
                     label(x(levels[best]), y(mean[best]) + 24, name,
                           INK, "middle", "name")])
        print(name, dict(zip(levels.tolist(), mean.round().tolist())))
    save("bottling_start", 420, "Mean weekly cost by start level for both policies",
         "The most urgent rule costs least when runs start at about 4.5 days of cover. "
         "The fixed sequence needs about 10 days and still costs more.", plot)


def forecast_value():
    costs = {name: days.cost.values[0] for name, _, days in study()}
    base = costs["No forecast"]
    rows = [("Recent orders", "Orders, full trust", "Orders, tuned"),
            ("Orders and calendar", "Calendar, full trust", "Calendar, tuned"),
            ("Known demand", None, "Known demand, tuned")]

    def x(euros):
        return 440 + np.asarray(euros) * 0.28

    plot = [label(8, 24, "Change in weekly cost against no forecast (euros)", style="heading")]
    for k, (color, text) in enumerate(((ORANGE, "Full trust"), (BLUE, "Tuned trust"))):
        plot.extend([dot(16 + 130 * k, 56, color, 6), label(30 + 130 * k, 56, text)])
    for tick in range(-800, 601, 200):
        plot.extend([line(x(tick), 80, x(tick), 270, INK if tick == 0 else GRID,
                          1.5 if tick == 0 else 1),
                     label(x(tick), 290, f"{tick:+d}" if tick else "0", MUTED, "middle")])
    for k, (text, *names) in enumerate(rows):
        y = 110 + 65 * k
        plot.append(label(8, y, text))
        for name, color in zip(names, (ORANGE, BLUE)):
            if name is None:
                continue
            change = cb.Samples(np.stack((base, costs[name]))).compare(a=0, b=1)
            low, high = change.confidence_interval(0.95)
            plot.extend([line(x(low), y, x(high), y, color, 3),
                         dot(x(change.difference), y, color, 6),
                         label(x(change.difference), y + 22, f"{change.difference:+,.0f}",
                               INK, "middle")])
    save("bottling_forecast", 310, "What each forecast is worth to the plant",
         "Both forecasts raise the cost when trusted fully. With tuned trust, only the "
         "forecast that knows the calendar lowers it. Known demand lowers it most.", plot)


if __name__ == "__main__":
    forecast_value()
    plan_and_reality()
    start_levels()
