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
from tutorial import (
    bottling_learning as learning, bottling_lookahead as lookahead, bottling_stress as stress,
    bottling_value as value)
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


def number_of_futures():
    models = lookahead.fit()
    counts = (1, 3, 10, 30, 100, 300)
    rule = lookahead.simulate(lookahead.rule("No forecast"), models).cost.mean()[0]
    average = lookahead.simulate(lookahead.planner(1, spread=0.0), models).cost.mean()[0]
    costs = [lookahead.simulate(lookahead.planner(n), models).cost for n in counts]
    mean = np.array([cost.mean()[0] for cost in costs])
    print("rule", rule.round(), "average", average.round(), dict(zip(counts, mean.round())))

    def x(n):
        return 90 + np.log10(np.asarray(n)) * 215

    def y(euros):
        return 280 - (np.asarray(euros) - 11000) * 0.05

    top = int(np.ceil(max(mean.max(), average) / 1000) * 1000)
    plot = [label(8, 24, "Mean cost per week (euros)", style="heading")]
    for tick in range(11000, top + 1, 1000):
        plot.extend([line(x(1), y(tick), x(300), y(tick)),
                     label(68, y(tick), f"{tick:,}", MUTED, "end")])
    for n in counts:
        plot.append(label(x(n), 305, n, MUTED, "middle"))
    plot.append(label(x(17), 332, "Imagined futures per decision", MUTED, "middle"))
    for value, color, text in ((rule, INK, "Tuned rule"), (average, ORANGE, "One average future")):
        plot.extend([line(x(1), y(value), x(300), y(value), color, 2),
                     label(x(300), y(value) - 13, text, INK, "end", "name")])
    plot.append(curve(x(counts), y(mean), BLUE, 2.5))
    plot.extend(dot(x(n), y(value), BLUE, 5) for n, value in zip(counts, mean))
    plot.append(label(x(300), y(mean[4]) - 16, "Random futures", INK, "end", "name"))
    save("bottling_futures", 350, "Weekly cost by number of imagined futures",
         "With a few futures the planner costs more than the tuned rule. From about "
         "thirty it costs less, and the gain levels off.", plot)


def choice_maps():
    *_, (_, model) = value.learn()
    days = np.arange(0.25, 14, 0.5)
    lemon, cola = np.meshgrid(days, days, indexing="ij")
    n = lookahead.N
    states = np.ones((cola.size, 3 * n))
    states[:, 0], states[:, 1], states[:, 2:n] = cola.ravel(), lemon.ravel(), 8.0
    states[:, 2 * n:] = np.eye(n)[0]                # the line is set up for Cola
    surprises = np.random.default_rng(3).normal(size=(200_000, lookahead.AHEAD, n))
    maps = {"Planner, 100 futures": value.option_costs(states, surprises),
            "Learned": model.predict(states)}
    colors = (BLUE, ORANGE, "#1f9e77", GRID)
    cell = 9.4
    plot = [label(8, 24, "Next drink when the line is set up for Cola", style="heading")]
    for k, (color, text) in enumerate(zip(colors, ("Cola", "Lemon", "Another drink", "Wait"))):
        plot.extend([f'<rect x="{10 + 125 * k}" y="50" width="12" height="12" fill="{color}"/>',
                     label(28 + 125 * k, 56, text)])
    for k, (name, costs) in enumerate(maps.items()):
        left, base = 50 + 305 * k, 375
        plot.append(label(left, 92, name, INK, style="name"))
        option = costs.argmin(axis=1)
        kind = np.where(option == 0, 3, np.minimum((option - 1) // len(lookahead.SIZES), 2))
        for row, column in np.ndindex(cola.shape):
            plot.append(f'<rect x="{left + column * cell:.1f}" y="{base - (row + 1) * cell:.1f}" '
                        f'width="{cell - 0.6:.1f}" height="{cell - 0.6:.1f}" '
                        f'fill="{colors[kind[row * len(days) + column]]}"/>')
        for tick in range(0, 15, 2):
            plot.append(label(left + tick * 2 * cell, base + 14, tick, MUTED, "middle"))
            plot.append(label(left - 8, base - tick * 2 * cell, tick, MUTED, "end"))
        plot.append(label(left + 14 * cell, base + 36, "Days of Cola in stock", MUTED, "middle"))
    plot.append(f'<text transform="translate(14 {375 - 14 * cell:.0f}) rotate(-90)" '
                f'text-anchor="middle" fill="{MUTED}">Days of Lemon in stock</text>')
    save("bottling_choices", 428, "Which drink each policy makes next",
         "The planner's choices are speckled, with different drinks in almost identical "
         "states. The learned policy's choices form a few connected regions.", plot)


def stress_test():
    models, policies = value.fit(), stress.candidates()
    colors = {"Safety": "#8c2f6b", "Planner": ORANGE, "Network": BLUE, "Guarded": "#1f9e77"}

    def x(euros):
        return 215 + (np.asarray(euros) + 3000) * 0.0148

    bottom = 100 + 34 * len(stress.CONDITIONS)
    plot = [label(8, 24, "Change in weekly cost against the rule (euros)", style="heading")]
    names = ("Safety stock", "Planner", "Network", "Network with guard")
    for k, (color, text) in enumerate(zip(colors.values(), names)):
        plot.extend([dot(16 + 110 * k, 56, color, 6), label(30 + 110 * k, 56, text)])
    for tick in range(0, 20001, 5000):
        plot.extend([line(x(tick), 80, x(tick), bottom, INK if tick == 0 else GRID,
                          1.5 if tick == 0 else 1),
                     label(x(tick), bottom + 18, f"{tick:+,d}" if tick else "0",
                           MUTED, "middle")])
    for row, (title, condition) in enumerate(stress.CONDITIONS.items()):
        cost = {}
        for name, policy in policies.items():
            plant, results = stress.simulate(policy, condition, models)
            cost[name] = results[plant].cost.values[0]
        y = 100 + 34 * row
        plot.append(label(8, y, title))
        for k, (name, color) in enumerate(colors.items()):
            change = stress.interval(cost["Rule"], cost[name])[0]
            plot.append(dot(x(change), y - 9 + 6 * k, color, 4))
        print(title, {name: round(values.mean()) for name, values in cost.items()}, flush=True)
    save("bottling_stress", bottom + 36, "Cost of each policy against the rule under stress",
         "Changes to the plant move the costs by a few thousand euros at most. A stuck "
         "forecast costs the planner and the network far more, unless a guard ignores it.", plot)


def scoreboard():
    costs = value.scoreboard()
    print({name: round(cost) for name, cost in costs.items()})
    plot = [label(8, 24, "Cost per week on the same 500 quarters (euros)", style="heading")]
    for k, (name, cost) in enumerate(costs.items()):
        y = 62 + 36 * k
        color = ORANGE if name.startswith("Plan tuned") else BLUE
        plot.extend([label(8, y, name),
                     f'<rect x="196" y="{y - 11}" width="{cost * 0.0166:.1f}" height="22" rx="3" '
                     f'fill="{color}"/>',
                     label(204 + cost * 0.0166, y, f"{cost:,.0f}", INK, style="name")])
    plot.extend([f'<rect x="196" y="310" width="14" height="14" rx="3" fill="{ORANGE}"/>',
                 label(216, 317, "Fixed order", MUTED),
                 f'<rect x="336" y="310" width="14" height="14" rx="3" fill="{BLUE}"/>',
                 label(356, 317, "Looks before it decides", MUTED)])
    save("bottling_scoreboard", 338, "Weekly cost of every policy in the book",
         "The plan tuned on averages costs most. Tuning it and then replacing it by a rule "
         "save far more than all the later steps together.", plot)


def campaign_beliefs(replication=6):
    """What marketing believes about the three new campaigns during one year."""
    history = learning.beliefs(*learning.one_year(replication))
    n = len(history)

    def y(effect):
        return 266 - (np.asarray(effect) - 1) * 108

    plot = [label(8, 24, "What marketing believes about each new campaign", style="heading")]
    for effect in (1.0, 1.5, 2.0, 2.5):
        plot.append(label(34, y(effect), f"{effect:.1f}", MUTED, "end"))
    for k in (1, 2, 3):
        left = 44 + (k - 1) * 200

        def x(promotion):
            return left + np.asarray(promotion) * 184 / (n - 1)

        plot.extend(line(x(0), y(effect), x(n - 1), y(effect)) for effect in (1.0, 1.5, 2.5))
        mean, doubt = history[:, 0, k], history[:, 1, k]
        steps = np.repeat(np.arange(n), 2)[1:]
        mean, doubt = np.repeat(mean, 2)[:-1], np.repeat(doubt, 2)[:-1]
        plot.extend([ribbon(x(steps), y(mean - doubt), y(mean + doubt), BLUE_BAND),
                     line(x(0), y(2), x(n - 1), y(2), ORANGE, 2, "6 4"),
                     curve(x(steps), y(mean), BLUE, 2.5),
                     label(left, 52, f"Campaign {'ABC'[k - 1]}", INK, style="name")])
        for tick in (0, 10, 20, 30):
            plot.append(label(x(tick), 284, tick, MUTED, "middle"))
    plot.extend([label(330, 308, "Promotions so far this year", MUTED, "middle"),
                 label(454, y(1.12), "Dashed: the familiar one", MUTED)])
    save("campaign_beliefs", 324, "Beliefs about three new campaigns during one year",
         "Campaigns A and B are tried once, look poor and are dropped. Campaign C looks good, "
         "is used for the rest of the year, and the doubt about it shrinks.", plot)


def campaign_horizons():
    """The value of trying new campaigns, for three lengths of time."""
    def x(bonus):
        return 66 + np.asarray(bonus) * 150

    def y(euros):
        return 190 - np.asarray(euros) * 0.145

    plot = [label(8, 24, "Profit against the familiar campaign only (euros a week)", style="heading")]
    for tick in range(-600, 901, 300):
        plot.extend([line(x(0), y(tick), x(3), y(tick), INK if tick == 0 else GRID),
                     label(56, y(tick), f"{tick:+,d}" if tick else "0", MUTED, "end")])
    for tick in (0, 0.5, 1, 1.5, 2, 2.5, 3):
        plot.append(label(x(tick), 300, tick, MUTED, "middle"))
    plot.append(label(x(1.5), 326, "Bonus for doubt", MUTED, "middle"))
    for name, weeks, color in (("Two years", 104, "#1b7f6b"), ("One year", 52, BLUE),
                               ("One quarter", 13, ORANGE)):
        change, _ = learning.horizons(weeks)
        plot.extend([curve(x(learning.BONUSES), y(change), color),
                     *(dot(x(b), y(c), color, 4.5) for b, c in zip(learning.BONUSES, change)),
                     label(x(3) + 10, y(change[-1]), name, INK, style="name")])
    save("campaign_horizons", 342, "The value of trying new campaigns",
         "Over one quarter, trying new campaigns only costs money. Over one or two years a "
         "bonus between 0.5 and 1 earns most.", plot)


def trial_quarters():
    """The saving in the same quarters and between different quarters."""
    old, new = stress.pilot_costs()
    other = np.random.default_rng(0).permutation(new)
    edges = np.arange(-15000, 15001, 1000)

    def x(euros):
        return 320 + np.asarray(euros) * 0.0198

    plot = [label(8, 24, "Saving with the new policy (euros a week)", style="heading")]
    for k, (name, saving) in enumerate((("In the same quarters", old - new),
                                        ("Between two different quarters", old - other))):
        base = 190 + 170 * k
        share = np.histogram(np.clip(saving, -14999, 14999), edges)[0] / len(saving)
        plot.append(label(8, base - 122, name, INK, style="name"))
        for left, part in zip(edges[:-1], share):
            plot.append(f'<rect x="{x(left) + 1:.1f}" y="{base - part * 330:.1f}" width="17.8" '
                        f'height="{part * 330:.1f}" fill="{ORANGE if left < 0 else BLUE}"/>')
        plot.extend([line(x(-15000), base, x(15000), base, MUTED),
                     label(x(-14500), base - 60, f"Looks worse: {(saving < 0).mean():.0%}", INK),
                     label(x(14500), base - 60, f"Looks better: {(saving > 0).mean():.0%}", INK, "end")])
        print(name, share.max())
    for tick in range(-10000, 10001, 5000):
        plot.append(label(x(tick), 380, f"{tick:+,d}" if tick else "0", MUTED, "middle"))
    save("bottling_trial", 398, "The saving in the same and in different quarters",
         "In the same quarters the new policy is cheaper in 86% of cases. Between different "
         "quarters the savings are spread so widely that it looks worse one time in three.", plot)


if __name__ == "__main__":
    campaign_beliefs()
    campaign_horizons()
    scoreboard()
    trial_quarters()
    stress_test()
    choice_maps()
    number_of_futures()
    forecast_value()
    plan_and_reality()
    start_levels()
