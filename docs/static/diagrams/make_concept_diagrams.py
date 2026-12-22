"""Rebuild the concept figures of the tutorial.

Run ``uv run python -m docs.static.diagrams.make_concept_diagrams`` from the
repository root.
"""

from math import cos, pi, sin

import numpy as np

import cimba as cb
from docs.static.diagrams.make_forecast_diagrams import (
    BLUE, GRID, INK, MUTED, ORANGE, TEAL, curve, dot, label, line, rect, save)
from tutorial.forecasting import HISTORY, WEEKS, DemandForecast, Warehouse
from tutorial import delivery_classifier, parcel_forecast, rush_orders
from tutorial.bottling import (
    DRINKS, LINE_VARIED, ORDERS_VARIED, SHIFTING, WINDOW, FixedSequence, Plant, Policy, bind, simulate)
from tutorial.bottling_policies import MostUrgent
from tutorial.multi_echelon_inventory import (
    DURATION, WARMUP, MultiEchelonInventory, bind_history, load_data)
from tutorial.plan_or_policy import policy
from tutorial.tut_5_1 import SIMULATION_TIME, AssemblyLine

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


def bar(x, y, w, h, fill, stroke="none"):
    return (f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="3" '
            f'fill="{fill}" stroke="{stroke}"/>')


def arrow(x1, y1, x2, y2, color=MUTED, width=2):
    angle = np.arctan2(y2 - y1, x2 - x1)
    return [line(x1, y1, x2 - 6 * cos(angle), y2 - 6 * sin(angle), color, width),
            head(x2, y2, angle, color)]


def preempt_or_interrupt():
    """What each one does to a job that is using a machine."""
    plot = [label(8, 24, "Two ways to disturb a job", style="heading")]
    for y, name, event, after, note, color, soft in (
            (96, "Preempted", "Urgent order takes the machine", "No machine: ask again",
             "Signal -1", ORANGE, SOFT_ORANGE),
            (226, "Interrupted", "The supervisor calls", "Still has it: decide what to do",
             "Signal -2", BLUE, SOFT)):
        plot += [label(8, y - 32, name, INK, style="name"),
                 box(8, y - 12, 236, 48, SOFT, BLUE),
                 label(126, y + 12, "Job has the machine", INK, "middle"),
                 line(262, y - 30, 262, y + 54, color, 3, "6 4"),
                 label(276, y - 32, event, INK),
                 box(280, y - 12, 352, 48, "white" if color == ORANGE else soft, color),
                 label(456, y + 12, after, INK, "middle"),
                 label(276, y + 58, f"{note}: the wait ends early", MUTED)]
    save("preempt_or_interrupt", 306, "Preempting and interrupting a job",
         "A preempted job loses its machine and must ask again. An interrupted job keeps its "
         "machine and decides whether to go on.", plot)


def patience():
    """The three things a waiting visitor can wake up for."""
    def x(minute):
        return 60 + minute * 18.5

    plot = [label(8, 24, "One visitor in a line, asleep until something happens", style="heading"),
            box(x(0), 66, x(28) - x(0), 40, SOFT, BLUE),
            label(x(14), 86, "Asleep in cb.suspend()", INK, "middle", "name"),
            label(x(0), 50, "Joins the line", MUTED, "middle")]
    for minute, y, name, what, color in (
            (8, 262, "The ride is ready", "signal 0: get off and walk on", BLUE),
            (16, 206, "First alarm", "signal 17: is another line shorter?", TEAL),
            (28, 150, "Last alarm", "signal 42: give up and leave", ORANGE)):
        side = "start" if minute < 20 else "end"
        nudge = 12 if minute < 20 else -12
        plot += [line(x(minute), 106, x(minute), y + 22, color, 2, "5 4"), dot(x(minute), 106, color, 6),
                 label(x(minute) + nudge, y - 4, name, INK, side, "name"),
                 label(x(minute) + nudge, y + 18, what, MUTED, side)]
    save("patience", 300, "What wakes a waiting visitor",
         "A visitor sleeps in a line. A ride, an alarm to look for a shorter line and an alarm "
         "to give up can each wake it. The first one decides what happens.", plot)


def tide_and_ship():
    """A ship that waits for deep enough water. The curve is an illustration."""
    hours = np.linspace(0, 24, 241)

    def depth(hour):
        return 13 + 2.2 * np.sin(2 * pi * (np.asarray(hour) - 3) / 12.4)

    def x(hour):
        return 62 + np.asarray(hour) * 20

    def y(metres):
        return 280 - (np.asarray(metres) - 10) * 33

    arrives, needed = 9, 14.0
    checks = np.arange(arrives, 25)
    enters = checks[depth(checks) >= needed][0]
    plot = [label(8, 24, "Water depth (metres)", style="heading")]
    for tick in range(10, 17, 2):
        plot += [line(x(0), y(tick), x(24), y(tick)), label(50, y(tick), tick, MUTED, "end")]
    for tick in range(0, 25, 4):
        plot.append(label(x(tick), 302, tick, MUTED, "middle"))
    plot += [label(x(12), 328, "Hour", MUTED, "middle"),
             rect(x(arrives), y(16), x(enters) - x(arrives), y(10) - y(16), SOFT_ORANGE),
             label((x(arrives) + x(enters)) / 2, y(15.6), "Ship waits", INK, "middle", "name"),
             line(x(0), y(needed), x(24), y(needed), ORANGE, 2, "6 4"),
             curve(x(hours), y(depth(hours)), BLUE, 3)]
    for hour in checks[checks <= enters]:
        plot.append(dot(x(hour), y(depth(hour)), TEAL if hour == enters else ORANGE, 5.5))
    plot += [label(x(24) + 8, y(needed) - 9, "The ship", INK), label(x(24) + 8, y(needed) + 9, "needs 14 m", INK),
             label(x(enters) + 10, y(13.3), "Enters", INK, "start", "name")]
    save("tide_and_ship", 344, "A ship waits for the tide",
         "The ship arrives at hour 9, when the water is too shallow. Each hour the tide signals "
         "and the ship checks the depth. It enters at the first hour that is deep enough.", plot)


def assembly_wip():
    """Parts in the line for each upgrade of chapter 5."""
    traces = []
    for means in ((5.0, 7.0, 4.0), (5.0, 2.5, 4.0), (2.5, 2.5, 4.0), (2.5, 2.5, 2.5)):
        model = AssemblyLine()
        for station, mean in zip((model.station_1, model.station_2, model.station_3), means):
            station.processing_time = cb.inputs.dist.exponential(mean=mean)
        results = cb.Experiment(model, window=cb.Window(duration=SIMULATION_TIME), seed=45).run(
            on_failure="raise")
        times, level = results[model].system.trial(0, 0)
        grid = np.linspace(0, SIMULATION_TIME, 201)
        traces.append((grid, level[np.maximum(np.searchsorted(times, grid, side="right") - 1, 0)]))
    top = 2200

    def x(minute):
        return 66 + np.asarray(minute) * 0.0385

    def y(parts):
        return 300 - np.asarray(parts) * 0.112

    plot = [label(8, 24, "Parts in the line", style="heading")]
    for tick in range(0, top + 1, 500):
        plot += [line(x(0), y(tick), x(10_000), y(tick)), label(54, y(tick), f"{tick:,}", MUTED, "end")]
    for tick in range(0, 10_001, 2500):
        plot.append(label(x(tick), 322, f"{tick:,}", MUTED, "middle"))
    plot.append(label(x(5000), 350, "Simulated minutes", MUTED, "middle"))
    for (grid, level), color, name in zip(
            traces, (ORANGE, "#8c2f6b", BLUE, TEAL),
            ("As it is", "Station 2 faster", "1 and 2 faster", "All three faster")):
        plot += [curve(x(grid), y(level), color, 2.5),
                 label(x(10_000) + 10, y(level[-1]) - 4, name, INK, style="name")]
    save("assembly_wip", 366, "Parts in the line over time for four designs",
         "With one or two faster stations the number of parts still grows all the time. With "
         "three faster stations it stays low.", plot)


def supply_network():
    """The network of chapter 6 with the service level of each node."""
    network = MultiEchelonInventory()
    bind_history(network, *load_data())
    result = cb.Experiment(network, replications=20, seed=123,
                           window=cb.Window(warmup=WARMUP, duration=DURATION)).run()
    served = [result[node].service_level.mean()[0] for node in network.facilities]
    places = [(8, 128, "0 Source", "Never runs out"), (178, 128, "1 Distribution", None),
              (500, 40, "2 Store", None), (348, 196, "3 Warehouse", "No customers"),
              (500, 128, "4 Store", None), (500, 264, "5 Store", None)]
    plot = [label(8, 24, "Share of demand met from stock", style="heading")]
    for a, b in ((0, 1), (1, 2), (1, 3), (3, 4), (3, 5)):
        (xa, ya, *_), (xb, yb, *_) = places[a], places[b]
        plot += arrow(xa + 132, ya + 28, xb - 4, yb + 28)
    for node, (x, y, name, note) in enumerate(places):
        poor = note is None and served[node] < 0.5
        plot += [box(x, y, 132, 58, SOFT_ORANGE if poor else SOFT, ORANGE if poor else BLUE),
                 label(x + 66, y + 19, name, INK, "middle", "name"),
                 label(x + 66, y + 41, note or f"{served[node]:.0%}", INK if note is None else MUTED,
                       "middle")]
    save("supply_network", 336, "The supply network and how well each node serves its customers",
         "Goods flow from a source to a distribution centre, then to a store and a warehouse, "
         "and from the warehouse to two more stores. The last two stores meet less than a third "
         "of their demand.", plot)


def parcel_decision():
    """The average cost of booking and of not booking, for every forecast."""
    _, errors = parcel_forecast.fit(parcel_forecast.HISTORY)
    forecasts = np.arange(120, 165.1, 0.5)
    actual = np.rint(forecasts[:, None] + errors)
    skip = 4 * np.maximum(0, actual - 140).mean(axis=1)
    book = 36 + 4 * np.maximum(0, actual - 180).mean(axis=1)
    naive = 4 * np.maximum(0, forecasts - 140)
    even = forecasts[np.argmax(skip > book)]
    print("parcel break-even", even, "forecast 140 and 145", skip[[40, 50]])

    def x(parcels):
        return 60 + (np.asarray(parcels) - 120) * 12.4

    def y(euros):
        return 310 - np.asarray(euros) * 2.5

    shown = skip <= 100
    plot = [label(8, 24, "Average cost of the afternoon (euros)", style="heading")]
    for tick in range(0, 101, 20):
        plot += [line(x(120), y(tick), x(165), y(tick)), label(48, y(tick), tick, MUTED, "end")]
    for tick in range(120, 166, 10):
        plot.append(label(x(tick), 332, tick, MUTED, "middle"))
    seen = naive <= 100
    plot += [label(x(142), 358, "Forecast at noon (parcels)", MUTED, "middle"),
             curve(x(forecasts[seen]), y(naive[seen]), MUTED, 1.5),
             curve(x(forecasts), y(book), BLUE), curve(x(forecasts[shown]), y(skip[shown]), ORANGE),
             label(x(121), y(book[0]) - 15, "Book the sorter", INK, style="name"),
             label(x(150), y(80), "Don't book", INK, "end", "name"),
             label(x(157), y(56), "If the forecast", MUTED),
             label(x(157), y(56) + 18, "were exact", MUTED),
             dot(x(even), y(36), INK, 6),
             label(x(even) + 12, y(36) + 22, f"Break-even: about {np.ceil(even):.0f}", INK, style="name")]
    save("parcel_decision", 374, "When does booking the sorter pay?",
         "Booking costs 36 euros. Not booking costs little at a low forecast and more at a high "
         "one. The two are equal at a forecast of about 147 parcels.", plot)


def delivery_risk():
    """The chance of a missed delivery through the day, and the three routes."""
    classifier = delivery_classifier.fit(delivery_classifier.HISTORY)
    minutes = np.arange(0, 361, 5)
    risk = classifier.predict_proba(minutes[:, None])[:, 1]

    def x(minute):
        return 62 + np.asarray(minute) * 1.5

    def y(share):
        return 250 - np.asarray(share) * 330

    plot = [label(8, 24, "Chance that nobody is home", style="heading"),
            rect(x(300), y(0.6), x(360) - x(300), y(0) - y(0.6), SOFT_ORANGE),
            label(x(330), y(0.57), "Overtime", INK, "middle", "name")]
    for tick in (0, 0.2, 0.4, 0.6):
        plot += [line(x(0), y(tick), x(360), y(tick)), label(50, y(tick), f"{tick:.0%}", MUTED, "end")]
    for hour in range(7):
        plot.append(label(x(60 * hour), 270, f"{14 + hour}:00", MUTED, "middle"))
    plot.append(curve(x(minutes), y(risk), BLUE))
    for minute, tries, misses in delivery_classifier.HISTORY:
        plot.append(dot(x(minute), y(misses / tries), INK, 5))
    routes = delivery_classifier.simulate(classifier, replications=2000)
    for k, departure in enumerate(delivery_classifier.DEPARTURES):
        # Twelve stops of 12 minutes on the road, and 2 or 6 minutes at the door.
        length = 12 * 12 + 12 * 6 - 4 * routes.missed.mean()[k]
        row = 304 + 30 * k
        plot += [bar(x(departure), row - 9, length * 1.5, 18, TEAL),
                 label(x(departure) + 8, row, f"Leave at {14 + departure // 60}:00", "white")]
    save("delivery_risk", 388, "The chance of a missed delivery and three routes",
         "The chance falls from about half at 14:00 to 5% at 20:00. A van that leaves at 16:00 "
         "meets more people at home, but works into overtime after 19:00.", plot)


def rush_calibration():
    """Does a risk of 30% go wrong in 30% of the jobs?"""
    rows, late = rush_orders.job_log()
    predicted, happened = rush_orders.calibration(rush_orders.fit(rows[:1000], late[:1000]))
    print("calibration", np.c_[predicted, happened].round(3).tolist())

    def x(share):
        return 200 + np.asarray(share) * 300

    def y(share):
        return 350 - np.asarray(share) * 300

    plot = [label(8, 24, "Jobs that were really late", style="heading"),
            rect(x(0), y(1), x(0.3) - x(0), y(0) - y(1), SOFT),
            label(x(0.15), y(0.94), "Accept", INK, "middle", "name"),
            label(x(0.42), y(0.94), "Refuse", INK, "middle", "name")]
    for tick in (0, 0.2, 0.4, 0.6, 0.8, 1):
        plot += [line(x(0), y(tick), x(1), y(tick)),
                 label(x(0) - 12, y(tick), f"{tick:.0%}", MUTED, "end"),
                 label(x(tick), 372, f"{tick:.0%}", MUTED, "middle")]
    plot += [line(x(0), y(0), x(1), y(1), MUTED, 1.5, "6 4"),
             label(x(0.62), y(0.52), "A perfect match", MUTED),
             line(x(0.3), y(0), x(0.3), y(1), BLUE, 2),
             label(x(0.5), 398, "Risk that the classifier predicted", MUTED, "middle")]
    plot += [dot(x(a), y(b), ORANGE, 6) for a, b in zip(predicted, happened)]
    save("rush_calibration", 414, "Predicted risk against what happened",
         "Jobs with a higher predicted risk were late more often, and the shares lie close to "
         "the diagonal.", plot)


def cost_ladder():
    """The table of chapter 16 as bars."""
    rows = [("Everything average", 6179), ("+ line stops vary", 6791),
            ("+ orders vary", 11721), ("+ demand shifts", 19188)]
    plot = [label(8, 24, "Cost per week of the same plan (euros)", style="heading")]
    for k, (name, cost) in enumerate(rows):
        y = 62 + 42 * k
        plot += [label(8, y, name), bar(178, y - 13, 6179 * 0.0205, 26, BLUE)]
        if cost > 6179:
            plot.append(bar(178 + 6179 * 0.0205 + 2, y - 13, (cost - 6179) * 0.0205, 26, ORANGE))
        plot.append(label(188 + cost * 0.0205, y, f"{cost:,}", INK, style="name"))
    plot += [bar(178, 232, 14, 14, BLUE), label(200, 239, "What the plan expected", MUTED),
             bar(378, 232, 14, 14, ORANGE), label(400, 239, "What it didn't", MUTED)]
    save("cost_ladder", 260, "The cost of the plan as variability is added",
         "The plan costs 6,179 euros a week when everything is average and 19,188 when stops, "
         "orders and demand vary.", plot)


class _Plan(FixedSequence):
    def attached(self, owner, field):
        if isinstance(owner, Plant):
            super().attached(owner, field)


class _Rule(MostUrgent):
    def attached(self, owner, field):
        if isinstance(owner, Plant):
            super().attached(owner, field)


class Diary(Policy):
    """Passes every question on to another policy and writes down the answer."""

    inner: Policy
    when: cb.Dataset
    what: cb.Dataset

    def __init__(self, inner):
        self.inner = inner
        self.when, self.what = cb.Dataset(), cb.Dataset()
        self.when.capture()
        self.what.capture()

    def attached(self, owner, field):
        super().attached(owner, field)
        self.inner.plant = owner

    @cb.function
    def next_drink(self) -> int:
        choice = self.inner.next_drink()
        self.when.record(cb.now())
        self.what.record(float(choice))
        return choice


SCALE = 19.5            # pixels per day


def line_schedule(days=28, replications=200):
    """Four weeks of the line under the plan and under the rule."""
    runs = {}
    for name, inner in (("Fixed sequence", _Plan()), ("Most urgent", _Rule())):
        diary = Diary(inner)
        plant = bind(Plant(diary), LINE_VARIED, ORDERS_VARIED | SHIFTING)
        for drink in plant.drinks:
            drink.stock = cb.FractionalContainer()
            drink.stock.capture()
        results = simulate(plant, replications)
        runs[name] = plant, diary, results
    plant, _, results = runs["Fixed sequence"]
    cost = results[plant].cost.values[0]
    month = int(np.abs(cost - np.median(cost)).argmin())
    grid = WINDOW.warmup + np.arange(0, days, 0.125)

    def x(day):
        return 74 + (day - WINDOW.warmup) * SCALE

    plot = [label(8, 24, "What the line makes in the same four weeks", style="heading"),
            bar(74, 45, 14, 14, BLUE), label(94, 52, "Making this drink", MUTED),
            bar(244, 45, 14, 14, ORANGE), label(264, 52, "Out of stock", MUTED)]
    for panel, (name, (plant, diary, results)) in enumerate(runs.items()):
        top = 88 + 182 * panel
        when = results[diary].when.trial(0, month)[1]
        what = results[diary].what.trial(0, month)[1].astype(int)
        plot.append(label(74, top, name, INK, style="name"))
        empty = 0.0
        for row, drink in enumerate(DRINKS):
            y = top + 26 + 26 * row
            plot += [label(8, y, drink), rect(74, y - 9, days * SCALE, 18, "#f1f4f7")]
            times, level = results[plant.drinks[row]].stock.trial(0, month)
            out = level[np.searchsorted(times, grid, side="right") - 1] < 1
            empty += out.mean()
            edges = np.flatnonzero(np.diff(np.r_[False, out, False]))
            for first, last in edges.reshape(-1, 2):
                plot.append(rect(x(grid[first]), y - 9, (last - first) * 0.125 * SCALE, 18, ORANGE))
            for begin, choice, end in zip(when[:-1], what[:-1], when[1:]):
                if choice == row and begin < WINDOW.warmup + days:
                    end = min(end, WINDOW.warmup + days)
                    plot.append(rect(x(begin), y - 9, (end - begin) * SCALE + 0.4, 9, BLUE))
        print(name, "quarter", month, "cost", results[plant].cost.values[0, month].round(),
              "days empty per drink in these weeks", round(empty / 5 * days, 1))
    for week in range(5):
        plot.append(label(x(WINDOW.warmup + 7 * week), 436, week, MUTED, "middle"))
    plot.append(label(x(WINDOW.warmup + 14), 460, "Week", MUTED, "middle"))
    save("line_schedule", 476, "Four weeks of the bottling line under two policies",
         "The fixed sequence makes the drinks in the same order and leaves some empty for days. "
         "The most urgent rule changes the order and leaves fewer gaps.", plot)


def battery_evening():
    """One evening hour in the plan and on a calm day."""
    plot = [label(8, 24, "One evening hour: where do 70 MWh come from?", style="heading")]

    def y(energy):
        return 268 - np.asarray(energy) * 2.4

    for tick in (0, 20, 40, 60):
        plot += [line(52, y(tick), 632, y(tick)), label(42, y(tick), tick, MUTED, "end")]
    columns = ((92, "Plan, theta = 1", 25, 0), (232, "Calm evening", 15, 0),
               (392, "Plan, theta = 0.5", 15, 10), (532, "Calm evening", 15, 10))
    for x, name, wind, battery in columns:
        base = 0
        for energy, color in ((45, MUTED), (wind, BLUE), (battery, TEAL)):
            if energy:
                plot.append(rect(x, y(base + energy) + 1, 74, energy * 2.4 - 2, color))
                plot.append(label(x + 37, y(base + energy / 2), energy, "white", "middle", "name"))
            base += energy
        if base < 70:
            plot += [f'<rect x="{x}" y="{y(70):.1f}" width="74" height="{(70 - base) * 2.4:.1f}" '
                     f'fill="{SOFT_ORANGE}" stroke="{ORANGE}" stroke-width="2" stroke-dasharray="5 4"/>',
                     label(x + 37, y(65), "10 short", INK, "middle", "name")]
        plot.append(label(x + 37, 290, name, INK, "middle"))
    plot.append(line(52, y(70), 632, y(70), INK, 2))
    for k, (name, color) in enumerate((("Grid", MUTED), ("Wind", BLUE), ("Battery", TEAL))):
        plot += [bar(200 + 100 * k, 312, 14, 14, color), label(220 + 100 * k, 319, name, MUTED)]
    save("battery_evening", 340, "One evening hour under two plans",
         "A plan that trusts the forecast doesn't fill the battery and is 10 MWh short on a calm "
         "evening. A plan with half of the forecast has the battery ready.", plot)


def frontier():
    """The table of bad quarters in chapter 24."""
    points = [("Rule", 12546, 22839, MUTED, 12, 0), ("Safety stock", 12272, 23388, MUTED, 12, 0),
              ("Rule 9/14", 12725, 22665, BLUE, 12, 14),
              ("Network with guard", 11161, 22788, BLUE, 12, 14)]

    def x(mean):
        return 80 + (mean - 11000) * 0.262

    def y(tail):
        return 316 - (tail - 22400) * 0.21

    plot = [label(8, 24, "Average cost of the worst 10% of quarters", style="heading")]
    for tick in range(22400, 23601, 400):
        plot += [line(x(11000), y(tick), x(13000), y(tick)), label(68, y(tick), f"{tick:,}", MUTED, "end")]
    for tick in range(11000, 13001, 500):
        plot.append(label(x(tick), 338, f"{tick:,}", MUTED, "middle"))
    plot += [label(x(12000), 364, "Average cost of all quarters (euros a week)", MUTED, "middle"),
             line(x(11161), y(22788), x(12725), y(22665), BLUE, 2, "6 4")]
    for name, mean, tail, color, dx, dy in points:
        side = "end" if mean > 12600 else "start"
        plot += [dot(x(mean), y(tail), color, 7),
                 label(x(mean) + (dx if side == "start" else 6), y(tail) + (dy or 0) + (8 if dy else 0),
                       name, INK, side, "name" if color == BLUE else "")]
    save("frontier", 380, "Average cost against the cost of bad quarters",
         "Lower and further left is better. The network with a guard and the rule with more stock "
         "are on the frontier. The other two are not.", plot)


if __name__ == "__main__":
    for draw in (preempt_or_interrupt, patience, tide_and_ship, assembly_wip, supply_network,
                 parcel_decision, delivery_risk, rush_calibration, tuning_threshold,
                 decision_loop, plan_or_policy, cost_ladder, line_schedule, battery_evening,
                 rollout, frontier):
        draw()
