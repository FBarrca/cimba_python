"""Rebuild the tutorial figures from the seeded simulations.

Run ``uv run --extra sklearn python -m docs.static.diagrams.make_forecast_diagrams``
from the repository root.
The SVGs are self-contained so Sphinx needn't run the models.
"""

from html import escape
from pathlib import Path

import numpy as np

from cimba import Samples, inputs
from tutorial import dispatch_forecast, forecasting, joint_forecasting, rolling_forecast


OUT = Path(__file__).resolve().parents[1]
INK, MUTED, GRID = "#18283d", "#506276", "#dce3e9"
TEAL, ORANGE, BLUE, PURPLE = "#006f65", "#bd4717", "#174c94", "#75459d"
BAND = "#ccdef6"
RULES = ("Never", "Below 40", "Below 60")

# An SVG loaded as an image has its own viewport. Keep type readable as
# the Sphinx content column shrinks, including when its sidebar is open.
STYLE = """
text { font: 14px Inter, 'Segoe UI', Arial, sans-serif; font-variant-numeric: tabular-nums }
.name { font-weight: 700 }
.heading { font-size: 19px; font-weight: 650; letter-spacing: -.025em }
@media (max-width: 555px) {
  text { font-size: 18px }
  .heading { font-size: 22px }
}
@media (max-width: 410px) {
  text { font-size: 22px }
  .heading { font-size: 25px }
}
@media (max-width: 326px) {
  text { font-size: 27px }
  .heading { font-size: 28px }
}
"""


def save(name, height, title, description, elements):
    body = "\n".join(elements)
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="640" height="{height}"
     viewBox="0 0 640 {height}" role="img" aria-labelledby="title desc">
<title id="title">{escape(title)}</title>
<desc id="desc">{escape(description)}</desc>
<style>{STYLE}</style>
<rect width="100%" height="100%" fill="white"/>
{body}
</svg>
'''
    (OUT / f"{name}.svg").write_text(svg, encoding="utf-8")


def label(x, y, value, color=INK, anchor="start", style=""):
    return (f'<text x="{x:g}" y="{y:g}" dy=".34em" text-anchor="{anchor}" '
            f'fill="{color}" class="{style}">{escape(str(value))}</text>')


def line(x1, y1, x2, y2, color=GRID, width: float = 1, dash=""):
    pattern = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<line x1="{x1:g}" y1="{y1:g}" x2="{x2:g}" y2="{y2:g}" '
            f'stroke="{color}" stroke-width="{width}"{pattern}/>')


def rect(x, y, w, h, color):
    return f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" fill="{color}"/>'


def dot(x, y, color, radius: float = 5):
    return (f'<circle cx="{x:g}" cy="{y:g}" r="{radius:g}" '
            f'fill="{color}" stroke="white" stroke-width="1.8"/>')


def points(xs, ys):
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))


def curve(xs, ys, color, width: float = 3):
    return (f'<polyline points="{points(xs, ys)}" fill="none" stroke="{color}" '
            f'stroke-width="{width}" stroke-linejoin="round"/>')


def paths(series):
    """Policies share the same draws. Read one row per replication."""
    return np.stack([series.prefix(0, r) for r in range(series.consumed.shape[1])])


def ribbon(xs, upper, lower, color=BAND, opacity: float = 1):
    outline = points(xs, upper) + " " + points(xs[::-1], lower[::-1])
    return f'<polygon points="{outline}" fill="{color}" opacity="{opacity}"/>'


def interval_key(title, caption):
    return [label(8, 24, title, style="heading"),
            rect(270, 15, 30, 18, BAND),
            label(312, 24, caption, MUTED)]


def warehouse_forecast(forecast, orders):
    days = orders.shape[1]

    def x(day):
        return 58 + (day + 14) * 10

    def y(cases):
        return 87 + (50 - cases) * 6.4

    past = forecasting.HISTORY[-15:]
    history = np.arange(1 - len(past), 1)
    future = np.arange(days + 1)
    low, high = np.quantile(orders, [0.05, 0.95], axis=0)
    point = np.rint(forecast.fitted.forecast(days))
    plot = interval_key("Cases per day", "90% prediction interval")
    plot.append(ribbon(x(future), y(np.r_[past[-1], high]), y(np.r_[past[-1], low])))
    for tick in (10, 20, 30, 40, 50):
        plot.extend([line(x(-14), y(tick), x(days), y(tick)),
                     label(42, y(tick), tick, MUTED, "end")])
    for r in (1, 4, 8, 9):
        plot.append(curve(x(future), y(np.r_[past[-1], orders[r]]), "#939aa2", 1.5))
    plot.extend([
        line(x(0), y(53), x(0), y(9), MUTED, 1, "4 4"),
        curve(x(history), y(past), INK, 2.5),
        label(x(-7), y(53), "Observed", INK, "middle", "name"),
        label(x(14), y(53), "Forecast", INK, "middle", "name"),
        line(x(0), y(point[0]), x(days), y(point[-1]), INK, 2, "6 5"),
    ])
    for r, color in [(0, BLUE), (3, ORANGE)]:
        path = np.r_[past[-1], orders[r]]
        plot.extend([
            curve(x(future), y(path), color, 2.5),
            dot(x(days), y(path[-1]), color),
            label(500, y(path[-1]), f"Path {r}", color, style="name"),
        ])
    plot.append(dot(x(0), y(past[-1]), INK))
    for tick in range(-14, days + 1, 7):
        plot.append(label(x(tick), 378, str(tick).replace("-", "−"), MUTED, "middle"))
    plot.append(label(x(7), 420, "Days from forecast date", INK, "middle"))
    save("tut_8_forecast", 446, "Daily orders and six sample paths for the next four weeks",
         "Day zero is the last observed day. The dashed line shows the point forecast. "
         "The 90% prediction interval widens from 21–43 cases to 15–48. "
         "Paths 0 and 3 are highlighted. Four more paths appear in grey.", plot)


def convergence(cost):
    # Each point uses all samples up to that count. Log spacing gives both
    # decades equal space without writing 100,000 vertices per line.
    n = cost.shape[1]
    counts = np.geomspace(1_000, n, 451).round().astype(int)
    estimates = []
    for count in counts:
        summary = Samples(cost[:, :count]).summary()
        estimates.append((summary.mean, *summary.confidence_interval(0.95)))
    means, lower, upper = np.asarray(estimates).transpose(1, 0, 2)
    left, right = 91, 472

    def x(count):
        return left + (right - left) * np.log10(count / counts[0]) / np.log10(n / counts[0])

    def y(amount):
        return 60 + (1_020 - amount) * 1.32

    xs = x(counts)
    plot = interval_key("Monthly cost (€)", "95% confidence interval")
    plot.append(line(270, 24, 300, 24, MUTED, 2.2))
    for tick in range(750, 1_001, 50):
        plot.extend([line(left, y(tick), right, y(tick)),
                     label(left - 13, y(tick), f"{tick:,}", MUTED, "end")])
    for tick in (1_000, 10_000, 100_000):
        plot.extend([line(x(tick), y(1_020), x(tick), y(750), GRID, 1, "3 4"),
                     label(x(tick), 451, f"{tick:,}", MUTED, "middle")])
    plot.append(label((left + right) / 2, 492, "Replications (log scale)", INK, "middle"))

    colors = (PURPLE, TEAL, ORANGE)
    for i, color in enumerate(colors):
        plot.append(ribbon(xs, y(upper[:, i]), y(lower[:, i]), color, 0.16))
    for i, (rule, color) in enumerate(zip(RULES, colors)):
        end = y(means[-1, i])
        baseline = end + (-10, 18, -14)[i]
        plot.extend([
            curve(xs, y(means[:, i]), color, 2.2),
            line(right, end, 488, baseline, color, 1.3),
            dot(right, end, color),
            label(494, baseline - 17, rule, color, style="name"),
            label(494, baseline + 19, f"€{means[-1, i]:.2f}", INK, style="heading"),
        ])
    save("tut_8_paths", 520, "Mean monthly cost and 95% confidence intervals",
         "For each rule, the interval around its running mean narrows from "
         f"1,000 to {n:,} replications. The 40-case threshold has the lowest mean cost.", plot)


def inventory(orders):
    demand = orders[3, :3]
    monday, tuesday, balance = 100 - demand.cumsum()

    def y(cases):
        return 71 + (100 - cases) * 2.45

    plot = [
        label(8, 24, "Stock on hand", style="heading"),
        label(632, 24, "Path 3", MUTED, "end", "name"),
    ]
    for tick in (0, 50, 100):
        plot.extend([line(68, y(tick), 476, y(tick)),
                     label(53, y(tick), tick, MUTED, "end")])
    for i, qty in enumerate(demand):
        x = 136 + 136 * i
        plot.append(label(x, 355, ("Mon", "Tue", "Wed")[i], INK, "middle", "name"))
        plot.append(label(x, 389, f"{qty:.0f} cases", MUTED, "middle"))
        if i:
            plot.append(line(x - 68, y(105), x - 68, y(-5), GRID, 1, "4 4"))
    plot.extend([
        curve([68, 136, 136, 272, 272, 340],
              y(np.array([100, 100, monday, monday, tuesday, tuesday])), INK),
        curve([340, 408, 408, 476], y(np.array([tuesday, tuesday, 0, 0])), PURPLE),
        curve([340, 340, 408, 408, 476],
              y(np.array([tuesday, tuesday + 30, tuesday + 30, balance + 30, balance + 30])), TEAL),
        label(181, y(monday) - 23, int(monday), INK, "middle", "name"),
        label(306, y(tuesday) - 23, int(tuesday), INK, "middle", "name"),
        label(374, y(tuesday + 30) - 25, "+30", TEAL, "middle", "name"),
        dot(476, y(balance + 30), TEAL),
        label(494, y(balance + 30) - 16, "Below 40", TEAL, style="name"),
        label(494, y(balance + 30) + 14, f"{balance + 30:.0f} left"),
        dot(476, y(0), PURPLE),
        label(494, y(0) + 2, "Never", PURPLE, style="name"),
        label(494, y(0) + 32, f"{-balance:.0f} short"),
    ])
    save("tut_8_binding", 420, "First three days of path 3",
         "Monday and Tuesday leave 27 cases. Wednesday’s 34 orders cause seven lost "
         "sales unless a 30-case pallet arrives on Wednesday morning.", plot)


def depot_forecast(orders):
    days = orders.shape[-1]
    xs = np.linspace(80, 614, days)
    together = (orders[:, 0] > 100).all(axis=0)
    plot = [
        label(8, 24, "Daily orders", style="heading"),
        rect(224, 15, 26, 18, BAND),
        label(262, 24, "90% interval", MUTED),
        dot(457, 24, ORANGE, 7),
        label(474, 24, "Both > 100", MUTED),
    ]
    for top, name, values in zip((98, 318), ("North", "South"), orders):
        def y(count):
            return top + (150 - count) * 1.70

        lower, upper = np.quantile(values, [0.05, 0.95], axis=0)
        sample = values[0]
        plot.extend([label(8, top - 25, name, style="name"),
                     ribbon(xs, y(upper), y(lower))])
        for tick in (60, 100, 140):
            plot.append(label(57, y(tick), tick, MUTED, "end"))
            if tick == 100:
                plot.append(line(70, y(tick), 624, y(tick), MUTED, 1.6, "6 4"))
            else:
                plot.append(line(70, y(tick), 624, y(tick)))
        for i in range(5, days, 5):
            x = (xs[i - 1] + xs[i]) / 2
            plot.append(line(x, y(150), x, y(55), "#a7b5c5", 1, "3 4"))
        plot.append(curve(xs, y(sample), BLUE, 2.8))
        plot.extend(dot(x, y(count), ORANGE, 5.7) for x, count in zip(xs[together], sample[together]))
    for week, dates in enumerate(xs.reshape(-1, 5), 1):
        plot.append(label(dates.mean(), 510, f"Week {week}", MUTED, "middle"))
    save("tut_9_forecast", 538, "One joint draw for the two depots",
         "Daily orders at North and South in replication 0. Both depots receive more "
         "than 100 orders on nine of the twenty working days.", plot)


def coincidence(joint, independent):
    # Centre bins on integer counts, with a boundary between 100 and 101.
    edges = np.arange(40, 161, 4) + 0.5
    split = np.searchsorted(edges, 100)
    counts = [np.histogram2d(*orders.reshape(2, -1), bins=edges)[0]
              for orders in (joint, independent)]
    most = np.max(counts)
    plot = [
        label(8, 24, "Daily orders", style="heading"),
        rect(307, 15, 23, 18, ORANGE),
        label(344, 24, "Both over capacity", MUTED),
        '<g transform="translate(20 279) rotate(-90)">'
        + label(0, 0, "South", anchor="middle") + '</g>',
        label(358, 469, "North", anchor="middle"),
    ]
    for left, title, histogram in zip((96, 380), ("Joint", "Independent"), counts):
        mid = left + 120
        share = histogram[split:, split:].sum() / histogram.sum()
        plot.extend([
            label(mid, 78, title, INK, "middle", "name"),
            label(mid, 117, f"{share:.1%} of days", ORANGE, "middle", "heading"),
            rect(left, 159, 240, 240, "#f5f8fc"),
            rect(mid, 159, 120, 120, "#fdf1e8"),
            line(mid, 159, mid, 399, "#9aaabb"),
            line(left, 279, left + 240, 279, "#9aaabb"),
        ])
        for tick in (60, 100, 140):
            if title == "Joint":
                plot.append(label(left - 9, 479 - 2 * tick, tick, MUTED, "end"))
            plot.append(label(left + 2 * (tick - 40), 425, tick, MUTED, "middle"))
        # Circle area is proportional to the number of days in the bin.
        for i, j in zip(*np.nonzero(histogram)):
            color = ORANGE if i >= split and j >= split else BLUE
            size = 4 * np.sqrt(histogram[i, j] / most)
            plot.append(f'<circle cx="{left + 4 + 8*i}" cy="{395 - 8*j}" '
                        f'r="{size:.2f}" fill="{color}"/>')
    save("tut_9_joint", 498, "Daily orders at North and South",
         "North orders run left to right and South orders bottom to top. The upper "
         "right contains 27.7% of days under joint sampling and 10.7% under independent sampling.", plot)


def decision(joint, independent):
    rates = np.linspace(0.5, 1.75, 51)

    def x(rate):
        return 90 + (rate - 0.5) * 408

    def y(euros):
        return 225 - euros * 0.33

    plot = interval_key("Hub − North (€)", "95% confidence interval")
    plot.append(line(270, 24, 300, 24, MUTED, 2.2))
    for tick in (-400, -200, 0, 200, 400):
        plot.extend([line(x(rates[0]), y(tick), x(rates[-1]), y(tick), MUTED if tick == 0 else GRID),
                     label(81, y(tick), f"{tick:,}".replace("-", "−"), MUTED, "end")])
    for tick in (0.50, 0.75, 1, 1.25, 1.50, 1.75):
        plot.append(label(x(tick), 431, f"{tick:.2f}", MUTED, "middle"))
    plot.append(label(345, 474, "Price per empty kilometre (€)", INK, "middle"))
    for months, name, color in [(joint, "Joint", TEAL), (independent, "Independent", BLUE)]:
        changes = [joint_forecasting.hub_premium(months, rate) for rate in rates]
        difference = np.array([c.difference for c in changes])
        low, high = np.array([c.confidence_interval() for c in changes]).T
        switch = np.interp(0, difference, rates)
        plot.extend([
            ribbon(x(rates), y(high), y(low), color, 0.22),
            curve(x(rates), y(difference), color, 2.5),
            dot(x(switch), y(0), color, 6),
            label(x(switch), y(0) - 30, f"€{switch:.2f}", color, "end", "name"),
        ])
        if months is joint:
            plot.append(label(x(1.35), y(np.interp(1.35, rates, difference)) - 30,
                              name, color, "end", "name"))
        else:
            plot.append(label(x(1.05), y(np.interp(1.05, rates, difference)) + 35,
                              name, color, "start", "name"))
    save("tut_9_costs", 502, "Mean monthly cost at the hub minus the cost at North",
         "The hub becomes more expensive than North at €0.76 per empty kilometre "
         "with joint sampling and €1.47 with independent sampling.", plot)


def departures():
    """The same two vans with and without a change of assignment."""
    fitted = dispatch_forecast.fit(dispatch_forecast.TRIPS)
    days = dispatch_forecast.simulate(fitted, dispatch_forecast.TRIPS, replications=8, record=True)
    rule = dispatch_forecast.Rule

    def clock(minutes):
        return f"{7 + minutes // 60:02d}:{minutes % 60:02d}"

    def x(minutes):
        return 15 + minutes * 5.85

    plot = []
    errors = days.error.prefix(0, 7)
    a, b = days.duration.requests(0, 7)[:2]
    vans = {round(a.values[0] + errors[0]): "A", round(b.values[0] + errors[1]): "B"}
    for i, (point, title) in enumerate(((rule.FIXED, "Fixed"), (rule.LONGEST_TRIP, "Longest trip"))):
        top = 23 + 157 * i
        plot += [label(14, top, title, style="heading"),
                 label(626, top, f"€{days.cost[point, 7]:.0f}", INK, "end", "heading")]
        for j, trip in enumerate(days.duration.requests(point, 7)[2:]):
            y = top + 50 + 49 * j
            north = trip.features[0] == 18
            route, due, error = ("North", 100, errors[2]) if north else ("South", 85, errors[3])
            start = round(trip.time)
            finish = start + round(trip.values[0] + error)
            color = ORANGE if finish > due else TEAL
            plot += [rect(x(0), y - 18, x(start) - x(0), 36, BAND),
                     label((x(0) + x(start)) / 2, y, f"{vans[start]} · {clock(start)}",
                           INK, "middle", "name"),
                     rect(x(start), y - 18, x(finish) - x(start), 36, color),
                     label((x(start) + x(finish)) / 2, y, f"{route} · {clock(finish)}",
                           "white", "middle", "name"),
                     line(x(due), y - 22, x(due), y + 22, INK, 3)]
    plot += [line(14, 158, 626, 158), line(18, 322, 18, 348, INK, 3),
             label(32, 335, "Return deadline", MUTED), rect(320, 326, 20, 18, TEAL),
             label(350, 335, "On time", MUTED), rect(496, 326, 20, 18, ORANGE),
             label(526, 335, "Late", MUTED)]
    save("tut_10_dispatch", 362, "Return times of vans B and A on the same morning",
         "B returns before A. Sending B to North avoids a late charge of 40 euros.", plot)


def updates():
    forecaster = rolling_forecast.fit(forecasting.HISTORY)
    forecast = rolling_forecast.forecast_input(forecaster, record=True)
    _, month, _ = rolling_forecast.compare(forecast, replications=1)
    orders = month.demand.prefix(0, 0)
    # Monday's first update predicts Tuesday. The last update is for next month.
    forecasts = month.forecast.prefix(0, 0)[:-1]
    days = np.arange(len(orders))

    def x(day):
        return 69 + day * 20

    def y(cases):
        return 365 - (cases - 10) * 9.5

    plot = [label(8, 24, "Cases per day", style="heading"),
            line(280, 24, 317, 24, MUTED, 2), dot(298, 24, MUTED),
            label(328, 24, "Orders", MUTED),
            line(456, 24, 493, 24, BLUE, 3.5), label(504, 24, "Forecast", BLUE)]
    for tick in (10, 20, 30, 40):
        plot.extend([line(x(-0.5), y(tick), x(27.5), y(tick)),
                     label(43, y(tick), tick, MUTED, "end")])
    for week in range(4):
        start = x(week * 7 - 0.5)
        if week:
            plot.append(line(start, y(42), start, y(10), GRID, 1, "4 4"))
        plot.append(label(start + 70, 401, f"Week {week + 1}", MUTED, "middle"))
    plot.append(curve(x(days), y(orders), MUTED, 1.8))
    for i, value in enumerate(orders):
        plot.append(dot(x(i), y(value), MUTED, 4))
    plot.extend([
        curve(x(days[1:]), y(forecasts), BLUE, 3.5),
        line(x(2), y(forecasts[1]) - 36, x(2), y(forecasts[1]) - 8, BLUE, 1.2),
        line(x(2), y(orders[2]), x(2), y(forecasts[1]), MUTED, 1.5, "4 4"),
    ])
    for value, color, offset in [(forecasts[1], BLUE, -55), (orders[2], INK, 27)]:
        plot.extend([dot(x(2), y(value), color, 6),
                     label(x(2), y(value) + offset, f"{value:.3g}", color, "middle", "name")])
    save("tut_11_rolling", 429, "Orders and one-day forecasts updated at each daily cut-off",
         f"Tuesday's forecast for Wednesday is {forecasts[1]:.1f} cases. "
         f"After {orders[2]:.0f} orders on Wednesday, the forecast for Thursday "
         f"is {forecasts[2]:.1f} cases.", plot)


def main():
    demand = forecasting.DemandForecast(forecasting.HISTORY)
    months = forecasting.simulate(inputs.generated(demand, record=True))
    orders = paths(months.demand)
    warehouse_forecast(demand, orders)
    inventory(orders)
    convergence(months.cost)

    forecast = joint_forecasting.JointForecast(joint_forecasting.HISTORY)
    sources = inputs.generated(forecast, columns=("north", "south"), record=True)
    joint = joint_forecasting.simulate(sources["north"], sources["south"])
    independent = joint_forecasting.simulate(inputs.generated(forecast.north, record=True),
                                              inputs.generated(forecast.south, record=True))
    paired_orders = np.stack([paths(joint.north), paths(joint.south)])
    separate_orders = np.stack([paths(independent.north), paths(independent.south)])
    depot_forecast(paired_orders)
    coincidence(paired_orders, separate_orders)
    decision(joint, independent)
    departures()
    updates()


if __name__ == "__main__":
    main()
