"""Rebuild the delivery figures from the repository root.

uv run --extra highs --extra sklearn python -m docs.static.diagrams.make_delivery_diagrams
"""

from docs.static.diagrams.make_forecast_diagrams import (
    BLUE, INK, MUTED, ORANGE, OUT, TEAL, dot, label, line, rect, save)
from tutorial import deliveries


def city():
    """Pair the service area with the demand history available to dispatch."""
    def xy(block):
        row, col = divmod(block, deliveries.SIDE)
        return 38 + 49 * col, 96 + 49 * row

    north = deliveries.BLOCKS < 50
    # Mean hourly totals over the same 60 days used to predict orders.
    hourly = deliveries.PAST[:-1].reshape(60, 10, 12, -1).sum(axis=2).mean(axis=0)
    svg = ['''<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="640"
 viewBox="0 0 1060 640" role="img" aria-labelledby="title desc">
<title id="title">Service area and intraday demand</title>
<desc id="desc">The depot is north of the river. Demand peaks in the north
in the morning and south in the afternoon. The truck at 66 can reach store
67 in one block or store 74 in three.</desc>
<style>text {font-family:DejaVu Sans,sans-serif;font-size:20px}
.heading {font-size:23px;font-weight:bold}.name {font-weight:bold}</style>
<rect width="1060" height="640" fill="white"/>
<rect x="14" y="72" width="490" height="490" fill="#eeefec"/>
<path d="M14 72H160Q120 129 75 140T14 225Z M357 440h48v-49h49v98h-97Z
 M210 145h49v49h-49Z M163 513h49v49h-49Z" fill="#d2e0d1"/>
<path d="M14 311Q90 326 171 314T335 321T504 316" stroke="#afd1e2" fill="none"
 stroke-width="23"/>''']
    svg += [label(14, 30, "A   Distribution network", style="heading"),
            label(570, 30, "B   Hourly demand", style="heading")]
    for i in range(deliveries.SIDE):
        x, y = xy(11 * i)
        for width, color in [(7, "#d4d7d4"), (5, "white")]:
            svg += [line(x, 72, x, 562, color, width), line(14, y, 504, y, color, width)]
    for route in ([66, 67], [66, 76, 75, 74]):
        svg += [line(*xy(a), *xy(b), ORANGE, 6) for a, b in zip(route, route[1:])]
    svg += [dot(*xy(b), INK, 6) for b in deliveries.BLOCKS]
    x, y = xy(deliveries.DEPOT)
    svg += [rect(x-9, y-9, 18, 18, INK), dot(*xy(66), ORANGE, 10)]
    svg.append('<g stroke="white" stroke-width="5" paint-order="stroke">')
    for block, name, dx, dy, color in [(44, "Depot", 0, -23, INK), (66, "66", 0, -24, ORANGE),
                                      (67, "67", 24, 0, INK), (74, "74", 0, 24, INK)]:
        x, y = xy(block)
        svg.append(label(x+dx, y+dy, name, color, "middle", "name"))
    svg += [label(112, 169, "North bank", BLUE, "middle", "name"),
            label(112, 463, "South bank", TEAL, "middle", "name")]
    svg += ['</g>', dot(24, 604, INK, 6), label(41, 604, "Store"),
            dot(134, 604, ORANGE, 10), label(152, 604, "Idle truck"),
            line(336, 604, 434, 604, INK, 3), label(446, 604, "2 km")]
    svg.append(label(570, 88, "Cases requested per hour", MUTED))
    for value in range(0, 201, 50):
        y = 520 - 1.9 * value
        svg += [line(628, y, 1040, y), label(615, y, value, MUTED, "end")]
    for i in range(0, 10, 2):
        svg.append(label(638+43*i, 550, f"{8+i:02}:00", MUTED, "middle"))
    for j, (mask, color, bank) in enumerate([(north, BLUE, "North"), (~north, TEAL, "South")]):
        values = hourly[:, mask].sum(axis=1)
        pts = [(638+43*i, 520-1.9*v) for i, v in enumerate(values)]
        svg += [line(*a, *b, color, 4, "9 6" if j else "") for a, b in zip(pts, pts[1:])]
        svg += [dot(x, y, color, 6) for x, y in pts]
        x, y = pts[values.argmax()]
        svg.append(label(x, y-25, f"{bank}  {values.max():.0f}", color, "middle", "name"))
    svg += [label(828, 604, "Start of trading hour", MUTED, "middle"), "</svg>"]
    (OUT / "delivery_map.svg").write_text("\n".join(svg), encoding="utf-8")


def buffers(rows, savings):
    """Saving by buffer size, one line per horizon."""

    def x(cases):
        return 62 + 135 * cases

    def y(saving):
        return 330 - 0.62 * saving

    chart = [label(8, 20, "Saving against waiting for calls (€/day)", style="heading")]
    for value in range(0, 500, 100):
        chart += [line(x(0), y(value), x(3), y(value)), label(50, y(value), value, MUTED, "end")]
    for cases in range(4):
        chart.append(label(x(cases), 354, cases, MUTED, "middle"))
    chart.append(label(x(1.5), 380, "Buffer on the forecast (cases)", INK, "middle"))
    for ahead, color in ((9, TEAL), (6, BLUE), (4, ORANGE)):
        points = [(row["buffer"], change.difference) for row, change in zip(rows[1:], savings)
                  if row["ahead"] == ahead and "buffer" in row]
        chart += [line(x(a), y(p), x(b), y(q), color, 3)
                  for (a, p), (b, q) in zip(points, points[1:])]
        chart += [dot(x(a), y(p), color) for a, p in points]
    for k, (minutes, color) in enumerate(((45, TEAL), (30, BLUE), (20, ORANGE))):
        chart.append(label(500, 60 + 24 * k, f"{minutes} min ahead", color, style="name"))
    save("delivery_buffers", 400, "A small buffer helps and a large one hurts",
         "Savings per day by buffer size. At all three horizons half a case saves the most, and "
         "with three cases most of the saving is gone.", chart)


if __name__ == "__main__":
    city()
    buffers(*deliveries.tune())
