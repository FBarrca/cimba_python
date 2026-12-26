"""Rebuild the delivery figures from the repository root.

uv run --extra highs --extra sklearn python -m docs.static.diagrams.make_delivery_diagrams
"""

from docs.static.diagrams.make_forecast_diagrams import (
    BLUE, INK, MUTED, ORANGE, TEAL, dot, label, line, rect, save)
from tutorial import deliveries


def city():
    """Show the modeled network and the two candidate routes at 16:00."""
    def xy(block):
        row, col = divmod(block, deliveries.SIDE)
        return 30 + 36 * col, 58 + 36 * row

    chart = ['<style>text {font-size: 15px} .heading {font-size: 19px}</style>',
             label(12, 19, "Store network", style="heading"),
             label(394, 19, "Dispatch at 16:00", style="heading"),
             rect(12, 40, 360, 180, "#edf4fc"), rect(12, 220, 360, 180, "#fff3e8")]
    for i in range(deliveries.SIDE):
        x, y = xy(11 * i)
        chart += [line(x, 58, x, 382, "#bacbd8", 2), line(30, y, 354, y, "#bacbd8", 2)]
    for block in deliveries.BLOCKS:
        chart.append(dot(*xy(block), MUTED, 6))
    for route, color in [([66, 67], BLUE), ([66, 76, 75, 74], TEAL)]:
        for a, b in zip(route, route[1:]):
            chart.append(line(*xy(a), *xy(b), color, 5))
        x, y = xy(route[-1])
        chart += [dot(x, y, color, 16), label(x, y, route[-1], "white", "middle", "name")]
    chart.append(label(253, 327, "76", TEAL, style="name"))
    for block, color in [(deliveries.DEPOT, INK), (66, ORANGE)]:
        x, y = xy(block)
        chart += [rect(x - 14, y - 14, 28, 28, color),
                  label(x, y, block, "white", "middle", "name")]
    for y, color, title, detail in [
        (58, INK, "44   Depot", "Two loading bays"),
        (117, ORANGE, "66   Idle truck", "One block per five minutes"),
        (176, BLUE, "67   Nearby store", "1 km east · 6 cases left"),
        (235, TEAL, "74   Farther store", "3 km via 76 · 5 cases left"),
    ]:
        chart += [label(394, y, title, color, style="name"), label(394, y + 21, detail, MUTED)]
    chart += [label(394, 302, "Peak demand", style="name")]
    for y, color, text in [(334, "#edf4fc", "North at 10:00"), (368, "#fff3e8", "South at 16:00")]:
        chart += [rect(394, y - 13, 220, 28, color), label(404, y, text)]
    save("delivery_map", 414, "The delivery network at 16:00",
         "Dots mark stores. From block 66 drive east to 67 or south to 76 and west to 74.",
         chart)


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
