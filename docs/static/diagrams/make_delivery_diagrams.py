"""Rebuild the deliveries figure from the repository root.

uv run --extra highs --extra sklearn python -m docs.static.diagrams.make_delivery_diagrams
"""

from docs.static.diagrams.make_forecast_diagrams import (
    BLUE, INK, MUTED, ORANGE, TEAL, dot, label, line, save)
from tutorial import deliveries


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
    buffers(*deliveries.tune())
