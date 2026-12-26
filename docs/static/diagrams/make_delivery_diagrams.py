"""Rebuild the delivery figures from the repository root.

uv run --extra highs --extra sklearn python -m docs.static.diagrams.make_delivery_diagrams
"""

from docs.static.diagrams.make_forecast_diagrams import (
    BLUE, INK, MUTED, ORANGE, OUT, TEAL, dot, label, line, rect, save)
from tutorial import deliveries


def city():
    """Street plan of the fictional service area. One grid interval is 1 km."""
    def xy(block):
        row, col = divmod(block, deliveries.SIDE)
        return 80 + 100 * col, 82 + 100 * row

    def text(x, y, words, size, color=INK, anchor="middle"):
        return (f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" '
                f'font-size="{size}" font-weight="bold">{words}</text>')

    # Neighborhood streets and building footprints are cartographic context.
    svg = ['''<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="1130"
 viewBox="0 0 1060 1130" role="img" aria-labelledby="title desc">
<title id="title">Southbank delivery routes at 16:10</title>
<desc id="desc">The depot is north of the river. From 66 the driver can go
east to 67, or south to 76 and then west to 74.</desc>
<style>text {font-family: "DejaVu Sans",sans-serif}</style>
<defs>
<pattern id="housing" width="50" height="50" patternUnits="userSpaceOnUse" x="30" y="32">
 <rect width="50" height="50" fill="#ece9e1"/>
 <path d="M0 50V0H50 M25 0V50" stroke="white" stroke-width="4" fill="none"/>
 <path fill="#d9d5cb" d="M5 5h16v13h-5v-6H5z M29 5h15v9H29z M5 23h14v8H5z
 M30 19h12v10H30z M5 36h16v10H5z M30 34h15v12h-6v-6h-9z"/>
</pattern>
<pattern id="yards" width="100" height="100" patternUnits="userSpaceOnUse" x="80" y="82">
 <rect width="100" height="100" fill="#dedfe2"/>
 <path fill="#c6cad1" d="M11 12h48v24H11z M11 44h48v12H11z M11 65h33v24H11z M69 12h20v73H69z"/>
 <path stroke="white" stroke-width="3" fill="none" d="M0 40h64v60 M64 40h36"/>
</pattern>
<pattern id="trees" width="37" height="34" patternUnits="userSpaceOnUse">
 <rect width="37" height="34" fill="#c8dfbf"/>
 <circle cx="7" cy="11" r="5" fill="#b7d5ae"/><circle cx="25" cy="24" r="7" fill="#bcd9b4"/>
</pattern>
</defs>
<rect width="1060" height="1060" fill="url(#housing)"/>
<path fill="url(#yards)" d="M280 382H580V512H280z M780 0h280v182H780z M0 882h180v178H0z"/>
<path fill="url(#trees)" d="M0 0H280Q260 76 189 112T80 282H0z M780 782h100V682h100v200H780z
 M380 182h100v100H380z M180 682h100v100H180z M580 982h480v78H580z"/>
<path d="M0 194Q76 175 122 90T259 0M804 878L966 712M0 999Q165 947 243 889T528 839
 T849 947T1060 943" fill="none" stroke="#fff" stroke-width="6"/>
<path d="M-10 515C140 565 196 496 335 535S554 515 691 538S930 492 1080 538"
 fill="none" stroke="#b5d8bb" stroke-width="71"/>
<path d="M-10 515C140 565 196 496 335 535S554 515 691 538S930 492 1080 538"
 fill="none" stroke="#86c8dd" stroke-width="48"/>''']
    for i in range(deliveries.SIDE):
        x, y = xy(11 * i)
        for path, main in [(f"M{x} 0V1060", i in (2, 5, 8)),
                           (f"M0 {y}H1060", i in (2, 6, 9))]:
            width = 15 if main else 9
            color = "#ffe6ad" if main else "white"
            svg += [f'<path d="{path}" stroke="#c4bfb5" stroke-width="{width+3}"/>',
                    f'<path d="{path}" stroke="{color}" '
                    f'stroke-width="{width}"/>']
    svg.append('<g stroke="#fff" stroke-width="5" paint-order="stroke" letter-spacing="3">')
    for x, y, name in [(199, 239, "WEST END"), (569, 142, "NORTH MARKET"),
                       (869, 344, "EASTGATE"), (223, 642, "OLD TOWN"),
                       (531, 943, "SOUTHBANK")]:
        svg.append(text(x, y, name, 23, "#546370"))
    svg.append('</g>')
    for route, color in [([66, 67], BLUE), ([66, 76, 75, 74], TEAL)]:
        path = "M" + " L".join(f"{x} {y}" for x, y in map(xy, route))
        for stroke, width in [("white", 23), (color, 14)]:
            svg.append(f'<path d="{path}" stroke="{stroke}" stroke-width="{width}" '
                       'stroke-linejoin="round" fill="none"/>')
        x, y = xy(route[-1])
        svg.extend([dot(x, y, color, 29), text(x, y+9, route[-1], 26, "white")])
    for block in deliveries.BLOCKS:
        if block not in (67, 74):
            svg.append(dot(*xy(block), "#435466", 10))
    for block, name, color in [(deliveries.DEPOT, "Depot 44", INK), (66, "Truck 66", ORANGE)]:
        x, y = xy(block)
        svg.extend([dot(x, y, color, 16), rect(x-75, y-77, 150, 49, color),
                    text(x, y-44, name, 25, "white"),
                    f'<path d="M{x-13} {y-29}h26l-13 18z" fill="{color}"/>'])
    svg.extend([rect(700, 758, 49, 41, "white"), text(724, 788, "76", 24, TEAL),
                rect(0, 1060, 1060, 70, "white"), dot(27, 1095, "#435466", 11),
                text(49, 1104, "Store", 25, anchor="start"),
                line(168, 1095, 219, 1095, BLUE, 12), text(349, 1104, "East to 67 · 1 km", 24),
                line(495, 1095, 546, 1095, TEAL, 12), text(695, 1104, "Via 76 to 74 · 3 km", 24),
                text(970, 1104, "N ↑", 26), "</svg>"])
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
