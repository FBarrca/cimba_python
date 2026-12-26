"""Rebuild the teaching extract from an unpacked Zenodo 8177237 instances/ directory.

Archive MD5 5a557a2edd50bb308bf955f754b22503. See SOURCE.md for attribution.
"""
import csv
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

SKU = "BAC-O-6423"
DEPOT = "90016100"
ANCHOR = "210526"
OUTPUT = Path(__file__).with_name("region.json")


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.reader(stream))


def commodity(path):
    return next([int(x) for x in row[1:]] for row in rows(path)[1:] if row[0] == SKU)


def per_commodity(path):
    """Read a site's per_commodity.csv row for SKU by column name."""
    header, *values = rows(path)
    row = next(dict(zip(header, r, strict=True)) for r in values if r[0] == SKU)
    names = ("initial_inventory", "excess_inventory_cost", "shortage_cost")
    return [int(row[k]) for k in names if k in row]


def matrix(path):
    header, *values = rows(path)
    return {row[0]: dict(zip(header[1:], map(int, row[1:]), strict=True)) for row in values}


def regional_plan(folder, radius):
    distance = matrix(folder / "distances.csv")[DEPOT]
    plan = {}
    for supplier in folder.glob("customer_*"):
        code = supplier.name.removeprefix("customer_")
        if distance[code] <= radius:
            table = rows(supplier / "demand.csv")
            dates = [datetime.strptime(d, "%d/%m/%Y").date().isoformat() for d in table[0][1:]]
            values = next(row[1:] for row in table if row[0] == SKU)
            plan[code] = dict(zip(dates, map(int, values), strict=True))
    return plan


def revisions(folders, start, end):
    """Match identifiers and service dates, never row positions across vintages."""
    counts = Counter()
    previous = {}
    for folder in folders:
        current = regional_plan(folder, 200)
        for code in current.keys() & previous.keys():
            old, new = previous[code], current[code]
            dates = sorted(old.keys() & new.keys())
            for lag, day in zip(dates, dates[1:]):
                if start <= lag < day < end:
                    counts[old[day], new[lag] - old[lag], new[day]] += 1
        previous = current
    return [[*key, count] for key, count in sorted(counts.items())]


def dated(path):
    """The date header of a per-day file, as ISO dates."""
    return [datetime.strptime(d, "%d/%m/%Y").date().isoformat() for d in rows(path)[0][1:]]


def network(folder):
    """Planned release and use of SKU over every depot and supplier in a snapshot.

    In the full instance any depot may serve any supplier (InventoryRoutingLNS.jl
    reads all of them). The regional model uses the network-wide ratio to size
    the share of one depot's releases that belongs to the 35 selected suppliers.
    """
    release = [sum(commodity(p)) for p in sorted(folder.glob("depot_*/release.csv"))]
    demand = [sum(commodity(p)) for p in sorted(folder.glob("customer_*/demand.csv"))]
    return dict(release=sum(release), demand=sum(demand),
                depots=sum(v > 0 for v in release), suppliers=sum(v > 0 for v in demand))


def extract(root):
    folder = root / ANCHOR
    km = matrix(folder / "distances.csv")
    hours = matrix(folder / "transport_durations.csv")
    plans = regional_plan(folder, float("inf"))
    active = [code for code, values in plans.items() if sum(values.values()) > 0]
    codes = sorted(active, key=lambda code: (km[DEPOT][code], int(code)))[:35]
    dates = sorted(plans[codes[0]])
    sites = [folder / f"customer_{code}" for code in codes] + [folder / f"depot_{DEPOT}"]
    costs = [per_commodity(site / "per_commodity.csv") for site in sites]
    # Like the reference reader, require every per-day file to share the calendar.
    for site in sites:
        for name in ("demand.csv", "release.csv", "maximum_stock.csv"):
            if (site / name).exists() and dated(site / name) != dates:
                raise ValueError(f"{site.name}/{name} is not aligned with the plan dates")
    header, values = rows(folder / "general_constants.csv")
    folders = sorted(root.glob("21????"))
    if len(folders) != 71:
        raise ValueError("Expected the complete archive with 71 snapshots")
    prior = root / "210520"
    previous = [prior / site.name for site in sites]
    for name, current in (("distances", km), ("transport_durations", hours)):
        old = matrix(prior / f"{name}.csv")
        if any(old[i][j] != current[i][j] for i in codes + [DEPOT] for j in codes):
            raise ValueError("The opening replay requires unchanged lanes")
    if ([per_commodity(site / "per_commodity.csv") for site in previous] != costs
            or rows(prior / "general_constants.csv")[1][5:] != values[5:]
            or commodity(prior / "commodity_lengths.csv") != commodity(folder / "commodity_lengths.csv")):
        raise ValueError("Opening stocks, tariffs or capacity differ")
    prior_plan = regional_plan(prior, float("inf"))
    calendar = sorted(prior_plan[codes[0]])
    if calendar[7] != dates[0]:
        raise ValueError("Expected seven prior dates")
    return dict(
        prior=dict(dates=calendar, plan=[[prior_plan[c][day] for c in codes] for day in calendar],
                   release=commodity(previous[-1] / "release.csv")[:7],
                   limit=[commodity(site / "maximum_stock.csv")[:7] for site in previous]),
        network=network(folder),
        codes=codes + [DEPOT], dates=dates, active=len(active),
        constants=dict(zip(header[1:], map(int, values[1:]), strict=True)),
        length=commodity(folder / "commodity_lengths.csv")[0],
        coord=[list(map(float, rows(site / "global.csv")[1][-2:])) for site in sites],
        initial=[row[0] for row in costs],  # initial_inventory column
        excess=[row[1] for row in costs],
        short=[row[2] for row in costs[:-1]],
        limit=[commodity(site / "maximum_stock.csv") for site in sites],
        release=commodity(sites[-1] / "release.csv"),
        plan=[[plans[c][day] for c in codes] for day in dates],
        km=[[km[i][j] for j in codes + [DEPOT]] for i in codes + [DEPOT]],
        hours=[[hours[i][j] for j in codes + [DEPOT]] for i in codes + [DEPOT]],
        train=revisions([f for f in folders if f.name < "210401"], "2021-01-01", "2021-04-01"),
        validation=revisions([f for f in folders if "210401" <= f.name < ANCHOR],
                             "2021-04-01", "2021-05-26"),
    )


if __name__ == "__main__":
    OUTPUT.write_text(json.dumps(extract(Path(sys.argv[1])), separators=(",", ":")) + "\n")
