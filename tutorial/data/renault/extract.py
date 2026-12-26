"""Rebuild the reduced case from Bouvier et al., doi:10.5281/zenodo.8177237.

Run with Python and the path to the downloaded instances.tar.gz. No unpacking needed.
"""
import csv
import json
import sys
import tarfile
from pathlib import Path

DEPOT = "90017100"
PACK = "SLI---0770"
PLANS = ("210712", "210713", "210714")


def extract(archive):
    tables = {}
    with tarfile.open(archive, "r|gz") as source:
        for member in source:
            parts = member.name.split("/")
            if len(parts) < 3 or parts[1] not in PLANS or not member.name.endswith(".csv"):
                continue
            if len(parts) == 4 and parts[2].startswith("depot_") and parts[2] != "depot_" + DEPOT:
                continue
            rows = source.extractfile(member).read().decode().splitlines()
            tables[parts[1], "/".join(parts[2:])] = list(csv.reader(rows))

    def series(plan, site, field):
        header, *rows = tables[plan, site + "/" + field + ".csv"]
        values = next(row for row in rows if row[0] == PACK)
        return dict(zip(header[1:], map(int, values[1:]), strict=True))

    header, *rows = tables[PLANS[0], "distances.csv"]
    distances = dict(zip(header[1:], next(row[1:] for row in rows if row[0] == DEPOT)))
    candidates = [code for code in distances
                  if all((plan, "customer_" + code + "/demand.csv") in tables for plan in PLANS)
                  and sum(series(PLANS[0], "customer_" + code, "demand").values()) > 0]
    suppliers = sorted(candidates, key=lambda code: (int(distances[code]), int(code)))[:35]
    sites = ["depot_" + DEPOT] + ["customer_" + code for code in suppliers]

    def matrix(name):
        header, *rows = tables[PLANS[0], name + ".csv"]
        lookup = {row[0]: dict(zip(header[1:], row[1:])) for row in rows}
        ids = [DEPOT] + suppliers
        return [[int(lookup[i][j]) for j in ids] for i in ids]

    dates = list(series(PLANS[0], sites[0], "release"))
    data = {"depot": DEPOT, "suppliers": suppliers, "commodity": PACK,
            "dates": dates, "km": matrix("distances"), "hours": matrix("transport_durations")}
    header, row = tables[PLANS[0], "general_constants.csv"]
    data["costs"] = {key: int(row[header.index(key)]) for key in
                     ("vehicle_capacity", "km_cost", "vehicle_cost", "stop_cost",
                      "nb_transport_hours_per_day")}
    data["coordinates"] = [list(map(float, tables[PLANS[0], site + "/global.csv"][1][-2:]))
                           for site in sites]
    data["length"] = int(dict(tables[PLANS[0], "commodity_lengths.csv"])[PACK])
    data["terms"] = [series(PLANS[0], site, "per_commodity") for site in sites]
    limits = [series(PLANS[0], site, "maximum_stock") for site in sites]
    data["limits"] = [[limit[date] for date in dates] for limit in limits]
    data["plans"] = {}
    for plan in PLANS:
        flows = [series(plan, site, "demand" if i else "release")
                 for i, site in enumerate(sites)]
        data["plans"][plan] = [[flow[date] for date in dates] for flow in flows]
    return data


if __name__ == "__main__":
    result = extract(sys.argv[1])
    Path(__file__).with_name("case.json").write_text(json.dumps(result, indent=2) + "\n")
