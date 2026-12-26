"""Minimize simulated trajectory cost subject to a mean reusable-fill floor."""
from typing import NamedTuple

import cimba as cb
from .model import Network, WINDOW
from .evaluate import GRID


class Design(NamedTuple):
    mode: int
    buffer: float
    horizon: int
    priority: float


# The original four families only: the service study predates the sampled
# lookahead, and its results are reported for that menu.
MENU = [Design(p.mode, p.buffer, p.horizon, 0.) for p in GRID if p.mode < 4] + [
    Design(4, b, days, premium)
    for b in (0., 1., 3., 6., 12.)
    for days in (1, 3, 5, 10)
    for premium in (50., 150., 400.)
]


def optimize(target=.80, seed=8123, trials=64, opening_cover=0):
    """Evaluate every design on common paths with a PyCimba sample-mean bound."""
    m = Network()
    m.opening_cover = opening_cover
    m.mode = rule = cb.decision(0, 4)
    m.buffer = buffer = cb.decision(0., 12.)
    m.horizon = days = cb.decision(1, 10)
    m.priority = premium = cb.decision(0., 400.)
    study = cb.Optimization(
        m, minimize=lambda r: r[m].total, window=WINDOW, seed=seed, replications=trials,
        constraints={"fill": cb.Constraint(lambda r: r[m].fill, lower=target)},
    )
    scores = study.evaluate([dict(zip((rule, buffer, days, premium), p)) for p in MENU],
                            on_failure="raise")
    return list(zip(MENU, scores))


def select(rows):
    """Return no recommendation if the menu cannot satisfy the constraint."""
    winner = min((row for row in rows if row[1].feasible),
                 key=lambda row: row[1].estimate.mean, default=None)
    return None if winner is None else winner[0]


def validate(rows, trials=512, seed=93217, opening_cover=0):
    """Freeze the old winner, expanded cost winner and feasible winner."""
    best = select(rows)
    if best is None:
        raise ValueError("No feasible policy in the menu")
    cheapest = min(rows, key=lambda row: row[1].estimate.mean)[0]
    designs = [Design(3, 3., 6, 0.), cheapest, best]  # evaluate.py combined winner
    m = Network()
    m.opening_cover = opening_cover
    m.mode, m.buffer, m.horizon, m.priority = cb.sweeps(*zip(*designs))
    out = cb.Experiment(m, window=WINDOW, seed=seed, replications=trials,
                        seeding="common").run(on_failure="raise")[m]
    return designs, out


if __name__ == "__main__":
    rows = optimize()
    designs, out = validate(rows)
    print("Feasible designs", sum(r.feasible for _, r in rows))
    for p in designs:
        print(p, dict(rows)[p].constraints["fill"].estimate)
    for name in ("total", "transport", "shortage", "supplier_excess", "depot_excess",
                 "fill", "fill_ceiling", "opening_short", "substitutes", "requested"):
        samples = getattr(out, name)
        print(name, samples.mean(), samples.summary().confidence_interval())
    print("Fraction meeting floor", (out.fill.values >= .80).mean(axis=1))
    print("Paired cost", out.total.compare(a=1, b=2).confidence_interval())
