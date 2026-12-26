"""Re-optimize for an operating network and isolate the effect of inherited stock."""
import cimba as cb

from .model import Network, WINDOW, opening_stock
from .service import Design, optimize, select

COVERS = (0, 1, 5, 10)


def study(target=.95):
    rows = optimize(target, seed=57121, opening_cover=5)
    winner = select(rows)
    if winner is None:
        raise ValueError("No feasible design for this opening state")
    # Keep the new policy fixed across openings. Then change policy only.
    old = Design(4, 1., 10, 150.)  # the 80% empty-start policy (service.py)
    designs = [winner] * len(COVERS) + [old]
    m = Network()
    m.opening_cover, m.mode, m.buffer, m.horizon, m.priority = cb.sweeps(
        COVERS + (5,), *zip(*designs))
    out = cb.Experiment(m, window=WINDOW, seed=57122, replications=512,
                        seeding="common").run(on_failure="raise")[m]
    return winner, out


if __name__ == "__main__":
    for cover in COVERS:
        units = opening_stock(cover)
        print(cover, "days of cover, suppliers", sum(units[:-1]), "depot", units[-1])
    winner, out = study()
    print("Selected", winner)
    print("Columns: selected rule at 0, 1, 5, 10 days, then previous rule at 5 days")
    for name in ("total", "transport", "shortage", "supplier_excess", "depot_excess",
                 "fill", "opening_short", "substitutes", "requested"):
        samples = getattr(out, name)
        print(name, samples.mean())
    print("Fill intervals", out.fill.summary().confidence_interval())
    print("Fraction meeting floor", (out.fill.values >= .95).mean(axis=1))
