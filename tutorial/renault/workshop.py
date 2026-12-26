"""Show one simulated week in plain language: an event log and a timeline.

For workshops with planners and dispatchers. Run one trajectory with the
event log captured, then read it as a table (``event_log``), save it for a
spreadsheet (``save_csv``) or draw it (``timeline``). Every euro and
container in the log adds up to the simulation's own totals.

    uv run --extra plot python -m tutorial.renault.workshop
"""
import csv
from datetime import date
from pathlib import Path

import numpy as np

import cimba as cb
from . import data as d
from .model import CLOSE, DECIDE, DEPART, Event, Network, WINDOW, opening_stock

# Plain names for the policy families, for audiences outside analytics.
POLICIES = {
    "React when short": dict(mode=0),
    "Plan ahead with a buffer": dict(mode=3, buffer=3.0, horizon=6),
}
WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def run(policy, seed=103, **settings):
    """Simulate one 21-day trajectory and return its event log rows.

    Two policies run with the same seed face exactly the same requests.
    """
    model = Network()
    for name, value in {**policy, **settings}.items():
        setattr(model, name, value)
    model.log.capture()
    out = cb.Experiment(model, window=WINDOW, seed=seed).run(workers=1, on_failure="raise")[model]
    rows = out.log.trial(0, 0)[1].reshape(-1, 6)
    return rows, out


def day_name(day):
    when = date.fromisoformat(d.DATES[day])
    return f"{WEEKDAYS[when.weekday()]} {when.day} {when:%b}"


def clock(time):
    minutes = int(round(time * 24 * 60))
    day, minute = divmod(minutes, 24 * 60)
    return day, f"{minute // 60:02d}:{minute % 60:02d}"


def site_name(site):
    if site == d.N:
        return "Depot"
    return f"Supplier {d.CODES[site]} ({d.KM[d.N, site]} km)"


def replay(rows, opening):
    """Stock at every site after each event, rebuilt from the log alone."""
    stock = opening.astype(np.int64).copy()
    path = []
    for time, event, _, site, units, _ in rows:
        site, units = int(site), int(units)
        if event == Event.RELEASE:
            stock[d.N] += units
        elif event == Event.USE:
            stock[site] -= units
        elif event == Event.DEPART:
            stock[d.N] -= units
        elif event == Event.UNLOAD:
            stock[site] += units
        path.append((time, stock.copy()))
    return path


def event_log(rows, days=range(7), detail=False, opening=None):
    """Plain-language log entries: day, time, who, what, containers, euros.

    By default supplier use, shortages and storage charges are summed per
    morning or night; ``detail=True`` lists every supplier.
    """
    opening = opening_stock(0) if opening is None else opening
    path = replay(rows, opening)
    moments = np.array([p[0] for p in path])
    times = rows[:, 0]
    entries = []

    def on_hand(time):
        """Stock after the last event at or before ``time``."""
        k = np.searchsorted(moments, time, side="right") - 1
        return opening if k < 0 else path[k][1]

    def add(time, who, what, units, euros=0.0):
        day, hour = clock(time)
        if day in days:
            entries.append(dict(day=day_name(day), time=hour, who=who, what=what,
                                containers=int(units), euros=round(float(euros), 2)))

    stops = {}  # truck number -> list of (site, units), from its unload events
    for _, event, truck, site, units, _ in rows:
        if event == Event.UNLOAD:
            stops.setdefault(int(truck), []).append((int(site), int(units)))

    nights = np.arange(d.T) + CLOSE
    for time in np.unique(np.concatenate([times, nights])):
        block = rows[times == time]
        kinds = block[:, 1]
        for _, event, truck, site, units, euros in block[kinds == Event.RELEASE]:
            add(time, "Depot", f"receives {int(units)} empty containers from the plant", units)
        use = block[kinds == Event.USE]
        short = block[kinds == Event.SHORT]
        if detail:
            for _, _, _, site, units, _ in use:
                add(time, site_name(int(site)), "uses reusable containers", units)
            for _, _, _, site, units, euros in short:
                add(time, site_name(int(site)), "is short and buys substitutes", units, euros)
        else:
            if len(use):
                add(time, "Suppliers", f"use reusable containers at {len(use)} sites",
                    use[:, 4].sum())
            if len(short):
                add(time, "Suppliers", f"{len(short)} sites short, substitutes bought",
                    short[:, 4].sum(), short[:, 5].sum())
        for _, _, truck, _, units, euros in block[kinds == Event.DEPART]:
            plan = ", then ".join(f"{u} to {d.CODES[s]}" for s, u in stops.get(int(truck), []))
            add(time, "Dispatcher", f"books truck {int(truck)} for 08:00: {plan}", units, euros)
        for _, _, truck, site, units, _ in block[kinds == Event.UNLOAD]:
            add(time, f"Truck {int(truck)}", f"unloads at {site_name(int(site))}", units)
        excess = block[kinds == Event.EXCESS]
        if np.isclose(time % 1, CLOSE):
            stock = on_hand(time)
            if detail:
                for _, _, _, site, units, euros in excess:
                    add(time, site_name(int(site)), "holds containers above its limit", units, euros)
            elif len(excess):
                add(time, "Night count", f"{len(excess)} sites above their limit",
                    excess[:, 4].sum(), excess[:, 5].sum())
            add(time, "Night count",
                f"on hand: depot {stock[d.N]}, suppliers {stock[:d.N].sum()}", stock.sum())
    return entries


def save_csv(entries, path):
    """Write log entries for a spreadsheet."""
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(entries[0]))
        writer.writeheader()
        writer.writerows(entries)


def print_log(entries, limit=None):
    for e in entries[:limit]:
        money = f"€{e['euros']:,.0f}" if e["euros"] else ""
        print(f"{e['day']:>10} {e['time']}  {e['who']:<28} {e['what']:<62} "
              f"{e['containers']:>5} {money:>7}")


def timeline(runs, days=7, opening=None):
    """One panel pair per policy: trucks on the road, and stock with shortages."""
    import matplotlib.pyplot as plt

    opening = opening_stock(0) if opening is None else opening
    fig, axes = plt.subplots(2 * len(runs), 1, figsize=(11, 3.4 * len(runs)),
                             sharex=True, layout="constrained",
                             gridspec_kw=dict(height_ratios=[1.1, 1] * len(runs)))
    for k, (name, rows) in enumerate(runs.items()):
        road, levels = axes[2 * k], axes[2 * k + 1]
        rows = rows[rows[:, 0] < days]
        kinds = rows[:, 1]
        last = {}
        for time, _, truck, _, units, _ in rows[kinds == Event.UNLOAD]:
            last[int(truck)] = time
        lane = 0
        for time, _, truck, _, units, euros in rows[kinds == Event.DEPART]:
            start = np.floor(time) + DEPART
            end = last.get(int(truck), start)
            road.barh(lane, end - start, left=start, height=0.7, color="#167671")
            for t, _, tr, _, u, _ in rows[(kinds == Event.UNLOAD) & (rows[:, 2] == truck)]:
                road.plot(t, lane, "|", color="white", ms=7, mew=1.5)
            lane += 1
        sent = rows[kinds == Event.DEPART]
        missed = rows[kinds == Event.SHORT]
        road.set(ylabel="Trucks", yticks=[], ylim=(-0.8, max(lane, 1) - 0.2))
        road.set_title(f"{name}: {len(sent)} trucks, {int(sent[:, 4].sum())} containers sent, "
                       f"€{sent[:, 5].sum():,.0f} freight · {int(missed[:, 4].sum())} containers "
                       f"short, €{missed[:, 5].sum():,.0f} substitutes", loc="left", fontsize=10)

        path = replay(rows, opening)
        # Start from the opening balances and hold the last level to the edge.
        t = np.array([0.0] + [p[0] for p in path] + [days])
        levels_now = [opening] + [p[1] for p in path] + [path[-1][1] if path else opening]
        depot = np.array([x[d.N] for x in levels_now])
        suppliers = np.array([x[:d.N].sum() for x in levels_now])
        levels.step(t, depot, where="post", color="#253c59", label="Depot stock")
        levels.step(t, suppliers, where="post", color="#ce5c26", label="Stock at suppliers")
        short = rows[kinds == Event.SHORT]
        per_day = np.bincount(short[:, 0].astype(int), weights=short[:, 4], minlength=days)
        levels.bar(np.arange(days) + 0.25, per_day[:days], width=0.12, color="#b8323c",
                   label="Containers short (substitutes)")
        levels.set(ylabel="Containers")
        levels.legend(loc="upper left", frameon=False, fontsize=8, ncol=3)
        for ax in (road, levels):
            ax.spines[["top", "right"]].set_visible(False)
            for day in range(days + 1):
                ax.axvline(day, color="#e1e9ed", lw=0.8, zorder=0)
    axes[-1].set_xticks(np.arange(days) + 0.5, [day_name(i) for i in range(days)])
    axes[-1].set_xlim(0, days)
    return fig


def main():
    runs = {name: run(policy)[0] for name, policy in POLICIES.items()}
    root = Path(__file__).resolve().parents[2]
    timeline(runs).savefig(root / "docs/case_studies/renault/week.png", dpi=150)
    for name, rows in runs.items():
        print(name)
        print_log(event_log(rows, days=range(1)))


if __name__ == "__main__":
    main()
