"""Chapters 14 and 15: choose the next drink from the state of the plant.

Compares the fixed sequence with a rule that makes the most urgent drink,
tuning both on simulated weeks. Run with ``python -m tutorial.bottling_policies``.
Add ``--service-level`` to compare a service target with a price for lost sales.
"""

import sys

import numpy as np

import cimba as cb
from cimba import inputs

from tutorial.bottling import (
    CHANGEOVER, CHANGEOVER_COST, DEMAND, DRINKS, STORAGE, FixedSequence, HEADER, Plant, Policy,
    bind, report, simulate, tune)


class MostUrgent(Policy):
    """Finish the run, then make the drink that will run out first."""

    start: cb.Param[float] = 2.5
    target: cb.Param[float] = 8.5

    @cb.function
    def next_drink(self) -> int:
        plant = self.plant
        if plant.running and plant.drinks[plant.setup].cover() < self.target:
            return plant.setup
        urgent = 0
        for i in range(len(plant.drinks)):
            if plant.drinks[i].cover() < plant.drinks[urgent].cover():
                urgent = i
        return urgent if plant.drinks[urgent].cover() < self.start else -1


def compare(*policies, replications=2000, workers=None):
    """Run every policy on the same orders, line stops and demand."""
    plant = bind(Plant(cb.sweep(*policies)))
    return plant, simulate(plant, replications, workers=workers)


def faster_changeovers(factor):
    """Changeovers that take ``factor`` times as long."""
    return inputs.dist.gamma(shape=4, scale=factor * CHANGEOVER / 4)


def service_levels(prices=(40, 120, 300), target=0.98, replications=1000, workers=None):
    """The cheapest settings at each price of a lost pallet, with and without a target."""
    policy = MostUrgent()
    starts, targets = np.arange(2.0, 12.5, 0.5).tolist(), np.arange(8.0, 17.0).tolist()
    policy.start, policy.target = cb.sweep(*starts), cb.sweep(*targets)
    plant = bind(Plant(policy))
    days = simulate(plant, replications, workers=workers)[plant]
    lost = days.lost.mean()
    service = 1 - lost / (7 * sum(DEMAND))
    enough = np.flatnonzero(service >= target)
    for price in prices:
        cost = (7 * STORAGE * days.stock.mean() + price * lost
                + CHANGEOVER_COST * days.changeovers.mean())
        best, forced = cost.argmin(), enough[cost[enough].argmin()]
        yield price, service[best], cost[best], cost[forced]


def show_service_levels():
    print(f"{'Lost pallet':<13}{'Best service':>13}{'Cost/week':>11}{'Cost at 98%':>13}{'Extra':>7}")
    for price, service, cost, forced in service_levels():
        print(f"{f'€{price}':<13}{service:>13.1%}{cost:>11,.0f}{forced:>13,.0f}"
              f"{forced / cost - 1:>+7.0%}")


def settings(policy):
    return f"start {policy.start:g}, target {policy.target:g}"


def main():
    print("Same settings, chosen on averages\n" + HEADER)
    plant, results = compare(FixedSequence(), MostUrgent())
    for p, name in enumerate(("Fixed sequence", "Most urgent")):
        report(name, results[plant], p)

    fixed, urgent = FixedSequence(), MostUrgent()
    tune(fixed)
    tune(urgent)
    print(f"\nTuned on simulated weeks\n  Fixed sequence: {settings(fixed)}\n"
          f"  Most urgent: {settings(urgent)}\n{HEADER}")
    plant, results = compare(fixed, urgent)
    for p, name in enumerate(("Fixed sequence", "Most urgent")):
        report(name, results[plant], p)
    change = results[plant].cost.compare(a=0, b=1)
    lower, upper = change.confidence_interval(0.95)
    print(f"Most urgent minus fixed: {change.difference:+,.0f} euros a week "
          f"(95% CI {lower:+,.0f} to {upper:+,.0f})")
    print("\nLost sales, % of demand")
    for name, drink in zip(DRINKS, plant.drinks):
        share = 100 * results[drink].lost_share.mean()
        print(f"  {name:<8}{share[0]:>6.1f}{share[1]:>6.1f}")

    quick = MostUrgent()
    changeover = faster_changeovers(0.5)
    tune(quick, changeover=changeover)
    print(f"\nChangeovers in half the time\n{HEADER}")
    for name, policy in (("Old settings", urgent), ("Retuned", quick)):
        plant = bind(Plant(policy))
        plant.changeover = changeover
        report(name, simulate(plant)[plant])
    print(f"  Retuned: {settings(quick)}")


if __name__ == "__main__":
    if "--service-level" in sys.argv[1:]:
        show_service_levels()
    else:
        main()
