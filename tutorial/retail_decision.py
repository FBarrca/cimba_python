"""Check the hidden requests, then measure cost, service and regret on new years."""

import numpy as np

import cimba as cb
from tutorial import inventory_benchmark as inv
from tutorial.retail_history import TRAIN, TRUE_MEAN, history, synthetic
from tutorial.retail_policy import choose_rules, new_years
from tutorial.retail_replay import euros, replay, saving


def audit_years(rules):
    """Use the synthetic generator and a fresh seed after freezing the choices."""
    fresh = new_years(rules, TRUE_MEAN, 64, seed=47)
    bounds = []
    for year in range(64):
        wanted = fresh.wanted.prefix(0, year).astype(np.int64)
        late = fresh.late.prefix(0, year).astype(bool)
        cost, _ = inv.hindsight(wanted, late)
        bounds.append(cost)
    return fresh, np.array(bounds)


def check_year(train, test, rules):
    rows, truth = synthetic()
    observed = np.concatenate((train, test))
    if not np.array_equal(rows, np.column_stack([observed[k] for k in observed.dtype.names])):
        raise ValueError("the answer key applies only to the supplied synthetic ledger")
    requests = cb.inputs.trace(truth[TRAIN:])
    known = replay(test, rules, requests, capture=True)
    print("Week 108 requests:", truth[TRAIN + 3])
    for i, rule in enumerate(rules):
        sold = int(known.sales.trial(i, 0)[1][3])
        print(f"{rule}: sold {sold}, annual cost {euros(known.cost.values[i, 0])}, "
              f"saving {euros(saving(known, i)[0])}")
    return known


def annual_regret(fresh, bounds):
    regret = cb.Samples(fresh.cost.values - bounds)
    if np.any(regret.values < 0):
        raise ValueError("a policy beat hindsight, check the inputs and costs")
    return regret


def report_years(rules, fresh, bounds, threshold=.98):
    regret = annual_regret(fresh, bounds)
    print(f"Hindsight {euros(bounds.mean())} per year")
    for i, rule in enumerate(rules):
        fill = fresh.fill.values[i]
        print(f"{rule}: cost {euros(fresh.cost.mean()[i])}, fill {fill.mean():.2%}, "
              f"years at {threshold:.0%} {sum(fill >= threshold)}/{len(fill)}, "
              f"regret {euros(regret.mean()[i])}")


def compare_costs(fresh, a, b, label):
    change = fresh.cost.compare(a=a, b=b)
    lo, hi = change.confidence_interval()
    print(f"{label}: {euros(change.difference)}, 95% CI {euros(lo)} to {euros(hi)}")


def reveal(train, test, rules, service):
    check_year(train, test, rules)
    choices = rules + ([service] if service is not None else [])
    fresh, bounds = audit_years(choices)
    report_years(choices, fresh, bounds)
    compare_costs(fresh, 1, 0, "Current minus grid")
    compare_costs(fresh, 2, 1, "Grid minus search")
    if service is not None:
        compare_costs(fresh, 1, 3, "Service minus grid")


def main():
    train, test = history()
    _, rules, service, _ = choose_rules(train)
    reveal(train, test, rules, service)


if __name__ == "__main__":
    main()
