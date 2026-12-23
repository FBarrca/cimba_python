"""Test a replay on many ledgers and compare fixed rules under two demand models."""

import argparse

import numpy as np

import cimba as cb
from tutorial import inventory_benchmark as inv
from tutorial.retail_history import FIELDS, TRAIN, TRUE_MEAN, fit_mean, history, synthetic
from tutorial.retail_policy import choose_rules, new_years, optimize
from tutorial.retail_replay import completions, euros, replay, saving


def check_year(train, test, rules):
    rows, truth = synthetic()
    observed = np.concatenate((train, test))
    if not np.array_equal(rows, np.column_stack([observed[k] for k in observed.dtype.names])):
        raise ValueError("the answer key applies only to the supplied synthetic ledger")
    requests = cb.inputs.trace(truth[TRAIN:])
    known = replay(test, rules, requests, capture=True)
    for week in (108, 113):
        t = week - TRAIN - 1
        sold = [int(known.sales.trial(i, 0)[1][t]) for i in range(len(rules))]
        print(f"Week {week}: wanted {truth[TRAIN + t]}, sold {sold}")
    print(f"Revealed saving for {rules[1]}: {euros(saving(known)[0])}")
    return known


def score_history(seed, rules, draws):
    rows, requests = synthetic(seed)
    ledger = np.rec.fromarrays(rows.T, names=FIELDS)
    train, test = ledger[:TRAIN], ledger[TRAIN:]
    mean = fit_mean(train["sold"], train["stock"])

    capped = replay(test, rules, cb.inputs.trace(test["sold"]))
    filled = replay(test, rules, completions(test, mean), draws=draws)
    known = replay(test, rules, cb.inputs.trace(requests[TRAIN:]))
    return saving(capped)[0], saving(filled).mean(), saving(known)[0]


def repeat_replays(rules, histories=100, draws=128):
    """Keep the two buyers fixed. Refit demand on the first two years of each ledger."""
    seeds = range(2027, 2027 + histories)
    return np.array([score_history(seed, rules, draws) for seed in seeds])


def report_replays(scores):
    capped, filled, truth = scores.T
    print(f"Proposed rule won {sum(truth > 0)}/{len(truth)} test years")
    for name, estimate in [("Sales", capped), ("Reconstructed", filled)]:
        correct = np.sign(estimate) == np.sign(truth)
        error = np.abs(estimate - truth)
        print(f"{name}: right sign {correct.sum()}/{len(truth)}, "
              f"mean absolute error {euros(error.mean())}")
    print("Reconstruction identified", sum((truth < 0) & (filled < 0)),
          "of", sum(truth < 0), "years the current rule won")


def paired_savings(fresh, a, b):
    """Row b minus row a in each shared year."""
    change = fresh.cost.compare(a=a, b=b)
    lo, hi = change.confidence_interval()
    return (f"{euros(change.difference, 2)} "
            f"(95% CI {euros(lo, 2)} to {euros(hi, 2)})")


def compare_models(rules, mean, years=4096):
    for assumed in (mean, TRUE_MEAN):
        fresh = new_years(rules, assumed, years, seed=268)
        print(f"Weekly mean {assumed:.2f}, {years:,} new years")
        print("  Current minus grid:", paired_savings(fresh, a=1, b=0))
        print("  Grid minus search: ", paired_savings(fresh, a=2, b=1))
        print("  Mean fill:", "  ".join(f"{fill:.2%}" for fill in fresh.fill.mean()))
        if len(rules) == 4:
            print("  Service minus grid:", paired_savings(fresh, a=1, b=3))


def repeat_search(mean, grid, seeds=(49, 50, 51)):
    """Repeat the search, then compare the results on the same independent years."""
    chosen = [optimize(mean, grid, seed=seed)[0] for seed in seeds]
    fresh = new_years([grid, *chosen], mean, 4096, seed=268)
    for i, (seed, rule) in enumerate(zip(seeds, chosen), 1):
        print(f"Seed {seed}, {rule}: grid minus search {paired_savings(fresh, i, 0)}")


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


def evaluate(train, test, *, searches=False, hindsight=False):
    mean, rules, service, _ = choose_rules(train)
    pair = rules[:2]
    print(f"Current {pair[0]}, grid {pair[1]}, search {rules[2]}")
    check_year(train, test, pair)
    report_replays(repeat_replays(pair))
    choices = rules + ([service] if service is not None else [])
    print("Fill columns:", choices)
    compare_models(choices, mean)
    if searches:
        repeat_search(mean, pair[1])
    if hindsight:
        fresh, bounds = audit_years(choices)
        report_years(choices, fresh, bounds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--searches", action="store_true", help="repeat the optimization")
    parser.add_argument("--hindsight", action="store_true", help="measure regret on 64 years")
    args = parser.parse_args()
    train, test = history()
    evaluate(train, test, searches=args.searches, hindsight=args.hindsight)


if __name__ == "__main__":
    main()
