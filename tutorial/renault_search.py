"""Select one dispatch rule on July 12 and 13, then replay July 14 separately."""
# Decisions and sweeps temporarily occupy integer Param fields on the host.
# pyright: reportAttributeAccessIssue=false

from itertools import product

import cimba as cb

from tutorial.renault import Packaging


RULES = tuple(product(range(1, 8), range(7)))
BASELINE = (1, 0)


def costs(scenario):
    """Score the finite decision space exactly for one planning record."""
    model = Packaging()
    model.scenario = scenario
    days = cb.decision(1, 7)
    reserve = cb.decision(0, 6)
    model.horizon = days
    model.buffer = reserve
    study = cb.Optimization(model, minimize=lambda r: r[model].cost, replications=1)
    candidates = [{days: h, reserve: b} for h, b in RULES]
    scores = study.evaluate(candidates, on_failure="raise")
    return {rule: int(score.samples.item()) for rule, score in zip(RULES, scores, strict=True)}


def tune():
    """Rank by worst regret, breaking ties by shorter cover then smaller reserve."""
    july12, july13 = costs(0), costs(1)
    best12, best13 = min(july12.values()), min(july13.values())
    regret = {rule: max(july12[rule] - best12, july13[rule] - best13) for rule in RULES}
    ranked = sorted(RULES, key=lambda rule: (regret[rule], rule))
    return [(rule, july12[rule], july13[rule], regret[rule]) for rule in ranked]


def stress_test(chosen):
    """Compare only the baseline and the chosen rule on July 14."""
    model = Packaging()
    model.scenario = 2
    model.horizon, model.buffer = cb.sweeps(*zip(BASELINE, chosen))
    return cb.Experiment(model).run(on_failure="raise")[model]


if __name__ == "__main__":
    ranking = tune()
    print(" Days Reserve  July 12  July 13  Worst regret")
    for (days, reserve), first, second, regret in ranking:
        if reserve == 0:
            print(f"{days:5} {reserve:7} {first:8} {second:8} {regret:13}")
    chosen = ranking[0][0]
    test = stress_test(chosen)
    print("July 14        Baseline   Chosen")
    for field in ("trips", "substitutes", "freight", "shortage", "excess", "cost"):
        baseline, selected = getattr(test, field).values.ravel()
        print(f"{field:14} {baseline:8.0f} {selected:8.0f}")
