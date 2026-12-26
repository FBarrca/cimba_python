"""Delay depot releases by one day in a controlled sensitivity experiment."""

import cimba as cb
from tutorial.renault import FLOWS, Packaging
from tutorial.renault_search import BASELINE


class Delayed(Packaging):
    shock: cb.Input[float] = cb.inputs.dist.uniform()
    probability: cb.Param[float] = 0.1
    pending: int = 0
    arrivals: cb.Dataset = cb.Dataset()

    @cb.function
    def release_today(self, day: int) -> int:
        batch = FLOWS[self.scenario, 0, day]
        today = self.pending
        # One draw per date, including days with no batch, under every policy.
        self.pending = batch if self.shock.next() < self.probability else 0
        today += batch - self.pending
        self.arrivals.record(today)
        return today


def paired(probability=0.1, replications=2000, *, chosen=(4, 0), record=False):
    """Run both rules on identical release schedules within each replication."""
    model = Delayed()
    model.scenario = 2
    model.probability = probability
    if record:
        model.arrivals.capture()
    model.horizon, model.buffer = cb.sweeps(*zip(BASELINE, chosen))  # pyright: ignore[reportAttributeAccessIssue]
    return cb.Experiment(model, replications=replications, seed=87).run(on_failure="raise")[model]


if __name__ == "__main__":
    for p in (0.0, 0.1, 0.25):
        result = paired(p)
        change = result.cost.compare(a=0, b=1)
        lo, hi = change.confidence_interval()
        print(f"{p:.0%} late  means {result.cost.mean().round(1)}  "
              f"chosen minus baseline {change.difference:.1f}  95% CI [{lo:.1f}, {hi:.1f}]")
