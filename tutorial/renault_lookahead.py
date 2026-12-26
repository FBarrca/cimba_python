"""Replan empty-container dispatch each day. Run python -m tutorial.renault_lookahead."""

import numpy as np
from numba.extending import register_jitable

import cimba as cb
from tutorial.renault import DAYS, EXCESS, FLOWS, LIMIT, N, PLANS, SHORT, Packaging, manifest, routes


@register_jitable
def score(day, stock, load, forecast):
    """Project today's load followed by tomorrow-only dispatch to the end of the plan."""
    have = np.empty(N, dtype=np.int64)
    send = np.empty(N, dtype=np.int64)
    for i in range(N):
        have[i] = stock[i]
        send[i] = load[i]
    cost = 0
    for t in range(day, DAYS):
        if t > day:
            have[0] += FLOWS[0, 0, t]
            for s in range(1, N):
                need = forecast[s * DAYS + t]
                cost += SHORT[s] * max(0, need - have[s])
                have[s] = max(0, have[s] - need)

            manifest(t, have, forecast, 1, 0, send)

        _, freight = routes(send)
        cost += freight
        for s in range(1, N):
            have[0] -= send[s]
            have[s] += send[s]
            cost += EXCESS[s] * max(0, have[s] - LIMIT[s, t])
        have[0] = min(have[0], LIMIT[0, t])
    return cost


@register_jitable
def choose(day, stock, forecast, cover, load):
    """Compare waiting with one network-wide manifest for each cover horizon."""
    trial = np.zeros(N, dtype=np.int64)
    best = np.inf
    for days in range(min(cover + 1, DAYS - day)):
        if days:
            manifest(day, stock, forecast, days, 0, trial)
        cost = score(day, stock, trial, forecast)
        if cost < best:
            best = cost
            for s in range(1, N):
                load[s] = trial[s]


class Rollout(Packaging):
    """Score alternative loads on copies of today's observed inventory."""

    horizon: cb.Param[int] = 5

    @cb.function
    def dispatch(self, day: int) -> None:
        for s in range(1, N):
            for t in range(day + 1, DAYS):
                self.outlook[s * DAYS + t] = self.forecast_need(s, t)
        choose(day, self.stock, self.outlook, self.horizon, self.load)
        self.ship()


def study():
    policies = {"One day": Packaging(), "Three days": Packaging(), "Rollout": Rollout()}
    policies["Three days"].horizon = 3
    results = {}
    for name, model in policies.items():
        model.scenario = cb.sweep(*range(len(PLANS)))  # pyright: ignore[reportAttributeAccessIssue]
        results[name] = cb.Experiment(model, seed=12).run(on_failure="raise")[model]
    return results


if __name__ == "__main__":
    print("Policy        Scenario  Trips  Substitutes  Freight  Excess   Total")
    for policy, result in study().items():
        for i, plan in enumerate(PLANS):
            print(f"{policy:12}  {plan}    {result.trips.values[i].item():5.0f}"
                  f"  {result.substitutes.values[i].item():11.0f}  {result.freight.values[i].item():7.0f}"
                  f"  {result.excess.values[i].item():6.0f}  {result.cost.values[i].item():6.0f}")
