"""Chapter 20: operate a battery with a cost function approximation (CFA).

A wind farm and a battery serve a town that needs more power in the evening
than the grid can deliver. Every hour the operator plans the next 12 hours by
solving a linear problem written in Pyomo. The problem trusts the wind
forecast, so we plan with ``theta`` times the forecast and let a simulation
find the best ``theta``.
"""
# Decisions replace Param values on the host; pyright types those fields as floats.
# pyright: reportAttributeAccessIssue=false

import numpy as np
import pyomo.environ as pyo

import cimba as cb

HORIZON = 12
DAYS = 7
HOURS = np.arange(24)
NIGHT, EVENING = HOURS < 6, (HOURS >= 17) & (HOURS < 22)
PRICE = 50 + 10 * np.cos(2 * np.pi * (HOURS - 18.3) / 24)       # per MWh, high at 18:00
DEMAND = np.where(EVENING, 70.0, np.where(NIGHT, 30.0, 50.0))   # MWh in the hour
FORECAST = 30.0                                                 # average wind, MWh
WEAR = 30.0                                                     # per MWh charged
SHORTAGE = 1000.0                                               # per MWh not delivered


def planning_problem():
    """The cheapest way through the next hours if the wind follows ``wind``."""
    m = pyo.ConcreteModel("battery plan")
    m.T = pyo.RangeSet(0, HORIZON - 1)                          # 0 is this hour
    positive = pyo.NonNegativeReals

    # Numbers that the simulation fills in
    m.wind = pyo.Param(m.T, mutable=True)
    m.demand = pyo.Param(m.T, mutable=True)
    m.price = pyo.Param(m.T, mutable=True)
    m.stored = pyo.Param(mutable=True)

    # Decisions
    m.buy = pyo.Var(m.T, domain=positive, bounds=(0, 45))       # the grid's limit
    m.charge = pyo.Var(m.T, domain=positive, bounds=(0, 30))
    m.discharge = pyo.Var(m.T, domain=positive, bounds=(0, 30))
    m.level = pyo.Var(m.T, domain=positive, bounds=(0, 100))    # the battery's size
    m.short = pyo.Var(m.T, domain=positive)                     # demand not met

    def meet_demand(m, t):
        return (m.wind[t] + m.buy[t] + m.discharge[t] + m.short[t]
                >= m.demand[t] + m.charge[t])

    def battery(m, t):
        before = m.level[t - 1] if t > 0 else m.stored
        return m.level[t] == before + 0.9 * m.charge[t] - m.discharge[t]

    m.meet_demand = pyo.Constraint(m.T, rule=meet_demand)
    m.battery = pyo.Constraint(m.T, rule=battery)
    # Slightly cheaper later, so that no two plans are equally good
    m.cost = pyo.Objective(expr=sum(0.99 ** t * (
        m.price[t] * m.buy[t] + WEAR * m.charge[t] + SHORTAGE * m.short[t]) for t in m.T))
    return m


class WindBattery(cb.Model):
    theta: cb.Param[float] = 1.0                    # how much of the forecast to trust
    change: cb.Input[float] = cb.inputs.dist.normal(mean=0.0, sd=0.15)

    # State
    hour: int = 0
    stored: float = 50.0                            # MWh in the battery
    windy: float = 1.0                              # 1 is average wind

    # Results, per day
    cost: cb.Output[float] = 0.0
    short: cb.Output[float] = 0.0
    reserve: cb.Dataset = cb.Dataset()              # MWh at the end of each hour

    @cb.solvers.highs(planning_problem())
    def policy(self, m):
        """Describe the next hours. Calling this method returns the plan."""
        m.stored = self.stored
        for t in range(HORIZON):
            hour = (self.hour + t) % 24
            m.demand[t] = DEMAND[hour]
            m.price[t] = PRICE[hour]
            m.wind[t] = self.theta * FORECAST       # later hours: a forecast
        m.wind[0] = self.windy * FORECAST           # this hour: known

    @cb.process
    def run(self):
        while self.hour < DAYS * 24:
            # New information: the wind drifts back to average, with surprises
            self.windy = max(0.0, 1.0 + 0.8 * (self.windy - 1.0) + self.change.next())

            # Decision
            plan = self.policy()

            # Cost and transition: only the plan for this hour is carried out
            self.cost += (PRICE[self.hour % 24] * plan.buy[0] + WEAR * plan.charge[0]
                          + SHORTAGE * plan.short[0]) / DAYS
            self.short += plan.short[0] / DAYS
            self.stored = plan.level[0]
            self.reserve.record(self.stored)
            self.hour += 1
            cb.hold(1.0)


def compare(*thetas, replications=100, workers=None):
    system = WindBattery()
    system.theta = cb.sweep(*thetas)
    results = cb.Experiment(system, replications=replications, seed=1).run(workers=workers)
    return results[system]


def tune(*, replications=30, validation=100, workers=None):
    system = WindBattery()
    system.theta = cb.decision(0.0, 1.2, step=0.1)
    best = cb.Optimization(
        system,
        minimize=lambda results: results[system].cost,
        replications=replications,
        seed=20,
    ).run(validation=validation, workers=workers)
    return system, best


def main():
    thetas = 0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0
    outcome = compare(*thetas)
    print("theta   cost per day   not delivered (MWh per day)")
    for theta, cost, short in zip(thetas, outcome.cost.mean(), outcome.short.mean()):
        print(f"{theta:5.1f}   {cost:12,.0f}   {short:8.2f}")

    system, best = tune()
    theta, estimate = best[system.theta], best.estimate
    print(f"Best theta: {theta:.1f}, cost {estimate.mean:,.0f} "
          f"(95% CI {estimate.lower:,.0f} to {estimate.upper:,.0f})")

    change = compare(1.0, theta).cost.compare(a=0, b=1)
    lower, upper = change.confidence_interval(.95)
    print(f"Change from trusting the forecast: {change.difference:,.0f} "
          f"(95% CI {lower:,.0f} to {upper:,.0f})")


if __name__ == "__main__":
    main()
