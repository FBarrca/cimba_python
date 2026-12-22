"""Chapter 15: plan production with an optimization problem inside the simulation.

Every morning a factory solves a linear problem for the next five days. The
problem trusts the forecast, so we plan for ``theta`` times the forecast and
let a simulation find the best ``theta``.
"""
# Decisions replace Param values on the host; pyright types those fields as floats.
# pyright: reportAttributeAccessIssue=false

import numpy as np
import pyomo.environ as pyo

import cimba as cb

PRODUCTS, HORIZON = 6, 5
CAPACITY = 72.0                                         # units a day, all products
STOCK_COST, LATE_COST = 1.0, 9.0                        # per unit and day
USUAL = np.array([10.0, 14.0, 8.0, 12.0, 6.0, 10.0])    # 60 units a day
WEEK = np.array([0.8, 0.9, 0.9, 1.1, 1.3])              # Friday exceeds the capacity


def planning_problem():
    """The cheapest plan for the coming days, if demand equals ``need``."""
    m = pyo.ConcreteModel("production plan")
    m.P = pyo.RangeSet(0, PRODUCTS - 1)
    m.T = pyo.RangeSet(0, HORIZON - 1)                  # 0 is today

    m.need = pyo.Param(m.P, m.T, mutable=True)          # the simulation fills this in

    m.make = pyo.Var(m.P, m.T, domain=pyo.NonNegativeReals)
    m.stock = pyo.Var(m.P, m.T, domain=pyo.NonNegativeReals)
    m.late = pyo.Var(m.P, m.T, domain=pyo.NonNegativeReals)

    @m.Constraint(m.P, m.T)
    def balance(m, p, t):
        before = m.stock[p, t - 1] - m.late[p, t - 1] if t > 0 else 0
        return before + m.make[p, t] - m.need[p, t] == m.stock[p, t] - m.late[p, t]

    @m.Constraint(m.T)
    def capacity(m, t):
        return sum(m.make[p, t] for p in m.P) <= CAPACITY

    m.cost = pyo.Objective(expr=sum(
        STOCK_COST * m.stock[p, t] + LATE_COST * m.late[p, t] for p in m.P for t in m.T))
    return m


class Factory(cb.Model):
    theta: cb.Param[float] = 1.0                        # plan for theta x forecast
    days: cb.Param[int] = 30
    noise: cb.Input[float] = cb.inputs.dist.gamma(shape=4.0, scale=0.25)    # mean 1
    plan: cb.Solver = cb.solvers.highs(planning_problem())
    net: cb.Array[float] = cb.Array(PRODUCTS)           # stock, or minus the late orders
    cost: cb.Output[float]

    @cb.process
    def run(self):
        total = 0.0
        for day in range(self.days):
            for p in range(PRODUCTS):
                for t in range(HORIZON):
                    self.plan.need[p, t] = self.theta * USUAL[p] * WEEK[(day + t) % 5]
                self.plan.need[p, 0] -= self.net[p]     # use the stock we have
            self.plan.solve()

            for p in range(PRODUCTS):
                demand = USUAL[p] * WEEK[day % 5] * self.noise.next()
                self.net[p] += self.plan.make[p, 0] - demand
                total += (STOCK_COST * max(self.net[p], 0.0)
                          + LATE_COST * max(-self.net[p], 0.0))
            cb.hold(1.0)
        self.cost = total / self.days


def compare(*thetas, replications=200, workers=None):
    factory = Factory()
    factory.theta = cb.sweep(*thetas)
    results = cb.Experiment(factory, replications=replications, seed=21).run(workers=workers)
    return results[factory].cost


def tune(*, replications=50, validation=400, workers=None):
    factory = Factory()
    factory.theta = cb.decision(1.0, 2.0, step=0.02)
    best = cb.Optimization(
        factory,
        minimize=lambda results: results[factory].cost,
        replications=replications,
        seed=20,
    ).run(validation=validation, workers=workers)
    return factory, best


def main():
    thetas = 1.0, 1.1, 1.2, 1.3, 1.4, 1.5
    print("theta   cost per day")
    for theta, mean in zip(thetas, compare(*thetas).mean()):
        print(f"{theta:5.2f}   {mean:12.1f}")

    factory, best = tune()
    theta, estimate = best[factory.theta], best.estimate
    print(f"Best theta: {theta:.2f}, cost {estimate.mean:.1f} "
          f"(95% CI {estimate.lower:.1f} to {estimate.upper:.1f})")

    saving = compare(1.0, theta).compare(a=0, b=1)
    lower, upper = saving.confidence_interval(.95)
    print(f"Change from trusting the forecast: {saving.difference:.1f} "
          f"(95% CI {lower:.1f} to {upper:.1f})")


if __name__ == "__main__":
    main()
