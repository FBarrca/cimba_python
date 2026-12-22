"""Chapter 22: learn what each run is worth instead of simulating it every time.

The simulations of chapter 21 run beforehand on many plant states. A neural
network learns their costs, and the policy asks the network.
Run with ``python -m tutorial.bottling_value``. It takes about three minutes.
Add ``--scoreboard`` to compare every policy since chapter 16 on the same quarters.
"""

import sys
import time

import numpy as np
from numba import njit, prange
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import cimba as cb
from cimba import inputs

from tutorial.bottling import DEMAND, WINDOW, FixedSequence
from tutorial.bottling_forecast import fit, forecasting_plant
from tutorial.bottling_lookahead import (
    AHEAD, MEMORY, N, OPTIONS, SAFETY_STOCK, SIZES, SPREAD, RunPolicy, buffered_planner, decode,
    imagine, planner, rule, simulate)

START, TARGET, HORIZON = 4.5, 9.5, 21.0         # as in PlanAhead
FUTURES = 100
STATES = 8000                                   # plant states per round of training
WORST = 6000.0                                  # euros, all worse options count the same


class LearnedValue(RunPolicy):
    """Look up what each option costs."""

    value: cb.Input[float]
    state: cb.Array[float] = cb.Array(3 * N)

    @cb.function
    def score_options(self) -> None:
        for i in range(N):
            drink = self.plant.drinks[i]
            self.state[i] = drink.cover()
            self.state[N + i] = drink.outlook
            self.state[2 * N + i] = 1.0 if i == self.plant.setup else 0.0
        self.value.predict_into(self.score, self.state)


@njit(parallel=True)
def option_costs(states, surprises):
    """Mean imagined cost of every option in every state."""
    demand = np.array(DEMAND)
    costs = np.zeros((len(states), OPTIONS))
    for s in prange(len(states)):
        cover, outlook = states[s, :N], states[s, N:2 * N]
        setup = int(np.argmax(states[s, 2 * N:]))
        future = np.empty(N * (AHEAD + 1))
        for f in range(FUTURES):
            surprise = surprises[(s * FUTURES + f) % len(surprises)]
            for i in range(N):
                level = 0.0
                for week in range(AHEAD):
                    memory = MEMORY if week > 0 else 0.0
                    level = memory * level + (1 - memory**2)**0.5 * surprise[week, i]
                    future[N * week + i] = np.exp(SPREAD * level - SPREAD**2 / 2)
                future[i] *= outlook[i]
            for option in range(OPTIONS):
                drink, size = decode(option)
                costs[s, option] += imagine(
                    cover * demand, demand, future, setup, drink, size,
                    START, TARGET, HORIZON) / FUTURES
    return costs


def random_states(rng, n):
    """Stock from empty to several weeks, any outlook and any setup."""
    cover = rng.gamma(1.5, 5.0, (n, N)) * (rng.random((n, N)) > 0.08)
    outlook = np.exp(rng.normal(0, SPREAD, (n, N)))
    return np.hstack((cover, outlook, np.eye(N)[rng.integers(0, N, n)]))


def visited_states(model, rng, n, seed):
    """States in which the plant had to choose while it followed ``model``."""
    plant = forecasting_plant(learned(model, record=True), fit())
    results = cb.Experiment(plant, replications=100, window=WINDOW, seed=seed).run(
        on_failure="raise")
    record = results[plant.policy].value
    states = np.array([call.features for r in range(100) for call in record.requests(0, r)])
    return states[rng.permutation(len(states))[:n]]


def train(states, costs, seed=0):
    """Fit how much worse each option is than the best one, in thousands of euros."""
    regret = np.minimum(costs - costs.min(axis=1, keepdims=True), WORST) / 1000
    network = MLPRegressor(hidden_layer_sizes=(64, 64), early_stopping=True,
                           batch_size=256,  # pyright: ignore[reportArgumentType]
                           learning_rate_init=0.002, random_state=seed)
    return make_pipeline(StandardScaler(), network).fit(states, regret)


def learn(rounds=3, n=STATES, seed=0, fit_model=train):
    """Yield a model trained on random states, then on the states each model led to."""
    rng = np.random.default_rng(seed)
    surprises = rng.normal(size=(200_000, AHEAD, N))
    states = random_states(rng, n)
    costs = option_costs(states, surprises)
    yield len(states), (model := fit_model(states, costs))
    for k in range(rounds):
        visited = visited_states(model, rng, n, seed=1000 + k)
        states = np.vstack((states, visited))
        costs = np.vstack((costs, option_costs(visited, surprises)))
        yield len(states), (model := fit_model(states, costs))


def learned(model, record=False):
    policy = LearnedValue()
    policy.value = inputs.sklearn(model, record=record)
    return policy


def compare_choices(model, n=1500):
    """How often each policy keeps the drink, and what its choices cost in imagination."""
    rng = np.random.default_rng(77)
    states = visited_states(model, rng, n, seed=5000)

    def estimate():
        return option_costs(states, rng.normal(size=(200_000, AHEAD, N)))

    chosen = {"Plan, 100 futures": estimate().argmin(axis=1),
              "Learned": model.predict(states).argmin(axis=1)}
    precise = np.mean([estimate() for _ in range(10)], axis=0)     # 1,000 other futures
    for name, options in chosen.items():
        runs = options > 0
        drink = (options[runs] - 1) // len(SIZES)
        kept = states[runs, 2 * N + drink].mean()
        mistake = (precise[np.arange(n), options] - precise.min(axis=1)).mean()
        yield name, kept, mistake


def cautious_planner(gain=400.0):
    policy = planner(100)
    policy.caution = gain
    return policy


def scoreboard(network=None, replications=500):
    """The weekly cost of every way to run the line, on the same quarters."""
    if network is None:
        *_, (_, network) = learn()
    calendar = fit()
    on_averages, tuned = FixedSequence(), FixedSequence()
    tuned.start, tuned.target = 9.75, 12.0
    policies = {"Plan tuned on averages": on_averages, "Plan tuned on real weeks": tuned,
                "Rule": rule("No forecast"), "Rule and forecast": rule("Calendar, tuned"),
                "Plan with safety stock": buffered_planner(**SAFETY_STOCK),
                "Plan, 100 futures": planner(100), "Learned": learned(network)}
    return {name: simulate(policy, calendar, replications).cost.mean()[0]
            for name, policy in policies.items()}


def main(replications=500):
    calendar = fit()
    print(f"{'':<22}{'Stock':>6}{'Changes':>8}{'Lost':>6}{'Cost/week':>10}"
          f"{'vs plan':>8}{'95% CI':>17}{'Seconds':>8}")
    base = None

    def show(name, policy):
        nonlocal base
        began = time.perf_counter()
        days = simulate(policy, calendar, replications)
        seconds = time.perf_counter() - began
        cost = days.cost.values[0]
        base = cost if base is None else base
        comparison = f"{'':>25}"
        if cost is not base:
            change = cb.Samples(np.stack((base, cost))).compare(a=0, b=1)
            lower, upper = change.confidence_interval(0.95)
            comparison = f"{change.difference:>+8,.0f}{f'{lower:+,.0f} to {upper:+,.0f}':>17}"
        print(f"{name:<22}{days.stock.mean()[0]:>6.0f}{days.changeovers.mean()[0]:>8.1f}"
              f"{days.lost.mean()[0]:>6.1f}{cost.mean():>10,.0f}"
              f"{comparison}{seconds:>8.1f}", flush=True)

    show("Plan, 100 futures", planner(100))
    show("  switch for €400", cautious_planner())
    show("Rule", rule("No forecast"))
    rounds = list(learn())
    for states, model in rounds:
        show(f"Learned, {states:,} states", learned(model))
    print(f"\n{'':<20}{'Keeps the drink':>16}{'Imagined mistake':>18}")
    for name, kept, mistake in compare_choices(rounds[-1][1]):
        print(f"{name:<20}{kept:>16.0%}{mistake:>18,.0f}")


if __name__ == "__main__":
    if "--scoreboard" in sys.argv[1:]:
        for name, cost in scoreboard().items():
            print(f"{name:<26}{cost:>8,.0f}")
    else:
        main()
