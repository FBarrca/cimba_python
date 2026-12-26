"""Run from the repository root with python -m tutorial.constrained_inventory."""

import cimba as cb
from tutorial.policy_optimization import Store, WINDOW, store_cost, tunable_order_up_to


def tune(target=None):
    store = Store()
    store.policy = tunable_order_up_to()
    constraints = {}
    if target is not None:
        constraints["service"] = cb.Constraint(lambda r: r[store].fill_rate, lower=target)

    study = cb.Optimization(
        store,
        minimize=lambda r: store_cost(r, store),
        constraints=constraints,
        window=WINDOW,
        replications=32,
        seed=11,
    )
    best = study.run(evaluations=150, validation=256,
                     optimizer=cb.optimize.DifferentialEvolution(maxiter=30))
    fill = best.results[store].fill_rate.mean().item()
    label = "Unconstrained" if target is None else f"Target {target:.0%}"
    print(f"{label:15} level={best[store.policy.level]:3.0f}  fill={fill:.3%}  "
          f"cost={best.estimate.mean:.2f}  {best.status.name}")
    if not best.feasible:
        print(f"  Shortfall of {best.constraints['service'].violation * 100:.3f} percentage points")
    return best


if __name__ == "__main__":
    tune()
    tune(0.99)
    tune(1.01)  # Deliberately impossible, to exercise the fallback.
