"""Retune inventory policies as the cost of a lost sale changes.

Run with uv run --extra highs python -m tutorial.inventory_frontier.
Add --extra plot before python and --plot frontier.svg at the end for a chart.
"""

import argparse
from dataclasses import dataclass

import numpy as np

from tutorial import inventory_benchmark as inv


PRICES = (3, 6, 9, 18, 36)
TARGET = 0.98


@dataclass
class Result:
    price: int
    target: float
    settings: list[inv.Policy]
    constrained: dict[int, int | None]
    trials: object


def at_price(price, target=TARGET, training=12, testing=64, workers=None):
    """Pick settings on seed 11, then measure every choice on the same fresh years."""
    if not 0 <= target <= 1:
        raise ValueError("the fill target must be between zero and one")
    if price < 0:
        raise ValueError("the lost-sale price must be nonnegative")
    grid = inv.training_grid(training, workers, price)
    rule, plan = inv.winners(*grid)
    settings = list(inv.policies(rule, plan))
    limited_rule, limited_plan = inv.winners(*grid, target=target)
    # Map each tuned row to its alternative under the service requirement.
    # If the same setting wins twice, reuse its test results.
    constrained = {}
    for row, alternative in ((0, limited_rule), (2, limited_plan)):
        if alternative is None:
            constrained[row] = None
        elif alternative is settings[row]:
            constrained[row] = row
        else:
            constrained[row] = len(settings)
            settings.append(alternative)

    trials = inv.compare(*settings, replications=testing, seed=1001, workers=workers,
                         price=price)
    return Result(price, target, settings, constrained, trials)


def setting(policy):
    if isinstance(policy, inv.Rolling):
        return f"{policy.buffer} units"
    return f"{policy.minimum:g}/{policy.maximum:g} wk"


def report(results):
    print("Costs in euros, stock in units, fill measured by year")
    print("Lost unit  Policy          Setting       Stock     Fill   Cost/year")
    for r in results:
        t = r.trials
        stock, fill, cost = t.mean_stock.mean(), t.fill.mean(), t.cost.mean()
        for i, name in enumerate(inv.NAMES):
            print(f"{r.price:9}  {name:15} {setting(r.settings[i]):12}"
                  f" {stock[i]:6.1f} {fill[i]:8.2%} {cost[i]:10.1f}")

    print(f"\nMinimum mean fill of {results[0].target:.0%} in training, "
          "with outcomes on the test years")
    print("Lost unit  Policy          Setting       Stock     Fill   At target   "
          "Extra cost/year (95% CI)")
    for r in results:
        t = r.trials
        for i, j in r.constrained.items():
            label = f"{r.price:9}  {inv.NAMES[i]:15}"
            if j is None:
                print(f"{label} No setting reached {r.target:.1%} in training")
                continue
            delta = t.cost.compare(a=i, b=j)
            low, high = delta.confidence_interval()
            years = t.fill.values[j]
            hits = f"{sum(years >= r.target)}/{len(years)}"
            print(f"{label} {setting(r.settings[j]):12} {t.mean_stock.mean()[j]:6.1f}"
                  f" {years.mean():8.2%} {hits:>10}   {delta.difference:+7.1f}"
                  f" ({low:+.1f} to {high:+.1f})")


def plot(results, path):
    """Stock and fill for the cost winners, with pointwise 95% intervals."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, ax = plt.subplots(figsize=(9, 5.6), layout="constrained")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, colors="#435669")
    ax.set_axisbelow(True)
    ax.grid(color="#e0e7eb")
    ax.set_xlabel("Mean units left at the end of the week", labelpad=10)
    ax.set_ylabel("Mean annual fill rate", labelpad=10)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    target = results[0].target
    ax.axhline(target, color="#67788a", linestyle="--", linewidth=1.2)
    ax.text(.015, target, f"{target:.0%} target", transform=ax.get_yaxis_transform(),
            va="bottom", color="#435669")

    def estimates(field):
        means, errors = [], []
        count = len(inv.NAMES)    # omit any extra rows selected for the target
        for r in results:
            summary = getattr(r.trials, field).summary()
            low, high = summary.confidence_interval()
            means.append(summary.mean[:count])
            errors.append((high[:count] - low[:count]) / 2)
        return np.array(means).T, np.array(errors).T

    stock, dx = estimates("mean_stock")
    fill, dy = estimates("fill")
    colors = ("#006c62", "#9d4c12", "#325da8", "#813c79")
    for i, name in enumerate(inv.NAMES):
        ax.errorbar(stock[i], fill[i], xerr=dx[i], yerr=dy[i], capsize=3,
                    color=colors[i], marker="osD^"[i], markersize=5,
                    linewidth=1.6, elinewidth=1.1, label=name)
        for j, r in enumerate(results):
            if r.price == inv.LOST:
                ax.scatter(stock[i, j], fill[i, j], facecolors="none",
                           edgecolors=colors[i], s=200, linewidth=1.4, zorder=4)
    ax.margins(x=.08, y=.1)
    ax.legend(loc="lower right", frameon=False, labelspacing=.9)
    prices = ", ".join(f"€{r.price}" for r in results)
    ax.set_title(f"Cost per lost unit    {prices}",
                 loc="left", pad=12, color="#18283d", weight="bold")
    note = "95% intervals"
    if any(r.price == inv.LOST for r in results):
        note += f"   ·   Rings mark €{inv.LOST}"
    ax.set_title(note, loc="right", pad=12, color="#435669", fontsize=10)
    with plt.rc_context({"svg.fonttype": "none", "svg.hashsalt": "inventory"}):
        fig.savefig(path, metadata={"Date": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", metavar="FILE", help="save the stock and fill chart")
    args = parser.parse_args()
    results = [at_price(price) for price in PRICES]
    report(results)
    if args.plot:
        plot(results, args.plot)


if __name__ == "__main__":
    main()
