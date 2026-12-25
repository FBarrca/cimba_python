"""Chapter 10: customers who need a repair in three hours go elsewhere if refused.

uv run --extra sklearn python -m tutorial.rush_orders
"""

import numpy as np

import cimba as cb
from cimba import inputs


OPEN = 480          # The shop takes jobs for eight hours, in minutes.
PROMISE = 180       # A rush job is due back within three hours.
FEE = 30.0          # Euros earned for each rush job accepted.
PENALTY = 100.0     # Euros refunded and paid for each late rush job.
MAX_JOBS = 32       # Room for one day's jobs. About 11 arrive on average.

GAP_MEAN = 45.0                     # Minutes between arrivals
QUOTE_SHAPE, QUOTE_SCALE = 4, 9.0   # Quoted work, 36 minutes on average
SLIP_SIGMA = 0.4                    # Actual work is the quote times a lognormal
SLIP_MEAN = -SLIP_SIGMA**2 / 2      # factor with mean 1.

FEATURES = ("jobs", "backlog", "quote")


def job_log(days=150, seed=1):
    """Past jobs from the shop's system: features at arrival, and whether
    the job came back within PROMISE minutes. Each day starts empty."""
    rng = np.random.default_rng(seed)
    rows, late = [], []
    for _ in range(days):
        now, free_at, open_jobs = 0.0, 0.0, []  # (finish time, quote)
        while (now := now + rng.exponential(GAP_MEAN)) <= OPEN:
            open_jobs = [job for job in open_jobs if job[0] > now]
            quote = rng.gamma(QUOTE_SHAPE, QUOTE_SCALE)
            rows.append((len(open_jobs), sum(q for _, q in open_jobs), quote))
            free_at = max(now, free_at) + quote * rng.lognormal(SLIP_MEAN, SLIP_SIGMA)
            open_jobs.append((free_at, quote))
            late.append(free_at - now > PROMISE)
    return np.array(rows), np.array(late)


def fit(x, late):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LogisticRegression()).fit(x, late)


def risk_input(classifier, *, record=False):
    return inputs.sklearn(classifier, record=record,
                          metadata={"features": FEATURES, "classes": ("on time", "late")})


def check(risk, classifier, x):
    """Compare the simulation worker with scikit-learn on held-out jobs."""
    class Job(cb.Model):
        risk: cb.Input[float]
        features: cb.Array[float]
        probabilities: cb.Array[float] = cb.Array(2)
        on_time: cb.Output[float]
        late: cb.Output[float]

        @cb.on_start
        def score(self):
            self.risk.predict_proba(self.probabilities, self.features)
            self.on_time = self.probabilities[0]
            self.late = self.probabilities[1]

    job = Job()
    job.risk = risk
    job.features = cb.sweep([cb.Array(row) for row in x.tolist()])
    out = cb.Experiment(job).run(on_failure="raise")[job]
    probabilities = np.column_stack((out.on_time[:, 0], out.late[:, 0]))
    return float(np.abs(probabilities - classifier.predict_proba(x)).max())


def calibration(classifier, days=5000):
    """Group new jobs by predicted risk. Return the mean risk and the share that was late."""
    x, late = job_log(days, seed=2)
    risk = classifier.predict_proba(x)[:, 1]
    group = np.digitize(risk, (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9))
    return tuple(np.array([values[group == g].mean() for g in range(10)]) for values in (risk, late))


class RepairShop(cb.Model):
    gap: cb.Input[float] = inputs.dist.exponential(mean=GAP_MEAN, tag="gap")
    quote: cb.Input[float] = inputs.dist.gamma(shape=QUOTE_SHAPE, scale=QUOTE_SCALE, tag="quote")
    slip: cb.IndexedInput[float] = cb.IndexedInput(size=MAX_JOBS)
    risk: cb.Input[float]
    threshold: cb.Param[float] = 0.3

    queue: cb.Store[int]
    probabilities: cb.Array[float] = cb.Array(2)
    arrived: cb.Array[float] = cb.Array(MAX_JOBS)
    quoted: cb.Array[float] = cb.Array(MAX_JOBS)
    jobs: cb.Output[int] = 0          # In the shop, including the one in repair
    backlog: cb.Output[float] = 0.0   # Quoted minutes of those jobs
    accepted: cb.Output[int] = 0
    predicted_late: cb.Output[float] = 0.0
    late: cb.Output[int] = 0
    profit: cb.Output[float] = 0.0

    @cb.process
    def arrive(self):
        for job in range(MAX_JOBS):
            cb.hold(self.gap.next())
            if cb.now() > OPEN:
                break
            quote = self.quote.next()
            # Columns 0 and 1 hold the probabilities of on time and late.
            self.risk.predict_proba(self.probabilities, self.jobs, self.backlog, quote)
            risk = self.probabilities[1]
            if self.threshold < 1.0 and risk >= self.threshold:
                continue  # This customer goes elsewhere.

            self.accepted += 1
            self.predicted_late += risk
            self.profit += FEE
            self.arrived[job] = cb.now()
            self.quoted[job] = quote
            self.jobs += 1
            self.backlog += quote
            self.queue.put(job)

    @cb.process
    def repair(self):
        while True:
            job = self.queue.get()
            cb.hold(self.quoted[job] * self.slip[job])
            self.jobs -= 1
            # Reset when the shop empties so rounding errors don't accumulate.
            self.backlog = self.backlog - self.quoted[job] if self.jobs else 0.0
            if cb.now() - self.arrived[job] > PROMISE:
                self.late += 1
                self.profit -= PENALTY


THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5, 1.0)


def simulate(risk, *, thresholds=THRESHOLDS, replications=10_000):
    shop = RepairShop()
    shop.slip = inputs.dist.lognormal(mean=SLIP_MEAN, sigma=SLIP_SIGMA, tag="slip")
    shop.risk = risk
    shop.threshold = cb.sweep(*thresholds)  # pyright: ignore[reportAttributeAccessIssue]
    study = cb.Experiment(shop, replications=replications, seed=12)
    return study.run(on_failure="raise")[shop]


def main():
    x, late = job_log()
    classifier = fit(x[:1000], late[:1000])
    risk = risk_input(classifier)
    print(f"{len(x)} past jobs, {late.mean():.0%} late. "
          f"Largest probability difference on held-out jobs: {check(risk, classifier, x[1000:]):.1e}")
    days = simulate(risk)
    lower, upper = days.profit.summary().confidence_interval()
    print("Accept if risk <   Jobs/day   Predicted late   Late/day   Profit/day      95% CI")
    for i, threshold in enumerate(THRESHOLDS):
        label = "Accept all" if threshold == 1.0 else f"{threshold:.1f}"
        print(f"{label:>16} {days.accepted.mean()[i]:10.2f}"
              f" {days.predicted_late.mean()[i]:16.2f} {days.late.mean()[i]:10.2f}"
              f" {days.profit.mean()[i]:12.2f}    [{lower[i]:.2f}, {upper[i]:.2f}]")
    change = days.profit.compare(a=THRESHOLDS.index(0.3), b=THRESHOLDS.index(0.2))
    lo, hi = change.confidence_interval()
    print(f"Risk below 0.2 minus below 0.3  {change.difference:+.2f} euros "
          f"(95% CI [{lo:+.2f}, {hi:+.2f}])")


if __name__ == "__main__":
    main()
