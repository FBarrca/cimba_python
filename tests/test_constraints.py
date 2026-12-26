"""Constrained search, paired estimates and independent validation."""

import numpy as np
import pytest

import cimba as cb
from cimba.experiments import TrialsFailed
from cimba.optimize import DifferentialEvolution, OptimizationError, OptimizationStatus


class Level(cb.Model):
    level: cb.Param[float] = 0.0
    value: cb.Output[float]

    @cb.process
    def measure(self):
        self.value = self.level


def setup_study(bounds, *, maximize=False):
    model = Level()
    model.level = decision = cb.decision(0, 10, step=1)
    objective = lambda r: r[model].value
    constraints = {name: cb.Constraint(lambda r, f=f: f(r[model].value), **limits)
                   for name, (f, limits) in bounds.items()}
    study = cb.Optimization(model, constraints=constraints, replications=4,
                            **{'maximize' if maximize else 'minimize': objective})
    return study, decision


def identity(x):
    return x


@pytest.mark.parametrize('maximize, expected', [(True, 6), (False, 4)])
def test_search_shared_batches_and_bounds(maximize, expected, monkeypatch):
    study, d = setup_study({'range': (identity, dict(lower=3, upper=6)),
                            'double': (lambda x: 2*x, dict(lower=8))}, maximize=maximize)
    calls = []
    run = study.snapshot.run

    def track(design, seeds, **kwargs):
        calls.append(seeds.shape)
        return run(design, seeds, **kwargs)

    monkeypatch.setattr(study.snapshot, 'run', track)
    progress = []
    best = study.run(initial=[{d: x} for x in (0, 3, 4, 6, 9)], validation=8,
                     optimizer=DifferentialEvolution(popsize=5, maxiter=3),
                     progress=lambda p: progress.append(p.best))
    assert best.status is cb.OptimizationStatus.FEASIBLE and best.feasible
    assert best[d] == expected
    assert best.constraints['range'].estimate.mean == expected
    assert best.constraints['double'].estimate.n == 8
    assert best.finalists[0].feasible and best.finalists[0].values[d] == expected
    assert all(r.feasible for r in progress)
    assert best.history[0].constraints['double'].violation == 8
    assert calls[-2:] == [(5, 8), (1, 8)]
    assert sum(n for n, _ in calls[:-2]) == len({row.values[d] for row in best.history})
    assert study.evaluate([{d: 0}])[0].constraints['range'].violation == 3
    with pytest.raises(TypeError):
        best.constraints['range'] = None


def test_all_infeasible_generations_and_budget():
    study, d = setup_study({'minimum': (identity, dict(lower=12))})
    config = dict(initial=[{d: x} for x in (0, 2, 4, 8, 10)], validation=6,
                  optimizer=DifferentialEvolution(popsize=5, maxiter=3))
    limited = study.run(evaluations=5, **config)
    assert limited.meta.stop_reason == 'budget'
    assert len(limited.history) == 5
    best = study.run(**config)
    assert best.status is OptimizationStatus.NO_FEASIBLE_SOLUTION
    assert not best.feasible and best[d] == 10
    assert best.constraints['minimum'].violation == 2
    assert len(best.history) == 20
    assert best.meta.generations == 3


def test_constraint_mean_and_failure_policies():
    study, d = setup_study({'mean': (lambda x: x + [0, 2, 0, 2], dict(lower=1))})
    result, = study.evaluate([{d: 0}])
    assert result.feasible and result.constraints['mean'].estimate.mean == 1
    study, d = setup_study({'invalid': (lambda x: x + [0, np.nan, 0, 0], dict(upper=4))})
    result, = study.evaluate([{d: 1}], on_failure='ignore')
    assert result.estimate.n == result.constraints['invalid'].estimate.n == 3
    assert np.isnan(result.samples[1])
    with pytest.raises(TrialsFailed, match='invalid'):
        study.evaluate([{d: 1}], on_failure='raise')
    with pytest.raises(OptimizationError, match='invalid'):
        study.run(optimizer=DifferentialEvolution(popsize=5, maxiter=0))


def test_validation_failed():
    # A controlled change between the search, selection and estimation batches.
    shifts = iter([0, 0, 20])
    study, d = setup_study({'limit': (lambda x: x + next(shifts), dict(upper=12))})
    best = study.run(optimizer=DifferentialEvolution(popsize=5, maxiter=0), validation=6)
    assert best.status is OptimizationStatus.VALIDATION_FAILED
    assert not best.feasible and best.finalists[0].feasible
    assert best.constraints['limit'].violation == best[d] + 8


@pytest.mark.parametrize('limits', [{}, dict(lower=2, upper=1), dict(upper=np.inf)])
def test_bad_bounds(limits):
    with pytest.raises(ValueError):
        cb.Constraint(identity, **limits)


@pytest.mark.parametrize('measure', [lambda x: x > 2, lambda x: x.mean(), lambda x: x.mean(axis=1)])
def test_bad_measure(measure):
    study, d = setup_study({'limit': (measure, dict(upper=2))})
    with pytest.raises(OptimizationError, match='limit'):
        study.evaluate([{d: 2}])


def test_selection_rechecks_constraints_before_choosing():
    # More replications during selection change which levels qualify.
    study, d = setup_study({'limit': (lambda x: x - (x.shape[1] - 4), dict(lower=0))})
    best = study.run(initial=[{d: i} for i in range(5)], validation=6,
                     optimizer=DifferentialEvolution(popsize=5, maxiter=0))
    assert best[d] == 2 and best.feasible
    assert best.status is OptimizationStatus.FEASIBLE
    assert not best.finalists[0].feasible and not best.finalists[0].rejected
    assert best.finalists[2].constraints['limit'].estimate.mean == 0


def test_incomparable_violations_use_sum_then_objective():
    study, d = setup_study({'minimum': (identity, dict(lower=7)),
                            'maximum': (identity, dict(upper=4))})
    best = study.run(initial=[{d: i} for i in (0, 3, 5, 6, 9)], validation=6,
                     optimizer=DifferentialEvolution(popsize=5, maxiter=0))
    assert best[d] == 5
    assert [r.violation for r in best.constraints.values()] == [2, 1]
    assert best.status is OptimizationStatus.NO_FEASIBLE_SOLUTION
