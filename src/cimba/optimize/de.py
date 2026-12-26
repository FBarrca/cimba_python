"""Differential evolution: one vectorized SciPy evaluation per generation."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from math import ceil, isfinite
from numbers import Integral, Real
from typing import Any, cast

import numpy as np
from cimba.features import missing

try:
    from scipy.optimize import NonlinearConstraint, differential_evolution
    from scipy.stats import qmc
except ImportError as error:
    raise missing("optimize", error) from error


class SearchStopped(Exception):
    """Internal stop before the initial population's first generation."""


class _ConstrainedBatch:
    """SciPy asks for violations first, then energies of the feasible subset."""

    def __init__(self, evaluate, count, callback):
        self.evaluate = evaluate
        self.count = count
        self.callback = callback
        self.records = {}
        self.recheck = False

    def violations(self, vectors):
        if vectors.ndim == 1:
            # SciPy probes the output shape before evaluating the population,
            # then requests the current leader for progress and final reports.
            if not self.records:
                return np.zeros(self.count)
            return self.records[tuple(vectors)][1]

        keys = list(map(tuple, vectors.T))
        if self.recheck and all(key in self.records for key in keys):
            self.recheck = False
            return np.array([self.records[key][1] for key in keys]).T
        initial = not self.records
        energies, violations = self.evaluate(vectors.T)
        self.records.update(zip(keys, zip(energies, violations)))
        # With no feasible member SciPy rechecks the parent population
        # before proposing trials. This is not a new generation.
        self.recheck = initial and not np.any(np.all(violations == 0, axis=1))
        return violations.T

    def objective(self, vectors):
        return np.array([self.records[tuple(vector)][0] for vector in vectors.T])

    def progress(self, intermediate_result):
        self.recheck = not isfinite(intermediate_result.fun)
        return self.callback(intermediate_result) if self.callback else False


@dataclass(frozen=True, kw_only=True)
class DifferentialEvolution:
    popsize: int | str = 15
    mutation: float | tuple[float, float] = (0.5, 1.0)
    recombination: float = 0.7
    strategy: str = "best1bin"
    tol: float = 0.01
    atol: float = 0.0
    maxiter: int = 1000
    init: str = "latinhypercube"

    def __post_init__(self):
        if self.popsize != "fill" and (not isinstance(self.popsize, Integral) or isinstance(self.popsize, bool) or float(self.popsize) < 1):
            raise ValueError("popsize must be a positive integer or 'fill'")
        mutation = (self.mutation,) if isinstance(self.mutation, Real) else self.mutation
        if (not isinstance(mutation, (tuple, list)) or len(mutation) not in (1, 2) or
                any(not isinstance(x, Real) or not isfinite(x) or not 0 <= float(x) < 2 for x in mutation)):
            raise ValueError("mutation must be in [0, 2), or a pair in that range")
        if len(mutation) == 2:
            if mutation[0] >= mutation[1]:
                raise ValueError("mutation pair must be increasing")
            object.__setattr__(self, "mutation", tuple(mutation))
        elif not isinstance(self.mutation, Real):
            raise ValueError("mutation must be a scalar or a pair")
        if not isinstance(self.recombination, Real) or not isfinite(self.recombination) or not 0 <= self.recombination <= 1:
            raise ValueError("recombination must be in [0, 1]")
        strategies = {name + crossover for name in ('best1', 'best2', 'rand1', 'rand2', 'randtobest1', 'currenttobest1')
                      for crossover in ('bin', 'exp')}
        if self.strategy not in strategies:
            raise ValueError(f"unknown DE strategy: {self.strategy}")
        for name in ('tol', 'atol'):
            value = getattr(self, name)
            if not isinstance(value, Real) or not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not isinstance(self.maxiter, Integral) or isinstance(self.maxiter, bool) or self.maxiter < 0:
            raise ValueError("maxiter must be a nonnegative integer")
        if self.init not in {'latinhypercube', 'random', 'sobol', 'halton'}:
            raise ValueError("init must be latinhypercube, random, sobol or halton")

    def resolved(self, dimensions, replications, workers):
        settings = asdict(self)
        if self.popsize == "fill":
            settings['popsize'] = max(15, ceil(256 * workers / (dimensions * replications)))
        return settings

    def population_size(self, dimensions, popsize):
        # rand2 needs five distinct donors in addition to the target member.
        minimum = 6 if self.strategy.startswith('rand2') else 5
        size = max(minimum, dimensions * popsize)
        return 1 << (size - 1).bit_length() if self.init == 'sobol' else size

    def population(self, space, rng, settings, initial):
        size = self.population_size(len(space.dimensions), settings['popsize'])
        if self.init == 'random':
            unit = rng.uniform(size=(size, len(space.dimensions)))
        elif self.init == 'latinhypercube':
            # SciPy's stratified initialization, using only the supplied RNG.
            samples = (rng.uniform(size=(size, len(space.dimensions))) + np.arange(size)[:, None]) / size
            unit = np.column_stack([samples[rng.permutation(size), i] for i in range(len(space.dimensions))])
        else:
            sampler = qmc.Sobol if self.init == 'sobol' else qmc.Halton
            unit = sampler(len(space.dimensions), rng=rng).random(size)
        bounds = np.asarray(space.bounds)
        population = bounds[:, 0] + unit * (bounds[:, 1] - bounds[:, 0])
        if initial is not None:
            initial = tuple(initial)
            if len(initial) > size:
                raise ValueError("initial has more points than the DE population")
            for i, values in enumerate(initial):
                population[i] = space.encode(values)
        return population

    def search(self, space, evaluate, rng, *, settings, initial=None, callback=None, constraint_count=0):
        population = self.population(space, rng, settings, initial)
        options = {key: value for key, value in settings.items() if key != 'init'}

        def objective(vectors):
            return evaluate(vectors.T)

        if constraint_count:
            batch = _ConstrainedBatch(evaluate, constraint_count, callback)
            options['constraints'] = (NonlinearConstraint(batch.violations, 0, 0),)
            objective = batch.objective
            callback = batch.progress
        try:
            result = differential_evolution(
                objective, space.bounds,
                integrality=space.integrality, vectorized=True, updating='deferred',
                workers=1, polish=False, rng=rng, callback=callback, disp=False,
                init=cast(Any, population), **options)
        except SearchStopped:
            return 'budget'
        return 'converged' if result.success else 'maxiter'
