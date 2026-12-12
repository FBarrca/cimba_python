"""Ad-hoc draws use the standalone native runtime."""

from numba import njit
import numpy as np

import cimba as cb
from cimba.random import compiled


class Routing(cb.Model):
    choice: cb.Output[float]

    @cb.process
    def run(self):
        self.choice = cb.random.uniform() + cb.random.normal()


def test_random_draws_are_seeded_and_worker_invariant():
    model = Routing()
    experiment = cb.Experiment(model, replications=6, seed=718)
    one = experiment.run(workers=1)[model].choice.values
    many = experiment.run(workers=3)[model].choice.values
    assert one.tolist() == many.tolist()
    assert len(set(one[0])) == 6


@njit
def public_draws():
    return (cb.random.uniform(max=3) + cb.random.normal(sigma=1.5)
            + cb.random.student_t(v=4.0, s=2.0) + cb.random.bernoulli(p=0.25)
            + cb.random.beta(2, 4, max=5) + cb.random.dice(max=5, min=2)
            + cb.random.pert_mod(1, 2, 3, lambda_=4.0)
            + cb.random.categorical((0.3, 0.4, 0.3)))


class Compare(cb.Model):
    public: cb.Param[bool] = True
    sample: cb.Output[float]

    @cb.process
    def run(self):
        if self.public:
            self.sample = public_draws()
        else:
            self.sample = (compiled.uniform(0.0, 3.0) + compiled.normal(0.0, 1.5)
                           + compiled.student_t(4.0, 0.0, 2.0) + compiled.bernoulli(0.25)
                           + compiled.beta(2.0, 4.0, 0.0, 5.0) + compiled.dice(2, 5)
                           + compiled.pert_mod(1.0, 2.0, 3.0, 4.0)
                           + compiled.categorical((0.3, 0.4, 0.3)))


def test_scalar_calls_preserve_defaults_keywords_and_argument_order_inside_njit():
    model = Compare()
    model.public = cb.sweep(True, False)
    result = cb.Experiment(model, replications=32, seed=19).run(workers=2, on_failure="raise")
    np.testing.assert_array_equal(result[model].sample.values[0], result[model].sample.values[1])
