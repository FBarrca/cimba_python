Solving problems during a trial
===============================

Some decisions are too large for a rule. How much of each product should a
factory make this week, with limited capacity? Which driver should take which
job? You can describe such a decision as an **optimization problem** and
let the simulated system solve it every time it has to decide.

A ``cb.Solver`` field holds a problem written with Pyomo_, an open-source
modeling library. PyCimba converts the problem once. During the simulation the
HiGHS_ solver runs in native code inside each trial, without calling Pyomo or
Python.

.. _Pyomo: https://www.pyomo.org
.. _HiGHS: https://highs.dev

Install both with ``pip install "pycimba[highs]"``.

.. contents:: On this page
   :local:
   :depth: 1

A first problem
---------------

A shop splits its hours between two products. The hours available and the
prices change from day to day, so they are ``Param`` components with
``mutable=True``:

.. code-block:: python

   import pyomo.environ as pyo
   import cimba as cb

   m = pyo.ConcreteModel("shop")
   m.K = pyo.RangeSet(0, 1)
   m.price = pyo.Param(m.K, mutable=True)
   m.hours = pyo.Param(mutable=True)
   m.make = pyo.Var(m.K, domain=pyo.NonNegativeReals, bounds=(0, 6))
   m.limit = pyo.Constraint(expr=m.make[0] + 2 * m.make[1] <= m.hours)
   m.income = pyo.Objective(expr=sum(m.price[k] * m.make[k] for k in m.K),
                            sense=pyo.maximize)

   class Shop(cb.Model):
       plan: cb.Solver = cb.solvers.highs(m)
       price: cb.Input[float] = cb.inputs.dist.uniform(low=1.0, high=3.0)
       income: cb.Output[float] = 0.0

       @cb.process
       def run(self):
           for day in range(20):
               self.plan.hours = 10.0
               for k in range(2):
                   self.plan.price[k] = self.price.next()
               if self.plan.solve() == cb.SolveStatus.OPTIMAL:
                   self.income += self.plan.objective
               cb.hold(1.0)

   shop = Shop()
   results = cb.Experiment(shop, replications=1000, seed=1).run()
   results[shop].income.mean()

Each solve has three steps:

1. **Set the parameters** that changed. The others keep their value.
2. **Call** ``solve()``. It takes no simulated time and returns a status.
3. **Read** the variables, here ``self.plan.make[k]``, or
   ``self.plan.objective``.

Names and indices are those of the Pyomo model. If ``m.T`` is
``pyo.RangeSet(6)``, which starts at 1, the indices in model code start at 1
too. A misspelled name is a compile error. An index outside the Pyomo set
fails the trial and names the field.

Every trial has its own parameters and results. A parameter starts each trial
at its Pyomo value, or without one if you didn't give it any. ``solve()``
fails the trial if a parameter that the problem uses still has no value.

A solver works in any model, not only in one that represents a policy, and
in processes, hooks and ``@cb.function`` methods.

Solver or Optimization?
-----------------------

PyCimba has two tools with similar names. They answer different questions and
work well together.

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * -
     - ``cb.Solver``
     - ``cb.Optimization``
   * - Runs
     - inside a trial, whenever the model calls it
     - around the experiment, running many trials
   * - Decides
     - what to do now, given today's state
     - which parameter values work best on average
   * - Needs
     - a linear problem written in Pyomo
     - a cost computed from simulation results

An optimization problem usually ignores uncertainty: it plans as if the
forecast were exact. You can correct for that with a parameter, such as a
factor that inflates the forecast, and let ``cb.Optimization`` find its best
value by simulation. In Sequential Decision Analytics this is called a *cost
function approximation* (CFA). :doc:`../tutorial/production_planning` builds
one.

What the solver found
---------------------

``solve()`` returns a ``cb.SolveStatus``:

.. list-table::
   :header-rows: 1
   :widths: 25 50 25

   * - Status
     - Meaning
     - Variables
   * - ``OPTIMAL``
     - The best solution, within ``mip_gap`` for integer problems.
     - set
   * - ``FEASIBLE``
     - Stopped at ``node_limit`` with a solution.
     - set
   * - ``INFEASIBLE``
     - No solution satisfies every constraint.
     - ``nan``
   * - ``UNBOUNDED``
     - The objective can improve forever.
     - ``nan``
   * - ``NO_SOLUTION``
     - Stopped at ``node_limit`` before finding a solution.
     - ``nan``

Variables become ``nan`` when there is no solution, so an old plan can't be
mistaken for a new one. Check the status whenever the problem could be
infeasible. Integer variables hold exact whole numbers.

What can be converted
---------------------

* **Linear and mixed-integer problems.** A constraint or objective that isn't
  linear in the variables is an error, raised by ``cb.solvers.highs``.
* **Parameters may appear anywhere a number can**: in costs, in either side of
  a constraint, in bounds, and multiplied by a variable. They must also enter
  linearly. If you need a product such as ``theta * forecast``, compute it in
  the simulation model and store the result in one parameter.
* **The size is fixed.** Create the variables and constraints for the largest
  case, and use parameters to switch parts off, for example with an upper
  bound of zero.
* **Integer indices.** A component indexed by names, such as ``"north"``, can
  be part of the problem but model code can't use it. Number the set instead.
  Indices may have gaps and up to eight dimensions.
* **Your own names.** ``solve`` and ``objective`` belong to the solver.

The conversion is a snapshot. Changing the Pyomo model afterwards has no
effect on the solver.

Using another problem
---------------------

Compiled code is checked against the names in the class default. An instance
can use a different problem if the parameters and variables have the same
names and numbers of dimensions. The data and the sizes may differ:

.. code-block:: python

   large = Shop()
   large.plan = cb.solvers.highs(other_problem)

A solver can't be swept directly. To compare two problems, sweep the models
that hold them. A model created with ``cb.spawn`` can't hold a solver, but it
can use one through a ``cb.Ref`` to its owner.

Speed and reproducibility
-------------------------

A small linear problem takes around 0.1 ms, so thousands of trials with
daily planning are practical. Integer problems vary much more, from under a
millisecond to seconds. Solve one a few times before you start a large
experiment. For many simulations a 1% gap is enough:
``cb.solvers.highs(m, mip_gap=0.01)``.

Each solve after the first in a trial starts from the previous solution. When
several solutions are equally good, the one you get can depend on the earlier
solves of that trial. It never depends on the number of workers or on other
trials. With ``warm_start=False`` it depends only on the parameters.

There is no time limit, because results would then depend on how busy the
computer is. Use ``node_limit`` to bound the work instead. Another version of
HiGHS, or another platform, may choose a different solution among equally good
ones.
