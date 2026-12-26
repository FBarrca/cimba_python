Solving problems during a trial
===============================

Some decisions are too large for a rule. How much of each product should a
factory make this week, with limited capacity? Which driver should take which
job? You can describe such a decision as an **optimization problem** and
let the simulated system solve it every time it has to decide.

You write the problem with Pyomo_, an open-source modeling library, and put
``@cb.solvers.highs`` on the method that fills in its numbers. Calling that
method returns the best plan. The HiGHS_ solver runs in native code inside each
trial, without calling Pyomo or Python.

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
       price: cb.Input[float] = cb.inputs.dist.uniform(low=1.0, high=3.0)
       income: cb.Output[float] = 0.0

       @cb.solvers.highs(m)
       def plan(self, m, hours: float):
           m.hours = hours
           for k in range(2):
               m.price[k] = self.price.next()

       @cb.process
       def run(self):
           for day in range(20):
               self.income += self.plan(10.0).objective
               cb.hold(1.0)

   shop = Shop()
   results = cb.Experiment(shop, replications=1000, seed=1).run()
   results[shop].income.mean()

The method describes today's problem. ``m`` is supplied by PyCimba, like
``self``. Any other parameters are yours, annotated as in a ``@cb.function``.
The method returns nothing itself: when it ends, the problem is solved and the
caller gets the plan.

In the method you can set the parameters. In the plan you can read:

* each variable, such as ``plan.make[k]``,
* ``plan.objective`` and ``plan.status``,
* the parameters that were used, such as ``plan.price[k]``.

Names and indices are those of the Pyomo model. If ``m.T`` is
``pyo.RangeSet(6)``, which starts at 1, the indices in model code start at 1
too. A misspelled name is a compile error. An index outside the Pyomo set
fails the trial and names the method.

**Every call starts afresh.** Parameters go back to their Pyomo values, so
nothing is left over from yesterday. If a parameter that the problem uses has no
value, the trial fails and names it.

**A plan lasts until the next call** of that method on the same model. Reading
an older plan fails the trial, so copy what you want to keep. The method can't
wait, for example with ``cb.hold``, while another process calls it.

Planning takes no simulated time. You can use a solver method in any model and
call it from processes, hooks and ``@cb.function`` methods, also through a
``cb.Ref``.

Solver or Optimization?
-----------------------

PyCimba has two tools that optimize. They answer different questions and work
well together.

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * -
     - ``@cb.solvers.highs``
     - ``cb.Optimization``
   * - Runs
     - inside a trial, whenever the model calls the method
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
function approximation* (CFA). :doc:`../tutorial/wind_battery` builds
one.

What the solver found
---------------------

``plan.status`` is a ``cb.SolveStatus``:

.. list-table::
   :header-rows: 1
   :widths: 25 50 25

   * - Status
     - Meaning
     - Variables
   * - ``OPTIMAL``
     - The best solution, within ``mip_gap`` for integer problems.
     - can be read
   * - ``FEASIBLE``
     - Stopped at ``node_limit`` with a solution.
     - can be read
   * - ``INFEASIBLE``
     - No solution satisfies every constraint.
     - reading one fails the trial
   * - ``UNBOUNDED``
     - The objective can improve forever.
     - reading one fails the trial
   * - ``NO_SOLUTION``
     - Stopped at ``node_limit`` before finding a solution.
     - reading one fails the trial

Without a solution, reading a variable or ``plan.objective`` fails the trial and
gives the reason. If your problem can be infeasible and the model knows what to
do then, check the status first:

.. code-block:: python

   plan = self.plan(10.0)
   if plan.status == cb.SolveStatus.INFEASIBLE:
       ...                          # what the shop does without a plan
   else:
       made = plan.make[0]

If it should never be infeasible, you don't need to check. The failed trials
appear in ``results.failures()``. Integer variables hold exact whole numbers.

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
* **Your own names.** ``status``, ``objective`` and ``solve`` can't name a
  component that model code uses.

The conversion is a snapshot. Changing the Pyomo model afterwards has no
effect on the simulation.

Using another problem
---------------------

Override the method in a subclass. The new problem must have the same parameter
and variable names, with the same numbers of dimensions. Its data and sizes may
differ:

.. code-block:: python

   class LargeShop(Shop):
       plan = cb.solvers.highs(other_problem)(Shop.plan)   # the same method body

Write the method again if it has to fill in the problem in another way. To
compare the two, sweep the models, as in :doc:`../guides/policies`. A model
created with ``cb.spawn`` can't have a solver method, but it can call one
through a ``cb.Ref``.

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
trials. Equally good plans can still lead to different simulation results, so
avoid them when you compare policies. The :doc:`tutorial
<../tutorial/wind_battery>` shows how. With ``warm_start=False`` it depends only on the parameters.

There is no time limit, because results would then depend on how busy the
computer is. Use ``node_limit`` to bound the work instead. Another version of
HiGHS, or another platform, may choose a different solution among equally good
ones.
