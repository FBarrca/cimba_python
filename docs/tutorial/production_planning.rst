.. _tut_15:

15. Planning production with an optimization problem
====================================================

A factory makes six products on shared machines. Each morning it plans the
next five days from a demand forecast. Making too little leaves orders late.
Making too much fills the warehouse. On Fridays demand is above capacity, so
some of Friday's orders have to be made earlier in the week.

That is too many connected choices for a simple rule, but it is a small
optimization problem. In this chapter the simulated factory solves it every
morning. The problem believes the forecast, and the forecast is often wrong.
We'll use the simulation to find out how much extra to plan for.

Install ``pycimba[highs,optimize]`` to run the script, or run it from the
repository:

.. code-block:: console

   $ uv run --extra highs python -m tutorial.production_planning

.. contents:: In this chapter
   :local:
   :depth: 1

Step 1: write the problem
-------------------------

The problem is an ordinary Pyomo model:

.. literalinclude:: ../../tutorial/production_planning.py
   :pyobject: planning_problem

It chooses how much of each product to ``make`` on each day. ``balance``
carries stock and late orders from one day to the next, and ``capacity``
limits the total for a day. The objective charges 1 for each unit in stock
overnight and 9 for each late unit.

``need`` is the demand to plan for. ``mutable=True`` marks it as a number that
changes, so the simulation can set it. It has no value yet.

Step 2: solve it in the simulation
----------------------------------

.. literalinclude:: ../../tutorial/production_planning.py
   :pyobject: Factory

``cb.solvers.highs`` converts the problem, and the ``plan`` field makes it
part of the factory. Each morning the process

1. fills in ``self.plan.need`` with the forecast for the next five days, minus
   what is already in stock (or plus what is late),
2. calls ``self.plan.solve()``,
3. makes today's part of the plan, ``self.plan.make[p, 0]``, and throws the
   rest away. Tomorrow it will plan again with what it knows then.

``solve()`` runs in native code. Pyomo isn't involved once the simulation has
started, so planning 30 days takes a few milliseconds.

This problem always has a solution, because orders can be late. If yours can
be infeasible, check the status that ``solve()`` returns, as described in
:doc:`../concepts/solvers`.

Step 3: don't trust the forecast
--------------------------------

``theta`` multiplies the forecast. With 1.0 the plan makes just enough if
the forecast is exact. A larger value adds a margin. Let's compare a few, each
on the same 200 months of demand:

.. literalinclude:: ../../tutorial/production_planning.py
   :pyobject: compare

.. code-block:: text

   theta   cost per day
    1.00          136.8
    1.10          107.1
    1.20           89.9
    1.30           89.6
    1.40           94.6
    1.50          108.3

Trusting the forecast is expensive. A late unit costs nine times as much as a
unit in stock, but the problem can't see any risk of being late, so it never
builds a margin.

Step 4: let a search find the margin
------------------------------------

Chapter 7 introduced ``cb.Optimization``. Nothing about it changes when the
model contains a solver:

.. literalinclude:: ../../tutorial/production_planning.py
   :pyobject: tune

.. code-block:: text

   Best theta: 1.24, cost 88.9 (95% CI 87.6 to 90.1)
   Change from trusting the forecast: -49.2 (95% CI -52.1 to -46.4)

Planning for 24% more than the forecast lowers the daily cost by about a
third.

Two kinds of optimization worked together here. ``cb.Solver`` decides what to
make each morning, inside the simulation. ``cb.Optimization`` runs the
simulation many times to choose ``theta``. A planning problem with parameters
tuned by simulation is known as a **cost function approximation** (CFA) in
Sequential Decision Analytics.

What you learned
----------------

* Write a problem in Pyomo, with ``mutable=True`` for numbers that change.
* Give a model a ``cb.Solver`` field, set the parameters, call ``solve()`` and
  read the variables.
* Add a parameter that corrects for what the problem ignores, and tune it with
  ``cb.Optimization``.

Things to try: give each product its own ``theta``, lower the capacity, or add
a binary variable to charge for setting up a machine. An integer problem takes
longer to solve, so start with few replications.
