.. _tut_15:

20. Use an optimizer inside a policy (CFA)
==========================================

.. admonition:: In this chapter
   :class: chapter-goals

   **The question.** Can an optimizer make each decision, even if it ignores the uncertainty?

   **You will learn to**

   * solve an optimization problem in every simulated hour
   * correct what the problem ignores with one tuned number

   **Builds on** :doc:`tuning`. A little Pyomo helps.

   **Try it.** :download:`battery.ipynb <../../tutorial/battery.ipynb>` · :doc:`Setup <notebooks>`

The rule for the bottling plant is one sentence long. Sometimes one sentence isn't enough,
because many quantities have to fit together. Then an optimizer can work out the decision. We
leave the plant for one chapter and visit a problem where that is natural.

A wind farm and a battery serve a town. In the evening the town needs more
power than the grid can deliver, so the rest has to come from the wind or from
the battery. Every hour the operator decides how much power to buy and how
much to store.

This is a **sequential decision problem**: decide, see what happens, decide
again. We'll solve it with a **cost function approximation** (CFA). Each
decision comes from a small optimization problem, and that problem contains a
parameter that we tune by simulation.

Install ``pycimba[highs,optimize]`` to run the script, or run it from the
repository:

.. code-block:: console

   $ uv run --extra highs python -m tutorial.wind_battery

The problem in five parts
-------------------------

We describe it with the five parts of :doc:`framing`:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Part
     - Here
   * - State: what we know now
     - the hour, the energy in the battery and the current wind
   * - Decision
     - buy, charge and discharge
   * - New information
     - how the wind changes in the next hour
   * - Transition
     - the new battery level
   * - Objective
     - a low average cost per day

A **policy** turns the state into a decision. Ours plans the next 12 hours,
carries out the first hour and then plans again.

Step 1: write the planning problem
----------------------------------

The problem is an ordinary Pyomo model:

.. literalinclude:: ../../tutorial/wind_battery.py
   :pyobject: planning_problem

``mutable=True`` marks the numbers that change every hour: the wind, demand
and price ahead, and what is in the battery now. They have no values yet.

Charging costs money, because it wears out the battery and loses 10% of the
energy. Demand that isn't met costs far more.

Step 2: put it in the simulation
--------------------------------

.. literalinclude:: ../../tutorial/wind_battery.py
   :pyobject: WindBattery

``@cb.solvers.highs(...)`` turns ``policy`` into a method that plans. You only
write how to fill in the problem. ``m`` is that problem, with the names from
the Pyomo model, and PyCimba supplies it just like ``self``.

``plan = self.policy()`` then does three things:

1. It runs your code, which fills in ``m``.
2. It solves the problem with HiGHS.
3. It returns the plan. ``plan.buy[0]`` is the power to buy this hour.

All of this runs in native code. Pyomo was only used to describe the problem.

The process reads like the table above: new information, decision, cost and
transition. The solver never sees the future wind. It gets the wind for this
hour and a forecast for the rest.

Two weeks can have the same total shortage and different hours with an
empty battery. The process records the charge left after each decision in
``reserve``. Call ``system.reserve.capture()`` before the experiment to keep
all 168 readings for each week. The notebook uses them to compare two
plans hour by hour.

Step 3: don't trust the forecast
--------------------------------

The problem treats the forecast as certain. With average wind the grid can
just cover the evening, so the plan sees no reason to pay for a full battery.
On a calm evening the town is then short of power.

``theta`` corrects for this. The policy plans with ``theta`` times the
forecast, so a lower value prepares for less wind.

The numbers show why this works. In each of the five evening hours the town needs 70
MWh, and the grid can deliver at most 45. On average the wind brings 30.

* **With theta = 1** the plan counts on 45 + 30 = 75 MWh. That is enough, so it
  sees no need for the battery.
* **With theta = 0.5** it counts on 45 + 15 = 60 MWh. It is 10 short every hour, so it
  makes sure that the battery holds 50 MWh before the evening.

.. figure:: ../static/battery_evening.svg
   :alt: Four stacked bars for one evening hour. With theta 1 the plan counts on grid
         and wind only, and is 10 MWh short on a calm evening. With theta 0.5 the plan
         counts on less wind and has the battery ready.
   :width: 100%
   :figclass: forecast-plot

   One evening hour that needs 70 MWh. On a calm evening the wind brings 15 instead of
   30. The plan with theta = 1 is caught out, and the careful plan has its battery
   ready.

The forecast itself isn't wrong. We only plan more carefully than it suggests,
because too little power costs far more than a full battery. Here is what each value
costs:

.. code-block:: text

   theta   cost per day   not delivered (MWh per day)
     0.0         25,740       0.00
     0.2         25,991       0.00
     0.4         25,436       0.07
     0.5         25,301       0.23
     0.6         25,390       0.59
     0.8         27,611       3.33
     1.0         28,551       4.36

Trusting the forecast costs the most. Ignoring the wind altogether is safe,
but it pays for storage that is rarely needed.

Step 4: tune the policy
-----------------------

:doc:`tuning` introduced ``cb.Optimization``. It works the
same way here:

.. literalinclude:: ../../tutorial/wind_battery.py
   :pyobject: tune

.. code-block:: text

   Best theta: 0.5, cost 25,262 (95% CI 24,868 to 25,657)
   Change from trusting the forecast: -3,250 (95% CI -3,854 to -2,646)

Planning for half of the forecast wind lowers the cost by about 11%.

There are two optimizations in this chapter. **HiGHS chooses what to do each
hour**, inside the simulation. **cb.Optimization chooses theta**, by running the
simulation many times.

Check that the parameter is what helps
--------------------------------------

Several plans can have exactly the same cost, for example charging at 1:00 or
at 3:00 when both hours have the same price. The solver then picks one of
them, and the choice can matter once the wind changes. A comparison of
``theta`` values would mix up its effect with that of an arbitrary choice.

This model avoids the problem in two ways. Every hour has a different price,
and the objective multiplies later costs by ``0.99 ** t``. A simple check is to
declare the variables in another order: if the results change, the problem has
ties.

.. admonition:: The idea to keep
   :class: idea-to-keep

   The optimizer answers the question that you give it. So tune the question.

Words to remember
-----------------

.. list-table::
   :header-rows: 1
   :widths: 26 74
   :class: input-choices

   * - Term
     - In plain words
   * - Optimization problem
     - A description of decisions, limits and costs. A solver finds the
       cheapest decisions within the limits.
   * - Rolling horizon
     - Plan the next 12 hours, carry out only the first one, then plan again
       with new information.
   * - Cost function approximation (CFA)
     - A simple optimization problem with an extra number in it that makes up
       for what the problem ignores.
   * - Theta
     - That number here: the share of the wind forecast that we plan with.

What you learned
----------------

* Describe a decision as a Pyomo problem, with ``mutable=True`` for numbers
  that change.
* Decorate a method with ``@cb.solvers.highs`` to fill in the problem. Calling
  the method returns the plan.
* Add a parameter for what the problem ignores and tune it with
  ``cb.Optimization``.
* Avoid equally good plans when you compare policies.

Things to try: use a different ``theta`` for near and distant hours, or make
the battery larger. :doc:`../concepts/solvers` explains what else you can put
in a problem.

Where next
----------

:doc:`lookahead` returns to the bottling plant with the same question: how should a
plan deal with a forecast that may be wrong? It tries a tuned margin like
``theta``, and then many random futures.
