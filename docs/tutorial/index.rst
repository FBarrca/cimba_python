.. _tutorial:

Tutorial
========

Each chapter builds one model, introduces a few new ideas, and explains *why*
the code is shaped the way it is. The first part teaches you to build models.
The second uses a simulation to make better decisions.

Every chapter has a matching script in the repository's ``tutorial/``
directory. Run them from the repository root:

.. code-block:: bash

   uv run python tutorial/tut_1_1.py

If you only have half an hour, read chapter 1 and then chapter 7.

Modeling basics
---------------

The first six chapters follow the upstream `Cimba C tutorial`_, so if you
know the C library you will recognize the models.

.. list-table::
   :header-rows: 1
   :widths: 8 32 60
   :class: input-choices

   * - Ch.
     - Model
     - What you learn
   * - :doc:`1 <mm1>`
     - A single-server queue
     - Models, inputs, processes, entities, outputs, the measurement window,
       logging, datasets, captures, composition, sweeps and parallel runs.
       Ends by driving the same queue with recorded data.
   * - :doc:`2 <cheese>`
     - Mice, rats and a cat
     - Resources with capacity, priorities, preemption, interrupts, signals,
       process handles and model-internal randomness.
   * - :doc:`3 <park>`
     - An amusement park
     - Dynamic models (``spawn``/``release``), priority stores, process
       timers, ``suspend``/``resume``, and balking, reneging and jockeying.
   * - :doc:`4 <harbor>`
     - A weather-gated harbor
     - Composing several models, references between siblings, conditions and
       predicates, process priorities, and comparing designs fairly.
   * - :doc:`5 <assembly>`
     - An assembly line
     - Handing model objects between stores, captured histories, plotting,
       structure diagrams and finding a bottleneck.
   * - :doc:`6 <inventory>`
     - A multi-echelon supply chain
     - Data-driven simulation: time-indexed ``Series`` inputs, joint
       bootstraps, checking an input model before trusting it, provenance, and
       comparing input models head to head.

Sequential decisions
--------------------

One bottling plant runs through most of this part. Its line is shared by five
drinks, so every choice affects what the plant can do next. Chapter 11 turns to
a battery next to a wind farm, and chapter 14 chooses a policy for the plant.

.. list-table::
   :header-rows: 1
   :widths: 8 32 60
   :class: input-choices

   * - Ch.
     - Question
     - What you learn
   * - :doc:`7 <averages>`
     - Why does a good plan fail?
     - Planning on averages, then adding each source of variability to see what
       it costs.
   * - :doc:`8 <framing>`
     - What exactly are we deciding?
     - Decision intelligence, the five parts of a sequential decision, and
       policies as swappable models.
   * - :doc:`9 <tuning>`
     - Which policy is best, and what is it worth?
     - Tuning policies on the varying plant, comparing them on new quarters and
       pricing an investment.
   * - :doc:`10 <forecast_policy>`
     - When does a forecast help?
     - Binding a fitted model, tuning how far the policy trusts it, and finding
       what a perfect forecast would be worth.
   * - :doc:`11 <wind_battery>`
     - Can an optimizer make the decision?
     - Solving a Pyomo problem every simulated hour, and tuning what it ignores: a
       cost function approximation (CFA).
   * - :doc:`12 <lookahead>`
     - Should the policy plan ahead?
     - Simulating the coming weeks inside each decision: with one average future,
       with a tuned safety stock and with many random futures.
   * - :doc:`13 <learned_value>`
     - Can a model learn the answers?
     - Training a neural network on simulated costs, collecting the states a policy
       visits, and checking an explanation before believing it.
   * - :doc:`14 <recommendation>`
     - Which policy should we use?
     - Stress tests with a changed plant and broken data, a guard, the worst
       quarters (CVaR), and a recommendation that says when to change your mind.

More examples
-------------

These standalone examples show optimization, forecasts and fitted models in
use.

* :doc:`optimization`: tune inventory settings and staffing levels.
* :doc:`forecasting`: sample demand paths from a forecast.
* :doc:`joint_forecasting`: sample related demand series together.
* :doc:`dispatch_forecast`: predict trip times from the departure time.
* :doc:`rolling_forecast`: update a forecast as orders arrive.
* :doc:`rush_orders`: accept jobs with a late-delivery classifier.
* :doc:`parcel_forecast`: book capacity from a noon forecast.
* :doc:`delivery_classifier`: sample outcomes from class probabilities.

.. toctree::
   :maxdepth: 2
   :hidden:

   mm1
   cheese
   park
   harbor
   assembly
   inventory
   averages
   framing
   tuning
   forecast_policy
   wind_battery
   lookahead
   learned_value
   recommendation
   optimization
   forecasting
   joint_forecasting
   dispatch_forecast
   rolling_forecast
   rush_orders
   parcel_forecast
   delivery_classifier
