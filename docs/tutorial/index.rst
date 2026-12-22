.. _tutorial:

Tutorial
========

This tutorial is a guided tour. Each chapter builds one model, introduces a
handful of new ideas, and explains *why* the code is shaped the way it is. By
the end you will have used every major feature of PyCimba on problems
that look like real work.

The first six chapters follow the upstream `Cimba C tutorial`_, so if you
know the C library you will recognize the models. Chapter 7 uses simulation
optimization to tune policy parameters. Chapters 8 and 9 use forecasts
and Monte Carlo simulation to decide when to expedite a delivery and
where to base a spare van. Chapters 10 to 14 make predictions with
fitted scikit-learn models during a trial. Chapter 15 solves an
optimization problem during a trial.
Every chapter has a matching script in the
repository's ``tutorial/`` directory. The code on these pages is pulled
straight from those scripts, so what you read is exactly what runs.

.. code-block:: bash

   uv run python tutorial/tut_1_1.py

.. list-table::
   :header-rows: 1
   :widths: 8 32 60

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
   * - :doc:`7 <optimization>`
     - Tuning a policy
     - Letting PyCimba find good parameter values, reading an honest estimate,
       comparing tuned policies, and searching a whole number of agents.
   * - :doc:`8 <forecasting>`
     - Inventory replenishment with demand forecasts
     - Fitting a demand forecast, sampling four-week paths and seeing
       how confidence intervals narrow with more replications.
   * - :doc:`9 <joint_forecasting>`
     - Vehicle positioning with joint demand forecasts
     - Sampling related demand series together and measuring how
       dependence affects the cost of sharing delivery capacity.
   * - :doc:`10 <dispatch_forecast>`
     - Dispatch order and delivery times
     - Predicting trip durations with a fitted scikit-learn model at
       the van's actual departure time, and pairing route-specific errors
       across dispatch orders.
   * - :doc:`11 <rolling_forecast>`
     - Updating a replenishment forecast as orders arrive
     - Fitting a forest with skforecast, binding the fitted estimator
       and updating each trial's forecast as orders become visible.
   * - :doc:`12 <rush_orders>`
     - Accepting rush jobs with a late-delivery classifier
     - Binding a classifier pipeline, checking the conversion, reading
       class probabilities with ``predict_proba``, and recording and replaying a day.
   * - :doc:`13 <parcel_forecast>`
     - Forecasting afternoon parcel volume with scikit-learn
     - Forecasting demand at noon and sampling forecast errors to
       compare when to book extra sorting capacity.
   * - :doc:`14 <delivery_classifier>`
     - Classifying delivery attempts with scikit-learn
     - Sampling a delivery outcome from a class probability and using
       the new arrival time to predict the next stop.
   * - :doc:`15 <production_planning>`
     - Planning production with an optimization problem
     - Writing a problem in Pyomo, solving it every simulated morning with
       ``cb.Solver``, and tuning the plan with ``cb.Optimization``.

If you only have half an hour, read chapter 1 and then chapter 6.

.. toctree::
   :maxdepth: 2
   :hidden:

   mm1
   cheese
   park
   harbor
   assembly
   inventory
   optimization
   forecasting
   joint_forecasting
   dispatch_forecast
   rolling_forecast
   rush_orders
   parcel_forecast
   delivery_classifier
   production_planning
