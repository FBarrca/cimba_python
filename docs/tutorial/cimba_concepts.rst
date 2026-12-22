Cimba concepts
==============

This section teaches the library: how to build a model, give it data and run
experiments with it. Each page introduces a few features on a small problem, and
starts with a table of key ideas in plain words.

Read chapters 1 to 6 in order. After that, pick the pages you need. For a
precise description of each feature, see :doc:`../concepts/index`.

.. toctree::
   :maxdepth: 1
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

.. rubric:: Build a model

These six chapters follow the upstream `Cimba C tutorial`_, so if you know the
C library you will recognize the models.

.. list-table::
   :header-rows: 1
   :widths: 32 22 46
   :class: input-choices

   * - Chapter
     - Example
     - What you learn
   * - :doc:`mm1`
     - A single-server queue
     - Models, inputs, processes, entities, outputs, the measurement window,
       logging, datasets, captures, composition, sweeps and parallel runs.
       Ends by driving the same queue with recorded data.
   * - :doc:`cheese`
     - Mice, rats and a cat
     - Resources with capacity, priorities, preemption, interrupts, signals,
       process handles and model-internal randomness.
   * - :doc:`park`
     - An amusement park
     - Dynamic models (``spawn``/``release``), priority stores, process
       timers, ``suspend``/``resume``, and balking, reneging and jockeying.
   * - :doc:`harbor`
     - A weather-gated harbor
     - Composing several models, references between siblings, conditions and
       predicates, process priorities, and comparing designs fairly.
   * - :doc:`assembly`
     - An assembly line
     - Handing model objects between stores, captured histories, plotting,
       structure diagrams and finding a bottleneck.
   * - :doc:`inventory`
     - A multi-echelon supply chain
     - Data-driven simulation: time-indexed ``Series`` inputs, joint
       bootstraps, checking an input model before trusting it, provenance, and
       comparing input models head to head.

.. rubric:: Optimize, forecast and predict

Each page introduces its own features, so start with the one you need. The updated
forecast continues the replenishment example.

.. list-table::
   :header-rows: 1
   :widths: 32 22 46
   :class: input-choices

   * - Page
     - Example
     - What you learn
   * - :doc:`optimization`
     - Stock levels and staffing
     - ``cb.decision`` and ``cb.Optimization``, checking the winner on new trials, and
       comparing tuned policies.
   * - :doc:`forecasting`
     - Warehouse replenishment
     - Replaying a point forecast with ``inputs.trace`` and sampling demand paths with
       ``inputs.generated``.
   * - :doc:`joint_forecasting`
     - A van shared by two depots
     - Binding several related demand series to the same sample path.
   * - :doc:`dispatch_forecast`
     - Two delivery trips
     - Calling a scikit-learn regression from a process with ``inputs.sklearn``, and
       ``IndexedInput``.
   * - :doc:`rolling_forecast`
     - Warehouse replenishment
     - Forecasting from the history of each trial, and ``available_after``.
   * - :doc:`rush_orders`
     - Rush jobs in a workshop
     - Class probabilities, recording each prediction and replaying a day.
   * - :doc:`parcel_forecast`
     - A parcel depot
     - Adding past forecast errors to a prediction.
   * - :doc:`delivery_classifier`
     - A delivery van
     - Drawing what happens from a predicted probability.
