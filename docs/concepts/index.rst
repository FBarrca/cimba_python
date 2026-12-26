PyCimba explained
=================

The tutorial shows the ideas in action. These pages explain them one at a
time, precisely, including the edge cases. Start with the big picture; after
that, read in any order.

.. list-table::
   :widths: 30 70

   * - :doc:`big_picture`
     - The whole library on one page: two worlds, five steps, one
       vocabulary.
   * - :doc:`models`
     - Model classes, the kinds of field, composition, references,
       collections, inheritance, static and dynamic instances.
   * - :doc:`processes`
     - Simulated time, processes, blocking calls and signals, hooks,
       conditions, events, timers and process handles.
   * - :doc:`des_and_dts`
     - Build the transition between decisions from interacting processes
       or run a fixed-step model in a compiled loop.
   * - :doc:`entities`
     - Containers, stores, priority stores, resources, conditions and
       datasets, and what they measure.
   * - :doc:`inputs`
     - Choose between ``dist``, ``trace``, ``generated`` and ``sklearn``.
       Read by order, time, case ID or current features and replay a trial.
   * - :doc:`predictions`
     - How to bind fitted models, supply features, diagnose failures,
       record predictions and replay them.
   * - :doc:`experiments`
     - Trials, replications, sweeps and design points, the measurement
       window, seeding and common random numbers, parallel execution.
   * - :doc:`results`
     - Reading results through objects, samples, input records, captured
       signals, failures and sample statistics.
   * - :doc:`optimization`
     - How decisions and objectives define a search, why candidates share
       seeds, and how fresh trials select and estimate a solution.
   * - :doc:`solvers`
     - Solving a Pyomo problem inside a trial: parameters, variables,
       statuses, and what can be converted.
   * - :doc:`compiled_code`
     - What you can write inside process and hook methods, and why.
   * - :doc:`glossary`
     - Every term in one alphabetical list.

.. toctree::
   :hidden:

   big_picture
   models
   processes
   des_and_dts
   entities
   inputs
   predictions
   experiments
   results
   optimization
   solvers
   compiled_code
   glossary
