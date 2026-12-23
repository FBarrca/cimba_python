How-to guides
=============

Short, focused recipes. Each one assumes you know the basics from the
:doc:`../tutorial/index` and gets straight to the point.

.. list-table::
   :widths: 35 65

   * - :doc:`recorded_data`
     - Compare replaying a fixed log with resampling it for each replication.
   * - :doc:`input_models`
     - Fit a distribution, resample related observations and check the
       assumptions behind each source.
   * - :doc:`comparing`
     - Compare scenarios and input models with paired statistics.
   * - :doc:`policies`
     - Swap decision logic with polymorphic ``@cb.function`` methods and
       compare policies in one experiment.
   * - :doc:`optimizing`
     - Tune parameter values, size the search batches, and read the chosen
       solution's independent estimate.
   * - :doc:`inventory_benchmark`
     - Compare four ordering policies on the same years and measure
       regret against the cheapest feasible orders in hindsight.
   * - :doc:`inventory_frontier`
     - Retune ordering policies at five lost-sale prices, plot stock
       against fill rate and measure the cost of a service target.
   * - :doc:`diagrams`
     - Draw a model's structure and its process interactions.
   * - :doc:`captures`
     - Keep raw histories and plot them.
   * - :doc:`debugging`
     - Find out why a trial failed, and reproduce it.
   * - :doc:`custom_sources`
     - Generate joint paths in Python or make predictions from the running
       trial with a fitted model.
   * - :doc:`performance`
     - Tune large experiments and compare scikit-learn and LightGBM timings
       with SimPy.

.. toctree::
   :hidden:

   recorded_data
   input_models
   comparing
   policies
   optimizing
   inventory_benchmark
   inventory_frontier
   diagrams
   captures
   debugging
   custom_sources
   performance
