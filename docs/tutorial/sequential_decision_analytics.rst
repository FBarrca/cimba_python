Sequential decision analytics
=============================

Many decisions come back again and again: what to make next, how much to order,
when to store energy. Each one changes what you can do later, and you make it
before you know what will happen. **Sequential decision analytics** looks for a
good *policy*, a rule for making such decisions, and uses a simulation to find
out how good it is.

One bottling plant runs through most of this section. Its line is shared by five
drinks, so every choice affects what the plant can do next. Chapter 11 turns to
a battery next to a wind farm, and chapter 14 chooses a policy for the plant.

Read the chapters in order, because each one tries to beat the policy before it.
You should know how to build a model (:doc:`chapter 1 <mm1>`). The pages on
:doc:`tuning <optimization>` and :doc:`predictions <dispatch_forecast>` explain
features that these chapters use.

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

.. toctree::
   :maxdepth: 1
   :hidden:

   averages
   framing
   tuning
   forecast_policy
   wind_battery
   lookahead
   learned_value
   recommendation
