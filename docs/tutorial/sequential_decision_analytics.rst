Sequential decision analytics
=============================

Many decisions come back again and again: what to make next, how much to order,
when to store energy. Each one changes what you can do later, and you make it
before you know what will happen. **Sequential decision analytics** looks for a
good *policy*, a rule for making such decisions, and uses a simulation to find
out how good it is.

One bottling plant runs through most of this section. Its line is shared by five
drinks, so every choice affects what the plant can do next. Chapter 11 turns to
a battery next to a wind farm, and chapters 14 and 15
choose a policy for the plant and show how to prove that it works.

Read the chapters in order, because each one tries to beat the policy before it.
You should know how to build a model (:doc:`chapter 1 <mm1>`). The pages on
:doc:`tuning <optimization>` and :doc:`predictions <dispatch_forecast>` explain
features that these chapters use.

.. list-table::
   :header-rows: 1
   :widths: 30 26 44
   :class: input-choices

   * - Chapter
     - Question
     - What you learn
   * - :doc:`averages`
     - Why does a good plan fail?
     - Planning on averages, then adding each source of variability to see what
       it costs.
   * - :doc:`framing`
     - What exactly are we deciding?
     - Decision intelligence, a price for each kind of mistake, the five parts of a
       sequential decision, and policies as swappable models.
   * - :doc:`tuning`
     - Which policy is best, and what is it worth?
     - Tuning policies on the varying plant, comparing them on new quarters, why a
       service level isn't an objective, and pricing an investment.
   * - :doc:`forecast_policy`
     - When does a forecast help?
     - Binding a fitted model, why the most accurate forecast isn't always the
       best, tuning how far to trust it, and what a perfect one would be worth.
   * - :doc:`wind_battery`
     - Can an optimizer make the decision?
     - Solving a Pyomo problem every simulated hour, and tuning what it ignores: a
       cost function approximation (CFA).
   * - :doc:`lookahead`
     - Should the policy plan ahead?
     - Simulating the coming weeks inside each decision: with one average future,
       with a tuned safety stock and with many random futures.
   * - :doc:`learned_value`
     - Can a model learn the answers?
     - Training a neural network on simulated costs, collecting the states a policy
       visits, and checking an explanation before believing it.
   * - :doc:`recommendation`
     - Which policy should we use?
     - Stress tests with a changed plant and broken data, a guard, average cost against
       bad quarters (CVaR), and a recommendation that says when to change your mind.
   * - :doc:`proving`
     - Does it work in the real plant?
     - Checking the simulation, backtests, planning a live trial, learning from
       overrides, and signs that a policy is wearing out.

.. rubric:: The Decision Factory papers

These chapters also put the ideas of Adam DeJans Jr. and John Brandon Elam to work.
Their six short `papers <https://thedecisionfactory.com/#papers>`_ are written for the
people who own the decision, and don't need any code. This is where you can try each
idea in a simulation:

.. list-table::
   :header-rows: 1
   :widths: 34 66
   :class: input-choices

   * - Paper
     - Where to try it
   * - 1. `The Case for Change <https://thedecisionfactory.com/case-for-change/>`_
     - One objective in euros, and the costs that no report shows: :doc:`framing`
   * - 2. `What Being Wrong Costs <https://thedecisionfactory.com/cost-of-error/>`_
     - A price for too much and for too little: :doc:`framing`. Why a service level
       isn't an objective: :doc:`tuning`
   * - 3. `Forecasting Is Not the Point <https://thedecisionfactory.com/forecasting/>`_
     - Accuracy against cost: :doc:`forecast_policy`. A forecast as many possible
       futures: :doc:`lookahead`
   * - 4. `The Decision Factory <https://thedecisionfactory.com/decision-architecture/>`_
     - Sales that hide lost orders: :doc:`forecast_policy`. What a test is worth:
       :doc:`recommendation`. Learning from overrides: :doc:`proving`
   * - 5. `Who Does What Now <https://thedecisionfactory.com/staffing/>`_
     - Average cost against bad quarters: :doc:`recommendation`. Who owns each choice:
       :doc:`proving`
   * - 6. `Proving It <https://thedecisionfactory.com/proving-it/>`_
     - From backtest to live trial, and signs that a policy is wearing out:
       :doc:`proving`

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
   proving
