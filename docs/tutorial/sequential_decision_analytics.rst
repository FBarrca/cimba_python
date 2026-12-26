Sequential decision analytics
=============================

.. toctree::
   :maxdepth: 1
   :hidden:

   sequential_decisions
   averages
   framing
   tuning
   forecast_policy
   wind_battery
   lookahead
   learned_value
   stress_test
   recommendation
   proving

In the first section you learned to copy a system and ask it questions. Now you use the
copy to **decide better**.

Start with :doc:`sequential_decisions`. It explains the main idea with the warehouse that
you already know. After that, one bottling plant stays with us almost to the end. Its line
is shared by five drinks, so every choice affects what the plant can do next. Each
chapter tries to beat the way of deciding from the chapter before.

.. rubric:: Part 1: What is the problem?
   :class: page-part

.. list-table::
   :header-rows: 1
   :widths: 34 66
   :class: input-choices

   * - Chapter
     - The question
   * - :doc:`sequential_decisions`
     - What makes some decisions different from others, and what do we look for?
   * - :doc:`averages`
     - Why does a plan that looks perfect on paper fail in the plant?
   * - :doc:`framing`
     - What exactly do we decide, and what do we know when we decide?

.. rubric:: Part 2: How could we decide?
   :class: page-part

.. list-table::
   :header-rows: 1
   :widths: 34 66
   :class: input-choices

   * - Chapter
     - The question
   * - :doc:`tuning`
     - How good can a simple rule get?
   * - :doc:`forecast_policy`
     - Does the rule get better when it can see a forecast?
   * - :doc:`wind_battery`
     - Can an optimizer make each decision? For this chapter we leave the plant and
       visit a battery next to a wind farm.
   * - :doc:`lookahead`
     - Can the policy try out its options before it chooses?
   * - :doc:`learned_value`
     - Can a model remember what good decisions look like?

.. rubric:: Part 3: Which one do we use?
   :class: page-part

.. list-table::
   :header-rows: 1
   :widths: 34 66
   :class: input-choices

   * - Chapter
     - The question
   * - :doc:`stress_test`
     - What happens to a good policy when the world changes?
   * - :doc:`recommendation`
     - Who pays for the saving, how bad can it get, and what do we recommend?
   * - :doc:`proving`
     - How do we show that it works in the real plant, and keep it working?

Read the chapters in order. The more advanced policies only make sense once you know what
a simple rule can do.

To try the ideas from chapters 15 to 18 together, see
:doc:`../guides/inventory_benchmark`. One store compares a tuned rule, two
rolling plans and stochastic lookahead on the same demand and delivery delays.

For an optional capstone, try :doc:`retail/index`. A shop wants to
replay last year with a different buyer, but the ledger only tells
us what the old buyer could sell. Three short chapters work through
what we can learn from those records and how to test the answer.

:doc:`deliveries` uses hourly stockout records to decide which products
merit a check. A separate distribution model tests whether earlier orders
and a forecast buffer can reduce the need for additional capacity.

:doc:`/case_studies/renault/index` compares replenishment policies across three
revisions of an automotive packaging plan. Test how forecasts, buffers,
route optimization and lookahead affect operating cost.

.. rubric:: Where the ideas come from
   :class: page-part

The framework is `Warren Powell's <https://castle.princeton.edu/sda/>`_. The chapters also
put the ideas of Adam DeJans Jr. and John Brandon Elam to work. Their six short `papers
<https://thedecisionfactory.com/#papers>`_ are written for the people who own the
decision, and don't need any code. This is where you can try each idea in a simulation:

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
       :doc:`stress_test`. Learning from overrides: :doc:`proving`
   * - 5. `Who Does What Now <https://thedecisionfactory.com/staffing/>`_
     - Average cost against bad quarters: :doc:`recommendation`. Who owns each choice:
       :doc:`proving`
   * - 6. `Proving It <https://thedecisionfactory.com/proving-it/>`_
     - From backtest to live trial, and signs that a policy is wearing out:
       :doc:`proving`
