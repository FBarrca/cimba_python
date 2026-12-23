3. How much should we trust the answer?
========================================

.. admonition:: In this chapter
   :class: chapter-goals

   **The question.** Do we know enough to change the way the shop orders?

   **You will learn to**

   * test a replay against requests that the sales ledger hid
   * distinguish uncertainty about last year from uncertainty about a mean
   * check whether a small gain from optimization survives a change in demand

   **Builds on** :doc:`replay` and :doc:`../optimization`.

Two replays gave opposite advice. With sales as demand, the earlier
orders cost €1,090 extra. When we filled in missing requests, those
orders saved an estimated €243. Both replays matched the old buyer's
sales.

Run :download:`tutorial/retail_decision.py <../../../tutorial/retail_decision.py>`
from the repository root. Because we made this shop ourselves, we can
look up what customers asked for even when they left empty-handed.

.. code-block:: console

   $ uv run --extra highs --extra optimize --extra stats python -m tutorial.retail_decision

Open the answer key
-------------------

First verify that we have the original synthetic ledger. Then give
both buyers the actual requests using ``cb.inputs.trace``. This changes
one input to the same experiment we ran in :doc:`replay`.

.. literalinclude:: ../../../tutorial/retail_decision.py
   :pyobject: check_year

.. code-block:: text

   Week 108: wanted 53, sold [46, 36]
   Week 113: wanted 31, sold [3, 31]
   Revealed saving for (50, 100): €274

The old buyer lost ten **fewer** sales in week 108 and 28 **more**
in week 113. Our first reconstruction drew 27 requests in week 113.
There were actually 31. For the whole year our estimate missed the
saving by €31. Did we just get lucky?

Try the method on 100 more histories
------------------------------------

Keep the same two buyers, 30 / 60 and 50 / 100. Make 100 new three-year
ledgers with the old buyer. For each one, fit demand again using its
first 104 weeks. Replay its last 52 weeks three ways.

.. literalinclude:: ../../../tutorial/retail_decision.py
   :pyobject: score_history

The first estimate uses sales, the second averages over 128 possible
reconstructions, and the last uses the hidden requests. Only the last
one tells us what the two buyers really would have spent in that year.

.. literalinclude:: ../../../tutorial/retail_decision.py
   :pyobject: repeat_replays

Before looking at the results, choose a test. Would you count how
often the replay picked the cheaper rule? Or would you ask how far
off its euro estimate was? Here's what happens when we do both.

.. literalinclude:: ../../../tutorial/retail_decision.py
   :pyobject: report_replays

.. code-block:: text

   Proposed rule won 87/100 test years
   Sales: right sign 13/100, mean absolute error €1,670
   Reconstructed: right sign 89/100, mean absolute error €238
   Reconstruction identified 4 of 13 years the current rule won

.. figure:: ../../static/retail_validation.svg
   :alt: Each of 100 test years has two estimated savings. Sales alone
         always predict a loss. Reconstruction follows the true savings
         more closely but misses nine of the thirteen losses.
   :width: 100%
   :figclass: forecast-plot

   Each year has two dots at the same horizontal position. A dot
   on the dashed line estimates the saving exactly. Above the line
   the replay is too optimistic. Left of zero the old rule won.

**Would 89 out of 100 impress you?** Always backing 50 / 100 would
have scored 87. The reconstruction was much better at estimating euros
than the sales replay, yet it missed nine of the thirteen years in
which the old rule won. Telling the buyer which particular years
would go badly is still hard.

There is another reason to be cautious. The synthetic shop uses the
same family of demand distributions we used for fitting, with the
same shape. We gave the estimator a favorable test. Before trusting
it in a real shop, start recording requests that couldn't be filled.

Is a more precise order worth finding?
---------------------------------------

The buyer now asks a different question. What should we do **next**
year? We can order at 50 and aim for 100. Could the shop do better
by choosing numbers between the grid points?

In :doc:`../optimization` you learned to turn a parameter into a
decision. The :download:`policy script <../../../tutorial/retail_policy.py>`
does that for the trigger and the gap above it. Keeping the gap
positive ensures every proposed target exceeds the trigger.

.. literalinclude:: ../../../tutorial/retail_policy.py
   :pyobject: optimize

With the supplied seeds the search picked 45 / 95. Freeze that pair
and the two earlier rules. Add the cheapest grid rule that filled at
least 98% of requests on average during selection, 70 / 120.

This time draw 4,096 **new years** per demand model. Start each
year with 60 units and no open orders. In each year the four buyers
face the same requests and delays. PyCimba's ``compare`` takes row
``b`` minus row ``a`` within each year. Positive savings in the second
comparison favor the optimizer.

.. literalinclude:: ../../../tutorial/retail_decision.py
   :pyobject: paired_savings

.. literalinclude:: ../../../tutorial/retail_decision.py
   :pyobject: compare_models

First use our fitted mean. Then change just the mean to the value
used to generate the synthetic shop, 20. The buyers stay fixed.

.. code-block:: text

   Fill columns: [(30, 60), (50, 100), (45, 95), (70, 120)]
   Weekly mean 21.29, 4,096 new years
     Current minus grid: €663.06 (95% CI €649.68 to €676.44)
     Grid minus search:  -€2.63 (95% CI -€10.31 to €5.04)
     Mean fill: 77.45%  93.56%  91.45%  98.32%
     Service minus grid: €497.10 (95% CI €487.51 to €506.70)
   Weekly mean 20.00, 4,096 new years
     Current minus grid: €423.07 (95% CI €410.20 to €435.94)
     Grid minus search:  €43.65 (95% CI €36.78 to €50.53)
     Mean fill: 79.88%  94.88%  93.04%  98.88%
     Service minus grid: €622.80 (95% CI €614.06 to €631.55)

* **Order earlier?** The grid rule saves hundreds of euros under
  either mean. It also fills more requests than the current rule.
* **Fine-tune the order?** At 21.29, the interval for the extra
  saving includes zero. At 20, the search rule saves €43.65 a year
  over the grid rule but its fill falls from 94.88% to 93.04%.
* **Promise 98% service?** Under the synthetic shop's mean, the
  service rule costs €622.80 more per year than the grid rule.
  The reported fill is the average of each year's fraction sold.
  Individual years can still fall short.

The narrow intervals tell us how precisely we estimated a mean
**given the demand model and the selected rules**. They leave out
how wrong that model could be. The €240 change in estimated savings
for the grid rule came from changing the mean by just 1.29 units.

Would another search pick the same rule?
-----------------------------------------

Try the search again with two other seeds. Keep the demand fit and
search budget fixed. Compare each result with the grid rule on the
same independent set of years.

.. code-block:: console

   $ uv run --extra highs --extra optimize --extra stats python -m tutorial.retail_decision --searches

.. literalinclude:: ../../../tutorial/retail_decision.py
   :pyobject: repeat_search

.. code-block:: text

   Seed 49, (45, 95): grid minus search -€2.63 (95% CI -€10.31 to €5.04)
   Seed 50, (48, 93): grid minus search €9.97 (95% CI €2.69 to €17.24)
   Seed 51, (48, 96): grid minus search €9.00 (95% CI €2.13 to €15.87)

The search itself can change the answer by a few euros. If we pick
the best of these three using this table, these years have become
selection data. We'd need fresh years to estimate that winner fairly.

What would you tell the buyer?
------------------------------

I'd pilot 50 / 100 if there is no binding service contract. It
improves cost and fill under both demand models. Before arguing
about 45 or 50, I'd spend the next month recording unmet requests
and checking the €9 penalty with the buyer. That evidence could
change the decision.

**Try it.** Add ``--hindsight`` to the command. On a smaller set
of 64 fresh years, how often does 70 / 120 actually reach 98% fill?
It reaches the target in 47. The script also reports regret, the gap
to a planner who knew every future request and delivery delay.
:doc:`../../guides/inventory_benchmark` explains the hindsight solver.
That planner's advantage is an upper bound on what we could save.

.. admonition:: The idea to keep
   :class: idea-to-keep

   A precise simulation can still give a fragile recommendation.
   Change the demand assumption and repeat the search before deciding
   how much precision is worth paying for.

Words to remember
-----------------

.. list-table::
   :header-rows: 1
   :widths: 28 72
   :class: input-choices

   * - Source of uncertainty
     - What we varied
   * - Missing requests
     - Possible completions of one observed year.
   * - Future demand
     - New years under each assumed mean.
   * - Demand model
     - The mean used to generate those years.
   * - Search
     - The optimizer's seed with the same fit and budget.

What you learned
----------------

* Check a reconstruction against a simple baseline and inspect its failures.
* Use paired differences to compare fixed buyers on the same future years.
* Separate a change that survives both demand models from a small gain that depends on one.

Where next
----------

Use :doc:`../proving` to design the pilot. If the €9 penalty is in
doubt, :doc:`../../guides/inventory_frontier` shows how to retune
the buyer at different prices and measure the cost of service.
