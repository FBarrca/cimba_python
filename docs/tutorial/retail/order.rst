1. Compare orders with a PyCimba sweep
======================================

.. admonition:: Your task
   :class: chapter-goals

   Stock a shelf for one day. Charge €1 per leftover and €4 per lost
   sale. Find a good quantity, then combine two products on one invoice.

Build the smallest useful model
-------------------------------

Open :download:`retail_order.py <../../../tutorial/retail_order.py>`.
The buyer controls ``stock``. The environment supplies ``demand``.
The output is the cost of the mismatch. A single ``@cb.process`` draws
one request quantity and finishes. No clock advance is needed.

.. literalinclude:: ../../../tutorial/retail_order.py
   :start-at: MEAN, CV
   :end-before: def compare

The default input is lognormal with mean 100 and standard deviation 45.
PyCimba takes the mean and standard deviation of **log demand**, so the
first three lines convert the inputs.

Test one day by hand
--------------------

Replace the distribution with a one-value trace. Both configurations
now face exactly 120 requests.

.. code-block:: python

   import cimba as cb
   from tutorial.retail_order import Shelf

   shelf = Shelf()
   shelf.stock = cb.sweep(100, 131)
   shelf.demand = cb.inputs.trace([120.0])
   trials = cb.Experiment(shelf, seed=21).run(on_failure="raise")[shelf]
   print(trials.cost.values[:, 0])

**Check.** The two rows give €80 and €11. The first shelf loses 20 sales.
The second has 11 units left. Change 120 to 80 and predict both costs
before rerunning. You should get €20 and €51. The better choice flips.

Compare six quantities on the same days
---------------------------------------

Create a fresh shelf to restore the random input. Each replication
draws a new day's demand. Within that replication the six shelves face
the same demand. This makes the cost differences easier to measure.

.. literalinclude:: ../../../tutorial/retail_order.py
   :pyobject: compare

.. code-block:: python

   from tutorial.retail_order import compare

   levels = [80, 100, 120, 131, 140, 160]
   trials = compare(levels)
   print(trials.cost.values.shape)
   print(trials.cost.mean().round(2))
   saved = trials.cost.compare(a=levels.index(131), b=levels.index(100))
   print(round(saved.difference, 2), saved.confidence_interval())

The output has six rows and 20,000 columns. The row means are €115.36,
€84.13, €71.00, €69.48, €70.52 and €78.24. PyCimba's ``compare`` takes
**row b minus row a** in each column. Stocking 131 instead of 100 saves
an estimated **€14.64** per day, with a paired 95% confidence interval
of €13.75 to €15.54. The interval compares these two fixed quantities.

.. figure:: ../../static/retail_cost.svg
   :alt: Six simulated means follow a cost curve with its minimum near 131 units.
   :width: 100%
   :figclass: forecast-plot

   The dots come from the sweep. The curve is an independent calculation
   available for this particular demand distribution.

Why test 131? An extra unit costs €1 when left over and saves €4 when
needed. For continuous demand these balance at the 4 / (4 + 1) = 80th
percentile, or 130.89 units here. The exact expected costs at 100 and
130.89 are €85.00 and €70.05. Their difference falls inside the interval.

Reuse the trials on one invoice
-------------------------------

Product A starts with 15 units and costs €4 per lost sale. B starts
with 80 and costs €1 per lost sale. Both have the same demand distribution
and €1 surplus cost. For each, skip or order two to twelve cases of
twelve units. A positive purchase adds a €20 fee.

The supplier charges €2 per unit and requires a €300 invoice. Even
twelve cases of A only reach €288. Use invoice value to check eligibility.
The shortage and surplus prices already account for the consequences
of buying too little or too much.

.. literalinclude:: ../../../tutorial/retail_order.py
   :start-at: MENU =
   :end-before: # Independent analytic

The two seeds model independent products. Within each product, the same
draws are reused across quantities. Add the two cost arrays and fee
**column by column**. Each row of ``cb.Samples`` now represents a legal
basket, so ``costs.mean().argmin()`` picks the cheapest on average.

.. code-block:: python

   from tutorial.retail_order import baskets

   for minimum in (0, 300, 600):
       choices, costs = baskets(minimum)
       i = costs.mean().argmin()
       x, y = choices[i]
       print(minimum, (x, y), 2 * (x + y), round(costs.mean()[i], 2))

With no minimum, buy 120 A and zero B (€240 invoice, €124.22 simulated
cost). At €300, buy 132 A and 24 B (€312 invoice, €127.10 cost).
At €600 only skipping survives because the largest invoice is €576.

**Try it.** Run ``compare([80, 91, 100, 131], short=1.0)`` and inspect
``.cost.mean()``. With equal penalties, the median near 91 should win.
In :doc:`history` you'll build the input distribution from sales records.
