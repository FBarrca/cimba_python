1. Write a purchase order
=========================

.. admonition:: Your task
   :class: chapter-goals

   The forecast is 100 units. Choose how many to put on the shelf for a
   single selling period. Then make the order acceptable to a supplier.

Imagine two possible days. On one, demand is 80. On the other, demand
is 120. If you have 100 units, the first day leaves 20 unsold. The second
turns away customers for 20 units. The forecast misses by 20 either way.

Charge €1 per leftover and €4 per lost sale. The first mistake costs €20.
The second costs €80. The buyer wants to know whether one more unit is
worth its space.

The next unit
-------------

Let ``q`` be the units already on the shelf. With continuous demand,
another small increase in stock costs €1 per unit whenever demand falls
below ``q`` and saves €4 per unit whenever demand exceeds it. The two
effects balance when four fifths of demand outcomes are below ``q``.

More generally, divide the shortage cost by the sum of shortage and
surplus costs. This gives the **critical ratio**. Look up that percentile
of the demand distribution. The result is a stock target. With an empty
shelf and immediate delivery you can order exactly that amount.

Use the public example's lognormal demand with mean 100 and coefficient
of variation 0.45. Its standard deviation is 45. SciPy wants the parameters
of the logarithm, so the script converts the two inputs first.

.. literalinclude:: ../../../tutorial/retail_order.py
   :start-at: MEAN, CV
   :end-before: def expected_cost

Run the :download:`one-order calculation <../../../tutorial/retail_order.py>`.

.. code-block:: console

   $ uv run python -m tutorial.retail_order
   Forecast 100, expected cost 85.00
   Target 130.89, expected cost 70.05
   Premium for ordering the forecast: 21.35%

.. figure:: ../../static/retail_cost.svg
   :alt: Expected cost falls from €85 at 100 units to about €70 at 131 units, then rises.
   :width: 100%
   :figclass: forecast-plot

   The forecast is accurate on average. Keeping more than the average
   demand on hand still pays because a lost sale is more expensive.

**Check the denominator.** The extra €14.95 is 21.35% of the minimum
cost. Moving from €85 to €70.05 saves about 17.6% of the original bill.

.. admonition:: Under the hood

   If you know expected units sold, subtract that number from 100 for
   expected lost sales and from available stock for expected leftovers.
   The function integrates the lognormal distribution to find expected
   units sold. It works for a single quantity or an array of quantities.

   .. literalinclude:: ../../../tutorial/retail_order.py
      :pyobject: expected_cost

Two products on one invoice
---------------------------

A and B have the same demand distribution. A has 15 units on hand and
costs €4 per lost sale. B has 80 units and costs €1 per lost sale. Both
cost €1 per leftover. A buyer can skip either item or order two to
twelve cases of twelve units each. A purchase costs €20 in handling.
The vendor requires an invoice of at least €300 at €2 per unit.

Use the invoice price to check eligibility. The shortage and surplus
costs already represent the net consequences of buying too few or too
many. Adding the invoice to that objective would change the problem.

Before running the code, try placing an order for A alone. Even twelve
cases give an invoice of only €288. What should the buyer do?

.. literalinclude:: ../../../tutorial/retail_order.py
   :pyobject: purchase

There are twelve choices per item, including zero. Checking all 144
pairs is cheap. The last two lines of the run show what the vendor
minimum changes.

.. code-block:: text

   Minimum €0: buy 120 A and 0 B, invoice €240, cost €124.81
   Minimum €300: buy 132 A and 24 B, invoice €312, cost €127.74

The second basket has thirteen cases. Twelve would miss the minimum.
The code also considers buying nothing, which avoids the fee. The vendor
rule adds €2.93 to expected cost even though invoice spend rises by €72.

Try it
------

Open Python with ``uv run python``. Predict which order survives if the
vendor raises the minimum to €600.

.. code-block:: python

   from tutorial.retail_order import purchase, target
   print(purchase(minimum=600))
   print(target(short=1))

**Check.** The largest invoice is €576. The only legal choice is to
skip both items. Equal shortage and surplus costs give a median target
of about 91 units. This distribution has a long right tail, so its
median lies below its mean.

In :doc:`history`, the buyer has to estimate demand from transactions
before choosing a target.
