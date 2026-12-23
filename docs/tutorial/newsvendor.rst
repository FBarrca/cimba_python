The newsvendor problem in PyCimba
=================================

.. admonition:: In this example
   :class: chapter-goals

   **The question.** How much should we stock if a lost sale costs four times as much as a leftover?

   **You will learn to**

   * test a process against one known day
   * compare six shelf quantities on the same demand draws
   * combine the results into an order that meets a supplier minimum

   **Builds on** :doc:`mm1`.

   **Try it.** :download:`newsvendor.ipynb <../../tutorial/newsvendor.ipynb>` · :doc:`Setup <notebooks>`

The script is :download:`tutorial/retail_order.py <../../tutorial/retail_order.py>`.
Run it from the repository root.

.. code-block:: console

   $ uv run --extra stats python -m tutorial.retail_order

You can place one order before the shop opens. Anything left at closing
loses value, and anyone you turn away takes their business elsewhere.
This one-period decision is known as the **newsvendor problem**.

Each unit left at closing costs €1. Each unit a customer wanted but
couldn't buy costs €4. The forecast is 100 units. Before trying to
choose a quantity, check how the shop charges for a mistake.

The one-day example follows the illustration in the
`Bit Bros retail case <https://bitbros.consulting/case-studies/online-retail-ordering/>`_.
The supplier terms in the two-product exercise are invented.

Build the smallest useful model
-------------------------------

Start by describing a day's demand. The forecast gives a mean of
100 units and a standard deviation of 45. For a lognormal input,
PyCimba needs the mean and standard deviation of **log demand**.
The last two lines convert those numbers.

.. literalinclude:: ../../tutorial/retail_order.py
   :start-at: import numpy as np
   :end-before: class Shelf

The buyer sets ``stock``, a ``cb.Param``. The shop draws demand from a
``cb.Input`` and reports the cost as a ``cb.Output``. The process calls
``.next()`` once. It can finish without advancing the clock because
we only model one day.

.. literalinclude:: ../../tutorial/retail_order.py
   :pyobject: Shelf

Test one day by hand
--------------------

Replace the distribution with a one-value trace. Both configurations
now face exactly 120 requests.

.. literalinclude:: ../../tutorial/retail_order.py
   :pyobject: one_day

.. code-block:: text

   Costs for 120 requests: [80. 11.]

**Check.** The first shelf loses 20 sales. The second has 11 units
left. Change ``requests`` in ``main`` to 80.0 and predict both costs
before rerunning. You should get €20 and €51. The better choice flips.

Compare six quantities on the same days
---------------------------------------

Create a fresh shelf to restore the random input. Each replication
draws a new day's demand. Within that replication the six shelves face
the same demand. This makes the cost differences easier to measure.

.. literalinclude:: ../../tutorial/retail_order.py
   :pyobject: compare

The helper returns one row per stock level and one column per day.
Use the level's position in the list to select the two rows to compare.

.. literalinclude:: ../../tutorial/retail_order.py
   :pyobject: compare_shelves

.. code-block:: text

   Stock    Mean cost
      80    €115.36
     100    €84.13
     120    €71.00
     131    €69.48
     140    €70.52
     160    €78.24
   100 to 131: save €14.64, 95% CI €13.75 to €15.54
   Continuous check: 130.89 units, €70.05

PyCimba's ``compare`` takes **row b minus row a** in each of the
20,000 columns. The result is a saving of **€14.64** per day, with
a paired 95% confidence interval of €13.75 to €15.54. The interval
compares these two fixed quantities.

.. figure:: ../static/retail_cost.svg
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

.. literalinclude:: ../../tutorial/retail_order.py
   :start-at: MENU =
   :end-before: # Independent analytic

The two seeds model independent products. Within each product, the same
draws are reused across quantities. Add the two cost arrays and fee
**column by column**. Each row of ``cb.Samples`` now represents a legal
basket, so ``costs.mean().argmin()`` picks the cheapest on average.

.. literalinclude:: ../../tutorial/retail_order.py
   :pyobject: compare_invoices

.. code-block:: text

   Minimum €0: buy 120 A and 0 B, invoice €240, simulated cost €124.22
   Minimum €300: buy 132 A and 24 B, invoice €312, simulated cost €127.10
   Minimum €600: buy 0 A and 0 B, invoice €0, simulated cost €374.25

At the €300 minimum, adding two cases of B makes the invoice large
enough. At €600 the shop skips the purchase. Even the largest invoice
would only reach €576.

The last function ties the three experiments together.

.. literalinclude:: ../../tutorial/retail_order.py
   :pyobject: main

**Try it.** Add 91 to the list of levels in ``compare_shelves`` and
call it with ``short=1.0`` in ``main``. With equal penalties, the
median near 91 should win. Check it against the continuous answer.

.. admonition:: The idea to keep
   :class: idea-to-keep

   Use the same customers for each stock level. The cost difference
   then measures the effect of the buying decision on those customers.

Words to remember
-----------------

.. list-table::
   :header-rows: 1
   :widths: 26 74
   :class: input-choices

   * - Term
     - In plain words
   * - Sweep
     - One experiment with several settings of the same model.
   * - Paired difference
     - The difference between two costs on the same day.

What you learned
----------------

* Use ``cb.inputs.trace`` to check the price of one known mistake.
* Use ``cb.sweep`` and ``cb.Experiment`` to run the stock levels together.
* Use ``cb.Samples`` to compare the legal combinations of two products.

Where next
----------

For a shop where today's decision changes tomorrow's stock, try
:doc:`forecasting`. The optional :doc:`retail/index` capstone asks how
to estimate demand when the shop records only what it sold.
