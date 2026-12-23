2. Audit a ledger with traces and datasets
==========================================

.. admonition:: Your task
   :class: chapter-goals

   Replay recorded orders with ``cb.inputs.trace``, capture each stock
   movement and check it against the ledger. Estimate demand using
   only the first 104 weeks. Reserve the last 52 for a policy test.

The weekly shop
---------------

We now follow one product over many weeks. Switch to cases of **ten**
units. Orders can contain zero to eight cases. A positive order costs
€60. The buyer checks inventory every Monday, after deliveries and
before sales. A shipment takes one or two weeks. Customers who cannot
buy immediately leave. Every leftover unit costs €1 per week and each
lost unit costs €9.

Open the :download:`synthetic ledger <../../../tutorial/data/retail.csv>`.
Each row has eight integer fields. Stock, receipts, pending quantities,
sales and leftovers are in units. Only the order is in cases.

.. literalinclude:: ../../../tutorial/data/retail.csv
   :language: text
   :lines: 1-6

Read across week 3. The shop opens with 16 units. It orders five cases
that will take two weeks. It sells 16 and closes empty. In week 4 those
50 units are still due. They arrive in week 5 before the buyer acts.

What did customers want in week 4? Sales were zero. There was nothing to
sell. **Every nonnegative demand is consistent with that row.**

The ``lead`` column records the supplier's transit time for each order
week, including weeks without an order. This synthetic calendar lets us
change the order dates in a replay. In a real project, get a supplier
calendar or model that missing information. On Monday the buyer knows
``stock`` and ``due``. The current row's ``lead``, ``sold`` and ``left`` become
known only after the decision.

Drive a process from three recorded inputs
------------------------------------------

The :download:`history script <../../../tutorial/retail_history.py>`
starts with 60 units and no open orders. Here we feed the actual
orders into the simulation. That isolates the stock accounting before
we write a buyer that chooses its own orders.

.. literalinclude:: ../../../tutorial/retail_history.py
   :pyobject: Ledger

Each ``.next()`` consumes one entry from its trace. ``advance`` sells
from stock, carries the delayed shipment forward and returns next
Monday's state. Record the opening quantities *before* that call and
leftovers *after* it. ``cb.hold(1.0)`` advances the clock by a week.

.. literalinclude:: ../../../tutorial/retail_history.py
   :pyobject: replay_orders

A ``cb.Dataset`` can record many observations in one replication.
Call ``.capture()`` on the fields you need before running. Afterward,
``.trial(configuration, replication)[1]`` gives their values in order.
There is just one configuration and one observed history here.

.. code-block:: python

   from tutorial.retail_history import history, replay_orders

   train, test = history()
   first = replay_orders(train[:5])
   for field in (first.stock, first.due, first.received):
       _, units = field.trial(0, 0)
       print(units.astype(int).tolist())

**Check.** Opening stock is ``[60, 49, 16, 0, 50]``. Pending units
are ``[0, 0, 0, 50, 0]``. Receipts are ``[0, 0, 0, 0, 50]``.
The delivery appears in two different fields a week apart. Counting
it in both on Monday would let the shop sell stock it hasn't received.

**Try it.** Copy the first five rows, change ``rows["lead"][2]`` to
``1`` and run ``replay_orders(rows)``. Stock should arrive in week 4.
The script's ``audit(rows)`` checks the four captured fields against
the unmodified ledger columns and reports the first mismatch.

Read a sellout as a lower bound
-------------------------------

Assume demand in different weeks is independent and follows the same
negative binomial distribution. The mean is unknown. We fix its shape
at four for this exercise. At a mean of 20, its variance would be
20 + 20² / 4 = 120. The extra spread allows large weeks.

* In week 2 the shop sold 33 and had 16 left. Score a proposed demand
  model by the probability of **exactly 33**.
* In week 3 the shop sold all 16. Score the probability of **at least
  16**. Customers might have wanted exactly 16.
* In week 4 the probability of at least zero is one. That week says
  nothing about the mean.

This is **right censoring**. Add the logarithms of these probabilities
and find the mean with the highest total. Use SciPy to minimize the
negative of that total. In SciPy, ``sf(15)`` includes 16 because the
survival function gives the probability of a value strictly above 15.

.. literalinclude:: ../../../tutorial/retail_history.py
   :pyobject: fit_mean

.. code-block:: console

   $ uv run --extra highs python -m tutorial.retail_history
   Monday stock: [60, 49, 16, 0, 50]
   Pending:      [0, 0, 0, 50, 0]
   Checked 156 weeks, reserved 52 for replay
   Sold out in 34 of 104 training weeks
   Mean sales 16.49, fitted weekly demand 21.29

The 4.80-unit gap is an estimate. It depends on the assumed distribution.
If promotions drive both stock levels and demand, include the promotion
calendar or fit separate groups. A supplier delay and a demand spike
could also share a cause. The independent model here would miss that.

Try it
------

Run ``uv run --extra highs python`` and compare these small histories.

.. code-block:: python

   from tutorial.retail_history import fit_mean
   print(fit_mean([2, 4, 6], [8, 8, 8]))
   print(fit_mean([2, 4, 6, 0], [8, 8, 8, 0]))
   print(fit_mean([2, 4, 6], [8, 8, 6]))

**Check.** Both of the first two estimates are 4. The third is higher.
The shop could have sold more than six on its last day. If every week
sold out, the script stops because these observations alone cannot
identify a finite mean in this model.

Continue to :doc:`policy` to turn the fitted distribution into orders.
