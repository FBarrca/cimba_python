2. Audit a ledger with traces and datasets
==========================================

.. admonition:: In this chapter
   :class: chapter-goals

   **The question.** Can a shop have zero sales on a busy day?

   **You will learn to**

   * feed past orders and deliveries into a PyCimba model
   * check each movement against the ledger
   * estimate weekly demand when sellouts hide requests

   **Builds on** :doc:`order` and :doc:`../inventory`.

The script is :download:`tutorial/retail_history.py <../../../tutorial/retail_history.py>`.
Run it from the repository root.

.. code-block:: console

   $ uv run --extra highs --extra stats python -m tutorial.retail_history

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

Start with 60 units and no open orders. Feed the orders people
actually placed into the simulation. We can then check the accounting
before writing a buyer that makes its own decisions.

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

.. literalinclude:: ../../../tutorial/retail_history.py
   :pyobject: first_deliveries

.. code-block:: text

   Monday stock: [60, 49, 16, 0, 50]
   Pending:      [0, 0, 0, 50, 0]
   Received:     [0, 0, 0, 0, 50]

The delivery appears in two different fields a week apart. Counting
it in stock when it's still due would let the shop sell goods it hasn't
received. The ``audit`` function checks all four captured fields against
the ledger and reports the first discrepancy.

.. literalinclude:: ../../../tutorial/retail_history.py
   :pyobject: history

We check all 156 weeks for accounting errors. Only the first 104
inform the demand estimate. The last 52 form the test year.

**Try it.** In ``first_deliveries``, copy the first five rows, change
the third row's ``lead`` to 1 and pass the copy to ``replay_orders``.
The delivery should arrive in week 4. Compare the new stock with the
original ledger.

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

The script uses the first two years for the fit.

.. code-block:: text

   Checked 156 weeks, reserved 52 for replay
   Sold out in 34 of 104 training weeks
   Mean sales 16.49, fitted weekly demand 21.29

The 4.80-unit gap is an estimate. It depends on the assumed distribution.
If promotions drive both stock levels and demand, include the promotion
calendar or fit separate groups. A supplier delay and a demand spike
could also share a cause. The independent model here would miss that.

Test the fit on three short histories
-------------------------------------

.. literalinclude:: ../../../tutorial/retail_history.py
   :pyobject: small_histories

.. code-block:: text

   Demand estimates for three short histories
   4.0
   4.0
   4.78

Both of the first two estimates are 4. The extra week with an empty
shelf adds no information. In the last example the shop sold all six
units it had, so demand could have been higher. That pushes the estimate
up to 4.78.

.. admonition:: The idea to keep
   :class: idea-to-keep

   A sellout tells you a lower bound on requests. The amount left
   on the shelf tells you when sales are an exact observation.

Words to remember
-----------------

.. list-table::
   :header-rows: 1
   :widths: 26 74
   :class: input-choices

   * - Term
     - In plain words
   * - Trace
     - A fixed sequence of values consumed by a process.
   * - Right censoring
     - You know the count reached a limit. You cannot see how far it went beyond it.

What you learned
----------------

* Replay movements with ``cb.inputs.trace`` and record stock with ``cb.Dataset``.
* Use ``.trial()`` to find the first week the simulation and ledger disagree.
* Fit demand on the training weeks and reserve the last year for replay.

Where next
----------

In :doc:`policy` we turn the estimate into a PyCimba input and let the
shop choose its own order every Monday.
